//! Entry #447: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Binary DXIL SM 6.5 inline `RayQuery` across `cs_6_5`, `ps_6_5`, and `ms_6_5` against live
//!    TLAS/BLAS geometry (opaque triangle hits across 2 instances, non-opaque commit and abort,
//!    miss, `CommittedInstanceID`, `GeometryIndex`, `PrimitiveIndex`, `CommittedRayT`,
//!    `CommittedTriangleBarycentrics`, `WorldRayOrigin`, and `WorldRayDirection`), cleanly gated
//!    on adapter ray-query and mesh-shader capabilities.
//! 2. `Texture2DMS` and `Texture2DMSArray` `Load(coord, sampleIndex[, constOffset])` +
//!    `GetDimensions`, `SV_Coverage` pixel-shader input and output `SampleMask` masking off
//!    specific 4x MSAA samples, and conservative depth outputs (`SV_DepthGreaterEqual` and
//!    `SV_DepthLessEqual`).
//! 3. Multi-mip render-to-texture + compute downsample chain (Graphics render mip 0 -> per-mip
//!    `EnhancedBarriers` -> Compute downsample mip 1 -> mip 2 -> mip 3 -> Graphics sample full
//!    4-mip chain with both `SampleLevel` and `SampleGrad`).
//! 4. 64-bit `QueryHeap` `TIMESTAMP`, `OCCLUSION`, `BINARY_OCCLUSION`, and `PIPELINE_STATISTICS`
//!    queries resolved into a single readback buffer at non-zero offsets across visible and
//!    depth-occluded draws, with sentinel bytes proving zero out-of-bounds overwrites.

use al_rhi::d3d12_vk_exec::{
    ticks_to_ms, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecEnhancedBarrier, D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_FIELD_COUNT, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNDEFINED,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_BARRIER_SYNC_RENDER_TARGET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_NEVER: u32 = 1;
const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_ADDRESS_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY: u32 = 7;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 5768;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;

// LLVM 3.7 bitcode constants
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
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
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
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_STORE_OUTPUT: u64 = 5;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_RAW_BUFFER_STORE: u64 = 140;
const DXOP_SET_MESH_OUTPUT_COUNTS: u64 = 168;
const DXOP_EMIT_INDICES: u64 = 169;
const DXOP_STORE_VERTEX_OUTPUT: u64 = 171;
const DXOP_ALLOCATE_RAY_QUERY: u64 = 178;
const DXOP_RAY_QUERY_TRACE_RAY_INLINE: u64 = 179;
const DXOP_RAY_QUERY_PROCEED: u64 = 180;
const DXOP_RAY_QUERY_ABORT: u64 = 181;
const DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT: u64 = 182;
const DXOP_RAY_QUERY_COMMITTED_STATUS: u64 = 184;
const DXOP_RAY_QUERY_CANDIDATE_TYPE: u64 = 185;
const DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS: u64 = 194;
const DXOP_RAY_QUERY_WORLD_RAY_ORIGIN: u64 = 196;
const DXOP_RAY_QUERY_WORLD_RAY_DIRECTION: u64 = 197;
const DXOP_RAY_QUERY_COMMITTED_RAY_T: u64 = 200;
const DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID: u64 = 208;
const DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX: u64 = 209;
const DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX: u64 = 210;

const FULLSCREEN_TRI_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    VsOut o;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = uv;
    return o;
}
"#;

const SOLID_GREEN_PS: &str = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry447_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_ray_query: bool,
    supports_mesh: bool,
    supports_pipeline_stats: bool,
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
            eprintln!("[entry447::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_ray_query = vk_dev.supports_hardware_ray_query();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_pipeline_stats = vk_dev.supports_pipeline_statistics_query();
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry447::{label}] adapter={} vendor=0x{:x} rq={} mesh={} stats={} ts_bits={}",
        info.device_name,
        info.vendor_id,
        supports_ray_query,
        supports_mesh,
        supports_pipeline_stats,
        info.graphics_timestamp_valid_bits,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_ray_query,
        supports_mesh,
        supports_pipeline_stats,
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

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn compile_hlsl_stage(
    label: &str,
    src: &str,
    entry: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}) compile failed:\n{e}\n---src---\n{src}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}) pre-opt invalid: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) optimize failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{label} ({target}) post-opt invalid: {e}"));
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
            .unwrap_or_else(|e| panic!("{label} ({target}) shifted invalid: {e}"));
        (shifted, shifted_bindings)
    }
}

fn compile_dxil_stage(
    dxbc: &[u8],
    label: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let (compiled, _) = compile_dxil_to_spirv(
        dxbc,
        label,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .unwrap_or_else(|e| panic!("{label} DXIL compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} DXIL pre-opt invalid: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} DXIL optimize failed: {e}"));
    validate_spirv(&opt_words).unwrap_or_else(|e| panic!("{label} DXIL post-opt invalid: {e}"));
    if binding_shift == 0 {
        (opt_words, compiled.bindings)
    } else {
        let mut shifted = opt_words;
        shift_spirv_bindings(&mut shifted, binding_shift);
        let mut shifted_bindings = compiled.bindings;
        for b in &mut shifted_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&shifted).unwrap_or_else(|e| panic!("{label} DXIL shifted invalid: {e}"));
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

fn tex2d_spec(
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

fn tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    layers: u32,
    sample_count: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: layers,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn make_gfx_pso(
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
        depth_func: D3D12_CMP_LESS,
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
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format; 8],
        dsv_format: 0,
    }
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_ADDRESS_CLAMP,
        address_v: D3D12_ADDRESS_CLAMP,
        address_w: D3D12_ADDRESS_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_CMP_NEVER,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_rgba8(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_w: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev_w, code, &ops);
}

fn rel(cur: usize, target: usize) -> u64 {
    (cur - target) as u64
}

fn emit_call(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    has_ret: bool,
    callee: usize,
    args: &[usize],
) -> usize {
    let mut ops = vec![0u64, 0, rel(*cur, callee)];
    for &a in args {
        ops.push(rel(*cur, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    let id = *cur;
    if has_ret {
        *cur += 1;
    }
    id
}

fn emit_vst(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
}

fn build_sig_chunk(elems: &[(&str, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    let count = elems.len() as u32;
    let header_len = 8 + elems.len() * 24;
    let mut chunk = vec![0u8; header_len];
    chunk[0..4].copy_from_slice(&count.to_le_bytes());
    chunk[4..8].copy_from_slice(&8u32.to_le_bytes());
    for (idx, &(sem, sem_idx, sysval, comp_ty, mask, rw_mask)) in elems.iter().enumerate() {
        let name_off = chunk.len() as u32;
        chunk.extend_from_slice(sem.as_bytes());
        chunk.push(0);
        let base = 8 + idx * 24;
        chunk[base..base + 4].copy_from_slice(&name_off.to_le_bytes());
        chunk[base + 4..base + 8].copy_from_slice(&sem_idx.to_le_bytes());
        chunk[base + 8..base + 12].copy_from_slice(&sysval.to_le_bytes());
        chunk[base + 12..base + 16].copy_from_slice(&comp_ty.to_le_bytes());
        chunk[base + 16..base + 20].copy_from_slice(&(idx as u32).to_le_bytes());
        chunk[base + 20] = mask;
        chunk[base + 21] = rw_mask;
    }
    while chunk.len() % 4 != 0 {
        chunk.push(0);
    }
    chunk
}

#[derive(Clone, Copy)]
struct RayCase {
    origin: [f32; 3],
    dir: [f32; 3],
    tmax: f32,
    commit_non_opaque: bool,
}

/// Builds a binary DXIL SM 6.5 container (`cs_6_5`, `ps_6_5`, or `ms_6_5`) that exercises all 14
/// Entry #446 inline `RayQuery` intrinsics against live TLAS (`t0`) and writes 12 dwords to `u0`:
/// `[0]`: status, `[1]`: inst_id, `[2]`: geom_idx, `[3]`: prim_idx,
/// `[4]`: ray_t, `[5]`: bary_x, `[6]`: bary_y, `[7]`: wro_x,
/// `[8]`: wro_y, `[9]`: wro_z, `[10]`: wrd_x, `[11]`: wrd_z.
fn build_dxil_rayquery_container(stage: DxbcProgramStage, ray: RayCase) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..=20)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[21]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 2, 2, 4]); // 7: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 8: allocateRayQuery(op, flags) -> i32
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 2, 5, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
    ); // 9: traceRayInline
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 2]); // 10: proceed(op, rq) -> i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2]); // 11: void(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 12: i32(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2]); // 13: f32(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 3]); // 14: f32(op, rq, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 3, 2]); // 15: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 1, 1, 1, 1, 3, 2]); // 16: rawBufferStore.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 17: storeOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 18: setMeshOutputCounts
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 19: emitIndices
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1, 2]); // 20: storeVertexOutput.f32
    w.end_subblock(4, tb);

    // Module functions (value IDs 0..=21)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: allocateRayQuery
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3: rayQuery_TraceRayInline
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: rayQuery_Proceed
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 5: rayQuery_Abort
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 6: rayQuery_CommitNonOpaqueTriangleHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 7: rayQuery_CommittedStatus
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 8: rayQuery_CandidateType
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 9: rayQuery_CommittedRayT
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 10: rayQuery_CommittedTriangleBarycentrics
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 11: rayQuery_WorldRayOrigin
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 12: rayQuery_WorldRayDirection
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 13: rayQuery_CommittedInstanceID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 14: rayQuery_CommittedGeometryIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 15: rayQuery_CommittedPrimitiveIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 16: rawBufferStore.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 17: rawBufferStore.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 18: storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 19: setMeshOutputCounts
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 20: emitIndices
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 1, 0]); // 21: storeVertexOutput.f32

    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.allocateRayQuery"),
            (3, "dx.op.rayQuery_TraceRayInline"),
            (4, "dx.op.rayQuery_Proceed"),
            (5, "dx.op.rayQuery_Abort"),
            (6, "dx.op.rayQuery_CommitNonOpaqueTriangleHit"),
            (7, "dx.op.rayQuery_CommittedStatus"),
            (8, "dx.op.rayQuery_CandidateType"),
            (9, "dx.op.rayQuery_CommittedRayT"),
            (10, "dx.op.rayQuery_CommittedTriangleBarycentrics"),
            (11, "dx.op.rayQuery_WorldRayOrigin"),
            (12, "dx.op.rayQuery_WorldRayDirection"),
            (13, "dx.op.rayQuery_CommittedInstanceID"),
            (14, "dx.op.rayQuery_CommittedGeometryIndex"),
            (15, "dx.op.rayQuery_CommittedPrimitiveIndex"),
            (16, "dx.op.rawBufferStore.i32"),
            (17, "dx.op.rawBufferStore.f32"),
            (18, "dx.op.storeOutput.f32"),
            (19, "dx.op.setMeshOutputCounts"),
            (20, "dx.op.emitIndices"),
            (21, "dx.op.storeVertexOutput.f32"),
        ],
    );

    // Module constants (IDs 22..=32)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_m_6 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    let c_m_5 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]);
    let c_m_0 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_m_1 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_m_2 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_m_3 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    let c_m_4 = 28usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_m_9 = 29usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]);
    let c_m_11 = 30usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]);
    let c_m_16 = 31usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    let c_m_32 = 32usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]);
    w.end_subblock(4, mcb);

    // Metadata
    let stage_str = match stage {
        DxbcProgramStage::Compute => "cs",
        DxbcProgramStage::Pixel => "ps",
        DxbcProgramStage::Mesh => "ms",
        _ => unreachable!(),
    };
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md_idx = 1usize;
    let push_md = |w: &mut BitcodeWriter, md_idx: &mut usize, code: u32, ops: &[u64]| -> usize {
        w.write_unabbrev(4, code, ops);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let push_md_str = |w: &mut BitcodeWriter, md_idx: &mut usize, s: &str| -> usize {
        write_str_rec(w, 4, METADATA_STRING, s);
        let id = *md_idx;
        *md_idx += 1;
        id
    };

    let md_stage = push_md_str(&mut w, &mut md_idx, stage_str);
    let md_6 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_6 as u64]);
    let md_5 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_5 as u64]);
    let md_sm = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_stage as u64, md_6 as u64, md_5 as u64],
    );

    let md_0 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_0 as u64]);
    let md_1 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_1 as u64]);
    let md_2 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_2 as u64]);
    let md_3 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_3 as u64]);
    let md_4 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_4 as u64]);
    let md_9 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_9 as u64]);
    let md_11 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_11 as u64]);
    let md_16 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_16 as u64]);
    let md_32 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_32 as u64]);

    let md_srv_t0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_16 as u64,
        ],
    );
    let md_srvs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_srv_t0 as u64]);
    let md_uav_u0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_11 as u64,
        ],
    );
    let md_uavs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_uav_u0 as u64]);
    let md_res = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_srvs as u64, md_uavs as u64, 0, 0],
    );

    let md_main_name = push_md_str(&mut w, &mut md_idx, "main");
    let md_main_fn = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[6, 0]);

    let md_props = match stage {
        DxbcProgramStage::Compute => {
            let md_nt = push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[md_1 as u64, md_1 as u64, md_1 as u64],
            );
            push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[md_4 as u64, md_nt as u64],
            )
        }
        DxbcProgramStage::Mesh => {
            let md_nt = push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[md_1 as u64, md_1 as u64, md_1 as u64],
            );
            let md_ms = push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[
                    md_nt as u64,
                    md_3 as u64,
                    md_1 as u64,
                    md_2 as u64,
                    md_0 as u64,
                ],
            );
            push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[md_9 as u64, md_ms as u64],
            )
        }
        DxbcProgramStage::Pixel => 0,
        _ => unreachable!(),
    };

    let md_sigs = if matches!(stage, DxbcProgramStage::Pixel | DxbcProgramStage::Mesh) {
        let md_sem = push_md_str(
            &mut w,
            &mut md_idx,
            if stage == DxbcProgramStage::Mesh {
                "SV_Position"
            } else {
                "SV_Target"
            },
        );
        let md_row_list = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_0 as u64]);
        let md_kind = if stage == DxbcProgramStage::Mesh {
            md_3
        } else {
            md_16
        };
        let md_sig_elem = push_md(
            &mut w,
            &mut md_idx,
            METADATA_NODE,
            &[
                md_0 as u64,
                md_sem as u64,
                md_9 as u64,
                md_kind as u64,
                md_row_list as u64,
                md_0 as u64,
                md_1 as u64,
                md_4 as u64,
                md_0 as u64,
                md_0 as u64,
                0,
            ],
        );
        let md_osgn = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_sig_elem as u64]);
        push_md(&mut w, &mut md_idx, METADATA_NODE, &[0, md_osgn as u64, 0])
    } else {
        0
    };

    let md_ep = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_main_fn as u64,
            md_main_name as u64,
            md_sigs as u64,
            md_res as u64,
            md_props as u64,
        ],
    );

    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[(md_sm - 1) as u64]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[(md_res - 1) as u64]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[(md_ep - 1) as u64]);
    w.end_subblock(4, mdb);
    let _ = md_32;

    // 7 blocks:
    // bb0: handles + allocateRayQuery + traceRayInline -> br bb1
    // bb1: p = proceed(rq) -> br p ? bb2 : bb5
    // bb2: cand = candidateType(rq) -> br (cand == 0 && commit_non_opaque) ? bb3 : bb4
    // bb3: commitNonOpaqueTriangleHit(rq) -> br bb1
    // bb4: abort(rq) -> br bb1
    // bb5: query status + worldRayOrigin/Dir; write defaults; br (status == 1) ? bb6 : bb7
    // bb6: query committed hit fields + overwrite hit slots -> br bb7
    // bb7: stage outputs (PS/MS) -> ret
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[8]);

    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let mut next_c = 33usize;
    let mut push_i32 = |w: &mut BitcodeWriter, v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = next_c;
        next_c += 1;
        id
    };
    let c_op_ch = push_i32(&mut w, DXOP_CREATE_HANDLE as i64);
    let c_op_alloc = push_i32(&mut w, DXOP_ALLOCATE_RAY_QUERY as i64);
    let c_op_trace = push_i32(&mut w, DXOP_RAY_QUERY_TRACE_RAY_INLINE as i64);
    let c_op_proc = push_i32(&mut w, DXOP_RAY_QUERY_PROCEED as i64);
    let c_op_abort = push_i32(&mut w, DXOP_RAY_QUERY_ABORT as i64);
    let c_op_commit = push_i32(&mut w, DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT as i64);
    let c_op_status = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_STATUS as i64);
    let c_op_cand = push_i32(&mut w, DXOP_RAY_QUERY_CANDIDATE_TYPE as i64);
    let c_op_bary = push_i32(
        &mut w,
        DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS as i64,
    );
    let c_op_wro = push_i32(&mut w, DXOP_RAY_QUERY_WORLD_RAY_ORIGIN as i64);
    let c_op_wrd = push_i32(&mut w, DXOP_RAY_QUERY_WORLD_RAY_DIRECTION as i64);
    let c_op_rayt = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_RAY_T as i64);
    let c_op_iid = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID as i64);
    let c_op_geo = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX as i64);
    let c_op_prim = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX as i64);
    let c_op_rbs = push_i32(&mut w, DXOP_RAW_BUFFER_STORE as i64);
    let c_op_sout = push_i32(&mut w, DXOP_STORE_OUTPUT as i64);
    let c_op_ms_cnt = push_i32(&mut w, DXOP_SET_MESH_OUTPUT_COUNTS as i64);
    let c_op_ms_idx = push_i32(&mut w, DXOP_EMIT_INDICES as i64);
    let c_op_ms_vtx = push_i32(&mut w, DXOP_STORE_VERTEX_OUTPUT as i64);
    let c_0 = push_i32(&mut w, 0);
    let c_1 = push_i32(&mut w, 1);
    let c_2 = push_i32(&mut w, 2);
    let c_3 = push_i32(&mut w, 3);
    let c_4 = push_i32(&mut w, 4);
    let c_16 = push_i32(&mut w, 16);
    let c_32 = push_i32(&mut w, 32);
    let c_ff = push_i32(&mut w, 0xFF);
    let c_cand_match = push_i32(&mut w, if ray.commit_non_opaque { 0 } else { 99 });

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_i8_0 = push_i32(&mut w, 0);
    let c_i8_1 = push_i32(&mut w, 1);
    let c_i8_2 = push_i32(&mut w, 2);
    let c_i8_3 = push_i32(&mut w, 3);
    let c_i8_15 = push_i32(&mut w, 15);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let c_b0 = push_i32(&mut w, 0);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let mut push_f32 = |w: &mut BitcodeWriter, v: f32| -> usize {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(v.to_bits())]);
        let id = next_c;
        next_c += 1;
        id
    };
    let c_ox = push_f32(&mut w, ray.origin[0]);
    let c_oy = push_f32(&mut w, ray.origin[1]);
    let c_oz = push_f32(&mut w, ray.origin[2]);
    let c_tmin = push_f32(&mut w, 0.001);
    let c_dx = push_f32(&mut w, ray.dir[0]);
    let c_dy = push_f32(&mut w, ray.dir[1]);
    let c_dz = push_f32(&mut w, ray.dir[2]);
    let c_tmax = push_f32(&mut w, ray.tmax);
    let c_f0 = push_f32(&mut w, 0.0);
    let c_f1 = push_f32(&mut w, 1.0);
    let c_fm1 = push_f32(&mut w, -1.0);
    let c_f3 = push_f32(&mut w, 3.0);
    w.end_subblock(4, fcb);

    let mut cur = next_c;

    // bb0
    let h_tlas = emit_call(&mut w, &mut cur, true, 1, &[c_op_ch, c_0, c_0, c_0, c_b0]);
    let h_uav = emit_call(&mut w, &mut cur, true, 1, &[c_op_ch, c_1, c_0, c_0, c_b0]);
    let rq = emit_call(&mut w, &mut cur, true, 2, &[c_op_alloc, c_0]);
    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            c_op_trace, rq, h_tlas, c_0, c_ff, c_ox, c_oy, c_oz, c_tmin, c_dx, c_dy, c_dz, c_tmax,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1]);

    // bb1
    let proceeded = emit_call(&mut w, &mut cur, true, 4, &[c_op_proc, rq]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[2, 5, rel(cur, proceeded)]);

    // bb2
    let cand = emit_call(&mut w, &mut cur, true, 8, &[c_op_cand, rq]);
    let should_commit = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, cand), rel(cur, c_cand_match), 32],
    );
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3, 4, rel(cur, should_commit)]);

    // bb3
    emit_call(&mut w, &mut cur, false, 6, &[c_op_commit, rq]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1]);

    // bb4
    emit_call(&mut w, &mut cur, false, 5, &[c_op_abort, rq]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1]);

    // bb5: query status + worldRayOrigin/Dir (always valid per VK_KHR_ray_query spec).
    // Guard Committed* intersection queries behind `status == 1` so drivers like Lavapipe
    // never dereference a null committed intersection on misses or aborted rays.
    let status = emit_call(&mut w, &mut cur, true, 7, &[c_op_status, rq]);
    let wro_x = emit_call(&mut w, &mut cur, true, 11, &[c_op_wro, rq, c_i8_0]);
    let wro_y = emit_call(&mut w, &mut cur, true, 11, &[c_op_wro, rq, c_i8_1]);
    let wro_z = emit_call(&mut w, &mut cur, true, 11, &[c_op_wro, rq, c_i8_2]);
    let wrd_x = emit_call(&mut w, &mut cur, true, 12, &[c_op_wrd, rq, c_i8_0]);
    let wrd_z = emit_call(&mut w, &mut cur, true, 12, &[c_op_wrd, rq, c_i8_2]);

    emit_call(
        &mut w,
        &mut cur,
        false,
        16,
        &[
            c_op_rbs, h_uav, c_0, c_0, status, c_0, c_0, c_0, c_i8_15, c_4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        17,
        &[
            c_op_rbs, h_uav, c_16, c_0, c_f0, c_f0, c_f0, wro_x, c_i8_15, c_4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        17,
        &[
            c_op_rbs, h_uav, c_32, c_0, wro_y, wro_z, wrd_x, wrd_z, c_i8_15, c_4,
        ],
    );
    let is_hit = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, status), rel(cur, c_1), 32],
    );
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[6, 7, rel(cur, is_hit)]);

    // bb6: committed hit queries (only executed when status == 1)
    let ray_t = emit_call(&mut w, &mut cur, true, 9, &[c_op_rayt, rq]);
    let bary_x = emit_call(&mut w, &mut cur, true, 10, &[c_op_bary, rq, c_i8_0]);
    let bary_y = emit_call(&mut w, &mut cur, true, 10, &[c_op_bary, rq, c_i8_1]);
    let inst_id = emit_call(&mut w, &mut cur, true, 13, &[c_op_iid, rq]);
    let geom_idx = emit_call(&mut w, &mut cur, true, 14, &[c_op_geo, rq]);
    let prim_idx = emit_call(&mut w, &mut cur, true, 15, &[c_op_prim, rq]);

    emit_call(
        &mut w,
        &mut cur,
        false,
        16,
        &[
            c_op_rbs, h_uav, c_0, c_0, status, inst_id, geom_idx, prim_idx, c_i8_15, c_4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        17,
        &[
            c_op_rbs, h_uav, c_16, c_0, ray_t, bary_x, bary_y, wro_x, c_i8_15, c_4,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[7]);

    // bb7: stage outputs + return

    if stage == DxbcProgramStage::Pixel {
        emit_call(
            &mut w,
            &mut cur,
            false,
            18,
            &[c_op_sout, c_0, c_0, c_i8_0, c_f0],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            18,
            &[c_op_sout, c_0, c_0, c_i8_1, c_f1],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            18,
            &[c_op_sout, c_0, c_0, c_i8_2, c_f0],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            18,
            &[c_op_sout, c_0, c_0, c_i8_3, c_f1],
        );
    } else if stage == DxbcProgramStage::Mesh {
        emit_call(&mut w, &mut cur, false, 19, &[c_op_ms_cnt, c_3, c_1]);
        let verts = [(c_0, c_fm1, c_fm1), (c_1, c_f3, c_fm1), (c_2, c_fm1, c_f3)];
        for (vi, vx, vy) in verts {
            emit_call(
                &mut w,
                &mut cur,
                false,
                21,
                &[c_op_ms_vtx, c_0, c_0, c_i8_0, vx, vi],
            );
            emit_call(
                &mut w,
                &mut cur,
                false,
                21,
                &[c_op_ms_vtx, c_0, c_0, c_i8_1, vy, vi],
            );
            emit_call(
                &mut w,
                &mut cur,
                false,
                21,
                &[c_op_ms_vtx, c_0, c_0, c_i8_2, c_f0, vi],
            );
            emit_call(
                &mut w,
                &mut cur,
                false,
                21,
                &[c_op_ms_vtx, c_0, c_0, c_i8_3, c_f1, vi],
            );
        }
        emit_call(
            &mut w,
            &mut cur,
            false,
            20,
            &[c_op_ms_idx, c_0, c_0, c_1, c_2],
        );
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(stage, 6, 5, &bitcode);
    match stage {
        DxbcProgramStage::Pixel => {
            let osgn = build_sig_chunk(&[("SV_Target", 0, 64, 3, 0xF, 0x0)]);
            build_dxbc_container(&[(b"OSGN", &osgn), (b"DXIL", &dxil_chunk)])
        }
        DxbcProgramStage::Mesh => {
            let osgn = build_sig_chunk(&[("SV_Position", 0, 1, 3, 0xF, 0x0)]);
            build_dxbc_container(&[(b"OSGN", &osgn), (b"DXIL", &dxil_chunk)])
        }
        _ => build_dxbc_container(&[(b"DXIL", &dxil_chunk)]),
    }
}

type ExpectedHit = (u32, u32, u32, f32, [f32; 2]);

fn assert_ray_result(label: &str, words: &[u32], ray: RayCase, expected_hit: Option<ExpectedHit>) {
    assert_eq!(
        words.len(),
        12,
        "{label}: expected 12 dwords, got {words:?}"
    );
    let status = words[0];
    let inst_id = words[1];
    let geom_idx = words[2];
    let prim_idx = words[3];
    let ray_t = f32::from_bits(words[4]);
    let bary_x = f32::from_bits(words[5]);
    let bary_y = f32::from_bits(words[6]);
    let wro_x = f32::from_bits(words[7]);
    let wro_y = f32::from_bits(words[8]);
    let wro_z = f32::from_bits(words[9]);
    let wrd_x = f32::from_bits(words[10]);
    let wrd_z = f32::from_bits(words[11]);

    assert!(
        (wro_x - ray.origin[0]).abs() < 1e-4
            && (wro_y - ray.origin[1]).abs() < 1e-4
            && (wro_z - ray.origin[2]).abs() < 1e-4,
        "{label}: WorldRayOrigin mismatch got=({wro_x},{wro_y},{wro_z}) expected={:?}",
        ray.origin
    );
    assert!(
        (wrd_x - ray.dir[0]).abs() < 1e-4 && (wrd_z - ray.dir[2]).abs() < 1e-4,
        "{label}: WorldRayDirection mismatch got=({wrd_x},?,{wrd_z}) expected={:?}",
        ray.dir
    );

    if let Some((exp_inst, exp_geom, exp_prim, exp_t, exp_bary)) = expected_hit {
        assert_eq!(status, 1, "{label}: expected hit status=1, words={words:?}");
        assert_eq!(inst_id, exp_inst, "{label}: instanceID mismatch");
        assert_eq!(geom_idx, exp_geom, "{label}: geometryIndex mismatch");
        assert_eq!(prim_idx, exp_prim, "{label}: primitiveIndex mismatch");
        assert!(
            (ray_t - exp_t).abs() < 1e-3,
            "{label}: rayT mismatch got={ray_t} exp={exp_t}"
        );
        assert!(
            (bary_x - exp_bary[0]).abs() < 1e-3 && (bary_y - exp_bary[1]).abs() < 1e-3,
            "{label}: bary mismatch got=({bary_x},{bary_y}) exp={exp_bary:?}"
        );
    } else {
        assert_eq!(
            status, 0,
            "{label}: expected miss status=0, words={words:?}"
        );
    }
}

#[test]
fn entry447_binary_dxil_rayquery_cs65_ps65_ms65_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dxil_rq") else {
        return;
    };
    if !env.supports_ray_query {
        eprintln!("[entry447::dxil_rq] SKIP: adapter lacks VK_KHR_ray_query");
        return;
    }

    // Geometry 0 (opaque): square [0,2]x[0,2] at z=2.0 (2 tris).
    // Geometry 1 (non-opaque): triangle at z=1.0 covering [3,5]x[0,2] (1 tri).
    let verts_g0: [f32; 18] = [
        0.0, 0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0, 2.0, // prim 0
        2.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 0.0, 2.0, // prim 1
    ];
    let verts_g1: [f32; 9] = [3.0, 0.0, 1.0, 5.0, 0.0, 1.0, 3.0, 2.0, 1.0];
    let vb0_bytes: Vec<u8> = verts_g0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vb1_bytes: Vec<u8> = verts_g1.iter().flat_map(|v| v.to_le_bytes()).collect();

    let geoms = [
        D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: 1,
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
        D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: 2,
            vertex_offset: 0,
            vertex_count: 3,
            vertex_stride: 12,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: false,
        },
    ];
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info(false, &geoms, 0)
        .expect("BLAS prebuild info");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], 2)
        .expect("TLAS prebuild info");

    // 2 TLAS instances:
    //   inst 0: identity, customId = 42, mask = 0xFF
    //   inst 1: translate x = +10.0, customId = 99, mask = 0xFF
    let mut inst_bytes = vec![0u8; 128];
    let xforms: [([f32; 12], u32); 2] = [
        (
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            42u32,
        ),
        (
            [1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            99u32,
        ),
    ];
    for (idx, (mat, custom_id)) in xforms.iter().enumerate() {
        let base = idx * 64;
        for (i, val) in mat.iter().enumerate() {
            inst_bytes[base + i * 4..base + (i + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        inst_bytes[base + 48..base + 52]
            .copy_from_slice(&(custom_id | (0xFFu32 << 24)).to_le_bytes());
    }

    let cases: [(&str, RayCase, Option<ExpectedHit>); 6] = [
        (
            "cs_opaque_i0_p0",
            RayCase {
                origin: [0.4, 0.5, 0.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 10.0,
                commit_non_opaque: true,
            },
            Some((42, 0, 0, 2.0, [0.2, 0.25])),
        ),
        (
            "cs_opaque_i0_p1",
            RayCase {
                origin: [1.5, 1.5, 0.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 10.0,
                commit_non_opaque: true,
            },
            Some((42, 0, 1, 2.0, [0.25, 0.25])),
        ),
        (
            "cs_opaque_i1_p0",
            RayCase {
                origin: [10.4, 0.5, 0.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 10.0,
                commit_non_opaque: true,
            },
            Some((99, 0, 0, 2.0, [0.2, 0.25])),
        ),
        (
            "cs_nonopaque_commit",
            RayCase {
                origin: [3.4, 0.4, 0.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 10.0,
                commit_non_opaque: true,
            },
            Some((42, 1, 0, 1.0, [0.2, 0.2])),
        ),
        (
            "cs_nonopaque_abort",
            RayCase {
                origin: [3.4, 0.4, 0.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 10.0,
                commit_non_opaque: false,
            },
            None,
        ),
        (
            "cs_miss",
            RayCase {
                origin: [-5.0, -5.0, 0.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 10.0,
                commit_non_opaque: true,
            },
            None,
        ),
    ];

    let out_bytes: u64 = 48; // 12 dwords
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let mut resources = vec![
        buf_spec(1, 256, true, false),
        buf_spec(2, 256, true, false),
        buf_spec(
            3,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            4,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            5,
            blas_info
                .scratch_data_size_bytes
                .max(tlas_info.scratch_data_size_bytes)
                .max(65536),
            false,
            false,
        ),
        buf_spec(6, 256, true, false),
        tex2d_spec(7, 1, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buf_spec(8, row_pitch as u64, false, true),
    ];
    let mut readback_reqs = vec![(8u64, row_pitch as usize)];

    let mut compute_psos = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 3,
            dst_offset: 0,
            scratch_res_id: 5,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(geoms.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 4,
            dst_offset: 0,
            scratch_res_id: 5,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: 6,
                instance_buf_offset: 0,
                instance_count: 2,
                instance_blas_targets: vec![(3, 0), (3, 0)],
            },
        },
    ];

    for (i, (label, ray, _)) in cases.iter().enumerate() {
        let uav_id = 100 + i as u64;
        let rb_id = 200 + i as u64;
        resources.push(buf_spec(uav_id, out_bytes, false, false));
        resources.push(buf_spec(rb_id, out_bytes, false, true));
        readback_reqs.push((rb_id, out_bytes as usize));

        let dxbc = build_dxil_rayquery_container(DxbcProgramStage::Compute, *ray);
        let (spv, binds) = compile_dxil_stage(&dxbc, label, 0);
        let tlas_bind = find_binding(&binds, DxbcBindingKind::AccelerationStructure, 0);
        let uav_bind = find_binding(&binds, DxbcBindingKind::StructuredUav, 0);
        let pso_id = 44700 + i as u64;
        compute_psos.push(D3d12ExecComputePsoSpec {
            id: pso_id,
            cs_spirv: spv,
            bindings: convert_bindings(&binds),
        });
        cmds.push(D3d12ExecCommand::FillBuffer {
            dst_id: uav_id,
            dst_offset: 0,
            num_bytes: out_bytes,
            pattern: 0xEEu32.to_le_bytes().to_vec(),
        });
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tlas_bind,
                    kind: 11,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: 4,
                        offset: 0,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: uav_id,
                        offset: 0,
                        size: out_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_id,
            dst_offset: 0,
            src_id: uav_id,
            src_offset: 0,
            num_bytes: out_bytes,
        });
    }

    // ps_6_5 binary DXIL RayQuery (non-opaque commit hit on geom 1, inst 42)
    let ps_ray = RayCase {
        origin: [3.4, 0.4, 0.0],
        dir: [0.0, 0.0, 1.0],
        tmax: 10.0,
        commit_non_opaque: true,
    };
    let (vs_spv, _) = compile_hlsl_stage("rq_vs", FULLSCREEN_TRI_VS, "main", "vs_5_0", 0);
    let ps_dxbc = build_dxil_rayquery_container(DxbcProgramStage::Pixel, ps_ray);
    let (ps_spv, ps_binds) = compile_dxil_stage(&ps_dxbc, "rq_ps65", PS_SPIRV_BINDING_OFFSET);
    let ps_tlas_bind = find_binding(&ps_binds, DxbcBindingKind::AccelerationStructure, 0);
    let ps_uav_bind = find_binding(&ps_binds, DxbcBindingKind::StructuredUav, 0);
    resources.push(buf_spec(300, out_bytes, false, false));
    resources.push(buf_spec(301, out_bytes, false, true));
    readback_reqs.push((301, out_bytes as usize));
    gfx_psos.push(make_gfx_pso(
        44720,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_binds),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    ));
    cmds.push(D3d12ExecCommand::FillBuffer {
        dst_id: 300,
        dst_offset: 0,
        num_bytes: out_bytes,
        pattern: 0xEEu32.to_le_bytes().to_vec(),
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: 7,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(7, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]));
    cmds.push(D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 44720,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: ps_tlas_bind,
                kind: 11,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::AccelerationStructure {
                    resource_id: 4,
                    offset: 0,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_uav_bind,
                kind: 4,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 300,
                    offset: 0,
                    size: out_bytes,
                },
            },
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: 301,
        dst_offset: 0,
        src_id: 300,
        src_offset: 0,
        num_bytes: out_bytes,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: 8,
        dst_offset: 0,
        row_pitch,
        width: 1,
        height: 1,
        src_tex_id: 7,
        src_mip: 0,
        src_array_slice: 0,
    });

    // ms_6_5 binary DXIL RayQuery (opaque hit on inst 99, geom 0, prim 0)
    let ms_ray = RayCase {
        origin: [10.4, 0.5, 0.0],
        dir: [0.0, 0.0, 1.0],
        tmax: 10.0,
        commit_non_opaque: true,
    };
    let run_ms = env.supports_mesh;
    if run_ms {
        let ms_dxbc = build_dxil_rayquery_container(DxbcProgramStage::Mesh, ms_ray);
        let (ms_spv, ms_binds) = compile_dxil_stage(&ms_dxbc, "rq_ms65", 0);
        let (green_ps, _) = compile_hlsl_stage(
            "rq_ms_ps",
            SOLID_GREEN_PS,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_tlas_bind = find_binding(&ms_binds, DxbcBindingKind::AccelerationStructure, 0);
        let ms_uav_bind = find_binding(&ms_binds, DxbcBindingKind::StructuredUav, 0);
        resources.push(buf_spec(400, out_bytes, false, false));
        resources.push(buf_spec(401, out_bytes, false, true));
        resources.push(tex2d_spec(
            402,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        resources.push(buf_spec(403, row_pitch as u64, false, true));
        readback_reqs.push((401, out_bytes as usize));
        readback_reqs.push((403, row_pitch as usize));

        let mut ms_pso = make_gfx_pso(
            44730,
            Vec::new(),
            green_ps,
            convert_bindings(&ms_binds),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        ms_pso.ms_spirv = Some(ms_spv);
        gfx_psos.push(ms_pso);

        cmds.push(D3d12ExecCommand::FillBuffer {
            dst_id: 400,
            dst_offset: 0,
            num_bytes: out_bytes,
            pattern: 0xEEu32.to_le_bytes().to_vec(),
        });
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: 402,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(402, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]));
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 44730,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ms_tlas_bind,
                    kind: 11,
                    stages: SHADER_STAGE_MESH_EXT,
                    payload: D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: 4,
                        offset: 0,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ms_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_MESH_EXT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 400,
                        offset: 0,
                        size: out_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: 401,
            dst_offset: 0,
            src_id: 400,
            src_offset: 0,
            num_bytes: out_bytes,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 403,
            dst_offset: 0,
            row_pitch,
            width: 1,
            height: 1,
            src_tex_id: 402,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[(1, &vb0_bytes), (2, &vb1_bytes), (6, &inst_bytes)],
            &readback_reqs,
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry447 dxil rayquery batch");

    for (i, (label, ray, expected)) in cases.iter().enumerate() {
        let rb = find_rb(&out.readback_buffers, 200 + i as u64);
        assert_ray_result(label, &read_u32_vec(rb), *ray, *expected);
    }

    let ps_uav = find_rb(&out.readback_buffers, 301);
    assert_ray_result(
        "ps_6_5_nonopaque_commit",
        &read_u32_vec(ps_uav),
        ps_ray,
        Some((42, 1, 0, 1.0, [0.2, 0.2])),
    );
    let ps_px = read_rgba8(find_rb(&out.readback_buffers, 8), row_pitch as usize, 0, 0);
    assert_eq!(ps_px, [0, 255, 0, 255], "ps_6_5 RTV output mismatch");

    if run_ms {
        let ms_uav = find_rb(&out.readback_buffers, 401);
        assert_ray_result(
            "ms_6_5_opaque_i1_p0",
            &read_u32_vec(ms_uav),
            ms_ray,
            Some((99, 0, 0, 2.0, [0.2, 0.25])),
        );
        let ms_px = read_rgba8(
            find_rb(&out.readback_buffers, 403),
            row_pitch as usize,
            0,
            0,
        );
        assert_eq!(ms_px, [0, 255, 0, 255], "ms_6_5 mesh RTV output mismatch");
    } else {
        eprintln!("[entry447::dxil_rq] ms_6_5 skipped: adapter lacks mesh shader support");
    }
}

#[test]
fn entry447_msaa_load_getdims_coverage_conservative_depth_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("msaa_cov_depth") else {
        return;
    };

    let (vs_spv, _) = compile_hlsl_stage("cov_vs", FULLSCREEN_TRI_VS, "main", "vs_5_0", 0);

    // Distinct per-sample colors (written by SV_SampleIndex in ps_5_0):
    //   s0: (255, 0, 0, 255)   s1: (0, 255, 0, 255)
    //   s2: (0, 0, 255, 255)   s3: (255, 255, 0, 255)
    let ps_sample_idx = r#"
float4 main(float4 pos : SV_Position, uint sid : SV_SampleIndex) : SV_Target0 {
    float x_bias = (pos.x >= 2.0) ? 0.5 : 0.0;
    if (sid == 0) return float4(1.0, x_bias, 0.0, 1.0);
    if (sid == 1) return float4(x_bias, 1.0, 0.0, 1.0);
    if (sid == 2) return float4(0.0, x_bias, 1.0, 1.0);
    return float4(1.0, 1.0, x_bias, 1.0);
}
"#;
    let ps_sample_idx_arr = r#"
float4 main(float4 pos : SV_Position, uint sid : SV_SampleIndex) : SV_Target0 {
    if (sid == 0) return float4(0.2, 0.4, 0.6, 1.0);
    if (sid == 1) return float4(0.8, 0.2, 0.4, 1.0);
    if (sid == 2) return float4(0.4, 0.8, 0.2, 1.0);
    return float4(0.6, 0.6, 0.8, 1.0);
}
"#;

    // SV_Coverage input/output masking on 4x MSAA RT:
    //   Pass 1: clear red (255,0,0,255)
    //   Pass 2: read covIn : SV_Coverage (must be 0xF), output green with covOut = 0x5 (samples 0,2)
    //   Pass 3: output blue with covOut = 0x8 (sample 3)
    let ps_cov_green = r#"
RWStructuredBuffer<uint> gCov : register(u0);
struct PsOut {
    float4 col : SV_Target0;
    uint mask : SV_Coverage;
};
PsOut main(float4 pos : SV_Position, uint cov_in : SV_Coverage) {
    uint px = uint(pos.x);
    uint py = uint(pos.y);
    // Use InterlockedOr so software rasterizers (e.g., llvmpipe along x==y)
    // that split a pixel into multiple fragment invocations union cleanly to 0xF.
    if (px == 0 && py == 0) {
        InterlockedOr(gCov[0], cov_in);
    } else if (px == 1 && py == 0) {
        InterlockedOr(gCov[1], cov_in);
    }
    PsOut o;
    o.col = float4(0.0, 1.0, 0.0, 1.0);
    o.mask = 0x5u;
    return o;
}
"#;
    let ps_cov_blue = r#"
struct PsOut {
    float4 col : SV_Target0;
    uint mask : SV_Coverage;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    o.col = float4(0.0, 0.0, 1.0, 1.0);
    o.mask = 0x8u;
    return o;
}
"#;

    // Compute readback using Texture2DMS and Texture2DMSArray GetDimensions + Load (plain + const offset)
    let cs_msaa_read = r#"
Texture2DMS<float4> gMs2d : register(t0);
Texture2DMSArray<float4> gMsArr : register(t1);
Texture2DMS<float4> gMsCov : register(t2);
RWStructuredBuffer<uint> gOut : register(u0);

uint pack_rgba8(float4 c) {
    uint r = uint(round(saturate(c.r) * 255.0));
    uint g = uint(round(saturate(c.g) * 255.0));
    uint b = uint(round(saturate(c.b) * 255.0));
    uint a = uint(round(saturate(c.a) * 255.0));
    return r | (g << 8) | (b << 16) | (a << 24);
}

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w0 = 0, h0 = 0, s0 = 0;
    gMs2d.GetDimensions(w0, h0, s0);
    gOut[0] = w0;
    gOut[1] = h0;
    gOut[2] = s0;

    uint w1 = 0, h1 = 0, e1 = 0, s1 = 0;
    gMsArr.GetDimensions(w1, h1, e1, s1);
    gOut[3] = w1;
    gOut[4] = h1;
    gOut[5] = e1;
    gOut[6] = s1;

    // Samples 0..3 from gMs2d at (0,0), (1,0) via const offset (1,0), and (2,0)
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        gOut[8 + s] = pack_rgba8(gMs2d.Load(int2(0, 0), s));
        gOut[12 + s] = pack_rgba8(gMs2d.Load(int2(1, 0), s, int2(1, 0)));
        gOut[16 + s] = pack_rgba8(gMsArr.Load(int3(0, 0, 1), s));
        gOut[20 + s] = pack_rgba8(gMsCov.Load(int2(0, 0), s));
    }
    // Const offset on Texture2DMSArray (slice 1, (0,0) + (1,0))
    gOut[24] = pack_rgba8(gMsArr.Load(int3(0, 0, 1), 2, int2(1, 0)));
}
"#;

    // Conservative depth shaders: SV_DepthGreaterEqual and SV_DepthLessEqual
    let vs_depth = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 main(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;
    let ps_dge_fail = r#"
struct PsOut {
    float4 col : SV_Target0;
    float depth : SV_DepthGreaterEqual;
};
PsOut main() {
    PsOut o;
    o.col = float4(1.0, 0.0, 0.0, 1.0);
    o.depth = 0.7;
    return o;
}
"#;
    let ps_dge_pass = r#"
struct PsOut {
    float4 col : SV_Target0;
    float depth : SV_DepthGreaterEqual;
};
PsOut main() {
    PsOut o;
    o.col = float4(0.0, 1.0, 0.0, 1.0);
    o.depth = 0.4;
    return o;
}
"#;
    let ps_dle_fail = r#"
struct PsOut {
    float4 col : SV_Target0;
    float depth : SV_DepthLessEqual;
};
PsOut main() {
    PsOut o;
    o.col = float4(1.0, 1.0, 0.0, 1.0);
    o.depth = 0.45;
    return o;
}
"#;
    let ps_dle_pass = r#"
struct PsOut {
    float4 col : SV_Target0;
    float depth : SV_DepthLessEqual;
};
PsOut main() {
    PsOut o;
    o.col = float4(0.0, 0.0, 1.0, 1.0);
    o.depth = 0.25;
    return o;
}
"#;
    let ps_probe_cyan = r#"
float4 main() : SV_Target0 { return float4(0.0, 1.0, 1.0, 1.0); }
"#;
    let ps_probe_mag = r#"
float4 main() : SV_Target0 { return float4(1.0, 0.0, 1.0, 1.0); }
"#;

    let (ps_sidx, _) = compile_hlsl_stage(
        "ms_sidx",
        ps_sample_idx,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_sidx_arr, _) = compile_hlsl_stage(
        "ms_sidx_arr",
        ps_sample_idx_arr,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_cov_g, ps_cov_g_binds) = compile_hlsl_stage(
        "cov_g",
        ps_cov_green,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_cov_b, _) = compile_hlsl_stage(
        "cov_b",
        ps_cov_blue,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_read, cs_binds) = compile_hlsl_stage("ms_read", cs_msaa_read, "main", "cs_6_6", 0);

    let (vs_d, _) = compile_hlsl_stage("vs_d", vs_depth, "main", "vs_5_0", 0);
    let (ps_dgef, _) = compile_hlsl_stage(
        "ps_dgef",
        ps_dge_fail,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_dgep, _) = compile_hlsl_stage(
        "ps_dgep",
        ps_dge_pass,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_dlef, _) = compile_hlsl_stage(
        "ps_dlef",
        ps_dle_fail,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_dlep, _) = compile_hlsl_stage(
        "ps_dlep",
        ps_dle_pass,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_pc, _) = compile_hlsl_stage(
        "ps_pc",
        ps_probe_cyan,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_pm, _) = compile_hlsl_stage(
        "ps_pm",
        ps_probe_mag,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let make_msaa_pso = |id: u64, ps: Vec<u32>, binds: Vec<D3d12ExecShaderBindingSpec>| {
        let mut p = make_gfx_pso(id, vs_spv.clone(), ps, binds, DXGI_FORMAT_R8G8B8A8_UNORM);
        p.sample_count = 4;
        p
    };
    let make_depth_pso = |id: u64, ps: Vec<u32>, depth_write: bool| {
        let mut p = make_gfx_pso(id, vs_d.clone(), ps, Vec::new(), DXGI_FORMAT_R8G8B8A8_UNORM);
        p.dsv_format = DXGI_FORMAT_D32_FLOAT;
        p.depth_enable = true;
        p.depth_write = depth_write;
        p.depth_func = D3D12_CMP_LESS;
        p.vs_inputs = vec![("POSITION".to_string(), 0, 0)];
        p.input_elements = vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }];
        p
    };

    let gfx_psos = vec![
        make_msaa_pso(1, ps_sidx, Vec::new()),
        make_msaa_pso(2, ps_sidx_arr, Vec::new()),
        make_msaa_pso(3, ps_cov_g, convert_bindings(&ps_cov_g_binds)),
        make_msaa_pso(4, ps_cov_b, Vec::new()),
        make_depth_pso(10, ps_dgef, true),
        make_depth_pso(11, ps_dgep, true),
        make_depth_pso(12, ps_dlef, true),
        make_depth_pso(13, ps_dlep, true),
        make_depth_pso(14, ps_pc, false),
        make_depth_pso(15, ps_pm, false),
    ];
    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: 20,
        cs_spirv: cs_read,
        bindings: convert_bindings(&cs_binds),
    }];

    // Fullscreen triangle at fixed NDC z (5 vertices slots stacked by z).
    let make_tri = |z: f32| -> [f32; 9] { [-1.0, -1.0, z, 3.0, -1.0, z, -1.0, 3.0, z] };
    let z_vals = [0.3f32, 0.2, 0.6, 0.5, 0.20, 0.30, 0.35, 0.45];
    let mut vb_bytes = Vec::new();
    for z in z_vals {
        for f in make_tri(z) {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }

    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let resources = vec![
        tex2d_msaa_spec(1, 4, 4, 1, 4, DXGI_FORMAT_R8G8B8A8_UNORM), // gMs2d
        tex2d_msaa_spec(2, 4, 4, 2, 4, DXGI_FORMAT_R8G8B8A8_UNORM), // gMsArr
        tex2d_msaa_spec(3, 4, 4, 1, 4, DXGI_FORMAT_R8G8B8A8_UNORM), // gMsCov
        buf_spec(4, 16, false, false),                              // gCov UAV
        buf_spec(5, 16, false, true),                               // gCov RB
        buf_spec(6, 128, false, false),                             // gOut UAV
        buf_spec(7, 128, false, true),                              // gOut RB
        tex2d_spec(10, 4, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true), // depth color RT
        tex2d_spec(11, 4, 4, 1, DXGI_FORMAT_D32_FLOAT, true, false), // depth DSV
        buf_spec(12, (row_pitch * 4) as u64, false, true),          // depth color RB
        buf_spec(13, vb_bytes.len() as u64, true, false),           // VB
    ];

    let cov_u0 = find_binding(&ps_cov_g_binds, DxbcBindingKind::StructuredUav, 0);
    let cs_t0 = find_binding(&cs_binds, DxbcBindingKind::TextureSrv, 0);
    let cs_t1 = find_binding(&cs_binds, DxbcBindingKind::TextureSrv, 1);
    let cs_t2 = find_binding(&cs_binds, DxbcBindingKind::TextureSrv, 2);
    let cs_u0 = find_binding(&cs_binds, DxbcBindingKind::StructuredUav, 0);

    let cmds = vec![
        // 1. Render MSAA 2D
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 2. Render MSAA 2DArray slice 1
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 2,
                mip_slice: 0,
                first_array_slice: 1,
                array_size: 1,
            }],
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
        // 3. SV_Coverage input + output masking on 4x MSAA RT
        D3d12ExecCommand::FillBuffer {
            dst_id: 4,
            dst_offset: 0,
            num_bytes: 16,
            pattern: 0u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 3,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(3, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 3,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cov_u0,
                kind: 4,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 4,
                    offset: 0,
                    size: 16,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 4,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 5,
            dst_offset: 0,
            src_id: 4,
            src_offset: 0,
            num_bytes: 16,
        },
        // 4. Compute GetDimensions + Load(coord, sample[, constOffset])
        D3d12ExecCommand::Dispatch {
            pso_id: 20,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_t0,
                    kind: 1,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: 1,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_t1,
                    kind: 1,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: 2,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 2,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_t2,
                    kind: 1,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: 3,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_u0,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 6,
                        offset: 0,
                        size: 128,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 7,
            dst_offset: 0,
            src_id: 6,
            src_offset: 0,
            num_bytes: 128,
        },
        // 5. Conservative depth tests on 4 pixels along row 0:
        //    px 0: DGE fail (0.7 vs 0.5) -> stays black
        //    px 1: DGE pass (0.4 vs 0.5) -> green, then probe 0.45 fails (stays green), probe 0.35 passes (cyan)
        //    px 2: DLE fail (0.45 vs 0.4) after DGE pass (0.4) -> stays green
        //    px 3: DLE pass (0.25 vs 0.5) -> blue, then probe 0.30 fails (stays blue), probe 0.20 passes (magenta)
        D3d12ExecCommand::ClearRtv {
            resource_id: 10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 11,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.5,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(10, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(11, 0)),
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(13, 0, 12)],
        },
        // px 0: DGE fail
        D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 10,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // px 1: DGE pass (z=0.4), probe 0.45 (fail), probe 0.35 (pass -> cyan)
        D3d12ExecCommand::SetScissors(vec![[1, 0, 2, 1]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 11,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 3,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 14,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 21, // z = 0.45
            first_instance: 0,
        },
        // px 2: DGE pass (z=0.4), then DLE fail (0.45 vs 0.4 -> stays green)
        D3d12ExecCommand::SetScissors(vec![[2, 0, 3, 1]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 11,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 3,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 12,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // px 3: DLE pass (z=0.25), probe 0.30 (fail), probe 0.20 (pass -> magenta)
        D3d12ExecCommand::SetScissors(vec![[3, 0, 4, 1]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 13,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 9,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 14,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 15, // z = 0.30
            first_instance: 0,
        },
        // Also verify pixel (1,1) = DGE(0.4) then probe 0.35 passes -> cyan,
        // and pixel (3,1) = DLE(0.25) then probe 0.20 passes -> magenta.
        D3d12ExecCommand::SetScissors(vec![[1, 1, 2, 2]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 11,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 3,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 14,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 18, // z = 0.35
            first_instance: 0,
        },
        D3d12ExecCommand::SetScissors(vec![[3, 1, 4, 2]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 13,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 9,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 15,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 12, // z = 0.20
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 12,
            dst_offset: 0,
            row_pitch,
            width: 4,
            height: 4,
            src_tex_id: 10,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[(13, &vb_bytes)],
            &[(5, 16), (7, 128), (12, (row_pitch * 4) as usize)],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry447 msaa/coverage/depth batch");

    let cov_words = read_u32_vec(find_rb(&out.readback_buffers, 5));
    let cov_union_00 = cov_words[0];
    let cov_union_10 = cov_words[1];
    assert_eq!(
        cov_union_00, 0xF,
        "SV_Coverage input union at (0,0) on 4x MSAA must be 0xF, got 0x{cov_union_00:x}"
    );
    assert_eq!(
        cov_union_10, 0xF,
        "SV_Coverage input union at (1,0) on 4x MSAA must be 0xF, got 0x{cov_union_10:x}"
    );
    let w = read_u32_vec(find_rb(&out.readback_buffers, 7));
    assert_eq!(&w[0..3], &[4, 4, 4], "Texture2DMS GetDimensions mismatch");
    assert_eq!(
        &w[3..7],
        &[4, 4, 2, 4],
        "Texture2DMSArray GetDimensions mismatch"
    );

    let unpack = |v: u32| -> [u8; 4] { v.to_le_bytes() };
    let exp_ms2d_0 = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let exp_ms2d_2 = [
        [255, 128, 0, 255],
        [128, 255, 0, 255],
        [0, 128, 255, 255],
        [255, 255, 128, 255],
    ];
    let exp_arr_1 = [
        [51, 102, 153, 255],
        [204, 51, 102, 255],
        [102, 204, 51, 255],
        [153, 153, 204, 255],
    ];
    let exp_cov = [
        [0, 255, 0, 255],
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
    ];

    for s in 0..4 {
        assert_eq!(
            unpack(w[8 + s]),
            exp_ms2d_0[s],
            "gMs2d(0,0) sample {s} mismatch"
        );
        let got_off = unpack(w[12 + s]);
        for c in 0..4 {
            assert!(
                got_off[c].abs_diff(exp_ms2d_2[s][c]) <= 1,
                "gMs2d(1,0)+offset(1,0) sample {s} mismatch: got={got_off:?} exp={:?}",
                exp_ms2d_2[s]
            );
        }
        let got_arr = unpack(w[16 + s]);
        for c in 0..4 {
            assert!(
                got_arr[c].abs_diff(exp_arr_1[s][c]) <= 1,
                "gMsArr(0,0,1) sample {s} mismatch: got={got_arr:?} exp={:?}",
                exp_arr_1[s]
            );
        }
        assert_eq!(unpack(w[20 + s]), exp_cov[s], "gMsCov sample {s} mismatch");
    }
    let got_arr_off = unpack(w[24]);
    for c in 0..4 {
        assert!(
            got_arr_off[c].abs_diff(exp_arr_1[2][c]) <= 1,
            "gMsArr(0,0,1)+offset(1,0) sample 2 mismatch: got={got_arr_off:?} exp={:?}",
            exp_arr_1[2]
        );
    }

    let d_rb = find_rb(&out.readback_buffers, 12);
    let p = row_pitch as usize;
    assert_eq!(
        read_rgba8(d_rb, p, 0, 0),
        [0, 0, 0, 255],
        "DGE fail (0.7 vs 0.5) must stay black"
    );
    assert_eq!(
        read_rgba8(d_rb, p, 1, 0),
        [0, 255, 0, 255],
        "DGE pass (0.4) must reject 0.45 probe"
    );
    assert_eq!(
        read_rgba8(d_rb, p, 1, 1),
        [0, 255, 255, 255],
        "DGE pass (0.4) must accept 0.35 probe"
    );
    assert_eq!(
        read_rgba8(d_rb, p, 2, 0),
        [0, 255, 0, 255],
        "DLE fail (0.45 vs 0.4) must stay green"
    );
    assert_eq!(
        read_rgba8(d_rb, p, 3, 0),
        [0, 0, 255, 255],
        "DLE pass (0.25) must reject 0.30 probe"
    );
    assert_eq!(
        read_rgba8(d_rb, p, 3, 1),
        [255, 0, 255, 255],
        "DLE pass (0.25) must accept 0.20 probe"
    );
}

#[test]
fn entry447_multimip_render_enhanced_barrier_compute_downsample_sample_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("multimip_chain") else {
        return;
    };

    // Graphics render mip 0 (16x16) with 4 distinct quadrant colors:
    //   TL: (240, 20, 40, 255)   TR: (20, 220, 60, 255)
    //   BL: (40, 80, 240, 255)   BR: (200, 180, 20, 255)
    let ps_mip0 = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    bool right = pos.x >= 8.0;
    bool bottom = pos.y >= 8.0;
    if (!right && !bottom) return float4(240.0 / 255.0, 20.0 / 255.0, 40.0 / 255.0, 1.0);
    if (right && !bottom)  return float4(20.0 / 255.0, 220.0 / 255.0, 60.0 / 255.0, 1.0);
    if (!right && bottom)  return float4(40.0 / 255.0, 80.0 / 255.0, 240.0 / 255.0, 1.0);
    return float4(200.0 / 255.0, 180.0 / 255.0, 20.0 / 255.0, 1.0);
}
"#;

    // 2x2 box-filter compute downsample
    let cs_down = r#"
Texture2D<float4> gSrc : register(t0);
RWTexture2D<float4> gDst : register(u0);

[numthreads(2, 2, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w = 0, h = 0;
    gDst.GetDimensions(w, h);
    if (tid.x >= w || tid.y >= h) return;
    int2 b = int2(tid.xy * 2);
    float4 c = 0.25 * (
        gSrc.Load(int3(b + int2(0, 0), 0)) +
        gSrc.Load(int3(b + int2(1, 0), 0)) +
        gSrc.Load(int3(b + int2(0, 1), 0)) +
        gSrc.Load(int3(b + int2(1, 1), 0))
    );
    gDst[tid.xy] = c;
}
"#;

    // Graphics sample full 4-mip chain using SampleLevel (row 0) and SampleGrad (row 1)
    let ps_sample_mips = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSmp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint mip = min(uint(pos.x), 3u);
    uint mode = uint(pos.y);
    float2 uv = float2(0.25, 0.25);
    if (mode == 0) {
        return gTex.SampleLevel(gSmp, uv, float(mip));
    }
    float grad = exp2(float(mip)) / 16.0;
    return gTex.SampleGrad(gSmp, uv, float2(grad, 0.0), float2(0.0, grad));
}
"#;

    let (vs_spv, _) = compile_hlsl_stage("mip_vs", FULLSCREEN_TRI_VS, "main", "vs_5_0", 0);
    let (ps0_spv, _) = compile_hlsl_stage(
        "mip_ps0",
        ps_mip0,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_binds) = compile_hlsl_stage("mip_cs", cs_down, "main", "cs_6_6", 0);
    let (ps_samp_spv, ps_samp_binds) = compile_hlsl_stage(
        "mip_samp",
        ps_sample_mips,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_t0 = find_binding(&cs_binds, DxbcBindingKind::TextureSrv, 0);
    let cs_u0 = find_binding(&cs_binds, DxbcBindingKind::StorageImage, 0);
    let ps_t0 = find_binding(&ps_samp_binds, DxbcBindingKind::TextureSrv, 0);
    let ps_s0 = find_binding(&ps_samp_binds, DxbcBindingKind::Sampler, 0);

    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let resources = vec![
        tex2d_spec(1, 16, 16, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, true), // 4-mip tex
        tex2d_spec(2, 4, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),   // sample readback RT
        buf_spec(3, (row_pitch * 2) as u64, false, true),                  // sample RB
        buf_spec(4, (row_pitch * 2) as u64, false, true),                  // mip 3 direct RB
    ];
    let gfx_psos = vec![
        make_gfx_pso(
            1,
            vs_spv.clone(),
            ps0_spv,
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_gfx_pso(
            2,
            vs_spv,
            ps_samp_spv,
            convert_bindings(&ps_samp_binds),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];
    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: 10,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_binds),
    }];

    let tex_barrier =
        |mip: u32, sync_b: u32, sync_a: u32, acc_b: u32, acc_a: u32, lay_b: u32, lay_a: u32| {
            D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                sync_before: sync_b,
                sync_after: sync_a,
                access_before: acc_b,
                access_after: acc_a,
                layout_before: lay_b,
                layout_after: lay_a,
                resource_id: 1,
                subresources: [mip, 1, 0, 1, 0, 1],
                flags: 0,
            })
        };

    let mut cmds = vec![
        // 1. Graphics render mip 0
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];

    // 2. Per-mip EnhancedBarriers + Compute downsample mip 0 -> 1 -> 2 -> 3
    for (src_mip, groups) in [(0u32, 4u32), (1, 2), (2, 1)] {
        let dst_mip = src_mip + 1;
        if src_mip == 0 {
            cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
                tex_barrier(
                    0,
                    D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                    D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
                    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                ),
                tex_barrier(
                    1,
                    D3D12_BARRIER_SYNC_NONE.0,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                    0,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                    D3D12_BARRIER_LAYOUT_UNDEFINED.0,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                ),
            ]));
        } else {
            cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
                tex_barrier(
                    src_mip,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                ),
                tex_barrier(
                    dst_mip,
                    D3D12_BARRIER_SYNC_NONE.0,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                    0,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                    D3D12_BARRIER_LAYOUT_UNDEFINED.0,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                ),
            ]));
        }
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 10,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_t0,
                    kind: 1,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: 1,
                        most_detailed_mip: src_mip,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_u0,
                    kind: 10,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: 1,
                        mip_slice: dst_mip,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: groups,
            y: groups,
            z: 1,
        });
    }

    // Transition mip 3 UAV -> SRV and sync full chain for pixel shading
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![tex_barrier(
        3,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
        D3D12_BARRIER_SYNC_PIXEL_SHADING.0,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
    )]));
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
            sync_before: D3D12_BARRIER_SYNC_ALL.0,
            sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING.0,
            access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
            layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
            layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
            resource_id: 1,
            subresources: [0, 3, 0, 1, 0, 1],
            flags: 0,
        }),
    ]));

    // 3. Graphics sample full 4-mip chain with SampleLevel and SampleGrad
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 4.0, 2.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 2]]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 2,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: ps_t0,
                kind: 1,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: 1,
                    most_detailed_mip: 0,
                    mip_levels: 4,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_s0,
                kind: 3,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: point_clamp_sampler(),
            },
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: 3,
        dst_offset: 0,
        row_pitch,
        width: 4,
        height: 2,
        src_tex_id: 2,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: 4,
        dst_offset: 0,
        row_pitch,
        width: 2,
        height: 2,
        src_tex_id: 1,
        src_mip: 3,
        src_array_slice: 0,
    });

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[(3, (row_pitch * 2) as usize), (4, (row_pitch * 2) as usize)],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry447 multimip batch");

    let exp_tl = [240u8, 20, 40, 255];
    let exp_tr = [20u8, 220, 60, 255];
    let exp_bl = [40u8, 80, 240, 255];
    let exp_br = [200u8, 180, 20, 255];

    let rb_samp = find_rb(&out.readback_buffers, 3);
    let p = row_pitch as usize;
    for mip in 0..4usize {
        let lvl = read_rgba8(rb_samp, p, mip, 0);
        let grd = read_rgba8(rb_samp, p, mip, 1);
        for c in 0..4 {
            assert!(
                lvl[c].abs_diff(exp_tl[c]) <= 2,
                "SampleLevel mip {mip} mismatch: got={lvl:?} exp={exp_tl:?}"
            );
            assert!(
                grd[c].abs_diff(exp_tl[c]) <= 2,
                "SampleGrad mip {mip} mismatch: got={grd:?} exp={exp_tl:?}"
            );
        }
    }

    let rb_mip3 = find_rb(&out.readback_buffers, 4);
    for (x, y, exp) in [
        (0, 0, exp_tl),
        (1, 0, exp_tr),
        (0, 1, exp_bl),
        (1, 1, exp_br),
    ] {
        let got = read_rgba8(rb_mip3, p, x, y);
        for c in 0..4 {
            assert!(
                got[c].abs_diff(exp[c]) <= 2,
                "mip 3 ({x},{y}) mismatch: got={got:?} exp={exp:?}"
            );
        }
    }
}

#[test]
fn entry447_queryheap_64bit_nonzero_offsets_single_buffer_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("queryheap_64bit") else {
        return;
    };

    let ts_bits = env
        .exec
        .queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    let ts_freq = env.exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    let has_stats = env.supports_pipeline_stats;

    const QH_OCC: u64 = 44701;
    const QH_TS: u64 = 44702;
    const QH_STATS: u64 = 44703;
    env.exec
        .create_query_heap(QH_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create occlusion query heap");
    if ts_bits > 0 {
        env.exec
            .create_query_heap(QH_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 3)
            .expect("create timestamp query heap");
    }
    if has_stats {
        env.exec
            .create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
            .expect("create pipeline statistics query heap");
    }

    let vs_src = r#"
float4 main(float3 pos : POSITION) : SV_Position {
    return float4(pos, 1.0);
}
"#;
    let (vs_spv, _) = compile_hlsl_stage("qh_vs", vs_src, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_stage(
        "qh_ps",
        SOLID_GREEN_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut gfx_pso = make_gfx_pso(1, vs_spv, ps_spv, Vec::new(), DXGI_FORMAT_R8G8B8A8_UNORM);
    gfx_pso.dsv_format = DXGI_FORMAT_D32_FLOAT;
    gfx_pso.depth_enable = true;
    gfx_pso.depth_write = true;
    gfx_pso.depth_func = D3D12_CMP_LESS;
    gfx_pso.vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    gfx_pso.input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    // Left-half quad (8x16 = 128 pixels) at z=0.2 (passes DSV clear 0.5)
    // and fullscreen quad at z=0.9 (occluded against DSV clear 0.5).
    let verts: [f32; 36] = [
        -1.0, -1.0, 0.2, 0.0, -1.0, 0.2, -1.0, 1.0, 0.2, 0.0, -1.0, 0.2, 0.0, 1.0, 0.2, -1.0, 1.0,
        0.2, -1.0, -1.0, 0.9, 1.0, -1.0, 0.9, -1.0, 1.0, 0.9, 1.0, -1.0, 0.9, 1.0, 1.0, 0.9, -1.0,
        1.0, 0.9,
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    const RB_BYTES: usize = 512;
    const OFF_OCC: u64 = 16; // [16..32)
    const OFF_BIN: u64 = 48; // [48..64)
    const OFF_TS: u64 = 80; // [80..104)
    const OFF_STATS: u64 = 128; // [128..304)
    const SENTINEL: u8 = 0xA5;

    let resources = vec![
        tex2d_spec(1, 16, 16, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2d_spec(2, 16, 16, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        buf_spec(3, vb_bytes.len() as u64, true, false),
        buf_spec(4, RB_BYTES as u64, false, true), // single resolved readback buffer
    ];

    let mut cmds = vec![
        D3d12ExecCommand::FillBuffer {
            dst_id: 4,
            dst_offset: 0,
            num_bytes: RB_BYTES as u64,
            pattern: [SENTINEL; 4].to_vec(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.5,
            stencil: 0,
            rects: Vec::new(),
        },
    ];
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
        dsv: Some(D3d12ExecRenderTarget::mip(2, 0)),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 16.0, 16.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]));
    cmds.push(D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(3, 0, 12)],
    });

    // Visible draw (slot 0 OCC + slot 0 STATS)
    if has_stats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 0,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 0,
    });
    if has_stats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }

    // Occluded draw (slot 1 OCC + slot 1 STATS)
    if has_stats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        });
    }
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 1,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 6,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 1,
    });
    if has_stats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        });
    }

    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        });
    }

    // Binary occlusion visible (slot 2) and occluded (slot 3) on fresh depth=0.5.
    cmds.push(D3d12ExecCommand::ClearDsv {
        resource_id: 2,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: 1,
        depth: 0.5,
        stencil: 0,
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
        dsv: Some(D3d12ExecRenderTarget::mip(2, 0)),
    });
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        index: 2,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        index: 2,
    });
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        index: 3,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 6,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        index: 3,
    });

    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 2,
        });
    }

    // Resolve all 4 query types into buffer 4 at non-zero, non-overlapping offsets.
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        start_index: 0,
        num_queries: 2,
        dst_res_id: 4,
        aligned_dst_offset: OFF_OCC,
    });
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        start_index: 2,
        num_queries: 2,
        dst_res_id: 4,
        aligned_dst_offset: OFF_BIN,
    });
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 3,
            dst_res_id: 4,
            aligned_dst_offset: OFF_TS,
        });
    }
    if has_stats {
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 2,
            dst_res_id: 4,
            aligned_dst_offset: OFF_STATS,
        });
    }

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[(3, &vb_bytes)],
            &[(4, RB_BYTES)],
            &[gfx_pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry447 queryheap batch");

    let rb = find_rb(&out.readback_buffers, 4);
    let check_sentinel = |label: &str, start: usize, end: usize| {
        assert!(
            rb[start..end].iter().all(|&b| b == SENTINEL),
            "{label} [{start}..{end}) overwritten: {:?}",
            &rb[start..end]
        );
    };
    let read_u64 = |off: usize| u64::from_le_bytes(rb[off..off + 8].try_into().unwrap());

    check_sentinel("prefix", 0, OFF_OCC as usize);
    check_sentinel("gap_occ_bin", (OFF_OCC + 16) as usize, OFF_BIN as usize);
    check_sentinel("gap_bin_ts", (OFF_BIN + 16) as usize, OFF_TS as usize);
    check_sentinel("gap_ts_stats", (OFF_TS + 24) as usize, OFF_STATS as usize);
    check_sentinel(
        "suffix",
        (OFF_STATS + 2 * D3D12_PIPELINE_STATISTICS_STRIDE_BYTES) as usize,
        RB_BYTES,
    );

    let occ_vis = read_u64(OFF_OCC as usize);
    let occ_hid = read_u64(OFF_OCC as usize + 8);
    let bin_vis = read_u64(OFF_BIN as usize);
    let bin_hid = read_u64(OFF_BIN as usize + 8);

    assert_eq!(
        occ_vis, 128,
        "expected visible occlusion=128, got {occ_vis}"
    );
    assert_eq!(occ_hid, 0, "expected occluded occlusion=0, got {occ_hid}");
    assert!(
        bin_vis > 0,
        "expected visible binary occlusion > 0, got {bin_vis}"
    );
    assert_eq!(
        bin_hid, 0,
        "expected occluded binary occlusion=0, got {bin_hid}"
    );

    if ts_bits > 0 {
        let t0 = read_u64(OFF_TS as usize);
        let t1 = read_u64(OFF_TS as usize + 8);
        let t2 = read_u64(OFF_TS as usize + 16);
        assert!(
            t1 >= t0 && t2 >= t1 && t2 > t0,
            "timestamps not monotonic/nonzero: t0={t0} t1={t1} t2={t2}"
        );
        let ms = ticks_to_ms(t0, t2, ts_freq, ts_bits);
        assert!(ms.is_finite() && ms > 0.0, "invalid elapsed ms={ms}");
        let ts_resolved = out
            .resolved_queries
            .iter()
            .find(|rq| rq.dst_res_id == 4 && rq.aligned_dst_offset == OFF_TS)
            .expect("missing resolved timestamp entry at OFF_TS");
        assert_eq!(ts_resolved.timestamps, vec![t0, t1, t2]);
        eprintln!(
            "[entry447::queryheap_64bit] adapter={} ts_bits={ts_bits} t=[{t0},{t1},{t2}] elapsed={ms:.6}ms",
            env.info.device_name
        );
    } else {
        check_sentinel("ts_unused", OFF_TS as usize, (OFF_TS + 24) as usize);
    }

    if has_stats {
        let read_stats = |slot: usize| -> [u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT] {
            let base = OFF_STATS as usize + slot * D3D12_PIPELINE_STATISTICS_STRIDE_BYTES as usize;
            let mut s = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
            for (i, dst) in s.iter_mut().enumerate() {
                *dst = read_u64(base + i * 8);
            }
            s
        };
        let s_vis = read_stats(0);
        let s_hid = read_stats(1);
        assert_eq!(s_vis[0], 6, "vis IAVertices mismatch: {s_vis:?}");
        assert_eq!(s_vis[1], 2, "vis IAPrimitives mismatch: {s_vis:?}");
        assert_eq!(s_vis[2], 6, "vis VSInvocations mismatch: {s_vis:?}");
        assert!(s_vis[7] >= 128, "vis PSInvocations < 128: {s_vis:?}");
        assert_eq!(s_hid[0], 6, "hid IAVertices mismatch: {s_hid:?}");
        assert_eq!(s_hid[1], 2, "hid IAPrimitives mismatch: {s_hid:?}");
        assert_eq!(s_hid[2], 6, "hid VSInvocations mismatch: {s_hid:?}");
        eprintln!("[entry447::queryheap_64bit] stats_vis={s_vis:?} stats_hid={s_hid:?}");
    } else {
        check_sentinel(
            "stats_unused",
            OFF_STATS as usize,
            (OFF_STATS + 2 * D3D12_PIPELINE_STATISTICS_STRIDE_BYTES) as usize,
        );
    }
}
