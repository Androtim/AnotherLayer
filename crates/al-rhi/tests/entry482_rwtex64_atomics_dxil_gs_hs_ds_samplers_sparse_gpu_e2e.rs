//! Entry #482: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. SM 6.6 64-bit `RWTexture1D`/`RWTexture2D`/`RWTexture3D` integer atomics
//!    (`InterlockedAdd`, `InterlockedMin`, `InterlockedMax`, `InterlockedAnd`, `InterlockedOr`,
//!    `InterlockedXor`, `InterlockedExchange`, `InterlockedCompareExchange`) with values above
//!    2^32, verifying exact 64-bit original return values and final texel readbacks via
//!    `VK_EXT_shader_image_atomic_int64` (`VK_FORMAT_R64_UINT`).
//! 2. Binary DXIL `gs_6_5` (instanced geometry shader with `SV_GSInstanceID`, `SV_PrimitiveID`,
//!    dynamic `loadInput`, `emitStream`/`cutStream`, and branching) plus binary DXIL
//!    `hs_6_5` + `ds_6_5` tessellation (dynamic-row `SV_TessFactor`/`SV_InsideTessFactor`,
//!    multi-row patch constants, Hull-stage `loadPatchConstant`) executed live on GPU.
//! 3. Static and dynamic sampler descriptors across border colors (`TRANSPARENT_BLACK`,
//!    `OPAQUE_BLACK`, `OPAQUE_WHITE`), anisotropic filtering (`1..=16`), address modes
//!    (`WRAP`, `MIRROR`, `CLAMP`), and comparison samplers (`LESS`, `EQUAL`, `GREATER`) in
//!    both `ps_6_6` and `cs_6_6`.
//! 4. Sparse buffer, sparse `Texture2DArray`, and sparse `Texture3D` tile binding,
//!    `CheckAccessFullyMapped` residency readout, and live tile unmap -> remap -> re-sample
//!    in place without recreating the resource.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12ExecTileCoordinate, D3d12ExecTileRange, D3d12ExecTileRangeFlag,
    D3d12ExecTileRegion, D3d12VkExecutor, D3D12_STANDARD_TILE_SIZE_BYTES, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, parse_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{lower_dxil_container_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::tessellation::validate_tessellation_spirv;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

// DXGI formats
const DXGI_FORMAT_R32G32_UINT: u32 = 17;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

// D3D12 resource dimensions
const D3D12_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D12_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

// D3D12 UAV view dimensions
const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

// D3D12 pipeline / sampler / topology constants
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_EQUAL: u32 = 3;
const D3D12_CMP_GREATER: u32 = 5;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;
const D3D12_FILTER_CMP_MIN_MAG_MIP_POINT: u32 = 0x80;
const D3D12_ADDR_WRAP: u32 = 1;
const D3D12_ADDR_MIRROR: u32 = 2;
const D3D12_ADDR_CLAMP: u32 = 3;
const D3D12_ADDR_BORDER: u32 = 4;
const VK_BORDER_TRANSPARENT_BLACK: u32 = 0;
const VK_BORDER_OPAQUE_BLACK: u32 = 2;
const VK_BORDER_OPAQUE_WHITE: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST: u32 = 35;

// Vulkan shader stage bits
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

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
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_LOAD_INPUT: i64 = 4;
const DXOP_STORE_OUTPUT: i64 = 5;
const DXOP_EMIT_STREAM: i64 = 97;
const DXOP_CUT_STREAM: i64 = 98;
const DXOP_GS_INSTANCE_ID: i64 = 100;
const DXOP_OUTPUT_CONTROL_POINT_ID: i64 = 107;
const DXOP_LOAD_OUTPUT_CONTROL_POINT: i64 = 103;
const DXOP_LOAD_PATCH_CONSTANT: i64 = 104;
const DXOP_DOMAIN_LOCATION: i64 = 105;
const DXOP_STORE_PATCH_CONSTANT: i64 = 106;
const DXOP_PRIMITIVE_ID: i64 = 108;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "al_entry482_{label}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_img_i64_atomics: bool,
    supports_sparse_binding: bool,
    supports_sparse_buf: bool,
    supports_sparse_img2d: bool,
    supports_sparse_img3d: bool,
    supports_residency: bool,
    supports_aniso: bool,
    max_aniso: f32,
    supports_gs: bool,
    supports_tess: bool,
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
            eprintln!("[entry482::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_img_i64_atomics = vk_dev.supports_shader_image_int64_atomics();
    let supports_sparse_binding = vk_dev.supports_sparse_binding();
    let supports_sparse_buf = vk_dev.supports_sparse_residency_buffer();
    let supports_sparse_img2d = vk_dev.supports_sparse_residency_image_2d();
    let supports_sparse_img3d = vk_dev.supports_sparse_residency_image_3d();
    let supports_residency = vk_dev.supports_shader_resource_residency();
    let supports_aniso = vk_dev.supports_sampler_anisotropy();
    let max_aniso = vk_dev.max_sampler_anisotropy();
    let supports_gs = vk_dev.supports_geometry_shader();
    let supports_tess = info.tessellation_shader;
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry482::{label}] adapter={} img_i64_atomic={supports_img_i64_atomics} \
         sparse=(bind={supports_sparse_binding} buf={supports_sparse_buf} 2d={supports_sparse_img2d} 3d={supports_sparse_img3d} res={supports_residency}) \
         aniso=({supports_aniso}, max={max_aniso}) gs={supports_gs} tess={supports_tess}",
        info.device_name,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_img_i64_atomics,
        supports_sparse_binding,
        supports_sparse_buf,
        supports_sparse_img2d,
        supports_sparse_img3d,
        supports_residency,
        supports_aniso,
        max_aniso,
        supports_gs,
        supports_tess,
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
    .unwrap_or_else(|e| {
        panic!("[{label}] compile_hlsl_to_spirv({target}::{entry_point}) failed: {e}")
    });
    let raw_words = compiled.spirv.words;
    validate_spirv(&raw_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (mut opt_words, _) = optimize_spirv_with_stats(raw_words)
        .unwrap_or_else(|e| panic!("[{label}] opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv({target}) failed: {e}"));
    let mut out_bindings = compiled.bindings;
    if binding_shift != 0 {
        shift_spirv_bindings(&mut opt_words, binding_shift);
        for b in &mut out_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&opt_words)
            .unwrap_or_else(|e| panic!("[{label}] shifted validate_spirv({target}) failed: {e}"));
    }
    (opt_words, out_bindings)
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    val.div_ceil(align) * align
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
    depth_or_array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count: 1,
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
        depth_func: D3D12_CMP_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc {
            fail_op: D3D12_STENCIL_OP_KEEP,
            depth_fail_op: D3D12_STENCIL_OP_KEEP,
            pass_op: D3D12_STENCIL_OP_KEEP,
            func: D3D12_CMP_ALWAYS,
        },
        back_stencil: D3d12ExecStencilOpDesc {
            fail_op: D3D12_STENCIL_OP_KEEP,
            depth_fail_op: D3D12_STENCIL_OP_KEEP,
            pass_op: D3D12_STENCIL_OP_KEEP,
            func: D3D12_CMP_ALWAYS,
        },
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
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn sbuf_uav_slot(binding: u32, resource_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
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

fn sbuf_srv_slot(binding: u32, resource_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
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

fn uav_img_slot(
    binding: u32,
    resource_id: u64,
    view_dimension: u32,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 10,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn sampler_slot(
    binding: u32,
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: u32,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u,
            address_v,
            address_w,
            mip_lod_bias: 0.0,
            max_anisotropy,
            comparison_func,
            border_color,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

fn find_rb(rbs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    rbs.iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_u64_from_pitch_buf(bytes: &[u8], pitch: usize, x: usize, y: usize) -> u64 {
    let off = y * pitch + x * 8;
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn upload_tex_cmd(
    upload_id: u64,
    tex_id: u64,
    dst_array_slice: u32,
    dst_z: u32,
    width: u32,
    height: u32,
    pitch: u32,
) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: tex_id,
        dst_mip: 0,
        dst_array_slice,
        dst_x: 0,
        dst_y: 0,
        dst_z,
        src_buf_id: upload_id,
        src_offset: 0,
        row_pitch: pitch,
        width,
        height,
        depth: 1,
    }
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (((-v) as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

#[allow(clippy::too_many_arguments)]
fn emit_sig_md(
    w: &mut BitcodeWriter,
    next_md: &mut u64,
    sig_id_val: u64,
    sem_name: &str,
    comp_ty_val: u64,
    sem_kind_val: u64,
    idx_val: u64,
    interp_val: u64,
    rows_val: u64,
    cols_val: u64,
    start_row_val: u64,
    start_col_val: u64,
) -> u64 {
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let s_id = mk_i(w, next_md, sig_id_val);
    let n_id = {
        let id = *next_md;
        write_str_rec(w, 4, METADATA_STRING, sem_name);
        *next_md += 1;
        id + 1
    };
    let ct_id = mk_i(w, next_md, comp_ty_val);
    let sk_id = mk_i(w, next_md, sem_kind_val);
    let idx_node = {
        let id = *next_md;
        let _ = mk_i(w, next_md, idx_val);
        let nid = id + 1;
        let actual = *next_md;
        w.write_unabbrev(4, METADATA_NODE, &[nid]);
        *next_md += 1;
        actual + 1
    };
    let im_id = mk_i(w, next_md, interp_val);
    let r_id = mk_i(w, next_md, rows_val);
    let c_id = mk_i(w, next_md, cols_val);
    let sr_id = mk_i(w, next_md, start_row_val);
    let sc_id = mk_i(w, next_md, start_col_val);
    let elem = *next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            s_id, n_id, ct_id, sk_id, idx_node, im_id, r_id, c_id, sr_id, sc_id, 0,
        ],
    );
    *next_md += 1;
    elem + 1
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt validate failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt validate failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("[{label}] double-opt validate failed: {e}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    opt1
}

// ---------------------------------------------------------------------------
// Test 1: SM 6.6 64-bit RWTexture1D/2D/3D atomics live GPU E2E
// ---------------------------------------------------------------------------
#[test]
fn entry482_rwtex64_int64_image_atomics_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("rwtex64") else {
        return;
    };
    if !env.supports_img_i64_atomics {
        eprintln!(
            "[entry482::rwtex64] SKIP: adapter {} does not advertise VK_EXT_shader_image_atomic_int64",
            env.info.device_name
        );
        return;
    }

    let hlsl = r#"
RWTexture1D<uint64_t> gU1 : register(u0);
RWTexture2D<uint64_t> gU2 : register(u1);
RWTexture3D<uint64_t> gU3 : register(u2);
RWStructuredBuffer<uint> gOut : register(u3);

void StoreU64(uint idx, uint64_t v) {
    gOut[idx * 2u] = (uint)(v & 0xFFFFFFFFul);
    gOut[idx * 2u + 1u] = (uint)(v >> 32u);
}

[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint64_t orig = 0ul;
    InterlockedAdd(gU1[0u], 0x0000000200000020ul, orig);
    StoreU64(0u, orig);
    InterlockedMin(gU1[1u], 0x00000004FFFFFFFFul, orig);
    StoreU64(1u, orig);
    InterlockedMax(gU2[uint2(1u, 2u)], 0x0000000800000001ul, orig);
    StoreU64(2u, orig);
    InterlockedAnd(gU2[uint2(2u, 3u)], 0x0000000A0F0FFFFFul, orig);
    StoreU64(3u, orig);
    InterlockedOr(gU3[uint3(1u, 2u, 3u)], 0x0000000A00330044ul, orig);
    StoreU64(4u, orig);
    InterlockedXor(gU3[uint3(2u, 1u, 0u)], 0x00000006FFFF0F0Ful, orig);
    StoreU64(5u, orig);
    InterlockedExchange(gU2[uint2(0u, 0u)], 0x000000123456789Aul, orig);
    StoreU64(6u, orig);
    InterlockedCompareExchange(gU2[uint2(3u, 3u)], 0x0000000712345678ul, 0x0000000E87654321ul, orig);
    StoreU64(7u, orig);
    InterlockedCompareExchange(gU2[uint2(4u, 3u)], 0x0000000700000000ul, 0x0000000E87654321ul, orig);
    StoreU64(8u, orig);
}
"#;
    let (cs_spv, cs_b) = compile_hlsl_stage("e482_rwtex64_cs", hlsl, "CSMain", "cs_6_6", 0);
    let b_u1 = find_binding(&cs_b, DxbcBindingKind::StorageImage, 0);
    let b_u2 = find_binding(&cs_b, DxbcBindingKind::StorageImage, 1);
    let b_u3 = find_binding(&cs_b, DxbcBindingKind::StorageImage, 2);
    let b_out = find_binding(&cs_b, DxbcBindingKind::StructuredUav, 3);

    let pitch_1d = align_up_u32(16 * 8, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let pitch_2d = align_up_u32(8 * 8, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let pitch_3d = align_up_u32(4 * 8, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

    let init_u1_0: u64 = 0x0000_0003_FFFF_FFF0;
    let init_u1_1: u64 = 0x0000_0009_0000_0001;
    let init_u2_max: u64 = 0x0000_0002_FFFF_FFFF;
    let init_u2_and: u64 = 0x0000_000F_ABCD_1234;
    let init_u2_xchg: u64 = 0x0000_0001_2345_6789;
    let init_u2_ce_hit: u64 = 0x0000_0007_1234_5678;
    let init_u2_ce_miss: u64 = 0x0000_0007_1234_5678;
    let init_u3_or: u64 = 0x0000_0005_1100_2200;
    let init_u3_xor: u64 = 0x0000_000C_AAAA_5555;

    let mut u1_bytes = vec![0u8; pitch_1d as usize];
    u1_bytes[0..8].copy_from_slice(&init_u1_0.to_le_bytes());
    u1_bytes[8..16].copy_from_slice(&init_u1_1.to_le_bytes());

    let mut u2_bytes = vec![0u8; (pitch_2d * 8) as usize];
    let put_u2 = |buf: &mut [u8], x: usize, y: usize, v: u64| {
        let off = y * pitch_2d as usize + x * 8;
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    put_u2(&mut u2_bytes, 1, 2, init_u2_max);
    put_u2(&mut u2_bytes, 2, 3, init_u2_and);
    put_u2(&mut u2_bytes, 0, 0, init_u2_xchg);
    put_u2(&mut u2_bytes, 3, 3, init_u2_ce_hit);
    put_u2(&mut u2_bytes, 4, 3, init_u2_ce_miss);

    let slice_3d_bytes = (pitch_3d * 4) as usize;
    let mut u3_s0 = vec![0u8; slice_3d_bytes];
    let mut u3_s3 = vec![0u8; slice_3d_bytes];
    let off_xor = pitch_3d as usize + 2 * 8;
    u3_s0[off_xor..off_xor + 8].copy_from_slice(&init_u3_xor.to_le_bytes());
    let off_or = 2 * pitch_3d as usize + 8;
    u3_s3[off_or..off_or + 8].copy_from_slice(&init_u3_or.to_le_bytes());

    let out_bytes: u64 = 9 * 8;
    let zero_out = vec![0u8; out_bytes as usize];
    let resources = vec![
        tex_spec(
            1,
            D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            16,
            1,
            1,
            1,
            DXGI_FORMAT_R32G32_UINT,
            false,
        ),
        tex_spec(
            2,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            8,
            8,
            1,
            1,
            DXGI_FORMAT_R32G32_UINT,
            false,
        ),
        tex_spec(
            3,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            4,
            4,
            4,
            1,
            DXGI_FORMAT_R32G32_UINT,
            false,
        ),
        buf_spec(4, out_bytes, false, false),
        buf_spec(10, u1_bytes.len() as u64, true, false),
        buf_spec(11, u2_bytes.len() as u64, true, false),
        buf_spec(12, u3_s0.len() as u64, true, false),
        buf_spec(13, u3_s3.len() as u64, true, false),
        buf_spec(20, out_bytes, false, true),
        buf_spec(21, u1_bytes.len() as u64, false, true),
        buf_spec(22, u2_bytes.len() as u64, false, true),
        buf_spec(23, slice_3d_bytes as u64, false, true),
        buf_spec(24, slice_3d_bytes as u64, false, true),
        // Staging 2D textures to read back slice z=0 and z=3 of the 3D texture
        tex_spec(
            30,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            4,
            4,
            1,
            1,
            DXGI_FORMAT_R32G32_UINT,
            false,
        ),
        tex_spec(
            31,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            4,
            4,
            1,
            1,
            DXGI_FORMAT_R32G32_UINT,
            false,
        ),
    ];
    let uploads: Vec<(u64, &[u8])> = vec![
        (10, &u1_bytes),
        (11, &u2_bytes),
        (12, &u3_s0),
        (13, &u3_s3),
        (4, &zero_out),
    ];
    let cs_psos = vec![D3d12ExecComputePsoSpec {
        id: 100,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    }];
    let commands = vec![
        upload_tex_cmd(10, 1, 0, 0, 16, 1, pitch_1d),
        upload_tex_cmd(11, 2, 0, 0, 8, 8, pitch_2d),
        upload_tex_cmd(12, 3, 0, 0, 4, 4, pitch_3d),
        upload_tex_cmd(13, 3, 0, 3, 4, 4, pitch_3d),
        D3d12ExecCommand::Dispatch {
            pso_id: 100,
            bindings: vec![
                uav_img_slot(
                    b_u1,
                    1,
                    D3D12_UAV_DIMENSION_TEXTURE1D,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                uav_img_slot(
                    b_u2,
                    2,
                    D3D12_UAV_DIMENSION_TEXTURE2D,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                uav_img_slot(
                    b_u3,
                    3,
                    D3D12_UAV_DIMENSION_TEXTURE3D,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                sbuf_uav_slot(b_out, 4, out_bytes, SHADER_STAGE_COMPUTE_BIT),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 20,
            dst_offset: 0,
            src_id: 4,
            src_offset: 0,
            num_bytes: out_bytes,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 21,
            dst_offset: 0,
            row_pitch: pitch_1d,
            width: 16,
            height: 1,
            src_tex_id: 1,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 22,
            dst_offset: 0,
            row_pitch: pitch_2d,
            width: 8,
            height: 8,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 30,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0, 0],
            src_id: 3,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [4, 4, 1],
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 31,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0, 0],
            src_id: 3,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 3],
            extent: [4, 4, 1],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 23,
            dst_offset: 0,
            row_pitch: pitch_3d,
            width: 4,
            height: 4,
            src_tex_id: 30,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 24,
            dst_offset: 0,
            row_pitch: pitch_3d,
            width: 4,
            height: 4,
            src_tex_id: 31,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let readbacks = vec![
        (20, out_bytes as usize),
        (21, pitch_1d as usize),
        (22, (pitch_2d * 8) as usize),
        (23, slice_3d_bytes),
        (24, slice_3d_bytes),
    ];
    let res = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[],
            &cs_psos,
            &commands,
            None,
        )
        .expect("execute rwtex64 atomic batch");
    let out_words = read_u32s(find_rb(&res.readback_buffers, 20));
    let orig =
        |i: usize| -> u64 { u64::from(out_words[i * 2]) | (u64::from(out_words[i * 2 + 1]) << 32) };
    let expected_orig = [
        init_u1_0,
        init_u1_1,
        init_u2_max,
        init_u2_and,
        init_u3_or,
        init_u3_xor,
        init_u2_xchg,
        init_u2_ce_hit,
        init_u2_ce_miss,
    ];
    for (i, &exp) in expected_orig.iter().enumerate() {
        assert_eq!(
            orig(i),
            exp,
            "orig[{i}] mismatch: got=0x{:016x} exp=0x{:016x}",
            orig(i),
            exp
        );
    }

    let rb_u1 = find_rb(&res.readback_buffers, 21);
    let rb_u2 = find_rb(&res.readback_buffers, 22);
    let rb_u3_z0 = find_rb(&res.readback_buffers, 23);
    let rb_u3_z3 = find_rb(&res.readback_buffers, 24);
    let got_add = read_u64_from_pitch_buf(rb_u1, pitch_1d as usize, 0, 0);
    let got_min = read_u64_from_pitch_buf(rb_u1, pitch_1d as usize, 1, 0);
    let got_max = read_u64_from_pitch_buf(rb_u2, pitch_2d as usize, 1, 2);
    let got_and = read_u64_from_pitch_buf(rb_u2, pitch_2d as usize, 2, 3);
    let got_or = read_u64_from_pitch_buf(rb_u3_z3, pitch_3d as usize, 1, 2);
    let got_xor = read_u64_from_pitch_buf(rb_u3_z0, pitch_3d as usize, 2, 1);
    let got_xchg = read_u64_from_pitch_buf(rb_u2, pitch_2d as usize, 0, 0);
    let got_ce_hit = read_u64_from_pitch_buf(rb_u2, pitch_2d as usize, 3, 3);
    let got_ce_miss = read_u64_from_pitch_buf(rb_u2, pitch_2d as usize, 4, 3);

    assert_eq!(got_add, 0x0000_0006_0000_0010, "InterlockedAdd 64-bit");
    assert_eq!(got_min, 0x0000_0004_FFFF_FFFF, "InterlockedMin 64-bit");
    assert_eq!(got_max, 0x0000_0008_0000_0001, "InterlockedMax 64-bit");
    assert_eq!(got_and, 0x0000_000A_0B0D_1234, "InterlockedAnd 64-bit");
    assert_eq!(got_or, 0x0000_000F_1133_2244, "InterlockedOr 64-bit");
    assert_eq!(got_xor, 0x0000_000A_5555_5A5A, "InterlockedXor 64-bit");
    assert_eq!(
        got_xchg, 0x0000_0012_3456_789A,
        "InterlockedExchange 64-bit"
    );
    assert_eq!(
        got_ce_hit, 0x0000_000E_8765_4321,
        "InterlockedCompareExchange hit 64-bit"
    );
    assert_eq!(
        got_ce_miss, 0x0000_0007_1234_5678,
        "InterlockedCompareExchange miss 64-bit"
    );
    eprintln!(
        "[entry482::rwtex64] PASS adapter={} add=0x{got_add:016x} min=0x{got_min:016x} max=0x{got_max:016x} or=0x{got_or:016x} xor=0x{got_xor:016x}",
        env.info.device_name
    );
}

// ---------------------------------------------------------------------------
// Test 2: Binary DXIL gs_6_5 + hs_6_5 + ds_6_5 live GPU E2E
// ---------------------------------------------------------------------------
fn build_dxil_gs65_live_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[10]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2]); // 9
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: gsInstanceID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: primitiveID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 4: storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 5: emitStream
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 6: cutStream

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.gsInstanceID"),
        (2, "dx.op.primitiveID"),
        (3, "dx.op.loadInput.f32"),
        (4, "dx.op.storeOutput.f32"),
        (5, "dx.op.emitStream"),
        (6, "dx.op.cutStream"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let mut ci = Vec::new();
    for v in 0..=9i64 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        ci.push(7 + v as usize);
    }
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "gs");
    next_md += 1;
    let md_maj = mk_i(&mut w, &mut next_md, ci[6] as u64);
    let md_min = mk_i(&mut w, &mut next_md, ci[5] as u64);
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj, md_min]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[5, 0]);
    next_md += 1;

    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        ci[9] as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        ci[9] as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let out_col = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[1] as u64,
        "COLOR",
        ci[9] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[1] as u64,
        ci[0] as u64,
    );
    let md_in = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos]);
    next_md += 1;
    let md_out = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos, out_col]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_in + 1, md_out + 1, 0]);
    next_md += 1;

    let gs_tag = mk_i(&mut w, &mut next_md, ci[1] as u64);
    let gs_in_p = mk_i(&mut w, &mut next_md, ci[3] as u64); // triangles
    let gs_maxv = mk_i(&mut w, &mut next_md, ci[6] as u64);
    let gs_mask = mk_i(&mut w, &mut next_md, ci[1] as u64); // stream 0
    let gs_topo = mk_i(&mut w, &mut next_md, ci[5] as u64); // triangle_strip
    let gs_inst = mk_i(&mut w, &mut next_md, ci[2] as u64); // 2 instances
    let md_gs = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[gs_in_p, gs_maxv, gs_mask, gs_topo, gs_inst],
    );
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[gs_tag, md_gs + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[4]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_gsid = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_GS_INSTANCE_ID)],
    );
    let c_op_pid = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_PRIMITIVE_ID)]);
    let c_op_li = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_LOAD_INPUT)]);
    let c_op_so = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_STORE_OUTPUT)]);
    let c_op_es = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_EMIT_STREAM)]);
    let c_op_cs = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_CUT_STREAM)]);
    let c_i0 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_c0 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_c1 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_c2 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_c3 = 28usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_fn1 = 29usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from((-1.0f32).to_bits())]);
    let c_f0 = 30usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);
    let c_f1 = 31usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    w.end_subblock(4, fcb);

    let mut cur = 32usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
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
        };
    let emit_vtx = |w: &mut BitcodeWriter, cur: &mut usize, pos: [usize; 4], col: [usize; 4]| {
        let cols = [c_c0, c_c1, c_c2, c_c3];
        for i in 0..4 {
            let _ = emit_call(w, cur, false, 4, &[c_op_so, c_i0, c_i0, cols[i], pos[i]]);
        }
        for i in 0..4 {
            let _ = emit_call(w, cur, false, 4, &[c_op_so, c_i1, c_i0, cols[i], col[i]]);
        }
        let _ = emit_call(w, cur, false, 5, &[c_op_es, c_i0]);
    };

    let gsid = emit_call(&mut w, &mut cur, true, 1, &[c_op_gsid]);
    let pid = emit_call(&mut w, &mut cur, true, 2, &[c_op_pid]);
    let vtx_w = emit_call(&mut w, &mut cur, true, 3, &[c_op_li, c_i0, c_i0, c_c3, pid]);
    let cond = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, gsid), rel(cur, c_i0), 32],
    );
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, cond)]);

    let g_col = [c_f0, c_f1, c_f0, vtx_w];
    emit_vtx(&mut w, &mut cur, [c_fn1, c_fn1, c_f0, vtx_w], g_col);
    emit_vtx(&mut w, &mut cur, [c_f0, c_fn1, c_f0, vtx_w], g_col);
    emit_vtx(&mut w, &mut cur, [c_fn1, c_f1, c_f0, vtx_w], g_col);
    emit_vtx(&mut w, &mut cur, [c_f0, c_f1, c_f0, vtx_w], g_col);
    let _ = emit_call(&mut w, &mut cur, false, 6, &[c_op_cs, c_i0]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);

    let b_col = [c_f0, c_f0, c_f1, vtx_w];
    emit_vtx(&mut w, &mut cur, [c_f0, c_fn1, c_f0, vtx_w], b_col);
    emit_vtx(&mut w, &mut cur, [c_f1, c_fn1, c_f0, vtx_w], b_col);
    emit_vtx(&mut w, &mut cur, [c_f0, c_f1, c_f0, vtx_w], b_col);
    emit_vtx(&mut w, &mut cur, [c_f1, c_f1, c_f0, vtx_w], b_col);
    let _ = emit_call(&mut w, &mut cur, false, 6, &[c_op_cs, c_i0]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Geometry, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

fn build_dxil_hs65_live_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 7
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 1: patch_const
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 2: outputControlPointID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 3: primitiveID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 4: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 5: storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 6: loadOutputControlPoint.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 7: storePatchConstant.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 8: loadPatchConstant.f32

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "patch_const"),
        (2, "dx.op.outputControlPointID"),
        (3, "dx.op.primitiveID"),
        (4, "dx.op.loadInput.f32"),
        (5, "dx.op.storeOutput.f32"),
        (6, "dx.op.loadOutputControlPoint.f32"),
        (7, "dx.op.storePatchConstant.f32"),
        (8, "dx.op.loadPatchConstant.f32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let mut ci = Vec::new();
    for v in 0..=6i64 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        ci.push(9 + v as usize);
    }
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 16: f32
    let c_f32_ty = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(25)]); // 17: TessFactor
    let c_tf = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(26)]); // 18: InsideTessFactor
    let c_itf = 18usize;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(64.0f32.to_bits())]); // 19
    let c_max_t = 19usize;
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "hs");
    next_md += 1;
    let md_maj = mk_i(&mut w, &mut next_md, ci[6] as u64);
    let md_min = mk_i(&mut w, &mut next_md, ci[5] as u64);
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj, md_min]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    next_md += 1;

    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        c_f32_ty as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        c_f32_ty as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let pc_outer = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_TessFactor",
        c_f32_ty as u64,
        c_tf as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[3] as u64,
        ci[1] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let pc_inner = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[1] as u64,
        "SV_InsideTessFactor",
        c_f32_ty as u64,
        c_itf as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[1] as u64,
        ci[1] as u64,
        ci[0] as u64,
    );
    let pc_user = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[2] as u64,
        "PATCHDATA",
        c_f32_ty as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[2] as u64,
        ci[4] as u64,
        ci[2] as u64,
        ci[0] as u64,
    );

    let md_in = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos]);
    next_md += 1;
    let md_out = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos]);
    next_md += 1;
    let md_pc = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[pc_outer, pc_inner, pc_user]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_in + 1, md_out + 1, md_pc + 1]);
    next_md += 1;

    let md_pcf_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 1]);
    next_md += 1;
    let hs_tag = mk_i(&mut w, &mut next_md, ci[3] as u64);
    let hs_cp = mk_i(&mut w, &mut next_md, ci[3] as u64);
    let hs_dom = mk_i(&mut w, &mut next_md, ci[2] as u64);
    let hs_part = mk_i(&mut w, &mut next_md, ci[1] as u64);
    let hs_prim = mk_i(&mut w, &mut next_md, ci[3] as u64);
    let md_max_t = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[1, c_max_t as u64]);
    next_md += 1;
    let md_hs = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            md_pcf_fn + 1,
            hs_cp,
            hs_cp,
            hs_dom,
            hs_part,
            hs_prim,
            md_max_t + 1,
        ],
    );
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[hs_tag, md_hs + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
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
        };

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_cpid = 20usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_OUTPUT_CONTROL_POINT_ID)],
    );
    let c_op_li = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_LOAD_INPUT)]);
    let c_op_so = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_STORE_OUTPUT)]);
    let c_i0 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_c0 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_c1 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_c2 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_c3 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    w.end_subblock(4, fcb);

    let mut cur = 28usize;
    let cpid = emit_call(&mut w, &mut cur, true, 2, &[c_op_cpid]);
    for col in [c_c0, c_c1, c_c2, c_c3] {
        let v = emit_call(&mut w, &mut cur, true, 4, &[c_op_li, c_i0, c_i0, col, cpid]);
        let _ = emit_call(&mut w, &mut cur, false, 5, &[c_op_so, c_i0, c_i0, col, v]);
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    let pfb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let pfcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let p_op_pid = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_PRIMITIVE_ID)]);
    let p_op_lcp = 21usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_LOAD_OUTPUT_CONTROL_POINT)],
    );
    let p_op_spc = 22usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_STORE_PATCH_CONSTANT)],
    );
    let p_op_lpc = 23usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_LOAD_PATCH_CONSTANT)],
    );
    let p_i0 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let p_i1 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let p_i2 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let p_c0 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let p_c1 = 28usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let p_f4 = 29usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(4.0f32.to_bits())]);
    let p_fqtr = 30usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]);
    let p_f3q = 31usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.75f32.to_bits())]);
    w.end_subblock(4, pfcb);

    let mut pcur = 32usize;
    let pid = emit_call(&mut w, &mut pcur, true, 3, &[p_op_pid]);
    let dyn_row = pcur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(pcur, pid), rel(pcur, p_i1), 10], // bitwise AND
    );
    pcur += 1;
    let _cp0_w = emit_call(
        &mut w,
        &mut pcur,
        true,
        6,
        &[p_op_lcp, p_i0, p_i0, p_c0, p_i0],
    );
    for r in [p_i0, p_i1, p_i2] {
        let _ = emit_call(
            &mut w,
            &mut pcur,
            false,
            7,
            &[p_op_spc, p_i0, r, p_c0, p_f4],
        );
    }
    let _ = emit_call(
        &mut w,
        &mut pcur,
        false,
        7,
        &[p_op_spc, p_i1, p_i0, p_c0, p_f4],
    );
    let _ = emit_call(
        &mut w,
        &mut pcur,
        false,
        7,
        &[p_op_spc, p_i2, p_i0, p_c0, p_fqtr],
    );
    let _ = emit_call(
        &mut w,
        &mut pcur,
        false,
        7,
        &[p_op_spc, p_i2, p_i1, p_c0, p_f3q],
    );
    let rd_back = emit_call(&mut w, &mut pcur, true, 8, &[p_op_lpc, p_i2, dyn_row, p_c0]);
    let _ = emit_call(
        &mut w,
        &mut pcur,
        false,
        7,
        &[p_op_spc, p_i2, dyn_row, p_c1, rd_back],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, pfb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Hull, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

fn build_dxil_ds65_live_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 3]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 8
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1: domainLocation
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: primitiveID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 4: loadPatchConstant.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 5: storeOutput.f32

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.domainLocation"),
        (2, "dx.op.primitiveID"),
        (3, "dx.op.loadInput.f32"),
        (4, "dx.op.loadPatchConstant.f32"),
        (5, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let mut ci = Vec::new();
    for v in 0..=6i64 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        ci.push(6 + v as usize);
    }
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 13
    let c_f32_ty = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(25)]); // 14
    let c_tf = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(26)]); // 15
    let c_itf = 15usize;
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "ds");
    next_md += 1;
    let md_maj = mk_i(&mut w, &mut next_md, ci[6] as u64);
    let md_min = mk_i(&mut w, &mut next_md, ci[5] as u64);
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj, md_min]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    next_md += 1;

    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        c_f32_ty as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        c_f32_ty as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let out_col = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[1] as u64,
        "COLOR",
        c_f32_ty as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[1] as u64, // Location 1 matches PS COLOR0 (after SV_Position row 0)
        ci[0] as u64,
    );
    let pc_outer = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_TessFactor",
        c_f32_ty as u64,
        c_tf as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[3] as u64,
        ci[1] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let pc_inner = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[1] as u64,
        "SV_InsideTessFactor",
        c_f32_ty as u64,
        c_itf as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[1] as u64,
        ci[1] as u64,
        ci[0] as u64,
    );
    let pc_user = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[2] as u64,
        "PATCHDATA",
        c_f32_ty as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[2] as u64,
        ci[4] as u64,
        ci[2] as u64,
        ci[0] as u64,
    );

    let md_in = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos]);
    next_md += 1;
    let md_out = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos, out_col]);
    next_md += 1;
    let md_pc = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[pc_outer, pc_inner, pc_user]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_in + 1, md_out + 1, md_pc + 1]);
    next_md += 1;

    let ds_tag = mk_i(&mut w, &mut next_md, ci[4] as u64);
    let ds_dom = mk_i(&mut w, &mut next_md, ci[2] as u64);
    let ds_cp = mk_i(&mut w, &mut next_md, ci[3] as u64);
    let md_ds = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[ds_dom, ds_cp]);
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[ds_tag, md_ds + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_dl = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_DOMAIN_LOCATION)],
    );
    let c_op_pid = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_PRIMITIVE_ID)]);
    let c_op_li = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_LOAD_INPUT)]);
    let c_op_lpc = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_LOAD_PATCH_CONSTANT)],
    );
    let c_op_so = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_STORE_OUTPUT)]);
    let c_i0 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i2 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_c0 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_c1 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_c2 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_c3 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_f1 = 28usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    let c_feighth = 29usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.125f32.to_bits())]);
    w.end_subblock(4, fcb);

    let mut cur = 30usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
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
        };

    let bu = emit_call(&mut w, &mut cur, true, 1, &[c_op_dl, c_c0]);
    let bv = emit_call(&mut w, &mut cur, true, 1, &[c_op_dl, c_c1]);
    let bw = emit_call(&mut w, &mut cur, true, 1, &[c_op_dl, c_c2]);
    let pid = emit_call(&mut w, &mut cur, true, 2, &[c_op_pid]);
    let dyn_row = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, pid), rel(cur, c_i1), 10],
    ); // bitwise AND
    cur += 1;

    for col in [c_c0, c_c1, c_c2, c_c3] {
        let p0 = emit_call(&mut w, &mut cur, true, 3, &[c_op_li, c_i0, c_i0, col, c_i0]);
        let p1 = emit_call(&mut w, &mut cur, true, 3, &[c_op_li, c_i0, c_i0, col, c_i1]);
        let p2 = emit_call(&mut w, &mut cur, true, 3, &[c_op_li, c_i0, c_i0, col, c_i2]);
        let t0 = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, p0), rel(cur, bu), 2]); // fmul
        cur += 1;
        let t1 = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, p1), rel(cur, bv), 2]); // fmul
        cur += 1;
        let t2 = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, p2), rel(cur, bw), 2]); // fmul
        cur += 1;
        let s01 = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, t0), rel(cur, t1), 0]); // fadd
        cur += 1;
        let pos_c = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, s01), rel(cur, t2), 0]); // fadd
        cur += 1;
        let _ = emit_call(
            &mut w,
            &mut cur,
            false,
            5,
            &[c_op_so, c_i0, c_i0, col, pos_c],
        );
    }

    let tf_dyn = emit_call(&mut w, &mut cur, true, 4, &[c_op_lpc, c_i0, dyn_row, c_c0]);
    let tf_in = emit_call(&mut w, &mut cur, true, 4, &[c_op_lpc, c_i1, c_i0, c_c0]);
    let pc_rd = emit_call(&mut w, &mut cur, true, 4, &[c_op_lpc, c_i2, dyn_row, c_c1]);
    let g_val = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tf_dyn), rel(cur, c_feighth), 2],
    );
    cur += 1;
    let b_val = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tf_in), rel(cur, c_feighth), 2],
    );
    cur += 1;
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[c_op_so, c_i1, c_i0, c_c0, pc_rd],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[c_op_so, c_i1, c_i0, c_c1, g_val],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[c_op_so, c_i1, c_i0, c_c2, b_val],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[c_op_so, c_i1, c_i0, c_c3, c_f1],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Domain, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry482_dxil_gs65_hs65_ds65_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dxil_gs_hs_ds") else {
        return;
    };
    if !env.supports_gs || !env.supports_tess {
        eprintln!(
            "[entry482::dxil_gs_hs_ds] SKIP: adapter lacks gs={} or tess={}",
            env.supports_gs, env.supports_tess
        );
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (pitch * H) as u64;

    let gs_dxbc = build_dxil_gs65_live_dxbc();
    let gs_container = parse_dxbc_container(&gs_dxbc).expect("parse GS DXBC");
    let gs_spv =
        lower_dxil_container_to_spirv(&gs_container, "e482_gs65", WaveTarget::Wave32, None)
            .expect("lower GS 6.5")
            .spirv
            .words;
    let gs_opt = check_spirv_and_double_opt(&gs_spv, "e482_gs65");

    let hs_dxbc = build_dxil_hs65_live_dxbc();
    let hs_container = parse_dxbc_container(&hs_dxbc).expect("parse HS DXBC");
    let hs_spv =
        lower_dxil_container_to_spirv(&hs_container, "e482_hs65", WaveTarget::Wave32, None)
            .expect("lower HS 6.5")
            .spirv
            .words;
    let hs_opt = check_spirv_and_double_opt(&hs_spv, "e482_hs65");
    validate_tessellation_spirv(&hs_opt).expect("validate HS 6.5 tess");

    let ds_dxbc = build_dxil_ds65_live_dxbc();
    let ds_container = parse_dxbc_container(&ds_dxbc).expect("parse DS DXBC");
    let ds_spv =
        lower_dxil_container_to_spirv(&ds_container, "e482_ds65", WaveTarget::Wave32, None)
            .expect("lower DS 6.5")
            .spirv
            .words;
    let ds_opt = check_spirv_and_double_opt(&ds_spv, "e482_ds65");
    validate_tessellation_spirv(&ds_opt).expect("validate DS 6.5 tess");

    let vs_gs_src = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    return float4(0.0, 0.0, 0.0, 1.0);
}
"#;
    let vs_tess_src = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p;
    if (vid == 0u)      p = float2(-1.0, -1.0);
    else if (vid == 1u) p = float2( 0.0, -1.0);
    else if (vid == 2u) p = float2(-1.0,  1.0);
    else if (vid == 3u) p = float2( 0.0, -1.0);
    else if (vid == 4u) p = float2( 1.0, -1.0);
    else                p = float2( 1.0,  1.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_src = r#"
float4 PSMain(float4 pos : SV_Position, float4 col : COLOR0) : SV_Target0 {
    return col;
}
"#;
    let (vs_gs_spv, _) = compile_hlsl_stage("e482_vs_gs", vs_gs_src, "VSMain", "vs_6_0", 0);
    let (vs_tess_spv, _) = compile_hlsl_stage("e482_vs_tess", vs_tess_src, "VSMain", "vs_6_0", 0);
    let (ps_spv, _) = compile_hlsl_stage(
        "e482_ps_col",
        ps_src,
        "PSMain",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut gs_pso = base_gfx_pso(
        200,
        vs_gs_spv,
        ps_spv.clone(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    gs_pso.gs_spirv = Some(gs_opt);

    let tess_pso = base_gfx_pso(
        201,
        vs_tess_spv,
        ps_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    env.exec.set_graphics_pso_ext(
        201,
        D3d12ExecGraphicsPsoExt::default().with_tessellation(hs_opt, ds_opt, 3),
    );

    let resources = vec![
        tex_spec(
            1,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        tex_spec(
            2,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        buf_spec(3, rb_bytes, false, true),
        buf_spec(4, rb_bytes, false, true),
    ];
    let commands = vec![
        // GS pass
        D3d12ExecCommand::ClearRtv {
            resource_id: 1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 200,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: 1,
            src_mip: 0,
            src_array_slice: 0,
        },
        // HS+DS tessellation pass
        D3d12ExecCommand::ClearRtv {
            resource_id: 2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 201,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 4,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[(3, rb_bytes as usize), (4, rb_bytes as usize)],
            &[gs_pso, tess_pso],
            &[],
            &commands,
            None,
        )
        .expect("execute binary DXIL gs_6_5 + hs_6_5 + ds_6_5 batch");

    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let o = (y * pitch + x * 4) as usize;
        [buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]
    };

    let gs_img = find_rb(&res.readback_buffers, 3);
    let mut gs_green = 0u32;
    let mut gs_blue = 0u32;
    for y in 0..H {
        for x in 0..W {
            let p = px(gs_img, x, y);
            if p[1] > 200 && p[0] < 32 && p[2] < 32 {
                gs_green += 1;
            } else if p[2] > 200 && p[0] < 32 && p[1] < 32 {
                gs_blue += 1;
            } else {
                panic!("GS unexpected pixel at ({x},{y}): {p:?}");
            }
        }
    }
    assert_eq!(gs_green, (W / 2) * H, "GS inst 0 green coverage");
    assert_eq!(gs_blue, (W / 2) * H, "GS inst 1 blue coverage");

    let tess_img = find_rb(&res.readback_buffers, 4);
    let mut p0_hits = 0u32;
    let mut p1_hits = 0u32;
    for y in 0..H {
        for x in 0..W {
            let p = px(tess_img, x, y);
            if p[0] >= 58 && p[0] <= 70 && p[1] >= 122 && p[1] <= 134 && p[2] >= 122 && p[2] <= 134
            {
                p0_hits += 1;
            } else if p[0] >= 185
                && p[0] <= 197
                && p[1] >= 122
                && p[1] <= 134
                && p[2] >= 122
                && p[2] <= 134
            {
                p1_hits += 1;
            }
        }
    }
    assert!(
        p0_hits > 600,
        "HS+DS patch 0 coverage too low: got={p0_hits}"
    );
    assert!(
        p1_hits > 600,
        "HS+DS patch 1 coverage too low: got={p1_hits}"
    );
    eprintln!(
        "[entry482::dxil_gs_hs_ds] PASS adapter={} gs=(green={gs_green}, blue={gs_blue}) tess=(p0={p0_hits}, p1={p1_hits})",
        env.info.device_name
    );
}

// ---------------------------------------------------------------------------
// Test 3: Samplers (border colors, aniso 1..16, address modes, cmp LESS/EQ/GT)
// ---------------------------------------------------------------------------
#[test]
fn entry482_samplers_border_aniso_cmp_dynamic_heap_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("samplers") else {
        return;
    };

    let cs_src = r#"
Texture2D<float4> gCol : register(t0);
Texture2D<float> gDep : register(t1);
SamplerState gBorderTB : register(s0);
SamplerState gBorderOB : register(s1);
SamplerState gBorderOW : register(s2);
SamplerState gWrap : register(s3);
SamplerState gMirror : register(s4);
SamplerState gClamp : register(s5);
SamplerState gAniso1 : register(s6);
SamplerState gAniso16 : register(s7);
SamplerComparisonState gCmpLess : register(s8);
SamplerComparisonState gCmpEq : register(s9);
SamplerComparisonState gCmpGt : register(s10);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    gOut[0] = gCol.SampleLevel(gBorderTB, float2(-0.5, 0.5), 0.0);
    gOut[1] = gCol.SampleLevel(gBorderOB, float2(1.5, 0.5), 0.0);
    gOut[2] = gCol.SampleLevel(gBorderOW, float2(0.5, -0.5), 0.0);
    gOut[3] = gCol.SampleLevel(gWrap,   float2(-0.125, 0.5), 0.0);
    gOut[4] = gCol.SampleLevel(gWrap,   float2( 1.375, 0.5), 0.0);
    gOut[5] = gCol.SampleLevel(gMirror, float2(-0.125, 0.5), 0.0);
    gOut[6] = gCol.SampleLevel(gMirror, float2( 1.375, 0.5), 0.0);
    gOut[7] = gCol.SampleLevel(gClamp,  float2(-0.125, 0.5), 0.0);
    gOut[8] = gCol.SampleLevel(gClamp,  float2( 1.375, 0.5), 0.0);
    float2 ddx = float2(0.25, 0.0);
    float2 ddy = float2(0.0, 0.01);
    gOut[9]  = gCol.SampleGrad(gAniso1,  float2(0.5, 0.5), ddx, ddy);
    gOut[10] = gCol.SampleGrad(gAniso16, float2(0.5, 0.5), ddx, ddy);
    gOut[11] = float4(
        gDep.SampleCmpLevelZero(gCmpLess, float2(0.125, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpLess, float2(0.375, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpLess, float2(0.625, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpLess, float2(0.875, 0.5), 0.50)
    );
    gOut[12] = float4(
        gDep.SampleCmpLevelZero(gCmpEq, float2(0.125, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpEq, float2(0.375, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpEq, float2(0.625, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpEq, float2(0.875, 0.5), 0.50)
    );
    gOut[13] = float4(
        gDep.SampleCmpLevelZero(gCmpGt, float2(0.125, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpGt, float2(0.375, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpGt, float2(0.625, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpGt, float2(0.875, 0.5), 0.50)
    );
}
"#;
    let vs_src = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 2u) ? 3.0 : -1.0, (vid == 1u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_src = r#"
Texture2D<float4> gCol : register(t0);
Texture2D<float> gDep : register(t1);
SamplerState gBorderTB : register(s0);
SamplerState gBorderOB : register(s1);
SamplerState gBorderOW : register(s2);
SamplerState gWrap : register(s3);
SamplerState gMirror : register(s4);
SamplerComparisonState gCmpLess : register(s5);
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint x = (uint)pos.x;
    if (x == 0u) return gCol.SampleLevel(gBorderTB, float2(-0.5, 0.5), 0.0);
    if (x == 1u) return gCol.SampleLevel(gBorderOB, float2(1.5, 0.5), 0.0);
    if (x == 2u) return gCol.SampleLevel(gBorderOW, float2(0.5, -0.5), 0.0);
    if (x == 3u) return gCol.SampleLevel(gWrap,     float2(-0.125, 0.5), 0.0);
    if (x == 4u) return gCol.SampleLevel(gMirror,   float2( 1.375, 0.5), 0.0);
    return float4(
        gDep.SampleCmpLevelZero(gCmpLess, float2(0.125, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpLess, float2(0.375, 0.5), 0.50),
        gDep.SampleCmpLevelZero(gCmpLess, float2(0.625, 0.5), 0.50),
        1.0
    );
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage("e482_samp_cs", cs_src, "CSMain", "cs_6_6", 0);
    let (vs_spv, vs_b) = compile_hlsl_stage("e482_samp_vs", vs_src, "VSMain", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e482_samp_ps",
        ps_src,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pitch_col = align_up_u32(4 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut col_bytes = vec![0u8; (pitch_col * 4) as usize];
    for y in 0..4usize {
        for x in 0..4usize {
            let v = (x * 85) as u8;
            let o = y * pitch_col as usize + x * 4;
            col_bytes[o..o + 4].copy_from_slice(&[v, (y * 64) as u8, 128, 255]);
        }
    }
    let pitch_dep = align_up_u32(4 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut dep_bytes = vec![0u8; (pitch_dep * 4) as usize];
    let dep_vals = [0.25f32, 0.50, 0.75, 1.0];
    for y in 0..4usize {
        for (x, &dv) in dep_vals.iter().enumerate() {
            let o = y * pitch_dep as usize + x * 4;
            dep_bytes[o..o + 4].copy_from_slice(&dv.to_le_bytes());
        }
    }

    let out_bytes: u64 = 14 * 16;
    let zero_out = vec![0u8; out_bytes as usize];
    let rt_pitch = align_up_u32(8 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = (rt_pitch * 2) as u64;

    let resources = vec![
        tex_spec(
            1,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            4,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ),
        tex_spec(
            2,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            4,
            4,
            1,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
        ),
        tex_spec(
            3,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            8,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        buf_spec(4, out_bytes, false, false),
        buf_spec(10, col_bytes.len() as u64, true, false),
        buf_spec(11, dep_bytes.len() as u64, true, false),
        buf_spec(20, out_bytes, false, true),
        buf_spec(21, rt_rb_bytes, false, true),
    ];
    let uploads: Vec<(u64, &[u8])> = vec![(10, &col_bytes), (11, &dep_bytes), (4, &zero_out)];
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 300,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    };
    let gfx_pso = base_gfx_pso(
        301,
        vs_spv,
        ps_spv,
        merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let max_a = if env.supports_aniso {
        (env.max_aniso as u32).clamp(1, 16)
    } else {
        1
    };
    let cs_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&cs_b, DxbcBindingKind::TextureSrv, 0),
            kind: 1,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(1, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&cs_b, DxbcBindingKind::TextureSrv, 1),
            kind: 1,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(2, 0, 1),
        },
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 0),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            1,
            0,
            VK_BORDER_TRANSPARENT_BLACK,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 1),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            1,
            0,
            VK_BORDER_OPAQUE_BLACK,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 2),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            1,
            0,
            VK_BORDER_OPAQUE_WHITE,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 3),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_WRAP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            0,
            0,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 4),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_MIRROR,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            0,
            0,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 5),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            0,
            0,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 6),
            D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            0,
            0,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 7),
            D3D12_FILTER_ANISOTROPIC,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            max_a,
            0,
            0,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 8),
            D3D12_FILTER_CMP_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            D3D12_CMP_LESS,
            0,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 9),
            D3D12_FILTER_CMP_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            D3D12_CMP_EQUAL,
            0,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sampler_slot(
            find_binding(&cs_b, DxbcBindingKind::Sampler, 10),
            D3D12_FILTER_CMP_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            D3D12_CMP_GREATER,
            0,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        sbuf_uav_slot(
            find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0),
            4,
            out_bytes,
            SHADER_STAGE_COMPUTE_BIT,
        ),
    ];
    let ps_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_b, DxbcBindingKind::TextureSrv, 0),
            kind: 1,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(1, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_b, DxbcBindingKind::TextureSrv, 1),
            kind: 1,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(2, 0, 1),
        },
        sampler_slot(
            find_binding(&ps_b, DxbcBindingKind::Sampler, 0),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            1,
            0,
            VK_BORDER_TRANSPARENT_BLACK,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        sampler_slot(
            find_binding(&ps_b, DxbcBindingKind::Sampler, 1),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            1,
            0,
            VK_BORDER_OPAQUE_BLACK,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        sampler_slot(
            find_binding(&ps_b, DxbcBindingKind::Sampler, 2),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            1,
            0,
            VK_BORDER_OPAQUE_WHITE,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        sampler_slot(
            find_binding(&ps_b, DxbcBindingKind::Sampler, 3),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_WRAP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            0,
            0,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        sampler_slot(
            find_binding(&ps_b, DxbcBindingKind::Sampler, 4),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_MIRROR,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            0,
            0,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        sampler_slot(
            find_binding(&ps_b, DxbcBindingKind::Sampler, 5),
            D3D12_FILTER_CMP_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            1,
            D3D12_CMP_LESS,
            0,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
    ];

    let commands = vec![
        upload_tex_cmd(10, 1, 0, 0, 4, 4, pitch_col),
        upload_tex_cmd(11, 2, 0, 0, 4, 4, pitch_dep),
        D3d12ExecCommand::Dispatch {
            pso_id: 300,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 20,
            dst_offset: 0,
            src_id: 4,
            src_offset: 0,
            num_bytes: out_bytes,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 3,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(3, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 2.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 2]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 301,
            bindings: ps_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 21,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: 8,
            height: 2,
            src_tex_id: 3,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let res = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &[(20, out_bytes as usize), (21, rt_rb_bytes as usize)],
            &[gfx_pso],
            &[cs_pso],
            &commands,
            None,
        )
        .expect("execute sampler batch");

    let f4 = |idx: usize| -> [f32; 4] {
        let b = find_rb(&res.readback_buffers, 20);
        let o = idx * 16;
        [
            f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]),
            f32::from_le_bytes([b[o + 4], b[o + 5], b[o + 6], b[o + 7]]),
            f32::from_le_bytes([b[o + 8], b[o + 9], b[o + 10], b[o + 11]]),
            f32::from_le_bytes([b[o + 12], b[o + 13], b[o + 14], b[o + 15]]),
        ]
    };
    let approx = |a: [f32; 4], b: [f32; 4], tol: f32, lbl: &str| {
        for i in 0..4 {
            assert!(
                (a[i] - b[i]).abs() <= tol,
                "{lbl}[{i}] mismatch: got={a:?} exp={b:?}"
            );
        }
    };

    approx(f4(0), [0.0, 0.0, 0.0, 0.0], 0.01, "cs_border_tb");
    approx(f4(1), [0.0, 0.0, 0.0, 1.0], 0.01, "cs_border_ob");
    approx(f4(2), [1.0, 1.0, 1.0, 1.0], 0.01, "cs_border_ow");

    assert!((f4(3)[0] - 1.0).abs() < 0.02, "cs_wrap_neg: {:?}", f4(3));
    assert!(
        (f4(4)[0] - 1.0 / 3.0).abs() < 0.02,
        "cs_wrap_pos: {:?}",
        f4(4)
    );
    assert!(f4(5)[0].abs() < 0.02, "cs_mirror_neg: {:?}", f4(5));
    assert!(
        (f4(6)[0] - 2.0 / 3.0).abs() < 0.02,
        "cs_mirror_pos: {:?}",
        f4(6)
    );
    assert!(f4(7)[0].abs() < 0.02, "cs_clamp_neg: {:?}", f4(7));
    assert!((f4(8)[0] - 1.0).abs() < 0.02, "cs_clamp_pos: {:?}", f4(8));

    for i in 0..4 {
        assert!(
            f4(9)[i].is_finite() && f4(10)[i].is_finite(),
            "aniso finite"
        );
    }

    approx(f4(11), [0.0, 0.0, 1.0, 1.0], 0.01, "cs_cmp_less");
    approx(f4(12), [0.0, 1.0, 0.0, 0.0], 0.01, "cs_cmp_equal");
    approx(f4(13), [1.0, 0.0, 0.0, 0.0], 0.01, "cs_cmp_greater");

    let px = |x: usize| -> [u8; 4] {
        let b = find_rb(&res.readback_buffers, 21);
        let o = x * 4;
        [b[o], b[o + 1], b[o + 2], b[o + 3]]
    };
    assert_eq!(px(0), [0, 0, 0, 0], "ps_border_tb");
    assert_eq!(px(1), [0, 0, 0, 255], "ps_border_ob");
    assert_eq!(px(2), [255, 255, 255, 255], "ps_border_ow");
    assert!(px(3)[0] >= 250, "ps_wrap_neg: {:?}", px(3));
    assert!(
        (px(4)[0] as i32 - 170).abs() <= 4,
        "ps_mirror_pos: {:?}",
        px(4)
    );
    assert_eq!(px(5), [0, 0, 255, 255], "ps_cmp_less");
    eprintln!(
        "[entry482::samplers] PASS adapter={} max_aniso={max_a} border=(TB/OB/OW) addr=(WRAP/MIRROR/CLAMP) cmp=(LESS/EQUAL/GREATER)",
        env.info.device_name
    );
}

// ---------------------------------------------------------------------------
// Test 4: Sparse buffer + sparse Texture2DArray + sparse Texture3D remap
// ---------------------------------------------------------------------------
#[test]
fn entry482_sparse_buffer_tex2darray_tex3d_dynamic_remap_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("sparse_remap") else {
        return;
    };
    if !env.supports_sparse_binding {
        eprintln!(
            "[entry482::sparse_remap] SKIP: adapter {} lacks sparseBinding",
            env.info.device_name
        );
        return;
    }

    let tile_sz = D3D12_STANDARD_TILE_SIZE_BYTES;
    let heap_id = 9001u64;
    env.exec
        .create_heap(D3d12ExecHeapSpec {
            id: heap_id,
            size_bytes: 8 * tile_sz,
            host_visible: false,
        })
        .expect("create sparse backing heap");

    let mut tested_buf = false;
    let mut tested_arr = false;
    let mut tested_3d = false;

    // 4A. Sparse buffer dynamic remap (tile 0 <-> tile 1)
    if env.supports_sparse_buf {
        let sbuf_id = 500u64;
        let sbuf_size = 2 * tile_sz;
        let tiling = env
            .exec
            .create_reserved_resource(
                sbuf_id,
                &D3d12ExecResourceKind::Buffer {
                    size_bytes: sbuf_size,
                    is_upload: false,
                    is_readback: false,
                },
            )
            .expect("create sparse buffer");
        assert!(env.exec.reserved_resource_is_gpu_backed(sbuf_id));
        assert!(tiling.num_tiles_for_entire_resource >= 2);
        let region1 = D3d12ExecTileRegion {
            num_tiles: 1,
            use_box: false,
            width: 1,
            height: 1,
            depth: 1,
        };
        env.exec
            .update_tile_mappings(
                sbuf_id,
                &[(
                    D3d12ExecTileCoordinate {
                        x: 0,
                        y: 0,
                        z: 0,
                        subresource: 0,
                    },
                    region1,
                )],
                Some(heap_id),
                &[D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::None,
                    heap_tile_offset: 0,
                    tile_count: 1,
                }],
            )
            .expect("map sbuf tile 0 -> heap 0");
        env.exec
            .update_tile_mappings(
                sbuf_id,
                &[(
                    D3d12ExecTileCoordinate {
                        x: 1,
                        y: 0,
                        z: 0,
                        subresource: 0,
                    },
                    region1,
                )],
                Some(heap_id),
                &[D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::None,
                    heap_tile_offset: 1,
                    tile_count: 1,
                }],
            )
            .expect("map sbuf tile 1 -> heap 1");

        let cs_buf_src = r#"
StructuredBuffer<uint> gSparse : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    gOut[0] = gSparse[0];
    gOut[1] = gSparse[16384];
}
"#;
        let (cs_spv, cs_b) = compile_hlsl_stage("e482_sbuf_cs", cs_buf_src, "CSMain", "cs_6_6", 0);
        let resources = vec![
            buf_spec(510, 4, true, false),
            buf_spec(511, 4, true, false),
            buf_spec(512, 8, false, false),
            buf_spec(513, 8, false, true),
        ];
        let v0 = 0x1111_2222u32.to_le_bytes();
        let v1 = 0x3333_4444u32.to_le_bytes();
        let z8 = [0u8; 8];
        let uploads: Vec<(u64, &[u8])> = vec![(510, &v0), (511, &v1), (512, &z8)];
        let cs_pso = D3d12ExecComputePsoSpec {
            id: 520,
            cs_spirv: cs_spv,
            bindings: convert_bindings(&cs_b),
        };
        let dispatch_cmds = vec![
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: sbuf_id,
                dst_offset: 0,
                src_id: 510,
                src_offset: 0,
                num_bytes: 4,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: sbuf_id,
                dst_offset: tile_sz,
                src_id: 511,
                src_offset: 0,
                num_bytes: 4,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: 520,
                bindings: vec![
                    sbuf_srv_slot(
                        find_binding(&cs_b, DxbcBindingKind::StructuredSrv, 0),
                        sbuf_id,
                        sbuf_size,
                        SHADER_STAGE_COMPUTE_BIT,
                    ),
                    sbuf_uav_slot(
                        find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0),
                        512,
                        8,
                        SHADER_STAGE_COMPUTE_BIT,
                    ),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 513,
                dst_offset: 0,
                src_id: 512,
                src_offset: 0,
                num_bytes: 8,
            },
        ];
        let r1 = env
            .exec
            .execute_batch(
                &resources,
                &uploads,
                &[(513, 8)],
                &[],
                std::slice::from_ref(&cs_pso),
                &dispatch_cmds,
                None,
            )
            .expect("sparse buffer pass 1");
        assert_eq!(
            read_u32s(find_rb(&r1.readback_buffers, 513)),
            vec![0x1111_2222, 0x3333_4444]
        );

        // Unmap tile 0, then swap heap backing in place without recreating sbuf_id
        env.exec
            .update_tile_mappings(
                sbuf_id,
                &[(
                    D3d12ExecTileCoordinate {
                        x: 0,
                        y: 0,
                        z: 0,
                        subresource: 0,
                    },
                    region1,
                )],
                None,
                &[D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::Null,
                    heap_tile_offset: 0,
                    tile_count: 1,
                }],
            )
            .expect("unmap sbuf tile 0");
        env.exec
            .update_tile_mappings(
                sbuf_id,
                &[(
                    D3d12ExecTileCoordinate {
                        x: 0,
                        y: 0,
                        z: 0,
                        subresource: 0,
                    },
                    region1,
                )],
                Some(heap_id),
                &[D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::None,
                    heap_tile_offset: 1,
                    tile_count: 1,
                }],
            )
            .expect("remap sbuf tile 0 -> heap 1");
        env.exec
            .update_tile_mappings(
                sbuf_id,
                &[(
                    D3d12ExecTileCoordinate {
                        x: 1,
                        y: 0,
                        z: 0,
                        subresource: 0,
                    },
                    region1,
                )],
                Some(heap_id),
                &[D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::None,
                    heap_tile_offset: 0,
                    tile_count: 1,
                }],
            )
            .expect("remap sbuf tile 1 -> heap 0");
        let dispatch2 = vec![
            D3d12ExecCommand::Dispatch {
                pso_id: 520,
                bindings: vec![
                    sbuf_srv_slot(
                        find_binding(&cs_b, DxbcBindingKind::StructuredSrv, 0),
                        sbuf_id,
                        sbuf_size,
                        SHADER_STAGE_COMPUTE_BIT,
                    ),
                    sbuf_uav_slot(
                        find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0),
                        512,
                        8,
                        SHADER_STAGE_COMPUTE_BIT,
                    ),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 513,
                dst_offset: 0,
                src_id: 512,
                src_offset: 0,
                num_bytes: 8,
            },
        ];
        let r2 = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(513, 8)],
                &[],
                &[cs_pso],
                &dispatch2,
                None,
            )
            .expect("sparse buffer pass 2");
        assert_eq!(
            read_u32s(find_rb(&r2.readback_buffers, 513)),
            vec![0x3333_4444, 0x1111_2222],
            "sparse buffer swapped tiles in place"
        );
        tested_buf = true;
    }

    // 4B. Sparse Texture2DArray dynamic remap + CheckAccessFullyMapped
    if env.supports_sparse_img2d && env.supports_residency {
        let sarr_id = 600u64;
        let arr_tiling = env
            .exec
            .create_reserved_resource(
                sarr_id,
                &D3d12ExecResourceKind::Texture {
                    dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    width: 256,
                    height: 256,
                    depth_or_array_size: 2,
                    mip_levels: 1,
                    sample_count: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    is_depth: false,
                    is_rtv: false,
                },
            )
            .expect("create sparse Texture2DArray");
        assert!(env.exec.reserved_resource_is_gpu_backed(sarr_id));
        let tw = arr_tiling.tile_shape.width_in_texels.max(1);
        let th = arr_tiling.tile_shape.height_in_texels.max(1);
        let region1 = D3d12ExecTileRegion {
            num_tiles: 1,
            use_box: false,
            width: 1,
            height: 1,
            depth: 1,
        };
        env.exec
            .update_tile_mappings(
                sarr_id,
                &[(
                    D3d12ExecTileCoordinate {
                        x: 0,
                        y: 0,
                        z: 0,
                        subresource: 0,
                    },
                    region1,
                )],
                Some(heap_id),
                &[D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::None,
                    heap_tile_offset: 2,
                    tile_count: 1,
                }],
            )
            .expect("map sarr slice 0 tile (0,0)");

        let cs_arr_src = r#"
Texture2DArray<float4> gArr : register(t0);
SamplerState gSamp : register(s0);
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint st0 = 0u;
    uint st1 = 0u;
    float4 c0 = gArr.SampleLevel(gSamp, float3(0.05, 0.05, 0.0), 0.0, int2(0, 0), st0);
    float4 c1 = gArr.SampleLevel(gSamp, float3(0.05, 0.05, 1.0), 0.0, int2(0, 0), st1);
    gOut[0] = CheckAccessFullyMapped(st0) ? 1u : 0u;
    gOut[1] = CheckAccessFullyMapped(st1) ? 1u : 0u;
    gOut[2] = (uint)round(c0.g * 255.0);
    gOut[3] = (uint)round(c1.g * 255.0);
}
"#;
        let (cs_spv, cs_b) = compile_hlsl_stage("e482_sarr_cs", cs_arr_src, "CSMain", "cs_6_6", 0);
        let pitch = align_up_u32(tw * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let mut green_tile = vec![0u8; (pitch * th) as usize];
        for y in 0..th as usize {
            for x in 0..tw as usize {
                let o = y * pitch as usize + x * 4;
                green_tile[o..o + 4].copy_from_slice(&[0, 222, 0, 255]);
            }
        }
        let z16 = [0u8; 16];
        let resources = vec![
            buf_spec(610, green_tile.len() as u64, true, false),
            buf_spec(611, 16, false, false),
            buf_spec(612, 16, false, true),
        ];
        let cs_pso = D3d12ExecComputePsoSpec {
            id: 620,
            cs_spirv: cs_spv,
            bindings: convert_bindings(&cs_b),
        };
        let arr_slots = vec![
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&cs_b, DxbcBindingKind::TextureSrv, 0),
                kind: 1,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: sarr_id,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: 5,
                    shader_4_component_mapping: 0x1688,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    first_array_slice: 0,
                    array_size: 2,
                },
            },
            sampler_slot(
                find_binding(&cs_b, DxbcBindingKind::Sampler, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_ADDR_CLAMP,
                D3D12_ADDR_CLAMP,
                D3D12_ADDR_CLAMP,
                1,
                0,
                0,
                SHADER_STAGE_COMPUTE_BIT,
            ),
            sbuf_uav_slot(
                find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0),
                611,
                16,
                SHADER_STAGE_COMPUTE_BIT,
            ),
        ];
        let pass1 = vec![
            upload_tex_cmd(610, sarr_id, 0, 0, tw, th, pitch),
            D3d12ExecCommand::Dispatch {
                pso_id: 620,
                bindings: arr_slots.clone(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 612,
                dst_offset: 0,
                src_id: 611,
                src_offset: 0,
                num_bytes: 16,
            },
        ];
        let r1 = env
            .exec
            .execute_batch(
                &resources,
                &[(610, &green_tile), (611, &z16)],
                &[(612, 16)],
                &[],
                std::slice::from_ref(&cs_pso),
                &pass1,
                None,
            )
            .expect("sparse Texture2DArray pass 1");
        let w1 = read_u32s(find_rb(&r1.readback_buffers, 612));
        assert_eq!(w1[0], 1, "sarr slice 0 initially mapped: {w1:?}");
        assert_eq!(w1[1], 0, "sarr slice 1 initially unmapped: {w1:?}");
        assert_eq!(w1[2], 222, "sarr slice 0 color: {w1:?}");

        env.exec
            .update_tile_mappings(
                sarr_id,
                &[(
                    D3d12ExecTileCoordinate {
                        x: 0,
                        y: 0,
                        z: 0,
                        subresource: 0,
                    },
                    region1,
                )],
                None,
                &[D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::Null,
                    heap_tile_offset: 0,
                    tile_count: 1,
                }],
            )
            .expect("unmap sarr slice 0");
        env.exec
            .update_tile_mappings(
                sarr_id,
                &[(
                    D3d12ExecTileCoordinate {
                        x: 0,
                        y: 0,
                        z: 0,
                        subresource: 1,
                    },
                    region1,
                )],
                Some(heap_id),
                &[D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::None,
                    heap_tile_offset: 2,
                    tile_count: 1,
                }],
            )
            .expect("remap sarr slice 1 -> heap 2");
        let pass2 = vec![
            D3d12ExecCommand::Dispatch {
                pso_id: 620,
                bindings: arr_slots,
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 612,
                dst_offset: 0,
                src_id: 611,
                src_offset: 0,
                num_bytes: 16,
            },
        ];
        let r2 = env
            .exec
            .execute_batch(&resources, &[], &[(612, 16)], &[], &[cs_pso], &pass2, None)
            .expect("sparse Texture2DArray pass 2");
        let w2 = read_u32s(find_rb(&r2.readback_buffers, 612));
        assert_eq!(w2[0], 0, "sarr slice 0 now unmapped: {w2:?}");
        assert_eq!(w2[1], 1, "sarr slice 1 now mapped: {w2:?}");
        assert_eq!(
            w2[3], 222,
            "sarr slice 1 color follows backing tile: {w2:?}"
        );
        tested_arr = true;
    }

    // 4C. Sparse Texture3D dynamic remap + CheckAccessFullyMapped
    if env.supports_sparse_img3d && env.supports_residency {
        let s3d_id = 700u64;
        let t3d_tiling = env
            .exec
            .create_reserved_resource(
                s3d_id,
                &D3d12ExecResourceKind::Texture {
                    dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    width: 256,
                    height: 256,
                    depth_or_array_size: 32,
                    mip_levels: 1,
                    sample_count: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    is_depth: false,
                    is_rtv: false,
                },
            )
            .expect("create sparse Texture3D");
        assert!(env.exec.reserved_resource_is_gpu_backed(s3d_id));
        let gw = t3d_tiling.tile_shape.width_in_texels.max(1);
        let gh = t3d_tiling.tile_shape.height_in_texels.max(1);
        let gd = t3d_tiling.tile_shape.depth_in_texels.max(1);
        let sub0 = t3d_tiling.subresource_tilings[0];
        if sub0.width_in_tiles >= 2 {
            let region1 = D3d12ExecTileRegion {
                num_tiles: 1,
                use_box: false,
                width: 1,
                height: 1,
                depth: 1,
            };
            env.exec
                .update_tile_mappings(
                    s3d_id,
                    &[(
                        D3d12ExecTileCoordinate {
                            x: 0,
                            y: 0,
                            z: 0,
                            subresource: 0,
                        },
                        region1,
                    )],
                    Some(heap_id),
                    &[D3d12ExecTileRange {
                        flag: D3d12ExecTileRangeFlag::None,
                        heap_tile_offset: 3,
                        tile_count: 1,
                    }],
                )
                .expect("map s3d tile (0,0,0)");
            let cs_3d_src = r#"
Texture3D<float4> gVol : register(t0);
SamplerState gSamp : register(s0);
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint st0 = 0u;
    uint st1 = 0u;
    float4 c0 = gVol.SampleLevel(gSamp, float3(0.05, 0.05, 0.015625), 0.0, int3(0, 0, 0), st0);
    float4 c1 = gVol.SampleLevel(gSamp, float3(0.95, 0.05, 0.015625), 0.0, int3(0, 0, 0), st1);
    gOut[0] = CheckAccessFullyMapped(st0) ? 1u : 0u;
    gOut[1] = CheckAccessFullyMapped(st1) ? 1u : 0u;
    gOut[2] = (uint)round(c0.b * 255.0);
    gOut[3] = (uint)round(c1.b * 255.0);
}
"#;
            let (cs_spv, cs_b) =
                compile_hlsl_stage("e482_s3d_cs", cs_3d_src, "CSMain", "cs_6_6", 0);
            let pitch = align_up_u32(gw * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let mut blue_tile = vec![0u8; (pitch * gh) as usize];
            for y in 0..gh as usize {
                for x in 0..gw as usize {
                    let o = y * pitch as usize + x * 4;
                    blue_tile[o..o + 4].copy_from_slice(&[0, 0, 200, 255]);
                }
            }
            let z16 = [0u8; 16];
            let resources = vec![
                buf_spec(710, blue_tile.len() as u64, true, false),
                buf_spec(711, 16, false, false),
                buf_spec(712, 16, false, true),
            ];
            let cs_pso = D3d12ExecComputePsoSpec {
                id: 720,
                cs_spirv: cs_spv,
                bindings: convert_bindings(&cs_b),
            };
            let s3d_slots = vec![
                D3d12ExecBoundSlot {
                    spirv_binding: find_binding(&cs_b, DxbcBindingKind::TextureSrv, 0),
                    kind: 1,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: s3d_id,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: 8,
                        shader_4_component_mapping: 0x1688,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                sampler_slot(
                    find_binding(&cs_b, DxbcBindingKind::Sampler, 0),
                    D3D12_FILTER_MIN_MAG_MIP_POINT,
                    D3D12_ADDR_CLAMP,
                    D3D12_ADDR_CLAMP,
                    D3D12_ADDR_CLAMP,
                    1,
                    0,
                    0,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                sbuf_uav_slot(
                    find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0),
                    711,
                    16,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
            ];
            let pass1 = vec![
                upload_tex_cmd(710, s3d_id, 0, 0, gw, gh, pitch),
                D3d12ExecCommand::Dispatch {
                    pso_id: 720,
                    bindings: s3d_slots.clone(),
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 712,
                    dst_offset: 0,
                    src_id: 711,
                    src_offset: 0,
                    num_bytes: 16,
                },
            ];
            let r1 = env
                .exec
                .execute_batch(
                    &resources,
                    &[(710, &blue_tile), (711, &z16)],
                    &[(712, 16)],
                    &[],
                    std::slice::from_ref(&cs_pso),
                    &pass1,
                    None,
                )
                .expect("sparse Texture3D pass 1");
            let w1 = read_u32s(find_rb(&r1.readback_buffers, 712));
            assert_eq!(w1[0], 1, "s3d tile 0 initially mapped: {w1:?}");
            assert_eq!(w1[1], 0, "s3d tile x=max initially unmapped: {w1:?}");
            assert_eq!(w1[2], 200, "s3d tile 0 color: {w1:?}");

            let tx_last = sub0.width_in_tiles - 1;
            env.exec
                .update_tile_mappings(
                    s3d_id,
                    &[(
                        D3d12ExecTileCoordinate {
                            x: 0,
                            y: 0,
                            z: 0,
                            subresource: 0,
                        },
                        region1,
                    )],
                    None,
                    &[D3d12ExecTileRange {
                        flag: D3d12ExecTileRangeFlag::Null,
                        heap_tile_offset: 0,
                        tile_count: 1,
                    }],
                )
                .expect("unmap s3d tile 0");
            env.exec
                .update_tile_mappings(
                    s3d_id,
                    &[(
                        D3d12ExecTileCoordinate {
                            x: tx_last,
                            y: 0,
                            z: 0,
                            subresource: 0,
                        },
                        region1,
                    )],
                    Some(heap_id),
                    &[D3d12ExecTileRange {
                        flag: D3d12ExecTileRangeFlag::None,
                        heap_tile_offset: 3,
                        tile_count: 1,
                    }],
                )
                .expect("remap s3d last tile -> heap 3");
            let pass2 = vec![
                D3d12ExecCommand::Dispatch {
                    pso_id: 720,
                    bindings: s3d_slots,
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 712,
                    dst_offset: 0,
                    src_id: 711,
                    src_offset: 0,
                    num_bytes: 16,
                },
            ];
            let r2 = env
                .exec
                .execute_batch(&resources, &[], &[(712, 16)], &[], &[cs_pso], &pass2, None)
                .expect("sparse Texture3D pass 2");
            let w2 = read_u32s(find_rb(&r2.readback_buffers, 712));
            assert_eq!(w2[0], 0, "s3d tile 0 now unmapped: {w2:?}");
            assert_eq!(w2[1], 1, "s3d last tile now mapped: {w2:?}");
            assert_eq!(
                w2[3], 200,
                "s3d last tile color follows backing tile: {w2:?}"
            );
            tested_3d = true;
        } else {
            eprintln!(
                "[entry482::sparse_remap] s3d granularity={gw}x{gh}x{gd} fits 1 tile on X; skipping multi-tile 3D remap"
            );
        }
    }

    eprintln!(
        "[entry482::sparse_remap] PASS adapter={} tested=(buf={tested_buf} arr={tested_arr} 3d={tested_3d})",
        env.info.device_name
    );
}
