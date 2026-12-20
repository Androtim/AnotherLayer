//! Entry #400: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. Entry #396 un-primed precompiled DXIL `i64`, `f16` (`half`), and `f64` (`double`)
//!    shaders executing live on GPU with strict SPIR-V capability gating:
//!    - `i64`: `zext` + `add` + `udiv` + `urem` + `icmp` + `select` + `lshr` + `trunc`
//!    - `f16` (`half`): `fptrunc` + `fadd` + `fmul` + `fcmp` + `select` + `fpext`,
//!      including genuine 10-bit mantissa rounding (`1.0 + 2^-12` rounds to `1.0`)
//!    - `f64` (`double`): `fpext` + `fadd` + `fsub` + `fmul` + `fcmp` + `select` + `fptosi`,
//!      proving >24-bit mantissa precision (`1.0 + 1e-12` and `2^24 + 3`!)
//! 2. Real-world DX12 MSAA 4x Color + Depth resolve (`ResolveSubresource` average +
//!    `ResolveSubresourceRegion` Min/Max/SampleZero) and `Texture2DMS<float4, 4>.Load(xy, s)`
//!    per-sample readback with both partial sub-pixel triangle coverage and distinct
//!    `SV_SampleIndex` / `SV_Depth` values.
//! 3. Multi-mip 2D, 2D texture array slice, and 3D volume texture sub-box
//!    `CopyTextureToTextureRegion` with non-zero `(src_x, src_y, src_z)` and
//!    `(dst_x, dst_y, dst_z)`, verifying both copied sub-box texels and untouched
//!    surrounding border texels, mips, and slices.
//!
//! Each test skips gracefully only when an adapter genuinely lacks Vulkan or an
//! optional hardware feature.

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolveMode,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ShaderContainerKind, D3d12VkExecutor,
    VK_RESOLVE_MODE_MAX_BIT, VK_RESOLVE_MODE_MIN_BIT, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

// ---- LLVM 3.7 bitcode constants ----
const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_HALF: u32 = 10;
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
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;

// ---- LLVM BinOp / Cast / Cmp opcodes ----
const BINOP_ADD: u64 = 0;
const BINOP_SUB: u64 = 1;
const BINOP_MUL: u64 = 2;
const BINOP_UDIV: u64 = 3;
const BINOP_UREM: u64 = 5;
const BINOP_LSHR: u64 = 8;

const CAST_TRUNC: u64 = 0;
const CAST_ZEXT: u64 = 1;
const CAST_FPTOSI: u64 = 4;
const CAST_SITOFP: u64 = 6;
const CAST_FPTRUNC: u64 = 7;
const CAST_FPEXT: u64 = 8;

const FCMP_OGT: u64 = 2;
const ICMP_UGT: u64 = 34;

// ---- DXIL opcodes ----
const DXOP_CREATE_HANDLE: i64 = 57;
const DXOP_THREAD_ID: i64 = 93;
const DXOP_RAW_BUFFER_STORE: i64 = 140;

// ---- SPIR-V 1.5 capabilities ----
const OP_CAPABILITY: u16 = 17;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;

// ---- DXGI / D3D12 constants ----
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

// ---- Shared LLVM type indices ----
const TY_VOID: u64 = 0;
const TY_I1: u64 = 1;
const TY_I32: u64 = 2;
const TY_I64: u64 = 3;
const TY_HALF: u64 = 4;
const TY_FLOAT: u64 = 5;
const TY_DOUBLE: u64 = 6;
const TY_FN_MAIN: u64 = 7;
const TY_FN_TID: u64 = 8;
const TY_STRUCT_HANDLE: u64 = 9;
const TY_FN_CREATE_HANDLE: u64 = 10;
const TY_FN_RAW_STORE: u64 = 11;
const TY_I8: u64 = 12;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry400_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_f16: bool,
    supports_f64: bool,
    supports_i64: bool,
    supports_sample_rate_shading: bool,
    depth_resolve_modes: u32,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry400 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_f16 = vk_dev.supports_shader_float16();
    let supports_f64 = vk_dev.supports_shader_float64();
    let supports_i64 = vk_dev.supports_shader_int64();
    let supports_sample_rate_shading = vk_dev.supports_sample_rate_shading();
    let depth_resolve_modes = vk_dev.supported_depth_resolve_modes();
    eprintln!(
        "[entry400] {label}: adapter=`{}` vendor=0x{:04x} sg_size={} f16={} f64={} i64={} srs={} ds_resolve=0x{:x}",
        info.device_name,
        info.vendor_id,
        info.capabilities.subgroup_size,
        supports_f16,
        supports_f64,
        supports_i64,
        supports_sample_rate_shading,
        depth_resolve_modes,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_f16,
        supports_f64,
        supports_i64,
        supports_sample_rate_shading,
        depth_resolve_modes,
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn has_spv_cap(words: &[u32], cap: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc == 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abw, code, &ops);
}

fn rel(cur: usize, target: usize) -> u64 {
    cur.saturating_sub(target) as u64
}

fn emit_call(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    has_ret: bool,
    callee_id: usize,
    args: &[usize],
) -> usize {
    let mut ops = vec![0u64, 0u64, rel(*cur, callee_id)];
    for &a in args {
        ops.push(rel(*cur, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    let out = *cur;
    if has_ret {
        *cur += 1;
    }
    out
}

fn emit_module_header_and_types(w: &mut BitcodeWriter) {
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let bi = w.enter_subblock(4, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(
        3,
        BLOCKINFO_CODE_SETBID,
        &[u64::from(VALUE_SYMTAB_BLOCK_ID)],
    );
    w.end_subblock(3, bi);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]);
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]);
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]);
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]);
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]);
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]);
    w.write_unabbrev(4, TYPE_CODE_DOUBLE, &[]);
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, TY_VOID]);
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, TY_I32, TY_I32, TY_I32]);
    write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, TY_I32]);
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, TY_STRUCT_HANDLE, TY_I32, TY_I8, TY_I32, TY_I32, TY_I1],
    );
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[
            0,
            TY_VOID,
            TY_I32,
            TY_STRUCT_HANDLE,
            TY_I32,
            TY_I32,
            TY_I32,
            TY_I32,
            TY_I32,
            TY_I32,
            TY_I8,
            TY_I32,
        ],
    );
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]);
    w.end_subblock(4, tb);

    // Function declarations: @main (0), @dx.op.threadId.i32 (1), createHandle (2), rawBufferStore (3)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[TY_FN_MAIN, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[TY_FN_TID, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[TY_FN_CREATE_HANDLE, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[TY_FN_RAW_STORE, 0, 1, 0]);
}

#[derive(Clone, Copy)]
struct BaseConsts {
    i32_0: usize,
    i32_1: usize,
    i32_4: usize,
    i32_tid_op: usize,
    i32_ch_op: usize,
    i32_rbs_op: usize,
    i8_0: usize,
    i8_1: usize,
    i8_15: usize,
}

fn emit_base_constants(w: &mut BitcodeWriter, next_val: &mut usize) -> BaseConsts {
    fn push_i32(w: &mut BitcodeWriter, next_val: &mut usize, v: i64) -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = *next_val;
        *next_val += 1;
        id
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I32]);
    let i32_0 = push_i32(w, next_val, 0);
    let i32_1 = push_i32(w, next_val, 1);
    let i32_4 = push_i32(w, next_val, 4);
    let _i32_8 = push_i32(w, next_val, 8); // wg size X (kept for metadata)
    let _i32_6 = push_i32(w, next_val, 6); // shader model minor (kept for metadata)
    let _i32_11 = push_i32(w, next_val, 11); // DXIL RawBuffer kind (kept for metadata)
    let i32_tid_op = push_i32(w, next_val, DXOP_THREAD_ID);
    let i32_ch_op = push_i32(w, next_val, DXOP_CREATE_HANDLE);
    let i32_rbs_op = push_i32(w, next_val, DXOP_RAW_BUFFER_STORE);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I8]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let i8_0 = *next_val;
    *next_val += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let i8_1 = *next_val;
    *next_val += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
    let i8_15 = *next_val;
    *next_val += 1;

    BaseConsts {
        i32_0,
        i32_1,
        i32_4,
        i32_tid_op,
        i32_ch_op,
        i32_rbs_op,
        i8_0,
        i8_1,
        i8_15,
    }
}

fn emit_cs_metadata_and_vst(w: &mut BitcodeWriter, bc: BaseConsts) {
    let i32_8 = bc.i32_4 + 1;
    let i32_6 = bc.i32_4 + 2;
    let i32_11 = bc.i32_4 + 3;

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 1u64;
    write_str_rec(w, 4, METADATA_STRING, "cs");
    let md_stage = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, bc.i32_1 as u64]);
    let md_one = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, i32_6 as u64]);
    let md_six = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage, md_one, md_six]);
    let md_ver = md;
    md += 1;

    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, i32_8 as u64]);
    let md_wg_x = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_wg_x, md_one, md_one]);
    let md_wg = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, bc.i32_4 as u64]); // kDxilNumThreadsTag = 4
    let md_tag_nt = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_tag_nt, md_wg]);
    let md_props = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, bc.i32_0 as u64]);
    let md_zero = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_FN_MAIN, 0]);
    let md_fn = md;
    md += 1;
    write_str_rec(w, 4, METADATA_STRING, "main");
    let md_name = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_fn, md_name, 0, 0, md_props]);
    let md_ep = md;
    md += 1;

    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, i32_11 as u64]);
    let md_raw_kind = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            md_zero,
            0,
            0,
            md_zero,
            md_zero,
            md_one,
            md_raw_kind,
            0,
            0,
            0,
            0,
        ],
    );
    let md_uav0 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_uav0]);
    let md_uav_list = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[0, md_uav_list, 0, 0]);
    let md_res = md;

    write_str_rec(w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ver - 1]);
    write_str_rec(w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep - 1]);
    write_str_rec(w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res - 1]);
    w.end_subblock(4, mdb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    let entries: &[(u64, &str)] = &[
        (0, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.createHandle"),
        (3, "dx.op.rawBufferStore"),
    ];
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
}

fn compile_dxil_cs_opt(
    env: &TestEnv,
    bitcode: &[u8],
    label: &str,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>, [u32; 3]) {
    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, bitcode);
    let dxbc = build_dxbc_container(&[(b"DXIL", chunk.as_slice())]);
    let wave_target = if env.info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let (kind, compiled, _) = compile_shader_container_to_spirv(
        &dxbc,
        label,
        wave_target,
        None,
        (env.info.vendor_id, env.info.device_id, 1),
        None,
    )
    .unwrap_or_else(|e| panic!("DXIL compile failed ({label}): {e:?}"));
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed ({label}): {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("spv_opt failed ({label}): {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed ({label}): {e:?}"));
    (
        opt,
        to_exec_bindings(&compiled.bindings),
        compiled.workgroup_size,
    )
}

fn dispatch_raw_uav_and_readback(
    exec: &mut D3d12VkExecutor,
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    wg: [u32; 3],
    byte_count: u64,
    label: &str,
) -> Vec<u32> {
    assert_eq!(wg, [8, 1, 1], "{label}: expected workgroup [8, 1, 1]");
    let uav_binding = *bindings
        .iter()
        .find(|b| b.kind == binding_kind_code(DxbcBindingKind::StructuredUav) && b.register == 0)
        .unwrap_or_else(|| panic!("{label}: missing UAV u0 in {bindings:?}"));

    let pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: spirv,
        bindings,
    };
    let resources = [
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: byte_count,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: byte_count,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let commands = [
        D3d12ExecCommand::Dispatch {
            pso_id: 1,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: uav_binding.spirv_binding,
                kind: uav_binding.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 10,
                    offset: 0,
                    size: byte_count,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 11,
            dst_offset: 0,
            src_id: 10,
            src_offset: 0,
            num_bytes: byte_count,
        },
    ];
    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[(11, byte_count as usize)],
            &[],
            &[pso],
            &commands,
            None,
        )
        .unwrap_or_else(|e| panic!("{label}: execute_batch failed: {e:?}"));
    let raw = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 11)
        .expect("missing readback buffer")
        .1;
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// =========================================================================
// Test 1: Un-primed DXIL i64 (zext + add + udiv + urem + icmp + select)
// =========================================================================
fn build_unprimed_i64_dxil() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    emit_module_header_and_types(&mut w);

    let mut next_val = 4usize;
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let bc = emit_base_constants(&mut w, &mut next_val);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I32]);
    let mut push_i32 = |v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = next_val;
        next_val += 1;
        id
    };
    let c_stride_bytes = push_i32(32); // 8 u32 words per thread
    let c_off_16 = push_i32(16);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I64]);
    let mut push_i64 = |v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = next_val;
        next_val += 1;
        id
    };
    let c_base_hi = push_i64(0x0000_0003_0000_0005);
    let c_numer_mul = push_i64(0x0000_0000_0001_0000);
    let c_numer_add = push_i64(0x0000_0005_0000_0009);
    let c_denom = push_i64(0x0000_0002_0000_0003);
    let c_cmp_thresh = push_i64(0x0000_0003_0000_0008);
    let c_pick_bump = push_i64(0x0000_0001_0000_0000);
    let c_shift_32 = push_i64(32);
    w.end_subblock(4, cb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = next_val;

    let tid = emit_call(&mut w, &mut cur, true, 1, &[bc.i32_tid_op, bc.i32_0]);
    let handle = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[bc.i32_ch_op, bc.i8_1, bc.i32_0, bc.i32_0, bc.i8_0],
    );

    // Un-primed i64 math directly after tid/createHandle:
    // tid64 = zext i32 tid -> i64
    let tid64 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, tid), TY_I64, CAST_ZEXT]);
    cur += 1;
    // base64 = tid64 + 0x0000_0003_0000_0005
    let base64 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid64), rel(cur, c_base_hi), BINOP_ADD],
    );
    cur += 1;
    // numer = tid64 * 0x10000 + 0x0000_0005_0000_0009
    let n_scaled = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid64), rel(cur, c_numer_mul), BINOP_MUL],
    );
    cur += 1;
    let numer = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, n_scaled), rel(cur, c_numer_add), BINOP_ADD],
    );
    cur += 1;
    // quot = numer udiv denom, rem = numer urem denom
    let quot = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, numer), rel(cur, c_denom), BINOP_UDIV],
    );
    cur += 1;
    let rem = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, numer), rel(cur, c_denom), BINOP_UREM],
    );
    cur += 1;
    // is_gt = icmp ugt base64, 0x0000_0003_0000_0008
    let is_gt = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, base64), rel(cur, c_cmp_thresh), ICMP_UGT],
    );
    cur += 1;
    // picked = select is_gt, (base64 + 0x1_0000_0000), quot
    let bumped = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, base64), rel(cur, c_pick_bump), BINOP_ADD],
    );
    cur += 1;
    let picked = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, bumped), rel(cur, quot), rel(cur, is_gt)],
    );
    cur += 1;

    let mut split64 = |val: usize| -> (usize, usize) {
        let lo = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, val), TY_I32, CAST_TRUNC]);
        cur += 1;
        let hi64 = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, val), rel(cur, c_shift_32), BINOP_LSHR],
        );
        cur += 1;
        let hi = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CAST,
            &[rel(cur, hi64), TY_I32, CAST_TRUNC],
        );
        cur += 1;
        (lo, hi)
    };
    let (b_lo, b_hi) = split64(base64);
    let (q_lo, q_hi) = split64(quot);
    let (r_lo, r_hi) = split64(rem);
    let (p_lo, p_hi) = split64(picked);

    let out_base = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_stride_bytes), BINOP_MUL],
    );
    cur += 1;
    let out_16 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, out_base), rel(cur, c_off_16), BINOP_ADD],
    );
    cur += 1;

    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            bc.i32_rbs_op,
            handle,
            out_base,
            bc.i32_0,
            b_lo,
            b_hi,
            q_lo,
            q_hi,
            bc.i8_15,
            bc.i32_4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            bc.i32_rbs_op,
            handle,
            out_16,
            bc.i32_0,
            r_lo,
            r_hi,
            p_lo,
            p_hi,
            bc.i8_15,
            bc.i32_4,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    emit_cs_metadata_and_vst(&mut w, bc);
    w.end_subblock(4, mb);
    w.finish()
}

#[test]
fn entry400_dxil_unprimed_i64_arith_div_cmp_select_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("unprimed_i64") else {
        return;
    };
    if !env.supports_i64 {
        eprintln!("[entry400 skip] unprimed_i64: adapter lacks shaderInt64");
        return;
    }

    let (spirv, bindings, wg) =
        compile_dxil_cs_opt(&env, &build_unprimed_i64_dxil(), "entry400_unprimed_i64");
    assert!(
        has_spv_cap(&spirv, CAP_INT64),
        "expected OpCapability Int64"
    );
    assert!(
        !has_spv_cap(&spirv, CAP_FLOAT16),
        "unexpected OpCapability Float16"
    );
    assert!(
        !has_spv_cap(&spirv, CAP_FLOAT64),
        "unexpected OpCapability Float64"
    );

    let out = dispatch_raw_uav_and_readback(
        &mut env.exec,
        spirv,
        bindings,
        wg,
        8 * 32,
        "entry400_unprimed_i64",
    );
    for tid in 0u64..8 {
        let base64 = tid + 0x0000_0003_0000_0005;
        let numer = tid * 0x0000_0000_0001_0000 + 0x0000_0005_0000_0009;
        let denom = 0x0000_0002_0000_0003u64;
        let quot = numer / denom;
        let rem = numer % denom;
        let picked = if base64 > 0x0000_0003_0000_0008 {
            base64 + 0x0000_0001_0000_0000
        } else {
            quot
        };

        let i = (tid * 8) as usize;
        let got_base = u64::from(out[i]) | (u64::from(out[i + 1]) << 32);
        let got_quot = u64::from(out[i + 2]) | (u64::from(out[i + 3]) << 32);
        let got_rem = u64::from(out[i + 4]) | (u64::from(out[i + 5]) << 32);
        let got_picked = u64::from(out[i + 6]) | (u64::from(out[i + 7]) << 32);
        assert_eq!(got_base, base64, "lane {tid} base64");
        assert_eq!(got_quot, quot, "lane {tid} quot");
        assert_eq!(got_rem, rem, "lane {tid} rem");
        assert_eq!(got_picked, picked, "lane {tid} picked");
    }
    eprintln!("[entry400 PASS] unprimed_i64: 8/8 lanes exact (zext/add/mul/udiv/urem/icmp/select)");
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// =========================================================================
// Test 2: Un-primed DXIL f16 (half: fptrunc + fadd + fmul + fcmp + fpext)
// =========================================================================
fn build_unprimed_f16_dxil() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    emit_module_header_and_types(&mut w);

    let mut next_val = 4usize;
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let bc = emit_base_constants(&mut w, &mut next_val);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I32]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 4 u32 words per lane
    let c_stride_bytes = next_val;
    next_val += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_FLOAT]);
    let mut push_f32 = |v: f32| -> usize {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(v.to_bits())]);
        let id = next_val;
        next_val += 1;
        id
    };
    let c_f32_1p5 = push_f32(1.5);
    // 1.0 + 2^-12 rounds down to 1.0 in binary16 (only 10 mantissa bits!)
    let c_f32_round_down = push_f32(1.0 + 1.0 / 4096.0);
    // 1.0 + 2^-10 is exact in binary16
    let c_f32_exact_ulp = push_f32(1.0 + 1.0 / 1024.0);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_HALF]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3400]); // 0.25 in binary16
    let c_h_0p25 = next_val;
    next_val += 1;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x4000]); // 2.0 in binary16
    let c_h_2p0 = next_val;
    next_val += 1;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x4600]); // 6.0 in binary16
    let c_h_6p0 = next_val;
    next_val += 1;
    w.end_subblock(4, cb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = next_val;

    let tid = emit_call(&mut w, &mut cur, true, 1, &[bc.i32_tid_op, bc.i32_0]);
    let handle = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[bc.i32_ch_op, bc.i8_1, bc.i32_0, bc.i32_0, bc.i8_0],
    );

    let tid_f32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, tid), TY_FLOAT, CAST_SITOFP],
    );
    cur += 1;
    let a_f32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid_f32), rel(cur, c_f32_1p5), BINOP_ADD],
    );
    cur += 1;
    // Un-primed half instructions!
    let h_a = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, a_f32), TY_HALF, CAST_FPTRUNC],
    );
    cur += 1;
    let h_b = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, h_a), rel(cur, c_h_0p25), BINOP_ADD],
    );
    cur += 1;
    let h_c = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, h_b), rel(cur, c_h_2p0), BINOP_MUL],
    );
    cur += 1;
    let h_gt = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, h_c), rel(cur, c_h_6p0), FCMP_OGT],
    );
    cur += 1;
    let c_sel = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, bc.i32_1), rel(cur, bc.i32_0), rel(cur, h_gt)],
    );
    cur += 1;
    let out_c_f32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, h_c), TY_FLOAT, CAST_FPEXT],
    );
    cur += 1;

    // Precision check: f32 -> half -> f32
    let h_round = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, c_f32_round_down), TY_HALF, CAST_FPTRUNC],
    );
    cur += 1;
    let out_round_f32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, h_round), TY_FLOAT, CAST_FPEXT],
    );
    cur += 1;
    let h_ulp = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, c_f32_exact_ulp), TY_HALF, CAST_FPTRUNC],
    );
    cur += 1;
    let out_ulp_f32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, h_ulp), TY_FLOAT, CAST_FPEXT],
    );
    cur += 1;

    // Bitcast floats to i32 for rawBufferStore.i32
    let mut to_bits = |val: usize| -> usize {
        let out = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, val), TY_I32, 11]); // bitcast
        cur += 1;
        out
    };
    let w0 = to_bits(out_c_f32);
    let w1 = to_bits(out_round_f32);
    let w2 = to_bits(out_ulp_f32);

    let out_base = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_stride_bytes), BINOP_MUL],
    );
    cur += 1;
    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            bc.i32_rbs_op,
            handle,
            out_base,
            bc.i32_0,
            w0,
            w1,
            w2,
            c_sel,
            bc.i8_15,
            bc.i32_4,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    emit_cs_metadata_and_vst(&mut w, bc);
    w.end_subblock(4, mb);
    w.finish()
}

#[test]
fn entry400_dxil_unprimed_f16_half_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("unprimed_f16") else {
        return;
    };
    if !env.supports_f16 {
        eprintln!("[entry400 skip] unprimed_f16: adapter lacks shaderFloat16");
        return;
    }

    let (spirv, bindings, wg) =
        compile_dxil_cs_opt(&env, &build_unprimed_f16_dxil(), "entry400_unprimed_f16");
    assert!(
        has_spv_cap(&spirv, CAP_FLOAT16),
        "expected OpCapability Float16"
    );
    assert!(
        !has_spv_cap(&spirv, CAP_INT64),
        "unexpected OpCapability Int64"
    );
    assert!(
        !has_spv_cap(&spirv, CAP_FLOAT64),
        "unexpected OpCapability Float64"
    );

    let out = dispatch_raw_uav_and_readback(
        &mut env.exec,
        spirv,
        bindings,
        wg,
        8 * 16,
        "entry400_unprimed_f16",
    );
    for tid in 0u32..8 {
        let i = (tid * 4) as usize;
        let got_c = f32::from_bits(out[i]);
        let got_round = f32::from_bits(out[i + 1]);
        let got_ulp = f32::from_bits(out[i + 2]);
        let got_cmp = out[i + 3];

        let expected_c = ((tid as f32) + 1.5 + 0.25) * 2.0;
        let expected_cmp = u32::from(expected_c > 6.0);
        assert_eq!(got_c, expected_c, "lane {tid} h_c");
        assert_eq!(
            got_round, 1.0,
            "lane {tid} f16 round-to-even expected 1.0 for 1.0 + 2^-12, got {got_round}"
        );
        assert_eq!(
            got_ulp,
            1.0 + 1.0 / 1024.0,
            "lane {tid} f16 exact ULP 1.0 + 2^-10"
        );
        assert_eq!(got_cmp, expected_cmp, "lane {tid} h_c > 6.0");
    }
    eprintln!("[entry400 PASS] unprimed_f16: 8/8 lanes exact (fptrunc/fadd/fmul/fcmp/fpext + f16 rounding)");
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// =========================================================================
// Test 3: Un-primed DXIL f64 (double: fpext + fadd + fsub + fmul + fptosi)
// =========================================================================
fn build_unprimed_f64_dxil() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    emit_module_header_and_types(&mut w);

    let mut next_val = 4usize;
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let bc = emit_base_constants(&mut w, &mut next_val);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I32]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 4 u32 words per lane
    let c_stride_bytes = next_val;
    next_val += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_DOUBLE]);
    let mut push_f64 = |v: f64| -> usize {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[v.to_bits()]);
        let id = next_val;
        next_val += 1;
        id
    };
    let c_d_1p0 = push_f64(1.0);
    let c_d_1e_m12 = push_f64(1e-12);
    let c_d_1e_p12 = push_f64(1e12);
    let c_d_0p5 = push_f64(0.5);
    let c_d_base_hi = push_f64(16_777_216.0 + 3.0); // 2^24 + 3 (unrepresentable as odd in f32!)
    w.end_subblock(4, cb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = next_val;

    let tid = emit_call(&mut w, &mut cur, true, 1, &[bc.i32_tid_op, bc.i32_0]);
    let handle = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[bc.i32_ch_op, bc.i8_1, bc.i32_0, bc.i32_0, bc.i8_0],
    );

    // Un-primed double instructions directly after tid/createHandle:
    // tid_d = sitofp i32 tid -> double
    let tid_d = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, tid), TY_DOUBLE, CAST_SITOFP],
    );
    cur += 1;
    // eps = (1.0 + tid_d) * 1e-12
    let tid_p1 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid_d), rel(cur, c_d_1p0), BINOP_ADD],
    );
    cur += 1;
    let eps = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid_p1), rel(cur, c_d_1e_m12), BINOP_MUL],
    );
    cur += 1;
    // sum_d = 1.0 + eps  (REQUIRES >24-bit mantissa; f32 drops eps completely!)
    let sum_d = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, c_d_1p0), rel(cur, eps), BINOP_ADD],
    );
    cur += 1;
    // diff_d = sum_d - 1.0, scaled_d = diff_d * 1e12 + 0.5 -> fptosi == tid + 1
    let diff_d = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, sum_d), rel(cur, c_d_1p0), BINOP_SUB],
    );
    cur += 1;
    let scaled_d = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, diff_d), rel(cur, c_d_1e_p12), BINOP_MUL],
    );
    cur += 1;
    let rounded_d = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, scaled_d), rel(cur, c_d_0p5), BINOP_ADD],
    );
    cur += 1;
    let out_small_i = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, rounded_d), TY_I32, CAST_FPTOSI],
    );
    cur += 1;

    // Odd integer above 2^24: (16777216.0 + 3.0) + tid_d -> fptosi
    let big_d = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, c_d_base_hi), rel(cur, tid_d), BINOP_ADD],
    );
    cur += 1;
    let out_big_i = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, big_d), TY_I32, CAST_FPTOSI],
    );
    cur += 1;

    // f64 compare distinguishing 1.0 + eps > 1.0
    let cmp_gt = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, sum_d), rel(cur, c_d_1p0), FCMP_OGT],
    );
    cur += 1;
    let out_cmp = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, bc.i32_1), rel(cur, bc.i32_0), rel(cur, cmp_gt)],
    );
    cur += 1;

    let out_base = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_stride_bytes), BINOP_MUL],
    );
    cur += 1;
    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            bc.i32_rbs_op,
            handle,
            out_base,
            bc.i32_0,
            out_small_i,
            out_big_i,
            out_cmp,
            bc.i32_1,
            bc.i8_15,
            bc.i32_4,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    emit_cs_metadata_and_vst(&mut w, bc);
    w.end_subblock(4, mb);
    w.finish()
}

#[test]
fn entry400_dxil_unprimed_f64_double_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("unprimed_f64") else {
        return;
    };
    if !env.supports_f64 {
        eprintln!("[entry400 skip] unprimed_f64: adapter lacks shaderFloat64");
        return;
    }

    let (spirv, bindings, wg) =
        compile_dxil_cs_opt(&env, &build_unprimed_f64_dxil(), "entry400_unprimed_f64");
    assert!(
        has_spv_cap(&spirv, CAP_FLOAT64),
        "expected OpCapability Float64"
    );
    assert!(
        !has_spv_cap(&spirv, CAP_INT64),
        "unexpected OpCapability Int64"
    );
    assert!(
        !has_spv_cap(&spirv, CAP_FLOAT16),
        "unexpected OpCapability Float16"
    );

    let out = dispatch_raw_uav_and_readback(
        &mut env.exec,
        spirv,
        bindings,
        wg,
        8 * 16,
        "entry400_unprimed_f64",
    );
    for tid in 0u32..8 {
        let i = (tid * 4) as usize;
        let got_small = out[i];
        let got_big = out[i + 1];
        let got_cmp = out[i + 2];
        let got_sentinel = out[i + 3];

        assert_eq!(
            got_small,
            tid + 1,
            "lane {tid}: 1.0 + {}e-12 lost precision (expected {}, got {got_small})",
            tid + 1,
            tid + 1
        );
        assert_eq!(
            got_big,
            16_777_219 + tid,
            "lane {tid}: 2^24 + 3 + tid precision mismatch"
        );
        assert_eq!(got_cmp, 1, "lane {tid}: f64 (1.0 + eps > 1.0) must be 1");
        assert_eq!(got_sentinel, 1, "lane {tid}: sentinel");
    }
    eprintln!(
        "[entry400 PASS] unprimed_f64: 8/8 lanes exact (1.0 + 1e-12 and 2^24 + 3 preserved on GPU)"
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// =========================================================================
// Test 4: MSAA 4x Color + Depth Resolve & Texture2DMS per-sample readback
// =========================================================================
fn compile_hlsl_dxbc_stage(
    label: &str,
    hlsl: &str,
    entry: &str,
    target: &str,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label}: compile_hlsl_to_dxbc failed: {e}"));
    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("{label}: compile_dxbc_to_spirv failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed: {e}"));
    let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed: {e}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed: {e}"));
    (opt, to_exec_bindings(&compiled.bindings))
}

fn default_gfx_pso(
    id: u64,
    vs: Vec<u32>,
    ps: Vec<u32>,
    sample_count: u32,
    depth_enable: bool,
    depth_write: bool,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: true,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func: D3D12_CMP_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count,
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
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        dsv_format,
    }
}

fn read_rgba_rows(raw: &[u8], width: u32, height: u32, row_pitch: u32) -> Vec<[u8; 4]> {
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let base = (y * row_pitch) as usize;
        for x in 0..width {
            let p = base + (x * 4) as usize;
            out.push([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
        }
    }
    out
}

fn read_f32_rows(raw: &[u8], width: u32, height: u32, row_pitch: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let base = (y * row_pitch) as usize;
        for x in 0..width {
            let p = base + (x * 4) as usize;
            out.push(f32::from_le_bytes([
                raw[p],
                raw[p + 1],
                raw[p + 2],
                raw[p + 3],
            ]));
        }
    }
    out
}

#[test]
fn entry400_msaa4x_color_depth_resolve_and_per_sample_readback_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("msaa4x_resolve") else {
        return;
    };
    if !env.supports_sample_rate_shading {
        eprintln!("[entry400 skip] msaa4x_resolve: adapter lacks sampleRateShading");
        return;
    }

    const W: u32 = 16;
    const H: u32 = 16;
    const SAMPLES: u32 = 4;
    const ROW_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const BUF_SZ: u64 = (ROW_PITCH * H) as u64;

    let vs_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p;
    if (vid == 0) p = float2(-1.0, -1.0);
    else if (vid == 1) p = float2(3.0, -1.0);
    else p = float2(-1.0, 3.0);
    return float4(p, 0.25, 1.0);
}
"#;
    // Left half diagonal triangle (partial sub-pixel MSAA coverage!)
    let vs_diag_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p;
    if (vid == 0) p = float2(-1.0, -1.0);
    else if (vid == 1) p = float2(-0.02, -1.0);
    else p = float2(-0.98, 1.0);
    return float4(p, 0.25, 1.0);
}
"#;
    let ps_diag_hlsl = r#"
float4 PSMain() : SV_Target0 {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;
    // Right half (x >= 8): distinct color AND distinct depth per sample index!
    let ps_persample_hlsl = r#"
struct PSOut {
    float4 col : SV_Target0;
    float depth : SV_Depth;
};
PSOut PSMain(float4 pos : SV_Position, uint s : SV_SampleIndex) {
    PSOut o;
    if (pos.x < 8.0) discard;
    if (s == 0u)      { o.col = float4(1.0, 0.0, 0.0, 1.0); o.depth = 0.20; }
    else if (s == 1u) { o.col = float4(0.0, 1.0, 0.0, 1.0); o.depth = 0.40; }
    else if (s == 2u) { o.col = float4(0.0, 0.0, 1.0, 1.0); o.depth = 0.60; }
    else              { o.col = float4(1.0, 1.0, 0.0, 1.0); o.depth = 0.80; }
    return o;
}
"#;
    // Compute shader reads all 4 samples of Texture2DMS<float4, 4> into a flat buffer
    let cs_load_hlsl = r#"
Texture2DMS<float4, 4> g_msaa : register(t0);
RWStructuredBuffer<uint> g_out : register(u0);

[numthreads(16, 16, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint base = (tid.y * 16u + tid.x) * 4u;
    [unroll]
    for (uint s = 0u; s < 4u; ++s) {
        float4 c = g_msaa.Load(int2(tid.xy), int(s));
        uint r = (uint)round(saturate(c.r) * 255.0);
        uint g = (uint)round(saturate(c.g) * 255.0);
        uint b = (uint)round(saturate(c.b) * 255.0);
        uint a = (uint)round(saturate(c.a) * 255.0);
        g_out[base + s] = r | (g << 8u) | (b << 16u) | (a << 24u);
    }
}
"#;

    let (vs_fs, _) = compile_hlsl_dxbc_stage("entry400_vs_fs", vs_hlsl, "VSMain", "vs_5_0");
    let (vs_diag, _) =
        compile_hlsl_dxbc_stage("entry400_vs_diag", vs_diag_hlsl, "VSMain", "vs_5_0");
    let (ps_diag, _) =
        compile_hlsl_dxbc_stage("entry400_ps_diag", ps_diag_hlsl, "PSMain", "ps_5_0");
    let (ps_per, _) =
        compile_hlsl_dxbc_stage("entry400_ps_per", ps_persample_hlsl, "PSMain", "ps_5_0");
    let (cs_load, cs_bindings) =
        compile_hlsl_dxbc_stage("entry400_cs_load", cs_load_hlsl, "CSMain", "cs_5_0");
    let b_msaa = *cs_bindings
        .iter()
        .find(|b| b.kind == binding_kind_code(DxbcBindingKind::TextureSrv) && b.register == 0)
        .expect("cs t0");
    let b_out = *cs_bindings
        .iter()
        .find(|b| b.kind == binding_kind_code(DxbcBindingKind::StructuredUav) && b.register == 0)
        .expect("cs u0");

    let has_min = (env.depth_resolve_modes & VK_RESOLVE_MODE_MIN_BIT) != 0;
    let has_max = (env.depth_resolve_modes & VK_RESOLVE_MODE_MAX_BIT) != 0;
    let has_s0 = (env.depth_resolve_modes & VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) != 0;

    let sample_buf_bytes = (W * H * SAMPLES * 4) as u64;
    let resources = [
        // 1: MSAA 4x color, 2: MSAA 4x depth
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                sample_count: SAMPLES,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                sample_count: SAMPLES,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        // 3: Resolved 1x color, 4/5/6: Resolved 1x depth (Min / Max / Sample0)
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        // Readbacks: 10=color, 11=d_min, 12=d_max, 13=d_s0, 14=samples_uav, 15=samples_rb
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_SZ,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_SZ,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 12,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_SZ,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 13,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_SZ,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 14,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: sample_buf_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 15,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: sample_buf_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let gfx_psos = [
        default_gfx_pso(
            1,
            vs_diag,
            ps_diag,
            SAMPLES,
            true,
            true,
            DXGI_FORMAT_D32_FLOAT,
        ),
        default_gfx_pso(2, vs_fs, ps_per, SAMPLES, true, true, DXGI_FORMAT_D32_FLOAT),
    ];
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 10,
        cs_spirv: cs_load,
        bindings: cs_bindings,
    };

    let rt_msaa = D3d12ExecRenderTarget {
        resource_id: 1,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let ds_msaa = D3d12ExecRenderTarget {
        resource_id: 2,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let mut cmds = vec![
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
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_msaa],
            dsv: Some(ds_msaa),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Compute shader per-sample readback via Texture2DMS<float4, 4>.Load(xy, s)
        D3d12ExecCommand::Dispatch {
            pso_id: 10,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_msaa.spirv_binding,
                    kind: b_msaa.kind,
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
                    spirv_binding: b_out.spirv_binding,
                    kind: b_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 14,
                        offset: 0,
                        size: sample_buf_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 15,
            dst_offset: 0,
            src_id: 14,
            src_offset: 0,
            num_bytes: sample_buf_bytes,
        },
        // Hardware MSAA 4x color resolve (ResolveSubresource average)
        D3d12ExecCommand::ResolveSubresource {
            dst_id: 3,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 1,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 10,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 3,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let mut readback_reqs = vec![(10u64, BUF_SZ as usize), (15, sample_buf_bytes as usize)];
    if has_min {
        cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 2,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::Min,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 11,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 4,
            src_mip: 0,
            src_array_slice: 0,
        });
        readback_reqs.push((11, BUF_SZ as usize));
    }
    if has_max {
        cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 5,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 2,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::Max,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 12,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 5,
            src_mip: 0,
            src_array_slice: 0,
        });
        readback_reqs.push((12, BUF_SZ as usize));
    }
    if has_s0 {
        cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 6,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 2,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::SampleZero,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 13,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 6,
            src_mip: 0,
            src_array_slice: 0,
        });
        readback_reqs.push((13, BUF_SZ as usize));
    }

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &readback_reqs,
            &gfx_psos,
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("msaa4x execute_batch");
    let readbacks = &res.readback_buffers;

    let color_rb = read_rgba_rows(
        &readbacks.iter().find(|(id, _)| *id == 10).unwrap().1,
        W,
        H,
        ROW_PITCH,
    );
    let samples_raw = &readbacks.iter().find(|(id, _)| *id == 15).unwrap().1;
    let samples_u32: Vec<u32> = samples_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // Right half (x >= 8): verify all 4 Texture2DMS samples are distinct AND exact!
    let expected_samples: [u32; 4] = [
        0xFF00_00FF, // s0: red
        0xFF00_FF00, // s1: green
        0xFFFF_0000, // s2: blue
        0xFF00_FFFF, // s3: yellow
    ];
    for y in 0..H {
        for x in 8..W {
            let base = ((y * W + x) * 4) as usize;
            for (s, &exp) in expected_samples.iter().enumerate() {
                assert_eq!(
                    samples_u32[base + s],
                    exp,
                    "right-half ({x},{y}) sample {s} mismatch"
                );
            }
            let c = color_rb[(y * W + x) as usize];
            assert!(
                c[0].abs_diff(128) <= 2
                    && c[1].abs_diff(128) <= 2
                    && c[2].abs_diff(64) <= 2
                    && c[3] == 255,
                "right-half ({x},{y}) resolved avg mismatch: {c:?}"
            );
        }
    }

    // Left half (x < 8): find real partial sub-pixel coverage along the diagonal edge!
    let mut partial_pixels = 0usize;
    let mut first_partial = None;
    for y in 0..H {
        for x in 0..8u32 {
            let base = ((y * W + x) * 4) as usize;
            let red_count = (0..4usize)
                .filter(|&s| (samples_u32[base + s] & 0xFF) > 200)
                .count();
            if (1..=3).contains(&red_count) {
                partial_pixels += 1;
                if first_partial.is_none() {
                    first_partial = Some((x, y, red_count, samples_u32[base]));
                }
                let c = color_rb[(y * W + x) as usize];
                let expected_r = ((red_count as u32 * 255) / 4) as u8;
                assert!(
                    c[0].abs_diff(expected_r) <= 3 && c[1] == 0 && c[2] == 0 && c[3] == 255,
                    "partial ({x},{y}) red_count={red_count} resolved={c:?} expected_r={expected_r}"
                );
            }
        }
    }
    assert!(
        partial_pixels > 0,
        "expected partial sub-pixel MSAA coverage pixels on left diagonal edge"
    );

    if has_min {
        let d_min = read_f32_rows(
            &readbacks.iter().find(|(id, _)| *id == 11).unwrap().1,
            W,
            H,
            ROW_PITCH,
        );
        for y in 0..H {
            for x in 8..W {
                let v = d_min[(y * W + x) as usize];
                assert!(
                    (v - 0.20).abs() < 1e-4,
                    "right-half ({x},{y}) depth Min={v}, expected 0.20"
                );
            }
        }
        if let Some((px, py, _, _)) = first_partial {
            let v = d_min[(py * W + px) as usize];
            assert!(
                (v - 0.25).abs() < 1e-4,
                "partial ({px},{py}) depth Min={v}, expected 0.25"
            );
        }
    }
    if has_max {
        let d_max = read_f32_rows(
            &readbacks.iter().find(|(id, _)| *id == 12).unwrap().1,
            W,
            H,
            ROW_PITCH,
        );
        for y in 0..H {
            for x in 8..W {
                let v = d_max[(y * W + x) as usize];
                assert!(
                    (v - 0.80).abs() < 1e-4,
                    "right-half ({x},{y}) depth Max={v}, expected 0.80"
                );
            }
        }
        if let Some((px, py, _, _)) = first_partial {
            let v = d_max[(py * W + px) as usize];
            assert!(
                (v - 1.0).abs() < 1e-4,
                "partial ({px},{py}) depth Max={v}, expected 1.0"
            );
        }
    }
    if has_s0 {
        let d_s0 = read_f32_rows(
            &readbacks.iter().find(|(id, _)| *id == 13).unwrap().1,
            W,
            H,
            ROW_PITCH,
        );
        for y in 0..H {
            for x in 8..W {
                let v = d_s0[(y * W + x) as usize];
                assert!(
                    (v - 0.20).abs() < 1e-4,
                    "right-half ({x},{y}) depth Sample0={v}, expected 0.20"
                );
            }
        }
        if let Some((px, py, _, s0_col)) = first_partial {
            let v = d_s0[(py * W + px) as usize];
            let exp_d = if (s0_col & 0xFF) > 200 { 0.25 } else { 1.0 };
            assert!(
                (v - exp_d).abs() < 1e-4,
                "partial ({px},{py}) depth Sample0={v}, expected {exp_d} matching color sample 0"
            );
        }
    }
    eprintln!(
        "[entry400 PASS] msaa4x_resolve: partial_pixels={partial_pixels} has_min={has_min} has_max={has_max} has_s0={has_s0}"
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// =========================================================================
// Test 5: Multi-mip 2D, 2D-Array slice, and 3D-Volume sub-box copies
// =========================================================================
fn pack_padded_rgba(
    width: u32,
    height: u32,
    depth: u32,
    pitch: u32,
    gen: impl Fn(u32, u32, u32) -> [u8; 4],
) -> Vec<u8> {
    let slice_bytes = (pitch * height) as usize;
    let mut out = vec![0u8; slice_bytes * depth as usize];
    for z in 0..depth {
        for y in 0..height {
            let base = z as usize * slice_bytes + (y * pitch) as usize;
            for x in 0..width {
                let p = base + (x * 4) as usize;
                let px = gen(x, y, z);
                out[p..p + 4].copy_from_slice(&px);
            }
        }
    }
    out
}

#[test]
fn entry400_subbox_copy_texture_region_mip_array_3d_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("subbox_copy_region") else {
        return;
    };

    const PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let sentinel = [0xDEu8, 0xAD, 0xBE, 0xEF];
    let src_2d_px = |x: u32, y: u32, tag: u32| -> [u8; 4] {
        [
            ((tag * 37 + x * 13) & 0xFF) as u8,
            ((tag * 53 + y * 19) & 0xFF) as u8,
            ((tag * 17 + x * 7 + y * 11) & 0xFF) as u8,
            0xFF,
        ]
    };
    let src_3d_px = |x: u32, y: u32, z: u32, mip: u32| -> [u8; 4] {
        [
            ((mip * 61 + x * 29 + 3) & 0xFF) as u8,
            ((mip * 47 + y * 31 + 7) & 0xFF) as u8,
            ((mip * 23 + z * 37 + 11) & 0xFF) as u8,
            0xFF,
        ]
    };

    // 1) Multi-mip 2D: 16x16 with 3 mips (16x16, 8x8, 4x4). Copy 3x3 on mip 1 (2,3)->(4,2)
    // 2) 2D Array: 16x16 x 4 slices. Copy 4x3 slice 2 (5,6) -> slice 1 (3,7)
    // 3) 3D Volume: 8x8x8 with 2 mips (8x8x8, 4x4x4).
    //    Copy 3x2x3 on mip 0 (1,2,3)->(4,3,2) AND 2x2x2 on mip 1 (1,1,1)->(2,0,2)
    let mip0_16_sz = (PITCH * 16) as usize;
    let mip1_8_sz = (PITCH * 8) as usize;
    let mip2_4_sz = (PITCH * 4) as usize;
    let vol0_sz = (PITCH * 8 * 8) as usize;
    let vol1_sz = (PITCH * 4 * 4) as usize;

    let sent_16 = pack_padded_rgba(16, 16, 1, PITCH, |_, _, _| sentinel);
    let sent_8 = pack_padded_rgba(8, 8, 1, PITCH, |_, _, _| sentinel);
    let sent_4 = pack_padded_rgba(4, 4, 1, PITCH, |_, _, _| sentinel);
    let src_m1 = pack_padded_rgba(8, 8, 1, PITCH, |x, y, _| src_2d_px(x, y, 1));
    let src_arr2 = pack_padded_rgba(16, 16, 1, PITCH, |x, y, _| src_2d_px(x, y, 2));
    let sent_vol0 = pack_padded_rgba(8, 8, 8, PITCH, |_, _, _| sentinel);
    let sent_vol1 = pack_padded_rgba(4, 4, 4, PITCH, |_, _, _| sentinel);
    let src_vol0 = pack_padded_rgba(8, 8, 8, PITCH, |x, y, z| src_3d_px(x, y, z, 0));
    let src_vol1 = pack_padded_rgba(4, 4, 4, PITCH, |x, y, z| src_3d_px(x, y, z, 1));

    let resources = [
        // Textures
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 16,
                height: 16,
                mip_levels: 3,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 16,
                height: 16,
                mip_levels: 3,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3,
                width: 16,
                height: 16,
                depth_or_array_size: 4,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3,
                width: 16,
                height: 16,
                depth_or_array_size: 4,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 4,
                width: 8,
                height: 8,
                depth_or_array_size: 8,
                mip_levels: 2,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 4,
                width: 8,
                height: 8,
                depth_or_array_size: 8,
                mip_levels: 2,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        // Upload buffers
        D3d12ExecResourceSpec {
            id: 20,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip0_16_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 21,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip1_8_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 22,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip2_4_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 23,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip1_8_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 24,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip0_16_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 25,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vol0_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 26,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vol1_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 27,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vol0_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 28,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vol1_sz as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        // Readback buffers
        D3d12ExecResourceSpec {
            id: 40,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip0_16_sz as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 41,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip1_8_sz as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 42,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip2_4_sz as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 43,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: (mip0_16_sz * 4) as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 44,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vol0_sz as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 45,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vol1_sz as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let uploads: Vec<(u64, &[u8])> = vec![
        (20, &sent_16),
        (21, &sent_8),
        (22, &sent_4),
        (23, &src_m1),
        (24, &src_arr2),
        (25, &sent_vol0),
        (26, &sent_vol1),
        (27, &src_vol0),
        (28, &src_vol1),
    ];
    let readback_reqs = [
        (40u64, mip0_16_sz),
        (41, mip1_8_sz),
        (42, mip2_4_sz),
        (43, mip0_16_sz * 4),
        (44, vol0_sz),
        (45, vol1_sz),
    ];

    let mut cmds = vec![
        // Seed dst 2D mips 0/1/2 with sentinel, src 2D mip 1 with pattern
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 2,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 20,
            src_offset: 0,
            row_pitch: PITCH,
            width: 16,
            height: 16,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 2,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 21,
            src_offset: 0,
            row_pitch: PITCH,
            width: 8,
            height: 8,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 2,
            dst_mip: 2,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 22,
            src_offset: 0,
            row_pitch: PITCH,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 1,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 23,
            src_offset: 0,
            row_pitch: PITCH,
            width: 8,
            height: 8,
            depth: 1,
        },
        // Seed dst 2D array slices 0..4 with sentinel, src array slice 2 with pattern
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 20,
            src_offset: 0,
            row_pitch: PITCH,
            width: 16,
            height: 16,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 4,
            dst_mip: 0,
            dst_array_slice: 1,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 20,
            src_offset: 0,
            row_pitch: PITCH,
            width: 16,
            height: 16,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 4,
            dst_mip: 0,
            dst_array_slice: 2,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 20,
            src_offset: 0,
            row_pitch: PITCH,
            width: 16,
            height: 16,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 4,
            dst_mip: 0,
            dst_array_slice: 3,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 20,
            src_offset: 0,
            row_pitch: PITCH,
            width: 16,
            height: 16,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 3,
            dst_mip: 0,
            dst_array_slice: 2,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 24,
            src_offset: 0,
            row_pitch: PITCH,
            width: 16,
            height: 16,
            depth: 1,
        },
        // Seed dst 3D mips 0/1 with sentinel, src 3D mips 0/1 with pattern
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 6,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 25,
            src_offset: 0,
            row_pitch: PITCH,
            width: 8,
            height: 8,
            depth: 8,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 6,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 26,
            src_offset: 0,
            row_pitch: PITCH,
            width: 4,
            height: 4,
            depth: 4,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 5,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 27,
            src_offset: 0,
            row_pitch: PITCH,
            width: 8,
            height: 8,
            depth: 8,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 5,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 28,
            src_offset: 0,
            row_pitch: PITCH,
            width: 4,
            height: 4,
            depth: 4,
        },
        // Sub-box CopyTextureToTextureRegion calls with non-zero src & dst offsets!
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 2,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_offset: [4, 2, 0],
            src_id: 1,
            src_mip: 1,
            src_array_slice: 0,
            src_offset: [2, 3, 0],
            extent: [3, 3, 1],
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 4,
            dst_mip: 0,
            dst_array_slice: 1,
            dst_offset: [3, 7, 0],
            src_id: 3,
            src_mip: 0,
            src_array_slice: 2,
            src_offset: [5, 6, 0],
            extent: [4, 3, 1],
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 6,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [4, 3, 2],
            src_id: 5,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [1, 2, 3],
            extent: [3, 2, 3],
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 6,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_offset: [2, 0, 2],
            src_id: 5,
            src_mip: 1,
            src_array_slice: 0,
            src_offset: [1, 1, 1],
            extent: [2, 2, 2],
        },
        // Readbacks
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 40,
            dst_offset: 0,
            row_pitch: PITCH,
            width: 16,
            height: 16,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 41,
            dst_offset: 0,
            row_pitch: PITCH,
            width: 8,
            height: 8,
            src_tex_id: 2,
            src_mip: 1,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 42,
            dst_offset: 0,
            row_pitch: PITCH,
            width: 4,
            height: 4,
            src_tex_id: 2,
            src_mip: 2,
            src_array_slice: 0,
        },
    ];
    for s in 0..4u32 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43,
            dst_offset: (s * PITCH * 16) as u64,
            row_pitch: PITCH,
            width: 16,
            height: 16,
            src_tex_id: 4,
            src_mip: 0,
            src_array_slice: s,
        });
    }
    for z in 0..8u32 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 44,
            dst_offset: (z * PITCH * 8) as u64,
            row_pitch: PITCH,
            width: 8,
            height: 8,
            src_tex_id: 6,
            src_mip: 0,
            src_array_slice: z,
        });
    }
    for z in 0..4u32 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 45,
            dst_offset: (z * PITCH * 4) as u64,
            row_pitch: PITCH,
            width: 4,
            height: 4,
            src_tex_id: 6,
            src_mip: 1,
            src_array_slice: z,
        });
    }

    let res = env
        .exec
        .execute_batch(&resources, &uploads, &readback_reqs, &[], &[], &cmds, None)
        .expect("subbox_copy_region execute_batch");
    let readbacks = &res.readback_buffers;

    // Check 2D mips 0 & 2 completely untouched
    let rb_m0 = read_rgba_rows(
        &readbacks.iter().find(|(id, _)| *id == 40).unwrap().1,
        16,
        16,
        PITCH,
    );
    assert!(
        rb_m0.iter().all(|&p| p == sentinel),
        "dst 2D mip 0 modified"
    );
    let rb_m2 = read_rgba_rows(
        &readbacks.iter().find(|(id, _)| *id == 42).unwrap().1,
        4,
        4,
        PITCH,
    );
    assert!(
        rb_m2.iter().all(|&p| p == sentinel),
        "dst 2D mip 2 modified"
    );

    // Check 2D mip 1 sub-box + borders
    let rb_m1 = read_rgba_rows(
        &readbacks.iter().find(|(id, _)| *id == 41).unwrap().1,
        8,
        8,
        PITCH,
    );
    for y in 0..8u32 {
        for x in 0..8u32 {
            let got = rb_m1[(y * 8 + x) as usize];
            let exp = if (4..7).contains(&x) && (2..5).contains(&y) {
                src_2d_px(2 + (x - 4), 3 + (y - 2), 1)
            } else {
                sentinel
            };
            assert_eq!(got, exp, "2D mip 1 ({x},{y}) mismatch");
        }
    }

    // Check 2D array slices 0..4
    let raw_arr = &readbacks.iter().find(|(id, _)| *id == 43).unwrap().1;
    for s in 0..4u32 {
        let slice = read_rgba_rows(&raw_arr[(s as usize * mip0_16_sz)..], 16, 16, PITCH);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let got = slice[(y * 16 + x) as usize];
                let exp = if s == 1 && (3..7).contains(&x) && (7..10).contains(&y) {
                    src_2d_px(5 + (x - 3), 6 + (y - 7), 2)
                } else {
                    sentinel
                };
                assert_eq!(got, exp, "2D array slice {s} ({x},{y}) mismatch");
            }
        }
    }

    // Check 3D volume mip 0 (8x8x8)
    let raw_v0 = &readbacks.iter().find(|(id, _)| *id == 44).unwrap().1;
    for z in 0..8u32 {
        let slice = read_rgba_rows(&raw_v0[(z * PITCH * 8) as usize..], 8, 8, PITCH);
        for y in 0..8u32 {
            for x in 0..8u32 {
                let got = slice[(y * 8 + x) as usize];
                let exp = if (4..7).contains(&x) && (3..5).contains(&y) && (2..5).contains(&z) {
                    src_3d_px(1 + (x - 4), 2 + (y - 3), 3 + (z - 2), 0)
                } else {
                    sentinel
                };
                assert_eq!(got, exp, "3D mip 0 ({x},{y},{z}) mismatch");
            }
        }
    }

    // Check 3D volume mip 1 (4x4x4)
    let raw_v1 = &readbacks.iter().find(|(id, _)| *id == 45).unwrap().1;
    for z in 0..4u32 {
        let slice = read_rgba_rows(&raw_v1[(z * PITCH * 4) as usize..], 4, 4, PITCH);
        for y in 0..4u32 {
            for x in 0..4u32 {
                let got = slice[(y * 4 + x) as usize];
                let exp = if (2..4).contains(&x) && (0..2).contains(&y) && (2..4).contains(&z) {
                    src_3d_px(1 + (x - 2), 1 + y, 1 + (z - 2), 1)
                } else {
                    sentinel
                };
                assert_eq!(got, exp, "3D mip 1 ({x},{y},{z}) mismatch");
            }
        }
    }

    eprintln!("[entry400 PASS] subbox_copy_region: 2D multi-mip, 2D array slice, and 3D mip0/mip1 sub-box copies + borders exact");
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
