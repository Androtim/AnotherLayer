//! Entry #393: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. Entry #392 natural HLSL `int64_t` / `uint64_t` arithmetic (`cs_6_6`):
//!    negation with borrow, carry add, borrow sub, 64-bit mul, logical/arithmetic
//!    shifts across 0..63 (including crossing bit 32), signed/unsigned comparisons
//!    on high-word ties and sign-bit flips, inline and branching ternary, casts,
//!    and `RWStructuredBuffer<uint64_t>` / `RWStructuredBuffer<int64_t>`.
//! 2. Entry #389 precompiled DXIL SM 6.6 / SM 6.7 bitcode execution live on GPU:
//!    - `dot4AddI8Packed` (163) / `dot4AddU8Packed` (164)
//!    - `quadReadLaneAt` (122) / `quadOp` (123) / `quadVote` (222)
//!    - `waveMultiPrefixOp` (166) 32-bit and 64-bit (Sum, And, Or, Xor, Product)
//!    - `waveMultiPrefixBitCount` (167)
//!    - 64-bit `atomicBinOp` (78) + `atomicCompareExchange` (79) overflowing `u32::MAX`
//!    - `createHandleFromHeap` (218) + chained `annotateHandle` (216) bindless buffer
//!      read/write and `textureLoad` + `checkAccessFullyMapped` (71) residency check
//!    - DXIL RT library `callShader` (159) proving `CallableDataKHR` interface
//!      preservation live on GPU.
//!
//! Each test skips gracefully only when an adapter genuinely lacks Vulkan or a
//! specific optional hardware feature.

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecHeapSpec, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecShaderBindingSpec, D3d12ExecTileCoordinate, D3d12ExecTileRange,
    D3d12ExecTileRangeFlag, D3d12ExecTileRegion, D3d12ShaderContainerKind, D3d12VkExecutor,
    SbtAlignment, SbtRecord, D3D12_STANDARD_TILE_SIZE_BYTES,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice, VK_SUBGROUP_FEATURE_QUAD_BIT};
use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter,
};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, validate_spirv, CompiledHlslSpirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage, WaveTarget,
};
use std::collections::BTreeMap;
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
const CST_CODE_AGGREGATE: u32 = 7;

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
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;

// LLVM 3.7 binop / cast / icmp opcodes
const BINOP_ADD: u64 = 0;
const BINOP_MUL: u64 = 2;
const BINOP_LSHR: u64 = 8;
const BINOP_AND: u64 = 10;

const CAST_TRUNC: u64 = 0;
const CAST_ZEXT: u64 = 1;

const ICMP_EQ: u64 = 32;
const ICMP_ULT: u64 = 36;

// ---- DXIL opcodes ----
const DXOP_TEXTURE_LOAD: i64 = 66;
const DXOP_TEXTURE_STORE: i64 = 67;
const DXOP_CHECK_ACCESS_FULLY_MAPPED: i64 = 71;
const DXOP_ATOMIC_BINOP: i64 = 78;
const DXOP_ATOMIC_CMP_XCHG: i64 = 79;
const DXOP_THREAD_ID: i64 = 93;
const DXOP_WAVE_GET_LANE_INDEX: i64 = 111;
const DXOP_WAVE_GET_LANE_COUNT: i64 = 112;
const DXOP_QUAD_READ_LANE_AT: i64 = 122;
const DXOP_QUAD_OP: i64 = 123;
const DXOP_RAW_BUFFER_LOAD: i64 = 139;
const DXOP_RAW_BUFFER_STORE: i64 = 140;
const DXOP_DISPATCH_RAYS_INDEX: i64 = 145;
const DXOP_CALL_SHADER: i64 = 159;
const DXOP_CREATE_HANDLE_FOR_LIB: i64 = 160;
const DXOP_DOT4_ADD_I8_PACKED: i64 = 163;
const DXOP_DOT4_ADD_U8_PACKED: i64 = 164;
const DXOP_WAVE_MULTI_PREFIX_OP: i64 = 166;
const DXOP_WAVE_MULTI_PREFIX_BIT_COUNT: i64 = 167;
const DXOP_ANNOTATE_HANDLE: i64 = 216;
const DXOP_CREATE_HANDLE_FROM_BINDING: i64 = 217;
const DXOP_CREATE_HANDLE_FROM_HEAP: i64 = 218;
const DXOP_QUAD_VOTE: i64 = 222;

const DXIL_RP_FLAG_IS_UAV: u32 = 1 << 12;

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_CAPABILITY: u16 = 17;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry393_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_buf_atomic64: bool,
    supports_compute_quad: bool,
    supports_shader_resource_residency: bool,
    supports_sparse_residency_image_2d: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry393 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_buf_atomic64 = vk_dev.supports_shader_buffer_int64_atomics();
    let supports_subgroup_quad =
        (info.subgroup_supported_operations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0;
    let supports_compute_quad = supports_subgroup_quad
        && (info.subgroup_quad_operations_in_all_stages
            || (info.subgroup_supported_stages & SHADER_STAGE_COMPUTE_BIT) != 0);
    let supports_shader_resource_residency = vk_dev.supports_shader_resource_residency();
    let supports_sparse_residency_image_2d = vk_dev.supports_sparse_residency_image_2d();
    eprintln!(
        "[entry393] {label}: adapter=`{}` vendor=0x{:04x} sg_size={} buf_a64={} cs_quad={} desc_idx={} res_residency={} sparse_img2d={} rt_pipe={}",
        info.device_name,
        info.vendor_id,
        info.capabilities.subgroup_size,
        supports_buf_atomic64,
        supports_compute_quad,
        info.capabilities.descriptor_indexing,
        supports_shader_resource_residency,
        supports_sparse_residency_image_2d,
        info.capabilities.ray_tracing_pipeline,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_buf_atomic64,
        supports_compute_quad,
        supports_shader_resource_residency,
        supports_sparse_residency_image_2d,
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

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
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

fn compile_hlsl_cs(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
) -> (CompiledHlslSpirv, Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("{label}: compile_hlsl_to_spirv failed for {entry} ({target}): {e}")
    });
    assert_eq!(compiled.stage, ShaderStage::Compute, "{label}: stage");
    assert_eq!(
        compiled.spirv.words[1], SPIRV_VERSION_1_5,
        "{label}: spv 1.5"
    );
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed: {e}"));
    let exec_bindings = to_exec_bindings(&compiled.bindings);
    (compiled, opt_words, exec_bindings)
}

fn compile_dxil_cs_opt(
    env: &TestEnv,
    bitcode: &[u8],
    minor: u8,
    label: &str,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>, [u32; 3]) {
    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, minor, bitcode);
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

fn emit_vst(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
}

#[allow(clippy::too_many_arguments)]
fn emit_cs_entry_metadata(
    w: &mut BitcodeWriter,
    major_val_id: u64,
    minor_val_id: u64,
    i32_ty_id: u64,
    entry_fn_ty_id: u64,
    entry_fn_val_id: u64,
    tag_id: u64,
    x_id: u64,
    y_id: u64,
    z_id: u64,
    uav_count: Option<(u64, u64, u64, u64)>, // (zero_val_id, one_val_id, raw_kind_val_id, count)
) {
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(w, 4, METADATA_STRING, "cs"); // md 1
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, major_val_id]); // md 2
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, minor_val_id]); // md 3
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 4
    write_str_rec(w, 4, METADATA_STRING, "main"); // md 5
    w.write_unabbrev(4, METADATA_VALUE, &[entry_fn_ty_id, entry_fn_val_id]); // md 6
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, tag_id]); // md 7
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, x_id]); // md 8
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, y_id]); // md 9
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, z_id]); // md 10
    w.write_unabbrev(4, METADATA_NODE, &[8, 9, 10]); // md 11
    w.write_unabbrev(4, METADATA_NODE, &[7, 11]); // md 12
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 12]); // md 13
    write_str_rec(w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]); // 0-based index of md 4
    write_str_rec(w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[12]); // 0-based index of md 13
    if let Some((zero_val_id, one_val_id, raw_kind_val_id, count)) = uav_count {
        let mut md = 14u64;
        w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, zero_val_id]);
        let m_zero = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, one_val_id]);
        let m_one = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, raw_kind_val_id]);
        let m_raw = md;
        md += 1;
        let mut uav_nodes = Vec::new();
        for reg in 0..count {
            let m_reg = if reg == 0 {
                m_zero
            } else if reg == 1 {
                m_one
            } else {
                m_zero
            };
            w.write_unabbrev(
                4,
                METADATA_NODE,
                &[m_zero, 0, 0, m_zero, m_reg, m_one, m_raw, 0, 0, 0, 0],
            );
            uav_nodes.push(md);
            md += 1;
        }
        w.write_unabbrev(4, METADATA_NODE, &uav_nodes);
        let m_uavs = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[0, m_uavs, 0, 0]);
        let m_res = md;
        write_str_rec(w, 4, METADATA_NAME, "dx.resources");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[m_res - 1]); // 0-based
    }
    w.end_subblock(4, mdb);
}

fn u64s_to_bytes(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_u64s(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_i64s(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_rgba32u_pixel(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u32; 4] {
    let off = y * row_pitch + x * 16;
    [
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn ref_dot4add_u8packed(a: u32, b: u32, acc: u32) -> u32 {
    let mut sum = acc;
    for shift in [0u32, 8, 16, 24] {
        let ba = (a >> shift) & 0xFF;
        let bb = (b >> shift) & 0xFF;
        sum = sum.wrapping_add(ba.wrapping_mul(bb));
    }
    sum
}

fn ref_dot4add_i8packed(a: u32, b: u32, acc: i32) -> i32 {
    let mut sum = acc;
    for shift in [0u32, 8, 16, 24] {
        let ba = ((a >> shift) as u8) as i8 as i32;
        let bb = ((b >> shift) as u8) as i8 as i32;
        sum = sum.wrapping_add(ba.wrapping_mul(bb));
    }
    sum
}

// ============================================================================
// 1. Entry #392 Natural HLSL int64_t / uint64_t Full Arithmetic GPU E2E
// ============================================================================

#[test]
fn entry393_hlsl_int64_uint64_full_arith_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("hlsl_int64_arith") else {
        return;
    };

    const LANES: usize = 8;
    const OPS_PER_LANE: usize = 16;

    let a_vals: [u64; LANES] = [
        0x0000_0002_0000_0020,
        0x0000_0000_FFFF_FFF0,
        0x0000_0003_0000_0004,
        0x8000_0000_0000_0000, // i64::MIN
        0xFFFF_FFFF_0000_0001,
        0x0000_0000_0000_0000,
        0x7FFF_FFFF_FFFF_FFFF, // i64::MAX
        0x1234_5678_9ABC_DEF0,
    ];
    let b_vals: [u64; LANES] = [
        0x0000_0001_0000_0050,
        0x0000_0001_0000_0020,
        0x0000_0003_0000_0001, // high-word tie with a_vals[2]
        0x7FFF_FFFF_FFFF_FFFF, // sign-bit contrast
        0x0000_0002_0000_0005,
        0x0000_0005_0000_0000, // lo == 0 negation check
        0x0000_0000_0000_0001,
        0xFEDC_BA98_7654_3211,
    ];
    let shifts: [u32; LANES] = [0, 1, 7, 31, 32, 33, 40, 63];

    let cs_hlsl = r#"
        StructuredBuffer<uint64_t> g_a : register(t0);
        StructuredBuffer<uint64_t> g_b : register(t1);
        StructuredBuffer<uint> g_sh : register(t2);
        RWStructuredBuffer<uint64_t> g_out_u : register(u0);
        RWStructuredBuffer<int64_t> g_out_i : register(u1);

        [numthreads(8, 1, 1)]
        void CS_Int64Arith(uint tid : SV_DispatchThreadID) {
            uint64_t ua = g_a[tid];
            uint64_t ub = g_b[tid];
            int64_t ia = (int64_t)ua;
            int64_t ib = (int64_t)ub;
            uint sh = g_sh[tid];

            // Negation with borrow (including literal -0x0000000200000020LL)
            int64_t neg_a = -ia;
            int64_t neg_lit = -0x0000000200000020LL;

            // Carry add, borrow sub, 64-bit mul
            uint64_t add_u = ua + ub;
            uint64_t sub_u = ua - ub;
            uint64_t mul_u = ua * ub;

            // Logical and arithmetic shifts across 0..63 (including crossing bit 32)
            uint64_t shl_u = ua << sh;
            uint64_t lshr_u = ua >> sh;
            int64_t ashr_i = ia >> sh;

            // Signed vs unsigned comparisons (bitmask encoding)
            uint cmp_bits = 0u;
            if (ua < ub)  cmp_bits |= (1u << 0);
            if (ua <= ub) cmp_bits |= (1u << 1);
            if (ua > ub)  cmp_bits |= (1u << 2);
            if (ua >= ub) cmp_bits |= (1u << 3);
            if (ua == ub) cmp_bits |= (1u << 4);
            if (ua != ub) cmp_bits |= (1u << 5);
            if (ia < ib)  cmp_bits |= (1u << 6);
            if (ia <= ib) cmp_bits |= (1u << 7);
            if (ia > ib)  cmp_bits |= (1u << 8);
            if (ia >= ib) cmp_bits |= (1u << 9);

            // Inline 64-bit ternary (Entry #388 reproducer form)
            uint64_t tern_inline = (tid == 0u) ? 0x2FFFFFFFFULL : (0x300000001ULL + (uint64_t)(tid & 3u));

            // Branching 64-bit ternary
            uint64_t tern_branch = ((tid & 1u) == 0u) ? (add_u ^ (1ULL << 32)) : (sub_u + (uint64_t)neg_a);

            // Casts between 32-bit, 64-bit, and bool
            uint lo_cast = (uint)ua;
            int lo_icast = (int)ia;
            uint64_t from_u32 = (uint64_t)(tid + 0xABCDEF01u);
            int64_t from_i32 = (int64_t)(-((int)tid + 5));
            uint b_cast = (uint)(bool(ua) ? 1u : 0u);
            uint64_t cast_pack = (uint64_t)lo_cast | ((uint64_t)(uint)lo_icast << 32);

            // Small literal 64-bit shift check (ULL / LL suffix preservation)
            uint64_t lit_sh = (1ULL << 32) | ((uint64_t)((int64_t)1LL << 40));

            uint base = tid * 16u;
            g_out_u[base + 0u]  = (uint64_t)neg_a;
            g_out_u[base + 1u]  = (uint64_t)neg_lit;
            g_out_u[base + 2u]  = add_u;
            g_out_u[base + 3u]  = sub_u;
            g_out_u[base + 4u]  = mul_u;
            g_out_u[base + 5u]  = shl_u;
            g_out_u[base + 6u]  = lshr_u;
            g_out_u[base + 7u]  = (uint64_t)ashr_i;
            g_out_u[base + 8u]  = (uint64_t)cmp_bits;
            g_out_u[base + 9u]  = tern_inline;
            g_out_u[base + 10u] = tern_branch;
            g_out_u[base + 11u] = cast_pack;
            g_out_u[base + 12u] = from_u32;
            g_out_u[base + 13u] = (uint64_t)from_i32;
            g_out_u[base + 14u] = (uint64_t)b_cast;
            g_out_u[base + 15u] = lit_sh;

            g_out_i[tid * 2u + 0u] = neg_a;
            g_out_i[tid * 2u + 1u] = ashr_i;
        }
    "#;

    let (_, cs_spirv, cs_bindings) = compile_hlsl_cs(
        "entry393_int64_arith.hlsl",
        cs_hlsl,
        "CS_Int64Arith",
        "cs_6_6",
    );
    assert!(
        !has_spv_cap(&cs_spirv, CAP_INT64) && !has_spv_cap(&cs_spirv, CAP_INT64_ATOMICS),
        "Entry #392 HLSL 64-bit arithmetic lowers to 32-bit SPIR-V without Int64 caps"
    );

    let out_u_bytes = (LANES * OPS_PER_LANE * 8) as u64;
    let out_i_bytes = (LANES * 2 * 8) as u64;
    let pso = D3d12ExecComputePsoSpec {
        id: 39301,
        cs_spirv,
        bindings: cs_bindings.clone(),
    };

    let b_a = find_binding(&cs_bindings, 2, 0);
    let b_b = find_binding(&cs_bindings, 2, 1);
    let b_sh = find_binding(&cs_bindings, 2, 2);
    let b_ou = find_binding(&cs_bindings, 4, 0);
    let b_oi = find_binding(&cs_bindings, 4, 1);

    let a_bytes = u64s_to_bytes(&a_vals);
    let b_bytes = u64s_to_bytes(&b_vals);
    let sh_bytes = u32s_to_bytes(&shifts);

    let res = env
        .exec
        .execute_batch(
            &[
                D3d12ExecResourceSpec {
                    id: 1,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 2,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 3,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 4,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: out_u_bytes,
                        is_upload: false,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 5,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: out_i_bytes,
                        is_upload: false,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 6,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: out_u_bytes,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 7,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: out_i_bytes,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ],
            &[(1, &a_bytes), (2, &b_bytes), (3, &sh_bytes)],
            &[(6, out_u_bytes as usize), (7, out_i_bytes as usize)],
            &[],
            &[pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 39301,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: b_a.spirv_binding,
                            kind: b_a.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 1,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_b.spirv_binding,
                            kind: b_b.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 2,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_sh.spirv_binding,
                            kind: b_sh.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 3,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ou.spirv_binding,
                            kind: b_ou.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 4,
                                offset: 0,
                                size: out_u_bytes,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_oi.spirv_binding,
                            kind: b_oi.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 5,
                                offset: 0,
                                size: out_i_bytes,
                            },
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 6,
                    dst_offset: 0,
                    src_id: 4,
                    src_offset: 0,
                    num_bytes: out_u_bytes,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 7,
                    dst_offset: 0,
                    src_id: 5,
                    src_offset: 0,
                    num_bytes: out_i_bytes,
                },
            ],
            None,
        )
        .expect("entry393 hlsl int64 arith batch");

    let out_u = read_u64s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == 6)
            .unwrap()
            .1,
    );
    let out_i = read_i64s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == 7)
            .unwrap()
            .1,
    );

    for tid in 0..LANES {
        let ua = a_vals[tid];
        let ub = b_vals[tid];
        let ia = ua as i64;
        let ib = ub as i64;
        let sh = shifts[tid];

        let neg_a = ia.wrapping_neg();
        let neg_lit = -0x0000_0002_0000_0020i64;
        let add_u = ua.wrapping_add(ub);
        let sub_u = ua.wrapping_sub(ub);
        let mul_u = ua.wrapping_mul(ub);
        let shl_u = ua.wrapping_shl(sh);
        let lshr_u = ua.wrapping_shr(sh);
        let ashr_i = ia.wrapping_shr(sh);

        let mut cmp_bits = 0u64;
        if ua < ub {
            cmp_bits |= 1 << 0;
        }
        if ua <= ub {
            cmp_bits |= 1 << 1;
        }
        if ua > ub {
            cmp_bits |= 1 << 2;
        }
        if ua >= ub {
            cmp_bits |= 1 << 3;
        }
        if ua == ub {
            cmp_bits |= 1 << 4;
        }
        if ua != ub {
            cmp_bits |= 1 << 5;
        }
        if ia < ib {
            cmp_bits |= 1 << 6;
        }
        if ia <= ib {
            cmp_bits |= 1 << 7;
        }
        if ia > ib {
            cmp_bits |= 1 << 8;
        }
        if ia >= ib {
            cmp_bits |= 1 << 9;
        }

        let tern_inline = if tid == 0 {
            0x2_FFFF_FFFFu64
        } else {
            0x3_0000_0001u64 + ((tid & 3) as u64)
        };
        let tern_branch = if (tid & 1) == 0 {
            add_u ^ (1u64 << 32)
        } else {
            sub_u.wrapping_add(neg_a as u64)
        };
        let lo_u = ua as u32;
        let lo_i = ia as i32;
        let cast_pack = u64::from(lo_u) | (u64::from(lo_i as u32) << 32);
        let from_u32 = u64::from((tid as u32).wrapping_add(0xABCD_EF01));
        let from_i32 = (-(tid as i32 + 5)) as i64 as u64;
        let b_cast = u64::from(ua != 0);
        let lit_sh = (1u64 << 32) | (1u64 << 40);

        let base = tid * OPS_PER_LANE;
        assert_eq!(out_u[base], neg_a as u64, "tid={tid} neg_a");
        assert_eq!(out_u[base + 1], neg_lit as u64, "tid={tid} neg_lit");
        assert_eq!(out_u[base + 2], add_u, "tid={tid} add_u");
        assert_eq!(out_u[base + 3], sub_u, "tid={tid} sub_u");
        assert_eq!(out_u[base + 4], mul_u, "tid={tid} mul_u");
        assert_eq!(out_u[base + 5], shl_u, "tid={tid} shl_u sh={sh}");
        assert_eq!(out_u[base + 6], lshr_u, "tid={tid} lshr_u sh={sh}");
        assert_eq!(out_u[base + 7], ashr_i as u64, "tid={tid} ashr_i sh={sh}");
        assert_eq!(out_u[base + 8], cmp_bits, "tid={tid} cmp_bits");
        assert_eq!(out_u[base + 9], tern_inline, "tid={tid} tern_inline");
        assert_eq!(out_u[base + 10], tern_branch, "tid={tid} tern_branch");
        assert_eq!(out_u[base + 11], cast_pack, "tid={tid} cast_pack");
        assert_eq!(out_u[base + 12], from_u32, "tid={tid} from_u32");
        assert_eq!(out_u[base + 13], from_i32, "tid={tid} from_i32");
        assert_eq!(out_u[base + 14], b_cast, "tid={tid} b_cast");
        assert_eq!(out_u[base + 15], lit_sh, "tid={tid} lit_sh");

        assert_eq!(out_i[tid * 2], neg_a, "tid={tid} rw_i64 neg_a");
        assert_eq!(out_i[tid * 2 + 1], ashr_i, "tid={tid} rw_i64 ashr_i");
    }
    eprintln!(
        "[entry393] hlsl_int64_arith: adapter=`{}` all {LANES}x{OPS_PER_LANE} exact PASS",
        env.info.device_name
    );

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 2. DXIL SM 6.6/6.7 DP4a + Quad Ops + WaveMultiPrefix (32-bit & 64-bit)
// ============================================================================

/// Builds an SM 6.7 CS (`[numthreads(8, 1, 1)]`) reading `(a, b, uacc, iacc)` from `u0`
/// and writing 16 x u32 per thread into `u1`:
///   [0] dot4AddU8Packed(uacc, a, b)
///   [1] dot4AddI8Packed(iacc, a, b)
///   [2] quadReadLaneAt(val, 2)
///   [3] quadOp(val, AcrossX=0)
///   [4] quadOp(val, AcrossY=1)
///   [5] quadOp(val, AcrossDiagonal=2)
///   [6] quadVote(cond_any, Any=0)
///   [7] quadVote(cond_all, All=1)
///   [8] lane_idx
///   [9] lane_cnt
///  [10] waveMultiPrefixOp.i32(val32, part_mask, Sum=0)
///  [11] waveMultiPrefixOp.i32(val32, part_mask, Xor=3)
///  [12] waveMultiPrefixOp.i64(val64, part_mask, Sum=0) lo
///  [13] waveMultiPrefixOp.i64(val64, part_mask, Sum=0) hi
///  [14] waveMultiPrefixOp.i64(val64, part_mask, Or=2) lo
///  [15] waveMultiPrefixBitCount(is_even, part_mask)
fn build_sm67_dp4a_quad_wavemp_bc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[20]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 2: i64
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResBind");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 3]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 1]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 6, 1, 4]); // 9: createHandleFromBinding
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 5, 1, 1, 3, 1]); // 10: rawBufferLoad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3, 1]); // 11: rawBufferStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 12: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1]); // 13: laneIdx / laneCnt
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1]); // 14: dot4Add*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1]); // 15: quadReadLaneAt / quadOp
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 4, 1]); // 16: quadVote
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1, 1, 1, 1, 1]); // 17: waveMultiPrefixOp.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 2, 1, 1, 1, 1, 1]); // 18: waveMultiPrefixOp.i64
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 4, 1, 1, 1, 1]); // 19: waveMultiPrefixBitCount
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]); // 0: main
    for ty in [9u64, 10, 11, 12, 13, 13, 14, 14, 15, 15, 16, 17, 18, 19] {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty, 0, 1, 0]);
    }
    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandleFromBinding"),
            (2, "dx.op.rawBufferLoad"),
            (3, "dx.op.rawBufferStore"),
            (4, "dx.op.threadId"),
            (5, "dx.op.waveGetLaneIndex"),
            (6, "dx.op.waveGetLaneCount"),
            (7, "dx.op.dot4AddU8Packed"),
            (8, "dx.op.dot4AddI8Packed"),
            (9, "dx.op.quadReadLaneAt"),
            (10, "dx.op.quadOp"),
            (11, "dx.op.quadVote"),
            (12, "dx.op.waveMultiPrefixOp.i32"),
            (13, "dx.op.waveMultiPrefixOp.i64"),
            (14, "dx.op.waveMultiPrefixBitCount"),
        ],
    );

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 15
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 16 (SM 6.7)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 17 (numthreads tag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 18 (x=8)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 19 (y=z=1)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 20 (0)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 21 (RawBuffer)
    w.end_subblock(4, mcb);
    emit_cs_entry_metadata(
        &mut w,
        15,
        16,
        1,
        8,
        0,
        17,
        18,
        19,
        19,
        Some((20, 19, 21, 2)),
    );

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    let mut nxt = 22usize;
    let mut c_i32 = |v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_op_bind = c_i32(DXOP_CREATE_HANDLE_FROM_BINDING);
    let c_op_rbl = c_i32(DXOP_RAW_BUFFER_LOAD);
    let c_op_rbs = c_i32(DXOP_RAW_BUFFER_STORE);
    let c_op_tid = c_i32(DXOP_THREAD_ID);
    let c_op_li = c_i32(DXOP_WAVE_GET_LANE_INDEX);
    let c_op_lc = c_i32(DXOP_WAVE_GET_LANE_COUNT);
    let c_op_du = c_i32(DXOP_DOT4_ADD_U8_PACKED);
    let c_op_di = c_i32(DXOP_DOT4_ADD_I8_PACKED);
    let c_op_qr = c_i32(DXOP_QUAD_READ_LANE_AT);
    let c_op_qo = c_i32(DXOP_QUAD_OP);
    let c_op_qv = c_i32(DXOP_QUAD_VOTE);
    let c_op_mp = c_i32(DXOP_WAVE_MULTI_PREFIX_OP);
    let c_op_mpbc = c_i32(DXOP_WAVE_MULTI_PREFIX_BIT_COUNT);
    let c_i0 = c_i32(0);
    let c_i1 = c_i32(1);
    let c_i2 = c_i32(2);
    let c_i3 = c_i32(3);
    let c_i4 = c_i32(4);
    let c_i10 = c_i32(10);
    let c_i16 = c_i32(16);
    let c_i32_off = c_i32(32);
    let c_i48 = c_i32(48);
    let c_i64_stride = c_i32(64);
    let c_i100 = c_i32(100);
    let c_mask_even = c_i32(0x5555_5555);
    let c_mask_odd = c_i32(0xAAAA_AAAAu32 as i32 as i64);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_uav_cls = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_mask_f = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let c_b0 = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i64
    let c_u64_hi_base = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x1_0000_0000)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_u64_32 = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // ResBind
    let c_rb0 = {
        w.write_unabbrev(
            4,
            CST_CODE_AGGREGATE,
            &[c_i0 as u64, c_i0 as u64, c_i0 as u64, c_uav_cls as u64],
        );
        let id = nxt;
        nxt += 1;
        id
    };
    let c_rb1 = {
        w.write_unabbrev(
            4,
            CST_CODE_AGGREGATE,
            &[c_i1 as u64, c_i1 as u64, c_i0 as u64, c_uav_cls as u64],
        );
        let id = nxt;
        nxt += 1;
        id
    };
    w.end_subblock(4, fcb);

    let mut cur = nxt;
    let h_in = emit_call(&mut w, &mut cur, true, 1, &[c_op_bind, c_rb0, c_i0, c_b0]);
    let h_out = emit_call(&mut w, &mut cur, true, 1, &[c_op_bind, c_rb1, c_i1, c_b0]);
    let tid = emit_call(&mut w, &mut cur, true, 4, &[c_op_tid, c_i0]);
    let li = emit_call(&mut w, &mut cur, true, 5, &[c_op_li]);
    let lc = emit_call(&mut w, &mut cur, true, 6, &[c_op_lc]);

    // in_off = tid * 16
    let in_off = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i16), BINOP_MUL],
    );
    cur += 1;
    let loaded = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_rbl, h_in, in_off, c_i0, c_mask_f, c_i4],
    );
    let mut ld_comps = [0usize; 4];
    for (c, slot) in ld_comps.iter_mut().enumerate() {
        *slot = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, loaded), c as u64]);
        cur += 1;
    }

    let udot = emit_call(
        &mut w,
        &mut cur,
        true,
        7,
        &[c_op_du, ld_comps[2], ld_comps[0], ld_comps[1]],
    );
    let idot = emit_call(
        &mut w,
        &mut cur,
        true,
        8,
        &[c_op_di, ld_comps[3], ld_comps[0], ld_comps[1]],
    );

    // qval = 100 + tid * 10
    let t10 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i10), BINOP_MUL],
    );
    cur += 1;
    let qval = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, c_i100), rel(cur, t10), BINOP_ADD],
    );
    cur += 1;

    let q_l2 = emit_call(&mut w, &mut cur, true, 9, &[c_op_qr, qval, c_i2]);
    let q_x = emit_call(&mut w, &mut cur, true, 10, &[c_op_qo, qval, c_i0]);
    let q_y = emit_call(&mut w, &mut cur, true, 10, &[c_op_qo, qval, c_i1]);
    let q_d = emit_call(&mut w, &mut cur, true, 10, &[c_op_qo, qval, c_i2]);

    // cond_any: (tid == 3) -> true only in quad 0; false in quad 1
    let cond_any = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, tid), rel(cur, c_i3), ICMP_EQ],
    );
    cur += 1;
    // cond_all: (tid < 4) -> all true in quad 0; all false in quad 1
    let cond_all = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, tid), rel(cur, c_i4), ICMP_ULT],
    );
    cur += 1;
    let qv_any_b = emit_call(&mut w, &mut cur, true, 11, &[c_op_qv, cond_any, c_i0]);
    let qv_all_b = emit_call(&mut w, &mut cur, true, 11, &[c_op_qv, cond_all, c_i1]);
    let qv_any = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, qv_any_b), 1, CAST_ZEXT]);
    cur += 1;
    let qv_all = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, qv_all_b), 1, CAST_ZEXT]);
    cur += 1;

    // Partition: even vs odd lanes
    let is_odd_bit = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, li), rel(cur, c_i1), BINOP_AND],
    );
    cur += 1;
    let is_even = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, is_odd_bit), rel(cur, c_i0), ICMP_EQ],
    );
    cur += 1;
    // Use uniform-safe select via bitwise mask: odd ? 0xAAAA_AAAA : 0x5555_5555
    // Here we compute pmask directly using i32 shift:
    //   is_odd_mask = 0 - is_odd_bit (not needed; use (is_odd_bit * 0x5555_5555) + 0x5555_5555)
    let odd_mul = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, is_odd_bit), rel(cur, c_mask_even), BINOP_MUL],
    );
    cur += 1;
    let pmask = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, odd_mul), rel(cur, c_mask_even), BINOP_ADD],
    );
    cur += 1;
    let _ = c_mask_odd;

    // val32 = tid + 1
    let val32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i1), BINOP_ADD],
    );
    cur += 1;
    let mp32_sum = emit_call(
        &mut w,
        &mut cur,
        true,
        12,
        &[c_op_mp, val32, pmask, c_i0, c_i0, c_i0, c_i0],
    );
    let mp32_xor = emit_call(
        &mut w,
        &mut cur,
        true,
        12,
        &[c_op_mp, val32, pmask, c_i0, c_i0, c_i0, c_i3],
    );

    // Workaround for tracked follow-up bug in crates/al-shader/src/dxil.rs:
    // IrInstruction::BinOp (line 9929) and IrInstruction::Cast (line 10025) call
    // llvm_ty_to_spv (which falls back to i32 when t_i64 is not yet declared)
    // instead of ensure_llvm_ty_to_spv. Calling waveMultiPrefixOp.i64 once with
    // a direct i64 constant declares t_i64/t_u64 before zext/add/lshr below.
    let _prime_i64 = emit_call(
        &mut w,
        &mut cur,
        true,
        13,
        &[c_op_mp, c_u64_hi_base, pmask, c_i0, c_i0, c_i0, c_i0],
    );

    // val64 = 0x1_0000_0000 + u64(val32)
    let val32_z64 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, val32), 2, CAST_ZEXT]);
    cur += 1;
    let val64 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, c_u64_hi_base), rel(cur, val32_z64), BINOP_ADD],
    );
    cur += 1;
    let mp64_sum = emit_call(
        &mut w,
        &mut cur,
        true,
        13,
        &[c_op_mp, val64, pmask, c_i0, c_i0, c_i0, c_i0],
    );
    let mp64_or = emit_call(
        &mut w,
        &mut cur,
        true,
        13,
        &[c_op_mp, val64, pmask, c_i0, c_i0, c_i0, c_i2],
    );
    let mp64_sum_lo = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, mp64_sum), 1, CAST_TRUNC]);
    cur += 1;
    let mp64_sum_hi64 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, mp64_sum), rel(cur, c_u64_32), BINOP_LSHR],
    );
    cur += 1;
    let mp64_sum_hi = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CAST,
        &[rel(cur, mp64_sum_hi64), 1, CAST_TRUNC],
    );
    cur += 1;
    let mp64_or_lo = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, mp64_or), 1, CAST_TRUNC]);
    cur += 1;

    let mp_bc = emit_call(
        &mut w,
        &mut cur,
        true,
        14,
        &[c_op_mpbc, is_even, pmask, c_i0, c_i0, c_i0],
    );

    // out_base = tid * 64
    let out_base = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i64_stride), BINOP_MUL],
    );
    cur += 1;
    let out_16 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, out_base), rel(cur, c_i16), BINOP_ADD],
    );
    cur += 1;
    let out_32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, out_base), rel(cur, c_i32_off), BINOP_ADD],
    );
    cur += 1;
    let out_48 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, out_base), rel(cur, c_i48), BINOP_ADD],
    );
    cur += 1;

    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            c_op_rbs, h_out, out_base, c_i0, udot, idot, q_l2, q_x, c_mask_f, c_i4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            c_op_rbs, h_out, out_16, c_i0, q_y, q_d, qv_any, qv_all, c_mask_f, c_i4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            c_op_rbs, h_out, out_32, c_i0, li, lc, mp32_sum, mp32_xor, c_mask_f, c_i4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            c_op_rbs,
            h_out,
            out_48,
            c_i0,
            mp64_sum_lo,
            mp64_sum_hi,
            mp64_or_lo,
            mp_bc,
            c_mask_f,
            c_i4,
        ],
    );

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

#[test]
fn entry393_dxil_sm66_sm67_dp4a_quad_wave_multiprefix_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxil_sm67_dp4a_quad_mp") else {
        return;
    };
    if !env.supports_compute_quad {
        eprintln!(
            "[entry393 skip] dxil_sm67_dp4a_quad_mp: adapter `{}` lacks compute subgroup quad ops",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let bc = build_sm67_dp4a_quad_wavemp_bc();
    let (cs_spirv, cs_bindings, wg) =
        compile_dxil_cs_opt(&env, &bc, 7, "entry393_sm67_dp4a_quad_mp");
    assert_eq!(wg, [8, 1, 1]);
    assert!(
        has_spv_cap(&cs_spirv, CAP_INT64),
        "64-bit waveMultiPrefixOp must emit Int64"
    );

    let pso = D3d12ExecComputePsoSpec {
        id: 39310,
        cs_spirv,
        bindings: cs_bindings.clone(),
    };

    let mut in_words = Vec::with_capacity(8 * 4);
    let mut vecs = [(0u32, 0u32, 0u32, 0i32); 8];
    for (i, slot) in vecs.iter_mut().enumerate() {
        let a = 0x0102_0304u32.wrapping_add((i as u32) * 0x1110_0103);
        let b = 0xFF81_02FEu32 ^ ((i as u32) * 0x0305_0709);
        let uacc = 100u32 + (i as u32) * 17;
        let iacc = -50i32 + (i as i32) * 13;
        *slot = (a, b, uacc, iacc);
        in_words.extend_from_slice(&[a, b, uacc, iacc as u32]);
    }
    let in_bytes = u32s_to_bytes(&in_words);
    let out_bytes = 8 * 64u64;

    let b_u0 = find_binding(&cs_bindings, 4, 0);
    let b_u1 = find_binding(&cs_bindings, 4, 1);

    let res = env
        .exec
        .execute_batch(
            &[
                D3d12ExecResourceSpec {
                    id: 10,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 11,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: out_bytes,
                        is_upload: false,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 12,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: out_bytes,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ],
            &[(10, &in_bytes)],
            &[(12, out_bytes as usize)],
            &[],
            &[pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 39310,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: b_u0.spirv_binding,
                            kind: b_u0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 10,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_u1.spirv_binding,
                            kind: b_u1.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 11,
                                offset: 0,
                                size: out_bytes,
                            },
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 12,
                    dst_offset: 0,
                    src_id: 11,
                    src_offset: 0,
                    num_bytes: out_bytes,
                },
            ],
            None,
        )
        .expect("entry393 dxil sm67 dp4a/quad/wavemp batch");

    let out = read_u32s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == 12)
            .unwrap()
            .1,
    );
    let lane_cnt = out[9];
    assert!(
        lane_cnt >= 8 && lane_cnt.is_power_of_two(),
        "unexpected lane_cnt={lane_cnt}"
    );

    for (tid, &(a, b, uacc, iacc)) in vecs.iter().enumerate() {
        let base = tid * 16;
        let exp_udot = ref_dot4add_u8packed(a, b, uacc);
        let exp_idot = ref_dot4add_i8packed(a, b, iacc) as u32;
        assert_eq!(out[base], exp_udot, "tid={tid} dot4AddU8Packed");
        assert_eq!(out[base + 1], exp_idot, "tid={tid} dot4AddI8Packed");

        let qbase = (tid / 4) * 4;
        let qv = |l: usize| 100u32 + (l as u32) * 10;
        assert_eq!(out[base + 2], qv(qbase + 2), "tid={tid} quadReadLaneAt(2)");
        assert_eq!(out[base + 3], qv(tid ^ 1), "tid={tid} quadOp AcrossX");
        assert_eq!(out[base + 4], qv(tid ^ 2), "tid={tid} quadOp AcrossY");
        assert_eq!(
            out[base + 5],
            qv(tid ^ 3),
            "tid={tid} quadOp AcrossDiagonal"
        );
        assert_eq!(out[base + 6], u32::from(tid < 4), "tid={tid} quadVote Any");
        assert_eq!(out[base + 7], u32::from(tid < 4), "tid={tid} quadVote All");

        let li = out[base + 8];
        assert_eq!(
            li, tid as u32,
            "tid={tid} lane_idx (expected contiguous 0..7 in 8-thread wg)"
        );
        let mut exp_mp32_sum = 0u32;
        let mut exp_mp32_xor = 0u32;
        let mut exp_mp64_sum = 0u64;
        let mut exp_mp64_or = 0u64;
        let mut exp_mp_bc = 0u32;
        for prev in 0..tid {
            if (prev & 1) == (tid & 1) {
                let pv32 = (prev + 1) as u32;
                let pv64 = 0x1_0000_0000u64 + u64::from(pv32);
                exp_mp32_sum = exp_mp32_sum.wrapping_add(pv32);
                exp_mp32_xor ^= pv32;
                exp_mp64_sum = exp_mp64_sum.wrapping_add(pv64);
                exp_mp64_or |= pv64;
                if (prev & 1) == 0 {
                    exp_mp_bc += 1;
                }
            }
        }
        let got_mp64_sum = u64::from(out[base + 12]) | (u64::from(out[base + 13]) << 32);
        assert_eq!(
            out[base + 10],
            exp_mp32_sum,
            "tid={tid} waveMultiPrefixOp.i32 Sum"
        );
        assert_eq!(
            out[base + 11],
            exp_mp32_xor,
            "tid={tid} waveMultiPrefixOp.i32 Xor"
        );
        assert_eq!(
            got_mp64_sum, exp_mp64_sum,
            "tid={tid} waveMultiPrefixOp.i64 Sum"
        );
        assert_eq!(
            out[base + 14],
            exp_mp64_or as u32,
            "tid={tid} waveMultiPrefixOp.i64 Or lo"
        );
        assert_eq!(
            out[base + 15],
            exp_mp_bc,
            "tid={tid} waveMultiPrefixBitCount"
        );
    }
    eprintln!(
        "[entry393] dxil_sm67_dp4a_quad_mp: adapter=`{}` sg_size={lane_cnt} 8/8 exact PASS",
        env.info.device_name
    );

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 3. DXIL SM 6.6 64-bit atomicBinOp + atomicCompareExchange Overflowing u32::MAX
// ============================================================================

fn build_sm66_atomic64_bc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 2: i64
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResBind");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 3]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 6, 1, 4]); // 8: createHandleFromBinding
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 5, 1, 1, 1, 1, 2]); // 9: atomicBinOp.i64
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 5, 1, 1, 1, 2, 2]); // 10: atomicCmpXchg.i64
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 11: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3, 1]); // 12: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    for ty in [8u64, 9, 10, 11, 12] {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty, 0, 1, 0]);
    }
    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandleFromBinding"),
            (2, "dx.op.atomicBinOp.i64"),
            (3, "dx.op.atomicCompareExchange.i64"),
            (4, "dx.op.threadId"),
            (5, "dx.op.rawBufferStore"),
        ],
    );

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 7 (numthreads tag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(64)]); // 8 (x=64)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9 (y=z=1)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 10
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 11 (RawBuffer)
    w.end_subblock(4, mcb);
    emit_cs_entry_metadata(&mut w, 6, 6, 1, 7, 0, 7, 8, 9, 9, Some((10, 9, 11, 2)));

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let mut nxt = 12usize;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    let mut c_i32 = |v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_op_bind = c_i32(DXOP_CREATE_HANDLE_FROM_BINDING);
    let c_op_abin = c_i32(DXOP_ATOMIC_BINOP);
    let c_op_acas = c_i32(DXOP_ATOMIC_CMP_XCHG);
    let c_op_tid = c_i32(DXOP_THREAD_ID);
    let c_op_rbs = c_i32(DXOP_RAW_BUFFER_STORE);
    let c_i0 = c_i32(0);
    let c_i1 = c_i32(1);
    let c_i4 = c_i32(4);
    let c_i6 = c_i32(6); // UMin
    let c_i7 = c_i32(7); // UMax
    let c_i8 = c_i32(8);
    let c_i16 = c_i32(16);
    let c_i24 = c_i32(24);
    let c_i32_off = c_i32(32);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_uav_cls = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_mask_3 = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let c_b0 = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i64
    let mut c_i64 = |v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_add_delta = c_i64(0x0000_0001_0000_0002i64);
    let c_umin_base = c_i64(0x0000_0002_FFFF_FFF0i64);
    let c_umax_base = c_i64(0x0000_0003_0000_0001i64);
    let c_cas_cmp = c_i64(0x0000_0001_0000_0005i64);
    let c_cas_new = c_i64(0x0000_0009_0000_0042i64);
    let c_cas_bad = c_i64(0x0000_0002_AAAA_BBBBi64);
    let c_u64_32 = c_i64(32);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // ResBind
    let c_rb0 = {
        w.write_unabbrev(
            4,
            CST_CODE_AGGREGATE,
            &[c_i0 as u64, c_i0 as u64, c_i0 as u64, c_uav_cls as u64],
        );
        let id = nxt;
        nxt += 1;
        id
    };
    let c_rb1 = {
        w.write_unabbrev(
            4,
            CST_CODE_AGGREGATE,
            &[c_i1 as u64, c_i1 as u64, c_i0 as u64, c_uav_cls as u64],
        );
        let id = nxt;
        nxt += 1;
        id
    };
    w.end_subblock(4, fcb);

    let mut cur = nxt;
    let h_u0 = emit_call(&mut w, &mut cur, true, 1, &[c_op_bind, c_rb0, c_i0, c_b0]);
    let h_u1 = emit_call(&mut w, &mut cur, true, 1, &[c_op_bind, c_rb1, c_i1, c_b0]);
    let tid = emit_call(&mut w, &mut cur, true, 4, &[c_op_tid, c_i0]);
    let tid64 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, tid), 2, CAST_ZEXT]);
    cur += 1;

    // slot 0 (byte offset 0): Add64 crossing u32::MAX across 64 threads
    let _ = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_abin, h_u0, c_i0, c_i0, c_i0, c_i0, c_add_delta],
    );
    // slot 1 (byte offset 8): UMin64 across 64 threads: min is 0x2_FFFFFFF0 (tid 0)
    let min_cand = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, c_umin_base), rel(cur, tid64), BINOP_ADD],
    );
    cur += 1;
    let _ = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_abin, h_u0, c_i6, c_i8, c_i0, c_i0, min_cand],
    );
    // slot 2 (byte offset 16): UMax64 across 64 threads: max is 0x3_0000_0040 (tid 63)
    let max_cand = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, c_umax_base), rel(cur, tid64), BINOP_ADD],
    );
    cur += 1;
    let _ = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_abin, h_u0, c_i7, c_i16, c_i0, c_i0, max_cand],
    );
    // slot 3 (byte offset 24): CAS64 matching target -> exactly one winner returns old value
    let old_cas = emit_call(
        &mut w,
        &mut cur,
        true,
        3,
        &[c_op_acas, h_u0, c_i24, c_i0, c_i0, c_cas_cmp, c_cas_new],
    );
    let won = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, old_cas), rel(cur, c_cas_cmp), ICMP_EQ],
    );
    cur += 1;
    let won_u32 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, won), 1, CAST_ZEXT]);
    cur += 1;
    // Wait: store winner count in u1 slot 0 using 32-bit atomic OR just record old_cas when matched:
    // Use slot 4 (byte offset 32) on u0 for high-word mismatch CAS guard (must NOT overwrite).
    let _ = emit_call(
        &mut w,
        &mut cur,
        true,
        3,
        &[c_op_acas, h_u0, c_i32_off, c_i0, c_i0, c_cas_bad, c_cas_new],
    );

    // Write old_cas (lo, hi) and won_u32 into u1 at tid * 16 (and sum wins on CPU!)
    let old_lo = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, old_cas), 1, CAST_TRUNC]);
    cur += 1;
    let old_hi64 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, old_cas), rel(cur, c_u64_32), BINOP_LSHR],
    );
    cur += 1;
    let old_hi = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, old_hi64), 1, CAST_TRUNC]);
    cur += 1;
    let log_off = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i16), BINOP_MUL],
    );
    cur += 1;
    let log_off_8 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, log_off), rel(cur, c_i8), BINOP_ADD],
    );
    cur += 1;
    emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[
            c_op_rbs, h_u1, log_off, c_i0, old_lo, old_hi, c_i0, c_i0, c_mask_3, c_i4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[
            c_op_rbs, h_u1, log_off_8, c_i0, won_u32, c_i0, c_i0, c_i0, c_mask_3, c_i4,
        ],
    );

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

#[test]
fn entry393_dxil_sm66_atomic64_binop_and_cas_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxil_sm66_atomic64") else {
        return;
    };
    if !env.supports_buf_atomic64 {
        eprintln!(
            "[entry393 skip] dxil_sm66_atomic64: adapter `{}` lacks shaderBufferInt64Atomics",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let bc = build_sm66_atomic64_bc();
    let (cs_spirv, cs_bindings, wg) = compile_dxil_cs_opt(&env, &bc, 6, "entry393_sm66_atomic64");
    assert_eq!(wg, [64, 1, 1]);
    assert!(has_spv_cap(&cs_spirv, CAP_INT64));
    assert!(has_spv_cap(&cs_spirv, CAP_INT64_ATOMICS));

    let pso = D3d12ExecComputePsoSpec {
        id: 39320,
        cs_spirv,
        bindings: cs_bindings.clone(),
    };

    let init_u0 = u64s_to_bytes(&[
        0x0000_0000_FFFF_FFF0, // [0] Add64 start
        0x0000_0005_0000_0000, // [1] UMin64 start
        0x0000_0001_FFFF_FFFF, // [2] UMax64 start
        0x0000_0001_0000_0005, // [3] CAS64 match target
        0x0000_0001_AAAA_BBBB, // [4] CAS64 high-word mismatch guard
    ]);
    let log_bytes = 64 * 16u64;
    let b_u0 = find_binding(&cs_bindings, 4, 0);
    let b_u1 = find_binding(&cs_bindings, 4, 1);

    let res = env
        .exec
        .execute_batch(
            &[
                D3d12ExecResourceSpec {
                    id: 20,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 21,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: log_bytes,
                        is_upload: false,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 22,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 23,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: log_bytes,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ],
            &[(20, &init_u0)],
            &[(22, 40), (23, log_bytes as usize)],
            &[],
            &[pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 39320,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: b_u0.spirv_binding,
                            kind: b_u0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 20,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_u1.spirv_binding,
                            kind: b_u1.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 21,
                                offset: 0,
                                size: log_bytes,
                            },
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 22,
                    dst_offset: 0,
                    src_id: 20,
                    src_offset: 0,
                    num_bytes: 40,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 23,
                    dst_offset: 0,
                    src_id: 21,
                    src_offset: 0,
                    num_bytes: log_bytes,
                },
            ],
            None,
        )
        .expect("entry393 dxil sm66 atomic64 batch");

    let u0 = read_u64s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == 22)
            .unwrap()
            .1,
    );
    let log = read_u32s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == 23)
            .unwrap()
            .1,
    );

    let exp_add = 0x0000_0000_FFFF_FFF0u64 + 64 * 0x0000_0001_0000_0002u64;
    assert_eq!(u0[0], exp_add, "DXIL atomicBinOp Add64 overflow");
    assert_eq!(u0[1], 0x0000_0002_FFFF_FFF0u64, "DXIL atomicBinOp UMin64");
    assert_eq!(u0[2], 0x0000_0003_0000_0040u64, "DXIL atomicBinOp UMax64");
    assert_eq!(
        u0[3], 0x0000_0009_0000_0042u64,
        "DXIL atomicCompareExchange final"
    );
    assert_eq!(
        u0[4], 0x0000_0001_AAAA_BBBBu64,
        "DXIL atomicCompareExchange high-word mismatch must not overwrite"
    );

    let mut wins = 0u32;
    for tid in 0..64usize {
        let old = u64::from(log[tid * 4]) | (u64::from(log[tid * 4 + 1]) << 32);
        let won = log[tid * 4 + 2];
        if won == 1 {
            wins += 1;
            assert_eq!(old, 0x0000_0001_0000_0005u64, "winner old value");
        } else {
            assert_eq!(won, 0);
            assert_eq!(old, 0x0000_0009_0000_0042u64, "loser saw updated value");
        }
    }
    assert_eq!(wins, 1, "exactly one thread must win DXIL CAS64");
    eprintln!(
        "[entry393] dxil_sm66_atomic64: adapter=`{}` u0={u0:#x?} wins={wins} PASS",
        env.info.device_name
    );

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 4. DXIL SM 6.6 createHandleFromHeap + chained annotateHandle + checkAccessFullyMapped
// ============================================================================

fn build_sm66_heap_annotate_and_residency_bc(with_residency: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[18]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2, 2]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 9: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 10: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 6]); // 11: annotateHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 5, 2, 2, 4, 2]); // 12: rawBufferLoad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 4, 2]); // 13: rawBufferStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 14: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 2, 5, 2, 2, 2, 2, 2, 2, 2]); // 15: textureLoad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 2]); // 16: checkAccessFullyMapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 4, 2]); // 17: unused mirror
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 0, 0]); // 0: main
    for ty in [10u64, 11, 12, 13, 14, 15, 16] {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty, 0, 1, 0]);
    }
    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandleFromHeap"),
            (2, "dx.op.annotateHandle"),
            (3, "dx.op.rawBufferLoad"),
            (4, "dx.op.rawBufferStore"),
            (5, "dx.op.threadId"),
            (6, "dx.op.textureLoad"),
            (7, "dx.op.checkAccessFullyMapped"),
        ],
    );

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 9 (numthreads tag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 10 (x=4)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 11 (y=z=1)
    w.end_subblock(4, mcb);
    emit_cs_entry_metadata(&mut w, 8, 8, 2, 9, 0, 9, 10, 11, 11, None);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let mut nxt = 12usize;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let mut c_i32 = |v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_op_heap = c_i32(DXOP_CREATE_HANDLE_FROM_HEAP);
    let c_op_ann = c_i32(DXOP_ANNOTATE_HANDLE);
    let c_op_rbl = c_i32(DXOP_RAW_BUFFER_LOAD);
    let c_op_rbs = c_i32(DXOP_RAW_BUFFER_STORE);
    let c_op_tid = c_i32(DXOP_THREAD_ID);
    let c_op_tload = c_i32(DXOP_TEXTURE_LOAD);
    let c_op_chk = c_i32(DXOP_CHECK_ACCESS_FULLY_MAPPED);
    let c_i0 = c_i32(0);
    let c_i1 = c_i32(1);
    let c_i2 = c_i32(2);
    let c_i4 = c_i32(4);
    let c_i16 = c_i32(16);
    let c_i77 = c_i32(77);
    let c_k_tex = c_i32(2);
    let c_k_uav_buf = c_i32((11 | DXIL_RP_FLAG_IS_UAV) as i64);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_b0 = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_b1 = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let c_mask_f = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // ResourceProperties
    let p_tex = {
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_tex as u64, c_i0 as u64]);
        let id = nxt;
        nxt += 1;
        id
    };
    let p_uav_buf = {
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_uav_buf as u64, c_i0 as u64]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.end_subblock(4, fcb);

    let mut cur = nxt;
    let tid = emit_call(&mut w, &mut cur, true, 5, &[c_op_tid, c_i0]);

    // Non-uniform heap index for input buffers: slot = tid (0..3)
    // Chained annotateHandle tests Entry #389's fixed-point handle pre-scan.
    let h_src_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, tid, c_b0, c_b1]);
    let h_src_mid = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_src_raw, p_uav_buf]);
    let h_src = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_src_mid, p_uav_buf]);

    // Output buffer at heap index 4 (uniform)
    let h_dst_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i4, c_b0, c_b0]);
    let h_dst = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_dst_raw, p_uav_buf]);

    let loaded = emit_call(
        &mut w,
        &mut cur,
        true,
        3,
        &[c_op_rbl, h_src, c_i0, c_i0, c_mask_f, c_i4],
    );
    let v0 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, loaded), 0]);
    cur += 1;
    let v1 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, loaded), 1]);
    cur += 1;
    let v0_plus = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v0), rel(cur, c_i77), BINOP_ADD],
    );
    cur += 1;

    let (tex_x_u32, resident_u32) = if with_residency {
        let h_tex_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i0, c_b0, c_b0]);
        let h_tex = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_tex_raw, p_tex]);
        let tres = emit_call(
            &mut w,
            &mut cur,
            true,
            6,
            &[c_op_tload, h_tex, c_i0, tid, c_i0, c_i0, c_i0, c_i0, c_i0],
        );
        let tx = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, tres), 0]);
        cur += 1;
        let status = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, tres), 4]);
        cur += 1;
        let res_b = emit_call(&mut w, &mut cur, true, 7, &[c_op_chk, status]);
        let res_u = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, res_b), 2, CAST_ZEXT]);
        cur += 1;
        let tx_bits = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, tx), 2, 11]); // bitcast f32 -> i32
        cur += 1;
        (tx_bits, res_u)
    } else {
        (c_i1, c_i2)
    };

    let dst_off = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i16), BINOP_MUL],
    );
    cur += 1;
    emit_call(
        &mut w,
        &mut cur,
        false,
        4,
        &[
            c_op_rbs,
            h_dst,
            dst_off,
            c_i0,
            v0_plus,
            v1,
            tex_x_u32,
            resident_u32,
            c_mask_f,
            c_i4,
        ],
    );

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

#[test]
fn entry393_dxil_sm66_bindless_heap_annotate_and_residency_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxil_sm66_heap_residency") else {
        return;
    };
    if !env.info.capabilities.descriptor_indexing {
        eprintln!(
            "[entry393 skip] dxil_sm66_heap_residency: adapter `{}` lacks descriptor_indexing",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    // Mesa Lavapipe (vendor 0x10005) SIGSEGVs on OpImageSparseFetch against non-sparse
    // images (see Entry #386), so use a real reserved sparse 2D image with tile (0,0)
    // mapped on Lavapipe while keeping a standard resident texture on hardware GPUs.
    let use_reserved_sparse =
        env.supports_shader_resource_residency && env.info.vendor_id == 0x10005;
    let with_residency = env.supports_shader_resource_residency
        && (!use_reserved_sparse || env.supports_sparse_residency_image_2d);
    let bc = build_sm66_heap_annotate_and_residency_bc(with_residency);
    let (cs_spirv, cs_bindings, wg) =
        compile_dxil_cs_opt(&env, &bc, 6, "entry393_sm66_heap_residency");
    assert_eq!(wg, [4, 1, 1]);

    let pso = D3d12ExecComputePsoSpec {
        id: 39330,
        cs_spirv,
        bindings: cs_bindings.clone(),
    };

    let mut resources = Vec::new();
    let mut uploads: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut buf_slots = Vec::new();

    let src_vals: [(u32, u32); 4] = [
        (1000, 0xAAAA_0001),
        (2000, 0xBBBB_0002),
        (3000, 0xCCCC_0003),
        (4000, 0xDDDD_0004),
    ];
    for (i, &(a, b)) in src_vals.iter().enumerate() {
        let id = 100 + i as u64;
        let mut bytes = u32s_to_bytes(&[a, b, 0, 0]);
        bytes.resize(256, 0);
        uploads.push((id, bytes));
        resources.push(D3d12ExecResourceSpec {
            id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        });
        buf_slots.push((
            i as u32,
            D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: id,
                offset: 0,
                size: 256,
            },
        ));
    }
    // Heap slot 4 = destination UAV buffer
    let dst_id = 104u64;
    let rb_id = 105u64;
    resources.push(D3d12ExecResourceSpec {
        id: dst_id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: 256,
            is_upload: false,
            is_readback: false,
        },
        placed_heap: None,
    });
    resources.push(D3d12ExecResourceSpec {
        id: rb_id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: 256,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    });
    buf_slots.push((
        4,
        D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: dst_id,
            offset: 0,
            size: 256,
        },
    ));

    let mut bound_slots = vec![D3d12ExecBoundSlot {
        spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_BUF_ARRAY,
        kind: 6,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::DescriptorArray(buf_slots),
    }];

    let mut cmds = Vec::new();
    let tex_vals: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
    if with_residency {
        let up_tex_id = 200u64;
        let tex_id = 201u64;
        let (tex_w, tex_h) = if use_reserved_sparse {
            let probe_tiling = env
                .exec
                .create_reserved_resource(
                    299,
                    &D3d12ExecResourceKind::Texture2D {
                        width: 256,
                        height: 256,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        is_depth: false,
                        is_rtv: false,
                    },
                )
                .expect("probe sparse RGBA32F 2D image");
            let tw = probe_tiling.tile_shape.width_in_texels.max(4);
            let th = probe_tiling.tile_shape.height_in_texels.max(4);
            env.exec.destroy_resource(299);
            env.exec
                .create_reserved_resource(
                    tex_id,
                    &D3d12ExecResourceKind::Texture2D {
                        width: tw,
                        height: th,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        is_depth: false,
                        is_rtv: false,
                    },
                )
                .expect("create 1-tile sparse RGBA32F 2D image");
            env.exec
                .create_heap(D3d12ExecHeapSpec {
                    id: 298,
                    size_bytes: D3D12_STANDARD_TILE_SIZE_BYTES,
                    host_visible: false,
                })
                .expect("create sparse heap");
            env.exec
                .update_tile_mappings(
                    tex_id,
                    &[(
                        D3d12ExecTileCoordinate {
                            x: 0,
                            y: 0,
                            z: 0,
                            subresource: 0,
                        },
                        D3d12ExecTileRegion {
                            num_tiles: 1,
                            use_box: true,
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                    )],
                    Some(298),
                    &[D3d12ExecTileRange {
                        flag: D3d12ExecTileRangeFlag::None,
                        heap_tile_offset: 0,
                        tile_count: 1,
                    }],
                )
                .expect("bind tile (0,0)");
            (tw, th)
        } else {
            resources.push(D3d12ExecResourceSpec {
                id: tex_id,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            });
            (4u32, 4u32)
        };
        let mut tex_pixels = Vec::with_capacity(4 * 4 * 4);
        for _y in 0..4 {
            for &val in &tex_vals {
                tex_pixels.extend_from_slice(&[val, 0.0, 0.0, 1.0]);
            }
        }
        let tex_bytes = f32s_to_bytes(&tex_pixels);
        uploads.push((up_tex_id, tex_bytes));
        resources.push(D3d12ExecResourceSpec {
            id: up_tex_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        });
        let _ = (tex_w, tex_h);
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_tex_id,
            src_offset: 0,
            row_pitch: 64,
            width: 4,
            height: 4,
            depth: 1,
        });
        bound_slots.push(D3d12ExecBoundSlot {
            spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_TEX_ARRAY,
            kind: 5,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::DescriptorArray(vec![(
                0,
                D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
            )]),
        });
    }

    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 39330,
        bindings: bound_slots,
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: rb_id,
        dst_offset: 0,
        src_id: dst_id,
        src_offset: 0,
        num_bytes: 64,
    });

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, v)| (*id, v.as_slice())).collect();
    let res = env
        .exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(rb_id, 64)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("entry393 dxil sm66 heap+residency batch");

    let out = read_u32s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_id)
            .unwrap()
            .1,
    );
    for (i, &(a, b)) in src_vals.iter().enumerate() {
        let base = i * 4;
        assert_eq!(out[base], a + 77, "tid={i} bindless buffer read+add");
        assert_eq!(out[base + 1], b, "tid={i} bindless buffer read");
        if with_residency {
            let got_f = f32::from_bits(out[base + 2]);
            assert_eq!(got_f, tex_vals[i], "tid={i} sparse textureLoad texel");
            assert_eq!(
                out[base + 3],
                1,
                "tid={i} checkAccessFullyMapped resident==1"
            );
        } else {
            assert_eq!(out[base + 2], 1);
            assert_eq!(out[base + 3], 2);
        }
    }
    eprintln!(
        "[entry393] dxil_sm66_heap_residency: adapter=`{}` with_residency={with_residency} 4/4 PASS",
        env.info.device_name
    );

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 5. DXIL SM 6.6 RT Library callShader (159) proving CallableDataKHR live on GPU
// ============================================================================

fn build_sm66_dxil_call_shader_lib_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[17]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.CallData");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 6: { i32, i32 }
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "class.RWTexture2D");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2]); // 7
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 8: RenderTarget*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 9: CallData*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 10: i32*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 11: void() (raygen)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 9]); // 12: void(CallData*) (callable)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 7]); // 13: createHandleForLib(UAV)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 14: dispatchRaysIndex
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 9]); // 15: callShader
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 2, 3]); // 16: textureStore.i32
    w.end_subblock(4, tb);

    // Globals (0) and functions (1..8)
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[8, 0, 0, 0, 0, 0]); // 0: @OutImg
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 0, 0]); // 1: RayGenCall
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 0, 0]); // 2: CallableMulAdd
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 0, 0]); // 3: CallableXor
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 4: createHandleForLib
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 5: dispatchRaysIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 6: callShader
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 7: textureStore

    // Module constants (starts at 8)
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let mut nxt = 8usize;
    let mut c_i32 = |v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = nxt;
        nxt += 1;
        id
    };
    let c_0 = c_i32(0);
    let c_1 = c_i32(1);
    let c_2 = c_i32(2);
    let c_6 = c_i32(6);
    let c_7 = c_i32(7); // RayGen
    let c_8 = c_i32(8); // ShaderKind tag
    let c_12 = c_i32(12); // Callable
    let c_10 = c_i32(10);
    let c_100 = c_i32(100);
    let c_5 = c_i32(5);
    let c_77 = c_i32(77);
    let c_xor_k = c_i32(0x55AA);
    let c_op_tex_store = c_i32(DXOP_TEXTURE_STORE);
    let c_op_dri = c_i32(DXOP_DISPATCH_RAYS_INDEX);
    let c_op_call = c_i32(DXOP_CALL_SHADER);
    let c_op_chlib = c_i32(DXOP_CREATE_HANDLE_FOR_LIB);
    let c_tex2d = c_i32(2);
    let c_i32_fmt = c_i32(4); // DXIL comp type i32
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_mask_f = {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
        let id = nxt;
        nxt += 1;
        id
    };
    w.end_subblock(4, cb);
    let _ = c_2;

    let rg_mangled = "\u{1}?RayGenCall@@YAXXZ";
    let c0_mangled = "\u{1}?CallableMulAdd@@YAXUCallData@@@Z";
    let c1_mangled = "\u{1}?CallableXor@@YAXUCallData@@@Z";

    emit_vst(
        &mut w,
        &[
            (0, "OutImg"),
            (1, rg_mangled),
            (2, c0_mangled),
            (3, c1_mangled),
            (4, "dx.op.createHandleForLib.class.RWTexture2D"),
            (5, "dx.op.dispatchRaysIndex.i32"),
            (6, "dx.op.callShader.struct.CallData"),
            (7, "dx.op.textureStore.i32"),
        ],
    );

    // Body 0: RayGenCall (0 args)
    let fb0 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = nxt;
    // alloca struct.CallData
    w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[6, 2, 12, 3]);
    let data = cur;
    cur += 1;
    let px = emit_call(&mut w, &mut cur, true, 5, &[c_op_dri, c_0]);
    // data.a = 10 + px; data.b = 100
    let init_a = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, c_10), rel(cur, px), BINOP_ADD],
    );
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 6, rel(cur, data), rel(cur, c_0), rel(cur, c_0)],
    );
    let ptr_a = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_STORE,
        &[rel(cur, ptr_a), rel(cur, init_a), 0, 0],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 6, rel(cur, data), rel(cur, c_0), rel(cur, c_1)],
    );
    let ptr_b = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_STORE,
        &[rel(cur, ptr_b), rel(cur, c_100), 0, 0],
    );

    // Call shader index = px & 1 (0 -> CallableMulAdd, 1 -> CallableXor)
    let sbt_idx = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, px), rel(cur, c_1), BINOP_AND],
    );
    cur += 1;
    emit_call(&mut w, &mut cur, false, 6, &[c_op_call, sbt_idx, data]);

    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, ptr_a), 2, 0, 0]);
    let out_a = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, ptr_b), 2, 0, 0]);
    let out_b = cur;
    cur += 1;

    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 0), 7, 0, 0]);
    let uav_val = cur;
    cur += 1;
    let h_uav = emit_call(&mut w, &mut cur, true, 4, &[c_op_chlib, uav_val]);
    emit_call(
        &mut w,
        &mut cur,
        false,
        7,
        &[
            c_op_tex_store,
            h_uav,
            px,
            c_0,
            c_0,
            out_a,
            out_b,
            sbt_idx,
            c_1,
            c_mask_f,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb0);

    // Body 1: CallableMulAdd (arg nxt = %data)
    let fb1 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let arg_data1 = nxt;
    let mut c1 = nxt + 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 6, rel(c1, arg_data1), rel(c1, c_0), rel(c1, c_0)],
    );
    let p1a = c1;
    c1 += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 6, rel(c1, arg_data1), rel(c1, c_0), rel(c1, c_1)],
    );
    let p1b = c1;
    c1 += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(c1, p1a), 2, 0, 0]);
    let v1a = c1;
    c1 += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(c1, p1b), 2, 0, 0]);
    let v1b = c1;
    c1 += 1;
    // a = a * 5 + 77; b = b + 1
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(c1, v1a), rel(c1, c_5), BINOP_MUL],
    );
    let m1 = c1;
    c1 += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(c1, m1), rel(c1, c_77), BINOP_ADD],
    );
    let r1a = c1;
    c1 += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(c1, v1b), rel(c1, c_1), BINOP_ADD],
    );
    let r1b = c1;
    c1 += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(c1, p1a), rel(c1, r1a), 0, 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(c1, p1b), rel(c1, r1b), 0, 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb1);

    // Body 2: CallableXor (arg nxt = %data)
    let fb2 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let arg_data2 = nxt;
    let mut c2 = nxt + 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 6, rel(c2, arg_data2), rel(c2, c_0), rel(c2, c_0)],
    );
    let p2a = c2;
    c2 += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 6, rel(c2, arg_data2), rel(c2, c_0), rel(c2, c_1)],
    );
    let p2b = c2;
    c2 += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(c2, p2a), 2, 0, 0]);
    let v2a = c2;
    c2 += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(c2, p2b), 2, 0, 0]);
    let v2b = c2;
    c2 += 1;
    // a = a ^ 0x55AA; b = b + a
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(c2, v2a), rel(c2, c_xor_k), 12],
    ); // BINOP_XOR = 12
    let r2a = c2;
    c2 += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(c2, v2b), rel(c2, r2a), BINOP_ADD],
    );
    let r2b = c2;
    c2 += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(c2, p2a), rel(c2, r2a), 0, 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(c2, p2b), rel(c2, r2b), 0, 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb2);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_6 as u64]); // 2
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 3: {"lib", 6, 6}
    w.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // 4: @OutImg
    write_str_rec(&mut w, 4, METADATA_STRING, "OutImg"); // 5
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_0 as u64]); // 6: 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_1 as u64]); // 7: 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_tex2d as u64]); // 8: Tex2D
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_i32_fmt as u64]); // 9: i32 elem
    w.write_unabbrev(4, METADATA_NODE, &[6, 9]); // 10: !{i32 0, i32 4}
    w.write_unabbrev(4, METADATA_NODE, &[6, 4, 5, 6, 6, 7, 8, 6, 6, 6, 10]); // 11: uav0
    w.write_unabbrev(4, METADATA_NODE, &[11]); // 12: uav list
    w.write_unabbrev(4, METADATA_NODE, &[0, 12, 0, 0]); // 13: dx.resources
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_8 as u64]); // 14: tag ShaderKind
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_7 as u64]); // 15: RayGen
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_12 as u64]); // 16: Callable
    w.write_unabbrev(4, METADATA_NODE, &[14, 15]); // 17: rg props
    w.write_unabbrev(4, METADATA_NODE, &[14, 16]); // 18: call props
    w.write_unabbrev(4, METADATA_VALUE, &[11, 1]); // 19: fn RayGenCall
    write_str_rec(&mut w, 4, METADATA_STRING, rg_mangled); // 20
    w.write_unabbrev(4, METADATA_NODE, &[19, 20, 0, 13, 17]); // 21: ep rg
    w.write_unabbrev(4, METADATA_VALUE, &[12, 2]); // 22: fn CallableMulAdd
    write_str_rec(&mut w, 4, METADATA_STRING, c0_mangled); // 23
    w.write_unabbrev(4, METADATA_NODE, &[22, 23, 0, 13, 18]); // 24: ep c0
    w.write_unabbrev(4, METADATA_VALUE, &[12, 3]); // 25: fn CallableXor
    write_str_rec(&mut w, 4, METADATA_STRING, c1_mangled); // 26
    w.write_unabbrev(4, METADATA_NODE, &[25, 26, 0, 13, 18]); // 27: ep c1
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]); // 0-based index of md 3
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[12]); // 0-based index of md 13
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[20, 23, 26]); // 0-based indices of md 21, 24, 27
    w.end_subblock(4, mdb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Library, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", chunk.as_slice())])
}

#[test]
fn entry393_dxil_sm66_call_shader_rt_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxil_call_shader") else {
        return;
    };
    if !env.info.capabilities.ray_tracing_pipeline {
        eprintln!(
            "[entry393 skip] dxil_call_shader: adapter `{}` lacks VK_KHR_ray_tracing_pipeline",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let lib_dxbc = build_sm66_dxil_call_shader_lib_dxbc();
    let wave_target = if env.info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let empty_cbv = BTreeMap::new();
    let compile_entry = |name: &str| {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &lib_dxbc,
            name,
            &empty_cbv,
            wave_target,
            None,
            (env.info.vendor_id, env.info.device_id, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("entry {name} compile failed: {e}"));
        validate_spirv(&compiled.spirv.words)
            .unwrap_or_else(|e| panic!("entry {name} pre-opt invalid: {e}"));
        let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
            .unwrap_or_else(|e| panic!("entry {name} spv_opt failed: {e}"));
        validate_spirv(&opt).unwrap_or_else(|e| panic!("entry {name} post-opt invalid: {e}"));
        (opt, to_exec_bindings(&compiled.bindings))
    };

    let (rg_spv, rg_bindings) = compile_entry("RayGenCall");
    let (c0_spv, c0_bindings) = compile_entry("CallableMulAdd");
    let (c1_spv, c1_bindings) = compile_entry("CallableXor");

    let pso_spec = D3d12ExecRtPsoSpec {
        id: 39340,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGenCall".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CallableMulAdd".to_owned(),
                stage: D3d12ExecRtShaderStage::Callable,
                spirv: c0_spv,
                bindings: c0_bindings,
            },
            D3d12ExecRtShaderSpec {
                export_name: "CallableXor".to_owned(),
                stage: D3d12ExecRtShaderStage::Callable,
                spirv: c1_spv,
                bindings: c1_bindings,
            },
        ],
        hit_groups: Vec::new(),
        max_recursion_depth: 1,
    };

    let handles = env
        .exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso for DXIL callShader library");

    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGenCall"]),
        &[],
        &[],
        &[
            SbtRecord::handle_only(&handles["CallableMulAdd"]),
            SbtRecord::handle_only(&handles["CallableXor"]),
        ],
    )
    .expect("pack SBT buffer");

    let w = 4u32;
    let h = 1u32;
    let row_pitch = 256u32;
    let sbt_id = 39341u64;
    let img_id = 39342u64;
    let rb_id = 39343u64;
    let out_b = find_binding(&rg_bindings, 10, 0);

    let res = env
        .exec
        .execute_batch(
            &[
                D3d12ExecResourceSpec {
                    id: sbt_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: sbt_layout.total_bytes.max(256),
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: img_id,
                    kind: D3d12ExecResourceKind::Texture2D {
                        width: w,
                        height: h,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
                        is_depth: false,
                        is_rtv: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: rb_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: u64::from(row_pitch),
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ],
            &[(sbt_id, sbt_bytes.as_slice())],
            &[(rb_id, row_pitch as usize)],
            &[],
            &[],
            &[
                D3d12ExecCommand::TraceRays {
                    pso_id: pso_spec.id,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: out_b.spirv_binding,
                        kind: out_b.kind,
                        stages: SHADER_STAGE_ALL_RT_KHR,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: img_id,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: 4,
                        },
                    }],
                    raygen: sbt_layout.raygen.to_dispatch_region(sbt_id),
                    miss: sbt_layout.miss.to_dispatch_region(sbt_id),
                    hit_group: sbt_layout.hit_group.to_dispatch_region(sbt_id),
                    callable: sbt_layout.callable.to_dispatch_region(sbt_id),
                    width: w,
                    height: h,
                    depth: 1,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: img_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("entry393 dxil callShader TraceRays batch");

    let buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_id)
        .unwrap()
        .1;
    for px in 0..4u32 {
        let got = read_rgba32u_pixel(buf, row_pitch as usize, px as usize, 0);
        let init_a = 10 + px;
        let exp = if (px & 1) == 0 {
            [init_a * 5 + 77, 101, 0, 1]
        } else {
            let x = init_a ^ 0x55AA;
            [x, 100 + x, 1, 1]
        };
        assert_eq!(got, exp, "DXIL callShader px={px}");
    }
    eprintln!(
        "[entry393] dxil_call_shader: adapter=`{}` 4/4 callable results exact PASS",
        env.info.device_name
    );

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
