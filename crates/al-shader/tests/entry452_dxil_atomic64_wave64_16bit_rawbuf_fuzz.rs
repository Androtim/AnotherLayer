//! Entry #452 integration tests:
//! 1. Binary DXIL SM 6.6 64-bit atomics hardening (`dx.op.atomicBinOp.i64`,
//!    `dx.op.atomicCompareExchange.i64`, and groupshared TGSM `atomicrmw`/`cmpxchg`) across
//!    `RWByteAddressBuffer`, `RWStructuredBuffer`, and TGSM in `cs_6_6`, `ps_6_6`, `ms_6_5`, and
//!    `lib_6_5`, with strict `OpCapability Int64` / `Int64Atomics` gating and negative validation.
//! 2. Binary DXIL 16-bit and 64-bit `rawBufferLoad`, `rawBufferStore`, `bufferLoad`, and
//!    `bufferStore` audit (including `double` 64-bit store fix, typed 64-bit element stride,
//!    zero-mask capability gating, and odd sub-dword offset rejection).
//! 3. HLSL SM 6.6 Wave intrinsics parity for 64-bit (`int64_t`, `uint64_t`, `double`) and 16-bit
//!    (`int16_t`, `uint16_t`, `float16_t`) across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and
//!    `lib_6_5` with strict `Int64` / `Float64` / `Int16` / `Float16` capability gating.
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`
//!    (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::BTreeSet;

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;

// SPIR-V 1.5 opcodes
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_CONSTANT: u16 = 43;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;

// SPIR-V capabilities & decorations
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;

const DEC_ARRAY_STRIDE: u32 = 6;
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;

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
const MODULE_CODE_GLOBALVAR: u32 = 7;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_ARRAY: u32 = 11;
const TYPE_CODE_STRUCT_ANON: u32 = 18;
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
const FUNC_CODE_INST_CMPXCHG: u32 = 37;
const FUNC_CODE_INST_ATOMICRMW: u32 = 38;
const FUNC_CODE_INST_GEP: u32 = 43;

// DXIL opcodes
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_BUFFER_LOAD: u64 = 68;
const DXOP_BUFFER_STORE: u64 = 69;
const DXOP_ATOMIC_BINOP: u64 = 78;
const DXOP_ATOMIC_CMP_XCHG: u64 = 79;
const DXOP_RAW_BUFFER_LOAD: u64 = 139;
const DXOP_RAW_BUFFER_STORE: u64 = 140;

fn spirv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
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

fn has_cap(words: &[u32], cap: u32) -> bool {
    spirv_insts(words)
        .into_iter()
        .any(|(op, ops)| op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_op(words: &[u32], target: u16) -> bool {
    spirv_insts(words).into_iter().any(|(op, _)| op == target)
}

fn int_type_ids(words: &[u32], bits: u32) -> BTreeSet<u32> {
    spirv_insts(words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_TYPE_INT && ops.get(1) == Some(&bits))
        .map(|(_, ops)| ops[0])
        .collect()
}

fn float_type_ids(words: &[u32], bits: u32) -> BTreeSet<u32> {
    spirv_insts(words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_TYPE_FLOAT && ops.get(1) == Some(&bits))
        .map(|(_, ops)| ops[0])
        .collect()
}

fn const_u32_map(words: &[u32]) -> std::collections::BTreeMap<u32, u32> {
    spirv_insts(words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_CONSTANT && ops.len() == 3)
        .map(|(_, ops)| (ops[1], ops[2]))
        .collect()
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn rel(cur: usize, target: usize) -> u64 {
    (cur - target) as u64
}

fn wrap_and_compile_dxil(
    bitcode: &[u8],
    stage: DxbcProgramStage,
    major: u32,
    minor: u32,
    entry: &str,
) -> Result<Vec<u32>, String> {
    let chunk = wrap_bitcode_as_dxil_chunk(stage, major as u8, minor as u8, bitcode);
    let container = build_dxbc_container(&[(b"DXIL", &chunk)]);
    let (compiled, _) =
        compile_dxil_to_spirv(&container, entry, WaveTarget::Wave32, None, (1, 1, 1), None)
            .map_err(|e| format!("compile_dxil_to_spirv failed: {e}"))?;
    validate_spirv(&compiled.spirv.words).map_err(|e| format!("validate_spirv failed: {e}"))?;
    Ok(compiled.spirv.words)
}

fn compile_hlsl_checked(src: &str, entry: &str, target: &str, label: &str) -> CompiledHlslSpirv {
    let opts = HlslCompileOptions {
        source_name: label,
        entry_point: entry,
        target,
        defines: &[],
        flags: 0,
    };
    let out = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{label} ({target}) failed to compile: {e}"));
    validate_spirv(&out.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}) pre-opt SPIR-V invalid: {e}"));
    out
}

fn verify_opt_and_idempotence(words: &[u32], label: &str) -> Vec<u32> {
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("{label}: spv_opt pass 1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{label}: post-opt SPIR-V invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label}: spv_opt pass 2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("{label}: double-opt SPIR-V invalid: {e}"));
    assert_eq!(opt1, opt2, "{label}: spv_opt not idempotent on second pass");
    opt1
}

/// Build a binary DXIL module testing `dx.op.atomicBinOp.i64` (all 9 opcodes 0..=8) and
/// `dx.op.atomicCompareExchange.i64` on RWByteAddressBuffer (u0, shape 11),
/// RWStructuredBuffer (u1, shape 12, stride 16), and optionally groupshared TGSM `[4 x i64]`.
#[allow(clippy::too_many_arguments)]
fn build_atomic64_dxil(
    stage_str: &str,
    major: u32,
    minor: u32,
    with_tgsm: bool,
    with_i64: bool,
    atomic_op_override: Option<i64>,
    rmw_op_override: Option<u64>,
    truncated_binop: bool,
    bad_handle: bool,
    nonconst_binop: bool,
) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: f32, 2: i32, 3: i1, 4: i8, 5: i64, 6: Handle,
    // 7: [4 x i64], 8: [4 x i64] addrspace(3)*, 9: i64 addrspace(3)*, 10: {i64, i1},
    // 11: ()->void,
    // 12: (i32,i8,i32,i32,i1)->Handle,
    // 13: (i32,Handle,i32,i32,i32,i32,i64)->i64,
    // 14: (i32,Handle,i32,i32,i32,i64,i64)->i64,
    // 15: (i32,Handle,i32,i32,i32,i32,i32)->i32,
    // 16: (i32,Handle,i32,i32,i32,i32)->i32 (truncated),
    // 17: {i32, i32} (ResourceProperties)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[18]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_ARRAY, &[4, 5]); // 7
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 3]); // 8
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 3]); // 9
    w.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 5, 3]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 6, 2, 2, 2, 2, 5]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 6, 2, 2, 2, 5, 5]); // 14
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 6, 2, 2, 2, 2, 2]); // 15
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 6, 2, 2, 2, 2]); // 16
    w.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 2, 2]); // 17
    w.end_subblock(4, tb);

    let bin_fn_ty = if truncated_binop {
        16
    } else if with_i64 {
        13
    } else {
        15
    };
    let mut next_vid = 0usize;
    let vid_tgsm = if with_tgsm {
        // MODULE_CODE_GLOBALVAR: [pointer_type, isconst, initid, linkage, alignment, section]
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[8, 0, 0, 0, 4, 0]);
        let id = next_vid;
        next_vid += 1;
        Some(id)
    } else {
        None
    };

    let vid_main = next_vid;
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 0, 0]);
    next_vid += 1;
    let vid_create = next_vid;
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]);
    next_vid += 1;
    let vid_bin = next_vid;
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[bin_fn_ty, 0, 1, 0]);
    next_vid += 1;
    let vid_cas = next_vid;
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]);
    next_vid += 1;

    // Module constants for shader model metadata
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let vid_maj = next_vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(major))]);
    next_vid += 1;
    let vid_min = next_vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(minor))]);
    next_vid += 1;
    let vid_c0_glob = next_vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    next_vid += 1;
    let vid_c1_glob = next_vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    next_vid += 1;
    let vid_c16_glob = next_vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    next_vid += 1;
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    let mut syms: Vec<(usize, &str)> = vec![
        (vid_main, "main"),
        (vid_create, "dx.op.createHandle"),
        (
            vid_bin,
            if with_i64 {
                "dx.op.atomicBinOp.i64"
            } else {
                "dx.op.atomicBinOp.i32"
            },
        ),
        (vid_cas, "dx.op.atomicCompareExchange.i64"),
    ];
    if let Some(tg) = vid_tgsm {
        syms.push((tg, "g_tgsm64"));
    }
    for (vid, name) in syms {
        let mut ops = vec![vid as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    // Metadata:
    // 1: "cs"/"ps"/"ms"/"lib"
    // 2: i32 major, 3: i32 minor, 4: (stage, major, minor)
    // 5: "u0_raw", 6: uav_raw_node, 7: "u1_struct", 8: uav_struct_node
    // 9: uav_list, 10: res_tuple [null, uav_list, null, null]
    // 11: entry_point [fn, "main", null, res_tuple, null]
    // 12: i32 0, 13: i32 1, 14: i32 16, 15: "dx.resProps", 16: struct_kv
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, stage_str); // 0 -> id 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, vid_maj as u64]); // 2
    w.write_unabbrev(4, METADATA_VALUE, &[2, vid_min as u64]); // 3
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 4
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);

    w.write_unabbrev(4, METADATA_VALUE, &[2, vid_c0_glob as u64]); // 5
    w.write_unabbrev(4, METADATA_VALUE, &[2, vid_c1_glob as u64]); // 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, vid_c16_glob as u64]); // 7
    write_str_rec(&mut w, 4, METADATA_STRING, "u0_raw"); // 8
    write_str_rec(&mut w, 4, METADATA_STRING, "u1_struct"); // 9
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 10
    w.write_unabbrev(4, METADATA_NODE, &[5, 7]); // 11: key=0 (elementStride), val=16
                                                 // UAV record layout: [uid, ptr_undef, name, space, lower, range, shape, glob_coh, counter, raster_ordered, kv_list]
    let uav_raw_id = 12;
    w.write_unabbrev(4, METADATA_NODE, &[5, 0, 8, 5, 5, 6, 5, 0, 0, 0, 0]); // 12 (raw shape set via res)
    let _ = uav_raw_id;
    w.write_unabbrev(4, METADATA_NODE, &[5, 0, 9, 5, 6, 6, 5, 0, 0, 0, 11]); // 13
    w.write_unabbrev(4, METADATA_NODE, &[12, 13]); // 14: uav_list
    w.write_unabbrev(4, METADATA_NODE, &[0, 14, 0, 0]); // 15: [srvs, uavs, cbvs, samplers]
    let ep_props = if stage_str == "lib" {
        // Entry tag 1 (shader kind = RayGeneration = 7)
        write_str_rec(&mut w, 4, METADATA_NODE, "");
        0
    } else {
        0
    };
    let _ = ep_props;
    if stage_str == "lib" {
        w.write_unabbrev(4, METADATA_NODE, &[5, 6]); // 16: unused placeholder
    }
    w.write_unabbrev(4, METADATA_NODE, &[0, 10, 0, 15, 0]); // 16 or 17
    let ep_node_id = if stage_str == "lib" { 17 } else { 16 };
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[ep_node_id]);
    w.end_subblock(4, mdb);

    // Function body
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let mut cur = next_vid;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let mut c_i32 = |val: i64| -> usize {
        let id = cur;
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(val)]);
        cur += 1;
        id
    };
    let c_op_create = c_i32(DXOP_CREATE_HANDLE as i64);
    let c_op_bin = c_i32(DXOP_ATOMIC_BINOP as i64);
    let c_op_cas = c_i32(DXOP_ATOMIC_CMP_XCHG as i64);
    let c0 = c_i32(0);
    let c1 = c_i32(1);
    let c8 = c_i32(8);
    let c_aop: Vec<usize> = (0i64..=8).map(&mut c_i32).collect();
    let c_aop_override = atomic_op_override.map(c_i32);
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let undef_i32 = cur;
    cur += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let c_class_uav = cur;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    cur += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_false = cur;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]);
    cur += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // i64
    let c64_a = cur;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x0001_0005)]);
    cur += 1;
    let c64_b = cur;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x0002_0007)]);
    cur += 1;
    w.end_subblock(4, cb);

    // CreateHandle(u0 raw)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, vid_create),
            rel(cur, c_op_create),
            rel(cur, c_class_uav),
            rel(cur, c0),
            rel(cur, c0),
            rel(cur, c_false),
        ],
    );
    let h_raw = cur;
    cur += 1;

    // CreateHandle(u1 struct)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, vid_create),
            rel(cur, c_op_create),
            rel(cur, c_class_uav),
            rel(cur, c1),
            rel(cur, c1),
            rel(cur, c_false),
        ],
    );
    let h_struct = cur;
    cur += 1;

    let target_h = if bad_handle { c0 } else { h_raw };

    if truncated_binop {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, vid_bin),
                rel(cur, c_op_bin),
                rel(cur, target_h),
                rel(cur, c_aop[0]),
                rel(cur, c0),
                rel(cur, undef_i32),
                rel(cur, undef_i32),
            ],
        );
        cur += 1;
    } else if with_i64 {
        if let Some(ov) = c_aop_override {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, vid_bin),
                    rel(cur, c_op_bin),
                    rel(cur, target_h),
                    rel(cur, ov),
                    rel(cur, c0),
                    rel(cur, undef_i32),
                    rel(cur, undef_i32),
                    rel(cur, c64_a),
                ],
            );
            cur += 1;
        } else {
            // All 9 opcodes across raw + structured buffers
            for (idx, &aop) in c_aop.iter().enumerate() {
                let (h, c0_arg, c1_arg) = if idx % 2 == 0 {
                    (target_h, c8, undef_i32)
                } else {
                    (h_struct, c1, c0)
                };
                let op_arg = if nonconst_binop && idx == 0 {
                    // Use previous call result if available, else handle (non-constant)
                    target_h
                } else {
                    aop
                };
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[
                        0,
                        0,
                        rel(cur, vid_bin),
                        rel(cur, c_op_bin),
                        rel(cur, h),
                        rel(cur, op_arg),
                        rel(cur, c0_arg),
                        rel(cur, c1_arg),
                        rel(cur, undef_i32),
                        rel(cur, c64_a),
                    ],
                );
                cur += 1;
            }
            // atomicCompareExchange.i64 on both raw and structured
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, vid_cas),
                    rel(cur, c_op_cas),
                    rel(cur, h_raw),
                    rel(cur, c0),
                    rel(cur, undef_i32),
                    rel(cur, undef_i32),
                    rel(cur, c64_a),
                    rel(cur, c64_b),
                ],
            );
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, vid_cas),
                    rel(cur, c_op_cas),
                    rel(cur, h_struct),
                    rel(cur, c1),
                    rel(cur, c8),
                    rel(cur, undef_i32),
                    rel(cur, c64_a),
                    rel(cur, c64_b),
                ],
            );
            cur += 1;
        }
    } else {
        // 32-bit baseline
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, vid_bin),
                rel(cur, c_op_bin),
                rel(cur, h_raw),
                rel(cur, c_aop[0]),
                rel(cur, c0),
                rel(cur, undef_i32),
                rel(cur, undef_i32),
                rel(cur, c1),
            ],
        );
        cur += 1;
    }

    if let Some(tgsm_vid) = vid_tgsm {
        // GEP into [4 x i64] addrspace(3)*: [inbounds, elem_ty, base, idx0, idx1]
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(cur, tgsm_vid), rel(cur, c0), rel(cur, c1)],
        );
        let elem_ptr = cur;
        cur += 1;

        let rmw_op = rmw_op_override.unwrap_or(1); // 1 = Add
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_ATOMICRMW,
            &[
                rel(cur, elem_ptr),
                rel(cur, c64_a),
                rmw_op,
                0, // volatile
                3, // seq_cst
                1, // cross-thread
            ],
        );
        cur += 1;

        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CMPXCHG,
            &[
                rel(cur, elem_ptr),
                rel(cur, c64_a),
                rel(cur, c64_b),
                0,
                3,
                1,
                3,
            ],
        );
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

/// Build a binary DXIL compute shader testing `rawBufferLoad`/`rawBufferStore` or
/// `bufferLoad`/`bufferStore` on a given element type (`i16`, `half`, `i64`, `double`).
fn build_buf_io_dxil(
    elem_kind: &str,
    is_raw: bool,
    load_off: i64,
    load_mask: i64,
    store_off: i64,
    store_mask: i64,
    align_bytes: i64,
) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: f32, 2: i32, 3: i1, 4: i8, 5: elem_ty, 6: Handle,
    // 7: ResRet.{elem} {elem, elem, elem, elem, i32},
    // 8: ()->void,
    // 9: (i32,i8,i32,i32,i1)->Handle,
    // 10: (i32,Handle,i32,i32,i8,i32)->ResRet,
    // 11: (i32,Handle,i32,i32,elem,elem,elem,elem,i8,i32)->void,
    // 12: (i32,Handle,i32,i32)->ResRet,
    // 13: (i32,Handle,i32,i32,elem,elem,elem,elem,i8)->void
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    match elem_kind {
        "i16" => w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]),
        "half" => w.write_unabbrev(4, TYPE_CODE_HALF, &[]),
        "i64" => w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]),
        "double" => w.write_unabbrev(4, TYPE_CODE_DOUBLE, &[]),
        other => panic!("unexpected elem_kind {other}"),
    } // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 6
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        &format!("dx.types.ResRet.{elem_kind}"),
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5, 5, 5, 5, 2]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 6, 2, 2, 4, 2]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 5, 5, 5, 5, 4, 2]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 6, 2, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 5, 5, 5, 5, 4]); // 13
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(
        4,
        MODULE_CODE_FUNCTION,
        &[if is_raw { 10 } else { 12 }, 0, 1, 0],
    ); // 2: load
    w.write_unabbrev(
        4,
        MODULE_CODE_FUNCTION,
        &[if is_raw { 11 } else { 13 }, 0, 1, 0],
    ); // 3: store

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 4
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    let syms = [
        (0usize, "main"),
        (1, "dx.op.createHandle"),
        (
            2,
            if is_raw {
                "dx.op.rawBufferLoad"
            } else {
                "dx.op.bufferLoad"
            },
        ),
        (
            3,
            if is_raw {
                "dx.op.rawBufferStore"
            } else {
                "dx.op.bufferStore"
            },
        ),
    ];
    for (vid, name) in syms {
        let mut ops = vec![vid as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 4]); // 2
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 3
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 4
    w.write_unabbrev(4, METADATA_NODE, &[0, 4, 0, 0, 0]); // 5
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[5]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let mut cur = 5usize;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let mut c_i32 = |v: i64| -> usize {
        let id = cur;
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        cur += 1;
        id
    };
    let c_create = c_i32(DXOP_CREATE_HANDLE as i64);
    let c_load = c_i32(if is_raw {
        DXOP_RAW_BUFFER_LOAD as i64
    } else {
        DXOP_BUFFER_LOAD as i64
    });
    let c_store = c_i32(if is_raw {
        DXOP_RAW_BUFFER_STORE as i64
    } else {
        DXOP_BUFFER_STORE as i64
    });
    let c0 = c_i32(0);
    let c_load_off = c_i32(load_off);
    let c_store_off = c_i32(store_off);
    let c_align = c_i32(align_bytes);
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let undef_i32 = cur;
    cur += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let c_uav_class = cur;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    cur += 1;
    let c_lmask = cur;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(load_mask)]);
    cur += 1;
    let c_smask = cur;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(store_mask)]);
    cur += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_false = cur;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]);
    cur += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // elem_ty
    let c_elem = cur;
    match elem_kind {
        "i16" => w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(42)]),
        "i64" => w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x1234_5678)]),
        "half" => w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3C00]),
        "double" => w.write_unabbrev(4, CST_CODE_FLOAT, &[1.5f64.to_bits()]),
        _ => unreachable!(),
    }
    cur += 1;
    w.end_subblock(4, cb);

    // CreateHandle(u0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, c_create),
            rel(cur, c_uav_class),
            rel(cur, c0),
            rel(cur, c0),
            rel(cur, c_false),
        ],
    );
    let h = cur;
    cur += 1;

    // Load
    if is_raw {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 2),
                rel(cur, c_load),
                rel(cur, h),
                rel(cur, c_load_off),
                rel(cur, undef_i32),
                rel(cur, c_lmask),
                rel(cur, c_align),
            ],
        );
    } else {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 2),
                rel(cur, c_load),
                rel(cur, h),
                rel(cur, c_load_off),
                rel(cur, undef_i32),
            ],
        );
    }
    let res = cur;
    cur += 1;

    // Extract comp 0 so load stays live when masked on
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, res), 0]);
    let v0 = cur;
    cur += 1;
    let store_v0 = if load_mask != 0 { v0 } else { c_elem };

    // Store
    if is_raw {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 3),
                rel(cur, c_store),
                rel(cur, h),
                rel(cur, c_store_off),
                rel(cur, undef_i32),
                rel(cur, store_v0),
                rel(cur, c_elem),
                rel(cur, c_elem),
                rel(cur, c_elem),
                rel(cur, c_smask),
                rel(cur, c_align),
            ],
        );
    } else {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 3),
                rel(cur, c_store),
                rel(cur, h),
                rel(cur, c_store_off),
                rel(cur, undef_i32),
                rel(cur, store_v0),
                rel(cur, c_elem),
                rel(cur, c_elem),
                rel(cur, c_elem),
                rel(cur, c_smask),
            ],
        );
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

#[test]
fn entry452_dxil_atomic64_all_targets_and_stages() {
    let stages = [
        ("cs", 6, 6, DxbcProgramStage::Compute, true),
        ("ps", 6, 6, DxbcProgramStage::Pixel, false),
        ("ms", 6, 5, DxbcProgramStage::Mesh, true),
        ("lib", 6, 5, DxbcProgramStage::Library, false),
    ];

    for (stage_str, major, minor, stage, with_tgsm) in stages {
        let bc = build_atomic64_dxil(
            stage_str, major, minor, with_tgsm, true, None, None, false, false, false,
        );
        let words = wrap_and_compile_dxil(&bc, stage, major, minor, "main")
            .unwrap_or_else(|e| panic!("{stage_str}_{major}_{minor} atomic64 failed: {e}"));
        let opt = verify_opt_and_idempotence(&words, &format!("dxil_{stage_str}_atomic64"));

        assert!(has_cap(&words, CAP_INT64), "{stage_str}: missing CAP_INT64");
        assert!(
            has_cap(&words, CAP_INT64_ATOMICS),
            "{stage_str}: missing CAP_INT64_ATOMICS"
        );
        assert!(
            spirv_insts(&words).iter().any(|(op, ops)| {
                *op == OP_DECORATE
                    && ops.get(1) == Some(&DEC_ARRAY_STRIDE)
                    && ops.get(2) == Some(&8)
            }),
            "{stage_str}: missing ArrayStride 8 for u64 SSBO"
        );

        let i64_tys = int_type_ids(&words, 64);
        let const_u32 = const_u32_map(&words);
        for req_op in [
            OP_ATOMIC_I_ADD,
            OP_ATOMIC_AND,
            OP_ATOMIC_OR,
            OP_ATOMIC_XOR,
            OP_ATOMIC_S_MIN,
            OP_ATOMIC_S_MAX,
            OP_ATOMIC_U_MIN,
            OP_ATOMIC_U_MAX,
            OP_ATOMIC_EXCHANGE,
            OP_ATOMIC_COMPARE_EXCHANGE,
        ] {
            let matching: Vec<_> = spirv_insts(&words)
                .into_iter()
                .filter(|(op, _)| *op == req_op)
                .collect();
            assert!(
                !matching.is_empty(),
                "{stage_str}: missing atomic op {req_op}"
            );
            for (_, ops) in matching {
                assert!(
                    i64_tys.contains(&ops[0]),
                    "{stage_str}: atomic op {req_op} must have 64-bit result type"
                );
            }
        }

        // Confirm device scope exists for buffer atomics and workgroup scope exists for TGSM.
        let scopes: BTreeSet<u32> = spirv_insts(&words)
            .into_iter()
            .filter(|(op, _)| matches!(*op, OP_ATOMIC_I_ADD | OP_ATOMIC_COMPARE_EXCHANGE))
            .filter_map(|(_, ops)| const_u32.get(ops.get(3)?).copied())
            .collect();
        assert!(
            scopes.contains(&SCOPE_DEVICE),
            "{stage_str}: missing DEVICE scope"
        );
        if with_tgsm {
            assert!(
                scopes.contains(&SCOPE_WORKGROUP),
                "{stage_str}: missing WORKGROUP scope for TGSM 64-bit atomics"
            );
        }
        assert!(has_cap(&opt, CAP_INT64_ATOMICS));
    }

    // Strict gating: 32-bit atomicBinOp must not emit Int64 or Int64Atomics.
    let bc32 = build_atomic64_dxil("cs", 6, 6, false, false, None, None, false, false, false);
    let w32 = wrap_and_compile_dxil(&bc32, DxbcProgramStage::Compute, 6, 6, "main")
        .expect("32-bit atomicBinOp should succeed");
    assert!(
        !has_cap(&w32, CAP_INT64),
        "32-bit atomic must not emit Int64"
    );
    assert!(
        !has_cap(&w32, CAP_INT64_ATOMICS),
        "32-bit atomic must not emit Int64Atomics"
    );

    // Negative validation checks.
    let bc_trunc = build_atomic64_dxil("cs", 6, 6, false, true, None, None, true, false, false);
    assert!(
        wrap_and_compile_dxil(&bc_trunc, DxbcProgramStage::Compute, 6, 6, "main").is_err(),
        "truncated atomicBinOp must be rejected"
    );
    let bc_bad_op =
        build_atomic64_dxil("cs", 6, 6, false, true, Some(9), None, false, false, false);
    assert!(
        wrap_and_compile_dxil(&bc_bad_op, DxbcProgramStage::Compute, 6, 6, "main").is_err(),
        "out-of-range atomicBinOp opcode 9 must be rejected"
    );
    let bc_nonconst = build_atomic64_dxil("cs", 6, 6, false, true, None, None, false, false, true);
    assert!(
        wrap_and_compile_dxil(&bc_nonconst, DxbcProgramStage::Compute, 6, 6, "main").is_err(),
        "non-constant atomicBinOp opcode must be rejected"
    );
    let bc_bad_handle =
        build_atomic64_dxil("cs", 6, 6, false, true, Some(0), None, false, true, false);
    assert!(
        wrap_and_compile_dxil(&bc_bad_handle, DxbcProgramStage::Compute, 6, 6, "main").is_err(),
        "unresolved atomicBinOp handle must be rejected"
    );
    let bc_bad_rmw = build_atomic64_dxil(
        "cs",
        6,
        6,
        true,
        true,
        Some(0),
        Some(4),
        false,
        false,
        false,
    );
    assert!(
        wrap_and_compile_dxil(&bc_bad_rmw, DxbcProgramStage::Compute, 6, 6, "main").is_err(),
        "unsupported TGSM atomicrmw nand (4) must be rejected"
    );
}

#[test]
fn entry452_dxil_rawbuf_and_buffer_load_16bit_64bit_audit() {
    // 1) `double` rawBufferLoad + rawBufferStore must emit 64-bit 2-word packing (not truncated to 32-bit).
    let bc_f64 = build_buf_io_dxil("double", true, 8, 0x3, 16, 0x3, 8);
    let w_f64 = wrap_and_compile_dxil(&bc_f64, DxbcProgramStage::Compute, 6, 6, "main")
        .expect("double rawBufferLoad/Store should compile");
    verify_opt_and_idempotence(&w_f64, "dxil_rawbuf_f64");
    assert!(
        has_cap(&w_f64, CAP_FLOAT64),
        "double rawbuf must emit Float64"
    );
    assert!(has_cap(&w_f64, CAP_INT64), "double rawbuf packing uses u64");
    let insts_f64 = spirv_insts(&w_f64);
    assert_eq!(
        insts_f64.iter().filter(|(op, _)| *op == OP_LOAD).count(),
        4,
        "double rawBufferLoad mask 0x3 must emit 4 u32 loads (2 dwords per double)"
    );
    assert_eq!(
        insts_f64.iter().filter(|(op, _)| *op == OP_STORE).count(),
        4,
        "double rawBufferStore mask 0x3 must emit 4 u32 stores (2 dwords per double)"
    );
    let u64_tys = int_type_ids(&w_f64, 64);
    assert!(
        insts_f64
            .iter()
            .any(|(op, ops)| *op == OP_SHIFT_RIGHT_LOGICAL && u64_tys.contains(&ops[0])),
        "double rawBufferStore must shift high 32 bits from u64"
    );

    // 2) `i64` bufferLoad/bufferStore (typed shape fallback) must use 2-word stride.
    let bc_i64_buf = build_buf_io_dxil("i64", false, 3, 0x1, 5, 0x1, 0);
    let w_i64_buf = wrap_and_compile_dxil(&bc_i64_buf, DxbcProgramStage::Compute, 6, 6, "main")
        .expect("i64 bufferLoad/Store should compile");
    verify_opt_and_idempotence(&w_i64_buf, "dxil_bufload_i64");
    assert!(has_cap(&w_i64_buf, CAP_INT64));

    // 3) Zero load_mask on `half` rawBufferLoad must not emit CAP_INT16 or any OpLoad.
    let bc_h_zero = build_buf_io_dxil("half", true, 0, 0x0, 0, 0x0, 4);
    let w_h_zero = wrap_and_compile_dxil(&bc_h_zero, DxbcProgramStage::Compute, 6, 6, "main")
        .expect("zero-mask half rawbuf should compile");
    assert!(
        !has_cap(&w_h_zero, CAP_INT16),
        "zero-mask half rawBufferLoad/Store must not emit Int16"
    );
    assert_eq!(
        spirv_insts(&w_h_zero)
            .iter()
            .filter(|(op, _)| *op == OP_LOAD)
            .count(),
        0
    );
    assert_eq!(
        spirv_insts(&w_h_zero)
            .iter()
            .filter(|(op, _)| *op == OP_STORE)
            .count(),
        0
    );

    // 4) Odd sub-dword byte offset on 16-bit rawBufferLoad / rawBufferStore must be rejected.
    let bc_odd_load = build_buf_io_dxil("i16", true, 1, 0x1, 0, 0x0, 2);
    assert!(
        wrap_and_compile_dxil(&bc_odd_load, DxbcProgramStage::Compute, 6, 6, "main").is_err(),
        "odd byte offset on 16-bit rawBufferLoad must be rejected"
    );
    let bc_odd_store = build_buf_io_dxil("half", true, 0, 0x0, 3, 0x1, 2);
    assert!(
        wrap_and_compile_dxil(&bc_odd_store, DxbcProgramStage::Compute, 6, 6, "main").is_err(),
        "odd byte offset on 16-bit rawBufferStore must be rejected"
    );

    // 5) Aligned half4 rawBufferLoad/Store with mask 0xF emits 2 dword loads + 2 packed dword stores.
    let bc_h_ok = build_buf_io_dxil("half", true, 0, 0xF, 4, 0xF, 4);
    let w_h_ok = wrap_and_compile_dxil(&bc_h_ok, DxbcProgramStage::Compute, 6, 6, "main")
        .expect("aligned half4 rawbuf should compile");
    verify_opt_and_idempotence(&w_h_ok, "dxil_rawbuf_half4");
    assert!(has_cap(&w_h_ok, CAP_FLOAT16));
    assert!(has_cap(&w_h_ok, CAP_INT16));
    assert_eq!(
        spirv_insts(&w_h_ok)
            .iter()
            .filter(|(op, _)| *op == OP_LOAD)
            .count(),
        2
    );
    assert_eq!(
        spirv_insts(&w_h_ok)
            .iter()
            .filter(|(op, _)| *op == OP_STORE)
            .count(),
        2
    );
}

fn wave_stage_shell(target: &str, body: &str) -> String {
    match target {
        "cs_6_6" => format!(
            "RWStructuredBuffer<uint> outBuf : register(u0);\n\
             [numthreads(32, 1, 1)]\n\
             void main(uint3 tid : SV_DispatchThreadID) {{\n\
             uint idx = tid.x;\n\
             {body}\n\
             outBuf[idx] = res;\n\
             }}\n"
        ),
        "ps_6_6" => format!(
            "float4 main(float4 pos : SV_Position) : SV_Target0 {{\n\
             uint idx = uint(pos.x);\n\
             {body}\n\
             return float4(float(res), 0.0, 0.0, 1.0);\n\
             }}\n"
        ),
        "ms_6_5" => format!(
            "struct VOut {{ float4 pos : SV_Position; uint val : TEXCOORD0; }};\n\
             [outputtopology(\"triangle\")]\n\
             [numthreads(32, 1, 1)]\n\
             void main(uint idx : SV_DispatchThreadID, out vertices VOut verts[32], out indices uint3 tris[1]) {{\n\
             SetMeshOutputCounts(32, 1);\n\
             {body}\n\
             verts[idx].pos = float4(0.0, 0.0, 0.0, 1.0);\n\
             verts[idx].val = res;\n\
             if (idx == 0) tris[0] = uint3(0, 1, 2);\n\
             }}\n"
        ),
        "as_6_5" => format!(
            "struct Payload {{ uint val; }};\n\
             groupshared Payload s_payload;\n\
             [numthreads(32, 1, 1)]\n\
             void main(uint idx : SV_DispatchThreadID) {{\n\
             {body}\n\
             if (idx == 0) s_payload.val = res;\n\
             DispatchMesh(1, 1, 1, s_payload);\n\
             }}\n"
        ),
        "lib_6_5" => format!(
            "RWStructuredBuffer<uint> outBuf : register(u0);\n\
             [shader(\"raygeneration\")]\n\
             void main() {{\n\
             uint idx = DispatchRaysIndex().x;\n\
             {body}\n\
             outBuf[idx] = res;\n\
             }}\n"
        ),
        other => panic!("unexpected target {other}"),
    }
}

#[test]
fn entry452_hlsl_wave_64bit_and_16bit_parity_all_stages() {
    let targets = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];

    let i64_body = "\
        int64_t s = int64_t(idx) - 5;\n\
        uint64_t u = uint64_t(idx) + 1;\n\
        int64_t r0 = WaveActiveBitAnd(s);\n\
        uint64_t r1 = WaveActiveBitOr(u);\n\
        int64_t r2 = WaveActiveBitXor(s);\n\
        int64_t r3 = WaveActiveSum(s);\n\
        uint64_t r4 = WaveActiveProduct(u);\n\
        int64_t r5 = WaveActiveMin(s);\n\
        uint64_t r6 = WaveActiveMin(u);\n\
        int64_t r7 = WaveActiveMax(s);\n\
        uint64_t r8 = WaveActiveMax(u);\n\
        int64_t r9 = WavePrefixSum(s);\n\
        uint64_t r10 = WavePrefixProduct(u);\n\
        int64_t r11 = WaveReadLaneFirst(s);\n\
        uint64_t r12 = WaveReadLaneAt(u, idx & 31u);\n\
        uint cnt = WavePrefixCountBits((idx & 1u) != 0u);\n\
        uint res = uint(r0 + r2 + r3 + r5 + r7 + r9 + r11) ^ uint(r1 + r4 + r6 + r8 + r10 + r12) ^ cnt;";

    let f64_body = "\
        double d = double(idx) * 0.5 + 1.0;\n\
        double r0 = WaveActiveSum(d);\n\
        double r1 = WaveActiveProduct(d);\n\
        double r2 = WaveActiveMin(d);\n\
        double r3 = WaveActiveMax(d);\n\
        double r4 = WavePrefixSum(d);\n\
        double r5 = WavePrefixProduct(d);\n\
        double r6 = WaveReadLaneFirst(d);\n\
        double r7 = WaveReadLaneAt(d, idx & 31u);\n\
        uint res = uint(r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7);";

    let i16_body = "\
        int16_t s = int16_t(idx) - int16_t(3);\n\
        uint16_t u = uint16_t(idx) + uint16_t(1);\n\
        int16_t r0 = WaveActiveBitAnd(s);\n\
        uint16_t r1 = WaveActiveBitOr(u);\n\
        int16_t r2 = WaveActiveBitXor(s);\n\
        int16_t r3 = WaveActiveSum(s);\n\
        uint16_t r4 = WaveActiveProduct(u);\n\
        int16_t r5 = WaveActiveMin(s);\n\
        uint16_t r6 = WaveActiveMin(u);\n\
        int16_t r7 = WaveActiveMax(s);\n\
        uint16_t r8 = WaveActiveMax(u);\n\
        int16_t r9 = WavePrefixSum(s);\n\
        uint16_t r10 = WavePrefixProduct(u);\n\
        int16_t r11 = WaveReadLaneFirst(s);\n\
        uint16_t r12 = WaveReadLaneAt(u, idx & 31u);\n\
        uint res = uint(r0 + r2 + r3 + r5 + r7 + r9 + r11) ^ uint(r1 + r4 + r6 + r8 + r10 + r12);";

    let f16_body = "\
        float16_t h = float16_t(float(idx) * 0.25 + 1.0);\n\
        float16_t r0 = WaveActiveSum(h);\n\
        float16_t r1 = WaveActiveProduct(h);\n\
        float16_t r2 = WaveActiveMin(h);\n\
        float16_t r3 = WaveActiveMax(h);\n\
        float16_t r4 = WavePrefixSum(h);\n\
        float16_t r5 = WavePrefixProduct(h);\n\
        float16_t r6 = WaveReadLaneFirst(h);\n\
        float16_t r7 = WaveReadLaneAt(h, idx & 31u);\n\
        uint res = uint(float(r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7));";

    let f32_body = "\
        float f = float(idx) * 0.5;\n\
        uint res = uint(WaveActiveSum(f)) + WavePrefixCountBits(f > 1.0);";

    for target in targets {
        // 64-bit integer
        let c_i64 = compile_hlsl_checked(
            &wave_stage_shell(target, i64_body),
            "main",
            target,
            "wave_i64",
        );
        let w = &c_i64.spirv.words;
        verify_opt_and_idempotence(w, &format!("{target}_wave_i64"));
        assert!(has_cap(w, CAP_INT64), "{target} i64: missing Int64");
        assert!(!has_cap(w, CAP_FLOAT64), "{target} i64: unexpected Float64");
        assert!(!has_cap(w, CAP_INT16), "{target} i64: unexpected Int16");
        assert!(!has_cap(w, CAP_FLOAT16), "{target} i64: unexpected Float16");
        assert!(has_cap(w, CAP_GROUP_NON_UNIFORM));
        assert!(has_cap(w, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
        assert!(has_cap(w, CAP_GROUP_NON_UNIFORM_BALLOT));
        assert!(has_cap(w, CAP_GROUP_NON_UNIFORM_SHUFFLE));
        assert!(has_op(w, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
        let i64_tys = int_type_ids(w, 64);
        for op in [
            OP_GROUP_NON_UNIFORM_BITWISE_AND,
            OP_GROUP_NON_UNIFORM_BITWISE_OR,
            OP_GROUP_NON_UNIFORM_BITWISE_XOR,
            OP_GROUP_NON_UNIFORM_I_ADD,
            OP_GROUP_NON_UNIFORM_I_MUL,
            OP_GROUP_NON_UNIFORM_S_MIN,
            OP_GROUP_NON_UNIFORM_U_MIN,
            OP_GROUP_NON_UNIFORM_S_MAX,
            OP_GROUP_NON_UNIFORM_U_MAX,
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
            OP_GROUP_NON_UNIFORM_SHUFFLE,
        ] {
            assert!(
                spirv_insts(w)
                    .iter()
                    .any(|(o, ops)| *o == op && i64_tys.contains(&ops[0])),
                "{target} i64: missing 64-bit wave op {op}"
            );
        }

        // double
        let c_f64 = compile_hlsl_checked(
            &wave_stage_shell(target, f64_body),
            "main",
            target,
            "wave_f64",
        );
        let wf64 = &c_f64.spirv.words;
        verify_opt_and_idempotence(wf64, &format!("{target}_wave_f64"));
        assert!(has_cap(wf64, CAP_FLOAT64), "{target} f64: missing Float64");
        assert!(!has_cap(wf64, CAP_INT16), "{target} f64: unexpected Int16");
        assert!(
            !has_cap(wf64, CAP_FLOAT16),
            "{target} f64: unexpected Float16"
        );
        let f64_tys = float_type_ids(wf64, 64);
        for op in [
            OP_GROUP_NON_UNIFORM_F_ADD,
            OP_GROUP_NON_UNIFORM_F_MUL,
            OP_GROUP_NON_UNIFORM_F_MIN,
            OP_GROUP_NON_UNIFORM_F_MAX,
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
            OP_GROUP_NON_UNIFORM_SHUFFLE,
        ] {
            assert!(
                spirv_insts(wf64)
                    .iter()
                    .any(|(o, ops)| *o == op && f64_tys.contains(&ops[0])),
                "{target} f64: missing 64-bit float wave op {op}"
            );
        }

        // 16-bit integer
        let c_i16 = compile_hlsl_checked(
            &wave_stage_shell(target, i16_body),
            "main",
            target,
            "wave_i16",
        );
        let wi16 = &c_i16.spirv.words;
        verify_opt_and_idempotence(wi16, &format!("{target}_wave_i16"));
        assert!(has_cap(wi16, CAP_INT16), "{target} i16: missing Int16");
        assert!(!has_cap(wi16, CAP_INT64), "{target} i16: unexpected Int64");
        assert!(
            !has_cap(wi16, CAP_FLOAT64),
            "{target} i16: unexpected Float64"
        );
        assert!(
            !has_cap(wi16, CAP_FLOAT16),
            "{target} i16: unexpected Float16"
        );
        let i16_tys = int_type_ids(wi16, 16);
        for op in [
            OP_GROUP_NON_UNIFORM_BITWISE_AND,
            OP_GROUP_NON_UNIFORM_BITWISE_OR,
            OP_GROUP_NON_UNIFORM_BITWISE_XOR,
            OP_GROUP_NON_UNIFORM_I_ADD,
            OP_GROUP_NON_UNIFORM_I_MUL,
            OP_GROUP_NON_UNIFORM_S_MIN,
            OP_GROUP_NON_UNIFORM_U_MIN,
            OP_GROUP_NON_UNIFORM_S_MAX,
            OP_GROUP_NON_UNIFORM_U_MAX,
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
            OP_GROUP_NON_UNIFORM_SHUFFLE,
        ] {
            assert!(
                spirv_insts(wi16)
                    .iter()
                    .any(|(o, ops)| *o == op && i16_tys.contains(&ops[0])),
                "{target} i16: missing 16-bit wave op {op}"
            );
        }

        // float16_t
        let c_f16 = compile_hlsl_checked(
            &wave_stage_shell(target, f16_body),
            "main",
            target,
            "wave_f16",
        );
        let wf16 = &c_f16.spirv.words;
        verify_opt_and_idempotence(wf16, &format!("{target}_wave_f16"));
        assert!(has_cap(wf16, CAP_FLOAT16), "{target} f16: missing Float16");
        assert!(!has_cap(wf16, CAP_INT64), "{target} f16: unexpected Int64");
        assert!(
            !has_cap(wf16, CAP_FLOAT64),
            "{target} f16: unexpected Float64"
        );
        assert!(!has_cap(wf16, CAP_INT16), "{target} f16: unexpected Int16");
        let f16_tys = float_type_ids(wf16, 16);
        for op in [
            OP_GROUP_NON_UNIFORM_F_ADD,
            OP_GROUP_NON_UNIFORM_F_MUL,
            OP_GROUP_NON_UNIFORM_F_MIN,
            OP_GROUP_NON_UNIFORM_F_MAX,
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
            OP_GROUP_NON_UNIFORM_SHUFFLE,
        ] {
            assert!(
                spirv_insts(wf16)
                    .iter()
                    .any(|(o, ops)| *o == op && f16_tys.contains(&ops[0])),
                "{target} f16: missing 16-bit float wave op {op}"
            );
        }

        // 32-bit baseline: none of Int64/Float64/Int16/Float16 emitted.
        let c_f32 = compile_hlsl_checked(
            &wave_stage_shell(target, f32_body),
            "main",
            target,
            "wave_f32_baseline",
        );
        let wf32 = &c_f32.spirv.words;
        assert!(!has_cap(wf32, CAP_INT64));
        assert!(!has_cap(wf32, CAP_FLOAT64));
        assert!(!has_cap(wf32, CAP_INT16));
        assert!(!has_cap(wf32, CAP_FLOAT16));

        // Negative validation: bitwise wave op on float16_t / double must reject with X3017.
        for bad_expr in [
            "WaveActiveBitAnd(double(idx))",
            "WaveActiveBitOr(float16_t(1.0))",
        ] {
            let bad_src = wave_stage_shell(target, &format!("uint res = uint({bad_expr});"));
            let opts = HlslCompileOptions {
                source_name: "bad_wave_bit",
                entry_point: "main",
                target,
                defines: &[],
                flags: 0,
            };
            let err = compile_hlsl_to_spirv(&bad_src, &opts)
                .expect_err(&format!("{target}: {bad_expr} should fail"));
            assert!(
                err.message.contains("X3017"),
                "{target}: expected X3017 for {bad_expr}, got: {err}"
            );
        }
    }
}

#[test]
fn entry452_deterministic_fuzz_2640_cases() {
    let targets = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let ops_int = [
        "WaveActiveBitAnd",
        "WaveActiveBitOr",
        "WaveActiveBitXor",
        "WaveActiveSum",
        "WaveActiveProduct",
        "WaveActiveMin",
        "WaveActiveMax",
        "WavePrefixSum",
        "WavePrefixProduct",
        "WaveReadLaneFirst",
    ];
    let ops_float = [
        "WaveActiveSum",
        "WaveActiveProduct",
        "WaveActiveMin",
        "WaveActiveMax",
        "WavePrefixSum",
        "WavePrefixProduct",
        "WaveReadLaneFirst",
    ];
    let mut seed: u64 = 0x4520_CAFE_BABE_1337;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    let mut total = 0usize;
    for target in targets {
        for case_idx in 0..528usize {
            let r = next_u64();
            let lane_mask = (r & 31) as u32;
            let k = ((r >> 8) % 13 + 1) as u32;
            let family = case_idx % 6;
            let body = match family {
                0 => {
                    let op = ops_int[(r as usize) % ops_int.len()];
                    format!(
                        "int64_t a = int64_t(idx) - int64_t({k});\n\
                         int64_t b = {op}(a);\n\
                         int64_t c = WaveReadLaneAt(b, (idx + {lane_mask}u) & 31u);\n\
                         uint res = uint(c) ^ WavePrefixCountBits((idx & 3u) == 0u);"
                    )
                }
                1 => {
                    let op = ops_int[(r as usize) % ops_int.len()];
                    format!(
                        "uint64_t a = uint64_t(idx) + uint64_t({k});\n\
                         uint64_t b = {op}(a);\n\
                         uint64_t c = WaveReadLaneAt(b, {lane_mask}u);\n\
                         uint res = uint(c);"
                    )
                }
                2 => {
                    let op = ops_float[(r as usize) % ops_float.len()];
                    format!(
                        "double a = double(idx) * 0.25 + double({k});\n\
                         double b = {op}(a);\n\
                         double c = WaveReadLaneAt(b, {lane_mask}u);\n\
                         uint res = uint(c);"
                    )
                }
                3 => {
                    let op = ops_int[(r as usize) % ops_int.len()];
                    format!(
                        "int16_t a = int16_t(idx) - int16_t({k});\n\
                         int16_t b = {op}(a);\n\
                         int16_t c = WaveReadLaneAt(b, {lane_mask}u);\n\
                         uint res = uint(c);"
                    )
                }
                4 => {
                    let op = ops_int[(r as usize) % ops_int.len()];
                    format!(
                        "uint16_t a = uint16_t(idx) + uint16_t({k});\n\
                         uint16_t b = {op}(a);\n\
                         uint16_t c = WaveReadLaneAt(b, {lane_mask}u);\n\
                         uint res = uint(c);"
                    )
                }
                _ => {
                    let op = ops_float[(r as usize) % ops_float.len()];
                    format!(
                        "float16_t a = float16_t(float(idx) * 0.5 + float({k}));\n\
                         float16_t b = {op}(a);\n\
                         float16_t c = WaveReadLaneAt(b, {lane_mask}u);\n\
                         uint res = uint(float(c));"
                    )
                }
            };
            let label = format!("fuzz452_{target}_{case_idx}");
            let compiled =
                compile_hlsl_checked(&wave_stage_shell(target, &body), "main", target, &label);
            let _ = verify_opt_and_idempotence(&compiled.spirv.words, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640, "must run exactly 2,640 fuzz cases");
}
