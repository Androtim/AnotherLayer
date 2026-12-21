//! Entry #468 integration tests:
//! 1. Closes Entry #462's finding: negative and positive tests for hardened `validate_spirv`
//!    bounds-checking on constant `OpAccessChain` and `OpInBoundsAccessChain` indices across
//!    `OpTypeStruct`, nested structs, `OpTypeVector`, `OpTypeMatrix`, `OpTypeArray`, empty
//!    structs, `OpConstantNull`, signed negative indices, and the Entry #461/#462 buggy
//!    binary DXIL `as_6_5` `FUNC_CODE_INST_GEP` encoding regression.
//! 2. HLSL 16-bit floating/integer type parity (`float16_t`, `min16float`, `min16int`,
//!    `min16uint`, `int16_t`, `uint16_t`): arithmetic, unary negate, casts, math intrinsics
//!    (`abs`, `min`, `max`, `clamp`, `lerp`, `dot`, `mad`, `rcp`, `sqrt`, `sin`, `cos`), and
//!    `StructuredBuffer`/`RWStructuredBuffer` load/store across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`, verifying strict `Float16`/`Int16`/`StorageBuffer16BitAccess`
//!    capability gating.
//! 3. HLSL `Texture1D`, `Texture1DArray`, and `Texture3D` full `Sample`, `SampleLevel`,
//!    `SampleGrad`, `SampleBias`, `Load`, and `GetDimensions` (base and mip/levels overloads)
//!    parity across `sm5_spirv.rs` and `dx12u_spirv.rs` in all 5 stages.
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and
//!    `lib_6_5` (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::BTreeSet;

use al_shader::dxbc::{build_dxbc_container, parse_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{lower_dxil_container_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;

// SPIR-V 1.5 header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_F_NEGATE: u16 = 127;
const OP_S_NEGATE: u16 = 126;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// SPIR-V capabilities, storage classes, execution models
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const SC_FUNCTION: u32 = 7;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// GLSL.std.450 opcodes
const GLSL_F_ABS: u32 = 4;
const GLSL_S_ABS: u32 = 5;
const GLSL_F_MIN: u32 = 37;
const GLSL_U_MIN: u32 = 38;
const GLSL_S_MIN: u32 = 39;
const GLSL_F_MAX: u32 = 40;
const GLSL_U_MAX: u32 = 41;
const GLSL_S_MAX: u32 = 42;
const GLSL_F_CLAMP: u32 = 43;
const GLSL_U_CLAMP: u32 = 44;
const GLSL_S_CLAMP: u32 = 45;
const GLSL_N_MIN: u32 = 79;
const GLSL_N_MAX: u32 = 80;

// LLVM 3.7 bitcode constants for Entry #461/#462 GEP regression test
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
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const VST_CODE_ENTRY: u32 = 1;
const DXOP_DISPATCH_MESH: u32 = 173;

fn push_spv_inst(out: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    out.push((wc << 16) | u32::from(op));
    out.extend_from_slice(ops);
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

fn has_float_width(words: &[u32], width: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_TYPE_FLOAT && ops.len() >= 2 && ops[1] == width)
}

fn has_int_width(words: &[u32], width: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_TYPE_INT && ops.len() >= 2 && ops[1] == width)
}

fn collect_glsl_ops(words: &[u32]) -> BTreeSet<u32> {
    iter_spv(words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_EXT_INST && ops.len() >= 4)
        .map(|(_, ops)| ops[3])
        .collect()
}

fn compile_and_check_opt(
    source: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (CompiledHlslSpirv, Vec<u32>) {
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
    .unwrap_or_else(|e| panic!("[{label}] compile failed ({target}/{entry}): {e}\n{source}"));

    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed: {e:?}\n{source}"));

    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e:?}\n{source}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("[{label}] post-opt1 validate_spirv failed: {e:?}\n{source}"));

    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e:?}\n{source}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent\n{source}");

    (compiled, opt1)
}

fn build_accesschain_test_spv(
    ac_op: u16,
    base_var_ptr_ty: u32,
    res_ptr_ty: u32,
    indices: &[u32],
) -> Vec<u32> {
    // IDs:
    // 1: void, 2: fn()->void, 3: main, 4: entry label
    // 5: u32, 6: i32, 7: f32, 8: vec4<f32>, 9: mat3x4<f32>
    // 10: InnerStruct { u32, f32 } (2 members)
    // 11: OuterStruct { f32, InnerStruct, mat3x4<f32>, [4]f32, []f32 } (5 members)
    // 12: EmptyStruct {} (0 members)
    // 13: u32 0, 14: u32 1, 15: u32 2, 16: u32 3, 17: u32 4, 18: u32 1056964608
    // 19: i32 -1 (0xFFFF_FFFF), 20: u32 null (0)
    // 21: [4]f32, 22: []f32
    // 23: ptr<Function, OuterStruct>, 24: ptr<Function, EmptyStruct>
    // 25: ptr<Function, f32>, 26: ptr<Function, vec4<f32>>, 27: ptr<Function, u32>
    // 28: local var, 29: accesschain result
    let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0x000A_1000, 32, 0];
    push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
    // "main\0" = 0x6E69_616D, 0x0000_0000
    push_spv_inst(
        &mut w,
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, 3, 0x6E69_616D, 0],
    );
    push_spv_inst(
        &mut w,
        OP_EXECUTION_MODE,
        &[3, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    push_spv_inst(&mut w, OP_TYPE_VOID, &[1]);
    push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[2, 1]);
    push_spv_inst(&mut w, OP_TYPE_INT, &[5, 32, 0]);
    push_spv_inst(&mut w, OP_TYPE_INT, &[6, 32, 1]);
    push_spv_inst(&mut w, OP_TYPE_FLOAT, &[7, 32]);
    push_spv_inst(&mut w, OP_TYPE_VECTOR, &[8, 7, 4]);
    push_spv_inst(&mut w, OP_TYPE_MATRIX, &[9, 8, 3]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 13, 0]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 14, 1]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 15, 2]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 16, 3]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 17, 4]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 30, 5]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 18, 1_056_964_608]);
    push_spv_inst(&mut w, OP_CONSTANT, &[6, 19, 0xFFFF_FFFF]);
    push_spv_inst(&mut w, OP_CONSTANT_NULL, &[5, 20]);
    push_spv_inst(&mut w, OP_TYPE_ARRAY, &[21, 7, 17]);
    push_spv_inst(&mut w, OP_TYPE_RUNTIME_ARRAY, &[22, 7]);
    push_spv_inst(&mut w, OP_TYPE_STRUCT, &[10, 5, 7]);
    push_spv_inst(&mut w, OP_TYPE_STRUCT, &[11, 7, 10, 9, 21, 22]);
    push_spv_inst(&mut w, OP_TYPE_STRUCT, &[12]);
    push_spv_inst(&mut w, OP_TYPE_POINTER, &[23, SC_FUNCTION, 11]);
    push_spv_inst(&mut w, OP_TYPE_POINTER, &[24, SC_FUNCTION, 12]);
    push_spv_inst(&mut w, OP_TYPE_POINTER, &[25, SC_FUNCTION, 7]);
    push_spv_inst(&mut w, OP_TYPE_POINTER, &[26, SC_FUNCTION, 8]);
    push_spv_inst(&mut w, OP_TYPE_POINTER, &[27, SC_FUNCTION, 5]);
    push_spv_inst(&mut w, OP_FUNCTION, &[1, 3, 0, 2]);
    push_spv_inst(&mut w, OP_LABEL, &[4]);
    push_spv_inst(&mut w, OP_VARIABLE, &[base_var_ptr_ty, 28, SC_FUNCTION]);
    let mut ac_ops = vec![res_ptr_ty, 29, 28];
    ac_ops.extend_from_slice(indices);
    push_spv_inst(&mut w, ac_op, &ac_ops);
    push_spv_inst(&mut w, OP_RETURN, &[]);
    push_spv_inst(&mut w, OP_FUNCTION_END, &[]);
    w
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

#[test]
fn entry468_validate_spirv_accesschain_bounds_negative_and_positive() {
    // Negative cases: must ALL be rejected by validate_spirv.
    let neg_cases: [(&str, u16, u32, u32, &[u32]); 11] = [
        (
            "outer struct index 5 (len 5)",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[30],
        ),
        (
            "outer struct huge index 1056964608",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[18],
        ),
        (
            "outer struct signed -1 index",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[19],
        ),
        (
            "OpInBoundsAccessChain struct oob",
            OP_IN_BOUNDS_ACCESS_CHAIN,
            23,
            25,
            &[30],
        ),
        (
            "nested struct index 2 (len 2)",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[14, 15],
        ),
        (
            "nested matrix column 3 (len 3)",
            OP_ACCESS_CHAIN,
            23,
            26,
            &[15, 16],
        ),
        (
            "nested matrix->vector comp 4 (len 4)",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[15, 15, 17],
        ),
        (
            "nested fixed array index 4 (len 4)",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[16, 17],
        ),
        (
            "empty struct OpConstantNull 0 (len 0)",
            OP_ACCESS_CHAIN,
            24,
            25,
            &[20],
        ),
        (
            "OpInBoundsAccessChain nested array oob",
            OP_IN_BOUNDS_ACCESS_CHAIN,
            23,
            25,
            &[16, 18],
        ),
        (
            "excess index into scalar f32",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[13, 13],
        ),
    ];
    for (label, op, base_ty, res_ty, idxs) in neg_cases {
        let spv = build_accesschain_test_spv(op, base_ty, res_ty, idxs);
        let err =
            validate_spirv(&spv).expect_err(&format!("expected validate_spirv to reject: {label}"));
        assert!(
            err.message().contains("out of bounds"),
            "[{label}] expected 'out of bounds' error, got: {}",
            err.message()
        );
    }

    // Positive cases: valid constant indices must pass cleanly.
    let pos_cases: [(&str, u16, u32, u32, &[u32]); 6] = [
        (
            "outer field 0 via OpConstantNull",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[20],
        ),
        (
            "nested struct valid field 1",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[14, 14],
        ),
        (
            "nested struct valid field 0",
            OP_IN_BOUNDS_ACCESS_CHAIN,
            23,
            27,
            &[14, 13],
        ),
        (
            "nested matrix->vec valid [2][3]",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[15, 15, 16],
        ),
        (
            "nested fixed array valid [3]",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[16, 16],
        ),
        (
            "nested runtime array index allowed",
            OP_ACCESS_CHAIN,
            23,
            25,
            &[17, 18],
        ),
    ];
    for (label, op, base_ty, res_ty, idxs) in pos_cases {
        let spv = build_accesschain_test_spv(op, base_ty, res_ty, idxs);
        validate_spirv(&spv)
            .unwrap_or_else(|e| panic!("expected validate_spirv to accept {label}: {e:?}"));
    }

    // Regression: Entry #461/#462 buggy as_6_5 bitcode with extra type word `2`
    // before backward-referenced GEP indices must now fail validation.
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut aw = BitcodeWriter::new();
    let bi = aw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    aw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    aw.end_subblock(2, bi);

    let mb = aw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    aw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = aw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    aw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    aw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    aw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    write_str_rec(&mut aw, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    aw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 3
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 3]); // 4
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 4]); // 6
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 7
    aw.end_subblock(4, tb);

    aw.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 0, 0]); // 0: @payload
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 1: main
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: dispatchMesh

    let mcb = aw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for v in [0i64, 1, 2, 5, 6, 8, 10, 32] {
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]); // 3..=10
    }
    aw.end_subblock(4, mcb);

    let st = aw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [(1u64, "main"), (2, "dx.op.dispatchMesh.struct.Payload")] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        aw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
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
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // 5: 8
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 6: 10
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
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    aw.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DISPATCH_MESH))],
    ); // 11
    aw.end_subblock(4, fcb);

    // Intentionally buggy GEP encoding from Entry #461/#462 (extra `2` type words).
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[0, 4, rel(12, 0), 2, rel(12, 3), 2, rel(12, 3)],
    );
    aw.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(13, 12), rel(13, 5), 0, 0]);
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(13, 2),
            rel(13, 11),
            rel(13, 5),
            rel(13, 4),
            rel(13, 4),
            rel(13, 12),
        ],
    );
    aw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    aw.end_subblock(4, fb);
    aw.end_subblock(2, mb);

    let bad_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Amplification, 6, 5, &aw.finish());
    let bad_dxbc = build_dxbc_container(&[(b"DXIL", bad_chunk.as_slice())]);
    let bad_container = parse_dxbc_container(&bad_dxbc).expect("parse buggy DXIL as_6_5");
    let res = lower_dxil_container_to_spirv(&bad_container, "main", WaveTarget::Wave32, None)
        .and_then(|s| validate_spirv(&s.spirv.words));
    let err = res.expect_err("buggy Entry #461/#462 GEP encoding must be rejected");
    assert!(
        err.message().contains("out of bounds"),
        "expected out of bounds error on buggy GEP, got: {}",
        err.message()
    );
}

fn wrap_stage(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "main",
            format!(
                "{decls}\n[numthreads(1,1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    uint idx = tid.x;\n    float4 outv = float4(0,0,0,1);\n{body}\n    gOut[0] = outv;\n}}"
            ),
        ),
        "ps_6_6" => (
            "main",
            format!(
                "{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{\n    uint idx = (uint)pos.x;\n    float4 outv = float4(0,0,0,1);\n{body}\n    return outv;\n}}"
            ),
        ),
        "ms_6_5" => (
            "main",
            format!(
                "{decls}\nstruct V {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid main(uint tid : SV_GroupIndex, out vertices V v[3], out indices uint3 tri[1]) {{\n    SetMeshOutputCounts(3,1);\n    uint idx = tid;\n    float4 outv = float4(0.0,0.0,0.0,1.0);\n{body}\n    v[0].pos=float4(-1.0,-1.0,0.0,1.0); v[0].col=outv;\n    v[1].pos=float4(3.0,-1.0,0.0,1.0); v[1].col=outv;\n    v[2].pos=float4(-1.0,3.0,0.0,1.0); v[2].col=outv;\n    tri[0]=uint3(0,1,2);\n}}"
            ),
        ),
        "as_6_5" => (
            "main",
            format!(
                "{decls}\nstruct P {{ float4 col; }};\ngroupshared P sP;\n[numthreads(1,1,1)]\nvoid main(uint tid : SV_GroupIndex) {{\n    uint idx = tid;\n    float4 outv = float4(0,0,0,1);\n{body}\n    sP.col = outv;\n    DispatchMesh(1,1,1,sP);\n}}"
            ),
        ),
        _ => (
            "RayGen",
            format!(
                "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint idx = DispatchRaysIndex().x;\n    float4 outv = float4(0,0,0,1);\n{body}\n    gOut[0] = outv;\n}}"
            ),
        ),
    }
}

#[test]
fn entry468_float16_min16_parity_and_strict_cap_gating_all_5_stages() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];

    // Part A: min16float / min16int / min16uint ONLY -> zero Float16/Int16/16bit storage caps!
    let min16_decls = r#"
StructuredBuffer<min16float4> gMinIn : register(t0);
RWStructuredBuffer<min16float4> gMinOut : register(u0);
StructuredBuffer<min16int2> gMinI : register(t1);
RWStructuredBuffer<min16uint2> gMinU : register(u1);
RWStructuredBuffer<float4> gOut : register(u2);
"#;
    let min16_body = r#"
    min16float4 a = gMinIn[idx];
    min16float4 b = -a + min16float4(0.5, 1.0, 1.5, 2.0);
    min16float4 c = clamp(abs(b), min16float(0.0), min16float(4.0));
    min16float4 d = lerp(a, c, min16float(0.25));
    min16float4 m = mad(a, b, c);
    min16float dp = dot(d.xyz, m.xyz);
    min16float r = rcp(max(abs(dp), min16float(0.125)));
    min16float s = sqrt(abs(r)) + sin(dp) + cos(dp);
    min16int2 iv = gMinI[idx];
    min16int2 ic = clamp(abs(iv), min16int(-4), min16int(8));
    min16uint2 uv = min16uint2(uint(ic.x + 4), uint(ic.y + 4));
    gMinOut[idx] = d + min16float(s);
    gMinU[idx] = uv;
    outv = float4(d.xy, float(s), float(uv.x));
"#;
    for target in stages {
        let (entry, src) = wrap_stage(target, min16_decls, min16_body);
        let (res, opt) =
            compile_and_check_opt(&src, entry, target, &format!("e468_min16_{target}"));
        for words in [&res.spirv.words, &opt] {
            let caps = collect_caps(words);
            assert!(
                !caps.contains(&CAP_FLOAT16),
                "[{target}] unexpected Float16 cap"
            );
            assert!(
                !caps.contains(&CAP_INT16),
                "[{target}] unexpected Int16 cap"
            );
            assert!(
                !caps.contains(&CAP_STORAGE_BUFFER_16BIT_ACCESS),
                "[{target}] unexpected StorageBuffer16BitAccess cap"
            );
            assert!(
                !has_float_width(words, 16),
                "[{target}] unexpected f16 type"
            );
            assert!(!has_int_width(words, 16), "[{target}] unexpected i16 type");
        }
    }

    // Part B: explicit float16_t arithmetic, unary neg, casts, math intrinsics, and
    // StructuredBuffer/RWStructuredBuffer load/store (NO 16-bit ints -> no Int16 cap!).
    let f16_decls = r#"
StructuredBuffer<float16_t4> gF16In : register(t0);
RWStructuredBuffer<float16_t4> gF16Out : register(u0);
RWStructuredBuffer<float4> gOut : register(u1);
"#;
    let f16_body = r#"
    float16_t4 a = gF16In[idx];
    float16_t4 b = -a * float16_t(1.5h) + float16_t4(0.25h, 0.5h, 0.75h, 1.0h);
    float16_t4 sub = b - a;
    float16_t4 quot = sub / max(abs(a), float16_t(0.5h));
    float16_t4 cl = clamp(min(quot, b), float16_t(-2.0h), float16_t(2.0h));
    float16_t l = lerp(a.x, cl.x, float16_t(0.5h));
    float16_t dp = dot(a.xyz, cl.xyz);
    float16_t md = mad(a.x, b.x, cl.x);
    float16_t rc = rcp(max(abs(md), float16_t(0.25h)));
    float16_t sq = sqrt(abs(rc));
    float16_t sc = sin(l) + cos(dp);
    float f32v = float(sq) + float(sc) + float(min16float(l));
    int iv = int(cl.y);
    uint uv = uint(abs(cl.z));
    gF16Out[idx] = float16_t4(l, dp, md, sq) + cl;
    outv = float4(f32v, float(iv), float(uv), 1.0);
"#;
    for target in stages {
        let (entry, src) = wrap_stage(target, f16_decls, f16_body);
        let (res, opt) = compile_and_check_opt(&src, entry, target, &format!("e468_f16_{target}"));
        for words in [&res.spirv.words, &opt] {
            let caps = collect_caps(words);
            let glsl = collect_glsl_ops(words);
            assert!(
                !caps.contains(&CAP_INT16),
                "[{target}] float16_t must NOT emit Int16 cap"
            );
            assert!(
                !has_int_width(words, 16),
                "[{target}] float16_t must NOT emit i16 type"
            );
            if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
                assert!(
                    caps.contains(&CAP_FLOAT16),
                    "[{target}] missing Float16 cap"
                );
                assert!(
                    caps.contains(&CAP_STORAGE_BUFFER_16BIT_ACCESS),
                    "[{target}] missing StorageBuffer16BitAccess cap"
                );
                assert!(
                    has_float_width(words, 16),
                    "[{target}] missing OpTypeFloat 16"
                );
                assert!(
                    count_op(words, OP_F_NEGATE) >= 1,
                    "[{target}] expected OpFNegate"
                );
                assert_eq!(
                    count_op(words, OP_S_NEGATE),
                    0,
                    "[{target}] unexpected OpSNegate on f16"
                );
                assert!(glsl.contains(&GLSL_F_ABS), "[{target}] expected GLSL FAbs");
                assert!(
                    !glsl.contains(&GLSL_S_ABS),
                    "[{target}] unexpected GLSL SAbs on f16"
                );
                assert!(glsl.contains(&GLSL_F_MIN), "[{target}] expected GLSL FMin");
                assert!(
                    !glsl.contains(&GLSL_U_MIN),
                    "[{target}] unexpected GLSL UMin on f16"
                );
                assert!(glsl.contains(&GLSL_F_MAX), "[{target}] expected GLSL FMax");
                assert!(
                    !glsl.contains(&GLSL_U_MAX),
                    "[{target}] unexpected GLSL UMax on f16"
                );
                assert!(
                    glsl.contains(&GLSL_F_CLAMP),
                    "[{target}] expected GLSL FClamp"
                );
                assert!(
                    !glsl.contains(&GLSL_U_CLAMP),
                    "[{target}] unexpected GLSL UClamp on f16"
                );
            } else {
                // SM5 lowering keeps 32-bit float registers cleanly (no Float16 cap needed).
                assert!(
                    !caps.contains(&CAP_FLOAT16),
                    "[{target}] SM5 must NOT emit Float16 cap"
                );
                assert!(
                    glsl.contains(&GLSL_F_ABS),
                    "[{target}] SM5 expected GLSL FAbs"
                );
                assert!(
                    glsl.contains(&GLSL_N_MIN),
                    "[{target}] SM5 expected GLSL NMin"
                );
                assert!(
                    glsl.contains(&GLSL_N_MAX),
                    "[{target}] SM5 expected GLSL NMax"
                );
                assert!(
                    !glsl.contains(&GLSL_U_MIN),
                    "[{target}] SM5 unexpected GLSL UMin on f16"
                );
                assert!(
                    !glsl.contains(&GLSL_U_MAX),
                    "[{target}] SM5 unexpected GLSL UMax on f16"
                );
            }
        }
    }

    // Part C: explicit int16_t / uint16_t StructuredBuffer/RWStructuredBuffer load/store +
    // signed/unsigned min/max/clamp/mad/abs (NO float16_t -> no Float16 cap!).
    let i16_decls = r#"
StructuredBuffer<int16_t2> gI16In : register(t0);
RWStructuredBuffer<int16_t2> gI16Out : register(u0);
StructuredBuffer<uint16_t2> gU16In : register(t1);
RWStructuredBuffer<uint16_t2> gU16Out : register(u1);
RWStructuredBuffer<float4> gOut : register(u2);
"#;
    let i16_body = r#"
    int16_t2 iv = gI16In[idx];
    int16_t2 ic = clamp(min(iv, max(-iv, int16_t(-8))), int16_t(-16), int16_t(16));
    int16_t2 im = mad(ic, int16_t2(2, 3), int16_t2(1, -1));
    int16_t2 ia = abs(im);
    uint16_t2 uv = gU16In[idx];
    uint16_t2 uc = clamp(min(uv, max(uv, uint16_t(1u))), uint16_t(0u), uint16_t(255u));
    uint16_t2 um = mad(uc, uint16_t2(2u, 3u), uint16_t2(1u, 2u));
    gI16Out[idx] = ia;
    gU16Out[idx] = um;
    outv = float4(float(ia.x), float(ia.y), float(um.x), float(um.y));
"#;
    for target in stages {
        let (entry, src) = wrap_stage(target, i16_decls, i16_body);
        let (res, opt) = compile_and_check_opt(&src, entry, target, &format!("e468_i16_{target}"));
        for words in [&res.spirv.words, &opt] {
            let caps = collect_caps(words);
            let glsl = collect_glsl_ops(words);
            assert!(
                !caps.contains(&CAP_FLOAT16),
                "[{target}] int16_t must NOT emit Float16 cap"
            );
            assert!(
                !has_float_width(words, 16),
                "[{target}] int16_t must NOT emit f16 type"
            );
            if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
                assert!(caps.contains(&CAP_INT16), "[{target}] missing Int16 cap");
                assert!(
                    caps.contains(&CAP_STORAGE_BUFFER_16BIT_ACCESS),
                    "[{target}] missing StorageBuffer16BitAccess cap"
                );
                assert!(has_int_width(words, 16), "[{target}] missing OpTypeInt 16");
                assert!(glsl.contains(&GLSL_S_MIN), "[{target}] expected GLSL SMin");
                assert!(glsl.contains(&GLSL_S_MAX), "[{target}] expected GLSL SMax");
                assert!(
                    glsl.contains(&GLSL_S_CLAMP),
                    "[{target}] expected GLSL SClamp"
                );
                assert!(glsl.contains(&GLSL_U_MIN), "[{target}] expected GLSL UMin");
                assert!(glsl.contains(&GLSL_U_MAX), "[{target}] expected GLSL UMax");
                assert!(
                    glsl.contains(&GLSL_U_CLAMP),
                    "[{target}] expected GLSL UClamp"
                );
            } else {
                assert!(
                    !caps.contains(&CAP_INT16),
                    "[{target}] SM5 must NOT emit Int16 cap"
                );
                assert!(
                    glsl.contains(&GLSL_S_MIN),
                    "[{target}] SM5 expected GLSL SMin"
                );
                assert!(
                    glsl.contains(&GLSL_S_MAX),
                    "[{target}] SM5 expected GLSL SMax"
                );
                assert!(
                    glsl.contains(&GLSL_U_MIN),
                    "[{target}] SM5 expected GLSL UMin"
                );
                assert!(
                    glsl.contains(&GLSL_U_MAX),
                    "[{target}] SM5 expected GLSL UMax"
                );
            }
        }
    }
}

#[test]
fn entry468_tex1d_1darray_3d_full_sample_load_getdims_parity_all_5_stages() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let decls = r#"
Texture1D<float4> gT1d : register(t0);
Texture1DArray<float4> gT1da : register(t1);
Texture3D<float4> gT3d : register(t2);
SamplerState gSmp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);
"#;
    let body = r#"
    float u = 0.25 + float(idx) * 0.1;
    // Texture1D
    uint w1, w1m, l1;
    gT1d.GetDimensions(w1);
    gT1d.GetDimensions(0u, w1m, l1);
    float4 s1 = gT1d.Sample(gSmp, u);
    float4 sl1 = gT1d.SampleLevel(gSmp, u, 0.0);
    float4 sg1 = gT1d.SampleGrad(gSmp, u, 0.1, 0.2);
    float4 sb1 = gT1d.SampleBias(gSmp, u, 0.5);
    float4 ld1 = gT1d.Load(int2((int)idx, 0));

    // Texture1DArray
    uint w1a, e1a, w1am, e1am, l1a;
    gT1da.GetDimensions(w1a, e1a);
    gT1da.GetDimensions(0u, w1am, e1am, l1a);
    float4 s1a = gT1da.Sample(gSmp, float2(u, 1.0));
    float4 sl1a = gT1da.SampleLevel(gSmp, float2(u, 1.0), 0.0);
    float4 sg1a = gT1da.SampleGrad(gSmp, float2(u, 1.0), 0.1, 0.2);
    float4 sb1a = gT1da.SampleBias(gSmp, float2(u, 1.0), 0.5);
    float4 ld1a = gT1da.Load(int3((int)idx, 0, 0));

    // Texture3D
    uint w3, h3, d3, w3m, h3m, d3m, l3;
    gT3d.GetDimensions(w3, h3, d3);
    gT3d.GetDimensions(0u, w3m, h3m, d3m, l3);
    float4 s3 = gT3d.Sample(gSmp, float3(u, 0.5, 0.75));
    float4 sl3 = gT3d.SampleLevel(gSmp, float3(u, 0.5, 0.75), 0.0);
    float4 sg3 = gT3d.SampleGrad(gSmp, float3(u, 0.5, 0.75), float3(0.1, 0.0, 0.0), float3(0.0, 0.1, 0.0));
    float4 sb3 = gT3d.SampleBias(gSmp, float3(u, 0.5, 0.75), 0.5);
    float4 ld3 = gT3d.Load(int4((int)idx, 0, 0, 0));

    float dims = float(w1 + w1m + l1 + w1a + e1a + w1am + e1am + l1a + w3 + h3 + d3 + w3m + h3m + d3m + l3);
    outv = (s1 + sl1 + sg1 + sb1 + ld1)
         + (s1a + sl1a + sg1a + sb1a + ld1a)
         + (s3 + sl3 + sg3 + sb3 + ld3)
         + float4(dims, 0.0, 0.0, 1.0);
"#;
    for target in stages {
        let (entry, src) = wrap_stage(target, decls, body);
        let (res, opt) =
            compile_and_check_opt(&src, entry, target, &format!("e468_tex1d3d_{target}"));
        for words in [&res.spirv.words, &opt] {
            let caps = collect_caps(words);
            assert!(
                caps.contains(&CAP_SAMPLED_1D),
                "[{target}] missing Sampled1D cap"
            );
            assert!(
                caps.contains(&CAP_IMAGE_QUERY),
                "[{target}] missing ImageQuery cap"
            );
            assert!(
                count_op(words, OP_IMAGE_FETCH) >= 3,
                "[{target}] expected >= 3 OpImageFetch for 1D/1DArray/3D Load"
            );
            assert!(
                count_op(words, OP_IMAGE_QUERY_SIZE_LOD) >= 3,
                "[{target}] expected >= 3 OpImageQuerySizeLod"
            );
            assert!(
                count_op(words, OP_IMAGE_QUERY_LEVELS) >= 3,
                "[{target}] expected >= 3 OpImageQueryLevels"
            );
            if target == "ps_6_6" {
                assert!(
                    count_op(words, OP_IMAGE_SAMPLE_IMPLICIT_LOD) >= 6,
                    "[{target}] expected >= 6 implicit sample ops (Sample + SampleBias x 3 dims)"
                );
                assert!(
                    count_op(words, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 6,
                    "[{target}] expected >= 6 explicit sample ops (SampleLevel + SampleGrad x 3 dims)"
                );
            } else {
                assert!(
                    count_op(words, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 12,
                    "[{target}] expected >= 12 explicit sample ops across 1D/1DArray/3D"
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, lo: usize, hi_excl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }
}

#[test]
fn entry468_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut total = 0usize;

    for (si, target) in stages.iter().enumerate() {
        let mut rng =
            Rng(0x4680_BEEF_0001_0000u64 ^ (si as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for case in 0..528usize {
            let ty_mode = rng.range(0, 4);
            let tex_mode = rng.range(0, 3);
            let sample_mode = rng.range(0, 5);
            let math_mode = rng.range(0, 5);
            let use_mip_gd = (rng.next_u64() & 1) != 0;
            let use_struct_sb = (rng.next_u64() & 1) != 0;

            let (f_ty, f_vec, i_ty, u_ty) = match ty_mode {
                0 => ("float16_t", "float16_t4", "int16_t", "uint16_t"),
                1 => ("min16float", "min16float4", "min16int", "min16uint"),
                2 => ("float16_t", "float16_t4", "min16int", "min16uint"),
                _ => ("min16float", "min16float4", "int16_t", "uint16_t"),
            };

            let sb_decl = if use_struct_sb {
                format!(
                    "struct FItem {{ {f_vec} v; {i_ty} i; {u_ty} u; }};\nStructuredBuffer<FItem> gSb : register(t3);\nRWStructuredBuffer<FItem> gRwsb : register(u1);"
                )
            } else {
                format!(
                    "StructuredBuffer<{f_vec}> gSb : register(t3);\nRWStructuredBuffer<{f_vec}> gRwsb : register(u1);"
                )
            };

            let (sb_read, sb_write) = if use_struct_sb {
                (
                    format!(
                        "{f_vec} fv = gSb[idx].v; {i_ty} iv = gSb[idx].i; {u_ty} uv = gSb[idx].u;"
                    ),
                    "FItem wr; wr.v = fv2; wr.i = iv2; wr.u = uv2; gRwsb[idx] = wr;".to_owned(),
                )
            } else {
                (
                    format!(
                        "{f_vec} fv = gSb[idx]; {i_ty} iv = ({i_ty})idx; {u_ty} uv = ({u_ty})idx;"
                    ),
                    "gRwsb[idx] = fv2;".to_owned(),
                )
            };

            let (tex_decl, tex_expr) = match (tex_mode, sample_mode, use_mip_gd) {
                (0, 0, _) => ("Texture1D<float4> gTex : register(t0);", "gTex.Sample(gSmp, 0.25)"),
                (0, 1, _) => ("Texture1D<float4> gTex : register(t0);", "gTex.SampleLevel(gSmp, 0.25, 0.0)"),
                (0, 2, _) => ("Texture1D<float4> gTex : register(t0);", "gTex.SampleGrad(gSmp, 0.25, 0.1, 0.2)"),
                (0, 3, _) => ("Texture1D<float4> gTex : register(t0);", "gTex.SampleBias(gSmp, 0.25, 0.5)"),
                (0, _, _) => ("Texture1D<float4> gTex : register(t0);", "gTex.Load(int2((int)idx, 0))"),
                (1, 0, _) => ("Texture1DArray<float4> gTex : register(t0);", "gTex.Sample(gSmp, float2(0.25, 1.0))"),
                (1, 1, _) => ("Texture1DArray<float4> gTex : register(t0);", "gTex.SampleLevel(gSmp, float2(0.25, 1.0), 0.0)"),
                (1, 2, _) => ("Texture1DArray<float4> gTex : register(t0);", "gTex.SampleGrad(gSmp, float2(0.25, 1.0), 0.1, 0.2)"),
                (1, 3, _) => ("Texture1DArray<float4> gTex : register(t0);", "gTex.SampleBias(gSmp, float2(0.25, 1.0), 0.5)"),
                (1, _, _) => ("Texture1DArray<float4> gTex : register(t0);", "gTex.Load(int3((int)idx, 0, 0))"),
                (_, 0, _) => ("Texture3D<float4> gTex : register(t0);", "gTex.Sample(gSmp, float3(0.25, 0.5, 0.75))"),
                (_, 1, _) => ("Texture3D<float4> gTex : register(t0);", "gTex.SampleLevel(gSmp, float3(0.25, 0.5, 0.75), 0.0)"),
                (_, 2, _) => ("Texture3D<float4> gTex : register(t0);", "gTex.SampleGrad(gSmp, float3(0.25, 0.5, 0.75), float3(0.1,0,0), float3(0,0.1,0))"),
                (_, 3, _) => ("Texture3D<float4> gTex : register(t0);", "gTex.SampleBias(gSmp, float3(0.25, 0.5, 0.75), 0.5)"),
                _ => ("Texture3D<float4> gTex : register(t0);", "gTex.Load(int4((int)idx, 0, 0, 0))"),
            };

            let gd_stmt = match (tex_mode, use_mip_gd) {
                (0, false) => "uint dw; gTex.GetDimensions(dw); uint ds = dw;",
                (0, true) => "uint dw, dl; gTex.GetDimensions(0u, dw, dl); uint ds = dw + dl;",
                (1, false) => "uint dw, de; gTex.GetDimensions(dw, de); uint ds = dw + de;",
                (1, true) => "uint dw, de, dl; gTex.GetDimensions(0u, dw, de, dl); uint ds = dw + de + dl;",
                (_, false) => "uint dw, dh, dd; gTex.GetDimensions(dw, dh, dd); uint ds = dw + dh + dd;",
                (_, true) => "uint dw, dh, dd, dl; gTex.GetDimensions(0u, dw, dh, dd, dl); uint ds = dw + dh + dd + dl;",
            };

            let math_stmt = match math_mode {
                0 => format!("{f_vec} fv2 = clamp(abs(-fv), ({f_ty})0.0, ({f_ty})2.0); {f_ty} ms = dot(fv2.xyz, fv.xyz);"),
                1 => format!("{f_vec} fv2 = lerp(fv, ({f_vec})tx, ({f_ty})0.5); {f_ty} ms = rcp(max(abs(fv2.x), ({f_ty})0.25));"),
                2 => format!("{f_vec} fv2 = mad(fv, ({f_vec})tx, fv); {f_ty} ms = sqrt(abs(fv2.x));"),
                3 => format!("{f_vec} fv2 = min(max(fv, ({f_vec})tx), ({f_vec})1.0); {f_ty} ms = sin(fv2.x) + cos(fv2.y);"),
                _ => format!("{f_vec} fv2 = (fv + ({f_vec})tx) * ({f_ty})0.5; {f_ty} ms = dot(fv2.xy, fv.xy) + sin(fv2.z);"),
            };

            let decls = format!(
                "{tex_decl}\nSamplerState gSmp : register(s0);\n{sb_decl}\nRWStructuredBuffer<float4> gOut : register(u0);"
            );
            let body = format!(
                r#"
    {gd_stmt}
    float4 tx = {tex_expr};
    {sb_read}
    {math_stmt}
    {i_ty} iv2 = clamp(min(iv, ({i_ty})8), ({i_ty})-4, ({i_ty})8);
    {u_ty} uv2 = max(min(uv, ({u_ty})16u), ({u_ty})1u);
    {sb_write}
    outv = tx + float4(float(ms), float(iv2), float(uv2), float(ds));
"#
            );

            let (entry, src) = wrap_stage(target, &decls, &body);
            let label = format!("e468_fuzz_{target}_{case}");
            let _ = compile_and_check_opt(&src, entry, target, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
