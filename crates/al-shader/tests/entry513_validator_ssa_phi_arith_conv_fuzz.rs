//! Entry #513 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (`OpPhi` placement, duplicate/foreign parent
//!    labels, incoming value types, and intra-block SSA def-before-use ignoring `OpPhi`
//!    incoming loop values).
//! 2. Strengthened `validate_spirv` Rule B (integer/float binary ops, shift ops, integer
//!    and float comparisons, `OpSelect`, `OpBitcast`, and all 7 numeric conversion opcodes).
//! 3. Cross-stage SM5, DX12U, and binary DXIL parity tests exercising loops with `OpPhi`,
//!    `asfloat`/`asuint`/`asint` bitcasts, mixed `int`/`uint`/`float`/`half`/`double`
//!    conversions, and vector `select`/ternary ops.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid,
//!    double-opt byte-for-byte idempotent, and zero panics.

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_LINE: u16 = 8;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_STORE: u16 = 62;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 137;
const OP_S_REM: u16 = 138;
const OP_S_MOD: u16 = 139;
const OP_F_REM: u16 = 140;
const OP_F_MOD: u16 = 141;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_EQUAL: u16 = 181;
const OP_F_ORD_NOT_EQUAL: u16 = 182;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_UNORD_LESS_THAN: u16 = 185;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_PHI: u16 = 245;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_NO_LINE: u16 = 317;
const OP_STRING: u16 = 7;

const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;

const SC_PRIVATE: u32 = 6;
const SC_FUNCTION: u32 = 7;

const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// LLVM 3.7 bitcode constants for synthetic binary DXIL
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
const TYPE_CODE_POINTER: u32 = 15;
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
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_PHI: u32 = 16;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;

const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_RAW_BUFFER_LOAD: u32 = 139;
const DXOP_RAW_BUFFER_STORE: u32 = 140;

fn push_inst(words: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    words.push((wc << 16) | u32::from(op));
    words.extend_from_slice(ops);
}

fn encode_str(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn finalize_module(bound: u32, body: Vec<u32>) -> Vec<u32> {
    let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0];
    w.extend(body);
    w
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    opt1
}

fn compile_hlsl(src: &str, entry: &str, target: &str, name: &str) -> Vec<u32> {
    compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: name,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("[{name}] compile failed ({target}/{entry}): {e}\n{src}"))
    .spirv
    .words
}

/// Shared type & constant preamble for synthetic Rule A / Rule B tests:
/// %1 void, %2 bool, %3 i32, %4 u32, %5 i16, %6 u16, %7 i64, %8 u64,
/// %9 f16, %10 f32, %11 f64,
/// %12 bvec2, %13 bvec4, %14 v2i32, %15 v2u32, %16 v2u16, %17 v4i32,
/// %18 v2f16, %19 v2f32, %20 v4f32, %21 struct{f32, u32},
/// %22 ptr_fn_i32, %23 ptr_priv_f32, %24 ptr_priv_u32, %25 fn_void
/// Constants:
/// %30 true, %31 false, %32 i32(1), %33 u32(1), %34 i16(1), %35 u16(1),
/// %36 i64(1), %37 u64(1), %38 f16(1.0), %39 f32(1.0), %40 f64(1.0),
/// %41 bvec2(T,F), %42 v2i32(1,1), %43 v2u32(1,1), %44 v2u16(1,1),
/// %45 v2f16(1,1), %46 v2f32(1,1), %47 v4f32(1,1,1,1), %48 struct(1.0,1u),
/// %49 var_priv_f32, %50 main, %51 string("t.hlsl")
fn build_shared_preamble(extra_body: impl FnOnce(&mut Vec<u32>)) -> Vec<u32> {
    let mut b = Vec::new();
    for cap in [CAP_SHADER, CAP_FLOAT16, CAP_FLOAT64, CAP_INT64, CAP_INT16] {
        push_inst(&mut b, OP_CAPABILITY, &[cap]);
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 50];
    ep.extend(encode_str("main"));
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[50, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    let mut s = vec![51];
    s.extend(encode_str("t.hlsl"));
    push_inst(&mut b, OP_STRING, &s);

    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_BOOL, &[2]);
    push_inst(&mut b, OP_TYPE_INT, &[3, 32, 1]);
    push_inst(&mut b, OP_TYPE_INT, &[4, 32, 0]);
    push_inst(&mut b, OP_TYPE_INT, &[5, 16, 1]);
    push_inst(&mut b, OP_TYPE_INT, &[6, 16, 0]);
    push_inst(&mut b, OP_TYPE_INT, &[7, 64, 1]);
    push_inst(&mut b, OP_TYPE_INT, &[8, 64, 0]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[9, 16]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[10, 32]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[11, 64]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[12, 2, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[13, 2, 4]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[14, 3, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[15, 4, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[16, 6, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[17, 3, 4]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[18, 9, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[19, 10, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[20, 10, 4]);
    push_inst(&mut b, OP_TYPE_STRUCT, &[21, 10, 4]);
    push_inst(&mut b, OP_TYPE_POINTER, &[22, SC_FUNCTION, 3]);
    push_inst(&mut b, OP_TYPE_POINTER, &[23, SC_PRIVATE, 10]);
    push_inst(&mut b, OP_TYPE_POINTER, &[24, SC_PRIVATE, 4]);
    push_inst(&mut b, OP_TYPE_FUNCTION, &[25, 1]);

    push_inst(&mut b, OP_CONSTANT_TRUE, &[2, 30]);
    push_inst(&mut b, OP_CONSTANT_FALSE, &[2, 31]);
    push_inst(&mut b, OP_CONSTANT, &[3, 32, 1]);
    push_inst(&mut b, OP_CONSTANT, &[4, 33, 1]);
    push_inst(&mut b, OP_CONSTANT, &[5, 34, 1]);
    push_inst(&mut b, OP_CONSTANT, &[6, 35, 1]);
    push_inst(&mut b, OP_CONSTANT, &[7, 36, 1, 0]);
    push_inst(&mut b, OP_CONSTANT, &[8, 37, 1, 0]);
    push_inst(&mut b, OP_CONSTANT, &[9, 38, 0x3C00]); // f16 1.0
    push_inst(&mut b, OP_CONSTANT, &[10, 39, 1.0f32.to_bits()]);
    let f64_bits = 1.0f64.to_bits();
    push_inst(
        &mut b,
        OP_CONSTANT,
        &[11, 40, f64_bits as u32, (f64_bits >> 32) as u32],
    );
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[12, 41, 30, 31]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[14, 42, 32, 32]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[15, 43, 33, 33]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[16, 44, 35, 35]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[18, 45, 38, 38]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[19, 46, 39, 39]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[20, 47, 39, 39, 39, 39]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[21, 48, 39, 33]);
    push_inst(&mut b, OP_VARIABLE, &[23, 49, SC_PRIVATE]);

    extra_body(&mut b);
    finalize_module(200, b)
}

fn wrap_main(body_fn: impl FnOnce(&mut Vec<u32>)) -> Vec<u32> {
    build_shared_preamble(|b| {
        push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
        push_inst(b, OP_LABEL, &[60]);
        body_fn(b);
        push_inst(b, OP_RETURN, &[]);
        push_inst(b, OP_FUNCTION_END, &[]);
    })
}

#[test]
fn entry513_validator_phi_and_ssa_pos_and_neg() {
    // Positive 1: standard OpPhi in block 2 with OpLine/OpNoLine and consecutive OpPhis
    let pos_basic = build_shared_preamble(|b| {
        push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
        push_inst(b, OP_LABEL, &[60]);
        push_inst(b, OP_BRANCH_CONDITIONAL, &[30, 61, 62]);
        push_inst(b, OP_LABEL, &[61]);
        push_inst(b, OP_BRANCH, &[62]);
        push_inst(b, OP_LABEL, &[62]);
        push_inst(b, OP_LINE, &[51, 10, 1]);
        push_inst(b, OP_PHI, &[3, 70, 32, 60, 32, 61]);
        push_inst(b, OP_NO_LINE, &[]);
        push_inst(b, OP_PHI, &[10, 71, 39, 60, 39, 61]);
        push_inst(b, OP_I_ADD, &[3, 72, 70, 32]);
        push_inst(b, OP_RETURN, &[]);
        push_inst(b, OP_FUNCTION_END, &[]);
    });
    validate_spirv(&pos_basic).expect("valid OpPhi with OpLine/OpNoLine should pass");

    // Positive 2: OpPhi in entry block after entry-block OpVariable
    let pos_entry_after_var = build_shared_preamble(|b| {
        push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
        push_inst(b, OP_LABEL, &[60]);
        push_inst(b, OP_VARIABLE, &[22, 65, SC_FUNCTION]);
        push_inst(b, OP_PHI, &[3, 70, 32, 60]);
        push_inst(b, OP_STORE, &[65, 70]);
        push_inst(b, OP_BRANCH_CONDITIONAL, &[30, 60, 61]);
        push_inst(b, OP_LABEL, &[61]);
        push_inst(b, OP_RETURN, &[]);
        push_inst(b, OP_FUNCTION_END, &[]);
    });
    validate_spirv(&pos_entry_after_var)
        .expect("OpPhi immediately after entry-block OpVariable should pass");

    // Positive 3: single-block self-loop OpPhi referencing value defined later in same block
    let pos_self_loop_phi = build_shared_preamble(|b| {
        push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
        push_inst(b, OP_LABEL, &[60]);
        push_inst(b, OP_BRANCH, &[61]);
        push_inst(b, OP_LABEL, &[61]);
        push_inst(b, OP_PHI, &[3, 70, 32, 60, 71, 61]);
        push_inst(b, OP_I_ADD, &[3, 71, 70, 32]);
        push_inst(b, OP_BRANCH_CONDITIONAL, &[30, 61, 62]);
        push_inst(b, OP_LABEL, &[62]);
        push_inst(b, OP_RETURN, &[]);
        push_inst(b, OP_FUNCTION_END, &[]);
    });
    validate_spirv(&pos_self_loop_phi)
        .expect("self-loop OpPhi incoming value from later in same block must be allowed");

    // Negative cases for Rule A
    let neg_cases: Vec<(&str, Vec<u32>, &str)> = vec![
        (
            "phi outside block",
            build_shared_preamble(|b| {
                push_inst(b, OP_PHI, &[3, 70, 32, 60]);
                push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
                push_inst(b, OP_LABEL, &[60]);
                push_inst(b, OP_RETURN, &[]);
                push_inst(b, OP_FUNCTION_END, &[]);
            }),
            "OpPhi outside block",
        ),
        (
            "phi after OpIAdd in block 2",
            build_shared_preamble(|b| {
                push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
                push_inst(b, OP_LABEL, &[60]);
                push_inst(b, OP_BRANCH, &[61]);
                push_inst(b, OP_LABEL, &[61]);
                push_inst(b, OP_I_ADD, &[3, 70, 32, 32]);
                push_inst(b, OP_PHI, &[3, 71, 32, 60]);
                push_inst(b, OP_RETURN, &[]);
                push_inst(b, OP_FUNCTION_END, &[]);
            }),
            "before any non-OpPhi",
        ),
        (
            "phi after OpIAdd in entry block",
            wrap_main(|b| {
                push_inst(b, OP_I_ADD, &[3, 70, 32, 32]);
                push_inst(b, OP_PHI, &[3, 71, 32, 60]);
            }),
            "before any non-OpPhi",
        ),
        (
            "OpVariable after OpPhi in entry block",
            wrap_main(|b| {
                push_inst(b, OP_PHI, &[3, 70, 32, 60]);
                push_inst(b, OP_VARIABLE, &[22, 65, SC_FUNCTION]);
            }),
            "before any non-OpVariable",
        ),
        (
            "duplicate parent label in OpPhi",
            build_shared_preamble(|b| {
                push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
                push_inst(b, OP_LABEL, &[60]);
                push_inst(b, OP_BRANCH, &[61]);
                push_inst(b, OP_LABEL, &[61]);
                push_inst(b, OP_PHI, &[3, 70, 32, 60, 32, 60]);
                push_inst(b, OP_RETURN, &[]);
                push_inst(b, OP_FUNCTION_END, &[]);
            }),
            "duplicate incoming parent label",
        ),
        (
            "foreign parent label from another function",
            build_shared_preamble(|b| {
                push_inst(b, OP_FUNCTION, &[1, 80, 0, 25]);
                push_inst(b, OP_LABEL, &[81]);
                push_inst(b, OP_RETURN, &[]);
                push_inst(b, OP_FUNCTION_END, &[]);

                push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
                push_inst(b, OP_LABEL, &[60]);
                push_inst(b, OP_BRANCH, &[61]);
                push_inst(b, OP_LABEL, &[61]);
                push_inst(b, OP_PHI, &[3, 70, 32, 60, 32, 81]);
                push_inst(b, OP_RETURN, &[]);
                push_inst(b, OP_FUNCTION_END, &[]);
            }),
            "undefined label ID 81",
        ),
        (
            "undefined parent label in OpPhi",
            build_shared_preamble(|b| {
                push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
                push_inst(b, OP_LABEL, &[60]);
                push_inst(b, OP_BRANCH, &[61]);
                push_inst(b, OP_LABEL, &[61]);
                push_inst(b, OP_PHI, &[3, 70, 32, 60, 32, 99]);
                push_inst(b, OP_RETURN, &[]);
                push_inst(b, OP_FUNCTION_END, &[]);
            }),
            "undefined label ID 99",
        ),
        (
            "mismatched incoming value type in OpPhi",
            build_shared_preamble(|b| {
                push_inst(b, OP_FUNCTION, &[1, 50, 0, 25]);
                push_inst(b, OP_LABEL, &[60]);
                push_inst(b, OP_BRANCH, &[61]);
                push_inst(b, OP_LABEL, &[61]);
                push_inst(b, OP_PHI, &[3, 70, 39, 60]);
                push_inst(b, OP_RETURN, &[]);
                push_inst(b, OP_FUNCTION_END, &[]);
            }),
            "OpPhi %70 type mismatch",
        ),
        (
            "odd operand count in OpPhi",
            wrap_main(|b| {
                push_inst(b, OP_PHI, &[3, 70, 32]);
            }),
            "(value, block) pairs",
        ),
        (
            "same-block use-before-def in OpIAdd",
            wrap_main(|b| {
                push_inst(b, OP_I_ADD, &[3, 70, 71, 32]);
                push_inst(b, OP_I_ADD, &[3, 71, 32, 32]);
            }),
            "same-block SSA use-before-def",
        ),
        (
            "same-block self-use in OpIAdd",
            wrap_main(|b| {
                push_inst(b, OP_I_ADD, &[3, 70, 70, 32]);
            }),
            "same-block SSA use-before-def",
        ),
        (
            "same-block use-before-def in OpSelect",
            wrap_main(|b| {
                push_inst(b, OP_SELECT, &[3, 70, 30, 71, 32]);
                push_inst(b, OP_I_ADD, &[3, 71, 32, 32]);
            }),
            "same-block SSA use-before-def",
        ),
        (
            "same-block use-before-def in OpBitcast",
            wrap_main(|b| {
                push_inst(b, OP_BITCAST, &[10, 70, 71]);
                push_inst(b, OP_I_ADD, &[4, 71, 33, 33]);
            }),
            "same-block SSA use-before-def",
        ),
        (
            "same-block use-before-def in OpConvertSToF",
            wrap_main(|b| {
                push_inst(b, OP_CONVERT_S_TO_F, &[10, 70, 71]);
                push_inst(b, OP_I_ADD, &[3, 71, 32, 32]);
            }),
            "same-block SSA use-before-def",
        ),
        (
            "same-block use-before-def in OpStore",
            wrap_main(|b| {
                push_inst(b, OP_STORE, &[49, 71]);
                push_inst(b, OP_F_ADD, &[10, 71, 39, 39]);
            }),
            "same-block SSA use-before-def",
        ),
        (
            "same-block use-before-def in OpFAdd",
            wrap_main(|b| {
                push_inst(b, OP_F_ADD, &[10, 70, 39, 71]);
                push_inst(b, OP_F_MUL, &[10, 71, 39, 39]);
            }),
            "same-block SSA use-before-def",
        ),
        (
            "same-block use-before-def in OpShiftLeftLogical",
            wrap_main(|b| {
                push_inst(b, OP_SHIFT_LEFT_LOGICAL, &[4, 70, 71, 33]);
                push_inst(b, OP_I_ADD, &[4, 71, 33, 33]);
            }),
            "same-block SSA use-before-def",
        ),
    ];

    for (name, words, needle) in neg_cases {
        let err = validate_spirv(&words).expect_err(&format!("expected failure for: {name}"));
        assert!(
            err.to_string().contains(needle),
            "[{name}] expected error containing {needle:?}, got: {err}"
        );
    }
}

#[test]
fn entry513_validator_arith_cmp_select_bitcast_conv_pos_and_neg() {
    // Positive coverage across all Rule B opcodes
    let pos_mod = wrap_main(|b| {
        let mut next = 61u32;
        let mut id = || {
            let v = next;
            next += 1;
            v
        };
        // Integer binary ops (scalar + vector + mixed signedness same width)
        for op in [
            OP_I_ADD,
            OP_I_SUB,
            OP_I_MUL,
            OP_U_DIV,
            OP_S_DIV,
            OP_U_MOD,
            OP_S_REM,
            OP_S_MOD,
            OP_BITWISE_OR,
            OP_BITWISE_XOR,
            OP_BITWISE_AND,
        ] {
            push_inst(b, op, &[3, id(), 32, 33]);
            push_inst(b, op, &[14, id(), 42, 43]);
        }
        // Shift ops (mixed signedness and bit width on shift count)
        for op in [
            OP_SHIFT_RIGHT_LOGICAL,
            OP_SHIFT_RIGHT_ARITHMETIC,
            OP_SHIFT_LEFT_LOGICAL,
        ] {
            push_inst(b, op, &[4, id(), 33, 34]); // u32 << i16
            push_inst(b, op, &[14, id(), 42, 44]); // v2i32 << v2u16
        }
        // Float binary ops
        for op in [OP_F_ADD, OP_F_SUB, OP_F_MUL, OP_F_DIV, OP_F_REM, OP_F_MOD] {
            push_inst(b, op, &[10, id(), 39, 39]);
            push_inst(b, op, &[19, id(), 46, 46]);
        }
        // Integer comparisons
        for op in [
            OP_I_EQUAL,
            OP_I_NOT_EQUAL,
            OP_U_GREATER_THAN,
            OP_S_GREATER_THAN,
            OP_U_LESS_THAN,
            OP_S_LESS_THAN,
        ] {
            push_inst(b, op, &[2, id(), 32, 33]);
            push_inst(b, op, &[12, id(), 42, 43]);
        }
        // Float comparisons
        for op in [
            OP_F_ORD_EQUAL,
            OP_F_UNORD_EQUAL,
            OP_F_ORD_NOT_EQUAL,
            OP_F_UNORD_LESS_THAN,
            OP_F_ORD_GREATER_THAN,
        ] {
            push_inst(b, op, &[2, id(), 39, 39]);
            push_inst(b, op, &[12, id(), 46, 46]);
        }
        // OpSelect
        push_inst(b, OP_SELECT, &[3, id(), 30, 32, 32]);
        push_inst(b, OP_SELECT, &[19, id(), 30, 46, 46]);
        push_inst(b, OP_SELECT, &[21, id(), 30, 48, 48]);
        push_inst(b, OP_SELECT, &[19, id(), 41, 46, 46]);
        // OpBitcast (same total width & pointer-to-pointer)
        push_inst(b, OP_BITCAST, &[4, id(), 39]); // f32 -> u32
        push_inst(b, OP_BITCAST, &[10, id(), 33]); // u32 -> f32
        push_inst(b, OP_BITCAST, &[4, id(), 45]); // v2f16 -> u32
        push_inst(b, OP_BITCAST, &[15, id(), 40]); // f64 -> v2u32
        push_inst(b, OP_BITCAST, &[24, id(), 49]); // *Priv f32 -> *Priv u32

        // Conversions
        push_inst(b, OP_CONVERT_F_TO_S, &[3, id(), 39]);
        push_inst(b, OP_CONVERT_F_TO_U, &[4, id(), 39]);
        push_inst(b, OP_CONVERT_S_TO_F, &[10, id(), 32]);
        push_inst(b, OP_CONVERT_U_TO_F, &[10, id(), 33]);
        push_inst(b, OP_CONVERT_F_TO_S, &[14, id(), 46]);
        push_inst(b, OP_CONVERT_U_TO_F, &[19, id(), 43]);
        push_inst(b, OP_F_CONVERT, &[10, id(), 38]); // f16 -> f32
        push_inst(b, OP_F_CONVERT, &[11, id(), 39]); // f32 -> f64
        push_inst(b, OP_S_CONVERT, &[3, id(), 34]); // i16 -> i32
        push_inst(b, OP_U_CONVERT, &[4, id(), 35]); // u16 -> u32
    });
    validate_spirv(&pos_mod).expect("all valid Rule B operations should pass");

    let neg_cases: Vec<(&str, Vec<u32>, &str)> = vec![
        (
            "OpIAdd float operand",
            wrap_main(|b| push_inst(b, OP_I_ADD, &[3, 70, 39, 32])),
            "integer binary opcode",
        ),
        (
            "OpIAdd width mismatch",
            wrap_main(|b| push_inst(b, OP_I_ADD, &[3, 70, 32, 34])),
            "shape mismatch",
        ),
        (
            "OpBitwiseOr component mismatch",
            wrap_main(|b| push_inst(b, OP_BITWISE_OR, &[14, 70, 42, 32])),
            "shape mismatch",
        ),
        (
            "OpShiftLeftLogical float shift",
            wrap_main(|b| push_inst(b, OP_SHIFT_LEFT_LOGICAL, &[4, 70, 33, 39])),
            "shift opcode",
        ),
        (
            "OpShiftRightLogical component mismatch",
            wrap_main(|b| push_inst(b, OP_SHIFT_RIGHT_LOGICAL, &[15, 70, 43, 33])),
            "shape mismatch",
        ),
        (
            "OpShiftRightArithmetic base/result width mismatch",
            wrap_main(|b| push_inst(b, OP_SHIFT_RIGHT_ARITHMETIC, &[5, 70, 32, 34])),
            "shape mismatch",
        ),
        (
            "OpFAdd mixed f32 and f16",
            wrap_main(|b| push_inst(b, OP_F_ADD, &[10, 70, 39, 38])),
            "exact matching scalar/vector float",
        ),
        (
            "OpFDiv int operand",
            wrap_main(|b| push_inst(b, OP_F_DIV, &[10, 70, 32, 39])),
            "exact matching scalar/vector float",
        ),
        (
            "OpFMul scalar vs vector",
            wrap_main(|b| push_inst(b, OP_F_MUL, &[19, 70, 46, 39])),
            "exact matching scalar/vector float",
        ),
        (
            "OpIEqual float operand",
            wrap_main(|b| push_inst(b, OP_I_EQUAL, &[2, 70, 39, 32])),
            "matching integer operand",
        ),
        (
            "OpSLessThan width mismatch",
            wrap_main(|b| push_inst(b, OP_S_LESS_THAN, &[2, 70, 32, 34])),
            "matching integer operand",
        ),
        (
            "OpFOrdLessThan f32 vs f16",
            wrap_main(|b| push_inst(b, OP_F_ORD_LESS_THAN, &[2, 70, 39, 38])),
            "matching float operand",
        ),
        (
            "OpFOrdEqual non-bool result",
            wrap_main(|b| push_inst(b, OP_F_ORD_EQUAL, &[4, 70, 39, 39])),
            "scalar or vector bool",
        ),
        (
            "OpFOrdEqual bool component mismatch",
            wrap_main(|b| push_inst(b, OP_F_ORD_EQUAL, &[2, 70, 46, 46])),
            "bool component count",
        ),
        (
            "OpSelect non-bool condition",
            wrap_main(|b| push_inst(b, OP_SELECT, &[3, 70, 33, 32, 32])),
            "scalar or vector bool",
        ),
        (
            "OpSelect Object1 type mismatch",
            wrap_main(|b| push_inst(b, OP_SELECT, &[3, 70, 30, 39, 32])),
            "operand types must match result type",
        ),
        (
            "OpSelect Object2 type mismatch",
            wrap_main(|b| push_inst(b, OP_SELECT, &[10, 70, 30, 39, 32])),
            "operand types must match result type",
        ),
        (
            "OpSelect vector bool with scalar result",
            wrap_main(|b| push_inst(b, OP_SELECT, &[3, 70, 41, 32, 32])),
            "requires vector result type",
        ),
        (
            "OpSelect vector bool width mismatch",
            wrap_main(|b| push_inst(b, OP_SELECT, &[20, 70, 41, 47, 47])),
            "does not match result vector width",
        ),
        (
            "OpBitcast width mismatch f32->u64",
            wrap_main(|b| push_inst(b, OP_BITCAST, &[8, 70, 39])),
            "bit-width mismatch",
        ),
        (
            "OpBitcast width mismatch v2f32->u32",
            wrap_main(|b| push_inst(b, OP_BITCAST, &[4, 70, 46])),
            "bit-width mismatch",
        ),
        (
            "OpBitcast bool->u32",
            wrap_main(|b| push_inst(b, OP_BITCAST, &[4, 70, 30])),
            "matching bit-width numeric types or pointer-to-pointer",
        ),
        (
            "OpBitcast ptr->u32",
            wrap_main(|b| push_inst(b, OP_BITCAST, &[4, 70, 49])),
            "matching bit-width numeric types or pointer-to-pointer",
        ),
        (
            "OpConvertFToS int source",
            wrap_main(|b| push_inst(b, OP_CONVERT_F_TO_S, &[3, 70, 32])),
            "float source and integer destination",
        ),
        (
            "OpConvertFToU float dest",
            wrap_main(|b| push_inst(b, OP_CONVERT_F_TO_U, &[10, 70, 39])),
            "float source and integer destination",
        ),
        (
            "OpConvertSToF float source",
            wrap_main(|b| push_inst(b, OP_CONVERT_S_TO_F, &[10, 70, 39])),
            "integer source and float destination",
        ),
        (
            "OpConvertUToF int dest",
            wrap_main(|b| push_inst(b, OP_CONVERT_U_TO_F, &[4, 70, 33])),
            "integer source and float destination",
        ),
        (
            "OpConvertFToS component mismatch",
            wrap_main(|b| push_inst(b, OP_CONVERT_F_TO_S, &[3, 70, 46])),
            "component count mismatch",
        ),
        (
            "OpFConvert same width",
            wrap_main(|b| push_inst(b, OP_F_CONVERT, &[10, 70, 39])),
            "distinct float widths",
        ),
        (
            "OpSConvert same width",
            wrap_main(|b| push_inst(b, OP_S_CONVERT, &[3, 70, 32])),
            "distinct integer widths",
        ),
        (
            "OpUConvert float operand",
            wrap_main(|b| push_inst(b, OP_U_CONVERT, &[4, 70, 39])),
            "distinct integer widths",
        ),
        (
            "OpConvertFToS bool source",
            wrap_main(|b| push_inst(b, OP_CONVERT_F_TO_S, &[3, 70, 30])),
            "scalar/vector int or float",
        ),
    ];

    for (name, words, needle) in neg_cases {
        let err = validate_spirv(&words).expect_err(&format!("expected failure for: {name}"));
        assert!(
            err.to_string().contains(needle),
            "[{name}] expected error containing {needle:?}, got: {err}"
        );
    }
}

#[test]
fn entry513_sm5_dx12u_loops_bitcasts_conversions_select_parity() {
    let cs_src = r#"
cbuffer Params : register(b0) {
    float4 gScale;
    uint gCount;
    int gShift;
    uint2 gPad;
};
StructuredBuffer<uint4> gIn : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint4 raw = gIn[dtid.x];
    float4 acc = asfloat(raw);
    int isum = (int)dtid.x;
    uint usum = dtid.x + 1u;
    uint n = (gCount & 3u) + 1u;
    for (uint i = 0u; i < n; i++) {
        uint bits = asuint(acc.x) ^ (i << (gShift & 7));
        int sbits = asint(acc.y) + (int)i;
        isum += (sbits >> 1);
        usum += (bits & 0xFFu);
        half h = (half)acc.z;
        double d = (double)acc.w + (double)h;
        float4 cand = float4((float)d, (float)isum, (float)usum, (float)(int)h);
        acc = (cand > acc) ? cand : (acc * gScale);
    }
    gOut[dtid.x] = acc;
}
"#;
    for (target, label) in [("cs_5_0", "e513_cs50"), ("cs_6_6", "e513_cs66")] {
        let spv = compile_hlsl(cs_src, "CSMain", target, label);
        check_spirv_and_double_opt(&spv, label);
    }

    let ps_src = r#"
cbuffer PsParams : register(b0) {
    float4 gTint;
    uint gMask;
    uint3 gPad;
};
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float4 v = pos * 0.01;
    uint i = 0u;
    while (i < 3u) {
        uint b = asuint(v.x) + gMask + i;
        int si = asint(v.y) - (int)i;
        half h = (half)(v.z + 0.5);
        float f = (float)((double)h * 1.25);
        float4 alt = float4(asfloat(b), (float)si, f, (float)b);
        v = (alt < v) ? alt : (v + gTint * 0.25);
        i++;
    }
    return v;
}
"#;
    for (target, label) in [("ps_5_0", "e513_ps50"), ("ps_6_6", "e513_ps66")] {
        let spv = compile_hlsl(ps_src, "PSMain", target, label);
        check_spirv_and_double_opt(&spv, label);
    }
}

fn write_str_rec(bw: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    bw.write_unabbrev(abbrev, code, &ops);
}

fn md_val(bw: &mut BitcodeWriter, abbrev: u32, ty: u64, val: u64) {
    bw.write_unabbrev(abbrev, METADATA_VALUE, &[ty, val]);
}

fn md_str(bw: &mut BitcodeWriter, abbrev: u32, s: &str) {
    write_str_rec(bw, abbrev, METADATA_STRING, s);
}

fn md_node(bw: &mut BitcodeWriter, abbrev: u32, ids: &[u64]) {
    bw.write_unabbrev(abbrev, METADATA_NODE, ids);
}

fn md_named(bw: &mut BitcodeWriter, abbrev: u32, name: &str, ids: &[u64]) {
    write_str_rec(bw, abbrev, METADATA_NAME, name);
    bw.write_unabbrev(abbrev, METADATA_NAMED_NODE, ids);
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (((-v) as u64) << 1) | 1
    }
}

#[test]
fn entry513_binary_dxil_phi_bitcast_conv_select() {
    // Synthetic LLVM 3.7 binary DXIL cs_6_0 exercising:
    // - rawBufferLoad -> extractvalue
    // - bitcast (f32 -> i32, i32 -> f32), sitofp, fptoui
    // - icmp + select
    // - 3-block CFG with OpPhi merge before rawBufferStore
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut bw = BitcodeWriter::new();
    let bi = bw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    bw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    bw.end_subblock(2, bi);

    let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: float, 2: i32, 3: i1, 4: i8, 5: ptr i8
    // 6: %dx.types.Handle { ptr i8 }
    // 7: %dx.types.ResRet.f32 { f32, f32, f32, f32, i32 }
    // 8: fn() void
    // 9: fn(i32, i8, i32, i32, i1) -> Handle
    // 10: fn(i32, Handle, i32, i32, i8, i32) -> ResRet.f32
    // 11: fn(i32, Handle, i32, i32, f32, f32, f32, f32, i8, i32) -> void
    let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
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
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 6, 2, 2, 4, 2]); // 10
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 1, 1, 1, 1, 4, 2]); // 11
    bw.end_subblock(4, tb);

    for (fty, is_decl) in [(8u64, 0u64), (9, 1), (10, 1), (11, 1)] {
        bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
    }

    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    for &v in &[
        0u64,                             // 4: 0
        1,                                // 5: 1
        11,                               // 6: 11 (RawBuffer)
        u64::from(DXOP_CREATE_HANDLE),    // 7
        u64::from(DXOP_RAW_BUFFER_LOAD),  // 8
        u64::from(DXOP_RAW_BUFFER_STORE), // 9
        4,                                // 10: align 4
    ] {
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
    }
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 11: SRV
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 12: UAV
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xF)]); // 13: mask xyzw
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 14: false
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]); // 15: 2.0f
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.rawBufferLoad.f32"),
        (3, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_val(&mut bw, 4, 2, 4); // 0: i32 0
    md_val(&mut bw, 4, 2, 5); // 1: i32 1
    md_val(&mut bw, 4, 2, 6); // 2: i32 11 (RawBuffer)
    md_str(&mut bw, 4, "t0"); // 3
    md_str(&mut bw, 4, "u0"); // 4
    md_node(&mut bw, 4, &[1, 0, 4, 1, 1, 2, 3, 1, 0]); // 5: srv0
    md_node(&mut bw, 4, &[6]); // 6: srv list
    md_node(&mut bw, 4, &[1, 0, 5, 1, 1, 2, 3, 1, 1, 1, 0]); // 7: uav0
    md_node(&mut bw, 4, &[8]); // 8: uav list
    md_node(&mut bw, 4, &[7, 9, 0, 0]); // 9: resources
    md_named(&mut bw, 4, "dx.resources", &[9]);
    md_str(&mut bw, 4, "cs"); // 10
    md_val(&mut bw, 4, 2, 4); // 11: i32 0
    md_node(&mut bw, 4, &[11, 12, 12]); // 12: cs_6_0
    md_named(&mut bw, 4, "dx.shaderModel", &[12]);
    md_str(&mut bw, 4, "main"); // 13
    md_val(&mut bw, 4, 8, 0); // 14: fn main
    md_node(&mut bw, 4, &[15, 14, 0, 0, 0]); // 15
    md_named(&mut bw, 4, "dx.entryPoints", &[15]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[4]);
    // bb0:
    // 16: srv = createHandle(7, SRV=11, 0=4, 0=4, false=14)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(16, 1),
            rel(16, 7),
            rel(16, 11),
            rel(16, 4),
            rel(16, 4),
            rel(16, 14),
        ],
    );
    // 17: loaded = rawBufferLoad(8, srv=16, idx=4, off=4, mask=13, align=10)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(17, 2),
            rel(17, 8),
            rel(17, 16),
            rel(17, 4),
            rel(17, 4),
            rel(17, 13),
            rel(17, 10),
        ],
    );
    // 18: f0 = extractvalue loaded(17), 0
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(18, 17), 0]);
    // 19: i_bits = bitcast f0(18) to i32 (cast opcode 11 = BitCast)
    bw.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(19, 18), 2, 11]);
    // 20: u_conv = fptoui f0(18) to i32 (cast opcode 3 = FPToUI)
    bw.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(20, 18), 2, 3]);
    // 21: f_back = sitofp u_conv(20) to float (cast opcode 6 = SIToFP)
    bw.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(21, 20), 1, 6]);
    // 22: cmp = icmp sgt i_bits(19), 7(6) (pred 38 = SGT)
    bw.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(22, 19), rel(22, 6), 38]);
    // 23: sel = select cmp(22), f_back(21), 2.0f(15)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(23, 21), rel(23, 15), rel(23, 22)],
    );
    // condbr(cmp=22, true=bb1, false=bb2)
    bw.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(24, 22)]);
    // bb1:
    // 24: v_true = fadd sel(23), f0(18) (binop 0 = add/fadd)
    bw.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(24, 23), rel(24, 18), 0]);
    bw.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);
    // bb2:
    // 25: v_false = bitcast i_bits(19) to float
    bw.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(25, 19), 1, 11]);
    bw.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);
    // bb3:
    // 26: phi float [v_true(24), bb1], [v_false(25), bb2]
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_PHI,
        &[1, encode_signed_vbr(-2), 1, encode_signed_vbr(-1), 2],
    );
    // 27: uav = createHandle(7, UAV=12, 0=4, 0=4, false=14)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(27, 1),
            rel(27, 7),
            rel(27, 12),
            rel(27, 4),
            rel(27, 4),
            rel(27, 14),
        ],
    );
    // rawBufferStore(9, uav=27, idx=4, off=4, v0=26, v1=23, v2=21, v3=15, mask=13, align=10)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(28, 3),
            rel(28, 9),
            rel(28, 27),
            rel(28, 4),
            rel(28, 4),
            rel(28, 26),
            rel(28, 23),
            rel(28, 21),
            rel(28, 15),
            rel(28, 13),
            rel(28, 10),
        ],
    );
    bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    bw.end_subblock(4, fb);
    bw.end_subblock(2, mb);

    let bc = bw.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    let container = build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (lowered, _) = compile_dxil_to_spirv(
        &container,
        "e513_dxil_phi_cast_sel_cs60",
        WaveTarget::Wave32,
        None,
        (1, 1, 1),
        None,
    )
    .expect("binary DXIL phi/bitcast/conv/select cs_6_0 should compile cleanly");
    check_spirv_and_double_opt(&lowered.spirv.words, "e513_dxil_phi_cast_sel_cs60");
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

fn gen_fuzz_body(rng: &mut SplitMix64) -> String {
    let init = match rng.gen_range(4) {
        0 => "float4 acc = asfloat(gUIn[gIdx & 3u]); int ai = (int)gIdx; uint au = gIdx + 1u;",
        1 => "float4 acc = gBias; int ai = asint(gBias.x); uint au = asuint(gBias.y);",
        2 => "half4 hv = (half4)gBias; float4 acc = (float4)hv; int ai = gShift; uint au = gCount;",
        _ => "double dx = (double)gBias.x; float4 acc = float4((float)dx, gBias.yzw); int ai = -3; uint au = 5u;",
    };
    let arith = match rng.gen_range(6) {
        0 => "au = (au << (gShift & 7)) ^ (au >> 1); ai = (ai + (int)au) >> 1;",
        1 => "uint b = asuint(acc.x) & 0xFFFFu; acc.x = asfloat(b | 0x3F800000u);",
        2 => "int s = asint(acc.y) ^ ai; acc.y = (float)(s % 17);",
        3 => "half h = (half)(acc.z + gBias.z); acc.z = (float)((double)h * 0.5 + 1.0);",
        4 => "uint m = (au % 5u) + 1u; acc = float4((float)m, (float)ai, acc.z * 0.5, acc.w + 0.25);",
        _ => "float4 alt = float4((float)(uint)acc.x, (float)(int)acc.y, asfloat(au), (float)ai); acc = (alt > acc) ? alt : acc;",
    };
    let loop_part = match rng.gen_range(3) {
        0 => "uint n = (gCount & 3u) + 1u; for (uint k = 0u; k < n; k++) { au += k; acc.x += (float)au * 0.125; acc = (acc.x > 4.0) ? (acc * 0.5) : (acc + gBias * 0.125); }",
        1 => "uint k = 0u; while (k < 2u) { ai += (int)k - 1; acc.y = (ai > 0) ? (acc.y + 0.25) : (acc.y - 0.25); k++; }",
        _ => "uint k = 0u; do { acc.z = asfloat(asuint(acc.z) ^ k); k++; } while (k < 2u);",
    };
    format!("{init}\n    {arith}\n    {loop_part}")
}

#[test]
fn entry513_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE513_2640_55A0_F11B);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
cbuffer FuzzSsaParams : register(b0) {
    float4 gBias;
    uint gIdx;
    uint gCount;
    int gShift;
    uint gPad;
};
StructuredBuffer<uint4> gUIn : register(t0);
"#;
    let mut total = 0usize;
    for (target, entry) in stages {
        for case_idx in 0..528usize {
            let body = gen_fuzz_body(&mut rng);
            let src = match target {
                "cs_6_6" => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    {body}\n    gOut[dtid.x] = acc;\n}}\n"
                ),
                "ps_6_6" => format!(
                    "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    {body}\n    return acc + pos * 0.001;\n}}\n"
                ),
                "ms_6_5" => format!(
                    "{decls}\nstruct MV {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(3, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MV v[3], out indices uint3 t[1]) {{\n    SetMeshOutputCounts(3, 1);\n    {body}\n    v[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);\n    v[gtid].col = acc;\n    if (gtid == 0u) {{ t[0] = uint3(0u, 1u, 2u); }}\n}}\n"
                ),
                "as_6_5" => format!(
                    "{decls}\nstruct Pay {{ uint v; }};\ngroupshared Pay gPay;\n[numthreads(1, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    {body}\n    gPay.v = (uint)(acc.x + acc.y + (float)gtid);\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
                ),
                _ => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    uint2 px = DispatchRaysIndex().xy;\n    {body}\n    gOut[px.x + px.y] = acc;\n}}\n"
                ),
            };
            let label = format!("e513_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
