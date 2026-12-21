//! Entry #508 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (`OpAccessChain` / `OpInBoundsAccessChain`):
//!    storage class matching, pointer base/result checks, scalar int index checks across
//!    `OpTypeStruct` (constant only, in bounds), `OpTypeArray`, `OpTypeRuntimeArray`,
//!    `OpTypeMatrix`, and `OpTypeVector`, non-composite rejection, and walked pointee
//!    type matching against Result Type.
//! 2. Strengthened `validate_spirv` Rule B (`OpCompositeExtract` / `OpCompositeInsert`):
//!    literal index walk across nested `OpTypeStruct`, `OpTypeArray`, `OpTypeMatrix`,
//!    and `OpTypeVector` (rejecting non-composite, `OpTypeRuntimeArray`, and out-of-bounds
//!    indices), plus exact Result Type and Object Type checks.
//! 3. Cross-stage SM5, DX12U, and binary DXIL parity tests exercising deeply nested
//!    structs, fixed arrays, matrices, vectors, and runtime-indexed buffers.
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

const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_CONSTANT_NULL: u16 = 46;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// Capabilities, storage classes, decorations, execution models/modes
const CAP_SHADER: u32 = 1;
const CAP_INT16: u32 = 22;

const SC_UNIFORM: u32 = 2;
const SC_PRIVATE: u32 = 6;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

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
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_INSERTVAL: u32 = 27;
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

fn iter_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "truncated SPIR-V inst");
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn count_op(words: &[u32], target_op: u16) -> usize {
    iter_insts(words)
        .into_iter()
        .filter(|(op, _)| *op == target_op)
        .count()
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

fn build_compute_preamble(caps: &[u32], main_id: u32, iface: &[u32]) -> Vec<u32> {
    let mut b = Vec::new();
    push_inst(&mut b, OP_CAPABILITY, &[CAP_SHADER]);
    for &c in caps {
        if c != CAP_SHADER {
            push_inst(&mut b, OP_CAPABILITY, &[c]);
        }
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_id];
    ep.extend(encode_str("main"));
    ep.extend_from_slice(iface);
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    b
}

/// Shared type layout for synthetic Rule A / Rule B tests:
/// %1 void, %2 bool, %3 i32, %4 u32, %5 f32, %6 v2f32, %7 v4f32, %8 mat2x4 (2 cols of v4f32),
/// %9 u32(3), %10 arr = mat2x4[3], %11 inner = { u32, arr }, %12 outer = { f32, inner },
/// %13 runtime_arr = v4f32[], %14 ssbo = { runtime_arr }, %15 i16, %16 v2u32,
/// %17 fn_void
#[allow(clippy::too_many_arguments)]
fn build_ac_module(
    ac_op: u16,
    base_override_ty: Option<u32>,
    res_ptr_sc: u32,
    res_pointee_ty: u32,
    res_ty_override: Option<u32>,
    indices_kind: &[u32],
    use_ssbo: bool,
    truncate_operands: bool,
    use_spec_const_idx: bool,
    use_runtime_idx_for_struct: bool,
) -> Vec<u32> {
    let mut b = build_compute_preamble(&[CAP_INT16], 50, &[]);
    if use_ssbo {
        push_inst(&mut b, OP_DECORATE, &[13, DEC_ARRAY_STRIDE, 16]);
        push_inst(&mut b, OP_DECORATE, &[14, DEC_BUFFER_BLOCK]);
        push_inst(&mut b, OP_MEMBER_DECORATE, &[14, 0, DEC_OFFSET, 0]);
        push_inst(&mut b, OP_DECORATE, &[45, DEC_DESCRIPTOR_SET, 0]);
        push_inst(&mut b, OP_DECORATE, &[45, DEC_BINDING, 0]);
    }
    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_BOOL, &[2]);
    push_inst(&mut b, OP_TYPE_INT, &[3, 32, 1]); // i32 signed
    push_inst(&mut b, OP_TYPE_INT, &[4, 32, 0]); // u32 unsigned
    push_inst(&mut b, OP_TYPE_FLOAT, &[5, 32]); // f32
    push_inst(&mut b, OP_TYPE_VECTOR, &[6, 5, 2]); // v2f32
    push_inst(&mut b, OP_TYPE_VECTOR, &[7, 5, 4]); // v4f32
    push_inst(&mut b, OP_TYPE_MATRIX, &[8, 7, 2]); // mat2x4 (2 cols of v4f32)
    push_inst(&mut b, OP_CONSTANT, &[4, 9, 3]); // arr len = 3
    push_inst(&mut b, OP_TYPE_ARRAY, &[10, 8, 9]); // mat2x4[3]
    push_inst(&mut b, OP_TYPE_STRUCT, &[11, 4, 10]); // inner { u32, mat2x4[3] }
    push_inst(&mut b, OP_TYPE_STRUCT, &[12, 5, 11]); // outer { f32, inner }
    push_inst(&mut b, OP_TYPE_RUNTIME_ARRAY, &[13, 7]); // v4f32[]
    push_inst(&mut b, OP_TYPE_STRUCT, &[14, 13]); // ssbo { v4f32[] }
    push_inst(&mut b, OP_TYPE_INT, &[15, 16, 1]); // i16 signed
    push_inst(&mut b, OP_TYPE_VECTOR, &[16, 4, 2]); // v2u32
    push_inst(&mut b, OP_TYPE_FUNCTION, &[17, 1]);

    // Pointers
    push_inst(&mut b, OP_TYPE_POINTER, &[20, SC_FUNCTION, 12]); // Function* outer
    push_inst(&mut b, OP_TYPE_POINTER, &[21, SC_UNIFORM, 14]); // Uniform* ssbo (BufferBlock)
    push_inst(&mut b, OP_TYPE_POINTER, &[22, SC_FUNCTION, 3]); // Function* i32
    push_inst(&mut b, OP_TYPE_POINTER, &[23, SC_FUNCTION, 5]); // Function* f32
    push_inst(&mut b, OP_TYPE_POINTER, &[24, SC_PRIVATE, 12]); // Private* outer
    push_inst(&mut b, OP_TYPE_POINTER, &[25, res_ptr_sc, res_pointee_ty]); // result ptr type
    push_inst(&mut b, OP_TYPE_POINTER, &[26, SC_FUNCTION, 13]); // unused helper

    // Constants
    push_inst(&mut b, OP_CONSTANT, &[4, 30, 0]); // u32 0
    push_inst(&mut b, OP_CONSTANT, &[4, 31, 1]); // u32 1
    push_inst(&mut b, OP_CONSTANT, &[4, 32, 2]); // u32 2
    push_inst(&mut b, OP_CONSTANT, &[4, 33, 3]); // u32 3
    push_inst(&mut b, OP_CONSTANT, &[4, 34, 4]); // u32 4
    push_inst(&mut b, OP_CONSTANT, &[3, 35, (-1i32) as u32]); // i32 -1
    push_inst(&mut b, OP_CONSTANT, &[5, 36, 1.0f32.to_bits()]); // f32 1.0
    push_inst(&mut b, OP_CONSTANT_TRUE, &[2, 37]); // bool true
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[16, 38, 30, 31]); // v2u32(0, 1)
    push_inst(&mut b, OP_CONSTANT_NULL, &[4, 39]); // u32 null (0)
    push_inst(&mut b, OP_CONSTANT, &[15, 40, 1]); // i16 1
    if use_spec_const_idx {
        push_inst(&mut b, OP_SPEC_CONSTANT, &[4, 41, 1]); // spec u32 1
    } else {
        push_inst(&mut b, OP_CONSTANT, &[4, 41, 1]); // const u32 1
    }

    if use_ssbo {
        push_inst(&mut b, OP_VARIABLE, &[21, 45, SC_UNIFORM]);
    }

    // Function main
    push_inst(&mut b, OP_FUNCTION, &[1, 50, 0, 17]);
    push_inst(&mut b, OP_LABEL, &[51]);
    let base_var_ty = base_override_ty.unwrap_or(20);
    let base_id = if use_ssbo {
        45
    } else {
        push_inst(&mut b, OP_VARIABLE, &[base_var_ty, 52, SC_FUNCTION]);
        52
    };
    let rt_var_id = if use_runtime_idx_for_struct {
        push_inst(&mut b, OP_VARIABLE, &[22, 53, SC_FUNCTION]);
        push_inst(&mut b, OP_LOAD, &[3, 54, 53]);
        54
    } else {
        31
    };
    let _ = rt_var_id;

    let res_ty = res_ty_override.unwrap_or(25);
    if truncate_operands {
        push_inst(&mut b, ac_op, &[res_ty, 60]);
    } else {
        let mut ops = vec![res_ty, 60, base_id];
        for &k in indices_kind {
            ops.push(if k == 999 { 54 } else { k });
        }
        push_inst(&mut b, ac_op, &ops);
    }
    push_inst(&mut b, OP_RETURN, &[]);
    push_inst(&mut b, OP_FUNCTION_END, &[]);
    finalize_module(70, b)
}

#[test]
fn entry508_validator_access_chain_pos_and_neg() {
    // Positive 1: OpAccessChain nested struct -> struct -> array -> matrix -> vector -> scalar f32
    let ok_nested = build_ac_module(
        OP_ACCESS_CHAIN,
        None,
        SC_FUNCTION,
        5, // f32
        None,
        &[31, 31, 32, 31, 33], // outer[1] -> inner[1] -> arr[2] -> mat[1] -> vec[3]
        false,
        false,
        false,
        false,
    );
    validate_spirv(&ok_nested).expect("valid nested OpAccessChain should pass");

    // Positive 2: OpInBoundsAccessChain same deep walk with i16 index on array/matrix/vector
    let ok_inbounds = build_ac_module(
        OP_IN_BOUNDS_ACCESS_CHAIN,
        None,
        SC_FUNCTION,
        5,
        None,
        &[31, 31, 40, 40, 40], // i16 const 1 on array, matrix, vector
        false,
        false,
        false,
        false,
    );
    validate_spirv(&ok_inbounds).expect("valid nested OpInBoundsAccessChain should pass");

    // Positive 3: OpAccessChain with OpConstantNull (39) as struct index 0 -> f32
    let ok_null_idx = build_ac_module(
        OP_ACCESS_CHAIN,
        None,
        SC_FUNCTION,
        5,
        None,
        &[39],
        false,
        false,
        false,
        false,
    );
    validate_spirv(&ok_null_idx).expect("OpConstantNull struct index 0 should pass");

    // Positive 4: 0-index OpAccessChain preserves base pointee type (outer)
    let ok_zero_idx = build_ac_module(
        OP_ACCESS_CHAIN,
        None,
        SC_FUNCTION,
        12, // outer
        None,
        &[],
        false,
        false,
        false,
        false,
    );
    validate_spirv(&ok_zero_idx).expect("0-index OpAccessChain should pass");

    // Positive 5: runtime index into OpTypeRuntimeArray on Uniform BufferBlock SSBO
    let ok_rta = build_ac_module(
        OP_ACCESS_CHAIN,
        None,
        SC_UNIFORM,
        7, // v4f32
        None,
        &[30, 999], // ssbo.runtime_arr[runtime_i32]
        true,
        false,
        false,
        true,
    );
    validate_spirv(&ok_rta).expect("valid OpTypeRuntimeArray OpAccessChain should pass");

    // Negative cases
    let cases: Vec<(&str, Vec<u32>, &str)> = vec![
        (
            "storage class mismatch Function vs Private",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_PRIVATE,
                5,
                None,
                &[31, 31, 32, 31, 33],
                false,
                false,
                false,
                false,
            ),
            "storage class mismatch",
        ),
        (
            "storage class mismatch Uniform vs StorageBuffer",
            build_ac_module(
                OP_IN_BOUNDS_ACCESS_CHAIN,
                None,
                SC_STORAGE_BUFFER,
                7,
                None,
                &[30, 30],
                true,
                false,
                false,
                false,
            ),
            "storage class mismatch",
        ),
        (
            "non-pointer Result Type",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5,
                Some(5), // f32 instead of pointer
                &[30],
                false,
                false,
                false,
                false,
            ),
            "must be OpTypePointer",
        ),
        (
            "non-constant runtime struct index",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5,
                None,
                &[999],
                false,
                false,
                false,
                true,
            ),
            "must be a scalar integer OpConstant",
        ),
        (
            "OpSpecConstant struct index rejected",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                11,
                None,
                &[41],
                false,
                false,
                true,
                false,
            ),
            "must be a scalar integer OpConstant",
        ),
        (
            "OOB struct index == len",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5,
                None,
                &[32], // outer has 2 members (0, 1)
                false,
                false,
                false,
                false,
            ),
            "out of bounds for OpTypeStruct",
        ),
        (
            "negative struct index",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5,
                None,
                &[35], // -1
                false,
                false,
                false,
                false,
            ),
            "out of bounds for OpTypeStruct",
        ),
        (
            "OOB array index == len",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                8,
                None,
                &[31, 31, 33], // arr len 3, idx 3
                false,
                false,
                false,
                false,
            ),
            "out of bounds for OpTypeArray",
        ),
        (
            "negative array index",
            build_ac_module(
                OP_IN_BOUNDS_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                8,
                None,
                &[31, 31, 35], // -1
                false,
                false,
                false,
                false,
            ),
            "out of bounds for OpTypeArray",
        ),
        (
            "OOB matrix column index",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                7,
                None,
                &[31, 31, 30, 32], // mat2x4 has 2 cols, idx 2
                false,
                false,
                false,
                false,
            ),
            "out of bounds for OpTypeMatrix",
        ),
        (
            "OOB vector component index",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5,
                None,
                &[31, 31, 30, 30, 34], // v4f32 has 4 comps, idx 4
                false,
                false,
                false,
                false,
            ),
            "out of bounds for OpTypeVector",
        ),
        (
            "float index into OpTypeArray rejected",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                8,
                None,
                &[31, 31, 36], // f32 1.0
                false,
                false,
                false,
                false,
            ),
            "must have scalar OpTypeInt",
        ),
        (
            "bool index into OpTypeMatrix rejected",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                7,
                None,
                &[31, 31, 30, 37], // bool true
                false,
                false,
                false,
                false,
            ),
            "must have scalar OpTypeInt",
        ),
        (
            "vector index into OpTypeVector rejected",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5,
                None,
                &[31, 31, 30, 30, 38], // v2u32
                false,
                false,
                false,
                false,
            ),
            "must have scalar OpTypeInt",
        ),
        (
            "float index into OpTypeRuntimeArray rejected",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_UNIFORM,
                7,
                None,
                &[30, 36], // f32 1.0
                true,
                false,
                false,
                false,
            ),
            "must have scalar OpTypeInt",
        ),
        (
            "indexing scalar f32 rejected",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5,
                None,
                &[30, 30], // outer[0] is f32, then [0]
                false,
                false,
                false,
                false,
            ),
            "cannot index non-composite type",
        ),
        (
            "wrong result pointee type (f32 vs v4f32)",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5, // f32
                None,
                &[31, 31, 30, 30], // walks to v4f32 (7)
                false,
                false,
                false,
                false,
            ),
            "result pointee type mismatch",
        ),
        (
            "wrong result pointee type with 0 indices",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5, // f32 instead of outer (12)
                None,
                &[],
                false,
                false,
                false,
                false,
            ),
            "result pointee type mismatch",
        ),
        (
            "truncated operand count (< 3)",
            build_ac_module(
                OP_ACCESS_CHAIN,
                None,
                SC_FUNCTION,
                5,
                None,
                &[],
                false,
                true,
                false,
                false,
            ),
            "requires at least 3 operands",
        ),
    ];

    for (name, mod_words, needle) in cases {
        let err =
            validate_spirv(&mod_words).expect_err(&format!("expected failure for case: {name}"));
        assert!(
            err.to_string().contains(needle),
            "case [{name}] expected error containing {needle:?}, got: {err}"
        );
    }

    // Separate negative test: Base operand is not an OpTypePointer (FunctionParameter u32)
    let mut non_ptr = build_compute_preamble(&[], 50, &[]);
    push_inst(&mut non_ptr, OP_TYPE_VOID, &[1]);
    push_inst(&mut non_ptr, OP_TYPE_INT, &[2, 32, 0]);
    push_inst(&mut non_ptr, OP_TYPE_POINTER, &[3, SC_FUNCTION, 2]);
    push_inst(&mut non_ptr, OP_TYPE_FUNCTION, &[4, 1, 2]);
    push_inst(&mut non_ptr, OP_FUNCTION, &[1, 50, 0, 4]);
    push_inst(&mut non_ptr, OP_FUNCTION_PARAMETER, &[2, 51]);
    push_inst(&mut non_ptr, OP_LABEL, &[52]);
    push_inst(&mut non_ptr, OP_ACCESS_CHAIN, &[3, 53, 51]);
    push_inst(&mut non_ptr, OP_RETURN, &[]);
    push_inst(&mut non_ptr, OP_FUNCTION_END, &[]);
    let err = validate_spirv(&finalize_module(60, non_ptr))
        .expect_err("non-pointer Base in OpAccessChain must fail");
    assert!(
        err.to_string().contains("must be OpTypePointer"),
        "got: {err}"
    );
}

/// Shared module builder for `OpCompositeExtract` / `OpCompositeInsert`.
/// Types: %1 void, %2 u32, %3 f32, %4 v4f32, %5 mat2x4, %6 u32(3), %7 arr=mat2x4[3],
/// %8 inner={u32, arr}, %9 outer={f32, inner}, %10 runtime_arr=v4f32[], %11 fn_void
fn build_comp_module(
    is_insert: bool,
    res_ty: u32,
    comp_ty: u32,
    insert_obj_id: u32,
    indices: &[u32],
    truncate_operands: bool,
) -> Vec<u32> {
    let mut b = build_compute_preamble(&[], 50, &[]);
    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_INT, &[2, 32, 0]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[4, 3, 4]);
    push_inst(&mut b, OP_TYPE_MATRIX, &[5, 4, 2]); // 2 cols of v4f32
    push_inst(&mut b, OP_CONSTANT, &[2, 6, 3]);
    push_inst(&mut b, OP_TYPE_ARRAY, &[7, 5, 6]); // mat2x4[3]
    push_inst(&mut b, OP_TYPE_STRUCT, &[8, 2, 7]); // { u32, mat2x4[3] }
    push_inst(&mut b, OP_TYPE_STRUCT, &[9, 3, 8]); // { f32, inner }
    push_inst(&mut b, OP_TYPE_RUNTIME_ARRAY, &[10, 4]); // v4f32[]
    push_inst(&mut b, OP_TYPE_FUNCTION, &[11, 1]);

    // Constants of each composite/scalar type
    push_inst(&mut b, OP_CONSTANT_NULL, &[2, 20]); // u32
    push_inst(&mut b, OP_CONSTANT_NULL, &[3, 21]); // f32
    push_inst(&mut b, OP_CONSTANT_NULL, &[4, 22]); // v4f32
    push_inst(&mut b, OP_CONSTANT_NULL, &[5, 23]); // mat2x4
    push_inst(&mut b, OP_CONSTANT_NULL, &[7, 24]); // mat2x4[3]
    push_inst(&mut b, OP_CONSTANT_NULL, &[8, 25]); // inner
    push_inst(&mut b, OP_CONSTANT_NULL, &[9, 26]); // outer

    // SPIR-V forbids OpLoad of OpTypeRuntimeArray, so build a value via OpUndef for negative checks.
    push_inst(&mut b, 1 /* OpUndef */, &[10, 27]); // undef runtime_arr

    let comp_val = match comp_ty {
        2 => 20,
        3 => 21,
        4 => 22,
        5 => 23,
        7 => 24,
        8 => 25,
        9 => 26,
        10 => 27,
        _ => 26,
    };

    push_inst(&mut b, OP_FUNCTION, &[1, 50, 0, 11]);
    push_inst(&mut b, OP_LABEL, &[51]);
    if is_insert {
        if truncate_operands {
            push_inst(&mut b, OP_COMPOSITE_INSERT, &[res_ty, 60, insert_obj_id]);
        } else {
            let mut ops = vec![res_ty, 60, insert_obj_id, comp_val];
            ops.extend_from_slice(indices);
            push_inst(&mut b, OP_COMPOSITE_INSERT, &ops);
        }
    } else if truncate_operands {
        push_inst(&mut b, OP_COMPOSITE_EXTRACT, &[res_ty, 60]);
    } else {
        let mut ops = vec![res_ty, 60, comp_val];
        ops.extend_from_slice(indices);
        push_inst(&mut b, OP_COMPOSITE_EXTRACT, &ops);
    }
    push_inst(&mut b, OP_RETURN, &[]);
    push_inst(&mut b, OP_FUNCTION_END, &[]);
    finalize_module(70, b)
}

#[test]
fn entry508_validator_composite_extract_insert_pos_and_neg() {
    // Positive checks
    validate_spirv(&build_comp_module(false, 3, 9, 0, &[1, 1, 2, 1, 3], false))
        .expect("nested OpCompositeExtract -> f32 should pass");
    validate_spirv(&build_comp_module(false, 4, 9, 0, &[1, 1, 0, 0], false))
        .expect("nested OpCompositeExtract -> v4f32 should pass");
    validate_spirv(&build_comp_module(false, 9, 9, 0, &[], false))
        .expect("0-index OpCompositeExtract identity should pass");
    validate_spirv(&build_comp_module(true, 9, 9, 21, &[1, 1, 2, 1, 3], false))
        .expect("nested OpCompositeInsert f32 should pass");
    validate_spirv(&build_comp_module(true, 9, 9, 22, &[1, 1, 1, 0], false))
        .expect("nested OpCompositeInsert v4f32 column should pass");
    validate_spirv(&build_comp_module(true, 9, 9, 26, &[], false))
        .expect("0-index OpCompositeInsert identity should pass");

    let cases: Vec<(&str, Vec<u32>, &str)> = vec![
        (
            "extract OOB struct",
            build_comp_module(false, 3, 9, 0, &[2], false),
            "out of bounds for OpTypeStruct",
        ),
        (
            "extract OOB array",
            build_comp_module(false, 5, 9, 0, &[1, 1, 3], false),
            "out of bounds for OpTypeArray",
        ),
        (
            "extract OOB matrix",
            build_comp_module(false, 4, 9, 0, &[1, 1, 0, 2], false),
            "out of bounds for OpTypeMatrix",
        ),
        (
            "extract OOB vector",
            build_comp_module(false, 3, 9, 0, &[1, 1, 0, 0, 4], false),
            "out of bounds for OpTypeVector",
        ),
        (
            "extract scalar rejected",
            build_comp_module(false, 3, 9, 0, &[0, 0], false),
            "cannot index non-composite type",
        ),
        (
            "extract runtime array rejected",
            build_comp_module(false, 4, 10, 0, &[0], false),
            "cannot index non-composite type",
        ),
        (
            "extract wrong result type",
            build_comp_module(false, 2, 9, 0, &[1, 1, 0, 0, 0], false), // u32 vs f32
            "result type mismatch",
        ),
        (
            "extract truncated operands",
            build_comp_module(false, 3, 9, 0, &[], true),
            "requires at least 3 operands",
        ),
        (
            "insert OOB struct",
            build_comp_module(true, 9, 9, 21, &[2], false),
            "out of bounds for OpTypeStruct",
        ),
        (
            "insert OOB array",
            build_comp_module(true, 9, 9, 23, &[1, 1, 3], false),
            "out of bounds for OpTypeArray",
        ),
        (
            "insert OOB matrix",
            build_comp_module(true, 9, 9, 22, &[1, 1, 0, 2], false),
            "out of bounds for OpTypeMatrix",
        ),
        (
            "insert OOB vector",
            build_comp_module(true, 9, 9, 21, &[1, 1, 0, 0, 4], false),
            "out of bounds for OpTypeVector",
        ),
        (
            "insert scalar rejected",
            build_comp_module(true, 9, 9, 21, &[0, 0], false),
            "cannot index non-composite type",
        ),
        (
            "insert runtime array rejected",
            build_comp_module(true, 10, 10, 22, &[0], false),
            "cannot index non-composite type",
        ),
        (
            "insert wrong result type",
            build_comp_module(true, 8, 9, 21, &[1, 1, 2, 1, 3], false), // inner vs outer
            "result type mismatch",
        ),
        (
            "insert wrong object type",
            build_comp_module(true, 9, 9, 20, &[1, 1, 2, 1, 3], false), // u32 into f32 slot
            "object type mismatch",
        ),
        (
            "insert truncated operands",
            build_comp_module(true, 9, 9, 21, &[], true),
            "requires at least 4 operands",
        ),
    ];

    for (name, mod_words, needle) in cases {
        let err =
            validate_spirv(&mod_words).expect_err(&format!("expected failure for case: {name}"));
        assert!(
            err.to_string().contains(needle),
            "case [{name}] expected error containing {needle:?}, got: {err}"
        );
    }
}

#[test]
fn entry508_sm5_and_dx12u_nested_composite_parity() {
    let cs_src = r#"
struct InnerBlock {
    float4 weights[3];
    float2x4 xform;
    uint tag;
    uint3 pad;
};
struct OuterItem {
    InnerBlock inner;
    float4 bias[2];
};
cbuffer Params : register(b0) {
    OuterItem gCbItems[2];
    uint gItemIdx;
    uint gElemIdx;
    uint gColIdx;
    uint gCompIdx;
};
StructuredBuffer<OuterItem> gIn : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint i = (dtid.x + gItemIdx) & 3u;
    uint e = gElemIdx % 3u;
    uint c = gColIdx & 1u;
    uint k = gCompIdx & 3u;
    OuterItem item = gIn[i];
    OuterItem cbItem = gCbItems[dtid.x & 1u];
    float4 w = item.inner.weights[e] + cbItem.bias[c];
    float rowScalar = item.inner.xform[c][k];
    float4 res = w * rowScalar + float4((float)item.inner.tag, 0.0, 0.0, 1.0);
    gOut[dtid.x] = res;
}
"#;
    for (target, label) in [("cs_5_0", "e508_cs50"), ("cs_6_6", "e508_cs66")] {
        let spv = compile_hlsl(cs_src, "CSMain", target, label);
        let opt = check_spirv_and_double_opt(&spv, label);
        assert!(
            count_op(&opt, OP_ACCESS_CHAIN) >= 1,
            "{label} should emit OpAccessChain"
        );
    }

    let ps_src = r#"
struct Nest {
    float3x3 mat;
    float4 arr[2];
};
cbuffer PsCb : register(b0) {
    Nest gN[2];
    uint gSel;
    uint3 gPad;
};
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint s = gSel & 1u;
    float3 col = gN[s].mat[s];
    float4 a = gN[s].arr[s];
    return float4(col, 1.0) * 0.5 + a * 0.5 + pos * 0.001;
}
"#;
    for (target, label) in [("ps_5_0", "e508_ps50"), ("ps_6_6", "e508_ps66")] {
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
fn entry508_binary_dxil_extractval_insertval_raw_buffer() {
    // Synthetic LLVM 3.7 bitcode DXIL cs_6_0 loading from raw buffer SRV,
    // extracting components via extractvalue, modifying one lane via insertvalue,
    // and storing back via rawBufferStore.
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
    // 9: fn(i32, i8, i32, i32, i1) -> Handle (createHandle)
    // 10: fn(i32, Handle, i32, i32, i8, i32) -> ResRet.f32 (rawBufferLoad)
    // 11: fn(i32, Handle, i32, i32, float, float, float, float, i8, i32) -> void (rawBufferStore)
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

    for (fty, is_decl) in [
        (8u64, 0u64), // 0: main
        (9, 1),       // 1: dx.op.createHandle
        (10, 1),      // 2: dx.op.rawBufferLoad.f32
        (11, 1),      // 3: dx.op.rawBufferStore.f32
    ] {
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
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 11: SRV class 0
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 12: UAV class 1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xF)]); // 13: mask xyzw
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 14: false
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 15: 1.0f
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
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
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
    // 18: patched = insertvalue loaded(17), 1.0f(15), 3
    bw.write_unabbrev(4, FUNC_CODE_INST_INSERTVAL, &[rel(18, 17), rel(18, 15), 3]);
    // 19..22: extractvalue patched(18), 0..3
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(19, 18), 0]);
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(20, 18), 1]);
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(21, 18), 2]);
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(22, 18), 3]);
    // 23: uav = createHandle(7, UAV=12, 0=4, 0=4, false=14)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(23, 1),
            rel(23, 7),
            rel(23, 12),
            rel(23, 4),
            rel(23, 4),
            rel(23, 14),
        ],
    );
    // store(9, uav=23, idx=4, off=4, v0=19, v1=20, v2=21, v3=22, mask=13, align=10)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(24, 3),
            rel(24, 9),
            rel(24, 23),
            rel(24, 4),
            rel(24, 4),
            rel(24, 19),
            rel(24, 20),
            rel(24, 21),
            rel(24, 22),
            rel(24, 13),
            rel(24, 10),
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
        "e508_dxil_insertval_cs60",
        WaveTarget::Wave32,
        None,
        (1, 1, 1),
        None,
    )
    .expect("binary DXIL insertvalue/extractvalue cs_6_0 should compile cleanly");
    check_spirv_and_double_opt(&lowered.spirv.words, "e508_dxil_insertval_cs60");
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
    let pick_item = match rng.gen_range(4) {
        0 => "FuzzOuter item = gItems[gIdx & 3u];".to_owned(),
        1 => "FuzzOuter item = gCbItems[gIdx & 1u];".to_owned(),
        2 => "FuzzOuter item = gItems[(gIdx + gSubIdx) & 3u];".to_owned(),
        _ => "FuzzOuter item = gCbItems[0];".to_owned(),
    };
    let read_expr = match rng.gen_range(6) {
        0 => "float4 acc = item.inner.rows[gSubIdx % 3u] + item.bias[gCol & 1u];".to_owned(),
        1 => "float s = item.inner.m24[gCol & 1u][gComp & 3u]; float4 acc = float4(s, s, s, 1.0);".to_owned(),
        2 => "float3 c3 = item.inner.m33[gSubIdx % 3u]; float4 acc = float4(c3, (float)item.inner.tag);".to_owned(),
        3 => "float4 r0 = item.inner.rows[0]; r0[gComp & 3u] = (float)item.inner.tag; float4 acc = r0;".to_owned(),
        4 => "float4 acc = item.inner.m24[0] + item.inner.m24[1] + item.bias[0];".to_owned(),
        _ => "uint k = gSubIdx % 3u; float4 acc = item.inner.rows[k]; acc.w = item.inner.m33[k].x;".to_owned(),
    };
    let mut_step = match rng.gen_range(3) {
        0 => "if (gIdx > 0u) { item.inner.rows[gSubIdx % 3u] = acc; acc = item.inner.rows[gSubIdx % 3u]; }".to_owned(),
        1 => "for (uint j = 0u; j < 2u; j++) { acc += item.bias[j] * 0.25; }".to_owned(),
        _ => "acc += gItems[gIdx & 1u].inner.rows[gCol & 1u] * 0.125;".to_owned(),
    };
    format!("{pick_item}\n    {read_expr}\n    {mut_step}")
}

#[test]
fn entry508_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE508_2640_A1C5_B00D);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
struct FuzzInner {
    float4 rows[3];
    float2x4 m24;
    float3x3 m33;
    uint tag;
    uint3 pad;
};
struct FuzzOuter {
    FuzzInner inner;
    float4 bias[2];
};
cbuffer FuzzChainParams : register(b0) {
    FuzzOuter gCbItems[2];
    uint gIdx;
    uint gSubIdx;
    uint gCol;
    uint gComp;
};
StructuredBuffer<FuzzOuter> gItems : register(t0);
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
            let label = format!("e508_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
