//! Entry #502 integration tests:
//! 1. Strengthened `validate_spirv` type hygiene for `OpTypeVector`, `OpTypeMatrix`,
//!    `OpConstantComposite`, and `OpMatrixTimesVector` / `OpVectorTimesMatrix` /
//!    `OpMatrixTimesMatrix` (positive and negative tests).
//! 2. Non-square matrix `mul()` (`float2x3`, `float3x2`, `float3x4`, `float4x3`,
//!    `float2x4`, `float4x2`) plus `determinant`, `transpose`, `cross`, `reflect`,
//!    `refract`, `smoothstep`, `fmod`, `modf`, `frexp`, and `ldexp` parity across
//!    SM5 (`cs_5_0`/`ps_5_0`), DX12U (`cs_6_6`/`ps_6_6`/`ms_6_5`/`lib_6_5`), and
//!    binary DXIL (`cs_6_0`).
//! 3. 2,640 deterministic fuzz cases (528 per stage across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`: pre-opt valid, post-opt valid,
//!    double-opt idempotent, 0 panics).

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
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
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_TRANSPOSE: u16 = 84;
const OP_F_REM: u16 = 140;
const OP_F_MOD: u16 = 141;
const OP_VECTOR_TIMES_MATRIX: u16 = 144;
const OP_MATRIX_TIMES_VECTOR: u16 = 145;
const OP_MATRIX_TIMES_MATRIX: u16 = 146;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// GLSL.std.450 instruction numbers
const GLSL_TRUNC: u32 = 3;
const GLSL_DETERMINANT: u32 = 33;
const GLSL_SMOOTH_STEP: u32 = 49;
const GLSL_FREXP_STRUCT: u32 = 52;
const GLSL_LDEXP: u32 = 53;
const GLSL_CROSS: u32 = 68;
const GLSL_REFLECT: u32 = 71;
const GLSL_REFRACT: u32 = 72;

// Capabilities & execution models/modes
const CAP_SHADER: u32 = 1;
const CAP_VECTOR16: u32 = 7;
const CAP_FLOAT16: u32 = 9;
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
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_CALL: u32 = 34;

const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_ROUND_Z: u32 = 29;
const DXOP_DOT3: u32 = 55;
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

fn count_glsl(words: &[u32], glsl_op: u32) -> usize {
    let mut ext_id = None;
    let glsl_name = encode_str("GLSL.std.450");
    let mut count = 0usize;
    for (op, ops) in iter_insts(words) {
        if op == OP_EXT_INST_IMPORT && ops.len() >= 2 && ops[1..] == glsl_name[..] {
            ext_id = Some(ops[0]);
        } else if op == OP_EXT_INST && ops.len() >= 4 && Some(ops[2]) == ext_id && ops[3] == glsl_op
        {
            count += 1;
        }
    }
    count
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

fn build_header(caps: &[u32], fn_ty_id: u32, main_id: u32) -> Vec<u32> {
    let mut b = Vec::new();
    for &cap in caps {
        push_inst(&mut b, OP_CAPABILITY, &[cap]);
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_id];
    ep.extend(encode_str("main"));
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    let _ = fn_ty_id;
    b
}

#[test]
fn entry502_validator_op_type_vector_pos_and_neg() {
    // Positive: bool/int/float vec2..=vec4.
    {
        let mut b = build_header(&[CAP_SHADER], 10, 11);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_BOOL, &[2]);
        push_inst(&mut b, OP_TYPE_INT, &[3, 32, 0]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[4, 32]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[5, 2, 2]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[6, 3, 3]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[7, 4, 4]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(13, b);
        validate_spirv(&mod_w).expect("valid scalar vectors 2..=4 should pass");
    }

    // Positive: width 8 and 16 with Vector16 capability.
    {
        let mut b = build_header(&[CAP_SHADER, CAP_VECTOR16], 10, 11);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_INT, &[2, 32, 0]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[3, 2, 8]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[4, 2, 16]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(13, b);
        validate_spirv(&mod_w).expect("width 8/16 with Vector16 cap should pass");
    }

    // Negative cases.
    type NegCase<'a> = (&'a str, &'a [u32], Vec<(u16, Vec<u32>)>, &'a str);
    let neg_cases: Vec<NegCase<'_>> = vec![
        (
            "non_scalar_void_comp",
            &[CAP_SHADER],
            vec![(OP_TYPE_VECTOR, vec![5, 1, 3])],
            "must be a scalar type",
        ),
        (
            "non_scalar_vec_comp",
            &[CAP_SHADER],
            vec![
                (OP_TYPE_VECTOR, vec![5, 4, 2]),
                (OP_TYPE_VECTOR, vec![6, 5, 2]),
            ],
            "must be a scalar type",
        ),
        (
            "non_scalar_struct_comp",
            &[CAP_SHADER],
            vec![
                (OP_TYPE_STRUCT, vec![5, 4]),
                (OP_TYPE_VECTOR, vec![6, 5, 2]),
            ],
            "must be a scalar type",
        ),
        (
            "width_1",
            &[CAP_SHADER],
            vec![(OP_TYPE_VECTOR, vec![5, 4, 1])],
            "component count 1",
        ),
        (
            "width_5",
            &[CAP_SHADER],
            vec![(OP_TYPE_VECTOR, vec![5, 4, 5])],
            "component count 5",
        ),
        (
            "width_8_no_cap",
            &[CAP_SHADER],
            vec![(OP_TYPE_VECTOR, vec![5, 4, 8])],
            "component count 8",
        ),
        (
            "width_16_no_cap",
            &[CAP_SHADER],
            vec![(OP_TYPE_VECTOR, vec![5, 4, 16])],
            "component count 16",
        ),
        (
            "width_32_with_vector16",
            &[CAP_SHADER, CAP_VECTOR16],
            vec![(OP_TYPE_VECTOR, vec![5, 4, 32])],
            "component count 32",
        ),
        (
            "bad_operand_count",
            &[CAP_SHADER],
            vec![(OP_TYPE_VECTOR, vec![5, 4])],
            "requires exactly 3 operands",
        ),
    ];

    for (label, caps, extra, needle) in neg_cases {
        let mut b = build_header(caps, 10, 11);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_BOOL, &[2]);
        push_inst(&mut b, OP_TYPE_INT, &[3, 32, 0]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[4, 32]);
        for (op, ops) in extra {
            push_inst(&mut b, op, &ops);
        }
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(13, b);
        let err = validate_spirv(&mod_w)
            .expect_err(&format!("{label}: expected validation failure"))
            .to_string();
        assert!(
            err.contains(needle),
            "{label}: expected `{needle}` in `{err}`"
        );
    }
}

#[test]
fn entry502_validator_op_type_matrix_pos_and_neg() {
    // Positive: non-square float matrices 2x3, 3x2, 3x4, 4x3, 2x4, 4x2 + f16 2x3.
    {
        let mut b = build_header(&[CAP_SHADER, CAP_FLOAT16], 20, 21);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[2, 32]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 16]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[4, 2, 2]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[5, 2, 3]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[6, 2, 4]);
        push_inst(&mut b, OP_TYPE_VECTOR, &[7, 3, 2]);
        push_inst(&mut b, OP_TYPE_MATRIX, &[8, 4, 3]); // 2x3
        push_inst(&mut b, OP_TYPE_MATRIX, &[9, 5, 2]); // 3x2
        push_inst(&mut b, OP_TYPE_MATRIX, &[10, 5, 4]); // 3x4
        push_inst(&mut b, OP_TYPE_MATRIX, &[11, 6, 3]); // 4x3
        push_inst(&mut b, OP_TYPE_MATRIX, &[12, 4, 4]); // 2x4
        push_inst(&mut b, OP_TYPE_MATRIX, &[13, 6, 2]); // 4x2
        push_inst(&mut b, OP_TYPE_MATRIX, &[14, 7, 3]); // f16 2x3
        push_inst(&mut b, OP_TYPE_FUNCTION, &[20, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 21, 0, 20]);
        push_inst(&mut b, OP_LABEL, &[22]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(23, b);
        validate_spirv(&mod_w).expect("valid float matrices should pass");
    }

    type MatNegCase<'a> = (&'a str, Vec<(u16, Vec<u32>)>, &'a str);
    let neg_cases: Vec<MatNegCase<'_>> = vec![
        (
            "non_vector_column",
            vec![(OP_TYPE_MATRIX, vec![8, 2, 3])],
            "must be an OpTypeVector of OpTypeFloat",
        ),
        (
            "int_vector_column",
            vec![
                (OP_TYPE_VECTOR, vec![7, 3, 3]),
                (OP_TYPE_MATRIX, vec![8, 7, 3]),
            ],
            "must be OpTypeFloat",
        ),
        (
            "bool_vector_column",
            vec![
                (OP_TYPE_VECTOR, vec![7, 4, 2]),
                (OP_TYPE_MATRIX, vec![8, 7, 2]),
            ],
            "must be OpTypeFloat",
        ),
        (
            "col_count_1",
            vec![
                (OP_TYPE_VECTOR, vec![7, 2, 3]),
                (OP_TYPE_MATRIX, vec![8, 7, 1]),
            ],
            "column count 1",
        ),
        (
            "col_count_5",
            vec![
                (OP_TYPE_VECTOR, vec![7, 2, 3]),
                (OP_TYPE_MATRIX, vec![8, 7, 5]),
            ],
            "column count 5",
        ),
        (
            "bad_operand_count",
            vec![
                (OP_TYPE_VECTOR, vec![7, 2, 3]),
                (OP_TYPE_MATRIX, vec![8, 7]),
            ],
            "requires exactly 3 operands",
        ),
    ];

    for (label, extra, needle) in neg_cases {
        let mut b = build_header(&[CAP_SHADER], 20, 21);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[2, 32]);
        push_inst(&mut b, OP_TYPE_INT, &[3, 32, 1]);
        push_inst(&mut b, OP_TYPE_BOOL, &[4]);
        for (op, ops) in extra {
            push_inst(&mut b, op, &ops);
        }
        push_inst(&mut b, OP_TYPE_FUNCTION, &[20, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 21, 0, 20]);
        push_inst(&mut b, OP_LABEL, &[22]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(23, b);
        let err = validate_spirv(&mod_w)
            .expect_err(&format!("{label}: expected validation failure"))
            .to_string();
        assert!(
            err.contains(needle),
            "{label}: expected `{needle}` in `{err}`"
        );
    }
}

#[test]
fn entry502_validator_op_constant_composite_pos_and_neg() {
    // Helper building base types & scalar constants.
    let base_types = |b: &mut Vec<u32>| {
        push_inst(b, OP_TYPE_VOID, &[1]);
        push_inst(b, OP_TYPE_FLOAT, &[2, 32]);
        push_inst(b, OP_TYPE_INT, &[3, 32, 0]);
        push_inst(b, OP_TYPE_BOOL, &[4]);
        push_inst(b, OP_TYPE_VECTOR, &[5, 2, 2]); // v2f32
        push_inst(b, OP_TYPE_VECTOR, &[6, 2, 3]); // v3f32
        push_inst(b, OP_TYPE_MATRIX, &[7, 5, 3]); // mat 2x3 (3 cols of v2f32)
        push_inst(b, OP_TYPE_STRUCT, &[8, 2, 3]); // { f32, u32 }
        push_inst(b, OP_CONSTANT, &[2, 10, 1.0f32.to_bits()]); // f32 1.0
        push_inst(b, OP_CONSTANT, &[3, 11, 2]); // u32 2
        push_inst(b, OP_CONSTANT_TRUE, &[4, 12]); // bool true
        push_inst(b, OP_TYPE_ARRAY, &[9, 2, 11]); // [2 x f32]
        push_inst(b, OP_CONSTANT_COMPOSITE, &[5, 13, 10, 10]); // v2f32
    };

    // Positive: vector, matrix, struct, array OpConstantComposite.
    {
        let mut b = build_header(&[CAP_SHADER], 30, 31);
        base_types(&mut b);
        push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[6, 14, 10, 10, 10]); // v3f32
        push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[7, 15, 13, 13, 13]); // mat2x3
        push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[8, 16, 10, 11]); // struct
        push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[9, 17, 10, 10]); // array
        push_inst(&mut b, OP_TYPE_FUNCTION, &[30, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 31, 0, 30]);
        push_inst(&mut b, OP_LABEL, &[32]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(33, b);
        validate_spirv(&mod_w).expect("valid OpConstantComposite module should pass");
    }

    let neg_cases: Vec<(&str, Vec<u32>, &str)> = vec![
        (
            "non_composite_result",
            vec![2, 14, 10],
            "must be a composite type",
        ),
        (
            "vec_count_mismatch",
            vec![6, 14, 10, 10],
            "constituent count 2",
        ),
        (
            "vec_subvec_constituent",
            vec![6, 14, 13, 10],
            "constituent count 2",
        ),
        (
            "vec_elem_type_mismatch",
            vec![6, 14, 10, 11, 10],
            "does not match OpTypeVector element type",
        ),
        (
            "mat_col_count_mismatch",
            vec![7, 14, 13, 13],
            "column count 3",
        ),
        (
            "mat_col_type_mismatch",
            vec![7, 14, 13, 10, 13],
            "does not match OpTypeMatrix column type",
        ),
        ("struct_count_mismatch", vec![8, 14, 10], "member count 2"),
        (
            "struct_member_type_mismatch",
            vec![8, 14, 10, 12],
            "member[1] type",
        ),
        ("array_count_mismatch", vec![9, 14, 10], "length 2"),
        (
            "array_elem_type_mismatch",
            vec![9, 14, 10, 11],
            "does not match OpTypeArray element type",
        ),
    ];

    for (label, ops, needle) in neg_cases {
        let mut b = build_header(&[CAP_SHADER], 30, 31);
        base_types(&mut b);
        push_inst(&mut b, OP_CONSTANT_COMPOSITE, &ops);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[30, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 31, 0, 30]);
        push_inst(&mut b, OP_LABEL, &[32]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(33, b);
        let err = validate_spirv(&mod_w)
            .expect_err(&format!("{label}: expected validation failure"))
            .to_string();
        assert!(
            err.contains(needle),
            "{label}: expected `{needle}` in `{err}`"
        );
    }
}

#[test]
fn entry502_validator_matrix_times_ops_pos_and_neg() {
    let base_types = |b: &mut Vec<u32>| {
        push_inst(b, OP_TYPE_VOID, &[1]);
        push_inst(b, OP_TYPE_FLOAT, &[2, 32]);
        push_inst(b, OP_TYPE_FLOAT, &[3, 16]);
        push_inst(b, OP_TYPE_VECTOR, &[4, 2, 2]); // fvec2
        push_inst(b, OP_TYPE_VECTOR, &[5, 2, 3]); // fvec3
        push_inst(b, OP_TYPE_VECTOR, &[6, 2, 4]); // fvec4
        push_inst(b, OP_TYPE_VECTOR, &[7, 3, 2]); // hvec2
        push_inst(b, OP_TYPE_MATRIX, &[8, 4, 3]); // f2x3 (3 cols of fvec2)
        push_inst(b, OP_TYPE_MATRIX, &[9, 5, 4]); // f3x4 (4 cols of fvec3)
        push_inst(b, OP_TYPE_MATRIX, &[10, 4, 4]); // f2x4 (4 cols of fvec2)
        push_inst(b, OP_TYPE_MATRIX, &[11, 5, 2]); // f3x2 (2 cols of fvec3)
        push_inst(b, OP_TYPE_MATRIX, &[12, 7, 3]); // h2x3
        push_inst(b, OP_CONSTANT, &[2, 13, 1.0f32.to_bits()]);
        push_inst(b, OP_CONSTANT_COMPOSITE, &[4, 14, 13, 13]); // v2
        push_inst(b, OP_CONSTANT_COMPOSITE, &[5, 15, 13, 13, 13]); // v3
        push_inst(b, OP_CONSTANT_COMPOSITE, &[8, 16, 14, 14, 14]); // m2x3
        push_inst(b, OP_CONSTANT_COMPOSITE, &[9, 17, 15, 15, 15, 15]); // m3x4
        push_inst(b, OP_CONSTANT_COMPOSITE, &[11, 18, 15, 15]); // m3x2
    };

    // Positive: M*v, v*M, M*M on non-square float matrices.
    {
        let mut b = build_header(&[CAP_SHADER, CAP_FLOAT16], 30, 31);
        base_types(&mut b);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[30, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 31, 0, 30]);
        push_inst(&mut b, OP_LABEL, &[32]);
        push_inst(&mut b, OP_MATRIX_TIMES_VECTOR, &[4, 33, 16, 15]); // (2x3)*v3 -> v2
        push_inst(&mut b, OP_VECTOR_TIMES_MATRIX, &[5, 34, 14, 16]); // v2*(2x3) -> v3
        push_inst(&mut b, OP_MATRIX_TIMES_MATRIX, &[10, 35, 16, 17]); // (2x3)*(3x4) -> (2x4)
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(40, b);
        validate_spirv(&mod_w).expect("valid non-square matrix mul ops should pass");
    }

    let neg_cases: Vec<(&str, u16, Vec<u32>, &str)> = vec![
        (
            "mv_bad_vec_len",
            OP_MATRIX_TIMES_VECTOR,
            vec![4, 33, 16, 14],
            "dimension mismatch",
        ),
        (
            "mv_bad_res_len",
            OP_MATRIX_TIMES_VECTOR,
            vec![5, 33, 16, 15],
            "dimension mismatch",
        ),
        (
            "mv_lhs_not_mat",
            OP_MATRIX_TIMES_VECTOR,
            vec![4, 33, 14, 15],
            "must be a float OpTypeMatrix",
        ),
        (
            "vm_bad_vec_len",
            OP_VECTOR_TIMES_MATRIX,
            vec![5, 33, 15, 16],
            "dimension mismatch",
        ),
        (
            "vm_bad_res_len",
            OP_VECTOR_TIMES_MATRIX,
            vec![4, 33, 14, 16],
            "dimension mismatch",
        ),
        (
            "vm_rhs_not_mat",
            OP_VECTOR_TIMES_MATRIX,
            vec![5, 33, 14, 15],
            "must be a float OpTypeMatrix",
        ),
        (
            "mm_bad_inner",
            OP_MATRIX_TIMES_MATRIX,
            vec![10, 33, 16, 18],
            "dimension mismatch",
        ),
        (
            "mm_bad_res",
            OP_MATRIX_TIMES_MATRIX,
            vec![9, 33, 16, 17],
            "dimension mismatch",
        ),
        (
            "mm_comp_mismatch",
            OP_MATRIX_TIMES_MATRIX,
            vec![12, 33, 16, 17],
            "component type mismatch",
        ),
        (
            "mm_bad_opcount",
            OP_MATRIX_TIMES_MATRIX,
            vec![10, 33, 16],
            "requires exactly 4 operands",
        ),
    ];

    for (label, op, ops, needle) in neg_cases {
        let mut b = build_header(&[CAP_SHADER, CAP_FLOAT16], 30, 31);
        base_types(&mut b);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[30, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 31, 0, 30]);
        push_inst(&mut b, OP_LABEL, &[32]);
        push_inst(&mut b, op, &ops);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let mod_w = finalize_module(40, b);
        let err = validate_spirv(&mod_w)
            .expect_err(&format!("{label}: expected validation failure"))
            .to_string();
        assert!(
            err.contains(needle),
            "{label}: expected `{needle}` in `{err}`"
        );
    }
}

#[test]
fn entry502_sm5_and_dx12u_nonsquare_mul_and_math_intrinsics_parity() {
    let decls = r#"
cbuffer Mats : register(b0) {
    float2x3 gM23;
    float3x2 gM32;
    float3x4 gM34;
    float4x3 gM43;
    float2x4 gM24;
    float4x2 gM42;
    float2x2 gM22;
    float3x3 gM33;
    float4x4 gM44;
    int2x3 gI23;
    int2x2 gI22;
    float2 gV2;
    float3 gV3;
    float4 gV4;
};
RWStructuredBuffer<float4> gOut : register(u0);
"#;
    let body = r#"
    float2x2 p22 = mul(gM23, gM32);
    float3x3 p33 = mul(gM34, gM43);
    float2x4 p24 = mul(gM23, gM34);
    float4x2 p42 = mul(gM43, gM32);
    float3x2 p32 = mul(gM34, gM42);
    float4x3 p43 = mul(gM42, gM23);
    float2 mv2 = mul(gM23, gV3);
    float3 vm3 = mul(gV2, gM23);
    float3 mv3 = mul(gM34, gV4);
    float4 vm4 = mul(gV3, gM34);
    float3x2 t32 = transpose(gM23);
    float2x3 t23 = transpose(gM32);
    float4x3 t43 = transpose(gM34);
    float3x4 t34 = transpose(gM43);
    float4x2 t42 = transpose(gM24);
    float2x4 t24 = transpose(gM42);
    int3x2 it32 = transpose(gI23);

    float dets = determinant(p22) + determinant(p33) + determinant(gM44)
        + determinant(gM22) + determinant(gM33) + determinant(gI22);
    float3 c3 = cross(gV3, vm3);
    float3 rf = reflect(gV3, normalize(c3 + float3(0.0, 0.0, 1.0)));
    float3 rr = refract(normalize(gV3), normalize(rf + float3(0.0, 1.0, 0.0)), 0.75);
    float3 sm = smoothstep(float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), gV3.x);
    float3 fm = fmod(rr, float3(0.5, 0.75, 1.25));
    float3 ip;
    float3 mf = modf(fm + gV3, ip);
    float3 fe_exp;
    float3 fr = frexp(mf + 1.5, fe_exp);
    float3 ld = ldexp(fr, fe_exp);

    float s0 = p24[0][3] + p42[3][1] + p32[2][1] + p43[3][2] + mv2.x + vm3.z + mv3.y + vm4.w;
    float s1 = t32[2][1] + t23[1][2] + t43[3][2] + t34[2][3] + t42[3][1] + t24[1][3] + (float)it32[2][1];
    float s2 = sm.x + ip.y + mf.z + ld.x + fm.y;
    outv = float4(s0, s1, dets, s2);
"#;

    // SM5 parity (`cs_5_0`, `ps_5_0`).
    for target in ["cs_5_0", "ps_5_0"] {
        let (entry, src) = if target == "cs_5_0" {
            (
                "CSMain",
                format!(
                    "{decls}\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    float4 outv;\n{body}\n    gOut[dtid.x] = outv;\n}}\n"
                ),
            )
        } else {
            (
                "PSMain",
                format!(
                    "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    float4 outv;\n{body}\n    return outv + pos * 0.001;\n}}\n"
                ),
            )
        };
        let spv = compile_hlsl(&src, entry, target, &format!("e502_{target}.hlsl"));
        check_spirv_and_double_opt(&spv, &format!("e502_{target}"));
    }

    // DX12U parity (`cs_6_6`, `ps_6_6`, `ms_6_5`, `lib_6_5`).
    for target in ["cs_6_6", "ps_6_6", "ms_6_5", "lib_6_5"] {
        let (entry, src) = match target {
            "cs_6_6" => (
                "CSMain",
                format!(
                    "{decls}\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    float4 outv;\n{body}\n    gOut[dtid.x] = outv;\n}}\n"
                ),
            ),
            "ps_6_6" => (
                "PSMain",
                format!(
                    "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    float4 outv;\n{body}\n    return outv + pos * 0.001;\n}}\n"
                ),
            ),
            "ms_6_5" => (
                "MSMain",
                format!(
                    "{decls}\nstruct MV {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(3, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MV v[3], out indices uint3 t[1]) {{\n    SetMeshOutputCounts(3, 1);\n    float4 outv;\n{body}\n    v[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);\n    v[gtid].col = outv;\n    if (gtid == 0u) {{ t[0] = uint3(0u, 1u, 2u); }}\n}}\n"
                ),
            ),
            _ => (
                "RayGenMain",
                format!(
                    "{decls}\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    float4 outv;\n{body}\n    gOut[DispatchRaysIndex().x] = outv;\n}}\n"
                ),
            ),
        };
        let spv = compile_hlsl(&src, entry, target, &format!("e502_{target}.hlsl"));
        if matches!(target, "ms_6_5" | "lib_6_5") {
            assert!(
                count_op(&spv, OP_MATRIX_TIMES_MATRIX) >= 6,
                "[{target}] missing Mat*Mat ops"
            );
            assert!(
                count_op(&spv, OP_MATRIX_TIMES_VECTOR) >= 2,
                "[{target}] missing Mat*Vec ops"
            );
            assert!(
                count_op(&spv, OP_VECTOR_TIMES_MATRIX) >= 2,
                "[{target}] missing Vec*Mat ops"
            );
            assert!(
                count_op(&spv, OP_TRANSPOSE) >= 6,
                "[{target}] missing OpTranspose ops"
            );
            assert!(
                count_op(&spv, OP_F_REM) >= 1,
                "[{target}] fmod must emit OpFRem"
            );
            assert_eq!(
                count_op(&spv, OP_F_MOD),
                0,
                "[{target}] fmod must not emit OpFMod"
            );
            assert!(
                count_glsl(&spv, GLSL_DETERMINANT) >= 6,
                "[{target}] missing determinant ops"
            );
            assert!(
                count_glsl(&spv, GLSL_CROSS) >= 1,
                "[{target}] missing cross"
            );
            assert!(
                count_glsl(&spv, GLSL_REFLECT) >= 1,
                "[{target}] missing reflect"
            );
            assert!(
                count_glsl(&spv, GLSL_REFRACT) >= 1,
                "[{target}] missing refract"
            );
            assert!(
                count_glsl(&spv, GLSL_SMOOTH_STEP) >= 1,
                "[{target}] missing smoothstep"
            );
            assert!(
                count_glsl(&spv, GLSL_TRUNC) >= 1,
                "[{target}] missing trunc for modf"
            );
            assert!(
                count_glsl(&spv, GLSL_FREXP_STRUCT) >= 1,
                "[{target}] missing frexp"
            );
            assert!(
                count_glsl(&spv, GLSL_LDEXP) >= 1,
                "[{target}] missing ldexp"
            );
        }
        check_spirv_and_double_opt(&spv, &format!("e502_{target}"));
    }

    // Negative check: mismatched matrix*vector dimensions must fail cleanly with X3017.
    let bad_mv = format!(
        "{decls}\n[numthreads(1,1,1)]\nvoid CSMain() {{ float2 v = mul(gM23, gV2); gOut[0] = float4(v, 0.0, 0.0); }}\n"
    );
    let err = compile_hlsl_to_spirv(
        &bad_mv,
        &HlslCompileOptions {
            source_name: "bad_mv.hlsl",
            entry_point: "CSMain",
            target: "cs_6_6",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("expected dimension mismatch error on mul(float2x3, float2)")
    .to_string();
    assert!(err.contains("X3017"), "unexpected error: {err}");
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
fn entry502_binary_dxil_frem_dot3_round_z_and_store() {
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
    // 7: fn() void
    // 8: fn(i32, i8, i32, i32, i1) -> Handle (createHandle)
    // 9: fn(i32, float, float, float, float, float, float) -> float (dot3)
    // 10: fn(i32, float) -> float (unary.f32)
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
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 8
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 1, 1, 1, 1, 1]); // 9
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1]); // 10
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 1, 1, 1, 1, 4, 2]); // 11
    bw.end_subblock(4, tb);

    for (fty, is_decl) in [
        (7u64, 0u64), // 0: main
        (8, 1),       // 1: dx.op.createHandle
        (9, 1),       // 2: dx.op.dot3.f32
        (10, 1),      // 3: dx.op.unary.f32
        (11, 1),      // 4: dx.op.rawBufferStore.f32
    ] {
        bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
    }

    // Constants starting at value ID 5
    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    for &v in &[
        0u64,
        11,
        u64::from(DXOP_CREATE_HANDLE),
        u64::from(DXOP_DOT3),
        u64::from(DXOP_ROUND_Z),
        u64::from(DXOP_RAW_BUFFER_STORE),
    ] {
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
    }
    // 5=0, 6=11(RawBuf), 7=CH, 8=DOT3, 9=RZ, 10=RBS
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 11: UAV
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xF)]); // 12: mask xyzw
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 13: false
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.25f32.to_bits())]); // 14
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.5f32.to_bits())]); // 15
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(3.75f32.to_bits())]); // 16
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.75f32.to_bits())]); // 17
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.dot3.f32"),
        (3, "dx.op.unary.f32"),
        (4, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_val(&mut bw, 4, 2, 5); // 0: i32 0
    md_val(&mut bw, 4, 2, 6); // 1: i32 11
    md_str(&mut bw, 4, "u0"); // 2
    md_node(&mut bw, 4, &[1, 0, 3, 1, 1, 1, 1, 1, 2, 1, 0]); // 3: u0 RawBuffer
    md_node(&mut bw, 4, &[4]); // 4: uav list
    md_node(&mut bw, 4, &[0, 5, 0, 0]); // 5: resources
    md_named(&mut bw, 4, "dx.resources", &[6]);
    md_str(&mut bw, 4, "cs"); // 6
    md_val(&mut bw, 4, 2, 5); // 7
    md_node(&mut bw, 4, &[7, 8, 8]); // 8: cs_6_0
    md_named(&mut bw, 4, "dx.shaderModel", &[9]);
    md_str(&mut bw, 4, "main"); // 9
    md_val(&mut bw, 4, 7, 0); // 10
    md_node(&mut bw, 4, &[11, 10, 0, 0, 0]); // 11
    md_named(&mut bw, 4, "dx.entryPoints", &[12]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    // Value IDs in fn start at 18:
    // 18: h = createHandle(57, UAV, 0, 0, false)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(18, 1),
            rel(18, 7),
            rel(18, 11),
            rel(18, 5),
            rel(18, 5),
            rel(18, 13),
        ],
    );
    // 19: d = dot3(55, 1.25, 2.5, 3.75, 0.75, 1.25, 2.5)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(19, 2),
            rel(19, 8),
            rel(19, 14),
            rel(19, 15),
            rel(19, 16),
            rel(19, 17),
            rel(19, 14),
            rel(19, 15),
        ],
    );
    // 20: ip = round_z(29, d)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(20, 3), rel(20, 9), rel(20, 19)],
    );
    // 21: r = frem d, 0.75  (LLVM binop code 6)
    bw.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(21, 19), rel(21, 17), 6]);
    // store(h, 0, 0, d, ip, r, d, 0xF, 4)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(22, 4),
            rel(22, 10),
            rel(22, 18),
            rel(22, 5),
            rel(22, 5),
            rel(22, 19),
            rel(22, 20),
            rel(22, 21),
            rel(22, 19),
            rel(22, 12),
            rel(22, 5),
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
        "e502_dxil_cs60",
        WaveTarget::Wave32,
        None,
        (1, 1, 1),
        None,
    )
    .expect("binary DXIL cs_6_0 should compile cleanly");
    assert!(
        count_op(&lowered.spirv.words, OP_F_REM) >= 1,
        "DXIL frem must emit OpFRem"
    );
    assert!(
        count_glsl(&lowered.spirv.words, GLSL_TRUNC) >= 1,
        "DXIL round_z must emit Trunc"
    );
    check_spirv_and_double_opt(&lowered.spirv.words, "e502_dxil_cs60");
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
    let mat_stmt = match rng.gen_range(6) {
        0 => "float2x4 p = mul(gM23, gM34); float2 mv = mul(gM23, gV3); float3 vm = mul(gV2, gM23); float ms = p[1][3] + mv.x + vm.z;".to_owned(),
        1 => "float4x2 p = mul(gM43, gM32); float3x2 t = transpose(gM23); float ms = p[3][1] + t[2][0] + determinant(mul(gM23, gM32));".to_owned(),
        2 => "float3x2 p = mul(gM34, gM42); float2x3 t = transpose(gM32); float ms = p[2][1] + t[1][2] + determinant(mul(gM34, gM43));".to_owned(),
        3 => "float4x3 p = mul(gM42, gM23); float4x3 t = transpose(gM34); float ms = p[3][2] + t[3][2] + determinant(gM33);".to_owned(),
        4 => "float2x2 p = mul(gM24, gM42); int3x2 it = transpose(gI23); float ms = determinant(p) + determinant(gI22) + (float)it[2][1];".to_owned(),
        _ => "float3 mv = mul(gM34, gV4); float4 vm = mul(gV3, gM34); float ms = mv.y + vm.w + determinant(gM44);".to_owned(),
    };
    let math_stmt = match rng.gen_range(6) {
        0 => "float3 c = cross(gV3, float3(0.25, 0.5, 1.0)); float3 m3 = reflect(gV3, normalize(c + float3(0.0, 0.0, 1.0)));".to_owned(),
        1 => "float3 m3 = refract(normalize(gV3), float3(0.0, 1.0, 0.0), 0.66);".to_owned(),
        2 => "float3 m3 = smoothstep(float3(0.0, 0.1, 0.2), float3(1.0, 1.1, 1.2), gV3.x);".to_owned(),
        3 => "float3 m3 = fmod(gV3 + float3(0.5, -1.5, 2.5), float3(0.7, 1.1, 1.3));".to_owned(),
        4 => "float3 ip; float3 mf = modf(gV3 * 1.75, ip); float3 m3 = mf + ip * 0.25;".to_owned(),
        _ => "float3 ex; float3 fr = frexp(gV3 + float3(1.5, 2.5, 3.5), ex); float3 m3 = ldexp(fr, ex);".to_owned(),
    };
    let branch_stmt = match rng.gen_range(2) {
        0 => "float4 acc = float4(ms, m3.x, m3.y, m3.z); if (ms > 0.0) { acc.x += fmod(ms, 1.5); }".to_owned(),
        _ => "float4 acc = float4(0.0, 0.0, 0.0, 0.0); for (uint k = 0u; k < 2u; k++) { acc += float4(ms, m3.x, m3.y, m3.z) * 0.5; }".to_owned(),
    };
    format!("{mat_stmt}\n    {math_stmt}\n    {branch_stmt}")
}

#[test]
fn entry502_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE502_2640_5EED_BEEF);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
cbuffer FuzzMats : register(b0) {
    float2x3 gM23;
    float3x2 gM32;
    float3x4 gM34;
    float4x3 gM43;
    float2x4 gM24;
    float4x2 gM42;
    float3x3 gM33;
    float4x4 gM44;
    int2x3 gI23;
    int2x2 gI22;
    float2 gV2;
    float3 gV3;
    float4 gV4;
};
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
                    "{decls}\nRWTexture2D<float4> gOut : register(u0);\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    uint2 px = DispatchRaysIndex().xy;\n    {body}\n    gOut[px] = acc;\n}}\n"
                ),
            };
            let label = format!("e502_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
