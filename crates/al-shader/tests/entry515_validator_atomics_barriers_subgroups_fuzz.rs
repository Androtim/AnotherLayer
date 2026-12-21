//! Entry #515 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (`OpAtomic*` pointer, pointee scalar type,
//!    result/value/comparator type matching, constant scope and semantics, `Int64Atomics`
//!    and `Int64ImageEXT` capability enforcement, and exact operand counts).
//! 2. Strengthened `validate_spirv` Rule B (`OpControlBarrier` (224), `OpMemoryBarrier` (225)
//!    constant scopes `1..=4` and semantics, and `OpGroupNonUniform*` Subgroup (3) execution
//!    scope, required capability checks including `GroupNonUniformShuffleRelative`, and
//!    result/operand type hygiene).
//! 3. Cross-stage SM5, DX12U, and binary DXIL parity tests exercising `InterlockedAdd`,
//!    `InterlockedCompareExchange`, `groupshared` barriers, and SM 6.0+ `WaveActive*` /
//!    `QuadRead*` subgroup intrinsics.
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
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_I_ADD: u16 = 128;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_STORE: u16 = 228;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_INCREMENT: u16 = 232;
const OP_ATOMIC_I_DECREMENT: u16 = 233;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_I_SUB: u16 = 235;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_ATOMIC_F_ADD_EXT: u16 = 6035;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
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
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_INT64_IMAGE_EXT: u32 = 5016;

const SC_WORKGROUP: u32 = 4;
const SC_IMAGE: u32 = 11;

const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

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

/// Shared preamble for synthetic Rule A / Rule B tests:
/// Types:
///   %1 void, %2 bool, %3 i32, %4 u32, %5 u64, %6 f32,
///   %7 v4u32, %8 v4i32, %9 v2f32, %10 struct{u32, f32},
///   %11 ptr_wg_u32, %12 ptr_wg_i32, %13 ptr_wg_u64, %14 ptr_wg_f32,
///   %15 ptr_wg_bool, %16 ptr_wg_struct, %17 ptr_img_u64, %18 fn_void
/// Constants:
///   %20 true, %21 u32(0), %22 u32(1), %23 u32(2), %24 u32(3), %25 u32(4), %26 u32(5),
///   %27 i32(-1), %28 i32(1), %29 u64(7), %30 f32(1.0),
///   %31 v4u32(1,1,1,1), %32 v4i32(1,1,1,1), %33 v2f32(1,1)
/// Workgroup/Image variables:
///   %40 var_wg_u32, %41 var_wg_i32, %42 var_wg_u64, %43 var_wg_f32,
///   %44 var_wg_bool, %45 var_wg_struct, %46 var_img_u64
/// Function: %50 main, entry label %60
fn build_module(caps: &[u32], body_fn: impl FnOnce(&mut Vec<u32>)) -> Vec<u32> {
    let mut b = Vec::new();
    for &cap in caps {
        push_inst(&mut b, OP_CAPABILITY, &[cap]);
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 50];
    ep.extend(encode_str("main"));
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[50, EXEC_MODE_LOCAL_SIZE, 8, 1, 1],
    );

    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_BOOL, &[2]);
    push_inst(&mut b, OP_TYPE_INT, &[3, 32, 1]);
    push_inst(&mut b, OP_TYPE_INT, &[4, 32, 0]);
    push_inst(&mut b, OP_TYPE_INT, &[5, 64, 0]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[6, 32]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[7, 4, 4]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[8, 3, 4]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[9, 6, 2]);
    push_inst(&mut b, OP_TYPE_STRUCT, &[10, 4, 6]);
    push_inst(&mut b, OP_TYPE_POINTER, &[11, SC_WORKGROUP, 4]);
    push_inst(&mut b, OP_TYPE_POINTER, &[12, SC_WORKGROUP, 3]);
    push_inst(&mut b, OP_TYPE_POINTER, &[13, SC_WORKGROUP, 5]);
    push_inst(&mut b, OP_TYPE_POINTER, &[14, SC_WORKGROUP, 6]);
    push_inst(&mut b, OP_TYPE_POINTER, &[15, SC_WORKGROUP, 2]);
    push_inst(&mut b, OP_TYPE_POINTER, &[16, SC_WORKGROUP, 10]);
    push_inst(&mut b, OP_TYPE_POINTER, &[17, SC_IMAGE, 5]);
    push_inst(&mut b, OP_TYPE_FUNCTION, &[18, 1]);

    push_inst(&mut b, OP_CONSTANT_TRUE, &[2, 20]);
    push_inst(&mut b, OP_CONSTANT, &[4, 21, 0]);
    push_inst(&mut b, OP_CONSTANT, &[4, 22, 1]);
    push_inst(&mut b, OP_CONSTANT, &[4, 23, 2]);
    push_inst(&mut b, OP_CONSTANT, &[4, 24, 3]);
    push_inst(&mut b, OP_CONSTANT, &[4, 25, 4]);
    push_inst(&mut b, OP_CONSTANT, &[4, 26, 5]);
    push_inst(&mut b, OP_CONSTANT, &[3, 27, (-1i32) as u32]);
    push_inst(&mut b, OP_CONSTANT, &[3, 28, 1]);
    push_inst(&mut b, OP_CONSTANT, &[5, 29, 7, 0]);
    push_inst(&mut b, OP_CONSTANT, &[6, 30, 1.0f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[7, 31, 22, 22, 22, 22]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[8, 32, 28, 28, 28, 28]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[9, 33, 30, 30]);

    push_inst(&mut b, OP_VARIABLE, &[11, 40, SC_WORKGROUP]);
    push_inst(&mut b, OP_VARIABLE, &[12, 41, SC_WORKGROUP]);
    push_inst(&mut b, OP_VARIABLE, &[13, 42, SC_WORKGROUP]);
    push_inst(&mut b, OP_VARIABLE, &[14, 43, SC_WORKGROUP]);
    push_inst(&mut b, OP_VARIABLE, &[15, 44, SC_WORKGROUP]);
    push_inst(&mut b, OP_VARIABLE, &[16, 45, SC_WORKGROUP]);
    push_inst(&mut b, OP_VARIABLE, &[17, 46, SC_IMAGE]);

    push_inst(&mut b, OP_FUNCTION, &[1, 50, 0, 18]);
    push_inst(&mut b, OP_LABEL, &[60]);
    body_fn(&mut b);
    push_inst(&mut b, OP_RETURN, &[]);
    push_inst(&mut b, OP_FUNCTION_END, &[]);
    finalize_module(220, b)
}

type NegCase<'a> = (&'a str, &'a [u32], Box<dyn Fn(&mut Vec<u32>)>, &'a str);

#[test]
fn entry515_validator_atomics_pos_and_neg() {
    let all_caps = [
        CAP_SHADER,
        CAP_INT64,
        CAP_INT64_ATOMICS,
        CAP_INT64_IMAGE_EXT,
    ];

    // Positive: exercise every supported OpAtomic* opcode including float Load/Store/Exchange/FAddEXT and 64-bit Image atomic.
    let pos = build_module(&all_caps, |b| {
        push_inst(b, OP_ATOMIC_LOAD, &[4, 70, 40, 23, 21]);
        push_inst(b, OP_ATOMIC_LOAD, &[6, 71, 43, 23, 21]);
        push_inst(b, OP_ATOMIC_STORE, &[40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_STORE, &[43, 23, 21, 30]);
        push_inst(b, OP_ATOMIC_EXCHANGE, &[4, 72, 40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_EXCHANGE, &[6, 73, 43, 23, 21, 30]);
        push_inst(
            b,
            OP_ATOMIC_COMPARE_EXCHANGE,
            &[4, 74, 40, 23, 21, 21, 22, 23],
        );
        push_inst(b, OP_ATOMIC_I_INCREMENT, &[4, 75, 40, 23, 21]);
        push_inst(b, OP_ATOMIC_I_DECREMENT, &[4, 76, 40, 23, 21]);
        push_inst(b, OP_ATOMIC_I_ADD, &[4, 77, 40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_I_SUB, &[4, 78, 40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_S_MIN, &[3, 79, 41, 23, 21, 28]);
        push_inst(b, OP_ATOMIC_U_MIN, &[4, 80, 40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_S_MAX, &[3, 81, 41, 23, 21, 28]);
        push_inst(b, OP_ATOMIC_U_MAX, &[4, 82, 40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_AND, &[4, 83, 40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_OR, &[4, 84, 40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_XOR, &[4, 85, 40, 23, 21, 22]);
        push_inst(b, OP_ATOMIC_F_ADD_EXT, &[6, 86, 43, 23, 21, 30]);
        push_inst(b, OP_ATOMIC_I_ADD, &[5, 87, 42, 23, 21, 29]);
        push_inst(b, OP_ATOMIC_I_ADD, &[5, 88, 46, 22, 21, 29]);
    });
    validate_spirv(&pos).expect("all positive OpAtomic* cases must pass");

    // Negative cases: (label, caps, body, expected_substring)
    let neg_cases: Vec<NegCase<'_>> = vec![
        (
            "non_pointer_operand",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_I_ADD, &[4, 70, 22, 23, 21, 22])),
            "non-pointer",
        ),
        (
            "struct_pointee",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_LOAD, &[10, 70, 45, 23, 21])),
            "must be scalar",
        ),
        (
            "bool_pointee",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_STORE, &[44, 23, 21, 20])),
            "must be scalar",
        ),
        (
            "float_pointee_on_iadd",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_I_ADD, &[6, 70, 43, 23, 21, 30])),
            "must be scalar OpTypeInt",
        ),
        (
            "int_pointee_on_fadd_ext",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_F_ADD_EXT, &[4, 70, 40, 23, 21, 22])),
            "must be scalar OpTypeFloat",
        ),
        (
            "result_type_mismatch",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_I_ADD, &[3, 70, 40, 23, 21, 22])),
            "does not match pointer pointee type",
        ),
        (
            "value_type_mismatch",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_I_ADD, &[4, 70, 40, 23, 21, 28])),
            "Value operand",
        ),
        (
            "store_value_mismatch",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_STORE, &[40, 23, 21, 30])),
            "Value operand",
        ),
        (
            "cmpxchg_comparator_mismatch",
            &all_caps,
            Box::new(|b| {
                push_inst(
                    b,
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[4, 70, 40, 23, 21, 21, 22, 28],
                );
            }),
            "Comparator operand",
        ),
        (
            "non_const_scope",
            &all_caps,
            Box::new(|b| {
                push_inst(b, OP_I_ADD, &[4, 70, 22, 22]);
                push_inst(b, OP_ATOMIC_I_ADD, &[4, 71, 40, 70, 21, 22]);
            }),
            "Scope operand",
        ),
        (
            "non_const_semantics",
            &all_caps,
            Box::new(|b| {
                push_inst(b, OP_I_ADD, &[4, 70, 21, 21]);
                push_inst(b, OP_ATOMIC_LOAD, &[4, 71, 40, 23, 70]);
            }),
            "Semantics operand",
        ),
        (
            "non_const_unequal_semantics",
            &all_caps,
            Box::new(|b| {
                push_inst(b, OP_I_ADD, &[4, 70, 21, 21]);
                push_inst(
                    b,
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[4, 71, 40, 23, 21, 70, 22, 23],
                );
            }),
            "Unequal semantics",
        ),
        (
            "missing_int64_atomics_cap_iadd",
            &[CAP_SHADER, CAP_INT64],
            Box::new(|b| push_inst(b, OP_ATOMIC_I_ADD, &[5, 70, 42, 23, 21, 29])),
            "Int64Atomics",
        ),
        (
            "missing_int64_atomics_cap_store",
            &[CAP_SHADER, CAP_INT64],
            Box::new(|b| push_inst(b, OP_ATOMIC_STORE, &[42, 23, 21, 29])),
            "Int64Atomics",
        ),
        (
            "missing_int64_image_ext_cap",
            &[CAP_SHADER, CAP_INT64, CAP_INT64_ATOMICS],
            Box::new(|b| push_inst(b, OP_ATOMIC_I_ADD, &[5, 70, 46, 22, 21, 29])),
            "Int64ImageEXT",
        ),
        (
            "atomic_load_wrong_arities",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_LOAD, &[4, 70, 40, 23])),
            "requires 5 operands",
        ),
        (
            "atomic_store_wrong_arities",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_STORE, &[40, 23, 21, 22, 22])),
            "requires 4 operands",
        ),
        (
            "atomic_inc_wrong_arities",
            &all_caps,
            Box::new(|b| push_inst(b, OP_ATOMIC_I_INCREMENT, &[4, 70, 40, 23, 21, 22])),
            "requires 5 operands",
        ),
    ];

    for (label, caps, body, expected) in neg_cases {
        let spv = build_module(caps, |b| body(b));
        let err = validate_spirv(&spv).unwrap_err_or_else(|| {
            panic!("[{label}] expected validator error containing '{expected}'")
        });
        assert!(
            err.message().contains(expected),
            "[{label}] unexpected error: {}",
            err.message()
        );
    }
}

trait UnwrapErrOrElse<E> {
    fn unwrap_err_or_else(self, f: impl FnOnce() -> String) -> E;
}

impl<T, E> UnwrapErrOrElse<E> for Result<T, E> {
    fn unwrap_err_or_else(self, f: impl FnOnce() -> String) -> E {
        match self {
            Ok(_) => panic!("{}", f()),
            Err(e) => e,
        }
    }
}

#[test]
fn entry515_validator_barriers_and_subgroups_pos_and_neg() {
    let sg_caps = [
        CAP_SHADER,
        CAP_INT64,
        CAP_GROUP_NON_UNIFORM,
        CAP_GROUP_NON_UNIFORM_VOTE,
        CAP_GROUP_NON_UNIFORM_ARITHMETIC,
        CAP_GROUP_NON_UNIFORM_BALLOT,
        CAP_GROUP_NON_UNIFORM_SHUFFLE,
        CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
        CAP_GROUP_NON_UNIFORM_QUAD,
    ];

    // Positive: ControlBarrier + MemoryBarrier across scopes 1..=4 + every GroupNonUniform op.
    let pos = build_module(&sg_caps, |b| {
        for scope in [22u32, 23, 24, 25] {
            push_inst(b, OP_CONTROL_BARRIER, &[scope, scope, 21]);
            push_inst(b, OP_MEMORY_BARRIER, &[scope, 21]);
        }
        push_inst(b, OP_GROUP_NON_UNIFORM_ELECT, &[2, 70, 24]);
        push_inst(b, OP_GROUP_NON_UNIFORM_ALL, &[2, 71, 24, 20]);
        push_inst(b, OP_GROUP_NON_UNIFORM_ANY, &[2, 72, 24, 20]);
        push_inst(b, OP_GROUP_NON_UNIFORM_ALL_EQUAL, &[2, 73, 24, 30]);
        push_inst(b, OP_GROUP_NON_UNIFORM_BROADCAST, &[4, 74, 24, 22, 21]);
        push_inst(b, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, &[6, 75, 24, 30]);
        push_inst(b, OP_GROUP_NON_UNIFORM_BALLOT, &[7, 76, 24, 20]);
        push_inst(b, OP_GROUP_NON_UNIFORM_INVERSE_BALLOT, &[2, 77, 24, 31]);
        push_inst(
            b,
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
            &[2, 78, 24, 31, 21],
        );
        push_inst(
            b,
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
            &[4, 79, 24, 0, 31],
        );
        push_inst(b, OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB, &[4, 80, 24, 31]);
        push_inst(b, OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB, &[4, 81, 24, 31]);
        push_inst(b, OP_GROUP_NON_UNIFORM_SHUFFLE, &[4, 82, 24, 22, 21]);
        push_inst(b, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, &[4, 83, 24, 22, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_SHUFFLE_UP, &[4, 84, 24, 22, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN, &[4, 85, 24, 22, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_I_ADD, &[4, 86, 24, 0, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_F_ADD, &[6, 87, 24, 0, 30]);
        push_inst(b, OP_GROUP_NON_UNIFORM_I_MUL, &[4, 88, 24, 0, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_F_MUL, &[9, 89, 24, 1, 33]);
        push_inst(b, OP_GROUP_NON_UNIFORM_S_MIN, &[3, 90, 24, 0, 28]);
        push_inst(b, OP_GROUP_NON_UNIFORM_U_MIN, &[4, 91, 24, 0, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_F_MIN, &[6, 92, 24, 0, 30]);
        push_inst(b, OP_GROUP_NON_UNIFORM_S_MAX, &[3, 93, 24, 0, 28]);
        push_inst(b, OP_GROUP_NON_UNIFORM_U_MAX, &[4, 94, 24, 0, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_F_MAX, &[6, 95, 24, 0, 30]);
        push_inst(b, OP_GROUP_NON_UNIFORM_BITWISE_AND, &[4, 96, 24, 0, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_BITWISE_OR, &[4, 97, 24, 0, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_BITWISE_XOR, &[4, 98, 24, 0, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, &[4, 99, 24, 22, 21]);
        push_inst(b, OP_GROUP_NON_UNIFORM_QUAD_SWAP, &[6, 100, 24, 30, 21]);
        push_inst(b, OP_GROUP_NON_UNIFORM_QUAD_SWAP, &[6, 101, 24, 30, 22]);
        push_inst(b, OP_GROUP_NON_UNIFORM_QUAD_SWAP, &[6, 102, 24, 30, 23]);
    });
    validate_spirv(&pos).expect("all positive barrier and GroupNonUniform cases must pass");

    let neg_cases: Vec<NegCase<'_>> = vec![
        (
            "ctrl_barrier_scope_zero",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[21, 23, 21])),
            "must be in 1..=4",
        ),
        (
            "ctrl_barrier_scope_five",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[23, 26, 21])),
            "must be in 1..=4",
        ),
        (
            "ctrl_barrier_neg_scope",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[27, 23, 21])),
            "must be in 1..=4",
        ),
        (
            "ctrl_barrier_non_const_sem",
            &sg_caps,
            Box::new(|b| {
                push_inst(b, OP_I_ADD, &[4, 70, 21, 21]);
                push_inst(b, OP_CONTROL_BARRIER, &[23, 23, 70]);
            }),
            "Semantics operand",
        ),
        (
            "mem_barrier_scope_zero",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_MEMORY_BARRIER, &[21, 21])),
            "must be in 1..=4",
        ),
        (
            "mem_barrier_non_const_scope",
            &sg_caps,
            Box::new(|b| {
                push_inst(b, OP_I_ADD, &[4, 70, 22, 22]);
                push_inst(b, OP_MEMORY_BARRIER, &[70, 21]);
            }),
            "Memory scope operand",
        ),
        (
            "gnu_wrong_scope_workgroup",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_ELECT, &[2, 70, 23])),
            "must be Subgroup (3)",
        ),
        (
            "gnu_non_const_scope",
            &sg_caps,
            Box::new(|b| {
                push_inst(b, OP_I_ADD, &[4, 70, 22, 23]);
                push_inst(b, OP_GROUP_NON_UNIFORM_ELECT, &[2, 71, 70]);
            }),
            "must be a scalar integer OpConstant equal to Subgroup (3)",
        ),
        (
            "gnu_shuffle_up_missing_rel_cap",
            &[
                CAP_SHADER,
                CAP_INT64,
                CAP_GROUP_NON_UNIFORM,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
            ],
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_SHUFFLE_UP, &[4, 70, 24, 22, 22])),
            "GroupNonUniformShuffleRelative",
        ),
        (
            "gnu_shuffle_down_missing_rel_cap",
            &[
                CAP_SHADER,
                CAP_INT64,
                CAP_GROUP_NON_UNIFORM,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
            ],
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN, &[4, 70, 24, 22, 22])),
            "GroupNonUniformShuffleRelative",
        ),
        (
            "gnu_elect_non_bool",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_ELECT, &[4, 70, 24])),
            "must be scalar OpTypeBool",
        ),
        (
            "gnu_all_non_bool_pred",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_ALL, &[2, 70, 24, 22])),
            "predicate",
        ),
        (
            "gnu_ballot_ivec4_res",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_BALLOT, &[8, 70, 24, 20])),
            "must be uvec4",
        ),
        (
            "gnu_ballot_non_bool_pred",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_BALLOT, &[7, 70, 24, 22])),
            "predicate",
        ),
        (
            "gnu_inverse_ballot_wrong_val",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_INVERSE_BALLOT, &[2, 70, 24, 32])),
            "must be uvec4",
        ),
        (
            "gnu_ballot_bit_count_bad_group_op",
            &sg_caps,
            Box::new(|b| {
                push_inst(
                    b,
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    &[4, 70, 24, 3, 31],
                )
            }),
            "GroupOperation",
        ),
        (
            "gnu_ballot_bit_count_i32_res",
            &sg_caps,
            Box::new(|b| {
                push_inst(
                    b,
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    &[3, 70, 24, 0, 31],
                )
            }),
            "32-bit unsigned int",
        ),
        (
            "gnu_iadd_float_res",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_I_ADD, &[6, 70, 24, 0, 30])),
            "scalar or vector int",
        ),
        (
            "gnu_fadd_int_res",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_F_ADD, &[4, 70, 24, 0, 22])),
            "scalar or vector float",
        ),
        (
            "gnu_fadd_val_mismatch",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_F_ADD, &[6, 70, 24, 0, 22])),
            "does not match result type",
        ),
        (
            "gnu_quad_swap_non_int_dir",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_QUAD_SWAP, &[4, 70, 24, 22, 30])),
            "integer operand",
        ),
        (
            "gnu_shuffle_val_mismatch",
            &sg_caps,
            Box::new(|b| push_inst(b, OP_GROUP_NON_UNIFORM_SHUFFLE, &[4, 70, 24, 30, 21])),
            "does not match result type",
        ),
    ];

    for (label, caps, body, expected) in neg_cases {
        let spv = build_module(caps, |b| body(b));
        let err = validate_spirv(&spv).unwrap_err_or_else(|| {
            panic!("[{label}] expected validator error containing '{expected}'")
        });
        assert!(
            err.message().contains(expected),
            "[{label}] unexpected error: {}",
            err.message()
        );
    }
}

#[test]
fn entry515_sm5_dx12u_atomics_barriers_and_subgroups_parity() {
    let cs_atomics_src = r#"
RWStructuredBuffer<uint> gCounters : register(u0);
RWStructuredBuffer<uint> gOut : register(u1);
groupshared uint gShared[8];

[numthreads(8, 1, 1)]
void CSMain(uint gtid : SV_GroupIndex, uint3 dtid : SV_DispatchThreadID) {
    gShared[gtid] = dtid.x + 1u;
    GroupMemoryBarrierWithGroupSync();
    uint old_s = 0u;
    InterlockedAdd(gShared[0], gtid, old_s);
    uint old_c = 0u;
    InterlockedCompareExchange(gShared[1], 0u, gtid + 5u, old_c);
    AllMemoryBarrierWithGroupSync();
    uint old_u = 0u;
    InterlockedAdd(gCounters[0], old_s + old_c, old_u);
    uint old_cmp = 0u;
    InterlockedCompareExchange(gCounters[1], old_u, dtid.x, old_cmp);
    gOut[dtid.x] = gShared[0] + gShared[1] + old_u + old_cmp;
}
"#;
    for target in ["cs_5_0", "cs_6_6"] {
        let spv = compile_hlsl(
            cs_atomics_src,
            "CSMain",
            target,
            &format!("e515_atomics_{target}"),
        );
        check_spirv_and_double_opt(&spv, &format!("e515_atomics_{target}"));
    }

    let cs_wave_src = r#"
RWStructuredBuffer<uint> gOutU : register(u0);
RWStructuredBuffer<float> gOutF : register(u1);

[numthreads(32, 1, 1)]
void CSMain(uint gtid : SV_GroupIndex) {
    bool pred = (gtid & 1u) == 0u;
    uint4 bal = WaveActiveBallot(pred);
    uint cnt = WaveActiveCountBits(pred);
    bool all_ok = WaveActiveAllTrue(gtid < 64u);
    bool any_ok = WaveActiveAnyTrue(pred);
    bool first = WaveIsFirstLane();
    uint sum_u = WaveActiveSum(gtid + 1u);
    float sum_f = WaveActiveSum((float)gtid * 0.5);
    uint bcast = WaveReadLaneFirst(sum_u);
    uint lane = WaveReadLaneAt(sum_u, gtid & 3u);
    float qx = QuadReadAcrossX((float)gtid);
    float qy = QuadReadAcrossY((float)gtid);
    float qd = QuadReadAcrossDiagonal((float)gtid);
    uint q0 = QuadReadLaneAt(gtid, 0u);
    gOutU[gtid] = bal.x + cnt + bcast + lane + q0 + (all_ok ? 1u : 0u) + (any_ok ? 2u : 0u) + (first ? 4u : 0u);
    gOutF[gtid] = sum_f + qx + qy + qd;
}
"#;
    let spv_wave = compile_hlsl(cs_wave_src, "CSMain", "cs_6_6", "e515_wave_cs66");
    check_spirv_and_double_opt(&spv_wave, "e515_wave_cs66");
}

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
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 15;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const VST_CODE_ENTRY: u32 = 1;
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_CALL: u32 = 34;

const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_ATOMIC_BINOP: u32 = 78;
const DXOP_ATOMIC_CMP_XCHG: u32 = 79;
const DXOP_BARRIER: u32 = 80;
const DXOP_WAVE_IS_FIRST_LANE: u32 = 110;
const DXOP_WAVE_ACTIVE_BALLOT: u32 = 116;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (((-v) as u64) << 1) | 1
    }
}

fn rel(cur: usize, target: usize) -> u64 {
    (cur - target) as u64
}

fn write_str_rec(bw: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    bw.write_unabbrev(abbrev, code, &ops);
}

fn md_str(bw: &mut BitcodeWriter, abbrev: u32, s: &str) {
    write_str_rec(bw, abbrev, METADATA_STRING, s);
}

fn md_val(bw: &mut BitcodeWriter, abbrev: u32, ty: u64, val: u64) {
    bw.write_unabbrev(abbrev, METADATA_VALUE, &[ty, val]);
}

fn md_node(bw: &mut BitcodeWriter, abbrev: u32, ops: &[u64]) {
    bw.write_unabbrev(abbrev, METADATA_NODE, ops);
}

fn md_named(bw: &mut BitcodeWriter, abbrev: u32, name: &str, nodes: &[u64]) {
    write_str_rec(bw, abbrev, METADATA_NAME, name);
    bw.write_unabbrev(abbrev, METADATA_NAMED_NODE, nodes);
}

#[test]
fn entry515_binary_dxil_atomic_barrier_and_wave() {
    let mut bw = BitcodeWriter::new();
    let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let bi = bw.enter_subblock(4, BLOCKINFO_BLOCK_ID, 2);
    bw.write_unabbrev(2, BLOCKINFO_CODE_SETBID, &[12]);
    bw.end_subblock(4, bi);

    // Types:
    // 0: void, 1: i32, 2: i1, 3: i8, 4: ptr i8, 5: dx.types.Handle { ptr i8 },
    // 6: struct { i32, i32, i32, i32 } (four4 for waveActiveBallot),
    // 7: fn() void
    // 8: fn(i32, i8, i32, i32, i1) -> Handle
    // 9: fn(i32, Handle, i32, i32, i32, i32, i32) -> i32  (atomicBinOp)
    // 10: fn(i32, Handle, i32, i32, i32, i32, i32, i32) -> i32 (atomicCmpXchg)
    // 11: fn(i32, i32) -> void (barrier)
    // 12: fn(i32) -> i1 (waveIsFirstLane)
    // 13: fn(i32, i1) -> { i32, i32, i32, i32 } (waveActiveBallot)
    let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
    bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    bw.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 0]); // 4
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.fouri32");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 6
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 8
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 5, 1, 1, 1, 1, 1]); // 9
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 5, 1, 1, 1, 1, 1, 1]); // 10
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1]); // 11
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1]); // 12
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 2]); // 13
    bw.end_subblock(4, tb);

    for (fty, is_decl) in [
        (7u64, 0u64),
        (8, 1),
        (9, 1),
        (10, 1),
        (11, 1),
        (12, 1),
        (13, 1),
    ] {
        bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
    }

    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    for &v in &[
        0u64,                               // 7: 0
        1,                                  // 8: 1
        9,                                  // 9: 9 (TGSMFence | SyncThreadGroup)
        u64::from(DXOP_CREATE_HANDLE),      // 10
        u64::from(DXOP_ATOMIC_BINOP),       // 11
        u64::from(DXOP_ATOMIC_CMP_XCHG),    // 12
        u64::from(DXOP_BARRIER),            // 13
        u64::from(DXOP_WAVE_IS_FIRST_LANE), // 14
        u64::from(DXOP_WAVE_ACTIVE_BALLOT), // 15
        11,                                 // 16: RawBuffer
    ] {
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
    }
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 17: UAV
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 18: false
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.atomicBinOp.i32"),
        (3, "dx.op.atomicCompareExchange.i32"),
        (4, "dx.op.barrier"),
        (5, "dx.op.waveIsFirstLane"),
        (6, "dx.op.waveActiveBallot"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_val(&mut bw, 4, 1, 7); // 0: i32 0
    md_val(&mut bw, 4, 1, 8); // 1: i32 1
    md_val(&mut bw, 4, 1, 16); // 2: i32 11 (RawBuffer)
    md_str(&mut bw, 4, "u0"); // 3
    md_node(&mut bw, 4, &[1, 0, 4, 1, 1, 2, 3, 1, 1, 1, 0]); // 4: uav0
    md_node(&mut bw, 4, &[5]); // 5: uav list
    md_node(&mut bw, 4, &[0, 6, 0, 0]); // 6: resources
    md_named(&mut bw, 4, "dx.resources", &[6]);
    md_str(&mut bw, 4, "cs"); // 7
    md_val(&mut bw, 4, 1, 7); // 8: i32 0
    md_node(&mut bw, 4, &[8, 9, 9]); // 9: cs_6_0
    md_named(&mut bw, 4, "dx.shaderModel", &[9]);
    md_str(&mut bw, 4, "main"); // 10
    md_val(&mut bw, 4, 7, 0); // 11: fn main
    md_node(&mut bw, 4, &[12, 11, 0, 0, 0]); // 12
    md_named(&mut bw, 4, "dx.entryPoints", &[12]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    // 19: uav = createHandle(10, UAV=17, 0=7, 0=7, false=18)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(19, 1),
            rel(19, 10),
            rel(19, 17),
            rel(19, 7),
            rel(19, 7),
            rel(19, 18),
        ],
    );
    // 20: old = atomicBinOp(11, uav=19, Add=7, off=7, undef=7, undef=7, val=8)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(20, 2),
            rel(20, 11),
            rel(20, 19),
            rel(20, 7),
            rel(20, 7),
            rel(20, 7),
            rel(20, 7),
            rel(20, 8),
        ],
    );
    // 21: cas = atomicCompareExchange(12, uav=19, off=7, undef=7, undef=7, cmp=20, new=8)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(21, 3),
            rel(21, 12),
            rel(21, 19),
            rel(21, 7),
            rel(21, 7),
            rel(21, 7),
            rel(21, 20),
            rel(21, 8),
        ],
    );
    // void: barrier(13, mode=9)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(22, 4), rel(22, 13), rel(22, 9)],
    );
    // 22: first = waveIsFirstLane(14)
    bw.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(22, 5), rel(22, 14)]);
    // 23: ballot = waveActiveBallot(15, pred=22)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(23, 6), rel(23, 15), rel(23, 22)],
    );
    bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    bw.end_subblock(4, fb);
    bw.end_subblock(2, mb);

    let bc = bw.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    let container = build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (lowered, _) = compile_dxil_to_spirv(
        &container,
        "e515_dxil_atomic_barrier_wave",
        WaveTarget::Wave32,
        None,
        (32, 1, 1),
        None,
    )
    .expect("binary DXIL atomic/barrier/wave cs_6_0 should compile cleanly");
    check_spirv_and_double_opt(&lowered.spirv.words, "e515_dxil_atomic_barrier_wave");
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

fn gen_fuzz_body(rng: &mut SplitMix64, allow_group_sync: bool) -> String {
    let base = match rng.gen_range(4) {
        0 => "uint val = gIdx + gMask; float fv = gBias.x + (float)(val & 7u);",
        1 => "uint val = (gIdx ^ 3u) + 1u; float fv = gBias.y * 0.5 + 1.0;",
        2 => "uint val = (gIn[gIdx & 3u].x) & 0xFFu; float fv = (float)val * 0.125;",
        _ => "uint val = (gCount + gIdx) & 15u; float fv = gBias.z + (float)val;",
    };
    let wave = match rng.gen_range(6) {
        0 => "bool pred = (val & 1u) == 0u; uint4 b = WaveActiveBallot(pred); val += b.x + WaveActiveCountBits(pred);",
        1 => "bool ok = WaveActiveAllTrue(val < 100u); bool any_ok = WaveActiveAnyTrue(val > 2u); val += (ok ? 1u : 0u) + (any_ok ? 2u : 0u);",
        2 => "uint s = WaveActiveSum(val); float fs = WaveActiveSum(fv); val += WaveReadLaneFirst(s); fv += fs;",
        3 => "uint mn = WaveActiveMin(val); uint mx = WaveActiveMax(val); val = (val ^ mn) + mx;",
        4 => "uint lane = WaveReadLaneAt(val, gIdx & 3u); val += lane + (WaveIsFirstLane() ? 1u : 0u);",
        _ => "float qx = QuadReadAcrossX(fv); float qy = QuadReadAcrossY(fv); float qd = QuadReadAcrossDiagonal(fv); fv += qx + qy + qd;",
    };
    let atom_or_barrier = if allow_group_sync {
        match rng.gen_range(4) {
            0 => "gScratch[0] = val; GroupMemoryBarrierWithGroupSync(); uint o = 0u; InterlockedAdd(gScratch[0], 1u, o); val += o;",
            1 => "uint o = 0u; InterlockedCompareExchange(gScratch[1], 0u, val, o); AllMemoryBarrierWithGroupSync(); val += o;",
            2 => "uint o = 0u; InterlockedOr(gScratch[2], val, o); DeviceMemoryBarrierWithGroupSync(); val += o;",
            _ => "uint o = 0u; InterlockedAdd(gAtom[0], val & 3u, o); val += o;",
        }
    } else {
        match rng.gen_range(3) {
            0 => "uint o = 0u; InterlockedAdd(gAtom[0], val & 1u, o); val += o;",
            1 => "uint o = 0u; InterlockedExchange(gAtom[1], val, o); val ^= o;",
            _ => "uint o = 0u; InterlockedMax(gAtom[2], val, o); val += o;",
        }
    };
    format!("{base}\n    {wave}\n    {atom_or_barrier}\n    float4 acc = float4(fv, (float)(val & 255u) * 0.01, gBias.z, 1.0);")
}

#[test]
fn entry515_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE515_2640_A70C_51AB);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
cbuffer FuzzSyncParams : register(b0) {
    float4 gBias;
    uint gIdx;
    uint gCount;
    uint gMask;
    uint gPad;
};
StructuredBuffer<uint4> gIn : register(t0);
RWStructuredBuffer<uint> gAtom : register(u1);
"#;
    let mut total = 0usize;
    for (target, entry) in stages {
        let allow_group_sync = matches!(target, "cs_6_6" | "ms_6_5" | "as_6_5");
        for case_idx in 0..528usize {
            let body = gen_fuzz_body(&mut rng, allow_group_sync);
            let src = match target {
                "cs_6_6" => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\ngroupshared uint gScratch[4];\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    {body}\n    gOut[dtid.x] = acc;\n}}\n"
                ),
                "ps_6_6" => format!(
                    "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    {body}\n    return acc + pos * 0.001;\n}}\n"
                ),
                "ms_6_5" => format!(
                    "{decls}\ngroupshared uint gScratch[4];\nstruct MV {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(3, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MV v[3], out indices uint3 t[1]) {{\n    SetMeshOutputCounts(3, 1);\n    {body}\n    v[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);\n    v[gtid].col = acc;\n    if (gtid == 0u) {{ t[0] = uint3(0u, 1u, 2u); }}\n}}\n"
                ),
                "as_6_5" => format!(
                    "{decls}\ngroupshared uint gScratch[4];\nstruct Pay {{ uint v; }};\ngroupshared Pay gPay;\n[numthreads(1, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    {body}\n    gPay.v = (uint)(acc.x + acc.y + (float)gtid);\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
                ),
                _ => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    uint2 px = DispatchRaysIndex().xy;\n    {body}\n    gOut[px.x + px.y] = acc;\n}}\n"
                ),
            };
            let label = format!("e515_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
