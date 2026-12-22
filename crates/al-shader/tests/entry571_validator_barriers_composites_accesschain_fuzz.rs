//! Entry #571 integration tests:
//! 1. Rule A (`OpControlBarrier` (224) and `OpMemoryBarrier` (225)):
//!    - Scopes and semantics must be 32-bit scalar integer constants.
//!    - Semantics must use only known SPIR-V memory semantics bits with at most one ordering bit.
//!    - Scope range stays `1..=4` to preserve existing Entry #515 validation tests.
//! 2. Rule B (`OpCompositeConstruct` (80), `OpCompositeExtract` (81), `OpCompositeInsert` (82)):
//!    - Rejects non-composite and `OpTypeRuntimeArray` targets for `OpCompositeConstruct`.
//!    - Enforces lane/column/element/member counts and types.
//!    - Enforces literal index bounds and leaf/result type equality on extract and insert.
//! 3. Rule C (`OpAccessChain` (65) and `OpInBoundsAccessChain` (66)):
//!    - Enforces pointer operands, identical storage class, scalar integer indices, 32-bit
//!      in-bounds constant struct indices, and walked pointee type equality.
//! 4. 2,640-case deterministic multi-stage fuzz suite (528 each across `cs_6_6`, `ps_6_6`,
//!    `vs_6_6`, `ms_6_5`, `lib_6_5`) running compile -> validate -> optimize -> validate ->
//!    idempotence.

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header and opcodes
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
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;

// Execution models & modes
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage classes
const SC_PRIVATE: u32 = 6;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

// Scopes
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;

// Memory semantics
const SEM_ACQUIRE: u32 = 0x0002;
const SEM_RELEASE: u32 = 0x0004;
const SEM_ACQ_REL: u32 = 0x0008;
const SEM_SEQ_CST: u32 = 0x0010;
const SEM_UNIFORM_MEM: u32 = 0x0040;
const SEM_WORKGROUP_MEM: u32 = 0x0100;
const SEM_IMAGE_MEM: u32 = 0x0800;

fn encode_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn push_inst(out: &mut Vec<u32>, op: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    out.push((word_count << 16) | u32::from(op));
    out.extend_from_slice(operands);
}

fn finish_module(body: Vec<u32>, bound: u32) -> Vec<u32> {
    let mut words = Vec::with_capacity(5 + body.len());
    words.push(SPIRV_MAGIC);
    words.push(SPIRV_VERSION_1_5);
    words.push(0);
    words.push(bound);
    words.push(0);
    words.extend(body);
    words
}

/// Shared compute module with types and constants for Rules A, B, and C.
///
/// ID map:
///   1  = void
///   2  = bool
///   3  = u32
///   4  = i32
///   5  = u64
///   6  = f32
///   7  = vec2<f32>
///   8  = vec4<f32>
///   9  = mat2x2<f32> (2 columns of vec2<f32>)
///   10 = u32 const 0
///   11 = u32 const 1
///   12 = u32 const 2
///   13 = u32 const 3
///   14 = i32 const -1
///   15 = u64 const 0
///   16 = u64 const 2 (SCOPE_WORKGROUP, 64-bit)
///   17 = u32 const SCOPE_DEVICE (1) -- alias 11
///   18 = u32 const SEM_ACQ_REL | SEM_WORKGROUP_MEM
///   19 = u32 const SEM_ACQ_REL | SEM_UNIFORM_MEM | SEM_IMAGE_MEM
///   20 = u32 const SEM_ACQUIRE | SEM_RELEASE (conflicting)
///   21 = u32 const SEM_ACQUIRE | SEM_SEQ_CST (conflicting)
///   22 = u32 const SEM_RELEASE | SEM_ACQ_REL (conflicting)
///   23 = u32 const 0x0020 (invalid bit)
///   24 = u32 const 0x10000 (invalid bit)
///   25 = u64 const SEM_ACQ_REL | SEM_WORKGROUP_MEM (64-bit)
///   26 = f32 const 1.0
///   27 = f32 const 2.0
///   28 = array<f32, 2>
///   29 = runtime_array<f32>
///   30 = struct S { f32, vec2<f32>, array<f32, 2> }
///   31 = struct BufBlock { S, runtime_array<f32> } (Block)
///   32 = ptr<StorageBuffer, BufBlock>
///   33 = ptr<StorageBuffer, S>
///   34 = ptr<StorageBuffer, f32>
///   35 = ptr<StorageBuffer, vec2<f32>>
///   36 = ptr<StorageBuffer, array<f32, 2>>
///   37 = ptr<Private, f32>
///   38 = ptr<Function, S>
///   39 = ptr<Function, f32>
///   40 = fn() -> void
///   41 = main
///   42 = entry label
///   43 = var BufBlock (StorageBuffer, set 0, binding 0)
///   44 = var f32 (Private)
///   45 = var S (Function)
///   46 = vec4<u32>
///   47 = ptr<StorageBuffer, u32>
///   48 = i32 const 0
///   49 = ptr<StorageBuffer, mat2x2<f32>>
///   50 = struct MatBlock { mat2x2<f32> }
///   51 = ptr<StorageBuffer, MatBlock>
///   52 = var MatBlock (StorageBuffer, set 0, binding 1)
fn build_module(emit_fn_body: impl FnOnce(&mut Vec<u32>)) -> Vec<u32> {
    let mut b = Vec::new();
    push_inst(&mut b, OP_CAPABILITY, &[CAP_SHADER]);
    push_inst(&mut b, OP_CAPABILITY, &[CAP_INT64]);
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 41];
    ep.extend(encode_str("main"));
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[41, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );

    // Decorations
    push_inst(&mut b, OP_DECORATE, &[28, DEC_ARRAY_STRIDE, 4]);
    push_inst(&mut b, OP_DECORATE, &[29, DEC_ARRAY_STRIDE, 4]);
    push_inst(&mut b, OP_MEMBER_DECORATE, &[30, 0, DEC_OFFSET, 0]);
    push_inst(&mut b, OP_MEMBER_DECORATE, &[30, 1, DEC_OFFSET, 8]);
    push_inst(&mut b, OP_MEMBER_DECORATE, &[30, 2, DEC_OFFSET, 16]);
    push_inst(&mut b, OP_DECORATE, &[31, DEC_BLOCK]);
    push_inst(&mut b, OP_MEMBER_DECORATE, &[31, 0, DEC_OFFSET, 0]);
    push_inst(&mut b, OP_MEMBER_DECORATE, &[31, 1, DEC_OFFSET, 32]);
    push_inst(&mut b, OP_DECORATE, &[43, DEC_DESCRIPTOR_SET, 0]);
    push_inst(&mut b, OP_DECORATE, &[43, DEC_BINDING, 0]);
    push_inst(&mut b, OP_DECORATE, &[50, DEC_BLOCK]);
    push_inst(&mut b, OP_MEMBER_DECORATE, &[50, 0, DEC_OFFSET, 0]);
    push_inst(&mut b, OP_DECORATE, &[52, DEC_DESCRIPTOR_SET, 0]);
    push_inst(&mut b, OP_DECORATE, &[52, DEC_BINDING, 1]);

    // Types
    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_BOOL, &[2]);
    push_inst(&mut b, OP_TYPE_INT, &[3, 32, 0]);
    push_inst(&mut b, OP_TYPE_INT, &[4, 32, 1]);
    push_inst(&mut b, OP_TYPE_INT, &[5, 64, 0]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[6, 32]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[7, 6, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[8, 6, 4]);
    push_inst(&mut b, OP_TYPE_MATRIX, &[9, 7, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[46, 3, 4]);

    // Constants
    push_inst(&mut b, OP_CONSTANT, &[3, 10, 0]);
    push_inst(&mut b, OP_CONSTANT, &[3, 11, SCOPE_DEVICE]);
    push_inst(&mut b, OP_CONSTANT, &[3, 12, SCOPE_WORKGROUP]);
    push_inst(&mut b, OP_CONSTANT, &[3, 13, 3]);
    push_inst(&mut b, OP_CONSTANT, &[4, 14, (-1i32) as u32]);
    push_inst(&mut b, OP_CONSTANT, &[5, 15, 0, 0]);
    push_inst(&mut b, OP_CONSTANT, &[5, 16, SCOPE_WORKGROUP, 0]);
    push_inst(
        &mut b,
        OP_CONSTANT,
        &[3, 18, SEM_ACQ_REL | SEM_WORKGROUP_MEM],
    );
    push_inst(
        &mut b,
        OP_CONSTANT,
        &[3, 19, SEM_ACQ_REL | SEM_UNIFORM_MEM | SEM_IMAGE_MEM],
    );
    push_inst(&mut b, OP_CONSTANT, &[3, 20, SEM_ACQUIRE | SEM_RELEASE]);
    push_inst(&mut b, OP_CONSTANT, &[3, 21, SEM_ACQUIRE | SEM_SEQ_CST]);
    push_inst(&mut b, OP_CONSTANT, &[3, 22, SEM_RELEASE | SEM_ACQ_REL]);
    push_inst(&mut b, OP_CONSTANT, &[3, 23, 0x0020]);
    push_inst(&mut b, OP_CONSTANT, &[3, 24, 0x10000]);
    push_inst(
        &mut b,
        OP_CONSTANT,
        &[5, 25, SEM_ACQ_REL | SEM_WORKGROUP_MEM, 0],
    );
    push_inst(&mut b, OP_CONSTANT, &[6, 26, 1.0f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT, &[6, 27, 2.0f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT, &[4, 48, 0]);

    // Aggregate types
    push_inst(&mut b, OP_TYPE_ARRAY, &[28, 6, 12]);
    push_inst(&mut b, OP_TYPE_RUNTIME_ARRAY, &[29, 6]);
    push_inst(&mut b, OP_TYPE_STRUCT, &[30, 6, 7, 28]);
    push_inst(&mut b, OP_TYPE_STRUCT, &[31, 30, 29]);
    push_inst(&mut b, OP_TYPE_STRUCT, &[50, 9]);

    // Pointer types
    push_inst(&mut b, OP_TYPE_POINTER, &[32, SC_STORAGE_BUFFER, 31]);
    push_inst(&mut b, OP_TYPE_POINTER, &[33, SC_STORAGE_BUFFER, 30]);
    push_inst(&mut b, OP_TYPE_POINTER, &[34, SC_STORAGE_BUFFER, 6]);
    push_inst(&mut b, OP_TYPE_POINTER, &[35, SC_STORAGE_BUFFER, 7]);
    push_inst(&mut b, OP_TYPE_POINTER, &[36, SC_STORAGE_BUFFER, 28]);
    push_inst(&mut b, OP_TYPE_POINTER, &[37, SC_PRIVATE, 6]);
    push_inst(&mut b, OP_TYPE_POINTER, &[38, SC_FUNCTION, 30]);
    push_inst(&mut b, OP_TYPE_POINTER, &[39, SC_FUNCTION, 6]);
    push_inst(&mut b, OP_TYPE_POINTER, &[47, SC_STORAGE_BUFFER, 3]);
    push_inst(&mut b, OP_TYPE_POINTER, &[49, SC_STORAGE_BUFFER, 9]);
    push_inst(&mut b, OP_TYPE_POINTER, &[51, SC_STORAGE_BUFFER, 50]);

    // Function type & globals
    push_inst(&mut b, OP_TYPE_FUNCTION, &[40, 1]);
    push_inst(&mut b, OP_VARIABLE, &[32, 43, SC_STORAGE_BUFFER]);
    push_inst(&mut b, OP_VARIABLE, &[37, 44, SC_PRIVATE]);
    push_inst(&mut b, OP_VARIABLE, &[51, 52, SC_STORAGE_BUFFER]);

    // Function definition
    push_inst(&mut b, OP_FUNCTION, &[1, 41, 0, 40]);
    push_inst(&mut b, OP_LABEL, &[42]);
    push_inst(&mut b, OP_VARIABLE, &[38, 45, SC_FUNCTION]);
    emit_fn_body(&mut b);
    push_inst(&mut b, OP_RETURN, &[]);
    push_inst(&mut b, OP_FUNCTION_END, &[]);

    finish_module(b, 200)
}

type NegCase<'a> = (&'a str, Box<dyn Fn(&mut Vec<u32>)>, &'a str);

#[test]
fn rule_a_barriers_32bit_scope_and_semantics() {
    let pos = build_module(|b| {
        push_inst(b, OP_CONTROL_BARRIER, &[12, 12, 18]);
        push_inst(b, OP_CONTROL_BARRIER, &[12, 11, 19]);
        push_inst(b, OP_MEMORY_BARRIER, &[12, 18]);
        push_inst(b, OP_MEMORY_BARRIER, &[11, 19]);
    });
    validate_spirv(&pos).expect("valid barriers must pass");

    let neg_cases: Vec<NegCase<'_>> = vec![
        (
            "ctrl_exec_scope_64bit",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[16, 12, 18])),
            "32-bit integer type",
        ),
        (
            "ctrl_mem_scope_64bit",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[12, 16, 18])),
            "32-bit integer type",
        ),
        (
            "ctrl_sem_64bit",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[12, 12, 25])),
            "32-bit integer type",
        ),
        (
            "ctrl_sem_invalid_bit_0x20",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[12, 12, 23])),
            "invalid memory semantics mask",
        ),
        (
            "ctrl_sem_invalid_bit_0x10000",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[12, 12, 24])),
            "invalid memory semantics mask",
        ),
        (
            "ctrl_sem_conflict_acq_rel",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[12, 12, 20])),
            "conflicting ordering bits",
        ),
        (
            "ctrl_sem_conflict_acq_seq",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[12, 12, 21])),
            "conflicting ordering bits",
        ),
        (
            "ctrl_sem_conflict_rel_acqrel",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[12, 12, 22])),
            "conflicting ordering bits",
        ),
        (
            "ctrl_sem_negative",
            Box::new(|b| push_inst(b, OP_CONTROL_BARRIER, &[12, 12, 14])),
            "invalid memory semantics mask",
        ),
        (
            "mem_scope_64bit",
            Box::new(|b| push_inst(b, OP_MEMORY_BARRIER, &[16, 18])),
            "32-bit integer type",
        ),
        (
            "mem_sem_64bit",
            Box::new(|b| push_inst(b, OP_MEMORY_BARRIER, &[12, 25])),
            "32-bit integer type",
        ),
        (
            "mem_sem_invalid_bit",
            Box::new(|b| push_inst(b, OP_MEMORY_BARRIER, &[12, 23])),
            "invalid memory semantics mask",
        ),
        (
            "mem_sem_conflict",
            Box::new(|b| push_inst(b, OP_MEMORY_BARRIER, &[12, 20])),
            "conflicting ordering bits",
        ),
    ];

    for (name, emit, expected_substr) in neg_cases {
        let words = build_module(|b| emit(b));
        let err = validate_spirv(&words)
            .expect_err(&format!("case {name} must fail validation"))
            .to_string();
        assert!(
            err.contains(expected_substr),
            "case {name}: expected error containing {expected_substr:?}, got {err:?}"
        );
    }
}

#[test]
fn rule_b_composite_construct_extract_insert_hygiene() {
    let pos = build_module(|b| {
        push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
        push_inst(b, OP_COMPOSITE_CONSTRUCT, &[8, 101, 100, 26, 27]);
        push_inst(b, OP_COMPOSITE_CONSTRUCT, &[9, 102, 100, 100]);
        push_inst(b, OP_COMPOSITE_CONSTRUCT, &[28, 103, 26, 27]);
        push_inst(b, OP_COMPOSITE_CONSTRUCT, &[30, 104, 26, 100, 103]);
        push_inst(b, OP_COMPOSITE_EXTRACT, &[6, 105, 104, 1, 1]);
        push_inst(b, OP_COMPOSITE_EXTRACT, &[6, 106, 104, 2, 0]);
        push_inst(b, OP_COMPOSITE_EXTRACT, &[6, 107, 102, 1, 0]);
        push_inst(b, OP_COMPOSITE_INSERT, &[30, 108, 27, 104, 2, 1]);
        push_inst(b, OP_COMPOSITE_INSERT, &[9, 109, 100, 102, 0]);
    });
    validate_spirv(&pos).expect("valid composite operations must pass");

    let neg_cases: Vec<NegCase<'_>> = vec![
        (
            "construct_non_composite_scalar",
            Box::new(|b| push_inst(b, OP_COMPOSITE_CONSTRUCT, &[6, 100, 26])),
            "must be a composite type",
        ),
        (
            "construct_runtime_array_forbidden",
            Box::new(|b| push_inst(b, OP_COMPOSITE_CONSTRUCT, &[29, 100, 26, 27])),
            "must be a composite type",
        ),
        (
            "construct_vec_wrong_lane_count",
            Box::new(|b| push_inst(b, OP_COMPOSITE_CONSTRUCT, &[8, 100, 26, 27])),
            "lane count",
        ),
        (
            "construct_vec_wrong_elem_type",
            Box::new(|b| push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 10])),
            "does not match result vector element type",
        ),
        (
            "construct_mat_wrong_col_count",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[9, 101, 100]);
            }),
            "column count",
        ),
        (
            "construct_mat_wrong_col_type",
            Box::new(|b| push_inst(b, OP_COMPOSITE_CONSTRUCT, &[9, 100, 26, 27])),
            "OpTypeMatrix column type",
        ),
        (
            "construct_array_wrong_len",
            Box::new(|b| push_inst(b, OP_COMPOSITE_CONSTRUCT, &[28, 100, 26])),
            "OpTypeArray",
        ),
        (
            "construct_array_wrong_elem",
            Box::new(|b| push_inst(b, OP_COMPOSITE_CONSTRUCT, &[28, 100, 26, 10])),
            "OpTypeArray element type",
        ),
        (
            "construct_struct_wrong_count",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[30, 101, 26, 100]);
            }),
            "member count",
        ),
        (
            "construct_struct_wrong_member_type",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[30, 101, 26, 100, 26]);
            }),
            "OpTypeStruct member[2]",
        ),
        (
            "extract_vec_oob",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_EXTRACT, &[6, 101, 100, 2]);
            }),
            "out of bounds for OpTypeVector",
        ),
        (
            "extract_mat_oob",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[9, 101, 100, 100]);
                push_inst(b, OP_COMPOSITE_EXTRACT, &[7, 102, 101, 2]);
            }),
            "out of bounds for OpTypeMatrix",
        ),
        (
            "extract_array_oob",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[28, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_EXTRACT, &[6, 101, 100, 2]);
            }),
            "out of bounds for OpTypeArray",
        ),
        (
            "extract_struct_oob",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[28, 101, 26, 27]);
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[30, 102, 26, 100, 101]);
                push_inst(b, OP_COMPOSITE_EXTRACT, &[6, 103, 102, 3]);
            }),
            "out of bounds for OpTypeStruct",
        ),
        (
            "extract_wrong_result_type",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_EXTRACT, &[3, 101, 100, 0]);
            }),
            "result type mismatch",
        ),
        (
            "insert_oob",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[28, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_INSERT, &[28, 101, 26, 100, 2]);
            }),
            "out of bounds for OpTypeArray",
        ),
        (
            "insert_wrong_result_type",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_INSERT, &[8, 101, 26, 100, 0]);
            }),
            "result type mismatch",
        ),
        (
            "insert_wrong_obj_type",
            Box::new(|b| {
                push_inst(b, OP_COMPOSITE_CONSTRUCT, &[7, 100, 26, 27]);
                push_inst(b, OP_COMPOSITE_INSERT, &[7, 101, 10, 100, 0]);
            }),
            "object type mismatch",
        ),
    ];

    for (name, emit, expected_substr) in neg_cases {
        let words = build_module(|b| emit(b));
        let err = validate_spirv(&words)
            .expect_err(&format!("case {name} must fail validation"))
            .to_string();
        assert!(
            err.contains(expected_substr),
            "case {name}: expected error containing {expected_substr:?}, got {err:?}"
        );
    }
}

#[test]
fn rule_c_access_chain_pointer_sc_and_struct_index_hygiene() {
    let pos = build_module(|b| {
        push_inst(b, OP_ACCESS_CHAIN, &[33, 100, 43, 10]);
        push_inst(b, OP_ACCESS_CHAIN, &[34, 101, 43, 10, 10]);
        push_inst(b, OP_ACCESS_CHAIN, &[35, 102, 43, 10, 11]);
        push_inst(b, OP_ACCESS_CHAIN, &[34, 103, 43, 10, 11, 11]);
        push_inst(b, OP_ACCESS_CHAIN, &[36, 104, 43, 10, 12]);
        push_inst(b, OP_IN_BOUNDS_ACCESS_CHAIN, &[34, 105, 43, 10, 12, 11]);
        push_inst(b, OP_ACCESS_CHAIN, &[34, 106, 43, 11, 13]);
        push_inst(b, OP_ACCESS_CHAIN, &[39, 107, 45, 10]);
        push_inst(b, OP_ACCESS_CHAIN, &[34, 108, 52, 10, 10, 11]);
    });
    validate_spirv(&pos).expect("valid access chains must pass");

    let neg_cases: Vec<NegCase<'_>> = vec![
        (
            "ac_base_not_pointer",
            Box::new(|b| push_inst(b, OP_ACCESS_CHAIN, &[34, 100, 26, 10])),
            "must be OpTypePointer",
        ),
        (
            "ac_res_not_pointer",
            Box::new(|b| push_inst(b, OP_ACCESS_CHAIN, &[6, 100, 43, 10])),
            "must be OpTypePointer",
        ),
        (
            "ac_storage_class_mismatch",
            Box::new(|b| push_inst(b, OP_ACCESS_CHAIN, &[37, 100, 43, 10, 10])),
            "storage class mismatch",
        ),
        (
            "ac_struct_non_const_index",
            Box::new(|b| {
                push_inst(b, OP_ACCESS_CHAIN, &[34, 100, 43, 10, 10]);
                push_inst(b, OP_LOAD, &[6, 101, 100]);
                push_inst(b, OP_ACCESS_CHAIN, &[34, 102, 43, 101]);
            }),
            "must be a scalar integer OpConstant (32-bit)",
        ),
        (
            "ac_struct_64bit_const_index",
            Box::new(|b| push_inst(b, OP_ACCESS_CHAIN, &[33, 100, 43, 15])),
            "32-bit integer type",
        ),
        (
            "ac_inbounds_struct_64bit_const_index",
            Box::new(|b| push_inst(b, OP_IN_BOUNDS_ACCESS_CHAIN, &[33, 100, 43, 15])),
            "32-bit integer type",
        ),
        (
            "ac_struct_oob",
            Box::new(|b| push_inst(b, OP_ACCESS_CHAIN, &[34, 100, 43, 12])),
            "out of bounds for OpTypeStruct",
        ),
        (
            "ac_struct_negative",
            Box::new(|b| push_inst(b, OP_ACCESS_CHAIN, &[34, 100, 43, 14])),
            "out of bounds for OpTypeStruct",
        ),
        (
            "ac_vec_non_int_index",
            Box::new(|b| push_inst(b, OP_ACCESS_CHAIN, &[34, 100, 43, 10, 11, 26])),
            "scalar OpTypeInt type",
        ),
        (
            "ac_pointee_mismatch",
            Box::new(|b| push_inst(b, OP_ACCESS_CHAIN, &[35, 100, 43, 10, 10])),
            "result pointee type mismatch",
        ),
    ];

    for (name, emit, expected_substr) in neg_cases {
        let words = build_module(|b| emit(b));
        let err = validate_spirv(&words)
            .expect_err(&format!("case {name} must fail validation"))
            .to_string();
        assert!(
            err.contains(expected_substr),
            "case {name}: expected error containing {expected_substr:?}, got {err:?}"
        );
    }
}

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
    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

fn gen_cs(rng: &mut Rng, idx: usize) -> String {
    let barrier = match rng.pick(4) {
        0 => "GroupMemoryBarrierWithGroupSync();",
        1 => "AllMemoryBarrierWithGroupSync();",
        2 => "DeviceMemoryBarrier();",
        _ => "GroupMemoryBarrier();",
    };
    let k = (idx % 4) + 1;
    let arr_idx = rng.pick(4);
    format!(
        r#"
struct Inner {{ float4 v; uint tag; }};
struct Outer {{ Inner a; float2 p[4]; }};
groupshared Outer gs[4];
RWStructuredBuffer<float4> out_buf : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {{
    uint lane = gtid.x & 3u;
    Outer o;
    o.a.v = float4((float)tid.x, (float){k}, (float){arr_idx}, 1.0);
    o.a.tag = tid.x + {k}u;
    o.p[0] = float2(1.0, 2.0);
    o.p[1] = float2(3.0, 4.0);
    o.p[2] = float2(5.0, 6.0);
    o.p[3] = float2(7.0, 8.0);
    gs[lane] = o;
    {barrier}
    Outer r = gs[(lane + 1u) & 3u];
    float2 q = r.p[{arr_idx}];
    out_buf[tid.x] = float4(r.a.v.x + q.x, r.a.v.y + q.y, (float)r.a.tag, 1.0);
}}
"#
    )
}

fn gen_ps(rng: &mut Rng, idx: usize) -> String {
    let m_idx = rng.pick(2);
    let comp = ["x", "y", "z", "w"][rng.pick(4)];
    let k = (idx % 5) + 1;
    format!(
        r#"
struct Pair {{ float2 lo; float2 hi; }};
struct Packet {{ Pair p[2]; float gain; }};
float4 main(float4 pos : SV_Position) : SV_Target0 {{
    Packet pkt;
    pkt.p[0].lo = pos.xy;
    pkt.p[0].hi = pos.zw;
    pkt.p[1].lo = float2({k}.0, pos.x);
    pkt.p[1].hi = float2(pos.y, 1.0);
    pkt.gain = 0.5;
    float2x2 m = float2x2(pkt.p[{m_idx}].lo, pkt.p[{m_idx}].hi);
    float2 v = mul(m, float2(1.0, pkt.gain));
    float4 c = float4(v, pkt.p[0].lo);
    return float4(c.{comp}, v.x, v.y, 1.0);
}}
"#
    )
}

fn gen_vs(rng: &mut Rng, idx: usize) -> String {
    let s_idx = rng.pick(3);
    let k = (idx % 3) + 1;
    format!(
        r#"
struct VertMeta {{ float4 offsets[3]; float scale; }};
struct VsOut {{ float4 pos : SV_Position; float4 col : TEXCOORD0; }};
VsOut main(uint vid : SV_VertexID) {{
    VertMeta vm;
    vm.offsets[0] = float4(0.0, 0.0, 0.0, 1.0);
    vm.offsets[1] = float4(1.0, 0.0, 0.0, 1.0);
    vm.offsets[2] = float4(0.0, 1.0, 0.0, 1.0);
    vm.scale = (float){k};
    float4 o = vm.offsets[(vid + {s_idx}u) % 3u];
    VsOut r;
    r.pos = float4(o.xy * vm.scale, 0.0, 1.0);
    r.col = float4(o.x, o.y, vm.scale * 0.25, 1.0);
    return r;
}}
"#
    )
}

fn gen_ms(rng: &mut Rng, idx: usize) -> String {
    let a = rng.pick(2);
    let k = (idx % 4) + 1;
    format!(
        r#"
struct MeshVert {{ float4 pos : SV_Position; float4 uv : TEXCOORD0; }};
struct TriData {{ float2 offs[2]; }};
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices MeshVert verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    TriData td;
    td.offs[0] = float2(0.0, 0.0);
    td.offs[1] = float2({k}.0 * 0.1, 0.2);
    float2 o = td.offs[{a}];
    verts[gtid].pos = float4((float)gtid * 0.25 + o.x, o.y, 0.0, 1.0);
    verts[gtid].uv = float4(o, (float)gtid, 1.0);
    if (gtid == 0u) {{
        tris[0] = uint3(0, 1, 2);
    }}
}}
"#
    )
}

fn gen_lib(rng: &mut Rng, idx: usize) -> String {
    let sel = rng.pick(2);
    let k = (idx % 4) + 1;
    format!(
        r#"
struct MatBox {{ float4 c0; float4 c1; }};
[shader("raygeneration")]
void main() {{
    MatBox mb;
    mb.c0 = float4((float){k}, 0.0, 0.0, 1.0);
    mb.c1 = float4(0.0, (float){k}, 0.0, 1.0);
    float4 chosen = ({sel} == 0) ? mb.c0 : mb.c1;
    float2 pair = chosen.xy;
    float4 rebuilt = float4(pair, chosen.z, 1.0);
    if (rebuilt.w < 0.0) {{
        return;
    }}
}}
"#
    )
}

#[test]
fn fuzz_2640_barriers_composites_accesschain_all_stages() {
    let profiles = ["cs_6_6", "ps_6_6", "vs_6_6", "ms_6_5", "lib_6_5"];
    let per_profile = 528usize;
    let mut rng = Rng(0x0571_CAFE_BABE_1337);
    let mut total = 0usize;

    for profile in profiles {
        for i in 0..per_profile {
            let src = match profile {
                "cs_6_6" => gen_cs(&mut rng, i),
                "ps_6_6" => gen_ps(&mut rng, i),
                "vs_6_6" => gen_vs(&mut rng, i),
                "ms_6_5" => gen_ms(&mut rng, i),
                _ => gen_lib(&mut rng, i),
            };
            let opts = HlslCompileOptions {
                entry_point: "main",
                target: profile,
                source_name: "entry571_fuzz.hlsl",
                defines: &[],
                flags: 0,
            };
            let compiled = compile_hlsl_to_spirv(&src, &opts).unwrap_or_else(|e| {
                panic!("compile failed ({profile} #{i}): {e}\n--- HLSL ---\n{src}")
            });
            validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
                panic!("validate pre-opt failed ({profile} #{i}): {e}\n--- HLSL ---\n{src}")
            });
            let (opt1, _) =
                optimize_spirv_with_stats(compiled.spirv.words.clone()).unwrap_or_else(|e| {
                    panic!("optimize pass 1 failed ({profile} #{i}): {e}\n--- HLSL ---\n{src}")
                });
            validate_spirv(&opt1).unwrap_or_else(|e| {
                panic!("validate post-opt failed ({profile} #{i}): {e}\n--- HLSL ---\n{src}")
            });
            let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
                panic!("optimize pass 2 failed ({profile} #{i}): {e}\n--- HLSL ---\n{src}")
            });
            assert_eq!(opt1, opt2, "optimizer not idempotent ({profile} #{i})");
            total += 1;
        }
    }

    assert_eq!(total, 2640);
}
