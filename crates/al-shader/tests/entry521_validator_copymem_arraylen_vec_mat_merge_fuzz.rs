//! Entry #521 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (memory, vector, and linear-algebra opcode hygiene):
//!    `OpCopyMemory` (63), `OpArrayLength` (68), `OpVectorExtractDynamic` (77),
//!    `OpVectorInsertDynamic` (78), `OpTranspose` (84), `OpVectorTimesScalar` (142),
//!    `OpMatrixTimesScalar` (143), `OpOuterProduct` (147), and `OpDot` (148).
//! 2. Strengthened `validate_spirv` Rule B (structured control-flow merge placement & target
//!    hygiene): `OpSelectionMerge` (247) and `OpLoopMerge` (246) placement, distinct header/merge
//!    and continue/merge targets, valid in-function `OpLabel` targets, and unique `MergeBlock`
//!    per function.
//! 3. Cross-stage SM5, DX12U, and binary DXIL parity tests exercising dynamic vector indexing,
//!    `GetDimensions` on `RWStructuredBuffer` (`OpArrayLength`), `transpose`, `dot`, outer-product
//!    math, and nested `switch`/`if`/`for`/`while` structured merges.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`) verifying pre-opt valid, post-opt valid, double-opt byte-for-byte
//!    idempotent, and zero panics.

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_NOP: u16 = 0;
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
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_COPY_MEMORY: u16 = 63;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_VECTOR_EXTRACT_DYNAMIC: u16 = 77;
const OP_VECTOR_INSERT_DYNAMIC: u16 = 78;
const OP_TRANSPOSE: u16 = 84;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_MATRIX_TIMES_SCALAR: u16 = 143;
const OP_OUTER_PRODUCT: u16 = 147;
const OP_DOT: u16 = 148;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;

// Storage classes
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

// Decorations
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BLOCK: u32 = 2;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

// Execution model & mode
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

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

struct SpvBuilder {
    next_id: u32,
    header_caps: Vec<u32>,
    annots: Vec<u32>,
    types: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            header_caps: Vec::new(),
            annots: Vec::new(),
            types: Vec::new(),
            globals: Vec::new(),
            body: Vec::new(),
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_raw(dst: &mut Vec<u32>, op: u16, ops: &[u32]) {
        let wc = (ops.len() + 1) as u32;
        dst.push((wc << 16) | u32::from(op));
        dst.extend_from_slice(ops);
    }

    fn finish(self, entry_fn: u32) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        Self::push_raw(&mut out, OP_CAPABILITY, &[CAP_SHADER]);
        out.extend_from_slice(&self.header_caps);
        Self::push_raw(&mut out, OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, entry_fn];
        ep.extend(encode_str("main"));
        Self::push_raw(&mut out, OP_ENTRY_POINT, &ep);
        Self::push_raw(
            &mut out,
            OP_EXECUTION_MODE,
            &[entry_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        out.extend_from_slice(&self.annots);
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.body);
        out
    }
}

fn make_base_types(b: &mut SpvBuilder, extra_caps: &[u32]) -> BaseIds {
    for &c in extra_caps {
        SpvBuilder::push_raw(&mut b.header_caps, OP_CAPABILITY, &[c]);
    }
    let t_void = b.alloc();
    let t_bool = b.alloc();
    let t_u32 = b.alloc();
    let t_i32 = b.alloc();
    let t_f32 = b.alloc();
    let t_fn = b.alloc();
    let t_v2f = b.alloc();
    let t_v3f = b.alloc();
    let t_v4f = b.alloc();
    let t_v2u = b.alloc();
    let t_m2x3 = b.alloc(); // 2 columns of vec3 -> 3 rows x 2 cols
    let t_m3x2 = b.alloc(); // 3 columns of vec2 -> 2 rows x 3 cols
    let t_m4x4 = b.alloc();
    let t_ptr_fn_f32 = b.alloc();
    let t_ptr_fn_u32 = b.alloc();
    let t_ptr_wg_f32 = b.alloc();

    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VOID, &[t_void]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_BOOL, &[t_bool]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_INT, &[t_u32, 32, 0]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_INT, &[t_i32, 32, 1]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_FLOAT, &[t_f32, 32]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v2f, t_f32, 2]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v3f, t_f32, 3]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v4f, t_f32, 4]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v2u, t_u32, 2]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_MATRIX, &[t_m2x3, t_v3f, 2]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_MATRIX, &[t_m3x2, t_v2f, 3]);
    let t_v4f_col = t_v4f;
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_MATRIX, &[t_m4x4, t_v4f_col, 4]);
    SpvBuilder::push_raw(
        &mut b.types,
        OP_TYPE_POINTER,
        &[t_ptr_fn_f32, SC_FUNCTION, t_f32],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_TYPE_POINTER,
        &[t_ptr_fn_u32, SC_FUNCTION, t_u32],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_TYPE_POINTER,
        &[t_ptr_wg_f32, SC_WORKGROUP, t_f32],
    );

    let c_true = b.alloc();
    let c_u0 = b.alloc();
    let c_u1 = b.alloc();
    let c_i1 = b.alloc();
    let c_f1 = b.alloc();
    let c_v2f = b.alloc();
    let c_v3f = b.alloc();
    let c_v4f = b.alloc();
    let c_v2u = b.alloc();
    let c_m2x3 = b.alloc();
    let c_m3x2 = b.alloc();
    let c_m4x4 = b.alloc();

    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT_TRUE, &[t_bool, c_true]);
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_u32, c_u0, 0]);
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_u32, c_u1, 1]);
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_i32, c_i1, 1]);
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_v2f, c_v2f, c_f1, c_f1],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_v3f, c_v3f, c_f1, c_f1, c_f1],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_v4f, c_v4f, c_f1, c_f1, c_f1, c_f1],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_v2u, c_v2u, c_u0, c_u1],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_m2x3, c_m2x3, c_v3f, c_v3f],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_m3x2, c_m3x2, c_v2f, c_v2f, c_v2f],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_m4x4, c_m4x4, c_v4f, c_v4f, c_v4f, c_v4f],
    );

    BaseIds {
        t_void,
        t_u32,
        t_i32,
        t_f32,
        t_fn,
        t_v2f,
        t_v3f,
        t_v4f,
        t_v2u,
        t_m2x3,
        t_m3x2,
        t_m4x4,
        t_ptr_fn_f32,
        t_ptr_fn_u32,
        t_ptr_wg_f32,
        c_true,
        c_u0,
        c_u1,
        c_i1,
        c_f1,
        c_v2f,
        c_v3f,
        c_v4f,
        c_v2u,
        c_m2x3,
        c_m3x2,
        c_m4x4,
    }
}

#[allow(dead_code)]
struct BaseIds {
    t_void: u32,
    t_u32: u32,
    t_i32: u32,
    t_f32: u32,
    t_fn: u32,
    t_v2f: u32,
    t_v3f: u32,
    t_v4f: u32,
    t_v2u: u32,
    t_m2x3: u32,
    t_m3x2: u32,
    t_m4x4: u32,
    t_ptr_fn_f32: u32,
    t_ptr_fn_u32: u32,
    t_ptr_wg_f32: u32,
    c_true: u32,
    c_u0: u32,
    c_u1: u32,
    c_i1: u32,
    c_f1: u32,
    c_v2f: u32,
    c_v3f: u32,
    c_v4f: u32,
    c_v2u: u32,
    c_m2x3: u32,
    c_m3x2: u32,
    c_m4x4: u32,
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) {
    validate_spirv(words).unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("{label}: opt1 failed: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label}: opt2 failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{label}: double-opt validate_spirv failed: {e}"));
    assert_eq!(
        opt1, opt2,
        "{label}: spv_opt must be byte-for-byte idempotent"
    );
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
    .unwrap_or_else(|e| panic!("{name} ({target}/{entry}) compile failed: {e}\n{src}"))
    .spirv
    .words
}

fn build_with_body<F: FnOnce(&mut SpvBuilder, &BaseIds)>(extra_caps: &[u32], emit: F) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let ids = make_base_types(&mut b, extra_caps);
    let fn_id = b.alloc();
    let lbl = b.alloc();
    SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[ids.t_void, fn_id, 0, ids.t_fn]);
    SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[lbl]);
    emit(&mut b, &ids);
    SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);
    b.finish(fn_id)
}

#[test]
fn entry521_validator_copy_memory_pos_and_neg() {
    // Positive: same Function storage class, cross-storage Workgroup -> Function, and Aligned mask.
    let ok_spv = build_with_body(&[], |b, ids| {
        let wg_var = b.alloc();
        SpvBuilder::push_raw(
            &mut b.globals,
            OP_VARIABLE,
            &[ids.t_ptr_wg_f32, wg_var, SC_WORKGROUP],
        );
        let dst = b.alloc();
        let src = b.alloc();
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VARIABLE,
            &[ids.t_ptr_fn_f32, dst, SC_FUNCTION],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VARIABLE,
            &[ids.t_ptr_fn_f32, src, SC_FUNCTION],
        );
        SpvBuilder::push_raw(&mut b.body, OP_COPY_MEMORY, &[dst, src]);
        SpvBuilder::push_raw(&mut b.body, OP_COPY_MEMORY, &[dst, wg_var]);
        SpvBuilder::push_raw(&mut b.body, OP_COPY_MEMORY, &[dst, src, 0x2, 4, 0x2, 4]);
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    });
    validate_spirv(&ok_spv).expect("valid OpCopyMemory cases should pass");

    // Negative: fewer than 2 operands.
    let bad_arity = build_with_body(&[], |b, ids| {
        let dst = b.alloc();
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VARIABLE,
            &[ids.t_ptr_fn_f32, dst, SC_FUNCTION],
        );
        SpvBuilder::push_raw(&mut b.body, OP_COPY_MEMORY, &[dst]);
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    });
    assert!(
        validate_spirv(&bad_arity).is_err(),
        "short OpCopyMemory must fail"
    );

    // Negative: target is not a pointer.
    let bad_target = build_with_body(&[], |b, ids| {
        let src = b.alloc();
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VARIABLE,
            &[ids.t_ptr_fn_f32, src, SC_FUNCTION],
        );
        SpvBuilder::push_raw(&mut b.body, OP_COPY_MEMORY, &[ids.c_f1, src]);
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    });
    assert!(
        validate_spirv(&bad_target).is_err(),
        "non-pointer target must fail"
    );

    // Negative: source is not a pointer.
    let bad_src = build_with_body(&[], |b, ids| {
        let dst = b.alloc();
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VARIABLE,
            &[ids.t_ptr_fn_f32, dst, SC_FUNCTION],
        );
        SpvBuilder::push_raw(&mut b.body, OP_COPY_MEMORY, &[dst, ids.c_f1]);
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    });
    assert!(
        validate_spirv(&bad_src).is_err(),
        "non-pointer source must fail"
    );

    // Negative: pointee type mismatch (f32 vs u32).
    let bad_mismatch = build_with_body(&[], |b, ids| {
        let dst = b.alloc();
        let src = b.alloc();
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VARIABLE,
            &[ids.t_ptr_fn_f32, dst, SC_FUNCTION],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VARIABLE,
            &[ids.t_ptr_fn_u32, src, SC_FUNCTION],
        );
        SpvBuilder::push_raw(&mut b.body, OP_COPY_MEMORY, &[dst, src]);
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    });
    assert!(
        validate_spirv(&bad_mismatch).is_err(),
        "mismatched pointee types must fail"
    );
}

#[test]
fn entry521_validator_array_length_pos_and_neg() {
    let build_arrlen = |mode: &str| -> Vec<u32> {
        let caps: &[u32] = if mode == "u16_res" { &[CAP_INT16] } else { &[] };
        build_with_body(caps, |b, ids| {
            let t_u16 = if mode == "u16_res" {
                let id = b.alloc();
                SpvBuilder::push_raw(&mut b.types, OP_TYPE_INT, &[id, 16, 0]);
                id
            } else {
                0
            };
            let t_rta = b.alloc();
            SpvBuilder::push_raw(&mut b.types, OP_TYPE_RUNTIME_ARRAY, &[t_rta, ids.t_f32]);
            SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[t_rta, DEC_ARRAY_STRIDE, 4]);

            let t_fixed = b.alloc();
            SpvBuilder::push_raw(&mut b.types, OP_TYPE_ARRAY, &[t_fixed, ids.t_f32, ids.c_u1]);
            SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[t_fixed, DEC_ARRAY_STRIDE, 4]);

            let t_struct = b.alloc();
            match mode {
                "single_ok" | "bad_arity_3" | "bad_arity_5" | "i32_res" | "f32_res" | "u16_res" => {
                    SpvBuilder::push_raw(&mut b.types, OP_TYPE_STRUCT, &[t_struct, t_rta]);
                    SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[t_struct, DEC_BLOCK]);
                    SpvBuilder::push_raw(
                        &mut b.annots,
                        OP_MEMBER_DECORATE,
                        &[t_struct, 0, DEC_OFFSET, 0],
                    );
                }
                "fixed_last" => {
                    SpvBuilder::push_raw(
                        &mut b.types,
                        OP_TYPE_STRUCT,
                        &[t_struct, ids.t_u32, t_fixed],
                    );
                    SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[t_struct, DEC_BLOCK]);
                    SpvBuilder::push_raw(
                        &mut b.annots,
                        OP_MEMBER_DECORATE,
                        &[t_struct, 0, DEC_OFFSET, 0],
                    );
                    SpvBuilder::push_raw(
                        &mut b.annots,
                        OP_MEMBER_DECORATE,
                        &[t_struct, 1, DEC_OFFSET, 4],
                    );
                }
                _ => {
                    SpvBuilder::push_raw(
                        &mut b.types,
                        OP_TYPE_STRUCT,
                        &[t_struct, ids.t_u32, t_rta],
                    );
                    SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[t_struct, DEC_BLOCK]);
                    SpvBuilder::push_raw(
                        &mut b.annots,
                        OP_MEMBER_DECORATE,
                        &[t_struct, 0, DEC_OFFSET, 0],
                    );
                    SpvBuilder::push_raw(
                        &mut b.annots,
                        OP_MEMBER_DECORATE,
                        &[t_struct, 1, DEC_OFFSET, 4],
                    );
                }
            }

            let t_ptr_ssbo = b.alloc();
            SpvBuilder::push_raw(
                &mut b.types,
                OP_TYPE_POINTER,
                &[t_ptr_ssbo, SC_STORAGE_BUFFER, t_struct],
            );
            let ssbo_var = b.alloc();
            SpvBuilder::push_raw(
                &mut b.globals,
                OP_VARIABLE,
                &[t_ptr_ssbo, ssbo_var, SC_STORAGE_BUFFER],
            );
            SpvBuilder::push_raw(
                &mut b.annots,
                OP_DECORATE,
                &[ssbo_var, DEC_DESCRIPTOR_SET, 0],
            );
            SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[ssbo_var, DEC_BINDING, 0]);

            let t_ptr_rta = b.alloc();
            SpvBuilder::push_raw(
                &mut b.types,
                OP_TYPE_POINTER,
                &[t_ptr_rta, SC_STORAGE_BUFFER, t_rta],
            );
            let rta_var = b.alloc();
            if mode == "non_struct_ptr" {
                SpvBuilder::push_raw(
                    &mut b.globals,
                    OP_VARIABLE,
                    &[t_ptr_rta, rta_var, SC_STORAGE_BUFFER],
                );
                SpvBuilder::push_raw(
                    &mut b.annots,
                    OP_DECORATE,
                    &[rta_var, DEC_DESCRIPTOR_SET, 0],
                );
                SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[rta_var, DEC_BINDING, 1]);
            }

            let res = b.alloc();
            match mode {
                "single_ok" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_u32, res, ssbo_var, 0],
                ),
                "header_ok" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_u32, res, ssbo_var, 1],
                ),
                "bad_arity_3" => {
                    SpvBuilder::push_raw(&mut b.body, OP_ARRAY_LENGTH, &[ids.t_u32, res, ssbo_var])
                }
                "bad_arity_5" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_u32, res, ssbo_var, 0, 0],
                ),
                "i32_res" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_i32, res, ssbo_var, 0],
                ),
                "f32_res" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_f32, res, ssbo_var, 0],
                ),
                "u16_res" => {
                    SpvBuilder::push_raw(&mut b.body, OP_ARRAY_LENGTH, &[t_u16, res, ssbo_var, 0])
                }
                "non_ptr" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_u32, res, ids.c_u0, 1],
                ),
                "non_struct_ptr" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_u32, res, rta_var, 0],
                ),
                "not_last" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_u32, res, ssbo_var, 0],
                ),
                "oob_member" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_u32, res, ssbo_var, 2],
                ),
                "fixed_last" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_ARRAY_LENGTH,
                    &[ids.t_u32, res, ssbo_var, 1],
                ),
                _ => unreachable!(),
            }
            SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
        })
    };

    validate_spirv(&build_arrlen("single_ok")).expect("single runtime array member should pass");
    validate_spirv(&build_arrlen("header_ok"))
        .expect("header + trailing runtime array should pass");
    for neg in [
        "bad_arity_3",
        "bad_arity_5",
        "i32_res",
        "f32_res",
        "u16_res",
        "non_ptr",
        "non_struct_ptr",
        "not_last",
        "oob_member",
        "fixed_last",
    ] {
        assert!(
            validate_spirv(&build_arrlen(neg)).is_err(),
            "OpArrayLength negative case '{neg}' must fail"
        );
    }
}

#[test]
fn entry521_validator_vector_extract_insert_dynamic_pos_and_neg() {
    let ok_spv = build_with_body(&[], |b, ids| {
        let e1 = b.alloc();
        let e2 = b.alloc();
        let i1 = b.alloc();
        let i2 = b.alloc();
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VECTOR_EXTRACT_DYNAMIC,
            &[ids.t_f32, e1, ids.c_v4f, ids.c_u1],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VECTOR_EXTRACT_DYNAMIC,
            &[ids.t_f32, e2, ids.c_v4f, ids.c_i1],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VECTOR_INSERT_DYNAMIC,
            &[ids.t_v4f, i1, ids.c_v4f, e1, ids.c_u1],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VECTOR_INSERT_DYNAMIC,
            &[ids.t_v4f, i2, i1, e2, ids.c_i1],
        );
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    });
    validate_spirv(&ok_spv).expect("valid dynamic vector extract/insert should pass");

    let neg_extract = |ops_kind: &str| {
        build_with_body(&[], |b, ids| {
            let r = b.alloc();
            match ops_kind {
                "short" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_EXTRACT_DYNAMIC,
                    &[ids.t_f32, r, ids.c_v4f],
                ),
                "long" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_EXTRACT_DYNAMIC,
                    &[ids.t_f32, r, ids.c_v4f, ids.c_u0, ids.c_u1],
                ),
                "non_vec" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_EXTRACT_DYNAMIC,
                    &[ids.t_f32, r, ids.c_f1, ids.c_u0],
                ),
                "float_idx" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_EXTRACT_DYNAMIC,
                    &[ids.t_f32, r, ids.c_v4f, ids.c_f1],
                ),
                "vec_idx" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_EXTRACT_DYNAMIC,
                    &[ids.t_f32, r, ids.c_v4f, ids.c_v2u],
                ),
                "bad_res" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_EXTRACT_DYNAMIC,
                    &[ids.t_u32, r, ids.c_v4f, ids.c_u0],
                ),
                _ => unreachable!(),
            }
            SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
        })
    };
    for k in [
        "short",
        "long",
        "non_vec",
        "float_idx",
        "vec_idx",
        "bad_res",
    ] {
        assert!(
            validate_spirv(&neg_extract(k)).is_err(),
            "OpVectorExtractDynamic negative '{k}' must fail"
        );
    }

    let neg_insert = |ops_kind: &str| {
        build_with_body(&[], |b, ids| {
            let r = b.alloc();
            match ops_kind {
                "short" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_INSERT_DYNAMIC,
                    &[ids.t_v4f, r, ids.c_v4f, ids.c_f1],
                ),
                "long" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_INSERT_DYNAMIC,
                    &[ids.t_v4f, r, ids.c_v4f, ids.c_f1, ids.c_u0, ids.c_u1],
                ),
                "non_vec" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_INSERT_DYNAMIC,
                    &[ids.t_f32, r, ids.c_f1, ids.c_f1, ids.c_u0],
                ),
                "bad_comp" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_INSERT_DYNAMIC,
                    &[ids.t_v4f, r, ids.c_v4f, ids.c_u1, ids.c_u0],
                ),
                "float_idx" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_INSERT_DYNAMIC,
                    &[ids.t_v4f, r, ids.c_v4f, ids.c_f1, ids.c_f1],
                ),
                "bad_res" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_INSERT_DYNAMIC,
                    &[ids.t_v3f, r, ids.c_v4f, ids.c_f1, ids.c_u0],
                ),
                _ => unreachable!(),
            }
            SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
        })
    };
    for k in [
        "short",
        "long",
        "non_vec",
        "bad_comp",
        "float_idx",
        "bad_res",
    ] {
        assert!(
            validate_spirv(&neg_insert(k)).is_err(),
            "OpVectorInsertDynamic negative '{k}' must fail"
        );
    }
}

#[test]
fn entry521_validator_transpose_and_linalg_pos_and_neg() {
    let ok_spv = build_with_body(&[CAP_FLOAT16], |b, ids| {
        let t_f16 = b.alloc();
        let t_v2h = b.alloc();
        let t_v3h = b.alloc();
        let t_m2x3h = b.alloc();
        let t_m3x2h = b.alloc();
        let c_f16 = b.alloc();
        let c_v2h = b.alloc();
        let c_v3h = b.alloc();
        let c_m2x3h = b.alloc();
        SpvBuilder::push_raw(&mut b.types, OP_TYPE_FLOAT, &[t_f16, 16]);
        SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v2h, t_f16, 2]);
        SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v3h, t_f16, 3]);
        SpvBuilder::push_raw(&mut b.types, OP_TYPE_MATRIX, &[t_m2x3h, t_v3h, 2]);
        SpvBuilder::push_raw(&mut b.types, OP_TYPE_MATRIX, &[t_m3x2h, t_v2h, 3]);
        SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_f16, c_f16, 0x3C00]);
        SpvBuilder::push_raw(
            &mut b.types,
            OP_CONSTANT_COMPOSITE,
            &[t_v2h, c_v2h, c_f16, c_f16],
        );
        SpvBuilder::push_raw(
            &mut b.types,
            OP_CONSTANT_COMPOSITE,
            &[t_v3h, c_v3h, c_f16, c_f16, c_f16],
        );
        SpvBuilder::push_raw(
            &mut b.types,
            OP_CONSTANT_COMPOSITE,
            &[t_m2x3h, c_m2x3h, c_v3h, c_v3h],
        );

        let tr1 = b.alloc();
        let tr2 = b.alloc();
        let tr3 = b.alloc();
        let vs1 = b.alloc();
        let vs2 = b.alloc();
        let ms1 = b.alloc();
        let ms2 = b.alloc();
        let op1 = b.alloc();
        let op2 = b.alloc();
        let dt1 = b.alloc();
        let dt2 = b.alloc();

        SpvBuilder::push_raw(&mut b.body, OP_TRANSPOSE, &[ids.t_m3x2, tr1, ids.c_m2x3]);
        SpvBuilder::push_raw(&mut b.body, OP_TRANSPOSE, &[ids.t_m4x4, tr2, ids.c_m4x4]);
        SpvBuilder::push_raw(&mut b.body, OP_TRANSPOSE, &[t_m3x2h, tr3, c_m2x3h]);
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VECTOR_TIMES_SCALAR,
            &[ids.t_v3f, vs1, ids.c_v3f, ids.c_f1],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_VECTOR_TIMES_SCALAR,
            &[t_v3h, vs2, c_v3h, c_f16],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_MATRIX_TIMES_SCALAR,
            &[ids.t_m2x3, ms1, ids.c_m2x3, ids.c_f1],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_MATRIX_TIMES_SCALAR,
            &[t_m2x3h, ms2, c_m2x3h, c_f16],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_OUTER_PRODUCT,
            &[ids.t_m2x3, op1, ids.c_v3f, ids.c_v2f],
        );
        SpvBuilder::push_raw(&mut b.body, OP_OUTER_PRODUCT, &[t_m2x3h, op2, c_v3h, c_v2h]);
        SpvBuilder::push_raw(&mut b.body, OP_DOT, &[ids.t_f32, dt1, ids.c_v3f, ids.c_v3f]);
        SpvBuilder::push_raw(&mut b.body, OP_DOT, &[t_f16, dt2, c_v3h, c_v3h]);
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    });
    validate_spirv(&ok_spv).expect("valid transpose and linalg ops should pass");

    let run_neg = |kind: &str| {
        build_with_body(&[CAP_FLOAT16], |b, ids| {
            let t_f16 = b.alloc();
            let t_v3h = b.alloc();
            let t_m3x2h = b.alloc();
            let c_f16 = b.alloc();
            let c_v3h = b.alloc();
            SpvBuilder::push_raw(&mut b.types, OP_TYPE_FLOAT, &[t_f16, 16]);
            SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v3h, t_f16, 3]);
            let t_v2h = b.alloc();
            SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v2h, t_f16, 2]);
            SpvBuilder::push_raw(&mut b.types, OP_TYPE_MATRIX, &[t_m3x2h, t_v2h, 3]);
            SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_f16, c_f16, 0x3C00]);
            SpvBuilder::push_raw(
                &mut b.types,
                OP_CONSTANT_COMPOSITE,
                &[t_v3h, c_v3h, c_f16, c_f16, c_f16],
            );
            let r = b.alloc();
            match kind {
                "tr_short" => SpvBuilder::push_raw(&mut b.body, OP_TRANSPOSE, &[ids.t_m3x2, r]),
                "tr_non_mat" => {
                    SpvBuilder::push_raw(&mut b.body, OP_TRANSPOSE, &[ids.t_m3x2, r, ids.c_v3f])
                }
                "tr_bad_res" => {
                    SpvBuilder::push_raw(&mut b.body, OP_TRANSPOSE, &[ids.t_v3f, r, ids.c_m2x3])
                }
                "tr_bad_dims" => {
                    SpvBuilder::push_raw(&mut b.body, OP_TRANSPOSE, &[ids.t_m2x3, r, ids.c_m2x3])
                }
                "tr_bad_prec" => {
                    SpvBuilder::push_raw(&mut b.body, OP_TRANSPOSE, &[t_m3x2h, r, ids.c_m2x3])
                }
                "vs_short" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_TIMES_SCALAR,
                    &[ids.t_v3f, r, ids.c_v3f],
                ),
                "vs_int_scalar" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_TIMES_SCALAR,
                    &[ids.t_v3f, r, ids.c_v3f, ids.c_u1],
                ),
                "vs_vec_scalar" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_TIMES_SCALAR,
                    &[ids.t_v3f, r, ids.c_v3f, ids.c_v3f],
                ),
                "vs_bad_prec" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_TIMES_SCALAR,
                    &[ids.t_v3f, r, ids.c_v3f, c_f16],
                ),
                "vs_bad_res" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_VECTOR_TIMES_SCALAR,
                    &[ids.t_v4f, r, ids.c_v3f, ids.c_f1],
                ),
                "ms_non_mat" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_MATRIX_TIMES_SCALAR,
                    &[ids.t_v3f, r, ids.c_v3f, ids.c_f1],
                ),
                "ms_int_scalar" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_MATRIX_TIMES_SCALAR,
                    &[ids.t_m2x3, r, ids.c_m2x3, ids.c_u1],
                ),
                "ms_bad_prec" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_MATRIX_TIMES_SCALAR,
                    &[ids.t_m2x3, r, ids.c_m2x3, c_f16],
                ),
                "ms_bad_res" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_MATRIX_TIMES_SCALAR,
                    &[ids.t_m3x2, r, ids.c_m2x3, ids.c_f1],
                ),
                "op_non_vec" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_OUTER_PRODUCT,
                    &[ids.t_m2x3, r, ids.c_f1, ids.c_v2f],
                ),
                "op_bad_res" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_OUTER_PRODUCT,
                    &[ids.t_v3f, r, ids.c_v3f, ids.c_v2f],
                ),
                "op_swapped" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_OUTER_PRODUCT,
                    &[ids.t_m3x2, r, ids.c_v3f, ids.c_v2f],
                ),
                "op_bad_prec" => SpvBuilder::push_raw(
                    &mut b.body,
                    OP_OUTER_PRODUCT,
                    &[ids.t_m2x3, r, c_v3h, ids.c_v2f],
                ),
                "dot_non_vec" => {
                    SpvBuilder::push_raw(&mut b.body, OP_DOT, &[ids.t_f32, r, ids.c_f1, ids.c_v3f])
                }
                "dot_bad_res_ty" => {
                    SpvBuilder::push_raw(&mut b.body, OP_DOT, &[ids.t_u32, r, ids.c_v3f, ids.c_v3f])
                }
                "dot_len_mismatch" => {
                    SpvBuilder::push_raw(&mut b.body, OP_DOT, &[ids.t_f32, r, ids.c_v2f, ids.c_v3f])
                }
                "dot_bad_prec" => {
                    SpvBuilder::push_raw(&mut b.body, OP_DOT, &[ids.t_f32, r, ids.c_v3f, c_v3h])
                }
                "dot_res_prec" => {
                    SpvBuilder::push_raw(&mut b.body, OP_DOT, &[t_f16, r, ids.c_v3f, ids.c_v3f])
                }
                _ => unreachable!(),
            }
            SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
        })
    };

    for neg in [
        "tr_short",
        "tr_non_mat",
        "tr_bad_res",
        "tr_bad_dims",
        "tr_bad_prec",
        "vs_short",
        "vs_int_scalar",
        "vs_vec_scalar",
        "vs_bad_prec",
        "vs_bad_res",
        "ms_non_mat",
        "ms_int_scalar",
        "ms_bad_prec",
        "ms_bad_res",
        "op_non_vec",
        "op_bad_res",
        "op_swapped",
        "op_bad_prec",
        "dot_non_vec",
        "dot_bad_res_ty",
        "dot_len_mismatch",
        "dot_bad_prec",
        "dot_res_prec",
    ] {
        assert!(
            validate_spirv(&run_neg(neg)).is_err(),
            "transpose/linalg negative '{neg}' must fail"
        );
    }
}

#[test]
fn entry521_validator_structured_merge_placement_and_targets_pos_and_neg() {
    // Positive: SelectionMerge->BranchConditional, SelectionMerge->Switch,
    // LoopMerge->Branch, LoopMerge->BranchConditional, self-loop (continue == header, merge != header).
    let ok_spv = {
        let mut b = SpvBuilder::new();
        let ids = make_base_types(&mut b, &[]);
        let fn_id = b.alloc();
        let l_entry = b.alloc();
        let l_then = b.alloc();
        let l_sel_m = b.alloc();
        let l_sw_case = b.alloc();
        let l_sw_m = b.alloc();
        let l_loop_h = b.alloc();
        let l_loop_b = b.alloc();
        let l_loop_c = b.alloc();
        let l_loop_m = b.alloc();
        let l_self_h = b.alloc();
        let l_self_m = b.alloc();

        SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[ids.t_void, fn_id, 0, ids.t_fn]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_entry]);
        SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l_sel_m, 0]);
        SpvBuilder::push_raw(
            &mut b.body,
            OP_BRANCH_CONDITIONAL,
            &[ids.c_true, l_then, l_sel_m],
        );
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_then]);
        SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_sel_m]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_sel_m]);
        SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l_sw_m, 0]);
        SpvBuilder::push_raw(&mut b.body, OP_SWITCH, &[ids.c_u0, l_sw_m, 1, l_sw_case]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_sw_case]);
        SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_sw_m]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_sw_m]);
        SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_loop_h]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_loop_h]);
        SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l_loop_m, l_loop_c, 0]);
        SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_loop_b]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_loop_b]);
        SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_loop_c]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_loop_c]);
        SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_loop_h]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_loop_m]);
        SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_self_h]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_self_h]);
        SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l_self_m, l_self_h, 0]);
        SpvBuilder::push_raw(
            &mut b.body,
            OP_BRANCH_CONDITIONAL,
            &[ids.c_true, l_self_h, l_self_m],
        );
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_self_m]);
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
        SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);
        b.finish(fn_id)
    };
    validate_spirv(&ok_spv).expect("valid structured merges should pass");

    let run_merge_neg = |kind: &str| -> Vec<u32> {
        let mut b = SpvBuilder::new();
        let ids = make_base_types(&mut b, &[]);
        let fn_id = b.alloc();
        let fn2_id = b.alloc();
        let l0 = b.alloc();
        let l1 = b.alloc();
        let l2 = b.alloc();
        let l3 = b.alloc();
        let l_other = b.alloc();
        let ghost = b.next_id + 10;

        SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[ids.t_void, fn_id, 0, ids.t_fn]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l0]);
        match kind {
            "sel_nop" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l1, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_NOP, &[]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l1, l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "sel_branch" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l1, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "sel_arity_1" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l1, l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "sel_arity_3" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l1, 0, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l1, l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "sel_merge_eq_header" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l0, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l0, l0]);
            }
            "sel_undef_merge" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[ghost, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l1, l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "sel_other_fn_label" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l_other, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l1, l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "loop_nop" => {
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l2, l1, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_NOP, &[]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l0]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l2]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "loop_switch" => {
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l2, l1, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_SWITCH, &[ids.c_u0, l2]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l0]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l2]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "loop_arity_2" => {
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l2, l1]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l0]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l2]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "loop_merge_eq_header" => {
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l0, l1, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l0]);
            }
            "loop_merge_eq_cont" => {
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l1, l1, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "loop_undef_cont" => {
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l1, ghost, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "dup_sel_sel" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l2, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l1, l2]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l2, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l2, l2]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l2]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "dup_sel_loop" => {
                SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l2, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l1, l2]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l2, l1, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH_CONDITIONAL, &[ids.c_true, l1, l2]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l2]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            "dup_loop_loop" => {
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l2, l1, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l1]);
                SpvBuilder::push_raw(&mut b.body, OP_LOOP_MERGE, &[l2, l3, 0]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l3]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l3]);
                SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l0]);
                SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l2]);
                SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            }
            _ => unreachable!(),
        }
        SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);
        if kind == "sel_other_fn_label" {
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[ids.t_void, fn2_id, 0, ids.t_fn]);
            SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_other]);
            SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);
        }
        b.finish(fn_id)
    };

    for neg in [
        "sel_nop",
        "sel_branch",
        "sel_arity_1",
        "sel_arity_3",
        "sel_merge_eq_header",
        "sel_undef_merge",
        "sel_other_fn_label",
        "loop_nop",
        "loop_switch",
        "loop_arity_2",
        "loop_merge_eq_header",
        "loop_merge_eq_cont",
        "loop_undef_cont",
        "dup_sel_sel",
        "dup_sel_loop",
        "dup_loop_loop",
    ] {
        assert!(
            validate_spirv(&run_merge_neg(neg)).is_err(),
            "structured merge negative '{neg}' must fail"
        );
    }
}

#[test]
fn entry521_sm5_and_dx12u_cross_stage_parity() {
    let cs_src = r#"
cbuffer P : register(b0) {
    float4 gA;
    float4 gB;
    uint gIdx;
    uint gMode;
    uint gPad0;
    uint gPad1;
};
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint num = 0u;
    uint stride = 0u;
    gOut.GetDimensions(num, stride);
    float4 v = gA;
    float picked = v[gIdx & 3u];
    v[gIdx & 3u] = picked + gB.x;
    float2x3 m = float2x3(gA.xyz, gB.xyz);
    float3x2 mt = transpose(m);
    float d = dot(v.xyz, gB.xyz) + mt[0].x + (float)num * 0.001 + (float)stride * 0.001;
    // Outer product terms
    float3x3 outer_m = float3x3(v.xyz * gB.x, v.xyz * gB.y, v.xyz * gB.z);
    d += outer_m[1].y;
    uint acc = 0u;
    switch (gMode & 3u) {
        case 0u:
            for (uint i = 0u; i < 3u; ++i) {
                if ((i + gIdx) > 1u) {
                    acc += i;
                }
            }
            break;
        case 1u: {
            uint k = 0u;
            while (k < 2u) {
                acc += k + 1u;
                k += 1u;
            }
            break;
        }
        default:
            acc = 7u;
            break;
    }
    gOut[dtid.x] = float4(d, picked, (float)acc, v.w);
}
"#;
    let sm5_spv = compile_hlsl(cs_src, "CSMain", "cs_5_0", "e521_sm5_cs");
    check_spirv_and_double_opt(&sm5_spv, "e521_sm5_cs");
    let dx12u_spv = compile_hlsl(cs_src, "CSMain", "cs_6_6", "e521_dx12u_cs");
    check_spirv_and_double_opt(&dx12u_spv, "e521_dx12u_cs");

    let ps_src = r#"
cbuffer P : register(b0) { float4 gA; float4 gB; uint gIdx; uint gMode; uint gP0; uint gP1; };
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float4 v = gA + pos * 0.001;
    float e = v[gIdx & 3u];
    v[(gIdx + 1u) & 3u] = e * 0.5;
    float2x3 m = float2x3(v.xyz, gB.xyz);
    float3x2 mt = transpose(m);
    float acc = dot(v.xyz, gB.xyz) + mt[2].x;
    switch (gMode & 1u) {
        case 0u:
            if (e > 0.0) { acc += 1.0; }
            break;
        default:
            for (uint i = 0u; i < 2u; ++i) { acc += (float)i; }
            break;
    }
    return float4(acc, e, v.z, 1.0);
}
"#;
    check_spirv_and_double_opt(
        &compile_hlsl(ps_src, "PSMain", "ps_6_6", "e521_ps_6_6"),
        "e521_ps_6_6",
    );

    let ms_src = r#"
cbuffer P : register(b0) { float4 gA; float4 gB; uint gIdx; uint gMode; uint gP0; uint gP1; };
struct MV { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void MSMain(uint gtid : SV_GroupIndex, out vertices MV v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    float4 vec = gA;
    float picked = vec[gIdx & 3u];
    float2x3 m = float2x3(gA.xyz, gB.xyz);
    float3x2 mt = transpose(m);
    float d = dot(vec.xyz, gB.xyz) + mt[1].y;
    v[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    v[gtid].col = float4(d, picked, 0.0, 1.0);
    if (gtid == 0u) { t[0] = uint3(0u, 1u, 2u); }
}
"#;
    check_spirv_and_double_opt(
        &compile_hlsl(ms_src, "MSMain", "ms_6_5", "e521_ms_6_5"),
        "e521_ms_6_5",
    );

    let as_src = r#"
cbuffer P : register(b0) { float4 gA; float4 gB; uint gIdx; uint gMode; uint gP0; uint gP1; };
struct Pay { uint v; };
groupshared Pay gPay;
[numthreads(1, 1, 1)]
void ASMain(uint gtid : SV_GroupIndex) {
    float4 vec = gA;
    float2x3 m = float2x3(gA.xyz, gB.xyz);
    float3x2 mt = transpose(m);
    uint k = 0u;
    while (k < 2u) { k += 1u; }
    gPay.v = (uint)(dot(vec.xyz, gB.xyz) + mt[0].x) + gtid + k;
    DispatchMesh(1, 1, 1, gPay);
}
"#;
    check_spirv_and_double_opt(
        &compile_hlsl(as_src, "ASMain", "as_6_5", "e521_as_6_5"),
        "e521_as_6_5",
    );

    let lib_src = r#"
cbuffer P : register(b0) { float4 gA; float4 gB; uint gIdx; uint gMode; uint gP0; uint gP1; };
RWStructuredBuffer<float4> gOut : register(u0);
[shader("raygeneration")]
void RayGenMain() {
    uint num = 0u;
    uint stride = 0u;
    gOut.GetDimensions(num, stride);
    uint2 px = DispatchRaysIndex().xy;
    float4 vec = gA;
    float2x3 m = float2x3(gA.xyz, gB.xyz);
    float3x2 mt = transpose(m);
    float d = dot(vec.xyz, gB.xyz) + mt[0].y + (float)num * 0.001 + (float)stride * 0.001;
    gOut[px.x + px.y] = float4(d, vec[gIdx & 3u], 0.0, 1.0);
}
"#;
    check_spirv_and_double_opt(
        &compile_hlsl(lib_src, "RayGenMain", "lib_6_5", "e521_lib_6_5"),
        "e521_lib_6_5",
    );
}

// Synthetic LLVM 3.7 binary DXIL helpers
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
const TYPE_CODE_STRUCT_ANON: u32 = 18;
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
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_CALL: u32 = 34;

const DXOP_DOT3_F32: u32 = 55;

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
fn entry521_binary_dxil_dot_and_merge_parity() {
    let mut bw = BitcodeWriter::new();
    let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let bi = bw.enter_subblock(4, BLOCKINFO_BLOCK_ID, 2);
    bw.write_unabbrev(2, BLOCKINFO_CODE_SETBID, &[12]);
    bw.end_subblock(4, bi);

    // Types: 0 void, 1 i32, 2 f32, 3 i1, 4 fn() void,
    //        5 fn(i32, f32, f32, f32, f32, f32, f32)->f32, 6 {i32,i32}
    let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[7]);
    bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    bw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 2, 2, 2, 2, 2, 2]); // 5
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 1, 1]); // 6
    bw.end_subblock(4, tb);

    bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1: dx.op.dot3.f32

    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    bw.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DOT3_F32))],
    ); // 2
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 3: true
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // f32
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 4
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]); // 5
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(3.0f32.to_bits())]); // 6
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [(0u64, "main"), (1, "dx.op.dot3.f32")] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_str(&mut bw, 4, "cs"); // 0
    md_val(&mut bw, 4, 1, 4); // 1: i32
    md_node(&mut bw, 4, &[1, 2, 2]); // 2: cs_6_0
    md_named(&mut bw, 4, "dx.shaderModel", &[2]);
    md_str(&mut bw, 4, "main"); // 3
    md_val(&mut bw, 4, 4, 0); // 4: fn main
    md_node(&mut bw, 4, &[5, 4, 0, 0, 0]); // 5
    md_named(&mut bw, 4, "dx.entryPoints", &[5]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);
    // Entry block 0: conditional branch to block 1 or 2.
    bw.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(7, 3)]);
    // Block 1: dot3(1,2,3, 3,2,1) -> branch to block 2.
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(7, 1),
            rel(7, 2),
            rel(7, 4),
            rel(7, 5),
            rel(7, 6),
            rel(7, 6),
            rel(7, 5),
            rel(7, 4),
        ],
    );
    bw.write_unabbrev(4, FUNC_CODE_INST_BR, &[2]);
    // Block 2: merge & return.
    bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    bw.end_subblock(4, fb);
    bw.end_subblock(2, mb);

    let bc = bw.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    let container = build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (lowered, _) = compile_dxil_to_spirv(
        &container,
        "e521_dxil_dot_merge",
        WaveTarget::Wave32,
        None,
        (32, 1, 1),
        None,
    )
    .expect("binary DXIL dot3+merge cs_6_0 should compile cleanly");
    check_spirv_and_double_opt(&lowered.spirv.words, "e521_dxil_dot_merge");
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
    let vec_part = match rng.gen_range(4) {
        0 => "float4 fv = gA; uint vi = gIdx & 3u; float vp = fv[vi]; fv[vi] = vp + gB.x * 0.25;",
        1 => "float4 fv = gB; uint vi = (gIdx + 1u) & 3u; float vp = fv[vi]; fv[(vi + 1u) & 3u] = vp + gA.y;",
        2 => "float4 fv = gA + gB * 0.5; float vp = fv[gMode & 3u]; fv[gIdx & 3u] = vp * 1.25;",
        _ => "float4 fv = float4(gA.xy, gB.zw); float vp = fv[(gIdx ^ gMode) & 3u]; fv[gMode & 3u] = vp;",
    };
    let mat_part = match rng.gen_range(4) {
        0 => "float2x3 m = float2x3(fv.xyz, gB.xyz); float3x2 mt = transpose(m); float lm = dot(fv.xyz, gB.xyz) + mt[0].x;",
        1 => "float3x2 m = float3x2(fv.xy, gA.yz, gB.zx); float2x3 mt = transpose(m); float lm = dot(fv.xy, gB.xy) + mt[1].z;",
        2 => "float4x4 m = float4x4(fv, gA, gB, fv + gA); float4x4 mt = transpose(m); float lm = dot(fv, gB) + mt[2].w;",
        _ => "float2x2 m = float2x2(fv.xy, gB.xy); float2x2 mt = transpose(m); float lm = dot(fv.xyz, gA.xyz) + mt[0].y;",
    };
    let cfg_part = match rng.gen_range(5) {
        0 => "uint c = 0u; if (gMode > 0u) { c = 1u; if ((gIdx & 1u) != 0u) { c += 2u; } } else { c = 4u; }",
        1 => "uint c = 0u; switch (gMode & 3u) { case 0u: c = 1u; break; case 1u: c = 3u; break; default: c = 5u; break; }",
        2 => "uint c = 0u; for (uint i = 0u; i < 3u; ++i) { if (i == (gIdx & 1u)) { c += 1u; } else { c += i; } }",
        3 => "uint c = 0u; uint k = 0u; while (k < 2u) { c += (k + gMode) & 3u; k += 1u; }",
        _ => "uint c = 0u; switch (gIdx & 1u) { case 0u: for (uint j = 0u; j < 2u; ++j) { c += j; } break; default: if (gMode > 2u) { c = 9u; } break; }",
    };
    format!("{vec_part}\n    {mat_part}\n    {cfg_part}\n    float4 acc = float4(lm, vp, (float)c, fv.w);")
}

#[test]
fn entry521_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE521_2640_51A7_9C0D);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
cbuffer FuzzVecMatMerge : register(b0) {
    float4 gA;
    float4 gB;
    uint gIdx;
    uint gMode;
    uint gPad0;
    uint gPad1;
};
"#;
    let mut total = 0usize;
    for (target, entry) in stages {
        for case_idx in 0..528usize {
            let body = gen_fuzz_body(&mut rng);
            let src = match target {
                "cs_6_6" => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    {body}\n    uint n = 0u; uint s = 0u; gOut.GetDimensions(n, s);\n    gOut[dtid.x] = acc + float4((float)n * 0.0001, (float)s * 0.0001, 0.0, 0.0);\n}}\n"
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
            let label = format!("e521_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
