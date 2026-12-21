//! Entry #540 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (pointer, function, struct, image, sampled-image
//!    type hygiene):
//!    - `OpTypePointer` (32): pointee type must be a declared type and never `OpTypeFunction`.
//!    - `OpTypeFunction` (33): return type and every parameter type must be declared types
//!      and never `OpTypeFunction`.
//!    - `OpTypeStruct` (30): every member type must be a declared type (never `OpTypeVoid`
//!      or `OpTypeFunction`), and `OpTypeRuntimeArray` is only allowed as the last member.
//!    - `OpTypeImage` (25): requires >= 8 operands, `SampledType` must be `OpTypeFloat`,
//!      `OpTypeInt`, or `OpTypeVoid`, `Dim` must be in `0..=6`, and `Sampled` in `0..=2`.
//!    - `OpTypeSampledImage` (27): exact 2 operands, wrapped type must be `OpTypeImage`.
//! 2. Strengthened `validate_spirv` Rule B (`OpCopyObject` and `OpVectorShuffle` hygiene):
//!    - `OpCopyObject` (83): exact 3 operands, result type must equal operand type.
//!    - `OpVectorShuffle` (79): Vector1, Vector2, and result must be `OpTypeVector` with the
//!      same scalar component type, selector count must match result vector width, and every
//!      selector not equal to `0xFFFF_FFFF` must be `< vec1_len + vec2_len`.
//! 3. Cross-stage audit tests for `asfloat`/`asint`/`asuint`/`f16tof32`/`f32tof16`/`mad`/
//!    `rcp`/`rsqrt` and `ByteAddressBuffer` (`Load`/`Load2`/`Load3`/`Load4`/`Load<T>` and
//!    `Store`/`Store2`/`Store3`/`Store4`/`Store<T>`) across `cs_5_0`, `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`, plus negative DX12U guards for invalid bitcasts
//!    and raw buffer arity errors.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid,
//!    double-opt byte-for-byte idempotent, and zero panics.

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
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COPY_OBJECT: u16 = 83;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_SAMPLED_RECT: u32 = 37;
const CAP_INPUT_ATTACHMENT: u32 = 40;

// Execution models and modes
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage classes
const SC_FUNCTION: u32 = 7;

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

fn push_inst(buf: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    buf.push((wc << 16) | u32::from(op));
    buf.extend_from_slice(ops);
}

#[derive(Default)]
struct SectionBuilder {
    next_id: u32,
    caps: Vec<u32>,
    mem_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    types_consts_globals: Vec<u32>,
    functions: Vec<u32>,
}

impl SectionBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            ..Default::default()
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn finish(self) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.mem_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.types_consts_globals);
        out.extend_from_slice(&self.functions);
        out
    }
}

fn base_compute_module() -> (SectionBuilder, u32, u32, u32, u32) {
    let mut b = SectionBuilder::new();
    let entry_id = b.alloc();
    let t_void = b.alloc();
    let t_fn_void = b.alloc();
    let lbl = b.alloc();
    push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, entry_id];
    ep.extend(encode_str("main"));
    push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[entry_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_FUNCTION,
        &[t_fn_void, t_void],
    );
    (b, entry_id, t_void, t_fn_void, lbl)
}

fn emit_empty_main(b: &mut SectionBuilder, entry_id: u32, t_void: u32, t_fn_void: u32, lbl: u32) {
    push_inst(
        &mut b.functions,
        OP_FUNCTION,
        &[t_void, entry_id, 0, t_fn_void],
    );
    push_inst(&mut b.functions, OP_LABEL, &[lbl]);
    push_inst(&mut b.functions, OP_RETURN, &[]);
    push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
}

fn assert_err_contains<T: std::fmt::Debug>(res: Result<T, impl std::fmt::Display>, needle: &str) {
    let err = res.expect_err(&format!("expected validation error containing `{needle}`"));
    let msg = err.to_string();
    assert!(
        msg.contains(needle),
        "expected error containing `{needle}`, got `{msg}`"
    );
}

#[test]
fn entry540_rule_a_pointer_function_struct_image_sampled_image_hygiene() {
    // Positive: valid pointer, function signature, struct with trailing runtime array,
    // images across SampledType (float/int/void), Dim (0..=6), Sampled (0..=2),
    // and OpTypeSampledImage wrapping OpTypeImage.
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SAMPLED_1D]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SAMPLED_BUFFER]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SAMPLED_RECT]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_INPUT_ATTACHMENT]);

        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_i32 = b.alloc();
        let c_len = b.alloc();
        let t_arr = b.alloc();
        let t_rt_arr = b.alloc();
        let t_struct = b.alloc();
        let t_ptr_f32 = b.alloc();
        let t_ptr_struct = b.alloc();
        let t_fn_sig = b.alloc();

        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_len, 4]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr, t_f32, c_len],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[t_rt_arr, t_u32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, t_f32, t_arr, t_rt_arr],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_f32, SC_FUNCTION, t_f32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_struct, SC_FUNCTION, t_struct],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_sig, t_f32, t_ptr_f32, t_i32],
        );

        let mut last_img = 0u32;
        for (dim, sampled_ty, sampled) in [
            (0u32, t_f32, 0u32),
            (1, t_f32, 1),
            (2, t_u32, 2),
            (3, t_i32, 1),
            (4, t_f32, 1),
            (5, t_u32, 1),
            (6, t_void, 0),
        ] {
            let img = b.alloc();
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[img, sampled_ty, dim, 0, 0, 0, sampled, 0],
            );
            last_img = img;
        }
        let t_simg = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_simg, last_img],
        );

        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        validate_spirv(&b.finish()).expect("valid Rule A module must pass");
    }

    // Negative: OpTypePointer to undeclared type
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_ptr = b.alloc();
        let bogus = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr, SC_FUNCTION, bogus],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "is not a declared type");
    }

    // Negative: OpTypePointer to OpTypeFunction
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_ptr = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr, SC_FUNCTION, t_fn_void],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "cannot be OpTypeFunction");
    }

    // Negative: OpTypeFunction returning undeclared type
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_bad_fn = b.alloc();
        let bogus = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_bad_fn, bogus],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "return type");
    }

    // Negative: OpTypeFunction returning OpTypeFunction
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_bad_fn = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_bad_fn, t_fn_void],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "return type");
    }

    // Negative: OpTypeFunction taking undeclared parameter type
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_bad_fn = b.alloc();
        let bogus = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_bad_fn, t_void, bogus],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "parameter[0] type");
    }

    // Negative: OpTypeFunction taking OpTypeFunction parameter
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_bad_fn = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_bad_fn, t_void, t_fn_void],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "parameter[0] type");
    }

    // Negative: OpTypeStruct containing undeclared member type
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_struct = b.alloc();
        let bogus = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, bogus],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "member[0] type");
    }

    // Negative: OpTypeStruct containing OpTypeVoid
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_struct = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, t_void],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "cannot be OpTypeVoid");
    }

    // Negative: OpTypeStruct containing OpTypeFunction
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_struct = b.alloc();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, t_fn_void],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "cannot be OpTypeFunction");
    }

    // Negative: OpTypeStruct with non-final OpTypeRuntimeArray
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_u32 = b.alloc();
        let t_rt_arr = b.alloc();
        let t_struct = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[t_rt_arr, t_u32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, t_rt_arr, t_u32],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "must be the last member");
    }

    // Negative: OpTypeImage with fewer than 8 operands
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpTypeImage requires at least 8 operands",
        );
    }

    // Negative: OpTypeImage with invalid SampledType (OpTypeBool)
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_bool = b.alloc();
        let t_img = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[t_bool]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_bool, 1, 0, 0, 0, 1, 0],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "SampledType");
    }

    // Negative: OpTypeImage with invalid Dim (7)
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 7, 0, 0, 0, 1, 0],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "invalid Dim 7");
    }

    // Negative: OpTypeImage with invalid Sampled (3)
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 3, 0],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "invalid Sampled value 3");
    }

    // Negative: OpTypeSampledImage with wrong operand count (1 and 3)
    for bad_ops_len in [1usize, 3usize] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        let t_simg = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        if bad_ops_len == 1 {
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_simg],
            );
        } else {
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_simg, t_img, t_img],
            );
        }
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpTypeSampledImage requires exactly 2 operands",
        );
    }

    // Negative: OpTypeSampledImage wrapping non-image (OpTypeFloat and OpTypeSampler)
    for wrap_sampler in [false, true] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_target = b.alloc();
        let t_simg = b.alloc();
        if wrap_sampler {
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_target]);
        } else {
            push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_target, 32]);
        }
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_simg, t_target],
        );
        emit_empty_main(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "must be OpTypeImage");
    }
}

#[test]
fn entry540_rule_b_copy_object_and_vector_shuffle_hygiene() {
    // Positive: valid OpCopyObject and OpVectorShuffle (including 0xFFFF_FFFF undef selector
    // and mismatched input lengths vec2 + vec3 -> vec4).
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let t_v3f = b.alloc();
        let t_v4f = b.alloc();
        let c_f1 = b.alloc();
        let c_v2 = b.alloc();
        let c_v3 = b.alloc();
        let r_copy = b.alloc();
        let r_shuf = b.alloc();

        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v3f, t_f32, 3],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v4f, t_f32, 4],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_f1, 1.0f32.to_bits()],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_v2, c_f1, c_f1],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v3f, c_v3, c_f1, c_f1, c_f1],
        );

        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, OP_COPY_OBJECT, &[t_v2f, r_copy, c_v2]);
        push_inst(
            &mut b.functions,
            OP_VECTOR_SHUFFLE,
            &[t_v4f, r_shuf, r_copy, c_v3, 0, 4, 0xFFFF_FFFF, 2],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        validate_spirv(&b.finish()).expect("valid Rule B module must pass");
    }

    // Negative: OpCopyObject wrong arity (2 and 4 operands)
    for bad_arity in [2usize, 4usize] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let c_f1 = b.alloc();
        let r_id = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_f1, 1.0f32.to_bits()],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        if bad_arity == 2 {
            push_inst(&mut b.functions, OP_COPY_OBJECT, &[t_f32, r_id]);
        } else {
            push_inst(&mut b.functions, OP_COPY_OBJECT, &[t_f32, r_id, c_f1, c_f1]);
        }
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpCopyObject requires exactly 3 operands",
        );
    }

    // Negative: OpCopyObject type mismatch (f32 result vs u32 operand)
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let c_u1 = b.alloc();
        let r_id = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_u1, 1]);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, OP_COPY_OBJECT, &[t_f32, r_id, c_u1]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "does not match operand");
    }

    // Negative: OpVectorShuffle non-vector result
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let c_f1 = b.alloc();
        let c_v2 = b.alloc();
        let r_shuf = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f1, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_v2, c_f1, c_f1],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(
            &mut b.functions,
            OP_VECTOR_SHUFFLE,
            &[t_f32, r_shuf, c_v2, c_v2, 0],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "result type");
    }

    // Negative: OpVectorShuffle non-vector Vector1 / Vector2
    for bad_second in [false, true] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let c_f1 = b.alloc();
        let c_v2 = b.alloc();
        let r_shuf = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f1, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_v2, c_f1, c_f1],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        let (v1, v2) = if bad_second {
            (c_v2, c_f1)
        } else {
            (c_f1, c_v2)
        };
        push_inst(
            &mut b.functions,
            OP_VECTOR_SHUFFLE,
            &[t_v2f, r_shuf, v1, v2, 0, 1],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            if bad_second { "Vector2" } else { "Vector1" },
        );
    }

    // Negative: OpVectorShuffle component type mismatch
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_v2f = b.alloc();
        let t_v2u = b.alloc();
        let c_f1 = b.alloc();
        let c_u1 = b.alloc();
        let c_v2f = b.alloc();
        let c_v2u = b.alloc();
        let r_shuf = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2u, t_u32, 2],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f1, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_u1, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_v2f, c_f1, c_f1],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2u, c_v2u, c_u1, c_u1],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(
            &mut b.functions,
            OP_VECTOR_SHUFFLE,
            &[t_v2f, r_shuf, c_v2f, c_v2u, 0, 2],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "component type mismatch");
    }

    // Negative: OpVectorShuffle selector count mismatch
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let t_v4f = b.alloc();
        let c_f1 = b.alloc();
        let c_v2 = b.alloc();
        let r_shuf = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v4f, t_f32, 4],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f1, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_v2, c_f1, c_f1],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(
            &mut b.functions,
            OP_VECTOR_SHUFFLE,
            &[t_v4f, r_shuf, c_v2, c_v2, 0, 1, 2],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "selector count");
    }

    // Negative: OpVectorShuffle out-of-bounds selector (4 and 0xFFFF_FFFE)
    for bad_sel in [4u32, 0xFFFF_FFFEu32] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let c_f1 = b.alloc();
        let c_v2 = b.alloc();
        let r_shuf = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f1, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_v2, c_f1, c_f1],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(
            &mut b.functions,
            OP_VECTOR_SHUFFLE,
            &[t_v2f, r_shuf, c_v2, c_v2, 0, bad_sel],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "out of bounds");
    }
}

fn compile_and_check_opt_idempotent(
    src: &str,
    entry: &str,
    profile: &str,
    label: &str,
) -> Vec<u32> {
    let opts = HlslCompileOptions {
        source_name: label,
        entry_point: entry,
        target: profile,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{label} ({profile}) failed: {e}"));
    let pre = compiled.spirv.words;
    validate_spirv(&pre).unwrap_or_else(|e| panic!("{label} ({profile}) pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("{label} ({profile}) opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{label} ({profile}) post-opt invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({profile}) opt2 failed: {e}"));
    assert_eq!(
        opt1, opt2,
        "{label} ({profile}) optimizer is not idempotent"
    );
    pre
}

#[test]
fn entry540_cross_stage_bitcast_f16_mad_rcp_rsqrt_and_byteaddressbuffer() {
    let common_body = r#"
struct Packet {
    float4 v;
    uint tag;
    int bias;
};

ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

float4 eval_math_and_bab(uint base_off) {
    uint w1 = g_src.Load(base_off);
    uint2 w2 = g_src.Load2(base_off + 4u);
    uint3 w3 = g_src.Load3(base_off + 12u);
    uint4 w4 = g_src.Load4(base_off + 24u);
    Packet p = g_src.Load<Packet>(base_off + 40u);

    float4 fv = asfloat(w4);
    int4 iv = asint(fv);
    uint4 uv = asuint(fv);

    uint h1 = f32tof16(fv.x);
    uint2 h2 = f32tof16(fv.xy);
    uint4 h4 = f32tof16(fv);
    float f1 = f16tof32(h1);
    float2 f2 = f16tof32(h2);
    float4 f4 = f16tof32(h4);

    float3 m3 = mad(fv.xyz, float3(1.5, 2.0, 0.5), f4.xyz);
    uint3 im3 = mad(w3, uint3(3u, 5u, 7u), uv.xyz);
    float r = rcp(max(abs(f1) + 1.0, 0.001));
    float2 rq = rsqrt(max(abs(f2) + float2(1.0, 2.0), float2(0.001, 0.001)));

    g_dst.Store(base_off, w1 ^ im3.x);
    g_dst.Store2(base_off + 4u, w2 + im3.yz);
    g_dst.Store3(base_off + 12u, asuint(m3));
    g_dst.Store4(base_off + 24u, asuint(fv) ^ uint4(iv));

    Packet out_p;
    out_p.v = p.v + float4(m3, r + rq.x + rq.y);
    out_p.tag = p.tag ^ h1;
    out_p.bias = p.bias + iv.x;
    g_dst.Store<Packet>(base_off + 40u, out_p);

    return out_p.v;
}
"#;

    let cs_src = format!(
        "{common_body}
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    float4 r = eval_math_and_bab(tid.x * 64u);
    g_dst.Store4(tid.x * 16u, asuint(r));
}}
"
    );
    compile_and_check_opt_idempotent(&cs_src, "main", "cs_5_0", "entry540_cs50");
    compile_and_check_opt_idempotent(&cs_src, "main", "cs_6_6", "entry540_cs66");

    let ps_src = format!(
        "{common_body}
float4 main(float4 pos : SV_Position) : SV_Target0 {{
    return eval_math_and_bab(((uint)pos.x) * 64u);
}}
"
    );
    compile_and_check_opt_idempotent(&ps_src, "main", "ps_6_6", "entry540_ps66");

    let ms_src = format!(
        "{common_body}
struct MeshVert {{
    float4 pos : SV_Position;
}};
[outputtopology(\"triangle\")]
[numthreads(1, 1, 1)]
void main(uint gtid : SV_GroupIndex, out vertices MeshVert verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    float4 r = eval_math_and_bab(gtid * 64u);
    verts[0].pos = r;
    verts[1].pos = r.yzwx;
    verts[2].pos = r.zwxy;
    tris[0] = uint3(0, 1, 2);
}}
"
    );
    compile_and_check_opt_idempotent(&ms_src, "main", "ms_6_5", "entry540_ms65");

    let as_src = format!(
        "{common_body}
struct AmpPayload {{
    float4 data;
}};
groupshared AmpPayload g_payload;
[numthreads(1, 1, 1)]
void main(uint gtid : SV_GroupIndex) {{
    g_payload.data = eval_math_and_bab(gtid * 64u);
    DispatchMesh(1, 1, 1, g_payload);
}}
"
    );
    compile_and_check_opt_idempotent(&as_src, "main", "as_6_5", "entry540_as65");

    let lib_src = format!(
        "{common_body}
struct RayPayload {{
    float4 color;
}};
[shader(\"closesthit\")]
void main(inout RayPayload payload, in BuiltInTriangleIntersectionAttributes attr) {{
    payload.color = eval_math_and_bab(0u) + float4(attr.barycentrics, 0.0, 1.0);
}}
"
    );
    compile_and_check_opt_idempotent(&lib_src, "main", "lib_6_5", "entry540_lib65");

    // Negative DX12U guards: invalid bitcast operand kinds and ByteAddressBuffer arity checks
    // must return clean compile errors instead of panicking or emitting invalid SPIR-V.
    let invalid_cases = [
        (
            "asfloat_bool",
            r#"
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices float4 v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    float bad = asfloat(true);
    v[0] = float4(bad, 0, 0, 1);
    v[1] = v[0];
    v[2] = v[0];
    t[0] = uint3(0, 1, 2);
}
"#,
        ),
        (
            "asuint_mat",
            r#"
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices float4 v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    float2x2 m = float2x2(1, 2, 3, 4);
    uint bad = asuint(m);
    v[0] = float4((float)bad, 0, 0, 1);
    v[1] = v[0];
    v[2] = v[0];
    t[0] = uint3(0, 1, 2);
}
"#,
        ),
        (
            "asint_u64",
            r#"
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices float4 v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    uint64_t x = 42;
    int bad = asint(x);
    v[0] = float4((float)bad, 0, 0, 1);
    v[1] = v[0];
    v[2] = v[0];
    t[0] = uint3(0, 1, 2);
}
"#,
        ),
        (
            "asfloat_half",
            r#"
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices float4 v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    float16_t h = (float16_t)1.0;
    float bad = asfloat(h);
    v[0] = float4(bad, 0, 0, 1);
    v[1] = v[0];
    v[2] = v[0];
    t[0] = uint3(0, 1, 2);
}
"#,
        ),
        (
            "bab_load_missing_arg",
            r#"
ByteAddressBuffer g_src : register(t0);
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices float4 v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    uint x = g_src.Load();
    v[0] = float4((float)x, 0, 0, 1);
    v[1] = v[0];
    v[2] = v[0];
    t[0] = uint3(0, 1, 2);
}
"#,
        ),
        (
            "bab_store_missing_val",
            r#"
RWByteAddressBuffer g_dst : register(u0);
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices float4 v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    g_dst.Store2(0u);
    v[0] = float4(0, 0, 0, 1);
    v[1] = v[0];
    v[2] = v[0];
    t[0] = uint3(0, 1, 2);
}
"#,
        ),
    ];

    for (case_name, src) in invalid_cases {
        let opts = HlslCompileOptions {
            source_name: case_name,
            entry_point: "main",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        };
        assert!(
            compile_hlsl_to_spirv(src, &opts).is_err(),
            "expected clean compile error for invalid case `{case_name}`"
        );
    }
}

struct XorShift64(u64);

impl XorShift64 {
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

#[test]
fn entry540_fuzz_2640_multi_stage_types_shuffle_and_bab() {
    let profiles = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let per_profile = 528usize;
    let total = profiles.len() * per_profile;
    assert_eq!(total, 2640);

    let mut rng = XorShift64(0x5400_A5F1_9E37_79B9);
    let swiz2 = ["xy", "yx", "xx", "yy", "zw", "wx"];
    let swiz3 = ["xyz", "zyx", "xzy", "yzx", "xxx", "yyy"];
    let swiz4 = ["xyzw", "wzyx", "yxwz", "zzww", "xxyy", "zwxy"];

    for (p_idx, profile) in profiles.iter().enumerate() {
        for case_idx in 0..per_profile {
            let off_mult = (rng.pick(8) + 1) * 16;
            let k_a = (rng.pick(9) + 1) as f32 * 0.25;
            let k_b = (rng.pick(7) + 1) as f32 * 0.5;
            let s2 = swiz2[rng.pick(swiz2.len())];
            let s3 = swiz3[rng.pick(swiz3.len())];
            let s4 = swiz4[rng.pick(swiz4.len())];
            let use_load_t = rng.pick(2) == 0;
            let use_int_mad = rng.pick(2) == 0;
            let use_branch = rng.pick(2) == 0;
            let use_store = rng.pick(3) != 0;
            let seed_u = (rng.next_u64() & 0xFF) as u32;

            let helper = format!(
                r#"
struct FuzzRec {{
    float4 a;
    uint2 b;
}};

ByteAddressBuffer g_in : register(t0);
RWByteAddressBuffer g_out : register(u0);

float4 compute_case(uint idx) {{
    uint bo = idx * {off_mult}u;
    uint4 r4 = g_in.Load4(bo);
    uint2 r2 = g_in.Load2(bo + 16u);
    uint3 r3 = g_in.Load3(bo + 24u);
    float4 f = asfloat(r4.{s4});
    uint4 u = asuint(f) ^ uint4({seed_u}u, r3.{s3});
    int4 i = asint(u);
    float2 hf = f16tof32(f32tof16(f.{s2}));
    float r_val = rcp(max(abs(hf.x) + {k_a}, 0.01));
    float2 rq_val = rsqrt(max(abs(hf) + float2({k_b}, {k_a}), float2(0.01, 0.01)));
    float3 m3 = mad(f.{s3}, float3({k_a}, {k_b}, 1.0), float3(rq_val, r_val));
    uint3 um = {};
    float4 acc = float4(m3, asfloat(um.x ^ (uint)i.y));
    {}
    {}
    {}
    return acc;
}}
"#,
                if use_int_mad {
                    "mad(r3, uint3(3u, 5u, 7u), u.xyz)"
                } else {
                    "(r3 + r2.xyx) ^ u.xyz"
                },
                if use_load_t {
                    "FuzzRec rec = g_in.Load<FuzzRec>(bo + 32u); acc += rec.a + float4(asfloat(rec.b), 0.0, 0.0);"
                } else {
                    "uint s1 = g_in.Load(bo + 32u); acc.x += asfloat(s1);"
                },
                if use_branch {
                    "if ((r2.x & 1u) != 0u) { acc = acc.wzyx; } else { acc = acc.yxwz; }"
                } else {
                    "acc = acc + float4(hf, hf.yx);"
                },
                if use_store {
                    "FuzzRec wr; wr.a = acc; wr.b = um.xy ^ r2; g_out.Store<FuzzRec>(bo, wr); g_out.Store2(bo + 24u, um.yz); g_out.Store3(bo + 32u, um); g_out.Store4(bo + 48u, asuint(acc));"
                } else {
                    "g_out.Store(bo, um.x);"
                },
            );

            let src = match *profile {
                "cs_6_6" => format!(
                    "{helper}
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    float4 r = compute_case(tid.x);
    g_out.Store4(tid.x * 16u, asuint(r));
}}
"
                ),
                "ps_6_6" => format!(
                    "{helper}
float4 main(float4 pos : SV_Position) : SV_Target0 {{
    return compute_case((uint)pos.x);
}}
"
                ),
                "ms_6_5" => format!(
                    "{helper}
struct MVert {{ float4 pos : SV_Position; }};
[outputtopology(\"triangle\")]
[numthreads(1, 1, 1)]
void main(uint gtid : SV_GroupIndex, out vertices MVert verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    float4 r = compute_case(gtid);
    verts[0].pos = r;
    verts[1].pos = r.{s4};
    verts[2].pos = r.wzyx;
    tris[0] = uint3(0, 1, 2);
}}
"
                ),
                "as_6_5" => format!(
                    "{helper}
struct APayload {{ float4 d; }};
groupshared APayload g_p;
[numthreads(1, 1, 1)]
void main(uint gtid : SV_GroupIndex) {{
    g_p.d = compute_case(gtid);
    DispatchMesh(1, 1, 1, g_p);
}}
"
                ),
                "lib_6_5" => format!(
                    "{helper}
struct RPayload {{ float4 c; }};
[shader(\"closesthit\")]
void main(inout RPayload payload, in BuiltInTriangleIntersectionAttributes attr) {{
    payload.c = compute_case(0u) + float4(attr.barycentrics, 0.0, 1.0);
}}
"
                ),
                _ => unreachable!(),
            };

            let label = format!("fuzz_p{p_idx}_c{case_idx}");
            compile_and_check_opt_idempotent(&src, "main", profile, &label);
        }
    }
}
