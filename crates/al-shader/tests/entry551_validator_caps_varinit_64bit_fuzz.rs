//! Entry #551 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (scalar width caps, image dim caps, and stage reachability):
//!    - `OpTypeFloat 64` requires `Float64` (10); `OpTypeFloat 16` requires `Float16` (9) or 16-bit
//!      storage caps (4433..=4436); `OpTypeInt 64` requires `Int64` (11); `OpTypeInt 16` requires
//!      `Int16` (22) or 16-bit storage caps (4433..=4436); `OpTypeInt 8` requires `Int8` (39) or
//!      8-bit storage caps (4448..=4450).
//!    - `OpTypeImage` with `Dim::Cube` and `Arrayed=1` requires `SampledCubeArray` (45) or
//!      `ImageCubeArray` (34); `Dim::Buffer` requires `SampledBuffer` (46) or `ImageBuffer` (47).
//!      (Uses the verified Khronos `spirv.core.grammar.json` capability IDs.)
//!    - `OpKill` (252) and `OpTerminateInvocation` (4416) must only appear inside a function
//!      reachable exclusively from `Fragment` entry points.
//! 2. Strengthened `validate_spirv` Rule B (`OpVariable` initializer hygiene and implicit-LOD /
//!    derivative stage hygiene):
//!    - `OpVariable` optional `Initializer` operand must reference a declared constant whose type
//!      matches the variable pointee type, and must not appear on `StorageClass::Input` (1).
//!    - `OpDPdx*`/`OpDPdy*`/`OpFwidth*` (207..=215) and `OpImageSample*ImplicitLod`
//!      (87, 89, 91, 93) are rejected when reachable from an entry point that does not allow
//!      derivatives (non-`Fragment`, unless compute/mesh/task declares `DerivativeGroupQuadsKHR` or
//!      `DerivativeGroupLinearKHR` with `SPV_KHR_compute_shader_derivatives`).
//! 3. Cross-stage `int64_t`/`uint64_t`/`double`/`float16_t`/`min16float`/`min16int`/`min16uint`
//!    tests across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5` (including SM5 `~uint64_t`).
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte
//!    idempotent, and zero panics.

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header and opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 91;
const OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 93;
const OP_DPDX: u16 = 207;
const OP_FWIDTH: u16 = 209;
const OP_LABEL: u16 = 248;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_TERMINATE_INVOCATION: u16 = 4416;

// Capabilities (verified against Khronos spirv.core.grammar.json)
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
const CAP_INT8: u32 = 39;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4434;
const CAP_STORAGE_PUSH_CONSTANT_16: u32 = 4435;
const CAP_STORAGE_INPUT_OUTPUT_16: u32 = 4436;
const CAP_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4448;
const CAP_UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4449;
const CAP_STORAGE_PUSH_CONSTANT_8: u32 = 4450;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;

// Execution models & modes
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;

// Storage classes & decorations
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_PRIVATE: u32 = 6;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_BLOCK: u32 = 2;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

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
    exts: Vec<u32>,
    mem_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decos: Vec<u32>,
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

    fn cap(&mut self, c: u32) {
        push_inst(&mut self.caps, OP_CAPABILITY, &[c]);
    }

    fn ext(&mut self, name: &str) {
        push_inst(&mut self.exts, OP_EXTENSION, &encode_str(name));
    }

    fn finish(self) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.exts);
        out.extend_from_slice(&self.mem_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.decos);
        out.extend_from_slice(&self.types_consts_globals);
        out.extend_from_slice(&self.functions);
        out
    }
}

fn base_module(model: u32) -> (SectionBuilder, u32, u32, u32) {
    let mut b = SectionBuilder::new();
    b.cap(CAP_SHADER);
    push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
    let entry_id = b.alloc();
    let mut ep_ops = vec![model, entry_id];
    ep_ops.extend_from_slice(&encode_str("main"));
    push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep_ops);
    if model == EXEC_MODEL_GL_COMPUTE {
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
    } else if model == EXEC_MODEL_FRAGMENT {
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
        );
    }
    let t_void = b.alloc();
    let t_fn = b.alloc();
    push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_FUNCTION,
        &[t_fn, t_void],
    );
    (b, entry_id, t_void, t_fn)
}

fn emit_empty_fn(b: &mut SectionBuilder, t_void: u32, t_fn: u32, fn_id: u32) {
    let lbl = b.alloc();
    push_inst(&mut b.functions, OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
    push_inst(&mut b.functions, OP_LABEL, &[lbl]);
    push_inst(&mut b.functions, OP_RETURN, &[]);
    push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
}

fn assert_err_contains(res: Result<impl std::fmt::Debug, impl std::fmt::Display>, needle: &str) {
    let err = res.expect_err(&format!("expected error containing '{needle}'"));
    let msg = err.to_string();
    assert!(
        msg.contains(needle),
        "expected error containing '{needle}', got: {msg}"
    );
}

fn check_opt_idempotent(words: &[u32], ctx: &str) {
    validate_spirv(words).unwrap_or_else(|e| panic!("{ctx}: pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("{ctx}: opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{ctx}: post-opt invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{ctx}: opt2 failed: {e}"));
    assert_eq!(
        opt1, opt2,
        "{ctx}: double-opt was not byte-for-byte idempotent"
    );
}

#[test]
fn rule_a_scalar_width_capabilities() {
    // Float64: rejected without cap, accepted with Float64 (10).
    let build_f64 = |with_cap: bool| {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        if with_cap {
            b.cap(CAP_FLOAT64);
        }
        let t_f64 = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f64, 64]);
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        b.finish()
    };
    assert_err_contains(validate_spirv(&build_f64(false)), "Float64");
    validate_spirv(&build_f64(true)).expect("Float64 with cap should validate");

    // Int64: rejected without cap, accepted with Int64 (11).
    let build_i64 = |with_cap: bool| {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        if with_cap {
            b.cap(CAP_INT64);
        }
        let t_i64 = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i64, 64, 0]);
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        b.finish()
    };
    assert_err_contains(validate_spirv(&build_i64(false)), "Int64");
    validate_spirv(&build_i64(true)).expect("Int64 with cap should validate");

    // Float16: rejected without cap, accepted with Float16 (9) or 16-bit storage caps (4433..=4436).
    let build_f16 = |cap: Option<u32>| {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        if let Some(c) = cap {
            b.cap(c);
        }
        let t_f16 = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f16, 16]);
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        b.finish()
    };
    assert_err_contains(validate_spirv(&build_f16(None)), "OpTypeFloat 16");
    for c in [
        CAP_FLOAT16,
        CAP_STORAGE_BUFFER_16BIT_ACCESS,
        CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS,
        CAP_STORAGE_PUSH_CONSTANT_16,
        CAP_STORAGE_INPUT_OUTPUT_16,
    ] {
        validate_spirv(&build_f16(Some(c)))
            .unwrap_or_else(|e| panic!("OpTypeFloat 16 with cap {c} failed: {e}"));
    }

    // Int16: rejected without cap, accepted with Int16 (22) or 16-bit storage caps (4433..=4436).
    let build_i16 = |cap: Option<u32>| {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        if let Some(c) = cap {
            b.cap(c);
        }
        let t_i16 = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i16, 16, 1]);
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        b.finish()
    };
    assert_err_contains(validate_spirv(&build_i16(None)), "OpTypeInt 16");
    for c in [
        CAP_INT16,
        CAP_STORAGE_BUFFER_16BIT_ACCESS,
        CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS,
        CAP_STORAGE_PUSH_CONSTANT_16,
        CAP_STORAGE_INPUT_OUTPUT_16,
    ] {
        validate_spirv(&build_i16(Some(c)))
            .unwrap_or_else(|e| panic!("OpTypeInt 16 with cap {c} failed: {e}"));
    }

    // Int8: rejected without cap, accepted with Int8 (39) or 8-bit storage caps (4448..=4450).
    let build_i8 = |cap: Option<u32>| {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        if let Some(c) = cap {
            b.cap(c);
        }
        let t_i8 = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i8, 8, 0]);
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        b.finish()
    };
    assert_err_contains(validate_spirv(&build_i8(None)), "OpTypeInt 8");
    for c in [
        CAP_INT8,
        CAP_STORAGE_BUFFER_8BIT_ACCESS,
        CAP_UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS,
        CAP_STORAGE_PUSH_CONSTANT_8,
    ] {
        validate_spirv(&build_i8(Some(c)))
            .unwrap_or_else(|e| panic!("OpTypeInt 8 with cap {c} failed: {e}"));
    }

    // Also verify PushConstant struct using i16 and i8 with matching caps validates cleanly.
    let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
    b.cap(CAP_STORAGE_PUSH_CONSTANT_16);
    b.cap(CAP_STORAGE_PUSH_CONSTANT_8);
    let t_i16 = b.alloc();
    let t_i8 = b.alloc();
    let t_struct = b.alloc();
    let t_ptr = b.alloc();
    let var_id = b.alloc();
    push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i16, 16, 1]);
    push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i8, 8, 0]);
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_STRUCT,
        &[t_struct, t_i16, t_i8],
    );
    push_inst(&mut b.decos, OP_DECORATE, &[t_struct, DEC_BLOCK]);
    push_inst(
        &mut b.decos,
        OP_MEMBER_DECORATE,
        &[t_struct, 0, DEC_OFFSET, 0],
    );
    push_inst(
        &mut b.decos,
        OP_MEMBER_DECORATE,
        &[t_struct, 1, DEC_OFFSET, 2],
    );
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_POINTER,
        &[t_ptr, SC_PUSH_CONSTANT, t_struct],
    );
    push_inst(
        &mut b.types_consts_globals,
        OP_VARIABLE,
        &[t_ptr, var_id, SC_PUSH_CONSTANT],
    );
    emit_empty_fn(&mut b, t_void, t_fn, ep);
    validate_spirv(&b.finish()).expect("PushConstant with i16+i8 caps should validate");

    // Storage capabilities alone must NOT permit non-storage 16-bit/8-bit integer constants.
    let (mut b16, ep16, t_void16, t_fn16) = base_module(EXEC_MODEL_GL_COMPUTE);
    b16.cap(CAP_STORAGE_BUFFER_16BIT_ACCESS);
    let t_i16c = b16.alloc();
    let c_i16 = b16.alloc();
    push_inst(&mut b16.types_consts_globals, OP_TYPE_INT, &[t_i16c, 16, 1]);
    push_inst(
        &mut b16.types_consts_globals,
        OP_CONSTANT,
        &[t_i16c, c_i16, 1],
    );
    emit_empty_fn(&mut b16, t_void16, t_fn16, ep16);
    assert_err_contains(
        validate_spirv(&b16.finish()),
        "16-bit integer constants require OpCapability Int16",
    );

    let (mut b8, ep8, t_void8, t_fn8) = base_module(EXEC_MODEL_GL_COMPUTE);
    b8.cap(CAP_STORAGE_BUFFER_8BIT_ACCESS);
    let t_i8c = b8.alloc();
    let c_i8 = b8.alloc();
    push_inst(&mut b8.types_consts_globals, OP_TYPE_INT, &[t_i8c, 8, 0]);
    push_inst(&mut b8.types_consts_globals, OP_CONSTANT, &[t_i8c, c_i8, 1]);
    emit_empty_fn(&mut b8, t_void8, t_fn8, ep8);
    assert_err_contains(
        validate_spirv(&b8.finish()),
        "8-bit integer constants require OpCapability Int8",
    );
    let _ = SC_STORAGE_BUFFER;
}

#[test]
fn rule_a_image_dim_capabilities() {
    // Dim Cube (3) + Arrayed=1 requires SampledCubeArray (45) or ImageCubeArray (34).
    let build_cube_array = |cap: Option<u32>, sampled: u32| {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_FRAGMENT);
        if let Some(c) = cap {
            b.cap(c);
        }
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 3, 0, 1, 0, sampled, 0],
        );
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        b.finish()
    };
    assert_err_contains(
        validate_spirv(&build_cube_array(None, 1)),
        "SampledCubeArray",
    );
    validate_spirv(&build_cube_array(Some(CAP_SAMPLED_CUBE_ARRAY), 1))
        .expect("CubeArray with SampledCubeArray should validate");
    validate_spirv(&build_cube_array(Some(CAP_IMAGE_CUBE_ARRAY), 2))
        .expect("CubeArray with ImageCubeArray should validate");

    // Dim Buffer (5) requires SampledBuffer (46) or ImageBuffer (47).
    let build_buffer_img = |cap: Option<u32>, sampled: u32| {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        if let Some(c) = cap {
            b.cap(c);
        }
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 5, 0, 0, 0, sampled, 0],
        );
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        b.finish()
    };
    assert_err_contains(validate_spirv(&build_buffer_img(None, 1)), "SampledBuffer");
    validate_spirv(&build_buffer_img(Some(CAP_SAMPLED_BUFFER), 1))
        .expect("Buffer image with SampledBuffer should validate");
    validate_spirv(&build_buffer_img(Some(CAP_IMAGE_BUFFER), 2))
        .expect("Buffer image with ImageBuffer should validate");
}

#[test]
fn rule_a_kill_and_terminate_invocation_stage_hygiene() {
    for (op, name) in [
        (OP_KILL, "OpKill"),
        (OP_TERMINATE_INVOCATION, "OpTerminateInvocation"),
    ] {
        // Allowed in Fragment.
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_FRAGMENT);
        let lbl = b.alloc();
        push_inst(&mut b.functions, OP_FUNCTION, &[t_void, ep, 0, t_fn]);
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, op, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        validate_spirv(&b.finish())
            .unwrap_or_else(|e| panic!("{name} in Fragment should validate: {e}"));

        // Rejected in Compute.
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        let lbl = b.alloc();
        push_inst(&mut b.functions, OP_FUNCTION, &[t_void, ep, 0, t_fn]);
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, op, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), name);

        // Rejected when reachable from Compute in a multi-entry-point module that also has Fragment.
        let (mut b, frag_ep, t_void, t_fn) = base_module(EXEC_MODEL_FRAGMENT);
        let comp_ep = b.alloc();
        let helper = b.alloc();
        let mut comp_ops = vec![EXEC_MODEL_GL_COMPUTE, comp_ep];
        comp_ops.extend_from_slice(&encode_str("cs_main"));
        push_inst(&mut b.entry_points, OP_ENTRY_POINT, &comp_ops);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[comp_ep, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        emit_empty_fn(&mut b, t_void, t_fn, frag_ep);
        let c_lbl = b.alloc();
        let c_call = b.alloc();
        push_inst(&mut b.functions, OP_FUNCTION, &[t_void, comp_ep, 0, t_fn]);
        push_inst(&mut b.functions, OP_LABEL, &[c_lbl]);
        push_inst(
            &mut b.functions,
            OP_FUNCTION_CALL,
            &[t_void, c_call, helper],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        let h_lbl = b.alloc();
        push_inst(&mut b.functions, OP_FUNCTION, &[t_void, helper, 0, t_fn]);
        push_inst(&mut b.functions, OP_LABEL, &[h_lbl]);
        push_inst(&mut b.functions, op, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "non-Fragment");
    }
}

#[test]
fn rule_b_opvariable_initializer_hygiene() {
    // Positive: Private OpVariable initialized with matching f32 constant.
    {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        let t_f32 = b.alloc();
        let t_ptr = b.alloc();
        let c_f32 = b.alloc();
        let var_id = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr, SC_PRIVATE, t_f32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_f32, 1.0f32.to_bits()],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_ptr, var_id, SC_PRIVATE, c_f32],
        );
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        validate_spirv(&b.finish()).expect("valid Private OpVariable initializer");
    }

    // Negative: OpVariable initializer type mismatch (u32 constant for f32 pointer).
    {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_ptr = b.alloc();
        let c_u32 = b.alloc();
        let var_id = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr, SC_PRIVATE, t_f32],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_u32, 7]);
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_ptr, var_id, SC_PRIVATE, c_u32],
        );
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        assert_err_contains(validate_spirv(&b.finish()), "does not match pointee type");
    }

    // Negative: OpVariable initializer referencing a non-constant (Function OpLoad).
    {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_GL_COMPUTE);
        let t_f32 = b.alloc();
        let t_ptr_fn = b.alloc();
        let c_f32 = b.alloc();
        let v1 = b.alloc();
        let loaded = b.alloc();
        let v2 = b.alloc();
        let lbl = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_fn, SC_FUNCTION, t_f32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_f32, 2.0f32.to_bits()],
        );
        push_inst(&mut b.functions, OP_FUNCTION, &[t_void, ep, 0, t_fn]);
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_fn, v1, SC_FUNCTION, c_f32],
        );
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_fn, v2, SC_FUNCTION, loaded],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_f32, loaded, v1]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "must reference a declared constant",
        );
    }

    // Negative: OpVariable initializer on StorageClass::Input.
    {
        let (mut b, ep, t_void, t_fn) = base_module(EXEC_MODEL_FRAGMENT);
        let t_f32 = b.alloc();
        let t_ptr_in = b.alloc();
        let c_f32 = b.alloc();
        let var_in = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_in, SC_INPUT, t_f32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_f32, 0.0f32.to_bits()],
        );
        push_inst(&mut b.decos, OP_DECORATE, &[var_in, DEC_LOCATION, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_ptr_in, var_in, SC_INPUT, c_f32],
        );
        emit_empty_fn(&mut b, t_void, t_fn, ep);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "StorageClass Input cannot have an Initializer",
        );
    }
    let _ = SC_OUTPUT;
}

#[test]
fn rule_b_deriv_and_implicit_lod_stage_hygiene() {
    // Helper to build a module calling OP_DPDX / OP_FWIDTH.
    let build_deriv = |model: u32, with_compute_deriv_quads: bool, op: u16| {
        let (mut b, ep, t_void, t_fn) = base_module(model);
        if with_compute_deriv_quads {
            b.ext("SPV_KHR_compute_shader_derivatives");
            b.cap(CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR);
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[ep, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
            );
        }
        let t_f32 = b.alloc();
        let c_f32 = b.alloc();
        let res = b.alloc();
        let lbl = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_f32, 1.0f32.to_bits()],
        );
        push_inst(&mut b.functions, OP_FUNCTION, &[t_void, ep, 0, t_fn]);
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, op, &[t_f32, res, c_f32]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        b.finish()
    };
    validate_spirv(&build_deriv(EXEC_MODEL_FRAGMENT, false, OP_DPDX))
        .expect("OpDPdx in Fragment should validate");
    validate_spirv(&build_deriv(EXEC_MODEL_GL_COMPUTE, true, OP_FWIDTH))
        .expect("OpFwidth in Compute with DerivativeGroupQuadsKHR should validate");
    assert_err_contains(
        validate_spirv(&build_deriv(EXEC_MODEL_GL_COMPUTE, false, OP_DPDX)),
        "OpDPdx",
    );
    assert_err_contains(
        validate_spirv(&build_deriv(EXEC_MODEL_VERTEX, false, OP_FWIDTH)),
        "OpFwidth",
    );

    // Helper to build a module calling implicit-LOD sample opcodes (87, 89, 91, 93).
    let build_implicit_sample = |model: u32, op: u16| {
        let (mut b, ep, t_void, t_fn) = base_module(model);
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let t_v3f = b.alloc();
        let t_v4f = b.alloc();
        let is_dref = matches!(
            op,
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        );
        let is_proj = matches!(
            op,
            OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        );
        let depth_flag = u32::from(is_dref);
        let t_img = b.alloc();
        let t_samp = b.alloc();
        let t_si = b.alloc();
        let t_pimg = b.alloc();
        let t_psamp = b.alloc();
        let v_img = b.alloc();
        let v_samp = b.alloc();
        let c0 = b.alloc();
        let c_v2 = b.alloc();
        let c_v3 = b.alloc();
        let l_img = b.alloc();
        let l_samp = b.alloc();
        let si = b.alloc();
        let res = b.alloc();
        let lbl = b.alloc();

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
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, depth_flag, 0, 0, 1, 0],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si, t_img],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_pimg, SC_UNIFORM_CONSTANT, t_img],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_psamp, SC_UNIFORM_CONSTANT, t_samp],
        );
        push_inst(&mut b.decos, OP_DECORATE, &[v_img, DEC_DESCRIPTOR_SET, 0]);
        push_inst(&mut b.decos, OP_DECORATE, &[v_img, DEC_BINDING, 0]);
        push_inst(&mut b.decos, OP_DECORATE, &[v_samp, DEC_DESCRIPTOR_SET, 0]);
        push_inst(&mut b.decos, OP_DECORATE, &[v_samp, DEC_BINDING, 1]);
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_pimg, v_img, SC_UNIFORM_CONSTANT],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_psamp, v_samp, SC_UNIFORM_CONSTANT],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c0, 0.5f32.to_bits()],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_v2, c0, c0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v3f, c_v3, c0, c0, c0],
        );

        push_inst(&mut b.functions, OP_FUNCTION, &[t_void, ep, 0, t_fn]);
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
        push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
        push_inst(
            &mut b.functions,
            OP_SAMPLED_IMAGE,
            &[t_si, si, l_img, l_samp],
        );
        let coord = if is_proj { c_v3 } else { c_v2 };
        if is_dref {
            push_inst(&mut b.functions, op, &[t_f32, res, si, coord, c0]);
        } else {
            push_inst(&mut b.functions, op, &[t_v4f, res, si, coord]);
        }
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        b.finish()
    };

    for (op, name) in [
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, "OpImageSampleImplicitLod"),
        (
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
            "OpImageSampleDrefImplicitLod",
        ),
        (
            OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD,
            "OpImageSampleProjImplicitLod",
        ),
        (
            OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD,
            "OpImageSampleProjDrefImplicitLod",
        ),
    ] {
        validate_spirv(&build_implicit_sample(EXEC_MODEL_FRAGMENT, op))
            .unwrap_or_else(|e| panic!("{name} in Fragment should validate: {e}"));
        assert_err_contains(
            validate_spirv(&build_implicit_sample(EXEC_MODEL_GL_COMPUTE, op)),
            name,
        );
        assert_err_contains(
            validate_spirv(&build_implicit_sample(EXEC_MODEL_VERTEX, op)),
            name,
        );
    }
}

fn wrap_stage(profile: &str, body: &str) -> String {
    let decls = "\
RWStructuredBuffer<float4> g_out : register(u0);
StructuredBuffer<int64_t> g_i64 : register(t0);
StructuredBuffer<uint64_t> g_u64 : register(t1);
StructuredBuffer<double> g_f64 : register(t2);
";
    match profile {
        "ps_6_6" => format!(
            "{decls}
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {{
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    {body}
    return acc;
}}"
        ),
        "ms_6_5" => format!(
            "{decls}
struct VOut {{ float4 pos : SV_Position; }};
[outputtopology(\"triangle\")]
[numthreads(1, 1, 1)]
void main(out vertices VOut verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    float2 uv = float2(0.25, 0.5);
    {body}
    verts[0].pos = acc;
    verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
    verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
}}"
        ),
        "as_6_5" => format!(
            "{decls}
struct Payload {{ float4 val; }};
groupshared Payload g_payload;
[numthreads(1, 1, 1)]
void main() {{
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    float2 uv = float2(0.25, 0.5);
    {body}
    g_payload.val = acc;
    DispatchMesh(1, 1, 1, g_payload);
}}"
        ),
        "lib_6_5" => format!(
            "{decls}
[shader(\"raygeneration\")]
void main() {{
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    float2 uv = float2(0.25, 0.5);
    {body}
    g_out[0] = acc;
}}"
        ),
        _ => format!(
            "{decls}
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    float2 uv = float2(float(tid.x) * 0.01, float(tid.y) * 0.01);
    {body}
    g_out[tid.x] = acc;
}}"
        ),
    }
}

#[test]
fn cross_stage_64bit_and_16bit_scalar_vector_ops() {
    let body = "\
int64_t a64 = g_i64[0];
int64_t b64 = int64_t(7);
uint64_t u64 = g_u64[0] ^ uint64_t(0x1234);
uint64_t nu64 = ~u64;
int64_t2 v2i64 = int64_t2(a64 + b64, a64 - b64);
int64_t2 v2i64_mul = v2i64 * int64_t2(2, 3);
bool cmp_i64 = (v2i64_mul.x < v2i64_mul.y) && (u64 >= nu64);
double d0 = g_f64[0];
double d1 = double(a64) * 0.25 + double(uv.x);
double2 dv2 = double2(d0 + d1, d0 - d1);
bool cmp_d = (dv2.x > dv2.y) || (dv2.x != 0.0);
float16_t h0 = float16_t(uv.x);
float16_t2 h2 = float16_t2(h0, float16_t(uv.y)) + float16_t2(1.0, 2.0);
min16float mf = min16float(h2.x * h2.y);
min16int mi = min16int(int(a64) & 255) + min16int(3);
min16uint mu = min16uint(uint(nu64) & 255u) ^ min16uint(0x55u);
float16_t h_sum = WaveMultiPrefixSum(h0, uint4(1u, 0u, 0u, 0u));
acc += float4(float(dv2.x), float(mf + h_sum), float(mi) + float(mu), cmp_i64 || cmp_d ? 1.0 : 0.0);
";
    for profile in ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        let src = wrap_stage(profile, body);
        let src_name = format!("entry551_64_16_{profile}.hlsl");
        let opts = HlslCompileOptions {
            entry_point: "main",
            target: profile,
            source_name: &src_name,
            defines: &[],
            flags: 0,
        };
        let compiled = compile_hlsl_to_spirv(&src, &opts).unwrap_or_else(|e| {
            panic!("64/16-bit compile failed for {profile}: {e}\nsource:\n{src}")
        });
        check_opt_idempotent(&compiled.spirv.words, &format!("entry551_64_16_{profile}"));
    }

    // SM5 check for `~uint64_t4` (exercises the UnaryOp::BitNot multi-register fix in lower.rs).
    let sm5_src = "\
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint64_t4 v = uint64_t4(tid.x, tid.y, tid.z, 42u);
    uint64_t4 nv = ~v;
    g_out[0] = uint(nv.x ^ nv.y ^ nv.z ^ nv.w);
}
";
    let sm5_opts = HlslCompileOptions {
        entry_point: "main",
        target: "cs_5_0",
        source_name: "entry551_sm5_bitnot_u64v4.hlsl",
        defines: &[],
        flags: 0,
    };
    let sm5_compiled = compile_hlsl_to_spirv(sm5_src, &sm5_opts)
        .unwrap_or_else(|e| panic!("SM5 ~uint64_t4 failed: {e}"));
    check_opt_idempotent(&sm5_compiled.spirv.words, "entry551_sm5_bitnot_u64v4");
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next_u32() as usize) % n
    }
}

#[test]
fn entry551_fuzz_2640_multi_stage_64bit_16bit_cases() {
    const PROFILES: [&str; 5] = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    const CASES_PER_PROFILE: usize = 528;
    const I64_OPS: [&str; 4] = ["+", "-", "*", "&"];
    const U64_OPS: [&str; 4] = ["+", "-", "|", "^"];
    const F64_OPS: [&str; 4] = ["+", "-", "*", "/"];
    const CMP_OPS: [&str; 6] = ["<", "<=", ">", ">=", "==", "!="];

    let mut total = 0usize;
    let mut rng = Rng(0x5510_BEEF_CAFE_7788);

    for profile in PROFILES {
        for case_idx in 0..CASES_PER_PROFILE {
            let mut body = String::new();
            let n_stmts = 1 + rng.pick(4);
            for s_idx in 0..n_stmts {
                let kind = rng.pick(6);
                let iop = I64_OPS[rng.pick(I64_OPS.len())];
                let uop = U64_OPS[rng.pick(U64_OPS.len())];
                let fop = F64_OPS[rng.pick(F64_OPS.len())];
                let cop = CMP_OPS[rng.pick(CMP_OPS.len())];
                let imm = 1 + rng.pick(31);
                let branch = rng.pick(3) == 0;
                let stmt = match kind {
                    0 => format!(
                        "int64_t s{s_idx} = (g_i64[0] {iop} int64_t({imm})) + int64_t(uv.x * 10.0);\n\
                         acc.x += float(int(s{s_idx} & int64_t(255)));\n"
                    ),
                    1 => format!(
                        "uint64_t u{s_idx} = g_u64[0] {uop} uint64_t({imm});\n\
                         acc.y += float(uint((~u{s_idx}) & uint64_t(255)));\n"
                    ),
                    2 => format!(
                        "double d{s_idx} = g_f64[0] {fop} double({imm}.5);\n\
                         acc.z += (d{s_idx} {cop} double(uv.y)) ? float(d{s_idx}) : 0.25;\n"
                    ),
                    3 => format!(
                        "float16_t h{s_idx} = float16_t(uv.x) + float16_t({imm}.0);\n\
                         float16_t2 hv{s_idx} = float16_t2(h{s_idx}, float16_t(uv.y)) * float16_t2(0.5, 1.5);\n\
                         acc.w += float(hv{s_idx}.x + hv{s_idx}.y);\n"
                    ),
                    4 => format!(
                        "min16int mi{s_idx} = min16int({imm}) + min16int(int(g_i64[0]) & 15);\n\
                         min16uint mu{s_idx} = min16uint({imm}u) ^ min16uint(uint(g_u64[0]) & 15u);\n\
                         acc.x += float(mi{s_idx}) + float(mu{s_idx});\n"
                    ),
                    _ => format!(
                        "int64_t2 iv{s_idx} = int64_t2(g_i64[0], int64_t({imm}));\n\
                         double2 dv{s_idx} = double2(double(iv{s_idx}.x), double(iv{s_idx}.y)) * double2(0.1, 0.2);\n\
                         acc += float4(float(dv{s_idx}.x), float(dv{s_idx}.y), (iv{s_idx}.x {cop} iv{s_idx}.y) ? 1.0 : 0.0, 0.5);\n"
                    ),
                };
                if branch {
                    body.push_str("if (uv.x > 0.1) {\n");
                    body.push_str(&stmt);
                    body.push_str("}\n");
                } else {
                    body.push_str(&stmt);
                }
            }
            let src = wrap_stage(profile, &body);
            let ctx = format!("fuzz551_{profile}_{case_idx}");
            let src_name = format!("{ctx}.hlsl");
            let opts = HlslCompileOptions {
                entry_point: "main",
                target: profile,
                source_name: &src_name,
                defines: &[],
                flags: 0,
            };
            let compiled = compile_hlsl_to_spirv(&src, &opts)
                .unwrap_or_else(|e| panic!("{ctx} compile failed: {e}\nsource:\n{src}"));
            check_opt_idempotent(&compiled.spirv.words, &ctx);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
