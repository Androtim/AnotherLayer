//! Entry #524 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (`OpEntryPoint` interface & `BuiltIn` type/storage-class
//!    hygiene):
//!    - Every `OpEntryPoint` interface ID must be a declared module-scope `OpVariable` (never
//!      `StorageClass::Function`, never a non-variable ID), with no duplicate interface IDs in one
//!      `OpEntryPoint`.
//!    - Core `BuiltIn` decorations (`OpDecorate <id> BuiltIn <bi>` on `OpVariable`):
//!      `Position` (0), `FragCoord` (15), `FrontFacing` (17), `SampleId` (18), `FragDepth` (22),
//!      `NumWorkgroups` (24), `WorkgroupId` (26), `LocalInvocationId` (27),
//!      `GlobalInvocationId` (28), `LocalInvocationIndex` (29), `SubgroupSize` (36),
//!      `SubgroupLocalInvocationId` (41), `VertexIndex` (42), `InstanceIndex` (43), and
//!      `BaryCoordKHR` (5286).
//! 2. Strengthened `validate_spirv` Rule B (unary, logical, bitfield, and derivative opcode type
//!    hygiene):
//!    - `OpSNegate` (126), `OpNot` (200), `OpBitReverse` (204), `OpBitCount` (205).
//!    - `OpFNegate` (127).
//!    - `OpLogicalNot` (168), `OpLogicalAnd` (167), `OpLogicalOr` (166), `OpLogicalEqual` (164),
//!      `OpLogicalNotEqual` (165).
//!    - `OpAny` (154), `OpAll` (155), `OpIsNan` (156), `OpIsInf` (157).
//!    - `OpBitFieldInsert` (201), `OpBitFieldSExtract` (202), `OpBitFieldUExtract` (203).
//!    - `OpDPdx` (207), `OpDPdy` (208), `OpFwidth` (209), `OpDPdxFine` (210), `OpDPdyFine` (211),
//!      `OpFwidthFine` (212), `OpDPdxCoarse` (213), `OpDPdyCoarse` (214), `OpFwidthCoarse` (215).
//! 3. Cross-stage SM5, DX12U, and binary DXIL parity tests exercising `countbits`, `reversebits`,
//!    `firstbithigh`, `ddx`, `ddy`, `fwidth`, `isnan`, `isinf`, `any`, `all`, and built-in inputs.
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

const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_S_NEGATE: u16 = 126;
const OP_F_NEGATE: u16 = 127;
const OP_ANY: u16 = 154;
const OP_ALL: u16 = 155;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_LOGICAL_EQUAL: u16 = 164;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_NOT: u16 = 200;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_FWIDTH_FINE: u16 = 212;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_FWIDTH_COARSE: u16 = 215;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;

// Storage classes
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;

// Decorations
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;

// BuiltIns
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

// Execution models & modes
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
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
    exts: Vec<String>,
    exec_modes: Vec<Vec<u32>>,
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
            exts: Vec::new(),
            exec_modes: Vec::new(),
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

    fn finish_with_model(self, exec_model: u32, entry_fn: u32, iface_ids: &[u32]) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        Self::push_raw(&mut out, OP_CAPABILITY, &[CAP_SHADER]);
        out.extend_from_slice(&self.header_caps);
        for ext in &self.exts {
            let enc = encode_str(ext);
            Self::push_raw(&mut out, OP_EXTENSION, &enc);
        }
        Self::push_raw(&mut out, OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![exec_model, entry_fn];
        ep.extend(encode_str("main"));
        ep.extend_from_slice(iface_ids);
        Self::push_raw(&mut out, OP_ENTRY_POINT, &ep);
        match exec_model {
            EXEC_MODEL_GL_COMPUTE => {
                Self::push_raw(
                    &mut out,
                    OP_EXECUTION_MODE,
                    &[entry_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
                );
            }
            EXEC_MODEL_FRAGMENT => {
                Self::push_raw(
                    &mut out,
                    OP_EXECUTION_MODE,
                    &[entry_fn, EXEC_MODE_ORIGIN_UPPER_LEFT],
                );
            }
            _ => {}
        }
        for mode in &self.exec_modes {
            Self::push_raw(&mut out, OP_EXECUTION_MODE, mode);
        }
        out.extend_from_slice(&self.annots);
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.body);
        out
    }
}

struct BaseIds {
    t_void: u32,
    t_bool: u32,
    t_u16: u32,
    t_u32: u32,
    t_i32: u32,
    t_f16: u32,
    t_f32: u32,
    t_bvec2: u32,
    t_bvec3: u32,
    t_bvec4: u32,
    t_uvec2: u32,
    t_uvec3: u32,
    t_uvec4: u32,
    t_ivec3: u32,
    t_vec2: u32,
    t_vec3: u32,
    t_vec4: u32,
    t_fn_void: u32,
    c_true: u32,
    c_u16_1: u32,
    c_u32_1: u32,
    c_u32_2: u32,
    c_u32_4: u32,
    c_i32_1: u32,
    c_f16_1: u32,
    c_f32_1: u32,
    c_bvec2: u32,
    c_bvec3: u32,
    c_bvec4: u32,
    c_uvec2: u32,
    c_uvec4: u32,
    c_vec2: u32,
    c_vec4: u32,
}

fn make_base_types(b: &mut SpvBuilder, extra_caps: &[u32]) -> BaseIds {
    for &c in extra_caps {
        SpvBuilder::push_raw(&mut b.header_caps, OP_CAPABILITY, &[c]);
    }
    let has_i16 = extra_caps.contains(&CAP_INT16);
    let has_f16 = extra_caps.contains(&CAP_FLOAT16);
    let t_void = b.alloc();
    let t_bool = b.alloc();
    let t_u16 = if has_i16 { b.alloc() } else { 0 };
    let t_u32 = b.alloc();
    let t_i32 = b.alloc();
    let t_f16 = if has_f16 { b.alloc() } else { 0 };
    let t_f32 = b.alloc();
    let t_bvec2 = b.alloc();
    let t_bvec3 = b.alloc();
    let t_bvec4 = b.alloc();
    let t_uvec2 = b.alloc();
    let t_uvec3 = b.alloc();
    let t_uvec4 = b.alloc();
    let t_ivec3 = b.alloc();
    let t_vec2 = b.alloc();
    let t_vec3 = b.alloc();
    let t_vec4 = b.alloc();
    let t_fn_void = b.alloc();

    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VOID, &[t_void]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_BOOL, &[t_bool]);
    if has_i16 {
        SpvBuilder::push_raw(&mut b.types, OP_TYPE_INT, &[t_u16, 16, 0]);
    }
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_INT, &[t_u32, 32, 0]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_INT, &[t_i32, 32, 1]);
    if has_f16 {
        SpvBuilder::push_raw(&mut b.types, OP_TYPE_FLOAT, &[t_f16, 16]);
    }
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_FLOAT, &[t_f32, 32]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_bvec2, t_bool, 2]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_bvec3, t_bool, 3]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_bvec4, t_bool, 4]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_uvec2, t_u32, 2]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_uvec3, t_u32, 3]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_uvec4, t_u32, 4]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_ivec3, t_i32, 3]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_vec2, t_f32, 2]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_vec3, t_f32, 3]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_FUNCTION, &[t_fn_void, t_void]);

    let c_true = b.alloc();
    let c_u16_1 = if has_i16 { b.alloc() } else { 0 };
    let c_u32_1 = b.alloc();
    let c_u32_2 = b.alloc();
    let c_u32_4 = b.alloc();
    let c_i32_1 = b.alloc();
    let c_f16_1 = if has_f16 { b.alloc() } else { 0 };
    let c_f32_1 = b.alloc();
    let c_bvec2 = b.alloc();
    let c_bvec3 = b.alloc();
    let c_bvec4 = b.alloc();
    let c_uvec2 = b.alloc();
    let c_uvec4 = b.alloc();
    let c_vec2 = b.alloc();
    let c_vec4 = b.alloc();

    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT_TRUE, &[t_bool, c_true]);
    if has_i16 {
        SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_u16, c_u16_1, 1]);
    }
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_u32, c_u32_1, 1]);
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_u32, c_u32_2, 2]);
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_u32, c_u32_4, 4]);
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_i32, c_i32_1, 1]);
    if has_f16 {
        SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_f16, c_f16_1, 0x3C00]);
    }
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT,
        &[t_f32, c_f32_1, 1.0f32.to_bits()],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_bvec2, c_bvec2, c_true, c_true],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_bvec3, c_bvec3, c_true, c_true, c_true],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_bvec4, c_bvec4, c_true, c_true, c_true, c_true],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_uvec2, c_uvec2, c_u32_1, c_u32_2],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_uvec4, c_uvec4, c_u32_1, c_u32_2, c_u32_4, c_u32_1],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_vec2, c_vec2, c_f32_1, c_f32_1],
    );
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_vec4, c_f32_1, c_f32_1, c_f32_1, c_f32_1],
    );

    BaseIds {
        t_void,
        t_bool,
        t_u16,
        t_u32,
        t_i32,
        t_f16,
        t_f32,
        t_bvec2,
        t_bvec3,
        t_bvec4,
        t_uvec2,
        t_uvec3,
        t_uvec4,
        t_ivec3,
        t_vec2,
        t_vec3,
        t_vec4,
        t_fn_void,
        c_true,
        c_u16_1,
        c_u32_1,
        c_u32_2,
        c_u32_4,
        c_i32_1,
        c_f16_1,
        c_f32_1,
        c_bvec2,
        c_bvec3,
        c_bvec4,
        c_uvec2,
        c_uvec4,
        c_vec2,
        c_vec4,
    }
}

fn begin_fn(b: &mut SpvBuilder, ids: &BaseIds) -> u32 {
    let fn_id = b.alloc();
    let lbl = b.alloc();
    SpvBuilder::push_raw(
        &mut b.body,
        OP_FUNCTION,
        &[ids.t_void, fn_id, 0, ids.t_fn_void],
    );
    SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[lbl]);
    fn_id
}

fn end_fn(b: &mut SpvBuilder) {
    SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);
}

fn build_with_body<F>(extra_caps: &[u32], exec_model: u32, emit: F) -> Vec<u32>
where
    F: FnOnce(&mut SpvBuilder, &BaseIds),
{
    let mut b = SpvBuilder::new();
    let ids = make_base_types(&mut b, extra_caps);
    let fn_id = begin_fn(&mut b, &ids);
    emit(&mut b, &ids);
    end_fn(&mut b);
    b.finish_with_model(exec_model, fn_id, &[])
}

fn assert_invalid(words: &[u32], expected_substr: &str, case_name: &str) {
    let err = validate_spirv(words)
        .expect_err(&format!("{case_name}: expected validation failure"))
        .to_string();
    assert!(
        err.contains(expected_substr),
        "{case_name}: expected error containing {expected_substr:?}, got {err:?}"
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

fn check_spirv_and_double_opt(words: &[u32], label: &str) {
    validate_spirv(words).unwrap_or_else(|e| panic!("{label}: pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("{label}: opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{label}: post-opt1 invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label}: opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("{label}: post-opt2 invalid: {e}"));
    assert_eq!(
        opt1, opt2,
        "{label}: optimizer is not byte-for-byte idempotent"
    );
}

#[test]
fn entry524_validator_entrypoint_interface_pos_and_neg() {
    // Positive: distinct module-scope Input and Output variables in OpEntryPoint.
    {
        let mut b = SpvBuilder::new();
        let ids = make_base_types(&mut b, &[]);
        let ptr_in = b.alloc();
        let ptr_out = b.alloc();
        let v_in = b.alloc();
        let v_out = b.alloc();
        SpvBuilder::push_raw(
            &mut b.types,
            OP_TYPE_POINTER,
            &[ptr_in, SC_INPUT, ids.t_vec4],
        );
        SpvBuilder::push_raw(
            &mut b.types,
            OP_TYPE_POINTER,
            &[ptr_out, SC_OUTPUT, ids.t_vec4],
        );
        SpvBuilder::push_raw(&mut b.globals, OP_VARIABLE, &[ptr_in, v_in, SC_INPUT]);
        SpvBuilder::push_raw(&mut b.globals, OP_VARIABLE, &[ptr_out, v_out, SC_OUTPUT]);
        SpvBuilder::push_raw(
            &mut b.annots,
            OP_DECORATE,
            &[v_in, DEC_BUILTIN, BUILTIN_FRAG_COORD],
        );
        SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[v_out, DEC_LOCATION, 0]);
        let fn_id = begin_fn(&mut b, &ids);
        end_fn(&mut b);
        let spv = b.finish_with_model(EXEC_MODEL_FRAGMENT, fn_id, &[v_in, v_out]);
        validate_spirv(&spv).expect("valid module-scope interface list");
    }

    // Negative: duplicate interface ID in one OpEntryPoint.
    {
        let mut b = SpvBuilder::new();
        let ids = make_base_types(&mut b, &[]);
        let ptr_in = b.alloc();
        let v_in = b.alloc();
        SpvBuilder::push_raw(
            &mut b.types,
            OP_TYPE_POINTER,
            &[ptr_in, SC_INPUT, ids.t_vec4],
        );
        SpvBuilder::push_raw(&mut b.globals, OP_VARIABLE, &[ptr_in, v_in, SC_INPUT]);
        SpvBuilder::push_raw(
            &mut b.annots,
            OP_DECORATE,
            &[v_in, DEC_BUILTIN, BUILTIN_FRAG_COORD],
        );
        let fn_id = begin_fn(&mut b, &ids);
        end_fn(&mut b);
        let spv = b.finish_with_model(EXEC_MODEL_FRAGMENT, fn_id, &[v_in, v_in]);
        assert_invalid(&spv, "duplicate interface ID", "dup_iface");
    }

    // Negative: Function-storage-class OpVariable in OpEntryPoint interface.
    {
        let mut b = SpvBuilder::new();
        let ids = make_base_types(&mut b, &[]);
        let ptr_fn = b.alloc();
        let v_fn = b.alloc();
        SpvBuilder::push_raw(
            &mut b.types,
            OP_TYPE_POINTER,
            &[ptr_fn, SC_FUNCTION, ids.t_u32],
        );
        let fn_id = begin_fn(&mut b, &ids);
        SpvBuilder::push_raw(&mut b.body, OP_VARIABLE, &[ptr_fn, v_fn, SC_FUNCTION]);
        end_fn(&mut b);
        let spv = b.finish_with_model(EXEC_MODEL_GL_COMPUTE, fn_id, &[v_fn]);
        assert_invalid(&spv, "Function storage class", "fn_var_iface");
    }

    // Negative: non-variable ID in OpEntryPoint interface.
    {
        let mut b = SpvBuilder::new();
        let ids = make_base_types(&mut b, &[]);
        let fn_id = begin_fn(&mut b, &ids);
        end_fn(&mut b);
        let spv = b.finish_with_model(EXEC_MODEL_GL_COMPUTE, fn_id, &[ids.c_u32_1]);
        assert_invalid(&spv, "not a declared OpVariable", "non_var_iface");
    }
}

fn build_builtin_var_spv(
    exec_model: u32,
    extra_caps: &[u32],
    exts: &[&str],
    exec_mode: Option<u32>,
    sc: u32,
    pointee_pick: impl FnOnce(&BaseIds) -> u32,
    bi: u32,
) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    for &e in exts {
        b.exts.push(e.to_owned());
    }
    let ids = make_base_types(&mut b, extra_caps);
    let pointee = pointee_pick(&ids);
    let ptr_ty = b.alloc();
    let var_id = b.alloc();
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_POINTER, &[ptr_ty, sc, pointee]);
    SpvBuilder::push_raw(&mut b.globals, OP_VARIABLE, &[ptr_ty, var_id, sc]);
    SpvBuilder::push_raw(&mut b.annots, OP_DECORATE, &[var_id, DEC_BUILTIN, bi]);
    let fn_id = begin_fn(&mut b, &ids);
    end_fn(&mut b);
    if let Some(m) = exec_mode {
        b.exec_modes.push(vec![fn_id, m]);
    }
    b.finish_with_model(exec_model, fn_id, &[var_id])
}

#[test]
fn entry524_validator_builtin_types_and_storage_classes_pos_and_neg() {
    // Positive checks for all required core BuiltIns.
    let pos_cases: Vec<(&str, Vec<u32>)> = vec![
        (
            "Position_out_vec4",
            build_builtin_var_spv(
                EXEC_MODEL_VERTEX,
                &[],
                &[],
                None,
                SC_OUTPUT,
                |i| i.t_vec4,
                BUILTIN_POSITION,
            ),
        ),
        (
            "Position_in_vec4",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_vec4,
                BUILTIN_POSITION,
            ),
        ),
        (
            "FragCoord_in_vec4",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_vec4,
                BUILTIN_FRAG_COORD,
            ),
        ),
        (
            "FrontFacing_in_bool",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_bool,
                BUILTIN_FRONT_FACING,
            ),
        ),
        (
            "SampleId_in_u32",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[CAP_SAMPLE_RATE_SHADING],
                &[],
                None,
                SC_INPUT,
                |i| i.t_u32,
                BUILTIN_SAMPLE_ID,
            ),
        ),
        (
            "SampleId_in_i32",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[CAP_SAMPLE_RATE_SHADING],
                &[],
                None,
                SC_INPUT,
                |i| i.t_i32,
                BUILTIN_SAMPLE_ID,
            ),
        ),
        (
            "FragDepth_out_f32",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                Some(EXEC_MODE_DEPTH_REPLACING),
                SC_OUTPUT,
                |i| i.t_f32,
                BUILTIN_FRAG_DEPTH,
            ),
        ),
        (
            "NumWorkgroups_in_uvec3",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_uvec3,
                BUILTIN_NUM_WORKGROUPS,
            ),
        ),
        (
            "WorkgroupId_in_ivec3",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_ivec3,
                BUILTIN_WORKGROUP_ID,
            ),
        ),
        (
            "LocalInvocationId_in_uvec3",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_uvec3,
                BUILTIN_LOCAL_INVOCATION_ID,
            ),
        ),
        (
            "GlobalInvocationId_in_uvec3",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_uvec3,
                BUILTIN_GLOBAL_INVOCATION_ID,
            ),
        ),
        (
            "LocalInvocationIndex_in_u32",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_u32,
                BUILTIN_LOCAL_INVOCATION_INDEX,
            ),
        ),
        (
            "SubgroupSize_in_u32",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[CAP_GROUP_NON_UNIFORM],
                &[],
                None,
                SC_INPUT,
                |i| i.t_u32,
                BUILTIN_SUBGROUP_SIZE,
            ),
        ),
        (
            "SubgroupLocalInvocationId_in_i32",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[CAP_GROUP_NON_UNIFORM],
                &[],
                None,
                SC_INPUT,
                |i| i.t_i32,
                BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
            ),
        ),
        (
            "VertexIndex_in_u32",
            build_builtin_var_spv(
                EXEC_MODEL_VERTEX,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_u32,
                BUILTIN_VERTEX_INDEX,
            ),
        ),
        (
            "InstanceIndex_in_i32",
            build_builtin_var_spv(
                EXEC_MODEL_VERTEX,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_i32,
                BUILTIN_INSTANCE_INDEX,
            ),
        ),
        (
            "BaryCoordKHR_in_vec3",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[CAP_FRAGMENT_BARYCENTRIC_KHR],
                &["SPV_KHR_fragment_shader_barycentric"],
                None,
                SC_INPUT,
                |i| i.t_vec3,
                BUILTIN_BARY_COORD_KHR,
            ),
        ),
    ];
    for (name, spv) in pos_cases {
        validate_spirv(&spv).unwrap_or_else(|e| panic!("{name}: expected valid, got {e}"));
    }

    // Negative checks for BuiltIn types and storage classes.
    let neg_cases: Vec<(&str, Vec<u32>, &str)> = vec![
        (
            "Position_vec3",
            build_builtin_var_spv(
                EXEC_MODEL_VERTEX,
                &[],
                &[],
                None,
                SC_OUTPUT,
                |i| i.t_vec3,
                BUILTIN_POSITION,
            ),
            "BuiltIn Position",
        ),
        (
            "FragCoord_output_sc",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                None,
                SC_OUTPUT,
                |i| i.t_vec4,
                BUILTIN_FRAG_COORD,
            ),
            "Input storage class",
        ),
        (
            "FragCoord_vec3",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_vec3,
                BUILTIN_FRAG_COORD,
            ),
            "vec4<f32>",
        ),
        (
            "FrontFacing_output_sc",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                None,
                SC_OUTPUT,
                |i| i.t_bool,
                BUILTIN_FRONT_FACING,
            ),
            "Input storage class",
        ),
        (
            "FrontFacing_u32",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_u32,
                BUILTIN_FRONT_FACING,
            ),
            "must be bool",
        ),
        (
            "SampleId_f32",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[CAP_SAMPLE_RATE_SHADING],
                &[],
                None,
                SC_INPUT,
                |i| i.t_f32,
                BUILTIN_SAMPLE_ID,
            ),
            "32-bit integer scalar",
        ),
        (
            "SampleId_u16",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[CAP_SAMPLE_RATE_SHADING, CAP_INT16],
                &[],
                None,
                SC_INPUT,
                |i| i.t_u16,
                BUILTIN_SAMPLE_ID,
            ),
            "32-bit integer scalar",
        ),
        (
            "FragDepth_input_sc",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                Some(EXEC_MODE_DEPTH_REPLACING),
                SC_INPUT,
                |i| i.t_f32,
                BUILTIN_FRAG_DEPTH,
            ),
            "Output storage class",
        ),
        (
            "FragDepth_vec4",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[],
                &[],
                Some(EXEC_MODE_DEPTH_REPLACING),
                SC_OUTPUT,
                |i| i.t_vec4,
                BUILTIN_FRAG_DEPTH,
            ),
            "must be f32",
        ),
        (
            "GlobalInvocationId_output_sc",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_OUTPUT,
                |i| i.t_uvec3,
                BUILTIN_GLOBAL_INVOCATION_ID,
            ),
            "Input storage class",
        ),
        (
            "GlobalInvocationId_uvec2",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_uvec2,
                BUILTIN_GLOBAL_INVOCATION_ID,
            ),
            "3-component 32-bit integer vector",
        ),
        (
            "LocalInvocationId_vec3_f32",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_vec3,
                BUILTIN_LOCAL_INVOCATION_ID,
            ),
            "3-component 32-bit integer vector",
        ),
        (
            "WorkgroupId_scalar_u32",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_u32,
                BUILTIN_WORKGROUP_ID,
            ),
            "3-component 32-bit integer vector",
        ),
        (
            "NumWorkgroups_uvec4",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_uvec4,
                BUILTIN_NUM_WORKGROUPS,
            ),
            "3-component 32-bit integer vector",
        ),
        (
            "LocalInvocationIndex_uvec3",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_uvec3,
                BUILTIN_LOCAL_INVOCATION_INDEX,
            ),
            "32-bit integer scalar",
        ),
        (
            "VertexIndex_output_sc",
            build_builtin_var_spv(
                EXEC_MODEL_VERTEX,
                &[],
                &[],
                None,
                SC_OUTPUT,
                |i| i.t_u32,
                BUILTIN_VERTEX_INDEX,
            ),
            "Input storage class",
        ),
        (
            "VertexIndex_f32",
            build_builtin_var_spv(
                EXEC_MODEL_VERTEX,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_f32,
                BUILTIN_VERTEX_INDEX,
            ),
            "32-bit integer scalar",
        ),
        (
            "InstanceIndex_uvec2",
            build_builtin_var_spv(
                EXEC_MODEL_VERTEX,
                &[],
                &[],
                None,
                SC_INPUT,
                |i| i.t_uvec2,
                BUILTIN_INSTANCE_INDEX,
            ),
            "32-bit integer scalar",
        ),
        (
            "SubgroupSize_output_sc",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[CAP_GROUP_NON_UNIFORM],
                &[],
                None,
                SC_OUTPUT,
                |i| i.t_u32,
                BUILTIN_SUBGROUP_SIZE,
            ),
            "Input storage class",
        ),
        (
            "SubgroupLocalInvocationId_f32",
            build_builtin_var_spv(
                EXEC_MODEL_GL_COMPUTE,
                &[CAP_GROUP_NON_UNIFORM],
                &[],
                None,
                SC_INPUT,
                |i| i.t_f32,
                BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
            ),
            "32-bit integer scalar",
        ),
        (
            "BaryCoordKHR_vec4",
            build_builtin_var_spv(
                EXEC_MODEL_FRAGMENT,
                &[CAP_FRAGMENT_BARYCENTRIC_KHR],
                &["SPV_KHR_fragment_shader_barycentric"],
                None,
                SC_INPUT,
                |i| i.t_vec4,
                BUILTIN_BARY_COORD_KHR,
            ),
            "vec3<f32>",
        ),
    ];
    for (name, spv, needle) in neg_cases {
        assert_invalid(&spv, needle, name);
    }
}

#[test]
fn entry524_validator_unary_int_float_logical_pos_and_neg() {
    // Positive: integer unary ops (scalar, vector, cross-signed).
    for op in [OP_S_NEGATE, OP_NOT, OP_BIT_REVERSE, OP_BIT_COUNT] {
        let spv = build_with_body(&[CAP_INT16], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r0 = b.alloc();
            let r1 = b.alloc();
            let r2 = b.alloc();
            let r3 = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_u32, r0, i.c_u32_1]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_i32, r1, i.c_u32_1]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_u16, r2, i.c_u16_1]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_uvec4, r3, i.c_uvec4]);
        });
        validate_spirv(&spv).unwrap_or_else(|e| panic!("int unary op {op} valid failed: {e}"));

        let neg_float = build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_f32, r, i.c_f32_1]);
        });
        assert_invalid(
            &neg_float,
            "scalar/vector integer",
            &format!("int_unary_{op}_f32"),
        );

        let neg_width = build_with_body(&[CAP_INT16], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_u32, r, i.c_u16_1]);
        });
        assert_invalid(
            &neg_width,
            "shape mismatch",
            &format!("int_unary_{op}_width"),
        );

        let neg_comp = build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_uvec4, r, i.c_uvec2]);
        });
        assert_invalid(&neg_comp, "shape mismatch", &format!("int_unary_{op}_comp"));

        let neg_arity = build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_u32, r, i.c_u32_1, i.c_u32_2]);
        });
        assert_invalid(
            &neg_arity,
            "exactly 3 operands",
            &format!("int_unary_{op}_arity"),
        );
    }

    // OpFNegate positive and negative.
    let fneg_pos = build_with_body(&[CAP_FLOAT16], EXEC_MODEL_GL_COMPUTE, |b, i| {
        let r0 = b.alloc();
        let r1 = b.alloc();
        let r2 = b.alloc();
        SpvBuilder::push_raw(&mut b.body, OP_F_NEGATE, &[i.t_f32, r0, i.c_f32_1]);
        SpvBuilder::push_raw(&mut b.body, OP_F_NEGATE, &[i.t_f16, r1, i.c_f16_1]);
        SpvBuilder::push_raw(&mut b.body, OP_F_NEGATE, &[i.t_vec4, r2, i.c_vec4]);
    });
    validate_spirv(&fneg_pos).expect("OpFNegate valid");
    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(&mut b.body, OP_F_NEGATE, &[i.t_u32, r, i.c_u32_1]);
        }),
        "OpFNegate",
        "fneg_int",
    );
    assert_invalid(
        &build_with_body(&[CAP_FLOAT16], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(&mut b.body, OP_F_NEGATE, &[i.t_f32, r, i.c_f16_1]);
        }),
        "OpFNegate",
        "fneg_prec",
    );

    // OpLogicalNot positive and negative.
    let lnot_pos = build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
        let r0 = b.alloc();
        let r1 = b.alloc();
        SpvBuilder::push_raw(&mut b.body, OP_LOGICAL_NOT, &[i.t_bool, r0, i.c_true]);
        SpvBuilder::push_raw(&mut b.body, OP_LOGICAL_NOT, &[i.t_bvec4, r1, i.c_bvec4]);
    });
    validate_spirv(&lnot_pos).expect("OpLogicalNot valid");
    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(&mut b.body, OP_LOGICAL_NOT, &[i.t_u32, r, i.c_u32_1]);
        }),
        "OpLogicalNot",
        "lnot_int",
    );
    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(&mut b.body, OP_LOGICAL_NOT, &[i.t_bvec2, r, i.c_true]);
        }),
        "OpLogicalNot",
        "lnot_shape",
    );

    // Logical binary opcodes.
    for op in [
        OP_LOGICAL_EQUAL,
        OP_LOGICAL_NOT_EQUAL,
        OP_LOGICAL_OR,
        OP_LOGICAL_AND,
    ] {
        let pos = build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r0 = b.alloc();
            let r1 = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r0, i.c_true, i.c_true]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_bvec3, r1, i.c_bvec3, i.c_bvec3]);
        });
        validate_spirv(&pos).unwrap_or_else(|e| panic!("logical op {op} valid failed: {e}"));

        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_u32, r, i.c_u32_1, i.c_u32_1]);
            }),
            "scalar/vector bool",
            &format!("logical_{op}_int"),
        );
        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_bvec3, r, i.c_bvec2, i.c_bvec3]);
            }),
            "scalar/vector bool",
            &format!("logical_{op}_mismatch"),
        );
        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r, i.c_true]);
            }),
            "exactly 4 operands",
            &format!("logical_{op}_arity"),
        );
    }
}

#[test]
fn entry524_validator_any_all_isnan_isinf_bitfield_deriv_pos_and_neg() {
    // OpAny / OpAll.
    for op in [OP_ANY, OP_ALL] {
        let pos = build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r0 = b.alloc();
            let r1 = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r0, i.c_bvec2]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r1, i.c_bvec4]);
        });
        validate_spirv(&pos).unwrap_or_else(|e| panic!("op {op} valid failed: {e}"));

        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r, i.c_true]);
            }),
            "bool vector operand",
            &format!("anyall_{op}_scalar"),
        );
        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r, i.c_uvec4]);
            }),
            "bool vector operand",
            &format!("anyall_{op}_uint"),
        );
        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_bvec4, r, i.c_bvec4]);
            }),
            "scalar bool result",
            &format!("anyall_{op}_vec_res"),
        );
    }

    // OpIsNan / OpIsInf.
    for op in [OP_IS_NAN, OP_IS_INF] {
        let pos = build_with_body(&[CAP_FLOAT16], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r0 = b.alloc();
            let r1 = b.alloc();
            let r2 = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r0, i.c_f32_1]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r1, i.c_f16_1]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_bvec4, r2, i.c_vec4]);
        });
        validate_spirv(&pos).unwrap_or_else(|e| panic!("op {op} valid failed: {e}"));

        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_bool, r, i.c_u32_1]);
            }),
            "float operand",
            &format!("is_special_{op}_int"),
        );
        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_f32, r, i.c_f32_1]);
            }),
            "bool result",
            &format!("is_special_{op}_f32_res"),
        );
        assert_invalid(
            &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_bvec2, r, i.c_vec4]);
            }),
            "component count mismatch",
            &format!("is_special_{op}_comp"),
        );
    }

    // OpBitFieldInsert / SExtract / UExtract.
    let bf_pos = build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
        let r0 = b.alloc();
        let r1 = b.alloc();
        let r2 = b.alloc();
        let r3 = b.alloc();
        SpvBuilder::push_raw(
            &mut b.body,
            OP_BIT_FIELD_INSERT,
            &[i.t_u32, r0, i.c_u32_1, i.c_u32_2, i.c_u32_1, i.c_u32_4],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_BIT_FIELD_INSERT,
            &[i.t_uvec4, r1, i.c_uvec4, i.c_uvec4, i.c_u32_1, i.c_u32_4],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_BIT_FIELD_S_EXTRACT,
            &[i.t_i32, r2, i.c_u32_1, i.c_u32_1, i.c_u32_4],
        );
        SpvBuilder::push_raw(
            &mut b.body,
            OP_BIT_FIELD_U_EXTRACT,
            &[i.t_uvec4, r3, i.c_uvec4, i.c_i32_1, i.c_u32_4],
        );
    });
    validate_spirv(&bf_pos).expect("bitfield ops valid");

    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(
                &mut b.body,
                OP_BIT_FIELD_INSERT,
                &[i.t_f32, r, i.c_f32_1, i.c_f32_1, i.c_u32_1, i.c_u32_2],
            );
        }),
        "scalar/vector integer Base",
        "bfi_float_base",
    );
    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(
                &mut b.body,
                OP_BIT_FIELD_INSERT,
                &[i.t_u32, r, i.c_u32_1, i.c_f32_1, i.c_u32_1, i.c_u32_2],
            );
        }),
        "Insert must be scalar/vector integer",
        "bfi_float_insert",
    );
    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(
                &mut b.body,
                OP_BIT_FIELD_INSERT,
                &[i.t_u32, r, i.c_u32_1, i.c_uvec2, i.c_u32_1, i.c_u32_2],
            );
        }),
        "Insert shape mismatch",
        "bfi_insert_shape",
    );
    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(
                &mut b.body,
                OP_BIT_FIELD_U_EXTRACT,
                &[i.t_uvec4, r, i.c_uvec2, i.c_u32_1, i.c_u32_2],
            );
        }),
        "Base shape mismatch",
        "bfu_base_shape",
    );
    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(
                &mut b.body,
                OP_BIT_FIELD_S_EXTRACT,
                &[i.t_i32, r, i.c_i32_1, i.c_f32_1, i.c_u32_2],
            );
        }),
        "Offset operand",
        "bfs_float_offset",
    );
    assert_invalid(
        &build_with_body(&[], EXEC_MODEL_GL_COMPUTE, |b, i| {
            let r = b.alloc();
            SpvBuilder::push_raw(
                &mut b.body,
                OP_BIT_FIELD_U_EXTRACT,
                &[i.t_u32, r, i.c_u32_1, i.c_u32_1, i.c_uvec2],
            );
        }),
        "Count operand",
        "bfu_vec_count",
    );

    // Fragment derivative opcodes.
    let deriv_ops = [
        (OP_DPDX, false),
        (OP_DPDY, false),
        (OP_FWIDTH, false),
        (OP_DPDX_FINE, true),
        (OP_DPDY_FINE, true),
        (OP_FWIDTH_FINE, true),
        (OP_DPDX_COARSE, true),
        (OP_DPDY_COARSE, true),
        (OP_FWIDTH_COARSE, true),
    ];
    for (op, needs_ctrl) in deriv_ops {
        let caps: &[u32] = if needs_ctrl {
            &[CAP_DERIVATIVE_CONTROL]
        } else {
            &[]
        };
        let pos = build_with_body(caps, EXEC_MODEL_FRAGMENT, |b, i| {
            let r0 = b.alloc();
            let r1 = b.alloc();
            let r2 = b.alloc();
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_f32, r0, i.c_f32_1]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_vec2, r1, i.c_vec2]);
            SpvBuilder::push_raw(&mut b.body, op, &[i.t_vec4, r2, i.c_vec4]);
        });
        validate_spirv(&pos).unwrap_or_else(|e| panic!("deriv op {op} valid failed: {e}"));

        let caps_f16: Vec<u32> = if needs_ctrl {
            vec![CAP_DERIVATIVE_CONTROL, CAP_FLOAT16]
        } else {
            vec![CAP_FLOAT16]
        };
        assert_invalid(
            &build_with_body(&caps_f16, EXEC_MODEL_FRAGMENT, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_f16, r, i.c_f16_1]);
            }),
            "32-bit float",
            &format!("deriv_{op}_f16"),
        );
        assert_invalid(
            &build_with_body(caps, EXEC_MODEL_FRAGMENT, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_u32, r, i.c_u32_1]);
            }),
            "32-bit float",
            &format!("deriv_{op}_u32"),
        );
        assert_invalid(
            &build_with_body(caps, EXEC_MODEL_FRAGMENT, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_vec2, r, i.c_f32_1]);
            }),
            "32-bit float",
            &format!("deriv_{op}_shape"),
        );
        assert_invalid(
            &build_with_body(caps, EXEC_MODEL_FRAGMENT, |b, i| {
                let r = b.alloc();
                SpvBuilder::push_raw(&mut b.body, op, &[i.t_f32, r, i.c_f32_1, i.c_f32_1]);
            }),
            "exactly 3 operands",
            &format!("deriv_{op}_arity"),
        );
    }
}

#[test]
fn entry524_sm5_and_dx12u_cross_stage_parity() {
    let cs_src = r#"
cbuffer Params : register(b0) {
    float4 gF;
    uint4 gU;
};
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint bits = countbits(gU.x ^ dtid.x) + countbits(reversebits(gU.y + gtid.x)) + firstbithigh(gU.z | 1u);
    bool b_nan = any(isnan(gF));
    bool b_inf = all(isinf(gF.xy));
    float flag = (b_nan || b_inf || !(gidx == 0u)) ? 1.0 : -1.0;
    gOut[dtid.x + gid.x] = float4((float)bits, flag, -gF.x, (float)(~gU.w));
}
"#;
    let ps_src = r#"
cbuffer Params : register(b0) {
    float4 gF;
    uint4 gU;
};
float4 PSMain(float4 pos : SV_Position, bool ff : SV_IsFrontFace) : SV_Target0 {
    float2 dx = ddx(pos.xy + gF.xy);
    float2 dy = ddy(pos.xy + gF.zw);
    float2 fw = fwidth(pos.xy);
    uint bits = countbits(gU.x) + countbits(reversebits(gU.y)) + firstbithigh(gU.z | 1u);
    bool pred = any(isnan(gF.xy)) || all(isinf(gF.zw)) || !ff;
    return float4(dx.x + dy.y, fw.x + fw.y, (float)bits, pred ? 1.0 : 0.0);
}
"#;
    let vs_src = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VSOut o;
    uint h = countbits(reversebits(vid ^ iid)) + firstbithigh(vid + 1u);
    o.pos = float4((float)vid * 0.25, (float)iid * 0.25, 0.0, 1.0);
    o.col = float4((float)h, (float)(-(int)vid), 0.0, 1.0);
    return o;
}
"#;
    let ms_src = r#"
cbuffer Params : register(b0) {
    float4 gF;
    uint4 gU;
};
struct MV {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void MSMain(uint gtid : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices MV verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float2 fw = fwidth(gF.xy + float2((float)gtid, (float)gid.x));
    uint bits = countbits(gU.x + gtid) + countbits(reversebits(gU.y)) + firstbithigh(gU.z | 1u);
    bool pred = any(isnan(gF)) || all(isinf(gF.xy));
    verts[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    verts[gtid].col = float4(fw.x, fw.y, (float)bits, pred ? 1.0 : -1.0);
    if (gtid == 0u) {
        tris[0] = uint3(0u, 1u, 2u);
    }
}
"#;
    let as_src = r#"
cbuffer Params : register(b0) {
    float4 gF;
    uint4 gU;
};
struct Pay { uint v; };
groupshared Pay gPay;
[numthreads(1, 1, 1)]
void ASMain(uint gtid : SV_GroupIndex) {
    float dx = ddx(gF.x);
    float dy = ddy(gF.y);
    uint bits = countbits(reversebits(gU.x + gtid)) + firstbithigh(gU.y | 1u);
    bool pred = any(isnan(gF.xy)) && !all(isinf(gF.zw));
    gPay.v = bits + (pred ? 1u : 0u) + (uint)(dx + dy);
    DispatchMesh(1, 1, 1, gPay);
}
"#;
    let lib_src = r#"
cbuffer Params : register(b0) {
    float4 gF;
    uint4 gU;
};
RWStructuredBuffer<float4> gOut : register(u0);
[shader("raygeneration")]
void RayGenMain() {
    uint2 px = DispatchRaysIndex().xy;
    uint bits = countbits(gU.x ^ px.x) + countbits(reversebits(gU.y ^ px.y)) + firstbithigh(gU.z | 1u);
    bool pred = any(isnan(gF)) || all(isinf(gF.xy));
    gOut[px.x + px.y] = float4((float)bits, pred ? 1.0 : 0.0, -gF.x, -gF.y);
}
"#;

    for (src, entry, target, label) in [
        (cs_src, "CSMain", "cs_5_0", "e524_cs_5_0"),
        (cs_src, "CSMain", "cs_6_6", "e524_cs_6_6"),
        (ps_src, "PSMain", "ps_5_0", "e524_ps_5_0"),
        (ps_src, "PSMain", "ps_6_6", "e524_ps_6_6"),
        (vs_src, "VSMain", "vs_5_0", "e524_vs_5_0"),
        (ms_src, "MSMain", "ms_6_5", "e524_ms_6_5"),
        (as_src, "ASMain", "as_6_5", "e524_as_6_5"),
        (lib_src, "RayGenMain", "lib_6_5", "e524_lib_6_5"),
    ] {
        let spv = compile_hlsl(src, entry, target, label);
        check_spirv_and_double_opt(&spv, label);
    }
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
const FUNC_CODE_INST_CALL: u32 = 34;

const DXOP_ISNAN: u32 = 8;
const DXOP_ISINF: u32 = 9;
const DXOP_BFREV: u32 = 30;
const DXOP_COUNTBITS: u32 = 31;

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
fn entry524_binary_dxil_bit_and_special_float_parity() {
    let mut bw = BitcodeWriter::new();
    let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let bi = bw.enter_subblock(4, BLOCKINFO_BLOCK_ID, 2);
    bw.write_unabbrev(2, BLOCKINFO_CODE_SETBID, &[12]);
    bw.end_subblock(4, bi);

    // Types: 0 void, 1 i32, 2 f32, 3 i1, 4 fn() void,
    //        5 fn(i32, i32)->i32, 6 fn(i32, f32)->i1
    let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[7]);
    bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    bw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 5
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 2]); // 6
    bw.end_subblock(4, tb);

    bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1: dx.op.unaryBits.i32
    bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: dx.op.isSpecialFloat.f32

    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    bw.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_BFREV))],
    ); // 3
    bw.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_COUNTBITS))],
    ); // 4
    bw.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_ISNAN))],
    ); // 5
    bw.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_ISINF))],
    ); // 6
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x1234_5678)]); // 7
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // f32
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.5f32.to_bits())]); // 8
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.unaryBits.i32"),
        (2, "dx.op.isSpecialFloat.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_str(&mut bw, 4, "cs"); // 0
    md_val(&mut bw, 4, 1, 7); // 1: i32
    md_node(&mut bw, 4, &[1, 2, 2]); // 2: cs_6_0
    md_named(&mut bw, 4, "dx.shaderModel", &[2]);
    md_str(&mut bw, 4, "main"); // 3
    md_val(&mut bw, 4, 4, 0); // 4: fn main
    md_node(&mut bw, 4, &[5, 4, 0, 0, 0]); // 5
    md_named(&mut bw, 4, "dx.entryPoints", &[5]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    // 9: bbrev(0x12345678)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(9, 1), rel(9, 3), rel(9, 7)],
    );
    // 10: countbits(v9)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(10, 1), rel(10, 4), rel(10, 9)],
    );
    // 11: isnan(1.5)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(11, 2), rel(11, 5), rel(11, 8)],
    );
    // 12: isinf(1.5)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(12, 2), rel(12, 6), rel(12, 8)],
    );
    bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    bw.end_subblock(4, fb);
    bw.end_subblock(2, mb);

    let bc = bw.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    let container = build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (lowered, _) = compile_dxil_to_spirv(
        &container,
        "e524_dxil_bits_special_float",
        WaveTarget::Wave32,
        None,
        (32, 1, 1),
        None,
    )
    .expect("binary DXIL bit/special-float cs_6_0 should compile cleanly");
    check_spirv_and_double_opt(&lowered.spirv.words, "e524_dxil_bits_special_float");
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

fn gen_fuzz_body(rng: &mut SplitMix64, allow_derivs: bool) -> String {
    let bit_part = match rng.gen_range(4) {
        0 => "uint bm = countbits(gU.x ^ gIdx) + countbits(reversebits(gU.y + gIdx));",
        1 => "uint bm = firstbithigh(gU.x | 1u) + countbits(~gU.y);",
        2 => "int si = -(int)(gU.z & 127u); uint bm = countbits((uint)si ^ reversebits(gU.w));",
        _ => "uint bm = countbits(reversebits(gU.x & 0xFFFFu)) + firstbithigh((gU.y ^ gIdx) | 1u);",
    };
    let pred_part = match rng.gen_range(4) {
        0 => "bool bp = any(isnan(gA)) || all(isinf(gB.xy));",
        1 => "bool bp = !(any(isinf(gA.xyz)) && all(isnan(gB.zw)));",
        2 => "bool bp = (any(isnan(gB)) == all(isinf(gA.xy))) || !(gIdx == 0u);",
        _ => "bool bp = any(gA > gB) && !all(isnan(gA));",
    };
    let deriv_part = if allow_derivs {
        match rng.gen_range(4) {
            0 => "float2 dv = ddx(gA.xy) + ddy(gB.xy);",
            1 => "float2 dv = fwidth(gA.xy + gB.zw);",
            2 => "float2 dv = ddx_fine(gA.xy) - ddy_coarse(gB.xy);",
            _ => "float2 dv = float2(fwidth(gA.z), ddx_coarse(gB.w));",
        }
    } else {
        "float2 dv = -gA.xy;"
    };
    format!(
        "{bit_part}\n    {pred_part}\n    {deriv_part}\n    float4 acc = float4((float)bm, bp ? 1.0 : -1.0, dv.x, dv.y) + (-gB) * 0.125;"
    )
}

#[test]
fn entry524_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE524_2640_7B13_5E9A);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
cbuffer FuzzEntryBuiltinBits : register(b0) {
    float4 gA;
    float4 gB;
    uint4 gU;
    uint gIdx;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};
"#;
    let mut total = 0usize;
    for (target, entry) in stages {
        let allow_derivs = matches!(target, "ps_6_6" | "ms_6_5" | "as_6_5");
        for case_idx in 0..528usize {
            let body = gen_fuzz_body(&mut rng, allow_derivs);
            let src = match target {
                "cs_6_6" => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {{\n    {body}\n    gOut[dtid.x + gid.x] = acc + float4((float)gtid.x, (float)gidx, 0.0, 0.0) * 0.01;\n}}\n"
                ),
                "ps_6_6" => format!(
                    "{decls}\nfloat4 PSMain(float4 pos : SV_Position, bool ff : SV_IsFrontFace) : SV_Target0 {{\n    {body}\n    return acc + pos * 0.001 + (ff ? 0.5 : -0.5);\n}}\n"
                ),
                "ms_6_5" => format!(
                    "{decls}\nstruct MV {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(3, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices MV v[3], out indices uint3 t[1]) {{\n    SetMeshOutputCounts(3, 1);\n    {body}\n    v[gtid].pos = float4((float)gtid, (float)gid.x * 0.01, 0.0, 1.0);\n    v[gtid].col = acc;\n    if (gtid == 0u) {{ t[0] = uint3(0u, 1u, 2u); }}\n}}\n"
                ),
                "as_6_5" => format!(
                    "{decls}\nstruct Pay {{ uint v; }};\ngroupshared Pay gPay;\n[numthreads(1, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    {body}\n    gPay.v = (uint)(acc.x + acc.y + (float)gtid);\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
                ),
                _ => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    uint2 px = DispatchRaysIndex().xy;\n    {body}\n    gOut[px.x + px.y] = acc;\n}}\n"
                ),
            };
            let label = format!("e524_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
