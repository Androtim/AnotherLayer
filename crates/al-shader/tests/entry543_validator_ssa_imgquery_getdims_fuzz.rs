//! Entry #543 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (cross-function SSA scope & entry-block `OpVariable` hygiene):
//!    - Function-local result IDs (parameters, labels, variables, value ops) are owned by their
//!      enclosing `OpFunction` and cannot be referenced by instructions inside a different function.
//!    - `OpVariable` with `StorageClass::Function` must appear in the function entry block before
//!      any non-`OpVariable`/`OpLine`/`OpNoLine` instruction, never after arithmetic/load/store or
//!      in a non-entry block.
//! 2. Strengthened `validate_spirv` Rule B (image query, `OpSampledImage`, `OpImage`, and `NonUniform`):
//!    - `OpSampledImage` (86): exact 4 operands, `OpTypeImage` + `OpTypeSampler` -> matching
//!      `OpTypeSampledImage`.
//!    - `OpImage` (100): exact 3 operands, `OpTypeSampledImage` -> exact underlying `OpTypeImage`.
//!    - `OpImageQuerySizeLod` (103), `OpImageQuerySize` (104), `OpImageQueryLevels` (106),
//!      `OpImageQuerySamples` (107): exact arity, `OpTypeImage` operand, scalar/vector `OpTypeInt`
//!      result with exact dimensionality, `Lod` scalar int, dim and `MS` constraints.
//!    - `OpDecorate <id> NonUniform` (5300): requires `OpCapability ShaderNonUniform` (5301).
//! 3. Cross-stage `GetDimensions` tests across `Texture1D`, `Texture1DArray`, `Texture2D`,
//!    `Texture2DArray`, `Texture2DMS`, `Texture3D`, `TextureCube`, `TextureCubeArray`,
//!    `RWTexture2D`, `RWTexture3D`, `Buffer`, and `RWBuffer` on `cs_5_0`, `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`, plus negative DX12U arity error checks.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte
//!    idempotent, and zero panics.

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header and opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_LINE: u16 = 8;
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
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE: u16 = 100;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_I_ADD: u16 = 128;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;
const OP_NO_LINE: u16 = 317;
const OP_STRING: u16 = 7;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_SAMPLED_RECT: u32 = 37;
const CAP_INPUT_ATTACHMENT: u32 = 40;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;

// Execution models, modes, storage classes, decorations
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_FUNCTION: u32 = 7;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_BINDING: u32 = 33;
const DEC_NON_UNIFORM: u32 = 5300;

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
    debug: Vec<u32>,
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

    fn finish(self) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.exts);
        out.extend_from_slice(&self.mem_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.debug);
        out.extend_from_slice(&self.decos);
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

fn add_uniform_const_var(b: &mut SectionBuilder, pointee_ty: u32, binding: u32) -> u32 {
    let ptr_ty = b.alloc();
    let var_id = b.alloc();
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_POINTER,
        &[ptr_ty, SC_UNIFORM_CONSTANT, pointee_ty],
    );
    push_inst(
        &mut b.types_consts_globals,
        OP_VARIABLE,
        &[ptr_ty, var_id, SC_UNIFORM_CONSTANT],
    );
    push_inst(&mut b.decos, OP_DECORATE, &[var_id, DEC_DESCRIPTOR_SET, 0]);
    push_inst(&mut b.decos, OP_DECORATE, &[var_id, DEC_BINDING, binding]);
    var_id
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
fn entry543_rule_a_cross_fn_ssa_scope_and_entry_block_var_hygiene() {
    // Positive: helper with parameter, entry-block Function OpVariable interleaved with
    // OpLine/OpNoLine, OpFunctionCall from main, and main's own entry-block OpVariable.
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl_main) = base_compute_module();
        let t_u32 = b.alloc();
        let t_ptr_u32 = b.alloc();
        let t_fn_u32_u32 = b.alloc();
        let c_1 = b.alloc();
        let c_2 = b.alloc();
        let fn_helper = b.alloc();
        let p_x = b.alloc();
        let lbl_helper = b.alloc();
        let v_h = b.alloc();
        let r_h_add = b.alloc();
        let v_m = b.alloc();
        let r_call = b.alloc();
        let s_file = b.alloc();

        let mut str_ops = vec![s_file];
        str_ops.extend(encode_str("test.hlsl"));
        push_inst(&mut b.debug, OP_STRING, &str_ops);

        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_u32, SC_FUNCTION, t_u32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_u32_u32, t_u32, t_u32],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_1, 1]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_2, 2]);

        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_u32, fn_helper, 0, t_fn_u32_u32],
        );
        push_inst(&mut b.functions, OP_FUNCTION_PARAMETER, &[t_u32, p_x]);
        push_inst(&mut b.functions, OP_LABEL, &[lbl_helper]);
        push_inst(&mut b.functions, OP_LINE, &[s_file, 10, 1]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_u32, v_h, SC_FUNCTION],
        );
        push_inst(&mut b.functions, OP_NO_LINE, &[]);
        push_inst(&mut b.functions, OP_STORE, &[v_h, p_x]);
        push_inst(&mut b.functions, OP_I_ADD, &[t_u32, r_h_add, p_x, c_1]);
        push_inst(&mut b.functions, OP_RETURN_VALUE, &[r_h_add]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);

        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl_main]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_u32, v_m, SC_FUNCTION],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION_CALL,
            &[t_u32, r_call, fn_helper, c_2],
        );
        push_inst(&mut b.functions, OP_STORE, &[v_m, r_call]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);

        validate_spirv(&b.finish()).expect("valid multi-function module must pass");
    }

    // Negative: cross-function SSA references (value ref back, value ref forward, param ref, local var ref)
    for mode in 0..4u32 {
        let (mut b, entry_id, t_void, t_fn_void, lbl_main) = base_compute_module();
        let t_u32 = b.alloc();
        let t_ptr_u32 = b.alloc();
        let t_fn_u32_u32 = b.alloc();
        let c_1 = b.alloc();
        let fn_helper = b.alloc();
        let p_x = b.alloc();
        let lbl_helper = b.alloc();
        let v_h = b.alloc();
        let r_h_add = b.alloc();
        let r_m_add = b.alloc();

        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_u32, SC_FUNCTION, t_u32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_u32_u32, t_u32, t_u32],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_1, 1]);

        // helper defined first
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_u32, fn_helper, 0, t_fn_u32_u32],
        );
        push_inst(&mut b.functions, OP_FUNCTION_PARAMETER, &[t_u32, p_x]);
        push_inst(&mut b.functions, OP_LABEL, &[lbl_helper]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_u32, v_h, SC_FUNCTION],
        );
        if mode == 1 {
            // Forward reference: helper references r_m_add defined in main later.
            push_inst(&mut b.functions, OP_I_ADD, &[t_u32, r_h_add, r_m_add, c_1]);
        } else {
            push_inst(&mut b.functions, OP_I_ADD, &[t_u32, r_h_add, p_x, c_1]);
        }
        push_inst(&mut b.functions, OP_RETURN_VALUE, &[r_h_add]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);

        // main defined second
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl_main]);
        match mode {
            0 => push_inst(&mut b.functions, OP_I_ADD, &[t_u32, r_m_add, r_h_add, c_1]),
            1 => push_inst(&mut b.functions, OP_I_ADD, &[t_u32, r_m_add, c_1, c_1]),
            2 => push_inst(&mut b.functions, OP_I_ADD, &[t_u32, r_m_add, p_x, c_1]),
            _ => push_inst(&mut b.functions, OP_LOAD, &[t_u32, r_m_add, v_h]),
        }
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);

        assert_err_contains(validate_spirv(&b.finish()), "cross-function SSA reference");
    }

    // Negative: Function OpVariable after non-OpVariable instruction in entry block
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl_main) = base_compute_module();
        let t_u32 = b.alloc();
        let t_ptr_u32 = b.alloc();
        let c_1 = b.alloc();
        let r_add = b.alloc();
        let v_late = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_u32, SC_FUNCTION, t_u32],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_1, 1]);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl_main]);
        push_inst(&mut b.functions, OP_I_ADD, &[t_u32, r_add, c_1, c_1]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_u32, v_late, SC_FUNCTION],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "must appear before any non-OpVariable",
        );
    }

    // Negative: Function OpVariable in non-entry block (block #2)
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl_main) = base_compute_module();
        let t_u32 = b.alloc();
        let t_ptr_u32 = b.alloc();
        let lbl_2 = b.alloc();
        let v_blk2 = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_u32, SC_FUNCTION, t_u32],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl_main]);
        push_inst(&mut b.functions, OP_BRANCH, &[lbl_2]);
        push_inst(&mut b.functions, OP_LABEL, &[lbl_2]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_u32, v_blk2, SC_FUNCTION],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "must appear in the function entry block",
        );
    }
}

#[test]
fn entry543_rule_b_sampled_image_op_image_query_and_nonuniform_hygiene() {
    // Positive: valid OpSampledImage, OpImage, OpImageQuerySizeLod/Size/Levels/Samples, and NonUniform
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        for cap in [
            CAP_IMAGE_QUERY,
            CAP_SAMPLED_1D,
            CAP_SAMPLED_BUFFER,
            CAP_SAMPLED_RECT,
            CAP_INPUT_ATTACHMENT,
            CAP_SHADER_NON_UNIFORM,
        ] {
            push_inst(&mut b.caps, OP_CAPABILITY, &[cap]);
        }
        push_inst(
            &mut b.exts,
            OP_EXTENSION,
            &encode_str("SPV_EXT_descriptor_indexing"),
        );

        let t_f32 = b.alloc();
        let t_i32 = b.alloc();
        let t_u32 = b.alloc();
        let t_v2i = b.alloc();
        let t_v3u = b.alloc();
        let t_samp = b.alloc();
        let t_img_1d = b.alloc();
        let t_img_2d = b.alloc();
        let t_img_2d_arr = b.alloc();
        let t_img_2d_ms = b.alloc();
        let t_img_3d = b.alloc();
        let t_img_cube = b.alloc();
        let t_img_buf = b.alloc();
        let t_img_rect = b.alloc();
        let t_si_2d = b.alloc();
        let c_lod = b.alloc();

        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2i, t_i32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v3u, t_u32, 3],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_1d, t_f32, 0, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_2d, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_2d_arr, t_f32, 1, 0, 1, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_2d_ms, t_f32, 1, 0, 0, 1, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_3d, t_f32, 2, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_cube, t_f32, 3, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_buf, t_f32, 5, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_rect, t_f32, 4, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si_2d, t_img_2d],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_lod, 0]);

        let v_samp = add_uniform_const_var(&mut b, t_samp, 0);
        let v_1d = add_uniform_const_var(&mut b, t_img_1d, 1);
        let v_2d = add_uniform_const_var(&mut b, t_img_2d, 2);
        let v_2da = add_uniform_const_var(&mut b, t_img_2d_arr, 3);
        let v_2dms = add_uniform_const_var(&mut b, t_img_2d_ms, 4);
        let v_3d = add_uniform_const_var(&mut b, t_img_3d, 5);
        let v_cube = add_uniform_const_var(&mut b, t_img_cube, 6);
        let v_buf = add_uniform_const_var(&mut b, t_img_buf, 7);
        let v_rect = add_uniform_const_var(&mut b, t_img_rect, 8);

        let l_samp = b.alloc();
        let l_1d = b.alloc();
        let l_2d = b.alloc();
        let l_2da = b.alloc();
        let l_2dms = b.alloc();
        let l_3d = b.alloc();
        let l_cube = b.alloc();
        let l_buf = b.alloc();
        let l_rect = b.alloc();
        let r_si = b.alloc();
        let r_img = b.alloc();
        let q1 = b.alloc();
        let q2 = b.alloc();
        let q3 = b.alloc();
        let q4 = b.alloc();
        let q5 = b.alloc();
        let q6 = b.alloc();
        let q7 = b.alloc();
        let q8 = b.alloc();
        let q9 = b.alloc();

        push_inst(&mut b.decos, OP_DECORATE, &[l_2d, DEC_NON_UNIFORM]);

        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_1d, l_1d, v_1d]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_2d, l_2d, v_2d]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_2d_arr, l_2da, v_2da]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_2d_ms, l_2dms, v_2dms]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_3d, l_3d, v_3d]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_cube, l_cube, v_cube]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_buf, l_buf, v_buf]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_rect, l_rect, v_rect]);
        push_inst(
            &mut b.functions,
            OP_SAMPLED_IMAGE,
            &[t_si_2d, r_si, l_2d, l_samp],
        );
        push_inst(&mut b.functions, OP_IMAGE, &[t_img_2d, r_img, r_si]);
        push_inst(
            &mut b.functions,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[t_i32, q1, l_1d, c_lod],
        );
        push_inst(
            &mut b.functions,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[t_v2i, q2, l_2d, c_lod],
        );
        push_inst(
            &mut b.functions,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[t_v3u, q3, l_2da, c_lod],
        );
        push_inst(
            &mut b.functions,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[t_v3u, q4, l_3d, c_lod],
        );
        push_inst(
            &mut b.functions,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[t_v2i, q5, l_cube, c_lod],
        );
        push_inst(&mut b.functions, OP_IMAGE_QUERY_SIZE, &[t_u32, q6, l_buf]);
        push_inst(&mut b.functions, OP_IMAGE_QUERY_SIZE, &[t_v2i, q7, l_rect]);
        push_inst(&mut b.functions, OP_IMAGE_QUERY_LEVELS, &[t_u32, q8, l_2d]);
        push_inst(
            &mut b.functions,
            OP_IMAGE_QUERY_SAMPLES,
            &[t_i32, q9, l_2dms],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);

        validate_spirv(&b.finish()).expect("valid image query/sampled image module must pass");
    }

    // Helper for negative Rule B cases
    let run_neg_case = |needle: &str, build: &dyn Fn(&mut SectionBuilder, u32, u32)| {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_IMAGE_QUERY]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SAMPLED_BUFFER]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SAMPLED_RECT]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_INPUT_ATTACHMENT]);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        build(&mut b, t_void, t_fn_void);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), needle);
    };

    // Negative: OpSampledImage bad arity, wrong Image, wrong Sampler, wrong result, wrapped mismatch
    run_neg_case("OpSampledImage requires exactly 4 operands", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        let t_si = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si, t_img],
        );
        push_inst(&mut b.functions, OP_SAMPLED_IMAGE, &[t_si, r, t_f32]);
    });

    run_neg_case("must be OpTypeImage", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_samp = b.alloc();
        let t_img = b.alloc();
        let t_si = b.alloc();
        let c_f = b.alloc();
        let v_s = add_uniform_const_var(b, t_samp, 0);
        let l_s = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si, t_img],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f, 0]);
        push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_s, v_s]);
        push_inst(&mut b.functions, OP_SAMPLED_IMAGE, &[t_si, r, c_f, l_s]);
    });

    run_neg_case("must be OpTypeSampler", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        let t_si = b.alloc();
        let v_i = add_uniform_const_var(b, t_img, 0);
        let l_i = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si, t_img],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
        push_inst(&mut b.functions, OP_SAMPLED_IMAGE, &[t_si, r, l_i, l_i]);
    });

    run_neg_case("wraps image type", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_samp = b.alloc();
        let t_img2 = b.alloc();
        let t_img3 = b.alloc();
        let t_si3 = b.alloc();
        let v_i = add_uniform_const_var(b, t_img2, 0);
        let v_s = add_uniform_const_var(b, t_samp, 1);
        let l_i = b.alloc();
        let l_s = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img2, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img3, t_f32, 2, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si3, t_img3],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img2, l_i, v_i]);
        push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_s, v_s]);
        push_inst(&mut b.functions, OP_SAMPLED_IMAGE, &[t_si3, r, l_i, l_s]);
    });

    // Negative: OpImage wrong arity, non-sampled-image operand, wrong underlying type
    run_neg_case("OpImage requires exactly 3 operands", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(&mut b.functions, OP_IMAGE, &[t_img, r]);
    });

    run_neg_case("must be OpTypeSampledImage", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        let v_i = add_uniform_const_var(b, t_img, 0);
        let l_i = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
        push_inst(&mut b.functions, OP_IMAGE, &[t_img, r, l_i]);
    });

    run_neg_case("does not match underlying OpTypeImage", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_samp = b.alloc();
        let t_img2 = b.alloc();
        let t_img3 = b.alloc();
        let t_si2 = b.alloc();
        let v_i = add_uniform_const_var(b, t_img2, 0);
        let v_s = add_uniform_const_var(b, t_samp, 1);
        let l_i = b.alloc();
        let l_s = b.alloc();
        let r_si = b.alloc();
        let r_img = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img2, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img3, t_f32, 2, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si2, t_img2],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img2, l_i, v_i]);
        push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_s, v_s]);
        push_inst(&mut b.functions, OP_SAMPLED_IMAGE, &[t_si2, r_si, l_i, l_s]);
        push_inst(&mut b.functions, OP_IMAGE, &[t_img3, r_img, r_si]);
    });

    // Negative: OpImageQuerySizeLod wrong dim (Buffer/SubpassData), MS=1, float Lod, wrong result dims
    for (dim, ms, needle) in [
        (5u32, 0u32, "does not support OpTypeImage Dim=5"),
        (6, 0, "does not support OpTypeImage Dim=6"),
        (1, 1, "does not support multisampled images"),
    ] {
        run_neg_case(needle, &|b, _, _| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v2i = b.alloc();
            let t_img = b.alloc();
            let c_lod = b.alloc();
            let v_i = add_uniform_const_var(b, t_img, 0);
            let l_i = b.alloc();
            let r = b.alloc();
            push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
            push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_VECTOR,
                &[t_v2i, t_i32, 2],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, dim, 0, 0, ms, 1, 0],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_lod, 0]);
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
            push_inst(
                &mut b.functions,
                OP_IMAGE_QUERY_SIZE_LOD,
                &[t_v2i, r, l_i, c_lod],
            );
        });
    }

    run_neg_case("Lod operand", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_i32 = b.alloc();
        let t_v2i = b.alloc();
        let t_img = b.alloc();
        let c_flod = b.alloc();
        let v_i = add_uniform_const_var(b, t_img, 0);
        let l_i = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2i, t_i32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_flod, 0],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
        push_inst(
            &mut b.functions,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[t_v2i, r, l_i, c_flod],
        );
    });

    run_neg_case("result has 3 component(s), expected 2", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_i32 = b.alloc();
        let t_v3i = b.alloc();
        let t_img = b.alloc();
        let c_lod = b.alloc();
        let v_i = add_uniform_const_var(b, t_img, 0);
        let l_i = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v3i, t_i32, 3],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_lod, 0]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
        push_inst(
            &mut b.functions,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[t_v3i, r, l_i, c_lod],
        );
    });

    // Negative: OpImageQuerySize wrong result type / dim
    run_neg_case("must be scalar or vector OpTypeInt", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let t_img = b.alloc();
        let v_i = add_uniform_const_var(b, t_img, 0);
        let l_i = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 1, 1, 0],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
        push_inst(&mut b.functions, OP_IMAGE_QUERY_SIZE, &[t_v2f, r, l_i]);
    });

    // Negative: OpImageQueryLevels rejects Buffer and SubpassData and vector results
    for dim in [5u32, 6u32] {
        run_neg_case("does not support Dim=", &|b, _, _| {
            let t_f32 = b.alloc();
            let t_u32 = b.alloc();
            let t_img = b.alloc();
            let v_i = add_uniform_const_var(b, t_img, 0);
            let l_i = b.alloc();
            let r = b.alloc();
            push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
            push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, dim, 0, 0, 0, 1, 0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
            push_inst(&mut b.functions, OP_IMAGE_QUERY_LEVELS, &[t_u32, r, l_i]);
        });
    }

    run_neg_case("must be scalar OpTypeInt", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_v2u = b.alloc();
        let t_img = b.alloc();
        let v_i = add_uniform_const_var(b, t_img, 0);
        let l_i = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2u, t_u32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
        push_inst(&mut b.functions, OP_IMAGE_QUERY_LEVELS, &[t_v2u, r, l_i]);
    });

    // Negative: OpImageQuerySamples requires MS=1 and scalar int
    run_neg_case("requires multisampled OpTypeImage", &|b, _, _| {
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_img = b.alloc();
        let v_i = add_uniform_const_var(b, t_img, 0);
        let l_i = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
        push_inst(&mut b.functions, OP_IMAGE_QUERY_SAMPLES, &[t_u32, r, l_i]);
    });

    // Negative: OpDecorate <id> NonUniform without ShaderNonUniform capability
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        push_inst(
            &mut b.exts,
            OP_EXTENSION,
            &encode_str("SPV_EXT_descriptor_indexing"),
        );
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        let v_i = add_uniform_const_var(&mut b, t_img, 0);
        let l_i = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(&mut b.decos, OP_DECORATE, &[l_i, DEC_NON_UNIFORM]);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_i, v_i]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "ShaderNonUniform");
    }
}

fn check_opt_idempotent(words: &[u32], ctx: &str) {
    validate_spirv(words).unwrap_or_else(|e| panic!("{ctx} pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("{ctx} opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{ctx} post-opt invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{ctx} opt2 failed: {e}"));
    assert_eq!(opt1, opt2, "{ctx} double-opt not byte-for-byte idempotent");
}

fn wrap_stage(profile: &str, body: &str) -> String {
    let decls = "\
Texture1D<float4> g_t1d : register(t0);
Texture1DArray<float4> g_t1da : register(t1);
Texture2D<float4> g_t2d : register(t2);
Texture2DArray<float4> g_t2da : register(t3);
Texture2DMS<float4> g_t2dms : register(t4);
Texture3D<float4> g_t3d : register(t5);
TextureCube<float4> g_tcube : register(t6);
TextureCubeArray<float4> g_tcubea : register(t7);
Buffer<float4> g_buf : register(t8);
RWTexture2D<float4> g_rwt2d : register(u0);
RWTexture3D<float4> g_rwt3d : register(u1);
RWBuffer<uint> g_rwbuf : register(u2);
RWStructuredBuffer<uint> g_out : register(u3);
ByteAddressBuffer g_bab : register(t9);
";
    match profile {
        "ps_6_6" => format!(
            "{decls}
float4 main(float4 pos : SV_Position) : SV_Target {{
    uint acc = 0u;
    {body}
    return float4(float(acc), 1.0, 0.0, 1.0);
}}"
        ),
        "ms_6_5" => format!(
            "{decls}
struct VOut {{ float4 pos : SV_Position; }};
[outputtopology(\"triangle\")]
[numthreads(1, 1, 1)]
void main(out vertices VOut verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    uint acc = 0u;
    {body}
    verts[0].pos = float4(float(acc), 0.0, 0.0, 1.0);
    verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
    verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
}}"
        ),
        "as_6_5" => format!(
            "{decls}
struct Payload {{ uint val; }};
groupshared Payload g_payload;
[numthreads(1, 1, 1)]
void main() {{
    uint acc = 0u;
    {body}
    g_payload.val = acc;
    DispatchMesh(1, 1, 1, g_payload);
}}"
        ),
        "lib_6_5" => format!(
            "{decls}
[shader(\"raygeneration\")]
void main() {{
    uint acc = 0u;
    {body}
    g_out[0] = acc;
}}"
        ),
        _ => format!(
            "{decls}
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint acc = 0u;
    {body}
    g_out[tid.x] = acc;
}}"
        ),
    }
}

#[test]
fn entry543_cross_stage_getdimensions_all_resource_types() {
    let body = "\
uint w = 0u, h = 0u, d = 0u, e = 0u, lv = 0u, ns = 0u;
g_t1d.GetDimensions(w); acc += w;
g_t1d.GetDimensions(0u, w, lv); acc += w + lv;
g_t1da.GetDimensions(w, e); acc += w + e;
g_t1da.GetDimensions(0u, w, e, lv); acc += w + e + lv;
g_t2d.GetDimensions(w, h); acc += w + h;
g_t2d.GetDimensions(0u, w, h, lv); acc += w + h + lv;
g_t2da.GetDimensions(w, h, e); acc += w + h + e;
g_t2da.GetDimensions(0u, w, h, e, lv); acc += w + h + e + lv;
g_t2dms.GetDimensions(w, h, ns); acc += w + h + ns;
g_t3d.GetDimensions(w, h, d); acc += w + h + d;
g_t3d.GetDimensions(0u, w, h, d, lv); acc += w + h + d + lv;
g_tcube.GetDimensions(w, h); acc += w + h;
g_tcube.GetDimensions(0u, w, h, lv); acc += w + h + lv;
g_tcubea.GetDimensions(w, h, e); acc += w + h + e;
g_tcubea.GetDimensions(0u, w, h, e, lv); acc += w + h + e + lv;
g_rwt2d.GetDimensions(w, h); acc += w + h;
g_rwt3d.GetDimensions(w, h, d); acc += w + h + d;
g_buf.GetDimensions(w); acc += w;
g_rwbuf.GetDimensions(w); acc += w;
";
    for profile in ["cs_5_0", "cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        let src = wrap_stage(profile, body);
        let src_name = format!("getdims_{profile}.hlsl");
        let opts = HlslCompileOptions {
            entry_point: "main",
            target: profile,
            source_name: &src_name,
            defines: &[],
            flags: 0,
        };
        let compiled = compile_hlsl_to_spirv(&src, &opts)
            .unwrap_or_else(|e| panic!("GetDimensions compile failed for {profile}: {e}"));
        check_opt_idempotent(&compiled.spirv.words, &format!("getdims_{profile}"));
    }

    // Negative arity checks on both SM6 (`cs_6_6`) and DX12U (`ms_6_5`) backends
    // (must return clean compile errors, never panic).
    let bad_calls_cs66 = [
        ("g_t2d.GetDimensions();", "X3013"),
        ("uint w = 0u; g_t2d.GetDimensions(w);", "X3013"),
        (
            "uint w = 0u, h = 0u, z = 0u; g_t2d.GetDimensions(w, h, z);",
            "X3013",
        ),
        ("uint w = 0u; g_rwt2d.GetDimensions(w);", "X3013"),
        (
            "uint w = 0u, h = 0u, z = 0u; g_rwt2d.GetDimensions(w, h, z);",
            "X3013",
        ),
        ("g_buf.GetDimensions();", "X3013"),
        ("uint w = 0u, h = 0u; g_buf.GetDimensions(w, h);", "X3013"),
        ("uint w = 0u, h = 0u; g_rwbuf.GetDimensions(w, h);", "X3013"),
        ("uint w = 0u, h = 0u; g_bab.GetDimensions(w, h);", "X3013"),
        (
            "uint n = 0u, s = 0u, z = 0u; g_out.GetDimensions(n, s, z);",
            "X3013",
        ),
    ];
    for (bad, code) in bad_calls_cs66 {
        let src = wrap_stage("cs_6_6", bad);
        let opts = HlslCompileOptions {
            entry_point: "main",
            target: "cs_6_6",
            source_name: "bad_getdims_cs66.hlsl",
            defines: &[],
            flags: 0,
        };
        assert_err_contains(compile_hlsl_to_spirv(&src, &opts), code);
    }

    let bad_calls_dx12u = [
        ("g_t2d.GetDimensions();", "X3013"),
        ("uint w = 0u; g_t2d.GetDimensions(w);", "X3013"),
        (
            "uint w = 0u, h = 0u, z = 0u; g_t2d.GetDimensions(w, h, z);",
            "X3013",
        ),
        ("uint w = 0u; g_rwt2d.GetDimensions(w);", "X3013"),
        (
            "uint w = 0u, h = 0u, z = 0u; g_rwt2d.GetDimensions(w, h, z);",
            "X3013",
        ),
        ("g_buf.GetDimensions();", "X3013"),
        ("uint w = 0u, h = 0u; g_buf.GetDimensions(w, h);", "X3013"),
        ("uint w = 0u, h = 0u; g_rwbuf.GetDimensions(w, h);", "X3013"),
        ("uint w = 0u, h = 0u; g_bab.GetDimensions(w, h);", "X3013"),
        (
            "uint n = 0u, s = 0u, z = 0u; g_out.GetDimensions(n, s, z);",
            "X3014",
        ),
    ];
    for (bad, code) in bad_calls_dx12u {
        let src = wrap_stage("ms_6_5", bad);
        let opts = HlslCompileOptions {
            entry_point: "main",
            target: "ms_6_5",
            source_name: "bad_getdims_dx12u.hlsl",
            defines: &[],
            flags: 0,
        };
        assert_err_contains(compile_hlsl_to_spirv(&src, &opts), code);
    }
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn entry543_fuzz_2640_multistage_ssa_imgquery_getdims() {
    let profiles = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut rng = XorShift64(0x0543_2026_CAFE_BABEu64);
    let mut total = 0usize;

    for profile in profiles {
        for case_idx in 0..528usize {
            let r = rng.next();
            let q_mode = (r & 0x7) as u32;
            let with_branch = ((r >> 3) & 1) != 0;
            let with_mip = ((r >> 4) & 1) != 0;
            let mip_lit = ((r >> 5) & 3) as u32;

            let q_stmt = match q_mode {
                0 if with_mip => format!(
                    "uint qw = 0u, ql = 0u; g_t1d.GetDimensions({mip_lit}u, qw, ql); acc += qw + ql;"
                ),
                0 => "uint qw = 0u; g_t1d.GetDimensions(qw); acc += qw;".to_string(),
                1 if with_mip => format!(
                    "uint qw = 0u, qe = 0u, ql = 0u; g_t1da.GetDimensions({mip_lit}u, qw, qe, ql); acc += qw + qe + ql;"
                ),
                1 => "uint qw = 0u, qe = 0u; g_t1da.GetDimensions(qw, qe); acc += qw + qe;"
                    .to_string(),
                2 if with_mip => format!(
                    "uint qw = 0u, qh = 0u, ql = 0u; g_t2d.GetDimensions({mip_lit}u, qw, qh, ql); acc += qw + qh + ql;"
                ),
                2 => "uint qw = 0u, qh = 0u; g_t2d.GetDimensions(qw, qh); acc += qw + qh;"
                    .to_string(),
                3 if with_mip => format!(
                    "uint qw = 0u, qh = 0u, qe = 0u, ql = 0u; g_t2da.GetDimensions({mip_lit}u, qw, qh, qe, ql); acc += qw + qh + qe + ql;"
                ),
                3 => "uint qw = 0u, qh = 0u, qe = 0u; g_t2da.GetDimensions(qw, qh, qe); acc += qw + qh + qe;".to_string(),
                4 => "uint qw = 0u, qh = 0u, qs = 0u; g_t2dms.GetDimensions(qw, qh, qs); acc += qw + qh + qs;".to_string(),
                5 if with_mip => format!(
                    "uint qw = 0u, qh = 0u, qd = 0u, ql = 0u; g_t3d.GetDimensions({mip_lit}u, qw, qh, qd, ql); acc += qw + qh + qd + ql;"
                ),
                5 => "uint qw = 0u, qh = 0u, qd = 0u; g_t3d.GetDimensions(qw, qh, qd); acc += qw + qh + qd;".to_string(),
                6 if with_mip => format!(
                    "uint qw = 0u, qh = 0u, ql = 0u; g_tcube.GetDimensions({mip_lit}u, qw, qh, ql); acc += qw + qh + ql;"
                ),
                6 => "uint qw = 0u, qh = 0u, qe = 0u; g_tcubea.GetDimensions(qw, qh, qe); acc += qw + qh + qe;".to_string(),
                _ if with_mip => "uint rw = 0u, rh = 0u, bw = 0u; g_rwt2d.GetDimensions(rw, rh); g_buf.GetDimensions(bw); acc += rw + rh + bw;".to_string(),
                _ => "uint rw = 0u, rh = 0u, rd = 0u, rb = 0u; g_rwt3d.GetDimensions(rw, rh, rd); g_rwbuf.GetDimensions(rb); acc += rw + rh + rd + rb;".to_string(),
            };

            let body = if with_branch {
                format!(
                    "if ((acc & 1u) == 0u) {{ {q_stmt} }} else {{ uint bw = 0u; g_buf.GetDimensions(bw); acc ^= bw; }}"
                )
            } else {
                q_stmt
            };

            let src = wrap_stage(profile, &body);
            let src_name = format!("fuzz_{profile}_{case_idx}.hlsl");
            let opts = HlslCompileOptions {
                entry_point: "main",
                target: profile,
                source_name: &src_name,
                defines: &[],
                flags: 0,
            };
            let compiled = compile_hlsl_to_spirv(&src, &opts)
                .unwrap_or_else(|e| panic!("fuzz {profile} #{case_idx} compile failed: {e}"));
            check_opt_idempotent(&compiled.spirv.words, &format!("fuzz_{profile}_{case_idx}"));
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
