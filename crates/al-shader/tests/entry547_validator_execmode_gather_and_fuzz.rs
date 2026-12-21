//! Entry #547 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (`OpExecutionMode` / `OpExecutionModeId` & stage rules):
//!    - Every `OpExecutionMode` (16) and `OpExecutionModeId` (331) target ID must be a declared
//!      `OpEntryPoint` function ID (never a helper function or non-function ID).
//!    - Stage-specific rules against each target entry point's `ExecutionModel`:
//!      `LocalSize`/`LocalSizeId`, `OriginUpperLeft`/`OriginLowerLeft`/`EarlyFragmentTests`/
//!      `DepthReplacing`/`DepthGreater`/`DepthLess`/`DepthUnchanged`, `Invocations`, and
//!      `OutputVertices`.
//! 2. Strengthened `validate_spirv` Rule B (`OpImageGather`, `OpImageDrefGather`, `OpImageFetch`,
//!    `OpImageRead`, `OpImageWrite` operand and result hygiene):
//!    - `OpImageGather` (96) and `OpImageDrefGather` (97): `OpTypeSampledImage`, float vector coord
//!      of matching dim, scalar int `Component` / scalar float `Dref`, 4-comp vector result of
//!      matching `SampledType`.
//!    - `OpImageFetch` (95): `OpTypeImage` (never `OpTypeSampledImage`), `Sampled != 2`, int coord.
//!    - `OpImageRead` (98) / `OpImageWrite` (99): `OpTypeImage` (never `OpTypeSampledImage`),
//!      int coord.
//! 3. Cross-stage `Gather*` + `GatherCmp*` + `SampleGrad` + `SampleBias` tests across
//!    `cs_5_0`, `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, plus negative `GatherCmp`
//!    on integer textures.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte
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
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_DECORATE: u16 = 71;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_EXECUTION_MODE_ID: u16 = 331;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESS_CTRL: u32 = 1;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_ORIGIN_LOWER_LEFT: u32 = 8;
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_DEPTH_UNCHANGED: u32 = 16;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Storage classes and decorations
const SC_UNIFORM_CONSTANT: u32 = 0;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;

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

fn base_stage_module(model: u32) -> (SectionBuilder, u32, u32, u32, u32) {
    let mut b = SectionBuilder::new();
    let entry_id = b.alloc();
    let t_void = b.alloc();
    let t_fn_void = b.alloc();
    let lbl = b.alloc();
    push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![model, entry_id];
    ep.extend(encode_str("main"));
    push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep);
    match model {
        EXEC_MODEL_GL_COMPUTE => {
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
            );
        }
        EXEC_MODEL_FRAGMENT => {
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
            );
        }
        EXEC_MODEL_GEOMETRY => {
            push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_GEOMETRY]);
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_OUTPUT_VERTICES, 3],
            );
        }
        EXEC_MODEL_TESS_CTRL => {
            push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_TESSELLATION]);
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_OUTPUT_VERTICES, 4],
            );
        }
        EXEC_MODEL_MESH_EXT => {
            push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]);
            push_inst(
                &mut b.exts,
                OP_EXTENSION,
                &encode_str("SPV_EXT_mesh_shader"),
            );
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
            );
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_OUTPUT_VERTICES, 3],
            );
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 1],
            );
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_OUTPUT_TRIANGLES_EXT],
            );
        }
        EXEC_MODEL_TASK_EXT => {
            push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]);
            push_inst(
                &mut b.exts,
                OP_EXTENSION,
                &encode_str("SPV_EXT_mesh_shader"),
            );
            push_inst(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[entry_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
            );
        }
        _ => {}
    }
    push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_FUNCTION,
        &[t_fn_void, t_void],
    );
    (b, entry_id, t_void, t_fn_void, lbl)
}

fn finish_void_entry(b: &mut SectionBuilder, entry_id: u32, t_void: u32, t_fn_void: u32, lbl: u32) {
    push_inst(
        &mut b.functions,
        OP_FUNCTION,
        &[t_void, entry_id, 0, t_fn_void],
    );
    push_inst(&mut b.functions, OP_LABEL, &[lbl]);
    push_inst(&mut b.functions, OP_RETURN, &[]);
    push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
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
fn entry547_rule_a_exec_mode_target_and_stage_consistency() {
    // Positive: GLCompute with LocalSizeId
    {
        let mut b = SectionBuilder::new();
        let entry_id = b.alloc();
        let t_void = b.alloc();
        let t_fn_void = b.alloc();
        let t_u32 = b.alloc();
        let c_1 = b.alloc();
        let lbl = b.alloc();
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
        push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, entry_id];
        ep.extend(encode_str("main"));
        push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE_ID,
            &[entry_id, EXEC_MODE_LOCAL_SIZE_ID, c_1, c_1, c_1],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_void, t_void],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_1, 1]);
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        validate_spirv(&b.finish()).expect("GLCompute with LocalSizeId should validate");
    }

    // Positive: Fragment with fragment-only modes
    for mode in [
        EXEC_MODE_ORIGIN_LOWER_LEFT,
        EXEC_MODE_EARLY_FRAGMENT_TESTS,
        EXEC_MODE_DEPTH_REPLACING,
        EXEC_MODE_DEPTH_GREATER,
        EXEC_MODE_DEPTH_LESS,
        EXEC_MODE_DEPTH_UNCHANGED,
    ] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_FRAGMENT);
        push_inst(&mut b.exec_modes, OP_EXECUTION_MODE, &[entry_id, mode]);
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        validate_spirv(&b.finish())
            .unwrap_or_else(|e| panic!("Fragment mode {mode} should validate: {e}"));
    }

    // Positive: Geometry with Invocations > 0 and OutputVertices > 0
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_GEOMETRY);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_INVOCATIONS, 4],
        );
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        validate_spirv(&b.finish()).expect("Geometry Invocations=4 should validate");
    }

    // Positive: TessellationControl, MeshEXT, and TaskEXT
    for model in [
        EXEC_MODEL_TESS_CTRL,
        EXEC_MODEL_MESH_EXT,
        EXEC_MODEL_TASK_EXT,
    ] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(model);
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        validate_spirv(&b.finish())
            .unwrap_or_else(|e| panic!("stage model {model} should validate: {e}"));
    }

    // Positive: Multi-entry-point module with EarlyFragmentTests on Fragment only
    {
        let mut b = SectionBuilder::new();
        let vs_id = b.alloc();
        let fs_id = b.alloc();
        let t_void = b.alloc();
        let t_fn_void = b.alloc();
        let lbl_vs = b.alloc();
        let lbl_fs = b.alloc();
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
        push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
        let mut ep_fs = vec![EXEC_MODEL_FRAGMENT, fs_id];
        ep_fs.extend(encode_str("fs_main"));
        push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep_fs);
        let mut ep_vs = vec![EXEC_MODEL_VERTEX, vs_id];
        ep_vs.extend(encode_str("vs_main"));
        push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep_vs);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[fs_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
        );
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[fs_id, EXEC_MODE_EARLY_FRAGMENT_TESTS],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_void, t_void],
        );
        finish_void_entry(&mut b, vs_id, t_void, t_fn_void, lbl_vs);
        finish_void_entry(&mut b, fs_id, t_void, t_fn_void, lbl_fs);
        validate_spirv(&b.finish())
            .expect("multi-entry-point VS+FS with EarlyFragmentTests on FS should validate");
    }

    // Negative: OpExecutionMode on non-entry helper function
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_GL_COMPUTE);
        let helper_id = b.alloc();
        let lbl_h = b.alloc();
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[helper_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        finish_void_entry(&mut b, helper_id, t_void, t_fn_void, lbl_h);
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "is not a declared OpEntryPoint function ID",
        );
    }

    // Negative: OpExecutionMode on non-function ID (t_void)
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_GL_COMPUTE);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[t_void, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "is not a declared OpEntryPoint function ID",
        );
    }

    // Negative: OpExecutionModeId on non-entry helper function
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_GL_COMPUTE);
        let helper_id = b.alloc();
        let lbl_h = b.alloc();
        let t_u32 = b.alloc();
        let c_1 = b.alloc();
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE_ID,
            &[helper_id, EXEC_MODE_LOCAL_SIZE_ID, c_1, c_1, c_1],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_1, 1]);
        finish_void_entry(&mut b, helper_id, t_void, t_fn_void, lbl_h);
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "OpExecutionModeId target");
    }

    // Negative: OpExecutionMode with fewer than 2 operands
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_GL_COMPUTE);
        push_inst(&mut b.exec_modes, OP_EXECUTION_MODE, &[entry_id]);
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "at least 2 operands");
    }

    // Negative: LocalSize on Fragment
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_FRAGMENT);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "LocalSize/LocalSizeId is not valid",
        );
    }

    // Negative: LocalSizeId on Fragment
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_FRAGMENT);
        let t_u32 = b.alloc();
        let c_1 = b.alloc();
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE_ID,
            &[entry_id, EXEC_MODE_LOCAL_SIZE_ID, c_1, c_1, c_1],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_1, 1]);
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "LocalSize/LocalSizeId is not valid",
        );
    }

    // Negative: LocalSize with 0 dimension
    for dims in [[0u32, 1, 1], [1, 0, 1], [1, 1, 0]] {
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
            &[entry_id, EXEC_MODE_LOCAL_SIZE, dims[0], dims[1], dims[2]],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_void, t_void],
        );
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "dimensions must be non-zero");
    }

    // Negative: Fragment-only modes on GLCompute
    for mode in [
        EXEC_MODE_ORIGIN_UPPER_LEFT,
        EXEC_MODE_ORIGIN_LOWER_LEFT,
        EXEC_MODE_EARLY_FRAGMENT_TESTS,
        EXEC_MODE_DEPTH_REPLACING,
        EXEC_MODE_DEPTH_GREATER,
        EXEC_MODE_DEPTH_LESS,
        EXEC_MODE_DEPTH_UNCHANGED,
    ] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_GL_COMPUTE);
        push_inst(&mut b.exec_modes, OP_EXECUTION_MODE, &[entry_id, mode]);
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "is only valid in Fragment execution model",
        );
    }

    // Negative: Invocations on Fragment
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_FRAGMENT);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_INVOCATIONS, 2],
        );
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Invocations is only valid in Geometry execution model",
        );
    }

    // Negative: Invocations with 0 on Geometry
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_GEOMETRY);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_INVOCATIONS, 0],
        );
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "requires a positive invocation count operand",
        );
    }

    // Negative: OutputVertices on Vertex
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_VERTEX);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_OUTPUT_VERTICES, 3],
        );
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "OutputVertices is not valid");
    }

    // Negative: OutputVertices with 0 on Geometry
    {
        let mut b = SectionBuilder::new();
        let entry_id = b.alloc();
        let t_void = b.alloc();
        let t_fn_void = b.alloc();
        let lbl = b.alloc();
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_GEOMETRY]);
        push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![EXEC_MODEL_GEOMETRY, entry_id];
        ep.extend(encode_str("main"));
        push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_OUTPUT_VERTICES, 0],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_void, t_void],
        );
        finish_void_entry(&mut b, entry_id, t_void, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "requires a positive vertex count operand",
        );
    }
}

fn run_img_case(build: &dyn Fn(&mut SectionBuilder)) -> Result<(), String> {
    let (mut b, entry_id, t_void, t_fn_void, lbl) = base_stage_module(EXEC_MODEL_GL_COMPUTE);
    push_inst(
        &mut b.functions,
        OP_FUNCTION,
        &[t_void, entry_id, 0, t_fn_void],
    );
    push_inst(&mut b.functions, OP_LABEL, &[lbl]);
    build(&mut b);
    push_inst(&mut b.functions, OP_RETURN, &[]);
    push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
    validate_spirv(&b.finish())
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[test]
fn entry547_rule_b_image_gather_fetch_read_write_hygiene() {
    // Positive: OpImageGather (2D float)
    run_img_case(&|b| {
        let t_f32 = b.alloc();
        let t_i32 = b.alloc();
        let t_v2f = b.alloc();
        let t_v4f = b.alloc();
        let t_img = b.alloc();
        let t_samp = b.alloc();
        let t_si = b.alloc();
        let c_f0 = b.alloc();
        let c_uv = b.alloc();
        let c_comp = b.alloc();
        let v_img = add_uniform_const_var(b, t_img, 0);
        let v_samp = add_uniform_const_var(b, t_samp, 1);
        let l_img = b.alloc();
        let l_samp = b.alloc();
        let si = b.alloc();
        let r = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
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
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si, t_img],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_uv, c_f0, c_f0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_i32, c_comp, 0],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
        push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
        push_inst(
            &mut b.functions,
            OP_SAMPLED_IMAGE,
            &[t_si, si, l_img, l_samp],
        );
        push_inst(
            &mut b.functions,
            OP_IMAGE_GATHER,
            &[t_v4f, r, si, c_uv, c_comp],
        );
    })
    .expect("valid OpImageGather should pass");

    // Positive: OpImageDrefGather (2D float)
    run_img_case(&|b| {
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let t_v4f = b.alloc();
        let t_img = b.alloc();
        let t_samp = b.alloc();
        let t_si = b.alloc();
        let c_f0 = b.alloc();
        let c_uv = b.alloc();
        let v_img = add_uniform_const_var(b, t_img, 0);
        let v_samp = add_uniform_const_var(b, t_samp, 1);
        let l_img = b.alloc();
        let l_samp = b.alloc();
        let si = b.alloc();
        let r = b.alloc();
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
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_si, t_img],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f, c_uv, c_f0, c_f0],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
        push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
        push_inst(
            &mut b.functions,
            OP_SAMPLED_IMAGE,
            &[t_si, si, l_img, l_samp],
        );
        push_inst(
            &mut b.functions,
            OP_IMAGE_DREF_GATHER,
            &[t_v4f, r, si, c_uv, c_f0],
        );
    })
    .expect("valid OpImageDrefGather should pass");

    // Positive: OpImageFetch (Sampled=1), OpImageRead (Sampled=2), OpImageWrite (Sampled=2)
    run_img_case(&|b| {
        let t_f32 = b.alloc();
        let t_i32 = b.alloc();
        let t_v2i = b.alloc();
        let t_v4f = b.alloc();
        let t_img_s = b.alloc();
        let t_img_rw = b.alloc();
        let c_i0 = b.alloc();
        let c_coord = b.alloc();
        let c_f0 = b.alloc();
        let c_texel = b.alloc();
        let v_s = add_uniform_const_var(b, t_img_s, 0);
        let v_rw = add_uniform_const_var(b, t_img_rw, 1);
        let l_s = b.alloc();
        let l_rw = b.alloc();
        let r_fetch = b.alloc();
        let r_read = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2i, t_i32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v4f, t_f32, 4],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_s, t_f32, 1, 0, 0, 0, 1, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_IMAGE,
            &[t_img_rw, t_f32, 1, 0, 0, 0, 2, 1],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_i0, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2i, c_coord, c_i0, c_i0],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v4f, c_texel, c_f0, c_f0, c_f0, c_f0],
        );
        push_inst(&mut b.functions, OP_LOAD, &[t_img_s, l_s, v_s]);
        push_inst(&mut b.functions, OP_LOAD, &[t_img_rw, l_rw, v_rw]);
        push_inst(
            &mut b.functions,
            OP_IMAGE_FETCH,
            &[t_v4f, r_fetch, l_s, c_coord],
        );
        push_inst(
            &mut b.functions,
            OP_IMAGE_READ,
            &[t_v4f, r_read, l_rw, c_coord],
        );
        push_inst(&mut b.functions, OP_IMAGE_WRITE, &[l_rw, c_coord, c_texel]);
    })
    .expect("valid fetch/read/write should pass");

    // Negative: OpImageGather with non-sampled-image (OpTypeImage)
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v2f = b.alloc();
            let t_v4f = b.alloc();
            let t_img = b.alloc();
            let c_f0 = b.alloc();
            let c_uv = b.alloc();
            let c_comp = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let l_img = b.alloc();
            let r = b.alloc();
            push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
            push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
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
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2f, c_uv, c_f0, c_f0],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT,
                &[t_i32, c_comp, 0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(
                &mut b.functions,
                OP_IMAGE_GATHER,
                &[t_v4f, r, l_img, c_uv, c_comp],
            );
        }),
        "expected OpTypeSampledImage",
    );

    // Negative: OpImageGather with float Component operand
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_v2f = b.alloc();
            let t_v4f = b.alloc();
            let t_img = b.alloc();
            let t_samp = b.alloc();
            let t_si = b.alloc();
            let c_f0 = b.alloc();
            let c_uv = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let v_samp = add_uniform_const_var(b, t_samp, 1);
            let l_img = b.alloc();
            let l_samp = b.alloc();
            let si = b.alloc();
            let r = b.alloc();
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
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
            );
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_si, t_img],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2f, c_uv, c_f0, c_f0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
            push_inst(
                &mut b.functions,
                OP_SAMPLED_IMAGE,
                &[t_si, si, l_img, l_samp],
            );
            push_inst(
                &mut b.functions,
                OP_IMAGE_GATHER,
                &[t_v4f, r, si, c_uv, c_f0],
            );
        }),
        "Component operand",
    );

    // Negative: OpImageGather with vec2 result
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v2f = b.alloc();
            let t_img = b.alloc();
            let t_samp = b.alloc();
            let t_si = b.alloc();
            let c_f0 = b.alloc();
            let c_uv = b.alloc();
            let c_comp = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let v_samp = add_uniform_const_var(b, t_samp, 1);
            let l_img = b.alloc();
            let l_samp = b.alloc();
            let si = b.alloc();
            let r = b.alloc();
            push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
            push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_VECTOR,
                &[t_v2f, t_f32, 2],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
            );
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_si, t_img],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2f, c_uv, c_f0, c_f0],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT,
                &[t_i32, c_comp, 0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
            push_inst(
                &mut b.functions,
                OP_SAMPLED_IMAGE,
                &[t_si, si, l_img, l_samp],
            );
            push_inst(
                &mut b.functions,
                OP_IMAGE_GATHER,
                &[t_v2f, r, si, c_uv, c_comp],
            );
        }),
        "4-component vector of image SampledType",
    );

    // Negative: OpImageGather with 1D image (scalar coord forbidden)
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v4f = b.alloc();
            let t_img = b.alloc();
            let t_samp = b.alloc();
            let t_si = b.alloc();
            let c_f0 = b.alloc();
            let c_comp = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let v_samp = add_uniform_const_var(b, t_samp, 1);
            let l_img = b.alloc();
            let l_samp = b.alloc();
            let si = b.alloc();
            let r = b.alloc();
            push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SAMPLED_1D]);
            push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
            push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_VECTOR,
                &[t_v4f, t_f32, 4],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 0, 0, 0, 0, 1, 0],
            );
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_si, t_img],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT,
                &[t_i32, c_comp, 0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
            push_inst(
                &mut b.functions,
                OP_SAMPLED_IMAGE,
                &[t_si, si, l_img, l_samp],
            );
            push_inst(
                &mut b.functions,
                OP_IMAGE_GATHER,
                &[t_v4f, r, si, c_f0, c_comp],
            );
        }),
        "Dim to be 2D, Cube, or Rect",
    );

    // Negative: OpImageDrefGather with int Dref
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v2f = b.alloc();
            let t_v4f = b.alloc();
            let t_img = b.alloc();
            let t_samp = b.alloc();
            let t_si = b.alloc();
            let c_f0 = b.alloc();
            let c_i0 = b.alloc();
            let c_uv = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let v_samp = add_uniform_const_var(b, t_samp, 1);
            let l_img = b.alloc();
            let l_samp = b.alloc();
            let si = b.alloc();
            let r = b.alloc();
            push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
            push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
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
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
            );
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_si, t_img],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_i0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2f, c_uv, c_f0, c_f0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
            push_inst(
                &mut b.functions,
                OP_SAMPLED_IMAGE,
                &[t_si, si, l_img, l_samp],
            );
            push_inst(
                &mut b.functions,
                OP_IMAGE_DREF_GATHER,
                &[t_v4f, r, si, c_uv, c_i0],
            );
        }),
        "Dref operand",
    );

    // Negative: OpImageDrefGather with non-4-comp result (vec2)
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_v2f = b.alloc();
            let t_img = b.alloc();
            let t_samp = b.alloc();
            let t_si = b.alloc();
            let c_f0 = b.alloc();
            let c_uv = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let v_samp = add_uniform_const_var(b, t_samp, 1);
            let l_img = b.alloc();
            let l_samp = b.alloc();
            let si = b.alloc();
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
                &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
            );
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_si, t_img],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2f, c_uv, c_f0, c_f0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
            push_inst(
                &mut b.functions,
                OP_SAMPLED_IMAGE,
                &[t_si, si, l_img, l_samp],
            );
            push_inst(
                &mut b.functions,
                OP_IMAGE_DREF_GATHER,
                &[t_v2f, r, si, c_uv, c_f0],
            );
        }),
        "4-component vector of image SampledType",
    );

    // Negative: OpImageFetch on OpTypeSampledImage
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v2i = b.alloc();
            let t_v4f = b.alloc();
            let t_img = b.alloc();
            let t_samp = b.alloc();
            let t_si = b.alloc();
            let c_i0 = b.alloc();
            let c_coord = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let v_samp = add_uniform_const_var(b, t_samp, 1);
            let l_img = b.alloc();
            let l_samp = b.alloc();
            let si = b.alloc();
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
                OP_TYPE_VECTOR,
                &[t_v4f, t_f32, 4],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
            );
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_si, t_img],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_i0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2i, c_coord, c_i0, c_i0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
            push_inst(
                &mut b.functions,
                OP_SAMPLED_IMAGE,
                &[t_si, si, l_img, l_samp],
            );
            push_inst(&mut b.functions, OP_IMAGE_FETCH, &[t_v4f, r, si, c_coord]);
        }),
        "has type OpTypeSampledImage (expected OpTypeImage)",
    );

    // Negative: OpImageFetch on storage image (Sampled=2)
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v2i = b.alloc();
            let t_v4f = b.alloc();
            let t_img = b.alloc();
            let c_i0 = b.alloc();
            let c_coord = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let l_img = b.alloc();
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
                OP_TYPE_VECTOR,
                &[t_v4f, t_f32, 4],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 1, 0, 0, 0, 2, 1],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_i0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2i, c_coord, c_i0, c_i0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(
                &mut b.functions,
                OP_IMAGE_FETCH,
                &[t_v4f, r, l_img, c_coord],
            );
        }),
        "cannot be a storage image (Sampled=2)",
    );

    // Negative: OpImageRead on OpTypeSampledImage
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v2i = b.alloc();
            let t_v4f = b.alloc();
            let t_img = b.alloc();
            let t_samp = b.alloc();
            let t_si = b.alloc();
            let c_i0 = b.alloc();
            let c_coord = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let v_samp = add_uniform_const_var(b, t_samp, 1);
            let l_img = b.alloc();
            let l_samp = b.alloc();
            let si = b.alloc();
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
                OP_TYPE_VECTOR,
                &[t_v4f, t_f32, 4],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 1, 0, 0, 0, 2, 1],
            );
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_si, t_img],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_i0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2i, c_coord, c_i0, c_i0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
            push_inst(
                &mut b.functions,
                OP_SAMPLED_IMAGE,
                &[t_si, si, l_img, l_samp],
            );
            push_inst(&mut b.functions, OP_IMAGE_READ, &[t_v4f, r, si, c_coord]);
        }),
        "has type OpTypeSampledImage (expected OpTypeImage)",
    );

    // Negative: OpImageWrite on OpTypeSampledImage
    assert_err_contains(
        run_img_case(&|b| {
            let t_f32 = b.alloc();
            let t_i32 = b.alloc();
            let t_v2i = b.alloc();
            let t_v4f = b.alloc();
            let t_img = b.alloc();
            let t_samp = b.alloc();
            let t_si = b.alloc();
            let c_i0 = b.alloc();
            let c_f0 = b.alloc();
            let c_coord = b.alloc();
            let c_texel = b.alloc();
            let v_img = add_uniform_const_var(b, t_img, 0);
            let v_samp = add_uniform_const_var(b, t_samp, 1);
            let l_img = b.alloc();
            let l_samp = b.alloc();
            let si = b.alloc();
            push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
            push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_VECTOR,
                &[t_v2i, t_i32, 2],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_VECTOR,
                &[t_v4f, t_f32, 4],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_IMAGE,
                &[t_img, t_f32, 1, 0, 0, 0, 2, 1],
            );
            push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
            push_inst(
                &mut b.types_consts_globals,
                OP_TYPE_SAMPLED_IMAGE,
                &[t_si, t_img],
            );
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_i32, c_i0, 0]);
            push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f32, c_f0, 0]);
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v2i, c_coord, c_i0, c_i0],
            );
            push_inst(
                &mut b.types_consts_globals,
                OP_CONSTANT_COMPOSITE,
                &[t_v4f, c_texel, c_f0, c_f0, c_f0, c_f0],
            );
            push_inst(&mut b.functions, OP_LOAD, &[t_img, l_img, v_img]);
            push_inst(&mut b.functions, OP_LOAD, &[t_samp, l_samp, v_samp]);
            push_inst(
                &mut b.functions,
                OP_SAMPLED_IMAGE,
                &[t_si, si, l_img, l_samp],
            );
            push_inst(&mut b.functions, OP_IMAGE_WRITE, &[si, c_coord, c_texel]);
        }),
        "has type OpTypeSampledImage (expected OpTypeImage)",
    );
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
Texture2D<float4> g_t2d : register(t0);
Texture2D<uint4> g_t2du : register(t1);
Texture2D<int4> g_t2di : register(t2);
Texture2DArray<float4> g_t2da : register(t3);
TextureCube<float4> g_tcube : register(t4);
TextureCubeArray<float4> g_tcubea : register(t5);
Texture3D<float4> g_t3d : register(t6);
SamplerState g_samp : register(s0);
SamplerComparisonState g_csamp : register(s1);
RWStructuredBuffer<float4> g_out : register(u0);
";
    match profile {
        "ps_6_6" => format!(
            "{decls}
float4 main(float4 pos : SV_Position) : SV_Target {{
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    float2 uv = pos.xy * 0.01;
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
fn entry547_cross_stage_gather_samplegrad_and_samplebias() {
    let body = "\
acc += g_t2d.Gather(g_samp, uv);
acc += g_t2d.GatherRed(g_samp, uv, int2(1, 0));
acc += g_t2d.GatherGreen(g_samp, uv);
acc += g_t2d.GatherBlue(g_samp, uv);
acc += g_t2d.GatherAlpha(g_samp, uv);
acc += g_t2d.Gather(g_samp, uv, int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1));
acc += float4(g_t2du.GatherRed(g_samp, uv));
acc += float4(g_t2di.GatherGreen(g_samp, uv));
acc += g_t2d.GatherCmp(g_csamp, uv, 0.5);
acc += g_t2d.GatherCmpRed(g_csamp, uv, 0.25, int2(0, 1));
acc += g_t2da.Gather(g_samp, float3(uv, 1.0));
acc += g_t2da.GatherCmp(g_csamp, float3(uv, 1.0), 0.5);
acc += g_tcube.GatherRed(g_samp, float3(uv, 1.0));
acc += g_tcube.GatherCmpRed(g_csamp, float3(uv, 1.0), 0.5);
acc += g_tcubea.GatherAlpha(g_samp, float4(uv, 1.0, 0.0));
acc += g_tcubea.GatherCmp(g_csamp, float4(uv, 1.0, 0.0), 0.5);
acc += g_t2d.SampleGrad(g_samp, uv, float2(0.01, 0.0), float2(0.0, 0.01));
acc += g_t2d.SampleGrad(g_samp, uv, float2(0.01, 0.0), float2(0.0, 0.01), int2(1, -1), 0.5);
acc += g_t2da.SampleGrad(g_samp, float3(uv, 1.0), float2(0.01, 0.0), float2(0.0, 0.01));
acc += g_t3d.SampleGrad(g_samp, float3(uv, 0.5), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0));
acc += g_tcube.SampleGrad(g_samp, float3(uv, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0));
acc += g_t2d.SampleBias(g_samp, uv, 0.5);
acc += g_t2d.SampleBias(g_samp, uv, 0.5, int2(1, 0), 0.25);
acc += g_t2da.SampleBias(g_samp, float3(uv, 1.0), 0.25);
acc += g_t3d.SampleBias(g_samp, float3(uv, 0.5), 0.25);
acc += g_tcube.SampleBias(g_samp, float3(uv, 1.0), 0.25);
";
    for profile in ["cs_5_0", "cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        let src = wrap_stage(profile, body);
        let src_name = format!("gather_sample_{profile}.hlsl");
        let opts = HlslCompileOptions {
            entry_point: "main",
            target: profile,
            source_name: &src_name,
            defines: &[],
            flags: 0,
        };
        let compiled = compile_hlsl_to_spirv(&src, &opts)
            .unwrap_or_else(|e| panic!("Gather/SampleGrad/SampleBias failed for {profile}: {e}"));
        check_opt_idempotent(&compiled.spirv.words, &format!("gather_sample_{profile}"));
    }

    // Negative: GatherCmp on integer textures must fail cleanly with X3020
    for profile in ["cs_6_6", "ms_6_5"] {
        for bad in [
            "acc += g_t2du.GatherCmp(g_csamp, uv, 0.5);",
            "acc += g_t2di.GatherCmpRed(g_csamp, uv, 0.5);",
        ] {
            let src = wrap_stage(profile, bad);
            let opts = HlslCompileOptions {
                entry_point: "main",
                target: profile,
                source_name: "bad_gathercmp.hlsl",
                defines: &[],
                flags: 0,
            };
            assert_err_contains(compile_hlsl_to_spirv(&src, &opts), "X3020");
        }
    }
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
fn entry547_fuzz_2640_multi_stage_gather_sample_cases() {
    const PROFILES: [&str; 5] = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    const CASES_PER_PROFILE: usize = 528;
    const GATHER_OPS: [&str; 5] = [
        "Gather",
        "GatherRed",
        "GatherGreen",
        "GatherBlue",
        "GatherAlpha",
    ];
    const GATHER_CMP_OPS: [&str; 2] = ["GatherCmp", "GatherCmpRed"];
    const OFFSETS: [&str; 4] = ["", ", int2(1, 0)", ", int2(-1, 2)", ", int2(0, -1)"];

    let mut total = 0usize;
    let mut rng = Rng(0x5470_CAFE_BABE_1234);

    for profile in PROFILES {
        for case_idx in 0..CASES_PER_PROFILE {
            let mut body = String::new();
            let n_stmts = 1 + rng.pick(4);
            for _ in 0..n_stmts {
                let kind = rng.pick(6);
                let gop = GATHER_OPS[rng.pick(GATHER_OPS.len())];
                let gcop = GATHER_CMP_OPS[rng.pick(GATHER_CMP_OPS.len())];
                let off = OFFSETS[rng.pick(OFFSETS.len())];
                let bias = (rng.pick(7) as f32) * 0.25;
                let dref = (rng.pick(5) as f32) * 0.25;
                let branch = rng.pick(3) == 0;
                let stmt = match kind {
                    0 => format!("acc += g_t2d.{gop}(g_samp, uv{off});\n"),
                    1 => {
                        if rng.pick(3) == 0 {
                            format!("acc += float4(g_t2du.{gop}(g_samp, uv{off}));\n")
                        } else if rng.pick(2) == 0 {
                            format!("acc += float4(g_t2di.{gop}(g_samp, uv{off}));\n")
                        } else {
                            format!(
                                "acc += g_t2d.{gop}(g_samp, uv, int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1));\n"
                            )
                        }
                    }
                    2 => format!("acc += g_t2d.{gcop}(g_csamp, uv, {dref:.2}{off});\n"),
                    3 => {
                        let sel = rng.pick(3);
                        if sel == 0 {
                            format!("acc += g_t2da.{gop}(g_samp, float3(uv, 1.0){off});\n")
                        } else if sel == 1 {
                            format!("acc += g_tcube.{gop}(g_samp, float3(uv, 1.0));\n")
                        } else {
                            format!("acc += g_tcubea.{gcop}(g_csamp, float4(uv, 1.0, 0.0), {dref:.2});\n")
                        }
                    }
                    4 => {
                        if rng.pick(2) == 0 {
                            format!(
                                "acc += g_t2d.SampleGrad(g_samp, uv, float2(0.01, 0.0), float2(0.0, 0.01){off});\n"
                            )
                        } else {
                            "acc += g_t3d.SampleGrad(g_samp, float3(uv, 0.5), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0));\n".to_string()
                        }
                    }
                    _ => {
                        if rng.pick(2) == 0 {
                            format!("acc += g_t2d.SampleBias(g_samp, uv, {bias:.2}{off});\n")
                        } else {
                            format!(
                                "acc += g_t2d.SampleBias(g_samp, uv, {bias:.2}, int2(1, -1), 0.25);\n"
                            )
                        }
                    }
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
            let ctx = format!("fuzz547_{profile}_{case_idx}");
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
