//! Entry #536 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (structured control-flow merge integrity):
//!    - `OpSelectionMerge` (247) must be immediately followed by `OpBranchConditional` (250)
//!      or `OpSwitch` (251), never `OpBranch`, `OpReturn`, `OpKill`, or non-branch instructions,
//!      and its merge target must be a declared `OpLabel` in the same function distinct from
//!      the current block.
//!    - `OpLoopMerge` (246) must be immediately followed by `OpBranch` (249) or
//!      `OpBranchConditional` (250), its merge and continue targets must be declared `OpLabel`s
//!      in the same function, and `merge_target != continue_target`.
//! 2. Strengthened `validate_spirv` Rule B (constant, spec constant, null, and array length):
//!    - `OpConstant` (43) / `OpSpecConstant` (50): result type must be scalar `OpTypeInt` or
//!      `OpTypeFloat`, and literal word count must match bit width (1 word for <=32-bit,
//!      2 words for 64-bit).
//!    - `OpConstantTrue` (41) / `OpConstantFalse` (42) / `OpSpecConstantTrue` (48) /
//!      `OpSpecConstantFalse` (49): result type must be `OpTypeBool` and exact operand count 2.
//!    - `OpConstantNull` (46): result type must be a nullable scalar/vector/matrix/array/
//!      struct/pointer type (never `OpTypeVoid`, `OpTypeFunction`, `OpTypeImage`,
//!      `OpTypeSampler`, `OpTypeSampledImage`, or `OpTypeRuntimeArray`).
//!    - `OpSpecConstantComposite` (51): must match component count and exact component types
//!      of its `OpTypeVector`/`OpTypeMatrix`/`OpTypeArray`/`OpTypeStruct` result type.
//!    - `OpTypeArray` (28): length ID must reference a declared integer constant (or spec
//!      constant) and, when a non-spec `OpConstant`, must be strictly `> 0`.
//! 3. Non-square matrix `mul(...)` and `determinant(...)` across `cs_5_0`, `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`) covering nested loops/switches, non-square matrix
//!    math, `determinant`, and constant arrays, asserting pre-opt valid, post-opt valid,
//!    double-opt byte-for-byte idempotent, and zero panics.

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header and opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_NOP: u16 = 0;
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
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_SPEC_CONSTANT_TRUE: u16 = 48;
const OP_SPEC_CONSTANT_FALSE: u16 = 49;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u16 = 51;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_DECORATE: u16 = 71;
const OP_MATRIX_TIMES_VECTOR: u16 = 145;
const OP_VECTOR_TIMES_MATRIX: u16 = 144;
const OP_MATRIX_TIMES_MATRIX: u16 = 146;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;

// Execution models and modes
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage classes and decorations
const SC_FUNCTION: u32 = 7;
const DEC_SPEC_ID: u32 = 1;

// GLSL.std.450 Determinant
const GLSL_DETERMINANT: u32 = 33;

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
    ext_imports: Vec<u32>,
    mem_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    debug: Vec<u32>,
    annots: Vec<u32>,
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
        out.extend_from_slice(&self.ext_imports);
        out.extend_from_slice(&self.mem_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.debug);
        out.extend_from_slice(&self.annots);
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

fn base_fragment_module() -> (SectionBuilder, u32, u32, u32, u32) {
    let mut b = SectionBuilder::new();
    let entry_id = b.alloc();
    let t_void = b.alloc();
    let t_fn_void = b.alloc();
    let lbl = b.alloc();
    push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_FRAGMENT, entry_id];
    ep.extend(encode_str("main"));
    push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[entry_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );
    push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_FUNCTION,
        &[t_fn_void, t_void],
    );
    (b, entry_id, t_void, t_fn_void, lbl)
}

fn emit_empty_fn(buf: &mut Vec<u32>, t_void: u32, fn_id: u32, t_fn_void: u32, lbl: u32) {
    push_inst(buf, OP_FUNCTION, &[t_void, fn_id, 0, t_fn_void]);
    push_inst(buf, OP_LABEL, &[lbl]);
    push_inst(buf, OP_RETURN, &[]);
    push_inst(buf, OP_FUNCTION_END, &[]);
}

fn assert_err_contains(res: Result<impl std::fmt::Debug, impl std::fmt::Display>, needle: &str) {
    let err = res.expect_err(&format!("expected error containing '{needle}'"));
    let msg = err.to_string();
    assert!(
        msg.contains(needle),
        "expected error containing '{needle}', got: {msg}"
    );
}

fn iter_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = (words[idx] & 0xFFFF) as u16;
        if wc == 0 || idx + wc > words.len() {
            break;
        }
        out.push((op, words[idx + 1..idx + wc].to_vec()));
        idx += wc;
    }
    out
}

#[test]
fn entry536_rule_a_selection_and_loop_merge_integrity() {
    // Positive: OpSelectionMerge -> OpBranchConditional
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_bool = b.alloc();
        let c_true = b.alloc();
        let l_then = b.alloc();
        let l_merge = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[t_bool]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_TRUE,
            &[t_bool, c_true],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_SELECTION_MERGE, &[l_merge, 0]);
        push_inst(
            &mut b.functions,
            OP_BRANCH_CONDITIONAL,
            &[c_true, l_then, l_merge],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l_then]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_merge]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        validate_spirv(&b.finish()).expect("valid OpSelectionMerge + OpBranchConditional");
    }

    // Positive: OpSelectionMerge -> OpSwitch
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_u32 = b.alloc();
        let c0 = b.alloc();
        let l_case = b.alloc();
        let l_merge = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c0, 0]);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_SELECTION_MERGE, &[l_merge, 0]);
        push_inst(&mut b.functions, OP_SWITCH, &[c0, l_merge, 1, l_case]);
        push_inst(&mut b.functions, OP_LABEL, &[l_case]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_merge]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        validate_spirv(&b.finish()).expect("valid OpSelectionMerge + OpSwitch");
    }

    // Positive: OpLoopMerge -> OpBranch and OpLoopMerge -> OpBranchConditional
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_bool = b.alloc();
        let c_false = b.alloc();
        let l_hdr = b.alloc();
        let l_body = b.alloc();
        let l_cont = b.alloc();
        let l_merge = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[t_bool]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_FALSE,
            &[t_bool, c_false],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_hdr]);
        push_inst(&mut b.functions, OP_LABEL, &[l_hdr]);
        push_inst(&mut b.functions, OP_LOOP_MERGE, &[l_merge, l_cont, 0]);
        push_inst(
            &mut b.functions,
            OP_BRANCH_CONDITIONAL,
            &[c_false, l_body, l_merge],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l_body]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_cont]);
        push_inst(&mut b.functions, OP_LABEL, &[l_cont]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_hdr]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        validate_spirv(&b.finish()).expect("valid OpLoopMerge + OpBranchConditional");
    }

    // Negative: OpSelectionMerge followed by OpBranch
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let l_merge = b.alloc();
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_SELECTION_MERGE, &[l_merge, 0]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_merge]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpSelectionMerge must be immediately followed by OpBranchConditional or OpSwitch",
        );
    }

    // Negative: OpSelectionMerge followed by OpReturn
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let l_merge = b.alloc();
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_SELECTION_MERGE, &[l_merge, 0]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpSelectionMerge must be immediately followed by OpBranchConditional or OpSwitch",
        );
    }

    // Negative: OpSelectionMerge followed by OpKill
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_fragment_module();
        let l_merge = b.alloc();
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_SELECTION_MERGE, &[l_merge, 0]);
        push_inst(&mut b.functions, OP_KILL, &[]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpSelectionMerge must be immediately followed by OpBranchConditional or OpSwitch",
        );
    }

    // Negative: OpSelectionMerge followed by non-branch instruction (OpNop)
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let l_merge = b.alloc();
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_SELECTION_MERGE, &[l_merge, 0]);
        push_inst(&mut b.functions, OP_NOP, &[]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_merge]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpSelectionMerge must be immediately followed by OpBranchConditional or OpSwitch",
        );
    }

    // Negative: OpSelectionMerge merge target equals header block
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_bool = b.alloc();
        let c_true = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[t_bool]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_TRUE,
            &[t_bool, c_true],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_SELECTION_MERGE, &[l0, 0]);
        push_inst(&mut b.functions, OP_BRANCH_CONDITIONAL, &[c_true, l0, l0]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "OpSelectionMerge merge target");
    }

    // Negative: OpSelectionMerge cross-function merge target
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let helper_id = b.alloc();
        let l_helper = b.alloc();
        let t_bool = b.alloc();
        let c_true = b.alloc();
        let l_then = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[t_bool]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_TRUE,
            &[t_bool, c_true],
        );
        emit_empty_fn(&mut b.functions, t_void, helper_id, t_fn_void, l_helper);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_SELECTION_MERGE, &[l_helper, 0]);
        push_inst(
            &mut b.functions,
            OP_BRANCH_CONDITIONAL,
            &[c_true, l_then, l_then],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l_then]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "undefined label ID");
    }

    // Negative: OpLoopMerge with merge == continue
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let l_hdr = b.alloc();
        let l_same = b.alloc();
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_hdr]);
        push_inst(&mut b.functions, OP_LABEL, &[l_hdr]);
        push_inst(&mut b.functions, OP_LOOP_MERGE, &[l_same, l_same, 0]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_same]);
        push_inst(&mut b.functions, OP_LABEL, &[l_same]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "must be distinct OpLabel IDs");
    }

    // Negative: OpLoopMerge followed by OpSwitch
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_u32 = b.alloc();
        let c0 = b.alloc();
        let l_hdr = b.alloc();
        let l_cont = b.alloc();
        let l_merge = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c0, 0]);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_hdr]);
        push_inst(&mut b.functions, OP_LABEL, &[l_hdr]);
        push_inst(&mut b.functions, OP_LOOP_MERGE, &[l_merge, l_cont, 0]);
        push_inst(&mut b.functions, OP_SWITCH, &[c0, l_merge]);
        push_inst(&mut b.functions, OP_LABEL, &[l_cont]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_hdr]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpLoopMerge must be immediately followed by OpBranch or OpBranchConditional",
        );
    }

    // Negative: OpLoopMerge followed by OpReturn
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let l_hdr = b.alloc();
        let l_cont = b.alloc();
        let l_merge = b.alloc();
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_hdr]);
        push_inst(&mut b.functions, OP_LABEL, &[l_hdr]);
        push_inst(&mut b.functions, OP_LOOP_MERGE, &[l_merge, l_cont, 0]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_LABEL, &[l_cont]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_hdr]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpLoopMerge must be immediately followed by OpBranch or OpBranchConditional",
        );
    }

    // Negative: OpLoopMerge cross-function continue target
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let helper_id = b.alloc();
        let l_helper = b.alloc();
        let l_hdr = b.alloc();
        let l_merge = b.alloc();
        emit_empty_fn(&mut b.functions, t_void, helper_id, t_fn_void, l_helper);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[l0]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_hdr]);
        push_inst(&mut b.functions, OP_LABEL, &[l_hdr]);
        push_inst(&mut b.functions, OP_LOOP_MERGE, &[l_merge, l_helper, 0]);
        push_inst(&mut b.functions, OP_BRANCH, &[l_merge]);
        push_inst(&mut b.functions, OP_LABEL, &[l_merge]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "OpLoopMerge continue");
    }
}

#[test]
fn entry536_rule_b_constant_spec_null_and_array_length_hygiene() {
    // Positive: valid scalars (32-bit and 64-bit), spec constants, bool constants, nulls,
    // OpSpecConstantComposite (vec/mat/array/struct), and OpTypeArray (const > 0 & spec const).
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_FLOAT64]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_INT64]);
        let t_bool = b.alloc();
        let t_u32 = b.alloc();
        let t_f32 = b.alloc();
        let t_u64 = b.alloc();
        let t_f64 = b.alloc();
        let t_v2f = b.alloc();
        let t_m2x2 = b.alloc();
        let t_arr_fixed = b.alloc();
        let t_arr_spec = b.alloc();
        let t_struct = b.alloc();
        let t_ptr = b.alloc();
        let c_true = b.alloc();
        let c_false = b.alloc();
        let sc_true = b.alloc();
        let sc_false = b.alloc();
        let c_u32_2 = b.alloc();
        let c_f32_1 = b.alloc();
        let c_u64 = b.alloc();
        let c_f64 = b.alloc();
        let sc_u32_0 = b.alloc();
        let sc_f64 = b.alloc();
        let n_bool = b.alloc();
        let n_u32 = b.alloc();
        let n_f32 = b.alloc();
        let n_v2f = b.alloc();
        let n_m2x2 = b.alloc();
        let n_arr = b.alloc();
        let n_struct = b.alloc();
        let n_ptr = b.alloc();
        let sc_v2 = b.alloc();
        let sc_mat = b.alloc();
        let sc_arr = b.alloc();
        let sc_struct = b.alloc();

        push_inst(&mut b.annots, OP_DECORATE, &[sc_true, DEC_SPEC_ID, 0]);
        push_inst(&mut b.annots, OP_DECORATE, &[sc_false, DEC_SPEC_ID, 1]);
        push_inst(&mut b.annots, OP_DECORATE, &[sc_u32_0, DEC_SPEC_ID, 2]);
        push_inst(&mut b.annots, OP_DECORATE, &[sc_f64, DEC_SPEC_ID, 3]);

        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[t_bool]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u64, 64, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f64, 64]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_MATRIX,
            &[t_m2x2, t_v2f, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_TRUE,
            &[t_bool, c_true],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_FALSE,
            &[t_bool, c_false],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT_TRUE,
            &[t_bool, sc_true],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT_FALSE,
            &[t_bool, sc_false],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_u32, c_u32_2, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_f32_1, 1.0f32.to_bits()],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_u64, c_u64, 0x1122_3344, 0x5566_7788],
        );
        let f64_bits = 3.5f64.to_bits();
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f64, c_f64, f64_bits as u32, (f64_bits >> 32) as u32],
        );
        // Spec constant integer with default 0 is legal as OpTypeArray length.
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT,
            &[t_u32, sc_u32_0, 0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT,
            &[t_f64, sc_f64, f64_bits as u32, (f64_bits >> 32) as u32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr_fixed, t_f32, c_u32_2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr_spec, t_f32, sc_u32_0],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, t_u32, t_f32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr, SC_FUNCTION, t_f32],
        );
        for (ty, id) in [
            (t_bool, n_bool),
            (t_u32, n_u32),
            (t_f32, n_f32),
            (t_v2f, n_v2f),
            (t_m2x2, n_m2x2),
            (t_arr_fixed, n_arr),
            (t_struct, n_struct),
            (t_ptr, n_ptr),
        ] {
            push_inst(&mut b.types_consts_globals, OP_CONSTANT_NULL, &[ty, id]);
        }
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT_COMPOSITE,
            &[t_v2f, sc_v2, c_f32_1, c_f32_1],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT_COMPOSITE,
            &[t_m2x2, sc_mat, sc_v2, sc_v2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT_COMPOSITE,
            &[t_arr_fixed, sc_arr, c_f32_1, c_f32_1],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT_COMPOSITE,
            &[t_struct, sc_struct, c_u32_2, c_f32_1],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        validate_spirv(&b.finish()).expect("valid Rule B constant/spec/null/array module");
    }

    // Negative: OpConstant 32-bit int with 2 literal words
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_u32 = b.alloc();
        let c_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_u32, c_bad, 1, 2],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "requires 1 literal word");
    }

    // Negative: OpConstant 64-bit float with 1 literal word
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_FLOAT64]);
        let t_f64 = b.alloc();
        let c_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f64, 64]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_f64, c_bad, 0]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "requires 2 literal word");
    }

    // Negative: OpConstant with non-scalar (OpTypeVector) type
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_f32 = b.alloc();
        let t_v2f = b.alloc();
        let c_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2f, t_f32, 2],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_v2f, c_bad, 0]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "must be scalar OpTypeInt or OpTypeFloat",
        );
    }

    // Negative: OpSpecConstant with OpTypeBool
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_bool = b.alloc();
        let c_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[t_bool]);
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT,
            &[t_bool, c_bad, 1],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "must be scalar OpTypeInt or OpTypeFloat",
        );
    }

    // Negative: OpConstantTrue with non-bool type
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_u32 = b.alloc();
        let c_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_TRUE,
            &[t_u32, c_bad],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "must be OpTypeBool");
    }

    // Negative: OpConstantTrue with wrong operand count
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_bool = b.alloc();
        let c_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[t_bool]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_TRUE,
            &[t_bool, c_bad, 1],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpConstantTrue requires exactly 2 operands",
        );
    }

    // Negative: OpConstantNull on OpTypeVoid, OpTypeFunction, OpTypeImage, OpTypeSampler,
    // OpTypeSampledImage, OpTypeRuntimeArray
    for case in [
        "void",
        "func",
        "image",
        "sampler",
        "sampled_image",
        "runtime_array",
    ] {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_f32 = b.alloc();
        let t_img = b.alloc();
        let t_samp = b.alloc();
        let t_simg = b.alloc();
        let t_rta = b.alloc();
        let n_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        let bad_ty = match case {
            "void" => t_void,
            "func" => t_fn_void,
            "image" => {
                push_inst(
                    &mut b.types_consts_globals,
                    OP_TYPE_IMAGE,
                    &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
                );
                t_img
            }
            "sampler" => {
                push_inst(&mut b.types_consts_globals, OP_TYPE_SAMPLER, &[t_samp]);
                t_samp
            }
            "sampled_image" => {
                push_inst(
                    &mut b.types_consts_globals,
                    OP_TYPE_IMAGE,
                    &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
                );
                push_inst(
                    &mut b.types_consts_globals,
                    OP_TYPE_SAMPLED_IMAGE,
                    &[t_simg, t_img],
                );
                t_simg
            }
            _ => {
                push_inst(
                    &mut b.types_consts_globals,
                    OP_TYPE_RUNTIME_ARRAY,
                    &[t_rta, t_f32],
                );
                t_rta
            }
        };
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT_NULL,
            &[bad_ty, n_bad],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "is not a nullable type");
    }

    // Negative: OpSpecConstantComposite wrong constituent count
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_f32 = b.alloc();
        let t_v3 = b.alloc();
        let c1 = b.alloc();
        let sc_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v3, t_f32, 3],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c1, 1.0f32.to_bits()],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT_COMPOSITE,
            &[t_v3, sc_bad, c1, c1],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "OpSpecConstantComposite");
    }

    // Negative: OpSpecConstantComposite wrong constituent type
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_v2 = b.alloc();
        let cf = b.alloc();
        let cu = b.alloc();
        let sc_bad = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v2, t_f32, 2],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, cf, 1.0f32.to_bits()],
        );
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, cu, 1]);
        push_inst(
            &mut b.types_consts_globals,
            OP_SPEC_CONSTANT_COMPOSITE,
            &[t_v2, sc_bad, cf, cu],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "does not match");
    }

    // Negative: OpTypeArray length 0
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let c0 = b.alloc();
        let t_arr = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c0, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr, t_f32, c0],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "must be strictly > 0");
    }

    // Negative: OpTypeArray negative signed integer length
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_f32 = b.alloc();
        let t_i32 = b.alloc();
        let c_neg = b.alloc();
        let t_arr = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_i32, c_neg, (-4i32) as u32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr, t_f32, c_neg],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "must be strictly > 0");
    }

    // Negative: OpTypeArray float length
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_f32 = b.alloc();
        let c_f = b.alloc();
        let t_arr = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_CONSTANT,
            &[t_f32, c_f, 4.0f32.to_bits()],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr, t_f32, c_f],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(validate_spirv(&b.finish()), "must be scalar OpTypeInt");
    }

    // Negative: OpTypeArray length is not a constant ID
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = base_compute_module();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_arr = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr, t_f32, t_u32],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, l0);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "must reference a declared integer constant or spec constant",
        );
    }
}

fn compile_and_check_spv(src: &str, entry: &str, profile: &str, label: &str) -> Vec<u32> {
    let source_name = format!("{label}.hlsl");
    let opts = HlslCompileOptions {
        entry_point: entry,
        target: profile,
        source_name: &source_name,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{label} ({profile}) compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({profile}) pre-opt validate_spirv failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({profile}) opt1 failed: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("{label} ({profile}) post-opt validate_spirv failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({profile}) opt2 failed: {e}"));
    assert_eq!(
        opt1, opt2,
        "{label} ({profile}) double-opt was not byte-for-byte idempotent"
    );
    compiled.spirv.words
}

fn nonsquare_mat_body(seed_expr: &str) -> String {
    format!(
        r#"
    float s = (float)(({seed_expr} & 7u) + 1u) * 0.25;
    float2x3 m23 = float2x3(
        1.0 + s, 2.0, -1.0,
        0.5, -2.0 + s, 3.0
    );
    float3x4 m34 = float3x4(
        1.0, 0.0, 2.0, -1.0,
        -1.0, 1.0 + s, 0.5, 2.0,
        2.0, -0.5, 1.0, 0.25
    );
    float4x3 m43 = float4x3(
        1.0, -1.0, 0.5,
        0.25, 2.0, -0.5,
        -1.0, 0.5, 1.0 + s,
        0.0, 1.5, -2.0
    );
    float3x2 m32 = float3x2(
        2.0, -1.0,
        0.5, 1.0,
        -0.25, 3.0 + s
    );
    float2 v2 = float2(1.0 + s, -2.0);
    float3 v3 = float3(0.5, 1.5, -1.0 + s);
    float4 v4 = float4(1.0, -0.5, 0.25, 2.0 + s);

    float2 r_mv23 = mul(m23, v3);
    float3 r_vm23 = mul(v2, m23);
    float2x4 r_mm24 = mul(m23, m34);
    float3 r_mv34 = mul(m34, v4);
    float4x2 r_mm42 = mul(m43, m32);

    float2x2 d2m = float2x2(1.0 + s, 2.0, 3.0, 4.0);
    float3x3 d3m = float3x3(
        1.0 + s, 2.0, 0.0,
        -1.0, 1.0, 3.0,
        2.0, 0.5, -2.0
    );
    float4x4 d4m = float4x4(
        1.0 + s, 0.0, 2.0, -1.0,
        0.0, 2.0, -1.0, 0.5,
        1.0, -0.5, 3.0, 0.0,
        -1.0, 1.0, 0.0, 2.0
    );
    float det_sum = determinant(d2m) + determinant(d3m) + determinant(d4m);
    float4 res = float4(
        r_mv23.x + r_vm23.z,
        r_mv23.y + r_mv34.x + r_mm24[1][3],
        r_mm42[3][1] + r_mv34.z,
        det_sum
    );
"#
    )
}

#[test]
fn entry536_nonsquare_mul_and_determinant_cross_stage() {
    let stages = ["cs_5_0", "cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let body_cs = nonsquare_mat_body("dtid.x");
    let body_ps = nonsquare_mat_body("(uint)abs(pos.x)");
    let body_gtid = nonsquare_mat_body("gtid");
    let body_rt = nonsquare_mat_body("idx");

    for profile in stages {
        let src = match profile {
            "cs_5_0" | "cs_6_6" => format!(
                r#"
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
{body_cs}
    gOut[dtid.x] = res;
}}
"#
            ),
            "ps_6_6" => format!(
                r#"
float4 main(float4 pos : SV_Position) : SV_Target {{
{body_ps}
    return res;
}}
"#
            ),
            "ms_6_5" => format!(
                r#"
struct Vert {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices Vert verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
{body_gtid}
    verts[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    verts[gtid].col = res;
    if (gtid == 0) tris[0] = uint3(0, 1, 2);
}}
"#
            ),
            "as_6_5" => format!(
                r#"
struct Payload {{ float4 data; }};
groupshared Payload s_payload;
[numthreads(1, 1, 1)]
void main(uint gtid : SV_GroupThreadID) {{
{body_gtid}
    s_payload.data = res;
    DispatchMesh(1, 1, 1, s_payload);
}}
"#
            ),
            "lib_6_5" => format!(
                r#"
RWStructuredBuffer<float4> gOut : register(u0);
[shader("raygeneration")]
void main() {{
    uint idx = 0u;
{body_rt}
    gOut[idx] = res;
}}
"#
            ),
            _ => unreachable!(),
        };

        let words = compile_and_check_spv(&src, "main", profile, &format!("nonsq_{profile}"));
        if matches!(profile, "ms_6_5" | "as_6_5" | "lib_6_5") {
            let insts = iter_insts(&words);
            assert!(
                insts.iter().any(|(op, _)| *op == OP_MATRIX_TIMES_VECTOR),
                "{profile} should emit OpMatrixTimesVector"
            );
            assert!(
                insts.iter().any(|(op, _)| *op == OP_VECTOR_TIMES_MATRIX),
                "{profile} should emit OpVectorTimesMatrix"
            );
            assert!(
                insts.iter().any(|(op, _)| *op == OP_MATRIX_TIMES_MATRIX),
                "{profile} should emit OpMatrixTimesMatrix"
            );
            let det_count = insts
                .iter()
                .filter(|(op, ops)| *op == OP_EXT_INST && ops.get(3) == Some(&GLSL_DETERMINANT))
                .count();
            assert_eq!(
                det_count, 3,
                "{profile} should emit 3 GLSL.std.450 Determinant calls (got {det_count})"
            );
        }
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

    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + ((self.next_u64() as u32) % ((hi - lo) as u32)) as i32
    }
}

fn gen_nested_cfg_nonsq_const_arr_body(rng: &mut Rng, seed_expr: &str) -> String {
    let k0 = rng.range(1, 5);
    let k1 = rng.range(2, 7);
    let k2 = rng.range(1, 4);
    let loop_n = rng.range(2, 5);
    let inner_n = rng.range(1, 3);
    let mul_variant = rng.pick(5);
    let det_variant = rng.pick(3);
    let mul_expr = match mul_variant {
        0 => "mul(m23, v3).x + mul(v2, m23).z".to_string(),
        1 => "mul(m23, m34)[1][2]".to_string(),
        2 => "mul(m34, v4).y".to_string(),
        3 => "mul(m43, m32)[2][1]".to_string(),
        _ => "mul(m23, v3).y + mul(m43, m32)[0][0]".to_string(),
    };
    let det_expr = match det_variant {
        0 => "determinant(float2x2(a, b, -b, a + 1.0))".to_string(),
        1 => "determinant(float3x3(a, 1.0, 0.0, -1.0, b, 2.0, 0.5, 0.0, a + b))".to_string(),
        _ => "determinant(float4x4(a, 0.0, 1.0, 0.0, 0.0, b, 0.0, 1.0, -1.0, 0.0, a + 1.0, 0.0, 0.0, 0.5, 0.0, b + 1.0))".to_string(),
    };
    let w0 = (k0 as f32) * 0.25;
    let w1 = (k1 as f32) * 0.125;
    let w2 = (k2 as f32) * 0.5;
    format!(
        r#"
    static const float cWeights[4] = {{ {w0:.3}, {w1:.3}, {w2:.3}, 1.0 }};
    uint seed = ({seed_expr}) & 7u;
    float acc = cWeights[seed & 3u];
    float a = acc + 0.5;
    float b = (float){k0} * 0.25 + 1.0;
    float2x3 m23 = float2x3(a, 1.0, -0.5, 0.25, b, 2.0);
    float3x4 m34 = float3x4(1.0, 0.0, a, -1.0, 0.5, b, 0.0, 1.0, -0.5, 1.0, 2.0, 0.25);
    float4x3 m43 = float4x3(a, -1.0, 0.5, 0.0, b, 1.0, 1.0, 0.25, -0.5, -1.0, 0.5, 2.0);
    float3x2 m32 = float3x2(1.0, b, -0.5, a, 0.25, 1.5);
    float2 v2 = float2(a, b);
    float3 v3 = float3(1.0, a, -b);
    float4 v4 = float4(a, -0.5, b, 1.0);

    for (uint i = 0u; i < {loop_n}u; ++i) {{
        uint sel = (seed + i) & 3u;
        switch (sel) {{
            case 0u:
                acc += {mul_expr};
                break;
            case 1u:
                for (uint j = 0u; j < {inner_n}u; ++j) {{
                    acc += cWeights[(i + j) & 3u] * 0.5;
                }}
                break;
            case 2u:
                acc += {det_expr};
                break;
            default:
                if ((i & 1u) == 0u) {{
                    acc += mul(m34, v4).x;
                }} else {{
                    acc += cWeights[i & 3u];
                }}
                break;
        }}
    }}
    float4 res = float4(acc, a, b, cWeights[(seed + {k2}u) & 3u]);
"#
    )
}

#[test]
fn entry536_fuzz_2640_multistage_nested_cfg_nonsquare_mul_const_arrays() {
    const PER_STAGE: usize = 528;
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut rng = Rng(0x0536_A0B0_C0DE_2640);
    let mut total = 0usize;

    for profile in stages {
        for i in 0..PER_STAGE {
            let src = match profile {
                "cs_6_6" => {
                    let body = gen_nested_cfg_nonsq_const_arr_body(&mut rng, "dtid.x");
                    format!(
                        r#"
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
{body}
    gOut[dtid.x] = res;
}}
"#
                    )
                }
                "ps_6_6" => {
                    let body = gen_nested_cfg_nonsq_const_arr_body(&mut rng, "(uint)abs(pos.x)");
                    format!(
                        r#"
float4 main(float4 pos : SV_Position) : SV_Target {{
{body}
    return res;
}}
"#
                    )
                }
                "ms_6_5" => {
                    let body = gen_nested_cfg_nonsq_const_arr_body(&mut rng, "gtid");
                    format!(
                        r#"
struct Vert {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices Vert verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
{body}
    verts[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    verts[gtid].col = res;
    if (gtid == 0) tris[0] = uint3(0, 1, 2);
}}
"#
                    )
                }
                "as_6_5" => {
                    let body = gen_nested_cfg_nonsq_const_arr_body(&mut rng, "gtid");
                    format!(
                        r#"
struct Payload {{ float4 data; }};
groupshared Payload s_payload;
[numthreads(1, 1, 1)]
void main(uint gtid : SV_GroupThreadID) {{
{body}
    s_payload.data = res;
    DispatchMesh(1, 1, 1, s_payload);
}}
"#
                    )
                }
                "lib_6_5" => {
                    let body = gen_nested_cfg_nonsq_const_arr_body(&mut rng, "idx");
                    format!(
                        r#"
RWStructuredBuffer<float4> gOut : register(u0);
[shader("raygeneration")]
void main() {{
    uint idx = 2u;
{body}
    gOut[idx] = res;
}}
"#
                    )
                }
                _ => unreachable!(),
            };
            compile_and_check_spv(&src, "main", profile, &format!("fuzz536_{profile}_{i}"));
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
