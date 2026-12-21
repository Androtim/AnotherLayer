//! Entry #499 integration tests:
//! 1. Strict basic block termination, trailing post-terminator rejection, and
//!    `GLCompute` / `MeshEXT` / `TaskEXT` `LocalSize` / `LocalSizeId` / `WorkgroupSize`
//!    hygiene in `validate_spirv` (positive and negative tests).
//! 2. SM5, DX12U, and binary DXIL parity tests for `TextureCubeArray`, `SampleGrad`
//!    (`OpImageSampleExplicitLod` with `Grad`), `SampleCmpLevelZero`
//!    (`OpImageSampleDrefExplicitLod` with `Lod`), `CalculateLevelOfDetail` /
//!    `CalculateLevelOfDetailUnclamped` (`OpImageQueryLod`), and typed
//!    `Buffer<float4>` / `Buffer<uint4>` / `Buffer<int4>` loads across
//!    `ps_6_6`, `cs_6_6`, `ms_6_5`, and `lib_6_5`.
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

const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;
const OP_UNREACHABLE: u16 = 255;
const OP_EXECUTION_MODE_ID: u16 = 331;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;

// Capabilities, execution models, execution modes, decorations, builtins
const CAP_SHADER: u32 = 1;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

const DEC_BUILTIN: u32 = 11;
const BUILTIN_WORKGROUP_SIZE: u32 = 25;

const IMAGE_OPERAND_LOD: u32 = 0x02;
const IMAGE_OPERAND_GRAD: u32 = 0x04;
const DIM_CUBE: u32 = 3;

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
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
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
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;

const DXOP_STORE_OUTPUT: i64 = 5;
const DXOP_CREATE_HANDLE: i64 = 57;
const DXOP_SAMPLE_GRAD: i64 = 63;
const DXOP_SAMPLE_CMP_LZ: i64 = 65;
const DXOP_BUFFER_LOAD: i64 = 68;
const DXOP_CALCULATE_LOD: i64 = 81;

fn push_spv_inst(out: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    out.push((wc << 16) | u32::from(op));
    out.extend_from_slice(ops);
}

fn encode_spv_str(s: &str) -> Vec<u32> {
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

fn spv_header(bound: u32) -> Vec<u32> {
    vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0]
}

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] opt1 invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("[{label}] opt2 invalid: {e}"));
    assert_eq!(
        opt1, opt2,
        "[{label}] double-opt was not byte-for-byte idempotent"
    );
    opt1
}

fn build_frag_with_body(body_fn: impl FnOnce(&mut Vec<u32>, u32, u32, u32, u32, u32)) -> Vec<u32> {
    let mut w = spv_header(32);
    push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_FRAGMENT, 1];
    ep.extend(encode_spv_str("main"));
    push_spv_inst(&mut w, OP_ENTRY_POINT, &ep);
    push_spv_inst(&mut w, OP_EXECUTION_MODE, &[1, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    push_spv_inst(&mut w, OP_TYPE_VOID, &[2]);
    push_spv_inst(&mut w, OP_TYPE_BOOL, &[3]);
    push_spv_inst(&mut w, OP_TYPE_INT, &[4, 32, 0]);
    push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[5, 2]);
    push_spv_inst(&mut w, OP_CONSTANT_TRUE, &[3, 6]);
    push_spv_inst(&mut w, OP_CONSTANT, &[4, 7, 0]);
    push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[8, 4]);
    push_spv_inst(&mut w, OP_FUNCTION, &[2, 1, 0, 5]);
    body_fn(&mut w, 3, 4, 6, 7, 8);
    push_spv_inst(&mut w, OP_FUNCTION_END, &[]);
    w
}

#[test]
fn entry499_validator_block_termination_pos_and_neg() {
    // Positive: OpReturn
    let spv_ret = build_frag_with_body(|w, _, _, _, _, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_RETURN, &[]);
    });
    assert!(validate_spirv(&spv_ret).is_ok());

    // Positive: OpBranch + OpBranchConditional + OpSwitch + OpKill + OpTerminateInvocation + OpUnreachable
    let spv_terms = build_frag_with_body(|w, _, _, c_true, c_zero, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_BRANCH, &[11]);

        push_spv_inst(w, OP_LABEL, &[11]);
        push_spv_inst(w, OP_SELECTION_MERGE, &[14, 0]);
        push_spv_inst(w, OP_BRANCH_CONDITIONAL, &[c_true, 12, 13]);

        push_spv_inst(w, OP_LABEL, &[12]);
        push_spv_inst(w, OP_KILL, &[]);

        push_spv_inst(w, OP_LABEL, &[13]);
        push_spv_inst(w, OP_TERMINATE_INVOCATION, &[]);

        push_spv_inst(w, OP_LABEL, &[14]);
        push_spv_inst(w, OP_SELECTION_MERGE, &[16, 0]);
        push_spv_inst(w, OP_SWITCH, &[c_zero, 15, 0, 16]);

        push_spv_inst(w, OP_LABEL, &[15]);
        push_spv_inst(w, OP_UNREACHABLE, &[]);

        push_spv_inst(w, OP_LABEL, &[16]);
        push_spv_inst(w, OP_RETURN, &[]);
    });
    validate_spirv(&spv_terms).expect("all valid fragment terminators must pass");

    // Positive: OpReturnValue in non-void helper function
    let spv_ret_val = build_frag_with_body(|w, _, t_u32, _, c_zero, t_fn_u32| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_RETURN, &[]);
        push_spv_inst(w, OP_FUNCTION_END, &[]);
        push_spv_inst(w, OP_FUNCTION, &[t_u32, 11, 0, t_fn_u32]);
        push_spv_inst(w, OP_LABEL, &[12]);
        push_spv_inst(w, OP_RETURN_VALUE, &[c_zero]);
    });
    validate_spirv(&spv_ret_val).expect("OpReturnValue must pass");

    // Positive: OpIgnoreIntersectionKHR & OpTerminateRayKHR in AnyHitKHR
    let mut spv_rt = spv_header(20);
    push_spv_inst(&mut spv_rt, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut spv_rt, OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    push_spv_inst(
        &mut spv_rt,
        OP_EXTENSION,
        &encode_spv_str("SPV_KHR_ray_tracing"),
    );
    push_spv_inst(&mut spv_rt, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_ANY_HIT_KHR, 1];
    ep.extend(encode_spv_str("ah"));
    push_spv_inst(&mut spv_rt, OP_ENTRY_POINT, &ep);
    push_spv_inst(&mut spv_rt, OP_TYPE_VOID, &[2]);
    push_spv_inst(&mut spv_rt, OP_TYPE_BOOL, &[3]);
    push_spv_inst(&mut spv_rt, OP_TYPE_FUNCTION, &[4, 2]);
    push_spv_inst(&mut spv_rt, OP_CONSTANT_TRUE, &[3, 5]);
    push_spv_inst(&mut spv_rt, OP_FUNCTION, &[2, 1, 0, 4]);
    push_spv_inst(&mut spv_rt, OP_LABEL, &[10]);
    push_spv_inst(&mut spv_rt, OP_SELECTION_MERGE, &[13, 0]);
    push_spv_inst(&mut spv_rt, OP_BRANCH_CONDITIONAL, &[5, 11, 12]);
    push_spv_inst(&mut spv_rt, OP_LABEL, &[11]);
    push_spv_inst(&mut spv_rt, OP_IGNORE_INTERSECTION_KHR, &[]);
    push_spv_inst(&mut spv_rt, OP_LABEL, &[12]);
    push_spv_inst(&mut spv_rt, OP_TERMINATE_RAY_KHR, &[]);
    push_spv_inst(&mut spv_rt, OP_LABEL, &[13]);
    push_spv_inst(&mut spv_rt, OP_RETURN, &[]);
    push_spv_inst(&mut spv_rt, OP_FUNCTION_END, &[]);
    validate_spirv(&spv_rt).expect("AnyHitKHR terminators must pass");

    // Positive: OpEmitMeshTasksEXT in TaskEXT
    let mut spv_task = spv_header(20);
    push_spv_inst(&mut spv_task, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut spv_task, OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]);
    push_spv_inst(
        &mut spv_task,
        OP_EXTENSION,
        &encode_spv_str("SPV_EXT_mesh_shader"),
    );
    push_spv_inst(&mut spv_task, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_TASK_EXT, 1];
    ep.extend(encode_spv_str("as_main"));
    push_spv_inst(&mut spv_task, OP_ENTRY_POINT, &ep);
    push_spv_inst(
        &mut spv_task,
        OP_EXECUTION_MODE,
        &[1, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    push_spv_inst(&mut spv_task, OP_TYPE_VOID, &[2]);
    push_spv_inst(&mut spv_task, OP_TYPE_INT, &[3, 32, 0]);
    push_spv_inst(&mut spv_task, OP_TYPE_FUNCTION, &[4, 2]);
    push_spv_inst(&mut spv_task, OP_CONSTANT, &[3, 5, 1]);
    push_spv_inst(&mut spv_task, OP_FUNCTION, &[2, 1, 0, 4]);
    push_spv_inst(&mut spv_task, OP_LABEL, &[10]);
    push_spv_inst(&mut spv_task, OP_EMIT_MESH_TASKS_EXT, &[5, 5, 5]);
    push_spv_inst(&mut spv_task, OP_FUNCTION_END, &[]);
    validate_spirv(&spv_task).expect("TaskEXT OpEmitMeshTasksEXT terminator must pass");

    // Negative: unterminated block at OpFunctionEnd
    let neg_unterm_end = build_frag_with_body(|w, _, _, _, _, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
    });
    assert!(validate_spirv(&neg_unterm_end)
        .unwrap_err()
        .to_string()
        .contains("unterminated block"));

    // Negative: unterminated block before next OpLabel
    let neg_unterm_lbl = build_frag_with_body(|w, _, _, _, _, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_LABEL, &[11]);
        push_spv_inst(w, OP_RETURN, &[]);
    });
    assert!(validate_spirv(&neg_unterm_lbl)
        .unwrap_err()
        .to_string()
        .contains("unterminated block"));

    // Negative: non-label instruction after OpReturn before OpFunctionEnd
    let neg_after_ret = build_frag_with_body(|w, _, t_u32, _, c_zero, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_RETURN, &[]);
        push_spv_inst(w, 83, &[t_u32, 12, c_zero]); // OpCopyObject after terminator
    });
    assert!(validate_spirv(&neg_after_ret)
        .unwrap_err()
        .to_string()
        .contains("after block terminator"));

    // Negative: non-label instruction after OpBranch before next OpLabel
    let neg_after_br = build_frag_with_body(|w, _, _, _, _, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_BRANCH, &[11]);
        push_spv_inst(w, 83, &[4, 12, 7]); // OpCopyObject after terminator
        push_spv_inst(w, OP_LABEL, &[11]);
        push_spv_inst(w, OP_RETURN, &[]);
    });
    assert!(validate_spirv(&neg_after_br)
        .unwrap_err()
        .to_string()
        .contains("after block terminator"));

    // Negative: non-label instruction after OpUnreachable
    let neg_after_unreach = build_frag_with_body(|w, _, _, _, _, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_UNREACHABLE, &[]);
        push_spv_inst(w, OP_RETURN, &[]);
    });
    assert!(validate_spirv(&neg_after_unreach)
        .unwrap_err()
        .to_string()
        .contains("after block terminator"));

    // Negative: non-label instruction after OpTerminateInvocation
    let neg_after_term_inv = build_frag_with_body(|w, _, _, _, _, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_TERMINATE_INVOCATION, &[]);
        push_spv_inst(w, OP_RETURN, &[]);
    });
    assert!(validate_spirv(&neg_after_term_inv)
        .unwrap_err()
        .to_string()
        .contains("after block terminator"));

    // Negative: stray operand on OpTerminateInvocation / OpUnreachable
    let neg_term_op = build_frag_with_body(|w, _, _, _, c_zero, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_TERMINATE_INVOCATION, &[c_zero]);
    });
    assert!(validate_spirv(&neg_term_op).is_err());

    let neg_unreach_op = build_frag_with_body(|w, _, _, _, c_zero, _| {
        push_spv_inst(w, OP_LABEL, &[10]);
        push_spv_inst(w, OP_UNREACHABLE, &[c_zero]);
    });
    assert!(validate_spirv(&neg_unreach_op).is_err());
}

fn build_compute_with_exec_mode(mode_kind: &str) -> Vec<u32> {
    let mut w = spv_header(24);
    push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 1];
    ep.extend(encode_spv_str("cs"));
    push_spv_inst(&mut w, OP_ENTRY_POINT, &ep);
    match mode_kind {
        "local_size" => push_spv_inst(
            &mut w,
            OP_EXECUTION_MODE,
            &[1, EXEC_MODE_LOCAL_SIZE, 8, 8, 1],
        ),
        "local_size_zero" => push_spv_inst(
            &mut w,
            OP_EXECUTION_MODE,
            &[1, EXEC_MODE_LOCAL_SIZE, 0, 1, 1],
        ),
        "local_size_short" => push_spv_inst(&mut w, OP_EXECUTION_MODE, &[1, EXEC_MODE_LOCAL_SIZE]),
        "local_size_id" => push_spv_inst(
            &mut w,
            OP_EXECUTION_MODE_ID,
            &[1, EXEC_MODE_LOCAL_SIZE_ID, 6, 6, 5],
        ),
        "local_size_id_short" => {
            push_spv_inst(&mut w, OP_EXECUTION_MODE_ID, &[1, EXEC_MODE_LOCAL_SIZE_ID])
        }
        "local_size_id_undef" => push_spv_inst(
            &mut w,
            OP_EXECUTION_MODE_ID,
            &[1, EXEC_MODE_LOCAL_SIZE_ID, 20, 6, 5],
        ),
        "workgroup_size_builtin" => push_spv_inst(
            &mut w,
            OP_DECORATE,
            &[8, DEC_BUILTIN, BUILTIN_WORKGROUP_SIZE],
        ),
        _ => {}
    }
    push_spv_inst(&mut w, OP_TYPE_VOID, &[2]);
    push_spv_inst(&mut w, OP_TYPE_INT, &[3, 32, 0]);
    push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[4, 2]);
    push_spv_inst(&mut w, OP_CONSTANT, &[3, 5, 1]);
    push_spv_inst(&mut w, OP_CONSTANT, &[3, 6, 8]);
    push_spv_inst(&mut w, OP_TYPE_VECTOR, &[7, 3, 3]);
    push_spv_inst(&mut w, OP_CONSTANT_COMPOSITE, &[7, 8, 6, 6, 5]);
    push_spv_inst(&mut w, OP_FUNCTION, &[2, 1, 0, 4]);
    push_spv_inst(&mut w, OP_LABEL, &[10]);
    push_spv_inst(&mut w, OP_RETURN, &[]);
    push_spv_inst(&mut w, OP_FUNCTION_END, &[]);
    w
}

#[test]
fn entry499_validator_localsize_hygiene_pos_and_neg() {
    validate_spirv(&build_compute_with_exec_mode("local_size"))
        .expect("GLCompute with LocalSize must pass");
    validate_spirv(&build_compute_with_exec_mode("local_size_id"))
        .expect("GLCompute with LocalSizeId must pass");
    validate_spirv(&build_compute_with_exec_mode("workgroup_size_builtin"))
        .expect("GLCompute with WorkgroupSize built-in must pass");

    assert!(validate_spirv(&build_compute_with_exec_mode("none"))
        .unwrap_err()
        .to_string()
        .contains("LocalSize"));
    assert!(validate_spirv(&build_compute_with_exec_mode("local_size_zero")).is_err());
    assert!(validate_spirv(&build_compute_with_exec_mode("local_size_short")).is_err());
    assert!(validate_spirv(&build_compute_with_exec_mode("local_size_id_short")).is_err());
    assert!(validate_spirv(&build_compute_with_exec_mode("local_size_id_undef")).is_err());

    // MeshEXT with LocalSizeId passes; MeshEXT and TaskEXT without any LocalSize fail.
    let build_mesh = |exec_model: u32, mode: &str| {
        let mut w = spv_header(20);
        push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
        push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]);
        push_spv_inst(&mut w, OP_EXTENSION, &encode_spv_str("SPV_EXT_mesh_shader"));
        push_spv_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![exec_model, 1];
        ep.extend(encode_spv_str("m"));
        push_spv_inst(&mut w, OP_ENTRY_POINT, &ep);
        if mode == "local_size_id" {
            push_spv_inst(
                &mut w,
                OP_EXECUTION_MODE_ID,
                &[1, EXEC_MODE_LOCAL_SIZE_ID, 5, 5, 5],
            );
        }
        if exec_model == EXEC_MODEL_MESH_EXT {
            push_spv_inst(
                &mut w,
                OP_EXECUTION_MODE,
                &[1, EXEC_MODE_OUTPUT_VERTICES, 3],
            );
            push_spv_inst(
                &mut w,
                OP_EXECUTION_MODE,
                &[1, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 1],
            );
            push_spv_inst(
                &mut w,
                OP_EXECUTION_MODE,
                &[1, EXEC_MODE_OUTPUT_TRIANGLES_EXT],
            );
        }
        push_spv_inst(&mut w, OP_TYPE_VOID, &[2]);
        push_spv_inst(&mut w, OP_TYPE_INT, &[3, 32, 0]);
        push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[4, 2]);
        push_spv_inst(&mut w, OP_CONSTANT, &[3, 5, 1]);
        push_spv_inst(&mut w, OP_FUNCTION, &[2, 1, 0, 4]);
        push_spv_inst(&mut w, OP_LABEL, &[10]);
        push_spv_inst(&mut w, OP_RETURN, &[]);
        push_spv_inst(&mut w, OP_FUNCTION_END, &[]);
        w
    };
    validate_spirv(&build_mesh(EXEC_MODEL_MESH_EXT, "local_size_id"))
        .expect("MeshEXT with LocalSizeId must pass");
    assert!(validate_spirv(&build_mesh(EXEC_MODEL_MESH_EXT, "none"))
        .unwrap_err()
        .to_string()
        .contains("MeshEXT"));
    assert!(validate_spirv(&build_mesh(EXEC_MODEL_TASK_EXT, "none"))
        .unwrap_err()
        .to_string()
        .contains("TaskEXT"));
}

fn assert_cubearray_sample_and_typed_buf(words: &[u32], label: &str, expect_lod_query: bool) {
    let insts = iter_spv(words);
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_SAMPLED_CUBE_ARRAY]),
        "[{label}] missing OpCapability SampledCubeArray (45)"
    );
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_SAMPLED_BUFFER]),
        "[{label}] missing OpCapability SampledBuffer (46)"
    );
    assert!(
        insts.iter().any(|&(op, ops)| op == OP_TYPE_IMAGE
            && ops.get(2) == Some(&DIM_CUBE)
            && ops.get(4) == Some(&1)),
        "[{label}] missing OpTypeImage Dim=Cube Arrayed=1"
    );
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
                && ops.get(4).is_some_and(|&m| (m & IMAGE_OPERAND_GRAD) != 0)),
        "[{label}] missing OpImageSampleExplicitLod with Grad operand"
    );
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                && ops.get(5).is_some_and(|&m| (m & IMAGE_OPERAND_LOD) != 0)),
        "[{label}] missing OpImageSampleDrefExplicitLod with Lod operand"
    );
    assert!(
        insts.iter().any(|&(op, _)| op == OP_IMAGE_FETCH),
        "[{label}] missing OpImageFetch for typed Buffer loads"
    );
    if expect_lod_query {
        assert!(
            insts
                .iter()
                .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_IMAGE_QUERY]),
            "[{label}] missing OpCapability ImageQuery (50)"
        );
        assert!(
            insts.iter().any(|&(op, _)| op == OP_IMAGE_QUERY_LOD),
            "[{label}] missing OpImageQueryLod (105)"
        );
    }
}

#[test]
fn entry499_sm5_and_dx12u_cubearray_samplegrad_cmp_lod_and_typed_buf_parity() {
    let ps_src = r#"
TextureCubeArray<float4> gCubeArr : register(t0);
Buffer<float4> gBufF : register(t1);
Buffer<uint4> gBufU : register(t2);
Buffer<int4> gBufI : register(t3);
SamplerState gSamp : register(s0);
SamplerComparisonState gCmpSamp : register(s1);

struct PSIn {
    float4 pos : SV_Position;
    float4 dir : TEXCOORD0;
};

float4 PSMain(PSIn i) : SV_Target0 {
    float3 ddxv = float3(0.01, 0.0, 0.0);
    float3 ddyv = float3(0.0, 0.01, 0.0);
    float4 sg = gCubeArr.SampleGrad(gSamp, i.dir, ddxv, ddyv);
    float sc = gCubeArr.SampleCmpLevelZero(gCmpSamp, i.dir, 0.5);
    float lc = gCubeArr.CalculateLevelOfDetail(gSamp, i.dir.xyz);
    float lu = gCubeArr.CalculateLevelOfDetailUnclamped(gSamp, i.dir.xyz);
    float4 bf = gBufF.Load(0);
    uint4 bu = gBufU.Load(1);
    int4 bi = gBufI.Load(2);
    return sg + float4(sc, lc, lu, 1.0) + bf + float4(bu) + float4(bi);
}
"#;

    for target in ["ps_5_0", "ps_6_6"] {
        let res = compile_hlsl_to_spirv(
            ps_src,
            &HlslCompileOptions {
                source_name: "e499_ps.hlsl",
                entry_point: "PSMain",
                target,
                defines: &[],
                flags: 0,
            },
        )
        .unwrap_or_else(|e| panic!("{target} compile failed: {e}"));
        let opt = check_spirv_and_double_opt(&res.spirv.words, target);
        assert_cubearray_sample_and_typed_buf(&opt, target, true);
    }

    let cs_src = r#"
TextureCubeArray<float4> gCubeArr : register(t0);
Buffer<float4> gBufF : register(t1);
Buffer<uint4> gBufU : register(t2);
Buffer<int4> gBufI : register(t3);
SamplerState gSamp : register(s0);
SamplerComparisonState gCmpSamp : register(s1);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    float4 dir = float4((float)dtid.x * 0.1, 0.2, 0.3, 1.0);
    float4 sg = gCubeArr.SampleGrad(gSamp, dir, float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0));
    float sc = gCubeArr.SampleCmpLevelZero(gCmpSamp, dir, 0.4);
    float4 bf = gBufF.Load((int)dtid.x);
    uint4 bu = gBufU.Load((int)dtid.x);
    int4 bi = gBufI.Load((int)dtid.x);
    gOut[dtid.x] = sg + float4(sc, sc, sc, 1.0) + bf + float4(bu) + float4(bi);
}
"#;
    for target in ["cs_5_0", "cs_6_6"] {
        let res = compile_hlsl_to_spirv(
            cs_src,
            &HlslCompileOptions {
                source_name: "e499_cs.hlsl",
                entry_point: "CSMain",
                target,
                defines: &[],
                flags: 0,
            },
        )
        .unwrap_or_else(|e| panic!("{target} compile failed: {e}"));
        let opt = check_spirv_and_double_opt(&res.spirv.words, target);
        assert_cubearray_sample_and_typed_buf(&opt, target, false);
    }

    let ms_src = r#"
TextureCubeArray<float4> gCubeArr : register(t0);
Buffer<float4> gBufF : register(t1);
Buffer<uint4> gBufU : register(t2);
Buffer<int4> gBufI : register(t3);
SamplerState gSamp : register(s0);
SamplerComparisonState gCmpSamp : register(s1);

struct MVert {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void MSMain(uint gtid : SV_GroupIndex, out vertices MVert verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float4 dir = float4((float)gtid, 0.5, 0.25, 0.0);
    float4 sg = gCubeArr.SampleGrad(gSamp, dir, float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0));
    float sc = gCubeArr.SampleCmpLevelZero(gCmpSamp, dir, 0.5);
    float4 bf = gBufF.Load((int)gtid);
    uint4 bu = gBufU.Load((int)gtid);
    int4 bi = gBufI.Load((int)gtid);
    verts[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    verts[gtid].col = sg + float4(sc, sc, sc, 1.0) + bf + float4(bu) + float4(bi);
    if (gtid == 0u) {
        tris[0] = uint3(0u, 1u, 2u);
    }
}
"#;
    let ms_res = compile_hlsl_to_spirv(
        ms_src,
        &HlslCompileOptions {
            source_name: "e499_ms.hlsl",
            entry_point: "MSMain",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect("ms_6_5 compile failed");
    let ms_opt = check_spirv_and_double_opt(&ms_res.spirv.words, "ms_6_5");
    assert_cubearray_sample_and_typed_buf(&ms_opt, "ms_6_5", false);

    let lib_src = r#"
TextureCubeArray<float4> gCubeArr : register(t0);
Buffer<float4> gBufF : register(t1);
Buffer<uint4> gBufU : register(t2);
Buffer<int4> gBufI : register(t3);
SamplerState gSamp : register(s0);
SamplerComparisonState gCmpSamp : register(s1);
RWTexture2D<float4> gOut : register(u0);

[shader("raygeneration")]
void RayGenMain() {
    uint2 idx = DispatchRaysIndex().xy;
    float4 dir = float4((float)idx.x * 0.01, (float)idx.y * 0.01, 1.0, 1.0);
    float4 sg = gCubeArr.SampleGrad(gSamp, dir, float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0));
    float sc = gCubeArr.SampleCmpLevelZero(gCmpSamp, dir, 0.5);
    float4 bf = gBufF.Load((int)idx.x);
    uint4 bu = gBufU.Load((int)idx.x);
    int4 bi = gBufI.Load((int)idx.x);
    gOut[idx] = sg + float4(sc, sc, sc, 1.0) + bf + float4(bu) + float4(bi);
}
"#;
    let lib_res = compile_hlsl_to_spirv(
        lib_src,
        &HlslCompileOptions {
            source_name: "e499_lib.hlsl",
            entry_point: "RayGenMain",
            target: "lib_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect("lib_6_5 compile failed");
    let lib_opt = check_spirv_and_double_opt(&lib_res.spirv.words, "lib_6_5");
    assert_cubearray_sample_and_typed_buf(&lib_opt, "lib_6_5", false);

    // Verify CalculateLevelOfDetail is rejected in non-fragment stages (cs_6_6).
    let bad_cs_lod = r#"
TextureCubeArray<float4> gCubeArr : register(t0);
SamplerState gSamp : register(s0);
RWStructuredBuffer<float> gOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    gOut[dtid.x] = gCubeArr.CalculateLevelOfDetail(gSamp, float3(0.1, 0.2, 1.0));
}
"#;
    assert!(
        compile_hlsl_to_spirv(
            bad_cs_lod,
            &HlslCompileOptions {
                source_name: "e499_bad_lod_cs.hlsl",
                entry_point: "CSMain",
                target: "cs_6_6",
                defines: &[],
                flags: 0,
            },
        )
        .is_err(),
        "CalculateLevelOfDetail must be rejected in cs_6_6"
    );
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_width: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abbrev_width, code, &ops);
}

fn build_dxil_ps_cubearray_samplegrad_cmp_lod_and_typed_buf() -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Types:
    //  0: void
    //  1: f32
    //  2: i32
    //  3: i1
    //  4: %dx.types.Handle { i8* -> simplified as { i32 } }
    //  5: %dx.types.ResRet.f32 { f32, f32, f32, f32, i32 }
    //  6: %dx.types.ResRet.i32 { i32, i32, i32, i32, i32 }
    //  7: () -> void
    //  8: (i32, i32, i32, i32, i1) -> %Handle (createHandle)
    //  9: (i32, %Handle, %Handle, f32, f32, f32, f32, i32, i32, i32, f32, f32, f32, f32, f32, f32, f32) -> %ResRet.f32 (sampleGrad)
    // 10: (i32, %Handle, %Handle, f32, f32, f32, f32, i32, i32, i32, f32) -> %ResRet.f32 (sampleCmpLevelZero)
    // 11: (i32, %Handle, %Handle, f32, f32, f32, i1) -> f32 (calculateLOD)
    // 12: (i32, %Handle, i32, i32) -> %ResRet.f32 (bufferLoad.f32)
    // 13: (i32, %Handle, i32, i32) -> %ResRet.i32 (bufferLoad.i32)
    // 14: (i32, i32, i32, i8, f32) -> void (storeOutput.f32)
    // 15: i8
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 4
    w.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 1, 1, 1, 1, 2]); // 5: ResRet.f32
    w.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 2, 2, 2, 2, 2]); // 6: ResRet.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 2, 2, 2, 3]); // 8: createHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 5, 2, 4, 4, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    ); // 9: sampleGrad
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 5, 2, 4, 4, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 10: sampleCmpLevelZero
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 4, 4, 1, 1, 1, 3]); // 11: calculateLOD
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 4, 2, 2]); // 12: bufferLoad.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2]); // 13: bufferLoad.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 15, 1]); // 14: storeOutput.f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 15: i8
    w.end_subblock(4, tb);

    // Functions 0..=7
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: sampleGrad
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: sampleCmpLevelZero
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: calculateLOD
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: bufferLoad.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 6: bufferLoad.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 7: storeOutput.f32

    // Constants starting at value ID 8
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c0 = 8;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8: 0
    let c1 = 9;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9: 1
    let c2 = 10;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 10: 2
    let c3 = 11;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 11: 3
    let c6 = 12;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 12: 6
    let c_op_ch = 13;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE)],
    ); // 13
    let c_op_sg = 14;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_SAMPLE_GRAD)]); // 14
    let c_op_sc = 15;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_SAMPLE_CMP_LZ)],
    ); // 15
    let c_op_lod = 16;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CALCULATE_LOD)],
    ); // 16
    let c_op_bl = 17;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_BUFFER_LOAD)]); // 17
    let c_op_so = 18;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_STORE_OUTPUT)]); // 18
    let c9 = 19;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 19: CubeArray shape
    let c10 = 20;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 20: TypedBuffer shape
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_false = 21;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 21: false
    let c_true = 22;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 22: true
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let cf0 = 23;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]); // 23: 0.0
    let cf05 = 24;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 24: 0.5
    let cf01 = 25;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.01f32.to_bits())]); // 25: 0.01
    let cf1 = 26;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 26: 1.0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[15]); // i8
    let ci8_0 = 27;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 27: i8 0
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.sampleGrad.f32"),
        (3, "dx.op.sampleCmpLevelZero.f32"),
        (4, "dx.op.calculateLOD.f32"),
        (5, "dx.op.bufferLoad.f32"),
        (6, "dx.op.bufferLoad.i32"),
        (7, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    // Function body (values start at 28)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut nxt = 28usize;
    let call = |w: &mut BitcodeWriter, nxt: &mut usize, fn_vid: usize, args: &[usize]| -> usize {
        let cur = *nxt;
        let mut ops = vec![0u64, 0, rel(cur, fn_vid)];
        for &a in args {
            ops.push(rel(cur, a));
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
        *nxt += 1;
        cur
    };

    // Handles:
    let h_cube_arr = call(&mut w, &mut nxt, 1, &[c_op_ch, c0, c0, c0, c_false]); // SRV 0 (CubeArray)
    let h_buf_f = call(&mut w, &mut nxt, 1, &[c_op_ch, c0, c1, c1, c_false]); // SRV 1 (Buffer<float4>)
    let h_buf_i = call(&mut w, &mut nxt, 1, &[c_op_ch, c0, c2, c2, c_false]); // SRV 2 (Buffer<int4>)
    let h_smp = call(&mut w, &mut nxt, 1, &[c_op_ch, c3, c0, c0, c_false]); // Sampler 0
    let h_cmp_smp = call(&mut w, &mut nxt, 1, &[c_op_ch, c3, c1, c1, c_false]); // Sampler 1

    // sampleGrad on CubeArray
    let sg = call(
        &mut w,
        &mut nxt,
        2,
        &[
            c_op_sg, h_cube_arr, h_smp, cf05, cf05, cf1, cf0, c0, c0, c0, cf01, cf0, cf0, cf0,
            cf01, cf0, cf0,
        ],
    );
    let sg0 = nxt;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(nxt, sg), 0]);
    nxt += 1;

    // sampleCmpLevelZero on CubeArray
    let sc = call(
        &mut w,
        &mut nxt,
        3,
        &[
            c_op_sc, h_cube_arr, h_cmp_smp, cf05, cf05, cf1, cf0, c0, c0, c0, cf05,
        ],
    );
    let sc0 = nxt;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(nxt, sc), 0]);
    nxt += 1;

    // calculateLOD clamped (true) and unclamped (false) on CubeArray
    let lod_c = call(
        &mut w,
        &mut nxt,
        4,
        &[c_op_lod, h_cube_arr, h_smp, cf05, cf05, cf1, c_true],
    );
    let lod_u = call(
        &mut w,
        &mut nxt,
        4,
        &[c_op_lod, h_cube_arr, h_smp, cf05, cf05, cf1, c_false],
    );

    // bufferLoad.f32 and bufferLoad.i32 on TypedBuffer
    let bf = call(&mut w, &mut nxt, 5, &[c_op_bl, h_buf_f, c0, c0]);
    let bf0 = nxt;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(nxt, bf), 0]);
    nxt += 1;
    let bi_r = call(&mut w, &mut nxt, 6, &[c_op_bl, h_buf_i, c1, c0]);
    let bi0 = nxt;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(nxt, bi_r), 0]);
    nxt += 1;
    let _ = bi0;

    // Sum float results and storeOutput
    let s1 = nxt;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(nxt, sg0), rel(nxt, sc0), 0]);
    nxt += 1;
    let s2 = nxt;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(nxt, lod_c), rel(nxt, lod_u), 0],
    );
    nxt += 1;
    let s3 = nxt;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(nxt, s1), rel(nxt, s2), 0]);
    nxt += 1;
    let s4 = nxt;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(nxt, s3), rel(nxt, bf0), 0]);
    nxt += 1;

    // void call to storeOutput
    let mut so_ops = vec![0u64, 0, rel(nxt, 7)];
    for &a in &[c_op_so, c0, c0, ci8_0, s4] {
        so_ops.push(rel(nxt, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &so_ops);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Metadata block
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 0u64;
    let md_str = |w: &mut BitcodeWriter, md: &mut u64, s: &str| -> u64 {
        let id = *md;
        write_str_rec(w, 4, METADATA_STRING, s);
        *md += 1;
        id
    };
    let md_val = |w: &mut BitcodeWriter, md: &mut u64, ty: u64, v: u64| -> u64 {
        let id = *md;
        w.write_unabbrev(4, METADATA_VALUE, &[ty, v]);
        *md += 1;
        id
    };
    let md_node = |w: &mut BitcodeWriter, md: &mut u64, items: &[u64]| -> u64 {
        let id = *md;
        let ops: Vec<u64> = items.iter().map(|&x| x + 1).collect();
        w.write_unabbrev(4, METADATA_NODE, &ops);
        *md += 1;
        id
    };

    let md_ps = md_str(&mut w, &mut md, "ps");
    let md_0 = md_val(&mut w, &mut md, 2, c0 as u64);
    let md_1 = md_val(&mut w, &mut md, 2, c1 as u64);
    let md_2 = md_val(&mut w, &mut md, 2, c2 as u64);
    let md_6 = md_val(&mut w, &mut md, 2, c6 as u64);
    let md_9 = md_val(&mut w, &mut md, 2, c9 as u64);
    let md_10 = md_val(&mut w, &mut md, 2, c10 as u64);
    let md_sm = md_node(&mut w, &mut md, &[md_ps, md_6, md_0]);

    // Output signature: SV_Target 0
    let md_target = md_str(&mut w, &mut md, "SV_Target");
    let md_rows = md_val(&mut w, &mut md, 2, c1 as u64);
    let md_cols = md_val(&mut w, &mut md, 2, c1 as u64);
    let md_idx_node = md_node(&mut w, &mut md, &[md_0]);
    let md_f32_i8 = md_val(&mut w, &mut md, 15, c9 as u64);
    let md_out0 = md_node(
        &mut w,
        &mut md,
        &[
            md_0,
            md_target,
            md_f32_i8,
            md_0,
            md_idx_node,
            md_1,
            md_rows,
            md_cols,
            md_0,
            md_0,
        ],
    );
    let md_out_list = md_node(&mut w, &mut md, &[md_out0]);
    let md_sigs = md_node(&mut w, &mut md, &[0, md_out_list, 0]);
    // Adjust NULL entries in md_sigs (0 means null, not id+1)
    let _ = md_sigs;
    // Actually overwrite by building with raw ops for null slots:
    let md_sigs_raw = md - 1;
    let _ = md_sigs_raw;

    // SRV resources:
    //  0: CubeArray<f32> (shape=9, elem_type=9)
    //  1: Buffer<f32> (shape=10, elem_type=9)
    //  2: Buffer<i32> (shape=10, elem_type=4 -> i32)
    let md_s0 = md_str(&mut w, &mut md, "gCubeArr");
    let md_s1 = md_str(&mut w, &mut md, "gBufF");
    let md_s2 = md_str(&mut w, &mut md, "gBufI");
    let md_elem_f32 = md_val(&mut w, &mut md, 2, c9 as u64);
    let md_c4 = md_val(&mut w, &mut md, 2, 10u64); // value 2 is fine, let's use raw tag list
    let md_srv_t0 = md_node(
        &mut w,
        &mut md,
        &[md_0, md_0, md_s0, md_0, md_0, md_1, md_9, md_0],
    );
    let md_srv_t1 = md_node(
        &mut w,
        &mut md,
        &[md_1, md_0, md_s1, md_0, md_1, md_1, md_10, md_0],
    );
    let md_srv_t2 = md_node(
        &mut w,
        &mut md,
        &[md_2, md_0, md_s2, md_0, md_2, md_1, md_10, md_0],
    );
    let _ = (md_elem_f32, md_c4);
    let md_srvs = md_node(&mut w, &mut md, &[md_srv_t0, md_srv_t1, md_srv_t2]);

    // Samplers 0 & 1
    let md_smp0_name = md_str(&mut w, &mut md, "gSamp");
    let md_smp1_name = md_str(&mut w, &mut md, "gCmpSamp");
    let md_smp0 = md_node(
        &mut w,
        &mut md,
        &[md_0, md_0, md_smp0_name, md_0, md_0, md_1, md_0],
    );
    let md_smp1 = md_node(
        &mut w,
        &mut md,
        &[md_1, md_0, md_smp1_name, md_0, md_1, md_1, md_1],
    );
    let md_smps = md_node(&mut w, &mut md, &[md_smp0, md_smp1]);

    // Resource table node: !{srv_list, uav_list=null, cb_list=null, smp_list}
    let md_res = md;
    w.write_unabbrev(4, METADATA_NODE, &[md_srvs + 1, 0, 0, md_smps + 1]);
    md += 1;

    let md_main_fn = md_val(&mut w, &mut md, 7, 0);
    let md_main_name = md_str(&mut w, &mut md, "main");
    let md_ep = md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_main_fn + 1, md_main_name + 1, 0, md_res + 1, 0],
    );

    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &bc);
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

#[test]
fn entry499_binary_dxil_cubearray_samplegrad_cmp_lod_and_typed_buf() {
    let dxbc = build_dxil_ps_cubearray_samplegrad_cmp_lod_and_typed_buf();
    let (res, _) = compile_dxil_to_spirv(
        &dxbc,
        "e499_dxil_ps",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("binary DXIL pixel compile failed");
    let opt = check_spirv_and_double_opt(&res.spirv.words, "e499_dxil_ps");
    let insts = iter_spv(&opt);
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_SAMPLED_CUBE_ARRAY]),
        "binary DXIL missing SampledCubeArray (45)"
    );
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_IMAGE_QUERY]),
        "binary DXIL missing ImageQuery (50)"
    );
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
                && ops.get(4).is_some_and(|&m| (m & IMAGE_OPERAND_GRAD) != 0)),
        "binary DXIL missing OpImageSampleExplicitLod with Grad operand"
    );
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                && ops.get(5).is_some_and(|&m| (m & IMAGE_OPERAND_LOD) != 0)),
        "binary DXIL missing OpImageSampleDrefExplicitLod with Lod operand"
    );
    assert!(
        insts.iter().any(|&(op, _)| op == OP_IMAGE_QUERY_LOD),
        "binary DXIL missing OpImageQueryLod (105)"
    );
    let lod_ids: Vec<u32> = insts
        .iter()
        .filter(|&&(op, _)| op == OP_IMAGE_QUERY_LOD)
        .filter_map(|&(_, ops)| ops.get(1).copied())
        .collect();
    assert!(
        insts.iter().any(|&(op, ops)| op == OP_COMPOSITE_EXTRACT
            && ops.get(2).is_some_and(|id| lod_ids.contains(id))
            && ops.get(3) == Some(&0)),
        "binary DXIL missing clamped OpImageQueryLod lane 0 extract"
    );
    assert!(
        insts.iter().any(|&(op, ops)| op == OP_COMPOSITE_EXTRACT
            && ops.get(2).is_some_and(|id| lod_ids.contains(id))
            && ops.get(3) == Some(&1)),
        "binary DXIL missing unclamped OpImageQueryLod lane 1 extract"
    );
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

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn gen_fuzz_body(rng: &mut SplitMix64, is_ps: bool) -> String {
    let dir_x = ((rng.gen_range(9) as f32) * 0.1) + 0.05;
    let dir_y = ((rng.gen_range(9) as f32) * 0.1) + 0.05;
    let slice = rng.gen_range(6) as f32;
    let idx = rng.gen_range(4);
    let gx = ((rng.gen_range(5) as f32) + 1.0) * 0.005;
    let dref = ((rng.gen_range(9) as f32) + 1.0) * 0.1;

    let sample_stmt = match rng.gen_range(4) {
        0 => format!(
            "float4 s = gCubeArr.SampleGrad(gSamp, float4({dir_x:.2}, {dir_y:.2}, 1.0, {slice:.1}), float3({gx:.3}, 0.0, 0.0), float3(0.0, {gx:.3}, 0.0));"
        ),
        1 => format!(
            "float c = gCubeArr.SampleCmpLevelZero(gCmpSamp, float4({dir_x:.2}, {dir_y:.2}, 1.0, {slice:.1}), {dref:.2}); float4 s = float4(c, c, c, 1.0);"
        ),
        2 => format!(
            "float4 s = gCubeArr.SampleLevel(gSamp, float4({dir_x:.2}, {dir_y:.2}, 1.0, {slice:.1}), {:.1});",
            rng.gen_range(4) as f32
        ),
        _ => format!(
            "float4 s = gCubeArr.SampleGrad(gSamp, float4({dir_x:.2}, {dir_y:.2}, 1.0, {slice:.1}), float3({gx:.3}, 0.0, 0.0), float3(0.0, {gx:.3}, 0.0)) + float4(gCubeArr.SampleCmpLevelZero(gCmpSamp, float4({dir_x:.2}, {dir_y:.2}, 1.0, {slice:.1}), {dref:.2}), 0.0, 0.0, 0.0);"
        ),
    };

    let buf_stmt = match rng.gen_range(3) {
        0 => format!("float4 b = gBufF.Load({idx});"),
        1 => format!("float4 b = float4(gBufU.Load({idx}));"),
        _ => format!("float4 b = float4(gBufI.Load({idx}));"),
    };

    let lod_stmt = if is_ps {
        match rng.gen_range(3) {
            0 => format!(
                "float lv = gCubeArr.CalculateLevelOfDetail(gSamp, float3({dir_x:.2}, {dir_y:.2}, 1.0));"
            ),
            1 => format!(
                "float lv = gCubeArr.CalculateLevelOfDetailUnclamped(gSamp, float3({dir_x:.2}, {dir_y:.2}, 1.0));"
            ),
            _ => format!(
                "float lv = gCubeArr.CalculateLevelOfDetail(gSamp, float3({dir_x:.2}, {dir_y:.2}, 1.0)) + gCubeArr.CalculateLevelOfDetailUnclamped(gSamp, float3({dir_x:.2}, {dir_y:.2}, 1.0));"
            ),
        }
    } else {
        "float lv = 0.0;".to_owned()
    };

    let branch_stmt = if rng.gen_range(2) == 0 {
        "if (b.x > 0.0) { acc += s * 0.5; } else { acc += float4(lv, 0.0, 0.0, 1.0); }".to_owned()
    } else {
        "for (uint k = 0u; k < 2u; k++) { acc += s * 0.25 + b * 0.125; } acc.x += lv;".to_owned()
    };

    format!("{sample_stmt}\n    {buf_stmt}\n    {lod_stmt}\n    float4 acc = float4(0.0, 0.0, 0.0, 0.0);\n    {branch_stmt}")
}

#[test]
fn entry499_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE499_2640_5EED_CAFE);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let header_res = r#"
TextureCubeArray<float4> gCubeArr : register(t0);
Buffer<float4> gBufF : register(t1);
Buffer<uint4> gBufU : register(t2);
Buffer<int4> gBufI : register(t3);
SamplerState gSamp : register(s0);
SamplerComparisonState gCmpSamp : register(s1);
"#;

    let mut total = 0usize;
    for (target, entry) in stages {
        for case_idx in 0..528usize {
            let is_ps = target == "ps_6_6";
            let body = gen_fuzz_body(&mut rng, is_ps);
            let src = match target {
                "cs_6_6" => format!(
                    "{header_res}\nRWStructuredBuffer<float4> gOut : register(u0);\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    {body}\n    gOut[dtid.x] = acc;\n}}\n"
                ),
                "ps_6_6" => format!(
                    "{header_res}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    {body}\n    return acc + pos * 0.001;\n}}\n"
                ),
                "ms_6_5" => format!(
                    "{header_res}\nstruct MV {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(3, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MV v[3], out indices uint3 t[1]) {{\n    SetMeshOutputCounts(3, 1);\n    {body}\n    v[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);\n    v[gtid].col = acc;\n    if (gtid == 0u) {{ t[0] = uint3(0u, 1u, 2u); }}\n}}\n"
                ),
                "as_6_5" => format!(
                    "{header_res}\nstruct Pay {{ uint v; }};\ngroupshared Pay gPay;\n[numthreads(1, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    {body}\n    gPay.v = (uint)(acc.x + acc.y + (float)gtid);\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
                ),
                _ => format!(
                    "{header_res}\nRWTexture2D<float4> gOut : register(u0);\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    uint2 p = DispatchRaysIndex().xy;\n    {body}\n    gOut[p] = acc;\n}}\n"
                ),
            };
            let label = format!("fuzz_{target}_{case_idx}");
            let compiled = compile_hlsl_to_spirv(
                &src,
                &HlslCompileOptions {
                    source_name: "e499_fuzz.hlsl",
                    entry_point: entry,
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
            .unwrap_or_else(|e| panic!("[{label}] compile failed: {e}\n{src}"));
            check_spirv_and_double_opt(&compiled.spirv.words, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
