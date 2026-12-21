//! Entry #485 integration tests:
//! 1. Strengthened `validate_spirv` checks:
//!    - `OpSelectionMerge`: merge target must be a valid `OpLabel` ID in the same function,
//!      and the next instruction must be `OpBranchConditional` or `OpSwitch`.
//!    - `OpLoopMerge`: merge and continue targets must be distinct valid `OpLabel` IDs in
//!      the same function, and the next instruction must be `OpBranch` or `OpBranchConditional`.
//!    - Defined-ID hygiene for common value-producing and value-consuming instructions inside
//!      function bodies (rejecting references to undeclared or zero IDs, while allowing valid
//!      forward references such as loop-header `OpPhi` values and label targets).
//! 2. SM 6.6 16-bit and 64-bit scalar + 2/3/4-component vector wave/quad shuffle parity:
//!    `WaveReadLaneAt`, `WaveReadLaneFirst`, `QuadReadAcrossX`, `QuadReadAcrossY`,
//!    `QuadReadAcrossDiagonal`, and `QuadReadLaneAt` across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5` with exact capabilities and matching SPIR-V result types.
//! 3. 2,640 deterministic fuzz cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`: pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::{BTreeMap, BTreeSet};

use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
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
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_TYPE_STRUCT: u16 = 30;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_I_ADD: u16 = 128;
const OP_I_ADD_CARRY: u16 = 149;
const OP_I_SUB_BORROW: u16 = 150;
const OP_SELECT: u16 = 169;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

// SPIR-V capabilities, scopes, storage classes, execution models
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const SCOPE_SUBGROUP: u32 = 3;
const SC_FUNCTION: u32 = 7;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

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

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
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

fn spv_header(bound: u32) -> Vec<u32> {
    vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0]
}

fn emit_base_types(w: &mut Vec<u32>, extra_caps: &[u32]) {
    // 1: void, 2: bool, 3: u32, 4: f32, 5: fn() -> void, 6: ptr(Function, u32),
    // 7: vec2<u32>, 8: u32(1), 9: u32(3=Subgroup), 10: bool(true), 11: main fn
    push_spv_inst(w, OP_CAPABILITY, &[CAP_SHADER]);
    for &c in extra_caps {
        push_spv_inst(w, OP_CAPABILITY, &[c]);
    }
    push_spv_inst(w, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 11];
    ep.extend_from_slice(&encode_spv_str("main"));
    push_spv_inst(w, OP_ENTRY_POINT, &ep);
    push_spv_inst(w, OP_EXECUTION_MODE, &[11, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
    push_spv_inst(w, OP_TYPE_VOID, &[1]);
    push_spv_inst(w, OP_TYPE_BOOL, &[2]);
    push_spv_inst(w, OP_TYPE_INT, &[3, 32, 0]);
    push_spv_inst(w, OP_TYPE_FLOAT, &[4, 32]);
    push_spv_inst(w, OP_TYPE_FUNCTION, &[5, 1]);
    push_spv_inst(w, OP_TYPE_POINTER, &[6, SC_FUNCTION, 3]);
    push_spv_inst(w, OP_TYPE_VECTOR, &[7, 3, 2]);
    push_spv_inst(w, OP_CONSTANT, &[3, 8, 1]);
    push_spv_inst(w, OP_CONSTANT, &[3, 9, SCOPE_SUBGROUP]);
    push_spv_inst(w, OP_CONSTANT_TRUE, &[2, 10]);
}

#[derive(Clone, Copy, Debug)]
struct ScalarInfo {
    ty_id: u32,
    is_float: bool,
    width: u32,
    signed: u32,
}

struct TypeTables {
    caps: BTreeSet<u32>,
    scalars: BTreeMap<u32, ScalarInfo>,
    vecs: BTreeMap<u32, (u32, u32)>,
    id_types: BTreeMap<u32, u32>,
}

fn collect_type_tables(words: &[u32]) -> TypeTables {
    let mut caps = BTreeSet::new();
    let mut scalars = BTreeMap::new();
    let mut vecs = BTreeMap::new();
    let mut id_types = BTreeMap::new();

    for (op, ops) in iter_spv(words) {
        match op {
            OP_CAPABILITY => {
                if let Some(&c) = ops.first() {
                    caps.insert(c);
                }
            }
            OP_TYPE_INT if ops.len() >= 3 => {
                scalars.insert(
                    ops[0],
                    ScalarInfo {
                        ty_id: ops[0],
                        is_float: false,
                        width: ops[1],
                        signed: ops[2],
                    },
                );
            }
            OP_TYPE_FLOAT if ops.len() >= 2 => {
                scalars.insert(
                    ops[0],
                    ScalarInfo {
                        ty_id: ops[0],
                        is_float: true,
                        width: ops[1],
                        signed: 0,
                    },
                );
            }
            OP_TYPE_VECTOR if ops.len() >= 3 => {
                vecs.insert(ops[0], (ops[1], ops[2]));
            }
            _ => {
                if ops.len() >= 2 {
                    match op {
                        OP_CONSTANT
                        | OP_CONSTANT_TRUE
                        | 42
                        | 44
                        | 46
                        | 59
                        | OP_LOAD
                        | 65
                        | 66
                        | 79
                        | 80
                        | OP_COMPOSITE_EXTRACT
                        | 82
                        | 83
                        | 109..=114
                        | 124
                        | 126..=205
                        | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                        | OP_GROUP_NON_UNIFORM_SHUFFLE
                        | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                        | OP_GROUP_NON_UNIFORM_QUAD_SWAP
                        | OP_PHI
                        | 57
                        | 12 => {
                            id_types.insert(ops[1], ops[0]);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    TypeTables {
        caps,
        scalars,
        vecs,
        id_types,
    }
}

fn describe_shape(
    ty_id: u32,
    scalars: &BTreeMap<u32, ScalarInfo>,
    vecs: &BTreeMap<u32, (u32, u32)>,
) -> Option<(bool, u32, u32, u32)> {
    if let Some(s) = scalars.get(&ty_id) {
        return Some((s.is_float, s.width, s.signed, 1));
    }
    if let Some(&(elem, count)) = vecs.get(&ty_id) {
        let s = scalars.get(&elem)?;
        return Some((s.is_float, s.width, s.signed, count));
    }
    let _ = scalars.values().next().map(|s| s.ty_id);
    None
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt validate failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt validate failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("[{label}] double-opt validate failed: {e}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    opt1
}

fn compile_and_check_opt(
    src: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (CompiledHlslSpirv, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("[{label}] compile failed: {e}"));
    let opt = check_spirv_and_double_opt(&compiled.spirv.words, label);
    (compiled, opt)
}

fn wrap_stage(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "CSMain",
            format!(
                "{decls}\n[numthreads(32, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[dtid.x] = outv;\n}}\n"
            ),
        ),
        "ps_6_6" => (
            "PSMain",
            format!(
                "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[0] = outv;\n    return outv;\n}}\n"
            ),
        ),
        "ms_6_5" => (
            "MSMain",
            format!(
                "{decls}\nstruct MVert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(32, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MVert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[gtid] = outv;\n    if (gtid == 0u) {{\n        verts[0].pos = outv;\n        verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);\n        verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);\n        tris[0] = uint3(0, 1, 2);\n    }}\n}}\n"
            ),
        ),
        "as_6_5" => (
            "ASMain",
            format!(
                "{decls}\nstruct Pay {{ float4 v; }};\ngroupshared Pay gPay;\n[numthreads(32, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[gtid] = outv;\n    gPay.v = outv;\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
            ),
        ),
        _ => (
            "RayGen",
            format!(
                "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[0] = outv;\n}}\n"
            ),
        ),
    }
}

#[test]
fn entry485_validate_spirv_merge_and_defined_id_hygiene() {
    // 1. OpSelectionMerge followed by OpBranch must fail
    {
        let mut spv = spv_header(32);
        emit_base_types(&mut spv, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_SELECTION_MERGE, &[13, 0]);
        push_spv_inst(&mut spv, OP_BRANCH, &[13]);
        push_spv_inst(&mut spv, OP_LABEL, &[13]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpSelectionMerge + OpBranch must fail");
        assert!(
            err.message().contains("OpSelectionMerge")
                && err.message().contains("OpBranchConditional"),
            "unexpected error: {}",
            err.message()
        );
    }

    // 2. OpSelectionMerge followed by non-terminator OpStore must fail
    {
        let mut spv = spv_header(32);
        emit_base_types(&mut spv, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_VARIABLE, &[6, 13, SC_FUNCTION]);
        push_spv_inst(&mut spv, OP_SELECTION_MERGE, &[14, 0]);
        push_spv_inst(&mut spv, OP_STORE, &[13, 8]);
        push_spv_inst(&mut spv, OP_BRANCH, &[14]);
        push_spv_inst(&mut spv, OP_LABEL, &[14]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpSelectionMerge + OpStore must fail");
        assert!(
            err.message().contains("OpSelectionMerge"),
            "unexpected error: {}",
            err.message()
        );
    }

    // 3. OpSelectionMerge referencing label from another function must fail
    {
        let mut spv = spv_header(40);
        emit_base_types(&mut spv, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 20, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[21]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);

        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_SELECTION_MERGE, &[21, 0]);
        push_spv_inst(&mut spv, OP_BRANCH_CONDITIONAL, &[10, 13, 13]);
        push_spv_inst(&mut spv, OP_LABEL, &[13]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpSelectionMerge cross-fn label must fail");
        assert!(
            err.message().contains("OpSelectionMerge") && err.message().contains("21"),
            "unexpected error: {}",
            err.message()
        );
    }

    // 4. OpLoopMerge with merge == continue must fail
    {
        let mut spv = spv_header(32);
        emit_base_types(&mut spv, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_BRANCH, &[13]);
        push_spv_inst(&mut spv, OP_LABEL, &[13]);
        push_spv_inst(&mut spv, OP_LOOP_MERGE, &[14, 14, 0]);
        push_spv_inst(&mut spv, OP_BRANCH_CONDITIONAL, &[10, 13, 14]);
        push_spv_inst(&mut spv, OP_LABEL, &[14]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpLoopMerge identical targets must fail");
        assert!(
            err.message().contains("distinct"),
            "unexpected error: {}",
            err.message()
        );
    }

    // 5. OpLoopMerge followed by OpSwitch must fail
    {
        let mut spv = spv_header(32);
        emit_base_types(&mut spv, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_BRANCH, &[13]);
        push_spv_inst(&mut spv, OP_LABEL, &[13]);
        push_spv_inst(&mut spv, OP_LOOP_MERGE, &[15, 14, 0]);
        push_spv_inst(&mut spv, OP_SWITCH, &[8, 15, 1, 14]);
        push_spv_inst(&mut spv, OP_LABEL, &[14]);
        push_spv_inst(&mut spv, OP_BRANCH, &[13]);
        push_spv_inst(&mut spv, OP_LABEL, &[15]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpLoopMerge + OpSwitch must fail");
        assert!(
            err.message().contains("OpLoopMerge") && err.message().contains("OpBranch"),
            "unexpected error: {}",
            err.message()
        );
    }

    // 6. OpLoopMerge referencing continue label from another function must fail
    {
        let mut spv = spv_header(40);
        emit_base_types(&mut spv, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 20, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[21]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);

        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_BRANCH, &[13]);
        push_spv_inst(&mut spv, OP_LABEL, &[13]);
        push_spv_inst(&mut spv, OP_LOOP_MERGE, &[14, 21, 0]);
        push_spv_inst(&mut spv, OP_BRANCH_CONDITIONAL, &[10, 13, 14]);
        push_spv_inst(&mut spv, OP_LABEL, &[14]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpLoopMerge cross-fn continue must fail");
        assert!(
            err.message().contains("OpLoopMerge continue") && err.message().contains("21"),
            "unexpected error: {}",
            err.message()
        );
    }

    // 7. Undefined operand / zero ID / undefined result type inside function body must fail
    for (desc, inst_op, inst_ops) in [
        ("OpIAdd undeclared operand", OP_I_ADD, vec![3, 15, 8, 29]),
        ("OpIAdd zero operand", OP_I_ADD, vec![3, 15, 0, 8]),
        (
            "OpIAdd undeclared result type",
            OP_I_ADD,
            vec![28, 15, 8, 8],
        ),
        (
            "OpCompositeExtract undeclared base",
            OP_COMPOSITE_EXTRACT,
            vec![3, 15, 29, 0],
        ),
        ("OpSelect undeclared cond", OP_SELECT, vec![3, 15, 29, 8, 8]),
        (
            "OpGroupNonUniformShuffle undeclared lane",
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            vec![3, 15, 9, 8, 29],
        ),
    ] {
        let mut spv = spv_header(32);
        emit_base_types(
            &mut spv,
            &[CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_SHUFFLE],
        );
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, inst_op, &inst_ops);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err(desc);
        assert!(
            err.message().contains("undefined"),
            "[{desc}] unexpected error: {}",
            err.message()
        );
    }

    // 8. Positive combined module: valid OpSelectionMerge (cond + switch), OpLoopMerge (branch + cond),
    // forward-ref OpPhi, OpIAddCarry, OpISubBorrow, and OpCompositeExtract
    let mut good = spv_header(64);
    emit_base_types(&mut good, &[]);
    push_spv_inst(&mut good, OP_TYPE_STRUCT, &[18, 3, 3]);
    push_spv_inst(&mut good, OP_FUNCTION, &[1, 11, 0, 5]);
    push_spv_inst(&mut good, OP_LABEL, &[12]);
    push_spv_inst(&mut good, OP_VARIABLE, &[6, 13, SC_FUNCTION]);
    push_spv_inst(&mut good, OP_STORE, &[13, 8]);
    push_spv_inst(&mut good, OP_I_ADD_CARRY, &[18, 19, 8, 8]);
    push_spv_inst(&mut good, OP_COMPOSITE_EXTRACT, &[3, 20, 19, 0]);
    push_spv_inst(&mut good, OP_I_SUB_BORROW, &[18, 21, 20, 8]);
    push_spv_inst(&mut good, OP_COMPOSITE_EXTRACT, &[3, 22, 21, 0]);
    push_spv_inst(&mut good, OP_SELECTION_MERGE, &[25, 0]);
    push_spv_inst(&mut good, OP_BRANCH_CONDITIONAL, &[10, 23, 24]);
    push_spv_inst(&mut good, OP_LABEL, &[23]);
    push_spv_inst(&mut good, OP_BRANCH, &[25]);
    push_spv_inst(&mut good, OP_LABEL, &[24]);
    push_spv_inst(&mut good, OP_BRANCH, &[25]);
    push_spv_inst(&mut good, OP_LABEL, &[25]);
    push_spv_inst(&mut good, OP_SELECTION_MERGE, &[28, 0]);
    push_spv_inst(&mut good, OP_SWITCH, &[22, 28, 0, 26]);
    push_spv_inst(&mut good, OP_LABEL, &[26]);
    push_spv_inst(&mut good, OP_BRANCH, &[28]);
    push_spv_inst(&mut good, OP_LABEL, &[28]);
    push_spv_inst(&mut good, OP_BRANCH, &[30]);
    push_spv_inst(&mut good, OP_LABEL, &[30]);
    push_spv_inst(&mut good, OP_PHI, &[3, 33, 22, 28, 32, 31]);
    push_spv_inst(&mut good, OP_LOOP_MERGE, &[34, 31, 0]);
    push_spv_inst(&mut good, OP_BRANCH, &[31]);
    push_spv_inst(&mut good, OP_LABEL, &[31]);
    push_spv_inst(&mut good, OP_LOAD, &[3, 32, 13]);
    push_spv_inst(&mut good, OP_BRANCH_CONDITIONAL, &[10, 30, 34]);
    push_spv_inst(&mut good, OP_LABEL, &[34]);
    push_spv_inst(&mut good, OP_STORE, &[13, 33]);
    push_spv_inst(&mut good, OP_RETURN, &[]);
    push_spv_inst(&mut good, OP_FUNCTION_END, &[]);
    validate_spirv(&good).expect("valid merge + phi + carry/borrow module must pass");
}

#[test]
fn entry485_wave_quad_shuffle_16_and_64_bit_scalar_and_vectors_across_stages() {
    struct TypeCase {
        name: &'static str,
        init_expr: &'static str,
        extract_expr: &'static str,
        req_cap: u32,
        is_float: bool,
        width: u32,
        comps: u32,
    }

    let cases = [
        TypeCase {
            name: "float16_t",
            init_expr: "float16_t(gU)",
            extract_expr: "(float)r",
            req_cap: CAP_FLOAT16,
            is_float: true,
            width: 16,
            comps: 1,
        },
        TypeCase {
            name: "float16_t2",
            init_expr: "float16_t2(gU, gV)",
            extract_expr: "(float)r.x + (float)r.y",
            req_cap: CAP_FLOAT16,
            is_float: true,
            width: 16,
            comps: 2,
        },
        TypeCase {
            name: "float16_t3",
            init_expr: "float16_t3(gU, gV, 1u)",
            extract_expr: "(float)r.x + (float)r.z",
            req_cap: CAP_FLOAT16,
            is_float: true,
            width: 16,
            comps: 3,
        },
        TypeCase {
            name: "float16_t4",
            init_expr: "float16_t4(gU, gV, 1u, 2u)",
            extract_expr: "(float)r.x + (float)r.w",
            req_cap: CAP_FLOAT16,
            is_float: true,
            width: 16,
            comps: 4,
        },
        TypeCase {
            name: "int16_t",
            init_expr: "int16_t(gU)",
            extract_expr: "(float)r",
            req_cap: CAP_INT16,
            is_float: false,
            width: 16,
            comps: 1,
        },
        TypeCase {
            name: "int16_t2",
            init_expr: "int16_t2(gU, gV)",
            extract_expr: "(float)r.x + (float)r.y",
            req_cap: CAP_INT16,
            is_float: false,
            width: 16,
            comps: 2,
        },
        TypeCase {
            name: "int16_t3",
            init_expr: "int16_t3(gU, gV, 1)",
            extract_expr: "(float)r.x + (float)r.z",
            req_cap: CAP_INT16,
            is_float: false,
            width: 16,
            comps: 3,
        },
        TypeCase {
            name: "int16_t4",
            init_expr: "int16_t4(gU, gV, 1, 2)",
            extract_expr: "(float)r.x + (float)r.w",
            req_cap: CAP_INT16,
            is_float: false,
            width: 16,
            comps: 4,
        },
        TypeCase {
            name: "uint16_t",
            init_expr: "uint16_t(gU)",
            extract_expr: "(float)r",
            req_cap: CAP_INT16,
            is_float: false,
            width: 16,
            comps: 1,
        },
        TypeCase {
            name: "uint16_t2",
            init_expr: "uint16_t2(gU, gV)",
            extract_expr: "(float)r.x + (float)r.y",
            req_cap: CAP_INT16,
            is_float: false,
            width: 16,
            comps: 2,
        },
        TypeCase {
            name: "uint16_t3",
            init_expr: "uint16_t3(gU, gV, 1u)",
            extract_expr: "(float)r.x + (float)r.z",
            req_cap: CAP_INT16,
            is_float: false,
            width: 16,
            comps: 3,
        },
        TypeCase {
            name: "uint16_t4",
            init_expr: "uint16_t4(gU, gV, 1u, 2u)",
            extract_expr: "(float)r.x + (float)r.w",
            req_cap: CAP_INT16,
            is_float: false,
            width: 16,
            comps: 4,
        },
        TypeCase {
            name: "int64_t",
            init_expr: "int64_t(gU)",
            extract_expr: "(float)(r & 255l)",
            req_cap: CAP_INT64,
            is_float: false,
            width: 64,
            comps: 1,
        },
        TypeCase {
            name: "int64_t2",
            init_expr: "int64_t2(gU, gV)",
            extract_expr: "(float)(r.x & 255l) + (float)(r.y & 255l)",
            req_cap: CAP_INT64,
            is_float: false,
            width: 64,
            comps: 2,
        },
        TypeCase {
            name: "int64_t3",
            init_expr: "int64_t3(gU, gV, 1l)",
            extract_expr: "(float)(r.x & 255l) + (float)(r.z & 255l)",
            req_cap: CAP_INT64,
            is_float: false,
            width: 64,
            comps: 3,
        },
        TypeCase {
            name: "int64_t4",
            init_expr: "int64_t4(gU, gV, 1l, 2l)",
            extract_expr: "(float)(r.x & 255l) + (float)(r.w & 255l)",
            req_cap: CAP_INT64,
            is_float: false,
            width: 64,
            comps: 4,
        },
        TypeCase {
            name: "uint64_t",
            init_expr: "uint64_t(gU)",
            extract_expr: "(float)(r & 255ul)",
            req_cap: CAP_INT64,
            is_float: false,
            width: 64,
            comps: 1,
        },
        TypeCase {
            name: "uint64_t2",
            init_expr: "uint64_t2(gU, gV)",
            extract_expr: "(float)(r.x & 255ul) + (float)(r.y & 255ul)",
            req_cap: CAP_INT64,
            is_float: false,
            width: 64,
            comps: 2,
        },
        TypeCase {
            name: "uint64_t3",
            init_expr: "uint64_t3(gU, gV, 1ul)",
            extract_expr: "(float)(r.x & 255ul) + (float)(r.z & 255ul)",
            req_cap: CAP_INT64,
            is_float: false,
            width: 64,
            comps: 3,
        },
        TypeCase {
            name: "uint64_t4",
            init_expr: "uint64_t4(gU, gV, 1ul, 2ul)",
            extract_expr: "(float)(r.x & 255ul) + (float)(r.w & 255ul)",
            req_cap: CAP_INT64,
            is_float: false,
            width: 64,
            comps: 4,
        },
        TypeCase {
            name: "double",
            init_expr: "double(gU)",
            extract_expr: "(float)r",
            req_cap: CAP_FLOAT64,
            is_float: true,
            width: 64,
            comps: 1,
        },
        TypeCase {
            name: "double2",
            init_expr: "double2(gU, gV)",
            extract_expr: "(float)r.x + (float)r.y",
            req_cap: CAP_FLOAT64,
            is_float: true,
            width: 64,
            comps: 2,
        },
        TypeCase {
            name: "double3",
            init_expr: "double3(gU, gV, 1.0)",
            extract_expr: "(float)r.x + (float)r.z",
            req_cap: CAP_FLOAT64,
            is_float: true,
            width: 64,
            comps: 3,
        },
        TypeCase {
            name: "double4",
            init_expr: "double4(gU, gV, 1.0, 2.0)",
            extract_expr: "(float)r.x + (float)r.w",
            req_cap: CAP_FLOAT64,
            is_float: true,
            width: 64,
            comps: 4,
        },
    ];

    let decls = r#"
cbuffer Cb : register(b0) {
    uint gU;
    uint gV;
    uint gLane;
};
RWStructuredBuffer<float4> gOut : register(u0);
"#;

    for target in ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        for c in &cases {
            let body = format!(
                "    {ty} v = {init};\n    {ty} r0 = WaveReadLaneAt(v, gLane);\n    {ty} r1 = WaveReadLaneFirst(v);\n    {ty} r2 = QuadReadAcrossX(v);\n    {ty} r3 = QuadReadAcrossY(v);\n    {ty} r4 = QuadReadAcrossDiagonal(v);\n    {ty} r5 = QuadReadLaneAt(v, gLane & 3u);\n    {ty} r = r0;\n    float a0 = {ext};\n    r = r1; float a1 = {ext};\n    r = r2; float a2 = {ext};\n    r = r3; float a3 = {ext};\n    r = r4; float a4 = {ext};\n    r = r5; float a5 = {ext};\n    outv = float4(a0 + a1, a2 + a3, a4 + a5, 1.0);",
                ty = c.name,
                init = c.init_expr,
                ext = c.extract_expr,
            );
            let (entry, src) = wrap_stage(target, decls, &body);
            let label = format!("e485_wq_{target}_{}", c.name);
            let (compiled, _opt) = compile_and_check_opt(&src, entry, target, &label);
            let words = &compiled.spirv.words;
            let TypeTables {
                caps,
                scalars,
                vecs,
                id_types,
            } = collect_type_tables(words);

            for need in [
                CAP_GROUP_NON_UNIFORM,
                CAP_GROUP_NON_UNIFORM_BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
                CAP_GROUP_NON_UNIFORM_QUAD,
                c.req_cap,
            ] {
                assert!(
                    caps.contains(&need),
                    "[{label}] missing capability {need} (caps={caps:?})"
                );
            }

            let mut seen_shuffle = 0usize;
            let mut seen_bcast_first = 0usize;
            let mut seen_quad_swap = 0usize;
            let mut seen_quad_bcast = 0usize;

            let is_direct_dx12u = matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5");
            let expected_comps = if is_direct_dx12u { c.comps } else { 1 };
            let min_per_op = if is_direct_dx12u { 1 } else { c.comps as usize };

            for (op, ops) in iter_spv(words) {
                let matched = match op {
                    OP_GROUP_NON_UNIFORM_SHUFFLE => {
                        seen_shuffle += 1;
                        true
                    }
                    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST => {
                        seen_bcast_first += 1;
                        true
                    }
                    OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                        seen_quad_swap += 1;
                        true
                    }
                    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST => {
                        seen_quad_bcast += 1;
                        true
                    }
                    _ => false,
                };
                if matched {
                    let res_ty = ops[0];
                    let val_id = ops[3];
                    let shape = describe_shape(res_ty, &scalars, &vecs).unwrap_or_else(|| {
                        panic!("[{label}] op {op} has unexpected result type %{res_ty}")
                    });
                    assert_eq!(
                        (shape.0, shape.1, shape.3),
                        (c.is_float, c.width, expected_comps),
                        "[{label}] op {op} shape mismatch: got {shape:?}, expected ({}, {}, {})",
                        c.is_float,
                        c.width,
                        expected_comps
                    );
                    if let Some(&val_ty) = id_types.get(&val_id) {
                        assert_eq!(
                            val_ty, res_ty,
                            "[{label}] op {op} value type %{val_ty} != result type %{res_ty}"
                        );
                    }
                }
            }

            assert!(
                seen_shuffle >= min_per_op,
                "[{label}] expected >= {min_per_op} OpGroupNonUniformShuffle (got {seen_shuffle})"
            );
            assert!(
                seen_bcast_first >= min_per_op,
                "[{label}] expected >= {min_per_op} OpGroupNonUniformBroadcastFirst (got {seen_bcast_first})"
            );
            assert!(
                seen_quad_swap >= 3 * min_per_op,
                "[{label}] expected >= {} OpGroupNonUniformQuadSwap (got {seen_quad_swap})",
                3 * min_per_op
            );
            assert!(
                seen_quad_bcast >= min_per_op,
                "[{label}] expected >= {min_per_op} OpGroupNonUniformQuadBroadcast (got {seen_quad_bcast})"
            );
        }
    }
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

    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

#[test]
fn entry485_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let cases_per_stage = 528usize;
    let mut rng = SplitMix64(0xE485_2026_1221_4850);
    let mut total = 0usize;

    let decls = r#"
cbuffer FuzzCb : register(b0) {
    uint gA;
    uint gB;
    uint gLane;
    float4 gV;
};
RWStructuredBuffer<float4> gOut : register(u0);
"#;

    let types: &[(&str, &str, &str)] = &[
        ("float16_t", "float16_t(gA)", "(float)r"),
        ("float16_t2", "float16_t2(gA, gB)", "(float)r.x"),
        ("float16_t3", "float16_t3(gA, gB, 1u)", "(float)r.z"),
        ("float16_t4", "float16_t4(gA, gB, 1u, 2u)", "(float)r.w"),
        ("int16_t", "int16_t(gA)", "(float)r"),
        ("int16_t2", "int16_t2(gA, gB)", "(float)r.y"),
        ("int16_t3", "int16_t3(gA, gB, 1)", "(float)r.z"),
        ("int16_t4", "int16_t4(gA, gB, 1, 2)", "(float)r.w"),
        ("uint16_t", "uint16_t(gA)", "(float)r"),
        ("uint16_t2", "uint16_t2(gA, gB)", "(float)r.x"),
        ("uint16_t3", "uint16_t3(gA, gB, 1u)", "(float)r.y"),
        ("uint16_t4", "uint16_t4(gA, gB, 1u, 2u)", "(float)r.w"),
        ("int64_t", "int64_t(gA)", "(float)(r & 255l)"),
        ("int64_t2", "int64_t2(gA, gB)", "(float)(r.x & 255l)"),
        ("int64_t3", "int64_t3(gA, gB, 1l)", "(float)(r.z & 255l)"),
        (
            "int64_t4",
            "int64_t4(gA, gB, 1l, 2l)",
            "(float)(r.w & 255l)",
        ),
        ("uint64_t", "uint64_t(gA)", "(float)(r & 255ul)"),
        ("uint64_t2", "uint64_t2(gA, gB)", "(float)(r.y & 255ul)"),
        (
            "uint64_t3",
            "uint64_t3(gA, gB, 1ul)",
            "(float)(r.z & 255ul)",
        ),
        (
            "uint64_t4",
            "uint64_t4(gA, gB, 1ul, 2ul)",
            "(float)(r.w & 255ul)",
        ),
        ("double", "double(gA)", "(float)r"),
        ("double2", "double2(gA, gB)", "(float)r.x"),
        ("double3", "double3(gA, gB, 1.0)", "(float)r.z"),
        ("double4", "double4(gA, gB, 1.0, 2.0)", "(float)r.w"),
    ];

    let ops = [
        "WaveReadLaneAt(v, gLane)",
        "WaveReadLaneFirst(v)",
        "QuadReadAcrossX(v)",
        "QuadReadAcrossY(v)",
        "QuadReadAcrossDiagonal(v)",
        "QuadReadLaneAt(v, gLane & 3u)",
    ];

    for target in stages {
        for case_i in 0..cases_per_stage {
            let (ty, init, ext) = types[rng.pick(types.len())];
            let op_expr = ops[rng.pick(ops.len())];
            let cfg_mode = rng.pick(4);
            let k = (1 + rng.pick(7)) as u32;
            let body = match cfg_mode {
                0 => format!(
                    "    {ty} v = {init};\n    {ty} r = {op_expr};\n    outv = float4({ext}, gV.y, (float){k}, 1.0);"
                ),
                1 => format!(
                    "    {ty} v = {init};\n    {ty} r = v;\n    if ((gA & {k}u) != 0u) {{\n        r = {op_expr};\n    }} else {{\n        r = WaveReadLaneFirst(v);\n    }}\n    outv = float4({ext}, gV.x, gV.z, 1.0);"
                ),
                2 => format!(
                    "    {ty} v = {init};\n    {ty} r = v;\n    switch (gB & 3u) {{\n        case 0u: r = WaveReadLaneFirst(v); break;\n        case 1u: r = QuadReadAcrossX(v); break;\n        case 2u: r = QuadReadAcrossY(v); break;\n        default: r = {op_expr}; break;\n    }}\n    outv = float4({ext}, (float){k}, gV.w, 1.0);"
                ),
                _ => format!(
                    "    {ty} v = {init};\n    {ty} r = v;\n    [loop] for (uint i = 0u; i < 3u; ++i) {{\n        r = {op_expr};\n    }}\n    outv = float4({ext}, gV.y, gV.w, 1.0);"
                ),
            };
            let (entry, src) = wrap_stage(target, decls, &body);
            let label = format!("e485_fuzz_{target}_{case_i}");
            let _ = compile_and_check_opt(&src, entry, target, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
