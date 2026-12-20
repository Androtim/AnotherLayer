//! Entry #446 integration tests:
//! 1. Binary DXIL SM 6.5/6.6 inline RayQuery container hardening across `cs_6_5`, `ps_6_5`, and
//!    `ms_6_5`, covering `allocateRayQuery`, `rayQuery_TraceRayInline`, `rayQuery_Proceed`,
//!    `rayQuery_CommittedStatus`, `rayQuery_CandidateType`, `rayQuery_CommittedRayT`,
//!    `rayQuery_CommittedTriangleBarycentrics`, `rayQuery_CommitNonOpaqueTriangleHit`,
//!    `rayQuery_Abort`, `rayQuery_WorldRayOrigin`, `rayQuery_WorldRayDirection`,
//!    `rayQuery_CommittedInstanceID`, `rayQuery_CommittedPrimitiveIndex`, and
//!    `rayQuery_CommittedGeometryIndex` with parity against HLSL source lowering.
//! 2. HLSL `Texture2DMS` / `Texture2DMSArray` `Load(coord, sampleIndex[, offset])` and
//!    `GetDimensions(w, h, [elements,] samples)`, PS `SV_Coverage` (input and output
//!    `SampleMask`), and conservative depth output (`SV_DepthGreaterEqual` -> `DepthGreater`,
//!    `SV_DepthLessEqual` -> `DepthLess`) parity across `sm5_spirv.rs` and `dx12u_spirv.rs`.
//! 3. `spv_opt` soundness checks for `OpRayQuery*KHR`, `OpImageSparseGather`,
//!    `OpImageSparseDrefGather`, 64-bit `OpAtomic*`, `SampleMask`, `DepthGreater`/`DepthLess`
//!    execution modes, and `WaveMultiPrefix*` loops.
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`
//!    (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;

// SPIR-V 1.5 constants
const OP_CAPABILITY: u16 = 17;
const OP_EXTENSION: u16 = 10;
const OP_EXECUTION_MODE: u16 = 16;
const OP_TYPE_VOID: u16 = 19;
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
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_BITWISE_AND: u16 = 199;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_LABEL: u16 = 248;
const OP_LOOP_MERGE: u16 = 246;
const OP_RETURN: u16 = 253;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
const OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR: u16 = 6029;
const OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR: u16 = 6030;
const OP_ENTRY_POINT: u16 = 15;
const OP_MEMORY_MODEL: u16 = 14;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_MESH_SHADING_EXT: u32 = 5283;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_BINDING: u32 = 33;
const DEC_OFFSET: u32 = 35;

const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_STORAGE_BUFFER: u32 = 12;

const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x08;
const IMAGE_OPERAND_SAMPLE: u32 = 0x40;

// LLVM 3.7 bitcode constants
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
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_STORE_OUTPUT: u64 = 5;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_SET_MESH_OUTPUT_COUNTS: u64 = 168;
const DXOP_EMIT_INDICES: u64 = 169;
const DXOP_ALLOCATE_RAY_QUERY: u64 = 178;
const DXOP_RAY_QUERY_TRACE_RAY_INLINE: u64 = 179;
const DXOP_RAY_QUERY_PROCEED: u64 = 180;
const DXOP_RAY_QUERY_ABORT: u64 = 181;
const DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT: u64 = 182;
const DXOP_RAY_QUERY_COMMITTED_STATUS: u64 = 184;
const DXOP_RAY_QUERY_CANDIDATE_TYPE: u64 = 185;
const DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS: u64 = 194;
const DXOP_RAY_QUERY_WORLD_RAY_ORIGIN: u64 = 196;
const DXOP_RAY_QUERY_WORLD_RAY_DIRECTION: u64 = 197;
const DXOP_RAY_QUERY_COMMITTED_RAY_T: u64 = 200;
const DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID: u64 = 208;
const DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX: u64 = 209;
const DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX: u64 = 210;
const DXOP_RAW_BUFFER_STORE: u64 = 140;

fn spirv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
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

fn has_cap(words: &[u32], cap: u32) -> bool {
    spirv_insts(words)
        .into_iter()
        .any(|(op, ops)| op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_ext(words: &[u32], name: &str) -> bool {
    spirv_insts(words).into_iter().any(|(op, ops)| {
        if op != OP_EXTENSION {
            return false;
        }
        let mut bytes = Vec::with_capacity(ops.len() * 4);
        for &w in ops {
            for b in w.to_le_bytes() {
                if b == 0 {
                    return bytes == name.as_bytes();
                }
                bytes.push(b);
            }
        }
        bytes == name.as_bytes()
    })
}

fn has_op(words: &[u32], target: u16) -> bool {
    spirv_insts(words).into_iter().any(|(op, _)| op == target)
}

fn has_exec_mode(words: &[u32], mode: u32) -> bool {
    spirv_insts(words)
        .into_iter()
        .any(|(op, ops)| op == OP_EXECUTION_MODE && ops.get(1) == Some(&mode))
}

fn has_builtin_var(words: &[u32], builtin: u32, storage_class: u32) -> bool {
    let insts = spirv_insts(words);
    let matching_ids: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) && ops.get(2) == Some(&builtin)
        })
        .filter_map(|(_, ops)| ops.first().copied())
        .collect();
    insts.iter().any(|(op, ops)| {
        *op == OP_VARIABLE
            && ops.get(2) == Some(&storage_class)
            && ops.get(1).is_some_and(|id| matching_ids.contains(id))
    })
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

fn compile_validate_opt(src: &str, entry: &str, target: &str, label: &str) -> CompiledHlslSpirv {
    let out = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}) compile failed: {e}"));
    validate_spirv(&out.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}) pre-opt validate failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(out.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) opt1 failed: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("{label} ({target}) post-opt validate failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) opt2 failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{label} ({target}) double-opt validate failed: {e}"));
    assert_eq!(opt1, opt2, "{label} ({target}) opt not idempotent");
    out
}

fn compile_dxil_validate_opt(dxbc: &[u8], label: &str) -> Vec<u32> {
    let (compiled, _) = compile_dxil_to_spirv(
        dxbc,
        label,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .unwrap_or_else(|e| panic!("{label} DXIL compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} DXIL pre-opt validate failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} DXIL opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{label} DXIL post-opt validate failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} DXIL opt2 failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{label} DXIL double-opt validate failed: {e}"));
    assert_eq!(opt1, opt2, "{label} DXIL opt not idempotent");
    opt1
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_w: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev_w, code, &ops);
}

fn rel(cur: usize, target: usize) -> u64 {
    (cur - target) as u64
}

fn emit_call(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    has_ret: bool,
    callee: usize,
    args: &[usize],
) -> usize {
    let mut ops = vec![0u64, 0, rel(*cur, callee)];
    for &a in args {
        ops.push(rel(*cur, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    let id = *cur;
    if has_ret {
        *cur += 1;
    }
    id
}

fn emit_vst(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
}

fn build_sig_chunk(elems: &[(&str, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    let count = elems.len() as u32;
    let header_len = 8 + elems.len() * 24;
    let mut chunk = vec![0u8; header_len];
    chunk[0..4].copy_from_slice(&count.to_le_bytes());
    chunk[4..8].copy_from_slice(&8u32.to_le_bytes());
    for (idx, &(sem, sem_idx, sysval, comp_ty, mask, rw_mask)) in elems.iter().enumerate() {
        let name_off = chunk.len() as u32;
        chunk.extend_from_slice(sem.as_bytes());
        chunk.push(0);
        let base = 8 + idx * 24;
        chunk[base..base + 4].copy_from_slice(&name_off.to_le_bytes());
        chunk[base + 4..base + 8].copy_from_slice(&sem_idx.to_le_bytes());
        chunk[base + 8..base + 12].copy_from_slice(&sysval.to_le_bytes());
        chunk[base + 12..base + 16].copy_from_slice(&comp_ty.to_le_bytes());
        chunk[base + 16..base + 20].copy_from_slice(&(idx as u32).to_le_bytes());
        chunk[base + 20] = mask;
        chunk[base + 21] = rw_mask;
    }
    while chunk.len() % 4 != 0 {
        chunk.push(0);
    }
    chunk
}

/// Builds a binary DXIL SM 6.5 container (`cs_6_5`, `ps_6_5`, or `ms_6_5`) exercising all 14
/// requested inline RayQuery intrinsics across a multi-block `while (q.Proceed())` loop with
/// `CandidateType` branching, `CommitNonOpaqueTriangleHit`, and `Abort`.
fn build_dxil_rayquery_container(stage: DxbcProgramStage) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..18)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[19]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 2, 2, 4]); // 7: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 8: allocateRayQuery(op, flags) -> i32
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 2, 5, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
    ); // 9: traceRayInline
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 2]); // 10: proceed(op, rq) -> i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2]); // 11: void(op, rq) (abort/commit)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 12: i32(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2]); // 13: f32(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 3]); // 14: f32(op, rq, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 3, 2]); // 15: rawBufferStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 16: storeOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 17: setMeshOutputCounts
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 18: emitIndices
    w.end_subblock(4, tb);

    // Module functions (value IDs 0..=14)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: allocateRayQuery
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3: rayQuery_TraceRayInline
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: rayQuery_Proceed
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 5: rayQuery_Abort
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 6: rayQuery_CommitNonOpaqueTriangleHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 7: rayQuery status/index i32(op, rq)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 8: rayQuery_CommittedRayT
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 9: rayQuery vec comp f32(op, rq, i8)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 10: rawBufferStore
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 11: storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 12: setMeshOutputCounts
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 13: emitIndices
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 14: storeVertexOutput.f32 (same sig as 16)

    // StoreVertexOutput actually takes (op, sigId, row, col, val, vtxIdx) -> reuse extra fn only for ms
    let fn_store_vtx = 14usize;
    let _ = fn_store_vtx;

    //Wait: give storeVertexOutput its exact 6-arg signature by keeping VST simple and using separate fn only when needed.
    let vst_entries: Vec<(u64, &str)> = vec![
        (0, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.allocateRayQuery"),
        (3, "dx.op.rayQuery_TraceRayInline"),
        (4, "dx.op.rayQuery_Proceed"),
        (5, "dx.op.rayQuery_Abort"),
        (6, "dx.op.rayQuery_CommitNonOpaqueTriangleHit"),
        (7, "dx.op.rayQuery_CommittedStatus"),
        (8, "dx.op.rayQuery_CommittedRayT"),
        (9, "dx.op.rayQuery_CommittedTriangleBarycentrics"),
        (10, "dx.op.rawBufferStore"),
        (11, "dx.op.storeOutput.f32"),
        (12, "dx.op.setMeshOutputCounts"),
        (13, "dx.op.emitIndices"),
        (14, "dx.op.storeVertexOutput.f32"),
    ];
    emit_vst(&mut w, &vst_entries);

    // Module constants (IDs 15..=25)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_m_6 = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 15: 6
    let c_m_5 = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 16: 5
    let c_m_0 = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 17: 0
    let c_m_1 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 18: 1
    let c_m_2 = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 19: 2
    let c_m_3 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 20: 3
    let c_m_4 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 21: 4
    let c_m_9 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 22: 9 (kDxilMSStateTag)
    let c_m_11 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 23: 11 (RawBuffer)
    let c_m_16 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 24: 16 (RTAccelerationStructure)
    let c_m_32 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 25: 32
    w.end_subblock(4, mcb);

    // Metadata
    let stage_str = match stage {
        DxbcProgramStage::Compute => "cs",
        DxbcProgramStage::Pixel => "ps",
        DxbcProgramStage::Mesh => "ms",
        _ => unreachable!(),
    };
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md_idx = 1usize; // 1-based metadata refs
    let push_md = |w: &mut BitcodeWriter, md_idx: &mut usize, code: u32, ops: &[u64]| -> usize {
        w.write_unabbrev(4, code, ops);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let push_md_str = |w: &mut BitcodeWriter, md_idx: &mut usize, s: &str| -> usize {
        write_str_rec(w, 4, METADATA_STRING, s);
        let id = *md_idx;
        *md_idx += 1;
        id
    };

    let md_stage = push_md_str(&mut w, &mut md_idx, stage_str);
    let md_6 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_6 as u64]);
    let md_5 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_5 as u64]);
    let md_sm = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_stage as u64, md_6 as u64, md_5 as u64],
    );

    // !dx.resources: SRV t0 = RTAccelerationStructure (shape 16), UAV u0 = RWByteAddressBuffer (shape 11)
    let md_0 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_0 as u64]);
    let md_1 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_1 as u64]);
    let md_2 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_2 as u64]);
    let md_3 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_3 as u64]);
    let md_4 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_4 as u64]);
    let md_9 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_9 as u64]);
    let md_11 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_11 as u64]);
    let md_16 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_16 as u64]);
    let md_32 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_m_32 as u64]);

    let md_srv_t0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_16 as u64,
        ],
    );
    let md_srvs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_srv_t0 as u64]);
    let md_uav_u0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_11 as u64,
        ],
    );
    let md_uavs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_uav_u0 as u64]);
    let md_res = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_srvs as u64, md_uavs as u64, 0, 0],
    );

    let md_main_name = push_md_str(&mut w, &mut md_idx, "main");
    let md_main_fn = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[6, 0]);

    // Entry point props
    let md_props = match stage {
        DxbcProgramStage::Compute => {
            let md_nt = push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[md_32 as u64, md_1 as u64, md_1 as u64],
            );
            push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[md_4 as u64, md_nt as u64],
            )
        }
        DxbcProgramStage::Mesh => {
            let md_nt = push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[md_32 as u64, md_1 as u64, md_1 as u64],
            );
            // !{!{32, 1, 1}, maxVerts=3, maxPrims=1, outTopo=2(tri), payloadBytes=0}
            let md_ms = push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[
                    md_nt as u64,
                    md_3 as u64,
                    md_1 as u64,
                    md_2 as u64,
                    md_0 as u64,
                ],
            );
            push_md(
                &mut w,
                &mut md_idx,
                METADATA_NODE,
                &[md_9 as u64, md_ms as u64],
            )
        }
        DxbcProgramStage::Pixel => 0,
        _ => unreachable!(),
    };

    // Signature metadata for PS/MS so output SV_Target0 / SV_Position exist cleanly.
    let md_sigs = if matches!(stage, DxbcProgramStage::Pixel | DxbcProgramStage::Mesh) {
        let md_sem = push_md_str(
            &mut w,
            &mut md_idx,
            if stage == DxbcProgramStage::Mesh {
                "SV_Position"
            } else {
                "SV_Target"
            },
        );
        let md_row_list = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_0 as u64]);
        let md_kind = if stage == DxbcProgramStage::Mesh {
            md_3 // Position = 3
        } else {
            md_16 // Target = 16
        };
        let md_sig_elem = push_md(
            &mut w,
            &mut md_idx,
            METADATA_NODE,
            &[
                md_0 as u64,
                md_sem as u64,
                md_9 as u64, // f32 component type
                md_kind as u64,
                md_row_list as u64,
                md_0 as u64,
                md_1 as u64,
                md_4 as u64,
                md_0 as u64,
                md_0 as u64,
                0,
            ],
        );
        let md_osgn = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_sig_elem as u64]);
        push_md(&mut w, &mut md_idx, METADATA_NODE, &[0, md_osgn as u64, 0])
    } else {
        0
    };

    let md_ep = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_main_fn as u64,
            md_main_name as u64,
            md_sigs as u64,
            md_res as u64,
            md_props as u64,
        ],
    );

    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[(md_sm - 1) as u64]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[(md_res - 1) as u64]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[(md_ep - 1) as u64]);
    w.end_subblock(4, mdb);

    // Function body with 5 blocks:
    // bb0 (entry): create handles, allocateRayQuery, traceRayInline -> br bb1
    // bb1 (loop header): p = proceed(rq) -> br p ? bb2 : bb4
    // bb2 (loop body): c = candidateType(rq) -> br (c == 0) ? bb3 : bb_abort
    // bb3 (commit): commitNonOpaqueTriangleHit(rq) -> br bb1
    // Wait: let's do 6 blocks so Abort is also in its own conditional block!
    // bb0 -> bb1
    // bb1 (proceed): br p ? bb2 : bb5
    // bb2 (candidate check): br (cand == 0) ? bb3 : bb4
    // bb3 (commit): commitNonOpaqueTriangleHit -> br bb1
    // bb4 (abort): abort -> br bb1
    // bb5 (after loop): query committed status, rayT, barycentrics, worldRayOrigin/Dir,
    //                   committedInstanceID, committedPrimitiveIndex, committedGeometryIndex,
    //                   store results and return.
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[6]);

    // Function-local constants (starting at value ID 26)
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let mut next_c = 26usize;
    let mut push_i32 = |w: &mut BitcodeWriter, v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = next_c;
        next_c += 1;
        id
    };
    let c_op_ch = push_i32(&mut w, DXOP_CREATE_HANDLE as i64);
    let c_op_alloc = push_i32(&mut w, DXOP_ALLOCATE_RAY_QUERY as i64);
    let c_op_trace = push_i32(&mut w, DXOP_RAY_QUERY_TRACE_RAY_INLINE as i64);
    let c_op_proc = push_i32(&mut w, DXOP_RAY_QUERY_PROCEED as i64);
    let c_op_abort = push_i32(&mut w, DXOP_RAY_QUERY_ABORT as i64);
    let c_op_commit = push_i32(&mut w, DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT as i64);
    let c_op_status = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_STATUS as i64);
    let c_op_cand = push_i32(&mut w, DXOP_RAY_QUERY_CANDIDATE_TYPE as i64);
    let c_op_bary = push_i32(
        &mut w,
        DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS as i64,
    );
    let c_op_wro = push_i32(&mut w, DXOP_RAY_QUERY_WORLD_RAY_ORIGIN as i64);
    let c_op_wrd = push_i32(&mut w, DXOP_RAY_QUERY_WORLD_RAY_DIRECTION as i64);
    let c_op_rayt = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_RAY_T as i64);
    let c_op_iid = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID as i64);
    let c_op_geo = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX as i64);
    let c_op_prim = push_i32(&mut w, DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX as i64);
    let c_op_rbs = push_i32(&mut w, DXOP_RAW_BUFFER_STORE as i64);
    let c_op_sout = push_i32(&mut w, DXOP_STORE_OUTPUT as i64);
    let c_op_ms_cnt = push_i32(&mut w, DXOP_SET_MESH_OUTPUT_COUNTS as i64);
    let c_op_ms_idx = push_i32(&mut w, DXOP_EMIT_INDICES as i64);
    let c_0 = push_i32(&mut w, 0);
    let c_1 = push_i32(&mut w, 1);
    let c_2 = push_i32(&mut w, 2);
    let c_3 = push_i32(&mut w, 3);
    let c_4 = push_i32(&mut w, 4);
    let c_16 = push_i32(&mut w, 16);
    let c_ff = push_i32(&mut w, 0xFF);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_i8_0 = push_i32(&mut w, 0);
    let c_i8_1 = push_i32(&mut w, 1);
    let c_i8_2 = push_i32(&mut w, 2);
    let c_i8_15 = push_i32(&mut w, 15);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let c_b0 = push_i32(&mut w, 0);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let c_f0 = next_c;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);
    next_c += 1;
    let c_f1 = next_c;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    next_c += 1;
    w.end_subblock(4, fcb);

    let mut cur = next_c;

    // bb0: handles + allocateRayQuery + traceRayInline
    let h_tlas = emit_call(&mut w, &mut cur, true, 1, &[c_op_ch, c_0, c_0, c_0, c_b0]);
    let h_uav = emit_call(&mut w, &mut cur, true, 1, &[c_op_ch, c_1, c_0, c_0, c_b0]);
    let rq = emit_call(&mut w, &mut cur, true, 2, &[c_op_alloc, c_0]);
    emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            c_op_trace, rq, h_tlas, c_0, c_ff, c_f0, c_f0, c_f0, c_f0, c_f0, c_f0, c_f1, c_f1,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1]);

    // bb1: loop header (Proceed)
    let proceeded = emit_call(&mut w, &mut cur, true, 4, &[c_op_proc, rq]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[2, 5, rel(cur, proceeded)]);

    // bb2: CandidateType check
    let cand = emit_call(&mut w, &mut cur, true, 7, &[c_op_cand, rq]);
    let is_tri = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, cand), rel(cur, c_0), 32]); // ICMP_EQ
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3, 4, rel(cur, is_tri)]);

    // bb3: CommitNonOpaqueTriangleHit
    emit_call(&mut w, &mut cur, false, 6, &[c_op_commit, rq]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1]);

    // bb4: Abort
    emit_call(&mut w, &mut cur, false, 5, &[c_op_abort, rq]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1]);

    // bb5: committed queries + outputs
    let status = emit_call(&mut w, &mut cur, true, 7, &[c_op_status, rq]);
    let ray_t = emit_call(&mut w, &mut cur, true, 8, &[c_op_rayt, rq]);
    let bary_x = emit_call(&mut w, &mut cur, true, 9, &[c_op_bary, rq, c_i8_0]);
    let bary_y = emit_call(&mut w, &mut cur, true, 9, &[c_op_bary, rq, c_i8_1]);
    let wro_x = emit_call(&mut w, &mut cur, true, 9, &[c_op_wro, rq, c_i8_0]);
    let wro_y = emit_call(&mut w, &mut cur, true, 9, &[c_op_wro, rq, c_i8_1]);
    let wrd_z = emit_call(&mut w, &mut cur, true, 9, &[c_op_wrd, rq, c_i8_2]);
    let inst_id = emit_call(&mut w, &mut cur, true, 7, &[c_op_iid, rq]);
    let geom_idx = emit_call(&mut w, &mut cur, true, 7, &[c_op_geo, rq]);
    let prim_idx = emit_call(&mut w, &mut cur, true, 7, &[c_op_prim, rq]);

    let sum_id0 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, status), rel(cur, inst_id), 0], // add
    );
    cur += 1;
    let sum_id1 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, geom_idx), rel(cur, prim_idx), 0], // add
    );
    cur += 1;
    let sum_f0 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, ray_t), rel(cur, bary_x), 0], // fadd
    );
    cur += 1;
    let sum_f1 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, bary_y), rel(cur, wro_x), 0], // fadd
    );
    cur += 1;
    let sum_f2 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, wro_y), rel(cur, wrd_z), 0], // fadd
    );
    cur += 1;
    let sum_f = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, sum_f0), rel(cur, sum_f1), 0], // fadd
    );
    cur += 1;
    let final_f = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, sum_f), rel(cur, sum_f2), 0], // fadd
    );
    cur += 1;

    emit_call(
        &mut w,
        &mut cur,
        false,
        10,
        &[
            c_op_rbs, h_uav, c_0, c_0, sum_id0, sum_id1, c_0, c_0, c_i8_15, c_4,
        ],
    );
    emit_call(
        &mut w,
        &mut cur,
        false,
        10,
        &[
            c_op_rbs, h_uav, c_16, c_0, final_f, ray_t, bary_x, wrd_z, c_i8_15, c_4,
        ],
    );

    if stage == DxbcProgramStage::Pixel {
        emit_call(
            &mut w,
            &mut cur,
            false,
            11,
            &[c_op_sout, c_0, c_0, c_i8_0, final_f],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            11,
            &[c_op_sout, c_0, c_0, c_i8_1, ray_t],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            11,
            &[c_op_sout, c_0, c_0, c_i8_2, bary_x],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            11,
            &[c_op_sout, c_0, c_0, c_i8_1, c_f1],
        );
    } else if stage == DxbcProgramStage::Mesh {
        emit_call(&mut w, &mut cur, false, 12, &[c_op_ms_cnt, c_3, c_1]);
        emit_call(
            &mut w,
            &mut cur,
            false,
            13,
            &[c_op_ms_idx, c_0, c_0, c_1, c_2],
        );
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(stage, 6, 5, &bitcode);
    match stage {
        DxbcProgramStage::Pixel => {
            let osgn = build_sig_chunk(&[("SV_Target", 0, 64, 3, 0xF, 0x0)]);
            build_dxbc_container(&[(b"OSGN", &osgn), (b"DXIL", &dxil_chunk)])
        }
        DxbcProgramStage::Mesh => {
            let osgn = build_sig_chunk(&[("SV_Position", 0, 1, 3, 0xF, 0x0)]);
            build_dxbc_container(&[(b"OSGN", &osgn), (b"DXIL", &dxil_chunk)])
        }
        _ => build_dxbc_container(&[(b"DXIL", &dxil_chunk)]),
    }
}

#[test]
fn entry446_binary_dxil_rayquery_cs65_ps65_ms65_and_hlsl_parity() {
    let expected_ops = [
        OP_TYPE_RAY_QUERY_KHR,
        OP_TYPE_ACCELERATION_STRUCTURE_KHR,
        OP_RAY_QUERY_INITIALIZE_KHR,
        OP_RAY_QUERY_PROCEED_KHR,
        OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR,
        OP_RAY_QUERY_TERMINATE_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR,
        OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
    ];

    for (stage, label) in [
        (DxbcProgramStage::Compute, "entry446_rq_cs65"),
        (DxbcProgramStage::Pixel, "entry446_rq_ps65"),
        (DxbcProgramStage::Mesh, "entry446_rq_ms65"),
    ] {
        let dxbc = build_dxil_rayquery_container(stage);
        let words = compile_dxil_validate_opt(&dxbc, label);
        assert!(
            has_cap(&words, CAP_RAY_QUERY_KHR),
            "{label}: missing RayQueryKHR cap"
        );
        assert!(
            has_ext(&words, "SPV_KHR_ray_query"),
            "{label}: missing SPV_KHR_ray_query ext"
        );
        if stage == DxbcProgramStage::Mesh {
            assert!(
                has_cap(&words, CAP_MESH_SHADING_EXT),
                "{label}: missing MeshShadingEXT cap"
            );
            assert!(
                has_ext(&words, "SPV_EXT_mesh_shader"),
                "{label}: missing SPV_EXT_mesh_shader ext"
            );
        }
        for op in expected_ops {
            assert!(
                has_op(&words, op),
                "{label}: missing expected RayQuery SPIR-V opcode {op}"
            );
        }
    }

    // Compare against HLSL source lowering (cs_6_5) for core inline RayQuery parity.
    let hlsl_rq = r#"
RaytracingAccelerationStructure g_tlas : register(t0);
RWByteAddressBuffer g_out : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray;
    ray.Origin = float3(float(tid.x), 0.0, 0.0);
    ray.TMin = 0.001;
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMax = 100.0;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_tlas, 0, 0xFF, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            q.CommitNonOpaqueTriangleHit();
        } else {
            q.Abort();
        }
    }
    uint st = q.CommittedStatus();
    uint iid = q.CommittedInstanceID();
    uint pid = q.CommittedPrimitiveIndex();
    uint gid = q.CommittedGeometryIndex();
    float rt = q.CommittedRayT();
    float2 bary = q.CommittedTriangleBarycentrics();
    g_out.Store(0, st ^ iid ^ pid ^ gid);
    g_out.Store(4, asuint(rt + bary.x + bary.y));
}
"#;
    let hlsl_out = compile_validate_opt(hlsl_rq, "main", "cs_6_5", "entry446_hlsl_rq_cs65");
    assert!(has_cap(&hlsl_out.spirv.words, CAP_RAY_QUERY_KHR));
    assert!(has_ext(&hlsl_out.spirv.words, "SPV_KHR_ray_query"));
    for op in [
        OP_TYPE_RAY_QUERY_KHR,
        OP_TYPE_ACCELERATION_STRUCTURE_KHR,
        OP_RAY_QUERY_INITIALIZE_KHR,
        OP_RAY_QUERY_PROCEED_KHR,
        OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR,
        OP_RAY_QUERY_TERMINATE_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
    ] {
        assert!(
            has_op(&hlsl_out.spirv.words, op),
            "HLSL cs_6_5 RayQuery missing opcode {op}"
        );
    }
}

#[test]
fn entry446_msaa_load_getdims_coverage_and_conservative_depth_parity() {
    let cs_msaa = r#"
Texture2DMS<float4> g_ms : register(t0);
Texture2DMSArray<uint4> g_ms_arr : register(t1);
RWByteAddressBuffer g_out : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w = 0, h = 0, s = 0;
    g_ms.GetDimensions(w, h, s);
    uint aw = 0, ah = 0, elems = 0, asamples = 0;
    g_ms_arr.GetDimensions(aw, ah, elems, asamples);
    float4 c0 = g_ms.Load(int2(tid.x, 1), 0);
    float4 c1 = g_ms.Load(int2(tid.x, 1), 0, int2(1, -1));
    uint4 a0 = g_ms_arr.Load(int3(tid.x, 1, 0), 1);
    uint4 a1 = g_ms_arr.Load(int3(tid.x, 1, 0), 1, int2(-1, 1));
    g_out.Store(0, w + h + s + aw + ah + elems + asamples + a0.x + a1.y);
    g_out.Store(4, asuint(c0.x + c1.y));
}
"#;
    for target in ["cs_5_0", "cs_6_6"] {
        let out = compile_validate_opt(cs_msaa, "main", target, "entry446_msaa_cs");
        let w = &out.spirv.words;
        assert!(has_cap(w, CAP_IMAGE_QUERY), "{target}: missing ImageQuery");
        assert!(
            has_op(w, OP_IMAGE_QUERY_SIZE),
            "{target}: missing OpImageQuerySize"
        );
        assert!(
            has_op(w, OP_IMAGE_QUERY_SAMPLES),
            "{target}: missing OpImageQuerySamples"
        );
        let fetches: Vec<u32> = spirv_insts(w)
            .into_iter()
            .filter(|(op, ops)| *op == OP_IMAGE_FETCH && ops.len() >= 5)
            .map(|(_, ops)| ops[4])
            .collect();
        assert!(
            fetches.contains(&IMAGE_OPERAND_SAMPLE),
            "{target}: expected plain MSAA sample fetch, got {fetches:?}"
        );
        assert!(
            fetches.contains(&(IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_SAMPLE)),
            "{target}: expected const-offset MSAA sample fetch, got {fetches:?}"
        );
    }

    let ms_msaa = r#"
Texture2DMS<float4> g_ms : register(t0);
Texture2DMSArray<uint4> g_ms_arr : register(t1);
struct VertOut { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VertOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    uint w = 0, h = 0, s = 0;
    g_ms.GetDimensions(w, h, s);
    uint aw = 0, ah = 0, elems = 0, asamples = 0;
    g_ms_arr.GetDimensions(aw, ah, elems, asamples);
    float4 c0 = g_ms.Load(int2(0, 0), 0);
    float4 c1 = g_ms.Load(int2(0, 0), 0, int2(1, -1));
    uint4 a0 = g_ms_arr.Load(int3(0, 0, 0), 1);
    uint4 a1 = g_ms_arr.Load(int3(0, 0, 0), 1, int2(-1, 1));
    float scale = float(w + h + s + aw + ah + elems + asamples + a0.x + a1.y);
    verts[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    verts[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    verts[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    verts[0].col = c0 + c1 + float4(scale, 0.0, 0.0, 0.0);
    verts[1].col = c0;
    verts[2].col = c1;
    tris[0] = uint3(0, 1, 2);
}
"#;
    let ms_out = compile_validate_opt(ms_msaa, "main", "ms_6_5", "entry446_msaa_ms65");
    assert!(has_cap(&ms_out.spirv.words, CAP_IMAGE_QUERY));
    assert!(has_op(&ms_out.spirv.words, OP_IMAGE_QUERY_SIZE));
    assert!(has_op(&ms_out.spirv.words, OP_IMAGE_QUERY_SAMPLES));
    let ms_fetches: Vec<u32> = spirv_insts(&ms_out.spirv.words)
        .into_iter()
        .filter(|(op, ops)| *op == OP_IMAGE_FETCH && ops.len() >= 5)
        .map(|(_, ops)| ops[4])
        .collect();
    assert!(ms_fetches.contains(&IMAGE_OPERAND_SAMPLE));
    assert!(ms_fetches.contains(&(IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_SAMPLE)));

    // Verify diagnostic parity: wrong GetDimensions arg count and non-constant Load offset rejected.
    let bad_ms_gd = r#"
Texture2DMS<float4> g_ms : register(t0);
struct VertOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VertOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    uint w = 0, h = 0;
    g_ms.GetDimensions(w, h);
    verts[0].pos = float4(0.0, 0.0, 0.0, 1.0);
    verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
    verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
}
"#;
    let gd_err = compile_hlsl_to_spirv(
        bad_ms_gd,
        &HlslCompileOptions {
            source_name: "bad_ms_gd.hlsl",
            entry_point: "main",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("Texture2DMS.GetDimensions with 2 args must fail in ms_6_5");
    assert!(
        gd_err.message.contains("X3013"),
        "expected X3013, got: {}",
        gd_err.message
    );

    let bad_ms_off = r#"
Texture2DMS<float4> g_ms : register(t0);
struct VertOut { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VertOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float4 c = g_ms.Load(int2(0, 0), 0, int2(gtid.x, 0));
    verts[0].pos = float4(0.0, 0.0, 0.0, 1.0);
    verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
    verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
    verts[0].col = c;
    verts[1].col = c;
    verts[2].col = c;
    tris[0] = uint3(0, 1, 2);
}
"#;
    let off_err = compile_hlsl_to_spirv(
        bad_ms_off,
        &HlslCompileOptions {
            source_name: "bad_ms_off.hlsl",
            entry_point: "main",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("Texture2DMS.Load non-constant offset must fail in ms_6_5");
    assert!(
        off_err.message.contains("X3017"),
        "expected X3017, got: {}",
        off_err.message
    );

    // PS SV_Coverage (input and output) + SV_DepthGreaterEqual / SV_DepthLessEqual
    let ps_cov_ge = r#"
struct PsOut {
    float4 col : SV_Target0;
    uint cov : SV_Coverage;
    float depth : SV_DepthGreaterEqual;
};
PsOut main(float4 pos : SV_Position, uint in_cov : SV_Coverage) {
    PsOut o;
    o.col = float4(pos.x, pos.y, 0.0, 1.0);
    o.cov = in_cov & 0x3u;
    o.depth = clamp(pos.z + 0.05, 0.0, 1.0);
    return o;
}
"#;
    let ps_cov_le = r#"
struct PsOut {
    float4 col : SV_Target0;
    uint cov : SV_Coverage;
    float depth : SV_DepthLessEqual;
};
PsOut main(float4 pos : SV_Position, uint in_cov : SV_Coverage) {
    PsOut o;
    o.col = float4(pos.x, pos.y, 0.0, 1.0);
    o.cov = in_cov & 0x5u;
    o.depth = clamp(pos.z - 0.05, 0.0, 1.0);
    return o;
}
"#;
    for target in ["ps_5_0", "ps_6_5", "ps_6_6"] {
        let out_ge = compile_validate_opt(ps_cov_ge, "main", target, "entry446_ps_cov_ge");
        let w_ge = &out_ge.spirv.words;
        assert!(
            has_builtin_var(w_ge, BUILTIN_SAMPLE_MASK, SC_INPUT),
            "{target}: missing input SampleMask"
        );
        assert!(
            has_builtin_var(w_ge, BUILTIN_SAMPLE_MASK, SC_OUTPUT),
            "{target}: missing output SampleMask"
        );
        assert!(
            has_exec_mode(w_ge, EXEC_MODE_DEPTH_REPLACING),
            "{target}: missing DepthReplacing"
        );
        assert!(
            has_exec_mode(w_ge, EXEC_MODE_DEPTH_GREATER),
            "{target}: missing DepthGreater"
        );
        assert!(
            !has_exec_mode(w_ge, EXEC_MODE_DEPTH_LESS),
            "{target}: unexpected DepthLess"
        );

        let out_le = compile_validate_opt(ps_cov_le, "main", target, "entry446_ps_cov_le");
        let w_le = &out_le.spirv.words;
        assert!(
            has_builtin_var(w_le, BUILTIN_SAMPLE_MASK, SC_INPUT),
            "{target}: missing input SampleMask"
        );
        assert!(
            has_builtin_var(w_le, BUILTIN_SAMPLE_MASK, SC_OUTPUT),
            "{target}: missing output SampleMask"
        );
        assert!(
            has_exec_mode(w_le, EXEC_MODE_DEPTH_REPLACING),
            "{target}: missing DepthReplacing"
        );
        assert!(
            has_exec_mode(w_le, EXEC_MODE_DEPTH_LESS),
            "{target}: missing DepthLess"
        );
        assert!(
            !has_exec_mode(w_le, EXEC_MODE_DEPTH_GREATER),
            "{target}: unexpected DepthGreater"
        );
    }

    // [earlydepthstencil] must reject SV_DepthGreaterEqual / SV_DepthLessEqual with X3692.
    let bad_eds = r#"
[earlydepthstencil]
float main(float4 pos : SV_Position) : SV_DepthGreaterEqual {
    return pos.z;
}
"#;
    let eds_err = compile_hlsl_to_spirv(
        bad_eds,
        &HlslCompileOptions {
            source_name: "bad_eds.hlsl",
            entry_point: "main",
            target: "ps_6_6",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("[earlydepthstencil] with SV_DepthGreaterEqual must fail");
    assert!(
        eds_err.message.contains("X3692"),
        "expected X3692, got: {}",
        eds_err.message
    );
}

struct SpvMini {
    next_id: u32,
    words: Vec<u32>,
}

impl SpvMini {
    fn new() -> Self {
        Self {
            next_id: 1,
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, op: u16, ops: &[u32]) {
        let wc = (ops.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(op));
        self.words.extend_from_slice(ops);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

#[test]
fn entry446_spv_opt_soundness_sparse_atomic64_samplemask_depth_wmp() {
    // 1. Unused OpImageSparseGather & OpImageSparseDrefGather and 64-bit OpAtomic* must survive DCE/GVN.
    {
        let mut s = SpvMini::new();
        let t_void = s.alloc();
        let t_u32 = s.alloc();
        let t_u64 = s.alloc();
        let t_f32 = s.alloc();
        let t_v2f32 = s.alloc();
        let t_v4f32 = s.alloc();
        let t_img = s.alloc();
        let t_samp = s.alloc();
        let t_si = s.alloc();
        let t_sparse = s.alloc();
        let ptr_img = s.alloc();
        let ptr_samp = s.alloc();
        let t_rta = s.alloc();
        let t_ssbo = s.alloc();
        let ptr_ssbo = s.alloc();
        let ptr_ssbo_u64 = s.alloc();
        let ptr_wg_u64 = s.alloc();
        let t_fn = s.alloc();

        let v_img = s.alloc();
        let v_samp = s.alloc();
        let v_ssbo = s.alloc();
        let v_wg = s.alloc();

        let c_scope_dev = s.alloc();
        let c_scope_wg = s.alloc();
        let c_sem_none = s.alloc();
        let c_u32_0 = s.alloc();
        let c_u64_1 = s.alloc();
        let c_u64_2 = s.alloc();
        let c_f0 = s.alloc();
        let c_uv = s.alloc();
        let main_id = s.alloc();
        let lbl = s.alloc();

        s.emit(OP_CAPABILITY, &[CAP_SHADER]);
        s.emit(OP_CAPABILITY, &[CAP_INT64]);
        s.emit(OP_CAPABILITY, &[CAP_INT64_ATOMICS]);
        s.emit(OP_CAPABILITY, &[CAP_SPARSE_RESIDENCY]);
        s.emit(OP_MEMORY_MODEL, &[0, 1]);
        s.emit(
            OP_ENTRY_POINT,
            &[
                EXEC_MODEL_GL_COMPUTE,
                main_id,
                encode_spv_str("main")[0],
                encode_spv_str("main")[1],
                v_img,
                v_samp,
                v_ssbo,
                v_wg,
            ],
        );
        s.emit(OP_EXECUTION_MODE, &[main_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
        s.emit(OP_DECORATE, &[v_img, DEC_DESCRIPTOR_SET, 0]);
        s.emit(OP_DECORATE, &[v_img, DEC_BINDING, 0]);
        s.emit(OP_DECORATE, &[v_samp, DEC_DESCRIPTOR_SET, 0]);
        s.emit(OP_DECORATE, &[v_samp, DEC_BINDING, 1]);
        s.emit(OP_DECORATE, &[t_rta, DEC_ARRAY_STRIDE, 8]);
        s.emit(OP_DECORATE, &[t_ssbo, DEC_BLOCK]);
        s.emit(OP_MEMBER_DECORATE, &[t_ssbo, 0, DEC_OFFSET, 0]);
        s.emit(OP_DECORATE, &[v_ssbo, DEC_DESCRIPTOR_SET, 0]);
        s.emit(OP_DECORATE, &[v_ssbo, DEC_BINDING, 2]);

        s.emit(OP_TYPE_VOID, &[t_void]);
        s.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
        s.emit(OP_TYPE_INT, &[t_u64, 64, 0]);
        s.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
        s.emit(OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
        s.emit(OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
        s.emit(OP_TYPE_IMAGE, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]);
        s.emit(OP_TYPE_SAMPLER, &[t_samp]);
        s.emit(OP_TYPE_SAMPLED_IMAGE, &[t_si, t_img]);
        s.emit(OP_TYPE_STRUCT, &[t_sparse, t_u32, t_v4f32]);
        s.emit(OP_TYPE_POINTER, &[ptr_img, SC_UNIFORM_CONSTANT, t_img]);
        s.emit(OP_TYPE_POINTER, &[ptr_samp, SC_UNIFORM_CONSTANT, t_samp]);
        s.emit(OP_TYPE_RUNTIME_ARRAY, &[t_rta, t_u64]);
        s.emit(OP_TYPE_STRUCT, &[t_ssbo, t_rta]);
        s.emit(OP_TYPE_POINTER, &[ptr_ssbo, SC_STORAGE_BUFFER, t_ssbo]);
        s.emit(OP_TYPE_POINTER, &[ptr_ssbo_u64, SC_STORAGE_BUFFER, t_u64]);
        s.emit(OP_TYPE_POINTER, &[ptr_wg_u64, SC_WORKGROUP, t_u64]);
        s.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);

        s.emit(OP_CONSTANT, &[t_u32, c_scope_dev, 1]);
        s.emit(OP_CONSTANT, &[t_u32, c_scope_wg, 2]);
        s.emit(OP_CONSTANT, &[t_u32, c_sem_none, 0]);
        s.emit(OP_CONSTANT, &[t_u32, c_u32_0, 0]);
        s.emit(OP_CONSTANT, &[t_u64, c_u64_1, 1, 0]);
        s.emit(OP_CONSTANT, &[t_u64, c_u64_2, 2, 0]);
        s.emit(OP_CONSTANT, &[t_f32, c_f0, 0]);
        s.emit(OP_CONSTANT_COMPOSITE, &[t_v2f32, c_uv, c_f0, c_f0]);

        s.emit(OP_VARIABLE, &[ptr_img, v_img, SC_UNIFORM_CONSTANT]);
        s.emit(OP_VARIABLE, &[ptr_samp, v_samp, SC_UNIFORM_CONSTANT]);
        s.emit(OP_VARIABLE, &[ptr_ssbo, v_ssbo, SC_STORAGE_BUFFER]);
        s.emit(OP_VARIABLE, &[ptr_wg_u64, v_wg, SC_WORKGROUP]);

        s.emit(OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
        s.emit(OP_LABEL, &[lbl]);
        let img_v = s.alloc();
        let samp_v = s.alloc();
        let si_v = s.alloc();
        s.emit(OP_LOAD, &[t_img, img_v, v_img]);
        s.emit(OP_LOAD, &[t_samp, samp_v, v_samp]);
        s.emit(OP_SAMPLED_IMAGE, &[t_si, si_v, img_v, samp_v]);

        let sp_g = s.alloc();
        let sp_dg = s.alloc();
        s.emit(
            OP_IMAGE_SPARSE_GATHER,
            &[t_sparse, sp_g, si_v, c_uv, c_u32_0],
        );
        s.emit(
            OP_IMAGE_SPARSE_DREF_GATHER,
            &[t_sparse, sp_dg, si_v, c_uv, c_f0],
        );

        let p_ssbo = s.alloc();
        s.emit(
            OP_ACCESS_CHAIN,
            &[ptr_ssbo_u64, p_ssbo, v_ssbo, c_u32_0, c_u32_0],
        );
        let a_add = s.alloc();
        let a_min = s.alloc();
        let a_max = s.alloc();
        let a_cas = s.alloc();
        s.emit(
            OP_ATOMIC_I_ADD,
            &[t_u64, a_add, p_ssbo, c_scope_dev, c_sem_none, c_u64_1],
        );
        s.emit(
            OP_ATOMIC_U_MIN,
            &[t_u64, a_min, v_wg, c_scope_wg, c_sem_none, c_u64_1],
        );
        s.emit(
            OP_ATOMIC_U_MAX,
            &[t_u64, a_max, v_wg, c_scope_wg, c_sem_none, c_u64_2],
        );
        s.emit(
            OP_ATOMIC_COMPARE_EXCHANGE,
            &[
                t_u64,
                a_cas,
                p_ssbo,
                c_scope_dev,
                c_sem_none,
                c_sem_none,
                c_u64_2,
                c_u64_1,
            ],
        );
        s.emit(OP_RETURN, &[]);
        s.emit(OP_FUNCTION_END, &[]);

        let words = s.finish();
        validate_spirv(&words).expect("pre-opt sparse+atomic64 SPIR-V");
        let (opt1, _) = optimize_spirv_with_stats(words).expect("opt1 sparse+atomic64");
        validate_spirv(&opt1).expect("post-opt sparse+atomic64 SPIR-V");
        let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("opt2 sparse+atomic64");
        assert_eq!(opt1, opt2, "sparse+atomic64 opt not idempotent");

        for op in [
            OP_IMAGE_SPARSE_GATHER,
            OP_IMAGE_SPARSE_DREF_GATHER,
            OP_ATOMIC_I_ADD,
            OP_ATOMIC_U_MIN,
            OP_ATOMIC_U_MAX,
            OP_ATOMIC_COMPARE_EXCHANGE,
        ] {
            assert!(
                has_op(&opt1, op),
                "spv_opt incorrectly eliminated opcode {op}"
            );
        }
    }

    // 2. SampleMask + DepthGreater + DepthLess execution modes survive spv_opt intact.
    for (mode, expected) in [
        (EXEC_MODE_DEPTH_GREATER, EXEC_MODE_DEPTH_GREATER),
        (EXEC_MODE_DEPTH_LESS, EXEC_MODE_DEPTH_LESS),
    ] {
        let mut s = SpvMini::new();
        let t_void = s.alloc();
        let t_u32 = s.alloc();
        let t_f32 = s.alloc();
        let t_arr = s.alloc();
        let ptr_in_arr = s.alloc();
        let ptr_in_u32 = s.alloc();
        let ptr_out_arr = s.alloc();
        let ptr_out_u32 = s.alloc();
        let ptr_out_f32 = s.alloc();
        let t_fn = s.alloc();
        let v_in_sm = s.alloc();
        let v_out_sm = s.alloc();
        let v_out_d = s.alloc();
        let c_1 = s.alloc();
        let c_0 = s.alloc();
        let c_mask = s.alloc();
        let c_d = s.alloc();
        let main_id = s.alloc();
        let lbl = s.alloc();

        s.emit(OP_CAPABILITY, &[CAP_SHADER]);
        s.emit(OP_MEMORY_MODEL, &[0, 1]);
        s.emit(
            OP_ENTRY_POINT,
            &[
                EXEC_MODEL_FRAGMENT,
                main_id,
                encode_spv_str("main")[0],
                encode_spv_str("main")[1],
                v_in_sm,
                v_out_sm,
                v_out_d,
            ],
        );
        s.emit(OP_EXECUTION_MODE, &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
        s.emit(OP_EXECUTION_MODE, &[main_id, EXEC_MODE_DEPTH_REPLACING]);
        s.emit(OP_EXECUTION_MODE, &[main_id, mode]);
        s.emit(OP_DECORATE, &[v_in_sm, DEC_BUILTIN, BUILTIN_SAMPLE_MASK]);
        s.emit(OP_DECORATE, &[v_out_sm, DEC_BUILTIN, BUILTIN_SAMPLE_MASK]);
        s.emit(OP_DECORATE, &[v_out_d, DEC_BUILTIN, BUILTIN_FRAG_DEPTH]);

        s.emit(OP_TYPE_VOID, &[t_void]);
        s.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
        s.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
        s.emit(OP_CONSTANT, &[t_u32, c_1, 1]);
        s.emit(OP_CONSTANT, &[t_u32, c_0, 0]);
        s.emit(OP_CONSTANT, &[t_u32, c_mask, 0x3]);
        s.emit(OP_CONSTANT, &[t_f32, c_d, 0.25f32.to_bits()]);
        s.emit(OP_TYPE_ARRAY, &[t_arr, t_u32, c_1]);
        s.emit(OP_TYPE_POINTER, &[ptr_in_arr, SC_INPUT, t_arr]);
        s.emit(OP_TYPE_POINTER, &[ptr_in_u32, SC_INPUT, t_u32]);
        s.emit(OP_TYPE_POINTER, &[ptr_out_arr, SC_OUTPUT, t_arr]);
        s.emit(OP_TYPE_POINTER, &[ptr_out_u32, SC_OUTPUT, t_u32]);
        s.emit(OP_TYPE_POINTER, &[ptr_out_f32, SC_OUTPUT, t_f32]);
        s.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);

        s.emit(OP_VARIABLE, &[ptr_in_arr, v_in_sm, SC_INPUT]);
        s.emit(OP_VARIABLE, &[ptr_out_arr, v_out_sm, SC_OUTPUT]);
        s.emit(OP_VARIABLE, &[ptr_out_f32, v_out_d, SC_OUTPUT]);

        s.emit(OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
        s.emit(OP_LABEL, &[lbl]);
        let pin = s.alloc();
        let vin = s.alloc();
        let masked = s.alloc();
        let pout = s.alloc();
        s.emit(OP_ACCESS_CHAIN, &[ptr_in_u32, pin, v_in_sm, c_0]);
        s.emit(OP_LOAD, &[t_u32, vin, pin]);
        s.emit(OP_BITWISE_AND, &[t_u32, masked, vin, c_mask]);
        s.emit(OP_ACCESS_CHAIN, &[ptr_out_u32, pout, v_out_sm, c_0]);
        s.emit(OP_STORE, &[pout, masked]);
        s.emit(OP_STORE, &[v_out_d, c_d]);
        s.emit(OP_RETURN, &[]);
        s.emit(OP_FUNCTION_END, &[]);

        let words = s.finish();
        validate_spirv(&words).expect("pre-opt SampleMask+Depth SPIR-V");
        let (opt1, _) = optimize_spirv_with_stats(words).expect("opt1 SampleMask+Depth");
        validate_spirv(&opt1).expect("post-opt SampleMask+Depth SPIR-V");
        let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("opt2 SampleMask+Depth");
        assert_eq!(opt1, opt2);
        assert!(has_builtin_var(&opt1, BUILTIN_SAMPLE_MASK, SC_INPUT));
        assert!(has_builtin_var(&opt1, BUILTIN_SAMPLE_MASK, SC_OUTPUT));
        assert!(has_exec_mode(&opt1, EXEC_MODE_DEPTH_REPLACING));
        assert!(has_exec_mode(&opt1, expected));
    }

    // 3. WaveMultiPrefix* loop retains OpLoopMerge and subgroup ops across spv_opt.
    let wmp_cs = r#"
RWByteAddressBuffer g_out : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint4 mask = uint4(0xFFFFu, 0u, 0u, 0u);
    uint s = WaveMultiPrefixSum(tid.x + 1u, mask);
    uint bc = WaveMultiPrefixCountBits((tid.x & 1u) != 0u, mask);
    g_out.Store(tid.x * 8u, s);
    g_out.Store(tid.x * 8u + 4u, bc);
}
"#;
    let wmp_out = compile_validate_opt(wmp_cs, "main", "cs_6_6", "entry446_wmp_opt");
    let (wmp_opt, _) = optimize_spirv_with_stats(wmp_out.spirv.words).expect("wmp opt");
    assert!(has_op(&wmp_opt, OP_LOOP_MERGE));
    assert!(has_op(&wmp_opt, OP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(
        has_op(&wmp_opt, OP_GROUP_NON_UNIFORM_BALLOT)
            || has_op(&wmp_opt, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT)
    );
}

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn entry446_deterministic_fuzz_2640_cases() {
    let mut rng = Rng(0x0446_2026_1220_ABCD);
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut total = 0usize;

    for target in stages {
        for case_idx in 0..528usize {
            let mode = rng.range(6);
            let k = (rng.next() & 0xF) as u32;
            let ox = (rng.range(5) as i32) - 2;
            let oy = (rng.range(5) as i32) - 2;
            let sample_idx = rng.range(4) as u32;
            let src = match target {
                "cs_6_6" => match mode {
                    0 => format!(
                        r#"
Texture2DMS<float4> g_ms : register(t0);
RWByteAddressBuffer g_out : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint w = 0, h = 0, s = 0;
    g_ms.GetDimensions(w, h, s);
    float4 c = g_ms.Load(int2(tid.x, {k}), {sample_idx}, int2({ox}, {oy}));
    g_out.Store(0, w + h + s + asuint(c.x + c.y));
}}"#
                    ),
                    1 => format!(
                        r#"
Texture2DMSArray<uint4> g_ms : register(t0);
RWByteAddressBuffer g_out : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint w = 0, h = 0, e = 0, s = 0;
    g_ms.GetDimensions(w, h, e, s);
    uint4 c = g_ms.Load(int3(tid.x, {k}, 0), {sample_idx}, int2({ox}, {oy}));
    g_out.Store(0, w + h + e + s + c.x + c.y);
}}"#
                    ),
                    2 => format!(
                        r#"
RaytracingAccelerationStructure g_as : register(t0);
RWByteAddressBuffer g_out : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    RayDesc r;
    r.Origin = float3(float(tid.x), {k}.0, 0.0);
    r.TMin = 0.01;
    r.Direction = float3(0.0, 0.0, 1.0);
    r.TMax = 50.0;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_as, 0, 0xFF, r);
    while (q.Proceed()) {{
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {{
            q.CommitNonOpaqueTriangleHit();
        }} else {{
            q.Abort();
        }}
    }}
    g_out.Store(0, q.CommittedStatus() ^ q.CommittedInstanceID() ^ q.CommittedPrimitiveIndex() ^ q.CommittedGeometryIndex());
    g_out.Store(4, asuint(q.CommittedRayT() + q.CommittedTriangleBarycentrics().x));
}}"#
                    ),
                    3 => format!(
                        r#"
groupshared uint64_t g_acc;
RWByteAddressBuffer g_out : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint64_t prev = 0;
    InterlockedAdd64(g_acc, uint64_t(tid.x + {k}), prev);
    GroupMemoryBarrierWithGroupSync();
    g_out.Store(0, uint(prev) + uint(g_acc));
}}"#
                    ),
                    4 => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
RWByteAddressBuffer g_out : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint st = 0;
    float4 g = g_tex.GatherRed(g_samp, float2(0.5, 0.5), int2({ox}, {oy}), st);
    g_out.Store(0, st ^ asuint(g.x + g.y + float({k})));
}}"#
                    ),
                    _ => format!(
                        r#"
RWByteAddressBuffer g_out : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint4 m = uint4(0xFFFFu, 0u, 0u, 0u);
    uint s = WaveMultiPrefixSum(tid.x + {k}u, m);
    uint c = WaveMultiPrefixCountBits((tid.x & 1u) != 0u, m);
    g_out.Store(0, s ^ c);
}}"#
                    ),
                },
                "ps_6_6" => match mode {
                    0 => format!(
                        r#"
struct PsOut {{ float4 col : SV_Target0; uint cov : SV_Coverage; float d : SV_DepthGreaterEqual; }};
PsOut main(float4 pos : SV_Position, uint ic : SV_Coverage) {{
    PsOut o;
    o.col = float4(pos.x, pos.y, float({k}) * 0.05, 1.0);
    o.cov = ic & 0x{k:x}u;
    o.d = clamp(pos.z + 0.01, 0.0, 1.0);
    return o;
}}"#
                    ),
                    1 => format!(
                        r#"
struct PsOut {{ float4 col : SV_Target0; uint cov : SV_Coverage; float d : SV_DepthLessEqual; }};
PsOut main(float4 pos : SV_Position, uint ic : SV_Coverage) {{
    PsOut o;
    o.col = float4(pos.x, pos.y, float({k}) * 0.05, 1.0);
    o.cov = ic | 0x1u;
    o.d = clamp(pos.z - 0.01, 0.0, 1.0);
    return o;
}}"#
                    ),
                    2 => format!(
                        r#"
Texture2DMS<float4> g_ms : register(t0);
float4 main(float4 pos : SV_Position) : SV_Target0 {{
    uint w = 0, h = 0, s = 0;
    g_ms.GetDimensions(w, h, s);
    return g_ms.Load(int2(pos.xy), {sample_idx}, int2({ox}, {oy})) + float(w + h + s + {k}) * 0.001;
}}"#
                    ),
                    3 => format!(
                        r#"
Texture2DMSArray<uint4> g_ms : register(t0);
float4 main(float4 pos : SV_Position) : SV_Target0 {{
    uint w = 0, h = 0, e = 0, s = 0;
    g_ms.GetDimensions(w, h, e, s);
    uint4 v = g_ms.Load(int3(int(pos.x), int(pos.y), 0), {sample_idx});
    return float4(float(v.x + w), float(v.y + h), float(e + s + {k}), 1.0);
}}"#
                    ),
                    4 => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
float4 main(float4 pos : SV_Position) : SV_Target0 {{
    uint st = 0;
    float4 g = g_tex.GatherGreen(g_samp, pos.xy * 0.01, int2({ox}, {oy}), st);
    return g + float(st + {k}) * 0.001;
}}"#
                    ),
                    _ => format!(
                        r#"
float4 main(float4 pos : SV_Position, uint ic : SV_Coverage) : SV_Target0 {{
    uint4 m = uint4(0xFFFFu, 0u, 0u, 0u);
    uint s = WaveMultiPrefixSum(ic + {k}u, m);
    return float4(pos.x, float(s) * 0.01, pos.z, 1.0);
}}"#
                    ),
                },
                "ms_6_5" => match mode {
                    0 | 1 => format!(
                        r#"
Texture2DMS<float4> g_ms : register(t0);
struct VOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut v[3], out indices uint3 t[1]) {{
    SetMeshOutputCounts(3, 1);
    uint w = 0, h = 0, s = 0;
    g_ms.GetDimensions(w, h, s);
    float4 c = g_ms.Load(int2(0, {k}), {sample_idx}, int2({ox}, {oy}));
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    v[0].col = c + float(w + h + s) * 0.001;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}}"#
                    ),
                    2 | 3 => format!(
                        r#"
Texture2DMSArray<uint4> g_ms : register(t0);
struct VOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut v[3], out indices uint3 t[1]) {{
    SetMeshOutputCounts(3, 1);
    uint w = 0, h = 0, e = 0, s = 0;
    g_ms.GetDimensions(w, h, e, s);
    uint4 c = g_ms.Load(int3({k}, 0, 0), {sample_idx}, int2({ox}, {oy}));
    float4 f = float4(float(c.x + w), float(c.y + h), float(e + s), 1.0);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    v[0].col = f;
    v[1].col = f;
    v[2].col = f;
    t[0] = uint3(0, 1, 2);
}}"#
                    ),
                    4 => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
struct VOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut v[3], out indices uint3 t[1]) {{
    SetMeshOutputCounts(3, 1);
    uint st = 0;
    float4 g = g_tex.GatherBlue(g_samp, float2(0.5, 0.5), int2({ox}, {oy}), st);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    v[0].col = g + float(st + {k}) * 0.001;
    v[1].col = g;
    v[2].col = g;
    t[0] = uint3(0, 1, 2);
}}"#
                    ),
                    _ => format!(
                        r#"
groupshared uint64_t g_acc;
struct VOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VOut v[3], out indices uint3 t[1]) {{
    SetMeshOutputCounts(3, 1);
    uint64_t p = 0;
    InterlockedAdd64(g_acc, uint64_t(gtid.x + {k}), p);
    float4 c = float4(float(p), float(g_acc), 0.0, 1.0);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    v[0].col = c;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}}"#
                    ),
                },
                "as_6_5" => match mode {
                    0 | 1 => format!(
                        r#"
struct Payload {{ uint val; }};
Texture2DMS<float4> g_ms : register(t0);
groupshared Payload s_pay;
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    uint w = 0, h = 0, s = 0;
    g_ms.GetDimensions(w, h, s);
    float4 c = g_ms.Load(int2(gtid.x, {k}), {sample_idx}, int2({ox}, {oy}));
    s_pay.val = w + h + s + asuint(c.x);
    DispatchMesh(1, 1, 1, s_pay);
}}"#
                    ),
                    2 | 3 => format!(
                        r#"
struct Payload {{ uint val; }};
Texture2DMSArray<uint4> g_ms : register(t0);
groupshared Payload s_pay;
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    uint w = 0, h = 0, e = 0, s = 0;
    g_ms.GetDimensions(w, h, e, s);
    uint4 c = g_ms.Load(int3(gtid.x, {k}, 0), {sample_idx}, int2({ox}, {oy}));
    s_pay.val = w + h + e + s + c.x;
    DispatchMesh(1, 1, 1, s_pay);
}}"#
                    ),
                    _ => format!(
                        r#"
struct Payload {{ uint val; }};
groupshared uint64_t g_acc;
groupshared Payload s_pay;
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    uint64_t p = 0;
    InterlockedOr64(g_acc, uint64_t(gtid.x + {k}), p);
    s_pay.val = uint(p) + uint(g_acc);
    DispatchMesh(1, 1, 1, s_pay);
}}"#
                    ),
                },
                "lib_6_5" => match mode {
                    0 | 1 => format!(
                        r#"
Texture2DMS<float4> g_ms : register(t0);
RWTexture2D<float4> g_out : register(u0);
[shader("raygeneration")]
void main() {{
    uint w = 0, h = 0, s = 0;
    g_ms.GetDimensions(w, h, s);
    float4 c = g_ms.Load(int2(0, {k}), {sample_idx}, int2({ox}, {oy}));
    g_out[uint2(0, 0)] = c + float(w + h + s) * 0.001;
}}"#
                    ),
                    2 | 3 => format!(
                        r#"
Texture2DMSArray<uint4> g_ms : register(t0);
RWTexture2D<float4> g_out : register(u0);
[shader("raygeneration")]
void main() {{
    uint w = 0, h = 0, e = 0, s = 0;
    g_ms.GetDimensions(w, h, e, s);
    uint4 c = g_ms.Load(int3({k}, 0, 0), {sample_idx}, int2({ox}, {oy}));
    g_out[uint2(0, 0)] = float4(float(c.x + w), float(c.y + h), float(e + s), 1.0);
}}"#
                    ),
                    _ => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
RWTexture2D<float4> g_out : register(u0);
[shader("raygeneration")]
void main() {{
    uint st = 0;
    float4 g = g_tex.GatherAlpha(g_samp, float2(0.5, 0.5), int2({ox}, {oy}), st);
    g_out[uint2(0, 0)] = g + float(st + {k}) * 0.001;
}}"#
                    ),
                },
                _ => unreachable!(),
            };
            let label = format!("fuzz446_{target}_{case_idx}");
            compile_validate_opt(&src, "main", target, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
