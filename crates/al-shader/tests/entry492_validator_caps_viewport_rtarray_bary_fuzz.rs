//! Entry #492 integration tests:
//! 1. Capability hygiene in `validate_spirv` (positive and negative tests for
//!    `Int64`, `Float64`, `Float16` / `StorageBuffer16BitAccess` /
//!    `UniformAndStorageBuffer16BitAccess`, `RayTracingKHR`, `MeshShadingEXT`,
//!    `GroupNonUniformBallot` (including Broadcast/InverseBallot/BitExtract/FindLSB/FindMSB),
//!    `GroupNonUniformShuffle` (including Xor/Up/Down), and `GroupNonUniformQuad`,
//!    plus `BuiltIn Layer` / `BuiltIn ViewportIndex` capability, storage-class, type,
//!    and `OpMemberDecorate` checks).
//! 2. System-value parity tests for `SV_ViewportArrayIndex`, `SV_RenderTargetArrayIndex`,
//!    `SV_SampleIndex`, `SV_IsFrontFace`, and `SV_Barycentrics` across SM5, DX12U (`ms_6_5`),
//!    and binary DXIL (`vs_6_0`, `gs_6_0`, `ms_6_5`, `ps_6_0`).
//! 3. 2,640 deterministic fuzz cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`: pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::BTreeSet;

use al_shader::dxbc::{build_dxbc_container, encode_dxbc_signature_chunk, DxbcProgramStage};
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
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;

// SPIR-V capabilities
const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4434;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;

// Storage classes, execution models, modes, decorations, builtins
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;

const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;

const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

// LLVM 3.7 bitcode constants for synthetic binary DXIL tests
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

fn has_cap(insts: &[(u16, &[u32])], cap: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_ext(insts: &[(u16, &[u32])], ext: &str) -> bool {
    let enc = encode_spv_str(ext);
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXTENSION && *ops == enc.as_slice())
}

fn entry_point_ifaces(insts: &[(u16, &[u32])]) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_ENTRY_POINT && ops.len() >= 3 {
            if let Some(end) = ops
                .iter()
                .skip(2)
                .position(|w| w.to_le_bytes().contains(&0))
            {
                for &id in &ops[2 + end + 1..] {
                    out.insert(id);
                }
            }
        }
    }
    out
}

fn find_builtin_var(insts: &[(u16, &[u32])], builtin: u32) -> Option<u32> {
    insts.iter().find_map(|(op, ops)| {
        if *op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == builtin {
            Some(ops[0])
        } else {
            None
        }
    })
}

fn has_var_decoration(insts: &[(u16, &[u32])], var_id: u32, dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.len() >= 2 && ops[0] == var_id && ops[1] == dec)
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt1 invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("[{label}] post-opt2 invalid: {e}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt is not idempotent");
    opt1
}

fn append_ep(spv: &mut Vec<u32>, exec_model: u32, fn_id: u32, ifaces: &[u32]) {
    let mut ops = vec![exec_model, fn_id];
    ops.extend_from_slice(&encode_spv_str("main"));
    ops.extend_from_slice(ifaces);
    push_spv_inst(spv, OP_ENTRY_POINT, &ops);
}

#[test]
fn entry492_validate_spirv_capability_hygiene_pos_and_neg() {
    // Int64
    let build_i64 = |with_cap: bool| {
        let mut s = spv_header(16);
        push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_SHADER]);
        if with_cap {
            push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_INT64]);
        }
        push_spv_inst(&mut s, OP_MEMORY_MODEL, &[0, 1]);
        append_ep(&mut s, EXEC_MODEL_GL_COMPUTE, 4, &[]);
        push_spv_inst(
            &mut s,
            OP_EXECUTION_MODE,
            &[4, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        push_spv_inst(&mut s, OP_TYPE_VOID, &[1]);
        push_spv_inst(&mut s, OP_TYPE_FUNCTION, &[2, 1]);
        push_spv_inst(&mut s, OP_TYPE_INT, &[3, 64, 0]);
        push_spv_inst(&mut s, OP_FUNCTION, &[1, 4, 0, 2]);
        push_spv_inst(&mut s, OP_LABEL, &[5]);
        push_spv_inst(&mut s, OP_RETURN, &[]);
        push_spv_inst(&mut s, OP_FUNCTION_END, &[]);
        s
    };
    validate_spirv(&build_i64(true)).expect("Int64 with capability must pass");
    assert!(validate_spirv(&build_i64(false))
        .expect_err("missing Int64 must fail")
        .message()
        .contains("Int64"));

    // Float64
    let build_f64 = |with_cap: bool| {
        let mut s = spv_header(16);
        push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_SHADER]);
        if with_cap {
            push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_FLOAT64]);
        }
        push_spv_inst(&mut s, OP_MEMORY_MODEL, &[0, 1]);
        append_ep(&mut s, EXEC_MODEL_GL_COMPUTE, 4, &[]);
        push_spv_inst(
            &mut s,
            OP_EXECUTION_MODE,
            &[4, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        push_spv_inst(&mut s, OP_TYPE_VOID, &[1]);
        push_spv_inst(&mut s, OP_TYPE_FUNCTION, &[2, 1]);
        push_spv_inst(&mut s, OP_TYPE_FLOAT, &[3, 64]);
        push_spv_inst(&mut s, OP_FUNCTION, &[1, 4, 0, 2]);
        push_spv_inst(&mut s, OP_LABEL, &[5]);
        push_spv_inst(&mut s, OP_RETURN, &[]);
        push_spv_inst(&mut s, OP_FUNCTION_END, &[]);
        s
    };
    validate_spirv(&build_f64(true)).expect("Float64 with capability must pass");
    assert!(validate_spirv(&build_f64(false))
        .expect_err("missing Float64 must fail")
        .message()
        .contains("Float64"));

    // Float16: Float16 cap vs StorageBuffer16BitAccess vs UniformAndStorageBuffer16BitAccess
    let build_f16 = |caps: &[u32], use_const: bool, sc: Option<u32>| {
        let mut s = spv_header(24);
        push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_SHADER]);
        for &c in caps {
            push_spv_inst(&mut s, OP_CAPABILITY, &[c]);
        }
        push_spv_inst(&mut s, OP_MEMORY_MODEL, &[0, 1]);
        let ifaces: &[u32] = if sc.is_some() { &[8] } else { &[] };
        append_ep(&mut s, EXEC_MODEL_GL_COMPUTE, 4, ifaces);
        push_spv_inst(
            &mut s,
            OP_EXECUTION_MODE,
            &[4, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        if sc.is_some() {
            push_spv_inst(&mut s, OP_DECORATE, &[5, DEC_ARRAY_STRIDE, 2]);
            push_spv_inst(&mut s, OP_DECORATE, &[6, DEC_BLOCK]);
            push_spv_inst(&mut s, OP_MEMBER_DECORATE, &[6, 0, DEC_OFFSET, 0]);
            push_spv_inst(&mut s, OP_DECORATE, &[8, DEC_DESCRIPTOR_SET, 0]);
            push_spv_inst(&mut s, OP_DECORATE, &[8, DEC_BINDING, 0]);
        }
        push_spv_inst(&mut s, OP_TYPE_VOID, &[1]);
        push_spv_inst(&mut s, OP_TYPE_FUNCTION, &[2, 1]);
        push_spv_inst(&mut s, OP_TYPE_FLOAT, &[3, 16]);
        if let Some(storage_class) = sc {
            push_spv_inst(&mut s, OP_TYPE_RUNTIME_ARRAY, &[5, 3]);
            push_spv_inst(&mut s, OP_TYPE_STRUCT, &[6, 5]);
            push_spv_inst(&mut s, OP_TYPE_POINTER, &[7, storage_class, 6]);
            push_spv_inst(&mut s, OP_VARIABLE, &[7, 8, storage_class]);
        }
        if use_const {
            push_spv_inst(&mut s, OP_CONSTANT, &[3, 9, 0x3C00]);
        }
        push_spv_inst(&mut s, OP_FUNCTION, &[1, 4, 0, 2]);
        push_spv_inst(&mut s, OP_LABEL, &[10]);
        push_spv_inst(&mut s, OP_RETURN, &[]);
        push_spv_inst(&mut s, OP_FUNCTION_END, &[]);
        s
    };
    validate_spirv(&build_f16(&[CAP_FLOAT16], true, None)).expect("Float16 cap allows f16 const");
    validate_spirv(&build_f16(
        &[CAP_STORAGE_BUFFER_16BIT_ACCESS],
        false,
        Some(SC_STORAGE_BUFFER),
    ))
    .expect("StorageBuffer16BitAccess allows storage-only f16");
    validate_spirv(&build_f16(
        &[CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS],
        false,
        Some(SC_UNIFORM),
    ))
    .expect("UniformAndStorageBuffer16BitAccess allows uniform storage-only f16");
    assert!(validate_spirv(&build_f16(&[], false, None))
        .expect_err("OpTypeFloat 16 without any 16-bit cap must fail")
        .message()
        .contains("Float16"));
    assert!(validate_spirv(&build_f16(
        &[CAP_STORAGE_BUFFER_16BIT_ACCESS],
        true,
        Some(SC_STORAGE_BUFFER),
    ))
    .expect_err("f16 constant without Float16 cap must fail")
    .message()
    .contains("Float16"));

    // RayTracingKHR (OpTraceRayKHR)
    let build_rt = |with_cap: bool, with_ext: bool| {
        let mut s = spv_header(32);
        push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_SHADER]);
        if with_cap {
            push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
        }
        if with_ext {
            push_spv_inst(&mut s, OP_EXTENSION, &encode_spv_str("SPV_KHR_ray_tracing"));
        }
        push_spv_inst(&mut s, OP_MEMORY_MODEL, &[0, 1]);
        append_ep(&mut s, EXEC_MODEL_RAY_GENERATION_KHR, 10, &[12, 15]);
        push_spv_inst(&mut s, OP_DECORATE, &[12, DEC_DESCRIPTOR_SET, 0]);
        push_spv_inst(&mut s, OP_DECORATE, &[12, DEC_BINDING, 0]);
        push_spv_inst(&mut s, OP_TYPE_VOID, &[1]);
        push_spv_inst(&mut s, OP_TYPE_FUNCTION, &[2, 1]);
        push_spv_inst(&mut s, OP_TYPE_INT, &[3, 32, 0]);
        push_spv_inst(&mut s, OP_TYPE_FLOAT, &[4, 32]);
        push_spv_inst(&mut s, OP_TYPE_VECTOR, &[5, 4, 3]);
        push_spv_inst(&mut s, OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[6]);
        push_spv_inst(&mut s, OP_TYPE_POINTER, &[7, SC_UNIFORM_CONSTANT, 6]);
        push_spv_inst(&mut s, OP_TYPE_POINTER, &[14, SC_RAY_PAYLOAD_KHR, 4]);
        push_spv_inst(&mut s, OP_CONSTANT, &[3, 8, 0]);
        push_spv_inst(&mut s, OP_CONSTANT, &[4, 9, 1.0f32.to_bits()]);
        push_spv_inst(&mut s, OP_CONSTANT_COMPOSITE, &[5, 13, 9, 9, 9]);
        push_spv_inst(&mut s, OP_VARIABLE, &[7, 12, SC_UNIFORM_CONSTANT]);
        push_spv_inst(&mut s, OP_VARIABLE, &[14, 15, SC_RAY_PAYLOAD_KHR]);
        push_spv_inst(&mut s, OP_FUNCTION, &[1, 10, 0, 2]);
        push_spv_inst(&mut s, OP_LABEL, &[11]);
        push_spv_inst(&mut s, OP_LOAD, &[6, 16, 12]);
        push_spv_inst(
            &mut s,
            OP_TRACE_RAY_KHR,
            &[16, 8, 8, 8, 8, 8, 13, 9, 13, 9, 15],
        );
        push_spv_inst(&mut s, OP_RETURN, &[]);
        push_spv_inst(&mut s, OP_FUNCTION_END, &[]);
        s
    };
    validate_spirv(&build_rt(true, true)).expect("TraceRayKHR with cap+ext must pass");
    assert!(validate_spirv(&build_rt(false, true))
        .expect_err("TraceRayKHR missing cap must fail")
        .message()
        .contains("RayTracingKHR"));

    // MeshShadingEXT (OpEmitMeshTasksEXT & OpSetMeshOutputsEXT)
    let build_mesh = |is_task: bool, with_cap: bool, with_ext: bool| {
        let mut s = spv_header(24);
        push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_SHADER]);
        if with_cap {
            push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]);
        }
        if with_ext {
            push_spv_inst(&mut s, OP_EXTENSION, &encode_spv_str("SPV_EXT_mesh_shader"));
        }
        push_spv_inst(&mut s, OP_MEMORY_MODEL, &[0, 1]);
        let em = if is_task {
            EXEC_MODEL_TASK_EXT
        } else {
            EXEC_MODEL_MESH_EXT
        };
        append_ep(&mut s, em, 5, &[]);
        push_spv_inst(
            &mut s,
            OP_EXECUTION_MODE,
            &[5, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        if !is_task {
            push_spv_inst(
                &mut s,
                OP_EXECUTION_MODE,
                &[5, EXEC_MODE_OUTPUT_VERTICES, 3],
            );
            push_spv_inst(
                &mut s,
                OP_EXECUTION_MODE,
                &[5, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 1],
            );
            push_spv_inst(
                &mut s,
                OP_EXECUTION_MODE,
                &[5, EXEC_MODE_OUTPUT_TRIANGLES_EXT],
            );
        }
        push_spv_inst(&mut s, OP_TYPE_VOID, &[1]);
        push_spv_inst(&mut s, OP_TYPE_FUNCTION, &[2, 1]);
        push_spv_inst(&mut s, OP_TYPE_INT, &[3, 32, 0]);
        push_spv_inst(&mut s, OP_CONSTANT, &[3, 4, 1]);
        push_spv_inst(&mut s, OP_FUNCTION, &[1, 5, 0, 2]);
        push_spv_inst(&mut s, OP_LABEL, &[6]);
        if is_task {
            push_spv_inst(&mut s, OP_EMIT_MESH_TASKS_EXT, &[4, 4, 4]);
        } else {
            push_spv_inst(&mut s, OP_SET_MESH_OUTPUTS_EXT, &[4, 4]);
            push_spv_inst(&mut s, OP_RETURN, &[]);
        }
        push_spv_inst(&mut s, OP_FUNCTION_END, &[]);
        s
    };
    validate_spirv(&build_mesh(true, true, true)).expect("TaskEXT with cap+ext must pass");
    validate_spirv(&build_mesh(false, true, true)).expect("MeshEXT with cap+ext must pass");
    assert!(validate_spirv(&build_mesh(true, false, true))
        .expect_err("OpEmitMeshTasksEXT missing cap must fail")
        .message()
        .contains("MeshShadingEXT"));
    assert!(validate_spirv(&build_mesh(false, false, true))
        .expect_err("OpSetMeshOutputsEXT missing cap must fail")
        .message()
        .contains("MeshShadingEXT"));

    // GroupNonUniform ballot, shuffle, and quad opcodes
    let sg_cases: &[(u16, &[u32], u32, &str)] = &[
        (
            OP_GROUP_NON_UNIFORM_BALLOT,
            &[6, 12, 7, 8],
            CAP_GROUP_NON_UNIFORM_BALLOT,
            "GroupNonUniformBallot",
        ),
        (
            OP_GROUP_NON_UNIFORM_BROADCAST,
            &[3, 12, 7, 7, 7],
            CAP_GROUP_NON_UNIFORM_BALLOT,
            "GroupNonUniformBallot",
        ),
        (
            OP_GROUP_NON_UNIFORM_INVERSE_BALLOT,
            &[4, 12, 7, 9],
            CAP_GROUP_NON_UNIFORM_BALLOT,
            "GroupNonUniformBallot",
        ),
        (
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
            &[4, 12, 7, 9, 7],
            CAP_GROUP_NON_UNIFORM_BALLOT,
            "GroupNonUniformBallot",
        ),
        (
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB,
            &[3, 12, 7, 9],
            CAP_GROUP_NON_UNIFORM_BALLOT,
            "GroupNonUniformBallot",
        ),
        (
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB,
            &[3, 12, 7, 9],
            CAP_GROUP_NON_UNIFORM_BALLOT,
            "GroupNonUniformBallot",
        ),
        (
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            &[3, 12, 7, 7, 7],
            CAP_GROUP_NON_UNIFORM_SHUFFLE,
            "GroupNonUniformShuffle",
        ),
        (
            OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
            &[3, 12, 7, 7, 7],
            CAP_GROUP_NON_UNIFORM_SHUFFLE,
            "GroupNonUniformShuffle",
        ),
        (
            OP_GROUP_NON_UNIFORM_SHUFFLE_UP,
            &[3, 12, 7, 7, 7],
            CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
            "GroupNonUniformShuffleRelative",
        ),
        (
            OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN,
            &[3, 12, 7, 7, 7],
            CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
            "GroupNonUniformShuffleRelative",
        ),
        (
            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
            &[3, 12, 7, 7, 7],
            CAP_GROUP_NON_UNIFORM_QUAD,
            "GroupNonUniformQuad",
        ),
        (
            OP_GROUP_NON_UNIFORM_QUAD_SWAP,
            &[3, 12, 7, 7, 7],
            CAP_GROUP_NON_UNIFORM_QUAD,
            "GroupNonUniformQuad",
        ),
    ];

    for &(sg_op, sg_ops, req_cap, needle) in sg_cases {
        let build_sg = |include_req_cap: bool| {
            let mut s = spv_header(16);
            push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_SHADER]);
            push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
            if include_req_cap {
                push_spv_inst(&mut s, OP_CAPABILITY, &[req_cap]);
            }
            push_spv_inst(&mut s, OP_MEMORY_MODEL, &[0, 1]);
            append_ep(&mut s, EXEC_MODEL_GL_COMPUTE, 10, &[]);
            push_spv_inst(
                &mut s,
                OP_EXECUTION_MODE,
                &[10, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
            );
            push_spv_inst(&mut s, OP_TYPE_VOID, &[1]);
            push_spv_inst(&mut s, OP_TYPE_FUNCTION, &[2, 1]);
            push_spv_inst(&mut s, OP_TYPE_INT, &[3, 32, 0]);
            push_spv_inst(&mut s, OP_TYPE_BOOL, &[4]);
            push_spv_inst(&mut s, OP_TYPE_VECTOR, &[6, 3, 4]);
            push_spv_inst(&mut s, OP_CONSTANT, &[3, 7, 3]);
            push_spv_inst(&mut s, OP_CONSTANT_TRUE, &[4, 8]);
            push_spv_inst(
                &mut s,
                44, // OpConstantComposite
                &[6, 9, 7, 7, 7, 7],
            );
            push_spv_inst(&mut s, OP_FUNCTION, &[1, 10, 0, 2]);
            push_spv_inst(&mut s, OP_LABEL, &[11]);
            push_spv_inst(&mut s, sg_op, sg_ops);
            push_spv_inst(&mut s, OP_RETURN, &[]);
            push_spv_inst(&mut s, OP_FUNCTION_END, &[]);
            s
        };
        validate_spirv(&build_sg(true))
            .unwrap_or_else(|e| panic!("sg opcode {sg_op} with cap {req_cap} failed: {e}"));
        let err = validate_spirv(&build_sg(false))
            .expect_err("sg opcode missing required capability must fail");
        assert!(
            err.message().contains(needle),
            "sg opcode {sg_op}: expected `{needle}`, got `{}`",
            err.message()
        );
    }
}

#[test]
fn entry492_validate_spirv_layer_viewport_index_hygiene() {
    let build_layer_or_vp =
        |builtin: u32, cap: Option<u32>, sc: u32, use_f32: bool, as_member: bool| {
            let mut s = spv_header(16);
            push_spv_inst(&mut s, OP_CAPABILITY, &[CAP_SHADER]);
            if let Some(c) = cap {
                push_spv_inst(&mut s, OP_CAPABILITY, &[c]);
            }
            push_spv_inst(&mut s, OP_MEMORY_MODEL, &[0, 1]);
            append_ep(&mut s, EXEC_MODEL_VERTEX, 6, &[5]);
            if as_member {
                push_spv_inst(&mut s, OP_DECORATE, &[8, DEC_BLOCK]);
                push_spv_inst(&mut s, OP_MEMBER_DECORATE, &[8, 0, DEC_BUILTIN, builtin]);
            } else {
                push_spv_inst(&mut s, OP_DECORATE, &[5, DEC_BUILTIN, builtin]);
            }
            push_spv_inst(&mut s, OP_TYPE_VOID, &[1]);
            push_spv_inst(&mut s, OP_TYPE_FUNCTION, &[2, 1]);
            let scalar_ty = 3u32;
            if use_f32 {
                push_spv_inst(&mut s, OP_TYPE_FLOAT, &[scalar_ty, 32]);
            } else {
                push_spv_inst(&mut s, OP_TYPE_INT, &[scalar_ty, 32, 1]);
            }
            let var_pointee = if as_member {
                push_spv_inst(&mut s, OP_TYPE_STRUCT, &[8, scalar_ty]);
                8
            } else {
                scalar_ty
            };
            push_spv_inst(&mut s, OP_TYPE_POINTER, &[4, sc, var_pointee]);
            push_spv_inst(&mut s, OP_VARIABLE, &[4, 5, sc]);
            push_spv_inst(&mut s, OP_FUNCTION, &[1, 6, 0, 2]);
            push_spv_inst(&mut s, OP_LABEL, &[7]);
            push_spv_inst(&mut s, OP_RETURN, &[]);
            push_spv_inst(&mut s, OP_FUNCTION_END, &[]);
            s
        };

    // Valid
    validate_spirv(&build_layer_or_vp(
        BUILTIN_LAYER,
        Some(CAP_SHADER_LAYER),
        SC_OUTPUT,
        false,
        false,
    ))
    .expect("valid BuiltIn Layer");
    validate_spirv(&build_layer_or_vp(
        BUILTIN_VIEWPORT_INDEX,
        Some(CAP_SHADER_VIEWPORT_INDEX),
        SC_OUTPUT,
        false,
        false,
    ))
    .expect("valid BuiltIn ViewportIndex");

    // Missing caps (direct and OpMemberDecorate)
    assert!(validate_spirv(&build_layer_or_vp(
        BUILTIN_LAYER,
        None,
        SC_OUTPUT,
        false,
        false
    ))
    .expect_err("Layer missing cap must fail")
    .message()
    .contains("Layer"));
    assert!(validate_spirv(&build_layer_or_vp(
        BUILTIN_LAYER,
        None,
        SC_OUTPUT,
        false,
        true
    ))
    .expect_err("Layer member missing cap must fail")
    .message()
    .contains("Layer"));
    assert!(validate_spirv(&build_layer_or_vp(
        BUILTIN_VIEWPORT_INDEX,
        None,
        SC_OUTPUT,
        false,
        false
    ))
    .expect_err("ViewportIndex missing cap must fail")
    .message()
    .contains("ViewportIndex"));
    assert!(validate_spirv(&build_layer_or_vp(
        BUILTIN_VIEWPORT_INDEX,
        None,
        SC_OUTPUT,
        false,
        true
    ))
    .expect_err("ViewportIndex member missing cap must fail")
    .message()
    .contains("ViewportIndex"));

    // Wrong type / storage class
    assert!(validate_spirv(&build_layer_or_vp(
        BUILTIN_LAYER,
        Some(CAP_SHADER_LAYER),
        SC_OUTPUT,
        true,
        false
    ))
    .expect_err("f32 Layer must fail")
    .message()
    .contains("32-bit integer"));
    assert!(validate_spirv(&build_layer_or_vp(
        BUILTIN_VIEWPORT_INDEX,
        Some(CAP_SHADER_VIEWPORT_INDEX),
        SC_STORAGE_BUFFER,
        false,
        false
    ))
    .expect_err("StorageBuffer ViewportIndex must fail")
    .message()
    .contains("Input or Output"));
}

#[test]
fn entry492_sm5_sysvals_viewport_rtarray_sample_front_bary() {
    // VS writing SV_RenderTargetArrayIndex + SV_ViewportArrayIndex
    let vs_src = r#"
struct VSOut {
    float4 pos : SV_Position;
    uint rt : SV_RenderTargetArrayIndex;
    uint vp : SV_ViewportArrayIndex;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4((float)vid, 0.0, 0.0, 1.0);
    o.rt = vid & 3u;
    o.vp = (vid >> 2u) & 3u;
    return o;
}
"#;
    let vs = compile_hlsl_to_spirv(
        vs_src,
        &HlslCompileOptions {
            source_name: "e492_vs.hlsl",
            entry_point: "VSMain",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("SM5 VS compile failed");
    let vs_opt = check_spirv_and_double_opt(&vs.spirv.words, "e492_sm5_vs");
    let vs_insts = iter_spv(&vs_opt);
    let vs_ifaces = entry_point_ifaces(&vs_insts);
    assert!(has_cap(&vs_insts, CAP_SHADER_LAYER));
    assert!(has_cap(&vs_insts, CAP_SHADER_VIEWPORT_INDEX));
    assert!(has_cap(&vs_insts, CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT));
    assert!(has_ext(&vs_insts, "SPV_EXT_shader_viewport_index_layer"));
    let layer_v = find_builtin_var(&vs_insts, BUILTIN_LAYER).expect("VS BuiltIn Layer");
    let vp_v =
        find_builtin_var(&vs_insts, BUILTIN_VIEWPORT_INDEX).expect("VS BuiltIn ViewportIndex");
    assert!(vs_ifaces.contains(&layer_v));
    assert!(vs_ifaces.contains(&vp_v));

    // GS writing SV_RenderTargetArrayIndex + SV_ViewportArrayIndex
    let gs_src = r#"
struct GSIn {
    float4 pos : SV_Position;
};
struct GSOut {
    float4 pos : SV_Position;
    uint rt : SV_RenderTargetArrayIndex;
    uint vp : SV_ViewportArrayIndex;
};
[maxvertexcount(3)]
void GSMain(triangle GSIn input[3], inout TriangleStream<GSOut> stream) {
    for (uint i = 0u; i < 3u; ++i) {
        GSOut o;
        o.pos = input[i].pos;
        o.rt = i;
        o.vp = i & 1u;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;
    let gs = compile_hlsl_to_spirv(
        gs_src,
        &HlslCompileOptions {
            source_name: "e492_gs.hlsl",
            entry_point: "GSMain",
            target: "gs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("SM5 GS compile failed");
    let gs_opt = check_spirv_and_double_opt(&gs.spirv.words, "e492_sm5_gs");
    let gs_insts = iter_spv(&gs_opt);
    let gs_ifaces = entry_point_ifaces(&gs_insts);
    assert!(has_cap(&gs_insts, CAP_GEOMETRY));
    assert!(has_cap(&gs_insts, CAP_MULTI_VIEWPORT));
    let gs_layer = find_builtin_var(&gs_insts, BUILTIN_LAYER).expect("GS BuiltIn Layer");
    let gs_vp =
        find_builtin_var(&gs_insts, BUILTIN_VIEWPORT_INDEX).expect("GS BuiltIn ViewportIndex");
    assert!(gs_ifaces.contains(&gs_layer));
    assert!(gs_ifaces.contains(&gs_vp));

    // PS reading all 5 system values
    let ps_src = r#"
struct PSIn {
    float4 pos : SV_Position;
    uint rt : SV_RenderTargetArrayIndex;
    uint vp : SV_ViewportArrayIndex;
    uint si : SV_SampleIndex;
    bool ff : SV_IsFrontFace;
    float3 bary : SV_Barycentrics;
};
float4 PSMain(PSIn i) : SV_Target0 {
    float sign = i.ff ? 1.0 : -1.0;
    return float4(i.bary.x + (float)i.rt, i.bary.y + (float)i.vp, i.bary.z + (float)i.si, sign);
}
"#;
    let ps = compile_hlsl_to_spirv(
        ps_src,
        &HlslCompileOptions {
            source_name: "e492_ps.hlsl",
            entry_point: "PSMain",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("SM5 PS compile failed");
    let ps_opt = check_spirv_and_double_opt(&ps.spirv.words, "e492_sm5_ps");
    let ps_insts = iter_spv(&ps_opt);
    let ps_ifaces = entry_point_ifaces(&ps_insts);
    assert!(has_cap(&ps_insts, CAP_GEOMETRY));
    assert!(has_cap(&ps_insts, CAP_MULTI_VIEWPORT));
    assert!(has_cap(&ps_insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_cap(&ps_insts, CAP_FRAGMENT_BARYCENTRIC_KHR));
    assert!(has_ext(&ps_insts, "SPV_KHR_fragment_shader_barycentric"));
    for builtin in [
        BUILTIN_LAYER,
        BUILTIN_VIEWPORT_INDEX,
        BUILTIN_SAMPLE_ID,
        BUILTIN_FRONT_FACING,
        BUILTIN_BARY_COORD_KHR,
    ] {
        let vid = find_builtin_var(&ps_insts, builtin)
            .unwrap_or_else(|| panic!("PS missing BuiltIn {builtin}"));
        assert!(
            ps_ifaces.contains(&vid),
            "PS BuiltIn {builtin} var %{vid} missing from OpEntryPoint interface"
        );
    }
}

#[test]
fn entry492_dx12u_mesh_perprim_viewport_rtarray_parity() {
    let ms_src = r#"
struct MVert {
    float4 pos : SV_Position;
};
struct MPrim {
    uint rt : SV_RenderTargetArrayIndex;
    uint vp : SV_ViewportArrayIndex;
};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void MSMain(
    out vertices MVert verts[3],
    out indices uint3 tris[1],
    out primitives MPrim prims[1])
{
    SetMeshOutputCounts(3, 1);
    verts[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    verts[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    verts[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
    prims[0].rt = 2u;
    prims[0].vp = 1u;
}
"#;
    let ms = compile_hlsl_to_spirv(
        ms_src,
        &HlslCompileOptions {
            source_name: "e492_ms.hlsl",
            entry_point: "MSMain",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect("DX12U ms_6_5 compile failed");
    let ms_opt = check_spirv_and_double_opt(&ms.spirv.words, "e492_dx12u_ms");
    let ms_insts = iter_spv(&ms_opt);
    let ms_ifaces = entry_point_ifaces(&ms_insts);
    assert!(has_cap(&ms_insts, CAP_MESH_SHADING_EXT));
    assert!(has_cap(&ms_insts, CAP_SHADER_LAYER));
    assert!(has_cap(&ms_insts, CAP_SHADER_VIEWPORT_INDEX));
    assert!(has_ext(&ms_insts, "SPV_EXT_mesh_shader"));
    let layer_v = find_builtin_var(&ms_insts, BUILTIN_LAYER).expect("MS BuiltIn Layer");
    let vp_v =
        find_builtin_var(&ms_insts, BUILTIN_VIEWPORT_INDEX).expect("MS BuiltIn ViewportIndex");
    assert!(has_var_decoration(
        &ms_insts,
        layer_v,
        DEC_PER_PRIMITIVE_EXT
    ));
    assert!(has_var_decoration(&ms_insts, vp_v, DEC_PER_PRIMITIVE_EXT));
    assert!(ms_ifaces.contains(&layer_v));
    assert!(ms_ifaces.contains(&vp_v));
}

fn md_const_i32(w: &mut BitcodeWriter, i32_ty: u64, val_id: u64) {
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty, val_id]);
}

#[allow(clippy::too_many_arguments)]
fn build_sig_md_node(
    w: &mut BitcodeWriter,
    md_idx: &mut u64,
    sig_id_md: u64,
    sem_name: &str,
    comp_ty_md: u64,
    sem_kind_md: u64,
    zero_md: u64,
    interp_md: u64,
    one_md: u64,
    cols_md: u64,
    start_row_md: u64,
) -> u64 {
    write_str_rec(w, 4, METADATA_STRING, sem_name);
    let name_md = *md_idx;
    *md_idx += 1;
    w.write_unabbrev(4, METADATA_NODE, &[zero_md + 1]);
    let idx_list_md = *md_idx;
    *md_idx += 1;
    // DXIL sig elem: {id, name, compType, semKind, semIndexList, interpMode, rows, cols, startRow, startCol, props}
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            sig_id_md + 1,
            name_md + 1,
            comp_ty_md + 1,
            sem_kind_md + 1,
            idx_list_md + 1,
            interp_md + 1,
            one_md + 1,
            cols_md + 1,
            start_row_md + 1,
            zero_md + 1,
            0,
        ],
    );
    let elem_md = *md_idx;
    *md_idx += 1;
    elem_md
}

fn build_dxil_vs_gs_layer_vp(is_gs: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 5: storeOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 2]); // 6: storeOutput.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 3]); // 7: emitStream
    w.end_subblock(4, tb);

    // 0: main, 1: storeOutput.f32, 2: storeOutput.i32, 3: emitStream
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]);

    // Constants starting at 4:
    // i32: 4=0, 5=1, 6=2, 7=3, 8=4, 9=5(storeOutput/VP), 10=6, 11=97(emitStream), 12=9, 13=10, 14=15, 15=16, 16=64
    // i8: 17=0
    // f32: 18=1.0
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for iv in [0, 1, 2, 3, 4, 5, 6, 97, 9, 10, 15, 16, 64] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 17
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 18
    w.end_subblock(4, cb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "main"),
        (1, "dx.op.storeOutput.f32"),
        (2, "dx.op.storeOutput.i32"),
        (3, "dx.op.emitStream"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 19u64;
    let rel = |c: u64, id: u64| c - id;
    // storeOutput.f32(op=5, sig=0, row=0, col=0, 1.0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 9),
            rel(cur, 4),
            rel(cur, 4),
            rel(cur, 17),
            rel(cur, 18),
        ],
    );
    cur += 1;
    // storeOutput.i32(op=5, sig=1 (layer), row=0, col=0, 2)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 9),
            rel(cur, 5),
            rel(cur, 4),
            rel(cur, 17),
            rel(cur, 6),
        ],
    );
    cur += 1;
    // storeOutput.i32(op=5, sig=2 (viewport), row=0, col=0, 1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 9),
            rel(cur, 6),
            rel(cur, 4),
            rel(cur, 17),
            rel(cur, 5),
        ],
    );
    cur += 1;
    if is_gs {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 3), rel(cur, 11), rel(cur, 17)],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 0u64;
    let stage_str = if is_gs { "gs" } else { "vs" };
    write_str_rec(&mut w, 4, METADATA_STRING, stage_str);
    let md_stage = md;
    md += 1;
    md_const_i32(&mut w, 2, 10); // i32 6 -> md 1
    let md_6 = md;
    md += 1;
    md_const_i32(&mut w, 2, 4); // i32 0 -> md 2
    let md_0 = md;
    md += 1;
    md_const_i32(&mut w, 2, 5); // i32 1 -> md 3
    let md_1 = md;
    md += 1;
    md_const_i32(&mut w, 2, 6); // i32 2 -> md 4
    let md_2 = md;
    md += 1;
    md_const_i32(&mut w, 2, 7); // i32 3 -> md 5
    let md_3 = md;
    md += 1;
    md_const_i32(&mut w, 2, 8); // i32 4 -> md 6
    let md_4 = md;
    md += 1;
    md_const_i32(&mut w, 2, 9); // i32 5 -> md 7
    let md_5 = md;
    md += 1;
    md_const_i32(&mut w, 2, 12); // i32 9 (DXIL F32) -> md 8
    let md_f32 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_6 + 1, md_0 + 1]);
    let md_sm = md;
    md += 1;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    let md_main_name = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]); // fn main
    let md_main_fn = md;
    md += 1;

    // Output sigs: SV_Position(kind=3), SV_RenderTargetArrayIndex(kind=4), SV_ViewportArrayIndex(kind=5)
    let sig_pos = build_sig_md_node(
        &mut w,
        &mut md,
        md_0,
        "SV_Position",
        md_f32,
        md_3,
        md_0,
        md_0,
        md_1,
        md_4,
        md_0,
    );
    let sig_rt = build_sig_md_node(
        &mut w,
        &mut md,
        md_1,
        "SV_RenderTargetArrayIndex",
        md_4,
        md_4,
        md_0,
        md_0,
        md_1,
        md_1,
        md_1,
    );
    let sig_vp = build_sig_md_node(
        &mut w,
        &mut md,
        md_2,
        "SV_ViewportArrayIndex",
        md_4,
        md_5,
        md_0,
        md_0,
        md_1,
        md_1,
        md_2,
    );
    w.write_unabbrev(4, METADATA_NODE, &[sig_pos + 1, sig_rt + 1, sig_vp + 1]);
    let md_outs = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[0, md_outs + 1, 0]);
    let md_sigs = md;
    md += 1;
    let md_props = if is_gs {
        // GS state: tag=1, !{inputPrim=3(tri), maxVerts=3, activeStreamMask=1, outTopo=5(tristrip), instCount=1}
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[md_3 + 1, md_3 + 1, md_1 + 1, md_5 + 1, md_1 + 1],
        );
        let md_gs = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[md_1 + 1, md_gs + 1]);
        let p = md;
        md += 1;
        p + 1
    } else {
        0
    };
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_main_fn + 1, md_main_name + 1, md_sigs + 1, 0, md_props],
    );
    let md_ep = md;
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let stage = if is_gs {
        DxbcProgramStage::Geometry
    } else {
        DxbcProgramStage::Vertex
    };
    let osgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("SV_RenderTargetArrayIndex", 0, 4, 2, 1, 0x01),
        ("SV_ViewportArrayIndex", 0, 5, 2, 2, 0x01),
    ]);
    let dxil = wrap_bitcode_as_dxil_chunk(stage, 6, 0, &bc);
    build_dxbc_container(&[(b"OSGN", &osgn), (b"DXIL", &dxil)])
}

fn build_dxil_ms_layer_vp() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 5: setMeshOutputCounts
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1, 2]); // 6: storeVertexOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 2, 2]); // 7: storePrimitiveOutput.i32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1: setMeshOutputCounts
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: storeVertexOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3: storePrimitiveOutput.i32

    // Constants starting at 4:
    // i32: 4=0, 5=1, 6=2, 7=3, 8=4, 9=5, 10=6, 11=9, 12=168(setMesh), 13=171(storeVtx), 14=172(storePrim)
    // i8: 15=0
    // f32: 16=1.0
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for iv in [0, 1, 2, 3, 4, 5, 6, 9, 168, 171, 172] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 15
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 16
    w.end_subblock(4, cb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "main"),
        (1, "dx.op.setMeshOutputCounts"),
        (2, "dx.op.storeVertexOutput.f32"),
        (3, "dx.op.storePrimitiveOutput.i32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 17u64;
    let rel = |c: u64, id: u64| c - id;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 1), rel(cur, 12), rel(cur, 7), rel(cur, 5)],
    );
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 13),
            rel(cur, 4),
            rel(cur, 4),
            rel(cur, 15),
            rel(cur, 16),
            rel(cur, 4),
        ],
    );
    cur += 1;
    // prim sig 0 = SV_RenderTargetArrayIndex, prim sig 1 = SV_ViewportArrayIndex
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 14),
            rel(cur, 4),
            rel(cur, 4),
            rel(cur, 15),
            rel(cur, 6),
            rel(cur, 4),
        ],
    );
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 14),
            rel(cur, 5),
            rel(cur, 4),
            rel(cur, 15),
            rel(cur, 5),
            rel(cur, 4),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 0u64;
    write_str_rec(&mut w, 4, METADATA_STRING, "ms");
    let md_stage = md;
    md += 1;
    md_const_i32(&mut w, 2, 10); // i32 6
    let md_6 = md;
    md += 1;
    md_const_i32(&mut w, 2, 4); // i32 0
    let md_0 = md;
    md += 1;
    md_const_i32(&mut w, 2, 5); // i32 1
    let md_1 = md;
    md += 1;
    md_const_i32(&mut w, 2, 6); // i32 2
    let md_2 = md;
    md += 1;
    md_const_i32(&mut w, 2, 7); // i32 3
    let md_3 = md;
    md += 1;
    md_const_i32(&mut w, 2, 8); // i32 4
    let md_4 = md;
    md += 1;
    md_const_i32(&mut w, 2, 9); // i32 5
    let md_5 = md;
    md += 1;
    md_const_i32(&mut w, 2, 11); // i32 9 (DXIL F32 / MS tag)
    let md_9 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_6 + 1, md_5 + 1]);
    let md_sm = md;
    md += 1;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    let md_main_name = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    let md_main_fn = md;
    md += 1;
    let sig_pos = build_sig_md_node(
        &mut w,
        &mut md,
        md_0,
        "SV_Position",
        md_9,
        md_3,
        md_0,
        md_0,
        md_1,
        md_4,
        md_0,
    );
    w.write_unabbrev(4, METADATA_NODE, &[sig_pos + 1]);
    let md_vouts = md;
    md += 1;
    let sig_rt = build_sig_md_node(
        &mut w,
        &mut md,
        md_0,
        "SV_RenderTargetArrayIndex",
        md_4,
        md_4,
        md_0,
        md_0,
        md_1,
        md_1,
        md_0,
    );
    let sig_vp = build_sig_md_node(
        &mut w,
        &mut md,
        md_1,
        "SV_ViewportArrayIndex",
        md_4,
        md_5,
        md_0,
        md_0,
        md_1,
        md_1,
        md_1,
    );
    w.write_unabbrev(4, METADATA_NODE, &[sig_rt + 1, sig_vp + 1]);
    let md_pouts = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[0, md_vouts + 1, md_pouts + 1]);
    let md_sigs = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_1 + 1, md_1 + 1, md_1 + 1]);
    let md_wg = md;
    md += 1;
    // tag 9: !{!{wg}, maxVerts=3, maxPrims=1, outTopo=2(triangle), payloadBytes=0}
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_wg + 1, md_3 + 1, md_1 + 1, md_2 + 1, md_0 + 1],
    );
    let md_ms = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_9 + 1, md_ms + 1]);
    let md_props = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            md_main_fn + 1,
            md_main_name + 1,
            md_sigs + 1,
            0,
            md_props + 1,
        ],
    );
    let md_ep = md;
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Mesh, 6, 5, &bc);
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

fn build_dxil_ps_all_5_sysvals() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 2, 3, 2]); // 5: loadInput.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 6: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 7: storeOutput.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1: loadInput.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3: storeOutput.f32

    // Constants starting at 4:
    // i32: 4=0, 5=1, 6=2, 7=3, 8=4(loadInput/rt), 9=5(storeOutput/vp), 10=6, 11=9, 12=12, 13=13, 14=16, 15=28
    // i8: 16=0
    // f32: 17=1.0
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for iv in [0, 1, 2, 3, 4, 5, 6, 9, 12, 13, 16, 28] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 16
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 17
    w.end_subblock(4, cb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "main"),
        (1, "dx.op.loadInput.i32"),
        (2, "dx.op.loadInput.f32"),
        (3, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 18u64;
    let rel = |c: u64, id: u64| c - id;
    // Load sig 0 (RT), sig 1 (VP), sig 2 (SampleIndex), sig 3 (FrontFace) as i32
    for sig_const in [4u64, 5, 6, 7] {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 8),
                rel(cur, sig_const),
                rel(cur, 4),
                rel(cur, 16),
                rel(cur, 4),
            ],
        );
        cur += 1;
    }
    // Load sig 4 (Barycentrics) as f32
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 4),
            rel(cur, 16),
            rel(cur, 4),
        ],
    );
    let bary_x = cur;
    cur += 1;
    // Store SV_Target0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 9),
            rel(cur, 4),
            rel(cur, 4),
            rel(cur, 16),
            rel(cur, bary_x),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 0u64;
    write_str_rec(&mut w, 4, METADATA_STRING, "ps");
    let md_stage = md;
    md += 1;
    md_const_i32(&mut w, 2, 10); // i32 6
    let md_6 = md;
    md += 1;
    md_const_i32(&mut w, 2, 4); // i32 0
    let md_0 = md;
    md += 1;
    md_const_i32(&mut w, 2, 5); // i32 1
    let md_1 = md;
    md += 1;
    md_const_i32(&mut w, 2, 6); // i32 2
    let md_2 = md;
    md += 1;
    md_const_i32(&mut w, 2, 7); // i32 3
    let md_3 = md;
    md += 1;
    md_const_i32(&mut w, 2, 8); // i32 4
    let md_4 = md;
    md += 1;
    md_const_i32(&mut w, 2, 9); // i32 5
    let md_5 = md;
    md += 1;
    md_const_i32(&mut w, 2, 11); // i32 9 (DXIL F32)
    let md_f32 = md;
    md += 1;
    md_const_i32(&mut w, 2, 12); // i32 12 (SampleIndex kind)
    let md_12 = md;
    md += 1;
    md_const_i32(&mut w, 2, 13); // i32 13 (IsFrontFace kind)
    let md_13 = md;
    md += 1;
    md_const_i32(&mut w, 2, 14); // i32 16 (Target kind)
    let md_16 = md;
    md += 1;
    md_const_i32(&mut w, 2, 15); // i32 28 (Barycentrics kind)
    let md_28 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_6 + 1, md_0 + 1]);
    let md_sm = md;
    md += 1;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    let md_main_name = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    let md_main_fn = md;
    md += 1;

    let sig_rt = build_sig_md_node(
        &mut w,
        &mut md,
        md_0,
        "SV_RenderTargetArrayIndex",
        md_4,
        md_4,
        md_0,
        md_1,
        md_1,
        md_1,
        md_0,
    );
    let sig_vp = build_sig_md_node(
        &mut w,
        &mut md,
        md_1,
        "SV_ViewportArrayIndex",
        md_4,
        md_5,
        md_0,
        md_1,
        md_1,
        md_1,
        md_1,
    );
    let sig_si = build_sig_md_node(
        &mut w,
        &mut md,
        md_2,
        "SV_SampleIndex",
        md_5,
        md_12,
        md_0,
        md_1,
        md_1,
        md_1,
        md_2,
    );
    let sig_ff = build_sig_md_node(
        &mut w,
        &mut md,
        md_3,
        "SV_IsFrontFace",
        md_5,
        md_13,
        md_0,
        md_1,
        md_1,
        md_1,
        md_3,
    );
    let sig_bary = build_sig_md_node(
        &mut w,
        &mut md,
        md_4,
        "SV_Barycentrics",
        md_f32,
        md_28,
        md_0,
        md_2,
        md_1,
        md_3,
        md_4,
    );
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[sig_rt + 1, sig_vp + 1, sig_si + 1, sig_ff + 1, sig_bary + 1],
    );
    let md_ins = md;
    md += 1;
    let sig_tgt = build_sig_md_node(
        &mut w,
        &mut md,
        md_0,
        "SV_Target",
        md_f32,
        md_16,
        md_0,
        md_0,
        md_1,
        md_4,
        md_0,
    );
    w.write_unabbrev(4, METADATA_NODE, &[sig_tgt + 1]);
    let md_outs = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_ins + 1, md_outs + 1, 0]);
    let md_sigs = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_main_fn + 1, md_main_name + 1, md_sigs + 1, 0, 0],
    );
    let md_ep = md;
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &bc);
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

#[test]
fn entry492_binary_dxil_vs_gs_ms_ps_sysvals_parity() {
    // Binary DXIL VS
    let vs_bc = build_dxil_vs_gs_layer_vp(false);
    let (vs_spv, _) = compile_dxil_to_spirv(
        &vs_bc,
        "e492_dxil_vs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("DXIL VS compile failed");
    let vs_opt = check_spirv_and_double_opt(&vs_spv.spirv.words, "e492_dxil_vs");
    let vs_insts = iter_spv(&vs_opt);
    let vs_ifaces = entry_point_ifaces(&vs_insts);
    assert!(has_cap(&vs_insts, CAP_SHADER_LAYER));
    assert!(has_cap(&vs_insts, CAP_SHADER_VIEWPORT_INDEX));
    assert!(has_cap(&vs_insts, CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT));
    assert!(has_ext(&vs_insts, "SPV_EXT_shader_viewport_index_layer"));
    assert!(vs_ifaces.contains(&find_builtin_var(&vs_insts, BUILTIN_LAYER).expect("DXIL VS Layer")));
    assert!(vs_ifaces
        .contains(&find_builtin_var(&vs_insts, BUILTIN_VIEWPORT_INDEX).expect("DXIL VS VP")));

    // Binary DXIL GS
    let gs_bc = build_dxil_vs_gs_layer_vp(true);
    let (gs_spv, _) = compile_dxil_to_spirv(
        &gs_bc,
        "e492_dxil_gs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("DXIL GS compile failed");
    let gs_opt = check_spirv_and_double_opt(&gs_spv.spirv.words, "e492_dxil_gs");
    let gs_insts = iter_spv(&gs_opt);
    let gs_ifaces = entry_point_ifaces(&gs_insts);
    assert!(has_cap(&gs_insts, CAP_GEOMETRY));
    assert!(has_cap(&gs_insts, CAP_MULTI_VIEWPORT));
    assert!(gs_ifaces.contains(&find_builtin_var(&gs_insts, BUILTIN_LAYER).expect("DXIL GS Layer")));
    assert!(gs_ifaces
        .contains(&find_builtin_var(&gs_insts, BUILTIN_VIEWPORT_INDEX).expect("DXIL GS VP")));

    // Binary DXIL MS (per-primitive Layer + ViewportIndex)
    let ms_bc = build_dxil_ms_layer_vp();
    let (ms_spv, _) = compile_dxil_to_spirv(
        &ms_bc,
        "e492_dxil_ms",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("DXIL MS compile failed");
    let ms_opt = check_spirv_and_double_opt(&ms_spv.spirv.words, "e492_dxil_ms");
    let ms_insts = iter_spv(&ms_opt);
    let ms_ifaces = entry_point_ifaces(&ms_insts);
    assert!(has_cap(&ms_insts, CAP_MESH_SHADING_EXT));
    assert!(has_cap(&ms_insts, CAP_SHADER_LAYER));
    assert!(has_cap(&ms_insts, CAP_SHADER_VIEWPORT_INDEX));
    let ms_layer = find_builtin_var(&ms_insts, BUILTIN_LAYER).expect("DXIL MS Layer");
    let ms_vp = find_builtin_var(&ms_insts, BUILTIN_VIEWPORT_INDEX).expect("DXIL MS VP");
    assert!(has_var_decoration(
        &ms_insts,
        ms_layer,
        DEC_PER_PRIMITIVE_EXT
    ));
    assert!(has_var_decoration(&ms_insts, ms_vp, DEC_PER_PRIMITIVE_EXT));
    assert!(ms_ifaces.contains(&ms_layer));
    assert!(ms_ifaces.contains(&ms_vp));

    // Binary DXIL PS (all 5 system values)
    let ps_bc = build_dxil_ps_all_5_sysvals();
    let (ps_spv, _) = compile_dxil_to_spirv(
        &ps_bc,
        "e492_dxil_ps",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("DXIL PS compile failed");
    let ps_opt = check_spirv_and_double_opt(&ps_spv.spirv.words, "e492_dxil_ps");
    let ps_insts = iter_spv(&ps_opt);
    let ps_ifaces = entry_point_ifaces(&ps_insts);
    assert!(has_cap(&ps_insts, CAP_GEOMETRY));
    assert!(has_cap(&ps_insts, CAP_MULTI_VIEWPORT));
    assert!(has_cap(&ps_insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_cap(&ps_insts, CAP_FRAGMENT_BARYCENTRIC_KHR));
    assert!(has_ext(&ps_insts, "SPV_KHR_fragment_shader_barycentric"));
    for builtin in [
        BUILTIN_LAYER,
        BUILTIN_VIEWPORT_INDEX,
        BUILTIN_SAMPLE_ID,
        BUILTIN_FRONT_FACING,
        BUILTIN_BARY_COORD_KHR,
    ] {
        let vid = find_builtin_var(&ps_insts, builtin)
            .unwrap_or_else(|| panic!("DXIL PS missing BuiltIn {builtin}"));
        assert!(
            ps_ifaces.contains(&vid),
            "DXIL PS BuiltIn {builtin} var %{vid} missing from OpEntryPoint interface"
        );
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

fn wrap_fuzz_stage(target: &str, decls: &str, body: &str, case_i: usize) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "CSMain",
            format!(
                "{decls}\n[numthreads(16, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    uint idx = dtid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
            ),
        ),
        "ps_6_6" => {
            if case_i % 2 == 0 {
                (
                    "PSMain",
                    format!(
                        "{decls}\nstruct PSIn {{ float4 pos : SV_Position; uint rt : SV_RenderTargetArrayIndex; uint vp : SV_ViewportArrayIndex; uint si : SV_SampleIndex; bool ff : SV_IsFrontFace; float3 bary : SV_Barycentrics; }};\nfloat4 PSMain(PSIn pin) : SV_Target0 {{\n    uint idx = (uint)pin.pos.x + pin.rt + pin.vp + pin.si;\n    float4 outv = float4(pin.bary.x, pin.bary.y, pin.bary.z, pin.ff ? 1.0 : 0.0);\n{body}\n    gOut[idx] = outv;\n    return outv;\n}}\n"
                    ),
                )
            } else {
                (
                    "PSMain",
                    format!(
                        "{decls}\nfloat4 PSMain(float4 pos : SV_Position, uint si : SV_SampleIndex, bool ff : SV_IsFrontFace) : SV_Target0 {{\n    uint idx = (uint)pos.x + si;\n    float4 outv = float4(0.0, 0.0, ff ? 1.0 : 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    return outv;\n}}\n"
                    ),
                )
            }
        }
        "ms_6_5" => (
            "MSMain",
            format!(
                "{decls}\nstruct MVert {{ float4 pos : SV_Position; }};\nstruct MPrim {{ uint rt : SV_RenderTargetArrayIndex; uint vp : SV_ViewportArrayIndex; }};\n[outputtopology(\"triangle\")]\n[numthreads(16, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MVert verts[3], out indices uint3 tris[1], out primitives MPrim prims[1]) {{\n    SetMeshOutputCounts(3, 1);\n    uint idx = gtid;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    if (gtid == 0u) {{\n        verts[0].pos = outv;\n        verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);\n        verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);\n        tris[0] = uint3(0, 1, 2);\n        prims[0].rt = idx & 3u;\n        prims[0].vp = (idx >> 1u) & 3u;\n    }}\n}}\n"
            ),
        ),
        "as_6_5" => (
            "ASMain",
            format!(
                "{decls}\nstruct Pay {{ float4 v; }};\ngroupshared Pay gPay;\n[numthreads(16, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    uint idx = gtid;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    gPay.v = outv;\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
            ),
        ),
        _ => (
            "RayGen",
            format!(
                "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint idx = 0u;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
            ),
        ),
    }
}

#[test]
fn entry492_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let cases_per_stage = 528usize;
    let mut rng = SplitMix64(0xE492_2026_1221_4920);
    let mut total = 0usize;

    let decls = r#"
StructuredBuffer<float4> gIn : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);
"#;

    let swizzles = ["xyzw", "wzyx", "yxwz", "zzww", "xxyy", "ywxz"];
    for target in stages {
        for case_i in 0..cases_per_stage {
            let mode = rng.pick(5);
            let swz = swizzles[rng.pick(swizzles.len())];
            let k = (1 + rng.pick(7)) as u32;
            let body = match mode {
                0 => format!(
                    "    float4 v = gIn[idx].{swz};\n    uint4 b = WaveActiveBallot(v.x > 0.0);\n    outv = v + float4((float)(b.x & {k}u), (float)(b.y & 1u), 0.0, 1.0);"
                ),
                1 => format!(
                    "    float4 v = gIn[idx].{swz};\n    float s = WaveReadLaneAt(v.x, {k}u & 3u);\n    outv = float4(s, v.y, v.z, v.w);"
                ),
                2 => "    float4 v = gIn[idx];\n    float qx = QuadReadAcrossX(v.x);\n    float qy = QuadReadAcrossY(v.y);\n    outv = float4(qx, qy, v.z, v.w);".to_owned(),
                3 => format!(
                    "    float4 v = gIn[idx].{swz};\n    if ((idx & {k}u) != 0u) {{\n        outv = outv + v;\n    }} else {{\n        outv = outv + v.wzyx;\n    }}"
                ),
                _ => format!(
                    "    float4 v = gIn[idx];\n    [loop] for (uint j = 0u; j < 2u; ++j) {{\n        v = v.{swz};\n    }}\n    outv = outv + v;"
                ),
            };
            let (entry, src) = wrap_fuzz_stage(target, decls, &body, case_i);
            let label = format!("e492_fuzz_{target}_{case_i}");
            let compiled = compile_hlsl_to_spirv(
                &src,
                &HlslCompileOptions {
                    source_name: &label,
                    entry_point: entry,
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
            .unwrap_or_else(|e| panic!("[{label}] compile failed: {e}"));
            let _ = check_spirv_and_double_opt(&compiled.spirv.words, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
