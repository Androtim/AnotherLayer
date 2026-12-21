//! Entry #518 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (`OpTraceRayKHR` (4445), `OpRayQuery*KHR`
//!    (4473, 4474, 4476, 4477, 4479, 6018, 6024), `OpEmitMeshTasksEXT` (5294),
//!    `OpSetMeshOutputsEXT` (5295), and `OpEmitVertex` (218) / `OpEndPrimitive` (219)).
//! 2. Strengthened `validate_spirv` Rule B (`OpExtInstImport` (11) tracking and
//!    `GLSL.std.450` `OpExtInst` (12) opcode, arity, and scalar/vector/matrix/struct
//!    type hygiene).
//! 3. Cross-stage SM5, DX12U, and binary DXIL parity tests exercising ray-query,
//!    `TraceRay`, mesh/task, geometry, and core `GLSL.std.450` math intrinsics.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`) verifying pre-opt valid, post-opt valid,
//!    double-opt byte-for-byte idempotent, and zero panics.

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
const OP_EXT_INST_IMPORT: u16 = 11;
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
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_DECORATE: u16 = 71;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Storage Classes
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

// Execution Models & Modes
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;

// GLSL.std.450 opcodes
const GLSL_ROUND: u32 = 1;
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_SABS: u32 = 5;
const GLSL_FSIGN: u32 = 6;
const GLSL_SSIGN: u32 = 7;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_RADIANS: u32 = 11;
const GLSL_DEGREES: u32 = 12;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_TAN: u32 = 15;
const GLSL_ASIN: u32 = 16;
const GLSL_ACOS: u32 = 17;
const GLSL_ATAN: u32 = 18;
const GLSL_SINH: u32 = 19;
const GLSL_COSH: u32 = 20;
const GLSL_TANH: u32 = 21;
const GLSL_POW: u32 = 26;
const GLSL_EXP: u32 = 27;
const GLSL_LOG: u32 = 28;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_DETERMINANT: u32 = 33;
const GLSL_MATRIX_INVERSE: u32 = 34;
const GLSL_MODF_STRUCT: u32 = 36;
const GLSL_FMIN: u32 = 37;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FCLAMP: u32 = 43;
const GLSL_UCLAMP: u32 = 44;
const GLSL_SCLAMP: u32 = 45;
const GLSL_FMIX: u32 = 46;
const GLSL_STEP: u32 = 48;
const GLSL_SMOOTH_STEP: u32 = 49;
const GLSL_FMA: u32 = 50;
const GLSL_FREXP_STRUCT: u32 = 52;
const GLSL_LDEXP: u32 = 53;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_LENGTH: u32 = 66;
const GLSL_DISTANCE: u32 = 67;
const GLSL_CROSS: u32 = 68;
const GLSL_NORMALIZE: u32 = 69;
const GLSL_REFLECT: u32 = 71;
const GLSL_REFRACT: u32 = 72;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;

fn push_inst(words: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    words.push((wc << 16) | u32::from(op));
    words.extend_from_slice(ops);
}

fn encode_str(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn finalize_module(bound: u32, body: Vec<u32>) -> Vec<u32> {
    let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0];
    w.extend(body);
    w
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    opt1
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
    .unwrap_or_else(|e| panic!("[{name}] compile failed ({target}/{entry}): {e}\n{src}"))
    .spirv
    .words
}

type NegFn<'a> = (&'a str, Box<dyn Fn(&mut Vec<u32>)>, &'a str);

/// Ray-tracing module builder:
///   %1 void, %2 bool, %3 u32, %4 f32, %5 vec2f32, %6 vec3f32, %7 as_t,
///   %8 ptr_uc_as, %9 ptr_payload_f32, %10 ptr_wg_f32, %11 fn_void
///   %20 u32(0), %21 u32(0xFF), %22 f32(0.0), %23 f32(1.0),
///   %24 vec2f32(0,0), %25 vec3f32(0,0,0), %26 vec3f32(0,0,1)
///   %30 as_var (UC), %31 payload_var (SC = payload_sc), %32 wg_var (WG)
///   %40 main, %50 entry_lbl, %60 accel_loaded
fn build_rt_module(
    caps: &[u32],
    exts: &[&str],
    exec_model: u32,
    payload_sc: u32,
    body_fn: impl FnOnce(&mut Vec<u32>),
) -> Vec<u32> {
    let mut b = Vec::new();
    for &cap in caps {
        push_inst(&mut b, OP_CAPABILITY, &[cap]);
    }
    for &ext in exts {
        push_inst(&mut b, OP_EXTENSION, &encode_str(ext));
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![exec_model, 40];
    ep.extend(encode_str("main"));
    ep.push(30);
    ep.push(31);
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(&mut b, OP_DECORATE, &[30, DEC_DESCRIPTOR_SET, 0]);
    push_inst(&mut b, OP_DECORATE, &[30, DEC_BINDING, 0]);

    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_BOOL, &[2]);
    push_inst(&mut b, OP_TYPE_INT, &[3, 32, 0]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[4, 32]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[5, 4, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[6, 4, 3]);
    push_inst(&mut b, OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[7]);
    push_inst(&mut b, OP_TYPE_POINTER, &[8, SC_UNIFORM_CONSTANT, 7]);
    push_inst(&mut b, OP_TYPE_POINTER, &[9, payload_sc, 4]);
    push_inst(&mut b, OP_TYPE_POINTER, &[10, SC_WORKGROUP, 4]);
    push_inst(&mut b, OP_TYPE_FUNCTION, &[11, 1]);

    push_inst(&mut b, OP_CONSTANT, &[3, 20, 0]);
    push_inst(&mut b, OP_CONSTANT, &[3, 21, 0xFF]);
    push_inst(&mut b, OP_CONSTANT, &[4, 22, 0.0f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT, &[4, 23, 1.0f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[5, 24, 22, 22]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[6, 25, 22, 22, 22]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[6, 26, 22, 22, 23]);

    push_inst(&mut b, OP_VARIABLE, &[8, 30, SC_UNIFORM_CONSTANT]);
    push_inst(&mut b, OP_VARIABLE, &[9, 31, payload_sc]);
    push_inst(&mut b, OP_VARIABLE, &[10, 32, SC_WORKGROUP]);

    push_inst(&mut b, OP_FUNCTION, &[1, 40, 0, 11]);
    push_inst(&mut b, OP_LABEL, &[50]);
    push_inst(&mut b, OP_LOAD, &[7, 60, 30]);
    body_fn(&mut b);
    push_inst(&mut b, OP_RETURN, &[]);
    push_inst(&mut b, OP_FUNCTION_END, &[]);
    finalize_module(200, b)
}

/// RayQuery compute module builder:
///   %1 void, %2 bool, %3 u32, %4 i32, %5 f32, %6 vec2f32, %7 vec3f32,
///   %8 rq_t, %9 as_t, %10 ptr_fn_rq, %11 ptr_fn_u32, %12 ptr_uc_as, %13 fn_void
///   %20 u32(0), %21 u32(0xFF), %22 f32(0.0), %23 f32(1.0),
///   %24 vec2f32(0,0), %25 vec3f32(0,0,0), %26 vec3f32(0,0,1)
///   %30 as_var (UC), %40 main, %50 entry_lbl,
///   %51 rq_var (Function), %52 bad_rq_var (Function u32*), %60 accel_loaded
fn build_rq_module(caps: &[u32], exts: &[&str], body_fn: impl FnOnce(&mut Vec<u32>)) -> Vec<u32> {
    let mut b = Vec::new();
    for &cap in caps {
        push_inst(&mut b, OP_CAPABILITY, &[cap]);
    }
    for &ext in exts {
        push_inst(&mut b, OP_EXTENSION, &encode_str(ext));
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 40];
    ep.extend(encode_str("main"));
    ep.push(30);
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[40, EXEC_MODE_LOCAL_SIZE, 8, 1, 1],
    );
    push_inst(&mut b, OP_DECORATE, &[30, DEC_DESCRIPTOR_SET, 0]);
    push_inst(&mut b, OP_DECORATE, &[30, DEC_BINDING, 0]);

    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_BOOL, &[2]);
    push_inst(&mut b, OP_TYPE_INT, &[3, 32, 0]);
    push_inst(&mut b, OP_TYPE_INT, &[4, 32, 1]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[5, 32]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[6, 5, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[7, 5, 3]);
    push_inst(&mut b, OP_TYPE_RAY_QUERY_KHR, &[8]);
    push_inst(&mut b, OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[9]);
    push_inst(&mut b, OP_TYPE_POINTER, &[10, SC_FUNCTION, 8]);
    push_inst(&mut b, OP_TYPE_POINTER, &[11, SC_FUNCTION, 3]);
    push_inst(&mut b, OP_TYPE_POINTER, &[12, SC_UNIFORM_CONSTANT, 9]);
    push_inst(&mut b, OP_TYPE_FUNCTION, &[13, 1]);

    push_inst(&mut b, OP_CONSTANT, &[3, 20, 0]);
    push_inst(&mut b, OP_CONSTANT, &[3, 21, 0xFF]);
    push_inst(&mut b, OP_CONSTANT, &[5, 22, 0.0f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT, &[5, 23, 1.0f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[6, 24, 22, 22]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[7, 25, 22, 22, 22]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[7, 26, 22, 22, 23]);

    push_inst(&mut b, OP_VARIABLE, &[12, 30, SC_UNIFORM_CONSTANT]);

    push_inst(&mut b, OP_FUNCTION, &[1, 40, 0, 13]);
    push_inst(&mut b, OP_LABEL, &[50]);
    push_inst(&mut b, OP_VARIABLE, &[10, 51, SC_FUNCTION]);
    push_inst(&mut b, OP_VARIABLE, &[11, 52, SC_FUNCTION]);
    push_inst(&mut b, OP_LOAD, &[9, 60, 30]);
    body_fn(&mut b);
    push_inst(&mut b, OP_RETURN, &[]);
    push_inst(&mut b, OP_FUNCTION_END, &[]);
    finalize_module(200, b)
}

#[test]
fn entry518_validator_trace_ray_and_ray_query_pos_and_neg() {
    // Positive OpTraceRayKHR with RayPayloadKHR and IncomingRayPayloadKHR.
    let pos_rg = build_rt_module(
        &[CAP_SHADER, CAP_RAY_TRACING_KHR],
        &["SPV_KHR_ray_tracing"],
        EXEC_MODEL_RAY_GENERATION_KHR,
        SC_RAY_PAYLOAD_KHR,
        |b| {
            push_inst(
                b,
                OP_TRACE_RAY_KHR,
                &[60, 20, 21, 20, 20, 20, 25, 22, 26, 23, 31],
            );
        },
    );
    validate_spirv(&pos_rg).expect("valid OpTraceRayKHR with RayPayloadKHR");

    let pos_ch = build_rt_module(
        &[CAP_SHADER, CAP_RAY_TRACING_KHR],
        &["SPV_KHR_ray_tracing"],
        EXEC_MODEL_CLOSEST_HIT_KHR,
        SC_INCOMING_RAY_PAYLOAD_KHR,
        |b| {
            push_inst(
                b,
                OP_TRACE_RAY_KHR,
                &[60, 20, 21, 20, 20, 20, 25, 22, 26, 23, 31],
            );
        },
    );
    validate_spirv(&pos_ch).expect("valid OpTraceRayKHR with IncomingRayPayloadKHR");

    // Negative OpTraceRayKHR cases.
    let missing_rt_cap = build_rt_module(
        &[CAP_SHADER],
        &["SPV_KHR_ray_tracing"],
        EXEC_MODEL_RAY_GENERATION_KHR,
        SC_RAY_PAYLOAD_KHR,
        |b| {
            push_inst(
                b,
                OP_TRACE_RAY_KHR,
                &[60, 20, 21, 20, 20, 20, 25, 22, 26, 23, 31],
            );
        },
    );
    assert!(validate_spirv(&missing_rt_cap).is_err());

    let rt_neg: Vec<NegFn<'_>> = vec![
        (
            "trace_arity_10",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 20, 20, 25, 22, 26, 23],
                );
            }),
            "11 operands",
        ),
        (
            "trace_bad_accel",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[20, 20, 21, 20, 20, 20, 25, 22, 26, 23, 31],
                );
            }),
            "OpTypeAccelerationStructureKHR",
        ),
        (
            "trace_float_ray_flags",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 22, 21, 20, 20, 20, 25, 22, 26, 23, 31],
                );
            }),
            "RayFlags",
        ),
        (
            "trace_float_cull_mask",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 22, 20, 20, 20, 25, 22, 26, 23, 31],
                );
            }),
            "CullMask",
        ),
        (
            "trace_float_sbt_offset",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 22, 20, 20, 25, 22, 26, 23, 31],
                );
            }),
            "SBTOffset",
        ),
        (
            "trace_float_sbt_stride",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 22, 20, 25, 22, 26, 23, 31],
                );
            }),
            "SBTStride",
        ),
        (
            "trace_float_miss_index",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 20, 22, 25, 22, 26, 23, 31],
                );
            }),
            "MissIndex",
        ),
        (
            "trace_vec2_origin",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 20, 20, 24, 22, 26, 23, 31],
                );
            }),
            "RayOrigin",
        ),
        (
            "trace_vec2_dir",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 20, 20, 25, 22, 24, 23, 31],
                );
            }),
            "RayDirection",
        ),
        (
            "trace_int_tmin",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 20, 20, 25, 20, 26, 23, 31],
                );
            }),
            "Tmin",
        ),
        (
            "trace_int_tmax",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 20, 20, 25, 22, 26, 20, 31],
                );
            }),
            "Tmax",
        ),
        (
            "trace_non_ptr_payload",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 20, 20, 25, 22, 26, 23, 22],
                );
            }),
            "OpTypePointer",
        ),
        (
            "trace_wrong_sc_payload",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_TRACE_RAY_KHR,
                    &[60, 20, 21, 20, 20, 20, 25, 22, 26, 23, 32],
                );
            }),
            "RayPayloadKHR",
        ),
    ];
    for (name, body, want) in rt_neg {
        let m = build_rt_module(
            &[CAP_SHADER, CAP_RAY_TRACING_KHR],
            &["SPV_KHR_ray_tracing"],
            EXEC_MODEL_RAY_GENERATION_KHR,
            SC_RAY_PAYLOAD_KHR,
            body,
        );
        let err = validate_spirv(&m)
            .unwrap_err_or_else(|_| panic!("TraceRay negative case [{name}] should fail"));
        assert!(
            err.message().contains(want),
            "[{name}] expected error containing '{want}', got: {}",
            err.message()
        );
    }

    // Positive OpRayQuery*KHR covering all 7 Rule A opcodes.
    let pos_rq = build_rq_module(
        &[CAP_SHADER, CAP_RAY_QUERY_KHR],
        &["SPV_KHR_ray_query"],
        |b| {
            push_inst(
                b,
                OP_RAY_QUERY_INITIALIZE_KHR,
                &[51, 60, 20, 21, 25, 22, 26, 23],
            );
            push_inst(b, OP_RAY_QUERY_PROCEED_KHR, &[2, 70, 51]);
            push_inst(b, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[51]);
            push_inst(b, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR, &[3, 71, 51, 20]);
            push_inst(b, OP_RAY_QUERY_GET_INTERSECTION_T_KHR, &[5, 72, 51, 20]);
            push_inst(
                b,
                OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                &[6, 73, 51, 20],
            );
            push_inst(b, OP_RAY_QUERY_TERMINATE_KHR, &[51]);
        },
    );
    validate_spirv(&pos_rq).expect("all positive OpRayQuery*KHR ops must pass");

    let rq_neg: Vec<NegFn<'_>> = vec![
        (
            "rq_non_ptr",
            Box::new(|b| push_inst(b, OP_RAY_QUERY_PROCEED_KHR, &[2, 70, 20])),
            "non-pointer",
        ),
        (
            "rq_wrong_pointee",
            Box::new(|b| push_inst(b, OP_RAY_QUERY_TERMINATE_KHR, &[52])),
            "OpTypeRayQueryKHR",
        ),
        (
            "rq_init_bad_accel",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[51, 20, 20, 21, 25, 22, 26, 23],
                );
            }),
            "OpTypeAccelerationStructureKHR",
        ),
        (
            "rq_init_float_flags",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[51, 60, 22, 21, 25, 22, 26, 23],
                );
            }),
            "RayFlags",
        ),
        (
            "rq_init_vec2_origin",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[51, 60, 20, 21, 24, 22, 26, 23],
                );
            }),
            "RayOrigin",
        ),
        (
            "rq_init_int_tmax",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[51, 60, 20, 21, 25, 22, 26, 20],
                );
            }),
            "TMax",
        ),
        (
            "rq_init_arity_7",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[51, 60, 20, 21, 25, 22, 26],
                );
            }),
            "8 operands",
        ),
        (
            "rq_terminate_arity_2",
            Box::new(|b| push_inst(b, OP_RAY_QUERY_TERMINATE_KHR, &[51, 51])),
            "1 operand",
        ),
        (
            "rq_confirm_arity_0",
            Box::new(|b| push_inst(b, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[])),
            "1 operand",
        ),
        (
            "rq_proceed_bad_res",
            Box::new(|b| push_inst(b, OP_RAY_QUERY_PROCEED_KHR, &[3, 70, 51])),
            "OpTypeBool",
        ),
        (
            "rq_get_type_bad_res",
            Box::new(|b| push_inst(b, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR, &[5, 71, 51, 20])),
            "scalar 32-bit integer",
        ),
        (
            "rq_get_type_bad_inter",
            Box::new(|b| push_inst(b, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR, &[3, 71, 51, 22])),
            "Intersection",
        ),
        (
            "rq_get_t_bad_res",
            Box::new(|b| push_inst(b, OP_RAY_QUERY_GET_INTERSECTION_T_KHR, &[3, 72, 51, 20])),
            "scalar f32",
        ),
        (
            "rq_get_bary_bad_res",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                    &[7, 73, 51, 20],
                );
            }),
            "vec2 of f32",
        ),
        (
            "rq_get_bary_arity_5",
            Box::new(|b| {
                push_inst(
                    b,
                    OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                    &[6, 73, 51, 20, 20],
                );
            }),
            "4 operands",
        ),
    ];
    for (name, body, want) in rq_neg {
        let m = build_rq_module(
            &[CAP_SHADER, CAP_RAY_QUERY_KHR],
            &["SPV_KHR_ray_query"],
            body,
        );
        let err = validate_spirv(&m)
            .unwrap_err_or_else(|_| panic!("RayQuery negative case [{name}] should fail"));
        assert!(
            err.message().contains(want),
            "[{name}] expected error containing '{want}', got: {}",
            err.message()
        );
    }
}

trait UnwrapErrOrElse<T, E> {
    fn unwrap_err_or_else(self, f: impl FnOnce(T) -> E) -> E;
}

impl<T, E> UnwrapErrOrElse<T, E> for Result<T, E> {
    fn unwrap_err_or_else(self, f: impl FnOnce(T) -> E) -> E {
        match self {
            Ok(v) => f(v),
            Err(e) => e,
        }
    }
}

fn build_mesh_or_geo_module(
    caps: &[u32],
    exts: &[&str],
    exec_model: u32,
    exec_modes: &[(u32, &[u32])],
    body_fn: impl FnOnce(&mut Vec<u32>),
) -> Vec<u32> {
    let mut b = Vec::new();
    for &cap in caps {
        push_inst(&mut b, OP_CAPABILITY, &[cap]);
    }
    for &ext in exts {
        push_inst(&mut b, OP_EXTENSION, &encode_str(ext));
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![exec_model, 40];
    ep.extend(encode_str("main"));
    if exec_model == EXEC_MODEL_TASK_EXT {
        ep.push(30);
    }
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    for &(mode, extra) in exec_modes {
        let mut mops = vec![40, mode];
        mops.extend_from_slice(extra);
        push_inst(&mut b, OP_EXECUTION_MODE, &mops);
    }
    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_INT, &[2, 32, 0]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
    push_inst(
        &mut b,
        OP_TYPE_POINTER,
        &[4, SC_TASK_PAYLOAD_WORKGROUP_EXT, 2],
    );
    push_inst(&mut b, OP_TYPE_POINTER, &[5, SC_WORKGROUP, 2]);
    push_inst(&mut b, OP_TYPE_FUNCTION, &[6, 1]);

    push_inst(&mut b, OP_CONSTANT, &[2, 20, 1]);
    push_inst(&mut b, OP_CONSTANT, &[3, 21, 1.0f32.to_bits()]);
    push_inst(&mut b, OP_VARIABLE, &[4, 30, SC_TASK_PAYLOAD_WORKGROUP_EXT]);
    push_inst(&mut b, OP_VARIABLE, &[5, 31, SC_WORKGROUP]);

    push_inst(&mut b, OP_FUNCTION, &[1, 40, 0, 6]);
    push_inst(&mut b, OP_LABEL, &[50]);
    body_fn(&mut b);
    push_inst(&mut b, OP_FUNCTION_END, &[]);
    finalize_module(100, b)
}

#[test]
fn entry518_validator_mesh_task_and_geometry_pos_and_neg() {
    let task_modes = &[(EXEC_MODE_LOCAL_SIZE, &[32u32, 1, 1][..])];
    let mesh_modes = &[
        (EXEC_MODE_LOCAL_SIZE, &[32u32, 1, 1][..]),
        (EXEC_MODE_OUTPUT_VERTICES, &[64u32][..]),
        (EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[32u32][..]),
        (EXEC_MODE_OUTPUT_TRIANGLES_EXT, &[][..]),
    ];
    let geo_modes = &[(EXEC_MODE_OUTPUT_VERTICES, &[3u32][..])];

    let pos_task_3 = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_MESH_SHADING_EXT],
        &["SPV_EXT_mesh_shader"],
        EXEC_MODEL_TASK_EXT,
        task_modes,
        |b| push_inst(b, OP_EMIT_MESH_TASKS_EXT, &[20, 20, 20]),
    );
    validate_spirv(&pos_task_3).expect("valid 3-arg OpEmitMeshTasksEXT");

    let pos_task_4 = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_MESH_SHADING_EXT],
        &["SPV_EXT_mesh_shader"],
        EXEC_MODEL_TASK_EXT,
        task_modes,
        |b| push_inst(b, OP_EMIT_MESH_TASKS_EXT, &[20, 20, 20, 30]),
    );
    validate_spirv(&pos_task_4).expect("valid 4-arg OpEmitMeshTasksEXT");

    let pos_mesh = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_MESH_SHADING_EXT],
        &["SPV_EXT_mesh_shader"],
        EXEC_MODEL_MESH_EXT,
        mesh_modes,
        |b| {
            push_inst(b, OP_SET_MESH_OUTPUTS_EXT, &[20, 20]);
            push_inst(b, OP_RETURN, &[]);
        },
    );
    validate_spirv(&pos_mesh).expect("valid OpSetMeshOutputsEXT");

    let pos_geo = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_GEOMETRY],
        &[],
        EXEC_MODEL_GEOMETRY,
        geo_modes,
        |b| {
            push_inst(b, OP_EMIT_VERTEX, &[]);
            push_inst(b, OP_END_PRIMITIVE, &[]);
            push_inst(b, OP_RETURN, &[]);
        },
    );
    validate_spirv(&pos_geo).expect("valid OpEmitVertex/OpEndPrimitive");

    // Negative Mesh/Task cases.
    let task_no_cap = build_mesh_or_geo_module(
        &[CAP_SHADER],
        &["SPV_EXT_mesh_shader"],
        EXEC_MODEL_TASK_EXT,
        task_modes,
        |b| push_inst(b, OP_EMIT_MESH_TASKS_EXT, &[20, 20, 20]),
    );
    assert!(validate_spirv(&task_no_cap).is_err());

    let task_float_count = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_MESH_SHADING_EXT],
        &["SPV_EXT_mesh_shader"],
        EXEC_MODEL_TASK_EXT,
        task_modes,
        |b| push_inst(b, OP_EMIT_MESH_TASKS_EXT, &[21, 20, 20]),
    );
    assert!(validate_spirv(&task_float_count)
        .unwrap_err()
        .message()
        .contains("scalar 32-bit integer"));

    let task_bad_payload_sc = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_MESH_SHADING_EXT],
        &["SPV_EXT_mesh_shader"],
        EXEC_MODEL_TASK_EXT,
        task_modes,
        |b| push_inst(b, OP_EMIT_MESH_TASKS_EXT, &[20, 20, 20, 31]),
    );
    assert!(validate_spirv(&task_bad_payload_sc)
        .unwrap_err()
        .message()
        .contains("TaskPayloadWorkgroupEXT"));

    let mesh_float_count = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_MESH_SHADING_EXT],
        &["SPV_EXT_mesh_shader"],
        EXEC_MODEL_MESH_EXT,
        mesh_modes,
        |b| {
            push_inst(b, OP_SET_MESH_OUTPUTS_EXT, &[20, 21]);
            push_inst(b, OP_RETURN, &[]);
        },
    );
    assert!(validate_spirv(&mesh_float_count)
        .unwrap_err()
        .message()
        .contains("scalar 32-bit integer"));

    // Negative Geometry cases.
    let geo_no_cap =
        build_mesh_or_geo_module(&[CAP_SHADER], &[], EXEC_MODEL_GEOMETRY, geo_modes, |b| {
            push_inst(b, OP_EMIT_VERTEX, &[]);
            push_inst(b, OP_RETURN, &[]);
        });
    assert!(validate_spirv(&geo_no_cap).is_err());

    let geo_emit_extra_op = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_GEOMETRY],
        &[],
        EXEC_MODEL_GEOMETRY,
        geo_modes,
        |b| {
            push_inst(b, OP_EMIT_VERTEX, &[20]);
            push_inst(b, OP_RETURN, &[]);
        },
    );
    assert!(validate_spirv(&geo_emit_extra_op)
        .unwrap_err()
        .message()
        .contains("0 operands"));

    let geo_end_extra_op = build_mesh_or_geo_module(
        &[CAP_SHADER, CAP_GEOMETRY],
        &[],
        EXEC_MODEL_GEOMETRY,
        geo_modes,
        |b| {
            push_inst(b, OP_END_PRIMITIVE, &[20]);
            push_inst(b, OP_RETURN, &[]);
        },
    );
    assert!(validate_spirv(&geo_end_extra_op)
        .unwrap_err()
        .message()
        .contains("0 operands"));
}

/// GLSL.std.450 module builder:
///   %1 void, %2 i32, %3 u32, %4 f32, %5 vec2f32, %6 vec3f32, %7 vec4f32,
///   %8 vec2i32, %9 vec3i32, %10 mat3x3f32, %11 mat2x3f32 (2 cols of vec3),
///   %12 struct{f32, f32} (ModfStruct), %13 struct{f32, i32} (FrexpStruct),
///   %14 struct{f32, f32, f32} (bad), %15 fn_void
///   %18 GLSL.std.450 import, %19 NonSemantic.Dummy import
///   %20 i32(2), %21 u32(3), %22 f32(1.5), %23 vec2f32, %24 vec3f32, %25 vec4f32,
///   %26 vec2i32, %27 vec3i32, %28 mat3x3f32, %29 mat2x3f32
fn build_glsl_module(import_glsl: bool, body_fn: impl FnOnce(&mut Vec<u32>)) -> Vec<u32> {
    let mut b = Vec::new();
    push_inst(&mut b, OP_CAPABILITY, &[CAP_SHADER]);
    if import_glsl {
        let mut ops = vec![18];
        ops.extend(encode_str("GLSL.std.450"));
        push_inst(&mut b, OP_EXT_INST_IMPORT, &ops);
    }
    let mut ns_ops = vec![19];
    ns_ops.extend(encode_str("NonSemantic.Dummy"));
    push_inst(&mut b, OP_EXT_INST_IMPORT, &ns_ops);
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 40];
    ep.extend(encode_str("main"));
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[40, EXEC_MODE_LOCAL_SIZE, 8, 1, 1],
    );

    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_INT, &[2, 32, 1]);
    push_inst(&mut b, OP_TYPE_INT, &[3, 32, 0]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[4, 32]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[5, 4, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[6, 4, 3]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[7, 4, 4]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[8, 2, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[9, 2, 3]);
    push_inst(&mut b, OP_TYPE_MATRIX, &[10, 6, 3]);
    push_inst(&mut b, OP_TYPE_MATRIX, &[11, 6, 2]);
    push_inst(&mut b, OP_TYPE_STRUCT, &[12, 4, 4]);
    push_inst(&mut b, OP_TYPE_STRUCT, &[13, 4, 2]);
    push_inst(&mut b, OP_TYPE_STRUCT, &[14, 4, 4, 4]);
    push_inst(&mut b, OP_TYPE_FUNCTION, &[15, 1]);

    push_inst(&mut b, OP_CONSTANT, &[2, 20, 2]);
    push_inst(&mut b, OP_CONSTANT, &[3, 21, 3]);
    push_inst(&mut b, OP_CONSTANT, &[4, 22, 1.5f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[5, 23, 22, 22]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[6, 24, 22, 22, 22]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[7, 25, 22, 22, 22, 22]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[8, 26, 20, 20]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[9, 27, 20, 20, 20]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[10, 28, 24, 24, 24]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[11, 29, 24, 24]);

    push_inst(&mut b, OP_FUNCTION, &[1, 40, 0, 15]);
    push_inst(&mut b, OP_LABEL, &[50]);
    body_fn(&mut b);
    push_inst(&mut b, OP_RETURN, &[]);
    push_inst(&mut b, OP_FUNCTION_END, &[]);
    finalize_module(300, b)
}

#[test]
fn entry518_validator_glsl_extinst_pos_and_neg() {
    let pos = build_glsl_module(true, |b| {
        let mut id = 70u32;
        let mut next = || {
            let v = id;
            id += 1;
            v
        };
        for op in [
            GLSL_ROUND,
            GLSL_ROUND_EVEN,
            GLSL_TRUNC,
            GLSL_FABS,
            GLSL_FSIGN,
            GLSL_FLOOR,
            GLSL_CEIL,
            GLSL_FRACT,
            GLSL_RADIANS,
            GLSL_DEGREES,
            GLSL_SIN,
            GLSL_COS,
            GLSL_TAN,
            GLSL_ASIN,
            GLSL_ACOS,
            GLSL_ATAN,
            GLSL_SINH,
            GLSL_COSH,
            GLSL_TANH,
            GLSL_EXP,
            GLSL_LOG,
            GLSL_EXP2,
            GLSL_LOG2,
            GLSL_SQRT,
            GLSL_INVERSE_SQRT,
            GLSL_NORMALIZE,
        ] {
            push_inst(b, OP_EXT_INST, &[4, next(), 18, op, 22]);
        }
        for op in [
            GLSL_SABS,
            GLSL_SSIGN,
            GLSL_FIND_I_LSB,
            GLSL_FIND_S_MSB,
            GLSL_FIND_U_MSB,
        ] {
            push_inst(b, OP_EXT_INST, &[2, next(), 18, op, 20]);
        }
        for op in [GLSL_POW, GLSL_FMIN, GLSL_FMAX, GLSL_STEP, GLSL_REFLECT] {
            push_inst(b, OP_EXT_INST, &[4, next(), 18, op, 22, 22]);
        }
        for op in [GLSL_UMIN, GLSL_UMAX] {
            push_inst(b, OP_EXT_INST, &[3, next(), 18, op, 21, 21]);
        }
        for op in [GLSL_SMIN, GLSL_SMAX] {
            push_inst(b, OP_EXT_INST, &[2, next(), 18, op, 20, 20]);
        }
        for op in [GLSL_FCLAMP, GLSL_FMIX, GLSL_SMOOTH_STEP, GLSL_FMA] {
            push_inst(b, OP_EXT_INST, &[4, next(), 18, op, 22, 22, 22]);
        }
        push_inst(b, OP_EXT_INST, &[3, next(), 18, GLSL_UCLAMP, 21, 21, 21]);
        push_inst(b, OP_EXT_INST, &[2, next(), 18, GLSL_SCLAMP, 20, 20, 20]);
        push_inst(b, OP_EXT_INST, &[4, next(), 18, GLSL_DETERMINANT, 28]);
        push_inst(b, OP_EXT_INST, &[10, next(), 18, GLSL_MATRIX_INVERSE, 28]);
        push_inst(b, OP_EXT_INST, &[4, next(), 18, GLSL_LENGTH, 24]);
        push_inst(b, OP_EXT_INST, &[4, next(), 18, GLSL_DISTANCE, 24, 24]);
        push_inst(b, OP_EXT_INST, &[6, next(), 18, GLSL_CROSS, 24, 24]);
        push_inst(b, OP_EXT_INST, &[6, next(), 18, GLSL_REFRACT, 24, 24, 22]);
        push_inst(b, OP_EXT_INST, &[4, next(), 18, GLSL_LDEXP, 22, 20]);
        push_inst(b, OP_EXT_INST, &[6, next(), 18, GLSL_LDEXP, 24, 27]);
        push_inst(b, OP_EXT_INST, &[3, next(), 18, GLSL_PACK_HALF_2X16, 23]);
        push_inst(b, OP_EXT_INST, &[5, next(), 18, GLSL_UNPACK_HALF_2X16, 21]);
        push_inst(b, OP_EXT_INST, &[12, next(), 18, GLSL_MODF_STRUCT, 22]);
        push_inst(b, OP_EXT_INST, &[13, next(), 18, GLSL_FREXP_STRUCT, 22]);
        // Non-GLSL declared extension set should be accepted without GLSL rules.
        push_inst(b, OP_EXT_INST, &[1, next(), 19, 999, 20, 22]);
    });
    validate_spirv(&pos).expect("all positive GLSL.std.450 OpExtInst cases must pass");

    let neg_cases: Vec<NegFn<'_>> = vec![
        (
            "unknown_set",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 250, GLSL_SIN, 22])),
            "OpExtInstImport",
        ),
        (
            "ext_inst_too_short",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18])),
            "at least 4 operands",
        ),
        (
            "sin_wrong_arity",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_SIN, 22, 22])),
            "1 operand(s)",
        ),
        (
            "pow_wrong_arity",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_POW, 22])),
            "2 operand(s)",
        ),
        (
            "fma_wrong_arity",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_FMA, 22, 22])),
            "3 operand(s)",
        ),
        (
            "sin_int_arg",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[2, 70, 18, GLSL_SIN, 20])),
            "float",
        ),
        (
            "sabs_float_arg",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_SABS, 22])),
            "integer",
        ),
        (
            "find_ilsb_float_arg",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_FIND_I_LSB, 22])),
            "32-bit integer",
        ),
        (
            "smin_float_arg",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_SMIN, 22, 22])),
            "integer",
        ),
        (
            "uclamp_float_arg",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_UCLAMP, 22, 22, 22])),
            "integer",
        ),
        (
            "cross_vec2",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[5, 70, 18, GLSL_CROSS, 23, 23])),
            "3-component float vectors",
        ),
        (
            "cross_vec4",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[7, 70, 18, GLSL_CROSS, 25, 25])),
            "3-component float vectors",
        ),
        (
            "pack_half_vec3",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[3, 70, 18, GLSL_PACK_HALF_2X16, 24])),
            "vec2<f32>",
        ),
        (
            "pack_half_float_res",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_PACK_HALF_2X16, 23])),
            "scalar 32-bit int",
        ),
        (
            "unpack_half_float_arg",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[5, 70, 18, GLSL_UNPACK_HALF_2X16, 22])),
            "scalar 32-bit int",
        ),
        (
            "unpack_half_vec3_res",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[6, 70, 18, GLSL_UNPACK_HALF_2X16, 21])),
            "vec2<f32>",
        ),
        (
            "determinant_non_matrix",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_DETERMINANT, 22])),
            "square float matrix",
        ),
        (
            "determinant_non_square",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_DETERMINANT, 29])),
            "square float matrix",
        ),
        (
            "determinant_vec_res",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[5, 70, 18, GLSL_DETERMINANT, 28])),
            "scalar float element type",
        ),
        (
            "matinv_non_square",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[11, 70, 18, GLSL_MATRIX_INVERSE, 29])),
            "square float matrix",
        ),
        (
            "length_vec_res",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[6, 70, 18, GLSL_LENGTH, 24])),
            "scalar 32-bit float",
        ),
        (
            "distance_mismatch",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_DISTANCE, 24, 23])),
            "matching float operands",
        ),
        (
            "refract_vec_eta",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[6, 70, 18, GLSL_REFRACT, 24, 24, 24])),
            "eta operand",
        ),
        (
            "ldexp_float_exp",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_LDEXP, 22, 22])),
            "exp operand",
        ),
        (
            "ldexp_width_mismatch",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[6, 70, 18, GLSL_LDEXP, 24, 26])),
            "3 component(s)",
        ),
        (
            "modf_bad_struct",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[14, 70, 18, GLSL_MODF_STRUCT, 22])),
            "2 members matching",
        ),
        (
            "frexp_bad_struct",
            Box::new(|b| push_inst(b, OP_EXT_INST, &[12, 70, 18, GLSL_FREXP_STRUCT, 22])),
            "FrexpStruct",
        ),
    ];
    for (name, body, want) in neg_cases {
        let m = build_glsl_module(true, body);
        let err = validate_spirv(&m)
            .unwrap_err_or_else(|_| panic!("GLSL.std.450 negative case [{name}] should fail"));
        assert!(
            err.message().contains(want),
            "[{name}] expected error containing '{want}', got: {}",
            err.message()
        );
    }

    // Missing OpExtInstImport for ID 18 must fail even with valid operands.
    let no_import = build_glsl_module(false, |b| {
        push_inst(b, OP_EXT_INST, &[4, 70, 18, GLSL_SIN, 22]);
    });
    assert!(validate_spirv(&no_import)
        .unwrap_err()
        .message()
        .contains("OpExtInstImport"));
}

#[test]
fn entry518_sm5_dx12u_rt_mesh_geo_glsl_parity() {
    let math_hlsl = r#"
cbuffer Params : register(b0) {
    float4 gA;
    float4 gB;
    uint4 gU;
    int4 gI;
};
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    float x = gA.x + 0.1;
    float y = gB.x + 0.2;
    float s = round(x) + trunc(x) + floor(x) + ceil(x) + frac(x) + abs(x) + sign(x);
    float tr = sin(x) + cos(x) + tan(x) + asin(0.25) + acos(0.25) + atan(x);
    float hy = sinh(0.1) + cosh(0.1) + tanh(0.1) + exp(0.2) + log(1.5) + exp2(0.5) + log2(2.0);
    float pw = pow(max(abs(x), 0.1), 1.5) + sqrt(max(abs(y), 0.1)) + rsqrt(max(abs(y), 0.1));
    float cl = clamp(lerp(min(x, y), max(x, y), 0.5), 0.0, 2.0) + step(0.1, x) + smoothstep(0.0, 1.0, x);
    float fm = mad(x, y, s);
    float3 c = cross(gA.xyz, gB.xyz);
    float3 n = normalize(c + float3(0.0, 0.0, 1.0));
    float3 rf = reflect(n, float3(0.0, 1.0, 0.0));
    float3 rr = refract(n, float3(0.0, 1.0, 0.0), 0.75);
    float ln = length(rf) + distance(rf, rr);
    float fi = (float)(firstbitlow(gU.x | 1u) + firstbithigh(gU.y | 1u) + abs(gI.x));
    float ip = 0.0;
    float fr = modf(x + 1.25, ip);
    float fexp = 0.0;
    float mant = frexp(x + 1.5, fexp);
    float ld = ldexp(mant, (int)fexp);
    uint ph = f32tof16(x);
    float up = f16tof32(ph);
    float2x2 m = float2x2(1.0, 0.2, 0.3, 1.5);
    float det = determinant(m);
    gOut[dtid.x] = float4(tr + hy + pw, cl + fm + ln, fi + ip + fr + ld + up, det);
}
"#;
    for target in ["cs_5_0", "cs_6_6"] {
        let label = format!("e518_math_{target}");
        let spv = compile_hlsl(math_hlsl, "CSMain", target, &label);
        check_spirv_and_double_opt(&spv, &label);
    }

    let gs_hlsl = r#"
struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
[maxvertexcount(3)]
void GSMain(triangle VSOut input[3], inout TriangleStream<VSOut> stream) {
    stream.Append(input[0]);
    stream.Append(input[1]);
    stream.Append(input[2]);
    stream.RestartStrip();
}
"#;
    let gs_spv = compile_hlsl(gs_hlsl, "GSMain", "gs_5_0", "e518_gs_5_0");
    check_spirv_and_double_opt(&gs_spv, "e518_gs_5_0");

    let rq_hlsl = r#"
RaytracingAccelerationStructure gScene : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    RayDesc ray;
    ray.Origin = float3((float)dtid.x, 0.0, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.01;
    ray.TMax = 100.0;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFF, ray);
    q.Proceed();
    float t = q.CommittedRayT();
    float2 b = q.CommittedTriangleBarycentrics();
    uint st = q.CommittedStatus();
    gOut[dtid.x] = float4(t, b.x, b.y, (float)st);
}
"#;
    let rq_spv = compile_hlsl(rq_hlsl, "CSMain", "cs_6_5", "e518_rayquery_cs_6_5");
    check_spirv_and_double_opt(&rq_spv, "e518_rayquery_cs_6_5");

    let rt_hlsl = r#"
RaytracingAccelerationStructure gScene : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);
struct Pay { float4 color; };
[shader("raygeneration")]
void RayGenMain() {
    uint2 px = DispatchRaysIndex().xy;
    RayDesc ray;
    ray.Origin = float3((float)px.x, (float)px.y, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.01;
    ray.TMax = 100.0;
    Pay p;
    p.color = float4(0.0, 0.0, 0.0, 1.0);
    TraceRay(gScene, 0u, 0xFFu, 0u, 1u, 0u, ray, p);
    gOut[px.x + px.y] = p.color;
}
"#;
    let rt_spv = compile_hlsl(rt_hlsl, "RayGenMain", "lib_6_5", "e518_traceray_lib_6_5");
    check_spirv_and_double_opt(&rt_spv, "e518_traceray_lib_6_5");

    let ms_hlsl = r#"
struct MV { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void MSMain(uint gtid : SV_GroupIndex, out vertices MV v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    v[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    v[gtid].col = float4(1.0, 0.5, 0.25, 1.0);
    if (gtid == 0u) { t[0] = uint3(0u, 1u, 2u); }
}
"#;
    let ms_spv = compile_hlsl(ms_hlsl, "MSMain", "ms_6_5", "e518_ms_6_5");
    check_spirv_and_double_opt(&ms_spv, "e518_ms_6_5");

    let as_hlsl = r#"
struct Pay { uint v; };
groupshared Pay gPay;
[numthreads(1, 1, 1)]
void ASMain(uint gtid : SV_GroupIndex) {
    gPay.v = gtid + 1u;
    DispatchMesh(1, 1, 1, gPay);
}
"#;
    let as_spv = compile_hlsl(as_hlsl, "ASMain", "as_6_5", "e518_as_6_5");
    check_spirv_and_double_opt(&as_spv, "e518_as_6_5");
}

// ---- Minimal LLVM 3.7 bitcode constants for binary DXIL math test ----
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

const DXOP_UNARY_F32_FABS: u32 = 6;
const DXOP_UNARY_F32_COS: u32 = 12;
const DXOP_UNARY_F32_SIN: u32 = 13;
const DXOP_UNARY_F32_SQRT: u32 = 24;
const DXOP_UNARY_BITS_FIRSTBIT_LO: u32 = 32;
const DXOP_TERTIARY_F32_FMA: u32 = 47;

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
fn entry518_binary_dxil_glsl_math_parity() {
    let mut bw = BitcodeWriter::new();
    let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let bi = bw.enter_subblock(4, BLOCKINFO_BLOCK_ID, 2);
    bw.write_unabbrev(2, BLOCKINFO_CODE_SETBID, &[12]);
    bw.end_subblock(4, bi);

    // Types: 0 void, 1 i32, 2 f32, 3 fn() void, 4 fn(i32, f32)->f32,
    //        5 fn(i32, f32, f32, f32)->f32, 6 fn(i32, i32)->i32
    let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[7]);
    bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    bw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 3
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 2]); // 4
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 2, 2, 2]); // 5
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 6
    bw.end_subblock(4, tb);

    for (fty, is_decl) in [(3u64, 0u64), (4, 1), (5, 1), (6, 1)] {
        bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
    }

    // Constants start at value id 4.
    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    for &v in &[
        u64::from(DXOP_UNARY_F32_FABS),         // 4
        u64::from(DXOP_UNARY_F32_COS),          // 5
        u64::from(DXOP_UNARY_F32_SIN),          // 6
        u64::from(DXOP_UNARY_F32_SQRT),         // 7
        u64::from(DXOP_UNARY_BITS_FIRSTBIT_LO), // 8
        u64::from(DXOP_TERTIARY_F32_FMA),       // 9
        0x1234,                                 // 10
    ] {
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
    }
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // f32
    bw.write_unabbrev(
        4,
        CST_CODE_FLOAT,
        &[u64::from(1.25f32.to_bits())], // 11
    );
    bw.write_unabbrev(
        4,
        CST_CODE_FLOAT,
        &[u64::from(2.0f32.to_bits())], // 12
    );
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.unary.f32"),
        (2, "dx.op.tertiary.f32"),
        (3, "dx.op.unaryBits.i32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_str(&mut bw, 4, "cs"); // 0
    md_val(&mut bw, 4, 1, 4); // 1: i32
    md_node(&mut bw, 4, &[1, 2, 2]); // 2: cs_6_0
    md_named(&mut bw, 4, "dx.shaderModel", &[2]);
    md_str(&mut bw, 4, "main"); // 3
    md_val(&mut bw, 4, 3, 0); // 4: fn main
    md_node(&mut bw, 4, &[5, 4, 0, 0, 0]); // 5
    md_named(&mut bw, 4, "dx.entryPoints", &[5]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    // 13: fabs(4, 11)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(13, 1), rel(13, 4), rel(13, 11)],
    );
    // 14: cos(5, 13)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(14, 1), rel(14, 5), rel(14, 13)],
    );
    // 15: sin(6, 13)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(15, 1), rel(15, 6), rel(15, 13)],
    );
    // 16: sqrt(7, 13)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(16, 1), rel(16, 7), rel(16, 13)],
    );
    // 17: fma(9, 14, 15, 16)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(17, 2),
            rel(17, 9),
            rel(17, 14),
            rel(17, 15),
            rel(17, 16),
        ],
    );
    // 18: firstbitLo(8, 10)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(18, 3), rel(18, 8), rel(18, 10)],
    );
    bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    bw.end_subblock(4, fb);
    bw.end_subblock(2, mb);

    let bc = bw.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    let container = build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (lowered, _) = compile_dxil_to_spirv(
        &container,
        "e518_dxil_glsl_math",
        WaveTarget::Wave32,
        None,
        (32, 1, 1),
        None,
    )
    .expect("binary DXIL GLSL.std.450 math cs_6_0 should compile cleanly");
    check_spirv_and_double_opt(&lowered.spirv.words, "e518_dxil_glsl_math");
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

fn gen_fuzz_body(rng: &mut SplitMix64) -> String {
    let base = match rng.gen_range(4) {
        0 => "float fx = gA.x + 0.25; float fy = gB.x + 0.5; uint u = gIdx | 1u;",
        1 => "float fx = gA.y * 0.5 + 1.0; float fy = gB.y + 0.2; uint u = (gIdx ^ 5u) | 1u;",
        2 => {
            "float fx = abs(gA.z) + 0.1; float fy = abs(gB.z) + 0.3; uint u = (gMask + gIdx) | 1u;"
        }
        _ => "float fx = gA.w + 0.75; float fy = gB.w + 0.4; uint u = (gIdx + 7u) | 1u;",
    };
    let math_a = match rng.gen_range(6) {
        0 => "float m1 = sin(fx) + cos(fy) + tan(fx * 0.25) + floor(fx) + ceil(fy) + frac(fx);",
        1 => "float m1 = round(fx) + trunc(fy) + abs(fx) + sign(fy) + radians(fx) + degrees(fy);",
        2 => "float m1 = asin(0.25) + acos(0.25) + atan(fx) + sinh(0.1) + cosh(0.1) + tanh(0.2);",
        3 => "float m1 = pow(max(abs(fx), 0.1), 1.25) + exp(0.2) + log(1.5) + exp2(0.5) + log2(2.0);",
        4 => "float m1 = sqrt(max(abs(fx), 0.1)) + rsqrt(max(abs(fy), 0.1)) + mad(fx, fy, 0.5);",
        _ => "float m1 = clamp(lerp(min(fx, fy), max(fx, fy), 0.5), 0.0, 2.0) + step(0.1, fx) + smoothstep(0.0, 1.0, fy);",
    };
    let math_b = match rng.gen_range(5) {
        0 => "float3 vn = normalize(cross(gA.xyz + float3(0.1, 0.2, 0.3), gB.xyz + float3(0.3, 0.1, 0.4))); float m2 = length(vn) + distance(vn, float3(0.0, 0.0, 1.0));",
        1 => "float3 n = float3(0.0, 1.0, 0.0); float3 i = normalize(float3(fx, 1.0, fy)); float m2 = length(reflect(i, n)) + length(refract(i, n, 0.75));",
        2 => "uint ph = f32tof16(fx); float up = f16tof32(ph); float m2 = up + (float)(firstbitlow(u) + firstbithigh(u));",
        3 => "float ip = 0.0; float fr = modf(fx + 1.5, ip); float fe = 0.0; float mn = frexp(fy + 1.5, fe); float m2 = fr + ip + ldexp(mn, (int)fe);",
        _ => "float2x2 mm = float2x2(1.0 + fx * 0.1, 0.2, 0.3, 1.0 + fy * 0.1); float m2 = determinant(mm);",
    };
    format!("{base}\n    {math_a}\n    {math_b}\n    float4 acc = float4(m1, m2, gA.z, 1.0);")
}

#[test]
fn entry518_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE518_2640_47E8_4501);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
cbuffer FuzzMathParams : register(b0) {
    float4 gA;
    float4 gB;
    uint gIdx;
    uint gMask;
    uint gPad0;
    uint gPad1;
};
"#;
    let mut total = 0usize;
    for (target, entry) in stages {
        for case_idx in 0..528usize {
            let body = gen_fuzz_body(&mut rng);
            let src = match target {
                "cs_6_6" => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    {body}\n    gOut[dtid.x] = acc;\n}}\n"
                ),
                "ps_6_6" => format!(
                    "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    {body}\n    return acc + pos * 0.001;\n}}\n"
                ),
                "ms_6_5" => format!(
                    "{decls}\nstruct MV {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(3, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MV v[3], out indices uint3 t[1]) {{\n    SetMeshOutputCounts(3, 1);\n    {body}\n    v[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);\n    v[gtid].col = acc;\n    if (gtid == 0u) {{ t[0] = uint3(0u, 1u, 2u); }}\n}}\n"
                ),
                "as_6_5" => format!(
                    "{decls}\nstruct Pay {{ uint v; }};\ngroupshared Pay gPay;\n[numthreads(1, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    {body}\n    gPay.v = (uint)(acc.x + acc.y + (float)gtid);\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
                ),
                _ => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    uint2 px = DispatchRaysIndex().xy;\n    {body}\n    gOut[px.x + px.y] = acc;\n}}\n"
                ),
            };
            let label = format!("e518_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
