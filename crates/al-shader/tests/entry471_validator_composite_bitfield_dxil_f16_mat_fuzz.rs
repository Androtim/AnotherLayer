//! Entry #471 integration tests:
//! 1. Hardened `validate_spirv` checks:
//!    - Static bounds validation for `OpCompositeExtract` and `OpCompositeInsert` literal
//!      indices against `OpTypeStruct`, `OpTypeVector`, `OpTypeMatrix`, and `OpTypeArray`,
//!      plus non-composite over-indexing and result/object type mismatch checks.
//!    - Strict scalar-integer `Offset` and `Count` validation for `OpBitFieldInsert`,
//!      `OpBitFieldSExtract`, and `OpBitFieldUExtract` (rejecting vector, float, bool, and
//!      unknown-type operand IDs).
//! 2. Binary DXIL SM 6.6 hardening (`dxil.rs`):
//!    - `f16`/`i16` unary/binary/tertiary/dot2 math intrinsics and 16-bit `rawBufferLoad`
//!      (verifying `OpFConvert`/`OpSConvert`/`OpUConvert` conversions with zero width mismatches).
//!    - `Texture1D`, `Texture1DArray`, and `Texture3D` `Sample`, `SampleBias`, `SampleLevel`,
//!      `SampleGrad`, and `CalculateLevelOfDetail` lowering matching HLSL source lowering across
//!      `ps_6_6` and `cs_6_6`.
//! 3. HLSL non-square matrix casts, `transpose`, `mul`, `determinant`, and nested struct /
//!    array-of-struct constructors (including brace-elided, compound cast, zero cast, and flat
//!    partial init) parity across `lower.rs`, `sm5_spirv.rs`, and `dx12u_spirv.rs` in all 5
//!    stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`).
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and
//!    `lib_6_5` (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::BTreeSet;

use al_shader::dxbc::{build_dxbc_container, parse_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{lower_dxil_container_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;

// SPIR-V 1.5 header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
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
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_TRANSPOSE: u16 = 84;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_U_CONVERT: u16 = 113;
const OP_F_CONVERT: u16 = 115;
const OP_I_ADD: u16 = 128;
const OP_I_MUL: u16 = 132;
const OP_VECTOR_TIMES_MATRIX: u16 = 144;
const OP_MATRIX_TIMES_VECTOR: u16 = 145;
const OP_MATRIX_TIMES_MATRIX: u16 = 146;
const OP_MATRIX_TIMES_SCALAR: u16 = 143;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// SPIR-V capabilities & execution models
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_QUERY: u32 = 50;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// GLSL.std.450 opcodes
const GLSL_DETERMINANT: u32 = 33;
const GLSL_U_MAX: u32 = 41;
const GLSL_S_MAX: u32 = 42;

// LLVM 3.7 bitcode constants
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
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_UNDEF: u32 = 3;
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
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_COS: u64 = 12;
const DXOP_LOG: u64 = 23;
const DXOP_FMAX: u64 = 35;
const DXOP_IMAX: u64 = 37;
const DXOP_UMAX: u64 = 39;
const DXOP_FMAD: u64 = 46;
const DXOP_IMAD: u64 = 48;
const DXOP_DOT2: u64 = 54;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_SAMPLE: u64 = 60;
const DXOP_SAMPLE_BIAS: u64 = 61;
const DXOP_SAMPLE_LEVEL: u64 = 62;
const DXOP_SAMPLE_GRAD: u64 = 63;
const DXOP_CALCULATE_LOD: u64 = 81;
const DXOP_DERIV_FINE_X: u64 = 85;
const DXOP_RAW_BUFFER_LOAD: u64 = 139;
const DXOP_RAW_BUFFER_STORE: u64 = 140;
const DXOP_SATURATE: u64 = 7;

fn push_spv_inst(out: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    out.push((wc << 16) | u32::from(op));
    out.extend_from_slice(ops);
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

fn collect_caps(words: &[u32]) -> BTreeSet<u32> {
    iter_spv(words)
        .into_iter()
        .filter_map(|(op, ops)| {
            (op == OP_CAPABILITY)
                .then(|| ops.first().copied())
                .flatten()
        })
        .collect()
}

fn count_op(words: &[u32], target: u16) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|(op, _)| *op == target)
        .count()
}

fn collect_glsl_ops(words: &[u32]) -> BTreeSet<u32> {
    iter_spv(words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_EXT_INST && ops.len() >= 4)
        .map(|(_, ops)| ops[3])
        .collect()
}

fn has_float_width(words: &[u32], width: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_TYPE_FLOAT && ops.len() >= 2 && ops[1] == width)
}

fn run_external_spirv_val(label: &str, words: &[u32]) {
    let val_bin = std::env::var("SPIRV_VAL_BIN")
        .ok()
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            #[cfg(windows)]
            {
                let p = std::path::PathBuf::from(
                    r"D:\AnotherLayer-cache\wsl-test-apps\w110_701\apps\spirv-tools\spirv-val.exe",
                );
                if p.is_file() {
                    return Some(p);
                }
            }
            let candidates: &[&str] = if cfg!(windows) {
                &["spirv-val.exe", "spirv-val"]
            } else {
                &["spirv-val"]
            };
            for bin in candidates {
                if let Ok(out) = std::process::Command::new(bin).arg("--version").output() {
                    if out.status.success() {
                        return Some(std::path::PathBuf::from(bin));
                    }
                }
            }
            None
        });
    let Some(val_bin) = val_bin else {
        return;
    };
    let tmp_dir = std::env::temp_dir().join("al_shader_entry471_val");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let spv_path = tmp_dir.join(format!("{label}.spv"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp spv");
    let out = std::process::Command::new(&val_bin)
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&spv_path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        out.status.success(),
        "spirv-val failed on {label}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn has_native_16bit_int_ops(words: &[u32]) -> bool {
    let mut int16_tys = BTreeSet::new();
    for (op, ops) in iter_spv(words) {
        if op == OP_TYPE_INT && ops.len() >= 2 && ops[1] == 16 {
            int16_tys.insert(ops[0]);
        }
    }
    let mut has_smax = false;
    let mut has_umax = false;
    let mut has_imul = false;
    let mut has_iadd = false;
    for (op, ops) in iter_spv(words) {
        if let Some(&res_ty) = ops.first() {
            if int16_tys.contains(&res_ty) {
                if op == OP_EXT_INST && ops.len() >= 4 {
                    if ops[3] == GLSL_S_MAX {
                        has_smax = true;
                    } else if ops[3] == GLSL_U_MAX {
                        has_umax = true;
                    }
                } else if op == OP_I_MUL {
                    has_imul = true;
                } else if op == OP_I_ADD {
                    has_iadd = true;
                }
            }
        }
    }
    has_smax && has_umax && has_imul && has_iadd
}

fn has_int_width(words: &[u32], width: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_TYPE_INT && ops.len() >= 2 && ops[1] == width)
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (((-v) as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn md_val(w: &mut BitcodeWriter, abbrev: u32, ty: u64, val: u64) {
    w.write_unabbrev(abbrev, METADATA_VALUE, &[ty, val]);
}

fn md_str(w: &mut BitcodeWriter, abbrev: u32, s: &str) {
    write_str_rec(w, abbrev, METADATA_STRING, s);
}

fn md_node(w: &mut BitcodeWriter, abbrev: u32, ids_1based: &[u64]) {
    w.write_unabbrev(abbrev, METADATA_NODE, ids_1based);
}

fn md_named(w: &mut BitcodeWriter, abbrev: u32, name: &str, nodes_0based: &[u64]) {
    write_str_rec(w, abbrev, METADATA_NAME, name);
    w.write_unabbrev(abbrev, METADATA_NAMED_NODE, nodes_0based);
}

fn lower_and_check_dxil(
    bc: &[u8],
    stage: DxbcProgramStage,
    major: u8,
    minor: u8,
    label: &str,
) -> (Vec<u32>, Vec<u32>) {
    let dxil = wrap_bitcode_as_dxil_chunk(stage, major, minor, bc);
    let container = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let parsed = parse_dxbc_container(&container)
        .unwrap_or_else(|e| panic!("[{label}] parse_dxbc_container failed: {e:?}"));
    let pre = lower_dxil_container_to_spirv(&parsed, "main", WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("[{label}] lower_dxil_container_to_spirv failed: {e:?}"));
    validate_spirv(&pre.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed: {e:?}"));
    let (opt1, _) = optimize_spirv_with_stats(pre.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("[{label}] post-opt1 validate_spirv failed: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e:?}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    (pre.spirv.words, opt1)
}

fn compile_and_check_opt(
    source: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (CompiledHlslSpirv, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("[{label}] compile failed ({target}/{entry}): {e}\n{source}"));

    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed: {e:?}\n{source}"));

    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e:?}\n{source}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("[{label}] post-opt1 validate_spirv failed: {e:?}\n{source}"));

    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e:?}\n{source}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent\n{source}");

    (compiled, opt1)
}

fn build_composite_test_spv(
    op: u16,
    res_ty: u32,
    comp_id: u32,
    insert_obj_id: Option<u32>,
    indices: &[u32],
) -> Vec<u32> {
    // IDs:
    // 1: void, 2: fn()->void, 3: main, 4: label
    // 5: u32, 6: f32, 7: vec4<f32>, 8: mat3x4<f32> (3 cols x 4 rows)
    // 9: Inner { u32, f32 } (2 members)
    // 10: Outer { f32, Inner, mat3x4<f32>, [4]f32 } (4 members)
    // 11: [4]f32, 12: u32(4), 13: f32(1.0), 14: u32(7)
    // 15: null vec4<f32>, 16: null mat3x4<f32>, 17: null Outer, 18: null [4]f32
    // 19: result
    let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0x000A_1000, 24, 0];
    push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
    push_spv_inst(
        &mut w,
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, 3, 0x6E69_616D, 0],
    );
    push_spv_inst(
        &mut w,
        OP_EXECUTION_MODE,
        &[3, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    push_spv_inst(&mut w, OP_TYPE_VOID, &[1]);
    push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[2, 1]);
    push_spv_inst(&mut w, OP_TYPE_INT, &[5, 32, 0]);
    push_spv_inst(&mut w, OP_TYPE_FLOAT, &[6, 32]);
    push_spv_inst(&mut w, OP_TYPE_VECTOR, &[7, 6, 4]);
    push_spv_inst(&mut w, OP_TYPE_MATRIX, &[8, 7, 3]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 12, 4]);
    push_spv_inst(&mut w, OP_TYPE_ARRAY, &[11, 6, 12]);
    push_spv_inst(&mut w, OP_TYPE_STRUCT, &[9, 5, 6]);
    push_spv_inst(&mut w, OP_TYPE_STRUCT, &[10, 6, 9, 8, 11]);
    push_spv_inst(&mut w, OP_CONSTANT, &[6, 13, 1.0f32.to_bits()]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 14, 7]);
    push_spv_inst(&mut w, OP_CONSTANT_NULL, &[7, 15]);
    push_spv_inst(&mut w, OP_CONSTANT_NULL, &[8, 16]);
    push_spv_inst(&mut w, OP_CONSTANT_NULL, &[10, 17]);
    push_spv_inst(&mut w, OP_CONSTANT_NULL, &[11, 18]);
    push_spv_inst(&mut w, OP_FUNCTION, &[1, 3, 0, 2]);
    push_spv_inst(&mut w, OP_LABEL, &[4]);
    let mut ops = vec![res_ty, 19];
    if let Some(obj) = insert_obj_id {
        ops.push(obj);
    }
    ops.push(comp_id);
    ops.extend_from_slice(indices);
    push_spv_inst(&mut w, op, &ops);
    push_spv_inst(&mut w, OP_RETURN, &[]);
    push_spv_inst(&mut w, OP_FUNCTION_END, &[]);
    w
}

#[test]
fn entry471_validate_spirv_composite_bounds_negative_and_positive() {
    type NegCase<'a> = (&'a str, u16, u32, u32, Option<u32>, &'a [u32], &'a str);
    let neg_cases: [NegCase<'_>; 11] = [
        (
            "extract struct member oob (4 on len 4)",
            OP_COMPOSITE_EXTRACT,
            6,
            17,
            None,
            &[4],
            "out of bounds",
        ),
        (
            "extract nested struct -> inner oob",
            OP_COMPOSITE_EXTRACT,
            6,
            17,
            None,
            &[1, 2],
            "out of bounds",
        ),
        (
            "extract vec4 lane oob (4)",
            OP_COMPOSITE_EXTRACT,
            6,
            15,
            None,
            &[4],
            "out of bounds",
        ),
        (
            "extract mat3x4 col oob (3)",
            OP_COMPOSITE_EXTRACT,
            7,
            16,
            None,
            &[3],
            "out of bounds",
        ),
        (
            "extract mat3x4 row oob ([1, 4])",
            OP_COMPOSITE_EXTRACT,
            6,
            16,
            None,
            &[1, 4],
            "out of bounds",
        ),
        (
            "extract array elem oob (4 on len 4)",
            OP_COMPOSITE_EXTRACT,
            6,
            18,
            None,
            &[4],
            "out of bounds",
        ),
        (
            "extract excess index into scalar",
            OP_COMPOSITE_EXTRACT,
            6,
            17,
            None,
            &[0, 0],
            "out of bounds",
        ),
        (
            "extract result type mismatch",
            OP_COMPOSITE_EXTRACT,
            5,
            15,
            None,
            &[0],
            "result type mismatch",
        ),
        (
            "insert struct member oob",
            OP_COMPOSITE_INSERT,
            10,
            17,
            Some(13),
            &[4],
            "out of bounds",
        ),
        (
            "insert result type mismatch",
            OP_COMPOSITE_INSERT,
            7,
            17,
            Some(13),
            &[0],
            "result type mismatch",
        ),
        (
            "insert object type mismatch",
            OP_COMPOSITE_INSERT,
            10,
            17,
            Some(14),
            &[0],
            "object type mismatch",
        ),
    ];
    for (label, op, res_ty, comp_id, obj_id, idxs, expected_substr) in neg_cases {
        let spv = build_composite_test_spv(op, res_ty, comp_id, obj_id, idxs);
        let err =
            validate_spirv(&spv).expect_err(&format!("expected validate_spirv to reject: {label}"));
        assert!(
            err.message().contains(expected_substr),
            "[{label}] expected '{expected_substr}' in error, got: {}",
            err.message()
        );
    }

    type PosCase<'a> = (&'a str, u16, u32, u32, Option<u32>, &'a [u32]);
    let pos_cases: [PosCase<'_>; 6] = [
        (
            "extract struct nested field",
            OP_COMPOSITE_EXTRACT,
            6,
            17,
            None,
            &[1, 1],
        ),
        (
            "extract matrix col+row",
            OP_COMPOSITE_EXTRACT,
            6,
            16,
            None,
            &[2, 3],
        ),
        (
            "extract array elem 3",
            OP_COMPOSITE_EXTRACT,
            6,
            18,
            None,
            &[3],
        ),
        (
            "insert struct nested u32",
            OP_COMPOSITE_INSERT,
            10,
            17,
            Some(14),
            &[1, 0],
        ),
        (
            "insert matrix scalar [1, 2]",
            OP_COMPOSITE_INSERT,
            8,
            16,
            Some(13),
            &[1, 2],
        ),
        (
            "insert array elem 0",
            OP_COMPOSITE_INSERT,
            11,
            18,
            Some(13),
            &[0],
        ),
    ];
    for (label, op, res_ty, comp_id, obj_id, idxs) in pos_cases {
        let spv = build_composite_test_spv(op, res_ty, comp_id, obj_id, idxs);
        validate_spirv(&spv)
            .unwrap_or_else(|e| panic!("expected validate_spirv to accept {label}: {e:?}"));
    }
}

fn build_bitfield_test_spv(
    op: u16,
    base_ty: u32,
    base_id: u32,
    off_id: u32,
    cnt_id: u32,
) -> Vec<u32> {
    // IDs:
    // 1: void, 2: fn()->void, 3: main, 4: label
    // 5: u32, 6: i32, 7: f32, 8: bool, 9: vec2<u32>
    // 10: u32(4), 11: u32(8), 12: i32(2), 13: f32(1.0), 14: bool(true)
    // 15: vec2<u32>(4, 8), 16: vec2<u32>(0,0) (null)
    // 17: result
    let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0x000A_1000, 22, 0];
    push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
    push_spv_inst(
        &mut w,
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, 3, 0x6E69_616D, 0],
    );
    push_spv_inst(
        &mut w,
        OP_EXECUTION_MODE,
        &[3, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    push_spv_inst(&mut w, OP_TYPE_VOID, &[1]);
    push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[2, 1]);
    push_spv_inst(&mut w, OP_TYPE_INT, &[5, 32, 0]);
    push_spv_inst(&mut w, OP_TYPE_INT, &[6, 32, 1]);
    push_spv_inst(&mut w, OP_TYPE_FLOAT, &[7, 32]);
    push_spv_inst(&mut w, OP_TYPE_BOOL, &[8]);
    push_spv_inst(&mut w, OP_TYPE_VECTOR, &[9, 5, 2]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 10, 4]);
    push_spv_inst(&mut w, OP_CONSTANT, &[5, 11, 8]);
    push_spv_inst(&mut w, OP_CONSTANT, &[6, 12, 2]);
    push_spv_inst(&mut w, OP_CONSTANT, &[7, 13, 1.0f32.to_bits()]);
    push_spv_inst(&mut w, OP_CONSTANT_TRUE, &[8, 14]);
    push_spv_inst(&mut w, OP_CONSTANT_COMPOSITE, &[9, 15, 10, 11]);
    push_spv_inst(&mut w, OP_CONSTANT_NULL, &[9, 16]);
    push_spv_inst(&mut w, OP_FUNCTION, &[1, 3, 0, 2]);
    push_spv_inst(&mut w, OP_LABEL, &[4]);
    if op == OP_BIT_FIELD_INSERT {
        push_spv_inst(&mut w, op, &[base_ty, 17, base_id, base_id, off_id, cnt_id]);
    } else {
        push_spv_inst(&mut w, op, &[base_ty, 17, base_id, off_id, cnt_id]);
    }
    push_spv_inst(&mut w, OP_RETURN, &[]);
    push_spv_inst(&mut w, OP_FUNCTION_END, &[]);
    w
}

#[test]
fn entry471_validate_spirv_bitfield_scalar_int_offset_count() {
    let neg_cases = [
        (
            "OpBitFieldInsert vector Offset",
            OP_BIT_FIELD_INSERT,
            9,
            16,
            15,
            10,
        ),
        (
            "OpBitFieldInsert vector Count",
            OP_BIT_FIELD_INSERT,
            9,
            16,
            10,
            15,
        ),
        (
            "OpBitFieldSExtract vector Offset",
            OP_BIT_FIELD_S_EXTRACT,
            9,
            16,
            15,
            10,
        ),
        (
            "OpBitFieldUExtract vector Count",
            OP_BIT_FIELD_U_EXTRACT,
            9,
            16,
            10,
            15,
        ),
        (
            "OpBitFieldUExtract float Offset",
            OP_BIT_FIELD_U_EXTRACT,
            5,
            10,
            13,
            11,
        ),
        (
            "OpBitFieldSExtract bool Count",
            OP_BIT_FIELD_S_EXTRACT,
            6,
            12,
            10,
            14,
        ),
        (
            "OpBitFieldInsert unknown Offset",
            OP_BIT_FIELD_INSERT,
            5,
            10,
            19,
            11,
        ),
    ];
    for (label, op, ty, base, off, cnt) in neg_cases {
        let spv = build_bitfield_test_spv(op, ty, base, off, cnt);
        let err =
            validate_spirv(&spv).expect_err(&format!("expected validate_spirv to reject: {label}"));
        assert!(
            err.message().contains("scalar integer"),
            "[{label}] expected 'scalar integer' error, got: {}",
            err.message()
        );
    }

    let pos_cases = [
        (
            "OpBitFieldInsert scalar",
            OP_BIT_FIELD_INSERT,
            5,
            10,
            10,
            11,
        ),
        (
            "OpBitFieldInsert vec2 with scalar offset/count",
            OP_BIT_FIELD_INSERT,
            9,
            16,
            10,
            12,
        ),
        (
            "OpBitFieldSExtract scalar",
            OP_BIT_FIELD_S_EXTRACT,
            6,
            12,
            10,
            12,
        ),
        (
            "OpBitFieldUExtract vec2 with scalar offset/count",
            OP_BIT_FIELD_U_EXTRACT,
            9,
            16,
            10,
            11,
        ),
    ];
    for (label, op, ty, base, off, cnt) in pos_cases {
        let spv = build_bitfield_test_spv(op, ty, base, off, cnt);
        validate_spirv(&spv)
            .unwrap_or_else(|e| panic!("expected validate_spirv to accept {label}: {e:?}"));
    }
}

#[test]
fn entry471_dxil_sm66_f16_i16_math_and_buffer_loads() {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let build_module = |include_deriv: bool| -> Vec<u8> {
        let mut bw = BitcodeWriter::new();
        let bi = bw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        bw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        bw.end_subblock(2, bi);

        let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
        bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[23]);
        bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        bw.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 1
        bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 2
        bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 3
        bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4
        bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 5
        bw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 6
        write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
        bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 22]); // 7
        write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f16");
        bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 3]); // 8
        write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i16");
        bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2, 3]); // 9
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 10
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 3, 5, 3, 3, 4]); // 11
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 3, 7, 3, 3, 5, 3]); // 12
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 3, 7, 3, 3, 5, 3]); // 13
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 3, 7, 3, 3, 1, 1, 1, 1, 5, 3]); // 14
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 3, 7, 3, 3, 2, 2, 2, 2, 5, 3]); // 15
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 3, 1]); // 16
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 3, 1, 1]); // 17
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 3, 1, 1, 1]); // 18
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 3, 1, 1, 1, 1]); // 19
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 3, 2, 2]); // 20
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 3, 2, 2, 2]); // 21
        bw.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 22
        bw.end_subblock(4, tb);

        for fty in [10u64, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] {
            let is_decl = u64::from(fty != 10);
            bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
        }

        let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        for &v in &[
            0u64,
            1,
            4,
            11, // raw buffer shape kind
            DXOP_CREATE_HANDLE,
            DXOP_RAW_BUFFER_LOAD,
            DXOP_RAW_BUFFER_STORE,
            DXOP_COS,
            DXOP_LOG,
            DXOP_SATURATE,
            DXOP_FMAX,
            DXOP_FMAD,
            DXOP_DOT2,
            DXOP_IMAX,
            DXOP_UMAX,
            DXOP_IMAD,
            DXOP_DERIV_FINE_X,
        ] {
            bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
        }
        // IDs: 12=0, 13=1, 14=4, 15=11, 16=CH, 17=RBL, 18=RBS, 19=COS, 20=LOG, 21=SAT,
        // 22=FMAX, 23=FMAD, 24=DOT2, 25=IMAX, 26=UMAX, 27=IMAD, 28=DFX
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[5]);
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 29: UAV
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x3)]); // 30: mask xy
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 31: false
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        bw.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 32: undef i32
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        bw.write_unabbrev(4, CST_CODE_FLOAT, &[0x3C00]); // 33: 1.0h
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 34: 3i16
        bw.end_subblock(4, cb);

        let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0u64, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.rawBufferLoad.f16"),
            (3, "dx.op.rawBufferLoad.i16"),
            (4, "dx.op.rawBufferStore.f16"),
            (5, "dx.op.rawBufferStore.i16"),
            (6, "dx.op.unary.f16"),
            (7, "dx.op.binary.f16"),
            (8, "dx.op.tertiary.f16"),
            (9, "dx.op.dot2.f16"),
            (10, "dx.op.binary.i16"),
            (11, "dx.op.tertiary.i16"),
        ] {
            let mut ops = vec![vid];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        bw.end_subblock(4, st);

        let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
        md_val(&mut bw, 4, 3, 12); // 0: i32 0
        md_val(&mut bw, 4, 3, 13); // 1: i32 1
        md_val(&mut bw, 4, 3, 15); // 2: i32 11 (RawBuffer)
        md_str(&mut bw, 4, "u0"); // 3: "u0"
        md_val(&mut bw, 4, 10, 0); // 4: fn main (Wait: type 10)
                                   // UAV record: [id=0, null, name="u0", space=0, lb=0, range=1, kind=11, ...]
        md_node(&mut bw, 4, &[1, 0, 4, 1, 1, 2, 3, 1, 1, 1, 0]); // 5
        md_node(&mut bw, 4, &[6]); // 6: uav list
        md_node(&mut bw, 4, &[0, 7, 0, 0]); // 7: dx.resources = [null, uav_list, null, null]
        md_named(&mut bw, 4, "dx.resources", &[7]);
        // Entry point: [fn main, "main", null, resources, null]
        md_str(&mut bw, 4, "main"); // 8
        md_node(&mut bw, 4, &[5, 9, 0, 8, 0]); // 9
        md_named(&mut bw, 4, "dx.entryPoints", &[9]);
        bw.end_subblock(4, mdb);

        let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = 35usize;
        let h_u0 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 16),
                rel(cur, 29),
                rel(cur, 12),
                rel(cur, 12),
                rel(cur, 31),
            ],
        );
        cur += 1;
        let ldf = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 2),
                rel(cur, 17),
                rel(cur, h_u0),
                rel(cur, 12),
                rel(cur, 32),
                rel(cur, 30),
                rel(cur, 14),
            ],
        );
        cur += 1;
        let f0 = cur;
        bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ldf), 0]);
        cur += 1;
        let f1 = cur;
        bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ldf), 1]);
        cur += 1;

        let u_op = if include_deriv { 28 } else { 19 };
        let c1 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 6), rel(cur, u_op), rel(cur, f0)],
        );
        cur += 1;
        let c2 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 6), rel(cur, 20), rel(cur, c1)],
        );
        cur += 1;
        let c3 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 6), rel(cur, 21), rel(cur, c2)],
        );
        cur += 1;
        let b1 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 7), rel(cur, 22), rel(cur, c3), rel(cur, f1)],
        );
        cur += 1;
        let t1 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 8),
                rel(cur, 23),
                rel(cur, b1),
                rel(cur, 33),
                rel(cur, f0),
            ],
        );
        cur += 1;
        let d1 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 9),
                rel(cur, 24),
                rel(cur, t1),
                rel(cur, f1),
                rel(cur, 33),
                rel(cur, f0),
            ],
        );
        cur += 1;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 4),
                rel(cur, 18),
                rel(cur, h_u0),
                rel(cur, 14),
                rel(cur, 32),
                rel(cur, d1),
                rel(cur, t1),
                rel(cur, 33),
                rel(cur, 33),
                rel(cur, 30),
                rel(cur, 14),
            ],
        );

        let ldi = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 3),
                rel(cur, 17),
                rel(cur, h_u0),
                rel(cur, 14),
                rel(cur, 32),
                rel(cur, 30),
                rel(cur, 14),
            ],
        );
        cur += 1;
        let i0 = cur;
        bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ldi), 0]);
        cur += 1;
        let i1 = cur;
        bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ldi), 1]);
        cur += 1;
        let imx = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 10), rel(cur, 25), rel(cur, i0), rel(cur, i1)],
        );
        cur += 1;
        let umx = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 10),
                rel(cur, 26),
                rel(cur, imx),
                rel(cur, 34),
            ],
        );
        cur += 1;
        let ima = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 11),
                rel(cur, 27),
                rel(cur, umx),
                rel(cur, 34),
                rel(cur, i0),
            ],
        );
        cur += 1;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 5),
                rel(cur, 18),
                rel(cur, h_u0),
                rel(cur, 12),
                rel(cur, 32),
                rel(cur, ima),
                rel(cur, umx),
                rel(cur, 34),
                rel(cur, 34),
                rel(cur, 30),
                rel(cur, 14),
            ],
        );
        bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        bw.end_subblock(4, fb);
        bw.end_subblock(2, mb);
        bw.finish()
    };

    let (cs_pre, cs_opt) = lower_and_check_dxil(
        &build_module(false),
        DxbcProgramStage::Compute,
        6,
        6,
        "e471_dxil_f16_i16_cs",
    );
    for (tag, words) in [("cs_pre", &cs_pre), ("cs_opt", &cs_opt)] {
        run_external_spirv_val(tag, words);
        let caps = collect_caps(words);
        assert!(caps.contains(&CAP_FLOAT16), "cs missing Float16 cap");
        assert!(caps.contains(&CAP_INT16), "cs missing Int16 cap");
        assert!(has_float_width(words, 16), "cs missing OpTypeFloat 16");
        assert!(has_int_width(words, 16), "cs missing OpTypeInt 16");
        assert!(
            count_op(words, OP_F_CONVERT) >= 1,
            "cs missing OpFConvert for f16 math"
        );
        assert!(
            count_op(words, OP_U_CONVERT) >= 1,
            "cs missing OpUConvert for 16-bit load"
        );
        // Entry #801 upgraded DXOP_IMAX/UMAX/IMAD to emit native 16-bit GLSL SMax/UMax
        // and OpIMul/OpIAdd directly on i16/u16 instead of widening to 32-bit via OpSConvert.
        assert!(
            has_native_16bit_int_ops(words),
            "{tag}: cs missing native 16-bit SMax/UMax/IMul/IAdd for i16 math"
        );
    }

    let (ps_pre, ps_opt) = lower_and_check_dxil(
        &build_module(true),
        DxbcProgramStage::Pixel,
        6,
        6,
        "e471_dxil_f16_i16_ps",
    );
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_opt", &ps_opt)] {
        run_external_spirv_val(tag, words);
        let caps = collect_caps(words);
        assert!(caps.contains(&CAP_FLOAT16), "ps missing Float16 cap");
        assert!(caps.contains(&CAP_INT16), "ps missing Int16 cap");
        assert!(
            count_op(words, OP_F_CONVERT) >= 1,
            "ps missing OpFConvert for f16 deriv"
        );
    }
}

#[test]
fn entry471_dxil_sm66_tex1d_1darray_3d_sample_variants_and_calclod() {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let build_tex_module = |is_ps: bool| -> Vec<u8> {
        let mut bw = BitcodeWriter::new();
        let bi = bw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        bw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        bw.end_subblock(2, bi);

        let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
        bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        // Types:
        // 0: void, 1: float, 2: i32, 3: i1, 4: i8, 5: ptr i8
        // 6: %dx.types.Handle { ptr i8 }
        // 7: %dx.types.ResRet.f32 { float, float, float, float, i32 }
        // 8: fn() void
        // 9: fn(i32, i8, i32, i32, i1) -> Handle
        // 10: fn(i32, Handle, Handle, float, float, float, float, i32, i32, i32, float) -> ResRet.f32 (sample/sampleLevel)
        // 11: fn(i32, Handle, Handle, float, float, float, float, i32, i32, i32, float, float) -> ResRet.f32 (sampleBias)
        // 12: fn(i32, Handle, Handle, float, float, float, float, i32, i32, i32, float, float, float, float, float, float, float) -> ResRet.f32 (sampleGrad)
        // 13: fn(i32, Handle, Handle, float, float, float, i1) -> float (calculateLOD)
        // 14: fn(i32, Handle, i32, i32, float, float, float, float, i8, i32) -> void (rawBufferStore.f32)
        let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
        bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        bw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
        bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
        bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
        bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
        bw.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5
        write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
        bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 6
        write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
        bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 7
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 9
        bw.write_unabbrev(
            4,
            TYPE_CODE_FUNCTION,
            &[0, 7, 2, 6, 6, 1, 1, 1, 1, 2, 2, 2, 1],
        ); // 10
        bw.write_unabbrev(
            4,
            TYPE_CODE_FUNCTION,
            &[0, 7, 2, 6, 6, 1, 1, 1, 1, 2, 2, 2, 1, 1],
        ); // 11
        bw.write_unabbrev(
            4,
            TYPE_CODE_FUNCTION,
            &[0, 7, 2, 6, 6, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
        ); // 12
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 6, 6, 1, 1, 1, 3]); // 13
        bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 1, 1, 1, 1, 4, 2]); // 14
        bw.end_subblock(4, tb);

        for (fty, is_decl) in [
            (8u64, 0u64), // 0: main
            (9, 1),       // 1: createHandle
            (10, 1),      // 2: sample.f32
            (11, 1),      // 3: sampleBias.f32
            (10, 1),      // 4: sampleLevel.f32
            (12, 1),      // 5: sampleGrad.f32
            (13, 1),      // 6: calculateLOD.f32
            (14, 1),      // 7: rawBufferStore.f32
        ] {
            bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
        }

        // Constants starting at ID 8
        let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
        for &v in &[
            0u64,
            1,
            2,
            4,
            6,
            11,
            14,
            DXOP_CREATE_HANDLE,
            DXOP_SAMPLE,
            DXOP_SAMPLE_BIAS,
            DXOP_SAMPLE_LEVEL,
            DXOP_SAMPLE_GRAD,
            DXOP_CALCULATE_LOD,
            DXOP_RAW_BUFFER_STORE,
        ] {
            bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
        }
        // 8=0, 9=1, 10=2, 11=4, 12=6, 13=11, 14=14, 15=CH, 16=SMP, 17=BIAS, 18=LVL, 19=GRAD, 20=LOD, 21=RBS
        bw.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 22: undef i32
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 23: SRV
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 24: UAV
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 25: Sampler
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xF)]); // 26: mask xyzw
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 27: false
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[1]); // 28: true
        bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
        bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]); // 29: 0.25
        bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 30: 0.5
        bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.75f32.to_bits())]); // 31: 0.75
        bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.1f32.to_bits())]); // 32: 0.1
        bw.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 33: undef float
        bw.end_subblock(4, cb);

        let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0u64, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.sample.f32"),
            (3, "dx.op.sampleBias.f32"),
            (4, "dx.op.sampleLevel.f32"),
            (5, "dx.op.sampleGrad.f32"),
            (6, "dx.op.calculateLOD"),
            (7, "dx.op.rawBufferStore.f32"),
        ] {
            let mut ops = vec![vid];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        bw.end_subblock(4, st);

        // Metadata: 3 SRVs (t0=Texture1D kind 1, t1=Texture1DArray kind 6, t2=Texture3D kind 4),
        // 1 UAV (u0=RawBuffer kind 11), 1 Sampler (s0=kind 14)
        let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
        md_val(&mut bw, 4, 2, 8); // 0: i32 0
        md_val(&mut bw, 4, 2, 9); // 1: i32 1
        md_val(&mut bw, 4, 2, 10); // 2: i32 2
        md_val(&mut bw, 4, 2, 11); // 3: i32 4 (Tex3D)
        md_val(&mut bw, 4, 2, 12); // 4: i32 6 (Tex1DArray)
        md_val(&mut bw, 4, 2, 13); // 5: i32 11 (RawBuffer)
        md_val(&mut bw, 4, 2, 14); // 6: i32 14 (Sampler)
        md_str(&mut bw, 4, "t0"); // 7
        md_str(&mut bw, 4, "t1"); // 8
        md_str(&mut bw, 4, "t2"); // 9
        md_str(&mut bw, 4, "u0"); // 10
        md_str(&mut bw, 4, "s0"); // 11
        md_node(&mut bw, 4, &[1, 0, 8, 1, 1, 2, 2, 1, 0]); // 12: t0 Texture1D (kind 1)
        md_node(&mut bw, 4, &[2, 0, 9, 1, 2, 2, 5, 1, 0]); // 13: t1 Texture1DArray (kind 6)
        md_node(&mut bw, 4, &[3, 0, 10, 1, 3, 2, 4, 1, 0]); // 14: t2 Texture3D (kind 4)
        md_node(&mut bw, 4, &[13, 14, 15]); // 15: srv list
        md_node(&mut bw, 4, &[1, 0, 11, 1, 1, 2, 6, 1, 1, 1, 0]); // 16: u0 RawBuffer
        md_node(&mut bw, 4, &[17]); // 17: uav list
        md_node(&mut bw, 4, &[1, 0, 12, 1, 1, 2, 1, 0]); // 18: s0 Sampler
        md_node(&mut bw, 4, &[19]); // 19: smp list
        md_node(&mut bw, 4, &[16, 18, 0, 20]); // 20: dx.resources
        md_named(&mut bw, 4, "dx.resources", &[20]);
        md_str(&mut bw, 4, "main"); // 21
        md_val(&mut bw, 4, 8, 0); // 22: fn main
        md_node(&mut bw, 4, &[23, 22, 0, 21, 0]); // 23
        md_named(&mut bw, 4, "dx.entryPoints", &[23]);
        bw.end_subblock(4, mdb);

        let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = 34usize;
        let h_t0 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 15),
                rel(cur, 23),
                rel(cur, 8),
                rel(cur, 8),
                rel(cur, 27),
            ],
        );
        cur += 1;
        let h_t1 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 15),
                rel(cur, 23),
                rel(cur, 9),
                rel(cur, 9),
                rel(cur, 27),
            ],
        );
        cur += 1;
        let h_t2 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 15),
                rel(cur, 23),
                rel(cur, 10),
                rel(cur, 10),
                rel(cur, 27),
            ],
        );
        cur += 1;
        let h_u0 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 15),
                rel(cur, 24),
                rel(cur, 8),
                rel(cur, 8),
                rel(cur, 27),
            ],
        );
        cur += 1;
        let h_s0 = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 15),
                rel(cur, 25),
                rel(cur, 8),
                rel(cur, 8),
                rel(cur, 27),
            ],
        );
        cur += 1;

        for ht in [h_t0, h_t1, h_t2] {
            // Sample (with optional min_lod on non-fragment to exercise FMax clamp)
            let s = cur;
            let clamp_arg = if is_ps { 33 } else { 32 };
            bw.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 2),
                    rel(cur, 16),
                    rel(cur, ht),
                    rel(cur, h_s0),
                    rel(cur, 29),
                    rel(cur, 30),
                    rel(cur, 31),
                    rel(cur, 33),
                    rel(cur, 22),
                    rel(cur, 22),
                    rel(cur, 22),
                    rel(cur, clamp_arg),
                ],
            );
            cur += 1;
            let sx = cur;
            bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, s), 0]);
            cur += 1;

            // SampleBias (with min_lod)
            let sb = cur;
            bw.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 3),
                    rel(cur, 17),
                    rel(cur, ht),
                    rel(cur, h_s0),
                    rel(cur, 29),
                    rel(cur, 30),
                    rel(cur, 31),
                    rel(cur, 33),
                    rel(cur, 22),
                    rel(cur, 22),
                    rel(cur, 22),
                    rel(cur, 30),
                    rel(cur, 32),
                ],
            );
            cur += 1;
            let sbx = cur;
            bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, sb), 0]);
            cur += 1;

            // SampleLevel
            let sl = cur;
            bw.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 4),
                    rel(cur, 18),
                    rel(cur, ht),
                    rel(cur, h_s0),
                    rel(cur, 29),
                    rel(cur, 30),
                    rel(cur, 31),
                    rel(cur, 33),
                    rel(cur, 22),
                    rel(cur, 22),
                    rel(cur, 22),
                    rel(cur, 30),
                ],
            );
            cur += 1;
            let slx = cur;
            bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, sl), 0]);
            cur += 1;

            // SampleGrad
            let sg = cur;
            bw.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 5),
                    rel(cur, 19),
                    rel(cur, ht),
                    rel(cur, h_s0),
                    rel(cur, 29),
                    rel(cur, 30),
                    rel(cur, 31),
                    rel(cur, 33),
                    rel(cur, 22),
                    rel(cur, 22),
                    rel(cur, 22),
                    rel(cur, 32),
                    rel(cur, 32),
                    rel(cur, 32),
                    rel(cur, 32),
                    rel(cur, 32),
                    rel(cur, 32),
                    rel(cur, 33),
                ],
            );
            cur += 1;
            let sgx = cur;
            bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, sg), 0]);
            cur += 1;

            let lod_val = if is_ps {
                let l = cur;
                bw.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[
                        0,
                        0,
                        rel(cur, 6),
                        rel(cur, 20),
                        rel(cur, ht),
                        rel(cur, h_s0),
                        rel(cur, 29),
                        rel(cur, 30),
                        rel(cur, 31),
                        rel(cur, 28),
                    ],
                );
                cur += 1;
                l
            } else {
                sgx
            };

            bw.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 7),
                    rel(cur, 21),
                    rel(cur, h_u0),
                    rel(cur, 8),
                    rel(cur, 22),
                    rel(cur, sx),
                    rel(cur, sbx),
                    rel(cur, slx),
                    rel(cur, lod_val),
                    rel(cur, 26),
                    rel(cur, 11),
                ],
            );
            // Keep SampleGrad live across spv_opt DCE on pixel stage too.
            bw.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 7),
                    rel(cur, 21),
                    rel(cur, h_u0),
                    rel(cur, 11),
                    rel(cur, 22),
                    rel(cur, sgx),
                    rel(cur, sgx),
                    rel(cur, sgx),
                    rel(cur, sgx),
                    rel(cur, 26),
                    rel(cur, 11),
                ],
            );
        }

        bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        bw.end_subblock(4, fb);
        bw.end_subblock(2, mb);
        bw.finish()
    };

    let (ps_pre, ps_opt) = lower_and_check_dxil(
        &build_tex_module(true),
        DxbcProgramStage::Pixel,
        6,
        6,
        "e471_dxil_tex1d3d_ps",
    );
    for words in [&ps_pre, &ps_opt] {
        let caps = collect_caps(words);
        assert!(caps.contains(&CAP_SAMPLED_1D), "ps missing Sampled1D cap");
        assert!(caps.contains(&CAP_IMAGE_QUERY), "ps missing ImageQuery cap");
        assert!(
            count_op(words, OP_IMAGE_SAMPLE_IMPLICIT_LOD) >= 6,
            "ps expected >= 6 implicit sample ops (Sample+SampleBias x 3)"
        );
        assert!(
            count_op(words, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 6,
            "ps expected >= 6 explicit sample ops (SampleLevel+SampleGrad x 3)"
        );
        assert!(
            count_op(words, OP_IMAGE_QUERY_LOD) >= 3,
            "ps expected >= 3 OpImageQueryLod ops"
        );
    }

    let (cs_pre, cs_opt) = lower_and_check_dxil(
        &build_tex_module(false),
        DxbcProgramStage::Compute,
        6,
        6,
        "e471_dxil_tex1d3d_cs",
    );
    // lower_dxil_container_to_spirv runs spv_opt, so verify NMax(0.0, 0.1) folded to 0.1 and
    // no explicit-LOD sample combines the forbidden MinLod bit (0x80) with Lod (0x02).
    let const_01_ids: BTreeSet<u32> = iter_spv(&cs_pre)
        .into_iter()
        .filter(|&(op, ops)| op == OP_CONSTANT && ops.len() == 3 && ops[2] == 0.1f32.to_bits())
        .map(|(_, ops)| ops[1])
        .collect();
    let mut saw_folded_min_lod = false;
    for (op, ops) in iter_spv(&cs_pre) {
        if op == OP_IMAGE_SAMPLE_EXPLICIT_LOD && ops.len() >= 6 {
            let mask = ops[4];
            assert_eq!(
                mask & 0x80,
                0,
                "cs explicit LOD sample must not set MinLod bit (0x80)"
            );
            if (mask & 0x02) != 0 && const_01_ids.contains(&ops[5]) {
                saw_folded_min_lod = true;
            }
        }
    }
    assert!(
        saw_folded_min_lod,
        "cs expected Sample(min_lod=0.1) to clamp Lod=0.0 via NMax and fold to 0.1"
    );
    for words in [&cs_pre, &cs_opt] {
        let caps = collect_caps(words);
        assert!(caps.contains(&CAP_SAMPLED_1D), "cs missing Sampled1D cap");
        assert_eq!(
            count_op(words, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            0,
            "cs must not emit implicit LOD sampling"
        );
        assert!(
            count_op(words, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 12,
            "cs expected >= 12 explicit sample ops (4 x 3)"
        );
    }

    // Cross-check parity with HLSL source lowering on ps_6_6
    let hlsl_ps = r#"
Texture1D<float4> gT1d : register(t0);
Texture1DArray<float4> gT1da : register(t1);
Texture3D<float4> gT3d : register(t2);
SamplerState gSmp : register(s0);
float4 main(float4 pos : SV_Position) : SV_Target {
    float u = pos.x * 0.01;
    float4 a = gT1d.Sample(gSmp, u) + gT1d.SampleBias(gSmp, u, 0.5) + gT1d.SampleLevel(gSmp, u, 0.0) + gT1d.SampleGrad(gSmp, u, 0.1, 0.1);
    float4 b = gT1da.Sample(gSmp, float2(u, 0.0)) + gT1da.SampleBias(gSmp, float2(u, 0.0), 0.5) + gT1da.SampleLevel(gSmp, float2(u, 0.0), 0.0) + gT1da.SampleGrad(gSmp, float2(u, 0.0), 0.1, 0.1);
    float4 c = gT3d.Sample(gSmp, float3(u, 0.5, 0.25)) + gT3d.SampleBias(gSmp, float3(u, 0.5, 0.25), 0.5) + gT3d.SampleLevel(gSmp, float3(u, 0.5, 0.25), 0.0) + gT3d.SampleGrad(gSmp, float3(u, 0.5, 0.25), float3(0.1,0,0), float3(0,0.1,0));
    float l = gT1d.CalculateLevelOfDetail(gSmp, u) + gT1da.CalculateLevelOfDetail(gSmp, u) + gT3d.CalculateLevelOfDetail(gSmp, float3(u, 0.5, 0.25));
    return a + b + c + float4(l, 0, 0, 1);
}
"#;
    let (_, hlsl_opt) = compile_and_check_opt(hlsl_ps, "main", "ps_6_6", "e471_hlsl_tex1d3d_ps");
    assert!(collect_caps(&hlsl_opt).contains(&CAP_SAMPLED_1D));
    assert!(collect_caps(&hlsl_opt).contains(&CAP_IMAGE_QUERY));
    assert!(count_op(&hlsl_opt, OP_IMAGE_QUERY_LOD) >= 3);
}

fn wrap_stage(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "main",
            format!(
                "{decls}\n[numthreads(8, 1, 1)]\nvoid main(uint3 dtid : SV_DispatchThreadID) {{\n    uint idx = dtid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
            ),
        ),
        "ps_6_6" => (
            "main",
            format!(
                "{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target {{\n    uint idx = (uint)pos.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    return outv;\n}}\n"
            ),
        ),
        "ms_6_5" => (
            "main",
            format!(
                "{decls}\nstruct Vert {{ float4 pos : SV_Position; float4 col : TEXCOORD0; }};\n[outputtopology(\"triangle\")]\n[numthreads(4, 1, 1)]\nvoid main(uint3 gtid : SV_GroupThreadID, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    uint idx = gtid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    if (idx < 3) {{ verts[idx].pos = float4((float)idx, 0.0, 0.0, 1.0); verts[idx].col = outv; }}\n    if (idx == 0) {{ tris[0] = uint3(0, 1, 2); gOut[0] = outv; }}\n}}\n"
            ),
        ),
        "as_6_5" => (
            "main",
            format!(
                "{decls}\nstruct Payload {{ float4 data; }};\ngroupshared Payload gPayload;\n[numthreads(4, 1, 1)]\nvoid main(uint3 gtid : SV_GroupThreadID) {{\n    uint idx = gtid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    if (idx == 0) {{ gPayload.data = outv; gOut[0] = outv; }}\n    DispatchMesh(1, 1, 1, gPayload);\n}}\n"
            ),
        ),
        "lib_6_5" => (
            "main",
            format!(
                "{decls}\nstruct Payload {{ float4 color; }};\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
            ),
        ),
        other => panic!("unsupported stage {other}"),
    }
}

#[test]
fn entry471_nonsquare_matrix_and_nested_struct_ctor_parity_all_5_stages() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let decls = r#"
struct Inner {
    float a;
    float b;
};
struct Outer {
    Inner arr[2];
};
struct Pair {
    Inner first;
    Inner second;
};
cbuffer Params : register(b0) {
    float4x4 gM44;
    float2x3 gM23;
    float3x4 gM34;
    float3x3 gM33;
    float2x2 gM22;
    int2x2 gI22;
    int2x3 gI23;
    float3 gV3;
    float2 gV2;
};
RWStructuredBuffer<float4> gOut : register(u0);
"#;
    let body = r#"
    float2x3 c23 = (float2x3)gM44;
    float3x2 c32 = (float3x2)gM44;
    float2x3 bcast = (float2x3)1.5;
    float2x3 zmat = (float2x3)0.0;
    float3x2 t32 = transpose(c23);
    float2x3 t23 = transpose(c32);
    int3x2 it32 = transpose(gI23);

    float2x4 p24 = mul(gM23 + bcast + zmat, gM34);
    float2 pv2 = mul(gM23, gV3);
    float3 pv3 = mul(gV2, gM23);
    float2x3 sc1 = mul(gM23, 2.0);
    float2x3 sc2 = mul(0.5, t23);

    float d2 = determinant(gM22);
    float d3 = determinant(gM33);
    float d4 = determinant(gM44);
    float di = determinant(gI22);
    float dt = determinant(transpose(gM22));

    Inner s0 = { 1.0, 2.0 };
    Inner s1 = { 3.0, 4.0 };
    Outer o_elided = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    Outer o_braced = { { { 5.0, 6.0 }, { 7.0, 8.0 } } };
    Outer o_cast = (Outer){ { 9.0, 10.0 }, { 11.0, 12.0 } };
    Outer o_zero = (Outer)0;
    Inner a_expr[2] = { s0, s1 };
    Inner a_flat[2] = { 1.0, 2.0, 3.0, 4.0 };
    Inner a_part[2] = { 1.0, 2.0 };
    Pair pr_part = { 1.0, 2.0 };

    float ssum = o_elided.arr[1].b + o_braced.arr[0].a + o_cast.arr[1].a + o_zero.arr[0].a
        + a_expr[0].a + a_flat[1].b + a_part[0].a + pr_part.first.b;
    float msum = p24[0][0] + p24[1][3] + pv2.x + pv3.z + sc1[0][1] + sc2[1][2]
        + t32[2][1] + (float)it32[2][1];
    outv = float4(msum, d2 + d3, d4 + di + dt, ssum);
"#;
    for target in stages {
        let (entry, src) = wrap_stage(target, decls, body);
        let (res, opt) =
            compile_and_check_opt(&src, entry, target, &format!("e471_mat_ctor_{target}"));
        if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
            let words = &res.spirv.words;
            assert!(
                count_op(words, OP_TRANSPOSE) >= 1,
                "[{target}] expected OpTranspose"
            );
            assert!(
                count_op(words, OP_MATRIX_TIMES_MATRIX) >= 1,
                "[{target}] expected OpMatrixTimesMatrix"
            );
            assert!(
                count_op(words, OP_MATRIX_TIMES_VECTOR) >= 1,
                "[{target}] expected OpMatrixTimesVector"
            );
            assert!(
                count_op(words, OP_VECTOR_TIMES_MATRIX) >= 1,
                "[{target}] expected OpVectorTimesMatrix"
            );
            assert!(
                count_op(words, OP_MATRIX_TIMES_SCALAR) >= 2,
                "[{target}] expected >= 2 OpMatrixTimesScalar"
            );
            assert!(
                collect_glsl_ops(words).contains(&GLSL_DETERMINANT),
                "[{target}] expected GLSL Determinant"
            );
        }
        let _ = opt;
    }

    // Negative: non-square determinant must be rejected across both SM5 and DX12U.
    let bad_body = "    float bad = determinant(gM23);\n    outv = float4(bad, 0.0, 0.0, 1.0);";
    for target in stages {
        let (entry, src) = wrap_stage(target, decls, bad_body);
        let err = compile_hlsl_to_spirv(
            &src,
            &HlslCompileOptions {
                source_name: "e471_bad_det",
                entry_point: entry,
                target,
                defines: &[],
                flags: 0,
            },
        )
        .expect_err(&format!(
            "[{target}] expected non-square determinant to fail"
        ));
        assert!(
            err.to_string().contains("square matrix"),
            "[{target}] unexpected determinant error: {err}"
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

#[test]
fn entry471_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let cases_per_stage = 528usize;
    let mut rng = SplitMix64(0xE471_2026_1221_4710);
    let mut total = 0usize;

    let decls = r#"
struct Inner { float a; float b; };
struct Outer { Inner arr[2]; };
cbuffer FuzzCb : register(b0) {
    float4x4 gM44;
    float2x3 gM23;
    float3x2 gM32;
    float3x4 gM34;
    float2x2 gM22;
    int2x3 gI23;
    float3 gV3;
    float2 gV2;
    uint gBits;
};
Texture1D<float4> gT1d : register(t0);
Texture1DArray<float4> gT1da : register(t1);
Texture3D<float4> gT3d : register(t2);
SamplerState gSmp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);
"#;

    for target in stages {
        for case_i in 0..cases_per_stage {
            let mode = rng.pick(6);
            let k = 1 + rng.pick(7);
            let fk = (k as f32) * 0.25;
            let body = match mode {
                0 => format!(
                    "    float2x3 m = (float2x3)gM44 + (float2x3){fk:.2};\n    float2x4 p = mul(m, gM34);\n    float3x2 tr = transpose(m);\n    outv = float4(p[0][0], p[1][2], tr[2][1], determinant(gM22));"
                ),
                1 => format!(
                    "    float3x2 m = (float3x2)gM44;\n    float2x3 tr = transpose(m);\n    float2 v = mul(tr, gV3);\n    float3 w = mul(gV2, tr);\n    float2x3 s = mul({fk:.2}, tr);\n    outv = float4(v.x, v.y, w.z, s[1][1]);"
                ),
                2 => format!(
                    "    Outer o = {{ {{ {fk:.2}, 2.0 }}, {{ 3.0, 4.0 }} }};\n    Outer oz = (Outer)0;\n    Inner a[2] = {{ {fk:.2}, 1.0 }};\n    outv = float4(o.arr[0].a, o.arr[1].b, oz.arr[0].a, a[0].a);"
                ),
                3 => format!(
                    "    float u = 0.1 + {fk:.2} * 0.2;\n    float4 t1 = gT1d.SampleLevel(gSmp, u, 0.0);\n    float4 t1a = gT1da.SampleGrad(gSmp, float2(u, 0.0), 0.1, 0.1);\n    float4 t3 = gT3d.SampleBias(gSmp, float3(u, 0.5, 0.25), 0.25);\n    outv = t1 + t1a + t3;"
                ),
                4 => format!(
                    "    uint x = gBits ^ {k}u;\n    int hi = firstbithigh(x);\n    int lo = firstbitlow(x);\n    uint rv = reversebits(x);\n    uint cb = countbits(rv);\n    outv = float4((float)hi, (float)lo, (float)(rv & 255u), (float)cb);"
                ),
                _ => format!(
                    "    int3x2 it = transpose(gI23);\n    min16float h = (min16float){fk:.2} + (min16float)gV2.x;\n    float det = determinant((float2x2)gM44) + determinant(gM32[0].x);\n    outv = float4((float)it[1][0], (float)h, det, (float){k});"
                ),
            };
            let (entry, src) = wrap_stage(target, decls, &body);
            let label = format!("e471_fuzz_{target}_{case_i}");
            let _ = compile_and_check_opt(&src, entry, target, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
