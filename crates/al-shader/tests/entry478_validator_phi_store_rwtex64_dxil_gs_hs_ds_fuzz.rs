//! Entry #478 integration tests:
//! 1. Hardened `validate_spirv` checks:
//!    - `OpStore` / `OpLoad`: pointer operand must have `OpTypePointer` and pointee type
//!      must match stored value type (`OpStore`) or result type (`OpLoad`).
//!    - `OpPhi`: every incoming `(value, block)` pair must reference a valid existing label
//!      in the same function, and every incoming value type must match the `OpPhi` result type.
//!    - `OpFunctionCall`: callee must be a declared `OpFunction`, argument count and every
//!      argument type must match `OpTypeFunction`, and result type must match return type.
//! 2. SM 6.6 64-bit `RWTexture1D`/`RWTexture2D`/`RWTexture3D` atomics (all 9 ops, signed
//!    `int64_t` and unsigned `uint64_t`) across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`
//!    (both HLSL and binary DXIL paths), confirming `Int64ImageEXT`, `Int64Atomics`, `Int64`,
//!    `SPV_EXT_shader_image_int64`, `R64ui`/`R64i`, `OpImageTexelPointer`, and clean opt.
//! 3. Binary DXIL `gs_6_5`, `hs_6_5`, and `ds_6_5` hardening: `emitStream`, `cutStream`,
//!    `emitThenCutStream`, dynamic `loadInput`/`storeOutput`/`storePatchConstant`/`loadPatchConstant`,
//!    multi-row patch constants, `SV_TessFactor`/`SV_InsideTessFactor`/`SV_DomainLocation`/
//!    `SV_GSInstanceID`/`SV_PrimitiveID`, and branching control flow with `phi`.
//! 4. 2,640 deterministic fuzz cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::BTreeSet;

use al_shader::dxbc::{build_dxbc_container, parse_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{lower_dxil_container_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::tessellation::validate_tessellation_spirv;
use al_shader::WaveTarget;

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
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_EMIT_STREAM_VERTEX: u16 = 220;
const OP_END_STREAM_PRIMITIVE: u16 = 221;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// SPIR-V capabilities, storage classes, formats, execution models
const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_IMAGE_1D: u32 = 44;
const CAP_GEOMETRY_STREAMS: u32 = 54;
const CAP_INT64_IMAGE_EXT: u32 = 5016;
const SC_FUNCTION: u32 = 7;
const IMAGE_FORMAT_R64UI: u32 = 40;
const IMAGE_FORMAT_R64I: u32 = 41;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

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
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_PHI: u32 = 16;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_LOAD_INPUT: i64 = 4;
const DXOP_STORE_OUTPUT: i64 = 5;
const DXOP_CREATE_HANDLE: i64 = 57;
const DXOP_ATOMIC_BINOP: i64 = 78;
const DXOP_ATOMIC_CMP_XCHG: i64 = 79;
const DXOP_EMIT_STREAM: i64 = 97;
const DXOP_CUT_STREAM: i64 = 98;
const DXOP_EMIT_THEN_CUT_STREAM: i64 = 99;
const DXOP_GS_INSTANCE_ID: i64 = 100;
const DXOP_OUTPUT_CONTROL_POINT_ID: i64 = 107;
const DXOP_LOAD_OUTPUT_CONTROL_POINT: i64 = 103;
const DXOP_LOAD_PATCH_CONSTANT: i64 = 104;
const DXOP_DOMAIN_LOCATION: i64 = 105;
const DXOP_STORE_PATCH_CONSTANT: i64 = 106;
const DXOP_PRIMITIVE_ID: i64 = 108;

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

fn decode_spv_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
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

fn collect_exts(words: &[u32]) -> BTreeSet<String> {
    iter_spv(words)
        .into_iter()
        .filter(|(op, _)| *op == OP_EXTENSION)
        .map(|(_, ops)| decode_spv_str(ops))
        .collect()
}

fn collect_storage_image_formats(words: &[u32]) -> BTreeSet<u32> {
    iter_spv(words)
        .into_iter()
        .filter_map(|(op, ops)| {
            if op == OP_TYPE_IMAGE && ops.len() >= 8 && ops[6] == 2 {
                Some(ops[7])
            } else {
                None
            }
        })
        .collect()
}

fn count_op(words: &[u32], target: u16) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|(op, _)| *op == target)
        .count()
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (((-v) as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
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

#[allow(clippy::too_many_arguments)]
fn emit_sig_md(
    w: &mut BitcodeWriter,
    next_md: &mut u64,
    sig_id_val: u64,
    sem_name: &str,
    comp_ty_val: u64,
    sem_kind_val: u64,
    idx_val: u64,
    interp_val: u64,
    rows_val: u64,
    cols_val: u64,
    start_row_val: u64,
    start_col_val: u64,
) -> u64 {
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let s_id = mk_i(w, next_md, sig_id_val);
    let n_id = {
        let id = *next_md;
        write_str_rec(w, 4, METADATA_STRING, sem_name);
        *next_md += 1;
        id + 1
    };
    let ct_id = mk_i(w, next_md, comp_ty_val);
    let sk_id = mk_i(w, next_md, sem_kind_val);
    let idx_node = {
        let id = *next_md;
        let v = mk_i(w, next_md, idx_val);
        let nid = id + 1;
        let _ = v;
        let actual = *next_md;
        w.write_unabbrev(4, METADATA_NODE, &[nid]);
        *next_md += 1;
        actual + 1
    };
    let im_id = mk_i(w, next_md, interp_val);
    let r_id = mk_i(w, next_md, rows_val);
    let c_id = mk_i(w, next_md, cols_val);
    let sr_id = mk_i(w, next_md, start_row_val);
    let sc_id = mk_i(w, next_md, start_col_val);
    let elem = *next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            s_id, n_id, ct_id, sk_id, idx_node, im_id, r_id, c_id, sr_id, sc_id, 0,
        ],
    );
    *next_md += 1;
    elem + 1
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
                "{decls}\n[numthreads(1, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[dtid.x] = outv;\n}}\n"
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
                "{decls}\nstruct MVert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(1, 1, 1)]\nvoid MSMain(out vertices MVert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[0] = outv;\n    verts[0].pos = outv;\n    verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);\n    verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);\n    tris[0] = uint3(0, 1, 2);\n}}\n"
            ),
        ),
        "as_6_5" => (
            "ASMain",
            format!(
                "{decls}\nstruct Pay {{ float4 v; }};\ngroupshared Pay gPay;\n[numthreads(1, 1, 1)]\nvoid ASMain() {{\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[0] = outv;\n    gPay.v = outv;\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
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

fn spv_header(bound: u32) -> Vec<u32> {
    vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0]
}

fn emit_base_types(w: &mut Vec<u32>) {
    // 1: void, 2: bool, 3: u32, 4: f32, 5: fn() -> void, 6: ptr(Function, u32),
    // 7: ptr(Function, f32), 8: u32 42, 9: f32 1.0, 10: bool true
    // 11: main fn
    push_spv_inst(w, OP_CAPABILITY, &[CAP_SHADER]);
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
    push_spv_inst(w, OP_TYPE_POINTER, &[7, SC_FUNCTION, 4]);
    push_spv_inst(w, OP_CONSTANT, &[3, 8, 42]);
    push_spv_inst(w, OP_CONSTANT, &[4, 9, 1.0f32.to_bits()]);
    push_spv_inst(w, OP_CONSTANT_TRUE, &[2, 10]);
}

#[test]
fn entry478_validate_spirv_store_load_phi_and_fncall_strict() {
    // 1. OpStore / OpLoad negative cases
    {
        // OpStore with non-pointer operand (constant u32 id 8 instead of pointer var 13)
        let mut spv = spv_header(32);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_VARIABLE, &[6, 13, SC_FUNCTION]);
        push_spv_inst(&mut spv, OP_STORE, &[8, 8]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpStore non-pointer must fail");
        assert!(
            err.message().contains("non-pointer"),
            "unexpected OpStore error: {}",
            err.message()
        );
    }
    {
        // OpStore with unknown pointer ID 29
        let mut spv = spv_header(32);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_STORE, &[29, 8]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpStore unknown pointer must fail");
        assert!(
            err.message().contains("unknown type"),
            "unexpected OpStore error: {}",
            err.message()
        );
    }
    {
        // OpStore type mismatch (u32 ptr, f32 value)
        let mut spv = spv_header(32);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_VARIABLE, &[6, 13, SC_FUNCTION]);
        push_spv_inst(&mut spv, OP_STORE, &[13, 9]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpStore type mismatch must fail");
        assert!(
            err.message().contains("OpStore type mismatch"),
            "unexpected OpStore error: {}",
            err.message()
        );
    }
    {
        // OpLoad with non-pointer operand
        let mut spv = spv_header(32);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_LOAD, &[3, 14, 8]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpLoad non-pointer must fail");
        assert!(
            err.message().contains("non-pointer"),
            "unexpected OpLoad error: {}",
            err.message()
        );
    }
    {
        // OpLoad type mismatch (u32 ptr, f32 result)
        let mut spv = spv_header(32);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_VARIABLE, &[6, 13, SC_FUNCTION]);
        push_spv_inst(&mut spv, OP_LOAD, &[4, 14, 13]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpLoad type mismatch must fail");
        assert!(
            err.message().contains("OpLoad") && err.message().contains("type mismatch"),
            "unexpected OpLoad error: {}",
            err.message()
        );
    }

    // 2. OpPhi negative cases
    {
        // OpPhi incoming value type mismatch
        let mut spv = spv_header(32);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_SELECTION_MERGE, &[15, 0]);
        push_spv_inst(&mut spv, OP_BRANCH_CONDITIONAL, &[10, 13, 14]);
        push_spv_inst(&mut spv, OP_LABEL, &[13]);
        push_spv_inst(&mut spv, OP_BRANCH, &[15]);
        push_spv_inst(&mut spv, OP_LABEL, &[14]);
        push_spv_inst(&mut spv, OP_BRANCH, &[15]);
        push_spv_inst(&mut spv, OP_LABEL, &[15]);
        push_spv_inst(&mut spv, OP_PHI, &[3, 16, 8, 13, 9, 14]); // 9 is f32, phi expects u32
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpPhi type mismatch must fail");
        assert!(
            err.message().contains("OpPhi") && err.message().contains("type mismatch"),
            "unexpected OpPhi error: {}",
            err.message()
        );
    }
    {
        // OpPhi referencing label from another function
        let mut spv = spv_header(40);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 20, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[21]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);

        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_BRANCH, &[15]);
        push_spv_inst(&mut spv, OP_LABEL, &[15]);
        push_spv_inst(&mut spv, OP_PHI, &[3, 16, 8, 12, 8, 21]); // 21 is in helper fn 20
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpPhi cross-function label must fail");
        assert!(
            err.message().contains("undefined label ID 21"),
            "unexpected OpPhi error: {}",
            err.message()
        );
    }
    {
        // OpPhi odd operand count
        let mut spv = spv_header(32);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_BRANCH, &[15]);
        push_spv_inst(&mut spv, OP_LABEL, &[15]);
        push_spv_inst(&mut spv, OP_PHI, &[3, 16, 8]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpPhi odd operand count must fail");
        assert!(
            err.message().contains("pairs"),
            "unexpected OpPhi error: {}",
            err.message()
        );
    }

    // 3. OpFunctionCall negative cases
    let build_call_spv = |call_ops: &[u32]| {
        let mut spv = spv_header(40);
        emit_base_types(&mut spv);
        push_spv_inst(&mut spv, OP_TYPE_FUNCTION, &[18, 4, 3, 2]); // (u32, bool) -> f32
        push_spv_inst(&mut spv, OP_FUNCTION, &[4, 20, 0, 18]);
        push_spv_inst(&mut spv, OP_FUNCTION_PARAMETER, &[3, 21]);
        push_spv_inst(&mut spv, OP_FUNCTION_PARAMETER, &[2, 22]);
        push_spv_inst(&mut spv, OP_LABEL, &[23]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);

        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 11, 0, 5]);
        push_spv_inst(&mut spv, OP_LABEL, &[12]);
        push_spv_inst(&mut spv, OP_FUNCTION_CALL, call_ops);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        spv
    };
    {
        let err = validate_spirv(&build_call_spv(&[4, 25, 35, 8, 10]))
            .expect_err("undeclared callee must fail");
        assert!(
            err.message().contains("not a declared OpFunction"),
            "got: {}",
            err.message()
        );
    }
    {
        let err = validate_spirv(&build_call_spv(&[4, 25, 20, 8]))
            .expect_err("arg count mismatch must fail");
        assert!(
            err.message().contains("argument count mismatch"),
            "got: {}",
            err.message()
        );
    }
    {
        let err = validate_spirv(&build_call_spv(&[4, 25, 20, 9, 10]))
            .expect_err("arg type mismatch must fail");
        assert!(
            err.message().contains("arg[0] type mismatch"),
            "got: {}",
            err.message()
        );
    }
    {
        let err = validate_spirv(&build_call_spv(&[3, 25, 20, 8, 10]))
            .expect_err("return type mismatch must fail");
        assert!(
            err.message().contains("return type mismatch"),
            "got: {}",
            err.message()
        );
    }

    // 4. Positive combined case: OpVariable + OpStore + OpLoad + loop-header OpPhi + OpFunctionCall
    let mut good = spv_header(48);
    emit_base_types(&mut good);
    push_spv_inst(&mut good, OP_TYPE_FUNCTION, &[18, 4, 3, 2]); // (u32, bool) -> f32
    push_spv_inst(&mut good, OP_FUNCTION, &[4, 20, 0, 18]);
    push_spv_inst(&mut good, OP_FUNCTION_PARAMETER, &[3, 21]);
    push_spv_inst(&mut good, OP_FUNCTION_PARAMETER, &[2, 22]);
    push_spv_inst(&mut good, OP_LABEL, &[23]);
    push_spv_inst(&mut good, 254 /* OpReturnValue */, &[9]);
    push_spv_inst(&mut good, OP_FUNCTION_END, &[]);

    push_spv_inst(&mut good, OP_FUNCTION, &[1, 11, 0, 5]);
    push_spv_inst(&mut good, OP_LABEL, &[12]);
    push_spv_inst(&mut good, OP_VARIABLE, &[6, 13, SC_FUNCTION]);
    push_spv_inst(&mut good, OP_VARIABLE, &[7, 14, SC_FUNCTION]);
    push_spv_inst(&mut good, OP_STORE, &[13, 8]);
    push_spv_inst(&mut good, OP_LOAD, &[3, 15, 13]);
    push_spv_inst(&mut good, OP_FUNCTION_CALL, &[4, 16, 20, 15, 10]);
    push_spv_inst(&mut good, OP_STORE, &[14, 16]);
    push_spv_inst(&mut good, OP_BRANCH, &[30]);
    push_spv_inst(&mut good, OP_LABEL, &[30]);
    // Forward-referencing loop-header OpPhi referencing %32 from %31
    push_spv_inst(&mut good, OP_PHI, &[3, 33, 15, 12, 32, 31]);
    push_spv_inst(&mut good, OP_LOOP_MERGE, &[34, 31, 0]);
    push_spv_inst(&mut good, OP_BRANCH_CONDITIONAL, &[10, 31, 34]);
    push_spv_inst(&mut good, OP_LABEL, &[31]);
    push_spv_inst(&mut good, OP_LOAD, &[3, 32, 13]);
    push_spv_inst(&mut good, OP_BRANCH, &[30]);
    push_spv_inst(&mut good, OP_LABEL, &[34]);
    push_spv_inst(&mut good, OP_STORE, &[13, 33]);
    push_spv_inst(&mut good, OP_RETURN, &[]);
    push_spv_inst(&mut good, OP_FUNCTION_END, &[]);
    validate_spirv(&good).expect("valid Store/Load/Phi/FunctionCall module must pass");
}

#[test]
fn entry478_hlsl_rwtexture64_atomics_all_9_ops_across_stages() {
    let decls = r#"
RWTexture1D<uint64_t> gU1 : register(u0);
RWTexture2D<uint64_t> gU2 : register(u1);
RWTexture3D<uint64_t> gU3 : register(u2);
RWTexture1D<int64_t> gS1 : register(u3);
RWTexture2D<int64_t> gS2 : register(u4);
RWTexture3D<int64_t> gS3 : register(u5);
RWStructuredBuffer<float4> gOut : register(u6);
"#;
    let body = r#"
    uint64_t origU = 0ul;
    int64_t origS = 0l;
    InterlockedAdd(gU1[1u], 1ul, origU);
    InterlockedMin(gU1[2u], 2ul, origU);
    InterlockedMax(gU2[uint2(1u, 2u)], 3ul, origU);
    InterlockedAnd(gU2[uint2(2u, 3u)], 0xFFul, origU);
    InterlockedOr(gU3[uint3(1u, 2u, 3u)], 0x10ul, origU);
    InterlockedXor(gU3[uint3(2u, 1u, 0u)], 0x55ul, origU);
    InterlockedExchange(gU2[uint2(0u, 0u)], 9ul, origU);
    InterlockedCompareExchange(gU2[uint2(3u, 3u)], 9ul, 10ul, origU);
    InterlockedCompareStore(gU1[0u], 1ul, 2ul);
    InterlockedAdd64(gS1[1u], 1l, origS);
    InterlockedMin64(gS2[uint2(1u, 1u)], -5l, origS);
    InterlockedMax64(gS3[uint3(1u, 1u, 1u)], 7l, origS);
    InterlockedAnd64(gS1[2u], 0xFFl, origS);
    InterlockedOr64(gS2[uint2(2u, 2u)], 4l, origS);
    InterlockedXor64(gS3[uint3(0u, 1u, 2u)], 3l, origS);
    InterlockedExchange64(gS2[uint2(0u, 1u)], 11l, origS);
    InterlockedCompareExchange64(gS2[uint2(1u, 0u)], 11l, 12l, origS);
    InterlockedCompareStore64(gS1[3u], 12l, 13l);
    outv = float4((float)(origU & 255ul), (float)(origS & 255l), 1.0, 1.0);
"#;
    for target in ["cs_6_6", "ps_6_6", "ms_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage(target, decls, body);
        let (res, opt) =
            compile_and_check_opt(&src, entry, target, &format!("e478_rwtex64_{target}"));
        let words = &res.spirv.words;
        let caps = collect_caps(words);
        let exts = collect_exts(words);
        let fmts = collect_storage_image_formats(words);
        assert!(caps.contains(&CAP_INT64), "[{target}] missing Int64");
        assert!(
            caps.contains(&CAP_INT64_ATOMICS),
            "[{target}] missing Int64Atomics"
        );
        assert!(
            caps.contains(&CAP_INT64_IMAGE_EXT),
            "[{target}] missing Int64ImageEXT"
        );
        assert!(caps.contains(&CAP_IMAGE_1D), "[{target}] missing Image1D");
        assert!(
            exts.contains("SPV_EXT_shader_image_int64"),
            "[{target}] missing SPV_EXT_shader_image_int64"
        );
        assert!(
            fmts.contains(&IMAGE_FORMAT_R64UI),
            "[{target}] missing R64ui format in {fmts:?}"
        );
        assert!(
            fmts.contains(&IMAGE_FORMAT_R64I),
            "[{target}] missing R64i format in {fmts:?}"
        );
        assert!(
            count_op(words, OP_IMAGE_TEXEL_POINTER) >= 18,
            "[{target}] expected >= 18 OpImageTexelPointer"
        );
        for op in [
            OP_ATOMIC_I_ADD,
            OP_ATOMIC_U_MIN,
            OP_ATOMIC_S_MIN,
            OP_ATOMIC_U_MAX,
            OP_ATOMIC_S_MAX,
            OP_ATOMIC_AND,
            OP_ATOMIC_OR,
            OP_ATOMIC_XOR,
            OP_ATOMIC_EXCHANGE,
            OP_ATOMIC_COMPARE_EXCHANGE,
        ] {
            assert!(count_op(words, op) >= 1, "[{target}] missing opcode {op}");
            assert!(
                count_op(&opt, op) >= 1,
                "[{target}] opt dropped opcode {op}"
            );
        }
    }
}

fn build_dxil_rwtex64_atomics_dxbc(stage: DxbcProgramStage, stage_str: &str) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[10]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 2: i64
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 4]); // 7: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 5, 1, 1, 1, 1, 2]); // 8: atomicBinOp.i64
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 5, 1, 1, 1, 2, 2]); // 9: atomicCmpXchg.i64
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: atomicBinOp.i64
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3: atomicCompareExchange.i64

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.atomicBinOp.i64"),
        (3, "dx.op.atomicCompareExchange.i64"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    // Module constants: 4..=12
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 4: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 5: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 6: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 7: 5 (shape 3D)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8: 6 (SM major / elem I64)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 9: 7 (elem U64)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 10: 4 (numthreads tag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 11: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 12: 8
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[1, val_id]);
        *next_md += 1;
        id + 1
    };
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, stage_str);
    next_md += 1;
    let md_maj = mk_i(&mut w, &mut next_md, 8); // 6
    let md_min = mk_i(&mut w, &mut next_md, 8); // 6
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj, md_min]);
    next_md += 1;

    // UAV entries: u0 = RWTexture1D<u64>(shape=1, elem=7), u1 = RWTexture2D<i64>(shape=2, elem=6),
    // u2 = RWTexture3D<u64>(shape=5, elem=7)
    let mut emit_uav = |reg_val: u64, shape_val: u64, elem_val: u64| -> u64 {
        let tag_zero = mk_i(&mut w, &mut next_md, 4);
        let elem_md = mk_i(&mut w, &mut next_md, elem_val);
        let tags_md = next_md;
        w.write_unabbrev(4, METADATA_NODE, &[tag_zero, elem_md]);
        next_md += 1;

        let range_id = mk_i(&mut w, &mut next_md, reg_val);
        let name_md = {
            let id = next_md;
            write_str_rec(&mut w, 4, METADATA_STRING, "rwtex64");
            next_md += 1;
            id + 1
        };
        let sp_md = mk_i(&mut w, &mut next_md, 4);
        let rg_md = mk_i(&mut w, &mut next_md, reg_val);
        let sz_md = mk_i(&mut w, &mut next_md, 5);
        let sh_md = mk_i(&mut w, &mut next_md, shape_val);
        let node = next_md;
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[
                range_id,
                0,
                name_md,
                sp_md,
                rg_md,
                sz_md,
                sh_md,
                0,
                0,
                0,
                tags_md + 1,
            ],
        );
        next_md += 1;
        node + 1
    };
    let u0_md = emit_uav(4, 5, 9); // reg=0, shape=1, elem=7 (U64)
    let u1_md = emit_uav(5, 6, 8); // reg=1, shape=2, elem=6 (I64)
    let u2_md = emit_uav(6, 7, 9); // reg=2, shape=5, elem=7 (U64)
    let uav_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[u0_md, u1_md, u2_md]);
    next_md += 1;
    let md_res = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[0, uav_list + 1, 0, 0]);
    next_md += 1;

    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[6, 0]);
    next_md += 1;
    let md_props = if stage == DxbcProgramStage::Compute {
        let nt_tag = mk_i(&mut w, &mut next_md, 10);
        let n1 = mk_i(&mut w, &mut next_md, 5);
        let nt_node = next_md;
        w.write_unabbrev(4, METADATA_NODE, &[n1, n1, n1]);
        next_md += 1;
        let p = next_md;
        w.write_unabbrev(4, METADATA_NODE, &[nt_tag, nt_node + 1]);
        next_md += 1;
        p + 1
    } else {
        0
    };
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, 0, 0, md_props],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    // Function body: locals start at 13
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_op_ch = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE)],
    );
    let c_op_ab = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_ATOMIC_BINOP)]);
    let c_op_cmpx = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_ATOMIC_CMP_XCHG)],
    );
    let mut c_ops = Vec::new();
    let mut idx = 16usize;
    for v in 0..=8i64 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        c_ops.push(idx);
        idx += 1;
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_rc_uav = idx;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // class 1 = UAV
    idx += 1;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_b0 = idx;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    idx += 1;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_i64_7 = idx;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]);
    idx += 1;
    let c_i64_9 = idx;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]);
    idx += 1;
    w.end_subblock(4, fcb);

    let mut cur = idx;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call = |w: &mut BitcodeWriter, cur: &mut usize, callee: usize, args: &[usize]| {
        let mut ops = vec![0u64, 0, rel(*cur, callee)];
        for &a in args {
            ops.push(rel(*cur, a));
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
        let id = *cur;
        *cur += 1;
        id
    };

    let h_u0 = emit_call(
        &mut w,
        &mut cur,
        1,
        &[c_op_ch, c_rc_uav, c_ops[0], c_ops[0], c_b0],
    );
    let h_u1 = emit_call(
        &mut w,
        &mut cur,
        1,
        &[c_op_ch, c_rc_uav, c_ops[1], c_ops[1], c_b0],
    );
    let h_u2 = emit_call(
        &mut w,
        &mut cur,
        1,
        &[c_op_ch, c_rc_uav, c_ops[2], c_ops[2], c_b0],
    );
    for (op_i, &c_op) in c_ops.iter().enumerate().take(9) {
        let h = match op_i % 3 {
            0 => h_u0,
            1 => h_u1,
            _ => h_u2,
        };
        let _ = emit_call(
            &mut w,
            &mut cur,
            2,
            &[c_op_ab, h, c_op, c_ops[1], c_ops[2], c_ops[3], c_i64_7],
        );
    }
    let _ = emit_call(
        &mut w,
        &mut cur,
        3,
        &[
            c_op_cmpx, h_u1, c_ops[1], c_ops[2], c_ops[0], c_i64_7, c_i64_9,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(stage, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry478_binary_dxil_rwtexture64_atomics_cs_and_ps() {
    for (stage, stage_str, label) in [
        (DxbcProgramStage::Compute, "cs", "e478_dxil_rwtex64_cs"),
        (DxbcProgramStage::Pixel, "ps", "e478_dxil_rwtex64_ps"),
    ] {
        let dxbc = build_dxil_rwtex64_atomics_dxbc(stage, stage_str);
        let container = parse_dxbc_container(&dxbc).expect("parse DXBC");
        let lowered = lower_dxil_container_to_spirv(&container, label, WaveTarget::Wave32, None)
            .unwrap_or_else(|e| panic!("[{label}] lower failed: {e}"));
        let opt = check_spirv_and_double_opt(&lowered.spirv.words, label);
        let words = &lowered.spirv.words;
        let caps = collect_caps(words);
        let exts = collect_exts(words);
        let fmts = collect_storage_image_formats(words);
        assert!(caps.contains(&CAP_INT64), "[{label}] missing Int64");
        assert!(
            caps.contains(&CAP_INT64_ATOMICS),
            "[{label}] missing Int64Atomics"
        );
        assert!(
            caps.contains(&CAP_INT64_IMAGE_EXT),
            "[{label}] missing Int64ImageEXT"
        );
        assert!(caps.contains(&CAP_IMAGE_1D), "[{label}] missing Image1D");
        assert!(
            exts.contains("SPV_EXT_shader_image_int64"),
            "[{label}] missing SPV_EXT_shader_image_int64"
        );
        assert!(
            fmts.contains(&IMAGE_FORMAT_R64UI),
            "[{label}] missing R64ui in {fmts:?}"
        );
        assert!(
            fmts.contains(&IMAGE_FORMAT_R64I),
            "[{label}] missing R64i in {fmts:?}"
        );
        assert!(
            count_op(words, OP_IMAGE_TEXEL_POINTER) == 10,
            "[{label}] expected 10 OpImageTexelPointer"
        );
        for op in [
            OP_ATOMIC_I_ADD,
            OP_ATOMIC_AND,
            OP_ATOMIC_OR,
            OP_ATOMIC_XOR,
            OP_ATOMIC_S_MIN,
            OP_ATOMIC_S_MAX,
            OP_ATOMIC_U_MIN,
            OP_ATOMIC_U_MAX,
            OP_ATOMIC_EXCHANGE,
            OP_ATOMIC_COMPARE_EXCHANGE,
        ] {
            assert!(count_op(words, op) == 1, "[{label}] expected 1 opcode {op}");
            assert!(count_op(&opt, op) == 1, "[{label}] opt lost opcode {op}");
        }
    }
}

fn build_dxil_gs65_hardening_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[10]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 6: gsInstanceID / primitiveID
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 7: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 8: storeOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2]); // 9: emit/cut/emitThenCut
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: gsInstanceID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: primitiveID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 4: storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 5: emitStream
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 6: cutStream
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 7: emitThenCutStream

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.gsInstanceID"),
        (2, "dx.op.primitiveID"),
        (3, "dx.op.loadInput.f32"),
        (4, "dx.op.storeOutput.f32"),
        (5, "dx.op.emitStream"),
        (6, "dx.op.cutStream"),
        (7, "dx.op.emitThenCutStream"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let mut c_ints = Vec::new();
    for v in 0..=9i64 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        c_ints.push(8 + v as usize);
    }
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "gs");
    next_md += 1;
    let md_maj = mk_i(&mut w, &mut next_md, c_ints[6] as u64);
    let md_min = mk_i(&mut w, &mut next_md, c_ints[5] as u64);
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj, md_min]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[5, 0]);
    next_md += 1;

    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        c_ints[0] as u64,
        "SV_Position",
        c_ints[9] as u64,
        c_ints[3] as u64,
        c_ints[0] as u64,
        c_ints[0] as u64,
        c_ints[1] as u64,
        c_ints[4] as u64,
        c_ints[0] as u64,
        c_ints[0] as u64,
    );
    let in_arr = emit_sig_md(
        &mut w,
        &mut next_md,
        c_ints[1] as u64,
        "ATTR",
        c_ints[9] as u64,
        c_ints[0] as u64,
        c_ints[0] as u64,
        c_ints[0] as u64,
        c_ints[2] as u64, // 2 rows
        c_ints[4] as u64,
        c_ints[1] as u64,
        c_ints[0] as u64,
    );
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        c_ints[0] as u64,
        "SV_Position",
        c_ints[9] as u64,
        c_ints[3] as u64,
        c_ints[0] as u64,
        c_ints[0] as u64,
        c_ints[1] as u64,
        c_ints[4] as u64,
        c_ints[0] as u64,
        c_ints[0] as u64,
    );
    let md_in = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos, in_arr]);
    next_md += 1;
    let md_out = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_in + 1, md_out + 1, 0]);
    next_md += 1;

    let gs_tag = mk_i(&mut w, &mut next_md, c_ints[1] as u64);
    let gs_in_p = mk_i(&mut w, &mut next_md, c_ints[3] as u64); // triangles
    let gs_maxv = mk_i(&mut w, &mut next_md, c_ints[6] as u64);
    let gs_mask = mk_i(&mut w, &mut next_md, c_ints[3] as u64); // streams 0 and 1
    let gs_topo = mk_i(&mut w, &mut next_md, c_ints[1] as u64); // points
    let gs_inst = mk_i(&mut w, &mut next_md, c_ints[2] as u64);
    let md_gs = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[gs_in_p, gs_maxv, gs_mask, gs_topo, gs_inst],
    );
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[gs_tag, md_gs + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    // 4 blocks: entry(0), then(1), else(2), merge(3)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[4]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_gsid = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_GS_INSTANCE_ID)],
    );
    let c_op_pid = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_PRIMITIVE_ID)]);
    let c_op_li = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_LOAD_INPUT)]);
    let c_op_so = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_STORE_OUTPUT)]);
    let c_op_es = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_EMIT_STREAM)]);
    let c_op_cs = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_CUT_STREAM)]);
    let c_op_etc = 24usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_EMIT_THEN_CUT_STREAM)],
    );
    let c_i0 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_c0 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_f1 = 28usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    let c_f2 = 29usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]);
    w.end_subblock(4, fcb);

    let mut cur = 30usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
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
        };

    // Block 0: read gsInstanceID, primitiveID, dynamic-row/dynamic-vtx loadInput, branch
    let gsid = emit_call(&mut w, &mut cur, true, 1, &[c_op_gsid]);
    let pid = emit_call(&mut w, &mut cur, true, 2, &[c_op_pid]);
    let dyn_row = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, pid), rel(cur, c_i1), 5]); // and pid, 1
    cur += 1;
    let attr_v = emit_call(
        &mut w,
        &mut cur,
        true,
        3,
        &[c_op_li, c_i1, dyn_row, c_c0, gsid],
    );
    let cond = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, gsid), rel(cur, c_i0), 32],
    ); // icmp eq
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, cond)]);

    // Block 1: emitStream(0), cutStream(0)
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        4,
        &[c_op_so, c_i0, c_i0, c_c0, attr_v],
    );
    let _ = emit_call(&mut w, &mut cur, false, 5, &[c_op_es, c_i0]);
    let _ = emit_call(&mut w, &mut cur, false, 6, &[c_op_cs, c_i0]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);

    // Block 2: emitThenCutStream(1)
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        4,
        &[c_op_so, c_i0, c_i0, c_c0, c_f2],
    );
    let _ = emit_call(&mut w, &mut cur, false, 7, &[c_op_etc, c_i1]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);

    // Block 3: phi + storeOutput + ret
    let phi_v = cur;
    let rel_f1 = encode_signed_vbr((cur as i64) - (c_f1 as i64));
    let rel_f2 = encode_signed_vbr((cur as i64) - (c_f2 as i64));
    w.write_unabbrev(4, FUNC_CODE_INST_PHI, &[1, rel_f1, 1, rel_f2, 2]);
    cur += 1;
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        4,
        &[c_op_so, c_i0, c_i0, c_c0, phi_v],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Geometry, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

fn build_dxil_hs65_hardening_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 5: outputControlPointID / primitiveID
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 6: loadInput / loadOutputControlPoint / loadPatchConstant
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 7: storeOutput / storePatchConstant
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 1: patch_const
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 2: outputControlPointID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 3: primitiveID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 4: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 5: storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 6: loadOutputControlPoint.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 7: storePatchConstant.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 8: loadPatchConstant.f32

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "patch_const"),
        (2, "dx.op.outputControlPointID"),
        (3, "dx.op.primitiveID"),
        (4, "dx.op.loadInput.f32"),
        (5, "dx.op.storeOutput.f32"),
        (6, "dx.op.loadOutputControlPoint.f32"),
        (7, "dx.op.storePatchConstant.f32"),
        (8, "dx.op.loadPatchConstant.f32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let mut ci = Vec::new();
    for v in 0..=6i64 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        ci.push(9 + v as usize);
    }
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 16: f32
    let c_f32_ty = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(25)]); // 17: TessFactor
    let c_tf = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(26)]); // 18: InsideTessFactor
    let c_itf = 18usize;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(64.0f32.to_bits())]); // 19: maxTess
    let c_max_t = 19usize;
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "hs");
    next_md += 1;
    let md_maj = mk_i(&mut w, &mut next_md, ci[6] as u64);
    let md_min = mk_i(&mut w, &mut next_md, ci[5] as u64);
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj, md_min]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    next_md += 1;

    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        c_f32_ty as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        c_f32_ty as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    // Multi-row output attribute (rows = 2)
    let out_attr = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[1] as u64,
        "TEXCOORD",
        c_f32_ty as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[2] as u64,
        ci[4] as u64,
        ci[1] as u64,
        ci[0] as u64,
    );
    let pc_outer = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_TessFactor",
        c_f32_ty as u64,
        c_tf as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[3] as u64,
        ci[1] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let pc_inner = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[1] as u64,
        "SV_InsideTessFactor",
        c_f32_ty as u64,
        c_itf as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[1] as u64,
        ci[1] as u64,
        ci[0] as u64,
    );
    // Multi-row patch constant (rows = 2)
    let pc_user = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[2] as u64,
        "PATCHDATA",
        c_f32_ty as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[2] as u64,
        ci[4] as u64,
        ci[2] as u64,
        ci[0] as u64,
    );

    let md_in = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos]);
    next_md += 1;
    let md_out = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos, out_attr]);
    next_md += 1;
    let md_pc = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[pc_outer, pc_inner, pc_user]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_in + 1, md_out + 1, md_pc + 1]);
    next_md += 1;

    let md_pcf_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 1]);
    next_md += 1;
    let hs_tag = mk_i(&mut w, &mut next_md, ci[3] as u64);
    let hs_cp = mk_i(&mut w, &mut next_md, ci[3] as u64);
    let hs_dom = mk_i(&mut w, &mut next_md, ci[2] as u64); // tri
    let hs_part = mk_i(&mut w, &mut next_md, ci[1] as u64);
    let hs_prim = mk_i(&mut w, &mut next_md, ci[3] as u64);
    let md_max_t = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[1, c_max_t as u64]);
    next_md += 1;
    let md_hs = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            md_pcf_fn + 1,
            hs_cp,
            hs_cp,
            hs_dom,
            hs_part,
            hs_prim,
            md_max_t + 1,
        ],
    );
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[hs_tag, md_hs + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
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
        };

    // Main control point function (locals start at 20)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_cpid = 20usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_OUTPUT_CONTROL_POINT_ID)],
    );
    let c_op_li = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_LOAD_INPUT)]);
    let c_op_so = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_STORE_OUTPUT)]);
    let c_i0 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_c0 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.end_subblock(4, fcb);

    let mut cur = 26usize;
    let cpid = emit_call(&mut w, &mut cur, true, 2, &[c_op_cpid]);
    let dyn_r = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, cpid), rel(cur, c_i1), 5],
    ); // and cpid, 1
    cur += 1;
    let pos_x = emit_call(
        &mut w,
        &mut cur,
        true,
        4,
        &[c_op_li, c_i0, c_i0, c_c0, cpid],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[c_op_so, c_i0, c_i0, c_c0, pos_x],
    );
    // Dynamic multi-row storeOutput
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[c_op_so, c_i1, dyn_r, c_c0, pos_x],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Patch constant function (locals start at 20)
    let pfb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let pfcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let p_op_pid = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_PRIMITIVE_ID)]);
    let p_op_lcp = 21usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_LOAD_OUTPUT_CONTROL_POINT)],
    );
    let p_op_spc = 22usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_STORE_PATCH_CONSTANT)],
    );
    let p_op_lpc = 23usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_LOAD_PATCH_CONSTANT)],
    );
    let p_i0 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let p_i1 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let p_i2 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let p_c0 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let p_f4 = 28usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(4.0f32.to_bits())]);
    w.end_subblock(4, pfcb);

    let mut pcur = 29usize;
    let pid = emit_call(&mut w, &mut pcur, true, 3, &[p_op_pid]);
    let dyn_row = pcur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(pcur, pid), rel(pcur, p_i1), 5],
    ); // and pid, 1
    pcur += 1;
    let cp0 = emit_call(
        &mut w,
        &mut pcur,
        true,
        6,
        &[p_op_lcp, p_i0, p_i0, p_c0, dyn_row],
    );
    // Dynamic row storePatchConstant on SV_TessFactor + constant InsideTessFactor + dynamic multi-row user patch const
    let _ = emit_call(
        &mut w,
        &mut pcur,
        false,
        7,
        &[p_op_spc, p_i0, dyn_row, p_c0, p_f4],
    );
    let _ = emit_call(
        &mut w,
        &mut pcur,
        false,
        7,
        &[p_op_spc, p_i1, p_i0, p_c0, cp0],
    );
    let _ = emit_call(
        &mut w,
        &mut pcur,
        false,
        7,
        &[p_op_spc, p_i2, dyn_row, p_c0, cp0],
    );
    // Read back patch constants inside Hull shader (must use SC_OUTPUT!)
    let _tf_rd = emit_call(&mut w, &mut pcur, true, 8, &[p_op_lpc, p_i0, dyn_row, p_c0]);
    let _pc_rd = emit_call(&mut w, &mut pcur, true, 8, &[p_op_lpc, p_i2, dyn_row, p_c0]);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, pfb);

    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Hull, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

fn build_dxil_ds65_hardening_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 3]); // 5: domainLocation
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 6: primitiveID
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 7: loadInput / loadOutputControlPoint / loadPatchConstant
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 8: storeOutput
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1: domainLocation
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: primitiveID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 4: loadPatchConstant.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 5: storeOutput.f32

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.domainLocation"),
        (2, "dx.op.primitiveID"),
        (3, "dx.op.loadInput.f32"),
        (4, "dx.op.loadPatchConstant.f32"),
        (5, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let mut ci = Vec::new();
    for v in 0..=6i64 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        ci.push(6 + v as usize);
    }
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 13: f32
    let c_f32_ty = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(25)]); // 14: TessFactor
    let c_tf = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(26)]); // 15: InsideTessFactor
    let c_itf = 15usize;
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let mk_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "ds");
    next_md += 1;
    let md_maj = mk_i(&mut w, &mut next_md, ci[6] as u64);
    let md_min = mk_i(&mut w, &mut next_md, ci[5] as u64);
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj, md_min]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    next_md += 1;

    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        c_f32_ty as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let in_arr = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[1] as u64,
        "TEXCOORD",
        c_f32_ty as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[2] as u64,
        ci[4] as u64,
        ci[1] as u64,
        ci[0] as u64,
    );
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_Position",
        c_f32_ty as u64,
        ci[3] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[4] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let pc_outer = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[0] as u64,
        "SV_TessFactor",
        c_f32_ty as u64,
        c_tf as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[3] as u64,
        ci[1] as u64,
        ci[0] as u64,
        ci[0] as u64,
    );
    let pc_inner = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[1] as u64,
        "SV_InsideTessFactor",
        c_f32_ty as u64,
        c_itf as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[1] as u64,
        ci[1] as u64,
        ci[1] as u64,
        ci[0] as u64,
    );
    let pc_user = emit_sig_md(
        &mut w,
        &mut next_md,
        ci[2] as u64,
        "PATCHDATA",
        c_f32_ty as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[0] as u64,
        ci[2] as u64,
        ci[4] as u64,
        ci[2] as u64,
        ci[0] as u64,
    );

    let md_in = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos, in_arr]);
    next_md += 1;
    let md_out = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos]);
    next_md += 1;
    let md_pc = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[pc_outer, pc_inner, pc_user]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_in + 1, md_out + 1, md_pc + 1]);
    next_md += 1;

    let ds_tag = mk_i(&mut w, &mut next_md, ci[4] as u64);
    let ds_dom = mk_i(&mut w, &mut next_md, ci[2] as u64); // tri
    let ds_cp = mk_i(&mut w, &mut next_md, ci[3] as u64);
    let md_ds = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[ds_dom, ds_cp]);
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[ds_tag, md_ds + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_dl = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_DOMAIN_LOCATION)],
    );
    let c_op_pid = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_PRIMITIVE_ID)]);
    let c_op_li = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_LOAD_INPUT)]);
    let c_op_lpc = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_LOAD_PATCH_CONSTANT)],
    );
    let c_op_so = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_STORE_OUTPUT)]);
    let c_i0 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i2 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_c0 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.end_subblock(4, fcb);

    let mut cur = 25usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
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
        };

    let u = emit_call(&mut w, &mut cur, true, 1, &[c_op_dl, c_c0]);
    let pid = emit_call(&mut w, &mut cur, true, 2, &[c_op_pid]);
    let dyn_row = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, pid), rel(cur, c_i1), 5]);
    cur += 1;
    let cp_val = emit_call(
        &mut w,
        &mut cur,
        true,
        3,
        &[c_op_li, c_i1, dyn_row, c_c0, pid],
    );
    let tf_dyn = emit_call(&mut w, &mut cur, true, 4, &[c_op_lpc, c_i0, dyn_row, c_c0]);
    let tf_in = emit_call(&mut w, &mut cur, true, 4, &[c_op_lpc, c_i1, dyn_row, c_c0]);
    let pc_dyn = emit_call(&mut w, &mut cur, true, 4, &[c_op_lpc, c_i2, dyn_row, c_c0]);
    let s1 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, u), rel(cur, cp_val), 1]); // fadd
    cur += 1;
    let s2 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tf_dyn), rel(cur, tf_in), 1],
    );
    cur += 1;
    let s3 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, s1), rel(cur, pc_dyn), 1],
    );
    cur += 1;
    let s4 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, s2), rel(cur, s3), 1]);
    cur += 1;
    let _ = emit_call(&mut w, &mut cur, false, 5, &[c_op_so, c_i0, c_i0, c_c0, s4]);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Domain, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry478_binary_dxil_gs65_hs65_ds65_hardening() {
    // GS 6.5
    let gs_dxbc = build_dxil_gs65_hardening_dxbc();
    let gs_container = parse_dxbc_container(&gs_dxbc).expect("parse GS DXBC");
    let gs = lower_dxil_container_to_spirv(&gs_container, "e478_gs65", WaveTarget::Wave32, None)
        .expect("lower GS 6.5");
    check_spirv_and_double_opt(&gs.spirv.words, "e478_gs65");
    let gs_caps = collect_caps(&gs.spirv.words);
    assert!(gs_caps.contains(&CAP_GEOMETRY));
    assert!(gs_caps.contains(&CAP_GEOMETRY_STREAMS));
    assert!(count_op(&gs.spirv.words, OP_EMIT_STREAM_VERTEX) >= 2);
    assert!(count_op(&gs.spirv.words, OP_END_STREAM_PRIMITIVE) >= 2);

    // HS 6.5
    let hs_dxbc = build_dxil_hs65_hardening_dxbc();
    let hs_container = parse_dxbc_container(&hs_dxbc).expect("parse HS DXBC");
    let hs = lower_dxil_container_to_spirv(&hs_container, "e478_hs65", WaveTarget::Wave32, None)
        .expect("lower HS 6.5");
    check_spirv_and_double_opt(&hs.spirv.words, "e478_hs65");
    validate_tessellation_spirv(&hs.spirv.words).expect("validate HS 6.5 tessellation");
    assert!(collect_caps(&hs.spirv.words).contains(&CAP_TESSELLATION));
    // Assert BuiltIn InvocationId (SPIR-V value 8) is declared and loaded for DXOP_OUTPUT_CONTROL_POINT_ID (107).
    let hs_insts = iter_spv(&hs.spirv.words);
    let inv_vars: BTreeSet<u32> = hs_insts
        .iter()
        .filter(|&&(op, ops)| op == 71 && ops.len() >= 3 && ops[1] == 11 && ops[2] == 8)
        .map(|&(_, ops)| ops[0])
        .collect();
    assert!(
        !inv_vars.is_empty(),
        "HS 6.5 must declare BuiltIn InvocationId (8) for DXOP_OUTPUT_CONTROL_POINT_ID (107)"
    );
    let loaded_inv = hs_insts
        .iter()
        .any(|&(op, ops)| op == OP_LOAD && ops.len() >= 3 && inv_vars.contains(&ops[2]));
    assert!(
        loaded_inv,
        "HS 6.5 must load BuiltIn InvocationId (8) variable for DXOP_OUTPUT_CONTROL_POINT_ID (107)"
    );

    // DS 6.5
    let ds_dxbc = build_dxil_ds65_hardening_dxbc();
    let ds_container = parse_dxbc_container(&ds_dxbc).expect("parse DS DXBC");
    let ds = lower_dxil_container_to_spirv(&ds_container, "e478_ds65", WaveTarget::Wave32, None)
        .expect("lower DS 6.5");
    check_spirv_and_double_opt(&ds.spirv.words, "e478_ds65");
    validate_tessellation_spirv(&ds.spirv.words).expect("validate DS 6.5 tessellation");
    assert!(collect_caps(&ds.spirv.words).contains(&CAP_TESSELLATION));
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
fn entry478_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let cases_per_stage = 528usize;
    let mut rng = SplitMix64(0xE478_2026_1221_4780);
    let mut total = 0usize;

    let decls = r#"
cbuffer FuzzCb : register(b0) {
    uint gA;
    uint gB;
    float4 gV;
};
RWTexture1D<uint64_t> gU1 : register(u0);
RWTexture2D<uint64_t> gU2 : register(u1);
RWTexture3D<int64_t> gS3 : register(u2);
RWBuffer<float> gRwf : register(u3);
RWStructuredBuffer<float4> gOut : register(u4);

float helperMix(uint x, float y, bool flag) {
    return flag ? (float(x & 15u) + y) : (y * 0.5);
}
"#;
    let ops_u = [
        "InterlockedAdd",
        "InterlockedMin",
        "InterlockedMax",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedExchange",
    ];

    for target in stages {
        for case_i in 0..cases_per_stage {
            let mode = rng.pick(6);
            let k = (1 + rng.pick(15)) as u32;
            let body = match mode {
                0 => {
                    let op = ops_u[rng.pick(ops_u.len())];
                    format!(
                        "    uint64_t o = 0ul;\n    {op}(gU2[uint2(gA & 3u, {k}u)], {k}ul, o);\n    outv = float4((float)(o & 255ul), gV.y, 0.0, 1.0);"
                    )
                }
                1 => {
                    let op = ops_u[rng.pick(ops_u.len())];
                    format!(
                        "    int64_t o = 0l;\n    {op}64(gS3[uint3({k}u, gB & 3u, 1u)], {k}l, o);\n    outv = float4((float)(o & 255l), gV.z, 0.0, 1.0);"
                    )
                }
                2 => format!(
                    "    uint64_t o = 0ul;\n    InterlockedCompareExchange(gU1[{k}u], {k}ul, (uint64_t)gA, o);\n    InterlockedCompareStore(gU1[0u], 1ul, {k}ul);\n    outv = float4((float)(o & 255ul), gV.x, 1.0, 1.0);"
                ),
                3 => format!(
                    "    float r = 0.0;\n    if ((gA & 1u) != 0u) {{\n        r = helperMix(gA + {k}u, gV.x, true);\n    }} else {{\n        r = helperMix(gB ^ {k}u, gV.y, false);\n    }}\n    outv = float4(r, gV.y, gV.z, 1.0);"
                ),
                4 => format!(
                    "    float v = gRwf[{k}u];\n    gRwf[{k}u] = v + (float){k};\n    outv = float4(v, gRwf[0u], 0.0, 1.0);"
                ),
                _ => format!(
                    "    float acc = 0.0;\n    [loop] for (uint i = 0u; i < 3u; ++i) {{\n        acc += helperMix(i + {k}u, gV.w, (i & 1u) == 0u);\n    }}\n    outv = float4(acc, (float){k}, 0.0, 1.0);"
                ),
            };
            let (entry, src) = wrap_stage(target, decls, &body);
            let label = format!("e478_fuzz_{target}_{case_i}");
            let _ = compile_and_check_opt(&src, entry, target, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
