use al_shader::dxbc::{
    build_dxbc_container, lower_dxbc_to_spirv, parse_dxbc_container, DxbcProgramStage,
};
use al_shader::dxil::{wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;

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
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_ANON: u32 = 18;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

const OP_EXT_INST: u16 = 12;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_FLOAT: u16 = 22;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_F_CONVERT: u16 = 115;
const OP_BITCAST: u16 = 124;
const OP_U_DIV: u16 = 134;
const OP_U_MOD: u16 = 137;
const OP_I_ADD_CARRY: u16 = 149;
const OP_I_SUB_BORROW: u16 = 150;
const OP_U_MUL_EXTENDED: u16 = 151;
const OP_S_MUL_EXTENDED: u16 = 152;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;

const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;

const GLSL_SINH: u32 = 19;
const GLSL_COSH: u32 = 20;
const GLSL_TANH: u32 = 21;
const GLSL_U_MIN: u32 = 38;
const GLSL_U_MAX: u32 = 41;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_DOUBLE_2X32: u32 = 59;
const GLSL_UNPACK_DOUBLE_2X32: u32 = 65;

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn has_glsl_ext(insts: &[(u16, Vec<u32>)], glsl_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(glsl_op))
}

fn has_cap(insts: &[(u16, Vec<u32>)], cap: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first().copied() == Some(cap))
}

fn maybe_dump_spv(name: &str, words: &[u32]) {
    if let Ok(dir) = std::env::var("AL_SHADER_ENTRY731_DUMP_SPV") {
        let path = std::path::Path::new(&dir).join(format!("{name}.spv"));
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("dump SPIR-V for external validation");
    }
}

fn write_str(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abw, code, &ops);
}

fn encode_svbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

#[test]
fn real_dxc_sm64_hyperbolic_double_msad_dot4_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry731/sm64_hyperbolic_double_msad_dot4.dxil");
    let container = parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.4 DXIL");
    assert!(container.dxil_info.is_some());

    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm64_cs", WaveTarget::Wave64, None)
        .expect("lower real dxc SM6.4 DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    assert!(lowered.has_dxil);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.4 SPIR-V");
    maybe_dump_spv("sm64_hyperbolic_double_msad_dot4", &lowered.spirv.words);

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_FLOAT64), "expected Float64 capability");
    assert!(
        has_glsl_ext(&insts, GLSL_SINH),
        "expected GLSL.std.450 Sinh"
    );
    assert!(
        has_glsl_ext(&insts, GLSL_COSH),
        "expected GLSL.std.450 Cosh"
    );
    assert!(
        has_glsl_ext(&insts, GLSL_TANH),
        "expected GLSL.std.450 Tanh"
    );
    assert!(
        has_glsl_ext(&insts, GLSL_PACK_DOUBLE_2X32),
        "expected GLSL.std.450 PackDouble2x32 for dx.op.makeDouble"
    );
    assert!(
        has_glsl_ext(&insts, GLSL_UNPACK_DOUBLE_2X32),
        "expected GLSL.std.450 UnpackDouble2x32 for dx.op.splitDouble"
    );
    assert!(
        has_glsl_ext(&insts, GLSL_U_MAX) && has_glsl_ext(&insts, GLSL_U_MIN),
        "expected UMax/UMin for dx.op.msad"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_BIT_FIELD_S_EXTRACT)
            && insts.iter().any(|(op, _)| *op == OP_BIT_FIELD_U_EXTRACT),
        "expected bitfield extracts for dot4add packed and msad"
    );
}

#[test]
fn real_dxc_sm66_fp16_double_fma_pack4x8_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry731/sm66_fp16_double_fma_pack4x8.dxil");
    let container = parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.6 DXIL");
    assert!(container.dxil_info.is_some());

    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm66_cs", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.6 DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    assert!(lowered.has_dxil);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.6 SPIR-V");
    maybe_dump_spv("sm66_fp16_double_fma_pack4x8", &lowered.spirv.words);

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_FLOAT16), "expected Float16 capability");
    assert!(has_cap(&insts, CAP_INT16), "expected Int16 capability");
    assert!(has_cap(&insts, CAP_FLOAT64), "expected Float64 capability");

    let f16_type_ids: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(16))
        .map(|(_, ops)| ops[0])
        .collect();
    let f64_type_ids: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(64))
        .map(|(_, ops)| ops[0])
        .collect();
    assert!(!f16_type_ids.is_empty(), "expected OpTypeFloat 16");
    assert!(!f64_type_ids.is_empty(), "expected OpTypeFloat 64");

    // Verify half-precision hyperbolic trig stays in f16 rather than round-tripping through f32.
    for glsl_op in [GLSL_SINH, GLSL_COSH, GLSL_TANH] {
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_EXT_INST
                    && ops.get(3).copied() == Some(glsl_op)
                    && ops.first().is_some_and(|ty| f16_type_ids.contains(ty))
            }),
            "expected GLSL.std.450 op {glsl_op} to emit with native f16 result type"
        );
    }
    // Verify double-precision fma stays in f64 rather than truncating to f32.
    assert!(
        insts.iter().any(|(op, ops)| {
            *op == OP_EXT_INST
                && ops.get(3).copied() == Some(GLSL_FMA)
                && ops.first().is_some_and(|ty| f64_type_ids.contains(ty))
        }),
        "expected GLSL.std.450 Fma to emit with native f64 result type"
    );
}

/// Builds a synthetic SM6.2 compute DXIL module exercising:
/// - `dx.op.bitcastI16toF16` (124), `dx.op.bitcastF16toI16` (125)
/// - `dx.op.bitcastI32toF32` (126), `dx.op.bitcastF32toI32` (127)
/// - `dx.op.bitcastI64toF64` (128), `dx.op.bitcastF64toI64` (129)
/// - `dx.op.legacyDoubleToFloat` (132), `dx.op.legacyDoubleToSInt32` (133), `dx.op.legacyDoubleToUInt32` (134)
fn build_bitcast_and_legacy_double_dxil() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void
    // 1: i32
    // 2: i16
    // 3: i64
    // 4: half
    // 5: float
    // 6: double
    // 7: i8
    // 8: i1
    // 9: %dx.types.Handle = type { i8* } (opaque struct)
    // 10: void ()
    // 11: i32 (i32, i32)              -> threadId
    // 12: half (i32, i16)             -> bitcastI16toF16
    // 13: i16 (i32, half)             -> bitcastF16toI16
    // 14: float (i32, i32)            -> bitcastI32toF32
    // 15: i32 (i32, float)            -> bitcastF32toI32
    // 16: double (i32, i64)           -> bitcastI64toF64
    // 17: i64 (i32, double)           -> bitcastF64toI64
    // 18: float (i32, double)         -> legacyDoubleToFloat
    // 19: i32 (i32, double)           -> legacyDoubleToSInt32 / legacyDoubleToUInt32
    // 20: Handle (i32, i8, i32, i32, i1) -> createHandle
    // 21: void (i32, Handle, i32, i32, i32, i32, i32, i32, i8, i32) -> rawBufferStore.i32
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[22]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 3
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 4
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 5
    w.write_unabbrev(4, TYPE_CODE_DOUBLE, &[]); // 6
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 7
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 8
    write_str(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 7]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 4]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 1]); // 14
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 5]); // 15
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 3]); // 16
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 6]); // 17
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 6]); // 18
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 6]); // 19
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 1, 7, 1, 1, 8]); // 20
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 9, 1, 1, 1, 1, 1, 1, 7, 1]); // 21
    w.end_subblock(4, tb);

    // Module functions (value IDs 0..=12):
    // 0: main
    // 1: dx.op.threadId.i32
    // 2: dx.op.bitcastI16toF16
    // 3: dx.op.bitcastF16toI16
    // 4: dx.op.bitcastI32toF32
    // 5: dx.op.bitcastF32toI32
    // 6: dx.op.bitcastI64toF64
    // 7: dx.op.bitcastF64toI64
    // 8: dx.op.legacyDoubleToFloat
    // 9: dx.op.legacyDoubleToSInt32
    // 10: dx.op.legacyDoubleToUInt32
    // 11: dx.op.createHandle
    // 12: dx.op.rawBufferStore.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 0, 0]); // 0: main (def)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 1
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 2
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 3
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 4
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 5
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 6
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 7
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 8
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 9
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 10
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 1, 0]); // 11
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 12

    // Global constants (value IDs 13..=34):
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    for v in [
        0i64, // 13: 0
        1,    // 14: 1
        4,    // 15: 4
        6,    // 16: 6
        2,    // 17: 2
        11,   // 18: 11 (RawBuffer shape)
        57,   // 19: DXOP_CREATE_HANDLE
        93,   // 20: DXOP_THREAD_ID
        124,  // 21: DXOP_BITCAST_I16_TO_F16
        125,  // 22: DXOP_BITCAST_F16_TO_I16
        126,  // 23: DXOP_BITCAST_I32_TO_F32
        127,  // 24: DXOP_BITCAST_F32_TO_I32
        128,  // 25: DXOP_BITCAST_I64_TO_F64
        129,  // 26: DXOP_BITCAST_F64_TO_I64
        132,  // 27: DXOP_LEGACY_DOUBLE_TO_FLOAT
        133,  // 28: DXOP_LEGACY_DOUBLE_TO_SINT32
        134,  // 29: DXOP_LEGACY_DOUBLE_TO_UINT32
        140,  // 30: DXOP_RAW_BUFFER_STORE
    ] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(v)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 31: i8 1 (UAV)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(15)]); // 32: i8 15 (xyzw mask)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[8]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 33: i1 false
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0x3C00)]); // 34: i16 0x3C00 (1.0h)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i64
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0x3FF8_0000_0000_0000)]); // 35: i64 1.5d
    w.end_subblock(4, cb);

    // Value symbol table
    let vsb = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.bitcastI16toF16"),
        (3, "dx.op.bitcastF16toI16"),
        (4, "dx.op.bitcastI32toF32"),
        (5, "dx.op.bitcastF32toI32"),
        (6, "dx.op.bitcastI64toF64"),
        (7, "dx.op.bitcastF64toI64"),
        (8, "dx.op.legacyDoubleToFloat"),
        (9, "dx.op.legacyDoubleToSInt32"),
        (10, "dx.op.legacyDoubleToUInt32"),
        (11, "dx.op.createHandle"),
        (12, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vsb);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str(&mut w, 4, METADATA_STRING, "cs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 16]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 17]); // 2: i32 2
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{"cs", 6, 2}
    w.write_unabbrev(4, METADATA_VALUE, &[1, 13]); // 4: i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 14]); // 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 18]); // 6: i32 11 (RawBuffer)
    write_str(&mut w, 4, METADATA_STRING, "outBuf"); // 7
    w.write_unabbrev(4, METADATA_NODE, &[5, 0, 8, 5, 5, 6, 7, 5, 5, 5, 0]); // 8: uav0
    w.write_unabbrev(4, METADATA_NODE, &[9]); // 9: uavs
    w.write_unabbrev(4, METADATA_NODE, &[0, 10, 0, 0]); // 10: resources
    w.write_unabbrev(4, METADATA_VALUE, &[10, 0]); // 11: fn main
    write_str(&mut w, 4, METADATA_STRING, "main"); // 12
    w.write_unabbrev(4, METADATA_VALUE, &[1, 15]); // 13: i32 4 (numthreads tag)
    w.write_unabbrev(4, METADATA_NODE, &[6, 6, 6]); // 14: !{1, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[14, 15]); // 15: props !{4, !{1, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[12, 13, 0, 11, 16]); // 16: entryPoint
    write_str(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    write_str(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[16]);
    w.end_subblock(4, mdb);

    // Function body (cur_id starts at 36; MODULE_CODE_VERSION=1 uses relative IDs: cur_id - val_id)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur: u64 = 36;
    let rel = |c: u64, id: u64| c - id;
    // 36: handle = createHandle(57, uav=1, range=0, idx=0, nonUniform=false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 11),
            rel(cur, 19),
            rel(cur, 31),
            rel(cur, 13),
            rel(cur, 13),
            rel(cur, 33),
        ],
    );
    cur += 1; // 37
              // 37: tid = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 1), rel(cur, 20), rel(cur, 13)],
    );
    cur += 1; // 38
              // 38: f16 = bitcastI16toF16(124, 0x3C00)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, 21), rel(cur, 34)],
    );
    cur += 1; // 39
              // 39: i16 = bitcastF16toI16(125, f16)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 3), rel(cur, 22), rel(cur, 38)],
    );
    cur += 1; // 40
              // 40: zext i16 -> i32 (cast op 1 = ZExt)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, 39), 1, 1]);
    cur += 1; // 41
              // 41: f32 = bitcastI32toF32(126, tid)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 4), rel(cur, 23), rel(cur, 37)],
    );
    cur += 1; // 42
              // 42: i32 = bitcastF32toI32(127, f32)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 5), rel(cur, 24), rel(cur, 41)],
    );
    cur += 1; // 43
              // 43: f64 = bitcastI64toF64(128, 0x3FF8_0000_0000_0000)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 6), rel(cur, 25), rel(cur, 35)],
    );
    cur += 1; // 44
              // 44: i64 = bitcastF64toI64(129, f64)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 7), rel(cur, 26), rel(cur, 43)],
    );
    cur += 1; // 45
              // 45: trunc i64 -> i32 (cast op 0 = Trunc)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, 44), 1, 0]);
    cur += 1; // 46
              // 46: lf = legacyDoubleToFloat(132, f64)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 8), rel(cur, 27), rel(cur, 43)],
    );
    cur += 1; // 47
              // 47: lf_bits = bitcastF32toI32(127, lf)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 5), rel(cur, 24), rel(cur, 46)],
    );
    cur += 1; // 48
              // 48: ls = legacyDoubleToSInt32(133, f64)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 9), rel(cur, 28), rel(cur, 43)],
    );
    cur += 1; // 49
              // 49: lu = legacyDoubleToUInt32(134, f64)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 10), rel(cur, 29), rel(cur, 43)],
    );
    cur += 1; // 50
              // 50: v0 = xor(40, 42)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 40), rel(cur, 42), 12]);
    cur += 1; // 51
              // 51: v1 = xor(45, 47)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 45), rel(cur, 47), 12]);
    cur += 1; // 52
              // void: rawBufferStore.i32(140, handle, tid, 0, v0, v1, ls, lu, 15, 4)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 12),
            rel(cur, 30),
            rel(cur, 36),
            rel(cur, 37),
            rel(cur, 13),
            rel(cur, 50),
            rel(cur, 51),
            rel(cur, 48),
            rel(cur, 49),
            rel(cur, 32),
            rel(cur, 15),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 2, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn synthetic_dxil_typed_bitcasts_and_legacy_double_convs_lower_and_validate() {
    let dxbc = build_bitcast_and_legacy_double_dxil();
    let container = parse_dxbc_container(&dxbc).expect("parse synthetic bitcast DXIL");
    let lowered = lower_dxbc_to_spirv(&container, "bitcast_legacy_d_cs", WaveTarget::Wave32, None)
        .expect("lower synthetic bitcast & legacy double DXIL");
    validate_spirv(&lowered.spirv.words).expect("validate bitcast & legacy double SPIR-V");
    maybe_dump_spv("synthetic_bitcasts_legacy_double", &lowered.spirv.words);

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_FLOAT16), "expected Float16");
    assert!(has_cap(&insts, CAP_INT16), "expected Int16");
    assert!(has_cap(&insts, CAP_FLOAT64), "expected Float64");
    assert!(has_cap(&insts, CAP_INT64), "expected Int64");
    assert!(
        insts.iter().filter(|(op, _)| *op == OP_BITCAST).count() >= 6,
        "expected >= 6 OpBitcast instructions"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_F_CONVERT),
        "expected OpFConvert for dx.op.legacyDoubleToFloat"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_CONVERT_F_TO_S),
        "expected OpConvertFToS for dx.op.legacyDoubleToSInt32"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_CONVERT_F_TO_U),
        "expected OpConvertFToU for dx.op.legacyDoubleToUInt32"
    );
}

/// Builds a synthetic SM6.0 compute DXIL module exercising all 5 struct-returning
/// extended integer intrinsics:
/// - `DXOP_IMUL` (41) -> `OpSMulExtended`
/// - `DXOP_UMUL` (42) -> `OpUMulExtended`
/// - `DXOP_UDIV` (43, struct return `{i32, i32}`) -> `OpUDiv` + `OpUMod`
/// - `DXOP_UADDC` (44, struct return `{i32, i1}`) -> `OpIAddCarry`
/// - `DXOP_USUBB` (45, struct return `{i32, i1}`) -> `OpISubBorrow`
fn build_extended_int_struct_ops_dxil() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void
    // 1: i32
    // 2: i8
    // 3: i1
    // 4: %dx.types.Handle
    // 5: { i32, i32 }      (twoi32)
    // 6: { i32, i1 }       (i32c)
    // 7: void ()
    // 8: i32 (i32, i32)    -> threadId
    // 9: { i32, i32 } (i32, i32, i32) -> binaryWithTwoOutputs (IMul, UMul, UDiv)
    // 10: { i32, i1 } (i32, i32, i32) -> binaryWithCarryOrBorrow (UAddc, USubb)
    // 11: Handle (i32, i8, i32, i32, i1) -> createHandle
    // 12: void (i32, Handle, i32, i32, i32, i32, i32, i32, i8, i32) -> rawBufferStore.i32
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    write_str(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 4
    w.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 1, 1]); // 5: { i32, i32 }
    w.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 1, 3]); // 6: { i32, i1 }
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 1, 1]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 1, 1]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 2, 1, 1, 3]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 2, 1]); // 12
    w.end_subblock(4, tb);

    // Functions (0..=5):
    // 0: main
    // 1: dx.op.threadId.i32
    // 2: dx.op.binaryWithTwoOutputs.i32
    // 3: dx.op.binaryWithCarryOrBorrow.i32
    // 4: dx.op.createHandle
    // 5: dx.op.rawBufferStore.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5

    // Constants (6..=20):
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    for v in [
        0i64, // 6: 0
        1,    // 7: 1
        4,    // 8: 4
        6,    // 9: 6
        11,   // 10: 11 (RawBuffer)
        7,    // 11: non-zero divisor 7
        41,   // 12: DXOP_IMUL
        42,   // 13: DXOP_UMUL
        43,   // 14: DXOP_UDIV
        44,   // 15: DXOP_UADDC
        45,   // 16: DXOP_USUBB
        57,   // 17: DXOP_CREATE_HANDLE
        93,   // 18: DXOP_THREAD_ID
        140,  // 19: DXOP_RAW_BUFFER_STORE
    ] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(v)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 20: i8 1 (UAV)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(15)]); // 21: i8 15
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 22: i1 false
    w.end_subblock(4, cb);

    let vsb = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.binaryWithTwoOutputs.i32"),
        (3, "dx.op.binaryWithCarryOrBorrow.i32"),
        (4, "dx.op.createHandle"),
        (5, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vsb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str(&mut w, 4, METADATA_STRING, "cs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // 2: i32 0
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{"cs", 6, 0}
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // 4: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // 5: i32 11
    write_str(&mut w, 4, METADATA_STRING, "outBuf"); // 6
    w.write_unabbrev(4, METADATA_NODE, &[3, 0, 7, 3, 3, 5, 6, 3, 3, 3, 0]); // 7: uav0
    w.write_unabbrev(4, METADATA_NODE, &[8]); // 8: uavs
    w.write_unabbrev(4, METADATA_NODE, &[0, 9, 0, 0]); // 9: res
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // 10: fn main
    write_str(&mut w, 4, METADATA_STRING, "main"); // 11
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // 12: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[5, 5, 5]); // 13: !{1, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[13, 14]); // 14: props
    w.write_unabbrev(4, METADATA_NODE, &[11, 12, 0, 10, 15]); // 15: ep
    write_str(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[9]);
    write_str(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[15]);
    w.end_subblock(4, mdb);

    // Function body (cur_id starts at 23; MODULE_CODE_VERSION=1 uses relative IDs: cur_id - val_id)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur: u64 = 23;
    let rel = |c: u64, id: u64| c - id;
    // 23: handle = createHandle(57, 1, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, 17),
            rel(cur, 20),
            rel(cur, 6),
            rel(cur, 6),
            rel(cur, 22),
        ],
    );
    cur += 1; // 24
              // 24: tid = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 1), rel(cur, 18), rel(cur, 6)],
    );
    cur += 1; // 25
              // 25: imul = binaryWithTwoOutputs(41, tid, 7)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, 12), rel(cur, 24), rel(cur, 11)],
    );
    cur += 1; // 26
              // 26: imul_lo = extractvalue imul, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 25), 0]);
    cur += 1; // 27
              // 27: imul_hi = extractvalue imul, 1
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 25), 1]);
    cur += 1; // 28
              // 28: umul = binaryWithTwoOutputs(42, tid, 7)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, 13), rel(cur, 24), rel(cur, 11)],
    );
    cur += 1; // 29
              // 29: umul_lo = extractvalue umul, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 28), 0]);
    cur += 1; // 30
              // 30: umul_hi = extractvalue umul, 1
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 28), 1]);
    cur += 1; // 31
              // 31: udiv = binaryWithTwoOutputs(43, tid, 7)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, 14), rel(cur, 24), rel(cur, 11)],
    );
    cur += 1; // 32
              // 32: udiv_q = extractvalue udiv, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 31), 0]);
    cur += 1; // 33
              // 33: udiv_r = extractvalue udiv, 1
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 31), 1]);
    cur += 1; // 34
              // 34: uaddc = binaryWithCarryOrBorrow(44, tid, 7)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 3), rel(cur, 15), rel(cur, 24), rel(cur, 11)],
    );
    cur += 1; // 35
              // 35: uaddc_sum = extractvalue uaddc, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 34), 0]);
    cur += 1; // 36
              // 36: uaddc_c = extractvalue uaddc, 1 (i1)
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 34), 1]);
    cur += 1; // 37
              // 37: zext uaddc_c -> i32
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, 36), 1, 1]);
    cur += 1; // 38
              // 38: usubb = binaryWithCarryOrBorrow(45, tid, 7)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 3), rel(cur, 16), rel(cur, 24), rel(cur, 11)],
    );
    cur += 1; // 39
              // 39: usubb_diff = extractvalue usubb, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 38), 0]);
    cur += 1; // 40
              // 40: usubb_b = extractvalue usubb, 1 (i1)
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, 38), 1]);
    cur += 1; // 41
              // 41: zext usubb_b -> i32
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, 40), 1, 1]);
    cur += 1; // 42
              // 42: imul_lo ^ imul_hi
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 26), rel(cur, 27), 12]);
    cur += 1; // 43
              // 43: umul_lo ^ umul_hi
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 29), rel(cur, 30), 12]);
    cur += 1; // 44
              // 44: udiv_q ^ udiv_r
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 32), rel(cur, 33), 12]);
    cur += 1; // 45
              // 45: uaddc_sum ^ zext(uaddc_c)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 35), rel(cur, 37), 12]);
    cur += 1; // 46
              // 46: 45 ^ usubb_diff
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 45), rel(cur, 39), 12]);
    cur += 1; // 47
              // 47: 46 ^ zext(usubb_b)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 46), rel(cur, 41), 12]);
    cur += 1; // 48
              // rawBufferStore.i32(140, handle, tid, 0, 42, 43, 44, 47, 15, 4)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 5),
            rel(cur, 19),
            rel(cur, 23),
            rel(cur, 24),
            rel(cur, 6),
            rel(cur, 42),
            rel(cur, 43),
            rel(cur, 44),
            rel(cur, 47),
            rel(cur, 21),
            rel(cur, 8),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn synthetic_dxil_extended_int_mul_div_carry_borrow_lower_and_validate() {
    let dxbc = build_extended_int_struct_ops_dxil();
    let container = parse_dxbc_container(&dxbc).expect("parse synthetic extended-int DXIL");
    let lowered = lower_dxbc_to_spirv(&container, "ext_int_cs", WaveTarget::Wave32, None)
        .expect("lower synthetic extended-int DXIL");
    validate_spirv(&lowered.spirv.words).expect("validate extended-int SPIR-V");
    maybe_dump_spv("synthetic_extended_int_ops", &lowered.spirv.words);

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(
        insts.iter().any(|(op, _)| *op == OP_S_MUL_EXTENDED),
        "expected OpSMulExtended for dx.op.iMul"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_U_MUL_EXTENDED),
        "expected OpUMulExtended for dx.op.uMul"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_U_DIV) && insts.iter().any(|(op, _)| *op == OP_U_MOD),
        "expected OpUDiv + OpUMod for struct-returning dx.op.uDiv"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_I_ADD_CARRY),
        "expected OpIAddCarry for dx.op.uAddc"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_I_SUB_BORROW),
        "expected OpISubBorrow for dx.op.uSubb"
    );
}
