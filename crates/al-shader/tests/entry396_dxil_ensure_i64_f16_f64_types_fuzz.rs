//! Entry #396: DXIL un-primed i64, f16 (half), and f64 (double) type declaration audit,
//! strict capability gating, and 2,640 deterministic adversarial fuzz cases.
//!
//! Strictly CPU-only. Validates pre-opt, post-opt, and double-opt idempotence via
//! `validate_spirv` and `optimize_spirv_with_stats`, and verifies zero panics on
//! mutated, truncated, and corrupt DXIL bitcode streams.

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{validate_spirv, WaveTarget};

// ---- LLVM 3.7 bitcode constants ----
const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_HALF: u32 = 10;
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
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_PHI: u32 = 16;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;

// ---- LLVM BinOp opcodes ----
const BINOP_ADD: u64 = 0; // add / fadd
const BINOP_SUB: u64 = 1; // sub / fsub
const BINOP_MUL: u64 = 2; // mul / fmul
const BINOP_UDIV: u64 = 3;
const BINOP_SDIV: u64 = 4; // sdiv / fdiv
const BINOP_UREM: u64 = 5;
const BINOP_SREM: u64 = 6; // srem / frem
const BINOP_SHL: u64 = 7;
const BINOP_LSHR: u64 = 8;
const BINOP_ASHR: u64 = 9;
const BINOP_AND: u64 = 10;
const BINOP_OR: u64 = 11;
const BINOP_XOR: u64 = 12;

// ---- LLVM Cast opcodes ----
const CAST_TRUNC: u64 = 0;
const CAST_ZEXT: u64 = 1;
const CAST_SEXT: u64 = 2;
const CAST_FPTOUI: u64 = 3;
const CAST_FPTOSI: u64 = 4;
const CAST_UITOFP: u64 = 5;
const CAST_SITOFP: u64 = 6;
const CAST_FPTRUNC: u64 = 7;
const CAST_FPEXT: u64 = 8;
const CAST_BITCAST: u64 = 11;

// ---- LLVM Cmp predicates ----
const FCMP_OEQ: u64 = 1;
const FCMP_OGT: u64 = 2;
const FCMP_OLT: u64 = 4;
const ICMP_EQ: u64 = 32;
const ICMP_NE: u64 = 33;
const ICMP_UGT: u64 = 34;
const ICMP_ULT: u64 = 36;
const ICMP_SGT: u64 = 38;
const ICMP_SLT: u64 = 40;

// ---- DXIL opcodes ----
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_THREAD_ID: u64 = 93;
const DXOP_RAW_BUFFER_STORE: u64 = 140;

// ---- SPIR-V 1.5 opcodes & capabilities ----
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_CONSTANT: u16 = 43;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_U_CONVERT: u16 = 113;
const OP_F_CONVERT: u16 = 115;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_F_SUB: u16 = 131;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_U_MOD: u16 = 137;
const OP_SELECT: u16 = 169;
const OP_U_GREATER_THAN: u16 = 172;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_BITCAST: u16 = 124;

const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n.max(1)
    }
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
    cur.saturating_sub(target) as u64
}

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
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_op(words: &[u32], target: u16) -> bool {
    spirv_insts(words).iter().any(|(op, _)| *op == target)
}

fn int_type_widths(words: &[u32]) -> std::collections::BTreeMap<u32, (u32, u32)> {
    let mut out = std::collections::BTreeMap::new();
    for (op, ops) in spirv_insts(words) {
        if op == OP_TYPE_INT && ops.len() >= 3 {
            out.insert(ops[0], (ops[1], ops[2]));
        }
    }
    out
}

fn float_type_widths(words: &[u32]) -> std::collections::BTreeMap<u32, u32> {
    let mut out = std::collections::BTreeMap::new();
    for (op, ops) in spirv_insts(words) {
        if op == OP_TYPE_FLOAT && ops.len() >= 2 {
            out.insert(ops[0], ops[1]);
        }
    }
    out
}

fn has_int_type_width(words: &[u32], width: u32) -> bool {
    int_type_widths(words).values().any(|&(w, _)| w == width)
}

fn has_float_type_width(words: &[u32], width: u32) -> bool {
    float_type_widths(words).values().any(|&w| w == width)
}

fn has_op_with_int_result_width(words: &[u32], target_op: u16, width: u32) -> bool {
    let ints = int_type_widths(words);
    spirv_insts(words).iter().any(|(op, ops)| {
        *op == target_op && ops.first().and_then(|t| ints.get(t)).map(|&(w, _)| w) == Some(width)
    })
}

fn has_op_with_float_result_width(words: &[u32], target_op: u16, width: u32) -> bool {
    let floats = float_type_widths(words);
    spirv_insts(words).iter().any(|(op, ops)| {
        *op == target_op && ops.first().and_then(|t| floats.get(t)).copied() == Some(width)
    })
}

fn has_const_64(words: &[u32], is_float: bool, bits: u64) -> bool {
    let ints = int_type_widths(words);
    let floats = float_type_widths(words);
    let lo = bits as u32;
    let hi = (bits >> 32) as u32;
    spirv_insts(words).iter().any(|(op, ops)| {
        if *op != OP_CONSTANT || ops.len() != 4 {
            return false;
        }
        let ty_ok = if is_float {
            floats.get(&ops[0]).copied() == Some(64)
        } else {
            ints.get(&ops[0]).map(|&(w, _)| w) == Some(64)
        };
        ty_ok && ops[2] == lo && ops[3] == hi
    })
}

fn wrap_dxbc(bc: Vec<u8>, stage: DxbcProgramStage, major: u8, minor: u8) -> Vec<u8> {
    let chunk = wrap_bitcode_as_dxil_chunk(stage, major, minor, &bc);
    build_dxbc_container(&[(b"DXIL", &chunk)])
}

fn validate_opt_idempotent(dxbc: &[u8], label: &str) -> Vec<u32> {
    let (res, _) = compile_dxil_to_spirv(dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
        .unwrap_or_else(|e| panic!("{label}: compile_dxil_to_spirv failed: {e}"));
    let words = res.spirv.words;
    validate_spirv(&words).unwrap_or_else(|e| panic!("{label}: pre-opt SPIR-V invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.clone())
        .unwrap_or_else(|e| panic!("{label}: optimize_spirv_with_stats #1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{label}: post-opt SPIR-V invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label}: optimize_spirv_with_stats #2 failed: {e}"));
    assert_eq!(
        opt1, opt2,
        "{label}: optimize_spirv_with_stats not idempotent"
    );
    words
}

// ---- Standard type indices used by all synthetic Entry #396 modules ----
const TY_VOID: u64 = 0;
const TY_I1: u64 = 1;
const TY_I32: u64 = 2;
const TY_I64: u64 = 3;
const TY_HALF: u64 = 4;
const TY_FLOAT: u64 = 5;
const TY_DOUBLE: u64 = 6;
const TY_FN_MAIN: u64 = 7;
const TY_FN_TID: u64 = 8;
const TY_STRUCT_HANDLE: u64 = 9;
const TY_FN_CREATE_HANDLE: u64 = 10;
const TY_FN_RAW_STORE: u64 = 11;
const TY_I8: u64 = 12;

// ---- Global value IDs (0..=3 = functions, 4.. = constants) ----
const VAL_MAIN: u64 = 0;
const VAL_TID_FN: u64 = 1;
const VAL_CH_FN: u64 = 2;
const VAL_RBS_FN: u64 = 3;
const VAL_C_I32_0: usize = 4;
const VAL_C_I32_1: usize = 5;
const VAL_C_I32_32: usize = 6;
const VAL_C_I32_TID_OP: usize = 7;
const VAL_C_I32_6: usize = 8;
const VAL_C_I32_11: usize = 9;
const VAL_C_I32_CH_OP: usize = 10;
const VAL_C_I32_RBS_OP: usize = 11;
const VAL_C_I32_4: usize = 12;
const VAL_C_I8_1: usize = 13;
const VAL_C_I8_0: usize = 14;
const VAL_C_I64_HI_BIT: usize = 15; // 0x1_0000_0000
const VAL_C_I64_MASK: usize = 16; // 0xFFFF_FFFF
const VAL_C_I64_7: usize = 17;
const VAL_C_I64_3: usize = 18;
const VAL_C_I64_NEG5: usize = 19;
const VAL_C_F16_1P5: usize = 20;
const VAL_C_F16_2P0: usize = 21;
const VAL_C_F32_1P25: usize = 22;
const VAL_C_F32_3P5: usize = 23;
const VAL_C_F64_PI_ISH: usize = 24; // 1.2345678901234567_f64
const VAL_C_F64_2P5: usize = 25; // 2.5_f64
const VAL_C_I1_TRUE: usize = 26;
const FIRST_FUNC_VAL: usize = 27;

const F64_SAMPLE_BITS: u64 = 0x3FF3_C0CA_428C_59FB; // 1.2345678901234567_f64
const F64_TWO_HALF_BITS: u64 = 0x4004_0000_0000_0000; // 2.5_f64
const F16_1P5_BITS: u64 = 0x3E00; // 1.5 in IEEE-754 binary16
const F16_2P0_BITS: u64 = 0x4000; // 2.0 in IEEE-754 binary16
const F32_1P25_BITS: u64 = 0x3FA0_0000; // 1.25_f32
const F32_3P5_BITS: u64 = 0x4060_0000; // 3.5_f32

fn emit_module_header_and_types(w: &mut BitcodeWriter) {
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let bi = w.enter_subblock(4, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(
        3,
        BLOCKINFO_CODE_SETBID,
        &[u64::from(VALUE_SYMTAB_BLOCK_ID)],
    );
    w.end_subblock(3, bi);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 1: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 3: i64
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 4: half
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 5: float
    w.write_unabbrev(4, TYPE_CODE_DOUBLE, &[]); // 6: double
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, TY_VOID]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, TY_I32, TY_I32, TY_I32]); // 8: i32 (i32, i32)
    write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, TY_I32]); // 9: %dx.types.Handle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, TY_STRUCT_HANDLE, TY_I32, TY_I8, TY_I32, TY_I32, TY_I1],
    ); // 10: createHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[
            0,
            TY_VOID,
            TY_I32,
            TY_STRUCT_HANDLE,
            TY_I32,
            TY_I32,
            TY_I32,
            TY_I32,
            TY_I32,
            TY_I32,
            TY_I8,
            TY_I32,
        ],
    ); // 11: rawBufferStore
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 12: i8
    w.end_subblock(4, tb);

    // Function declarations: @main (0), @dx.op.threadId.i32 (1), createHandle (2), rawBufferStore (3)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[TY_FN_MAIN, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[TY_FN_TID, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[TY_FN_CREATE_HANDLE, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[TY_FN_RAW_STORE, 0, 1, 0]);
}

fn emit_global_constants(w: &mut BitcodeWriter) {
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    // i32 constants: vals 4..=12
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I32]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 6
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_THREAD_ID as i64)],
    ); // 7
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 9 (RawBuffer)
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE as i64)],
    ); // 10
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE as i64)],
    ); // 11
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 12 (align)
                                                                    // i8 constants: vals 13..=14
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I8]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 13 (UAV / mask 0x1)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14
                                                                    // i64 constants: vals 15..=19
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I64]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x1_0000_0000)]); // 15
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xFFFF_FFFF)]); // 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 17
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 18
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(-5)]); // 19
                                                                     // half constants: vals 20..=21
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_HALF]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[F16_1P5_BITS]); // 20
    w.write_unabbrev(4, CST_CODE_FLOAT, &[F16_2P0_BITS]); // 21
                                                          // float constants: vals 22..=23
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_FLOAT]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[F32_1P25_BITS]); // 22
    w.write_unabbrev(4, CST_CODE_FLOAT, &[F32_3P5_BITS]); // 23
                                                          // double constants: vals 24..=25
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_DOUBLE]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[F64_SAMPLE_BITS]); // 24
    w.write_unabbrev(4, CST_CODE_FLOAT, &[F64_TWO_HALF_BITS]); // 25
                                                               // i1 constants: val 26
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[TY_I1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 26
    w.end_subblock(4, cb);
}

fn emit_cs_metadata_and_vst(w: &mut BitcodeWriter) {
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 1u64;
    write_str_rec(w, 4, METADATA_STRING, "cs");
    let md_stage = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, VAL_C_I32_1 as u64]);
    let md_one = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, VAL_C_I32_6 as u64]);
    let md_six = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage, md_one, md_six]);
    let md_ver = md;
    md += 1;

    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, VAL_C_I32_32 as u64]);
    let md_32 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_32, md_one, md_one]);
    let md_wg = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, VAL_C_I32_0 as u64]);
    let md_zero = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_zero, md_wg]);
    let md_props = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[TY_FN_MAIN, VAL_MAIN]);
    let md_fn = md;
    md += 1;
    write_str_rec(w, 4, METADATA_STRING, "main");
    let md_name = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_fn, md_name, 0, 0, md_props]);
    let md_ep = md;
    md += 1;

    // UAV u0 RawBuffer resource metadata
    w.write_unabbrev(4, METADATA_VALUE, &[TY_I32, VAL_C_I32_11 as u64]);
    let md_raw_kind = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            md_zero,
            0,
            0,
            md_zero,
            md_zero,
            md_one,
            md_raw_kind,
            0,
            0,
            0,
            0,
        ],
    );
    let md_u0 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_u0]);
    let md_uav_list = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[0, md_uav_list, 0, 0]);
    let md_res = md;
    md += 1;

    write_str_rec(w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ver - 1]);
    write_str_rec(w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep - 1]);
    write_str_rec(w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res - 1]);
    let _ = md;
    w.end_subblock(4, mdb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in &[
        (VAL_MAIN, "main"),
        (VAL_TID_FN, "dx.op.threadId.i32"),
        (VAL_CH_FN, "dx.op.createHandle"),
        (VAL_RBS_FN, "dx.op.rawBufferStore"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
}

fn emit_uav_store_u32(w: &mut BitcodeWriter, cur: &mut usize, val: usize) {
    let ch_ops = [
        0u64,
        0u64,
        rel(*cur, VAL_CH_FN as usize),
        rel(*cur, VAL_C_I32_CH_OP),
        rel(*cur, VAL_C_I8_1),  // class 1 = UAV
        rel(*cur, VAL_C_I32_0), // rangeId 0
        rel(*cur, VAL_C_I32_0), // index 0
        rel(*cur, VAL_C_I8_0),  // nonUniform false (i1)
    ];
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ch_ops);
    let h = *cur;
    *cur += 1;
    let rbs_ops = [
        0u64,
        0u64,
        rel(*cur, VAL_RBS_FN as usize),
        rel(*cur, VAL_C_I32_RBS_OP),
        rel(*cur, h),
        rel(*cur, VAL_C_I32_0),
        rel(*cur, VAL_C_I32_0),
        rel(*cur, val),
        rel(*cur, VAL_C_I32_0),
        rel(*cur, VAL_C_I32_0),
        rel(*cur, VAL_C_I32_0),
        rel(*cur, VAL_C_I8_1),
        rel(*cur, VAL_C_I32_4),
    ];
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &rbs_ops);
}

fn build_cs_dxbc(
    num_blocks: u64,
    emit_body: impl FnOnce(&mut BitcodeWriter, &mut usize),
) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    emit_module_header_and_types(&mut w);
    emit_global_constants(&mut w);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[num_blocks]);
    let mut cur = FIRST_FUNC_VAL;
    emit_body(&mut w, &mut cur);
    w.end_subblock(4, fb);

    emit_cs_metadata_and_vst(&mut w);
    w.end_subblock(4, m);
    let _ = TY_FN_RAW_STORE;
    wrap_dxbc(w.finish(), DxbcProgramStage::Compute, 6, 6)
}

fn emit_tid_call(w: &mut BitcodeWriter, cur: &mut usize) -> usize {
    let ops = [
        0u64,
        0u64,
        rel(*cur, VAL_TID_FN as usize),
        rel(*cur, VAL_C_I32_TID_OP),
        rel(*cur, VAL_C_I32_0),
    ];
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    let out = *cur;
    *cur += 1;
    out
}

fn emit_binop(w: &mut BitcodeWriter, cur: &mut usize, lhs: usize, rhs: usize, op: u64) -> usize {
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(*cur, lhs), rel(*cur, rhs), op],
    );
    let out = *cur;
    *cur += 1;
    out
}

fn emit_cast(w: &mut BitcodeWriter, cur: &mut usize, val: usize, dst_ty: u64, op: u64) -> usize {
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(*cur, val), dst_ty, op]);
    let out = *cur;
    *cur += 1;
    out
}

fn emit_cmp(w: &mut BitcodeWriter, cur: &mut usize, lhs: usize, rhs: usize, pred: u64) -> usize {
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(*cur, lhs), rel(*cur, rhs), pred],
    );
    let out = *cur;
    *cur += 1;
    out
}

fn emit_select(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    t_val: usize,
    f_val: usize,
    cond: usize,
) -> usize {
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(*cur, t_val), rel(*cur, f_val), rel(*cur, cond)],
    );
    let out = *cur;
    *cur += 1;
    out
}

fn emit_phi(w: &mut BitcodeWriter, cur: &mut usize, ty: u64, incoming: &[(usize, u64)]) -> usize {
    let mut ops = vec![ty];
    for &(val, bb) in incoming {
        let delta = (*cur as i64) - (val as i64);
        ops.push(encode_signed_vbr(delta));
        ops.push(bb);
    }
    w.write_unabbrev(4, FUNC_CODE_INST_PHI, &ops);
    let out = *cur;
    *cur += 1;
    out
}

fn emit_br_cond(w: &mut BitcodeWriter, cur: usize, true_bb: u64, false_bb: u64, cond: usize) {
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[true_bb, false_bb, rel(cur, cond)]);
}

fn emit_br(w: &mut BitcodeWriter, target_bb: u64) {
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[target_bb]);
}

fn emit_ret_void(w: &mut BitcodeWriter) {
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
}

// ============================================================================
// Targeted unit tests
// ============================================================================

#[test]
fn entry396_unprimed_i64_zext_add_minimal_no_extra_ops() {
    // Exact minimal Entry #393 reproducer: un-primed zext i32 -> i64 + add i64
    // with zero atomic64 or waveMultiPrefixOp.i64 priming.
    let dxbc = build_cs_dxbc(1, |w, cur| {
        let tid = emit_tid_call(w, cur);
        let ext = emit_cast(w, cur, tid, TY_I64, CAST_ZEXT);
        let sum = emit_binop(w, cur, ext, VAL_C_I64_HI_BIT, BINOP_ADD);
        let out = emit_cast(w, cur, sum, TY_I32, CAST_TRUNC);
        emit_uav_store_u32(w, cur, out);
        emit_ret_void(w);
    });
    let words = validate_opt_idempotent(&dxbc, "entry396_unprimed_i64_zext_add_minimal");
    assert!(has_cap(&words, CAP_INT64), "expected OpCapability Int64");
    assert!(has_int_type_width(&words, 64), "expected OpTypeInt 64");
    assert!(
        has_op_with_int_result_width(&words, OP_U_CONVERT, 64),
        "expected OpUConvert producing i64 for zext"
    );
    assert!(
        has_op_with_int_result_width(&words, OP_I_ADD, 64),
        "expected OpIAdd producing i64 (must not truncate to i32)"
    );
    assert!(
        has_const_64(&words, false, 0x1_0000_0000),
        "expected 64-bit OpConstant 0x1_0000_0000"
    );
    assert!(
        !has_cap(&words, CAP_FLOAT16),
        "unexpected OpCapability Float16"
    );
    assert!(
        !has_cap(&words, CAP_FLOAT64),
        "unexpected OpCapability Float64"
    );
}

#[test]
fn entry396_unprimed_i64_full_alu_cmp_select_phi() {
    let dxbc = build_cs_dxbc(4, |w, cur| {
        let tid = emit_tid_call(w, cur);
        let ext = emit_cast(w, cur, tid, TY_I64, CAST_ZEXT);
        let sum = emit_binop(w, cur, ext, VAL_C_I64_HI_BIT, BINOP_ADD);
        let shifted = emit_binop(w, cur, sum, VAL_C_I64_7, BINOP_LSHR);
        let cmp = emit_cmp(w, cur, sum, VAL_C_I64_MASK, ICMP_UGT);
        let sel = emit_select(w, cur, sum, shifted, cmp);
        let cond = emit_cmp(w, cur, tid, VAL_C_I32_0, ICMP_EQ);
        emit_br_cond(w, *cur, 1, 2, cond);
        // bb1
        let b1 = emit_binop(w, cur, sel, VAL_C_I64_3, BINOP_MUL);
        emit_br(w, 3);
        // bb2
        let b2 = emit_binop(w, cur, sel, VAL_C_I64_NEG5, BINOP_SUB);
        emit_br(w, 3);
        // bb3
        let phi = emit_phi(w, cur, TY_I64, &[(b1, 1), (b2, 2)]);
        let lo = emit_cast(w, cur, phi, TY_I32, CAST_TRUNC);
        emit_uav_store_u32(w, cur, lo);
        emit_ret_void(w);
    });
    let words = validate_opt_idempotent(&dxbc, "entry396_unprimed_i64_full_alu_cmp_select_phi");
    assert!(has_cap(&words, CAP_INT64));
    assert!(has_int_type_width(&words, 64));
    assert!(has_op_with_int_result_width(&words, OP_U_CONVERT, 64));
    assert!(has_op_with_int_result_width(&words, OP_I_ADD, 64));
    assert!(has_op_with_int_result_width(&words, OP_SELECT, 64));
    assert!(has_op(&words, OP_U_GREATER_THAN));
    assert!(!has_cap(&words, CAP_FLOAT16));
    assert!(!has_cap(&words, CAP_FLOAT64));
}

#[test]
fn entry396_unprimed_i64_udiv_urem_stay_64bit() {
    let dxbc = build_cs_dxbc(1, |w, cur| {
        let tid = emit_tid_call(w, cur);
        let ext = emit_cast(w, cur, tid, TY_I64, CAST_ZEXT);
        let big = emit_binop(w, cur, ext, VAL_C_I64_HI_BIT, BINOP_ADD);
        let q = emit_binop(w, cur, big, VAL_C_I64_7, BINOP_UDIV);
        let r = emit_binop(w, cur, q, VAL_C_I64_3, BINOP_UREM);
        let lo = emit_cast(w, cur, r, TY_I32, CAST_TRUNC);
        emit_uav_store_u32(w, cur, lo);
        emit_ret_void(w);
    });
    let words = validate_opt_idempotent(&dxbc, "entry396_unprimed_i64_udiv_urem_stay_64bit");
    assert!(has_cap(&words, CAP_INT64));
    assert!(
        has_op_with_int_result_width(&words, OP_U_DIV, 64),
        "OpUDiv must stay 64-bit"
    );
    assert!(
        has_op_with_int_result_width(&words, OP_U_MOD, 64),
        "OpUMod must stay 64-bit"
    );
}

#[test]
fn entry396_unprimed_f16_arith_cast_cmp_select_phi() {
    let dxbc = build_cs_dxbc(4, |w, cur| {
        let tid = emit_tid_call(w, cur);
        let h0 = emit_cast(w, cur, VAL_C_F32_1P25, TY_HALF, CAST_FPTRUNC);
        let h1 = emit_cast(w, cur, tid, TY_HALF, CAST_SITOFP);
        let sum = emit_binop(w, cur, h0, h1, BINOP_ADD);
        let prod = emit_binop(w, cur, sum, VAL_C_F16_1P5, BINOP_MUL);
        let cmp = emit_cmp(w, cur, prod, VAL_C_F16_2P0, FCMP_OGT);
        let sel = emit_select(w, cur, prod, sum, cmp);
        emit_br_cond(w, *cur, 1, 2, cmp);
        // bb1
        let b1 = emit_binop(w, cur, sel, VAL_C_F16_1P5, BINOP_SUB);
        emit_br(w, 3);
        // bb2
        let b2 = emit_binop(w, cur, sel, VAL_C_F16_2P0, BINOP_SDIV);
        emit_br(w, 3);
        // bb3
        let phi = emit_phi(w, cur, TY_HALF, &[(b1, 1), (b2, 2)]);
        let back = emit_cast(w, cur, phi, TY_FLOAT, CAST_FPEXT);
        let out = emit_cast(w, cur, back, TY_I32, CAST_FPTOSI);
        emit_uav_store_u32(w, cur, out);
        emit_ret_void(w);
    });
    let words = validate_opt_idempotent(&dxbc, "entry396_unprimed_f16_arith_cast_cmp_select_phi");
    assert!(
        has_cap(&words, CAP_FLOAT16),
        "expected OpCapability Float16"
    );
    assert!(has_float_type_width(&words, 16), "expected OpTypeFloat 16");
    assert!(has_op_with_float_result_width(&words, OP_F_CONVERT, 16));
    assert!(has_op_with_float_result_width(&words, OP_F_ADD, 16));
    assert!(has_op_with_float_result_width(&words, OP_F_MUL, 16));
    assert!(has_op_with_float_result_width(&words, OP_F_SUB, 16));
    assert!(has_op_with_float_result_width(&words, OP_SELECT, 16));
    assert!(has_op(&words, OP_F_ORD_GREATER_THAN));
    assert!(!has_cap(&words, CAP_INT64), "unexpected OpCapability Int64");
    assert!(
        !has_cap(&words, CAP_FLOAT64),
        "unexpected OpCapability Float64"
    );
}

#[test]
fn entry396_unprimed_f64_arith_cast_cmp_select_phi() {
    assert_eq!(F64_SAMPLE_BITS, 1.234_567_890_123_456_7_f64.to_bits());
    assert_eq!(F64_TWO_HALF_BITS, 2.5_f64.to_bits());
    assert_eq!(F32_1P25_BITS, 1.25_f32.to_bits() as u64);
    assert_eq!(F32_3P5_BITS, 3.5_f32.to_bits() as u64);
    let dxbc = build_cs_dxbc(4, |w, cur| {
        let tid = emit_tid_call(w, cur);
        let d0 = emit_cast(w, cur, VAL_C_F32_3P5, TY_DOUBLE, CAST_FPEXT);
        let d1 = emit_cast(w, cur, tid, TY_DOUBLE, CAST_SITOFP);
        let sum = emit_binop(w, cur, d0, VAL_C_F64_PI_ISH, BINOP_ADD);
        let prod = emit_binop(w, cur, sum, d1, BINOP_MUL);
        let cmp = emit_cmp(w, cur, prod, VAL_C_F64_2P5, FCMP_OGT);
        let sel = emit_select(w, cur, prod, sum, cmp);
        emit_br_cond(w, *cur, 1, 2, cmp);
        // bb1
        let b1 = emit_binop(w, cur, sel, VAL_C_F64_2P5, BINOP_SUB);
        emit_br(w, 3);
        // bb2
        let b2 = emit_binop(w, cur, sel, VAL_C_F64_PI_ISH, BINOP_ADD);
        emit_br(w, 3);
        // bb3
        let phi = emit_phi(w, cur, TY_DOUBLE, &[(b1, 1), (b2, 2)]);
        let si = emit_cast(w, cur, phi, TY_I32, CAST_FPTOSI);
        let ui = emit_cast(w, cur, phi, TY_I32, CAST_FPTOUI);
        let f32v = emit_cast(w, cur, phi, TY_FLOAT, CAST_FPTRUNC);
        let f32i = emit_cast(w, cur, f32v, TY_I32, CAST_BITCAST);
        let s1 = emit_binop(w, cur, si, ui, BINOP_ADD);
        let s2 = emit_binop(w, cur, s1, f32i, BINOP_XOR);
        emit_uav_store_u32(w, cur, s2);
        emit_ret_void(w);
    });
    let words = validate_opt_idempotent(&dxbc, "entry396_unprimed_f64_arith_cast_cmp_select_phi");
    assert!(
        has_cap(&words, CAP_FLOAT64),
        "expected OpCapability Float64"
    );
    assert!(has_float_type_width(&words, 64), "expected OpTypeFloat 64");
    assert!(
        has_const_64(&words, true, F64_SAMPLE_BITS),
        "expected exact 64-bit f64 OpConstant"
    );
    assert!(has_op_with_float_result_width(&words, OP_F_CONVERT, 64));
    assert!(has_op_with_float_result_width(&words, OP_F_ADD, 64));
    assert!(has_op_with_float_result_width(&words, OP_F_MUL, 64));
    assert!(has_op_with_float_result_width(&words, OP_F_SUB, 64));
    assert!(has_op_with_float_result_width(&words, OP_SELECT, 64));
    assert!(has_op(&words, OP_F_ORD_GREATER_THAN));
    assert!(has_op(&words, OP_CONVERT_F_TO_S));
    assert!(has_op(&words, OP_CONVERT_F_TO_U));
    assert!(has_op(&words, OP_CONVERT_S_TO_F));
    assert!(!has_cap(&words, CAP_INT64), "unexpected OpCapability Int64");
    assert!(
        !has_cap(&words, CAP_FLOAT16),
        "unexpected OpCapability Float16"
    );
}

#[test]
fn entry396_cross_width_f64_i64_f16_casts() {
    let dxbc = build_cs_dxbc(1, |w, cur| {
        let tid = emit_tid_call(w, cur);
        let i64v = emit_cast(w, cur, tid, TY_I64, CAST_ZEXT);
        let d_from_s = emit_cast(w, cur, i64v, TY_DOUBLE, CAST_SITOFP);
        let d_from_u = emit_cast(w, cur, i64v, TY_DOUBLE, CAST_UITOFP);
        let d_sum = emit_binop(w, cur, d_from_s, d_from_u, BINOP_ADD);
        let i64_from_d = emit_cast(w, cur, d_sum, TY_I64, CAST_FPTOSI);
        let u64_from_d = emit_cast(w, cur, d_sum, TY_I64, CAST_FPTOUI);
        let bits_i64 = emit_cast(w, cur, d_sum, TY_I64, CAST_BITCAST);
        let toggled_i64 = emit_binop(w, cur, bits_i64, VAL_C_I64_7, BINOP_XOR);
        let bits_f64 = emit_cast(w, cur, toggled_i64, TY_DOUBLE, CAST_BITCAST);
        let h_from_d = emit_cast(w, cur, bits_f64, TY_HALF, CAST_FPTRUNC);
        let d_from_h = emit_cast(w, cur, h_from_d, TY_DOUBLE, CAST_FPEXT);
        let back_i64 = emit_cast(w, cur, d_from_h, TY_I64, CAST_FPTOSI);
        let mix1 = emit_binop(w, cur, i64_from_d, u64_from_d, BINOP_ADD);
        let mix2 = emit_binop(w, cur, mix1, back_i64, BINOP_XOR);
        let out = emit_cast(w, cur, mix2, TY_I32, CAST_TRUNC);
        emit_uav_store_u32(w, cur, out);
        emit_ret_void(w);
    });
    let words = validate_opt_idempotent(&dxbc, "entry396_cross_width_f64_i64_f16_casts");
    assert!(has_cap(&words, CAP_INT64));
    assert!(has_cap(&words, CAP_FLOAT16));
    assert!(has_cap(&words, CAP_FLOAT64));
    assert!(has_op_with_int_result_width(&words, OP_BITCAST, 64));
    assert!(has_op_with_float_result_width(&words, OP_BITCAST, 64));
    assert!(has_op_with_float_result_width(&words, OP_F_CONVERT, 16));
    assert!(has_op_with_float_result_width(&words, OP_F_CONVERT, 64));
}

#[test]
fn entry396_pure_32bit_emits_zero_i64_f16_f64_caps() {
    // Module type table declares i64, half, and double, and constant block has them,
    // yet instructions only touch i32 and f32. Strict gating must emit ZERO 16/64 caps!
    let dxbc = build_cs_dxbc(4, |w, cur| {
        let tid = emit_tid_call(w, cur);
        let f = emit_cast(w, cur, tid, TY_FLOAT, CAST_SITOFP);
        let sum = emit_binop(w, cur, f, VAL_C_F32_1P25, BINOP_ADD);
        let prod = emit_binop(w, cur, sum, VAL_C_F32_3P5, BINOP_MUL);
        let cmp = emit_cmp(w, cur, prod, VAL_C_F32_3P5, FCMP_OGT);
        let sel = emit_select(w, cur, prod, sum, cmp);
        emit_br_cond(w, *cur, 1, 2, cmp);
        let b1 = emit_binop(w, cur, sel, VAL_C_F32_1P25, BINOP_SUB);
        emit_br(w, 3);
        let b2 = emit_binop(w, cur, sel, VAL_C_F32_3P5, BINOP_ADD);
        emit_br(w, 3);
        let phi = emit_phi(w, cur, TY_FLOAT, &[(b1, 1), (b2, 2)]);
        let i = emit_cast(w, cur, phi, TY_I32, CAST_FPTOSI);
        emit_uav_store_u32(w, cur, i);
        emit_ret_void(w);
    });
    let words = validate_opt_idempotent(&dxbc, "entry396_pure_32bit_emits_zero_i64_f16_f64_caps");
    assert!(
        !has_cap(&words, CAP_INT64),
        "pure 32-bit shader must not emit OpCapability Int64"
    );
    assert!(
        !has_cap(&words, CAP_FLOAT16),
        "pure 32-bit shader must not emit OpCapability Float16"
    );
    assert!(
        !has_cap(&words, CAP_FLOAT64),
        "pure 32-bit shader must not emit OpCapability Float64"
    );
    assert!(
        !has_int_type_width(&words, 64),
        "pure 32-bit shader must not emit OpTypeInt 64"
    );
    assert!(
        !has_float_type_width(&words, 16),
        "pure 32-bit shader must not emit OpTypeFloat 16"
    );
    assert!(
        !has_float_type_width(&words, 64),
        "pure 32-bit shader must not emit OpTypeFloat 64"
    );
}

// ============================================================================
// 2,640 deterministic adversarial fuzz cases
// ============================================================================

#[test]
fn entry396_fuzz_2640_dxil_i64_f16_f64_and_mutations() {
    const VALID_CASES: usize = 880;
    const MUTATED_CASES: usize = 1760;
    const TOTAL_CASES: usize = VALID_CASES + MUTATED_CASES;
    assert_eq!(TOTAL_CASES, 2640);

    let mut rng = Rng(0x0396_F166_4064_CAFE);
    let mut seeds: Vec<Vec<u8>> = Vec::with_capacity(64);

    let i64_ops = [
        BINOP_ADD, BINOP_SUB, BINOP_MUL, BINOP_UDIV, BINOP_SDIV, BINOP_UREM, BINOP_SREM, BINOP_SHL,
        BINOP_LSHR, BINOP_ASHR, BINOP_AND, BINOP_OR, BINOP_XOR,
    ];
    let float_ops = [BINOP_ADD, BINOP_SUB, BINOP_MUL, BINOP_SDIV, BINOP_SREM];
    let i_preds = [ICMP_EQ, ICMP_NE, ICMP_UGT, ICMP_ULT, ICMP_SGT, ICMP_SLT];
    let f_preds = [FCMP_OEQ, FCMP_OGT, FCMP_OLT];

    for case in 0..VALID_CASES {
        let mode = case % 4; // 0=i64, 1=f16, 2=f64, 3=mixed
        let want_i64 = mode == 0 || mode == 3;
        let want_f16 = mode == 1 || mode == 3;
        let want_f64 = mode == 2 || mode == 3;
        let use_phi = rng.range(2) == 0;
        let extra_ops = 1 + rng.range(4);

        let dxbc = build_cs_dxbc(if use_phi { 4 } else { 1 }, |w, cur| {
            let tid = emit_tid_call(w, cur);
            let mut last_bool = VAL_C_I1_TRUE;

            if want_i64 {
                let zop = if rng.range(2) == 0 {
                    CAST_ZEXT
                } else {
                    CAST_SEXT
                };
                let mut acc = emit_cast(w, cur, tid, TY_I64, zop);
                let consts = [
                    VAL_C_I64_HI_BIT,
                    VAL_C_I64_MASK,
                    VAL_C_I64_7,
                    VAL_C_I64_3,
                    VAL_C_I64_NEG5,
                ];
                for _ in 0..extra_ops {
                    let op = i64_ops[rng.range(i64_ops.len())];
                    let rhs = consts[rng.range(consts.len())];
                    acc = emit_binop(w, cur, acc, rhs, op);
                }
                let pred = i_preds[rng.range(i_preds.len())];
                let c = emit_cmp(w, cur, acc, VAL_C_I64_MASK, pred);
                last_bool = c;
                let s = emit_select(w, cur, acc, VAL_C_I64_HI_BIT, c);
                let _t = emit_cast(w, cur, s, TY_I32, CAST_TRUNC);
            }

            if want_f16 {
                let src_kind = rng.range(3);
                let mut acc = match src_kind {
                    0 => emit_cast(w, cur, VAL_C_F32_1P25, TY_HALF, CAST_FPTRUNC),
                    1 => emit_cast(w, cur, tid, TY_HALF, CAST_SITOFP),
                    _ => emit_cast(w, cur, tid, TY_HALF, CAST_UITOFP),
                };
                let consts = [VAL_C_F16_1P5, VAL_C_F16_2P0];
                for _ in 0..extra_ops {
                    let op = float_ops[rng.range(float_ops.len())];
                    let rhs = consts[rng.range(consts.len())];
                    acc = emit_binop(w, cur, acc, rhs, op);
                }
                let pred = f_preds[rng.range(f_preds.len())];
                let c = emit_cmp(w, cur, acc, VAL_C_F16_1P5, pred);
                last_bool = c;
                let s = emit_select(w, cur, acc, VAL_C_F16_2P0, c);
                let _ext = emit_cast(w, cur, s, TY_FLOAT, CAST_FPEXT);
            }

            if want_f64 {
                let src_kind = rng.range(3);
                let mut acc = match src_kind {
                    0 => emit_cast(w, cur, VAL_C_F32_3P5, TY_DOUBLE, CAST_FPEXT),
                    1 => emit_cast(w, cur, tid, TY_DOUBLE, CAST_SITOFP),
                    _ => emit_cast(w, cur, tid, TY_DOUBLE, CAST_UITOFP),
                };
                let consts = [VAL_C_F64_PI_ISH, VAL_C_F64_2P5];
                for _ in 0..extra_ops {
                    let op = float_ops[rng.range(float_ops.len())];
                    let rhs = consts[rng.range(consts.len())];
                    acc = emit_binop(w, cur, acc, rhs, op);
                }
                let pred = f_preds[rng.range(f_preds.len())];
                let c = emit_cmp(w, cur, acc, VAL_C_F64_2P5, pred);
                last_bool = c;
                let s = emit_select(w, cur, acc, VAL_C_F64_PI_ISH, c);
                let cast_back = match rng.range(3) {
                    0 => (TY_FLOAT, CAST_FPTRUNC),
                    1 => (TY_I32, CAST_FPTOSI),
                    _ => (TY_I32, CAST_FPTOUI),
                };
                let _b = emit_cast(w, cur, s, cast_back.0, cast_back.1);
            }

            if use_phi {
                emit_br_cond(w, *cur, 1, 2, last_bool);
                let (phi_ty, v1, v2) = match mode {
                    0 => (TY_I64, VAL_C_I64_HI_BIT, VAL_C_I64_7),
                    1 => (TY_HALF, VAL_C_F16_1P5, VAL_C_F16_2P0),
                    2 => (TY_DOUBLE, VAL_C_F64_PI_ISH, VAL_C_F64_2P5),
                    _ => (TY_I64, VAL_C_I64_NEG5, VAL_C_I64_3),
                };
                let op = if phi_ty == TY_I64 {
                    BINOP_ADD
                } else {
                    BINOP_MUL
                };
                let b1 = emit_binop(w, cur, v1, v2, op);
                emit_br(w, 3);
                let b2 = emit_binop(w, cur, v2, v1, op);
                emit_br(w, 3);
                let _p = emit_phi(w, cur, phi_ty, &[(b1, 1), (b2, 2)]);
            }

            emit_ret_void(w);
        });

        let label = format!("entry396_fuzz_valid_{case}_mode{mode}");
        let words = validate_opt_idempotent(&dxbc, &label);
        assert_eq!(
            has_cap(&words, CAP_INT64),
            want_i64,
            "{label}: CAP_INT64 mismatch"
        );
        assert_eq!(
            has_cap(&words, CAP_FLOAT16),
            want_f16,
            "{label}: CAP_FLOAT16 mismatch"
        );
        assert_eq!(
            has_cap(&words, CAP_FLOAT64),
            want_f64,
            "{label}: CAP_FLOAT64 mismatch"
        );

        if seeds.len() < 64 {
            seeds.push(dxbc);
        }
    }

    // Mutated, truncated, bit-flipped, and spliced DXIL containers: zero panics allowed.
    for m in 0..MUTATED_CASES {
        let mut buf = seeds[rng.range(seeds.len())].clone();
        match m % 5 {
            0 => {
                // Truncate at random offset.
                let new_len = rng.range(buf.len().max(1));
                buf.truncate(new_len);
            }
            1 => {
                // Flip 1..=8 random bytes inside payload.
                let flips = 1 + rng.range(8);
                for _ in 0..flips {
                    if !buf.is_empty() {
                        let idx = rng.range(buf.len());
                        buf[idx] ^= (1u8 << rng.range(8)).max(1);
                    }
                }
            }
            2 => {
                // Zero out a random slice.
                if buf.len() > 8 {
                    let start = rng.range(buf.len() - 4);
                    let len = 1 + rng.range((buf.len() - start).min(24));
                    for b in &mut buf[start..start + len] {
                        *b = 0;
                    }
                }
            }
            3 => {
                // Splice two valid seeds together.
                let other = &seeds[rng.range(seeds.len())];
                let a = rng.range(buf.len().max(1));
                let b = rng.range(other.len().max(1));
                buf.truncate(a);
                buf.extend_from_slice(&other[b..]);
            }
            _ => {
                // Duplicate random chunk or overwrite header magic.
                if buf.len() > 16 {
                    let idx = rng.range(buf.len() - 4);
                    buf[idx] = 0xFF;
                    buf[idx + 1] = (rng.next() & 0xFF) as u8;
                    buf[idx + 2] = 0xFE;
                    buf[idx + 3] = (rng.next() & 0xFF) as u8;
                }
            }
        }
        let label = format!("entry396_fuzz_mut_{m}");
        if let Ok((res, _)) =
            compile_dxil_to_spirv(&buf, &label, WaveTarget::Wave32, None, (0, 0, 0), None)
        {
            validate_spirv(&res.spirv.words)
                .unwrap_or_else(|e| panic!("{label}: Ok output failed validate_spirv: {e}"));
        }
    }
}
