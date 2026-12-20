//! Entry #354: DXIL SM 6.0-6.7 bit-manipulation, special-float, FMA, legacy f16,
//! SM 6.6 createHandleFromBinding, wave bit-count, and SM 6.7 quadVote end-to-end
//! spec tests, spv_opt GVN/CSE & decoration-safety tests, validator operand-count
//! tests, and 2,600 deterministic DXIL fuzz cases (strictly CPU-only).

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
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;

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

// ---- DXIL opcodes ----
const DXOP_ISNAN: u64 = 8;
const DXOP_ISINF: u64 = 9;
const DXOP_ISFINITE: u64 = 10;
const DXOP_ISNORMAL: u64 = 11;
const DXOP_BFREV: u64 = 30;
const DXOP_COUNTBITS: u64 = 31;
const DXOP_FIRSTBIT_LO: u64 = 32;
const DXOP_FIRSTBIT_HI: u64 = 33;
const DXOP_FIRSTBIT_SHI: u64 = 34;
const DXOP_FMAD: u64 = 46;
const DXOP_FMA: u64 = 47;
const DXOP_IBFE: u64 = 51;
const DXOP_UBFE: u64 = 52;
const DXOP_BFI: u64 = 53;
const DXOP_RAW_BUFFER_LOAD: u64 = 139;
const DXOP_RAW_BUFFER_STORE: u64 = 140;
const DXOP_LEGACY_F32_TO_F16: u64 = 130;
const DXOP_LEGACY_F16_TO_F32: u64 = 131;
const DXOP_WAVE_ALL_BIT_COUNT: u64 = 135;
const DXOP_WAVE_PREFIX_BIT_COUNT: u64 = 136;
const DXOP_CREATE_HANDLE_FROM_BINDING: u64 = 217;
const DXOP_QUAD_VOTE: u64 = 222;

// ---- SPIR-V 1.6 opcodes & GLSL.std.450 IDs ----
const OP_NAME: u16 = 5;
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
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

const GLSL_U_MIN: u32 = 38;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;

const GROUP_OP_REDUCE: u32 = 0;
const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;

const CAP_SHADER: u32 = 1;
const CAP_INT16: u32 = 22;
const CAP_FLOAT16: u32 = 9;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

const DEC_NO_CONTRACTION: u32 = 42;
const DEC_RELAXED_PRECISION: u32 = 0;
const DEC_LOCATION: u32 = 30;
const DEC_FLAT: u32 = 14;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn decode_spv(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len());
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn spv_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let mut words = Vec::with_capacity(bytes.len() / 4 + 1);
    let mut i = 0;
    while i < bytes.len() {
        let mut w = 0u32;
        for b in 0..4 {
            if i + b < bytes.len() {
                w |= u32::from(bytes[i + b]) << (b * 8);
            }
        }
        words.push(w);
        i += 4;
    }
    if bytes.len() % 4 == 0 {
        words.push(0);
    }
    words
}

struct SpvBuf {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuf {
    fn new(version: u32) -> Self {
        Self {
            words: vec![0x0723_0203, version, 0, 0, 0],
            next_id: 1,
        }
    }
    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
    fn push(&mut self, op: u16, ops: &[u32]) {
        self.words
            .push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        self.words.extend_from_slice(ops);
    }
    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

fn rel(cur: usize, target: usize) -> u64 {
    (cur - target) as u64
}

fn compile_and_opt(bitcode: &[u8], name: &str) -> (Vec<u32>, Vec<u32>) {
    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 7, bitcode);
    let dxbc = build_dxbc_container(&[(b"DXIL", chunk.as_slice())]);
    let (compiled, _) =
        compile_dxil_to_spirv(&dxbc, name, WaveTarget::Wave32, None, (0, 0, 0), None)
            .expect("compile_dxil_to_spirv");
    let raw = compiled.spirv.words;
    validate_spirv(&raw).expect("raw SPIR-V valid");
    let (opt, _stats) = optimize_spirv_with_stats(raw.clone()).expect("optimize_spirv_with_stats");
    validate_spirv(&opt).expect("optimized SPIR-V valid");
    (raw, opt)
}

#[derive(Clone, Copy)]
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
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
}

/// Standalone SM 6.6/6.7 compute DXIL builder using `createHandleFromBinding` (opcode 217)
/// with single-register `ResBind { lower, upper, space=0, class=UAV }`.
#[allow(clippy::too_many_arguments)]
fn build_dxil_cs_simple(
    sm_minor: u64,
    extra_fn_sigs: &[(Vec<u64>, &'static str)],
    consts_i32: &[i32],
    consts_f32: &[f32],
    consts_i8: &[u8],
    consts_i1: &[bool],
    consts_i16: &[u16],
    build_body: impl FnOnce(
        &mut BitcodeWriter,
        usize, // first inst vid
        usize, // handle vid
        usize, // c_op_load
        usize, // c_op_store
        usize, // c_i32_0
        &[usize],
        &[usize],
        &[usize],
        &[usize],
        &[usize],
    ),
) -> Vec<u8> {
    // Types:
    // 0: void, 1: f32, 2: i32, 3: i1, 4: i8, 5: i16, 6: half
    // 7: Handle, 8: ResBind, 9: ResRet.i32
    // 10: ()->void
    // 11: (i32, ResBind, i32, i1)->Handle
    // 12: (i32, Handle, i32, i32, i8, i32)->ResRet.i32
    // 13: (i32, Handle, i32, i32, i32, i32, i32, i32, i8, i32)->void
    let base_extra_ty = 14usize;
    let num_types = base_extra_ty + extra_fn_sigs.len();

    let mut fn_types: Vec<u64> = vec![10, 11, 12, 13];
    let mut sym_names: Vec<&'static str> = vec![
        "main",
        "dx.op.createHandleFromBinding",
        "dx.op.rawBufferLoad.i32",
        "dx.op.rawBufferStore.i32",
    ];
    for (i, (_, nm)) in extra_fn_sigs.iter().enumerate() {
        fn_types.push((base_extra_ty + i) as u64);
        sym_names.push(nm);
    }

    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[num_types as u64]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 5
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResBind");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 4]); // 8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2, 2]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 8, 2, 3]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 2, 7, 2, 2, 4, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 7, 2, 2, 2, 2, 2, 2, 4, 2]); // 13
    for (sig, _) in extra_fn_sigs {
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, sig);
    }
    w.end_subblock(4, tb);

    for (i, &ty_idx) in fn_types.iter().enumerate() {
        let is_decl = u64::from(i != 0);
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty_idx, 0, is_decl, 0]);
    }

    let mut vid = fn_types.len();
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_sm_maj = vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    vid += 1;
    let c_sm_min = vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(sm_minor as i64)]);
    vid += 1;
    let c_i32_0 = vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    vid += 1;
    let c_op_handle = vid;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE_FROM_BINDING as i64)],
    );
    vid += 1;
    let c_op_load = vid;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_LOAD as i64)],
    );
    vid += 1;
    let c_op_store = vid;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE as i64)],
    );
    vid += 1;
    let mut i32_ids = Vec::with_capacity(consts_i32.len());
    for &cv in consts_i32 {
        i32_ids.push(vid);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(cv as i64)]);
        vid += 1;
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_uav_cls = vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    vid += 1;
    let mut i8_ids = Vec::with_capacity(consts_i8.len());
    for &cv in consts_i8 {
        i8_ids.push(vid);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(cv as i64)]);
        vid += 1;
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_false = vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]);
    vid += 1;
    let mut i1_ids = Vec::with_capacity(consts_i1.len());
    for &cv in consts_i1 {
        i1_ids.push(vid);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[u64::from(cv)]);
        vid += 1;
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[8]);
    let c_resbind = vid;
    w.write_unabbrev(
        4,
        CST_CODE_AGGREGATE,
        &[
            c_i32_0 as u64,
            c_i32_0 as u64,
            c_i32_0 as u64,
            c_uav_cls as u64,
        ],
    );
    vid += 1;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let mut f32_ids = Vec::with_capacity(consts_f32.len());
    for &fv in consts_f32 {
        f32_ids.push(vid);
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(fv.to_bits())]);
        vid += 1;
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]);
    let mut i16_ids = Vec::with_capacity(consts_i16.len());
    for &hv in consts_i16 {
        i16_ids.push(vid);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(hv as i64)]);
        vid += 1;
    }
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (i, name) in sym_names.iter().enumerate() {
        let mut ops = vec![i as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_sm_maj as u64]); // 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_sm_min as u64]); // 2
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 4
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let cur = vid;
    let h_id = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, c_op_handle),
            rel(cur, c_resbind),
            rel(cur, c_i32_0),
            rel(cur, c_false),
        ],
    );
    build_body(
        &mut w,
        cur + 1,
        h_id,
        c_op_load,
        c_op_store,
        c_i32_0,
        &i32_ids,
        &f32_ids,
        &i8_ids,
        &i1_ids,
        &i16_ids,
    );
    w.end_subblock(4, fb);

    w.end_subblock(2, mb);
    w.finish()
}

fn emit_store_u32(
    w: &mut BitcodeWriter,
    cur: usize,
    c_op_store: usize,
    h_id: usize,
    c_i32_0: usize,
    c_i8_mask: usize,
    val_id: usize,
) {
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, c_op_store),
            rel(cur, h_id),
            rel(cur, c_i32_0),
            rel(cur, c_i32_0),
            rel(cur, val_id),
            rel(cur, c_i32_0),
            rel(cur, c_i32_0),
            rel(cur, c_i32_0),
            rel(cur, c_i8_mask),
            rel(cur, c_i32_0),
        ],
    );
}

fn emit_load_u32x4(
    w: &mut BitcodeWriter,
    mut cur: usize,
    c_op_load: usize,
    h_id: usize,
    c_i32_0: usize,
    c_i8_mask: usize,
) -> ([usize; 4], usize) {
    let rr = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, c_op_load),
            rel(cur, h_id),
            rel(cur, c_i32_0),
            rel(cur, c_i32_0),
            rel(cur, c_i8_mask),
            rel(cur, c_i32_0),
        ],
    );
    cur += 1;
    let mut vals = [0usize; 4];
    for (i, slot) in vals.iter_mut().enumerate() {
        *slot = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, rr), i as u64]);
        cur += 1;
    }
    (vals, cur)
}

#[test]
fn entry354_dxil_bfi_ibfe_ubfe_operand_order_and_5bit_masking() {
    let bc = build_dxil_cs_simple(
        6,
        &[
            (vec![0, 2, 2, 2, 2, 2], "dx.op.bfi.i32"), // fn 4
            (vec![0, 2, 2, 2, 2], "dx.op.ibfe.i32"),   // fn 5
            (vec![0, 2, 2, 2, 2], "dx.op.ubfe.i32"),   // fn 6
        ],
        &[DXOP_BFI as i32, DXOP_IBFE as i32, DXOP_UBFE as i32],
        &[],
        &[15],
        &[],
        &[],
        |w, cur, h, cl, cs, c0, ci, _cf, c8, _c1, _ch| {
            let ([dyn_w, dyn_off, dyn_ins, dyn_base], mut cur) =
                emit_load_u32x4(w, cur, cl, h, c0, c8[0]);
            let v_bfi = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 4),
                    rel(cur, ci[0]),
                    rel(cur, dyn_w),
                    rel(cur, dyn_off),
                    rel(cur, dyn_ins),
                    rel(cur, dyn_base),
                ],
            );
            cur += 1;
            let v_ibfe = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 5),
                    rel(cur, ci[1]),
                    rel(cur, dyn_w),
                    rel(cur, dyn_off),
                    rel(cur, dyn_base),
                ],
            );
            cur += 1;
            let v_ubfe = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 6),
                    rel(cur, ci[2]),
                    rel(cur, dyn_w),
                    rel(cur, dyn_off),
                    rel(cur, dyn_ins),
                ],
            );
            cur += 1;
            let v_s1 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v_bfi), rel(cur, v_ibfe), 0],
            );
            cur += 1;
            let v_s2 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v_s1), rel(cur, v_ubfe), 0],
            );
            cur += 1;
            emit_store_u32(w, cur, cs, h, c0, c8[0], v_s2);
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );

    let (raw, _opt) = compile_and_opt(&bc, "entry354_bitfield_dyn.dxil");
    let insts = decode_spv(&raw);
    assert!(insts.iter().any(|(op, _)| *op == OP_BIT_FIELD_INSERT));
    assert!(insts.iter().any(|(op, _)| *op == OP_BIT_FIELD_S_EXTRACT));
    assert!(insts.iter().any(|(op, _)| *op == OP_BIT_FIELD_U_EXTRACT));
    // Verify 5-bit masking (width & 31, offset & 31) and UMin clamping against offset+count>32.
    // Because all three calls share the same dynamic width/offset, spv_opt's GVN deduplicates
    // them to 2 BitwiseAnd ops and 1 UMin op (or more when unoptimized).
    let and_31: Vec<u32> = insts
        .iter()
        .filter_map(|(op, ops)| {
            (*op == OP_BITWISE_AND)
                .then(|| ops.get(1).copied())
                .flatten()
        })
        .collect();
    let umin_ids: Vec<u32> = insts
        .iter()
        .filter_map(|(op, ops)| {
            (*op == OP_EXT_INST && ops.get(3).copied() == Some(GLSL_U_MIN))
                .then(|| ops.get(1).copied())
                .flatten()
        })
        .collect();
    assert!(
        and_31.len() >= 2,
        "expected >=2 5-bit mask ANDs, got {}",
        and_31.len()
    );
    assert!(
        !umin_ids.is_empty(),
        "expected >=1 UMin clamp for offset+count<=32"
    );
    let bfi = insts
        .iter()
        .find(|(op, _)| *op == OP_BIT_FIELD_INSERT)
        .unwrap();
    assert!(
        and_31.contains(&bfi.1[4]),
        "OpBitFieldInsert offset must be 5-bit masked"
    );
    assert!(
        umin_ids.contains(&bfi.1[5]),
        "OpBitFieldInsert count must be UMin-clamped"
    );
    let ibfe = insts
        .iter()
        .find(|(op, _)| *op == OP_BIT_FIELD_S_EXTRACT)
        .unwrap();
    assert!(
        and_31.contains(&ibfe.1[3]),
        "OpBitFieldSExtract offset must be 5-bit masked"
    );
    assert!(
        umin_ids.contains(&ibfe.1[4]),
        "OpBitFieldSExtract count must be UMin-clamped"
    );
    let ubfe = insts
        .iter()
        .find(|(op, _)| *op == OP_BIT_FIELD_U_EXTRACT)
        .unwrap();
    assert!(
        and_31.contains(&ubfe.1[3]),
        "OpBitFieldUExtract offset must be 5-bit masked"
    );
    assert!(
        umin_ids.contains(&ubfe.1[4]),
        "OpBitFieldUExtract count must be UMin-clamped"
    );

    // Also verify all-constant out-of-range bfi/ibfe/ubfe fold cleanly down to constants.
    let bc_const = build_dxil_cs_simple(
        6,
        &[
            (vec![0, 2, 2, 2, 2, 2], "dx.op.bfi.i32"),
            (vec![0, 2, 2, 2, 2], "dx.op.ibfe.i32"),
            (vec![0, 2, 2, 2, 2], "dx.op.ubfe.i32"),
        ],
        &[
            DXOP_BFI as i32,
            DXOP_IBFE as i32,
            DXOP_UBFE as i32,
            39, // masked -> 7
            34, // masked -> 2
            0x1234_5678,
            0x0F0F_0F0F,
            24, // offset causing 24 + 16 = 40 > 32
            16, // width
        ],
        &[],
        &[15],
        &[],
        &[],
        |w, mut cur, h, _cl, cs, c0, ci, _cf, c8, _c1, _ch| {
            let v_bfi = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 4),
                    rel(cur, ci[0]),
                    rel(cur, ci[3]),
                    rel(cur, ci[4]),
                    rel(cur, ci[5]),
                    rel(cur, ci[6]),
                ],
            );
            cur += 1;
            let v_ibfe = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 5),
                    rel(cur, ci[1]),
                    rel(cur, ci[8]),
                    rel(cur, ci[7]),
                    rel(cur, ci[6]),
                ],
            );
            cur += 1;
            let v_ubfe = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 6),
                    rel(cur, ci[2]),
                    rel(cur, ci[8]),
                    rel(cur, ci[7]),
                    rel(cur, ci[5]),
                ],
            );
            cur += 1;
            let s1 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v_bfi), rel(cur, v_ibfe), 0],
            );
            cur += 1;
            let s2 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, s1), rel(cur, v_ubfe), 0],
            );
            cur += 1;
            emit_store_u32(w, cur, cs, h, c0, c8[0], s2);
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );
    let (_raw_c, opt_c) = compile_and_opt(&bc_const, "entry354_bitfield_const.dxil");
    let opt_insts = decode_spv(&opt_c);
    assert!(!opt_insts.iter().any(|(op, _)| *op == OP_BIT_FIELD_INSERT));
    assert!(!opt_insts
        .iter()
        .any(|(op, _)| *op == OP_BIT_FIELD_S_EXTRACT));
    assert!(!opt_insts
        .iter()
        .any(|(op, _)| *op == OP_BIT_FIELD_U_EXTRACT));
}

#[test]
fn entry354_dxil_firstbit_bfrev_countbits_and_fma_vs_fmad() {
    let bc = build_dxil_cs_simple(
        6,
        &[
            (vec![0, 2, 2, 2], "dx.op.bfrev.i32"),       // fn 4
            (vec![0, 2, 2, 2], "dx.op.countbits.i32"),   // fn 5
            (vec![0, 2, 2, 2], "dx.op.firstbitLo.i32"),  // fn 6
            (vec![0, 2, 2, 2], "dx.op.firstbitHi.i32"),  // fn 7
            (vec![0, 2, 2, 2], "dx.op.firstbitSHi.i32"), // fn 8
            (vec![0, 1, 2, 1, 1, 1], "dx.op.fma.f32"),   // fn 9
            (vec![0, 1, 2, 1, 1, 1], "dx.op.fmad.f32"),  // fn 10
        ],
        &[
            DXOP_BFREV as i32,
            DXOP_COUNTBITS as i32,
            DXOP_FIRSTBIT_LO as i32,
            DXOP_FIRSTBIT_HI as i32,
            DXOP_FIRSTBIT_SHI as i32,
            DXOP_FMA as i32,
            DXOP_FMAD as i32,
        ],
        &[],
        &[15],
        &[],
        &[],
        |w, cur, h, cl, cs, c0, ci, _cf, c8, _c1, _ch| {
            let ([d0, d1, d2, d3], mut cur) = emit_load_u32x4(w, cur, cl, h, c0, c8[0]);
            let f0 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, d1), 1, 11]);
            cur += 1;
            let f1 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, d2), 1, 11]);
            cur += 1;
            let f2 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, d3), 1, 11]);
            cur += 1;
            let v_rev = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 4), rel(cur, ci[0]), rel(cur, d0)],
            );
            cur += 1;
            let v_cnt = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 5), rel(cur, ci[1]), rel(cur, v_rev)],
            );
            cur += 1;
            let v_lo = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 6), rel(cur, ci[2]), rel(cur, d0)],
            );
            cur += 1;
            let v_hi = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 7), rel(cur, ci[3]), rel(cur, d1)],
            );
            cur += 1;
            let v_shi = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 8), rel(cur, ci[4]), rel(cur, d2)],
            );
            cur += 1;
            let v_fma = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 9),
                    rel(cur, ci[5]),
                    rel(cur, f0),
                    rel(cur, f1),
                    rel(cur, f2),
                ],
            );
            cur += 1;
            let v_fmad = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 10),
                    rel(cur, ci[6]),
                    rel(cur, f0),
                    rel(cur, f1),
                    rel(cur, f2),
                ],
            );
            cur += 1;
            let fsum = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v_fma), rel(cur, v_fmad), 1],
            );
            cur += 1;
            let fsum_i = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, fsum), 2, 11]);
            cur += 1;
            let a1 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v_cnt), rel(cur, v_lo), 0],
            );
            cur += 1;
            let a2 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v_hi), rel(cur, v_shi), 0],
            );
            cur += 1;
            let a3 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, a1), rel(cur, a2), 0]);
            cur += 1;
            let a4 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, a3), rel(cur, fsum_i), 0],
            );
            cur += 1;
            emit_store_u32(w, cur, cs, h, c0, c8[0], a4);
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );

    let (raw, _opt) = compile_and_opt(&bc, "entry354_bitops_fma.dxil");
    let raw_insts = decode_spv(&raw);
    assert!(raw_insts.iter().any(|(op, _)| *op == OP_BIT_REVERSE));
    assert!(raw_insts.iter().any(|(op, _)| *op == OP_BIT_COUNT));
    let glsl_ops: Vec<u32> = raw_insts
        .iter()
        .filter_map(|(op, ops)| (*op == OP_EXT_INST).then(|| ops.get(3).copied()).flatten())
        .collect();
    assert!(
        glsl_ops.contains(&GLSL_FIND_I_LSB),
        "expected FindILsb (73)"
    );
    assert!(
        glsl_ops.contains(&GLSL_FIND_U_MSB),
        "expected FindUMsb (75)"
    );
    assert!(
        glsl_ops.contains(&GLSL_FIND_S_MSB),
        "expected FindSMsb (74)"
    );
    assert!(
        glsl_ops.contains(&GLSL_FMA),
        "dx.op.fma must emit GLSL.std.450 Fma (50)"
    );
    // dx.op.fmad still emits OpFMul + OpFAdd.
    assert!(raw_insts.iter().any(|(op, _)| *op == OP_F_MUL));
    assert!(raw_insts.iter().any(|(op, _)| *op == OP_F_ADD));
}

#[test]
fn entry354_dxil_special_float_f32_and_f16_legacy_wave_quad() {
    let bc = build_dxil_cs_simple(
        7,
        &[
            (vec![0, 3, 2, 1], "dx.op.isNaN.f32"),          // fn 4
            (vec![0, 3, 2, 1], "dx.op.isInf.f32"),          // fn 5
            (vec![0, 3, 2, 1], "dx.op.isFinite.f32"),       // fn 6
            (vec![0, 3, 2, 1], "dx.op.isNormal.f32"),       // fn 7
            (vec![0, 3, 2, 6], "dx.op.isNormal.f16"),       // fn 8
            (vec![0, 2, 2, 1], "dx.op.legacyF32ToF16.f32"), // fn 9
            (vec![0, 1, 2, 2], "dx.op.legacyF16ToF32.f32"), // fn 10
            (vec![0, 2, 2, 3], "dx.op.waveAllBitCount"),    // fn 11
            (vec![0, 2, 2, 3], "dx.op.wavePrefixBitCount"), // fn 12
            (vec![0, 3, 2, 3, 4], "dx.op.quadVote"),        // fn 13
        ],
        &[
            DXOP_ISNAN as i32,
            DXOP_ISINF as i32,
            DXOP_ISFINITE as i32,
            DXOP_ISNORMAL as i32,
            DXOP_LEGACY_F32_TO_F16 as i32,
            DXOP_LEGACY_F16_TO_F32 as i32,
            DXOP_WAVE_ALL_BIT_COUNT as i32,
            DXOP_WAVE_PREFIX_BIT_COUNT as i32,
            DXOP_QUAD_VOTE as i32,
        ],
        &[],
        &[15, 0, 1], // mask 15, QuadAny=0, QuadAll=1
        &[],
        &[],
        |w, cur, h, cl, cs, c0, ci, _cf, c8, _c1, _ch| {
            let ([d0, d1, d2, d3], mut cur) = emit_load_u32x4(w, cur, cl, h, c0, c8[0]);
            let f0 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, d0), 1, 11]);
            cur += 1;
            let f1 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, d1), 1, 11]);
            cur += 1;
            let f2 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, d2), 1, 11]);
            cur += 1;
            let i16_v = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, d3), 5, 0]); // trunc i32 -> i16
            cur += 1;
            let h0 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, i16_v), 6, 11]); // bitcast i16 -> half
            cur += 1;
            let v_nan = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 4), rel(cur, ci[0]), rel(cur, f0)],
            );
            cur += 1;
            let v_inf = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 5), rel(cur, ci[1]), rel(cur, f1)],
            );
            cur += 1;
            let v_fin = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 6), rel(cur, ci[2]), rel(cur, f2)],
            );
            cur += 1;
            let v_nrm = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 7), rel(cur, ci[3]), rel(cur, f0)],
            );
            cur += 1;
            let v_nrm16 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 8), rel(cur, ci[3]), rel(cur, h0)],
            );
            cur += 1;
            let v_f16 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 9), rel(cur, ci[4]), rel(cur, f2)],
            );
            cur += 1;
            let v_f32 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 10), rel(cur, ci[5]), rel(cur, v_f16)],
            );
            cur += 1;
            let v_f32_i = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, v_f32), 2, 11]);
            cur += 1;
            let v_wabc = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 11), rel(cur, ci[6]), rel(cur, v_nan)],
            );
            cur += 1;
            let v_wpbc = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 12), rel(cur, ci[7]), rel(cur, v_inf)],
            );
            cur += 1;
            let v_qany = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 13),
                    rel(cur, ci[8]),
                    rel(cur, v_fin),
                    rel(cur, c8[1]),
                ],
            );
            cur += 1;
            let v_qall = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 13),
                    rel(cur, ci[8]),
                    rel(cur, v_nrm),
                    rel(cur, c8[2]),
                ],
            );
            cur += 1;
            let v_w_q = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 11), rel(cur, ci[6]), rel(cur, v_qany)],
            );
            cur += 1;
            let v_w_q2 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 12), rel(cur, ci[7]), rel(cur, v_qall)],
            );
            cur += 1;
            let v_w_h = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 11), rel(cur, ci[6]), rel(cur, v_nrm16)],
            );
            cur += 1;
            let s1 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v_wabc), rel(cur, v_wpbc), 0],
            );
            cur += 1;
            let s2 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v_w_q), rel(cur, v_w_q2), 0],
            );
            cur += 1;
            let s3 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, s1), rel(cur, s2), 0]);
            cur += 1;
            let s4 = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, s3), rel(cur, v_w_h), 0]);
            cur += 1;
            let s5 = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, s4), rel(cur, v_f32_i), 0],
            );
            cur += 1;
            emit_store_u32(w, cur, cs, h, c0, c8[0], s5);
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );

    let (raw, _opt) = compile_and_opt(&bc, "entry354_special_wave_quad.dxil");
    let insts = decode_spv(&raw);
    assert!(insts.iter().any(|(op, _)| *op == OP_IS_NAN));
    assert!(insts.iter().any(|(op, _)| *op == OP_IS_INF));
    assert!(insts.iter().any(|(op, _)| *op == OP_LOGICAL_OR));
    assert!(insts.iter().any(|(op, _)| *op == OP_LOGICAL_AND));
    assert!(insts.iter().any(|(op, _)| *op == OP_LOGICAL_NOT));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_INT16]));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_FLOAT16]));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_GROUP_NON_UNIFORM_BALLOT]));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_GROUP_NON_UNIFORM_QUAD]));
    // Verify legacy f16 Pack/Unpack.
    let glsl_ops: Vec<u32> = insts
        .iter()
        .filter_map(|(op, ops)| (*op == OP_EXT_INST).then(|| ops.get(3).copied()).flatten())
        .collect();
    assert!(glsl_ops.contains(&GLSL_PACK_HALF_2X16));
    assert!(glsl_ops.contains(&GLSL_UNPACK_HALF_2X16));
    // Verify f16 isNormal exponent mask 0x7C00 and f32 exponent mask 0x7F80_0000.
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_CONSTANT && ops.get(2).copied() == Some(0x7C00)));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_CONSTANT && ops.get(2).copied() == Some(0x7F80_0000)));
    // Verify waveAllBitCount (Reduce) and wavePrefixBitCount (ExclusiveScan).
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT));
    let bc_ops: Vec<u32> = insts
        .iter()
        .filter_map(|(op, ops)| {
            (*op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT)
                .then(|| ops.get(3).copied())
                .flatten()
        })
        .collect();
    assert!(bc_ops.contains(&GROUP_OP_REDUCE));
    assert!(bc_ops.contains(&GROUP_OP_EXCLUSIVE_SCAN));
    // Verify quadVote emitted 4 QuadSwap ops (2 per quadVote: Horizontal + Vertical).
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_QUAD_SWAP)
            .count(),
        4
    );
}

#[test]
fn entry354_spv_opt_cse_folding_and_decoration_name_safety() {
    let mut spv = SpvBuf::new(0x0001_0500);
    spv.push(OP_CAPABILITY, &[CAP_SHADER]);
    let glsl = spv.alloc();
    let mut imp = vec![glsl];
    imp.extend(spv_str("GLSL.std.450"));
    spv.push(OP_EXT_INST_IMPORT, &imp);
    spv.push(OP_MEMORY_MODEL, &[0, 1]);

    let t_void = spv.alloc();
    let t_bool = spv.alloc();
    let t_u32 = spv.alloc();
    let t_f32 = spv.alloc();
    let t_v2f32 = spv.alloc();
    let t_fn = spv.alloc();
    let t_ptr_in_u = spv.alloc();
    let t_ptr_in_f = spv.alloc();
    let t_ptr_out_u = spv.alloc();

    let v_a = spv.alloc();
    let v_b = spv.alloc();
    let v_fa = spv.alloc();
    let v_fb = spv.alloc();
    let v_fc = spv.alloc();
    let v_out = spv.alloc();
    let fn_main = spv.alloc();

    let r_fma_dec = spv.alloc();
    let r_rev_named = spv.alloc();

    let mut ep = vec![4, fn_main]; // Fragment
    ep.extend(spv_str("main"));
    ep.extend([v_a, v_b, v_fa, v_fb, v_fc, v_out]);
    spv.push(OP_ENTRY_POINT, &ep);
    spv.push(OP_EXECUTION_MODE, &[fn_main, 7]); // OriginUpperLeft

    let mut nm = vec![r_rev_named];
    nm.extend(spv_str("keep_me_named"));
    spv.push(OP_NAME, &nm);

    spv.push(OP_DECORATE, &[v_a, DEC_LOCATION, 0]);
    spv.push(OP_DECORATE, &[v_a, DEC_FLAT]);
    spv.push(OP_DECORATE, &[v_b, DEC_LOCATION, 1]);
    spv.push(OP_DECORATE, &[v_b, DEC_FLAT]);
    spv.push(OP_DECORATE, &[v_fa, DEC_LOCATION, 2]);
    spv.push(OP_DECORATE, &[v_fb, DEC_LOCATION, 3]);
    spv.push(OP_DECORATE, &[v_fc, DEC_LOCATION, 4]);
    spv.push(OP_DECORATE, &[v_out, DEC_LOCATION, 0]);
    spv.push(OP_DECORATE, &[r_fma_dec, DEC_NO_CONTRACTION]);
    spv.push(OP_DECORATE, &[r_rev_named, DEC_RELAXED_PRECISION]);

    spv.push(OP_TYPE_VOID, &[t_void]);
    spv.push(OP_TYPE_BOOL, &[t_bool]);
    spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
    spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
    spv.push(OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
    spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    spv.push(OP_TYPE_POINTER, &[t_ptr_in_u, 1, t_u32]);
    spv.push(OP_TYPE_POINTER, &[t_ptr_in_f, 1, t_f32]);
    spv.push(OP_TYPE_POINTER, &[t_ptr_out_u, 3, t_u32]);

    let c0 = spv.alloc();
    let c32 = spv.alloc();
    let c_nan = spv.alloc();
    let c_inf = spv.alloc();
    spv.push(OP_CONSTANT, &[t_u32, c0, 0]);
    spv.push(OP_CONSTANT, &[t_u32, c32, 32]);
    spv.push(OP_CONSTANT, &[t_f32, c_nan, f32::NAN.to_bits()]);
    spv.push(OP_CONSTANT, &[t_f32, c_inf, f32::INFINITY.to_bits()]);
    let _c_t = spv.alloc();
    let _c_f = spv.alloc();
    spv.push(OP_CONSTANT_TRUE, &[t_bool, _c_t]);
    spv.push(OP_CONSTANT_FALSE, &[t_bool, _c_f]);

    spv.push(OP_VARIABLE, &[t_ptr_in_u, v_a, 1]);
    spv.push(OP_VARIABLE, &[t_ptr_in_u, v_b, 1]);
    spv.push(OP_VARIABLE, &[t_ptr_in_f, v_fa, 1]);
    spv.push(OP_VARIABLE, &[t_ptr_in_f, v_fb, 1]);
    spv.push(OP_VARIABLE, &[t_ptr_in_f, v_fc, 1]);
    spv.push(OP_VARIABLE, &[t_ptr_out_u, v_out, 3]);

    spv.push(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    let lbl = spv.alloc();
    spv.push(OP_LABEL, &[lbl]);

    let a = spv.alloc();
    let b = spv.alloc();
    let fa = spv.alloc();
    let fb = spv.alloc();
    let fc = spv.alloc();
    spv.push(OP_LOAD, &[t_u32, a, v_a]);
    spv.push(OP_LOAD, &[t_u32, b, v_b]);
    spv.push(OP_LOAD, &[t_f32, fa, v_fa]);
    spv.push(OP_LOAD, &[t_f32, fb, v_fb]);
    spv.push(OP_LOAD, &[t_f32, fc, v_fc]);

    // Commutative pairs that must CSE:
    let add1 = spv.alloc();
    let add2 = spv.alloc();
    spv.push(OP_I_ADD, &[t_u32, add1, a, b]);
    spv.push(OP_I_ADD, &[t_u32, add2, b, a]);
    let mul1 = spv.alloc();
    let mul2 = spv.alloc();
    spv.push(OP_I_MUL, &[t_u32, mul1, a, b]);
    spv.push(OP_I_MUL, &[t_u32, mul2, b, a]);
    let and1 = spv.alloc();
    let and2 = spv.alloc();
    spv.push(OP_BITWISE_AND, &[t_u32, and1, a, b]);
    spv.push(OP_BITWISE_AND, &[t_u32, and2, b, a]);
    let or1 = spv.alloc();
    let or2 = spv.alloc();
    spv.push(OP_BITWISE_OR, &[t_u32, or1, a, b]);
    spv.push(OP_BITWISE_OR, &[t_u32, or2, b, a]);
    let xor1 = spv.alloc();
    let xor2 = spv.alloc();
    spv.push(OP_BITWISE_XOR, &[t_u32, xor1, a, b]);
    spv.push(OP_BITWISE_XOR, &[t_u32, xor2, b, a]);
    let fadd1 = spv.alloc();
    let fadd2 = spv.alloc();
    spv.push(OP_F_ADD, &[t_f32, fadd1, fa, fb]);
    spv.push(OP_F_ADD, &[t_f32, fadd2, fb, fa]);
    let fmul1 = spv.alloc();
    let fmul2 = spv.alloc();
    spv.push(OP_F_MUL, &[t_f32, fmul1, fa, fb]);
    spv.push(OP_F_MUL, &[t_f32, fmul2, fb, fa]);
    // Commutative Fma(a, b, c) vs Fma(b, a, c) must CSE; decorated r_fma_dec must survive.
    let fma1 = spv.alloc();
    let fma2 = spv.alloc();
    spv.push(OP_EXT_INST, &[t_f32, fma1, glsl, GLSL_FMA, fa, fb, fc]);
    spv.push(OP_EXT_INST, &[t_f32, fma2, glsl, GLSL_FMA, fb, fa, fc]);
    spv.push(OP_EXT_INST, &[t_f32, r_fma_dec, glsl, GLSL_FMA, fa, fb, fc]);

    // Named BitReverse must survive; undecorated double-reverse must fold away.
    spv.push(OP_BIT_REVERSE, &[t_u32, r_rev_named, a]);
    let rev1 = spv.alloc();
    let rev2 = spv.alloc();
    spv.push(OP_BIT_REVERSE, &[t_u32, rev1, b]);
    spv.push(OP_BIT_REVERSE, &[t_u32, rev2, rev1]);

    // Identity bitfield ops must fold away.
    let bfi_id = spv.alloc();
    let ufe_id = spv.alloc();
    let sfe_id = spv.alloc();
    spv.push(OP_BIT_FIELD_INSERT, &[t_u32, bfi_id, a, b, c0, c32]);
    spv.push(OP_BIT_FIELD_U_EXTRACT, &[t_u32, ufe_id, b, c0, c32]);
    spv.push(OP_BIT_FIELD_S_EXTRACT, &[t_u32, sfe_id, a, c0, c0]);

    // Constant IsNan / IsInf must fold away.
    let nan_c = spv.alloc();
    let inf_c = spv.alloc();
    spv.push(OP_IS_NAN, &[t_bool, nan_c, c_nan]);
    spv.push(OP_IS_INF, &[t_bool, inf_c, c_inf]);

    // Pure GLSL bit/half intrinsics duplicated for CSE.
    let lsb1 = spv.alloc();
    let lsb2 = spv.alloc();
    let msb1 = spv.alloc();
    let msb2 = spv.alloc();
    spv.push(OP_EXT_INST, &[t_u32, lsb1, glsl, GLSL_FIND_I_LSB, a]);
    spv.push(OP_EXT_INST, &[t_u32, lsb2, glsl, GLSL_FIND_I_LSB, a]);
    spv.push(OP_EXT_INST, &[t_u32, msb1, glsl, GLSL_FIND_U_MSB, b]);
    spv.push(OP_EXT_INST, &[t_u32, msb2, glsl, GLSL_FIND_U_MSB, b]);
    let smsb1 = spv.alloc();
    let smsb2 = spv.alloc();
    spv.push(OP_EXT_INST, &[t_u32, smsb1, glsl, GLSL_FIND_S_MSB, a]);
    spv.push(OP_EXT_INST, &[t_u32, smsb2, glsl, GLSL_FIND_S_MSB, a]);
    let uh1 = spv.alloc();
    let uh2 = spv.alloc();
    spv.push(OP_EXT_INST, &[t_v2f32, uh1, glsl, GLSL_UNPACK_HALF_2X16, a]);
    spv.push(OP_EXT_INST, &[t_v2f32, uh2, glsl, GLSL_UNPACK_HALF_2X16, a]);
    let ph1 = spv.alloc();
    let ph2 = spv.alloc();
    spv.push(OP_EXT_INST, &[t_u32, ph1, glsl, GLSL_PACK_HALF_2X16, uh1]);
    spv.push(OP_EXT_INST, &[t_u32, ph2, glsl, GLSL_PACK_HALF_2X16, uh2]);

    // Mix all values into v_out.
    let mut acc = add1;
    for v in [
        add2, mul1, mul2, and1, and2, or1, or2, xor1, xor2, rev2, bfi_id, ufe_id, sfe_id, lsb1,
        lsb2, msb1, msb2, smsb1, smsb2, ph1, ph2,
    ] {
        let next = spv.alloc();
        spv.push(OP_I_ADD, &[t_u32, next, acc, v]);
        acc = next;
    }
    let _ = (fadd1, fadd2, fmul1, fmul2, fma1, fma2, nan_c, inf_c);
    spv.push(OP_STORE, &[v_out, acc]);
    spv.push(OP_RETURN, &[]);
    spv.push(56, &[]);

    let raw = spv.finish();
    validate_spirv(&raw).expect("raw spv valid");
    let (opt, stats) = optimize_spirv_with_stats(raw.clone()).expect("optimize_spirv_with_stats");
    validate_spirv(&opt).expect("opt spv valid");
    assert!(
        stats.gvn_cse_eliminated >= 10,
        "expected >=10 CSE eliminations, got {}",
        stats.gvn_cse_eliminated
    );

    let insts = decode_spv(&opt);
    let count_op = |target: u16| insts.iter().filter(|(op, _)| *op == target).count();
    let count_glsl = |gop: u32| {
        insts
            .iter()
            .filter(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(gop))
            .count()
    };
    assert_eq!(count_op(OP_IS_NAN), 0);
    assert_eq!(count_op(OP_IS_INF), 0);
    assert_eq!(count_op(OP_BIT_FIELD_INSERT), 0);
    assert_eq!(count_op(OP_BIT_FIELD_U_EXTRACT), 0);
    assert_eq!(count_op(OP_BIT_FIELD_S_EXTRACT), 0);
    // Named BitReverse and decorated Fma must both be preserved.
    assert_eq!(count_op(OP_BIT_REVERSE), 1);
    assert_eq!(count_glsl(GLSL_FMA), 1);
    // Each duplicated GLSL pure op must collapse to 1.
    assert_eq!(count_glsl(GLSL_FIND_I_LSB), 1);
    assert_eq!(count_glsl(GLSL_FIND_U_MSB), 1);
    assert_eq!(count_glsl(GLSL_FIND_S_MSB), 1);
    assert_eq!(count_glsl(GLSL_UNPACK_HALF_2X16), 1);
    assert_eq!(count_glsl(GLSL_PACK_HALF_2X16), 1);
}

#[test]
fn entry354_validator_rejects_bad_bitop_specialfloat_and_ballot_counts() {
    let make_bad = |bad_op: u16, extra_ops: &[u32]| {
        let mut s = SpvBuf::new(0x0001_0500);
        s.push(OP_CAPABILITY, &[CAP_SHADER]);
        if bad_op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT {
            s.push(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
        }
        s.push(OP_MEMORY_MODEL, &[0, 1]);
        let tv = s.alloc();
        let tu = s.alloc();
        let tf = s.alloc();
        let fm = s.alloc();
        let mut ep = vec![5, fm]; // GLCompute
        ep.extend(spv_str("main"));
        s.push(OP_ENTRY_POINT, &ep);
        s.push(OP_EXECUTION_MODE, &[fm, 17, 1, 1, 1]);
        s.push(OP_TYPE_VOID, &[tv]);
        s.push(OP_TYPE_INT, &[tu, 32, 0]);
        s.push(OP_TYPE_FUNCTION, &[tf, tv]);
        s.push(OP_FUNCTION, &[tv, fm, 0, tf]);
        let lbl = s.alloc();
        s.push(OP_LABEL, &[lbl]);
        let mut ops = vec![tu, s.alloc()];
        ops.extend_from_slice(extra_ops);
        s.push(bad_op, &ops);
        s.push(OP_RETURN, &[]);
        s.push(OP_FUNCTION_END, &[]);
        s.finish()
    };

    for (op, bad_args) in [
        (OP_IS_NAN, &[][..]),
        (OP_IS_INF, &[1, 2][..]),
        (OP_BIT_REVERSE, &[][..]),
        (OP_BIT_COUNT, &[1, 2][..]),
        (OP_BIT_FIELD_S_EXTRACT, &[1][..]),
        (OP_BIT_FIELD_U_EXTRACT, &[1, 2][..]),
        (OP_BIT_FIELD_INSERT, &[1, 2, 3][..]),
        (OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, &[1, 2][..]),
    ] {
        let words = make_bad(op, bad_args);
        assert!(
            validate_spirv(&words).is_err(),
            "validator should reject malformed opcode {op}"
        );
    }
}

#[test]
fn entry354_invalid_quad_vote_kind_rejected_cleanly() {
    let bc = build_dxil_cs_simple(
        7,
        &[(vec![0, 3, 2, 3, 4], "dx.op.quadVote")],
        &[DXOP_QUAD_VOTE as i32],
        &[],
        &[2], // invalid QuadVoteOpKind
        &[true],
        &[],
        |w, cur, _h, _cl, _cs, _c0, ci, _cf, c8, c1, _ch| {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 4),
                    rel(cur, ci[0]),
                    rel(cur, c1[0]),
                    rel(cur, c8[0]),
                ],
            );
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );
    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 7, &bc);
    let dxbc = build_dxbc_container(&[(b"DXIL", chunk.as_slice())]);
    assert!(compile_dxil_to_spirv(
        &dxbc,
        "bad_quad.dxil",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None
    )
    .is_err());
}

#[test]
fn entry354_deterministic_fuzz_2600_dxil_bitops_f16_specialfloat_wave_quad() {
    let mut rng = Rng(0xE354_2026_1220_CAFE);
    let special_floats = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x0000_0001), // min subnormal
        f32::from_bits(0x007F_FFFF), // max subnormal
        f32::from_bits(0x0080_0000), // min normal
        f32::from_bits(0x7F7F_FFFF), // max finite
        std::f32::consts::PI,
        -65504.0,
    ];
    let special_halves: [u16; 8] = [
        0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0x7E00,
    ];

    for case in 0..2600usize {
        let val_a = rng.next_u32() as i32;
        let val_b = rng.next_u32() as i32;
        let width_raw = match case % 5 {
            0 => 0,
            1 => 32,
            2 => (rng.next_u32() % 64) as i32,
            _ => (rng.next_u32() % 32) as i32,
        };
        let off_raw = match case % 6 {
            0 => 0,
            1 => 31,
            2 => (rng.next_u32() % 64) as i32,
            _ => (rng.next_u32() % 32) as i32,
        };
        let fa = special_floats[(rng.next_u32() as usize) % special_floats.len()];
        let fb = special_floats[(rng.next_u32() as usize) % special_floats.len()];
        let fc = special_floats[(rng.next_u32() as usize) % special_floats.len()];
        let h_bits = special_halves[(rng.next_u32() as usize) % special_halves.len()];
        let q_kind = (case & 1) as u8;
        let op_choice = case % 11;

        let bc = match op_choice {
            0..=2 => {
                // bfi / ibfe / ubfe
                let (fn_sig, fn_nm, dxop, is_bfi) = match op_choice {
                    0 => (
                        vec![0, 2, 2, 2, 2, 2],
                        "dx.op.bfi.i32",
                        DXOP_BFI as i32,
                        true,
                    ),
                    1 => (
                        vec![0, 2, 2, 2, 2],
                        "dx.op.ibfe.i32",
                        DXOP_IBFE as i32,
                        false,
                    ),
                    _ => (
                        vec![0, 2, 2, 2, 2],
                        "dx.op.ubfe.i32",
                        DXOP_UBFE as i32,
                        false,
                    ),
                };
                build_dxil_cs_simple(
                    6,
                    &[(fn_sig, fn_nm)],
                    &[dxop, width_raw, off_raw, val_a, val_b],
                    &[],
                    &[15],
                    &[],
                    &[],
                    |w, cur, h, _cl, cs, c0, ci, _cf, c8, _c1, _ch| {
                        let out = cur;
                        if is_bfi {
                            w.write_unabbrev(
                                4,
                                FUNC_CODE_INST_CALL,
                                &[
                                    0,
                                    0,
                                    rel(cur, 4),
                                    rel(cur, ci[0]),
                                    rel(cur, ci[1]),
                                    rel(cur, ci[2]),
                                    rel(cur, ci[3]),
                                    rel(cur, ci[4]),
                                ],
                            );
                        } else {
                            w.write_unabbrev(
                                4,
                                FUNC_CODE_INST_CALL,
                                &[
                                    0,
                                    0,
                                    rel(cur, 4),
                                    rel(cur, ci[0]),
                                    rel(cur, ci[1]),
                                    rel(cur, ci[2]),
                                    rel(cur, ci[3]),
                                ],
                            );
                        }
                        emit_store_u32(w, cur + 1, cs, h, c0, c8[0], out);
                        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
                    },
                )
            }
            3..=5 => {
                // firstbitLo / firstbitHi / firstbitSHi + bfrev + countbits
                let (fn_nm, dxop) = match op_choice {
                    3 => ("dx.op.firstbitLo.i32", DXOP_FIRSTBIT_LO as i32),
                    4 => ("dx.op.firstbitHi.i32", DXOP_FIRSTBIT_HI as i32),
                    _ => ("dx.op.firstbitSHi.i32", DXOP_FIRSTBIT_SHI as i32),
                };
                let probe = match case % 4 {
                    0 => 0,
                    1 => -1,
                    2 => i32::MIN,
                    _ => val_a,
                };
                build_dxil_cs_simple(
                    6,
                    &[
                        (vec![0, 2, 2, 2], fn_nm),
                        (vec![0, 2, 2, 2], "dx.op.bfrev.i32"),
                        (vec![0, 2, 2, 2], "dx.op.countbits.i32"),
                    ],
                    &[dxop, DXOP_BFREV as i32, DXOP_COUNTBITS as i32, probe],
                    &[],
                    &[15],
                    &[],
                    &[],
                    |w, mut cur, h, _cl, cs, c0, ci, _cf, c8, _c1, _ch| {
                        let v1 = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 4), rel(cur, ci[0]), rel(cur, ci[3])],
                        );
                        cur += 1;
                        let v2 = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 5), rel(cur, ci[1]), rel(cur, v1)],
                        );
                        cur += 1;
                        let v3 = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 6), rel(cur, ci[2]), rel(cur, v2)],
                        );
                        cur += 1;
                        emit_store_u32(w, cur, cs, h, c0, c8[0], v3);
                        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
                    },
                )
            }
            6 => {
                // isNaN / isInf / isFinite / isNormal (f32 + f16) -> waveAllBitCount / wavePrefixBitCount -> quadVote
                build_dxil_cs_simple(
                    7,
                    &[
                        (vec![0, 3, 2, 1], "dx.op.isNaN.f32"),
                        (vec![0, 3, 2, 1], "dx.op.isInf.f32"),
                        (vec![0, 3, 2, 1], "dx.op.isFinite.f32"),
                        (vec![0, 3, 2, 1], "dx.op.isNormal.f32"),
                        (vec![0, 3, 2, 6], "dx.op.isNormal.f16"),
                        (vec![0, 3, 2, 3, 4], "dx.op.quadVote"),
                        (vec![0, 2, 2, 3], "dx.op.waveAllBitCount"),
                        (vec![0, 2, 2, 3], "dx.op.wavePrefixBitCount"),
                    ],
                    &[
                        DXOP_ISNAN as i32,
                        DXOP_ISINF as i32,
                        DXOP_ISFINITE as i32,
                        DXOP_ISNORMAL as i32,
                        DXOP_QUAD_VOTE as i32,
                        DXOP_WAVE_ALL_BIT_COUNT as i32,
                        DXOP_WAVE_PREFIX_BIT_COUNT as i32,
                    ],
                    &[fa],
                    &[15, q_kind],
                    &[],
                    &[h_bits],
                    |w, mut cur, h, _cl, cs, c0, ci, cf, c8, _c1, ch| {
                        let pick = case % 5;
                        let pred = cur;
                        if pick < 4 {
                            w.write_unabbrev(
                                4,
                                FUNC_CODE_INST_CALL,
                                &[
                                    0,
                                    0,
                                    rel(cur, 4 + pick),
                                    rel(cur, ci[pick]),
                                    rel(cur, cf[0]),
                                ],
                            );
                        } else {
                            w.write_unabbrev(
                                4,
                                FUNC_CODE_INST_CALL,
                                &[0, 0, rel(cur, 8), rel(cur, ci[3]), rel(cur, ch[0])],
                            );
                        }
                        cur += 1;
                        let qv = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[
                                0,
                                0,
                                rel(cur, 9),
                                rel(cur, ci[4]),
                                rel(cur, pred),
                                rel(cur, c8[1]),
                            ],
                        );
                        cur += 1;
                        let wc = cur;
                        let wf = if (case & 2) == 0 { 10 } else { 11 };
                        let wop = if (case & 2) == 0 { ci[5] } else { ci[6] };
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, wf), rel(cur, wop), rel(cur, qv)],
                        );
                        cur += 1;
                        emit_store_u32(w, cur, cs, h, c0, c8[0], wc);
                        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
                    },
                )
            }
            7..=8 => {
                // fma / fmad + legacyF32ToF16 + legacyF16ToF32
                let (fn_nm, dxop) = if op_choice == 7 {
                    ("dx.op.fma.f32", DXOP_FMA as i32)
                } else {
                    ("dx.op.fmad.f32", DXOP_FMAD as i32)
                };
                build_dxil_cs_simple(
                    6,
                    &[
                        (vec![0, 1, 2, 1, 1, 1], fn_nm),
                        (vec![0, 2, 2, 1], "dx.op.legacyF32ToF16.f32"),
                        (vec![0, 1, 2, 2], "dx.op.legacyF16ToF32.f32"),
                    ],
                    &[
                        dxop,
                        DXOP_LEGACY_F32_TO_F16 as i32,
                        DXOP_LEGACY_F16_TO_F32 as i32,
                    ],
                    &[fa, fb, fc],
                    &[15],
                    &[],
                    &[],
                    |w, mut cur, h, _cl, cs, c0, ci, cf, c8, _c1, _ch| {
                        let vf = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[
                                0,
                                0,
                                rel(cur, 4),
                                rel(cur, ci[0]),
                                rel(cur, cf[0]),
                                rel(cur, cf[1]),
                                rel(cur, cf[2]),
                            ],
                        );
                        cur += 1;
                        let vp = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 5), rel(cur, ci[1]), rel(cur, vf)],
                        );
                        cur += 1;
                        let vu = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 6), rel(cur, ci[2]), rel(cur, vp)],
                        );
                        cur += 1;
                        let vp2 = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 5), rel(cur, ci[1]), rel(cur, vu)],
                        );
                        cur += 1;
                        emit_store_u32(w, cur, cs, h, c0, c8[0], vp2);
                        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
                    },
                )
            }
            _ => {
                // Combined wave/quad + bitfield + duplicate CSE pair stress
                build_dxil_cs_simple(
                    7,
                    &[
                        (vec![0, 2, 2, 2, 2, 2], "dx.op.bfi.i32"),
                        (vec![0, 2, 2, 2], "dx.op.bfrev.i32"),
                        (vec![0, 2, 2, 2], "dx.op.firstbitHi.i32"),
                    ],
                    &[
                        DXOP_BFI as i32,
                        DXOP_BFREV as i32,
                        DXOP_FIRSTBIT_HI as i32,
                        width_raw,
                        off_raw,
                        val_a,
                        val_b,
                    ],
                    &[],
                    &[15],
                    &[],
                    &[],
                    |w, mut cur, h, _cl, cs, c0, ci, _cf, c8, _c1, _ch| {
                        let b1 = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[
                                0,
                                0,
                                rel(cur, 4),
                                rel(cur, ci[0]),
                                rel(cur, ci[3]),
                                rel(cur, ci[4]),
                                rel(cur, ci[5]),
                                rel(cur, ci[6]),
                            ],
                        );
                        cur += 1;
                        let b2 = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[
                                0,
                                0,
                                rel(cur, 4),
                                rel(cur, ci[0]),
                                rel(cur, ci[3]),
                                rel(cur, ci[4]),
                                rel(cur, ci[5]),
                                rel(cur, ci[6]),
                            ],
                        );
                        cur += 1;
                        let r1 = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 5), rel(cur, ci[1]), rel(cur, b1)],
                        );
                        cur += 1;
                        let r2 = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 5), rel(cur, ci[1]), rel(cur, r1)],
                        );
                        cur += 1;
                        let hi = cur;
                        w.write_unabbrev(
                            4,
                            FUNC_CODE_INST_CALL,
                            &[0, 0, rel(cur, 6), rel(cur, ci[2]), rel(cur, r2)],
                        );
                        cur += 1;
                        let s = cur;
                        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, hi), rel(cur, b2), 0]);
                        cur += 1;
                        emit_store_u32(w, cur, cs, h, c0, c8[0], s);
                        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
                    },
                )
            }
        };

        let (_, _) = compile_and_opt(&bc, "entry354_fuzz.dxil");
    }
}
