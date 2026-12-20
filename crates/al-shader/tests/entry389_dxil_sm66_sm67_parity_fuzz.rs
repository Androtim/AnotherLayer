//! Entry #389: Pure-Rust DXIL Bitcode Decoder & DXIL-to-SPIR-V Lowerer
//! SM 6.6 / SM 6.7 / DX12 Ultimate parity tests and 2,640 deterministic adversarial fuzz cases.
//!
//! Strictly CPU-only. Validates pre-opt, post-opt, and double-opt idempotence via
//! `validate_spirv` and `optimize_spirv_with_stats`, and verifies zero panics on
//! mutated, truncated, and corrupt DXIL bitcode streams.

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, compile_dxil_to_spirv, inspect_dxil_library_entries,
    wrap_bitcode_as_dxil_chunk, BitcodeWriter,
};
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
const TYPE_CODE_POINTER: u32 = 6;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_NULL: u32 = 2;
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
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

// ---- DXIL opcodes ----
const DXOP_SAMPLE: u64 = 60;
const DXOP_SAMPLE_BIAS: u64 = 61;
const DXOP_SAMPLE_LEVEL: u64 = 62;
const DXOP_SAMPLE_GRAD: u64 = 63;
const DXOP_SAMPLE_CMP: u64 = 64;
const DXOP_SAMPLE_CMP_LZ: u64 = 65;
const DXOP_TEXTURE_LOAD: u64 = 66;
const DXOP_CHECK_ACCESS_FULLY_MAPPED: u64 = 71;
const DXOP_TEXTURE_GATHER: u64 = 73;
const DXOP_TEXTURE_GATHER_CMP: u64 = 74;
const DXOP_ATOMIC_BINOP: u64 = 78;
const DXOP_ATOMIC_CMP_XCHG: u64 = 79;
const DXOP_RAW_BUFFER_STORE: u64 = 140;
const DXOP_QUAD_READ_LANE_AT: u64 = 122;
const DXOP_QUAD_OP: u64 = 123;
const DXOP_TRACE_RAY: u64 = 157;
const DXOP_REPORT_HIT: u64 = 158;
const DXOP_CALL_SHADER: u64 = 159;
const DXOP_DOT4_ADD_I8_PACKED: u64 = 163;
const DXOP_DOT4_ADD_U8_PACKED: u64 = 164;
const DXOP_WAVE_MULTI_PREFIX_OP: u64 = 166;
const DXOP_WAVE_MULTI_PREFIX_BIT_COUNT: u64 = 167;
const DXOP_SET_MESH_OUTPUT_COUNTS: u64 = 168;
const DXOP_DISPATCH_MESH: u64 = 173;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_ANNOTATE_HANDLE: u64 = 216;
const DXOP_CREATE_HANDLE_FROM_BINDING: u64 = 217;
const DXOP_CREATE_HANDLE_FROM_HEAP: u64 = 218;
const DXOP_QUAD_VOTE: u64 = 222;
const DXOP_ALLOCATE_RAY_QUERY: u64 = 178;
const DXOP_RAY_QUERY_TRACE_RAY_INLINE: u64 = 179;
const DXOP_RAY_QUERY_PROCEED: u64 = 180;

const DXIL_RP_FLAG_IS_UAV: u32 = 1 << 12;

// ---- SPIR-V 1.5 opcodes / capabilities / decorations ----
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_DECORATE: u16 = 71;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_IMAGE_SPARSE_READ: u16 = 320;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_TRACE_RAY_KHR: u16 = 4445;

const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const DEC_NON_UNIFORM: u32 = 5300;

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

fn emit_call(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    has_ret: bool,
    callee_id: usize,
    args: &[usize],
) -> usize {
    let mut ops = vec![0u64, 0u64, rel(*cur, callee_id)];
    for &a in args {
        ops.push(rel(*cur, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    let out = *cur;
    if has_ret {
        *cur += 1;
    }
    out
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

fn has_dec(words: &[u32], dec: u32) -> bool {
    spirv_insts(words)
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&dec))
}

fn validate_opt_idempotent(dxbc: &[u8], _stage: DxbcProgramStage, label: &str) -> Vec<u32> {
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

fn wrap_dxbc(bc: Vec<u8>, stage: DxbcProgramStage, major: u8, minor: u8) -> Vec<u8> {
    let chunk = wrap_bitcode_as_dxil_chunk(stage, major, minor, &bc);
    build_dxbc_container(&[(b"DXIL", &chunk)])
}

/// Emit standard metadata for a single entry point.
#[allow(clippy::too_many_arguments)]
fn emit_entry_metadata(
    w: &mut BitcodeWriter,
    stage_str: &str,
    major_val_id: u64,
    minor_val_id: u64,
    i32_ty_id: u64,
    entry_fn_ty_id: u64,
    entry_fn_val_id: u64,
    cs_wg_val_ids: Option<(u64, u64, u64, u64)>,
) {
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 1u64;
    write_str_rec(w, 4, METADATA_STRING, stage_str); // md 1
    let md_stage = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, major_val_id]);
    let md_maj = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, minor_val_id]);
    let md_min = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage, md_maj, md_min]);
    let md_sm = md;
    md += 1;
    write_str_rec(w, 4, METADATA_STRING, "main");
    let md_name = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[entry_fn_ty_id, entry_fn_val_id]);
    let md_fn = md;
    md += 1;
    let md_props = if let Some((tag_id, x_id, y_id, z_id)) = cs_wg_val_ids {
        w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, tag_id]);
        let mt = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, x_id]);
        let mx = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, y_id]);
        let my = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[i32_ty_id, z_id]);
        let mz = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[mx, my, mz]);
        let mwg = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[mt, mwg]);
        let mp = md;
        md += 1;
        mp
    } else {
        0
    };
    w.write_unabbrev(4, METADATA_NODE, &[md_fn, md_name, 0, 0, md_props]);
    let md_ep = md;
    write_str_rec(w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);
}

// ============================================================================
// 1. SM 6.6 dynamic heap handles (218), annotateHandle (216), fromBinding (217)
// ============================================================================
fn build_sm66_heap_and_binding_dxbc(non_uniform: bool, test_bindless_img_atomic: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.CBufRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 9: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 10: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 7]); // 11: annotateHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 12: sample
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 2, 5, 2]); // 13: cbufferLoadLegacy
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 5, 2, 2, 2, 2, 2]); // 14: atomicBinOp
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 4, 2]); // 15: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 0, 0]); // 0: main
    for ty in 10..=15u64 {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty, 0, 1, 0]);
    }
    // 1: heap, 2: annotate, 3: sample, 4: cbl, 5: abin, 6: rbstore

    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandleFromHeap"),
            (2, "dx.op.annotateHandle"),
            (3, "dx.op.sample"),
            (4, "dx.op.cbufferLoadLegacy"),
            (5, "dx.op.atomicBinOp"),
            (6, "dx.op.rawBufferStore"),
        ],
    );

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8 (tag numthreads)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9
    w.end_subblock(4, mcb);

    emit_entry_metadata(&mut w, "cs", 7, 7, 2, 9, 0, Some((8, 9, 9, 9)));

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_heap = 10usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE_FROM_HEAP as i64)],
    );
    let c_op_ann = 11usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_ANNOTATE_HANDLE as i64)],
    );
    let c_op_sample = 12usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_SAMPLE as i64)],
    );
    let c_op_cbl = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(61)]); // unused slot
    let c_op_cbl_real = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(59)]); // DXOP_CBUFFER_LOAD_LEGACY
    let c_op_abin = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_ATOMIC_BINOP as i64)],
    );
    let c_op_rbstore = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE as i64)],
    );
    let c_i0 = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i2 = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_i4 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_k_tex = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_k_smp = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(14)]);
    let c_k_cb = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(13)]);
    let c_k_uav_buf = 24usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr((11 | DXIL_RP_FLAG_IS_UAV) as i64)],
    );
    let c_k_uav_img = 25usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr((2 | DXIL_RP_FLAG_IS_UAV) as i64)],
    );
    let _ = c_op_cbl;
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_b0 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_b1 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_mask_f = 28usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_f05 = 29usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
    let p_tex = 30usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_tex as u64, c_i0 as u64]);
    let p_smp = 31usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_smp as u64, c_i0 as u64]);
    let p_cb = 32usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_cb as u64, c_i0 as u64]);
    let p_uav_buf = 33usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_uav_buf as u64, c_i0 as u64]);
    let p_uav_img = 34usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_uav_img as u64, c_i0 as u64]);
    w.end_subblock(4, fcb);

    let mut cur = 35usize;
    let c_nu = if non_uniform { c_b1 } else { c_b0 };

    let h_tex_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i0, c_b0, c_nu]);
    let h_tex_mid = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_tex_raw, p_tex]);
    let h_tex = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_tex_mid, p_tex]);
    let h_smp_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i1, c_b1, c_nu]);
    let h_smp = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_smp_raw, p_smp]);
    let h_cb_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i2, c_b0, c_nu]);
    let h_cb = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_cb_raw, p_cb]);
    let h_uav_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i4, c_b0, c_nu]);
    let h_uav = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[
            c_op_ann,
            h_uav_raw,
            if test_bindless_img_atomic {
                p_uav_img
            } else {
                p_uav_buf
            },
        ],
    );

    let s = emit_call(
        &mut w,
        &mut cur,
        true,
        3,
        &[
            c_op_sample,
            h_tex,
            h_smp,
            c_f05,
            c_f05,
            c_f05,
            c_f05,
            c_i0,
            c_i0,
            c_i0,
            c_f05,
        ],
    );
    let sx = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, s), 0]);
    cur += 1;
    let cbl = emit_call(&mut w, &mut cur, true, 4, &[c_op_cbl_real, h_cb, c_i0]);
    let cx = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, cbl), 0]);
    cur += 1;
    let ab = emit_call(
        &mut w,
        &mut cur,
        true,
        5,
        &[c_op_abin, h_uav, c_i0, c_i0, c_i0, c_i0, c_i1],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        6,
        &[
            c_op_rbstore,
            h_uav,
            c_i0,
            c_i0,
            sx,
            cx,
            ab,
            c_i1,
            c_mask_f,
            c_i4,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    wrap_dxbc(w.finish(), DxbcProgramStage::Compute, 6, 6)
}

#[test]
fn entry389_sm66_bindless_heap_all_classes_and_nonuniform_caps() {
    let uni = validate_opt_idempotent(
        &build_sm66_heap_and_binding_dxbc(false, false),
        DxbcProgramStage::Compute,
        "sm66_heap_uniform",
    );
    assert!(
        !has_cap(&uni, CAP_SHADER_NON_UNIFORM),
        "uniform heap handles must not emit ShaderNonUniform"
    );

    let nu = validate_opt_idempotent(
        &build_sm66_heap_and_binding_dxbc(true, false),
        DxbcProgramStage::Compute,
        "sm66_heap_nonuniform",
    );
    assert!(has_cap(&nu, CAP_SHADER_NON_UNIFORM));
    assert!(has_cap(&nu, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    assert!(has_cap(&nu, CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
    assert!(has_dec(&nu, DEC_NON_UNIFORM));

    // Entry #389 fix: atomicBinOp on a bindless StorageImage (float heap) must return Err
    // cleanly rather than silently treating it as a buffer.
    let bad = compile_dxil_to_spirv(
        &build_sm66_heap_and_binding_dxbc(false, true),
        "bad_bindless_img_atomic",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    );
    assert!(
        bad.is_err(),
        "atomicBinOp on bindless float StorageImage must fail cleanly"
    );
}

// ============================================================================
// 2. SM 6.6 64-bit integer atomics (caps strictly gated on usage)
// ============================================================================
fn build_atomic_dxbc(use_i64: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 2: i64
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResBind");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 3]); // 6
    let val_ty = if use_i64 { 2 } else { 1 };
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 6, 1, 4]); // 8: createHandleFromBinding
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, val_ty, 1, 5, 1, 1, 1, 1, val_ty],
    ); // 9: atomicBinOp
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, val_ty, 1, 5, 1, 1, 1, val_ty, val_ty],
    ); // 10: atomicCmpXchg
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3, 1]); // 11: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    for ty in 8..=11u64 {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty, 0, 1, 0]);
    }
    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandleFromBinding"),
            (2, "dx.op.atomicBinOp"),
            (3, "dx.op.atomicCompareExchange"),
            (4, "dx.op.rawBufferStore"),
        ],
    );

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 6 (tag numthreads)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 7
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 9: RawBuffer
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // md 2
    w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // md 3
    w.write_unabbrev(4, METADATA_NODE, &[2, 3, 3]); // md 4
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 5
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // md 7
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 8
    w.write_unabbrev(4, METADATA_NODE, &[8, 8, 8]); // md 9
    w.write_unabbrev(4, METADATA_NODE, &[7, 9]); // md 10
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 10]); // md 11
                                                           // UAV u0 raw buffer
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 12: 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 13: 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 14: 11 (RawBuffer)
    w.write_unabbrev(4, METADATA_NODE, &[12, 0, 0, 12, 12, 13, 14, 0, 0, 0, 0]); // md 15
    w.write_unabbrev(4, METADATA_NODE, &[15]); // md 16: uav list
    w.write_unabbrev(4, METADATA_NODE, &[0, 16, 0, 0]); // md 17: dx.resources
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[17]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_op_bind = 10usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE_FROM_BINDING as i64)],
    );
    let c_op_abin = 11usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_ATOMIC_BINOP as i64)],
    );
    let c_op_acas = 12usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_ATOMIC_CMP_XCHG as i64)],
    );
    let c_op_rbs = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE as i64)],
    );
    let c_i0 = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i8 = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_cls_uav = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_mask_x = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_b0 = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_u64_1 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_u64_2 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]);
    let c_rb = 22usize;
    w.write_unabbrev(
        4,
        CST_CODE_AGGREGATE,
        &[c_i0 as u64, c_i0 as u64, c_i0 as u64, c_cls_uav as u64],
    );
    w.end_subblock(4, fcb);

    let mut cur = 23usize;
    let h = emit_call(&mut w, &mut cur, true, 1, &[c_op_bind, c_rb, c_i0, c_b0]);
    let v_a = if use_i64 { c_u64_1 } else { c_i1 };
    let v_b = if use_i64 { c_u64_2 } else { c_i8 };
    let r1 = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_abin, h, c_i0, c_i0, c_i0, c_i0, v_a],
    );
    let r2 = emit_call(
        &mut w,
        &mut cur,
        true,
        3,
        &[c_op_acas, h, c_i8, c_i0, c_i0, v_a, v_b],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        4,
        &[c_op_rbs, h, c_i0, c_i0, r1, r2, c_i0, c_i0, c_mask_x, c_i8],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    wrap_dxbc(w.finish(), DxbcProgramStage::Compute, 6, 6)
}

#[test]
fn entry389_sm66_atomic64_caps_gated_strictly_on_usage() {
    let spv32 = validate_opt_idempotent(
        &build_atomic_dxbc(false),
        DxbcProgramStage::Compute,
        "atomic32_no_i64_caps",
    );
    assert!(
        !has_cap(&spv32, CAP_INT64),
        "32-bit atomics must not emit Int64"
    );
    assert!(
        !has_cap(&spv32, CAP_INT64_ATOMICS),
        "32-bit atomics must not emit Int64Atomics"
    );
    assert!(has_op(&spv32, OP_ATOMIC_I_ADD));
    assert!(has_op(&spv32, OP_ATOMIC_COMPARE_EXCHANGE));

    let spv64 = validate_opt_idempotent(
        &build_atomic_dxbc(true),
        DxbcProgramStage::Compute,
        "atomic64_with_i64_caps",
    );
    assert!(has_cap(&spv64, CAP_INT64));
    assert!(has_cap(&spv64, CAP_INT64_ATOMICS));
    assert!(has_op(&spv64, OP_ATOMIC_I_ADD));
    assert!(has_op(&spv64, OP_ATOMIC_COMPARE_EXCHANGE));
}

// ============================================================================
// 3. SM 6.4/6.6 packed dot products: dot4AddI8Packed (163), dot4AddU8Packed (164)
// ============================================================================
fn build_dp4a_dxbc(signed: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[11]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1, 1]); // 6: dot4Add*8Packed
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 1, 1, 1, 3]); // 7: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 2, 1]); // 8: rawBufferStore
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 1]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 1, 4, 1, 1, 2, 1]); // 10: rawBufferLoad
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: dp4a
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: rawBufferStore
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: rawBufferLoad

    let fn_name = if signed {
        "dx.op.dot4AddI8Packed"
    } else {
        "dx.op.dot4AddU8Packed"
    };
    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, fn_name),
            (2, "dx.op.createHandle"),
            (3, "dx.op.rawBufferStore"),
            (4, "dx.op.rawBufferLoad"),
        ],
    );

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 7
    w.end_subblock(4, mcb);
    emit_entry_metadata(&mut w, "cs", 5, 5, 1, 5, 0, Some((6, 7, 7, 7)));

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_op = 8usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(if signed {
            DXOP_DOT4_ADD_I8_PACKED as i64
        } else {
            DXOP_DOT4_ADD_U8_PACKED as i64
        })],
    );
    let c_op_ch = 9usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE as i64)],
    );
    let c_op_rbs = 10usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE as i64)],
    );
    let c_op_rbl = 11usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(139)]); // DXOP_RAW_BUFFER_LOAD
    let c_i0 = 12usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i4 = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_acc = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_mask_1 = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_mask_3 = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_b0 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.end_subblock(4, fcb);

    let mut cur = 19usize;
    let h_uav = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_ch, c_i1, c_i0, c_i0, c_b0],
    );
    let loaded = emit_call(
        &mut w,
        &mut cur,
        true,
        4,
        &[c_op_rbl, h_uav, c_i0, c_i0, c_mask_3, c_i4],
    );
    let a = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, loaded), 0]);
    cur += 1;
    let b = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, loaded), 1]);
    cur += 1;
    let dp = emit_call(&mut w, &mut cur, true, 1, &[c_op, c_acc, a, b]);
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        3,
        &[
            c_op_rbs, h_uav, c_i0, c_i0, dp, c_i0, c_i0, c_i0, c_mask_1, c_i4,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    wrap_dxbc(w.finish(), DxbcProgramStage::Compute, 6, 6)
}

#[test]
fn entry389_sm66_dot4add_i8_u8_packed_parity() {
    let spv_i = validate_opt_idempotent(
        &build_dp4a_dxbc(true),
        DxbcProgramStage::Compute,
        "dot4AddI8Packed",
    );
    assert!(has_op(&spv_i, OP_BIT_FIELD_S_EXTRACT));

    let spv_u = validate_opt_idempotent(
        &build_dp4a_dxbc(false),
        DxbcProgramStage::Compute,
        "dot4AddU8Packed",
    );
    assert!(has_op(&spv_u, OP_BIT_FIELD_U_EXTRACT));
}

// ============================================================================
// 4. Sparse residency feedback across all image ops + checkAccessFullyMapped
// ============================================================================
fn build_sparse_residency_dxbc(variant: u8, stage: DxbcProgramStage) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[17]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 9: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 7]); // 10: annotateHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 11: sample / sampleLevel / sampleBias / sampleCmp / sampleCmpLZ
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    ); // 12: sampleGrad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2, 2, 2, 2, 2, 2]); // 13: textureLoad
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 14: gather / gatherCmp
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 2]); // 15: checkAccessFullyMapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 1, 1, 1, 1, 4, 2]); // 16: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]); // 0: main
    for ty in 9..=16u64 {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty, 0, 1, 0]);
    }
    let op_name = match variant {
        0 => "dx.op.sample",
        1 => "dx.op.sampleBias",
        2 => "dx.op.sampleLevel",
        3 => "dx.op.sampleGrad",
        4 => "dx.op.sampleCmp",
        5 => "dx.op.sampleCmpLevelZero",
        6 => "dx.op.textureLoad",
        7 => "dx.op.textureLoad",
        8 => "dx.op.textureGather",
        _ => "dx.op.textureGatherCmp",
    };
    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandleFromHeap"),
            (2, "dx.op.annotateHandle"),
            (3, op_name),
            (4, op_name),
            (5, op_name),
            (6, op_name),
            (7, "dx.op.checkAccessFullyMapped"),
            (8, "dx.op.rawBufferStore"),
        ],
    );

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 9
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 10
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 11
    w.end_subblock(4, mcb);
    let (stage_str, wg) = match stage {
        DxbcProgramStage::Pixel => ("ps", None),
        _ => ("cs", Some((10, 11, 11, 11))),
    };
    emit_entry_metadata(&mut w, stage_str, 9, 9, 2, 8, 0, wg);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_heap = 12usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE_FROM_HEAP as i64)],
    );
    let c_op_ann = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_ANNOTATE_HANDLE as i64)],
    );
    let dxop = match variant {
        0 => DXOP_SAMPLE,
        1 => DXOP_SAMPLE_BIAS,
        2 => DXOP_SAMPLE_LEVEL,
        3 => DXOP_SAMPLE_GRAD,
        4 => DXOP_SAMPLE_CMP,
        5 => DXOP_SAMPLE_CMP_LZ,
        6 | 7 => DXOP_TEXTURE_LOAD,
        8 => DXOP_TEXTURE_GATHER,
        _ => DXOP_TEXTURE_GATHER_CMP,
    };
    let c_op_tex = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(dxop as i64)]);
    let c_op_chk = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CHECK_ACCESS_FULLY_MAPPED as i64)],
    );
    let c_op_rbs = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE as i64)],
    );
    let c_i0 = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i2 = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_i4 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_k_tex = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_k_rwtex = 22usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr((2 | DXIL_RP_FLAG_IS_UAV) as i64)],
    );
    let c_k_smp = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(14)]);
    let c_k_rwbab = 24usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr((11 | DXIL_RP_FLAG_IS_UAV) as i64)],
    );
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_b0 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_b1 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_mask_3 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_f05 = 28usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
    let p_tex = 29usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_tex as u64, c_i0 as u64]);
    let p_rwtex = 30usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_rwtex as u64, c_i0 as u64]);
    let p_smp = 31usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_smp as u64, c_i0 as u64]);
    let p_rwbab = 32usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_k_rwbab as u64, c_i0 as u64]);
    w.end_subblock(4, fcb);

    let mut cur = 33usize;
    let h_t_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i0, c_b0, c_b0]);
    let h_t = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[
            c_op_ann,
            h_t_raw,
            if variant == 7 { p_rwtex } else { p_tex },
        ],
    );
    let h_s_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i1, c_b1, c_b0]);
    let h_s = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_s_raw, p_smp]);
    let h_out_raw = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i2, c_b0, c_b0]);
    let h_out = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, h_out_raw, p_rwbab]);
    let res = match variant {
        3 => emit_call(
            &mut w,
            &mut cur,
            true,
            4,
            &[
                c_op_tex, h_t, h_s, c_f05, c_f05, c_f05, c_f05, c_i0, c_i0, c_i0, c_f05, c_f05,
                c_f05, c_f05, c_f05, c_f05, c_f05,
            ],
        ),
        6 | 7 => emit_call(
            &mut w,
            &mut cur,
            true,
            5,
            &[c_op_tex, h_t, c_i0, c_i0, c_i0, c_i0, c_i0, c_i0, c_i0],
        ),
        8 | 9 => emit_call(
            &mut w,
            &mut cur,
            true,
            6,
            &[
                c_op_tex, h_t, h_s, c_f05, c_f05, c_f05, c_f05, c_i0, c_i0, c_i0, c_f05,
            ],
        ),
        _ => emit_call(
            &mut w,
            &mut cur,
            true,
            3,
            &[
                c_op_tex, h_t, h_s, c_f05, c_f05, c_f05, c_f05, c_i0, c_i0, c_i0, c_f05,
            ],
        ),
    };
    let tex_x = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, res), 0]);
    cur += 1;
    let status = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, res), 4]);
    cur += 1;
    let resident = emit_call(&mut w, &mut cur, true, 7, &[c_op_chk, status]);
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        8,
        &[
            c_op_rbs, h_out, c_i0, c_i0, tex_x, resident, c_f05, c_f05, c_mask_3, c_i4,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    wrap_dxbc(w.finish(), stage, 6, 6)
}

#[test]
fn entry389_sm66_sparse_residency_all_image_ops_and_check_access() {
    let cases = [
        (
            0,
            DxbcProgramStage::Pixel,
            OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD,
        ),
        (
            1,
            DxbcProgramStage::Pixel,
            OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD,
        ),
        (
            2,
            DxbcProgramStage::Compute,
            OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
        ),
        (
            3,
            DxbcProgramStage::Pixel,
            OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
        ),
        (
            4,
            DxbcProgramStage::Pixel,
            OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD,
        ),
        (
            5,
            DxbcProgramStage::Compute,
            OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD,
        ),
        (6, DxbcProgramStage::Compute, OP_IMAGE_SPARSE_FETCH),
        (7, DxbcProgramStage::Compute, OP_IMAGE_SPARSE_READ),
        (8, DxbcProgramStage::Compute, OP_IMAGE_SPARSE_GATHER),
        (9, DxbcProgramStage::Compute, OP_IMAGE_SPARSE_DREF_GATHER),
    ];
    for (variant, stage, expected_op) in cases {
        let spv = validate_opt_idempotent(
            &build_sparse_residency_dxbc(variant, stage),
            stage,
            &format!("sparse_variant_{variant}"),
        );
        assert!(has_cap(&spv, CAP_SPARSE_RESIDENCY), "variant {variant}");
        assert!(
            has_op(&spv, expected_op),
            "variant {variant} op {expected_op}"
        );
        assert!(
            has_op(&spv, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "variant {variant}"
        );
    }
}

// ============================================================================
// 5. Quad (122, 123, 222) & WaveMultiPrefix (166, 167) incl. 64-bit i64 parity
// ============================================================================
fn build_quad_and_wave_multi_prefix_dxbc(op_kind: u32, use_i64: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[11]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 3: i64
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 5: f16
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: main
    let mp_ty = if use_i64 { 3 } else { 2 };
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, mp_ty, 2, mp_ty, 2, 2, 2, 2, 2]); // 7: waveMultiPrefixOp
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 4, 2, 2, 2, 2]); // 8: waveMultiPrefixBitCount
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 2]); // 9: quadReadLaneAt / quadOp
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 4, 2]); // 10: quadVote
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1: waveMultiPrefixOp
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: waveMultiPrefixBitCount
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3: quadReadLaneAt
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 4: quadOp
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 5: quadVote
    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.waveMultiPrefixOp"),
            (2, "dx.op.waveMultiPrefixBitCount"),
            (3, "dx.op.quadReadLaneAt"),
            (4, "dx.op.quadOp"),
            (5, "dx.op.quadVote"),
        ],
    );

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 7 (SM 6.7)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9
    w.end_subblock(4, mcb);
    emit_entry_metadata(&mut w, "cs", 6, 7, 2, 6, 0, Some((8, 9, 9, 9)));

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_mp = 10usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_WAVE_MULTI_PREFIX_OP as i64)],
    );
    let c_op_mpbc = 11usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_WAVE_MULTI_PREFIX_BIT_COUNT as i64)],
    );
    let c_op_qr = 12usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_QUAD_READ_LANE_AT as i64)],
    );
    let c_op_qo = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_QUAD_OP as i64)],
    );
    let c_op_qv = 14usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_QUAD_VOTE as i64)],
    );
    let c_i0 = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_mask = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xFFFF_u32 as i64)]);
    let c_kind = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(op_kind))],
    );
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_i64_v = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x1_0000_0003)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_b1 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.end_subblock(4, fcb);

    let mut cur = 21usize;
    let val = if use_i64 { c_i64_v } else { c_i1 };
    let _ = emit_call(
        &mut w,
        &mut cur,
        true,
        1,
        &[c_op_mp, val, c_mask, c_i0, c_i0, c_i0, c_kind],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_mpbc, c_b1, c_mask, c_i0, c_i0, c_i0],
    );
    let _ = emit_call(&mut w, &mut cur, true, 3, &[c_op_qr, c_i1, c_i0]);
    let _ = emit_call(&mut w, &mut cur, true, 4, &[c_op_qo, c_i1, c_i1]);
    let _ = emit_call(&mut w, &mut cur, true, 5, &[c_op_qv, c_b1, c_i1]);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    wrap_dxbc(w.finish(), DxbcProgramStage::Compute, 6, 7)
}

#[test]
fn entry389_sm67_quad_and_wave_multi_prefix_i64_parity() {
    for op_kind in 0u32..=4 {
        let spv32 = validate_opt_idempotent(
            &build_quad_and_wave_multi_prefix_dxbc(op_kind, false),
            DxbcProgramStage::Compute,
            &format!("wave_mp_u32_kind_{op_kind}"),
        );
        assert!(has_cap(&spv32, CAP_GROUP_NON_UNIFORM_QUAD));
        assert!(has_op(&spv32, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
        assert!(has_op(&spv32, OP_GROUP_NON_UNIFORM_QUAD_SWAP));
        assert!(!has_cap(&spv32, CAP_INT64));

        let spv64 = validate_opt_idempotent(
            &build_quad_and_wave_multi_prefix_dxbc(op_kind, true),
            DxbcProgramStage::Compute,
            &format!("wave_mp_i64_kind_{op_kind}"),
        );
        assert!(
            has_cap(&spv64, CAP_INT64),
            "64-bit waveMultiPrefixOp kind {op_kind} must preserve 64-bit type"
        );
        let has_i64_type = spirv_insts(&spv64)
            .iter()
            .any(|(op, ops)| *op == OP_TYPE_INT && ops.get(1) == Some(&64));
        assert!(has_i64_type);
        assert!(has_op(&spv64, OP_GROUP_NON_UNIFORM_SHUFFLE));
    }

    // Invalid waveMultiPrefixOp kind (> 4) must be rejected cleanly.
    let bad = compile_dxil_to_spirv(
        &build_quad_and_wave_multi_prefix_dxbc(9, false),
        "bad_wave_mp_kind",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    );
    assert!(bad.is_err());
}

// ============================================================================
// 6. Mesh/Amplification & DXR stage-safety guards
// ============================================================================
fn build_stage_misuse_dxbc(dxop: u64, name: &str) -> Vec<u8> {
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
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 0]); // 4: i32*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 4]); // 6: void-ish
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 1, 2, 4]); // 7: reportHit
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    let fn_ty = if dxop == DXOP_REPORT_HIT { 7 } else { 6 };
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fn_ty, 0, 1, 0]); // 1: target op
    emit_vst(&mut w, &[(0, "main"), (1, name)]);

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 4
    w.end_subblock(4, mcb);
    emit_entry_metadata(&mut w, "cs", 2, 2, 2, 5, 0, Some((3, 4, 4, 4)));

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op = 5usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(dxop as i64)]);
    let c_i1 = 6usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_f1 = 7usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_null = 8usize;
    w.write_unabbrev(4, CST_CODE_NULL, &[]);
    w.end_subblock(4, fcb);

    let mut cur = 9usize;
    match dxop {
        DXOP_SET_MESH_OUTPUT_COUNTS => {
            emit_call(&mut w, &mut cur, false, 1, &[c_op, c_i1, c_i1]);
        }
        DXOP_DISPATCH_MESH => {
            emit_call(
                &mut w,
                &mut cur,
                false,
                1,
                &[c_op, c_i1, c_i1, c_i1, c_null],
            );
        }
        DXOP_REPORT_HIT => {
            emit_call(&mut w, &mut cur, true, 1, &[c_op, c_f1, c_i1, c_null]);
        }
        DXOP_CALL_SHADER => {
            emit_call(&mut w, &mut cur, false, 1, &[c_op, c_i1, c_null]);
        }
        _ => {}
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    wrap_dxbc(w.finish(), DxbcProgramStage::Compute, 6, 6)
}

#[test]
fn entry389_mesh_amp_dxr_stage_misuse_rejected_cleanly() {
    for (op, name) in [
        (DXOP_SET_MESH_OUTPUT_COUNTS, "dx.op.setMeshOutputCounts"),
        (DXOP_DISPATCH_MESH, "dx.op.dispatchMesh"),
        (DXOP_REPORT_HIT, "dx.op.reportHit"),
        (DXOP_CALL_SHADER, "dx.op.callShader"),
    ] {
        let res = compile_dxil_to_spirv(
            &build_stage_misuse_dxbc(op, name),
            name,
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        );
        assert!(res.is_err(), "{name} inside Compute must return Err");
    }

    // Verify the valid M10 DXR library still compiles every entry point cleanly.
    let lib_dxbc = al_shader::build_m10_dxil_raytracing_lib_dxbc();
    let entries = inspect_dxil_library_entries(&lib_dxbc).expect("inspect RT lib");
    assert!(!entries.is_empty());
    let empty_local_cbv = std::collections::BTreeMap::new();
    for entry in &entries {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &lib_dxbc,
            &entry.export_name,
            &empty_local_cbv,
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .unwrap_or_else(|e| panic!("entry {} failed: {e}", entry.export_name));
        let words = &compiled.spirv.words;
        validate_spirv(words)
            .unwrap_or_else(|e| panic!("entry {} pre-opt invalid: {e}", entry.export_name));
        let (opt1, _) = optimize_spirv_with_stats(words.clone())
            .unwrap_or_else(|e| panic!("entry {} opt1 failed: {e}", entry.export_name));
        validate_spirv(&opt1)
            .unwrap_or_else(|e| panic!("entry {} post-opt invalid: {e}", entry.export_name));
        let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
            .unwrap_or_else(|e| panic!("entry {} opt2 failed: {e}", entry.export_name));
        assert_eq!(opt1, opt2, "entry {} opt not idempotent", entry.export_name);
    }

    // Also confirm ray query / mesh / amp / trace / report / call opcodes are referenced.
    let _ = (
        DXOP_ALLOCATE_RAY_QUERY,
        DXOP_RAY_QUERY_TRACE_RAY_INLINE,
        DXOP_RAY_QUERY_PROCEED,
        DXOP_TRACE_RAY,
        DXOP_CREATE_HANDLE,
        OP_EMIT_MESH_TASKS_EXT,
        OP_SET_MESH_OUTPUTS_EXT,
        OP_REPORT_INTERSECTION_KHR,
        OP_EXECUTE_CALLABLE_KHR,
        OP_TRACE_RAY_KHR,
        FUNC_CODE_INST_ALLOCA,
    );
}

// ============================================================================
// 7. 2,640 deterministic adversarial DXIL bitcode fuzz cases (zero panics)
// ============================================================================
#[test]
fn entry389_adversarial_dxil_sm66_sm67_fuzz_2640() {
    let mut rng = Rng(0xE389_5366_5367_A11Eu64);

    // Seed valid SM 6.6 / 6.7 / DX12U containers.
    let seeds: Vec<(DxbcProgramStage, Vec<u8>)> = vec![
        (
            DxbcProgramStage::Compute,
            build_sm66_heap_and_binding_dxbc(false, false),
        ),
        (
            DxbcProgramStage::Compute,
            build_sm66_heap_and_binding_dxbc(true, false),
        ),
        (DxbcProgramStage::Compute, build_atomic_dxbc(false)),
        (DxbcProgramStage::Compute, build_atomic_dxbc(true)),
        (DxbcProgramStage::Compute, build_dp4a_dxbc(false)),
        (DxbcProgramStage::Compute, build_dp4a_dxbc(true)),
        (
            DxbcProgramStage::Pixel,
            build_sparse_residency_dxbc(0, DxbcProgramStage::Pixel),
        ),
        (
            DxbcProgramStage::Pixel,
            build_sparse_residency_dxbc(1, DxbcProgramStage::Pixel),
        ),
        (
            DxbcProgramStage::Compute,
            build_sparse_residency_dxbc(2, DxbcProgramStage::Compute),
        ),
        (
            DxbcProgramStage::Pixel,
            build_sparse_residency_dxbc(3, DxbcProgramStage::Pixel),
        ),
        (
            DxbcProgramStage::Pixel,
            build_sparse_residency_dxbc(4, DxbcProgramStage::Pixel),
        ),
        (
            DxbcProgramStage::Compute,
            build_sparse_residency_dxbc(5, DxbcProgramStage::Compute),
        ),
        (
            DxbcProgramStage::Compute,
            build_sparse_residency_dxbc(6, DxbcProgramStage::Compute),
        ),
        (
            DxbcProgramStage::Compute,
            build_sparse_residency_dxbc(7, DxbcProgramStage::Compute),
        ),
        (
            DxbcProgramStage::Compute,
            build_sparse_residency_dxbc(8, DxbcProgramStage::Compute),
        ),
        (
            DxbcProgramStage::Compute,
            build_sparse_residency_dxbc(9, DxbcProgramStage::Compute),
        ),
        (
            DxbcProgramStage::Compute,
            build_quad_and_wave_multi_prefix_dxbc(0, false),
        ),
        (
            DxbcProgramStage::Compute,
            build_quad_and_wave_multi_prefix_dxbc(1, true),
        ),
        (
            DxbcProgramStage::Compute,
            build_quad_and_wave_multi_prefix_dxbc(2, true),
        ),
        (
            DxbcProgramStage::Compute,
            build_quad_and_wave_multi_prefix_dxbc(3, true),
        ),
        (
            DxbcProgramStage::Compute,
            build_quad_and_wave_multi_prefix_dxbc(4, true),
        ),
        (
            DxbcProgramStage::Compute,
            al_shader::build_m8_dxil_compute_dxbc(),
        ),
    ];

    // Part A: 660 valid container stress checks (pre-opt, post-opt, double-opt idempotence).
    for i in 0..660usize {
        let (_stage, ref dxbc) = seeds[i % seeds.len()];
        let target = if i % 2 == 0 {
            WaveTarget::Wave32
        } else {
            WaveTarget::Wave64
        };
        let (compiled, _) =
            compile_dxil_to_spirv(dxbc, "fuzz_valid", target, None, (0, 0, 0), None)
                .unwrap_or_else(|e| panic!("valid fuzz case {i} failed: {e}"));
        let words = &compiled.spirv.words;
        validate_spirv(words).unwrap_or_else(|e| panic!("valid fuzz case {i} pre-opt: {e}"));
        let (opt1, _) = optimize_spirv_with_stats(words.clone())
            .unwrap_or_else(|e| panic!("valid fuzz case {i} opt1: {e}"));
        validate_spirv(&opt1).unwrap_or_else(|e| panic!("valid fuzz case {i} post-opt: {e}"));
        let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
            .unwrap_or_else(|e| panic!("valid fuzz case {i} opt2: {e}"));
        assert_eq!(opt1, opt2, "valid fuzz case {i} not idempotent");
    }

    // Part B: 1,980 mutated / truncated / corrupt / random bitcode streams (must never panic).
    let stage_choices = [
        DxbcProgramStage::Vertex,
        DxbcProgramStage::Pixel,
        DxbcProgramStage::Compute,
        DxbcProgramStage::Geometry,
        DxbcProgramStage::Hull,
        DxbcProgramStage::Domain,
    ];
    let mut panic_count = 0usize;
    let mut ok_count = 0usize;
    for i in 0..1980usize {
        let mode = i % 4;
        let stage = stage_choices[rng.range(stage_choices.len())];
        let payload = match mode {
            0 => {
                // Single or multi-byte mutations of valid DXBC container.
                let (_, ref base) = seeds[rng.range(seeds.len())];
                let mut mutated = base.clone();
                let flips = 1 + rng.range(6);
                for _ in 0..flips {
                    let pos = rng.range(mutated.len());
                    mutated[pos] ^= 1u8 << (rng.range(8));
                }
                mutated
            }
            1 => {
                // Truncated valid DXBC container at arbitrary offset.
                let (_, ref base) = seeds[rng.range(seeds.len())];
                let cut = rng.range(base.len());
                base[..cut].to_vec()
            }
            2 => {
                // Valid DXIL container wrapper around random corrupt bitcode bytes.
                let len = rng.range(256);
                let mut bc = vec![0u8; len];
                for b in &mut bc {
                    *b = (rng.next() & 0xFF) as u8;
                }
                if bc.len() >= 4 {
                    bc[0..4].copy_from_slice(&[0x42, 0x43, 0xC0, 0xDE]);
                }
                wrap_dxbc(bc, stage, 6, 6)
            }
            _ => {
                // Pure random bytes.
                let len = rng.range(192);
                let mut raw = vec![0u8; len];
                for b in &mut raw {
                    *b = (rng.next() & 0xFF) as u8;
                }
                raw
            }
        };

        let result = std::panic::catch_unwind(|| {
            compile_dxil_to_spirv(
                &payload,
                "fuzz_corrupt",
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            )
        });
        match result {
            Err(_) => panic_count += 1,
            Ok(Ok((compiled, _))) => {
                ok_count += 1;
                validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
                    panic!("mutated fuzz case {i} (mode {mode}) returned invalid SPIR-V: {e}")
                });
            }
            Ok(Err(_)) => {}
        }
    }
    assert_eq!(panic_count, 0, "adversarial DXIL fuzz triggered panics");
    let _ = ok_count;
}
