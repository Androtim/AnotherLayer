#![forbid(unsafe_code)]

use al_shader::{
    build_dxbc_container, build_m10_dxil_raytracing_lib_dxbc, build_m8_3d_pixel_dxbc,
    build_m8_3d_vertex_dxbc, build_m8_compute_mad_dxbc, build_m8_dxil_compute_dxbc,
    build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc, compile_dxbc_to_spirv,
    compile_dxil_to_spirv, encode_dxbc_rdef_chunk, encode_dxbc_signature_chunk,
    extract_dxil_spirv_bindings_and_wg, inspect_dxil_library_entries, lower_dxbc_to_spirv,
    lower_dxil_container_to_spirv, parse_dxbc_container, parse_rdat_subobjects_payload,
    parse_sm5_program, validate_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcProgramStage,
    WaveTarget,
};

// LLVM 3.7 bitcode constants matching al-shader::dxil.
const DEFINE_ABBREV: u64 = 2;
const UNABBREV_RECORD: u64 = 3;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_GLOBALVAR: u32 = 7;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;

const METADATA_STRING: u32 = 1;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 5;
const METADATA_NAMED_NODE: u32 = 6;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;

// Maximum valid SPIR-V output size cap enforced by our deterministic fuzz harnesses.
const MAX_FUZZ_SPIRV_WORDS: usize = 4 * 1024 * 1024;

#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn mutate(&mut self, seed_buf: &[u8]) -> Vec<u8> {
        if seed_buf.is_empty() {
            return Vec::new();
        }
        let mut out = seed_buf.to_vec();
        match self.next_usize(7) {
            0 => {
                let flips = 1 + self.next_usize(8);
                for _ in 0..flips {
                    let idx = self.next_usize(out.len());
                    out[idx] ^= 1u8 << self.next_usize(8);
                }
            }
            1 => {
                let start = self.next_usize(out.len());
                let len = 1 + self.next_usize(32.min(out.len() - start));
                for b in &mut out[start..start + len] {
                    *b = self.next_u64() as u8;
                }
            }
            2 => {
                let poisons = [0xFFFF_FFFFu32, 0x8000_0000u32, 0x7FFF_FFFFu32, 0u32, 16];
                if out.len() >= 4 {
                    let count = 1 + self.next_usize(4);
                    for _ in 0..count {
                        let off = self.next_usize((out.len() - 4) / 4 + 1) * 4;
                        let v = poisons[self.next_usize(poisons.len())];
                        out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            3 => {
                let new_len = self.next_usize(out.len());
                out.truncate(new_len);
            }
            4 => {
                if out.len() >= 8 {
                    let src = self.next_usize(out.len() - 4);
                    let dst = self.next_usize(out.len() - 4);
                    let span = 1 + self.next_usize((out.len() - src.max(dst)).min(24));
                    let tmp = out[src..src + span].to_vec();
                    out[dst..dst + span].copy_from_slice(&tmp);
                }
            }
            5 => {
                let extra = 1 + self.next_usize(64);
                for _ in 0..extra {
                    out.push(self.next_u64() as u8);
                }
            }
            _ => {
                if out.len() >= 4 {
                    let off = self.next_usize(out.len() - 3);
                    out[off..off + 4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                }
                let idx = self.next_usize(out.len());
                out[idx] ^= 0xFF;
            }
        }
        out
    }

    fn random_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let chunk = self.next_u64().to_le_bytes();
            let take = (len - out.len()).min(8);
            out.extend_from_slice(&chunk[..take]);
        }
        out
    }
}

fn finish_bc(mut w: BitcodeWriter) -> Vec<u8> {
    w.align_32();
    let bytes = w.finish();
    debug_assert_eq!(bytes.len() % 4, 0);
    bytes
}

fn build_sm5_words(stage_ver: u32, body: &[u32]) -> Vec<u8> {
    let mut words = Vec::with_capacity(2 + body.len());
    words.push(stage_ver);
    words.push((2 + body.len()) as u32);
    words.extend_from_slice(body);
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sm5_op(opcode: u32, len: u32) -> u32 {
    (len << 24) | (opcode & 0x7FF)
}

fn build_rdat_bytes(parts: &[(u32, &[u8])]) -> Vec<u8> {
    let header_len = 8 + parts.len() * 4;
    let mut out = vec![0u8; header_len];
    out[0..4].copy_from_slice(&0x10u32.to_le_bytes());
    out[4..8].copy_from_slice(&(parts.len() as u32).to_le_bytes());
    for (i, &(ptype, data)) in parts.iter().enumerate() {
        let off = out.len() as u32;
        out[8 + i * 4..12 + i * 4].copy_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&ptype.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn build_nested_blocks_bc(depth: usize) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mut stack = Vec::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 3);
    stack.push((3u32, m));
    for _ in 0..depth {
        let pos = w.enter_subblock(3, 19, 3);
        stack.push((3u32, pos));
    }
    while let Some((abw, pos)) = stack.pop() {
        w.end_subblock(abw, pos);
    }
    finish_bc(w)
}

fn build_zero_bit_array_bc(use_fixed_zero: bool, array_len: u64, repeat: usize) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 3);
    // DEFINE_ABBREV: 3 ops -> Literal(99), Array, (Fixed(0) or Literal(42))
    w.write_bits(DEFINE_ABBREV, 3);
    w.write_vbr(3, 5);
    w.write_bits(1, 1);
    w.write_vbr(99, 8);
    w.write_bits(0, 1);
    w.write_bits(3, 3); // Array
    if use_fixed_zero {
        w.write_bits(0, 1);
        w.write_bits(1, 3); // Fixed
        w.write_vbr(0, 5); // width 0
    } else {
        w.write_bits(1, 1);
        w.write_vbr(42, 8); // Literal(42)
    }
    for _ in 0..repeat {
        w.write_bits(4, 3); // abbrev id 4
        w.write_vbr(array_len, 6);
    }
    w.end_subblock(3, m);
    finish_bc(w)
}

fn build_cyclic_and_bad_forward_ref_bc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 3);
    w.write_unabbrev(3, MODULE_CODE_VERSION, &[1]);

    // Types block with invalid forward/out-of-range references.
    let tb = w.enter_subblock(3, TYPE_BLOCK_ID_NEW, 3);
    w.write_unabbrev(3, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(3, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(3, TYPE_CODE_POINTER, &[9999, 0]); // 2: ptr to missing type 9999
    w.write_unabbrev(3, TYPE_CODE_FUNCTION, &[0, 0, 8888]); // 3: fn with missing param type 8888
    w.end_subblock(3, tb);

    // Module function definition (void ()).
    w.write_unabbrev(3, MODULE_CODE_FUNCTION, &[3, 0, 0, 0]);

    // Metadata block containing self-referential cycle `!0 = !{!0}` and missing `!9999`.
    let mb = w.enter_subblock(3, METADATA_BLOCK_ID, 3);
    w.write_unabbrev(3, METADATA_NODE, &[1, 10_000]); // node 0 -> [node 0, node 9999]
    w.write_unabbrev(3, METADATA_STRING, &[b'v' as u64, b's' as u64]); // node 1: "vs"
    w.write_unabbrev(3, METADATA_NAME, &[b'd' as u64, b'x' as u64]);
    w.write_unabbrev(3, METADATA_NAMED_NODE, &[0, 9999]);
    w.end_subblock(3, mb);

    // Constants block with out-of-range type reference.
    let cb = w.enter_subblock(3, CONSTANTS_BLOCK_ID, 3);
    w.write_unabbrev(3, CST_CODE_SETTYPE, &[7777]);
    w.write_unabbrev(3, CST_CODE_INTEGER, &[2]);
    w.end_subblock(3, cb);

    // Function block returning cleanly.
    let fb = w.enter_subblock(3, FUNCTION_BLOCK_ID, 3);
    w.write_unabbrev(3, FUNC_CODE_DECLAREBLOCKS, &[1]);
    w.write_unabbrev(3, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(3, fb);

    w.end_subblock(3, m);
    finish_bc(w)
}

fn build_bad_blob_bc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 3);
    // DEFINE_ABBREV: Literal(50), Blob
    w.write_bits(DEFINE_ABBREV, 3);
    w.write_vbr(2, 5);
    w.write_bits(1, 1);
    w.write_vbr(50, 8);
    w.write_bits(0, 1);
    w.write_bits(5, 3); // Blob
                        // Emit record claiming a huge blob length past block end.
    w.write_bits(4, 3);
    w.write_vbr(0xFFFF_FFFF, 6);
    w.align_32();
    w.end_subblock(3, m);
    finish_bc(w)
}

fn build_unterminated_vbr_bc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 3);
    w.write_bits(UNABBREV_RECORD, 3);
    // 20 continuation VBR6 chunks (all have continuation bit 0x20 set).
    for _ in 0..20 {
        w.write_bits(0x3F, 6);
    }
    w.end_subblock(3, m);
    finish_bc(w)
}

fn build_bad_abbrev_def_bc(num_ops: u64, trailing_invalid: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 3);
    w.write_bits(DEFINE_ABBREV, 3);
    w.write_vbr(num_ops, 5);
    if trailing_invalid {
        // Blob before last operand (invalid).
        w.write_bits(0, 1);
        w.write_bits(5, 3); // Blob
        w.write_bits(1, 1);
        w.write_vbr(1, 8);
    }
    w.end_subblock(3, m);
    finish_bc(w)
}

// ---- Targeted Edge-Case Unit Tests: DXBC / RDEF / RDAT / SM5 ----

#[test]
fn dxbc_rejects_aliased_chunk_amplification() {
    // One 1 MiB chunk payload referenced by 40 chunk table entries = 40 MiB (> 32 MiB cap).
    let big_payload = vec![0u8; 1024 * 1024];
    let chunk_count = 40usize;
    let table_end = 32 + chunk_count * 4;
    let chunk_off = table_end as u32;
    let total_size = table_end + 8 + big_payload.len();
    let mut raw = vec![0u8; total_size];
    raw[0..4].copy_from_slice(b"DXBC");
    raw[24..28].copy_from_slice(&(total_size as u32).to_le_bytes());
    raw[28..32].copy_from_slice(&(chunk_count as u32).to_le_bytes());
    for i in 0..chunk_count {
        raw[32 + i * 4..36 + i * 4].copy_from_slice(&chunk_off.to_le_bytes());
    }
    raw[table_end..table_end + 4].copy_from_slice(b"XXXX");
    raw[table_end + 4..table_end + 8].copy_from_slice(&(big_payload.len() as u32).to_le_bytes());
    raw[table_end + 8..].copy_from_slice(&big_payload);

    assert!(parse_dxbc_container(&raw).is_err());
}

#[test]
fn dxbc_rejects_oversized_sig_element_count() {
    let elem_count = 1025u32;
    let mut sig = vec![0u8; 8 + elem_count as usize * 24 + 4];
    sig[0..4].copy_from_slice(&elem_count.to_le_bytes());
    sig[4..8].copy_from_slice(&8u32.to_le_bytes());
    let container = build_dxbc_container(&[(b"ISGN", &sig)]);
    assert!(parse_dxbc_container(&container).is_err());
}

#[test]
fn dxbc_rejects_rdef_entry_and_string_amplification() {
    // 1. Entry count > 8192 rejected.
    let cb_count = 8193u32;
    let mut rdef_many = vec![0u8; 28 + cb_count as usize * 24 + 4];
    rdef_many[0..4].copy_from_slice(&cb_count.to_le_bytes());
    rdef_many[4..8].copy_from_slice(&28u32.to_le_bytes());
    assert!(parse_dxbc_container(&build_dxbc_container(&[(b"RDEF", &rdef_many)])).is_err());

    // 2. Repeated 4000-byte name string exceeding 4 MiB cumulative string cap.
    let cbs = 1200u32;
    let str_off = 28 + cbs * 24;
    let mut rdef_amp = vec![0u8; str_off as usize + 4001];
    rdef_amp[0..4].copy_from_slice(&cbs.to_le_bytes());
    rdef_amp[4..8].copy_from_slice(&28u32.to_le_bytes());
    for i in 0..cbs {
        let base = 28 + i as usize * 24;
        rdef_amp[base..base + 4].copy_from_slice(&str_off.to_le_bytes());
    }
    for b in &mut rdef_amp[str_off as usize..str_off as usize + 4000] {
        *b = b'A';
    }
    assert!(parse_dxbc_container(&build_dxbc_container(&[(b"RDEF", &rdef_amp)])).is_err());
}

#[test]
fn dxbc_rejects_rdat_duplicate_index_arrays_and_root_sig_amplification() {
    let idx_data = [0u8; 8];
    let dup = build_rdat_bytes(&[(2, &idx_data), (2, &idx_data)]);
    assert!(parse_rdat_subobjects_payload(&dup).is_err());

    // Too many records (> 4096) rejected cleanly.
    let too_many_count = 4097u32;
    let mut table = vec![0u8; 8 + too_many_count as usize * 24];
    table[0..4].copy_from_slice(&too_many_count.to_le_bytes());
    table[4..8].copy_from_slice(&24u32.to_le_bytes());
    let str_buf = b"s\0";
    let rdat_many = build_rdat_bytes(&[(1, str_buf), (6, &table)]);
    assert!(parse_rdat_subobjects_payload(&rdat_many).is_err());

    // Repeated GlobalRootSignature slices exceeding 16 MiB cumulative decoded budget.
    let raw_bytes = vec![0xAAu8; 64 * 1024]; // 64 KiB
    let recs = 300u32; // 300 * 64 KiB = 18.75 MiB > 16 MiB
    let mut amp_table = vec![0u8; 8 + recs as usize * 24];
    amp_table[0..4].copy_from_slice(&recs.to_le_bytes());
    amp_table[4..8].copy_from_slice(&24u32.to_le_bytes());
    for i in 0..recs {
        let base = 8 + i as usize * 24;
        amp_table[base..base + 4].copy_from_slice(&1u32.to_le_bytes()); // GlobalRootSignature
        amp_table[base + 4..base + 8].copy_from_slice(&0u32.to_le_bytes()); // name_off = 0
        amp_table[base + 8..base + 12].copy_from_slice(&0u32.to_le_bytes()); // raw_off = 0
        amp_table[base + 12..base + 16].copy_from_slice(&(raw_bytes.len() as u32).to_le_bytes());
    }
    let rdat_amp = build_rdat_bytes(&[(1, str_buf), (5, &raw_bytes), (6, &amp_table)]);
    assert!(parse_rdat_subobjects_payload(&rdat_amp).is_err());
}

#[test]
fn dxbc_rejects_direct_oversized_sm5_and_rdat_payloads() {
    let oversized = vec![0u8; 16 * 1024 * 1024 + 4];
    assert!(parse_sm5_program(&oversized).is_err());
    assert!(parse_rdat_subobjects_payload(&oversized).is_err());
}

#[test]
fn sm5_rejects_unbalanced_control_flow_and_deep_nesting() {
    let isgn = encode_dxbc_signature_chunk(&[]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_TARGET", 0, 64, 3, 0, 0xF)]);
    let rdef = encode_dxbc_rdef_chunk(&[], &[], 5, "entry713");

    // Unclosed `if` (op 0x1F) with immediate scalar 0 operand.
    let unclosed_if = build_sm5_words(
        0x0000_0050,
        &[sm5_op(0x1F, 3), 0x0000_4001, 0, sm5_op(0x3E, 1)],
    );
    let c1 = build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"RDEF", &rdef),
        (b"SHEX", &unclosed_if),
    ]);
    assert!(compile_dxbc_to_spirv(
        &c1,
        "unclosed_if",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None
    )
    .is_err());

    // Unclosed `loop` (op 0x30).
    let unclosed_loop = build_sm5_words(0x0000_0050, &[sm5_op(0x30, 1), sm5_op(0x3E, 1)]);
    let c2 = build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"RDEF", &rdef),
        (b"SHEX", &unclosed_loop),
    ]);
    assert!(compile_dxbc_to_spirv(
        &c2,
        "unclosed_loop",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None
    )
    .is_err());

    // Unclosed `switch` (op 0x4C).
    let unclosed_switch = build_sm5_words(
        0x0000_0050,
        &[sm5_op(0x4C, 3), 0x0000_4001, 0, sm5_op(0x3E, 1)],
    );
    let c3 = build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"RDEF", &rdef),
        (b"SHEX", &unclosed_switch),
    ]);
    assert!(compile_dxbc_to_spirv(
        &c3,
        "unclosed_switch",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None
    )
    .is_err());

    // Stray `endif` (op 0x15), `else` (op 0x12), `endloop` (op 0x16), `endswitch` (op 0x17).
    for (name, op) in [
        ("stray_endif", 0x15),
        ("stray_else", 0x12),
        ("stray_endloop", 0x16),
        ("stray_endswitch", 0x17),
    ] {
        let shex = build_sm5_words(0x0000_0050, &[sm5_op(op, 1), sm5_op(0x3E, 1)]);
        let c = build_dxbc_container(&[
            (b"ISGN", &isgn),
            (b"OSGN", &osgn),
            (b"RDEF", &rdef),
            (b"SHEX", &shex),
        ]);
        assert!(
            compile_dxbc_to_spirv(&c, name, WaveTarget::Wave32, None, (0, 0, 0), None).is_err(),
            "{name} should fail"
        );
    }

    // 140 nested `if` / `endif` pairs (> MAX_SM5_CF_DEPTH = 128).
    let mut deep_body = Vec::new();
    for _ in 0..140 {
        deep_body.push(sm5_op(0x1F, 3));
        deep_body.push(0x0000_4001);
        deep_body.push(1);
    }
    for _ in 0..140 {
        deep_body.push(sm5_op(0x15, 1));
    }
    deep_body.push(sm5_op(0x3E, 1));
    let deep_shex = build_sm5_words(0x0000_0050, &deep_body);
    let c_deep = build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"RDEF", &rdef),
        (b"SHEX", &deep_shex),
    ]);
    assert!(compile_dxbc_to_spirv(
        &c_deep,
        "deep_cf",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None
    )
    .is_err());
}

#[test]
fn sm5_rejects_oversized_customdata_ext_opcode_temp_and_operand_nesting() {
    // Oversized CUSTOMDATA length.
    let bad_cd = build_sm5_words(0x0000_0050, &[0x0000_0035, 0xFFFF_FFFF, 0]);
    assert!(parse_sm5_program(&bad_cd).is_err());

    // Extended opcode chain running past instruction length.
    let bad_ext = build_sm5_words(0x0000_0050, &[0x8200_0036, 0x8000_0000]);
    assert!(parse_sm5_program(&bad_ext).is_err());

    // 10-deep nested relative operand (> MAX_OPERAND_NESTING = 8).
    let mut nest = vec![sm5_op(0x36, 12)];
    // 4-comp temp operand with index_dim=1, rep=2 (relative)
    nest.resize(1 + 10, 0x0090_0002);
    nest.push(0x0000_4001);
    let nest_shex = build_sm5_words(0x0000_0050, &nest);
    assert!(parse_sm5_program(&nest_shex).is_err());

    // Out-of-range temp register r5000 (> 4096) rejected during lowering.
    let isgn = encode_dxbc_signature_chunk(&[]);
    let osgn = encode_dxbc_signature_chunk(&[]);
    let rdef = encode_dxbc_rdef_chunk(&[], &[], 5, "entry713");
    let bad_temp = build_sm5_words(
        0x0000_0050,
        &[sm5_op(0x36, 5), 0x0010_00F2, 5000, 0x0000_4001, 0],
    );
    let c = build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"RDEF", &rdef),
        (b"SHEX", &bad_temp),
    ]);
    assert!(
        compile_dxbc_to_spirv(&c, "bad_temp", WaveTarget::Wave32, None, (0, 0, 0), None).is_err()
    );
}

// ---- Targeted Edge-Case Unit Tests: DXIL Bitcode & Lowering ----

#[test]
fn dxil_rejects_deeply_nested_subblocks() {
    let bc = build_nested_blocks_bc(20);
    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    let container = build_dxbc_container(&[(b"DXIL", &chunk)]);
    assert!(compile_dxil_to_spirv(
        &container,
        "deep_blocks",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None
    )
    .is_err());
}

#[test]
fn dxil_rejects_zero_bit_abbrev_array_amplification() {
    // 1. Array(Fixed(0)) claiming len = 2000 (> 1024 cap for zero-bit elements).
    let bc_fixed0 = build_zero_bit_array_bc(true, 2000, 1);
    let c1 = build_dxbc_container(&[(
        b"DXIL",
        &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc_fixed0),
    )]);
    assert!(
        compile_dxil_to_spirv(&c1, "fixed0_arr", WaveTarget::Wave32, None, (0, 0, 0), None)
            .is_err()
    );

    // 2. Array(Literal(42)) repeated 5000 * 1024 = 5.12M ops (> MAX_TOTAL_BITCODE_OPS = 4.19M).
    let bc_lit_amp = build_zero_bit_array_bc(false, 1024, 5000);
    let c2 = build_dxbc_container(&[(
        b"DXIL",
        &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc_lit_amp),
    )]);
    assert!(compile_dxil_to_spirv(
        &c2,
        "lit_arr_amp",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None
    )
    .is_err());
}

#[test]
fn dxil_rejects_malformed_vbr6_blob_and_abbrev_defs() {
    for (name, bc) in [
        ("bad_blob", build_bad_blob_bc()),
        ("unterm_vbr", build_unterminated_vbr_bc()),
        ("zero_abbrev_ops", build_bad_abbrev_def_bc(0, false)),
        ("huge_abbrev_ops", build_bad_abbrev_def_bc(300, false)),
        ("blob_not_last", build_bad_abbrev_def_bc(2, true)),
    ] {
        let c = build_dxbc_container(&[(
            b"DXIL",
            &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc),
        )]);
        assert!(
            compile_dxil_to_spirv(&c, name, WaveTarget::Wave32, None, (0, 0, 0), None).is_err(),
            "{name} should fail"
        );
    }
}

#[test]
fn dxil_handles_cyclic_metadata_and_invalid_forward_refs_without_panic() {
    let bc = build_cyclic_and_bad_forward_ref_bc();
    let c = build_dxbc_container(&[(
        b"DXIL",
        &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc),
    )]);
    // Either lowers cleanly to valid SPIR-V or rejects with Err; must never panic or hang.
    if let Ok((compiled, _)) =
        compile_dxil_to_spirv(&c, "cyclic_md", WaveTarget::Wave32, None, (0, 0, 0), None)
    {
        assert!(compiled.spirv.words.len() <= MAX_FUZZ_SPIRV_WORDS);
        validate_spirv(&compiled.spirv.words).expect("lowered SPIR-V must be valid");
    }
}

#[test]
fn dxil_rejects_excessive_blocks_functions_and_globalvar_types() {
    // 1. > 16,384 basic blocks via repeated FUNC_CODE_INST_RET.
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 3);
    let tb = w.enter_subblock(3, TYPE_BLOCK_ID_NEW, 3);
    w.write_unabbrev(3, TYPE_CODE_VOID, &[]);
    w.write_unabbrev(3, TYPE_CODE_FUNCTION, &[0, 0]);
    w.end_subblock(3, tb);
    w.write_unabbrev(3, MODULE_CODE_FUNCTION, &[1, 0, 0, 0]);
    let fb = w.enter_subblock(3, FUNCTION_BLOCK_ID, 3);
    w.write_unabbrev(3, FUNC_CODE_DECLAREBLOCKS, &[1]);
    for _ in 0..16_400 {
        w.write_unabbrev(3, FUNC_CODE_INST_RET, &[]);
    }
    w.end_subblock(3, fb);
    w.end_subblock(3, m);
    let bc_bb = finish_bc(w);
    let c_bb = build_dxbc_container(&[(
        b"DXIL",
        &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc_bb),
    )]);
    assert!(
        compile_dxil_to_spirv(&c_bb, "many_bbs", WaveTarget::Wave32, None, (0, 0, 0), None)
            .is_err()
    );

    // 2. > 1,024 FUNCTION_BLOCK entries.
    let mut wf = BitcodeWriter::new();
    let mf = wf.enter_subblock(2, MODULE_BLOCK_ID, 3);
    let tbf = wf.enter_subblock(3, TYPE_BLOCK_ID_NEW, 3);
    wf.write_unabbrev(3, TYPE_CODE_VOID, &[]);
    wf.write_unabbrev(3, TYPE_CODE_FUNCTION, &[0, 0]);
    wf.end_subblock(3, tbf);
    for _ in 0..1025 {
        wf.write_unabbrev(3, MODULE_CODE_FUNCTION, &[1, 0, 0, 0]);
    }
    for _ in 0..1025 {
        let fb = wf.enter_subblock(3, FUNCTION_BLOCK_ID, 3);
        wf.end_subblock(3, fb);
    }
    wf.end_subblock(3, mf);
    let bc_fn = finish_bc(wf);
    let c_fn = build_dxbc_container(&[(
        b"DXIL",
        &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc_fn),
    )]);
    assert!(
        compile_dxil_to_spirv(&c_fn, "many_fns", WaveTarget::Wave32, None, (0, 0, 0), None)
            .is_err()
    );

    // 3. > 16,384 types via MODULE_CODE_GLOBALVAR with explicit type flag (flags & 2 != 0).
    let mut wt = BitcodeWriter::new();
    let mt = wt.enter_subblock(2, MODULE_BLOCK_ID, 3);
    let tbt = wt.enter_subblock(3, TYPE_BLOCK_ID_NEW, 3);
    wt.write_unabbrev(3, TYPE_CODE_FLOAT, &[]);
    wt.end_subblock(3, tbt);
    for _ in 0..16_400 {
        wt.write_unabbrev(3, MODULE_CODE_GLOBALVAR, &[0, 2, 0]);
    }
    wt.end_subblock(3, mt);
    let bc_ty = finish_bc(wt);
    let c_ty = build_dxbc_container(&[(
        b"DXIL",
        &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc_ty),
    )]);
    assert!(compile_dxil_to_spirv(
        &c_ty,
        "many_gv_types",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None
    )
    .is_err());
}

// ---- Deterministic 1,000-Case Fuzz Harnesses ----

#[test]
fn fuzz_1000_dxbc_sm5_parse_and_lower() {
    let mut rng = SplitMix64::new(0x0713_D8BC_5A50_0001);
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_TARGET", 0, 64, 3, 0, 0xF)]);
    let rdef = encode_dxbc_rdef_chunk(&[], &[], 5, "fuzz713");
    let bad_cf = build_sm5_words(
        0x0000_0050,
        &[sm5_op(0x1F, 3), 0x0000_4001, 1, sm5_op(0x30, 1)],
    );
    let seeds = [
        build_m8_3d_vertex_dxbc(),
        build_m8_3d_pixel_dxbc(),
        build_m8_compute_mad_dxbc(),
        build_dxbc_container(&[
            (b"ISGN", &isgn),
            (b"OSGN", &osgn),
            (b"RDEF", &rdef),
            (b"SHEX", &bad_cf),
        ]),
    ];

    let mut parsed_ok = 0usize;
    let mut lowered_ok = 0usize;

    for case_idx in 0..1000usize {
        let input = match case_idx % 5 {
            0 => rng.random_bytes(256),
            1 => {
                // Crafted malformed DXBC header with boundary chunk counts/sizes.
                let mut h = vec![0u8; 64];
                h[0..4].copy_from_slice(b"DXBC");
                let total = match rng.next_usize(4) {
                    0 => 0u32,
                    1 => 32,
                    2 => 64,
                    _ => 0xFFFF_FFFF,
                };
                let count = match rng.next_usize(4) {
                    0 => 0u32,
                    1 => 1,
                    2 => 65,
                    _ => 0xFFFF_FFFF,
                };
                h[24..28].copy_from_slice(&total.to_le_bytes());
                h[28..32].copy_from_slice(&count.to_le_bytes());
                h[32..36].copy_from_slice(&(rng.next_u64() as u32).to_le_bytes());
                h
            }
            _ => {
                let seed = &seeds[rng.next_usize(seeds.len())];
                rng.mutate(seed)
            }
        };

        let _ = parse_sm5_program(&input);
        let _ = parse_rdat_subobjects_payload(&input);

        if let Ok(container) = parse_dxbc_container(&input) {
            parsed_ok += 1;
            assert!(container.chunks.len() <= 64);
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, "fuzz713", WaveTarget::Wave32, None)
            {
                lowered_ok += 1;
                assert!(lowered.spirv.words.len() <= MAX_FUZZ_SPIRV_WORDS);
                validate_spirv(&lowered.spirv.words).expect("lowered SM5 SPIR-V must be valid");
            }
            if let Ok((compiled, _)) =
                compile_dxbc_to_spirv(&input, "fuzz713", WaveTarget::Wave32, None, (0, 0, 0), None)
            {
                assert!(compiled.spirv.words.len() <= MAX_FUZZ_SPIRV_WORDS);
                validate_spirv(&compiled.spirv.words).expect("compiled SM5 SPIR-V must be valid");
            }
        }
    }

    assert!(parsed_ok > 0, "expected some mutated DXBC inputs to parse");
    let _ = lowered_ok;
}

#[test]
fn fuzz_1000_dxil_bitcode_and_spirv_lower() {
    let mut rng = SplitMix64::new(0x0713_D811_B17C_0002);
    let seeds = [
        build_m8_dxil_vertex_dxbc(),
        build_m8_dxil_pixel_dxbc(),
        build_m8_dxil_compute_dxbc(),
        build_m10_dxil_raytracing_lib_dxbc(),
        build_dxbc_container(&[(
            b"DXIL",
            &wrap_bitcode_as_dxil_chunk(
                DxbcProgramStage::Compute,
                6,
                0,
                &build_cyclic_and_bad_forward_ref_bc(),
            ),
        )]),
    ];
    let crafted_bcs = [
        build_nested_blocks_bc(18),
        build_zero_bit_array_bc(true, 1500, 1),
        build_zero_bit_array_bc(false, 1024, 10),
        build_bad_blob_bc(),
        build_unterminated_vbr_bc(),
        build_bad_abbrev_def_bc(300, false),
        build_bad_abbrev_def_bc(2, true),
    ];

    let mut parsed_ok = 0usize;
    let mut lowered_ok = 0usize;

    for case_idx in 0..1000usize {
        let input = match case_idx % 10 {
            0 => {
                // Mutated adversarial bitcode wrapper.
                let raw_bc = &crafted_bcs[rng.next_usize(crafted_bcs.len())];
                let bc = if case_idx % 20 == 0 {
                    raw_bc.clone()
                } else {
                    rng.mutate(raw_bc)
                };
                let mut padded = bc;
                while padded.len() % 4 != 0 {
                    padded.push(0);
                }
                build_dxbc_container(&[(
                    b"DXIL",
                    &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &padded),
                )])
            }
            1 => {
                // Random garbage wrapped with valid LLVM magic.
                let mut bc = vec![0x42u8, 0x43, 0xC0, 0xDE];
                bc.extend_from_slice(&rng.random_bytes(192));
                while bc.len() % 4 != 0 {
                    bc.push(0);
                }
                build_dxbc_container(&[(
                    b"DXIL",
                    &wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc),
                )])
            }
            _ => {
                let seed = &seeds[rng.next_usize(seeds.len())];
                rng.mutate(seed)
            }
        };

        let _ = inspect_dxil_library_entries(&input);

        if let Ok(container) = parse_dxbc_container(&input) {
            parsed_ok += 1;
            assert!(container.chunks.len() <= 64);
            let _ = extract_dxil_spirv_bindings_and_wg(&container);
            if let Ok(lowered) =
                lower_dxil_container_to_spirv(&container, "fuzz713", WaveTarget::Wave32, None)
            {
                lowered_ok += 1;
                assert!(lowered.spirv.words.len() <= MAX_FUZZ_SPIRV_WORDS);
                validate_spirv(&lowered.spirv.words).expect("lowered DXIL SPIR-V must be valid");
            }
        }
    }

    assert!(parsed_ok > 0, "expected some mutated DXIL inputs to parse");
    let _ = lowered_ok;
}
