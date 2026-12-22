#![forbid(unsafe_code)]

use al_shader::dxbc::{
    build_dxbc_container, build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc,
    build_m8_compute_mad_dxbc, encode_dxbc_rdef_chunk, encode_dxbc_signature_chunk,
    parse_dxbc_container, parse_rdat_subobjects_payload, parse_sm5_program,
    DXIL_LLVM_BITCODE_MAGIC, DXIL_PROGRAM_MAGIC,
};
use al_shader::spirv::{validate_spirv, SPIRV_MAGIC};

// SPIR-V spec constants (unified spec 1.5).
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_F_ADD: u16 = 129;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const SC_UNIFORM: u32 = 2;
const DEC_BLOCK: u32 = 2;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

struct SpvBuilder {
    bound: u32,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new(bound: u32) -> Self {
        Self {
            bound,
            body: Vec::new(),
        }
    }

    fn emit(&mut self, op: u16, operands: &[u32]) {
        let wc = (1 + operands.len()) as u32;
        self.body.push((wc << 16) | u32::from(op));
        self.body.extend_from_slice(operands);
    }

    fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(5 + self.body.len());
        out.push(SPIRV_MAGIC);
        out.push(0x0001_0500);
        out.push(0);
        out.push(self.bound);
        out.push(0);
        out.extend_from_slice(&self.body);
        out
    }
}

fn encode_str(s: &str) -> Vec<u32> {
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

fn build_dxil_payload(size_u32: u32, bc_offset: u32, bc_size: u32, bc_magic: u32) -> Vec<u8> {
    let mut buf = Vec::new();
    // ps_6_0: stage=0, major=6, minor=0
    buf.extend_from_slice(&0x0000_0060u32.to_le_bytes());
    buf.extend_from_slice(&size_u32.to_le_bytes());
    buf.extend_from_slice(&DXIL_PROGRAM_MAGIC.to_le_bytes());
    buf.extend_from_slice(&0x0000_0100u32.to_le_bytes());
    buf.extend_from_slice(&bc_offset.to_le_bytes());
    buf.extend_from_slice(&bc_size.to_le_bytes());
    buf.extend_from_slice(&bc_magic.to_le_bytes());
    buf.extend_from_slice(&[0u8; 16]);
    buf
}

fn build_minimal_shex() -> Vec<u8> {
    // cs_5_0, 3 dwords: header, len, ret
    let words = [0x0005_0050u32, 3u32, 0x0100_003Eu32];
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn build_compute_header(b: &mut SpvBuilder, extra_caps: &[u32]) {
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    for &c in extra_caps {
        b.emit(OP_CAPABILITY, &[c]);
    }
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 2];
    ep.extend(encode_str("main"));
    b.emit(OP_ENTRY_POINT, &ep);
    b.emit(OP_EXECUTION_MODE, &[2, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
}

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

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

    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
}

#[test]
fn dxbc_baseline_containers_still_parse() {
    for bytes in [
        build_m8_3d_vertex_dxbc(),
        build_m8_3d_pixel_dxbc(),
        build_m8_compute_mad_dxbc(),
    ] {
        let parsed = parse_dxbc_container(&bytes).expect("baseline DXBC container must parse");
        assert!(parsed.sm5_program.is_some());
    }
}

#[test]
fn dxbc_rejects_duplicate_singleton_chunks() {
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
    let rdef = encode_dxbc_rdef_chunk(&[], &[], 5, "entry598");
    let shex = build_minimal_shex();
    let dxil = build_dxil_payload(7, 16, 4, DXIL_LLVM_BITCODE_MAGIC);

    assert!(parse_dxbc_container(&build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"ISG1", &isgn),
        (b"SHEX", &shex),
    ]))
    .is_err());

    assert!(parse_dxbc_container(&build_dxbc_container(&[
        (b"OSGN", &osgn),
        (b"OSGN", &osgn),
        (b"SHEX", &shex),
    ]))
    .is_err());

    assert!(parse_dxbc_container(&build_dxbc_container(&[
        (b"RDEF", &rdef),
        (b"RDEF", &rdef),
        (b"SHEX", &shex),
    ]))
    .is_err());

    assert!(parse_dxbc_container(&build_dxbc_container(
        &[(b"SHEX", &shex), (b"SHDR", &shex),]
    ))
    .is_err());

    assert!(parse_dxbc_container(&build_dxbc_container(
        &[(b"DXIL", &dxil), (b"DXIL", &dxil),]
    ))
    .is_err());
}

#[test]
fn dxbc_rejects_rdef_tables_overlapping_header() {
    // 1 constant buffer with cb_offset = 0 (overlaps 28-byte header).
    let mut rdef_cb = vec![0u8; 64];
    rdef_cb[0..4].copy_from_slice(&1u32.to_le_bytes()); // cb_count
    rdef_cb[4..8].copy_from_slice(&0u32.to_le_bytes()); // cb_offset = 0
    let container_cb = build_dxbc_container(&[(b"RDEF", &rdef_cb)]);
    assert!(parse_dxbc_container(&container_cb).is_err());

    // 1 resource binding with rb_offset = 16 (overlaps 28-byte header).
    let mut rdef_rb = vec![0u8; 64];
    rdef_rb[8..12].copy_from_slice(&1u32.to_le_bytes()); // rb_count
    rdef_rb[12..16].copy_from_slice(&16u32.to_le_bytes()); // rb_offset = 16
    let container_rb = build_dxbc_container(&[(b"RDEF", &rdef_rb)]);
    assert!(parse_dxbc_container(&container_rb).is_err());
}

#[test]
fn dxbc_rejects_malformed_dxil_spans() {
    // Valid DXIL header: 24-byte header + 4-byte bitcode magic = 7 dwords.
    let valid = build_dxil_payload(7, 16, 4, DXIL_LLVM_BITCODE_MAGIC);
    let ok = parse_dxbc_container(&build_dxbc_container(&[(b"DXIL", &valid)]))
        .expect("valid DXIL header must parse");
    assert!(ok.dxil_info.is_some());

    // declared_bytes < 24 (size_u32 = 4 -> 16 bytes)
    let too_small = build_dxil_payload(4, 16, 4, DXIL_LLVM_BITCODE_MAGIC);
    assert!(parse_dxbc_container(&build_dxbc_container(&[(b"DXIL", &too_small)])).is_err());

    // bitcode_offset < 16 (overlaps 24-byte header: bc_start = 8 + 8 = 16 < 24)
    let overlap_hdr = build_dxil_payload(7, 8, 4, DXIL_LLVM_BITCODE_MAGIC);
    assert!(parse_dxbc_container(&build_dxbc_container(&[(b"DXIL", &overlap_hdr)])).is_err());

    // bitcode span extends past declared_bytes (size_u32 = 6 -> 24 bytes, bc_end = 28)
    let past_declared = build_dxil_payload(6, 16, 4, DXIL_LLVM_BITCODE_MAGIC);
    assert!(parse_dxbc_container(&build_dxbc_container(&[(b"DXIL", &past_declared)])).is_err());
}

#[test]
fn spirv_phi_predecessor_validation() {
    let build_phi = |phi_incoming_a: u32, phi_incoming_b: u32| {
        let mut b = SpvBuilder::new(30);
        build_compute_header(&mut b, &[]);
        b.emit(OP_TYPE_VOID, &[1]);
        b.emit(OP_TYPE_BOOL, &[3]);
        b.emit(OP_TYPE_FLOAT, &[4, 32]);
        b.emit(OP_TYPE_FUNCTION, &[5, 1]);
        b.emit(OP_CONSTANT_TRUE, &[3, 6]);
        b.emit(OP_CONSTANT, &[4, 7, 1.0f32.to_bits()]);
        b.emit(OP_CONSTANT, &[4, 8, 2.0f32.to_bits()]);
        b.emit(OP_FUNCTION, &[1, 2, 0, 5]);
        b.emit(OP_LABEL, &[10]);
        b.emit(OP_SELECTION_MERGE, &[14, 0]);
        b.emit(OP_BRANCH_CONDITIONAL, &[6, 11, 12]);
        b.emit(OP_LABEL, &[11]);
        b.emit(OP_BRANCH, &[14]);
        b.emit(OP_LABEL, &[12]);
        b.emit(OP_BRANCH, &[14]);
        b.emit(OP_LABEL, &[13]); // unrelated dead block, NOT a predecessor of %14
        b.emit(OP_RETURN, &[]);
        b.emit(OP_LABEL, &[14]);
        b.emit(OP_PHI, &[4, 15, 7, phi_incoming_a, 8, phi_incoming_b]);
        b.emit(OP_RETURN, &[]);
        b.emit(OP_FUNCTION_END, &[]);
        b.finish()
    };

    assert!(validate_spirv(&build_phi(11, 12)).is_ok());
    let err = validate_spirv(&build_phi(11, 13)).expect_err("non-predecessor label must fail");
    assert!(
        err.to_string().contains("non-predecessor"),
        "unexpected error: {err}"
    );
}

#[test]
fn spirv_phi_after_non_phi_and_unclosed_function_rejected() {
    let mut b = SpvBuilder::new(20);
    build_compute_header(&mut b, &[]);
    b.emit(OP_TYPE_VOID, &[1]);
    b.emit(OP_TYPE_FLOAT, &[4, 32]);
    b.emit(OP_TYPE_FUNCTION, &[5, 1]);
    b.emit(OP_CONSTANT, &[4, 7, 1.0f32.to_bits()]);
    b.emit(OP_FUNCTION, &[1, 2, 0, 5]);
    b.emit(OP_LABEL, &[10]);
    b.emit(OP_BRANCH, &[11]);
    b.emit(OP_LABEL, &[11]);
    b.emit(OP_F_ADD, &[4, 12, 7, 7]);
    b.emit(OP_PHI, &[4, 13, 7, 10]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    assert!(validate_spirv(&b.finish()).is_err());

    // Missing OpFunctionEnd.
    let mut unclosed = SpvBuilder::new(20);
    build_compute_header(&mut unclosed, &[]);
    unclosed.emit(OP_TYPE_VOID, &[1]);
    unclosed.emit(OP_TYPE_FUNCTION, &[5, 1]);
    unclosed.emit(OP_FUNCTION, &[1, 2, 0, 5]);
    unclosed.emit(OP_LABEL, &[10]);
    unclosed.emit(OP_RETURN, &[]);
    assert!(validate_spirv(&unclosed.finish()).is_err());

    // Nested OpFunction.
    let mut nested = SpvBuilder::new(20);
    build_compute_header(&mut nested, &[]);
    nested.emit(OP_TYPE_VOID, &[1]);
    nested.emit(OP_TYPE_FUNCTION, &[5, 1]);
    nested.emit(OP_FUNCTION, &[1, 2, 0, 5]);
    nested.emit(OP_FUNCTION, &[1, 6, 0, 5]);
    nested.emit(OP_FUNCTION_END, &[]);
    nested.emit(OP_FUNCTION_END, &[]);
    assert!(validate_spirv(&nested.finish()).is_err());
}

#[test]
fn spirv_duplicate_descriptor_decorations_rejected() {
    let build_ubo = |dup_set: bool, dup_binding: bool| {
        let mut b = SpvBuilder::new(20);
        build_compute_header(&mut b, &[]);
        b.emit(OP_DECORATE, &[7, DEC_BLOCK]);
        b.emit(OP_MEMBER_DECORATE, &[7, 0, DEC_OFFSET, 0]);
        b.emit(OP_DECORATE, &[9, DEC_DESCRIPTOR_SET, 0]);
        if dup_set {
            b.emit(OP_DECORATE, &[9, DEC_DESCRIPTOR_SET, 1]);
        }
        b.emit(OP_DECORATE, &[9, DEC_BINDING, 0]);
        if dup_binding {
            b.emit(OP_DECORATE, &[9, DEC_BINDING, 1]);
        }
        b.emit(OP_TYPE_VOID, &[1]);
        b.emit(OP_TYPE_FLOAT, &[4, 32]);
        b.emit(OP_TYPE_VECTOR, &[6, 4, 4]);
        b.emit(OP_TYPE_STRUCT, &[7, 6]);
        b.emit(OP_TYPE_POINTER, &[8, SC_UNIFORM, 7]);
        b.emit(OP_VARIABLE, &[8, 9, SC_UNIFORM]);
        b.emit(OP_TYPE_FUNCTION, &[5, 1]);
        b.emit(OP_FUNCTION, &[1, 2, 0, 5]);
        b.emit(OP_LABEL, &[10]);
        b.emit(OP_RETURN, &[]);
        b.emit(OP_FUNCTION_END, &[]);
        b.finish()
    };

    assert!(validate_spirv(&build_ubo(false, false)).is_ok());
    assert!(validate_spirv(&build_ubo(true, false)).is_err());
    assert!(validate_spirv(&build_ubo(false, true)).is_err());
}

#[test]
fn spirv_switch_64bit_alignment_and_loop_merge_rules() {
    // 64-bit OpSwitch selector with 2 tail words (misaligned, expected multiple of 3).
    let mut sw = SpvBuilder::new(20);
    build_compute_header(&mut sw, &[CAP_INT64]);
    sw.emit(OP_TYPE_VOID, &[1]);
    sw.emit(OP_TYPE_INT, &[4, 64, 0]);
    sw.emit(OP_TYPE_FUNCTION, &[5, 1]);
    sw.emit(OP_CONSTANT, &[4, 6, 0, 0]);
    sw.emit(OP_FUNCTION, &[1, 2, 0, 5]);
    sw.emit(OP_LABEL, &[10]);
    sw.emit(OP_SELECTION_MERGE, &[12, 0]);
    sw.emit(OP_SWITCH, &[6, 12, 1, 11]); // 2 words instead of 3
    sw.emit(OP_LABEL, &[11]);
    sw.emit(OP_BRANCH, &[12]);
    sw.emit(OP_LABEL, &[12]);
    sw.emit(OP_RETURN, &[]);
    sw.emit(OP_FUNCTION_END, &[]);
    assert!(validate_spirv(&sw.finish()).is_err());

    // OpLoopMerge where merge target == continue target.
    let mut lm = SpvBuilder::new(20);
    build_compute_header(&mut lm, &[]);
    lm.emit(OP_TYPE_VOID, &[1]);
    lm.emit(OP_TYPE_FUNCTION, &[5, 1]);
    lm.emit(OP_FUNCTION, &[1, 2, 0, 5]);
    lm.emit(OP_LABEL, &[10]);
    lm.emit(OP_LOOP_MERGE, &[11, 11, 0]);
    lm.emit(OP_BRANCH, &[11]);
    lm.emit(OP_LABEL, &[11]);
    lm.emit(OP_RETURN, &[]);
    lm.emit(OP_FUNCTION_END, &[]);
    assert!(validate_spirv(&lm.finish()).is_err());

    // OpLoopMerge where merge target == header block.
    let mut lm_hdr = SpvBuilder::new(20);
    build_compute_header(&mut lm_hdr, &[]);
    lm_hdr.emit(OP_TYPE_VOID, &[1]);
    lm_hdr.emit(OP_TYPE_FUNCTION, &[5, 1]);
    lm_hdr.emit(OP_FUNCTION, &[1, 2, 0, 5]);
    lm_hdr.emit(OP_LABEL, &[10]);
    lm_hdr.emit(OP_LOOP_MERGE, &[10, 11, 0]);
    lm_hdr.emit(OP_BRANCH, &[11]);
    lm_hdr.emit(OP_LABEL, &[11]);
    lm_hdr.emit(OP_RETURN, &[]);
    lm_hdr.emit(OP_FUNCTION_END, &[]);
    assert!(validate_spirv(&lm_hdr.finish()).is_err());
}

#[test]
fn fuzz_3000_dxbc_and_spirv_zero_panics() {
    let mut rng = Rng::new(0x0598_D1BC_5B1F_CAFE);

    // 1,500 adversarial DXBC container, SM5, and RDAT inputs.
    let dxbc_seeds = [
        build_m8_3d_vertex_dxbc(),
        build_m8_3d_pixel_dxbc(),
        build_m8_compute_mad_dxbc(),
        build_dxbc_container(&[(
            b"DXIL",
            &build_dxil_payload(7, 16, 4, DXIL_LLVM_BITCODE_MAGIC),
        )]),
    ];
    let sm5_seed = build_minimal_shex();

    for i in 0..1500 {
        let mut buf = if i % 5 == 0 {
            let len = rng.range(256);
            (0..len).map(|_| rng.next_u32() as u8).collect::<Vec<_>>()
        } else {
            dxbc_seeds[rng.range(dxbc_seeds.len())].clone()
        };

        let mut_count = 1 + rng.range(6);
        for _ in 0..mut_count {
            if buf.is_empty() {
                break;
            }
            match rng.range(4) {
                0 => {
                    let pos = rng.range(buf.len());
                    buf[pos] ^= 1u8 << (rng.range(8) as u8);
                }
                1 => {
                    let pos = rng.range(buf.len());
                    buf[pos] = match rng.range(4) {
                        0 => 0x00,
                        1 => 0xFF,
                        2 => 0x7F,
                        _ => rng.next_u32() as u8,
                    };
                }
                2 => {
                    let new_len = rng.range(buf.len() + 1);
                    buf.truncate(new_len);
                }
                _ => {
                    let pos = rng.range(buf.len());
                    let val = if rng.range(2) == 0 {
                        u32::MAX
                    } else {
                        rng.next_u32()
                    };
                    if pos + 4 <= buf.len() {
                        buf[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }

        let _ = parse_dxbc_container(&buf);
        if i % 3 == 0 {
            let mut sm5 = if i % 6 == 0 {
                buf.clone()
            } else {
                sm5_seed.clone()
            };
            if !sm5.is_empty() {
                let pos = rng.range(sm5.len());
                sm5[pos] ^= rng.next_u32() as u8;
            }
            let _ = parse_sm5_program(&sm5);
        }
        if i % 4 == 0 {
            let _ = parse_rdat_subobjects_payload(&buf);
        }
    }

    // 1,500 adversarial SPIR-V word stream inputs.
    let mut spv_seed_phi = SpvBuilder::new(20);
    build_compute_header(&mut spv_seed_phi, &[]);
    spv_seed_phi.emit(OP_TYPE_VOID, &[1]);
    spv_seed_phi.emit(OP_TYPE_BOOL, &[3]);
    spv_seed_phi.emit(OP_TYPE_FLOAT, &[4, 32]);
    spv_seed_phi.emit(OP_TYPE_FUNCTION, &[5, 1]);
    spv_seed_phi.emit(OP_CONSTANT_TRUE, &[3, 6]);
    spv_seed_phi.emit(OP_CONSTANT, &[4, 7, 1.0f32.to_bits()]);
    spv_seed_phi.emit(OP_FUNCTION, &[1, 2, 0, 5]);
    spv_seed_phi.emit(OP_LABEL, &[10]);
    spv_seed_phi.emit(OP_SELECTION_MERGE, &[12, 0]);
    spv_seed_phi.emit(OP_BRANCH_CONDITIONAL, &[6, 11, 12]);
    spv_seed_phi.emit(OP_LABEL, &[11]);
    spv_seed_phi.emit(OP_BRANCH, &[12]);
    spv_seed_phi.emit(OP_LABEL, &[12]);
    spv_seed_phi.emit(OP_PHI, &[4, 13, 7, 10, 7, 11]);
    spv_seed_phi.emit(OP_RETURN, &[]);
    spv_seed_phi.emit(OP_FUNCTION_END, &[]);
    let spv_phi_words = spv_seed_phi.finish();

    let mut spv_seed_sw = SpvBuilder::new(20);
    build_compute_header(&mut spv_seed_sw, &[]);
    spv_seed_sw.emit(OP_TYPE_VOID, &[1]);
    spv_seed_sw.emit(OP_TYPE_INT, &[4, 32, 0]);
    spv_seed_sw.emit(OP_TYPE_FUNCTION, &[5, 1]);
    spv_seed_sw.emit(OP_CONSTANT, &[4, 6, 0]);
    spv_seed_sw.emit(OP_FUNCTION, &[1, 2, 0, 5]);
    spv_seed_sw.emit(OP_LABEL, &[10]);
    spv_seed_sw.emit(OP_SELECTION_MERGE, &[12, 0]);
    spv_seed_sw.emit(OP_SWITCH, &[6, 12, 0, 11]);
    spv_seed_sw.emit(OP_LABEL, &[11]);
    spv_seed_sw.emit(OP_BRANCH, &[12]);
    spv_seed_sw.emit(OP_LABEL, &[12]);
    spv_seed_sw.emit(OP_RETURN, &[]);
    spv_seed_sw.emit(OP_FUNCTION_END, &[]);
    let spv_sw_words = spv_seed_sw.finish();

    let spv_seeds = [&spv_phi_words, &spv_sw_words];
    for i in 0..1500 {
        let mut words = if i % 6 == 0 {
            let len = rng.range(64);
            (0..len).map(|_| rng.next_u32()).collect::<Vec<_>>()
        } else {
            spv_seeds[rng.range(spv_seeds.len())].clone()
        };

        let mut_count = 1 + rng.range(5);
        for _ in 0..mut_count {
            if words.is_empty() {
                break;
            }
            match rng.range(5) {
                0 => {
                    let pos = rng.range(words.len());
                    words[pos] ^= 1u32 << (rng.range(32) as u32);
                }
                1 => {
                    let pos = rng.range(words.len());
                    words[pos] = match rng.range(5) {
                        0 => 0,
                        1 => u32::MAX,
                        2 => 0xFFFF_0000,
                        3 => (rng.range(8) as u32) << 16 | (rng.range(300) as u32),
                        _ => rng.next_u32(),
                    };
                }
                2 => {
                    let new_len = rng.range(words.len() + 1);
                    words.truncate(new_len);
                }
                3 => {
                    let pos = rng.range(words.len());
                    let val = words[pos];
                    words.insert(pos, val);
                }
                _ => {
                    if words.len() > 5 {
                        let a = 5 + rng.range(words.len() - 5);
                        let b = 5 + rng.range(words.len() - 5);
                        words.swap(a, b);
                    }
                }
            }
        }

        let _ = validate_spirv(&words);
    }
}
