//! Entry #340: DXIL SM 6.6/6.7 sparse/tiled texture feedback, append/consume
//! counter buffers (DXIL `bufferUpdateCounter` and SM5 `imm_atomic_alloc`/
//! `imm_atomic_consume`), helper-lane & demote/quad semantics, `spv_opt`
//! `OpCopyObject` propagation / DCE hardening, and 2,800 deterministic fuzz cases.

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    build_dxbc_container, build_m8_dxil_pixel_dxbc, compile_dxbc_to_spirv, compile_dxil_to_spirv,
    compile_hlsl_to_dxbc, spirv_binding_for_uav_counter, validate_spirv, DxbcBindingKind,
    HlslCompileOptions, WaveTarget, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};

// SPIR-V constants for verification and synthetic test modules.
const OP_SOURCE_EXTENSION: u16 = 4;
const OP_SOURCE: u16 = 3;
const OP_NAME: u16 = 5;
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
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_DECORATION_GROUP: u16 = 73;
const OP_GROUP_DECORATE: u16 = 74;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COPY_OBJECT: u16 = 83;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_I_ADD: u16 = 128;
const OP_I_SUB: u16 = 130;
const OP_I_MUL: u16 = 132;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_LABEL: u16 = 248;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SELECTION_MERGE: u16 = 247;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;

const CAP_SHADER: u32 = 1;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_INPUT: u32 = 1;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_NO_CONTRACTION: u32 = 42;
const BUILTIN_HELPER_INVOCATION: u32 = 23;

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
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
    fn mutate_bytes(&mut self, base: &[u8]) -> Vec<u8> {
        if base.is_empty() {
            return Vec::new();
        }
        let mut out = base.to_vec();
        match self.next_usize(5) {
            0 => {
                let flips = 1 + self.next_usize(6);
                for _ in 0..flips {
                    let i = self.next_usize(out.len());
                    out[i] ^= 1u8 << self.next_usize(8);
                }
            }
            1 => {
                let s = self.next_usize(out.len());
                let n = 1 + self.next_usize(12.min(out.len() - s));
                for b in &mut out[s..s + n] {
                    *b = self.next_u64() as u8;
                }
            }
            2 => out.truncate(self.next_usize(out.len())),
            3 => {
                for _ in 0..(1 + self.next_usize(16)) {
                    out.push(self.next_u64() as u8);
                }
            }
            _ => {
                let a = self.next_usize(out.len());
                let b = self.next_usize(out.len());
                out.swap(a, b);
            }
        }
        out
    }
}

fn encode_spv_str(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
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

fn has_cap(insts: &[(u16, Vec<u32>)], cap: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_ext(insts: &[(u16, Vec<u32>)], name: &str) -> bool {
    let want = encode_spv_str(name);
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXTENSION && ops == &want)
}

fn count_op(insts: &[(u16, Vec<u32>)], target: u16) -> usize {
    insts.iter().filter(|(op, _)| *op == target).count()
}

struct SpvBuilder {
    next_id: u32,
    version: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    ext_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    debug: Vec<u32>,
    decorations: Vec<u32>,
    types_globals: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new(version: u32) -> Self {
        Self {
            next_id: 1,
            version,
            caps: Vec::new(),
            exts: Vec::new(),
            ext_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            debug: Vec::new(),
            decorations: Vec::new(),
            types_globals: Vec::new(),
            body: Vec::new(),
        }
    }
    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
    fn push(dst: &mut Vec<u32>, op: u16, ops: &[u32]) {
        dst.push(((ops.len() as u32 + 1) << 16) | u32::from(op));
        dst.extend_from_slice(ops);
    }
    fn finish(self) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, self.version, 0x414C_3334, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.exts);
        out.extend_from_slice(&self.ext_imports);
        out.extend_from_slice(&self.memory_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.debug);
        out.extend_from_slice(&self.decorations);
        out.extend_from_slice(&self.types_globals);
        out.extend_from_slice(&self.body);
        out
    }
}

// ---- Minimal LLVM 3.7 Bitcode Writer for DXIL SM 6.6/6.7 synthetic shaders ----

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
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_UNDEF: u32 = 2;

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

struct BitcodeWriter {
    bits: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
}

impl BitcodeWriter {
    fn new() -> Self {
        let mut w = Self {
            bits: Vec::new(),
            cur_byte: 0,
            cur_bits: 0,
        };
        for &b in b"BC\xc0\xde" {
            w.write_bits(u64::from(b), 8);
        }
        w
    }
    fn write_bits(&mut self, mut val: u64, mut count: u8) {
        while count > 0 {
            let take = (8 - self.cur_bits).min(count);
            let mask = (1u64 << take) - 1;
            self.cur_byte |= ((val & mask) as u8) << self.cur_bits;
            self.cur_bits += take;
            val >>= take;
            count -= take;
            if self.cur_bits == 8 {
                self.bits.push(self.cur_byte);
                self.cur_byte = 0;
                self.cur_bits = 0;
            }
        }
    }
    fn align_32(&mut self) {
        if self.cur_bits != 0 {
            self.bits.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
        while self.bits.len() % 4 != 0 {
            self.bits.push(0);
        }
    }
    fn write_vbr(&mut self, mut val: u64, width: u8) {
        let max_data = (1u64 << (width - 1)) - 1;
        loop {
            if val <= max_data {
                self.write_bits(val, width);
                break;
            }
            self.write_bits((val & max_data) | (1u64 << (width - 1)), width);
            val >>= width - 1;
        }
    }
    fn enter_subblock(&mut self, abbrev_w: u8, block_id: u32, new_abbrev_w: u8) -> usize {
        self.write_bits(1, abbrev_w);
        self.write_vbr(u64::from(block_id), 8);
        self.write_vbr(u64::from(new_abbrev_w), 4);
        self.align_32();
        let len_pos = self.bits.len();
        self.bits.extend_from_slice(&[0, 0, 0, 0]);
        len_pos
    }
    fn end_subblock(&mut self, abbrev_w: u8, len_pos: usize) {
        self.write_bits(0, abbrev_w);
        self.align_32();
        let words = ((self.bits.len() - (len_pos + 4)) / 4) as u32;
        self.bits[len_pos..len_pos + 4].copy_from_slice(&words.to_le_bytes());
    }
    fn write_unabbrev(&mut self, abbrev_w: u8, code: u32, ops: &[u64]) {
        self.write_bits(3, abbrev_w);
        self.write_vbr(u64::from(code), 6);
        self.write_vbr(ops.len() as u64, 6);
        for &o in ops {
            self.write_vbr(o, 6);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        self.align_32();
        self.bits
    }
}

fn encode_svbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_w: u8, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev_w, code, &ops);
}

fn write_metadata_header(w: &mut BitcodeWriter) {
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(3, bi);
}

fn write_stage_metadata(
    w: &mut BitcodeWriter,
    stage: &str,
    sm_major: i64,
    i32_ty: u64,
    major_val: u64,
) {
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(w, 4, METADATA_STRING, stage); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty, major_val]); // 1
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
    let _ = sm_major;
    write_str_rec(w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
    write_str_rec(w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.end_subblock(4, mdb);
}

/// Builds a synthetic DXIL Pixel Shader exercising sparse texture feedback:
/// `sample` / `sampleLevel` / `sampleCmp` / `textureLoad` / `textureGather`
/// + `extractvalue(..., 4)` + `dx.op.checkAccessFullyMapped(71, status)` + `storeOutput`.
fn build_dxil_sparse_ps(mode: u32) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_metadata_header(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4, 4, 4, 4, 1]); // 6: ResRet.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 8: createHandle
                                                                     // 9: sample / sampleLevel / sampleCmp / gather
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 1, 5, 5, 4, 4, 4, 4, 1, 1, 1, 4],
    );
    // 10: textureLoad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 5, 1, 1, 1, 1, 1, 1, 1]);
    // 11: checkAccessFullyMapped(i32, i32) -> i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1]);
    // 12: storeOutput(i32, i32, i32, i8, f32) -> void
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 3, 4]);
    // 13: isHelperLane(i32) -> i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1]);
    // 14: discard(i32, i1) -> void
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 2]);
    // 15: sampleCmp(i32, h, h, f32, f32, f32, f32, i32, i32, i32, f32, f32) -> ResRet.f32
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 1, 5, 5, 4, 4, 4, 4, 1, 1, 1, 4, 4],
    );
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    let tex_fn_ty = match mode % 5 {
        3 => 10,
        2 => 15,
        _ => 9,
    };
    let tex_fn_name = match mode % 5 {
        0 => "dx.op.sample.f32",
        1 => "dx.op.sampleLevel.f32",
        2 => "dx.op.sampleCmp.f32",
        3 => "dx.op.textureLoad.f32",
        _ => "dx.op.textureGather.f32",
    };
    let tex_dxop = match mode % 5 {
        0 => 60i64,
        1 => 62,
        2 => 64,
        3 => 66,
        _ => 73,
    };
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[tex_fn_ty, 0, 1, 0]); // 2: tex op
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 3: checkAccessFullyMapped
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 4: storeOutput
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 5: isHelperLane
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 6: discard

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(6)]); // 7: i32 6
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.createHandle"),
        (2, tex_fn_name),
        (3, "dx.op.checkAccessFullyMapped"),
        (4, "dx.op.storeOutput.f32"),
        (5, "dx.op.isHelperLane"),
        (6, "dx.op.discard"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    write_stage_metadata(&mut w, "ps", 6, 1, 7);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(57)]); // 8: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(tex_dxop)]); // 9: tex dxop
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(71)]); // 10: CHECK_ACCESS_FULLY_MAPPED
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(5)]); // 11: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 12: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(221)]); // 13: IS_HELPER_LANE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(82)]); // 14: DISCARD
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 15: i1 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 16: i8 0 (SRV / col 0)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(3)]); // 17: i8 3 (Sampler)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 18: f32 0.5
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 19: undef f32
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 20: tex_h = createHandle(57, SRV=0, range=0, idx=0, nu=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(20, 1),
            rel(20, 8),
            rel(20, 16),
            rel(20, 12),
            rel(20, 12),
            rel(20, 15),
        ],
    );
    // 21: smp_h = createHandle(57, Sampler=3, range=0, idx=0, nu=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(21, 1),
            rel(21, 8),
            rel(21, 17),
            rel(21, 12),
            rel(21, 12),
            rel(21, 15),
        ],
    );
    // 22: res = tex_op(...)
    if mode % 5 == 3 {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(22, 2),
                rel(22, 9),
                rel(22, 20),
                rel(22, 12),
                rel(22, 12),
                rel(22, 12),
                rel(22, 12),
                rel(22, 12),
                rel(22, 12),
                rel(22, 12),
            ],
        );
    } else if mode % 5 == 2 {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(22, 2),
                rel(22, 9),
                rel(22, 20),
                rel(22, 21),
                rel(22, 18),
                rel(22, 18),
                rel(22, 19),
                rel(22, 19),
                rel(22, 12),
                rel(22, 12),
                rel(22, 12),
                rel(22, 18),
                rel(22, 19),
            ],
        );
    } else {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(22, 2),
                rel(22, 9),
                rel(22, 20),
                rel(22, 21),
                rel(22, 18),
                rel(22, 18),
                rel(22, 19),
                rel(22, 19),
                rel(22, 12),
                rel(22, 12),
                rel(22, 12),
                rel(22, 18),
            ],
        );
    }
    // 23: c0 = extractvalue res, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(23, 22), 0]);
    // 24: status = extractvalue res, 4
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(24, 22), 4]);
    // 25: mapped = checkAccessFullyMapped(71, status)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(25, 3), rel(25, 10), rel(25, 24)],
    );
    // 26: discard(82, mapped)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(26, 6), rel(26, 14), rel(26, 25)],
    );
    // 27: storeOutput(5, 0, 0, 0, c0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(27, 4),
            rel(27, 11),
            rel(27, 12),
            rel(27, 12),
            rel(27, 16),
            rel(27, 23),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

/// Builds a DXIL Pixel or Compute shader exercising `IsHelperLane` (221), `discard` (82),
/// `quadOp` (123), and `quadReadLaneAt` (122).
fn build_dxil_helper_and_quad(is_fragment: bool, with_discard: bool, quad_dir: i64) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_metadata_header(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[10]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1]); // 6: isHelperLane(i32)->i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 2]); // 7: discard(i32, i1)->void
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 4, 1]); // 8: quadOp / quadReadLaneAt
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 3, 4]); // 9: storeOutput
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: isHelperLane
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: discard
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: quadOp
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 4: quadReadLaneAt
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 5: storeOutput

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(6)]); // 6: i32 6
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.isHelperLane"),
        (2, "dx.op.discard"),
        (3, "dx.op.quadOp.f32"),
        (4, "dx.op.quadReadLaneAt.f32"),
        (5, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    write_stage_metadata(&mut w, if is_fragment { "ps" } else { "cs" }, 6, 1, 6);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(221)]); // 7: IS_HELPER_LANE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(82)]); // 8: DISCARD
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(123)]); // 9: QUAD_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(122)]); // 10: QUAD_READ_LANE_AT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(5)]); // 11: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 12: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(quad_dir)]); // 13: dir
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 14: i8 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 15: f32 1.0
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 16: h0 = isHelperLane(221)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(16, 1), rel(16, 7)]);
    let mut cur = 17usize;
    if with_discard {
        // void call (discard) does not consume a value ID in LLVM 3.7 bitcode.
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 2), rel(cur, 8), rel(cur, 16)],
        );
    }
    // h1 = isHelperLane(221)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 1), rel(cur, 7)]);
    cur += 1;
    // q = quadOp(123, 1.0, dir)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 3), rel(cur, 9), rel(cur, 15), rel(cur, 13)],
    );
    let q_id = cur;
    cur += 1;
    // qb = quadReadLaneAt(122, q, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, 10),
            rel(cur, q_id),
            rel(cur, 12),
        ],
    );
    let qb_id = cur;
    cur += 1;
    if is_fragment {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 5),
                rel(cur, 11),
                rel(cur, 12),
                rel(cur, 12),
                rel(cur, 14),
                rel(cur, qb_id),
            ],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

/// Builds a DXIL Compute Shader exercising `bufferUpdateCounter(70, uav, +1 or -1)`.
fn build_dxil_counter_cs(delta: i64, use_i8_255: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_metadata_header(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 3, 1, 1, 2]); // 6: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 4, 3]); // 7: bufferUpdateCounter
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 3, 1]); // 8: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]);

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(6)]); // 4
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.bufferUpdateCounter"),
        (3, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    write_stage_metadata(&mut w, "cs", 6, 1, 4);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(57)]); // 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(70)]); // 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(140)]); // 7
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 8
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 9
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 10: i8 1 (UAV / +1 / mask 1)
    let d_enc = if use_i8_255 {
        encode_svbr(255)
    } else {
        encode_svbr(delta)
    };
    w.write_unabbrev(4, CST_CODE_INTEGER, &[d_enc]); // 11: delta
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 12: uav = createHandle(57, UAV=1, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(12, 1),
            rel(12, 5),
            rel(12, 10),
            rel(12, 8),
            rel(12, 8),
            rel(12, 9),
        ],
    );
    // 13: cnt = bufferUpdateCounter(70, uav, delta)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(13, 2), rel(13, 6), rel(13, 12), rel(13, 11)],
    );
    // 14: rawBufferStore(140, uav, cnt, 0, cnt, 0, 0, 0, mask=1, align=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(14, 3),
            rel(14, 7),
            rel(14, 12),
            rel(14, 13),
            rel(14, 8),
            rel(14, 13),
            rel(14, 8),
            rel(14, 8),
            rel(14, 8),
            rel(14, 10),
            rel(14, 8),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

/// Builds a minimal SM5 `cs_5_0` DXBC container exercising `imm_atomic_alloc` (`0xB2`)
/// and/or `imm_atomic_consume` (`0xB3`) on `u0`, storing results back to `u0`.
fn build_sm5_append_consume_cs(do_alloc: bool, do_consume: bool, uav_slot: u32) -> Vec<u8> {
    let mut words = vec![
        0x0005_0050, // cs_5_0
        0,           // total length placeholder
        0x0400_009B, // dcl_thread_group 1, 1, 1
        1,
        1,
        1,
        0x0400_009E, // dcl_uav_structured u#, 4
        0x0011_E000, // uav operand (index0=imm32)
        uav_slot,
        4,
        0x0200_0068, // dcl_temps 2
        2,
    ];
    if do_alloc {
        words.extend_from_slice(&[
            0x0500_00B2, // imm_atomic_alloc r0.x, u#
            0x0010_0012, // r0.x (mask=1)
            0,
            0x0011_E000, // u#
            uav_slot,
        ]);
    }
    if do_consume {
        words.extend_from_slice(&[
            0x0500_00B3, // imm_atomic_consume r1.x, u#
            0x0010_0012, // r1.x (mask=1)
            1,
            0x0011_E000, // u#
            uav_slot,
        ]);
    }
    // store_structured u#, l(0), l(0), r1.x (if consume) else r0.x (9 dwords total)
    let src_reg = if do_consume { 1 } else { 0 };
    words.extend_from_slice(&[
        0x0900_00A8, // store_structured
        0x0011_E012, // u#.x (mask=1)
        uav_slot,
        0x0000_4001, // l(0)
        0,
        0x0000_4001, // l(0)
        0,
        0x0010_000A, // r#.xxxx
        src_reg,
    ]);
    words.push(0x0100_003E); // ret
    let len = words.len() as u32;
    words[1] = len;

    let mut shex = Vec::with_capacity(words.len() * 4);
    for w in words {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    build_dxbc_container(&[(b"SHEX", &shex)])
}

#[test]
fn validate_spirv_sparse_residency_and_helper_lane_rules() {
    // 1. Valid sparse sample + OpImageSparseTexelsResident in Fragment shader.
    let make_sparse_module = |emit_cap: bool, bad_struct: bool, bad_res_ty: bool| {
        let mut b = SpvBuilder::new(SPIRV_VERSION_1_5);
        SpvBuilder::push(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
        if emit_cap {
            SpvBuilder::push(&mut b.caps, OP_CAPABILITY, &[CAP_SPARSE_RESIDENCY]);
        }
        SpvBuilder::push(&mut b.memory_model, OP_MEMORY_MODEL, &[0, 1]);
        let t_void = b.alloc();
        let t_fn = b.alloc();
        let t_bool = b.alloc();
        let t_u32 = b.alloc();
        let t_f32 = b.alloc();
        let t_v2f32 = b.alloc();
        let t_v4f32 = b.alloc();
        let t_img = b.alloc();
        let t_smp = b.alloc();
        let t_simg = b.alloc();
        let t_sparse = b.alloc();
        let t_ptr_img = b.alloc();
        let t_ptr_smp = b.alloc();
        let t_ptr_out = b.alloc();
        let v_img = b.alloc();
        let v_smp = b.alloc();
        let v_out = b.alloc();
        let c_uv = b.alloc();
        let c_half = b.alloc();
        let c_zero = b.alloc();
        let main_id = b.alloc();
        let entry_lbl = b.alloc();

        SpvBuilder::push(&mut b.types_globals, OP_TYPE_VOID, &[t_void]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_FUNCTION, &[t_fn, t_void]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_BOOL, &[t_bool]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
        SpvBuilder::push(
            &mut b.types_globals,
            OP_TYPE_IMAGE,
            &[t_img, t_f32, 1, 0, 0, 0, 1, 0],
        );
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_SAMPLER, &[t_smp]);
        SpvBuilder::push(
            &mut b.types_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_simg, t_img],
        );
        if bad_struct {
            SpvBuilder::push(
                &mut b.types_globals,
                OP_TYPE_STRUCT,
                &[t_sparse, t_f32, t_v4f32],
            );
        } else {
            SpvBuilder::push(
                &mut b.types_globals,
                OP_TYPE_STRUCT,
                &[t_sparse, t_u32, t_v4f32],
            );
        }
        SpvBuilder::push(
            &mut b.types_globals,
            OP_TYPE_POINTER,
            &[t_ptr_img, SC_UNIFORM_CONSTANT, t_img],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_TYPE_POINTER,
            &[t_ptr_smp, SC_UNIFORM_CONSTANT, t_smp],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_TYPE_POINTER,
            &[t_ptr_out, SC_OUTPUT, t_v4f32],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_VARIABLE,
            &[t_ptr_img, v_img, SC_UNIFORM_CONSTANT],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_VARIABLE,
            &[t_ptr_smp, v_smp, SC_UNIFORM_CONSTANT],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_VARIABLE,
            &[t_ptr_out, v_out, SC_OUTPUT],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_CONSTANT,
            &[t_f32, c_half, 0.5f32.to_bits()],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_CONSTANT,
            &[t_f32, c_zero, 0.0f32.to_bits()],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_CONSTANT_COMPOSITE,
            &[t_v2f32, c_uv, c_half, c_half],
        );
        SpvBuilder::push(
            &mut b.decorations,
            OP_DECORATE,
            &[v_img, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::push(&mut b.decorations, OP_DECORATE, &[v_img, DEC_BINDING, 0]);
        SpvBuilder::push(
            &mut b.decorations,
            OP_DECORATE,
            &[v_smp, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::push(&mut b.decorations, OP_DECORATE, &[v_smp, DEC_BINDING, 1]);
        SpvBuilder::push(&mut b.decorations, OP_DECORATE, &[v_out, DEC_LOCATION, 0]);

        let mut ep = vec![EXEC_MODEL_FRAGMENT, main_id];
        ep.extend(encode_spv_str("main"));
        ep.extend_from_slice(&[v_out]);
        SpvBuilder::push(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        SpvBuilder::push(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
        );

        SpvBuilder::push(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
        SpvBuilder::push(&mut b.body, OP_LABEL, &[entry_lbl]);
        let l_img = b.alloc();
        let l_smp = b.alloc();
        let si = b.alloc();
        let sp_res = b.alloc();
        let code = b.alloc();
        let ok = b.alloc();
        let texel = b.alloc();
        SpvBuilder::push(&mut b.body, OP_LOAD, &[t_img, l_img, v_img]);
        SpvBuilder::push(&mut b.body, OP_LOAD, &[t_smp, l_smp, v_smp]);
        SpvBuilder::push(&mut b.body, OP_SAMPLED_IMAGE, &[t_simg, si, l_img, l_smp]);
        SpvBuilder::push(
            &mut b.body,
            OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD,
            &[t_sparse, sp_res, si, c_uv],
        );
        SpvBuilder::push(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_u32, code, sp_res, 0]);
        SpvBuilder::push(
            &mut b.body,
            OP_IMAGE_SPARSE_TEXELS_RESIDENT,
            &[if bad_res_ty { t_u32 } else { t_bool }, ok, code],
        );
        SpvBuilder::push(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[t_v4f32, texel, sp_res, 1],
        );
        SpvBuilder::push(&mut b.body, OP_STORE, &[v_out, texel]);
        SpvBuilder::push(&mut b.body, OP_RETURN, &[]);
        SpvBuilder::push(&mut b.body, OP_FUNCTION_END, &[]);
        b.finish()
    };

    let valid_sp = make_sparse_module(true, false, false);
    validate_spirv(&valid_sp).expect("valid sparse sample module must pass validate_spirv");
    let opt_sp = optimize_spirv_with_stats(valid_sp)
        .expect("optimize sparse module")
        .0;
    validate_spirv(&opt_sp).expect("optimized sparse module must pass validate_spirv");

    assert!(validate_spirv(&make_sparse_module(false, false, false)).is_err());
    assert!(validate_spirv(&make_sparse_module(true, true, false)).is_err());
    assert!(validate_spirv(&make_sparse_module(true, false, true)).is_err());

    // 2. DemoteToHelperInvocation + IsHelperInvocationEXT + BuiltIn HelperInvocation rules.
    let make_helper_module =
        |exec_model: u32, emit_cap: bool, emit_ext: bool, use_builtin: bool| {
            let mut b = SpvBuilder::new(SPIRV_VERSION_1_5);
            SpvBuilder::push(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
            if emit_cap {
                SpvBuilder::push(
                    &mut b.caps,
                    OP_CAPABILITY,
                    &[CAP_DEMOTE_TO_HELPER_INVOCATION],
                );
            }
            if emit_ext {
                SpvBuilder::push(
                    &mut b.exts,
                    OP_EXTENSION,
                    &encode_spv_str("SPV_EXT_demote_to_helper_invocation"),
                );
            }
            SpvBuilder::push(&mut b.memory_model, OP_MEMORY_MODEL, &[0, 1]);
            let t_void = b.alloc();
            let t_fn = b.alloc();
            let t_bool = b.alloc();
            let t_ptr_in_b = b.alloc();
            let v_helper = b.alloc();
            let main_id = b.alloc();
            let entry_lbl = b.alloc();
            SpvBuilder::push(&mut b.types_globals, OP_TYPE_VOID, &[t_void]);
            SpvBuilder::push(&mut b.types_globals, OP_TYPE_FUNCTION, &[t_fn, t_void]);
            SpvBuilder::push(&mut b.types_globals, OP_TYPE_BOOL, &[t_bool]);
            if use_builtin {
                SpvBuilder::push(
                    &mut b.types_globals,
                    OP_TYPE_POINTER,
                    &[t_ptr_in_b, SC_INPUT, t_bool],
                );
                SpvBuilder::push(
                    &mut b.types_globals,
                    OP_VARIABLE,
                    &[t_ptr_in_b, v_helper, SC_INPUT],
                );
                SpvBuilder::push(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[v_helper, DEC_BUILTIN, BUILTIN_HELPER_INVOCATION],
                );
            }
            let mut ep = vec![exec_model, main_id];
            ep.extend(encode_spv_str("main"));
            if use_builtin {
                ep.push(v_helper);
            }
            SpvBuilder::push(&mut b.entry_points, OP_ENTRY_POINT, &ep);
            if exec_model == EXEC_MODEL_FRAGMENT {
                SpvBuilder::push(
                    &mut b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
                );
            } else {
                SpvBuilder::push(
                    &mut b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
                );
            }
            SpvBuilder::push(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
            SpvBuilder::push(&mut b.body, OP_LABEL, &[entry_lbl]);
            SpvBuilder::push(&mut b.body, OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
            let ih = b.alloc();
            SpvBuilder::push(&mut b.body, OP_IS_HELPER_INVOCATION_EXT, &[t_bool, ih]);
            SpvBuilder::push(&mut b.body, OP_RETURN, &[]);
            SpvBuilder::push(&mut b.body, OP_FUNCTION_END, &[]);
            b.finish()
        };

    let valid_h = make_helper_module(EXEC_MODEL_FRAGMENT, true, true, true);
    validate_spirv(&valid_h).expect("valid helper module must pass");
    let opt_h = optimize_spirv_with_stats(valid_h)
        .expect("optimize helper module")
        .0;
    validate_spirv(&opt_h).expect("optimized helper module must pass");
    let opt_hi = decode_spv_insts(&opt_h);
    assert_eq!(count_op(&opt_hi, OP_DEMOTE_TO_HELPER_INVOCATION), 1);
    assert_eq!(count_op(&opt_hi, OP_IS_HELPER_INVOCATION_EXT), 1);

    assert!(validate_spirv(&make_helper_module(
        EXEC_MODEL_GL_COMPUTE,
        true,
        true,
        false
    ))
    .is_err());
    assert!(validate_spirv(&make_helper_module(EXEC_MODEL_FRAGMENT, false, true, false)).is_err());
    assert!(validate_spirv(&make_helper_module(EXEC_MODEL_FRAGMENT, true, false, false)).is_err());
    assert!(validate_spirv(&make_helper_module(EXEC_MODEL_GL_COMPUTE, true, true, true)).is_err());
}

#[test]
fn dxil_sparse_feedback_helper_lane_demote_counter_and_quad() {
    // 1. All 5 sparse texture ops: Sample, SampleLevel, SampleCmp, TextureLoad, TextureGather
    for (mode, expect_op) in [
        (0u32, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD),
        (1, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD),
        (2, OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD),
        (3, OP_IMAGE_SPARSE_FETCH),
        (4, OP_IMAGE_SPARSE_GATHER),
    ] {
        let bc = build_dxil_sparse_ps(mode);
        let (compiled, _) = compile_dxil_to_spirv(
            &bc,
            "sparse_ps",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("sparse mode {mode} failed: {e}"));
        let insts = decode_spv_insts(&compiled.spirv.words);
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "mode {mode} missing SparseResidency"
        );
        assert!(
            count_op(&insts, expect_op) >= 1,
            "mode {mode} missing opcode {expect_op}"
        );
        assert!(
            count_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT) >= 1,
            "mode {mode} missing OpImageSparseTexelsResident"
        );
        let opt = optimize_spirv_with_stats(compiled.spirv.words)
            .expect("spv_opt sparse")
            .0;
        validate_spirv(&opt).expect("opt sparse valid");
    }

    // 2. Fragment IsHelperLane + discard upgrades discard to OpDemoteToHelperInvocation (not OpKill).
    let bc_frag = build_dxil_helper_and_quad(true, true, 0);
    let (frag, _) = compile_dxil_to_spirv(
        &bc_frag,
        "helper_ps",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("helper+demote PS compile");
    let fi = decode_spv_insts(&frag.spirv.words);
    assert!(has_cap(&fi, CAP_DEMOTE_TO_HELPER_INVOCATION));
    assert!(has_ext(&fi, "SPV_EXT_demote_to_helper_invocation"));
    assert!(count_op(&fi, OP_DEMOTE_TO_HELPER_INVOCATION) >= 1);
    assert_eq!(
        count_op(&fi, OP_KILL),
        0,
        "discard with IsHelperLane must use OpDemoteToHelperInvocation"
    );
    assert_eq!(count_op(&fi, OP_IS_HELPER_INVOCATION_EXT), 2);
    assert!(count_op(&fi, OP_GROUP_NON_UNIFORM_QUAD_SWAP) >= 1);
    assert!(count_op(&fi, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST) >= 1);
    let opt_frag = optimize_spirv_with_stats(frag.spirv.words)
        .expect("opt helper_ps")
        .0;
    validate_spirv(&opt_frag).expect("opt helper_ps valid");
    // OpIsHelperInvocationEXT must NOT be CSE'd across OpDemoteToHelperInvocation.
    assert_eq!(
        count_op(&decode_spv_insts(&opt_frag), OP_IS_HELPER_INVOCATION_EXT),
        2
    );

    // 3. Compute IsHelperLane lowers to constant false without fragment-only demote capability.
    let bc_cs = build_dxil_helper_and_quad(false, false, 1);
    let (cs, _) = compile_dxil_to_spirv(
        &bc_cs,
        "helper_cs",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("helper CS compile");
    let ci = decode_spv_insts(&cs.spirv.words);
    assert!(!has_cap(&ci, CAP_DEMOTE_TO_HELPER_INVOCATION));
    assert_eq!(count_op(&ci, OP_IS_HELPER_INVOCATION_EXT), 0);

    // 4. Invalid dx.op.quadOp direction (> 2) must be rejected cleanly.
    let bc_bad_quad = build_dxil_helper_and_quad(true, false, 7);
    assert!(
        compile_dxil_to_spirv(
            &bc_bad_quad,
            "bad_quad",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None
        )
        .is_err(),
        "invalid quadOp dir 7 must fail cleanly"
    );

    // 5. DXIL bufferUpdateCounter: +1 (post-inc), -1 (pre-dec), and i8 255 (pre-dec).
    for (delta, use_255, expect_sub) in [(1i64, false, false), (-1, false, true), (-1, true, true)]
    {
        let bc = build_dxil_counter_cs(delta, use_255);
        let (c, _) = compile_dxil_to_spirv(
            &bc,
            "cnt_cs",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("bufferUpdateCounter CS");
        assert!(c.bindings.iter().any(|b| {
            b.kind == DxbcBindingKind::UavCounter
                && b.spirv_binding == spirv_binding_for_uav_counter(0)
        }));
        let insts = decode_spv_insts(&c.spirv.words);
        assert!(count_op(&insts, OP_ATOMIC_I_ADD) >= 1);
        if expect_sub {
            assert!(
                count_op(&insts, OP_I_SUB) >= 1,
                "consume must emit OpISub(old, 1)"
            );
        }
        let opt = optimize_spirv_with_stats(c.spirv.words)
            .expect("opt cnt_cs")
            .0;
        validate_spirv(&opt).expect("opt cnt_cs valid");
    }
}

#[test]
fn sm5_imm_atomic_alloc_and_consume_lower_and_optimize() {
    for (do_alloc, do_consume, slot) in [(true, false, 0u32), (false, true, 1), (true, true, 2)] {
        let dxbc = build_sm5_append_consume_cs(do_alloc, do_consume, slot);
        let (c, _) = compile_dxbc_to_spirv(
            &dxbc,
            "append_consume",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("SM5 alloc={do_alloc} consume={do_consume} failed: {e}"));
        assert!(
            c.bindings.iter().any(|b| {
                b.kind == DxbcBindingKind::UavCounter
                    && b.register == slot
                    && b.spirv_binding == spirv_binding_for_uav_counter(slot)
            }),
            "missing UavCounter binding for u{slot}: {:?}",
            c.bindings
        );
        let insts = decode_spv_insts(&c.spirv.words);
        let expected_atomics = usize::from(do_alloc) + usize::from(do_consume);
        assert_eq!(count_op(&insts, OP_ATOMIC_I_ADD), expected_atomics);
        if do_consume {
            assert!(
                count_op(&insts, OP_I_SUB) >= 1,
                "imm_atomic_consume must pre-decrement (old - 1)"
            );
        }
        let opt = optimize_spirv_with_stats(c.spirv.words)
            .expect("opt sm5 counter")
            .0;
        validate_spirv(&opt).expect("opt sm5 counter valid");
        let oi = decode_spv_insts(&opt);
        assert_eq!(count_op(&oi, OP_ATOMIC_I_ADD), expected_atomics);
    }
}

#[test]
fn spv_opt_copy_prop_dce_side_effects_and_metadata_safety() {
    let mut b = SpvBuilder::new(SPIRV_VERSION_1_5);
    SpvBuilder::push(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    SpvBuilder::push(
        &mut b.caps,
        OP_CAPABILITY,
        &[CAP_DEMOTE_TO_HELPER_INVOCATION],
    );
    SpvBuilder::push(
        &mut b.exts,
        OP_EXTENSION,
        &encode_spv_str("SPV_EXT_demote_to_helper_invocation"),
    );
    SpvBuilder::push(&mut b.memory_model, OP_MEMORY_MODEL, &[0, 1]);

    // Debug instructions that compact_module must preserve.
    let mut src_ops = vec![5, 450]; // SourceLanguage::HLSL, 450
    SpvBuilder::push(&mut b.debug, OP_SOURCE, &src_ops);
    src_ops.clear();
    SpvBuilder::push(
        &mut b.debug,
        OP_SOURCE_EXTENSION,
        &encode_spv_str("GL_EXT_debug"),
    );

    let t_void = b.alloc();
    let t_fn = b.alloc();
    let t_bool = b.alloc();
    let t_u32 = b.alloc();
    let t_rt_u32 = b.alloc();
    let t_ssbo = b.alloc();
    let t_ptr_ssbo = b.alloc();
    let t_ptr_u32 = b.alloc();
    let t_ptr_fn = b.alloc();
    let c0 = b.alloc();
    let c1 = b.alloc();
    let c2 = b.alloc();
    let v_ssbo = b.alloc();
    let v_unused_iface = b.alloc();
    let grp_dec = b.alloc();
    let main_id = b.alloc();
    let helper_fn = b.alloc();
    let entry_lbl = b.alloc();
    let h_lbl = b.alloc();

    SpvBuilder::push(&mut b.types_globals, OP_TYPE_VOID, &[t_void]);
    SpvBuilder::push(&mut b.types_globals, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    SpvBuilder::push(&mut b.types_globals, OP_TYPE_BOOL, &[t_bool]);
    SpvBuilder::push(&mut b.types_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
    SpvBuilder::push(
        &mut b.types_globals,
        OP_TYPE_RUNTIME_ARRAY,
        &[t_rt_u32, t_u32],
    );
    SpvBuilder::push(&mut b.types_globals, OP_TYPE_STRUCT, &[t_ssbo, t_rt_u32]);
    SpvBuilder::push(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[t_ptr_ssbo, SC_STORAGE_BUFFER, t_ssbo],
    );
    SpvBuilder::push(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[t_ptr_u32, SC_STORAGE_BUFFER, t_u32],
    );
    SpvBuilder::push(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[t_ptr_fn, SC_FUNCTION, t_u32],
    );
    SpvBuilder::push(&mut b.types_globals, OP_CONSTANT, &[t_u32, c0, 0]);
    SpvBuilder::push(&mut b.types_globals, OP_CONSTANT, &[t_u32, c1, 1]);
    SpvBuilder::push(&mut b.types_globals, OP_CONSTANT, &[t_u32, c2, 2]);
    SpvBuilder::push(
        &mut b.types_globals,
        OP_VARIABLE,
        &[t_ptr_ssbo, v_ssbo, SC_STORAGE_BUFFER],
    );
    SpvBuilder::push(
        &mut b.types_globals,
        OP_VARIABLE,
        &[t_ptr_ssbo, v_unused_iface, SC_STORAGE_BUFFER],
    );

    SpvBuilder::push(
        &mut b.decorations,
        OP_DECORATE,
        &[t_rt_u32, DEC_ARRAY_STRIDE, 4],
    );
    SpvBuilder::push(&mut b.decorations, OP_DECORATE, &[t_ssbo, DEC_BLOCK]);
    SpvBuilder::push(
        &mut b.decorations,
        OP_MEMBER_DECORATE,
        &[t_ssbo, 0, DEC_OFFSET, 0],
    );
    SpvBuilder::push(&mut b.decorations, OP_DECORATION_GROUP, &[grp_dec]);
    SpvBuilder::push(
        &mut b.decorations,
        OP_DECORATE,
        &[grp_dec, DEC_DESCRIPTOR_SET, 0],
    );
    SpvBuilder::push(&mut b.decorations, OP_GROUP_DECORATE, &[grp_dec, v_ssbo]);
    SpvBuilder::push(&mut b.decorations, OP_DECORATE, &[v_ssbo, DEC_BINDING, 0]);
    SpvBuilder::push(
        &mut b.decorations,
        OP_DECORATE,
        &[v_unused_iface, DEC_DESCRIPTOR_SET, 0],
    );
    SpvBuilder::push(
        &mut b.decorations,
        OP_DECORATE,
        &[v_unused_iface, DEC_BINDING, 1],
    );

    let mut ep = vec![EXEC_MODEL_FRAGMENT, main_id];
    ep.extend(encode_spv_str("main"));
    ep.extend_from_slice(&[v_ssbo, v_unused_iface]);
    SpvBuilder::push(&mut b.entry_points, OP_ENTRY_POINT, &ep);
    SpvBuilder::push(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );

    // Body of main:
    SpvBuilder::push(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    SpvBuilder::push(&mut b.body, OP_LABEL, &[entry_lbl]);
    let fn_var = b.alloc();
    SpvBuilder::push(&mut b.body, OP_VARIABLE, &[t_ptr_fn, fn_var, SC_FUNCTION]);
    let ptr = b.alloc();
    SpvBuilder::push(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[t_ptr_u32, ptr, v_ssbo, c0, c0],
    );
    let loaded = b.alloc();
    SpvBuilder::push(&mut b.body, OP_LOAD, &[t_u32, loaded, ptr]);
    // Plain OpCopyObject chain: must be copy-propagated and DCE'd!
    let cp1 = b.alloc();
    let cp2 = b.alloc();
    SpvBuilder::push(&mut b.body, OP_COPY_OBJECT, &[t_u32, cp1, loaded]);
    SpvBuilder::push(&mut b.body, OP_COPY_OBJECT, &[t_u32, cp2, cp1]);
    // Decorated OpCopyObject: must be preserved!
    let cp_dec = b.alloc();
    SpvBuilder::push(&mut b.body, OP_COPY_OBJECT, &[t_u32, cp_dec, loaded]);
    SpvBuilder::push(
        &mut b.decorations,
        OP_DECORATE,
        &[cp_dec, DEC_NO_CONTRACTION],
    );
    // Named OpCopyObject: must be preserved!
    let cp_named = b.alloc();
    SpvBuilder::push(&mut b.body, OP_COPY_OBJECT, &[t_u32, cp_named, loaded]);
    let mut name_ops = vec![cp_named];
    name_ops.extend(encode_spv_str("keep_me"));
    SpvBuilder::push(&mut b.debug, OP_NAME, &name_ops);
    // Dead pure arithmetic: must be DCE'd!
    let dead_add = b.alloc();
    let dead_mul = b.alloc();
    SpvBuilder::push(&mut b.body, OP_I_ADD, &[t_u32, dead_add, cp2, c1]);
    SpvBuilder::push(&mut b.body, OP_I_MUL, &[t_u32, dead_mul, dead_add, c2]);
    // Side effects: must all be preserved!
    let atom = b.alloc();
    SpvBuilder::push(
        &mut b.body,
        OP_ATOMIC_I_ADD,
        &[t_u32, atom, ptr, c1, c0, cp2],
    );
    SpvBuilder::push(&mut b.body, OP_MEMORY_BARRIER, &[c1, c0]);
    SpvBuilder::push(&mut b.body, OP_CONTROL_BARRIER, &[c2, c2, c0]);
    let call_res = b.alloc();
    SpvBuilder::push(
        &mut b.body,
        OP_FUNCTION_CALL,
        &[t_void, call_res, helper_fn],
    );
    let ih1 = b.alloc();
    SpvBuilder::push(&mut b.body, OP_IS_HELPER_INVOCATION_EXT, &[t_bool, ih1]);
    SpvBuilder::push(&mut b.body, OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
    let ih2 = b.alloc();
    SpvBuilder::push(&mut b.body, OP_IS_HELPER_INVOCATION_EXT, &[t_bool, ih2]);
    SpvBuilder::push(&mut b.body, OP_STORE, &[ptr, cp2]);
    SpvBuilder::push(&mut b.body, OP_RETURN, &[]);
    SpvBuilder::push(&mut b.body, OP_FUNCTION_END, &[]);

    // Helper function
    SpvBuilder::push(&mut b.body, OP_FUNCTION, &[t_void, helper_fn, 0, t_fn]);
    SpvBuilder::push(&mut b.body, OP_LABEL, &[h_lbl]);
    SpvBuilder::push(&mut b.body, OP_RETURN, &[]);
    SpvBuilder::push(&mut b.body, OP_FUNCTION_END, &[]);

    let raw = b.finish();
    validate_spirv(&raw).expect("raw spv_opt safety module must validate");
    let (opt, stats) = optimize_spirv_with_stats(raw).expect("optimize_spirv_with_stats");
    validate_spirv(&opt).expect("optimized spv_opt safety module must validate");

    let oi = decode_spv_insts(&opt);
    assert!(
        stats.peephole_folds >= 2,
        "expected OpCopyObject chain propagation"
    );
    assert_eq!(count_op(&oi, OP_I_ADD), 0, "dead OpIAdd must be DCE'd");
    assert_eq!(count_op(&oi, OP_I_MUL), 0, "dead OpIMul must be DCE'd");
    assert_eq!(
        count_op(&oi, OP_COPY_OBJECT),
        2,
        "only decorated + named OpCopyObject should remain"
    );
    assert_eq!(count_op(&oi, OP_ATOMIC_I_ADD), 1);
    assert_eq!(count_op(&oi, OP_MEMORY_BARRIER), 1);
    assert_eq!(count_op(&oi, OP_CONTROL_BARRIER), 1);
    assert_eq!(count_op(&oi, OP_FUNCTION_CALL), 1);
    assert_eq!(count_op(&oi, OP_DEMOTE_TO_HELPER_INVOCATION), 1);
    assert_eq!(count_op(&oi, OP_IS_HELPER_INVOCATION_EXT), 2);
    assert_eq!(count_op(&oi, OP_STORE), 1);
    assert_eq!(
        count_op(&oi, OP_SOURCE),
        1,
        "OpSource must survive compact_module"
    );
    assert_eq!(
        count_op(&oi, OP_SOURCE_EXTENSION),
        1,
        "OpSourceExtension must survive compact_module"
    );
    assert_eq!(
        count_op(&oi, OP_DECORATION_GROUP),
        1,
        "OpDecorationGroup must survive compact_module"
    );
    assert_eq!(
        count_op(&oi, OP_GROUP_DECORATE),
        1,
        "OpGroupDecorate must survive compact_module"
    );
    assert_eq!(
        count_op(&oi, OP_NAME),
        1,
        "OpName must survive compact_module"
    );
}

#[test]
fn entry340_deterministic_2800_sparse_counter_helper_and_dce_fuzz() {
    let mut rng = SplitMix64::new(0xE340_2026_1220_0340);

    // 1. 700 deterministic DXIL SM 6.6/6.7 sparse / counter / helper / quad variants.
    for i in 0..700u32 {
        let bc = match rng.next_usize(4) {
            0 => build_dxil_sparse_ps(i),
            1 => build_dxil_helper_and_quad(i & 1 == 0, i & 2 == 0, i64::from(i % 4)),
            2 => {
                let delta = if i & 1 == 0 { 1 } else { -1 };
                build_dxil_counter_cs(delta, i & 2 == 0)
            }
            _ => build_dxil_sparse_ps(rng.next_u32()),
        };
        if let Ok((compiled, _)) = compile_dxil_to_spirv(
            &bc,
            "fuzz_dxil",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        ) {
            validate_spirv(&compiled.spirv.words).expect("fuzz DXIL raw valid");
            let opt = optimize_spirv_with_stats(compiled.spirv.words)
                .expect("fuzz DXIL opt")
                .0;
            validate_spirv(&opt).expect("fuzz DXIL opt valid");
        }
    }

    // 2. 700 deterministic SM5 append/consume & mutated DXBC container variants.
    let base_sm5 = build_sm5_append_consume_cs(true, true, 0);
    for i in 0..700u32 {
        let bytes = if i < 200 {
            let a = (i & 1) != 0 || (i & 2) == 0;
            let c = (i & 2) != 0;
            build_sm5_append_consume_cs(a, c, i % 8)
        } else {
            rng.mutate_bytes(&base_sm5)
        };
        if let Ok((compiled, _)) = compile_dxbc_to_spirv(
            &bytes,
            "fuzz_sm5",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        ) {
            validate_spirv(&compiled.spirv.words).expect("fuzz SM5 raw valid");
            let opt = optimize_spirv_with_stats(compiled.spirv.words)
                .expect("fuzz SM5 opt")
                .0;
            validate_spirv(&opt).expect("fuzz SM5 opt valid");
        }
    }

    // 3. 700 deterministic spv_opt OpCopyObject + DCE + side-effect + decoration DAGs.
    for i in 0..700u32 {
        let mut b = SpvBuilder::new(SPIRV_VERSION_1_5);
        SpvBuilder::push(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
        SpvBuilder::push(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_DEMOTE_TO_HELPER_INVOCATION],
        );
        SpvBuilder::push(
            &mut b.exts,
            OP_EXTENSION,
            &encode_spv_str("SPV_EXT_demote_to_helper_invocation"),
        );
        SpvBuilder::push(&mut b.memory_model, OP_MEMORY_MODEL, &[0, 1]);

        let t_void = b.alloc();
        let t_fn = b.alloc();
        let t_bool = b.alloc();
        let t_u32 = b.alloc();
        let t_rt = b.alloc();
        let t_ssbo = b.alloc();
        let t_ptr_ssbo = b.alloc();
        let t_ptr_u32 = b.alloc();
        let c0 = b.alloc();
        let c1 = b.alloc();
        let c_val = b.alloc();
        let c_true = b.alloc();
        let c_false = b.alloc();
        let v_ssbo = b.alloc();
        let main_id = b.alloc();
        let lbl0 = b.alloc();

        SpvBuilder::push(&mut b.types_globals, OP_TYPE_VOID, &[t_void]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_FUNCTION, &[t_fn, t_void]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_BOOL, &[t_bool]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_RUNTIME_ARRAY, &[t_rt, t_u32]);
        SpvBuilder::push(&mut b.types_globals, OP_TYPE_STRUCT, &[t_ssbo, t_rt]);
        SpvBuilder::push(
            &mut b.types_globals,
            OP_TYPE_POINTER,
            &[t_ptr_ssbo, SC_STORAGE_BUFFER, t_ssbo],
        );
        SpvBuilder::push(
            &mut b.types_globals,
            OP_TYPE_POINTER,
            &[t_ptr_u32, SC_STORAGE_BUFFER, t_u32],
        );
        SpvBuilder::push(&mut b.types_globals, OP_CONSTANT, &[t_u32, c0, 0]);
        SpvBuilder::push(&mut b.types_globals, OP_CONSTANT, &[t_u32, c1, 1]);
        SpvBuilder::push(
            &mut b.types_globals,
            OP_CONSTANT,
            &[t_u32, c_val, rng.next_u32()],
        );
        SpvBuilder::push(&mut b.types_globals, OP_CONSTANT_TRUE, &[t_bool, c_true]);
        SpvBuilder::push(&mut b.types_globals, OP_CONSTANT_FALSE, &[t_bool, c_false]);
        SpvBuilder::push(
            &mut b.types_globals,
            OP_VARIABLE,
            &[t_ptr_ssbo, v_ssbo, SC_STORAGE_BUFFER],
        );
        SpvBuilder::push(
            &mut b.decorations,
            OP_DECORATE,
            &[t_rt, DEC_ARRAY_STRIDE, 4],
        );
        SpvBuilder::push(&mut b.decorations, OP_DECORATE, &[t_ssbo, DEC_BLOCK]);
        SpvBuilder::push(
            &mut b.decorations,
            OP_MEMBER_DECORATE,
            &[t_ssbo, 0, DEC_OFFSET, 0],
        );
        SpvBuilder::push(
            &mut b.decorations,
            OP_DECORATE,
            &[v_ssbo, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::push(&mut b.decorations, OP_DECORATE, &[v_ssbo, DEC_BINDING, 0]);

        let mut ep = vec![EXEC_MODEL_FRAGMENT, main_id];
        ep.extend(encode_spv_str("main"));
        ep.push(v_ssbo);
        SpvBuilder::push(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        SpvBuilder::push(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
        );

        SpvBuilder::push(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
        SpvBuilder::push(&mut b.body, OP_LABEL, &[lbl0]);
        let ptr = b.alloc();
        SpvBuilder::push(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[t_ptr_u32, ptr, v_ssbo, c0, c0],
        );
        let mut cur = b.alloc();
        SpvBuilder::push(&mut b.body, OP_LOAD, &[t_u32, cur, ptr]);

        let mut expect_atomics = 0usize;
        let mut expect_stores = 0usize;
        let mut expect_demotes = 0usize;
        let mut expect_helpers = 0usize;
        let mut expect_protected_copies = 0usize;

        let n_ops = 4 + rng.next_usize(14);
        for _ in 0..n_ops {
            match rng.next_usize(8) {
                0 => {
                    let cp = b.alloc();
                    SpvBuilder::push(&mut b.body, OP_COPY_OBJECT, &[t_u32, cp, cur]);
                    cur = cp;
                }
                1 => {
                    let cp = b.alloc();
                    SpvBuilder::push(&mut b.body, OP_COPY_OBJECT, &[t_u32, cp, cur]);
                    if i & 1 == 0 {
                        SpvBuilder::push(
                            &mut b.decorations,
                            OP_DECORATE,
                            &[cp, DEC_NO_CONTRACTION],
                        );
                    } else {
                        let mut nm = vec![cp];
                        nm.extend(encode_spv_str("p"));
                        SpvBuilder::push(&mut b.debug, OP_NAME, &nm);
                    }
                    expect_protected_copies += 1;
                }
                2 => {
                    let r = b.alloc();
                    SpvBuilder::push(&mut b.body, OP_I_ADD, &[t_u32, r, cur, c_val]);
                    if rng.next_usize(2) == 0 {
                        cur = r;
                    }
                }
                3 => {
                    let r = b.alloc();
                    SpvBuilder::push(&mut b.body, OP_I_MUL, &[t_u32, r, cur, c1]);
                }
                4 => {
                    let r = b.alloc();
                    SpvBuilder::push(&mut b.body, OP_ATOMIC_I_ADD, &[t_u32, r, ptr, c1, c0, cur]);
                    cur = r;
                    expect_atomics += 1;
                }
                5 => {
                    SpvBuilder::push(&mut b.body, OP_STORE, &[ptr, cur]);
                    expect_stores += 1;
                }
                6 => {
                    SpvBuilder::push(&mut b.body, OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
                    expect_demotes += 1;
                }
                _ => {
                    let ih = b.alloc();
                    SpvBuilder::push(&mut b.body, OP_IS_HELPER_INVOCATION_EXT, &[t_bool, ih]);
                    expect_helpers += 1;
                }
            }
        }
        if rng.next_usize(5) == 0 {
            let l_then = b.alloc();
            let l_merge = b.alloc();
            SpvBuilder::push(&mut b.body, OP_SELECTION_MERGE, &[l_merge, 0]);
            SpvBuilder::push(
                &mut b.body,
                OP_BRANCH_CONDITIONAL,
                &[if i & 1 == 0 { c_true } else { c_false }, l_then, l_merge],
            );
            SpvBuilder::push(&mut b.body, OP_LABEL, &[l_then]);
            SpvBuilder::push(&mut b.body, OP_KILL, &[]);
            SpvBuilder::push(&mut b.body, OP_LABEL, &[l_merge]);
        }
        SpvBuilder::push(&mut b.body, OP_RETURN, &[]);
        SpvBuilder::push(&mut b.body, OP_FUNCTION_END, &[]);

        let raw = b.finish();
        validate_spirv(&raw).expect("fuzz spv_opt raw valid");
        let opt = optimize_spirv_with_stats(raw)
            .expect("fuzz spv_opt optimize")
            .0;
        validate_spirv(&opt).expect("fuzz spv_opt opt valid");
        let oi = decode_spv_insts(&opt);
        assert_eq!(count_op(&oi, OP_ATOMIC_I_ADD), expect_atomics);
        assert_eq!(count_op(&oi, OP_STORE), expect_stores);
        assert_eq!(
            count_op(&oi, OP_DEMOTE_TO_HELPER_INVOCATION),
            expect_demotes
        );
        assert_eq!(count_op(&oi, OP_IS_HELPER_INVOCATION_EXT), expect_helpers);
        assert!(count_op(&oi, OP_COPY_OBJECT) >= expect_protected_copies);
    }

    // 4. 700 deterministic HLSL & mutated DXIL container fuzz variants.
    let base_dxil_ps = build_m8_dxil_pixel_dxbc();
    for i in 0..700u32 {
        if i < 200 {
            let ops = ["+", "-", "*"];
            let op = ops[rng.next_usize(ops.len())];
            let k = (i % 17) as f32 * 0.25 + 0.5;
            let src = format!(
                "Texture2D<float4> gTex : register(t0);\n\
                 SamplerState gSmp : register(s0);\n\
                 float4 main(float2 uv : TEXCOORD0) : SV_TARGET {{\n\
                     float4 c = gTex.Sample(gSmp, uv);\n\
                     if (c.a < 0.05) discard;\n\
                     float4 d = ddx(c) {op} ddy(c) * {k};\n\
                     return c + d;\n\
                 }}"
            );
            let opts = HlslCompileOptions {
                source_name: "fuzz340.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            };
            if let Ok(dxbc) = compile_hlsl_to_dxbc(&src, &opts) {
                let (c, _) = compile_dxbc_to_spirv(
                    &dxbc,
                    "fuzz340",
                    WaveTarget::Wave32,
                    None,
                    (0x10DE, 0x2803, 1),
                    None,
                )
                .expect("HLSL fuzz SM5->SPIR-V");
                validate_spirv(&c.spirv.words).expect("HLSL fuzz raw valid");
                let opt = optimize_spirv_with_stats(c.spirv.words)
                    .expect("HLSL fuzz opt")
                    .0;
                validate_spirv(&opt).expect("HLSL fuzz opt valid");
            }
        } else {
            let mut_bytes = rng.mutate_bytes(&base_dxil_ps);
            if let Ok((c, _)) = compile_dxil_to_spirv(
                &mut_bytes,
                "fuzz_dxil_mut",
                WaveTarget::Wave32,
                None,
                (0x10DE, 0x2803, 1),
                None,
            ) {
                validate_spirv(&c.spirv.words).expect("mutated DXIL raw valid");
                let opt = optimize_spirv_with_stats(c.spirv.words)
                    .expect("mutated DXIL opt")
                    .0;
                validate_spirv(&opt).expect("mutated DXIL opt valid");
            }
        }
    }
}
