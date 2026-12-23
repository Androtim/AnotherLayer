use super::*;

/// Packs a raw LLVM 3.7 bitcode stream into a standard DXBC `DXIL` chunk payload.
#[must_use]
pub fn wrap_bitcode_as_dxil_chunk(
    stage: DxbcProgramStage,
    sm_major: u8,
    sm_minor: u8,
    bitcode: &[u8],
) -> Vec<u8> {
    let stage_raw: u16 = match stage {
        DxbcProgramStage::Pixel => 0,
        DxbcProgramStage::Vertex => 1,
        DxbcProgramStage::Geometry => 2,
        DxbcProgramStage::Hull => 3,
        DxbcProgramStage::Domain => 4,
        DxbcProgramStage::Compute => 5,
        DxbcProgramStage::Library => 6,
        DxbcProgramStage::Mesh => 13,
        DxbcProgramStage::Amplification => 14,
    };
    let ver = (u32::from(stage_raw) << 16) | (u32::from(sm_major) << 4) | u32::from(sm_minor);
    let mut padded_bc = bitcode.to_vec();
    while (padded_bc.len() % 4) != 0 {
        padded_bc.push(0);
    }
    let total_bytes = 24 + padded_bc.len();
    let size_u32 = (total_bytes / 4) as u32;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&size_u32.to_le_bytes());
    out.extend_from_slice(&crate::dxbc::DXIL_PROGRAM_MAGIC.to_le_bytes());
    out.extend_from_slice(&0x0000_0100u32.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes()); // offset from &DxilMagic (byte 8) -> byte 24
    out.extend_from_slice(&(padded_bc.len() as u32).to_le_bytes());
    out.extend_from_slice(&padded_bc);
    out
}

// ---- Pure-Rust LLVM 3.7 Bitcode Writer (used for synthetic DXIL conformance tests & live GPU probes) ----

/// Minimal spec-compliant LLVM 3.7 bitstream writer supporting subblocks, abbreviations, and `VBR` records.
pub struct BitcodeWriter {
    bytes: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
}

impl Default for BitcodeWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl BitcodeWriter {
    /// Initializes an LLVM 3.7 bitcode stream starting with `BC\xc0\xde`.
    #[must_use]
    pub fn new() -> Self {
        let mut w = Self {
            bytes: Vec::with_capacity(512),
            cur_byte: 0,
            cur_bits: 0,
        };
        w.bytes
            .extend_from_slice(&DXIL_LLVM_BITCODE_MAGIC.to_le_bytes());
        w
    }

    pub fn write_bits(&mut self, val: u64, width: u32) {
        for i in 0..width {
            let b = ((val >> i) & 1) as u8;
            self.cur_byte |= b << self.cur_bits;
            self.cur_bits += 1;
            if self.cur_bits == 8 {
                self.bytes.push(self.cur_byte);
                self.cur_byte = 0;
                self.cur_bits = 0;
            }
        }
    }

    pub fn write_vbr(&mut self, mut val: u64, width: u32) {
        let shift = width - 1;
        let mask = (1u64 << shift) - 1;
        let cont = 1u64 << shift;
        loop {
            let chunk = val & mask;
            val >>= shift;
            if val == 0 {
                self.write_bits(chunk, width);
                break;
            } else {
                self.write_bits(chunk | cont, width);
            }
        }
    }

    pub fn align_32(&mut self) {
        if self.cur_bits != 0 {
            self.bytes.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
        while (self.bytes.len() % 4) != 0 {
            self.bytes.push(0);
        }
    }

    pub fn enter_subblock(&mut self, parent_abw: u32, block_id: u32, new_abw: u32) -> usize {
        self.write_bits(u64::from(ENTER_SUBBLOCK), parent_abw);
        self.write_vbr(u64::from(block_id), 8);
        self.write_vbr(u64::from(new_abw), 4);
        self.align_32();
        let len_byte_pos = self.bytes.len();
        self.bytes.extend_from_slice(&0u32.to_le_bytes());
        len_byte_pos
    }

    pub fn end_subblock(&mut self, abw: u32, len_byte_pos: usize) {
        self.write_bits(u64::from(END_BLOCK), abw);
        self.align_32();
        let words = ((self.bytes.len() - (len_byte_pos + 4)) / 4) as u32;
        self.bytes[len_byte_pos..len_byte_pos + 4].copy_from_slice(&words.to_le_bytes());
    }

    pub fn write_unabbrev(&mut self, abw: u32, code: u32, ops: &[u64]) {
        self.write_bits(u64::from(UNABBREV_RECORD), abw);
        self.write_vbr(u64::from(code), 6);
        self.write_vbr(ops.len() as u64, 6);
        for &op in ops {
            self.write_vbr(op, 6);
        }
    }

    pub fn write_abbrev_string_def(&mut self, abw: u32, code_lit: u64) {
        self.write_bits(u64::from(DEFINE_ABBREV), abw);
        self.write_vbr(3, 5); // 3 ops: Literal(code), Array, Char6
        self.write_bits(1, 1);
        self.write_vbr(code_lit, 8);
        self.write_bits(0, 1);
        self.write_bits(3, 3); // Array
        self.write_bits(0, 1);
        self.write_bits(4, 3); // Char6
    }

    pub fn write_abbrev_char6_record(&mut self, abw: u32, abbrev_id: u32, text: &str) {
        self.write_bits(u64::from(abbrev_id), abw);
        self.write_vbr(text.len() as u64, 6);
        for &b in text.as_bytes() {
            let c6 = match b {
                b'a'..=b'z' => b - b'a',
                b'A'..=b'Z' => 26 + (b - b'A'),
                b'0'..=b'9' => 52 + (b - b'0'),
                b'.' => 62,
                _ => 63,
            };
            self.write_bits(u64::from(c6), 6);
        }
    }

    pub fn write_abbrev_blob_def(&mut self, abw: u32, code_lit: u64) {
        self.write_bits(u64::from(DEFINE_ABBREV), abw);
        self.write_vbr(2, 5); // Literal(code), Blob
        self.write_bits(1, 1);
        self.write_vbr(code_lit, 8);
        self.write_bits(0, 1);
        self.write_bits(5, 3); // Blob
    }

    pub fn write_abbrev_blob_record(&mut self, abw: u32, abbrev_id: u32, blob: &[u8]) {
        self.write_bits(u64::from(abbrev_id), abw);
        self.write_vbr(blob.len() as u64, 6);
        self.align_32();
        self.bytes.extend_from_slice(blob);
        self.align_32();
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.align_32();
        self.bytes
    }
}

pub(super) fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

pub(super) fn write_str_rec(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abw, code, &ops);
}

/// Builds a synthetic SM6.0 DXIL Vertex Shader (`DXBC` container) verifying `loadInput`,
/// `cbufferLoadLegacy`, `dot4`, `tertiary FMad`, and `storeOutput`.
#[must_use]
pub fn build_m8_dxil_vertex_dxbc() -> Vec<u8> {
    let isgn = crate::dxbc::encode_dxbc_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
    ]);
    let osgn = crate::dxbc::encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
    ]);

    // Types:
    // 0: void, 1: float, 2: i32, 3: i8, 4: i1, 5: %dx.types.Handle, 6: %dx.types.CBufRet.f32
    // 7: fn void(), 8: ptr fn_void, 9: fn f32(i32, i32, i32, i8, i32), 10: fn void(i32, i32, i32, i8, f32)
    // 11: fn Handle(i32, i8, i32, i32, i1), 12: fn CBufRet(i32, Handle, i32),
    // 13: fn f32(i32, f32..x8) [dot4], 14: fn f32(i32, f32, f32, f32) [fmad]
    let mut w = BitcodeWriter::new();
    // BLOCKINFO defining Char6 metadata string abbrev for METADATA_BLOCK
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]); // Relative value IDs

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.CBufRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 8: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 9: loadInput
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 10: storeOutput
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 3, 2, 2, 4]); // 11: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2]); // 12: cbufferLoadLegacy
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1]); // 13: dot4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 1, 1]); // 14: fmad
    w.end_subblock(4, tb);

    // Module functions:
    // val 0: main (def), val 1: loadInput, val 2: storeOutput, val 3: createHandle, val 4: cbLoad, val 5: dot4, val 6: fmad
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 1
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 2
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 3
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 4
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 5
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 6

    // Module constants:
    // 7: i32 0, 8: i32 1, 9: i32 2, 10: i32 4, 11: i32 5, 12: i32 46 (FMad), 13: i32 56 (Dot4), 14: i32 57 (CreateHandle), 15: i32 59 (CBufLoad)
    // 16: i32 6, 17: i8 0, 18: i8 1, 19: i8 2, 20: i8 3, 21: i1 0, 22: f32 1.0, 23: f32 0.0
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    for iv in [0, 1, 2, 4, 5, 46, 56, 57, 59, 6] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    for iv in [0, 1, 2, 3] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 21
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 22
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0]); // 23
    w.end_subblock(4, cb);

    // Value symtab
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "main"),
        (1, "dx.op.loadInput.f32"),
        (2, "dx.op.storeOutput.f32"),
        (3, "dx.op.createHandle"),
        (4, "dx.op.cbufferLoadLegacy.f32"),
        (5, "dx.op.dot4.f32"),
        (6, "dx.op.tertiary.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    // Function body (cur_val_id starts at 24)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 24u64;
    let rel = |c: u64, id: u64| c - id;
    // 24: h = createHandle(57, i8 2(CBV), i32 0, i32 0, i1 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 14),
            rel(cur, 19),
            rel(cur, 7),
            rel(cur, 7),
            rel(cur, 21),
        ],
    );
    let h_cb = cur;
    cur += 1;
    // 25: cb = cbufferLoadLegacy(59, h_cb, i32 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 4), rel(cur, 15), rel(cur, h_cb), rel(cur, 7)],
    );
    let cb_ret = cur;
    cur += 1;
    // 26: cb_scale = extractvalue cb_ret, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, cb_ret), 0]);
    let cb_scale = cur;
    cur += 1;
    // 27..30: loadInput pos x,y,z,w (sig 0, col 0..3)
    let mut pos_ids = [0u64; 4];
    for (c_idx, dst) in pos_ids.iter_mut().enumerate() {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 10),
                rel(cur, 7),
                rel(cur, 7),
                rel(cur, 17 + c_idx as u64),
                rel(cur, 7),
            ],
        );
        *dst = cur;
        cur += 1;
    }
    // 31..32: loadInput uv x,y (sig 1, col 0..1)
    let mut uv_ids = [0u64; 2];
    for (c_idx, dst) in uv_ids.iter_mut().enumerate() {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 10),
                rel(cur, 8),
                rel(cur, 7),
                rel(cur, 17 + c_idx as u64),
                rel(cur, 7),
            ],
        );
        *dst = cur;
        cur += 1;
    }
    // 33: d = dot4(56, pos_x, pos_y, pos_z, pos_w, 1.0, 0.0, 0.0, 0.0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 5),
            rel(cur, 13),
            rel(cur, pos_ids[0]),
            rel(cur, pos_ids[1]),
            rel(cur, pos_ids[2]),
            rel(cur, pos_ids[3]),
            rel(cur, 22),
            rel(cur, 23),
            rel(cur, 23),
            rel(cur, 23),
        ],
    );
    let dot_id = cur;
    cur += 1;
    // 34: scaled_x = fmad(46, dot_id, cb_scale, 0.0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 6),
            rel(cur, 12),
            rel(cur, dot_id),
            rel(cur, cb_scale),
            rel(cur, 23),
        ],
    );
    let scaled_x = cur;
    cur += 1;
    // storeOutput SV_Position (sig 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 7),
            rel(cur, 7),
            rel(cur, 17),
            rel(cur, scaled_x),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 7),
            rel(cur, 7),
            rel(cur, 18),
            rel(cur, pos_ids[1]),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 7),
            rel(cur, 7),
            rel(cur, 19),
            rel(cur, pos_ids[2]),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 7),
            rel(cur, 7),
            rel(cur, 20),
            rel(cur, pos_ids[3]),
        ],
    );
    // storeOutput UV (sig 1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 8),
            rel(cur, 7),
            rel(cur, 17),
            rel(cur, uv_ids[0]),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 8),
            rel(cur, 7),
            rel(cur, 18),
            rel(cur, uv_ids[1]),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Metadata block
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    w.write_abbrev_char6_record(4, 4, "vs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 2: i32 0
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: !{!"vs", 6, 0}
    w.write_abbrev_char6_record(4, 4, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 6: i32 1
                                                  // CBV res record: [id=0, undef=0, name=md4, space=0(md2), reg=0(md2), count=1(md6), size=64]
    w.write_unabbrev(4, METADATA_NODE, &[3, 0, 5, 3, 3, 7, 7]); // md 7: cbv0
    w.write_unabbrev(4, METADATA_NODE, &[8]); // md 8: cbvs list
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 9, 0]); // md 9: !{null, null, cbvs, null}
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 10, 0]); // md 10: entry point tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    w.end_subblock(4, mdb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Vertex, 6, 0, &bitcode);
    crate::dxbc::build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil_chunk)])
}

/// Builds a synthetic SM6.0 DXIL Pixel Shader (`DXBC` container) verifying `sample`, `unary`
/// (`Sin`, `Saturate`), `binary` (`FMax`), `discard`, and `storeOutput`.
#[must_use]
pub fn build_m8_dxil_pixel_dxbc() -> Vec<u8> {
    let isgn = crate::dxbc::encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
    ]);
    let osgn = crate::dxbc::encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);

    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 9: loadInput
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 10: storeOutput
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 3, 2, 2, 4]); // 11: createHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 12: sample
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1]); // 13: unary.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 1]); // 14: binary.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 4]); // 15: discard
    w.end_subblock(4, tb);

    // 0: main, 1: loadInput, 2: storeOutput, 3: createHandle, 4: sample, 5: unary, 6: binary, 7: discard
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]);

    // Constants starting at 8:
    // 8:0, 9:1, 10:4, 11:5, 12:12(Cos), 13:13(Sin), 14:7(Sat), 15:35(FMax), 16:57(CH), 17:60(Sample), 18:82(Discard)
    // 19: i8 0, 20: i8 1, 21: i8 2, 22: i8 3, 23: i1 0, 24: f32 0.0, 25: f32 1.0, 26: f32 -1.0
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for iv in [0, 1, 4, 5, 12, 13, 7, 35, 57, 60, 82] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    for iv in [0, 1, 2, 3] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 23
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0]); // 24: 0.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 25: 1.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from((-1.0f32).to_bits())]); // 26: -1.0
    w.end_subblock(4, cb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "main"),
        (1, "dx.op.loadInput.f32"),
        (2, "dx.op.storeOutput.f32"),
        (3, "dx.op.createHandle"),
        (4, "dx.op.sample.f32"),
        (5, "dx.op.unary.f32"),
        (6, "dx.op.binary.f32"),
        (7, "dx.op.discard"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 27u64;
    let rel = |c: u64, id: u64| c - id;

    // 27: t0 handle (cls=0 -> i8 0 = id 19)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 16),
            rel(cur, 19),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 23),
        ],
    );
    let h_t0 = cur;
    cur += 1;
    // 28: s0 handle (cls=3 -> i8 3 = id 22)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 16),
            rel(cur, 22),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 23),
        ],
    );
    let h_s0 = cur;
    cur += 1;
    // 29, 30: loadInput uv (sig 1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 10),
            rel(cur, 9),
            rel(cur, 8),
            rel(cur, 19),
            rel(cur, 8),
        ],
    );
    let u = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 10),
            rel(cur, 9),
            rel(cur, 8),
            rel(cur, 20),
            rel(cur, 8),
        ],
    );
    let v = cur;
    cur += 1;
    // 31: fcmp OLT u, 0.0 -> discard
    w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, u), rel(cur, 24), 4]);
    let cmp_disc = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 7), rel(cur, 18), rel(cur, cmp_disc)],
    );
    // 32: tex = sample(60, h_t0, h_s0, u, v, 0, 0, 0, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, 17),
            rel(cur, h_t0),
            rel(cur, h_s0),
            rel(cur, u),
            rel(cur, v),
            rel(cur, 24),
            rel(cur, 24),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 24),
        ],
    );
    let tex_ret = cur;
    cur += 1;
    // 33, 34, 35: extract rgb
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, tex_ret), 0]);
    let tr = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, tex_ret), 1]);
    let tg = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, tex_ret), 2]);
    let tb_c = cur;
    cur += 1;
    // 36: sin(tr), 37: fmax(sin, tr), 38: saturate(37)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 5), rel(cur, 13), rel(cur, tr)],
    );
    let sin_r = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 6),
            rel(cur, 15),
            rel(cur, sin_r),
            rel(cur, tr),
        ],
    );
    let max_r = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 5), rel(cur, 14), rel(cur, max_r)],
    );
    let sat_r = cur;
    cur += 1;
    // storeOutput SV_Target0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 19),
            rel(cur, sat_r),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 20),
            rel(cur, tg),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 21),
            rel(cur, tb_c),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 11),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 22),
            rel(cur, 25),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 2: i32 0
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: ps 6.0
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // md 6: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 7: i32 0
                                                  // tex2d shape=2 -> md8: i32 2? Let's encode i32 2 as const or reuse metadata node with 0 default shape=2
    w.write_unabbrev(4, METADATA_NODE, &[3, 0, 5, 3, 3, 7]); // md 8: srv0 (default shape=2)
    w.write_unabbrev(4, METADATA_NODE, &[3, 0, 5, 3, 3, 7]); // md 9: sampler0
    w.write_unabbrev(4, METADATA_NODE, &[9]); // md 10: srvs
    w.write_unabbrev(4, METADATA_NODE, &[10]); // md 11: samplers
    w.write_unabbrev(4, METADATA_NODE, &[11, 0, 0, 12]); // md 12: resources
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 13, 0]); // md 13: ep
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
    w.end_subblock(4, mdb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &bitcode);
    crate::dxbc::build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil_chunk)])
}

/// Builds a synthetic SM6.0 DXIL Compute Shader (`DXBC` container) verifying `threadId`,
/// `groupId`, `cbufferLoadLegacy`, `bufferLoad`, `if/else` + `phi`, `barrier`, and `bufferStore`
/// on `t0` -> `u0` (with `[numthreads(8, 1, 1)]`).
#[must_use]
pub fn build_m8_dxil_compute_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.CBufRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 3, 2, 2, 4]); // 10: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 5, 2]); // 11: cbufferLoadLegacy
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 12: threadId / groupId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2]); // 13: bufferLoad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 1, 1, 1, 1, 3]); // 14: bufferStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2]); // 15: barrier
    w.end_subblock(4, tb);

    // 0: main, 1: createHandle, 2: cbLoad, 3: threadId, 4: groupId, 5: bufLoad, 6: bufStore, 7: barrier
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]);

    // Constants starting at 8:
    // 8:0, 9:1, 10:4, 11:6, 12:8, 13:11(BufShape), 14:57, 15:59, 16:68, 17:69, 18:80, 19:93, 20:94
    // 21: i8 0, 22: i8 1, 23: i8 2, 24: i8 15, 25: i1 0, 26: f32 1.0, 27: f32 2.0
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for iv in [0, 1, 4, 6, 8, 11, 57, 59, 68, 69, 80, 93, 94] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    for iv in [0, 1, 2, 15] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 25
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 26: 1.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]); // 27: 2.0
    w.end_subblock(4, cb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.cbufferLoadLegacy.f32"),
        (3, "dx.op.threadId.i32"),
        (4, "dx.op.groupId.i32"),
        (5, "dx.op.bufferLoad.f32"),
        (6, "dx.op.bufferStore.f32"),
        (7, "dx.op.barrier"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    // Multi-block function (entry 0 -> true 1 / false 2 -> merge 3) with PHI + barrier + bufferStore!
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[4]);
    let mut cur = 28u64;
    let rel = |c: u64, id: u64| c - id;

    // BB 0:
    // 28: tid = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 3), rel(cur, 19), rel(cur, 8)],
    );
    let tid = cur;
    cur += 1;
    // 29: gid = groupId(94, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 4), rel(cur, 20), rel(cur, 8)],
    );
    let gid = cur;
    cur += 1;
    // 30: h_cb = createHandle(57, i8 2, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 14),
            rel(cur, 23),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 25),
        ],
    );
    let h_cb = cur;
    cur += 1;
    // 31: h_srv = createHandle(57, i8 0, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 14),
            rel(cur, 21),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 25),
        ],
    );
    let h_srv = cur;
    cur += 1;
    // 32: h_uav = createHandle(57, i8 1, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 14),
            rel(cur, 22),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 25),
        ],
    );
    let h_uav = cur;
    cur += 1;
    // 33: cb = cbLoad(59, h_cb, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, 15), rel(cur, h_cb), rel(cur, 8)],
    );
    let cb_ret = cur;
    cur += 1;
    // 34: mul_k = extractvalue cb, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, cb_ret), 0]);
    let mul_k = cur;
    cur += 1;
    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferload
    // 35: Both raw buffers address one 32-bit value per thread in bytes.
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, tid), rel(cur, 10), 2]); // tid * 4
    let byte_offset = cur;
    cur += 1;
    // 36: srv_ret = bufferLoad(68, h_srv, byte_offset, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 5),
            rel(cur, 16),
            rel(cur, h_srv),
            rel(cur, byte_offset),
            rel(cur, 8),
        ],
    );
    let srv_ret = cur;
    cur += 1;
    // 37: in_val = extractvalue srv_ret, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, srv_ret), 0]);
    let in_val = cur;
    cur += 1;
    // 38: cond = icmp eq(32) gid, 0
    w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, gid), rel(cur, 8), 32]);
    let cond = cur;
    cur += 1;
    // cond_br bb1, bb2, cond
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, cond)]);

    // BB 1: 39: v1 = in_val * mul_k + 1.0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, in_val), rel(cur, mul_k), 2],
    ); // BINOP_MUL (FMul)
    let m1 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, m1), rel(cur, 26), 0]); // BINOP_ADD (FAdd + 1.0)
    let t_res = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);

    // BB 2: 41: v2 = in_val + 2.0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, in_val), rel(cur, 27), 0],
    ); // BINOP_ADD (FAdd + 2.0)
    let f_res = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);

    // BB 3: 42: phi float [t_res, 1], [f_res, 2] -> barrier -> bufferStore(u0, byte_offset, 0, phi, 0, 0, 0, mask=1)
    let phi_delta_t = encode_signed_vbr((cur - t_res) as i64);
    let phi_delta_f = encode_signed_vbr((cur - f_res) as i64);
    w.write_unabbrev(4, FUNC_CODE_INST_PHI, &[1, phi_delta_t, 1, phi_delta_f, 2]);
    let merged = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 7), rel(cur, 18), rel(cur, 9)],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 6),
            rel(cur, 17),
            rel(cur, h_uav),
            rel(cur, byte_offset),
            rel(cur, 8),
            rel(cur, merged),
            rel(cur, merged),
            rel(cur, merged),
            rel(cur, merged),
            rel(cur, 22),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 2: i32 0
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: cs 6.0
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // md 6: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // md 7: i32 4
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // md 8: i32 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // md 9: i32 11 (RawBuffer)
                                                   // md 10: numthreads tag (4) + md 11: !{8, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[9, 7, 7]); // md 10: !{8, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[8, 11]); // md 11: props [4, !{8,1,1}]
                                                  // md 12: srv0 [0, null, "t0", 0, 0, 1, shape=11]
    w.write_unabbrev(4, METADATA_NODE, &[3, 0, 5, 3, 3, 7, 10]); // md 12
                                                                 // md 13: uav0 [0, null, "u0", 0, 0, 1, shape=11]
    w.write_unabbrev(4, METADATA_NODE, &[3, 0, 5, 3, 3, 7, 10]); // md 13
                                                                 // md 14: cbv0
    w.write_unabbrev(4, METADATA_NODE, &[3, 0, 5, 3, 3, 7]); // md 14
    w.write_unabbrev(4, METADATA_NODE, &[13]); // md 15: srvs
    w.write_unabbrev(4, METADATA_NODE, &[14]); // md 16: uavs
    w.write_unabbrev(4, METADATA_NODE, &[15]); // md 17: cbvs
    w.write_unabbrev(4, METADATA_NODE, &[16, 17, 18, 0]); // md 18: res
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 19, 12]); // md 19: ep
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[19]);
    w.end_subblock(4, mdb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bitcode);
    crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds a pure-Rust DXIL `lib_6_3` raytracing library container exporting
/// `MyRaygenShader`, `MyClosestHitShader`, and `MyMissShader` (with MSVC mangled
/// metadata symbols) for CPU/GPU DXR tests without external HLSL compilers.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_m10_dxil_raytracing_lib_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..23):
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[24]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.RayPayload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 6
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "struct.BuiltInTriangleIntersectionAttributes",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 7
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "struct.RaytracingAccelerationStructure",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "class.RWTexture2D");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 9
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 10: Scene*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 11: RenderTarget*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 12: Payload*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 13: Attrib*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 0]); // 14: float*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 15: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 12, 13]); // 16: chs(Payload*, Attrib*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 12]); // 17: miss(Payload*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 8]); // 18: createHandleForLib(i32, Scene)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 9]); // 19: createHandleForLib(i32, UAV)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 20: dispatchRaysIndex
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 21: dispatchRaysDimensions
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 5, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 12],
    ); // 22: traceRay
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 1, 1, 1, 1, 3]); // 23: textureStore
    w.end_subblock(4, tb);

    // Globals (0..1) and functions (2..10):
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[10, 0, 0, 0, 0, 0]); // 0: @Scene
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[11, 0, 0, 0, 0, 0]); // 1: @RenderTarget
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 0, 0]); // 2: MyRaygenShader
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 0, 0]); // 3: MyClosestHitShader
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 0, 0]); // 4: MyMissShader
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 5: createHandleForLib.as
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 6: createHandleForLib.uav
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 1, 0]); // 7: dispatchRaysIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 8: dispatchRaysDimensions
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[22, 0, 1, 0]); // 9: traceRay
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[23, 0, 1, 0]); // 10: textureStore

    // Module constants (11..37):
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    for iv in [
        0i64, 1, 2, 3, 6, 7, 8, 9, 10, 11, 16, 67, 145, 146, 157, 160, 255,
    ] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    // 11:0, 12:1, 13:2, 14:3, 15:6, 16:7, 17:8, 18:9, 19:10, 20:11, 21:16, 22:67, 23:145, 24:146, 25:157, 26:160, 27:255
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 28: i8 15
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    for fv in [0.0f32, 0.2, 0.5, 0.8, 1.0, 2.0, -1.0, 0.001, 100.0] {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(fv.to_bits())]);
    }
    // 29:0.0, 30:0.2, 31:0.5, 32:0.8, 33:1.0, 34:2.0, 35:-1.0, 36:0.001, 37:100.0
    w.end_subblock(4, cb);

    let rg_mangled = "\u{1}?MyRaygenShader@@YAXXZ";
    let ch_mangled =
        "\u{1}?MyClosestHitShader@@YAXURayPayload@@UBuiltInTriangleIntersectionAttributes@@@Z";
    let ms_mangled = "\u{1}?MyMissShader@@YAXURayPayload@@@Z";

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "Scene"),
        (1, "RenderTarget"),
        (2, rg_mangled),
        (3, ch_mangled),
        (4, ms_mangled),
        (
            5,
            "dx.op.createHandleForLib.struct.RaytracingAccelerationStructure",
        ),
        (6, "dx.op.createHandleForLib.class.RWTexture2D"),
        (7, "dx.op.dispatchRaysIndex.i32"),
        (8, "dx.op.dispatchRaysDimensions.i32"),
        (9, "dx.op.traceRay.struct.RayPayload"),
        (10, "dx.op.textureStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    // Body 0: MyRaygenShader (0 args, cur starts at 38)
    let fb0 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 38u64;
    let rel = |c: u64, id: u64| c - id;
    w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[6, 2, 12, 3]); // 38: payload
    let payload = cur;
    cur += 1;
    let mut pl_ptrs = [0u64; 4];
    for i in 0..4u64 {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 6, rel(cur, payload), rel(cur, 11), rel(cur, 11 + i)],
        );
        pl_ptrs[i as usize] = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, pl_ptrs[i as usize]), rel(cur, 29), 0, 0],
        );
    }
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 7), rel(cur, 23), rel(cur, 11)],
    );
    let px = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 7), rel(cur, 23), rel(cur, 12)],
    );
    let py = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 8), rel(cur, 24), rel(cur, 11)],
    );
    let dx = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 8), rel(cur, 24), rel(cur, 12)],
    );
    let dy = cur;
    cur += 1;
    // CAST UIToFP (5)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, px), 1, 5]);
    let fpx = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, py), 1, 5]);
    let fpy = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, dx), 1, 5]);
    let fdx = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, dy), 1, 5]);
    let fdy = cur;
    cur += 1;
    // ndc_x = ((fpx + 0.5) / fdx) * 2.0 - 1.0
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, fpx), rel(cur, 31), 0]);
    let pxc = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, fpy), rel(cur, 31), 0]);
    let pyc = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, pxc), rel(cur, fdx), 4]);
    let ux = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, pyc), rel(cur, fdy), 4]);
    let vy = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, ux), rel(cur, 34), 2]);
    let ux2 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, vy), rel(cur, 34), 2]);
    let vy2 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, ux2), rel(cur, 33), 1]);
    let ndcx = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, 33), rel(cur, vy2), 1]);
    let ndcy = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 0), 8, 0, 0]);
    let scene_val = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 5), rel(cur, 26), rel(cur, scene_val)],
    );
    let h_as = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 1), 9, 0, 0]);
    let uav_val = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 6), rel(cur, 26), rel(cur, uav_val)],
    );
    let h_uav = cur;
    cur += 1;
    // traceRay(157, h_as, 0, 255, 0, 1, 0, ndcx, ndcy, -1.0, 0.001, 0.0, 0.0, 1.0, 100.0, payload)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 9),
            rel(cur, 25),
            rel(cur, h_as),
            rel(cur, 11),
            rel(cur, 27),
            rel(cur, 11),
            rel(cur, 12),
            rel(cur, 11),
            rel(cur, ndcx),
            rel(cur, ndcy),
            rel(cur, 35),
            rel(cur, 36),
            rel(cur, 29),
            rel(cur, 29),
            rel(cur, 33),
            rel(cur, 37),
            rel(cur, payload),
        ],
    );
    let mut loaded = [0u64; 4];
    for i in 0..4 {
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, pl_ptrs[i]), 1, 0, 0]);
        loaded[i] = cur;
        cur += 1;
    }
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 10),
            rel(cur, 22),
            rel(cur, h_uav),
            rel(cur, px),
            rel(cur, py),
            rel(cur, 11),
            rel(cur, loaded[0]),
            rel(cur, loaded[1]),
            rel(cur, loaded[2]),
            rel(cur, loaded[3]),
            rel(cur, 28),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb0);

    // Body 1: MyClosestHitShader (args: 38=%payload, 39=%attrib; cur starts at 40)
    let fb1 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur1 = 40u64;
    let ch_vals = [33u64, 30, 29, 33]; // (1.0, 0.2, 0.0, 1.0)
    for (i, &cval) in ch_vals.iter().enumerate() {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 6, rel(cur1, 38), rel(cur1, 11), rel(cur1, 11 + i as u64)],
        );
        let ptr_i = cur1;
        cur1 += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur1, ptr_i), rel(cur1, cval), 0, 0],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb1);

    // Body 2: MyMissShader (args: 38=%payload; cur starts at 39)
    let fb2 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur2 = 39u64;
    let ms_vals = [29u64, 30, 32, 33]; // (0.0, 0.2, 0.8, 1.0)
    for (i, &cval) in ms_vals.iter().enumerate() {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 6, rel(cur2, 38), rel(cur2, 11), rel(cur2, 11 + i as u64)],
        );
        let ptr_i = cur2;
        cur2 += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur2, ptr_i), rel(cur2, cval), 0, 0],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb2);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // 2: i32 3
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: dx.shaderModel
    w.write_unabbrev(4, METADATA_VALUE, &[10, 0]); // 4: @Scene
    write_str_rec(&mut w, 4, METADATA_STRING, "Scene"); // 5
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 6: i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 7: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 21]); // 8: i32 16 (RTAS)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // 9: i32 2 (Tex2D)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 18]); // 10: i32 9 (f32 elem)
    w.write_unabbrev(4, METADATA_NODE, &[7, 11]); // 11: !{i32 0, i32 9}
    w.write_unabbrev(4, METADATA_NODE, &[7, 5, 6, 7, 7, 8, 9, 0]); // 12: srv0 (@Scene)
    w.write_unabbrev(4, METADATA_VALUE, &[11, 1]); // 13: @RenderTarget
    write_str_rec(&mut w, 4, METADATA_STRING, "RenderTarget"); // 14
    w.write_unabbrev(4, METADATA_NODE, &[7, 14, 15, 7, 7, 8, 10, 7, 7, 7, 12]); // 15: uav0 (@RenderTarget)
    w.write_unabbrev(4, METADATA_NODE, &[13]); // 16: srvs
    w.write_unabbrev(4, METADATA_NODE, &[16]); // 17: uavs
    w.write_unabbrev(4, METADATA_NODE, &[17, 18, 0, 0]); // 18: res
    w.write_unabbrev(4, METADATA_VALUE, &[2, 17]); // 19: i32 8 (ShaderKind)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 20: i32 7 (RayGen)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 19]); // 21: i32 10 (ClosestHit)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 20]); // 22: i32 11 (Miss)
    w.write_unabbrev(4, METADATA_NODE, &[20, 21]); // 23: rg props
    w.write_unabbrev(4, METADATA_NODE, &[20, 22]); // 24: ch props
    w.write_unabbrev(4, METADATA_NODE, &[20, 23]); // 25: ms props
    w.write_unabbrev(4, METADATA_VALUE, &[15, 2]); // 26: fn MyRaygenShader
    write_str_rec(&mut w, 4, METADATA_STRING, rg_mangled); // 27
    w.write_unabbrev(4, METADATA_NODE, &[27, 28, 0, 19, 24]); // 28: ep rg
    w.write_unabbrev(4, METADATA_VALUE, &[16, 3]); // 29: fn MyClosestHitShader
    write_str_rec(&mut w, 4, METADATA_STRING, ch_mangled); // 30
    w.write_unabbrev(4, METADATA_NODE, &[30, 31, 0, 19, 25]); // 31: ep ch
    w.write_unabbrev(4, METADATA_VALUE, &[17, 4]); // 32: fn MyMissShader
    write_str_rec(&mut w, 4, METADATA_STRING, ms_mangled); // 33
    w.write_unabbrev(4, METADATA_NODE, &[33, 34, 0, 19, 26]); // 34: ep ms
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[18]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[28, 31, 34]);
    w.end_subblock(4, mdb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Library, 6, 3, &bitcode);
    crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}
