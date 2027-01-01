//! AMD RDNA2 (GFX10.3) machine-word instruction decoder and test encoder.
//!
//! Grounded strictly in the public AMD RDNA 2 Instruction Set Architecture Reference Guide.
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/

use al_core::AlError;

/// AMD RDNA2 encoding format family.
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rdna2Format {
    Sop2,
    Sop1,
    Sopc,
    Sopp,
    Sopk,
    Vop2,
    Vop1,
    Vop3,
    Vopc,
    Smem,
    Mubuf,
    Global,
    Mimg,
    Exp,
}

/// Decoded RDNA2 register / inline constant / 32-bit literal operand.
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rdna2Operand {
    Sgpr(u8),
    Vgpr(u8),
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    M0,
    Scc,
    InlineInt(i32),
    InlineFloatBits(u32),
    Literal32(u32),
    RawSpecial(u16),
}

impl Rdna2Operand {
    /// Decodes a 9-bit RDNA2 operand (`0..=255` scalar/const/literal, `256..=511` VGPR).
    #[must_use]
    pub fn from_src9(code: u16, literal: Option<u32>) -> Self {
        if code >= 256 {
            return Self::Vgpr((code - 256) as u8);
        }
        Self::from_ssrc8(code as u8, literal)
    }

    /// Decodes an 8-bit RDNA2 scalar operand (`0..=105` SGPR, special regs, inline constants, literal `0xFF`).
    #[must_use]
    pub fn from_ssrc8(code: u8, literal: Option<u32>) -> Self {
        match code {
            0..=105 => Self::Sgpr(code),
            106 => Self::VccLo,
            107 => Self::VccHi,
            124 => Self::M0,
            126 => Self::ExecLo,
            127 => Self::ExecHi,
            128 => Self::InlineInt(0),
            129..=192 => Self::InlineInt(i32::from(code - 128)),
            193..=208 => Self::InlineInt(-i32::from(code - 192)),
            240 => Self::InlineFloatBits(0.5f32.to_bits()),
            241 => Self::InlineFloatBits((-0.5f32).to_bits()),
            242 => Self::InlineFloatBits(1.0f32.to_bits()),
            243 => Self::InlineFloatBits((-1.0f32).to_bits()),
            244 => Self::InlineFloatBits(2.0f32.to_bits()),
            245 => Self::InlineFloatBits((-2.0f32).to_bits()),
            246 => Self::InlineFloatBits(4.0f32.to_bits()),
            247 => Self::InlineFloatBits((-4.0f32).to_bits()),
            248 => Self::InlineFloatBits(0x3E22_F983), // 1 / (2 * pi)
            253 => Self::Scc,
            255 => Self::Literal32(literal.unwrap_or(0)),
            other => Self::RawSpecial(u16::from(other)),
        }
    }

    /// Encodes an operand to a 9-bit source field (plus optional trailing 32-bit literal).
    #[must_use]
    pub fn to_src9(self) -> (u16, Option<u32>) {
        match self {
            Self::Vgpr(v) => (256 + u16::from(v), None),
            _ => {
                let (s, lit) = self.to_ssrc8();
                (u16::from(s), lit)
            }
        }
    }

    /// Encodes a scalar/constant/literal operand to an 8-bit `SSRC` field.
    #[must_use]
    pub fn to_ssrc8(self) -> (u8, Option<u32>) {
        match self {
            Self::Sgpr(s) => (s.min(105), None),
            Self::VccLo => (106, None),
            Self::VccHi => (107, None),
            Self::M0 => (124, None),
            Self::ExecLo => (126, None),
            Self::ExecHi => (127, None),
            Self::Scc => (253, None),
            Self::InlineInt(0) => (128, None),
            Self::InlineInt(v @ 1..=64) => ((128 + v) as u8, None),
            Self::InlineInt(v @ -16..=-1) => ((192 - v) as u8, None),
            Self::InlineInt(v) => (255, Some(v as u32)),
            Self::InlineFloatBits(bits) => match bits {
                b if b == 0.5f32.to_bits() => (240, None),
                b if b == (-0.5f32).to_bits() => (241, None),
                b if b == 1.0f32.to_bits() => (242, None),
                b if b == (-1.0f32).to_bits() => (243, None),
                b if b == 2.0f32.to_bits() => (244, None),
                b if b == (-2.0f32).to_bits() => (245, None),
                b if b == 4.0f32.to_bits() => (246, None),
                b if b == (-4.0f32).to_bits() => (247, None),
                other => (255, Some(other)),
            },
            Self::Literal32(lit) => (255, Some(lit)),
            Self::Vgpr(_) => (128, None),
            Self::RawSpecial(raw) => (raw as u8, None),
        }
    }
}

/// Scalar ALU operation (`SOP2` / `SOP1`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarAluOp {
    SAddU32,
    SSubU32,
    SAddI32,
    SAndB32,
    SAndB64,
    SOrB32,
    SOrB64,
    SLshlB32,
    SMulI32,
    SMovB32,
    SMovB64,
    SNotB32,
    SNotB64,
    SWqmB32,
    SWqmB64,
    SBcnt1I32B32,
    SBcnt1I32B64,
    SAndSaveexecB64,
    UnknownSop2(u8),
    UnknownSop1(u8),
}

/// Scalar comparison (`SOPC`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarCmpOp {
    SCmpEqI32,
    SCmpLgI32,
    SCmpGtI32,
    SCmpGeI32,
    SCmpLtI32,
    SCmpLeI32,
    SCmpEqU32,
    SCmpLgU32,
    SCmpGtU32,
    SCmpGeU32,
    SCmpLtU32,
    SCmpLeU32,
    Unknown(u8),
}

/// Scalar control / program-flow instruction (`SOPP`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarCtrlOp {
    SNop,
    SEndpgm,
    SBranch,
    SCbranchScc0,
    SCbranchScc1,
    SCbranchVccz,
    SCbranchVccnz,
    SCbranchExecz,
    SCbranchExecnz,
    SBarrier,
    SWaitcnt,
    Unknown(u8),
}

/// Vector ALU operation (`VOP2` / `VOP1` / `VOP3`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorAluOp {
    VNop,
    VMovB32,
    VAddF32,
    VSubF32,
    VMulF32,
    VFmacF32,
    VFmaF32,
    VCndmaskB32,
    VCvtF32I32,
    VCvtF32U32,
    VCvtU32F32,
    VCvtI32F32,
    VRcpF32,
    VRsqF32,
    VSqrtF32,
    /// `V_CVT_PKRTZ_F16_F32`: two f32 -> packed f16x2, round toward zero (low = src0, high = src1).
    VCvtPkrtzF16F32,
    VAddNcU32,
    VLshlrevB32,
    VLshrrevB32,
    VAndB32,
    VOrB32,
    VXorB32,
    VMinF32,
    VMaxF32,
    /// `V_MED3_F32` (VOP3 `0x157`): median of three f32 operands.
    VMed3F32,
    /// `V_BFE_U32` (VOP3 `0x148`): unsigned bitfield extract `(src0 >> (src1 & 31)) & mask(src2 & 31)`.
    VBfeU32,
    /// `V_BFE_I32` (VOP3 `0x149`): signed bitfield extract with sign extension.
    VBfeI32,
    /// `V_BFI_B32` (VOP3 `0x14A`): bitfield insert `(src0 & src1) | (~src0 & src2)`.
    VBfiB32,
    /// `V_FREXP_MANT_F32` (VOP1 `0x40` / VOP3 `0x1C0`): IEEE-754 mantissa in `(-1, -0.5] U [0.5, 1)`.
    VFrexpMantF32,
    /// `V_LDEXP_F32` (VOP3 `0x362`): IEEE-754 scale `src0 * 2^src1`.
    VLdexpF32,
    Unknown(u16),
}

/// Vector comparison writing VCC / SGPR mask (`VOPC`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorCmpOp {
    VCmpLtF32,
    VCmpEqF32,
    VCmpLeF32,
    VCmpGtF32,
    VCmpLgF32,
    VCmpGeF32,
    VCmpLtI32,
    VCmpEqI32,
    VCmpLeI32,
    VCmpGtI32,
    VCmpLgI32,
    VCmpGeI32,
    VCmpLtU32,
    VCmpEqU32,
    VCmpLeU32,
    VCmpGtU32,
    VCmpLgU32,
    VCmpGeU32,
    Unknown(u8),
}

/// Scalar / vector buffer / global memory operation (`SMEM`, `MUBUF`, `GLOBAL`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemOp {
    SLoadDword,
    SLoadDwordx2,
    SLoadDwordx4,
    SLoadDwordx8,
    SBufferLoadDword,
    SBufferLoadDwordx4,
    BufferLoadDword,
    BufferLoadDwordx4,
    BufferStoreDword,
    BufferStoreDwordx4,
    BufferAtomicAdd,
    GlobalLoadDword,
    GlobalLoadDwordx4,
    GlobalStoreDword,
    GlobalStoreDwordx4,
    Unknown(u8),
}

/// Hardware ray-tracing / MIMG instruction (`IMAGE_BVH64_INTERSECT_RAY`, opcode `0xE7`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhIntersectRayDesc {
    pub opcode: u8,
    pub vdst_vgpr: u8,
    pub vaddr_base_vgpr: u8,
    /// `VADDRA..VADDRL` from the NSA words; all `None` when addresses are consecutive.
    pub extra_vaddr_vgprs: [Option<u8>; 12],
    pub srsrc_sgpr: u8,
    pub node_ptr_vgpr_pair: (u8, u8),
    pub tmax_vgpr: u8,
    pub origin_vgpr_xyz: (u8, u8, u8),
    pub dir_vgpr_xyz: (u8, u8, u8),
    pub inv_dir_vgpr_xyz: (u8, u8, u8),
    pub a16: bool,
    pub dmask: u8,
}

/// Single decoded AMD RDNA2 (GFX10.3) instruction with byte/word offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2Instruction {
    pub word_offset: usize,
    pub word_len: usize,
    pub format: Rdna2Format,
    pub kind: Rdna2InsnKind,
}

/// Hardware texture sampling MIMG instruction (`IMAGE_SAMPLE` `0x20`, `IMAGE_SAMPLE_L` `0x24`,
/// `IMAGE_SAMPLE_LZ` `0x27`, `IMAGE_SAMPLE_C` `0x28`, `IMAGE_SAMPLE_C_LZ` `0x2F`, `IMAGE_GATHER4` `0x40`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSampleDesc {
    pub opcode: u8,
    pub vdst_vgpr: u8,
    pub vaddr_base_vgpr: u8,
    /// `VADDRA..VADDRL` from the NSA words; all `None` when addresses are consecutive.
    pub extra_vaddr_vgprs: [Option<u8>; 12],
    pub srsrc_sgpr: u8,
    pub ssamp_sgpr: u8,
    pub dim: u8,
    pub dmask: u8,
    /// Coordinates are packed 16-bit values instead of one `f32` per VGPR.
    pub a16: bool,
    pub unorm: bool,
    pub explicit_lod: bool,
    pub lod_zero: bool,
    pub depth_compare: bool,
    pub gather4: bool,
}

/// Detailed payload of a decoded RDNA2 instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rdna2InsnKind {
    ScalarAlu {
        op: ScalarAluOp,
        sdst: Rdna2Operand,
        src0: Rdna2Operand,
        src1: Option<Rdna2Operand>,
    },
    ScalarCmp {
        op: ScalarCmpOp,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
    },
    ScalarCtrl {
        op: ScalarCtrlOp,
        simm16: i16,
    },
    VectorAlu {
        op: VectorAluOp,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Option<Rdna2Operand>,
        src2: Option<Rdna2Operand>,
    },
    /// VOP2 instruction with GFX10.3 `DPP16` cross-lane modifier (`SRC0 = 0xFA`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    VectorDpp {
        op: VectorAluOp,
        vdst: u8,
        vsrc0: u8,
        vsrc1: u8,
        dpp_ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
    },
    VectorCmp {
        op: VectorCmpOp,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        sdst: Option<u8>,
    },
    Memory {
        op: MemOp,
        data_reg: u8,
        addr_reg: u8,
        sbase_or_srsrc: u8,
        offset: i32,
        is_scalar: bool,
    },
    Bvh64IntersectRay(BvhIntersectRayDesc),
    ImageSample(ImageSampleDesc),
    Export {
        target: u8,
        en_mask: u8,
        compr: bool,
        done: bool,
        vsrcs: [u8; 4],
    },
    MimgOther {
        opcode: u8,
        vdst: u8,
        vaddr0: u8,
        srsrc_sgpr: u8,
    },
}

/// Maximum number of 32-bit RDNA2 instruction words accepted in a single decode pass.
pub const MAX_RDNA2_WORDS: usize = 262_144;

/// Decodes AMD RDNA2 / GFX10.3 `u32` machine-code words into structured instructions.
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
pub struct Rdna2Decoder;

impl Rdna2Decoder {
    /// Decodes a sequence of little-endian 32-bit RDNA2 instruction words.
    pub fn decode(words: &[u32]) -> Result<Vec<Rdna2Instruction>, AlError> {
        if words.is_empty() {
            return Err(AlError::invalid_input(
                "shader::rdna2",
                "RDNA2 bytecode word stream must not be empty",
            ));
        }
        if words.len() > MAX_RDNA2_WORDS {
            return Err(AlError::invalid_input(
                "shader::rdna2",
                format!(
                    "RDNA2 bytecode word stream exceeds safety cap ({} > {MAX_RDNA2_WORDS})",
                    words.len()
                ),
            ));
        }

        let mut out = Vec::new();
        let mut pc = 0usize;
        while pc < words.len() {
            let w0 = words[pc];
            let insn = Self::decode_one(words, pc, w0)?;
            pc += insn.word_len;
            out.push(insn);
        }
        Ok(out)
    }

    fn decode_one(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        // 64-bit encoding prefixes occupy [31:26] = 0b1101xx..0b1111xx.
        let top6 = (w0 >> 26) & 0x3F;
        match top6 {
            // VOP3: 0b110101 (0x35)
            0b110101 => return Self::decode_vop3(words, pc, w0),
            // FLAT / SCRATCH / GLOBAL: 0b110111 (0x37)
            0b110111 => return Self::decode_flat_global(words, pc, w0),
            // MUBUF: 0b111000 (0x38)
            0b111000 => return Self::decode_mubuf(words, pc, w0),
            // MIMG: 0b111100 (0x3C)
            0b111100 => return Self::decode_mimg(words, pc, w0),
            // EXP: 0b111110 (0x3E)
            0b111110 => return Self::decode_exp(words, pc, w0),
            // SMEM: 0b111101 (0x3D)
            0b111101 => return Self::decode_smem(words, pc, w0),
            _ => {}
        }

        // Scalar 32-bit encodings: [31:23] identify SOP1 / SOPC / SOPP; [31:30] == 2'b10 is SOP2/SOPK.
        let top9 = (w0 >> 23) & 0x1FF;
        if top9 == 0b1_0111_1101 {
            return Self::decode_sop1(words, pc, w0);
        }
        if top9 == 0b1_0111_1110 {
            return Self::decode_sopc(words, pc, w0);
        }
        if top9 == 0b1_0111_1111 {
            return Ok(Self::decode_sopp(pc, w0));
        }

        let top2 = (w0 >> 30) & 0x3;
        if top2 == 0b10 {
            if ((w0 >> 28) & 0xF) == 0b1011 {
                return Self::decode_sopk(pc, w0);
            }
            return Self::decode_sop2(words, pc, w0);
        }

        // Vector 32-bit encodings ([31] == 0): VOP1, VOPC, or VOP2.
        let top7 = (w0 >> 25) & 0x7F;
        if top7 == 0b011_1111 {
            return Self::decode_vop1(words, pc, w0);
        }
        if top7 == 0b011_1110 {
            return Self::decode_vopc(words, pc, w0);
        }
        Self::decode_vop2(words, pc, w0)
    }

    fn read_literal(words: &[u32], pc: usize, lit_offset: usize) -> Result<u32, AlError> {
        words.get(pc + lit_offset).copied().ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!(
                    "truncated 32-bit literal at word offset {}",
                    pc + lit_offset
                ),
            )
        })
    }

    fn decode_sop2(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let op_raw = ((w0 >> 23) & 0x7F) as u8;
        let sdst_raw = ((w0 >> 16) & 0x7F) as u8;
        let ssrc1_raw = ((w0 >> 8) & 0xFF) as u8;
        let ssrc0_raw = (w0 & 0xFF) as u8;
        let has_lit = ssrc0_raw == 255 || ssrc1_raw == 255;
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 1)?)
        } else {
            None
        };
        // Spec: https://gpuopen.com/machine-readable-isa/ (ENC_SOP2)
        let op = match op_raw {
            0 => ScalarAluOp::SAddU32,
            1 => ScalarAluOp::SSubU32,
            2 => ScalarAluOp::SAddI32,
            14 => ScalarAluOp::SAndB32,
            15 => ScalarAluOp::SAndB64,
            16 => ScalarAluOp::SOrB32,
            17 => ScalarAluOp::SOrB64,
            30 => ScalarAluOp::SLshlB32,
            38 => ScalarAluOp::SMulI32,
            other => ScalarAluOp::UnknownSop2(other),
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: if has_lit { 2 } else { 1 },
            format: Rdna2Format::Sop2,
            kind: Rdna2InsnKind::ScalarAlu {
                op,
                sdst: Rdna2Operand::from_ssrc8(sdst_raw, None),
                src0: Rdna2Operand::from_ssrc8(ssrc0_raw, lit),
                src1: Some(Rdna2Operand::from_ssrc8(ssrc1_raw, lit)),
            },
        })
    }

    fn decode_sop1(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let sdst_raw = ((w0 >> 16) & 0x7F) as u8;
        let op_raw = ((w0 >> 8) & 0xFF) as u8;
        let ssrc0_raw = (w0 & 0xFF) as u8;
        let has_lit = ssrc0_raw == 255;
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 1)?)
        } else {
            None
        };
        // Spec: https://gpuopen.com/machine-readable-isa/ (ENC_SOP1)
        let op = match op_raw {
            3 => ScalarAluOp::SMovB32,
            4 => ScalarAluOp::SMovB64,
            7 => ScalarAluOp::SNotB32,
            8 => ScalarAluOp::SNotB64,
            9 => ScalarAluOp::SWqmB32,
            10 => ScalarAluOp::SWqmB64,
            15 => ScalarAluOp::SBcnt1I32B32,
            16 => ScalarAluOp::SBcnt1I32B64,
            36 => ScalarAluOp::SAndSaveexecB64,
            other => ScalarAluOp::UnknownSop1(other),
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: if has_lit { 2 } else { 1 },
            format: Rdna2Format::Sop1,
            kind: Rdna2InsnKind::ScalarAlu {
                op,
                sdst: Rdna2Operand::from_ssrc8(sdst_raw, None),
                src0: Rdna2Operand::from_ssrc8(ssrc0_raw, lit),
                src1: None,
            },
        })
    }

    fn decode_sopc(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let op_raw = ((w0 >> 16) & 0x7F) as u8;
        let ssrc1_raw = ((w0 >> 8) & 0xFF) as u8;
        let ssrc0_raw = (w0 & 0xFF) as u8;
        let has_lit = ssrc0_raw == 255 || ssrc1_raw == 255;
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 1)?)
        } else {
            None
        };
        let op = match op_raw {
            0 => ScalarCmpOp::SCmpEqI32,
            1 => ScalarCmpOp::SCmpLgI32,
            2 => ScalarCmpOp::SCmpGtI32,
            3 => ScalarCmpOp::SCmpGeI32,
            4 => ScalarCmpOp::SCmpLtI32,
            5 => ScalarCmpOp::SCmpLeI32,
            6 => ScalarCmpOp::SCmpEqU32,
            7 => ScalarCmpOp::SCmpLgU32,
            8 => ScalarCmpOp::SCmpGtU32,
            9 => ScalarCmpOp::SCmpGeU32,
            10 => ScalarCmpOp::SCmpLtU32,
            11 => ScalarCmpOp::SCmpLeU32,
            other => ScalarCmpOp::Unknown(other),
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: if has_lit { 2 } else { 1 },
            format: Rdna2Format::Sopc,
            kind: Rdna2InsnKind::ScalarCmp {
                op,
                src0: Rdna2Operand::from_ssrc8(ssrc0_raw, lit),
                src1: Rdna2Operand::from_ssrc8(ssrc1_raw, lit),
            },
        })
    }

    fn decode_sopp(pc: usize, w0: u32) -> Rdna2Instruction {
        let op_raw = ((w0 >> 16) & 0x7F) as u8;
        let simm16 = (w0 & 0xFFFF) as u16 as i16;
        let op = match op_raw {
            0 => ScalarCtrlOp::SNop,
            1 => ScalarCtrlOp::SEndpgm,
            2 => ScalarCtrlOp::SBranch,
            4 => ScalarCtrlOp::SCbranchScc0,
            5 => ScalarCtrlOp::SCbranchScc1,
            6 => ScalarCtrlOp::SCbranchVccz,
            7 => ScalarCtrlOp::SCbranchVccnz,
            8 => ScalarCtrlOp::SCbranchExecz,
            9 => ScalarCtrlOp::SCbranchExecnz,
            10 => ScalarCtrlOp::SBarrier,
            12 => ScalarCtrlOp::SWaitcnt,
            other => ScalarCtrlOp::Unknown(other),
        };
        Rdna2Instruction {
            word_offset: pc,
            word_len: 1,
            format: Rdna2Format::Sopp,
            kind: Rdna2InsnKind::ScalarCtrl { op, simm16 },
        }
    }

    fn decode_sopk(pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let op_raw = ((w0 >> 23) & 0x1F) as u8;
        let sdst_raw = ((w0 >> 16) & 0x7F) as u8;
        let simm16 = (w0 & 0xFFFF) as u16 as i16;
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: 1,
            format: Rdna2Format::Sopk,
            kind: Rdna2InsnKind::ScalarAlu {
                op: if op_raw == 0 {
                    ScalarAluOp::SMovB32
                } else {
                    ScalarAluOp::UnknownSop1(op_raw)
                },
                sdst: Rdna2Operand::from_ssrc8(sdst_raw, None),
                src0: Rdna2Operand::InlineInt(i32::from(simm16)),
                src1: None,
            },
        })
    }

    fn decode_vop2(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let op_raw = ((w0 >> 25) & 0x3F) as u8;
        let vdst = ((w0 >> 17) & 0xFF) as u8;
        let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
        let src0_raw = (w0 & 0x1FF) as u16;
        let op = match op_raw {
            1 => VectorAluOp::VCndmaskB32,
            3 => VectorAluOp::VAddF32,
            4 => VectorAluOp::VSubF32,
            8 => VectorAluOp::VMulF32,
            15 => VectorAluOp::VMinF32,
            16 => VectorAluOp::VMaxF32,
            26 => VectorAluOp::VLshlrevB32,
            // Spec: AMD RDNA2 ISA, VOP2 V_CVT_PKRTZ_F16_F32 = 47 (VOP3 = 256 + 47 = 303)
            47 => VectorAluOp::VCvtPkrtzF16F32,
            22 => VectorAluOp::VLshrrevB32,
            27 => VectorAluOp::VAndB32,
            28 => VectorAluOp::VOrB32,
            29 => VectorAluOp::VXorB32,
            37 => VectorAluOp::VAddNcU32,
            43 => VectorAluOp::VFmacF32,
            other => VectorAluOp::Unknown(u16::from(other)),
        };
        // GFX10.3 VOP2 DPP16 modifier (`SRC0 = 0xFA` / `250`) carries a 32-bit DPP control word.
        if src0_raw == 250 {
            let dpp_word = Self::read_literal(words, pc, 1)?;
            let vsrc0 = (dpp_word & 0xFF) as u8;
            let dpp_ctrl = ((dpp_word >> 8) & 0x1FF) as u16;
            let bound_ctrl = ((dpp_word >> 19) & 0x1) != 0;
            let bank_mask = ((dpp_word >> 24) & 0xF) as u8;
            let row_mask = ((dpp_word >> 28) & 0xF) as u8;
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len: 2,
                format: Rdna2Format::Vop2,
                kind: Rdna2InsnKind::VectorDpp {
                    op,
                    vdst,
                    vsrc0,
                    vsrc1,
                    dpp_ctrl,
                    row_mask,
                    bank_mask,
                    bound_ctrl,
                },
            });
        }
        let has_lit = src0_raw == 255;
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 1)?)
        } else {
            None
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: if has_lit { 2 } else { 1 },
            format: Rdna2Format::Vop2,
            kind: Rdna2InsnKind::VectorAlu {
                op,
                vdst,
                src0: Rdna2Operand::from_src9(src0_raw, lit),
                src1: Some(Rdna2Operand::Vgpr(vsrc1)),
                src2: None,
            },
        })
    }

    fn decode_vop1(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let vdst = ((w0 >> 17) & 0xFF) as u8;
        let op_raw = ((w0 >> 9) & 0xFF) as u8;
        let src0_raw = (w0 & 0x1FF) as u16;
        let has_lit = src0_raw == 255;
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 1)?)
        } else {
            None
        };
        let op = match op_raw {
            0 => VectorAluOp::VNop,
            1 => VectorAluOp::VMovB32,
            5 => VectorAluOp::VCvtF32I32,
            6 => VectorAluOp::VCvtF32U32,
            7 => VectorAluOp::VCvtU32F32,
            8 => VectorAluOp::VCvtI32F32,
            42 => VectorAluOp::VRcpF32,
            46 => VectorAluOp::VRsqF32,
            51 => VectorAluOp::VSqrtF32,
            64 => VectorAluOp::VFrexpMantF32,
            other => VectorAluOp::Unknown(0x180 + u16::from(other)),
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: if has_lit { 2 } else { 1 },
            format: Rdna2Format::Vop1,
            kind: Rdna2InsnKind::VectorAlu {
                op,
                vdst,
                src0: Rdna2Operand::from_src9(src0_raw, lit),
                src1: None,
                src2: None,
            },
        })
    }

    fn decode_vopc(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let op_raw = ((w0 >> 17) & 0xFF) as u8;
        let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
        let src0_raw = (w0 & 0x1FF) as u16;
        let has_lit = src0_raw == 255;
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 1)?)
        } else {
            None
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: if has_lit { 2 } else { 1 },
            format: Rdna2Format::Vopc,
            kind: Rdna2InsnKind::VectorCmp {
                op: decode_vopc_opcode(op_raw),
                src0: Rdna2Operand::from_src9(src0_raw, lit),
                src1: Rdna2Operand::Vgpr(vsrc1),
                sdst: None,
            },
        })
    }

    fn decode_vop3(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let w1 = *words.get(pc + 1).ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!("truncated 64-bit VOP3 instruction at word {pc}"),
            )
        })?;
        let op_raw = ((w0 >> 16) & 0x3FF) as u16;
        let vdst = (w0 & 0xFF) as u8;
        let src0_raw = (w1 & 0x1FF) as u16;
        let src1_raw = ((w1 >> 9) & 0x1FF) as u16;
        let src2_raw = ((w1 >> 18) & 0x1FF) as u16;

        let has_lit = src0_raw == 255 || src1_raw == 255 || src2_raw == 255;
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 2)?)
        } else {
            None
        };
        let word_len = if has_lit { 3 } else { 2 };

        if op_raw < 0x100 {
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len,
                format: Rdna2Format::Vop3,
                kind: Rdna2InsnKind::VectorCmp {
                    op: decode_vopc_opcode(op_raw as u8),
                    src0: Rdna2Operand::from_src9(src0_raw, lit),
                    src1: Rdna2Operand::from_src9(src1_raw, lit),
                    sdst: Some(vdst),
                },
            });
        }

        let op = match op_raw {
            0x101 => VectorAluOp::VCndmaskB32,
            0x103 => VectorAluOp::VAddF32,
            0x104 => VectorAluOp::VSubF32,
            0x108 => VectorAluOp::VMulF32,
            0x10F => VectorAluOp::VMinF32,
            0x110 => VectorAluOp::VMaxF32,
            0x11A => VectorAluOp::VLshlrevB32,
            0x116 => VectorAluOp::VLshrrevB32,
            0x11B => VectorAluOp::VAndB32,
            0x11C => VectorAluOp::VOrB32,
            0x11D => VectorAluOp::VXorB32,
            0x12B => VectorAluOp::VFmacF32,
            0x12F => VectorAluOp::VCvtPkrtzF16F32,
            0x148 => VectorAluOp::VBfeU32,
            0x149 => VectorAluOp::VBfeI32,
            0x14A => VectorAluOp::VBfiB32,
            0x14B => VectorAluOp::VFmaF32,
            0x157 => VectorAluOp::VMed3F32,
            0x181 => VectorAluOp::VMovB32,
            0x185 => VectorAluOp::VCvtF32I32,
            0x186 => VectorAluOp::VCvtF32U32,
            0x187 => VectorAluOp::VCvtU32F32,
            0x1AA => VectorAluOp::VRcpF32,
            0x1AE => VectorAluOp::VRsqF32,
            0x1B3 => VectorAluOp::VSqrtF32,
            0x1C0 => VectorAluOp::VFrexpMantF32,
            0x362 => VectorAluOp::VLdexpF32,
            other => VectorAluOp::Unknown(other),
        };
        let has_src2 = matches!(
            op,
            VectorAluOp::VFmaF32
                | VectorAluOp::VCndmaskB32
                | VectorAluOp::VMed3F32
                | VectorAluOp::VBfeU32
                | VectorAluOp::VBfeI32
                | VectorAluOp::VBfiB32
        );
        let has_src1 = !(0x180..0x200).contains(&op_raw);
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len,
            format: Rdna2Format::Vop3,
            kind: Rdna2InsnKind::VectorAlu {
                op,
                vdst,
                src0: Rdna2Operand::from_src9(src0_raw, lit),
                src1: has_src1.then(|| Rdna2Operand::from_src9(src1_raw, lit)),
                src2: has_src2.then(|| Rdna2Operand::from_src9(src2_raw, lit)),
            },
        })
    }

    /// Decodes a 64-bit RDNA2 `SMEM` instruction (`0b111101` / `0x3D`), including
    /// `S_LOAD_DWORD*` and `S_BUFFER_LOAD_DWORD` (`0x08`) / `S_BUFFER_LOAD_DWORDX4` (`0x0A`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    fn decode_smem(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let w1 = *words.get(pc + 1).ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!("truncated SMEM instruction at word {pc}"),
            )
        })?;
        // SMEM word 0: [31:26]=0b111101, [25:18]=OP, [16]=GLC, [14]=DLC, [12:6]=SDATA, [5:0]=SBASE/2
        // SMEM word 1: [31:25]=SOFFSET (0x7D=NULL), [20:0]=OFFSET
        let op_raw = ((w0 >> 18) & 0xFF) as u8;
        let sdata = ((w0 >> 6) & 0x7F) as u8;
        let sbase = ((w0 & 0x3F) as u8).saturating_mul(2);
        let offset = (w1 & 0x001F_FFFF) as i32;
        let op = match op_raw {
            0x00 => MemOp::SLoadDword,
            0x01 => MemOp::SLoadDwordx2,
            0x02 => MemOp::SLoadDwordx4,
            0x03 => MemOp::SLoadDwordx8,
            0x08 => MemOp::SBufferLoadDword,
            0x0A => MemOp::SBufferLoadDwordx4,
            other => MemOp::Unknown(other),
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: 2,
            format: Rdna2Format::Smem,
            kind: Rdna2InsnKind::Memory {
                op,
                data_reg: sdata,
                addr_reg: sbase,
                sbase_or_srsrc: sbase,
                offset,
                is_scalar: true,
            },
        })
    }

    fn decode_mubuf(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let w1 = *words.get(pc + 1).ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!("truncated MUBUF instruction at word {pc}"),
            )
        })?;
        let op_raw = ((w0 >> 18) & 0x7F) as u8;
        let offset = (w0 & 0xFFF) as i32;
        let srsrc = (((w1 >> 16) & 0x1F) as u8).saturating_mul(4);
        let vdata = ((w1 >> 8) & 0xFF) as u8;
        let vaddr = (w1 & 0xFF) as u8;
        // Spec: https://gpuopen.com/machine-readable-isa/ (ENC_MUBUF)
        let op = match op_raw {
            0x0C => MemOp::BufferLoadDword,
            0x0E => MemOp::BufferLoadDwordx4,
            0x1C => MemOp::BufferStoreDword,
            0x1E => MemOp::BufferStoreDwordx4,
            0x32 => MemOp::BufferAtomicAdd,
            other => MemOp::Unknown(other),
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: 2,
            format: Rdna2Format::Mubuf,
            kind: Rdna2InsnKind::Memory {
                op,
                data_reg: vdata,
                addr_reg: vaddr,
                sbase_or_srsrc: srsrc,
                offset,
                is_scalar: false,
            },
        })
    }

    fn decode_flat_global(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let w1 = *words.get(pc + 1).ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!("truncated GLOBAL/FLAT instruction at word {pc}"),
            )
        })?;
        let op_raw = ((w0 >> 18) & 0x7F) as u8;
        let raw_off = (w0 & 0xFFF) as i16;
        let signed_off = i32::from((raw_off << 4) >> 4);
        let vdst = ((w1 >> 24) & 0xFF) as u8;
        // Spec: https://gpuopen.com/machine-readable-isa/ (ENC_FLAT_GLBL)
        // Word1: [31:24]=VDST, [22:16]=SADDR, [15:8]=DATA, [7:0]=ADDR
        let saddr = ((w1 >> 16) & 0x7F) as u8;
        let vdata = ((w1 >> 8) & 0xFF) as u8;
        let vaddr = (w1 & 0xFF) as u8;
        let is_store = matches!(op_raw, 0x1C | 0x1E);
        let op = match op_raw {
            0x0C => MemOp::GlobalLoadDword,
            0x0E => MemOp::GlobalLoadDwordx4,
            0x1C => MemOp::GlobalStoreDword,
            0x1E => MemOp::GlobalStoreDwordx4,
            other => MemOp::Unknown(other),
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: 2,
            format: Rdna2Format::Global,
            kind: Rdna2InsnKind::Memory {
                op,
                data_reg: if is_store { vdata } else { vdst },
                addr_reg: vaddr,
                sbase_or_srsrc: saddr,
                offset: signed_off,
                is_scalar: false,
            },
        })
    }

    fn decode_mimg(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let w1 = *words.get(pc + 1).ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!("truncated MIMG instruction at word {pc}"),
            )
        })?;
        // Spec: https://gpuopen.com/machine-readable-isa/ (ENC_MIMG)
        // Word0: [31:26]=111100, [24:18]=OP[6:0], [12]=UNORM, [11:8]=DMASK, [5:3]=DIM,
        // [2:1]=NSA (extra VADDR words), [0]=OP[7]. Word1: [30]=A16.
        let opcode = (((w0 >> 18) & 0x7F) | ((w0 & 0x1) << 7)) as u8;
        let a16 = ((w1 >> 30) & 0x1) != 0;
        let unorm = ((w0 >> 12) & 0x1) != 0;
        let dmask = ((w0 >> 8) & 0xF) as u8;
        let dim = ((w0 >> 3) & 0x7) as u8;
        let nsamp = ((w0 >> 1) & 0x3) as usize;
        let word_len = 2 + nsamp;
        if pc + word_len > words.len() {
            return Err(AlError::parse(
                "shader::rdna2",
                format!("truncated MIMG NSA words at word {pc}"),
            ));
        }

        let vaddr0 = (w1 & 0xFF) as u8;
        let vdst = ((w1 >> 8) & 0xFF) as u8;
        let srsrc = (((w1 >> 16) & 0x1F) as u8).saturating_mul(4);
        let ssamp = (((w1 >> 21) & 0x1F) as u8).saturating_mul(4);

        // Spec: https://gpuopen.com/machine-readable-isa/ (MIMG_NSA1..3)
        // Each NSA word holds four 8-bit VGPR numbers, lowest byte first (VADDRA at bit 64).
        let mut extra_vaddr_vgprs = [None; 12];
        let nsa_bytes = words[pc + 2..pc + word_len]
            .iter()
            .flat_map(|w| w.to_le_bytes());
        for (slot, vgpr) in extra_vaddr_vgprs.iter_mut().zip(nsa_bytes) {
            *slot = Some(vgpr);
        }

        if matches!(opcode, 0x20 | 0x24 | 0x27 | 0x28 | 0x2F | 0x40) {
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len,
                format: Rdna2Format::Mimg,
                kind: Rdna2InsnKind::ImageSample(ImageSampleDesc {
                    opcode,
                    vdst_vgpr: vdst,
                    vaddr_base_vgpr: vaddr0,
                    extra_vaddr_vgprs,
                    srsrc_sgpr: srsrc,
                    ssamp_sgpr: ssamp,
                    dim,
                    dmask,
                    a16,
                    unorm,
                    explicit_lod: opcode == 0x24,
                    lod_zero: matches!(opcode, 0x27 | 0x2F),
                    depth_compare: matches!(opcode, 0x28 | 0x2F),
                    gather4: opcode == 0x40,
                }),
            });
        }

        if opcode == 0xE7 {
            // IMAGE_BVH64_INTERSECT_RAY takes 12 VGPR addresses, consecutive from VADDR or listed
            // in the NSA words: 0..1: node_ptr (64-bit), 2: ray_extent (tmax), 3..5: ray_origin
            // (xyz), 6..8: ray_dir (xyz), 9..11: ray_inv_dir (xyz).
            // With A16 the components are 16-bit and laid out differently; the lifter rejects it.
            if !a16 && matches!(nsamp, 1 | 2) {
                return Err(AlError::parse(
                    "shader::rdna2",
                    format!(
                        "IMAGE_BVH64_INTERSECT_RAY at word {pc} needs 12 addresses, but NSA={nsamp} lists {}",
                        1 + 4 * nsamp
                    ),
                ));
            }
            let vaddr = |n: u8| match n.checked_sub(1) {
                Some(slot) => {
                    extra_vaddr_vgprs[usize::from(slot)].unwrap_or_else(|| vaddr0.saturating_add(n))
                }
                None => vaddr0,
            };
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len,
                format: Rdna2Format::Mimg,
                kind: Rdna2InsnKind::Bvh64IntersectRay(BvhIntersectRayDesc {
                    opcode,
                    vdst_vgpr: vdst,
                    vaddr_base_vgpr: vaddr0,
                    extra_vaddr_vgprs,
                    srsrc_sgpr: srsrc,
                    node_ptr_vgpr_pair: (vaddr(0), vaddr(1)),
                    tmax_vgpr: vaddr(2),
                    origin_vgpr_xyz: (vaddr(3), vaddr(4), vaddr(5)),
                    dir_vgpr_xyz: (vaddr(6), vaddr(7), vaddr(8)),
                    inv_dir_vgpr_xyz: (vaddr(9), vaddr(10), vaddr(11)),
                    a16,
                    dmask,
                }),
            });
        }

        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len,
            format: Rdna2Format::Mimg,
            kind: Rdna2InsnKind::MimgOther {
                opcode,
                vdst,
                vaddr0,
                srsrc_sgpr: srsrc,
            },
        })
    }

    fn decode_exp(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let w1 = *words.get(pc + 1).ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!("truncated EXP instruction at word {pc}"),
            )
        })?;
        // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
        // EXP Word0: [31:26]=111110, [11]=DONE, [10]=COMPR, [9:4]=TARGET, [3:0]=EN
        // EXP Word1: [31:24]=VSRC3, [23:16]=VSRC2, [15:8]=VSRC1, [7:0]=VSRC0
        let done = ((w0 >> 11) & 0x1) != 0;
        let compr = ((w0 >> 10) & 0x1) != 0;
        let target = ((w0 >> 4) & 0x3F) as u8;
        let en_mask = (w0 & 0xF) as u8;
        let vsrcs = [
            (w1 & 0xFF) as u8,
            ((w1 >> 8) & 0xFF) as u8,
            ((w1 >> 16) & 0xFF) as u8,
            ((w1 >> 24) & 0xFF) as u8,
        ];
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: 2,
            format: Rdna2Format::Exp,
            kind: Rdna2InsnKind::Export {
                target,
                en_mask,
                compr,
                done,
                vsrcs,
            },
        })
    }
}

fn decode_vopc_opcode(op_raw: u8) -> VectorCmpOp {
    match op_raw {
        0x01 => VectorCmpOp::VCmpLtF32,
        0x02 => VectorCmpOp::VCmpEqF32,
        0x03 => VectorCmpOp::VCmpLeF32,
        0x04 => VectorCmpOp::VCmpGtF32,
        0x05 => VectorCmpOp::VCmpLgF32,
        0x06 => VectorCmpOp::VCmpGeF32,
        0x81 => VectorCmpOp::VCmpLtI32,
        0x82 => VectorCmpOp::VCmpEqI32,
        0x83 => VectorCmpOp::VCmpLeI32,
        0x84 => VectorCmpOp::VCmpGtI32,
        0x85 => VectorCmpOp::VCmpLgI32,
        0x86 => VectorCmpOp::VCmpGeI32,
        0xC1 => VectorCmpOp::VCmpLtU32,
        0xC2 => VectorCmpOp::VCmpEqU32,
        0xC3 => VectorCmpOp::VCmpLeU32,
        0xC4 => VectorCmpOp::VCmpGtU32,
        0xC5 => VectorCmpOp::VCmpLgU32,
        0xC6 => VectorCmpOp::VCmpGeU32,
        other => VectorCmpOp::Unknown(other),
    }
}

/// From-scratch AMD RDNA2 (GFX10.3) machine-word encoder used by unit tests and
/// compute/rayquery shader fixtures.
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Default)]
pub struct Rdna2Encoder {
    words: Vec<u32>,
}

impl Rdna2Encoder {
    #[must_use]
    pub const fn new() -> Self {
        Self { words: Vec::new() }
    }

    #[must_use]
    pub fn finish(self) -> Vec<u32> {
        self.words
    }

    pub fn s_mov_b32(&mut self, sdst: u8, src: Rdna2Operand) {
        let (ssrc, lit) = src.to_ssrc8();
        self.words.push(
            (0b1_0111_1101 << 23) | (u32::from(sdst & 0x7F) << 16) | (3u32 << 8) | u32::from(ssrc),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn s_wqm_b64(&mut self, sdst: Rdna2Operand, src: Rdna2Operand) {
        let (sd, _) = sdst.to_ssrc8();
        let (ss, lit) = src.to_ssrc8();
        self.words.push(
            (0b1_0111_1101 << 23) | (u32::from(sd & 0x7F) << 16) | (10u32 << 8) | u32::from(ss),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `S_MOV_B64` (`SOP1` opcode `4`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn s_mov_b64(&mut self, sdst: u8, src: Rdna2Operand) {
        let (ss, lit) = src.to_ssrc8();
        self.words.push(
            (0b1_0111_1101 << 23) | (u32::from(sdst & 0x7F) << 16) | (4u32 << 8) | u32::from(ss),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `S_BCNT1_I32_B64` (`SOP1` opcode `16`): 64-bit ballot popcount.
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn s_bcnt1_i32_b64(&mut self, sdst: u8, src: Rdna2Operand) {
        let (ss, lit) = src.to_ssrc8();
        self.words.push(
            (0b1_0111_1101 << 23) | (u32::from(sdst & 0x7F) << 16) | (16u32 << 8) | u32::from(ss),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `V_ADD_F32` with `DPP16` modifier (`VOP2` op `3`, `SRC0 = 0xFA`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    #[allow(clippy::too_many_arguments)]
    pub fn v_add_f32_dpp(
        &mut self,
        vdst: u8,
        vsrc0: u8,
        vsrc1: u8,
        dpp_ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
    ) {
        self.words
            .push((3u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | 250u32);
        let dpp_word = u32::from(vsrc0)
            | (u32::from(dpp_ctrl & 0x1FF) << 8)
            | (u32::from(bound_ctrl) << 19)
            | (u32::from(bank_mask & 0xF) << 24)
            | (u32::from(row_mask & 0xF) << 28);
        self.words.push(dpp_word);
    }

    pub fn s_add_u32(&mut self, sdst: u8, src0: Rdna2Operand, src1: Rdna2Operand) {
        let (s0, l0) = src0.to_ssrc8();
        let (s1, l1) = src1.to_ssrc8();
        self.words.push(
            (0b10 << 30) | (u32::from(sdst & 0x7F) << 16) | (u32::from(s1) << 8) | u32::from(s0),
        );
        if let Some(l) = l0.or(l1) {
            self.words.push(l);
        }
    }

    fn encode_sopc(&mut self, op: u8, src0: Rdna2Operand, src1: Rdna2Operand) {
        let (s0, l0) = src0.to_ssrc8();
        let (s1, l1) = src1.to_ssrc8();
        debug_assert!(
            !(l0.is_some() && l1.is_some() && l0 != l1),
            "SOPC can encode at most one distinct 32-bit literal"
        );
        self.words.push(
            (0b1_0111_1110 << 23)
                | (u32::from(op & 0x7F) << 16)
                | (u32::from(s1) << 8)
                | u32::from(s0),
        );
        if let Some(l) = l0.or(l1) {
            self.words.push(l);
        }
    }

    pub fn s_cmp_eq_i32(&mut self, src0: Rdna2Operand, src1: Rdna2Operand) {
        self.encode_sopc(0, src0, src1);
    }

    pub fn s_cmp_lg_i32(&mut self, src0: Rdna2Operand, src1: Rdna2Operand) {
        self.encode_sopc(1, src0, src1);
    }

    pub fn s_cmp_gt_i32(&mut self, src0: Rdna2Operand, src1: Rdna2Operand) {
        self.encode_sopc(2, src0, src1);
    }

    pub fn s_cmp_ge_i32(&mut self, src0: Rdna2Operand, src1: Rdna2Operand) {
        self.encode_sopc(3, src0, src1);
    }

    pub fn s_cmp_lt_i32(&mut self, src0: Rdna2Operand, src1: Rdna2Operand) {
        self.encode_sopc(4, src0, src1);
    }

    pub fn s_cmp_le_i32(&mut self, src0: Rdna2Operand, src1: Rdna2Operand) {
        self.encode_sopc(5, src0, src1);
    }

    pub fn s_cmp_lt_u32(&mut self, src0: Rdna2Operand, src1: Rdna2Operand) {
        self.encode_sopc(10, src0, src1);
    }

    #[must_use]
    pub fn current_word_offset(&self) -> usize {
        self.words.len()
    }

    pub fn patch_sopp_branch(&mut self, insn_word_idx: usize, target_word_idx: usize) {
        let rel = (target_word_idx as isize) - ((insn_word_idx + 1) as isize);
        let simm16 = rel as i16 as u16;
        if let Some(w) = self.words.get_mut(insn_word_idx) {
            *w = (*w & 0xFFFF_0000) | u32::from(simm16);
        }
    }

    pub fn s_branch(&mut self, simm16: i16) -> usize {
        let idx = self.words.len();
        self.words
            .push((0b1_0111_1111 << 23) | (2u32 << 16) | u32::from(simm16 as u16));
        idx
    }

    pub fn s_cbranch_scc0(&mut self, simm16: i16) -> usize {
        let idx = self.words.len();
        self.words
            .push((0b1_0111_1111 << 23) | (4u32 << 16) | u32::from(simm16 as u16));
        idx
    }

    pub fn s_cbranch_scc1(&mut self, simm16: i16) -> usize {
        let idx = self.words.len();
        self.words
            .push((0b1_0111_1111 << 23) | (5u32 << 16) | u32::from(simm16 as u16));
        idx
    }

    pub fn s_cbranch_vccz(&mut self, simm16: i16) -> usize {
        let idx = self.words.len();
        self.words
            .push((0b1_0111_1111 << 23) | (6u32 << 16) | u32::from(simm16 as u16));
        idx
    }

    pub fn s_cbranch_vccnz(&mut self, simm16: i16) -> usize {
        let idx = self.words.len();
        self.words
            .push((0b1_0111_1111 << 23) | (7u32 << 16) | u32::from(simm16 as u16));
        idx
    }

    pub fn s_endpgm(&mut self) {
        self.words.push((0b1_0111_1111 << 23) | (1u32 << 16));
    }

    pub fn v_mov_b32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (1u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_cvt_f32_u32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (6u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_cvt_u32_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (7u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_rcp_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (42u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_cvt_pkrtz_f16_f32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (47u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_rsq_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (46u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_sqrt_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (51u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_add_f32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((3u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_sub_f32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((4u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_mul_f32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((8u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_cndmask_b32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((1u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_lshlrev_b32(&mut self, vdst: u8, shift: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = shift.to_src9();
        self.words.push(
            (26u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_lshrrev_b32(&mut self, vdst: u8, shift: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = shift.to_src9();
        self.words.push(
            (22u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_and_b32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (27u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_or_b32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (28u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_xor_b32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (29u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_add_nc_u32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (37u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_min_f32(&mut self, vdst: u8, src0: Rdna2Operand, src1: Rdna2Operand) {
        let (s0, l0) = src0.to_src9();
        let (s1, l1) = src1.to_src9();
        self.words
            .push((0b110101 << 26) | (0x10Fu32 << 16) | u32::from(vdst));
        self.words.push((u32::from(s1) << 9) | u32::from(s0));
        if let Some(l) = l0.or(l1) {
            self.words.push(l);
        }
    }

    pub fn v_max_f32(&mut self, vdst: u8, src0: Rdna2Operand, src1: Rdna2Operand) {
        let (s0, l0) = src0.to_src9();
        let (s1, l1) = src1.to_src9();
        self.words
            .push((0b110101 << 26) | (0x110u32 << 16) | u32::from(vdst));
        self.words.push((u32::from(s1) << 9) | u32::from(s0));
        if let Some(l) = l0.or(l1) {
            self.words.push(l);
        }
    }

    pub fn v_fma_f32(
        &mut self,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Rdna2Operand,
    ) {
        let (s0, l0) = src0.to_src9();
        let (s1, l1) = src1.to_src9();
        let (s2, l2) = src2.to_src9();
        debug_assert!(
            u8::from(l0.is_some()) + u8::from(l1.is_some()) + u8::from(l2.is_some()) <= 1,
            "VOP3 can encode at most one 32-bit literal"
        );
        self.words
            .push((0b110101 << 26) | (0x14Bu32 << 16) | u32::from(vdst));
        self.words
            .push((u32::from(s2) << 18) | (u32::from(s1) << 9) | u32::from(s0));
        if let Some(l) = l0.or(l1).or(l2) {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `V_MED3_F32` (`VOP3` opcode `0x157` / `343`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_med3_f32(
        &mut self,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Rdna2Operand,
    ) {
        self.encode_vop3_3src(0x157, vdst, src0, src1, src2);
    }

    /// Encodes AMD RDNA2 `V_BFE_U32` (`VOP3` opcode `0x148` / `328`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_bfe_u32(
        &mut self,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Rdna2Operand,
    ) {
        self.encode_vop3_3src(0x148, vdst, src0, src1, src2);
    }

    /// Encodes AMD RDNA2 `V_BFE_I32` (`VOP3` opcode `0x149` / `329`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_bfe_i32(
        &mut self,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Rdna2Operand,
    ) {
        self.encode_vop3_3src(0x149, vdst, src0, src1, src2);
    }

    /// Encodes AMD RDNA2 `V_BFI_B32` (`VOP3` opcode `0x14A` / `330`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_bfi_b32(
        &mut self,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Rdna2Operand,
    ) {
        self.encode_vop3_3src(0x14A, vdst, src0, src1, src2);
    }

    /// Encodes AMD RDNA2 `V_FREXP_MANT_F32` (`VOP1` opcode `0x40` / `64`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_frexp_mant_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (0x40u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `V_LDEXP_F32` (`VOP3` opcode `0x362` / `866`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_ldexp_f32(&mut self, vdst: u8, src0: Rdna2Operand, src1: Rdna2Operand) {
        self.encode_vop3_3src(0x362, vdst, src0, src1, Rdna2Operand::InlineInt(0));
    }

    fn encode_vop3_3src(
        &mut self,
        opcode: u16,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Rdna2Operand,
    ) {
        let (s0, l0) = src0.to_src9();
        let (s1, l1) = src1.to_src9();
        let (s2, l2) = src2.to_src9();
        debug_assert!(
            u8::from(l0.is_some()) + u8::from(l1.is_some()) + u8::from(l2.is_some()) <= 1,
            "VOP3 can encode at most one 32-bit literal"
        );
        self.words
            .push((0b110101 << 26) | (u32::from(opcode & 0x3FF) << 16) | u32::from(vdst));
        self.words
            .push((u32::from(s2) << 18) | (u32::from(s1) << 9) | u32::from(s0));
        if let Some(l) = l0.or(l1).or(l2) {
            self.words.push(l);
        }
    }

    fn encode_vopc(&mut self, op: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (0b011_1110 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_cmp_lt_f32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(1, src0, vsrc1);
    }

    pub fn v_cmp_gt_f32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(4, src0, vsrc1);
    }

    pub fn v_cmp_lt_i32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(0x81, src0, vsrc1);
    }

    pub fn v_cmp_eq_i32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(0x82, src0, vsrc1);
    }

    pub fn v_cmp_le_i32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(0x83, src0, vsrc1);
    }

    pub fn v_cmp_gt_i32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(0x84, src0, vsrc1);
    }

    pub fn v_cmp_lg_i32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(0x85, src0, vsrc1);
    }

    pub fn v_cmp_ge_i32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(0x86, src0, vsrc1);
    }

    pub fn v_cmp_lt_u32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(0xC1, src0, vsrc1);
    }

    pub fn v_cmp_eq_u32(&mut self, src0: Rdna2Operand, vsrc1: u8) {
        self.encode_vopc(0xC2, src0, vsrc1);
    }

    pub fn buffer_load_dword(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.words
            .push((0b111000 << 26) | (0x0Cu32 << 18) | u32::from(offset & 0xFFF));
        self.words.push(
            (u32::from((srsrc_sgpr / 4) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr),
        );
    }

    pub fn buffer_store_dword(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.words
            .push((0b111000 << 26) | (0x1Cu32 << 18) | u32::from(offset & 0xFFF));
        self.words.push(
            (u32::from((srsrc_sgpr / 4) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr),
        );
    }

    /// Encodes AMD RDNA2 `BUFFER_ATOMIC_ADD` (`MUBUF` opcode `0x32` / `50`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn buffer_atomic_add(
        &mut self,
        vdata: u8,
        vaddr: u8,
        srsrc_sgpr: u8,
        offset: u16,
        glc: bool,
    ) {
        self.words.push(
            (0b111000 << 26)
                | (0x32u32 << 18)
                | if glc { 1u32 << 14 } else { 0 }
                | u32::from(offset & 0xFFF),
        );
        self.words.push(
            (u32::from((srsrc_sgpr / 4) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr),
        );
    }

    fn encode_smem(&mut self, opcode: u8, sdata: u8, sbase_sgpr: u8, offset: u32) {
        // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
        // SMEM: [31:26]=0b111101, [25:18]=OP, [14]=DLC, [12:6]=SDATA, [5:0]=SBASE/2;
        // w1[31:25]=SOFFSET (0x7D=NULL), w1[20:0]=OFFSET.
        self.words.push(
            (0b111101 << 26)
                | (u32::from(opcode) << 18)
                | (1u32 << 14)
                | (u32::from(sdata & 0x7F) << 6)
                | u32::from((sbase_sgpr / 2) & 0x3F),
        );
        self.words.push((0x7Du32 << 25) | (offset & 0x001F_FFFF));
    }

    pub fn s_load_dwordx4(&mut self, sdata: u8, sbase_sgpr: u8, offset: u32) {
        self.encode_smem(0x02, sdata, sbase_sgpr, offset);
    }

    /// Encodes AMD RDNA2 `S_LOAD_DWORDX8` (`SMEM` opcode `0x03`, 256-bit scalar block load).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn s_load_dwordx8(&mut self, sdata: u8, sbase_sgpr: u8, offset: u32) {
        self.encode_smem(0x03, sdata, sbase_sgpr, offset);
    }

    /// Encodes AMD RDNA2 `S_BUFFER_LOAD_DWORD` (`SMEM` opcode `0x08`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn s_buffer_load_dword(&mut self, sdata: u8, sbase_sgpr: u8, offset: u32) {
        self.encode_smem(0x08, sdata, sbase_sgpr, offset);
    }

    /// Encodes AMD RDNA2 `S_BUFFER_LOAD_DWORDX4` (`SMEM` opcode `0x0A`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn s_buffer_load_dwordx4(&mut self, sdata: u8, sbase_sgpr: u8, offset: u32) {
        self.encode_smem(0x0A, sdata, sbase_sgpr, offset);
    }

    pub fn global_load_dword(&mut self, vdst: u8, vaddr: u8, saddr_sgpr: u8, offset: i16) {
        self.words.push(
            (0b110111 << 26) | (0x0Cu32 << 18) | (2u32 << 14) | u32::from((offset as u16) & 0xFFF),
        );
        self.words
            .push((u32::from(vdst) << 24) | (u32::from(saddr_sgpr) << 16) | u32::from(vaddr));
    }

    pub fn image_bvh64_intersect_ray(&mut self, vdst: u8, vaddr_base: u8, srsrc_sgpr: u8) {
        // Spec: https://gpuopen.com/machine-readable-isa/ (ENC_MIMG)
        // IMAGE_BVH64_INTERSECT_RAY = 0xE7: OP[6:0] at [24:18], OP[7] at bit 0; DMASK=0xF.
        self.words
            .push((0b111100 << 26) | (0x67u32 << 18) | (0xFu32 << 8) | 1);
        self.words.push(
            (u32::from((srsrc_sgpr / 4) & 0x1F) << 16)
                | (u32::from(vdst) << 8)
                | u32::from(vaddr_base),
        );
    }

    pub fn image_sample(
        &mut self,
        vdst: u8,
        vaddr_base: u8,
        srsrc_sgpr: u8,
        ssamp_sgpr: u8,
        dmask: u8,
    ) {
        self.encode_mimg_sample(0x20, vdst, vaddr_base, srsrc_sgpr, ssamp_sgpr, dmask);
    }

    /// Encodes AMD RDNA2 `IMAGE_SAMPLE_L` (`MIMG` opcode `0x24`, explicit mip-level LOD).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn image_sample_l(
        &mut self,
        vdst: u8,
        vaddr_base: u8,
        srsrc_sgpr: u8,
        ssamp_sgpr: u8,
        dmask: u8,
    ) {
        self.encode_mimg_sample(0x24, vdst, vaddr_base, srsrc_sgpr, ssamp_sgpr, dmask);
    }

    pub fn image_sample_lz(
        &mut self,
        vdst: u8,
        vaddr_base: u8,
        srsrc_sgpr: u8,
        ssamp_sgpr: u8,
        dmask: u8,
    ) {
        self.encode_mimg_sample(0x27, vdst, vaddr_base, srsrc_sgpr, ssamp_sgpr, dmask);
    }

    /// Encodes AMD RDNA2 `IMAGE_SAMPLE_C` (`MIMG` opcode `0x28`, hardware depth-compare).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn image_sample_c(
        &mut self,
        vdst: u8,
        vaddr_base: u8,
        srsrc_sgpr: u8,
        ssamp_sgpr: u8,
        dmask: u8,
    ) {
        self.encode_mimg_sample(0x28, vdst, vaddr_base, srsrc_sgpr, ssamp_sgpr, dmask);
    }

    /// Encodes AMD RDNA2 `IMAGE_SAMPLE_C_LZ` (`MIMG` opcode `0x2F`, hardware depth-compare at LOD 0).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn image_sample_c_lz(
        &mut self,
        vdst: u8,
        vaddr_base: u8,
        srsrc_sgpr: u8,
        ssamp_sgpr: u8,
        dmask: u8,
    ) {
        self.encode_mimg_sample(0x2F, vdst, vaddr_base, srsrc_sgpr, ssamp_sgpr, dmask);
    }

    /// Encodes AMD RDNA2 `IMAGE_GATHER4` (`MIMG` opcode `0x40`, 4-texel component gather).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn image_gather4(
        &mut self,
        vdst: u8,
        vaddr_base: u8,
        srsrc_sgpr: u8,
        ssamp_sgpr: u8,
        dmask: u8,
    ) {
        self.encode_mimg_sample(0x40, vdst, vaddr_base, srsrc_sgpr, ssamp_sgpr, dmask);
    }

    fn encode_mimg_sample(
        &mut self,
        opcode: u8,
        vdst: u8,
        vaddr_base: u8,
        srsrc_sgpr: u8,
        ssamp_sgpr: u8,
        dmask: u8,
    ) {
        // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
        // MIMG: [31:26]=0b111100, [24:18]=OP[6:0], [11:8]=DMASK, [5:3]=DIM (1 = 2D)
        self.words.push(
            (0b111100 << 26)
                | (u32::from(opcode) << 18)
                | (u32::from(dmask & 0xF) << 8)
                | (1u32 << 3),
        );
        self.words.push(
            (u32::from((ssamp_sgpr / 4) & 0x1F) << 21)
                | (u32::from((srsrc_sgpr / 4) & 0x1F) << 16)
                | (u32::from(vdst) << 8)
                | u32::from(vaddr_base),
        );
    }

    pub fn exp(&mut self, target: u8, en_mask: u8, compr: bool, done: bool, vsrcs: [u8; 4]) {
        self.words.push(
            (0b111110 << 26)
                | (u32::from(done) << 11)
                | (u32::from(compr) << 10)
                | (u32::from(target & 0x3F) << 4)
                | u32::from(en_mask & 0xF),
        );
        self.words.push(
            u32::from(vsrcs[0])
                | (u32::from(vsrcs[1]) << 8)
                | (u32::from(vsrcs[2]) << 16)
                | (u32::from(vsrcs[3]) << 24),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_scalar_vector_mem_and_bvh64_intersect_ray() {
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(0, Rdna2Operand::InlineInt(16));
        enc.s_add_u32(2, Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(4));
        enc.s_wqm_b64(Rdna2Operand::ExecLo, Rdna2Operand::ExecLo);
        enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(2), Rdna2Operand::InlineInt(64));
        enc.s_cbranch_scc0(3);
        enc.s_load_dwordx4(4, 0, 0x20);
        enc.buffer_load_dword(1, 0, 4, 0);
        enc.global_load_dword(2, 0, 4, 16);
        enc.v_mov_b32(3, Rdna2Operand::Literal32(1.5f32.to_bits()));
        enc.v_fma_f32(
            4,
            Rdna2Operand::Vgpr(1),
            Rdna2Operand::Vgpr(3),
            Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        );
        enc.v_add_f32(5, Rdna2Operand::Vgpr(4), 2);
        enc.v_mul_f32(6, Rdna2Operand::Vgpr(5), 3);
        enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(6), 4);
        enc.v_cndmask_b32(7, Rdna2Operand::Vgpr(5), 6);
        enc.image_bvh64_intersect_ray(20, 8, 8);
        enc.buffer_store_dword(20, 0, 12, 0);
        enc.s_branch(-1);
        enc.s_endpgm();

        let words = enc.finish();
        let decoded = Rdna2Decoder::decode(&words).expect("all RDNA2 instructions decode cleanly");
        assert_eq!(decoded.len(), 18);

        assert!(matches!(
            decoded[0].kind,
            Rdna2InsnKind::ScalarAlu {
                op: ScalarAluOp::SMovB32,
                ..
            }
        ));
        assert!(matches!(
            decoded[1].kind,
            Rdna2InsnKind::ScalarAlu {
                op: ScalarAluOp::SAddU32,
                ..
            }
        ));
        assert!(matches!(
            decoded[2].kind,
            Rdna2InsnKind::ScalarAlu {
                op: ScalarAluOp::SWqmB64,
                ..
            }
        ));
        assert!(matches!(
            decoded[3].kind,
            Rdna2InsnKind::ScalarCmp {
                op: ScalarCmpOp::SCmpLtU32,
                ..
            }
        ));
        assert!(matches!(
            decoded[4].kind,
            Rdna2InsnKind::ScalarCtrl {
                op: ScalarCtrlOp::SCbranchScc0,
                simm16: 3
            }
        ));
        assert!(matches!(
            decoded[5].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::SLoadDwordx4,
                offset: 0x20,
                is_scalar: true,
                ..
            }
        ));
        assert!(matches!(
            decoded[6].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::BufferLoadDword,
                data_reg: 1,
                addr_reg: 0,
                sbase_or_srsrc: 4,
                ..
            }
        ));
        assert!(matches!(
            decoded[7].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::GlobalLoadDword,
                data_reg: 2,
                addr_reg: 0,
                sbase_or_srsrc: 4,
                offset: 16,
                ..
            }
        ));
        assert!(matches!(
            decoded[8].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VMovB32,
                vdst: 3,
                src0: Rdna2Operand::Literal32(bits),
                ..
            } if bits == 1.5f32.to_bits()
        ));
        assert!(matches!(
            decoded[9].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VFmaF32,
                vdst: 4,
                ..
            }
        ));
        assert!(matches!(
            decoded[14].kind,
            Rdna2InsnKind::Bvh64IntersectRay(BvhIntersectRayDesc {
                opcode: 0xE7,
                vdst_vgpr: 20,
                vaddr_base_vgpr: 8,
                srsrc_sgpr: 8,
                node_ptr_vgpr_pair: (8, 9),
                tmax_vgpr: 10,
                origin_vgpr_xyz: (11, 12, 13),
                dir_vgpr_xyz: (14, 15, 16),
                inv_dir_vgpr_xyz: (17, 18, 19),
                ..
            })
        ));
        assert!(matches!(
            decoded[17].kind,
            Rdna2InsnKind::ScalarCtrl {
                op: ScalarCtrlOp::SEndpgm,
                ..
            }
        ));
    }

    #[test]
    fn rejects_empty_or_truncated_instruction_streams() {
        assert!(Rdna2Decoder::decode(&[]).is_err());
        // VOP3 without second word
        assert!(Rdna2Decoder::decode(&[0b110101 << 26]).is_err());
        // MIMG without second word
        assert!(Rdna2Decoder::decode(&[(0b111100 << 26) | (0x67 << 18) | 1]).is_err());
        // VOP1 with literal marker 0xFF but missing literal word
        assert!(Rdna2Decoder::decode(&[(0b011_1111 << 25) | (1 << 9) | 255]).is_err());
    }

    #[test]
    fn decodes_smem_s_buffer_load_dword_and_dwordx4() {
        let mut enc = Rdna2Encoder::new();
        enc.s_buffer_load_dwordx4(12, 0, 0);
        enc.s_buffer_load_dword(16, 4, 16);
        enc.s_endpgm();
        let words = enc.finish();
        let decoded = Rdna2Decoder::decode(&words).expect("SMEM buffer loads decode");
        assert_eq!(decoded.len(), 3);
        assert!(matches!(
            decoded[0].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::SBufferLoadDwordx4,
                data_reg: 12,
                sbase_or_srsrc: 0,
                offset: 0,
                is_scalar: true,
                ..
            }
        ));
        assert!(matches!(
            decoded[1].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::SBufferLoadDword,
                data_reg: 16,
                sbase_or_srsrc: 4,
                offset: 16,
                is_scalar: true,
                ..
            }
        ));
    }

    /// Decodes one raw word sequence and returns the first vector ALU op.
    fn decode_valu_op(words: &[u32]) -> VectorAluOp {
        match Rdna2Decoder::decode(words).expect("decode")[0].kind {
            Rdna2InsnKind::VectorAlu { op, .. } => op,
            ref other => panic!("expected VectorAlu, got {other:?}"),
        }
    }

    const fn vop1(op: u32) -> u32 {
        (0b011_1111 << 25) | (2 << 17) | (op << 9) | 256 // vdst=v2, src0=v0
    }

    const fn vop2(op: u32) -> u32 {
        (op << 25) | (2 << 17) | (1 << 9) | 256 // vdst=v2, vsrc1=v1, src0=v0
    }

    const fn vop3(op: u32) -> [u32; 2] {
        [(0b110101 << 26) | (op << 16) | 2, (1 << 9) | 256]
    }

    #[test]
    fn valu_opcodes_match_amd_rdna2_isa() {
        // Spec: AMD RDNA2 machine-readable ISA (https://gpuopen.com/machine-readable-isa/),
        // VOP1 / VOP2 / VOP3 opcode fields. VOP3 = 256 + VOP2 opcode, 384 + VOP1 opcode.
        assert_eq!(decode_valu_op(&[vop2(15)]), VectorAluOp::VMinF32); // V_MIN_F32
        assert_eq!(decode_valu_op(&[vop2(16)]), VectorAluOp::VMaxF32); // V_MAX_F32
        assert_eq!(decode_valu_op(&[vop2(26)]), VectorAluOp::VLshlrevB32); // V_LSHLREV_B32
        assert_eq!(decode_valu_op(&[vop1(42)]), VectorAluOp::VRcpF32); // V_RCP_F32
        assert_eq!(decode_valu_op(&[vop1(46)]), VectorAluOp::VRsqF32); // V_RSQ_F32
        assert_eq!(decode_valu_op(&[vop1(51)]), VectorAluOp::VSqrtF32); // V_SQRT_F32
        assert_eq!(decode_valu_op(&vop3(271)), VectorAluOp::VMinF32);
        assert_eq!(decode_valu_op(&vop3(272)), VectorAluOp::VMaxF32);
        assert_eq!(decode_valu_op(&vop3(282)), VectorAluOp::VLshlrevB32);
        assert_eq!(decode_valu_op(&vop3(426)), VectorAluOp::VRcpF32);
        assert_eq!(decode_valu_op(&vop3(430)), VectorAluOp::VRsqF32);
        assert_eq!(decode_valu_op(&vop3(435)), VectorAluOp::VSqrtF32);
        assert_eq!(decode_valu_op(&vop3(331)), VectorAluOp::VFmaF32); // V_FMA_F32
        assert_eq!(decode_valu_op(&[vop2(47)]), VectorAluOp::VCvtPkrtzF16F32); // V_CVT_PKRTZ_F16_F32
        assert_eq!(decode_valu_op(&vop3(303)), VectorAluOp::VCvtPkrtzF16F32);
        assert_eq!(decode_valu_op(&vop3(343)), VectorAluOp::VMed3F32); // V_MED3_F32
    }

    #[test]
    fn decodes_and_encodes_extended_m6_ops() {
        let mut enc = Rdna2Encoder::new();
        enc.s_load_dwordx8(8, 0, 0);
        enc.v_med3_f32(
            4,
            Rdna2Operand::Vgpr(1),
            Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
            Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
        );
        enc.buffer_atomic_add(2, 3, 4, 0, true);
        enc.image_sample_l(10, 4, 0, 4, 0xF);
        enc.s_endpgm();
        let decoded = Rdna2Decoder::decode(&enc.finish()).expect("extended M6 ops decode");
        assert_eq!(decoded.len(), 5);
        assert!(matches!(
            decoded[0].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::SLoadDwordx8,
                data_reg: 8,
                sbase_or_srsrc: 0,
                offset: 0,
                is_scalar: true,
                ..
            }
        ));
        assert!(matches!(
            decoded[1].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VMed3F32,
                vdst: 4,
                src1: Some(_),
                src2: Some(_),
                ..
            }
        ));
        assert!(matches!(
            decoded[2].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::BufferAtomicAdd,
                data_reg: 2,
                addr_reg: 3,
                sbase_or_srsrc: 4,
                is_scalar: false,
                ..
            }
        ));
        assert!(matches!(
            decoded[3].kind,
            Rdna2InsnKind::ImageSample(ImageSampleDesc {
                opcode: 0x24,
                explicit_lod: true,
                lod_zero: false,
                ..
            })
        ));
    }

    #[test]
    fn opcodes_that_are_not_shifts_or_sqrt_stay_unknown() {
        // VOP2 20 is V_MAX_U32 (not a left shift); VOP1 45 is not V_SQRT_F32 (that is 51).
        assert_eq!(decode_valu_op(&[vop2(20)]), VectorAluOp::Unknown(20));
        assert!(matches!(
            decode_valu_op(&[vop1(45)]),
            VectorAluOp::Unknown(_)
        ));
        assert_eq!(decode_valu_op(&vop3(276)), VectorAluOp::Unknown(276));
    }

    #[test]
    fn encoder_round_trips_lshlrev_rsq_sqrt() {
        let mut enc = Rdna2Encoder::new();
        enc.v_lshlrev_b32(3, Rdna2Operand::InlineInt(4), 5);
        enc.v_rsq_f32(6, Rdna2Operand::Vgpr(7));
        enc.v_sqrt_f32(8, Rdna2Operand::Vgpr(9));
        let insns = Rdna2Decoder::decode(&enc.finish()).expect("decode");
        let ops: Vec<VectorAluOp> = insns
            .iter()
            .map(|i| match i.kind {
                Rdna2InsnKind::VectorAlu { op, .. } => op,
                ref other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(
            ops,
            [
                VectorAluOp::VLshlrevB32,
                VectorAluOp::VRsqF32,
                VectorAluOp::VSqrtF32
            ]
        );
    }

    #[test]
    fn encoder_round_trips_ballot_popcount_and_vadd_dpp16() {
        let mut enc = Rdna2Encoder::new();
        enc.v_cmp_gt_f32(Rdna2Operand::Vgpr(1), 6);
        enc.s_mov_b64(24, Rdna2Operand::VccLo);
        enc.s_bcnt1_i32_b64(26, Rdna2Operand::Sgpr(24));
        enc.v_add_f32_dpp(2, 2, 2, 0x111, 0xF, 0xF, true);
        let insns = Rdna2Decoder::decode(&enc.finish()).expect("decode subgroup/dpp insns");
        assert_eq!(insns.len(), 4);
        assert!(matches!(
            insns[0].kind,
            Rdna2InsnKind::VectorCmp {
                op: VectorCmpOp::VCmpGtF32,
                ..
            }
        ));
        assert!(matches!(
            insns[1].kind,
            Rdna2InsnKind::ScalarAlu {
                op: ScalarAluOp::SMovB64,
                sdst: Rdna2Operand::Sgpr(24),
                src0: Rdna2Operand::VccLo,
                ..
            }
        ));
        assert!(matches!(
            insns[2].kind,
            Rdna2InsnKind::ScalarAlu {
                op: ScalarAluOp::SBcnt1I32B64,
                sdst: Rdna2Operand::Sgpr(26),
                src0: Rdna2Operand::Sgpr(24),
                ..
            }
        ));
        assert!(matches!(
            insns[3].kind,
            Rdna2InsnKind::VectorDpp {
                op: VectorAluOp::VAddF32,
                vdst: 2,
                vsrc0: 2,
                vsrc1: 2,
                dpp_ctrl: 0x111,
                row_mask: 0xF,
                bank_mask: 0xF,
                bound_ctrl: true,
            }
        ));
    }

    #[test]
    fn decodes_and_encodes_m7_graphics_isa_ops() {
        let mut enc = Rdna2Encoder::new();
        enc.v_bfe_u32(
            2,
            Rdna2Operand::Vgpr(0),
            Rdna2Operand::InlineInt(4),
            Rdna2Operand::InlineInt(8),
        );
        enc.v_bfe_i32(
            3,
            Rdna2Operand::Vgpr(0),
            Rdna2Operand::InlineInt(12),
            Rdna2Operand::InlineInt(8),
        );
        enc.v_bfi_b32(
            4,
            Rdna2Operand::Literal32(0x00FF_00FF),
            Rdna2Operand::Vgpr(1),
            Rdna2Operand::Vgpr(2),
        );
        enc.v_frexp_mant_f32(5, Rdna2Operand::Vgpr(1));
        enc.v_ldexp_f32(6, Rdna2Operand::Vgpr(5), Rdna2Operand::InlineInt(3));
        enc.image_sample_c(7, 8, 0, 4, 0x1);
        enc.image_sample_c_lz(8, 8, 0, 4, 0x1);
        enc.image_gather4(10, 12, 8, 12, 0x2);
        enc.s_endpgm();

        let decoded = Rdna2Decoder::decode(&enc.finish()).expect("M7 graphics ISA ops decode");
        assert_eq!(decoded.len(), 9);
        assert!(matches!(
            decoded[0].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VBfeU32,
                vdst: 2,
                ..
            }
        ));
        assert!(matches!(
            decoded[1].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VBfeI32,
                vdst: 3,
                ..
            }
        ));
        assert!(matches!(
            decoded[2].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VBfiB32,
                vdst: 4,
                ..
            }
        ));
        assert!(matches!(
            decoded[3].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VFrexpMantF32,
                vdst: 5,
                ..
            }
        ));
        assert!(matches!(
            decoded[4].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VLdexpF32,
                vdst: 6,
                ..
            }
        ));
        assert!(matches!(
            decoded[5].kind,
            Rdna2InsnKind::ImageSample(ImageSampleDesc {
                opcode: 0x28,
                depth_compare: true,
                lod_zero: false,
                gather4: false,
                ..
            })
        ));
        assert!(matches!(
            decoded[6].kind,
            Rdna2InsnKind::ImageSample(ImageSampleDesc {
                opcode: 0x2F,
                depth_compare: true,
                lod_zero: true,
                gather4: false,
                ..
            })
        ));
        assert!(matches!(
            decoded[7].kind,
            Rdna2InsnKind::ImageSample(ImageSampleDesc {
                opcode: 0x40,
                depth_compare: false,
                gather4: true,
                dmask: 0x2,
                ..
            })
        ));
    }

    // Raw words below are assembled by hand from AMD's machine-readable RDNA2 ISA, never through
    // `Rdna2Encoder`, so a wrong number shared by the encoder and decoder cannot pass.
    // Spec: https://gpuopen.com/machine-readable-isa/

    #[test]
    fn scalar_alu_opcodes_match_amd_rdna2_isa() {
        let decode_op =
            |word: u32| match Rdna2Decoder::decode(&[word]).expect("SALU decodes")[0].kind {
                Rdna2InsnKind::ScalarAlu { op, .. } => op,
                ref other => panic!("expected ScalarAlu, got {other:?}"),
            };
        let sop2 = |op: u32| (0b10 << 30) | (op << 23) | (2 << 16) | (1 << 8);
        for (op, want) in [
            (0, ScalarAluOp::SAddU32),
            (1, ScalarAluOp::SSubU32),
            (2, ScalarAluOp::SAddI32),
            (14, ScalarAluOp::SAndB32),
            (15, ScalarAluOp::SAndB64),
            (16, ScalarAluOp::SOrB32),
            (17, ScalarAluOp::SOrB64),
            (30, ScalarAluOp::SLshlB32),
            (38, ScalarAluOp::SMulI32),
            // 28 is S_XNOR_B32 and 44 is S_ABSDIFF_I32: neither is lifted yet.
            (28, ScalarAluOp::UnknownSop2(28)),
            (44, ScalarAluOp::UnknownSop2(44)),
        ] {
            assert_eq!(decode_op(sop2(op)), want, "SOP2 opcode {op}");
        }
        let sop1 = |op: u32| (0b1_0111_1101 << 23) | (2 << 16) | (op << 8);
        for (op, want) in [
            // 14 is S_BCNT0_I32_B64 (counts zero bits).
            (14, ScalarAluOp::UnknownSop1(14)),
            (15, ScalarAluOp::SBcnt1I32B32),
            (16, ScalarAluOp::SBcnt1I32B64),
        ] {
            assert_eq!(decode_op(sop1(op)), want, "SOP1 opcode {op}");
        }
    }

    #[test]
    fn mubuf_opcodes_match_amd_rdna2_isa() {
        for (op, want) in [
            (0x0C, MemOp::BufferLoadDword),
            (0x0E, MemOp::BufferLoadDwordx4),
            (0x1C, MemOp::BufferStoreDword),
            (0x1E, MemOp::BufferStoreDwordx4),
            // 0x1F is BUFFER_STORE_DWORDX3.
            (0x1F, MemOp::Unknown(0x1F)),
            (0x32, MemOp::BufferAtomicAdd),
        ] {
            let insns = Rdna2Decoder::decode(&[(0b111000 << 26) | (op << 18), 0]).unwrap();
            assert!(
                matches!(insns[0].kind, Rdna2InsnKind::Memory { op, .. } if op == want),
                "MUBUF opcode {op:#x}: {:?}",
                insns[0].kind
            );
        }
    }

    #[test]
    fn global_data_and_saddr_fields_match_amd_rdna2_isa() {
        // SEG[15:14]=2 (GLOBAL); word1: VDST[31:24], SADDR[22:16], DATA[15:8], ADDR[7:0].
        let store = [0xDC70_8010, 0x0006_0501]; // global_store_dword v1, v5, s[6:7] offset:16
        let load = [0xDC30_8010, 0x0706_0001]; // global_load_dword v7, v1, s[6:7] offset:16
        for (words, want_op, want_data) in [
            (store, MemOp::GlobalStoreDword, 5),
            (load, MemOp::GlobalLoadDword, 7),
        ] {
            assert_eq!(
                Rdna2Decoder::decode(&words).unwrap()[0].kind,
                Rdna2InsnKind::Memory {
                    op: want_op,
                    data_reg: want_data,
                    addr_reg: 1,
                    sbase_or_srsrc: 6,
                    offset: 16,
                    is_scalar: false,
                }
            );
        }
    }

    #[test]
    fn mimg_split_opcode_and_modifier_fields_match_amd_rdna2_isa() {
        let decode = |w0, w1| Rdna2Decoder::decode(&[w0, w1]).unwrap()[0].kind.clone();
        let w1 = 0x0002_1408; // SRSRC=s[8:11], VDATA=v20, VADDR=v8

        // OP[6:0]=0x67 at [24:18] and OP[7]=1 at bit 0: 0xE7, IMAGE_BVH64_INTERSECT_RAY.
        for (word1, want_a16) in [(w1, false), (w1 | (1 << 30), true)] {
            match decode(0xF19C_0F01, word1) {
                Rdna2InsnKind::Bvh64IntersectRay(d) => {
                    assert_eq!((d.opcode, d.vdst_vgpr, d.srsrc_sgpr), (0xE7, 20, 8));
                    assert_eq!(d.a16, want_a16);
                }
                other => panic!("expected BVH64, got {other:?}"),
            }
        }
        // 0xE6 is IMAGE_BVH_INTERSECT_RAY: 32-bit node pointer, so a different VADDR layout.
        assert!(matches!(
            decode(0xF198_0F01, w1),
            Rdna2InsnKind::MimgOther { opcode: 0xE6, .. }
        ));
        // image_sample dim:2D with SLC (bit 25), LWE (bit 17) and DLC (bit 7) set.
        match decode(0xF080_0F08 | (1 << 25) | (1 << 17) | (1 << 7), w1) {
            Rdna2InsnKind::ImageSample(d) => assert_eq!((d.opcode, d.dim), (0x20, 1)),
            other => panic!("expected IMAGE_SAMPLE, got {other:?}"),
        }
    }

    #[test]
    fn mimg_nsa_words_carry_four_vaddr_fields_each() {
        // NSA=3 (bits [2:1]): VADDR=v30, then VADDRA..VADDRK in consecutive bytes from bit 64.
        let words = [
            0xF19C_0F07,
            0x0002_141E,
            u32::from_le_bytes([12, 45, 3, 60]),
            u32::from_le_bytes([7, 22, 51, 18]),
            u32::from_le_bytes([33, 9, 41, 0]),
            0xBF81_0000, // s_endpgm
        ];
        let decoded = Rdna2Decoder::decode(&words).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].word_len, 5);
        match decoded[0].kind {
            Rdna2InsnKind::Bvh64IntersectRay(d) => {
                assert_eq!(d.node_ptr_vgpr_pair, (30, 12));
                assert_eq!(d.tmax_vgpr, 45);
                assert_eq!(d.origin_vgpr_xyz, (3, 60, 7));
                assert_eq!(d.dir_vgpr_xyz, (22, 51, 18));
                assert_eq!(d.inv_dir_vgpr_xyz, (33, 9, 41));
            }
            ref other => panic!("expected BVH64, got {other:?}"),
        }
    }

    #[test]
    fn bvh64_rejects_nsa_words_that_cannot_hold_twelve_addresses() {
        for (w0, nsa) in [(0xF19C_0F03, 1), (0xF19C_0F05, 2)] {
            let mut words = vec![w0, 0x0002_141E];
            words.resize(2 + nsa, 0);
            assert!(Rdna2Decoder::decode(&words).is_err(), "NSA={nsa}");
        }
    }

    #[test]
    fn encoder_emits_amd_rdna2_isa_words() {
        let mut enc = Rdna2Encoder::new();
        enc.s_bcnt1_i32_b64(2, Rdna2Operand::Sgpr(0));
        enc.buffer_load_dword(1, 0, 4, 0);
        enc.global_load_dword(7, 1, 6, 16);
        enc.image_bvh64_intersect_ray(20, 8, 8);
        assert_eq!(
            enc.finish(),
            [
                0xBE82_1000, // s_bcnt1_i32_b64 s2, s[0:1]
                0xE030_0000,
                0x0001_0100, // buffer_load_dword v1, s[4:7]
                0xDC30_8010,
                0x0706_0001, // global_load_dword v7, v1, s[6:7] offset:16
                0xF19C_0F01,
                0x0002_1408, // image_bvh64_intersect_ray v20, v8.., s[8:11]
            ]
        );
    }

    #[test]
    fn encoder_round_trips_signed_i32_scalar_and_vector_comparisons() {
        let mut enc = Rdna2Encoder::new();
        enc.s_cmp_lt_i32(Rdna2Operand::InlineInt(-1), Rdna2Operand::InlineInt(1));
        enc.s_cmp_le_i32(Rdna2Operand::InlineInt(-5), Rdna2Operand::InlineInt(-2));
        enc.s_cmp_gt_i32(Rdna2Operand::InlineInt(-2), Rdna2Operand::InlineInt(-5));
        enc.s_cmp_ge_i32(Rdna2Operand::InlineInt(-1), Rdna2Operand::InlineInt(-1));
        enc.v_cmp_lt_i32(Rdna2Operand::InlineInt(-1), 2);
        enc.v_cmp_le_i32(Rdna2Operand::InlineInt(-5), 3);
        enc.v_cmp_gt_i32(Rdna2Operand::InlineInt(-2), 4);
        enc.v_cmp_ge_i32(Rdna2Operand::InlineInt(-1), 5);
        let words = enc.finish();
        let decoded = Rdna2Decoder::decode(&words).expect("signed comparisons decode");
        assert_eq!(decoded.len(), 8);

        assert_eq!(
            decoded[0].kind,
            Rdna2InsnKind::ScalarCmp {
                op: ScalarCmpOp::SCmpLtI32,
                src0: Rdna2Operand::InlineInt(-1),
                src1: Rdna2Operand::InlineInt(1),
            }
        );
        assert_eq!(
            decoded[1].kind,
            Rdna2InsnKind::ScalarCmp {
                op: ScalarCmpOp::SCmpLeI32,
                src0: Rdna2Operand::InlineInt(-5),
                src1: Rdna2Operand::InlineInt(-2),
            }
        );
        assert_eq!(
            decoded[2].kind,
            Rdna2InsnKind::ScalarCmp {
                op: ScalarCmpOp::SCmpGtI32,
                src0: Rdna2Operand::InlineInt(-2),
                src1: Rdna2Operand::InlineInt(-5),
            }
        );
        assert_eq!(
            decoded[3].kind,
            Rdna2InsnKind::ScalarCmp {
                op: ScalarCmpOp::SCmpGeI32,
                src0: Rdna2Operand::InlineInt(-1),
                src1: Rdna2Operand::InlineInt(-1),
            }
        );
        assert_eq!(
            decoded[4].kind,
            Rdna2InsnKind::VectorCmp {
                op: VectorCmpOp::VCmpLtI32,
                src0: Rdna2Operand::InlineInt(-1),
                src1: Rdna2Operand::Vgpr(2),
                sdst: None,
            }
        );
        assert_eq!(
            decoded[5].kind,
            Rdna2InsnKind::VectorCmp {
                op: VectorCmpOp::VCmpLeI32,
                src0: Rdna2Operand::InlineInt(-5),
                src1: Rdna2Operand::Vgpr(3),
                sdst: None,
            }
        );
        assert_eq!(
            decoded[6].kind,
            Rdna2InsnKind::VectorCmp {
                op: VectorCmpOp::VCmpGtI32,
                src0: Rdna2Operand::InlineInt(-2),
                src1: Rdna2Operand::Vgpr(4),
                sdst: None,
            }
        );
        assert_eq!(
            decoded[7].kind,
            Rdna2InsnKind::VectorCmp {
                op: VectorCmpOp::VCmpGeI32,
                src0: Rdna2Operand::InlineInt(-1),
                src1: Rdna2Operand::Vgpr(5),
                sdst: None,
            }
        );
    }
}
