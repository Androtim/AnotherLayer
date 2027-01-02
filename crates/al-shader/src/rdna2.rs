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
    Vop3p,
    Vopc,
    Vintrp,
    Smem,
    Mubuf,
    Mtbuf,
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
    VSubrevF32,
    VMulLegacyF32,
    VMulF32,
    VFmacF32,
    VFmaF32,
    VMadmkF32,
    VMadakF32,
    VFmamkF32,
    VFmaakF32,
    VAddF16,
    VSubF16,
    VSubrevF16,
    VMulF16,
    VFmacF16,
    VFmamkF16,
    VFmaakF16,
    VMaxF16,
    VMinF16,
    VPkFmacF16,
    VCndmaskB32,
    VCvtF32I32,
    VCvtF32U32,
    VCvtU32F32,
    VCvtI32F32,
    VCvtF16F32,
    VCvtF32F16,
    VFractF32,
    VTruncF32,
    VCeilF32,
    VRndneF32,
    VFloorF32,
    VExpF32,
    VLogF32,
    VRcpF32,
    VRsqF32,
    VSqrtF32,
    /// `V_SIN_F32` (VOP1 `0x35` / VOP3 `0x1B5`): `sin(src0 * 2 * pi)`.
    VSinF32,
    /// `V_COS_F32` (VOP1 `0x36` / VOP3 `0x1B6`): `cos(src0 * 2 * pi)`.
    VCosF32,
    /// `V_DOT2C_F32_F16` (VOP2 `0x02` / VOP3 `0x102`): packed f16x2 dot product accumulating into `vdst`.
    VDot2cF32F16,
    /// `V_READFIRSTLANE_B32` (VOP1 `0x02` / VOP3 `0x182`): broadcast first active lane of `src0` to `sdst`.
    VReadfirstlaneB32,
    /// `V_AND_OR_B32` (VOP3 `0x371`): `(src0 & src1) | src2`.
    VAndOrB32,
    /// `V_CVT_PKRTZ_F16_F32`: two f32 -> packed f16x2, round toward zero (low = src0, high = src1).
    VCvtPkrtzF16F32,
    VAddNcU32,
    VSubNcU32,
    VSubrevNcU32,
    VAddCoCiU32,
    VSubCoCiU32,
    VSubrevCoCiU32,
    VLshlrevB32,
    VLshrrevB32,
    VAshrrevI32,
    VAndB32,
    VOrB32,
    VXorB32,
    VXnorB32,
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
    /// `V_LSHL_ADD_U32` (VOP3 `0x346`): `(src0 << (src1 & 31)) + src2`.
    VLshlAddU32,
    /// `V_LDEXP_F32` (VOP3 `0x362`): IEEE-754 scale `src0 * 2^src1`.
    VLdexpF32,
    Unknown(u16),
}

/// Vector comparison writing VCC / SGPR mask (`VOPC`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorCmpOp {
    VCmpFF32,
    VCmpLtF32,
    VCmpEqF32,
    VCmpLeF32,
    VCmpGtF32,
    VCmpLgF32,
    VCmpGeF32,
    VCmpOF32,
    VCmpUF32,
    VCmpNgeF32,
    VCmpNlgF32,
    VCmpNgtF32,
    VCmpNleF32,
    VCmpNeqF32,
    VCmpNltF32,
    VCmpTruF32,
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

/// Pixel-shader parameter interpolation instruction (`VINTRP`, `top6 = 0b110010`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VintrpOp {
    VInterpP1F32,
    VInterpP2F32,
    VInterpMovF32,
    Unknown(u8),
}

/// Packed / mixed-precision 3-source vector ALU operation (`VOP3P`, `top6 = 0b110011`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vop3pOp {
    VPkMadI16,
    VPkMulLoU16,
    VPkAddI16,
    VPkSubI16,
    VPkLshlrevB16,
    VPkLshrrevB16,
    VPkAshrrevI16,
    VPkMaxI16,
    VPkMinI16,
    VPkMadU16,
    VPkAddU16,
    VPkSubU16,
    VPkMaxU16,
    VPkMinU16,
    VPkFmaF16,
    VPkAddF16,
    VPkMulF16,
    VPkMinF16,
    VPkMaxF16,
    VDot2F32F16,
    VDot2I32I16,
    VDot2U32U16,
    VDot4I32I8,
    VDot4U32U8,
    VDot8I32I4,
    VDot8U32U4,
    VFmaMixF32,
    VFmaMixloF16,
    VFmaMixhiF16,
    Unknown(u8),
}

/// Decoded `VOP3P` instruction payload (`top6 = 0b110011`, GFX10.3).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vop3pDesc {
    pub op: Vop3pOp,
    pub vdst: u8,
    pub src0: Rdna2Operand,
    pub src1: Rdna2Operand,
    pub src2: Option<Rdna2Operand>,
    /// `op_sel[2:0]` from word 0 bits `13:11`.
    pub op_sel: u8,
    /// `op_sel_hi[2:0]` (bit 0 = w1[27], bit 1 = w1[28], bit 2 = w0[14]).
    pub op_sel_hi: u8,
    /// `neg[2:0]` (low-half / scalar negate) from word 1 bits `31:29`.
    pub neg: u8,
    /// `neg_hi[2:0]` (high-half negate / mix abs) from word 0 bits `10:8`.
    pub neg_hi: u8,
    pub clamp: bool,
}

/// Typed buffer format load/store operation (`MTBUF`, `top6 = 0b111010`, GFX10.3).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtbufOp {
    TbufferLoadFormatX,
    TbufferLoadFormatXy,
    TbufferLoadFormatXyz,
    TbufferLoadFormatXyzw,
    TbufferStoreFormatX,
    TbufferStoreFormatXy,
    TbufferStoreFormatXyz,
    TbufferStoreFormatXyzw,
    TbufferLoadFormatD16X,
    TbufferLoadFormatD16Xy,
    TbufferLoadFormatD16Xyz,
    TbufferLoadFormatD16Xyzw,
    TbufferStoreFormatD16X,
    TbufferStoreFormatD16Xy,
    TbufferStoreFormatD16Xyz,
    TbufferStoreFormatD16Xyzw,
    Unknown(u8),
}

impl MtbufOp {
    /// Returns the number of components (`1..=4`) accessed by this `MTBUF` operation.
    #[must_use]
    pub const fn component_count(self) -> u8 {
        match self {
            Self::TbufferLoadFormatX
            | Self::TbufferStoreFormatX
            | Self::TbufferLoadFormatD16X
            | Self::TbufferStoreFormatD16X => 1,
            Self::TbufferLoadFormatXy
            | Self::TbufferStoreFormatXy
            | Self::TbufferLoadFormatD16Xy
            | Self::TbufferStoreFormatD16Xy => 2,
            Self::TbufferLoadFormatXyz
            | Self::TbufferStoreFormatXyz
            | Self::TbufferLoadFormatD16Xyz
            | Self::TbufferStoreFormatD16Xyz => 3,
            Self::TbufferLoadFormatXyzw
            | Self::TbufferStoreFormatXyzw
            | Self::TbufferLoadFormatD16Xyzw
            | Self::TbufferStoreFormatD16Xyzw
            | Self::Unknown(_) => 4,
        }
    }

    /// Returns `true` if this `MTBUF` operation is a store.
    #[must_use]
    pub const fn is_store(self) -> bool {
        matches!(
            self,
            Self::TbufferStoreFormatX
                | Self::TbufferStoreFormatXy
                | Self::TbufferStoreFormatXyz
                | Self::TbufferStoreFormatXyzw
                | Self::TbufferStoreFormatD16X
                | Self::TbufferStoreFormatD16Xy
                | Self::TbufferStoreFormatD16Xyz
                | Self::TbufferStoreFormatD16Xyzw
        )
    }
}

/// Decoded `MTBUF` instruction payload (`top6 = 0b111010`, GFX10.3).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtbufDesc {
    pub op: MtbufOp,
    /// GFX10.3 unified 7-bit buffer format field (word 0 bits `25:19`).
    pub format: u8,
    pub offset: u16,
    pub offen: bool,
    pub idxen: bool,
    pub glc: bool,
    pub dlc: bool,
    pub slc: bool,
    pub tfe: bool,
    pub vaddr: u8,
    pub vdata: u8,
    pub srsrc: u8,
    pub soffset: u8,
}

/// Non-sampler `MIMG` load/store instruction (`IMAGE_LOAD` `0x00`, `IMAGE_STORE` `0x08`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageLoadStoreDesc {
    pub opcode: u8,
    pub is_store: bool,
    pub vdata_vgpr: u8,
    pub vaddr_base_vgpr: u8,
    pub extra_vaddr_vgprs: [Option<u8>; 12],
    pub srsrc_sgpr: u8,
    pub dim: u8,
    pub dmask: u8,
    pub a16: bool,
    pub unorm: bool,
}

/// Scalar / vector buffer / global memory operation (`SMEM`, `MUBUF`, `GLOBAL`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemOp {
    SLoadDword,
    SLoadDwordx2,
    SLoadDwordx4,
    SLoadDwordx8,
    SLoadDwordx16,
    SBufferLoadDword,
    SBufferLoadDwordx2,
    SBufferLoadDwordx4,
    SBufferLoadDwordx8,
    SBufferLoadDwordx16,
    BufferLoadDword,
    BufferLoadDwordx2,
    BufferLoadDwordx3,
    BufferLoadDwordx4,
    BufferStoreDword,
    BufferStoreDwordx2,
    BufferStoreDwordx3,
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
    Vintrp {
        op: VintrpOp,
        vdst: u8,
        vsrc: u8,
        attr: u8,
        attrchan: u8,
    },
    Vop3p(Vop3pDesc),
    Mtbuf(MtbufDesc),
    Memory {
        op: MemOp,
        data_reg: u8,
        addr_reg: u8,
        sbase_or_srsrc: u8,
        offset: i32,
        is_scalar: bool,
        offen: bool,
        idxen: bool,
        soffset: u8,
    },
    Bvh64IntersectRay(BvhIntersectRayDesc),
    ImageSample(ImageSampleDesc),
    ImageLoadStore(ImageLoadStoreDesc),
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
        // 32-bit VINTRP and 64-bit encoding prefixes occupy [31:26] = 0b110010..0b111110.
        let top6 = (w0 >> 26) & 0x3F;
        match top6 {
            // VINTRP: 0b110010 (0x32, 32-bit)
            0b110010 => return Ok(Self::decode_vintrp(pc, w0)),
            // VOP3P: 0b110011 (0x33, 64-bit + optional literal)
            0b110011 => return Self::decode_vop3p(words, pc, w0),
            // VOP3: 0b110101 (0x35)
            0b110101 => return Self::decode_vop3(words, pc, w0),
            // FLAT / SCRATCH / GLOBAL: 0b110111 (0x37)
            0b110111 => return Self::decode_flat_global(words, pc, w0),
            // MUBUF: 0b111000 (0x38)
            0b111000 => return Self::decode_mubuf(words, pc, w0),
            // MTBUF: 0b111010 (0x3A)
            0b111010 => return Self::decode_mtbuf(words, pc, w0),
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
        // Zero-filled alignment word (0x0000_0000): treat as a 1-DWORD no-op.
        if w0 == 0 {
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len: 1,
                format: Rdna2Format::Vop2,
                kind: Rdna2InsnKind::VectorAlu {
                    op: VectorAluOp::VNop,
                    vdst: 0,
                    src0: Rdna2Operand::InlineInt(0),
                    src1: None,
                    src2: None,
                },
            });
        }
        let op_raw = ((w0 >> 25) & 0x3F) as u8;
        let vdst = ((w0 >> 17) & 0xFF) as u8;
        let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
        let src0_raw = (w0 & 0x1FF) as u16;
        // Spec: AMD RDNA2 (GFX10.3) ISA VOP2 opcode table.
        let op = match op_raw {
            0x01 => VectorAluOp::VCndmaskB32,
            0x02 => VectorAluOp::VDot2cF32F16,
            0x03 => VectorAluOp::VAddF32,
            0x04 => VectorAluOp::VSubF32,
            0x05 => VectorAluOp::VSubrevF32,
            0x07 => VectorAluOp::VMulLegacyF32,
            0x08 => VectorAluOp::VMulF32,
            0x0F => VectorAluOp::VMinF32,
            0x10 => VectorAluOp::VMaxF32,
            0x16 => VectorAluOp::VLshrrevB32,
            0x18 => VectorAluOp::VAshrrevI32,
            0x1A => VectorAluOp::VLshlrevB32,
            0x1B => VectorAluOp::VAndB32,
            0x1C => VectorAluOp::VOrB32,
            0x1D => VectorAluOp::VXorB32,
            0x1E => VectorAluOp::VXnorB32,
            0x20 => VectorAluOp::VMadmkF32,
            0x21 => VectorAluOp::VMadakF32,
            0x25 => VectorAluOp::VAddNcU32,
            0x26 => VectorAluOp::VSubNcU32,
            0x27 => VectorAluOp::VSubrevNcU32,
            0x28 => VectorAluOp::VAddCoCiU32,
            0x29 => VectorAluOp::VSubCoCiU32,
            0x2A => VectorAluOp::VSubrevCoCiU32,
            0x2B => VectorAluOp::VFmacF32,
            0x2C => VectorAluOp::VFmamkF32,
            0x2D => VectorAluOp::VFmaakF32,
            // Spec: AMD RDNA2 ISA, VOP2 V_CVT_PKRTZ_F16_F32 = 47 (VOP3 = 256 + 47 = 303)
            0x2F => VectorAluOp::VCvtPkrtzF16F32,
            0x32 => VectorAluOp::VAddF16,
            0x33 => VectorAluOp::VSubF16,
            0x34 => VectorAluOp::VSubrevF16,
            0x35 => VectorAluOp::VMulF16,
            0x36 => VectorAluOp::VFmacF16,
            0x37 => VectorAluOp::VFmamkF16,
            0x38 => VectorAluOp::VFmaakF16,
            0x39 => VectorAluOp::VMaxF16,
            0x3A => VectorAluOp::VMinF16,
            0x3C => VectorAluOp::VPkFmacF16,
            other => VectorAluOp::Unknown(u16::from(other)),
        };
        // GFX10.3 MADK / FMAK instructions always carry a mandatory trailing 32-bit literal K.
        if matches!(
            op,
            VectorAluOp::VMadmkF32
                | VectorAluOp::VMadakF32
                | VectorAluOp::VFmamkF32
                | VectorAluOp::VFmaakF32
                | VectorAluOp::VFmamkF16
                | VectorAluOp::VFmaakF16
        ) {
            let k = Self::read_literal(words, pc, 1)?;
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len: 2,
                format: Rdna2Format::Vop2,
                kind: Rdna2InsnKind::VectorAlu {
                    op,
                    vdst,
                    src0: Rdna2Operand::from_src9(src0_raw, Some(k)),
                    src1: Some(Rdna2Operand::Vgpr(vsrc1)),
                    src2: Some(Rdna2Operand::Literal32(k)),
                },
            });
        }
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
            0x00 => VectorAluOp::VNop,
            0x01 => VectorAluOp::VMovB32,
            0x02 => VectorAluOp::VReadfirstlaneB32,
            0x05 => VectorAluOp::VCvtF32I32,
            0x06 => VectorAluOp::VCvtF32U32,
            0x07 => VectorAluOp::VCvtU32F32,
            0x08 => VectorAluOp::VCvtI32F32,
            0x0A => VectorAluOp::VCvtF16F32,
            0x0B => VectorAluOp::VCvtF32F16,
            0x20 => VectorAluOp::VFractF32,
            0x21 => VectorAluOp::VTruncF32,
            0x22 => VectorAluOp::VCeilF32,
            0x23 => VectorAluOp::VRndneF32,
            0x24 => VectorAluOp::VFloorF32,
            0x25 => VectorAluOp::VExpF32,
            0x27 => VectorAluOp::VLogF32,
            0x2A => VectorAluOp::VRcpF32,
            0x2E => VectorAluOp::VRsqF32,
            0x33 => VectorAluOp::VSqrtF32,
            0x35 => VectorAluOp::VSinF32,
            0x36 => VectorAluOp::VCosF32,
            0x40 => VectorAluOp::VFrexpMantF32,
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

    /// Decodes a 32-bit RDNA2 `VINTRP` instruction (`top6 = 0b110010` / `0x32`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    fn decode_vintrp(pc: usize, w0: u32) -> Rdna2Instruction {
        // VINTRP Word0: [31:26]=0b110010, [25:18]=VDST, [17:16]=OP, [15:10]=ATTR, [9:8]=ATTRCHAN, [7:0]=VSRC
        let vdst = ((w0 >> 18) & 0xFF) as u8;
        let op_raw = ((w0 >> 16) & 0x3) as u8;
        let attr = ((w0 >> 10) & 0x3F) as u8;
        let attrchan = ((w0 >> 8) & 0x3) as u8;
        let vsrc = (w0 & 0xFF) as u8;
        let op = match op_raw {
            0 => VintrpOp::VInterpP1F32,
            1 => VintrpOp::VInterpP2F32,
            2 => VintrpOp::VInterpMovF32,
            other => VintrpOp::Unknown(other),
        };
        Rdna2Instruction {
            word_offset: pc,
            word_len: 1,
            format: Rdna2Format::Vintrp,
            kind: Rdna2InsnKind::Vintrp {
                op,
                vdst,
                vsrc,
                attr,
                attrchan,
            },
        }
    }

    /// Decodes a 64-bit RDNA2 `VOP3P` instruction (`top6 = 0b110011` / `0x33`, plus optional literal).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    fn decode_vop3p(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let w1 = *words.get(pc + 1).ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!("truncated 64-bit VOP3P instruction at word {pc}"),
            )
        })?;
        // GFX10.3 VOP3P Word0: [31:24]=0xCC, [23:16]=OP, [15]=CLAMP, [14]=OP_SEL_HI[2],
        //                      [13:11]=OP_SEL[2:0], [10:8]=NEG_HI[2:0], [7:0]=VDST
        // GFX10.3 VOP3P Word1: [31:29]=NEG[2:0], [28]=OP_SEL_HI[1], [27]=OP_SEL_HI[0],
        //                      [26:18]=SRC2, [17:9]=SRC1, [8:0]=SRC0
        let op_raw = ((w0 >> 16) & 0xFF) as u8;
        let vdst = (w0 & 0xFF) as u8;
        let neg_hi = ((w0 >> 8) & 0x7) as u8;
        let op_sel = ((w0 >> 11) & 0x7) as u8;
        let op_sel_hi_2 = ((w0 >> 14) & 0x1) as u8;
        let clamp = ((w0 >> 15) & 0x1) != 0;

        let src0_raw = (w1 & 0x1FF) as u16;
        let src1_raw = ((w1 >> 9) & 0x1FF) as u16;
        let src2_raw = ((w1 >> 18) & 0x1FF) as u16;
        let op_sel_hi_0 = ((w1 >> 27) & 0x1) as u8;
        let op_sel_hi_1 = ((w1 >> 28) & 0x1) as u8;
        let op_sel_hi = op_sel_hi_0 | (op_sel_hi_1 << 1) | (op_sel_hi_2 << 2);
        let neg = ((w1 >> 29) & 0x7) as u8;

        let op = match op_raw {
            0x00 => Vop3pOp::VPkMadI16,
            0x01 => Vop3pOp::VPkMulLoU16,
            0x02 => Vop3pOp::VPkAddI16,
            0x03 => Vop3pOp::VPkSubI16,
            0x04 => Vop3pOp::VPkLshlrevB16,
            0x05 => Vop3pOp::VPkLshrrevB16,
            0x06 => Vop3pOp::VPkAshrrevI16,
            0x07 => Vop3pOp::VPkMaxI16,
            0x08 => Vop3pOp::VPkMinI16,
            0x09 => Vop3pOp::VPkMadU16,
            0x0A => Vop3pOp::VPkAddU16,
            0x0B => Vop3pOp::VPkSubU16,
            0x0C => Vop3pOp::VPkMaxU16,
            0x0D => Vop3pOp::VPkMinU16,
            0x0E => Vop3pOp::VPkFmaF16,
            0x0F => Vop3pOp::VPkAddF16,
            0x10 => Vop3pOp::VPkMulF16,
            0x11 => Vop3pOp::VPkMinF16,
            0x12 => Vop3pOp::VPkMaxF16,
            0x13 => Vop3pOp::VDot2F32F16,
            0x14 => Vop3pOp::VDot2I32I16,
            0x15 => Vop3pOp::VDot2U32U16,
            0x16 => Vop3pOp::VDot4I32I8,
            0x17 => Vop3pOp::VDot4U32U8,
            0x18 => Vop3pOp::VDot8I32I4,
            0x19 => Vop3pOp::VDot8U32U4,
            0x20 => Vop3pOp::VFmaMixF32,
            0x21 => Vop3pOp::VFmaMixloF16,
            0x22 => Vop3pOp::VFmaMixhiF16,
            other => Vop3pOp::Unknown(other),
        };
        let has_src2 = matches!(
            op,
            Vop3pOp::VPkMadI16
                | Vop3pOp::VPkMadU16
                | Vop3pOp::VPkFmaF16
                | Vop3pOp::VDot2F32F16
                | Vop3pOp::VDot2I32I16
                | Vop3pOp::VDot2U32U16
                | Vop3pOp::VDot4I32I8
                | Vop3pOp::VDot4U32U8
                | Vop3pOp::VDot8I32I4
                | Vop3pOp::VDot8U32U4
                | Vop3pOp::VFmaMixF32
                | Vop3pOp::VFmaMixloF16
                | Vop3pOp::VFmaMixhiF16
        );
        let has_lit = src0_raw == 255 || src1_raw == 255 || (has_src2 && src2_raw == 255);
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 2)?)
        } else {
            None
        };
        let word_len = if has_lit { 3 } else { 2 };

        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len,
            format: Rdna2Format::Vop3p,
            kind: Rdna2InsnKind::Vop3p(Vop3pDesc {
                op,
                vdst,
                src0: Rdna2Operand::from_src9(src0_raw, lit),
                src1: Rdna2Operand::from_src9(src1_raw, lit),
                src2: has_src2.then(|| Rdna2Operand::from_src9(src2_raw, lit)),
                op_sel,
                op_sel_hi,
                neg,
                neg_hi,
                clamp,
            }),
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
        // VOP3 V_NOP (0x180) has no source operands; compilers may store marker bits in w0/w1
        // (including src2 == 255) without any trailing literal word.
        if op_raw == 0x180 {
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len: 2,
                format: Rdna2Format::Vop3,
                kind: Rdna2InsnKind::VectorAlu {
                    op: VectorAluOp::VNop,
                    vdst: 0,
                    src0: Rdna2Operand::InlineInt(0),
                    src1: None,
                    src2: None,
                },
            });
        }
        let vdst = (w0 & 0xFF) as u8;
        let src0_raw = (w1 & 0x1FF) as u16;
        let src1_raw = ((w1 >> 9) & 0x1FF) as u16;
        let src2_raw = ((w1 >> 18) & 0x1FF) as u16;

        if op_raw < 0x100 {
            let has_lit = src0_raw == 255 || src1_raw == 255;
            let lit = if has_lit {
                Some(Self::read_literal(words, pc, 2)?)
            } else {
                None
            };
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len: if has_lit { 3 } else { 2 },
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
            0x102 => VectorAluOp::VDot2cF32F16,
            0x103 => VectorAluOp::VAddF32,
            0x104 => VectorAluOp::VSubF32,
            0x105 => VectorAluOp::VSubrevF32,
            0x107 => VectorAluOp::VMulLegacyF32,
            0x108 => VectorAluOp::VMulF32,
            0x10F => VectorAluOp::VMinF32,
            0x110 => VectorAluOp::VMaxF32,
            0x116 => VectorAluOp::VLshrrevB32,
            0x118 => VectorAluOp::VAshrrevI32,
            0x11A => VectorAluOp::VLshlrevB32,
            0x11B => VectorAluOp::VAndB32,
            0x11C => VectorAluOp::VOrB32,
            0x11D => VectorAluOp::VXorB32,
            0x11E => VectorAluOp::VXnorB32,
            0x125 => VectorAluOp::VAddNcU32,
            0x126 => VectorAluOp::VSubNcU32,
            0x127 => VectorAluOp::VSubrevNcU32,
            0x128 => VectorAluOp::VAddCoCiU32,
            0x129 => VectorAluOp::VSubCoCiU32,
            0x12A => VectorAluOp::VSubrevCoCiU32,
            0x12B => VectorAluOp::VFmacF32,
            0x12F => VectorAluOp::VCvtPkrtzF16F32,
            0x132 => VectorAluOp::VAddF16,
            0x133 => VectorAluOp::VSubF16,
            0x134 => VectorAluOp::VSubrevF16,
            0x135 => VectorAluOp::VMulF16,
            0x136 => VectorAluOp::VFmacF16,
            0x139 => VectorAluOp::VMaxF16,
            0x13A => VectorAluOp::VMinF16,
            0x148 => VectorAluOp::VBfeU32,
            0x149 => VectorAluOp::VBfeI32,
            0x14A => VectorAluOp::VBfiB32,
            0x14B => VectorAluOp::VFmaF32,
            0x157 => VectorAluOp::VMed3F32,
            0x181 => VectorAluOp::VMovB32,
            0x182 => VectorAluOp::VReadfirstlaneB32,
            0x185 => VectorAluOp::VCvtF32I32,
            0x186 => VectorAluOp::VCvtF32U32,
            0x187 => VectorAluOp::VCvtU32F32,
            0x188 => VectorAluOp::VCvtI32F32,
            0x18A => VectorAluOp::VCvtF16F32,
            0x18B => VectorAluOp::VCvtF32F16,
            0x1A0 => VectorAluOp::VFractF32,
            0x1A1 => VectorAluOp::VTruncF32,
            0x1A2 => VectorAluOp::VCeilF32,
            0x1A3 => VectorAluOp::VRndneF32,
            0x1A4 => VectorAluOp::VFloorF32,
            0x1A5 => VectorAluOp::VExpF32,
            0x1A7 => VectorAluOp::VLogF32,
            0x1AA => VectorAluOp::VRcpF32,
            0x1AE => VectorAluOp::VRsqF32,
            0x1B3 => VectorAluOp::VSqrtF32,
            0x1B5 => VectorAluOp::VSinF32,
            0x1B6 => VectorAluOp::VCosF32,
            0x1C0 => VectorAluOp::VFrexpMantF32,
            0x346 => VectorAluOp::VLshlAddU32,
            0x362 => VectorAluOp::VLdexpF32,
            0x371 => VectorAluOp::VAndOrB32,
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
                | VectorAluOp::VLshlAddU32
                | VectorAluOp::VAndOrB32
        );
        let has_src1 = !(0x180..0x200).contains(&op_raw);
        let has_lit =
            src0_raw == 255 || (has_src1 && src1_raw == 255) || (has_src2 && src2_raw == 255);
        let lit = if has_lit {
            Some(Self::read_literal(words, pc, 2)?)
        } else {
            None
        };
        let word_len = if has_lit { 3 } else { 2 };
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
        let soffset = ((w1 >> 25) & 0x7F) as u8;
        let op = match op_raw {
            0x00 => MemOp::SLoadDword,
            0x01 => MemOp::SLoadDwordx2,
            0x02 => MemOp::SLoadDwordx4,
            0x03 => MemOp::SLoadDwordx8,
            0x04 => MemOp::SLoadDwordx16,
            0x08 => MemOp::SBufferLoadDword,
            0x09 => MemOp::SBufferLoadDwordx2,
            0x0A => MemOp::SBufferLoadDwordx4,
            0x0B => MemOp::SBufferLoadDwordx8,
            0x0C => MemOp::SBufferLoadDwordx16,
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
                offen: false,
                idxen: false,
                soffset,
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
        // GFX10.3 MUBUF Word0: [31:26]=0b111000, [24:18]=OP, [15]=DLC, [14]=GLC,
        //                      [13]=IDXEN, [12]=OFFEN, [11:0]=OFFSET
        // GFX10.3 MUBUF Word1: [31:24]=SOFFSET, [23]=TFE, [22]=SLC,
        //                      [20:16]=SRSRC/4, [15:8]=VDATA, [7:0]=VADDR
        let op_raw = ((w0 >> 18) & 0x7F) as u8;
        let idxen = ((w0 >> 13) & 0x1) != 0;
        let offen = ((w0 >> 12) & 0x1) != 0;
        let offset = (w0 & 0xFFF) as i32;
        let soffset = ((w1 >> 24) & 0xFF) as u8;
        let srsrc = (((w1 >> 16) & 0x1F) as u8).saturating_mul(4);
        let vdata = ((w1 >> 8) & 0xFF) as u8;
        let vaddr = (w1 & 0xFF) as u8;
        // Spec: https://gpuopen.com/machine-readable-isa/ (ENC_MUBUF)
        let op = match op_raw {
            0x0C => MemOp::BufferLoadDword,
            0x0D => MemOp::BufferLoadDwordx2,
            0x0E => MemOp::BufferLoadDwordx4,
            0x0F => MemOp::BufferLoadDwordx3,
            0x1C => MemOp::BufferStoreDword,
            0x1D => MemOp::BufferStoreDwordx2,
            0x1E => MemOp::BufferStoreDwordx4,
            0x1F => MemOp::BufferStoreDwordx3,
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
                offen,
                idxen,
                soffset,
            },
        })
    }

    /// Decodes a 64-bit RDNA2 `MTBUF` instruction (`top6 = 0b111010` / `0x3A`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    fn decode_mtbuf(words: &[u32], pc: usize, w0: u32) -> Result<Rdna2Instruction, AlError> {
        let w1 = *words.get(pc + 1).ok_or_else(|| {
            AlError::parse(
                "shader::rdna2",
                format!("truncated MTBUF instruction at word {pc}"),
            )
        })?;
        // GFX10.3 MTBUF Word0: [31:26]=0b111010, [25:19]=FORMAT, [18:16]=OP[2:0],
        //                      [15]=DLC, [14]=GLC, [13]=IDXEN, [12]=OFFEN, [11:0]=OFFSET
        // GFX10.3 MTBUF Word1: [31:24]=SOFFSET, [23]=TFE, [22]=SLC, [21]=OP[3],
        //                      [20:16]=SRSRC/4, [15:8]=VDATA, [7:0]=VADDR
        let format = ((w0 >> 19) & 0x7F) as u8;
        let op_lo = ((w0 >> 16) & 0x7) as u8;
        let op_hi = ((w1 >> 21) & 0x1) as u8;
        let op_raw = op_lo | (op_hi << 3);
        let dlc = ((w0 >> 15) & 0x1) != 0;
        let glc = ((w0 >> 14) & 0x1) != 0;
        let idxen = ((w0 >> 13) & 0x1) != 0;
        let offen = ((w0 >> 12) & 0x1) != 0;
        let offset = (w0 & 0xFFF) as u16;

        let vaddr = (w1 & 0xFF) as u8;
        let vdata = ((w1 >> 8) & 0xFF) as u8;
        let srsrc = (((w1 >> 16) & 0x1F) as u8).saturating_mul(4);
        let slc = ((w1 >> 22) & 0x1) != 0;
        let tfe = ((w1 >> 23) & 0x1) != 0;
        let soffset = ((w1 >> 24) & 0xFF) as u8;

        let op = match op_raw {
            0x0 => MtbufOp::TbufferLoadFormatX,
            0x1 => MtbufOp::TbufferLoadFormatXy,
            0x2 => MtbufOp::TbufferLoadFormatXyz,
            0x3 => MtbufOp::TbufferLoadFormatXyzw,
            0x4 => MtbufOp::TbufferStoreFormatX,
            0x5 => MtbufOp::TbufferStoreFormatXy,
            0x6 => MtbufOp::TbufferStoreFormatXyz,
            0x7 => MtbufOp::TbufferStoreFormatXyzw,
            0x8 => MtbufOp::TbufferLoadFormatD16X,
            0x9 => MtbufOp::TbufferLoadFormatD16Xy,
            0xA => MtbufOp::TbufferLoadFormatD16Xyz,
            0xB => MtbufOp::TbufferLoadFormatD16Xyzw,
            0xC => MtbufOp::TbufferStoreFormatD16X,
            0xD => MtbufOp::TbufferStoreFormatD16Xy,
            0xE => MtbufOp::TbufferStoreFormatD16Xyz,
            0xF => MtbufOp::TbufferStoreFormatD16Xyzw,
            other => MtbufOp::Unknown(other),
        };
        Ok(Rdna2Instruction {
            word_offset: pc,
            word_len: 2,
            format: Rdna2Format::Mtbuf,
            kind: Rdna2InsnKind::Mtbuf(MtbufDesc {
                op,
                format,
                offset,
                offen,
                idxen,
                glc,
                dlc,
                slc,
                tfe,
                vaddr,
                vdata,
                srsrc,
                soffset,
            }),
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
                offen: false,
                idxen: false,
                soffset: 0x80,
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

        if matches!(opcode, 0x00 | 0x08) {
            return Ok(Rdna2Instruction {
                word_offset: pc,
                word_len,
                format: Rdna2Format::Mimg,
                kind: Rdna2InsnKind::ImageLoadStore(ImageLoadStoreDesc {
                    opcode,
                    is_store: opcode == 0x08,
                    vdata_vgpr: vdst,
                    vaddr_base_vgpr: vaddr0,
                    extra_vaddr_vgprs,
                    srsrc_sgpr: srsrc,
                    dim,
                    dmask,
                    a16,
                    unorm,
                }),
            });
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
    // V_CMP_*_F32 (0x00..=0x0F) and V_CMPX_*_F32 (0x10..=0x1F) share the same low-4-bit predicate.
    match op_raw {
        0x00 | 0x10 => VectorCmpOp::VCmpFF32,
        0x01 | 0x11 => VectorCmpOp::VCmpLtF32,
        0x02 | 0x12 => VectorCmpOp::VCmpEqF32,
        0x03 | 0x13 => VectorCmpOp::VCmpLeF32,
        0x04 | 0x14 => VectorCmpOp::VCmpGtF32,
        0x05 | 0x15 => VectorCmpOp::VCmpLgF32,
        0x06 | 0x16 => VectorCmpOp::VCmpGeF32,
        0x07 | 0x17 => VectorCmpOp::VCmpOF32,
        0x08 | 0x18 => VectorCmpOp::VCmpUF32,
        0x09 | 0x19 => VectorCmpOp::VCmpNgeF32,
        0x0A | 0x1A => VectorCmpOp::VCmpNlgF32,
        0x0B | 0x1B => VectorCmpOp::VCmpNgtF32,
        0x0C | 0x1C => VectorCmpOp::VCmpNleF32,
        0x0D | 0x1D => VectorCmpOp::VCmpNeqF32,
        0x0E | 0x1E => VectorCmpOp::VCmpNltF32,
        0x0F | 0x1F => VectorCmpOp::VCmpTruF32,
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

    #[allow(clippy::too_many_arguments)]
    fn encode_mubuf_flags(
        &mut self,
        op: u32,
        vdata: u8,
        vaddr: u8,
        srsrc_sgpr: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
        soffset: u8,
    ) {
        self.words.push(
            (0b111000 << 26)
                | ((op & 0x7F) << 18)
                | (u32::from(idxen) << 13)
                | (u32::from(offen) << 12)
                | u32::from(offset & 0xFFF),
        );
        self.words.push(
            (u32::from(soffset) << 24)
                | (u32::from((srsrc_sgpr / 4) & 0x1F) << 16)
                | (u32::from(vdata) << 8)
                | u32::from(vaddr),
        );
    }

    fn encode_mubuf(&mut self, op: u32, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf_flags(op, vdata, vaddr, srsrc_sgpr, offset, false, false, 0);
    }

    /// Encodes a 64-bit GFX10.3 `MUBUF` instruction with explicit `offen`, `idxen`, and `soffset`.
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    #[allow(clippy::too_many_arguments)]
    pub fn mubuf(
        &mut self,
        op: u8,
        vdata: u8,
        vaddr: u8,
        srsrc_sgpr: u8,
        soffset: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
    ) {
        self.encode_mubuf_flags(
            u32::from(op),
            vdata,
            vaddr,
            srsrc_sgpr,
            offset,
            offen,
            idxen,
            soffset,
        );
    }

    pub fn buffer_load_dword(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf(0x0C, vdata, vaddr, srsrc_sgpr, offset);
    }

    pub fn buffer_load_dwordx2(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf(0x0D, vdata, vaddr, srsrc_sgpr, offset);
    }

    pub fn buffer_load_dwordx3(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf(0x0F, vdata, vaddr, srsrc_sgpr, offset);
    }

    pub fn buffer_load_dwordx4(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf(0x0E, vdata, vaddr, srsrc_sgpr, offset);
    }

    pub fn buffer_store_dword(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf(0x1C, vdata, vaddr, srsrc_sgpr, offset);
    }

    pub fn buffer_store_dwordx2(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf(0x1D, vdata, vaddr, srsrc_sgpr, offset);
    }

    pub fn buffer_store_dwordx3(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf(0x1F, vdata, vaddr, srsrc_sgpr, offset);
    }

    pub fn buffer_store_dwordx4(&mut self, vdata: u8, vaddr: u8, srsrc_sgpr: u8, offset: u16) {
        self.encode_mubuf(0x1E, vdata, vaddr, srsrc_sgpr, offset);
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

    /// Encodes `VOP3 V_NOP` (`0x180`) with arbitrary marker bits in word 0 / word 1.
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_nop_e64(&mut self, w0_low: u16, w1: u32) {
        self.words
            .push((0b110101 << 26) | (0x180u32 << 16) | u32::from(w0_low));
        self.words.push(w1);
    }

    /// Encodes a 32-bit `VINTRP` instruction (`0=p1_f32`, `1=p2_f32`, `2=mov_f32`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_interp(&mut self, op: u8, vdst: u8, vsrc: u8, attr: u8, attrchan: u8) {
        self.words.push(
            (0b110010 << 26)
                | (u32::from(vdst) << 18)
                | (u32::from(op & 0x3) << 16)
                | (u32::from(attr & 0x3F) << 10)
                | (u32::from(attrchan & 0x3) << 8)
                | u32::from(vsrc),
        );
    }

    pub fn v_interp_p1_f32(&mut self, vdst: u8, vsrc: u8, attr: u8, attrchan: u8) {
        self.v_interp(0, vdst, vsrc, attr, attrchan);
    }

    pub fn v_interp_p2_f32(&mut self, vdst: u8, vsrc: u8, attr: u8, attrchan: u8) {
        self.v_interp(1, vdst, vsrc, attr, attrchan);
    }

    pub fn v_interp_mov_f32(&mut self, vdst: u8, vsrc: u8, attr: u8, attrchan: u8) {
        self.v_interp(2, vdst, vsrc, attr, attrchan);
    }

    /// Encodes a 64-bit GFX10.3 `VOP3P` instruction (`top6 = 0b110011`, plus optional literal).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    #[allow(clippy::too_many_arguments)]
    pub fn vop3p(
        &mut self,
        opcode: u8,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Option<Rdna2Operand>,
        op_sel: u8,
        op_sel_hi: u8,
        neg: u8,
        neg_hi: u8,
        clamp: bool,
    ) {
        let (s0, l0) = src0.to_src9();
        let (s1, l1) = src1.to_src9();
        let (s2, l2) = src2.map_or((0u16, None), Rdna2Operand::to_src9);
        let w0 = (0xCCu32 << 24)
            | (u32::from(opcode) << 16)
            | (u32::from(clamp) << 15)
            | (u32::from((op_sel_hi >> 2) & 0x1) << 14)
            | (u32::from(op_sel & 0x7) << 11)
            | (u32::from(neg_hi & 0x7) << 8)
            | u32::from(vdst);
        let w1 = (u32::from(neg & 0x7) << 29)
            | (u32::from((op_sel_hi >> 1) & 0x1) << 28)
            | (u32::from(op_sel_hi & 0x1) << 27)
            | (u32::from(s2 & 0x1FF) << 18)
            | (u32::from(s1 & 0x1FF) << 9)
            | u32::from(s0 & 0x1FF);
        self.words.push(w0);
        self.words.push(w1);
        if let Some(l) = l0.or(l1).or(l2) {
            self.words.push(l);
        }
    }

    /// Encodes a 64-bit GFX10.3 `MTBUF` instruction (`top6 = 0b111010`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    #[allow(clippy::too_many_arguments)]
    pub fn mtbuf(
        &mut self,
        opcode: u8,
        format: u8,
        vdata: u8,
        vaddr: u8,
        srsrc_sgpr: u8,
        soffset: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
    ) {
        let w0 = (0b111010 << 26)
            | (u32::from(format & 0x7F) << 19)
            | (u32::from(opcode & 0x7) << 16)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | u32::from(offset & 0xFFF);
        let w1 = (u32::from(soffset) << 24)
            | (u32::from((opcode >> 3) & 0x1) << 21)
            | (u32::from((srsrc_sgpr / 4) & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        self.words.push(w0);
        self.words.push(w1);
    }

    pub fn v_subrev_f32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (0x05u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_madak_f32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8, k: f32) {
        let (s0, _) = src0.to_src9();
        self.words.push(
            (0x21u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        self.words.push(k.to_bits());
    }

    pub fn v_fmamk_f32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8, k: f32) {
        let (s0, _) = src0.to_src9();
        self.words.push(
            (0x2Cu32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        self.words.push(k.to_bits());
    }

    pub fn v_fmaak_f32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8, k: f32) {
        let (s0, _) = src0.to_src9();
        self.words.push(
            (0x2Du32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        self.words.push(k.to_bits());
    }

    pub fn v_fmaak_f16(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8, k_bits: u32) {
        let (s0, _) = src0.to_src9();
        self.words.push(
            (0x38u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        self.words.push(k_bits);
    }

    pub fn v_sub_co_ci_u32(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (0x29u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_exp_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (0x25u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_log_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (0x27u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    pub fn v_lshl_add_u32(
        &mut self,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Rdna2Operand,
    ) {
        self.encode_vop3_3src(0x346, vdst, src0, src1, src2);
    }

    /// Encodes AMD RDNA2 `V_SIN_F32` (`VOP1` opcode `0x35`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_sin_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (0x35u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `V_SIN_F32` (`VOP3` opcode `0x1B5`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_sin_f32_e64(&mut self, vdst: u8, src0: Rdna2Operand) {
        self.encode_vop3_3src(
            0x1B5,
            vdst,
            src0,
            Rdna2Operand::InlineInt(0),
            Rdna2Operand::InlineInt(0),
        );
    }

    /// Encodes AMD RDNA2 `V_COS_F32` (`VOP1` opcode `0x36`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_cos_f32(&mut self, vdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(vdst) << 17) | (0x36u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `V_COS_F32` (`VOP3` opcode `0x1B6`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_cos_f32_e64(&mut self, vdst: u8, src0: Rdna2Operand) {
        self.encode_vop3_3src(
            0x1B6,
            vdst,
            src0,
            Rdna2Operand::InlineInt(0),
            Rdna2Operand::InlineInt(0),
        );
    }

    /// Encodes AMD RDNA2 `V_DOT2C_F32_F16` (`VOP2` opcode `0x02`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_dot2c_f32_f16(&mut self, vdst: u8, src0: Rdna2Operand, vsrc1: u8) {
        let (s0, lit) = src0.to_src9();
        self.words.push(
            (0x02u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(s0),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `V_READFIRSTLANE_B32` (`VOP1` opcode `0x02`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_readfirstlane_b32(&mut self, sdst: u8, src0: Rdna2Operand) {
        let (s0, lit) = src0.to_src9();
        self.words
            .push((0b011_1111 << 25) | (u32::from(sdst) << 17) | (0x02u32 << 9) | u32::from(s0));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    /// Encodes AMD RDNA2 `V_AND_OR_B32` (`VOP3` opcode `0x371`).
    // Spec: https://gpuopen.com/documentation/amd-isa-documentation/
    pub fn v_and_or_b32(
        &mut self,
        vdst: u8,
        src0: Rdna2Operand,
        src1: Rdna2Operand,
        src2: Rdna2Operand,
    ) {
        self.encode_vop3_3src(0x371, vdst, src0, src1, src2);
    }

    pub fn v_cmp_e64(&mut self, op: u8, sdst: u8, src0: Rdna2Operand, src1: Rdna2Operand) {
        let (s0, l0) = src0.to_src9();
        let (s1, l1) = src1.to_src9();
        self.words
            .push((0b110101 << 26) | (u32::from(op) << 16) | u32::from(sdst));
        self.words.push((u32::from(s1) << 9) | u32::from(s0));
        if let Some(l) = l0.or(l1) {
            self.words.push(l);
        }
    }

    pub fn s_buffer_load_dwordx16(&mut self, sdata: u8, sbase_sgpr: u8, offset: u32) {
        self.encode_smem(0x0C, sdata, sbase_sgpr, offset);
    }

    pub fn image_load(&mut self, vdst: u8, vaddr_base: u8, srsrc_sgpr: u8, dmask: u8) {
        self.encode_mimg_sample(0x00, vdst, vaddr_base, srsrc_sgpr, 0, dmask);
    }

    pub fn image_store(&mut self, vdata: u8, vaddr_base: u8, srsrc_sgpr: u8, dmask: u8) {
        self.encode_mimg_sample(0x08, vdata, vaddr_base, srsrc_sgpr, 0, dmask);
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
            (0x0D, MemOp::BufferLoadDwordx2),
            (0x0E, MemOp::BufferLoadDwordx4),
            (0x0F, MemOp::BufferLoadDwordx3),
            (0x1C, MemOp::BufferStoreDword),
            (0x1D, MemOp::BufferStoreDwordx2),
            (0x1E, MemOp::BufferStoreDwordx4),
            (0x1F, MemOp::BufferStoreDwordx3),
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
                    offen: false,
                    idxen: false,
                    soffset: 0x80,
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

    #[test]
    fn decodes_vop3_vnop_without_fetching_trailing_literal() {
        // VOP3 V_NOP (0x180) with src2 = 255 (0xFF << 18) and marker bits in word 0/1.
        // Must consume exactly 2 DWORDs (never a 3rd literal word).
        let w0 = (0b110101 << 26) | (0x180 << 16) | 0x00AB;
        let w1_with_src2_255 = (255u32 << 18) | (255u32 << 9) | 255u32;
        let w1_plain = 0x0000_1234;
        let words = [w0, w1_with_src2_255, w0, w1_plain, 0xBF81_0000];
        let decoded = Rdna2Decoder::decode(&words).expect("VOP3 V_NOP decodes cleanly");
        assert_eq!(decoded.len(), 3);
        assert_eq!(decoded[0].word_len, 2);
        assert_eq!(decoded[1].word_len, 2);
        assert!(matches!(
            decoded[0].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VNop,
                ..
            }
        ));
        assert!(matches!(
            decoded[2].kind,
            Rdna2InsnKind::ScalarCtrl {
                op: ScalarCtrlOp::SEndpgm,
                ..
            }
        ));
    }

    #[test]
    fn decodes_vintrp_vop3p_and_mtbuf_bitfields_per_gfx103_isa() {
        // Hand-assembled GFX10.3 words:
        // 1. v_interp_p1_f32 v4, v0, attr2.y (op=0, vdst=4, attr=2, attrchan=1, vsrc=0)
        let vintrp_p1 = (0b110010 << 26) | (4 << 18) | (2 << 10) | (1 << 8);
        // 2. v_interp_p2_f32 v4, v1, attr2.y (op=1, vdst=4, attr=2, attrchan=1, vsrc=1)
        let vintrp_p2 = (0b110010 << 26) | (4 << 18) | (1 << 16) | (2 << 10) | (1 << 8) | 1;
        // 3. v_interp_mov_f32 v5, p0, attr3.z (op=2, vdst=5, attr=3, attrchan=2, vsrc=2)
        let vintrp_mov = (0b110010 << 26) | (5 << 18) | (2 << 16) | (3 << 10) | (2 << 8) | 2;
        // 4. VOP3P v_fma_mix_f32 v6, v1, v2, v3 (op=0x20, op_sel=0b010, op_sel_hi=0b101, neg=0b001, neg_hi=0b010, clamp=1)
        let vop3p_w0 = (0xCCu32 << 24)
            | (0x20 << 16)
            | (1 << 15)
            | (1 << 14) // op_sel_hi[2]=1
            | (0b010 << 11)
            | (0b010 << 8)
            | 6;
        let vop3p_w1 = (0b001 << 29)
            | (1 << 27) // op_sel_hi[0]=1, op_sel_hi[1]=0
            | ((256 + 3) << 18)
            | ((256 + 2) << 9)
            | (256 + 1);
        // 5. MTBUF tbuffer_load_format_xyzw v[8:11], v0, s[4:7], 0 format:0x2B idxen offset:16
        let mtbuf_w0 = (0b111010 << 26) | (0x2B << 19) | (0x3 << 16) | (1 << 13) | 16;
        let mtbuf_w1 = (128u32 << 24) | (1 << 16) | (8 << 8);
        // 6. MTBUF tbuffer_load_format_d16_xyzw (op=0xB => op[2:0]=3, w1[21]=1)
        let mtbuf_d16_w0 = (0b111010 << 26) | (0x15 << 19) | (0x3 << 16) | 32;
        let mtbuf_d16_w1 = (128u32 << 24) | (1 << 21) | (2 << 16) | (12 << 8) | 1;

        let words = [
            vintrp_p1,
            vintrp_p2,
            vintrp_mov,
            vop3p_w0,
            vop3p_w1,
            mtbuf_w0,
            mtbuf_w1,
            mtbuf_d16_w0,
            mtbuf_d16_w1,
            0xBF81_0000,
        ];
        let decoded = Rdna2Decoder::decode(&words).expect("GFX10.3 encodings decode");
        assert_eq!(decoded.len(), 7);
        assert_eq!(
            decoded[0].kind,
            Rdna2InsnKind::Vintrp {
                op: VintrpOp::VInterpP1F32,
                vdst: 4,
                vsrc: 0,
                attr: 2,
                attrchan: 1,
            }
        );
        assert_eq!(
            decoded[1].kind,
            Rdna2InsnKind::Vintrp {
                op: VintrpOp::VInterpP2F32,
                vdst: 4,
                vsrc: 1,
                attr: 2,
                attrchan: 1,
            }
        );
        assert_eq!(
            decoded[2].kind,
            Rdna2InsnKind::Vintrp {
                op: VintrpOp::VInterpMovF32,
                vdst: 5,
                vsrc: 2,
                attr: 3,
                attrchan: 2,
            }
        );
        assert_eq!(
            decoded[3].kind,
            Rdna2InsnKind::Vop3p(Vop3pDesc {
                op: Vop3pOp::VFmaMixF32,
                vdst: 6,
                src0: Rdna2Operand::Vgpr(1),
                src1: Rdna2Operand::Vgpr(2),
                src2: Some(Rdna2Operand::Vgpr(3)),
                op_sel: 0b010,
                op_sel_hi: 0b101,
                neg: 0b001,
                neg_hi: 0b010,
                clamp: true,
            })
        );
        assert_eq!(
            decoded[4].kind,
            Rdna2InsnKind::Mtbuf(MtbufDesc {
                op: MtbufOp::TbufferLoadFormatXyzw,
                format: 0x2B,
                offset: 16,
                offen: false,
                idxen: true,
                glc: false,
                dlc: false,
                slc: false,
                tfe: false,
                vaddr: 0,
                vdata: 8,
                srsrc: 4,
                soffset: 128,
            })
        );
        assert_eq!(
            decoded[5].kind,
            Rdna2InsnKind::Mtbuf(MtbufDesc {
                op: MtbufOp::TbufferLoadFormatD16Xyzw,
                format: 0x15,
                offset: 32,
                offen: false,
                idxen: false,
                glc: false,
                dlc: false,
                slc: false,
                tfe: false,
                vaddr: 1,
                vdata: 12,
                srsrc: 8,
                soffset: 128,
            })
        );
    }

    #[test]
    fn decodes_gfx103_madk_fmak_vop1_vop3_smem_mimg_opcodes() {
        let mut enc = Rdna2Encoder::new();
        enc.v_subrev_f32(1, Rdna2Operand::Vgpr(0), 2);
        enc.v_madak_f32(3, Rdna2Operand::Vgpr(1), 2, 0.5);
        enc.v_fmamk_f32(4, Rdna2Operand::Vgpr(3), 2, 2.0);
        enc.v_fmaak_f32(5, Rdna2Operand::Vgpr(4), 2, 1.0);
        enc.v_fmaak_f16(6, Rdna2Operand::Vgpr(5), 2, 0x3C00);
        enc.v_sub_co_ci_u32(7, Rdna2Operand::Vgpr(0), 1);
        enc.v_exp_f32(8, Rdna2Operand::Vgpr(5));
        enc.v_log_f32(9, Rdna2Operand::Vgpr(8));
        enc.v_lshl_add_u32(
            10,
            Rdna2Operand::Vgpr(7),
            Rdna2Operand::InlineInt(2),
            Rdna2Operand::InlineInt(4),
        );
        enc.v_cmp_e64(0x0D, 12, Rdna2Operand::Vgpr(8), Rdna2Operand::Vgpr(9));
        enc.s_buffer_load_dwordx16(16, 0, 0);
        enc.image_load(12, 0, 4, 0xF);
        enc.image_store(12, 0, 8, 0xF);
        enc.s_endpgm();

        let decoded = Rdna2Decoder::decode(&enc.finish()).expect("all extended GFX10.3 ops decode");
        assert_eq!(decoded.len(), 14);
        assert!(matches!(
            decoded[0].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VSubrevF32,
                ..
            }
        ));
        assert_eq!(decoded[1].word_len, 2);
        assert!(matches!(
            decoded[1].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VMadakF32,
                src2: Some(Rdna2Operand::Literal32(bits)),
                ..
            } if bits == 0.5f32.to_bits()
        ));
        assert_eq!(decoded[2].word_len, 2);
        assert!(matches!(
            decoded[2].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VFmamkF32,
                ..
            }
        ));
        assert_eq!(decoded[3].word_len, 2);
        assert!(matches!(
            decoded[3].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VFmaakF32,
                ..
            }
        ));
        assert_eq!(decoded[4].word_len, 2);
        assert!(matches!(
            decoded[4].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VFmaakF16,
                ..
            }
        ));
        assert!(matches!(
            decoded[5].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VSubCoCiU32,
                ..
            }
        ));
        assert!(matches!(
            decoded[6].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VExpF32,
                ..
            }
        ));
        assert!(matches!(
            decoded[7].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VLogF32,
                ..
            }
        ));
        assert!(matches!(
            decoded[8].kind,
            Rdna2InsnKind::VectorAlu {
                op: VectorAluOp::VLshlAddU32,
                ..
            }
        ));
        assert!(matches!(
            decoded[9].kind,
            Rdna2InsnKind::VectorCmp {
                op: VectorCmpOp::VCmpNeqF32,
                sdst: Some(12),
                ..
            }
        ));
        assert!(matches!(
            decoded[10].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::SBufferLoadDwordx16,
                data_reg: 16,
                is_scalar: true,
                ..
            }
        ));
        assert!(matches!(
            decoded[11].kind,
            Rdna2InsnKind::ImageLoadStore(ImageLoadStoreDesc {
                opcode: 0x00,
                is_store: false,
                ..
            })
        ));
        assert!(matches!(
            decoded[12].kind,
            Rdna2InsnKind::ImageLoadStore(ImageLoadStoreDesc {
                opcode: 0x08,
                is_store: true,
                ..
            })
        ));
    }

    #[test]
    fn mubuf_offen_idxen_soffset_round_trip() {
        let mut enc = Rdna2Encoder::new();
        // 1. Byte-offset MUBUF load: idxen=false, offen=true, soffset=0x80 (inline 0), offset=0
        enc.mubuf(0x0E, 12, 9, 8, 0x80, 0, true, false);
        // 2. Indexed MUBUF load: idxen=true, offen=false, soffset=0x84 (inline +4), offset=8
        enc.mubuf(0x0E, 16, 0, 12, 0x84, 8, false, true);
        // 3. Default helper (idxen=false, offen=false, soffset=0x80)
        enc.buffer_load_dwordx4(20, 2, 4, 16);
        enc.s_endpgm();

        let decoded = Rdna2Decoder::decode(&enc.finish()).expect("MUBUF flags decode");
        assert_eq!(decoded.len(), 4);
        assert_eq!(
            decoded[0].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::BufferLoadDwordx4,
                data_reg: 12,
                addr_reg: 9,
                sbase_or_srsrc: 8,
                offset: 0,
                is_scalar: false,
                offen: true,
                idxen: false,
                soffset: 0x80,
            }
        );
        assert_eq!(
            decoded[1].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::BufferLoadDwordx4,
                data_reg: 16,
                addr_reg: 0,
                sbase_or_srsrc: 12,
                offset: 8,
                is_scalar: false,
                offen: false,
                idxen: true,
                soffset: 0x84,
            }
        );
        assert_eq!(
            decoded[2].kind,
            Rdna2InsnKind::Memory {
                op: MemOp::BufferLoadDwordx4,
                data_reg: 20,
                addr_reg: 2,
                sbase_or_srsrc: 4,
                offset: 16,
                is_scalar: false,
                offen: false,
                idxen: false,
                soffset: 0,
            }
        );
    }
}
