//! Entry #322: Systematic SM5 DXBC & DXIL specification audit tests and HLSL idiom hardening.
//!
//! Cross-checks every SM5 opcode, operand type, system value, resource dimension,
//! interpolation mode, component mask, tessellator token, and DXIL `dx.op.*` intrinsic ID
//! against Microsoft's official `D3D12TokenizedProgramFormat.hpp`, `d3dcommon.h`, `d3d12.h`,
//! and `DirectXShaderCompiler` (`DxilConstants.h` / `hctdb.py`).

use crate::dxbc::{
    build_dxbc_container, encode_dxbc_signature_chunk, parse_dxbc_container,
    spec_audit_sm5_opcodes, spec_audit_sm5_reg_types, DxbcProgramStage, Sm5Opcode, Sm5RegType,
};
use crate::dxil::{spec_audit_dxop_table, spec_audit_normalize_semantic_kind};
use crate::hlsl::{compile_hlsl_to_dxbc, HlslCompileOptions};
use crate::passes::WaveTarget;
use crate::spirv::validate_spirv;
use crate::tessellation::{
    build_sm5_domain_shex, build_sm5_hull_shex, parse_sm5_domain_metadata, parse_sm5_hull_metadata,
    Sm5DomainSpec, Sm5HullSpec, Sm5TessFactorSemantic, TessellatorDomain,
    TessellatorOutputPrimitive, TessellatorPartitioning,
};
use crate::{lower_dxbc_to_spirv, parse_sm5_program};

fn hlsl_opts<'a>(entry_point: &'a str, target: &'a str) -> HlslCompileOptions<'a> {
    HlslCompileOptions {
        source_name: "entry322.hlsl",
        entry_point,
        target,
        defines: &[],
        flags: 0,
    }
}

const EXPECTED_SM5_OPCODES: &[(&str, u16, &str)] = &[
    ("SM5_OP_ADD", 0x00, "D3D10_SB_OPCODE_ADD"),
    ("SM5_OP_AND", 0x01, "D3D10_SB_OPCODE_AND"),
    ("SM5_OP_BREAK", 0x02, "D3D10_SB_OPCODE_BREAK"),
    ("SM5_OP_BREAKC", 0x03, "D3D10_SB_OPCODE_BREAKC"),
    ("SM5_OP_CASE", 0x06, "D3D10_SB_OPCODE_CASE"),
    ("SM5_OP_CONTINUE", 0x07, "D3D10_SB_OPCODE_CONTINUE"),
    ("SM5_OP_CONTINUEC", 0x08, "D3D10_SB_OPCODE_CONTINUEC"),
    ("SM5_OP_CUT", 0x09, "D3D10_SB_OPCODE_CUT"),
    ("SM5_OP_DEFAULT", 0x0A, "D3D10_SB_OPCODE_DEFAULT"),
    ("SM5_OP_DERIV_RTX", 0x0B, "D3D10_SB_OPCODE_DERIV_RTX"),
    ("SM5_OP_DERIV_RTY", 0x0C, "D3D10_SB_OPCODE_DERIV_RTY"),
    ("SM5_OP_DISCARD", 0x0D, "D3D10_SB_OPCODE_DISCARD"),
    ("SM5_OP_DIV", 0x0E, "D3D10_SB_OPCODE_DIV"),
    ("SM5_OP_DP2", 0x0F, "D3D10_SB_OPCODE_DP2"),
    ("SM5_OP_DP3", 0x10, "D3D10_SB_OPCODE_DP3"),
    ("SM5_OP_DP4", 0x11, "D3D10_SB_OPCODE_DP4"),
    ("SM5_OP_ELSE", 0x12, "D3D10_SB_OPCODE_ELSE"),
    ("SM5_OP_EMIT", 0x13, "D3D10_SB_OPCODE_EMIT"),
    ("SM5_OP_EMIT_THEN_CUT", 0x14, "D3D10_SB_OPCODE_EMITTHENCUT"),
    ("SM5_OP_ENDIF", 0x15, "D3D10_SB_OPCODE_ENDIF"),
    ("SM5_OP_ENDLOOP", 0x16, "D3D10_SB_OPCODE_ENDLOOP"),
    ("SM5_OP_ENDSWITCH", 0x17, "D3D10_SB_OPCODE_ENDSWITCH"),
    ("SM5_OP_EQ", 0x18, "D3D10_SB_OPCODE_EQ"),
    ("SM5_OP_EXP", 0x19, "D3D10_SB_OPCODE_EXP"),
    ("SM5_OP_FRC", 0x1A, "D3D10_SB_OPCODE_FRC"),
    ("SM5_OP_FTOI", 0x1B, "D3D10_SB_OPCODE_FTOI"),
    ("SM5_OP_FTOU", 0x1C, "D3D10_SB_OPCODE_FTOU"),
    ("SM5_OP_GE", 0x1D, "D3D10_SB_OPCODE_GE"),
    ("SM5_OP_IADD", 0x1E, "D3D10_SB_OPCODE_IADD"),
    ("SM5_OP_IF", 0x1F, "D3D10_SB_OPCODE_IF"),
    ("SM5_OP_IEQ", 0x20, "D3D10_SB_OPCODE_IEQ"),
    ("SM5_OP_IGE", 0x21, "D3D10_SB_OPCODE_IGE"),
    ("SM5_OP_ILT", 0x22, "D3D10_SB_OPCODE_ILT"),
    ("SM5_OP_IMAD", 0x23, "D3D10_SB_OPCODE_IMAD"),
    ("SM5_OP_IMAX", 0x24, "D3D10_SB_OPCODE_IMAX"),
    ("SM5_OP_IMIN", 0x25, "D3D10_SB_OPCODE_IMIN"),
    ("SM5_OP_IMUL", 0x26, "D3D10_SB_OPCODE_IMUL"),
    ("SM5_OP_INE", 0x27, "D3D10_SB_OPCODE_INE"),
    ("SM5_OP_INEG", 0x28, "D3D10_SB_OPCODE_INEG"),
    ("SM5_OP_ISHL", 0x29, "D3D10_SB_OPCODE_ISHL"),
    ("SM5_OP_ISHR", 0x2A, "D3D10_SB_OPCODE_ISHR"),
    ("SM5_OP_ITOF", 0x2B, "D3D10_SB_OPCODE_ITOF"),
    ("SM5_OP_LD", 0x2D, "D3D10_SB_OPCODE_LD"),
    ("SM5_OP_LD_MS", 0x2E, "D3D10_SB_OPCODE_LD_MS"),
    ("SM5_OP_LOG", 0x2F, "D3D10_SB_OPCODE_LOG"),
    ("SM5_OP_LOOP", 0x30, "D3D10_SB_OPCODE_LOOP"),
    ("SM5_OP_LT", 0x31, "D3D10_SB_OPCODE_LT"),
    ("SM5_OP_MAD", 0x32, "D3D10_SB_OPCODE_MAD"),
    ("SM5_OP_MIN", 0x33, "D3D10_SB_OPCODE_MIN"),
    ("SM5_OP_MAX", 0x34, "D3D10_SB_OPCODE_MAX"),
    ("SM5_OP_CUSTOMDATA", 0x35, "D3D10_SB_OPCODE_CUSTOMDATA"),
    ("SM5_OP_MOV", 0x36, "D3D10_SB_OPCODE_MOV"),
    ("SM5_OP_MOVC", 0x37, "D3D10_SB_OPCODE_MOVC"),
    ("SM5_OP_MUL", 0x38, "D3D10_SB_OPCODE_MUL"),
    ("SM5_OP_NE", 0x39, "D3D10_SB_OPCODE_NE"),
    ("SM5_OP_NOP", 0x3A, "D3D10_SB_OPCODE_NOP"),
    ("SM5_OP_NOT", 0x3B, "D3D10_SB_OPCODE_NOT"),
    ("SM5_OP_OR", 0x3C, "D3D10_SB_OPCODE_OR"),
    ("SM5_OP_RESINFO", 0x3D, "D3D10_SB_OPCODE_RESINFO"),
    ("SM5_OP_RET", 0x3E, "D3D10_SB_OPCODE_RET"),
    ("SM5_OP_RETC", 0x3F, "D3D10_SB_OPCODE_RETC"),
    ("SM5_OP_ROUND_NE", 0x40, "D3D10_SB_OPCODE_ROUND_NE"),
    ("SM5_OP_ROUND_NI", 0x41, "D3D10_SB_OPCODE_ROUND_NI"),
    ("SM5_OP_ROUND_PI", 0x42, "D3D10_SB_OPCODE_ROUND_PI"),
    ("SM5_OP_ROUND_Z", 0x43, "D3D10_SB_OPCODE_ROUND_Z"),
    ("SM5_OP_RSQ", 0x44, "D3D10_SB_OPCODE_RSQ"),
    ("SM5_OP_SAMPLE", 0x45, "D3D10_SB_OPCODE_SAMPLE"),
    ("SM5_OP_SAMPLE_C", 0x46, "D3D10_SB_OPCODE_SAMPLE_C"),
    ("SM5_OP_SAMPLE_C_LZ", 0x47, "D3D10_SB_OPCODE_SAMPLE_C_LZ"),
    ("SM5_OP_SAMPLE_L", 0x48, "D3D10_SB_OPCODE_SAMPLE_L"),
    ("SM5_OP_SAMPLE_D", 0x49, "D3D10_SB_OPCODE_SAMPLE_D"),
    ("SM5_OP_SAMPLE_B", 0x4A, "D3D10_SB_OPCODE_SAMPLE_B"),
    ("SM5_OP_SQRT", 0x4B, "D3D10_SB_OPCODE_SQRT"),
    ("SM5_OP_SWITCH", 0x4C, "D3D10_SB_OPCODE_SWITCH"),
    ("SM5_OP_SINCOS", 0x4D, "D3D10_SB_OPCODE_SINCOS"),
    ("SM5_OP_UDIV", 0x4E, "D3D10_SB_OPCODE_UDIV"),
    ("SM5_OP_ULT", 0x4F, "D3D10_SB_OPCODE_ULT"),
    ("SM5_OP_UGE", 0x50, "D3D10_SB_OPCODE_UGE"),
    ("SM5_OP_UMUL", 0x51, "D3D10_SB_OPCODE_UMUL"),
    ("SM5_OP_UMAD", 0x52, "D3D10_SB_OPCODE_UMAD"),
    ("SM5_OP_UMAX", 0x53, "D3D10_SB_OPCODE_UMAX"),
    ("SM5_OP_UMIN", 0x54, "D3D10_SB_OPCODE_UMIN"),
    ("SM5_OP_USHR", 0x55, "D3D10_SB_OPCODE_USHR"),
    ("SM5_OP_UTOF", 0x56, "D3D10_SB_OPCODE_UTOF"),
    ("SM5_OP_XOR", 0x57, "D3D10_SB_OPCODE_XOR"),
    ("SM5_OP_DCL_RESOURCE", 0x58, "D3D10_SB_OPCODE_DCL_RESOURCE"),
    (
        "SM5_OP_DCL_CONSTANT_BUFFER",
        0x59,
        "D3D10_SB_OPCODE_DCL_CONSTANT_BUFFER",
    ),
    ("SM5_OP_DCL_SAMPLER", 0x5A, "D3D10_SB_OPCODE_DCL_SAMPLER"),
    (
        "SM5_OP_DCL_INDEX_RANGE",
        0x5B,
        "D3D10_SB_OPCODE_DCL_INDEX_RANGE",
    ),
    (
        "SM5_OP_DCL_OUTPUT_TOPOLOGY",
        0x5C,
        "D3D10_SB_OPCODE_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY",
    ),
    (
        "SM5_OP_DCL_INPUT_PRIMITIVE",
        0x5D,
        "D3D10_SB_OPCODE_DCL_GS_INPUT_PRIMITIVE",
    ),
    (
        "SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT",
        0x5E,
        "D3D10_SB_OPCODE_DCL_MAX_OUTPUT_VERTEX_COUNT",
    ),
    ("SM5_OP_DCL_INPUT", 0x5F, "D3D10_SB_OPCODE_DCL_INPUT"),
    (
        "SM5_OP_DCL_INPUT_SGV",
        0x60,
        "D3D10_SB_OPCODE_DCL_INPUT_SGV",
    ),
    (
        "SM5_OP_DCL_INPUT_SIV",
        0x61,
        "D3D10_SB_OPCODE_DCL_INPUT_SIV",
    ),
    ("SM5_OP_DCL_INPUT_PS", 0x62, "D3D10_SB_OPCODE_DCL_INPUT_PS"),
    (
        "SM5_OP_DCL_INPUT_PS_SGV",
        0x63,
        "D3D10_SB_OPCODE_DCL_INPUT_PS_SGV",
    ),
    (
        "SM5_OP_DCL_INPUT_PS_SIV",
        0x64,
        "D3D10_SB_OPCODE_DCL_INPUT_PS_SIV",
    ),
    ("SM5_OP_DCL_OUTPUT", 0x65, "D3D10_SB_OPCODE_DCL_OUTPUT"),
    (
        "SM5_OP_DCL_OUTPUT_SGV",
        0x66,
        "D3D10_SB_OPCODE_DCL_OUTPUT_SGV",
    ),
    (
        "SM5_OP_DCL_OUTPUT_SIV",
        0x67,
        "D3D10_SB_OPCODE_DCL_OUTPUT_SIV",
    ),
    ("SM5_OP_DCL_TEMPS", 0x68, "D3D10_SB_OPCODE_DCL_TEMPS"),
    (
        "SM5_OP_DCL_INDEXABLE_TEMP",
        0x69,
        "D3D10_SB_OPCODE_DCL_INDEXABLE_TEMP",
    ),
    (
        "SM5_OP_DCL_GLOBAL_FLAGS",
        0x6A,
        "D3D10_SB_OPCODE_DCL_GLOBAL_FLAGS",
    ),
    ("SM5_OP_LOD", 0x6C, "D3D10_1_SB_OPCODE_LOD"),
    ("SM5_OP_GATHER4", 0x6D, "D3D10_1_SB_OPCODE_GATHER4"),
    ("SM5_OP_HS_DECLS", 0x71, "D3D11_SB_OPCODE_HS_DECLS"),
    (
        "SM5_OP_HS_CONTROL_POINT_PHASE",
        0x72,
        "D3D11_SB_OPCODE_HS_CONTROL_POINT_PHASE",
    ),
    (
        "SM5_OP_HS_FORK_PHASE",
        0x73,
        "D3D11_SB_OPCODE_HS_FORK_PHASE",
    ),
    (
        "SM5_OP_HS_JOIN_PHASE",
        0x74,
        "D3D11_SB_OPCODE_HS_JOIN_PHASE",
    ),
    ("SM5_OP_EMIT_STREAM", 0x75, "D3D11_SB_OPCODE_EMIT_STREAM"),
    ("SM5_OP_CUT_STREAM", 0x76, "D3D11_SB_OPCODE_CUT_STREAM"),
    (
        "SM5_OP_EMIT_THEN_CUT_STREAM",
        0x77,
        "D3D11_SB_OPCODE_EMITTHENCUT_STREAM",
    ),
    ("SM5_OP_BUFINFO", 0x79, "D3D11_SB_OPCODE_BUFINFO"),
    (
        "SM5_OP_DERIV_RTX_COARSE",
        0x7A,
        "D3D11_SB_OPCODE_DERIV_RTX_COARSE",
    ),
    (
        "SM5_OP_DERIV_RTX_FINE",
        0x7B,
        "D3D11_SB_OPCODE_DERIV_RTX_FINE",
    ),
    (
        "SM5_OP_DERIV_RTY_COARSE",
        0x7C,
        "D3D11_SB_OPCODE_DERIV_RTY_COARSE",
    ),
    (
        "SM5_OP_DERIV_RTY_FINE",
        0x7D,
        "D3D11_SB_OPCODE_DERIV_RTY_FINE",
    ),
    ("SM5_OP_GATHER4_C", 0x7E, "D3D11_SB_OPCODE_GATHER4_C"),
    ("SM5_OP_GATHER4_PO", 0x7F, "D3D11_SB_OPCODE_GATHER4_PO"),
    ("SM5_OP_GATHER4_PO_C", 0x80, "D3D11_SB_OPCODE_GATHER4_PO_C"),
    ("SM5_OP_RCP", 0x81, "D3D11_SB_OPCODE_RCP"),
    ("SM5_OP_F32TOF16", 0x82, "D3D11_SB_OPCODE_F32TOF16"),
    ("SM5_OP_F16TOF32", 0x83, "D3D11_SB_OPCODE_F16TOF32"),
    ("SM5_OP_UADDC", 0x84, "D3D11_SB_OPCODE_UADDC"),
    ("SM5_OP_USUBB", 0x85, "D3D11_SB_OPCODE_USUBB"),
    ("SM5_OP_COUNTBITS", 0x86, "D3D11_SB_OPCODE_COUNTBITS"),
    ("SM5_OP_FIRSTBIT_HI", 0x87, "D3D11_SB_OPCODE_FIRSTBIT_HI"),
    ("SM5_OP_FIRSTBIT_LO", 0x88, "D3D11_SB_OPCODE_FIRSTBIT_LO"),
    ("SM5_OP_FIRSTBIT_SHI", 0x89, "D3D11_SB_OPCODE_FIRSTBIT_SHI"),
    ("SM5_OP_UBFE", 0x8A, "D3D11_SB_OPCODE_UBFE"),
    ("SM5_OP_IBFE", 0x8B, "D3D11_SB_OPCODE_IBFE"),
    ("SM5_OP_BFI", 0x8C, "D3D11_SB_OPCODE_BFI"),
    ("SM5_OP_BFREV", 0x8D, "D3D11_SB_OPCODE_BFREV"),
    ("SM5_OP_DCL_STREAM", 0x8F, "D3D11_SB_OPCODE_DCL_STREAM"),
    (
        "SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT",
        0x93,
        "D3D11_SB_OPCODE_DCL_INPUT_CONTROL_POINT_COUNT",
    ),
    (
        "SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT",
        0x94,
        "D3D11_SB_OPCODE_DCL_OUTPUT_CONTROL_POINT_COUNT",
    ),
    (
        "SM5_OP_DCL_TESS_DOMAIN",
        0x95,
        "D3D11_SB_OPCODE_DCL_TESS_DOMAIN",
    ),
    (
        "SM5_OP_DCL_TESS_PARTITIONING",
        0x96,
        "D3D11_SB_OPCODE_DCL_TESS_PARTITIONING",
    ),
    (
        "SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE",
        0x97,
        "D3D11_SB_OPCODE_DCL_TESS_OUTPUT_PRIMITIVE",
    ),
    (
        "SM5_OP_DCL_HS_MAX_TESSFACTOR",
        0x98,
        "D3D11_SB_OPCODE_DCL_HS_MAX_TESSFACTOR",
    ),
    (
        "SM5_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT",
        0x99,
        "D3D11_SB_OPCODE_DCL_HS_FORK_PHASE_INSTANCE_COUNT",
    ),
    (
        "SM5_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT",
        0x9A,
        "D3D11_SB_OPCODE_DCL_HS_JOIN_PHASE_INSTANCE_COUNT",
    ),
    (
        "SM5_OP_DCL_THREAD_GROUP",
        0x9B,
        "D3D11_SB_OPCODE_DCL_THREAD_GROUP",
    ),
    (
        "SM5_OP_DCL_UAV_TYPED",
        0x9C,
        "D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_TYPED",
    ),
    (
        "SM5_OP_DCL_UAV_RAW",
        0x9D,
        "D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_RAW",
    ),
    (
        "SM5_OP_DCL_UAV_STRUCTURED",
        0x9E,
        "D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_STRUCTURED",
    ),
    (
        "SM5_OP_DCL_TGSM_RAW",
        0x9F,
        "D3D11_SB_OPCODE_DCL_THREAD_GROUP_SHARED_MEMORY_RAW",
    ),
    (
        "SM5_OP_DCL_TGSM_STRUCTURED",
        0xA0,
        "D3D11_SB_OPCODE_DCL_THREAD_GROUP_SHARED_MEMORY_STRUCTURED",
    ),
    (
        "SM5_OP_DCL_RESOURCE_RAW",
        0xA1,
        "D3D11_SB_OPCODE_DCL_RESOURCE_RAW",
    ),
    (
        "SM5_OP_DCL_RESOURCE_STRUCTURED",
        0xA2,
        "D3D11_SB_OPCODE_DCL_RESOURCE_STRUCTURED",
    ),
    ("SM5_OP_LD_UAV_TYPED", 0xA3, "D3D11_SB_OPCODE_LD_UAV_TYPED"),
    (
        "SM5_OP_STORE_UAV_TYPED",
        0xA4,
        "D3D11_SB_OPCODE_STORE_UAV_TYPED",
    ),
    ("SM5_OP_LD_RAW", 0xA5, "D3D11_SB_OPCODE_LD_RAW"),
    ("SM5_OP_STORE_RAW", 0xA6, "D3D11_SB_OPCODE_STORE_RAW"),
    (
        "SM5_OP_LD_STRUCTURED",
        0xA7,
        "D3D11_SB_OPCODE_LD_STRUCTURED",
    ),
    (
        "SM5_OP_STORE_STRUCTURED",
        0xA8,
        "D3D11_SB_OPCODE_STORE_STRUCTURED",
    ),
    ("SM5_OP_ATOMIC_AND", 0xA9, "D3D11_SB_OPCODE_ATOMIC_AND"),
    ("SM5_OP_ATOMIC_OR", 0xAA, "D3D11_SB_OPCODE_ATOMIC_OR"),
    ("SM5_OP_ATOMIC_XOR", 0xAB, "D3D11_SB_OPCODE_ATOMIC_XOR"),
    (
        "SM5_OP_ATOMIC_CMP_STORE",
        0xAC,
        "D3D11_SB_OPCODE_ATOMIC_CMP_STORE",
    ),
    ("SM5_OP_ATOMIC_IADD", 0xAD, "D3D11_SB_OPCODE_ATOMIC_IADD"),
    ("SM5_OP_ATOMIC_IMAX", 0xAE, "D3D11_SB_OPCODE_ATOMIC_IMAX"),
    ("SM5_OP_ATOMIC_IMIN", 0xAF, "D3D11_SB_OPCODE_ATOMIC_IMIN"),
    ("SM5_OP_ATOMIC_UMAX", 0xB0, "D3D11_SB_OPCODE_ATOMIC_UMAX"),
    ("SM5_OP_ATOMIC_UMIN", 0xB1, "D3D11_SB_OPCODE_ATOMIC_UMIN"),
    (
        "SM5_OP_IMM_ATOMIC_ALLOC",
        0xB2,
        "D3D11_SB_OPCODE_IMM_ATOMIC_ALLOC",
    ),
    (
        "SM5_OP_IMM_ATOMIC_CONSUME",
        0xB3,
        "D3D11_SB_OPCODE_IMM_ATOMIC_CONSUME",
    ),
    (
        "SM5_OP_IMM_ATOMIC_IADD",
        0xB4,
        "D3D11_SB_OPCODE_IMM_ATOMIC_IADD",
    ),
    (
        "SM5_OP_IMM_ATOMIC_AND",
        0xB5,
        "D3D11_SB_OPCODE_IMM_ATOMIC_AND",
    ),
    (
        "SM5_OP_IMM_ATOMIC_OR",
        0xB6,
        "D3D11_SB_OPCODE_IMM_ATOMIC_OR",
    ),
    (
        "SM5_OP_IMM_ATOMIC_XOR",
        0xB7,
        "D3D11_SB_OPCODE_IMM_ATOMIC_XOR",
    ),
    (
        "SM5_OP_IMM_ATOMIC_EXCH",
        0xB8,
        "D3D11_SB_OPCODE_IMM_ATOMIC_EXCH",
    ),
    (
        "SM5_OP_IMM_ATOMIC_CMP_EXCH",
        0xB9,
        "D3D11_SB_OPCODE_IMM_ATOMIC_CMP_EXCH",
    ),
    (
        "SM5_OP_IMM_ATOMIC_IMAX",
        0xBA,
        "D3D11_SB_OPCODE_IMM_ATOMIC_IMAX",
    ),
    (
        "SM5_OP_IMM_ATOMIC_IMIN",
        0xBB,
        "D3D11_SB_OPCODE_IMM_ATOMIC_IMIN",
    ),
    (
        "SM5_OP_IMM_ATOMIC_UMAX",
        0xBC,
        "D3D11_SB_OPCODE_IMM_ATOMIC_UMAX",
    ),
    (
        "SM5_OP_IMM_ATOMIC_UMIN",
        0xBD,
        "D3D11_SB_OPCODE_IMM_ATOMIC_UMIN",
    ),
    ("SM5_OP_SYNC", 0xBE, "D3D11_SB_OPCODE_SYNC"),
    (
        "SM5_OP_DCL_GS_INSTANCE_COUNT",
        0xCE,
        "D3D11_SB_OPCODE_DCL_GS_INSTANCE_COUNT",
    ),
];

const EXPECTED_SM5_REG_TYPES: &[(&str, u8, &str)] = &[
    ("REG_TEMP", 0, "D3D10_SB_OPERAND_TYPE_TEMP"),
    ("REG_INPUT", 1, "D3D10_SB_OPERAND_TYPE_INPUT"),
    ("REG_OUTPUT", 2, "D3D10_SB_OPERAND_TYPE_OUTPUT"),
    (
        "REG_INDEXABLE_TEMP",
        3,
        "D3D10_SB_OPERAND_TYPE_INDEXABLE_TEMP",
    ),
    ("REG_IMMEDIATE32", 4, "D3D10_SB_OPERAND_TYPE_IMMEDIATE32"),
    ("REG_SAMPLER", 6, "D3D10_SB_OPERAND_TYPE_SAMPLER"),
    ("REG_RESOURCE", 7, "D3D10_SB_OPERAND_TYPE_RESOURCE"),
    (
        "REG_CONSTANT_BUFFER",
        8,
        "D3D10_SB_OPERAND_TYPE_CONSTANT_BUFFER",
    ),
    (
        "REG_IMMEDIATE_CONSTANT_BUFFER",
        9,
        "D3D10_SB_OPERAND_TYPE_IMMEDIATE_CONSTANT_BUFFER",
    ),
    (
        "REG_INPUT_PRIMITIVE_ID",
        11,
        "D3D10_SB_OPERAND_TYPE_INPUT_PRIMITIVEID",
    ),
    ("REG_OUTPUT_DEPTH", 12, "D3D10_SB_OPERAND_TYPE_OUTPUT_DEPTH"),
    ("REG_NULL", 13, "D3D10_SB_OPERAND_TYPE_NULL"),
    (
        "REG_OUTPUT_CONTROL_POINT_ID",
        22,
        "D3D11_SB_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID",
    ),
    (
        "REG_INPUT_FORK_INSTANCE_ID",
        23,
        "D3D11_SB_OPERAND_TYPE_INPUT_FORK_INSTANCE_ID",
    ),
    (
        "REG_INPUT_JOIN_INSTANCE_ID",
        24,
        "D3D11_SB_OPERAND_TYPE_INPUT_JOIN_INSTANCE_ID",
    ),
    (
        "REG_INPUT_CONTROL_POINT",
        25,
        "D3D11_SB_OPERAND_TYPE_INPUT_CONTROL_POINT",
    ),
    (
        "REG_OUTPUT_CONTROL_POINT",
        26,
        "D3D11_SB_OPERAND_TYPE_OUTPUT_CONTROL_POINT",
    ),
    (
        "REG_INPUT_PATCH_CONSTANT",
        27,
        "D3D11_SB_OPERAND_TYPE_INPUT_PATCH_CONSTANT",
    ),
    (
        "REG_INPUT_DOMAIN_POINT",
        28,
        "D3D11_SB_OPERAND_TYPE_INPUT_DOMAIN_POINT",
    ),
    (
        "REG_UNORDERED_ACCESS_VIEW",
        30,
        "D3D11_SB_OPERAND_TYPE_UNORDERED_ACCESS_VIEW",
    ),
    (
        "REG_TGSM",
        31,
        "D3D11_SB_OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY",
    ),
    ("REG_THREAD_ID", 32, "D3D11_SB_OPERAND_TYPE_INPUT_THREAD_ID"),
    (
        "REG_THREAD_GROUP_ID",
        33,
        "D3D11_SB_OPERAND_TYPE_INPUT_THREAD_GROUP_ID",
    ),
    (
        "REG_THREAD_ID_IN_GROUP",
        34,
        "D3D11_SB_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP",
    ),
    (
        "REG_THREAD_ID_IN_GROUP_FLATTENED",
        36,
        "D3D11_SB_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP_FLATTENED",
    ),
    (
        "REG_INPUT_GS_INSTANCE_ID",
        37,
        "D3D11_SB_OPERAND_TYPE_INPUT_GS_INSTANCE_ID",
    ),
];

const EXPECTED_DXIL_OPCODES: &[(&str, u32, &str)] = &[
    ("DXOP_LOAD_INPUT", 4, "LoadInput"),
    ("DXOP_STORE_OUTPUT", 5, "StoreOutput"),
    ("DXOP_FABS", 6, "FAbs"),
    ("DXOP_SATURATE", 7, "Saturate"),
    ("DXOP_ISNAN", 8, "IsNaN"),
    ("DXOP_ISINF", 9, "IsInf"),
    ("DXOP_ISFINITE", 10, "IsFinite"),
    ("DXOP_ISNORMAL", 11, "IsNormal"),
    ("DXOP_COS", 12, "Cos"),
    ("DXOP_SIN", 13, "Sin"),
    ("DXOP_TAN", 14, "Tan"),
    ("DXOP_ACOS", 15, "Acos"),
    ("DXOP_ASIN", 16, "Asin"),
    ("DXOP_ATAN", 17, "Atan"),
    ("DXOP_HCOS", 18, "Hcos"),
    ("DXOP_HSIN", 19, "Hsin"),
    ("DXOP_HTAN", 20, "Htan"),
    ("DXOP_EXP", 21, "Exp"),
    ("DXOP_FRC", 22, "Frc"),
    ("DXOP_LOG", 23, "Log"),
    ("DXOP_SQRT", 24, "Sqrt"),
    ("DXOP_RSQRT", 25, "Rsqrt"),
    ("DXOP_ROUND_NE", 26, "Round_ne"),
    ("DXOP_ROUND_NI", 27, "Round_ni"),
    ("DXOP_ROUND_PI", 28, "Round_pi"),
    ("DXOP_ROUND_Z", 29, "Round_z"),
    ("DXOP_BFREV", 30, "Bfrev"),
    ("DXOP_COUNTBITS", 31, "Countbits"),
    ("DXOP_FIRSTBIT_LO", 32, "FirstbitLo"),
    ("DXOP_FIRSTBIT_HI", 33, "FirstbitHi"),
    ("DXOP_FIRSTBIT_SHI", 34, "FirstbitSHi"),
    ("DXOP_FMAX", 35, "FMax"),
    ("DXOP_FMIN", 36, "FMin"),
    ("DXOP_IMAX", 37, "IMax"),
    ("DXOP_IMIN", 38, "IMin"),
    ("DXOP_UMAX", 39, "UMax"),
    ("DXOP_UMIN", 40, "UMin"),
    ("DXOP_IMUL", 41, "IMul"),
    ("DXOP_UMUL", 42, "UMul"),
    ("DXOP_UDIV", 43, "UDiv"),
    ("DXOP_UADDC", 44, "UAddc"),
    ("DXOP_USUBB", 45, "USubb"),
    ("DXOP_FMAD", 46, "FMad"),
    ("DXOP_FMA", 47, "Fma"),
    ("DXOP_IMAD", 48, "IMad"),
    ("DXOP_UMAD", 49, "UMad"),
    ("DXOP_MSAD", 50, "Msad"),
    ("DXOP_IBFE", 51, "Ibfe"),
    ("DXOP_UBFE", 52, "Ubfe"),
    ("DXOP_BFI", 53, "Bfi"),
    ("DXOP_DOT2", 54, "Dot2"),
    ("DXOP_DOT3", 55, "Dot3"),
    ("DXOP_DOT4", 56, "Dot4"),
    ("DXOP_CREATE_HANDLE", 57, "CreateHandle"),
    ("DXOP_CBUFFER_LOAD", 58, "CBufferLoad"),
    ("DXOP_CBUFFER_LOAD_LEGACY", 59, "CBufferLoadLegacy"),
    ("DXOP_SAMPLE", 60, "Sample"),
    ("DXOP_SAMPLE_BIAS", 61, "SampleBias"),
    ("DXOP_SAMPLE_LEVEL", 62, "SampleLevel"),
    ("DXOP_SAMPLE_GRAD", 63, "SampleGrad"),
    ("DXOP_SAMPLE_CMP", 64, "SampleCmp"),
    ("DXOP_SAMPLE_CMP_LZ", 65, "SampleCmpLevelZero"),
    ("DXOP_TEXTURE_GATHER_RAW", 223, "TextureGatherRaw"),
    ("DXOP_SAMPLE_CMP_LEVEL", 224, "SampleCmpLevel"),
    ("DXOP_TEXTURE_LOAD", 66, "TextureLoad"),
    ("DXOP_TEXTURE_STORE", 67, "TextureStore"),
    ("DXOP_TEXTURE_STORE_SAMPLE", 225, "TextureStoreSample"),
    ("DXOP_BUFFER_LOAD", 68, "BufferLoad"),
    ("DXOP_BUFFER_STORE", 69, "BufferStore"),
    ("DXOP_BUFFER_UPDATE_COUNTER", 70, "BufferUpdateCounter"),
    (
        "DXOP_CHECK_ACCESS_FULLY_MAPPED",
        71,
        "CheckAccessFullyMapped",
    ),
    ("DXOP_GET_DIMENSIONS", 72, "GetDimensions"),
    ("DXOP_TEXTURE_GATHER", 73, "TextureGather"),
    ("DXOP_TEXTURE_GATHER_CMP", 74, "TextureGatherCmp"),
    (
        "DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION",
        75,
        "Texture2DMSGetSamplePosition",
    ),
    (
        "DXOP_RENDER_TARGET_GET_SAMPLE_POSITION",
        76,
        "RenderTargetGetSamplePosition",
    ),
    (
        "DXOP_RENDER_TARGET_GET_SAMPLE_COUNT",
        77,
        "RenderTargetGetSampleCount",
    ),
    ("DXOP_ATOMIC_BINOP", 78, "AtomicBinOp"),
    ("DXOP_ATOMIC_CMP_XCHG", 79, "AtomicCompareExchange"),
    ("DXOP_BARRIER", 80, "Barrier"),
    ("DXOP_CALCULATE_LOD", 81, "CalculateLOD"),
    ("DXOP_DISCARD", 82, "Discard"),
    ("DXOP_DERIV_COARSE_X", 83, "DerivCoarseX"),
    ("DXOP_DERIV_COARSE_Y", 84, "DerivCoarseY"),
    ("DXOP_DERIV_FINE_X", 85, "DerivFineX"),
    ("DXOP_DERIV_FINE_Y", 86, "DerivFineY"),
    ("DXOP_EVAL_SNAPPED", 87, "EvalSnapped"),
    ("DXOP_EVAL_SAMPLE_INDEX", 88, "EvalSampleIndex"),
    ("DXOP_EVAL_CENTROID", 89, "EvalCentroid"),
    ("DXOP_SAMPLE_INDEX", 90, "SampleIndex"),
    ("DXOP_COVERAGE", 91, "Coverage"),
    ("DXOP_THREAD_ID", 93, "ThreadId"),
    ("DXOP_GROUP_ID", 94, "GroupId"),
    ("DXOP_THREAD_ID_IN_GROUP", 95, "ThreadIdInGroup"),
    (
        "DXOP_FLATTENED_THREAD_ID_IN_GROUP",
        96,
        "FlattenedThreadIdInGroup",
    ),
    ("DXOP_EMIT_STREAM", 97, "EmitStream"),
    ("DXOP_CUT_STREAM", 98, "CutStream"),
    ("DXOP_EMIT_THEN_CUT_STREAM", 99, "EmitThenCutStream"),
    ("DXOP_GS_INSTANCE_ID", 100, "GSInstanceID"),
    ("DXOP_MAKE_DOUBLE", 101, "MakeDouble"),
    ("DXOP_SPLIT_DOUBLE", 102, "SplitDouble"),
    (
        "DXOP_LOAD_OUTPUT_CONTROL_POINT",
        103,
        "LoadOutputControlPoint",
    ),
    ("DXOP_LOAD_PATCH_CONSTANT", 104, "LoadPatchConstant"),
    ("DXOP_DOMAIN_LOCATION", 105, "DomainLocation"),
    ("DXOP_STORE_PATCH_CONSTANT", 106, "StorePatchConstant"),
    ("DXOP_OUTPUT_CONTROL_POINT_ID", 107, "OutputControlPointID"),
    ("DXOP_PRIMITIVE_ID", 108, "PrimitiveID"),
    ("DXOP_WAVE_IS_FIRST_LANE", 110, "WaveIsFirstLane"),
    ("DXOP_WAVE_GET_LANE_INDEX", 111, "WaveGetLaneIndex"),
    ("DXOP_WAVE_GET_LANE_COUNT", 112, "WaveGetLaneCount"),
    ("DXOP_WAVE_ANY_TRUE", 113, "WaveAnyTrue"),
    ("DXOP_WAVE_ALL_TRUE", 114, "WaveAllTrue"),
    ("DXOP_WAVE_ACTIVE_ALL_EQUAL", 115, "WaveActiveAllEqual"),
    ("DXOP_WAVE_ACTIVE_BALLOT", 116, "WaveActiveBallot"),
    ("DXOP_WAVE_READ_LANE_AT", 117, "WaveReadLaneAt"),
    ("DXOP_WAVE_READ_LANE_FIRST", 118, "WaveReadLaneFirst"),
    ("DXOP_WAVE_ACTIVE_OP", 119, "WaveActiveOp"),
    ("DXOP_WAVE_ACTIVE_BIT", 120, "WaveActiveBit"),
    ("DXOP_WAVE_PREFIX_OP", 121, "WavePrefixOp"),
    ("DXOP_QUAD_READ_LANE_AT", 122, "QuadReadLaneAt"),
    ("DXOP_QUAD_OP", 123, "QuadOp"),
    ("DXOP_BITCAST_I16_TO_F16", 124, "BitcastI16toF16"),
    ("DXOP_BITCAST_F16_TO_I16", 125, "BitcastF16toI16"),
    ("DXOP_BITCAST_I32_TO_F32", 126, "BitcastI32toF32"),
    ("DXOP_BITCAST_F32_TO_I32", 127, "BitcastF32toI32"),
    ("DXOP_BITCAST_I64_TO_F64", 128, "BitcastI64toF64"),
    ("DXOP_BITCAST_F64_TO_I64", 129, "BitcastF64toI64"),
    ("DXOP_LEGACY_F32_TO_F16", 130, "LegacyF32ToF16"),
    ("DXOP_LEGACY_F16_TO_F32", 131, "LegacyF16ToF32"),
    ("DXOP_LEGACY_DOUBLE_TO_FLOAT", 132, "LegacyDoubleToFloat"),
    ("DXOP_LEGACY_DOUBLE_TO_SINT32", 133, "LegacyDoubleToSInt32"),
    ("DXOP_LEGACY_DOUBLE_TO_UINT32", 134, "LegacyDoubleToUInt32"),
    ("DXOP_WAVE_ALL_BIT_COUNT", 135, "WaveAllBitCount"),
    ("DXOP_WAVE_PREFIX_BIT_COUNT", 136, "WavePrefixBitCount"),
    ("DXOP_ATTRIBUTE_AT_VERTEX", 137, "AttributeAtVertex"),
    ("DXOP_VIEW_ID", 138, "ViewID"),
    ("DXOP_RAW_BUFFER_LOAD", 139, "RawBufferLoad"),
    ("DXOP_RAW_BUFFER_STORE", 140, "RawBufferStore"),
    ("DXOP_INSTANCE_ID", 141, "InstanceID"),
    ("DXOP_INSTANCE_INDEX", 142, "InstanceIndex"),
    ("DXOP_HIT_KIND", 143, "HitKind"),
    ("DXOP_RAY_FLAGS", 144, "RayFlags"),
    ("DXOP_DISPATCH_RAYS_INDEX", 145, "DispatchRaysIndex"),
    (
        "DXOP_DISPATCH_RAYS_DIMENSIONS",
        146,
        "DispatchRaysDimensions",
    ),
    ("DXOP_WORLD_RAY_ORIGIN", 147, "WorldRayOrigin"),
    ("DXOP_WORLD_RAY_DIRECTION", 148, "WorldRayDirection"),
    ("DXOP_OBJECT_RAY_ORIGIN", 149, "ObjectRayOrigin"),
    ("DXOP_OBJECT_RAY_DIRECTION", 150, "ObjectRayDirection"),
    ("DXOP_OBJECT_TO_WORLD", 151, "ObjectToWorld"),
    ("DXOP_WORLD_TO_OBJECT", 152, "WorldToObject"),
    ("DXOP_RAY_TMIN", 153, "RayTMin"),
    ("DXOP_RAY_TCURRENT", 154, "RayTCurrent"),
    ("DXOP_IGNORE_HIT", 155, "IgnoreHit"),
    (
        "DXOP_ACCEPT_HIT_AND_END_SEARCH",
        156,
        "AcceptHitAndEndSearch",
    ),
    ("DXOP_TRACE_RAY", 157, "TraceRay"),
    ("DXOP_REPORT_HIT", 158, "ReportHit"),
    ("DXOP_CALL_SHADER", 159, "CallShader"),
    ("DXOP_CREATE_HANDLE_FOR_LIB", 160, "CreateHandleForLib"),
    ("DXOP_PRIMITIVE_INDEX", 161, "PrimitiveIndex"),
    ("DXOP_DOT2_ADD_HALF", 162, "Dot2AddHalf"),
    ("DXOP_DOT4_ADD_I8_PACKED", 163, "Dot4AddI8Packed"),
    ("DXOP_DOT4_ADD_U8_PACKED", 164, "Dot4AddU8Packed"),
    ("DXOP_WAVE_MATCH", 165, "WaveMatch"),
    ("DXOP_WAVE_MULTI_PREFIX_OP", 166, "WaveMultiPrefixOp"),
    (
        "DXOP_WAVE_MULTI_PREFIX_BIT_COUNT",
        167,
        "WaveMultiPrefixBitCount",
    ),
    ("DXOP_SET_MESH_OUTPUT_COUNTS", 168, "SetMeshOutputCounts"),
    ("DXOP_EMIT_INDICES", 169, "EmitIndices"),
    ("DXOP_GET_MESH_PAYLOAD", 170, "GetMeshPayload"),
    ("DXOP_STORE_VERTEX_OUTPUT", 171, "StoreVertexOutput"),
    ("DXOP_STORE_PRIMITIVE_OUTPUT", 172, "StorePrimitiveOutput"),
    ("DXOP_DISPATCH_MESH", 173, "DispatchMesh"),
    ("DXOP_UNPACK_4X8", 219, "Unpack4x8"),
    ("DXOP_PACK_4X8", 220, "Pack4x8"),
    ("DXOP_IS_HELPER_LANE", 221, "IsHelperLane"),
    ("DXOP_ALLOCATE_RAY_QUERY", 178, "AllocateRayQuery"),
    (
        "DXOP_RAY_QUERY_TRACE_RAY_INLINE",
        179,
        "RayQuery_TraceRayInline",
    ),
    ("DXOP_RAY_QUERY_PROCEED", 180, "RayQuery_Proceed"),
    ("DXOP_RAY_QUERY_ABORT", 181, "RayQuery_Abort"),
    (
        "DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT",
        182,
        "RayQuery_CommitNonOpaqueTriangleHit",
    ),
    (
        "DXOP_RAY_QUERY_COMMIT_PROCEDURAL_PRIMITIVE_HIT",
        183,
        "RayQuery_CommitProceduralPrimitiveHit",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_STATUS",
        184,
        "RayQuery_CommittedStatus",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_TYPE",
        185,
        "RayQuery_CandidateType",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4",
        186,
        "RayQuery_CandidateObjectToWorld3x4",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_WORLD_TO_OBJECT_3X4",
        187,
        "RayQuery_CandidateWorldToObject3x4",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4",
        188,
        "RayQuery_CommittedObjectToWorld3x4",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4",
        189,
        "RayQuery_CommittedWorldToObject3x4",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_PROCEDURAL_PRIMITIVE_NON_OPAQUE",
        190,
        "RayQuery_CandidateProceduralPrimitiveNonOpaque",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_FRONT_FACE",
        191,
        "RayQuery_CandidateTriangleFrontFace",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE",
        192,
        "RayQuery_CommittedTriangleFrontFace",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_BARYCENTRICS",
        193,
        "RayQuery_CandidateTriangleBarycentrics",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS",
        194,
        "RayQuery_CommittedTriangleBarycentrics",
    ),
    ("DXOP_RAY_QUERY_RAY_FLAGS", 195, "RayQuery_RayFlags"),
    (
        "DXOP_RAY_QUERY_WORLD_RAY_ORIGIN",
        196,
        "RayQuery_WorldRayOrigin",
    ),
    (
        "DXOP_RAY_QUERY_WORLD_RAY_DIRECTION",
        197,
        "RayQuery_WorldRayDirection",
    ),
    ("DXOP_RAY_QUERY_RAY_TMIN", 198, "RayQuery_RayTMin"),
    (
        "DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T",
        199,
        "RayQuery_CandidateTriangleRayT",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_RAY_T",
        200,
        "RayQuery_CommittedRayT",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX",
        201,
        "RayQuery_CandidateInstanceIndex",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID",
        202,
        "RayQuery_CandidateInstanceID",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX",
        203,
        "RayQuery_CandidateGeometryIndex",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX",
        204,
        "RayQuery_CandidatePrimitiveIndex",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN",
        205,
        "RayQuery_CandidateObjectRayOrigin",
    ),
    (
        "DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_DIRECTION",
        206,
        "RayQuery_CandidateObjectRayDirection",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX",
        207,
        "RayQuery_CommittedInstanceIndex",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID",
        208,
        "RayQuery_CommittedInstanceID",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX",
        209,
        "RayQuery_CommittedGeometryIndex",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX",
        210,
        "RayQuery_CommittedPrimitiveIndex",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN",
        211,
        "RayQuery_CommittedObjectRayOrigin",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION",
        212,
        "RayQuery_CommittedObjectRayDirection",
    ),
    ("DXOP_GEOMETRY_INDEX", 213, "GeometryIndex"),
    (
        "DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX",
        214,
        "RayQuery_CandidateInstanceContributionToHitGroupIndex",
    ),
    (
        "DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX",
        215,
        "RayQuery_CommittedInstanceContributionToHitGroupIndex",
    ),
    ("DXOP_ANNOTATE_HANDLE", 216, "AnnotateHandle"),
    (
        "DXOP_CREATE_HANDLE_FROM_BINDING",
        217,
        "CreateHandleFromBinding",
    ),
    ("DXOP_CREATE_HANDLE_FROM_HEAP", 218, "CreateHandleFromHeap"),
    ("DXOP_QUAD_VOTE", 222, "QuadVote"),
];

#[test]
fn sm5_opcodes_match_d3d12_tokenized_program_format_spec() {
    let actual = spec_audit_sm5_opcodes();
    assert_eq!(actual.len(), EXPECTED_SM5_OPCODES.len());
    for ((act_name, act_val), &(exp_name, exp_val, spec_name)) in
        actual.iter().zip(EXPECTED_SM5_OPCODES.iter())
    {
        assert_eq!(act_name, &exp_name, "SM5 opcode table order mismatch");
        assert_eq!(
            *act_val, exp_val,
            "{act_name} = 0x{act_val:02X}, expected 0x{exp_val:02X} ({spec_name})"
        );
    }
}

#[test]
fn sm5_operand_types_match_d3d12_tokenized_program_format_spec() {
    let actual = spec_audit_sm5_reg_types();
    assert_eq!(actual.len(), EXPECTED_SM5_REG_TYPES.len());
    for ((act_name, act_val), &(exp_name, exp_val, spec_name)) in
        actual.iter().zip(EXPECTED_SM5_REG_TYPES.iter())
    {
        assert_eq!(act_name, &exp_name, "SM5 operand table order mismatch");
        assert_eq!(
            *act_val, exp_val,
            "{act_name} = {act_val}, expected {exp_val} ({spec_name})"
        );
    }
}

#[test]
fn dxil_dxop_intrinsics_match_dxc_hctdb_spec() {
    let actual = spec_audit_dxop_table();
    assert_eq!(actual.len(), EXPECTED_DXIL_OPCODES.len());
    for ((act_name, act_val), &(exp_name, exp_val, spec_name)) in
        actual.iter().zip(EXPECTED_DXIL_OPCODES.iter())
    {
        assert_eq!(act_name, &exp_name, "DXIL opcode table order mismatch");
        assert_eq!(
            *act_val, exp_val,
            "{act_name} = {act_val}, expected {exp_val} ({spec_name})"
        );
    }
    // Explicit regression lock: 42 is UMul, 43 is UDiv.
    let udiv = actual.iter().find(|&&(n, _)| n == "DXOP_UDIV").unwrap().1;
    assert_eq!(udiv, 43, "DXOP_UDIV must be 43 (42 is UMul)");
}

#[test]
fn dxil_semantic_kind_to_d3d_name_matches_spec() {
    // DxilConstants.h SemanticKind -> d3dcommon.h D3D_NAME.
    let cases = &[
        (0, 0),   // Arbitrary -> UNDEFINED
        (1, 6),   // VertexID -> VERTEX_ID
        (2, 8),   // InstanceID -> INSTANCE_ID
        (3, 1),   // Position -> POSITION
        (4, 4),   // RenderTargetArrayIndex -> RENDER_TARGET_ARRAY_INDEX
        (5, 5),   // ViewPortArrayIndex -> VIEWPORT_ARRAY_INDEX
        (6, 2),   // ClipDistance -> CLIP_DISTANCE
        (7, 3),   // CullDistance -> CULL_DISTANCE
        (8, 0),   // OutputControlPointID (must not collide with INSTANCE_ID=8)
        (9, 0),   // DomainLocation (must not collide with IS_FRONT_FACE=9)
        (10, 7),  // PrimitiveID -> PRIMITIVE_ID
        (12, 10), // SampleIndex -> SAMPLE_INDEX
        (13, 9),  // IsFrontFace -> IS_FRONT_FACE
        (14, 66), // Coverage -> COVERAGE
        (15, 70), // InnerCoverage -> INNER_COVERAGE
        (16, 64), // Target -> TARGET
        (17, 65), // Depth -> DEPTH
        (18, 68), // DepthLessEqual -> DEPTH_LESS_EQUAL
        (19, 67), // DepthGreaterEqual -> DEPTH_GREATER_EQUAL
        (20, 69), // StencilRef -> STENCIL_REF
        (25, 13), // TessFactor -> domain-agnostic marker
        (26, 14), // InsideTessFactor -> domain-agnostic marker
        (27, 0),  // ViewID (not DomainLocation!)
        (28, 23), // Barycentrics -> D3D_NAME_BARYCENTRICS (not OutputControlPointID!)
        (29, 24), // ShadingRate -> D3D_NAME_SHADINGRATE
        (30, 25), // CullPrimitive -> D3D_NAME_CULLPRIMITIVE
    ];
    for &(sk, expected_d3d_name) in cases {
        assert_eq!(
            spec_audit_normalize_semantic_kind(sk),
            expected_d3d_name,
            "DXIL SemanticKind {sk} mapped incorrectly"
        );
    }
}

#[test]
fn sm5_tess_factor_d3d_name_vs_sb_name_match_official_headers() {
    // ISGN/OSGN D3D_NAME (d3dcommon.h): 11..=16.
    assert_eq!(Sm5TessFactorSemantic::FinalQuadEdge.to_d3d_name(), 11);
    assert_eq!(Sm5TessFactorSemantic::FinalQuadInside.to_d3d_name(), 12);
    assert_eq!(Sm5TessFactorSemantic::FinalTriEdge.to_d3d_name(), 13);
    assert_eq!(Sm5TessFactorSemantic::FinalTriInside.to_d3d_name(), 14);
    assert_eq!(Sm5TessFactorSemantic::FinalLineDetail.to_d3d_name(), 15);
    assert_eq!(Sm5TessFactorSemantic::FinalLineDensity.to_d3d_name(), 16);
    for raw in 11u32..=16 {
        let sem = Sm5TessFactorSemantic::from_d3d_name(raw).expect("valid D3D_NAME tess factor");
        assert_eq!(sem.to_d3d_name(), raw);
    }

    // SHEX D3D10_SB_NAME (D3D12TokenizedProgramFormat.hpp): 11..=22.
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(11),
        Some(Sm5TessFactorSemantic::FinalQuadEdge)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(12),
        Some(Sm5TessFactorSemantic::FinalQuadEdge)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(13),
        Some(Sm5TessFactorSemantic::FinalQuadEdge)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(14),
        Some(Sm5TessFactorSemantic::FinalQuadEdge)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(15),
        Some(Sm5TessFactorSemantic::FinalQuadInside)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(16),
        Some(Sm5TessFactorSemantic::FinalQuadInside)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(17),
        Some(Sm5TessFactorSemantic::FinalTriEdge)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(18),
        Some(Sm5TessFactorSemantic::FinalTriEdge)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(19),
        Some(Sm5TessFactorSemantic::FinalTriEdge)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(20),
        Some(Sm5TessFactorSemantic::FinalTriInside)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(21),
        Some(Sm5TessFactorSemantic::FinalLineDetail)
    );
    assert_eq!(
        Sm5TessFactorSemantic::from_sb_name(22),
        Some(Sm5TessFactorSemantic::FinalLineDensity)
    );
    assert_eq!(Sm5TessFactorSemantic::from_sb_name(23), None);

    // Round-trip HS/DS builders through SHEX parser + metadata extractor.
    let hs_shex = build_sm5_hull_shex(&Sm5HullSpec {
        input_control_point_count: 4,
        output_control_point_count: 4,
        domain: TessellatorDomain::Quad,
        partitioning: TessellatorPartitioning::Integer,
        output_primitive: TessellatorOutputPrimitive::TriangleCw,
        max_tessfactor: Some(16.0),
        include_control_point_phase: true,
        fork_phase_instance_counts: vec![None],
        join_phase_instance_counts: vec![],
    });
    let hs_prog = parse_sm5_program(&hs_shex).expect("parse quad HS SHEX");
    let hs_meta = parse_sm5_hull_metadata(&hs_prog).expect("extract quad HS metadata");
    assert_eq!(
        hs_meta.output_tess_factor_semantics,
        vec![Sm5TessFactorSemantic::FinalQuadEdge]
    );

    let ds_shex = build_sm5_domain_shex(&Sm5DomainSpec {
        domain: TessellatorDomain::Tri,
        input_control_point_count: Some(3),
        emit_tess_factor_siv_input: true,
    });
    let ds_prog = parse_sm5_program(&ds_shex).expect("parse tri DS SHEX");
    let ds_meta = parse_sm5_domain_metadata(&ds_prog).expect("extract tri DS metadata");
    assert_eq!(
        ds_meta.input_tess_factor_semantics,
        vec![Sm5TessFactorSemantic::FinalTriEdge]
    );
}

#[test]
fn sm5_ps_recognizes_d3d_name_depth_65_in_osgn() {
    // Build a minimal ps_5_0 shader writing oDepth with OSGN system_value_type = 65
    // (D3D_NAME_DEPTH, not 17).
    let osgn = encode_dxbc_signature_chunk(&[("DEPTH_OUT", 0, 65, 0, 3, 0x1)]);
    let words: [u32; 11] = [
        0x0000_0050, // ps_5_0
        11,
        0x0200_0065, // dcl_output oDepth
        0x0000_C001, // 1-comp, reg=12 (OutputDepth), 0D
        0x0500_0036, // mov oDepth, 0.5f
        0x0000_C001, // oDepth
        0x0000_4001, // imm32 scalar
        0x3F00_0000, // 0.5f
        0x0100_003E, // ret
        0x0100_003A, // nop
        0x0100_003A, // nop
    ];
    let mut shex = Vec::with_capacity(words.len() * 4);
    for w in words {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    let dxbc = build_dxbc_container(&[(b"OSGN", &osgn), (b"SHEX", &shex)]);
    let container = parse_dxbc_container(&dxbc).expect("parse ps depth container");
    assert_eq!(
        container.sm5_program.as_ref().unwrap().stage,
        DxbcProgramStage::Pixel
    );
    let lowered = lower_dxbc_to_spirv(&container, "ps_depth_65", WaveTarget::Wave32, None)
        .expect("lower ps_5_0 depth=65");
    validate_spirv(&lowered.spirv.words).expect("validate ps_5_0 depth=65 SPIR-V");
    // BuiltIn FragDepth = 22 must be decorated via OpDecorate (71).
    let mut found_frag_depth = false;
    let mut i = 5;
    while i < lowered.spirv.words.len() {
        let wc = (lowered.spirv.words[i] >> 16) as usize;
        let op = (lowered.spirv.words[i] & 0xFFFF) as u16;
        if op == 71
            && wc >= 4
            && lowered.spirv.words[i + 2] == 11
            && lowered.spirv.words[i + 3] == 22
        {
            found_frag_depth = true;
        }
        i += wc.max(1);
    }
    assert!(
        found_frag_depth,
        "expected BuiltIn FragDepth (22) when OSGN system_value_type == D3D_NAME_DEPTH (65)"
    );
}

#[test]
fn sm5_real_fxc_quad_tess_factor_sb_names_11_to_16_lower_cleanly() {
    // Real FXC encodes quad edges as D3D10_SB_NAME 11..=14 and quad inside as 15..=16.
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 0, 3, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 0, 3, 0xF)]);
    let words: [u32; 33] = [
        0x0003_0050, // hs_5_0
        33,
        0x0100_0071,             // hs_decls
        0x0100_0093 | (4 << 11), // dcl_input_control_point_count 4
        0x0100_0094 | (4 << 11), // dcl_output_control_point_count 4
        0x0100_0095 | (3 << 11), // dcl_tessellator_domain quad
        0x0100_0096 | (1 << 11), // dcl_tessellator_partitioning integer
        0x0100_0097 | (3 << 11), // dcl_tessellator_output_primitive triangle_cw
        0x0200_0098,
        0x4280_0000, // max tess factor 64.0
        0x0100_0073, // hs_fork_phase
        0x0200_0099,
        1,
        0x0200_005F,
        0x0001_7001, // dcl_input vForkInstanceID
        0x0400_0067,
        0x0010_2012,
        0,
        11, // o0.x quad edge U0
        0x0400_0067,
        0x0010_2012,
        1,
        12, // o1.x quad edge V0 (must be OUTER, not inner!)
        0x0400_0067,
        0x0010_2012,
        2,
        15, // o2.x quad inside U (must be INNER, not outer!)
        0x0400_0067,
        0x0010_2012,
        3,
        16,          // o3.x quad inside V
        0x0100_003E, // ret
        0x0100_003A, // nop
    ];
    let mut shex = Vec::with_capacity(words.len() * 4);
    for w in words {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
    let container = parse_dxbc_container(&dxbc).expect("parse quad HS");
    let prog = container.sm5_program.as_ref().unwrap();
    let meta = parse_sm5_hull_metadata(prog).expect("extract HS metadata");
    assert_eq!(
        meta.output_tess_factor_semantics,
        vec![
            Sm5TessFactorSemantic::FinalQuadEdge,
            Sm5TessFactorSemantic::FinalQuadEdge,
            Sm5TessFactorSemantic::FinalQuadInside,
            Sm5TessFactorSemantic::FinalQuadInside,
        ]
    );
    let lowered = lower_dxbc_to_spirv(&container, "hs_quad_sb_names", WaveTarget::Wave32, None)
        .expect("lower quad HS");
    validate_spirv(&lowered.spirv.words).expect("validate quad HS SPIR-V");
}

#[test]
fn hlsl_clip_and_discard_compile_and_lower_to_valid_spirv() {
    let src = r#"
        cbuffer Params : register(b0) { float alpha_cutoff; };
        float4 PSMain(float4 pos : SV_Position, float4 col : TEXCOORD0) : SV_Target {
            clip(col.xyz - alpha_cutoff);
            clip(col.a - 0.1);
            if (col.r < 0.0) {
                discard;
            }
            return col;
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(src, &hlsl_opts("PSMain", "ps_5_0"))
        .expect("compile clip/discard HLSL");
    let container = parse_dxbc_container(&dxbc).expect("parse DXBC");
    let prog = container.sm5_program.as_ref().unwrap();
    let discard_count = prog
        .instructions
        .iter()
        .filter(|i| i.opcode == Sm5Opcode::Discard)
        .count();
    assert_eq!(discard_count, 3, "expected 2 clip() + 1 discard opcodes");
    let lowered = lower_dxbc_to_spirv(&container, "ps_clip_discard", WaveTarget::Wave32, None)
        .expect("lower clip/discard");
    validate_spirv(&lowered.spirv.words).expect("validate clip/discard SPIR-V");
}

#[test]
fn hlsl_structured_buffers_emit_rdef_buffer_dim_and_lower_cleanly() {
    let src = r#"
        struct Particle {
            float4 pos;
            float4 vel;
        };
        StructuredBuffer<Particle> gIn : register(t0);
        RWStructuredBuffer<Particle> gOut : register(u0);

        [numthreads(64, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint idx = dtid.x;
            Particle p = gIn[idx];
            gOut[idx].pos = p.pos + p.vel;
            gOut[idx].pos.xy += p.vel.zw;
            gOut[idx].vel = p.vel * 0.99;
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(src, &hlsl_opts("CSMain", "cs_5_0"))
        .expect("compile StructuredBuffer/RWStructuredBuffer HLSL");
    let container = parse_dxbc_container(&dxbc).expect("parse DXBC");
    // Spec: d3dcommon.h D3D_SRV_DIMENSION_BUFFER = 1 (9 is TEXTURECUBE).
    let srv_rb = container
        .resource_bindings
        .iter()
        .find(|r| r.name == "gIn")
        .expect("gIn RDEF binding");
    let uav_rb = container
        .resource_bindings
        .iter()
        .find(|r| r.name == "gOut")
        .expect("gOut RDEF binding");
    assert_eq!(srv_rb.shader_input_type, 5, "D3D_SIT_STRUCTURED");
    assert_eq!(srv_rb.dimension, 1, "D3D_SRV_DIMENSION_BUFFER");
    assert_eq!(uav_rb.shader_input_type, 6, "D3D_SIT_UAV_RWSTRUCTURED");
    assert_eq!(uav_rb.dimension, 1, "D3D_SRV_DIMENSION_BUFFER");
    let lowered = lower_dxbc_to_spirv(&container, "cs_struct_buf", WaveTarget::Wave32, None)
        .expect("lower StructuredBuffer compute");
    validate_spirv(&lowered.spirv.words).expect("validate StructuredBuffer SPIR-V");
}

#[test]
fn hlsl_rwtexture2d_subscript_read_write_and_compound_swizzle() {
    let src = r#"
        RWTexture2D<float4> gTex : register(u0);

        [numthreads(8, 8, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint2 p = dtid.xy;
            float4 cur = gTex[p];
            cur.xy += float2(0.25, 0.5);
            gTex[p] = cur;
            gTex[p].zw += cur.xy;
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(src, &hlsl_opts("CSMain", "cs_5_0"))
        .expect("compile RWTexture2D HLSL");
    let container = parse_dxbc_container(&dxbc).expect("parse DXBC");
    let prog = container.sm5_program.as_ref().unwrap();
    assert!(
        prog.instructions
            .iter()
            .any(|i| i.opcode == Sm5Opcode::LdUavTyped),
        "expected ld_uav_typed for RWTexture2D subscript read"
    );
    assert!(
        prog.instructions
            .iter()
            .any(|i| i.opcode == Sm5Opcode::StoreUavTyped),
        "expected store_uav_typed for RWTexture2D subscript write"
    );
    let lowered = lower_dxbc_to_spirv(&container, "cs_rwtex2d", WaveTarget::Wave32, None)
        .expect("lower RWTexture2D compute");
    validate_spirv(&lowered.spirv.words).expect("validate RWTexture2D SPIR-V");
}

#[test]
fn hlsl_vector_ternary_emits_per_lane_movc_not_scalar_broadcast() {
    let src = r#"
        cbuffer C : register(b0) {
            float4 a;
            float4 b;
            float4 t;
            float4 f;
        };
        float4 PSMain(float4 pos : SV_Position) : SV_Target {
            float4 r1 = (a < b) ? t : f;
            float3 r2 = (a.xyz > b.xyz) ? 1.0 : f.xyz;
            float4 r3 = (a.x > 0.0) ? r1 : float4(r2, 1.0);
            return r3;
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(src, &hlsl_opts("PSMain", "ps_5_0"))
        .expect("compile vector ternary HLSL");
    let container = parse_dxbc_container(&dxbc).expect("parse DXBC");
    let prog = container.sm5_program.as_ref().unwrap();
    // Verify at least one movc has a non-broadcast [0, 1, 2, 3] condition swizzle.
    let has_per_lane_movc = prog.instructions.iter().any(|i| {
        i.opcode == Sm5Opcode::Movc && i.operands.get(1).is_some_and(|c| c.swizzle == [0, 1, 2, 3])
    });
    assert!(
        has_per_lane_movc,
        "vector ternary must emit component-wise movc with [0,1,2,3] condition swizzle"
    );
    // Verify scalar condition ternary still emits broadcast [0, 0, 0, 0] swizzle.
    let has_scalar_movc = prog.instructions.iter().any(|i| {
        i.opcode == Sm5Opcode::Movc && i.operands.get(1).is_some_and(|c| c.swizzle == [0, 0, 0, 0])
    });
    assert!(
        has_scalar_movc,
        "scalar ternary must preserve broadcast [0,0,0,0] condition swizzle"
    );
    let lowered = lower_dxbc_to_spirv(&container, "ps_vec_ternary", WaveTarget::Wave32, None)
        .expect("lower vector ternary");
    validate_spirv(&lowered.spirv.words).expect("validate vector ternary SPIR-V");
}

#[test]
fn hlsl_compound_swizzle_assignments_and_swap_validate() {
    let src = r#"
        cbuffer C : register(b0) { float4 u; };
        float4 PSMain(float4 pos : SV_Position, float4 v_in : TEXCOORD0) : SV_Target {
            float4 v = v_in;
            v.xy += u.zw;
            v.zw -= float2(1.0, 2.0);
            v.xz *= 0.5;
            v.yx = v.xy;
            return v;
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(src, &hlsl_opts("PSMain", "ps_5_0"))
        .expect("compile compound swizzle HLSL");
    let container = parse_dxbc_container(&dxbc).expect("parse DXBC");
    let lowered = lower_dxbc_to_spirv(&container, "ps_compound_swz", WaveTarget::Wave32, None)
        .expect("lower compound swizzle");
    validate_spirv(&lowered.spirv.words).expect("validate compound swizzle SPIR-V");
}

#[test]
fn sm5_operand_reg_enum_roundtrips_spec_values() {
    let ops = parse_sm5_program(&[
        0x50, 0x00, 0x01, 0x00, // vs_5_0
        0x06, 0x00, 0x00, 0x00, // len=6 (2 header + 3 mov + 1 ret)
        0x36, 0x00, 0x00, 0x03, // mov len=3
        0xF2, 0x00, 0x10, 0x00, // dst r0.xyzw (reg=0 Temp)
        0x00, 0x00, 0x00, 0x00, // idx 0
        0x3E, 0x00, 0x00, 0x01, // ret len=1
    ]);
    let prog = ops.expect("parse minimal sm5 program");
    assert_eq!(prog.instructions[0].opcode, Sm5Opcode::Mov);
    assert_eq!(prog.instructions[0].operands[0].reg_type, Sm5RegType::Temp);
}
