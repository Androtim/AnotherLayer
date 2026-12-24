//! Pure-Rust zero-dependency DXBC/DXIL container parser & SPIR-V 1.5 lowering bridge.
//!
//! Parses standard Microsoft `DXBC` shader containers (`ISGN`/`OSGN`/`RDEF`/`SHEX`/`SHDR`/`DXIL`)
//! with strict bounds validation, decodes Shader Model 4.0/5.0/5.1 bytecode (`dcl_input`,
//! `dcl_output`, `dcl_constantbuffer`, `dcl_resource`, `dcl_sampler`, `mov`, `add`, `mul`,
//! `mad`, `dp3`, `dp4`, `min`, `max`, `rsq`, `sample`, `ld_structured`, `store_structured`,
//! `ret`), detects `DXIL` LLVM bitcode headers, lowers parsed programs into `al-shader` SSA IR
//! -> valid SPIR-V 1.5, and caches compiled artifacts in [`LocalShaderCache`] (`ALSC v2`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-sm5

use crate::cache::{
    CachedShaderArtifact, LocalShaderCache, ShaderCacheBytesKeyInput, DEFAULT_COMPILER_VERSION,
};
use crate::ir::ShaderStage;
use crate::passes::WaveTarget;
use crate::sm5_spirv::{extract_dxbc_spirv_bindings, extract_dxbc_workgroup_size};
use crate::spirv::{validate_spirv, SpirvCompileResult};
use al_core::{AlError, FlightRecorder};

/// FourCC container magic (`"DXBC"` = `0x4342_5844` LE).
pub const DXBC_MAGIC: [u8; 4] = *b"DXBC";
/// FourCC magic inside a `DXIL` program header (`"DXIL"` = `0x4C49_5844` LE).
pub const DXIL_PROGRAM_MAGIC: u32 = 0x4C49_5844;
/// LLVM bitcode magic bytes (`'B', 'C', 0xC0, 0xDE` = `0xDEC0_4342` LE).
pub const DXIL_LLVM_BITCODE_MAGIC: u32 = 0xDEC0_4342;

const DXBC_HEADER_BYTES: usize = 32;
const MAX_CHUNK_COUNT: usize = 64;
const MAX_CONTAINER_BYTES: usize = 16 * 1024 * 1024;
const MAX_TOTAL_CHUNK_PAYLOAD_BYTES: usize = MAX_CONTAINER_BYTES * 2;
const MAX_SIG_ELEMENTS: usize = 1024;
const MAX_SIG_STRING_BYTES: usize = 256 * 1024;
const MAX_RDEF_ENTRIES: usize = 8192;
const MAX_RDEF_STRING_BYTES: usize = 4 * 1024 * 1024;
const MAX_RDAT_RECORDS: usize = 4096;
const MAX_RDAT_DECODED_BYTES: usize = 16 * 1024 * 1024;
const MAX_RDAT_EXPORTS: usize = 65_536;
const MAX_ROOT_SIGNATURE_PARAMS: usize = 256;
const MAX_ROOT_SIGNATURE_RANGES: usize = 4096;
const MAX_ROOT_SIGNATURE_SAMPLERS: usize = 256;
const MAX_PSV0_RESOURCES: usize = 4096;
const MAX_PSV0_TABLE_BYTES: usize = 4 * 1024 * 1024;
const MAX_PSV0_SEMANTIC_INDICES: usize = 65_536;
const MAX_SM5_INSTRUCTIONS: usize = 65_536;

// SM4/SM5 (`d3d10TokenizedProgramFormat` / `d3d11TokenizedProgramFormat`) opcode numbers.
const SM5_OP_ADD: u16 = 0x00;
const SM5_OP_AND: u16 = 0x01;
const SM5_OP_BREAK: u16 = 0x02;
const SM5_OP_BREAKC: u16 = 0x03;
const SM5_OP_CASE: u16 = 0x06;
const SM5_OP_CONTINUE: u16 = 0x07;
const SM5_OP_CONTINUEC: u16 = 0x08;
const SM5_OP_CUT: u16 = 0x09;
const SM5_OP_DEFAULT: u16 = 0x0A;
const SM5_OP_DERIV_RTX: u16 = 0x0B;
const SM5_OP_DERIV_RTY: u16 = 0x0C;
const SM5_OP_DISCARD: u16 = 0x0D;
const SM5_OP_DIV: u16 = 0x0E;
const SM5_OP_DP2: u16 = 0x0F;
const SM5_OP_DP3: u16 = 0x10;
const SM5_OP_DP4: u16 = 0x11;
const SM5_OP_ELSE: u16 = 0x12;
// Spec: d3d10TokenizedProgramFormat.hpp: EMIT=0x13, EMITTHENCUT=0x14, ENDIF=0x15, ENDLOOP=0x16, ENDSWITCH=0x17, EQ=0x18
const SM5_OP_EMIT: u16 = 0x13;
const SM5_OP_EMIT_THEN_CUT: u16 = 0x14;
const SM5_OP_ENDIF: u16 = 0x15;
const SM5_OP_ENDLOOP: u16 = 0x16;
const SM5_OP_ENDSWITCH: u16 = 0x17;
const SM5_OP_EQ: u16 = 0x18;
const SM5_OP_EXP: u16 = 0x19;
const SM5_OP_FRC: u16 = 0x1A;
const SM5_OP_FTOI: u16 = 0x1B;
const SM5_OP_FTOU: u16 = 0x1C;
const SM5_OP_GE: u16 = 0x1D;
const SM5_OP_IADD: u16 = 0x1E;
const SM5_OP_IF: u16 = 0x1F;
const SM5_OP_IEQ: u16 = 0x20;
const SM5_OP_IGE: u16 = 0x21;
const SM5_OP_ILT: u16 = 0x22;
const SM5_OP_IMAD: u16 = 0x23;
const SM5_OP_IMAX: u16 = 0x24;
const SM5_OP_IMIN: u16 = 0x25;
const SM5_OP_IMUL: u16 = 0x26;
const SM5_OP_INE: u16 = 0x27;
const SM5_OP_INEG: u16 = 0x28;
const SM5_OP_ISHL: u16 = 0x29;
const SM5_OP_ISHR: u16 = 0x2A;
const SM5_OP_ITOF: u16 = 0x2B;
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/ld--sm4---asm-
pub(crate) const SM5_OP_LD: u16 = 0x2D;
// Spec: D3D10_1_SB_OPCODE_LD_MS = 0x2E
pub(crate) const SM5_OP_LD_MS: u16 = 0x2E;
const SM5_OP_LOG: u16 = 0x2F;
const SM5_OP_LOOP: u16 = 0x30;
const SM5_OP_LT: u16 = 0x31;
const SM5_OP_MAD: u16 = 0x32;
const SM5_OP_MIN: u16 = 0x33;
const SM5_OP_MAX: u16 = 0x34;
const SM5_OP_CUSTOMDATA: u16 = 0x35;
const SM5_OP_MOV: u16 = 0x36;
const SM5_OP_MOVC: u16 = 0x37;
const SM5_OP_MUL: u16 = 0x38;
const SM5_OP_NE: u16 = 0x39;
const SM5_OP_NOP: u16 = 0x3A;
const SM5_OP_NOT: u16 = 0x3B;
const SM5_OP_OR: u16 = 0x3C;
// Spec: D3D10_SB_OPCODE_RESINFO = 0x3D
pub(crate) const SM5_OP_RESINFO: u16 = 0x3D;
const SM5_OP_RET: u16 = 0x3E;
const SM5_OP_RETC: u16 = 0x3F;
const SM5_OP_ROUND_NE: u16 = 0x40;
const SM5_OP_ROUND_NI: u16 = 0x41;
const SM5_OP_ROUND_PI: u16 = 0x42;
const SM5_OP_ROUND_Z: u16 = 0x43;
const SM5_OP_RSQ: u16 = 0x44;
const SM5_OP_SAMPLE: u16 = 0x45;
const SM5_OP_SAMPLE_C: u16 = 0x46;
const SM5_OP_SAMPLE_C_LZ: u16 = 0x47;
const SM5_OP_SAMPLE_L: u16 = 0x48;
const SM5_OP_SAMPLE_D: u16 = 0x49;
const SM5_OP_SAMPLE_B: u16 = 0x4A;
const SM5_OP_SQRT: u16 = 0x4B;
const SM5_OP_SWITCH: u16 = 0x4C;
const SM5_OP_SINCOS: u16 = 0x4D;
const SM5_OP_UDIV: u16 = 0x4E;
const SM5_OP_ULT: u16 = 0x4F;
const SM5_OP_UGE: u16 = 0x50;
const SM5_OP_UMUL: u16 = 0x51;
const SM5_OP_UMAD: u16 = 0x52;
const SM5_OP_UMAX: u16 = 0x53;
const SM5_OP_UMIN: u16 = 0x54;
const SM5_OP_USHR: u16 = 0x55;
const SM5_OP_UTOF: u16 = 0x56;
const SM5_OP_XOR: u16 = 0x57;
const SM5_OP_DCL_RESOURCE: u16 = 0x58;
const SM5_OP_DCL_CONSTANT_BUFFER: u16 = 0x59;
const SM5_OP_DCL_SAMPLER: u16 = 0x5A;
const SM5_OP_DCL_INDEX_RANGE: u16 = 0x5B;
const SM5_OP_DCL_OUTPUT_TOPOLOGY: u16 = 0x5C;
const SM5_OP_DCL_INPUT_PRIMITIVE: u16 = 0x5D;
const SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT: u16 = 0x5E;
const SM5_OP_DCL_INPUT: u16 = 0x5F;
const SM5_OP_DCL_INPUT_SGV: u16 = 0x60;
const SM5_OP_DCL_INPUT_SIV: u16 = 0x61;
const SM5_OP_DCL_INPUT_PS: u16 = 0x62;
const SM5_OP_DCL_INPUT_PS_SGV: u16 = 0x63;
const SM5_OP_DCL_INPUT_PS_SIV: u16 = 0x64;
const SM5_OP_DCL_OUTPUT: u16 = 0x65;
const SM5_OP_DCL_OUTPUT_SGV: u16 = 0x66;
const SM5_OP_DCL_OUTPUT_SIV: u16 = 0x67;
const SM5_OP_DCL_TEMPS: u16 = 0x68;
const SM5_OP_DCL_INDEXABLE_TEMP: u16 = 0x69;
const SM5_OP_DCL_GLOBAL_FLAGS: u16 = 0x6A;
// Spec: D3D10_1_SB_OPCODE_LOD = 0x6C, D3D10_1_SB_OPCODE_GATHER4 = 0x6D, SAMPLE_POS = 0x6E
pub(crate) const SM5_OP_LOD: u16 = 0x6C;
pub(crate) const SM5_OP_GATHER4: u16 = 0x6D;
pub(crate) const SM5_OP_SAMPLE_POS: u16 = 0x6E;
pub(crate) const SM5_OP_SAMPLE_INFO: u16 = 0x6F;
/// Internal opcode control bit (bit 14) on `sample*`/`sparse_sample*` marking a trailing
/// scalar float `min_lod` clamp operand (unused in standard D3D10/D3D11 sample opcode tokens).
pub(crate) const SM5_SAMPLE_CTRL_MIN_LOD: u32 = 1 << 14;
const SM5_OP_HS_DECLS: u16 = 0x71;
const SM5_OP_HS_CONTROL_POINT_PHASE: u16 = 0x72;
const SM5_OP_HS_FORK_PHASE: u16 = 0x73;
const SM5_OP_HS_JOIN_PHASE: u16 = 0x74;
const SM5_OP_EMIT_STREAM: u16 = 0x75;
const SM5_OP_CUT_STREAM: u16 = 0x76;
const SM5_OP_EMIT_THEN_CUT_STREAM: u16 = 0x77;
// Spec: D3D11_SB_OPCODE_BUFINFO = 0x79
pub(crate) const SM5_OP_BUFINFO: u16 = 0x79;
const SM5_OP_DERIV_RTX_COARSE: u16 = 0x7A;
const SM5_OP_DERIV_RTX_FINE: u16 = 0x7B;
const SM5_OP_DERIV_RTY_COARSE: u16 = 0x7C;
const SM5_OP_DERIV_RTY_FINE: u16 = 0x7D;
// Spec: D3D11_SB_OPCODE_GATHER4_C / PO / PO_C = 0x7E..=0x80
pub(crate) const SM5_OP_GATHER4_C: u16 = 0x7E;
pub(crate) const SM5_OP_GATHER4_PO: u16 = 0x7F;
pub(crate) const SM5_OP_GATHER4_PO_C: u16 = 0x80;
const SM5_OP_RCP: u16 = 0x81;
const SM5_OP_F32TOF16: u16 = 0x82;
const SM5_OP_F16TOF32: u16 = 0x83;
const SM5_OP_UADDC: u16 = 0x84;
const SM5_OP_USUBB: u16 = 0x85;
const SM5_OP_COUNTBITS: u16 = 0x86;
const SM5_OP_FIRSTBIT_HI: u16 = 0x87;
const SM5_OP_FIRSTBIT_LO: u16 = 0x88;
const SM5_OP_FIRSTBIT_SHI: u16 = 0x89;
const SM5_OP_UBFE: u16 = 0x8A;
const SM5_OP_IBFE: u16 = 0x8B;
const SM5_OP_BFI: u16 = 0x8C;
const SM5_OP_BFREV: u16 = 0x8D;
const SM5_OP_DCL_STREAM: u16 = 0x8F;
const SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT: u16 = 0x93;
const SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT: u16 = 0x94;
const SM5_OP_DCL_TESS_DOMAIN: u16 = 0x95;
const SM5_OP_DCL_TESS_PARTITIONING: u16 = 0x96;
const SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE: u16 = 0x97;
const SM5_OP_DCL_HS_MAX_TESSFACTOR: u16 = 0x98;
const SM5_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT: u16 = 0x99;
const SM5_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT: u16 = 0x9A;
const SM5_OP_DCL_THREAD_GROUP: u16 = 0x9B;
const SM5_OP_DCL_UAV_TYPED: u16 = 0x9C;
// Spec: D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_RAW = 0x9D
pub(crate) const SM5_OP_DCL_UAV_RAW: u16 = 0x9D;
const SM5_OP_DCL_UAV_STRUCTURED: u16 = 0x9E;
// Spec: D3D11_SB_OPCODE_DCL_THREAD_GROUP_SHARED_MEMORY_RAW = 0x9F
pub(crate) const SM5_OP_DCL_TGSM_RAW: u16 = 0x9F;
const SM5_OP_DCL_TGSM_STRUCTURED: u16 = 0xA0;
// Spec: D3D11_SB_OPCODE_DCL_RESOURCE_RAW = 0xA1
pub(crate) const SM5_OP_DCL_RESOURCE_RAW: u16 = 0xA1;
const SM5_OP_DCL_RESOURCE_STRUCTURED: u16 = 0xA2;
pub(crate) const SM5_OP_LD_UAV_TYPED: u16 = 0xA3;
pub(crate) const SM5_OP_STORE_UAV_TYPED: u16 = 0xA4;
// Spec: D3D11_SB_OPCODE_LD_RAW = 0xA5, STORE_RAW = 0xA6
pub(crate) const SM5_OP_LD_RAW: u16 = 0xA5;
pub(crate) const SM5_OP_STORE_RAW: u16 = 0xA6;
const SM5_OP_LD_STRUCTURED: u16 = 0xA7;
const SM5_OP_STORE_STRUCTURED: u16 = 0xA8;
// Spec: D3D11_SB_OPCODE_ATOMIC_* = 0xA9..=0xB1, IMM_ATOMIC_* = 0xB4..=0xBD
pub(crate) const SM5_OP_ATOMIC_AND: u16 = 0xA9;
pub(crate) const SM5_OP_ATOMIC_OR: u16 = 0xAA;
pub(crate) const SM5_OP_ATOMIC_XOR: u16 = 0xAB;
pub(crate) const SM5_OP_ATOMIC_CMP_STORE: u16 = 0xAC;
pub(crate) const SM5_OP_ATOMIC_IADD: u16 = 0xAD;
pub(crate) const SM5_OP_ATOMIC_IMAX: u16 = 0xAE;
pub(crate) const SM5_OP_ATOMIC_IMIN: u16 = 0xAF;
pub(crate) const SM5_OP_ATOMIC_UMAX: u16 = 0xB0;
pub(crate) const SM5_OP_ATOMIC_UMIN: u16 = 0xB1;
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/imm-atomic-alloc--sm5---asm-
pub(crate) const SM5_OP_IMM_ATOMIC_ALLOC: u16 = 0xB2;
pub(crate) const SM5_OP_IMM_ATOMIC_CONSUME: u16 = 0xB3;
pub(crate) const SM5_OP_IMM_ATOMIC_IADD: u16 = 0xB4;
pub(crate) const SM5_OP_IMM_ATOMIC_AND: u16 = 0xB5;
pub(crate) const SM5_OP_IMM_ATOMIC_OR: u16 = 0xB6;
pub(crate) const SM5_OP_IMM_ATOMIC_XOR: u16 = 0xB7;
pub(crate) const SM5_OP_IMM_ATOMIC_EXCH: u16 = 0xB8;
pub(crate) const SM5_OP_IMM_ATOMIC_CMP_EXCH: u16 = 0xB9;
pub(crate) const SM5_OP_IMM_ATOMIC_IMAX: u16 = 0xBA;
pub(crate) const SM5_OP_IMM_ATOMIC_IMIN: u16 = 0xBB;
pub(crate) const SM5_OP_IMM_ATOMIC_UMAX: u16 = 0xBC;
pub(crate) const SM5_OP_IMM_ATOMIC_UMIN: u16 = 0xBD;
const SM5_OP_SYNC: u16 = 0xBE;
// Spec: https://github.com/microsoft/DirectX-Headers/blob/main/include/directx/D3D12TokenizedProgramFormat.hpp#L300-L368
// 0x90 is reserved for DCL_FUNCTION_BODY.
const SM5_OP_EVAL_SNAPPED: u16 = 0xCB;
const SM5_OP_EVAL_SAMPLE_INDEX: u16 = 0xCC;
const SM5_OP_EVAL_CENTROID: u16 = 0xCD;
const SM5_OP_DCL_GS_INSTANCE_COUNT: u16 = 0xCE;
// Internal SM5.1/6.x extension opcodes for Wave & Quad intrinsics (11-bit opcode space 0x300..=0x31A).
pub(crate) const SM5_OP_WAVE_GET_LANE_COUNT: u16 = 0x300;
pub(crate) const SM5_OP_WAVE_GET_LANE_INDEX: u16 = 0x301;
pub(crate) const SM5_OP_WAVE_IS_FIRST_LANE: u16 = 0x302;
pub(crate) const SM5_OP_WAVE_ACTIVE_ALL_TRUE: u16 = 0x303;
pub(crate) const SM5_OP_WAVE_ACTIVE_ANY_TRUE: u16 = 0x304;
pub(crate) const SM5_OP_WAVE_ACTIVE_BALLOT: u16 = 0x305;
pub(crate) const SM5_OP_WAVE_ACTIVE_ISUM: u16 = 0x306;
pub(crate) const SM5_OP_WAVE_ACTIVE_FSUM: u16 = 0x307;
pub(crate) const SM5_OP_WAVE_ACTIVE_IMUL: u16 = 0x308;
pub(crate) const SM5_OP_WAVE_ACTIVE_FMUL: u16 = 0x309;
pub(crate) const SM5_OP_WAVE_ACTIVE_SMIN: u16 = 0x30A;
pub(crate) const SM5_OP_WAVE_ACTIVE_UMIN: u16 = 0x30B;
pub(crate) const SM5_OP_WAVE_ACTIVE_FMIN: u16 = 0x30C;
pub(crate) const SM5_OP_WAVE_ACTIVE_SMAX: u16 = 0x30D;
pub(crate) const SM5_OP_WAVE_ACTIVE_UMAX: u16 = 0x30E;
pub(crate) const SM5_OP_WAVE_ACTIVE_FMAX: u16 = 0x30F;
pub(crate) const SM5_OP_WAVE_ACTIVE_AND: u16 = 0x310;
pub(crate) const SM5_OP_WAVE_ACTIVE_OR: u16 = 0x311;
pub(crate) const SM5_OP_WAVE_ACTIVE_XOR: u16 = 0x312;
pub(crate) const SM5_OP_WAVE_PREFIX_ISUM: u16 = 0x313;
pub(crate) const SM5_OP_WAVE_PREFIX_FSUM: u16 = 0x314;
pub(crate) const SM5_OP_WAVE_PREFIX_COUNT_BITS: u16 = 0x315;
pub(crate) const SM5_OP_WAVE_READ_LANE_AT: u16 = 0x316;
pub(crate) const SM5_OP_WAVE_READ_LANE_FIRST: u16 = 0x317;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_X: u16 = 0x318;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_Y: u16 = 0x319;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_DIAG: u16 = 0x31A;
pub(crate) const SM5_OP_QUAD_READ_LANE_AT: u16 = 0x31B;
pub(crate) const SM5_OP_WAVE_ACTIVE_ALL_EQUAL: u16 = 0x31C;
pub(crate) const SM5_OP_WAVE_ACTIVE_COUNT_BITS: u16 = 0x31D;
pub(crate) const SM5_OP_WAVE_PREFIX_IMUL: u16 = 0x31E;
pub(crate) const SM5_OP_WAVE_PREFIX_FMUL: u16 = 0x31F;
// Internal SM5.1/6.x extension opcodes for DXR 1.1 RayQuery inline ray tracing (11-bit opcode space 0x320..=0x32B).
pub(crate) const SM5_OP_RAY_QUERY_TRACE_RAY_INLINE: u16 = 0x320;
pub(crate) const SM5_OP_RAY_QUERY_PROCEED: u16 = 0x321;
pub(crate) const SM5_OP_RAY_QUERY_ABORT: u16 = 0x322;
pub(crate) const SM5_OP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT: u16 = 0x323;
pub(crate) const SM5_OP_RAY_QUERY_COMMITTED_STATUS: u16 = 0x324;
pub(crate) const SM5_OP_RAY_QUERY_COMMITTED_RAY_T: u16 = 0x325;
pub(crate) const SM5_OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS: u16 = 0x326;
pub(crate) const SM5_OP_RAY_QUERY_COMMITTED_INSTANCE_ID: u16 = 0x327;
pub(crate) const SM5_OP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX: u16 = 0x328;
pub(crate) const SM5_OP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX: u16 = 0x329;
pub(crate) const SM5_OP_RAY_QUERY_CANDIDATE_TYPE: u16 = 0x32A;
pub(crate) const SM5_OP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T: u16 = 0x32B;
// Internal SM5.1/6.x extension opcodes for sparse residency feedback (CheckAccessFullyMapped / Sample/Load/Gather status).
pub(crate) const SM5_OP_CHECK_ACCESS_FULLY_MAPPED: u16 = 0x330;
pub(crate) const SM5_OP_SPARSE_SAMPLE: u16 = 0x331;
pub(crate) const SM5_OP_SPARSE_SAMPLE_L: u16 = 0x332;
pub(crate) const SM5_OP_SPARSE_SAMPLE_B: u16 = 0x333;
pub(crate) const SM5_OP_SPARSE_SAMPLE_D: u16 = 0x334;
pub(crate) const SM5_OP_SPARSE_SAMPLE_C: u16 = 0x335;
pub(crate) const SM5_OP_SPARSE_SAMPLE_C_LZ: u16 = 0x336;
pub(crate) const SM5_OP_SPARSE_LD: u16 = 0x337;
pub(crate) const SM5_OP_SPARSE_GATHER4: u16 = 0x338;
pub(crate) const SM5_OP_SPARSE_GATHER4_C: u16 = 0x339;
pub(crate) const SM5_OP_SPARSE_GATHER4_PO: u16 = 0x33A;
pub(crate) const SM5_OP_SPARSE_GATHER4_PO_C: u16 = 0x33B;
pub(crate) const SM5_OP_GATHER4_CONST_OFFSETS: u16 = 0x33C;
pub(crate) const SM5_OP_GATHER4_CONST_OFFSETS_C: u16 = 0x33D;
pub(crate) const SM5_OP_SPARSE_GATHER4_CONST_OFFSETS: u16 = 0x33E;
pub(crate) const SM5_OP_SPARSE_GATHER4_CONST_OFFSETS_C: u16 = 0x33F;
// Internal SM6.6 extension opcodes for 64-bit integer atomics (11-bit opcode space 0x340..=0x353).
pub(crate) const SM5_OP_ATOMIC64_IADD: u16 = 0x340;
pub(crate) const SM5_OP_ATOMIC64_AND: u16 = 0x341;
pub(crate) const SM5_OP_ATOMIC64_OR: u16 = 0x342;
pub(crate) const SM5_OP_ATOMIC64_XOR: u16 = 0x343;
pub(crate) const SM5_OP_ATOMIC64_IMIN: u16 = 0x344;
pub(crate) const SM5_OP_ATOMIC64_UMIN: u16 = 0x345;
pub(crate) const SM5_OP_ATOMIC64_IMAX: u16 = 0x346;
pub(crate) const SM5_OP_ATOMIC64_UMAX: u16 = 0x347;
pub(crate) const SM5_OP_ATOMIC64_CMP_STORE: u16 = 0x348;
pub(crate) const SM5_OP_IMM_ATOMIC64_IADD: u16 = 0x349;
pub(crate) const SM5_OP_IMM_ATOMIC64_AND: u16 = 0x34A;
pub(crate) const SM5_OP_IMM_ATOMIC64_OR: u16 = 0x34B;
pub(crate) const SM5_OP_IMM_ATOMIC64_XOR: u16 = 0x34C;
pub(crate) const SM5_OP_IMM_ATOMIC64_EXCH: u16 = 0x34D;
pub(crate) const SM5_OP_IMM_ATOMIC64_CMP_EXCH: u16 = 0x34E;
pub(crate) const SM5_OP_IMM_ATOMIC64_IMIN: u16 = 0x34F;
pub(crate) const SM5_OP_IMM_ATOMIC64_UMIN: u16 = 0x350;
pub(crate) const SM5_OP_IMM_ATOMIC64_IMAX: u16 = 0x351;
pub(crate) const SM5_OP_IMM_ATOMIC64_UMAX: u16 = 0x352;
// Internal SM6.6 extension opcodes for WaveMultiPrefix* (11-bit opcode space 0x360..=0x36E).
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_ISUM: u16 = 0x360;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_FSUM: u16 = 0x361;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_IMUL: u16 = 0x362;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_FMUL: u16 = 0x363;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_AND: u16 = 0x364;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_OR: u16 = 0x365;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_XOR: u16 = 0x366;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_COUNT_BITS: u16 = 0x367;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_I64SUM: u16 = 0x368;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_DSUM: u16 = 0x369;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_I64MUL: u16 = 0x36A;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_DMUL: u16 = 0x36B;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_I64AND: u16 = 0x36C;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_I64OR: u16 = 0x36D;
pub(crate) const SM5_OP_WAVE_MULTI_PREFIX_I64XOR: u16 = 0x36E;
// Internal SM5.1/6.x extension opcodes for 64-bit float/integer scalar and vector conversions (0x370..=0x37E).
pub(crate) const SM5_OP_F32_TO_F64: u16 = 0x370;
pub(crate) const SM5_OP_F64_TO_F32: u16 = 0x371;
pub(crate) const SM5_OP_F64_TO_I32: u16 = 0x372;
pub(crate) const SM5_OP_F64_TO_U32: u16 = 0x373;
pub(crate) const SM5_OP_I32_TO_F64: u16 = 0x374;
pub(crate) const SM5_OP_U32_TO_F64: u16 = 0x375;
pub(crate) const SM5_OP_F64_TO_I64: u16 = 0x376;
pub(crate) const SM5_OP_F64_TO_U64: u16 = 0x377;
pub(crate) const SM5_OP_I64_TO_F64: u16 = 0x378;
pub(crate) const SM5_OP_U64_TO_F64: u16 = 0x379;
pub(crate) const SM5_OP_F32_TO_I64: u16 = 0x37A;
pub(crate) const SM5_OP_F32_TO_U64: u16 = 0x37B;
pub(crate) const SM5_OP_I64_TO_F32: u16 = 0x37C;
pub(crate) const SM5_OP_U64_TO_F32: u16 = 0x37D;
pub(crate) const SM5_OP_F64_NE_ZERO: u16 = 0x37E;
// Internal SM5.1/6.x extension opcodes for IEEE-754 f64 arithmetic, comparisons, and math (0x380..=0x395).
pub(crate) const SM5_OP_DADD: u16 = 0x380;
pub(crate) const SM5_OP_DSUB: u16 = 0x381;
pub(crate) const SM5_OP_DMUL: u16 = 0x382;
pub(crate) const SM5_OP_DDIV: u16 = 0x383;
pub(crate) const SM5_OP_DREM: u16 = 0x384;
pub(crate) const SM5_OP_DNEG: u16 = 0x385;
pub(crate) const SM5_OP_DEQ: u16 = 0x386;
pub(crate) const SM5_OP_DNE: u16 = 0x387;
pub(crate) const SM5_OP_DLT: u16 = 0x388;
pub(crate) const SM5_OP_DLE: u16 = 0x389;
pub(crate) const SM5_OP_DGE: u16 = 0x38A;
pub(crate) const SM5_OP_DGT: u16 = 0x38B;
pub(crate) const SM5_OP_DFMA: u16 = 0x38C;
pub(crate) const SM5_OP_DMIN: u16 = 0x38D;
pub(crate) const SM5_OP_DMAX: u16 = 0x38E;
pub(crate) const SM5_OP_DABS: u16 = 0x38F;
pub(crate) const SM5_OP_DRCP: u16 = 0x390;
pub(crate) const SM5_OP_DSQRT: u16 = 0x391;
pub(crate) const SM5_OP_DFLOOR: u16 = 0x392;
pub(crate) const SM5_OP_DCEIL: u16 = 0x393;
pub(crate) const SM5_OP_DTRUNC: u16 = 0x394;
pub(crate) const SM5_OP_DFRAC: u16 = 0x395;
// Internal SM6.6 extension opcodes for 64-bit and 16-bit Wave intrinsics (0x3A0..=0x3CB).
pub(crate) const SM5_OP_WAVE_ACTIVE_I64SUM: u16 = 0x3A0;
pub(crate) const SM5_OP_WAVE_ACTIVE_DSUM: u16 = 0x3A1;
pub(crate) const SM5_OP_WAVE_ACTIVE_I64MUL: u16 = 0x3A2;
pub(crate) const SM5_OP_WAVE_ACTIVE_DMUL: u16 = 0x3A3;
pub(crate) const SM5_OP_WAVE_ACTIVE_I64SMIN: u16 = 0x3A4;
pub(crate) const SM5_OP_WAVE_ACTIVE_U64MIN: u16 = 0x3A5;
pub(crate) const SM5_OP_WAVE_ACTIVE_DMIN: u16 = 0x3A6;
pub(crate) const SM5_OP_WAVE_ACTIVE_I64SMAX: u16 = 0x3A7;
pub(crate) const SM5_OP_WAVE_ACTIVE_U64MAX: u16 = 0x3A8;
pub(crate) const SM5_OP_WAVE_ACTIVE_DMAX: u16 = 0x3A9;
pub(crate) const SM5_OP_WAVE_ACTIVE_I64AND: u16 = 0x3AA;
pub(crate) const SM5_OP_WAVE_ACTIVE_I64OR: u16 = 0x3AB;
pub(crate) const SM5_OP_WAVE_ACTIVE_I64XOR: u16 = 0x3AC;
pub(crate) const SM5_OP_WAVE_PREFIX_I64SUM: u16 = 0x3AD;
pub(crate) const SM5_OP_WAVE_PREFIX_DSUM: u16 = 0x3AE;
pub(crate) const SM5_OP_WAVE_PREFIX_I64MUL: u16 = 0x3AF;
pub(crate) const SM5_OP_WAVE_PREFIX_DMUL: u16 = 0x3B0;
pub(crate) const SM5_OP_WAVE_READ_LANE_AT_64: u16 = 0x3B1;
pub(crate) const SM5_OP_WAVE_READ_LANE_AT_F64: u16 = 0x3B2;
pub(crate) const SM5_OP_WAVE_READ_LANE_FIRST_64: u16 = 0x3B3;
pub(crate) const SM5_OP_WAVE_READ_LANE_FIRST_F64: u16 = 0x3B4;
pub(crate) const SM5_OP_WAVE_ACTIVE_I16SUM: u16 = 0x3B5;
pub(crate) const SM5_OP_WAVE_ACTIVE_F16SUM: u16 = 0x3B6;
pub(crate) const SM5_OP_WAVE_ACTIVE_I16MUL: u16 = 0x3B7;
pub(crate) const SM5_OP_WAVE_ACTIVE_F16MUL: u16 = 0x3B8;
pub(crate) const SM5_OP_WAVE_ACTIVE_I16SMIN: u16 = 0x3B9;
pub(crate) const SM5_OP_WAVE_ACTIVE_U16MIN: u16 = 0x3BA;
pub(crate) const SM5_OP_WAVE_ACTIVE_F16MIN: u16 = 0x3BB;
pub(crate) const SM5_OP_WAVE_ACTIVE_I16SMAX: u16 = 0x3BC;
pub(crate) const SM5_OP_WAVE_ACTIVE_U16MAX: u16 = 0x3BD;
pub(crate) const SM5_OP_WAVE_ACTIVE_F16MAX: u16 = 0x3BE;
pub(crate) const SM5_OP_WAVE_ACTIVE_I16AND: u16 = 0x3BF;
pub(crate) const SM5_OP_WAVE_ACTIVE_I16OR: u16 = 0x3C0;
pub(crate) const SM5_OP_WAVE_ACTIVE_I16XOR: u16 = 0x3C1;
pub(crate) const SM5_OP_WAVE_PREFIX_I16SUM: u16 = 0x3C2;
pub(crate) const SM5_OP_WAVE_PREFIX_F16SUM: u16 = 0x3C3;
pub(crate) const SM5_OP_WAVE_PREFIX_I16MUL: u16 = 0x3C4;
pub(crate) const SM5_OP_WAVE_PREFIX_F16MUL: u16 = 0x3C5;
pub(crate) const SM5_OP_WAVE_READ_LANE_AT_I16: u16 = 0x3C6;
pub(crate) const SM5_OP_WAVE_READ_LANE_AT_U16: u16 = 0x3C7;
pub(crate) const SM5_OP_WAVE_READ_LANE_AT_F16: u16 = 0x3C8;
pub(crate) const SM5_OP_WAVE_READ_LANE_FIRST_I16: u16 = 0x3C9;
pub(crate) const SM5_OP_WAVE_READ_LANE_FIRST_U16: u16 = 0x3CA;
pub(crate) const SM5_OP_WAVE_READ_LANE_FIRST_F16: u16 = 0x3CB;
pub(crate) const SM5_OP_WAVE_MATCH: u16 = 0x3CC;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_X_64: u16 = 0x3CD;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_X_F64: u16 = 0x3CE;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_Y_64: u16 = 0x3CF;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_Y_F64: u16 = 0x3D0;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_DIAG_64: u16 = 0x3D1;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_DIAG_F64: u16 = 0x3D2;
pub(crate) const SM5_OP_QUAD_READ_LANE_AT_64: u16 = 0x3D3;
pub(crate) const SM5_OP_QUAD_READ_LANE_AT_F64: u16 = 0x3D4;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_X_I16: u16 = 0x3D5;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_X_U16: u16 = 0x3D6;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_X_F16: u16 = 0x3D7;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_Y_I16: u16 = 0x3D8;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_Y_U16: u16 = 0x3D9;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_Y_F16: u16 = 0x3DA;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_DIAG_I16: u16 = 0x3DB;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_DIAG_U16: u16 = 0x3DC;
pub(crate) const SM5_OP_QUAD_READ_ACROSS_DIAG_F16: u16 = 0x3DD;
pub(crate) const SM5_OP_QUAD_READ_LANE_AT_I16: u16 = 0x3DE;
pub(crate) const SM5_OP_QUAD_READ_LANE_AT_U16: u16 = 0x3DF;
pub(crate) const SM5_OP_QUAD_READ_LANE_AT_F16: u16 = 0x3E0;
// Internal D3D10_SB_RESOURCE_DIMENSION token for RaytracingAccelerationStructure (fits 5-bit field; 1..=12 are standard).
pub(crate) const SM5_RES_DIM_ACCELERATION_STRUCTURE: u32 = 13;

// SM4/SM5 operand register file types (`D3D10_SB_OPERAND_TYPE` / `D3D11_SB_OPERAND_TYPE`).
const REG_TEMP: u8 = 0;
const REG_INPUT: u8 = 1;
const REG_OUTPUT: u8 = 2;
const REG_INDEXABLE_TEMP: u8 = 3;
const REG_IMMEDIATE32: u8 = 4;
const REG_SAMPLER: u8 = 6;
const REG_RESOURCE: u8 = 7;
const REG_CONSTANT_BUFFER: u8 = 8;
const REG_IMMEDIATE_CONSTANT_BUFFER: u8 = 9;
const REG_INPUT_PRIMITIVE_ID: u8 = 11;
const REG_OUTPUT_DEPTH: u8 = 12;
const REG_NULL: u8 = 13;
const REG_RASTERIZER: u8 = 14;
const REG_OUTPUT_COVERAGE_MASK: u8 = 15;
const REG_OUTPUT_CONTROL_POINT_ID: u8 = 22;
const REG_INPUT_FORK_INSTANCE_ID: u8 = 23;
const REG_INPUT_JOIN_INSTANCE_ID: u8 = 24;
const REG_INPUT_CONTROL_POINT: u8 = 25;
const REG_OUTPUT_CONTROL_POINT: u8 = 26;
const REG_INPUT_PATCH_CONSTANT: u8 = 27;
const REG_INPUT_DOMAIN_POINT: u8 = 28;
const REG_UNORDERED_ACCESS_VIEW: u8 = 30;
const REG_TGSM: u8 = 31;
const REG_THREAD_ID: u8 = 32;
const REG_THREAD_GROUP_ID: u8 = 33;
const REG_THREAD_ID_IN_GROUP: u8 = 34;
const REG_INPUT_COVERAGE_MASK: u8 = 35;
const REG_THREAD_ID_IN_GROUP_FLATTENED: u8 = 36;
// Spec: https://github.com/microsoft/DirectX-Headers/blob/main/include/directx/D3D12TokenizedProgramFormat.hpp#L955
const REG_INPUT_GS_INSTANCE_ID: u8 = 37;
const REG_OUTPUT_DEPTH_GE: u8 = 38;
const REG_OUTPUT_DEPTH_LE: u8 = 39;
const REG_OUTPUT_STENCIL_REF: u8 = 41;

/// DXBC shader program stage encoded in `SHEX`/`SHDR`/`DXIL` version headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DxbcProgramStage {
    Pixel,
    Vertex,
    Geometry,
    Hull,
    Domain,
    Compute,
    Library,
    Mesh,
    Amplification,
}

impl DxbcProgramStage {
    fn from_raw(raw: u16) -> Result<Self, AlError> {
        match raw {
            0 => Ok(Self::Pixel),
            1 => Ok(Self::Vertex),
            2 => Ok(Self::Geometry),
            3 => Ok(Self::Hull),
            4 => Ok(Self::Domain),
            5 => Ok(Self::Compute),
            6 => Ok(Self::Library),
            13 => Ok(Self::Mesh),
            14 => Ok(Self::Amplification),
            other => Err(AlError::parse(
                "shader::dxbc",
                format!("unsupported DXBC shader program type {other}"),
            )),
        }
    }

    /// Maps DXBC program stage into `al-shader`'s [`ShaderStage`].
    pub const fn to_shader_stage(self) -> Result<ShaderStage, &'static str> {
        match self {
            Self::Vertex => Ok(ShaderStage::Vertex),
            Self::Pixel => Ok(ShaderStage::Fragment),
            Self::Compute => Ok(ShaderStage::Compute),
            Self::Geometry => Ok(ShaderStage::Geometry),
            Self::Hull => Ok(ShaderStage::Hull),
            Self::Domain => Ok(ShaderStage::Domain),
            Self::Mesh => Ok(ShaderStage::Mesh),
            Self::Amplification => Ok(ShaderStage::Amplification),
            Self::Library => Err("DXIL shader library has no single pipeline stage"),
        }
    }
}

/// Raw chunk extracted from a validated `DXBC` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcChunk {
    pub fourcc: [u8; 4],
    pub offset: u32,
    pub payload: Vec<u8>,
}

/// Element parsed from an `ISGN`/`OSGN`/`ISG1`/`OSG1`/`OSG5` signature chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcSignatureElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub system_value_type: u32,
    pub component_type: u32,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
}

/// Constant buffer metadata parsed from `RDEF`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcConstantBufferDesc {
    pub name: String,
    pub buffer_type: u32,
    pub variables: u32,
    pub size_bytes: u32,
    pub flags: u32,
}

/// Resource binding metadata parsed from `RDEF`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcResourceBindingDesc {
    pub name: String,
    pub shader_input_type: u32,
    pub return_type: u32,
    pub dimension: u32,
    pub num_samples: u32,
    pub bind_point: u32,
    pub bind_count: u32,
    pub flags: u32,
}

/// Metadata extracted from a `DXIL` chunk header and LLVM bitcode magic check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilHeaderInfo {
    pub program_stage: DxbcProgramStage,
    pub sm_major: u8,
    pub sm_minor: u8,
    pub dxil_version_major: u8,
    pub dxil_version_minor: u8,
    pub bitcode_offset: u32,
    pub bitcode_size: u32,
    pub has_llvm_bitcode_magic: bool,
}

/// Library-embedded DXR subobject decoded from a DXBC `RDAT` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilRdatSubobject {
    pub name: String,
    pub kind: DxilRdatSubobjectKind,
}

/// Typed payload of a DXIL `RDAT` subobject table entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DxilRdatSubobjectKind {
    StateObjectConfig {
        flags: u32,
    },
    GlobalRootSignature {
        serialized_rts0: Vec<u8>,
    },
    LocalRootSignature {
        serialized_rts0: Vec<u8>,
    },
    SubobjectToExportsAssociation {
        subobject_to_associate: String,
        exports: Vec<String>,
    },
    RaytracingShaderConfig {
        max_payload_size_bytes: u32,
        max_attribute_size_bytes: u32,
    },
    RaytracingPipelineConfig {
        max_trace_recursion_depth: u32,
        flags: u32,
    },
    HitGroup {
        hit_group_type: u32,
        any_hit_export: Option<String>,
        closest_hit_export: Option<String>,
        intersection_export: Option<String>,
    },
}

/// Descriptor range inside a `D3D12_ROOT_DESCRIPTOR_TABLE` / `D3D12_ROOT_DESCRIPTOR_TABLE1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcDescriptorRange {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// Typed root parameter decoded from a serialized `RTS0` root signature (v1.0 or v1.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DxbcRootParameterKind {
    DescriptorTable {
        ranges: Vec<DxbcDescriptorRange>,
    },
    Constants32Bit {
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
    },
    Cbv {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
    Srv {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
    Uav {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
}

/// Root parameter entry in a serialized `RTS0` root signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcRootParameter {
    pub shader_visibility: u32,
    pub kind: DxbcRootParameterKind,
}

/// Static sampler entry in a serialized `RTS0` root signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcStaticSampler {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias_bits: u32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod_bits: u32,
    pub max_lod_bits: u32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

/// Parsed serialized D3D12 Root Signature (`RTS0` chunk or DXR `RDAT` embedded root signature).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcRootSignature {
    pub version: u32,
    pub flags: u32,
    pub parameters: Vec<DxbcRootParameter>,
    pub static_samplers: Vec<DxbcStaticSampler>,
}

/// Resource binding record decoded from a DXIL `PSV0` chunk (`PSVResourceBindInfo0`/`1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilPsv0ResourceBindInfo {
    pub res_type: u32,
    pub space: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub res_kind: u32,
    pub res_flags: u32,
}

/// Signature element decoded from a DXIL `PSV0` chunk (`PSVSignatureElement0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilPsv0SignatureElement {
    pub semantic_name: String,
    pub semantic_indexes: Vec<u32>,
    pub rows: u8,
    pub start_row: u8,
    pub cols_and_start: u8,
    pub semantic_kind: u8,
    pub component_type: u8,
    pub interpolation_mode: u8,
    pub dynamic_mask_and_stream: u8,
}

/// Pipeline State Validation metadata decoded from a DXIL `PSV0` chunk (v0/v1/v2/v3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilPsv0Info {
    pub runtime_info_size: u32,
    pub stage_info_words: [u32; 4],
    pub min_wave_lane_count: u32,
    pub max_wave_lane_count: u32,
    pub shader_stage: Option<u8>,
    pub uses_view_id: bool,
    pub sig_input_elements: u8,
    pub sig_output_elements: u8,
    pub sig_patch_const_or_prim_elements: u8,
    pub sig_input_vectors: u8,
    pub sig_output_vectors: [u8; 4],
    pub num_threads: Option<[u32; 3]>,
    pub entry_function_name: Option<String>,
    pub resources: Vec<DxilPsv0ResourceBindInfo>,
    pub input_elements: Vec<DxilPsv0SignatureElement>,
    pub output_elements: Vec<DxilPsv0SignatureElement>,
    pub patch_const_or_prim_elements: Vec<DxilPsv0SignatureElement>,
}

/// Parsed `DXBC` shader container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcContainer {
    pub md5_digest: [u8; 16],
    pub version_major: u16,
    pub version_minor: u16,
    pub total_size: u32,
    pub chunks: Vec<DxbcChunk>,
    pub input_signature: Vec<DxbcSignatureElement>,
    pub output_signature: Vec<DxbcSignatureElement>,
    pub patch_constant_signature: Vec<DxbcSignatureElement>,
    pub constant_buffers: Vec<DxbcConstantBufferDesc>,
    pub resource_bindings: Vec<DxbcResourceBindingDesc>,
    pub creator: Option<String>,
    pub dxil_info: Option<DxilHeaderInfo>,
    pub sm5_program: Option<Sm5Program>,
}

/// Decoded SM4/SM5 register file kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sm5RegType {
    Temp,
    Input,
    Output,
    IndexableTemp,
    Immediate32,
    Sampler,
    Resource,
    ConstantBuffer,
    ImmediateConstantBuffer,
    InputPrimitiveId,
    OutputDepth,
    OutputDepthGreaterEqual,
    OutputDepthLessEqual,
    OutputCoverageMask,
    InputCoverageMask,
    OutputStencilRef,
    Null,
    Rasterizer,
    OutputControlPointId,
    InputForkInstanceId,
    InputJoinInstanceId,
    InputControlPoint,
    OutputControlPoint,
    InputPatchConstant,
    InputDomainPoint,
    UnorderedAccessView,
    ThreadGroupSharedMemory,
    ThreadId,
    ThreadGroupId,
    ThreadIdInGroup,
    ThreadIdInGroupFlattened,
    GsInstanceId,
    Other(u8),
}

impl Sm5RegType {
    const fn from_raw(raw: u8) -> Self {
        match raw {
            REG_TEMP => Self::Temp,
            REG_INPUT => Self::Input,
            REG_OUTPUT => Self::Output,
            REG_INDEXABLE_TEMP => Self::IndexableTemp,
            REG_IMMEDIATE32 => Self::Immediate32,
            REG_SAMPLER => Self::Sampler,
            REG_RESOURCE => Self::Resource,
            REG_CONSTANT_BUFFER => Self::ConstantBuffer,
            REG_IMMEDIATE_CONSTANT_BUFFER => Self::ImmediateConstantBuffer,
            REG_INPUT_PRIMITIVE_ID => Self::InputPrimitiveId,
            REG_OUTPUT_DEPTH => Self::OutputDepth,
            REG_OUTPUT_DEPTH_GE => Self::OutputDepthGreaterEqual,
            REG_OUTPUT_DEPTH_LE => Self::OutputDepthLessEqual,
            REG_OUTPUT_COVERAGE_MASK => Self::OutputCoverageMask,
            REG_INPUT_COVERAGE_MASK => Self::InputCoverageMask,
            REG_OUTPUT_STENCIL_REF => Self::OutputStencilRef,
            REG_NULL => Self::Null,
            REG_RASTERIZER => Self::Rasterizer,
            REG_OUTPUT_CONTROL_POINT_ID => Self::OutputControlPointId,
            REG_INPUT_FORK_INSTANCE_ID => Self::InputForkInstanceId,
            REG_INPUT_JOIN_INSTANCE_ID => Self::InputJoinInstanceId,
            REG_INPUT_CONTROL_POINT => Self::InputControlPoint,
            REG_OUTPUT_CONTROL_POINT => Self::OutputControlPoint,
            REG_INPUT_PATCH_CONSTANT => Self::InputPatchConstant,
            REG_INPUT_DOMAIN_POINT => Self::InputDomainPoint,
            REG_UNORDERED_ACCESS_VIEW => Self::UnorderedAccessView,
            REG_TGSM => Self::ThreadGroupSharedMemory,
            REG_THREAD_ID => Self::ThreadId,
            REG_THREAD_GROUP_ID => Self::ThreadGroupId,
            REG_THREAD_ID_IN_GROUP => Self::ThreadIdInGroup,
            REG_THREAD_ID_IN_GROUP_FLATTENED => Self::ThreadIdInGroupFlattened,
            REG_INPUT_GS_INSTANCE_ID => Self::GsInstanceId,
            other => Self::Other(other),
        }
    }
}

/// Source or destination operand decoded from a SM4/SM5 instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm5Operand {
    pub reg_type: Sm5RegType,
    pub num_components: u8,
    pub write_mask: u8,
    pub swizzle: [u8; 4],
    pub indices: Vec<u32>,
    pub imm32: [u32; 4],
    pub negate: bool,
    pub abs: bool,
    pub rel_index: Option<Box<Sm5Operand>>,
    pub rel_index_dim: Option<u8>,
}

/// Decoded SM4/SM5 opcode kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sm5Opcode {
    DclGlobalFlags,
    DclConstantBuffer,
    DclResource,
    DclResourceRaw,
    DclResourceStructured,
    DclUavTyped,
    DclUavRaw,
    DclUavStructured,
    DclTgsmRaw,
    DclTgsmStructured,
    DclSampler,
    DclInput,
    DclInputSgv,
    DclInputSiv,
    DclInputPs,
    DclInputPsSgv,
    DclInputPsSiv,
    DclOutput,
    DclOutputSgv,
    DclOutputSiv,
    DclTemps,
    DclIndexableTemp,
    DclIndexRange,
    DclThreadGroup,
    DclGsInputPrimitive,
    DclOutputTopology,
    DclMaxOutputVertexCount,
    DclGsInstanceCount,
    DclInputControlPointCount,
    DclOutputControlPointCount,
    DclTessellatorDomain,
    DclTessellatorPartitioning,
    DclTessellatorOutputPrimitive,
    DclHsMaxTessfactor,
    DclHsForkPhaseInstanceCount,
    DclHsJoinPhaseInstanceCount,
    HsDecls,
    HsControlPointPhase,
    HsForkPhase,
    HsJoinPhase,
    EmitThenCut,
    DclStream,
    Emit,
    Cut,
    EmitStream,
    CutStream,
    EmitThenCutStream,
    Break,
    Breakc,
    Case,
    Continue,
    Continuec,
    Default,
    Discard,
    Else,
    Endif,
    Endloop,
    Endswitch,
    If,
    Loop,
    Switch,
    CustomData,
    Nop,
    Sync,
    Mov,
    Movc,
    Add,
    Mul,
    Mad,
    Div,
    Dp2,
    Dp3,
    Dp4,
    Min,
    Max,
    Exp,
    Log,
    Sqrt,
    Rsq,
    Rcp,
    F32tof16,
    F16tof32,
    Uaddc,
    Usubb,
    Frc,
    Sincos,
    RoundNe,
    RoundNi,
    RoundPi,
    RoundZ,
    Eq,
    Ne,
    Ge,
    Lt,
    Ftoi,
    Ftou,
    Itof,
    Utof,
    Iadd,
    Imad,
    Imul,
    Imin,
    Imax,
    Ieq,
    Ine,
    Ige,
    Ilt,
    Ineg,
    Ishl,
    Ishr,
    Ushr,
    Umul,
    Umad,
    Umin,
    Umax,
    Udiv,
    Ult,
    Uge,
    And,
    Or,
    Xor,
    Not,
    Countbits,
    Bfrev,
    FirstbitHi,
    FirstbitLo,
    FirstbitShi,
    Ubfe,
    Ibfe,
    Bfi,
    Sample,
    SampleC,
    SampleCLz,
    SampleL,
    SampleD,
    SampleB,
    Gather4,
    Gather4C,
    Gather4Po,
    Gather4PoC,
    SamplePos,
    SampleInfo,
    Lod,
    Resinfo,
    Bufinfo,
    Ld,
    LdMs,
    LdUavTyped,
    StoreUavTyped,
    LdRaw,
    StoreRaw,
    DerivRtx,
    DerivRty,
    DerivRtxCoarse,
    DerivRtxFine,
    DerivRtyCoarse,
    DerivRtyFine,
    EvalSnapped,
    EvalSampleIndex,
    EvalCentroid,
    LdStructured,
    StoreStructured,
    AtomicAnd,
    AtomicOr,
    AtomicXor,
    AtomicCmpStore,
    AtomicIadd,
    AtomicImax,
    AtomicImin,
    AtomicUmax,
    AtomicUmin,
    ImmAtomicAlloc,
    ImmAtomicConsume,
    ImmAtomicIadd,
    ImmAtomicAnd,
    ImmAtomicOr,
    ImmAtomicXor,
    ImmAtomicExch,
    ImmAtomicCmpExch,
    ImmAtomicImax,
    ImmAtomicImin,
    ImmAtomicUmax,
    ImmAtomicUmin,
    WaveGetLaneCount,
    WaveGetLaneIndex,
    WaveIsFirstLane,
    WaveActiveAllTrue,
    WaveActiveAnyTrue,
    WaveActiveBallot,
    WaveActiveIsum,
    WaveActiveFsum,
    WaveActiveImul,
    WaveActiveFmul,
    WaveActiveSmin,
    WaveActiveUmin,
    WaveActiveFmin,
    WaveActiveSmax,
    WaveActiveUmax,
    WaveActiveFmax,
    WaveActiveAnd,
    WaveActiveOr,
    WaveActiveXor,
    WavePrefixIsum,
    WavePrefixFsum,
    WavePrefixCountBits,
    WaveReadLaneAt,
    WaveReadLaneFirst,
    QuadReadAcrossX,
    QuadReadAcrossY,
    QuadReadAcrossDiag,
    QuadReadLaneAt,
    WaveActiveAllEqual,
    WaveActiveCountBits,
    WavePrefixImul,
    WavePrefixFmul,
    WaveMultiPrefixIsum,
    WaveMultiPrefixFsum,
    WaveMultiPrefixImul,
    WaveMultiPrefixFmul,
    WaveMultiPrefixAnd,
    WaveMultiPrefixOr,
    WaveMultiPrefixXor,
    WaveMultiPrefixCountBits,
    WaveMultiPrefixI64sum,
    WaveMultiPrefixDsum,
    WaveMultiPrefixI64mul,
    WaveMultiPrefixDmul,
    WaveMultiPrefixI64and,
    WaveMultiPrefixI64or,
    WaveMultiPrefixI64xor,
    WaveActiveI64sum,
    WaveActiveDsum,
    WaveActiveI64mul,
    WaveActiveDmul,
    WaveActiveI64smin,
    WaveActiveU64min,
    WaveActiveDmin,
    WaveActiveI64smax,
    WaveActiveU64max,
    WaveActiveDmax,
    WaveActiveI64and,
    WaveActiveI64or,
    WaveActiveI64xor,
    WavePrefixI64sum,
    WavePrefixDsum,
    WavePrefixI64mul,
    WavePrefixDmul,
    WaveReadLaneAt64,
    WaveReadLaneAtF64,
    WaveReadLaneFirst64,
    WaveReadLaneFirstF64,
    WaveActiveI16sum,
    WaveActiveF16sum,
    WaveActiveI16mul,
    WaveActiveF16mul,
    WaveActiveI16smin,
    WaveActiveU16min,
    WaveActiveF16min,
    WaveActiveI16smax,
    WaveActiveU16max,
    WaveActiveF16max,
    WaveActiveI16and,
    WaveActiveI16or,
    WaveActiveI16xor,
    WavePrefixI16sum,
    WavePrefixF16sum,
    WavePrefixI16mul,
    WavePrefixF16mul,
    WaveReadLaneAtI16,
    WaveReadLaneAtU16,
    WaveReadLaneAtF16,
    WaveReadLaneFirstI16,
    WaveReadLaneFirstU16,
    WaveReadLaneFirstF16,
    WaveMatch,
    QuadReadAcrossX64,
    QuadReadAcrossXF64,
    QuadReadAcrossY64,
    QuadReadAcrossYF64,
    QuadReadAcrossDiag64,
    QuadReadAcrossDiagF64,
    QuadReadLaneAt64,
    QuadReadLaneAtF64,
    QuadReadAcrossXI16,
    QuadReadAcrossXU16,
    QuadReadAcrossXF16,
    QuadReadAcrossYI16,
    QuadReadAcrossYU16,
    QuadReadAcrossYF16,
    QuadReadAcrossDiagI16,
    QuadReadAcrossDiagU16,
    QuadReadAcrossDiagF16,
    QuadReadLaneAtI16,
    QuadReadLaneAtU16,
    QuadReadLaneAtF16,
    F32ToF64,
    F64ToF32,
    F64ToI32,
    F64ToU32,
    I32ToF64,
    U32ToF64,
    F64ToI64,
    F64ToU64,
    I64ToF64,
    U64ToF64,
    F32ToI64,
    F32ToU64,
    I64ToF32,
    U64ToF32,
    F64NeZero,
    Dadd,
    Dsub,
    Dmul,
    Ddiv,
    Drem,
    Dneg,
    Deq,
    Dne,
    Dlt,
    Dle,
    Dge,
    Dgt,
    Dfma,
    Dmin,
    Dmax,
    Dabs,
    Drcp,
    Dsqrt,
    Dfloor,
    Dceil,
    Dtrunc,
    Dfrac,
    RayQueryTraceRayInline,
    RayQueryProceed,
    RayQueryAbort,
    RayQueryCommitNonOpaqueTriangleHit,
    RayQueryCommittedStatus,
    RayQueryCommittedRayT,
    RayQueryCommittedTriangleBarycentrics,
    RayQueryCommittedInstanceId,
    RayQueryCommittedPrimitiveIndex,
    RayQueryCommittedGeometryIndex,
    RayQueryCandidateType,
    RayQueryCandidateTriangleRayT,
    CheckAccessFullyMapped,
    SparseSample,
    SparseSampleL,
    SparseSampleB,
    SparseSampleD,
    SparseSampleC,
    SparseSampleCLz,
    SparseLd,
    SparseGather4,
    SparseGather4C,
    SparseGather4Po,
    SparseGather4PoC,
    Gather4ConstOffsets,
    Gather4ConstOffsetsC,
    SparseGather4ConstOffsets,
    SparseGather4ConstOffsetsC,
    Atomic64Iadd,
    Atomic64And,
    Atomic64Or,
    Atomic64Xor,
    Atomic64Imin,
    Atomic64Umin,
    Atomic64Imax,
    Atomic64Umax,
    Atomic64CmpStore,
    ImmAtomic64Iadd,
    ImmAtomic64And,
    ImmAtomic64Or,
    ImmAtomic64Xor,
    ImmAtomic64Exch,
    ImmAtomic64CmpExch,
    ImmAtomic64Imin,
    ImmAtomic64Umin,
    ImmAtomic64Imax,
    ImmAtomic64Umax,
    Ret,
    Retc,
    Unknown(u16),
}

/// Kind of descriptor binding required in Set 0 of the lowered SPIR-V module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DxbcBindingKind {
    ConstantBuffer,
    TextureSrv,
    StructuredSrv,
    Sampler,
    StructuredUav,
    /// SM 6.6 dynamic `ResourceDescriptorHeap[]` unbounded sampled-texture array (`OpTypeRuntimeArray`).
    BindlessTextureArray,
    /// SM 6.6 dynamic `ResourceDescriptorHeap[]` unbounded storage-buffer array (`OpTypeRuntimeArray`).
    BindlessStorageBufferArray,
    /// SM 6.6 dynamic `SamplerDescriptorHeap[]` unbounded sampler array (`OpTypeRuntimeArray`).
    BindlessSamplerArray,
    /// Dynamic descriptor-table `Texture2D[]` array at `t#` (`OpTypeRuntimeArray`).
    TextureSrvArray,
    /// Hidden 32-bit atomic counter buffer associated with an `AppendStructuredBuffer`/`ConsumeStructuredBuffer` UAV (`u#`).
    UavCounter,
    /// Unordered-access storage image (`RWTexture1D/2D/3D/Array<T>` at `u#`).
    StorageImage,
    /// Top-level ray tracing acceleration structure (`RaytracingAccelerationStructure` at `t#`).
    AccelerationStructure,
    /// Typed read-only buffer SRV (`Buffer<T>` at `t#`, Vulkan `UNIFORM_TEXEL_BUFFER`).
    TexelBufferSrv,
    /// Typed read-write buffer UAV (`RWBuffer<T>` at `u#`, Vulkan `STORAGE_TEXEL_BUFFER`).
    TexelBufferUav,
}

/// Single Set 0 SPIR-V binding entry extracted from a DXBC shader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcSpirvBinding {
    pub kind: DxbcBindingKind,
    pub register: u32,
    pub space: u32,
    pub spirv_binding: u32,
    pub vec4_count_or_stride: u32,
}

/// Single decoded SM4/SM5 instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm5Instruction {
    pub opcode: Sm5Opcode,
    pub saturate: bool,
    pub raw_words: Vec<u32>,
    pub operands: Vec<Sm5Operand>,
    pub scalar_args: Vec<u32>,
}

impl Sm5Instruction {
    /// Returns the trailing optional scalar float `min_lod` clamp operand when signaled
    /// by `SM5_SAMPLE_CTRL_MIN_LOD` on `sample*`/`sparse_sample*` instructions.
    pub(crate) fn sample_min_lod_operand(&self, base_operands: usize) -> Option<&Sm5Operand> {
        let tok = self.raw_words.first().copied().unwrap_or(0);
        if (tok & SM5_SAMPLE_CTRL_MIN_LOD) != 0 {
            self.operands.get(base_operands)
        } else {
            None
        }
    }
}

/// Decoded `SHEX`/`SHDR` Shader Model 4.0/5.0/5.1 program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm5Program {
    pub stage: DxbcProgramStage,
    pub sm_major: u8,
    pub sm_minor: u8,
    pub dword_count: u32,
    pub instructions: Vec<Sm5Instruction>,
}

/// Compiled DXBC -> SPIR-V 1.5 artifact + lowering diagnostics.
#[derive(Debug, Clone)]
pub struct CompiledDxbcShader {
    pub name: String,
    pub stage: ShaderStage,
    pub wave_target: WaveTarget,
    pub decoded_instruction_count: usize,
    pub lowered_ir_ops: usize,
    pub has_dxil: bool,
    pub bindings: Vec<DxbcSpirvBinding>,
    pub workgroup_size: [u32; 3],
    pub input_signature: Vec<DxbcSignatureElement>,
    pub output_signature: Vec<DxbcSignatureElement>,
    pub spirv: SpirvCompileResult,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, AlError> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| AlError::parse("shader::dxbc", "u16 offset overflow in DXBC container"))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| AlError::parse("shader::dxbc", "truncated u16 in DXBC container"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, AlError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| AlError::parse("shader::dxbc", "u32 offset overflow in DXBC container"))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| AlError::parse("shader::dxbc", "truncated u32 in DXBC container"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

const MAX_DXBC_C_STRING_BYTES: usize = 4096;

fn read_c_str(bytes: &[u8], off: usize) -> Result<String, AlError> {
    if off >= bytes.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "DXBC string offset {off} exceeds chunk length {}",
                bytes.len()
            ),
        ));
    }
    let tail = &bytes[off..];
    let search_cap = tail.len().min(MAX_DXBC_C_STRING_BYTES + 1);
    let window = &tail[..search_cap];
    let nul = window.iter().position(|&b| b == 0).ok_or_else(|| {
        if tail.len() > MAX_DXBC_C_STRING_BYTES {
            AlError::parse(
                "shader::dxbc",
                format!("DXBC string exceeds maximum length of {MAX_DXBC_C_STRING_BYTES} bytes"),
            )
        } else {
            AlError::parse("shader::dxbc", "unterminated string in DXBC chunk")
        }
    })?;
    if nul > MAX_DXBC_C_STRING_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("DXBC string exceeds maximum length of {MAX_DXBC_C_STRING_BYTES} bytes"),
        ));
    }
    Ok(String::from_utf8_lossy(&window[..nul]).into_owned())
}

fn non_empty_c_str(bytes: &[u8], off: usize) -> Result<Option<String>, AlError> {
    if bytes.is_empty() {
        return Ok(None);
    }
    let s = read_c_str(bytes, off)?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s))
    }
}

/// Parses DXIL `RDAT` (Runtime Data) library subobjects from a `DXBC` container.
///
/// Returns `Ok(Vec::new())` when the container has no `RDAT` chunk or no subobject table.
pub fn parse_dxil_rdat_subobjects(dxbc_bytes: &[u8]) -> Result<Vec<DxilRdatSubobject>, AlError> {
    let container = parse_dxbc_container(dxbc_bytes)?;
    let Some(rdat_chunk) = container.chunks.iter().find(|c| &c.fourcc == b"RDAT") else {
        return Ok(Vec::new());
    };
    parse_rdat_subobjects_payload(&rdat_chunk.payload)
}

/// Parses DXIL `RDAT` subobjects directly from an `RDAT` chunk payload.
// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/DxilContainer/DxilRuntimeReflection.h
pub fn parse_rdat_subobjects_payload(payload: &[u8]) -> Result<Vec<DxilRdatSubobject>, AlError> {
    if payload.len() > MAX_CONTAINER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "DXIL RDAT chunk exceeds 16 MiB cap ({} bytes)",
                payload.len()
            ),
        ));
    }
    if payload.len() < 8 {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL RDAT chunk shorter than 8-byte header",
        ));
    }
    let version = read_u32_le(payload, 0)?;
    if version < 0x10 {
        return Ok(Vec::new());
    }
    let part_count = read_u32_le(payload, 4)? as usize;
    if part_count > 64 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("DXIL RDAT part_count {part_count} exceeds limit"),
        ));
    }
    let table_end = 8usize
        .checked_add(
            part_count
                .checked_mul(4)
                .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL RDAT part table overflow"))?,
        )
        .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL RDAT header overflow"))?;
    if table_end > payload.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL RDAT part offset table exceeds chunk bounds",
        ));
    }

    let mut string_buf: &[u8] = &[];
    let mut index_arrays: Vec<u32> = Vec::new();
    let mut saw_index_arrays = false;
    let mut raw_bytes: &[u8] = &[];
    let mut subobject_table: Option<&[u8]> = None;

    for idx in 0..part_count {
        let part_off = read_u32_le(payload, 8 + idx * 4)? as usize;
        if part_off < table_end || part_off.saturating_add(8) > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("DXIL RDAT part[{idx}] header at 0x{part_off:x} out of bounds"),
            ));
        }
        let part_type = read_u32_le(payload, part_off)?;
        let part_size = read_u32_le(payload, part_off + 4)? as usize;
        let data_start = part_off + 8;
        let data_end = data_start
            .checked_add(part_size)
            .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL RDAT part size overflow"))?;
        if data_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("DXIL RDAT part[{idx}] payload exceeds chunk bounds"),
            ));
        }
        let part_data = &payload[data_start..data_end];
        match part_type {
            1 => string_buf = part_data, // RuntimeDataPartType::StringBuffer
            2 => {
                // RuntimeDataPartType::IndexArrays
                if saw_index_arrays {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "duplicate DXIL RDAT IndexArrays part",
                    ));
                }
                saw_index_arrays = true;
                let u32_count = part_data.len() / 4;
                index_arrays.reserve(u32_count);
                for wi in 0..u32_count {
                    index_arrays.push(read_u32_le(part_data, wi * 4)?);
                }
            }
            5 => raw_bytes = part_data, // RuntimeDataPartType::RawBytes
            6 => subobject_table = Some(part_data), // RuntimeDataPartType::SubobjectTable
            _ => {}
        }
    }

    let Some(table) = subobject_table else {
        return Ok(Vec::new());
    };
    if table.len() < 8 {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL RDAT SubobjectTable shorter than 8-byte table header",
        ));
    }
    let record_count = read_u32_le(table, 0)? as usize;
    let record_stride = read_u32_le(table, 4)? as usize;
    if record_count == 0 {
        return Ok(Vec::new());
    }
    if record_count > MAX_RDAT_RECORDS {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("DXIL RDAT SubobjectTable record_count {record_count} exceeds limit"),
        ));
    }
    if record_stride < 24 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("DXIL RDAT SubobjectTable stride {record_stride} < 24"),
        ));
    }
    let needed = 8usize
        .checked_add(record_count.checked_mul(record_stride).ok_or_else(|| {
            AlError::parse("shader::dxbc", "DXIL RDAT SubobjectTable size overflow")
        })?)
        .ok_or_else(|| {
            AlError::parse("shader::dxbc", "DXIL RDAT SubobjectTable offset overflow")
        })?;
    if needed > table.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL RDAT SubobjectTable extends past part bounds",
        ));
    }

    let mut out = Vec::with_capacity(record_count);
    let mut decoded_bytes = 0usize;
    let mut total_exports = 0usize;
    for ri in 0..record_count {
        let rec = 8 + ri * record_stride;
        let kind_raw = read_u32_le(table, rec)?;
        let name_off = read_u32_le(table, rec + 4)? as usize;
        let name = read_c_str(string_buf, name_off)?;
        decoded_bytes = decoded_bytes.saturating_add(name.len());
        if decoded_bytes > MAX_RDAT_DECODED_BYTES {
            return Err(AlError::parse(
                "shader::dxbc",
                "DXIL RDAT decoded payload exceeds memory safety limit",
            ));
        }
        let w0 = read_u32_le(table, rec + 8)?;
        let w1 = read_u32_le(table, rec + 12)?;
        let w2 = read_u32_le(table, rec + 16)?;
        let w3 = read_u32_le(table, rec + 20)?;
        let kind = match kind_raw {
            0 => DxilRdatSubobjectKind::StateObjectConfig { flags: w0 },
            1 | 2 => {
                let raw_off = w0 as usize;
                let raw_sz = w1 as usize;
                let raw_end = raw_off.checked_add(raw_sz).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "DXIL RDAT root signature range overflow")
                })?;
                let slice = raw_bytes.get(raw_off..raw_end).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("DXIL RDAT root signature [{raw_off}..{raw_end}] out of RawBytes"),
                    )
                })?;
                decoded_bytes = decoded_bytes.saturating_add(slice.len());
                if decoded_bytes > MAX_RDAT_DECODED_BYTES {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "DXIL RDAT decoded payload exceeds memory safety limit",
                    ));
                }
                if kind_raw == 1 {
                    DxilRdatSubobjectKind::GlobalRootSignature {
                        serialized_rts0: slice.to_vec(),
                    }
                } else {
                    DxilRdatSubobjectKind::LocalRootSignature {
                        serialized_rts0: slice.to_vec(),
                    }
                }
            }
            7 | 8 => {
                let target_name = read_c_str(string_buf, w0 as usize)?;
                decoded_bytes = decoded_bytes.saturating_add(target_name.len());
                if decoded_bytes > MAX_RDAT_DECODED_BYTES {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "DXIL RDAT decoded payload exceeds memory safety limit",
                    ));
                }
                let mut exports = Vec::new();
                let idx_pos = w1 as usize;
                if let Some(&exp_count) = index_arrays.get(idx_pos) {
                    let count = exp_count as usize;
                    let start = idx_pos.checked_add(1).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "DXIL RDAT IndexArrays offset overflow")
                    })?;
                    let avail = index_arrays.get(start..).unwrap_or(&[]);
                    if count > avail.len() {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "DXIL RDAT SubobjectToExportsAssociation export list exceeds IndexArrays",
                        ));
                    }
                    total_exports = total_exports.saturating_add(count);
                    if total_exports > MAX_RDAT_EXPORTS {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "DXIL RDAT export count exceeds safety limit",
                        ));
                    }
                    for &str_off in &avail[..count] {
                        if let Some(exp_name) = non_empty_c_str(string_buf, str_off as usize)? {
                            decoded_bytes = decoded_bytes.saturating_add(exp_name.len());
                            if decoded_bytes > MAX_RDAT_DECODED_BYTES {
                                return Err(AlError::parse(
                                    "shader::dxbc",
                                    "DXIL RDAT decoded payload exceeds memory safety limit",
                                ));
                            }
                            exports.push(exp_name);
                        }
                    }
                } else if w1 != 0 {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "DXIL RDAT SubobjectToExportsAssociation index offset out of bounds",
                    ));
                }
                DxilRdatSubobjectKind::SubobjectToExportsAssociation {
                    subobject_to_associate: target_name,
                    exports,
                }
            }
            9 => DxilRdatSubobjectKind::RaytracingShaderConfig {
                max_payload_size_bytes: w0,
                max_attribute_size_bytes: w1,
            },
            10 | 12 => DxilRdatSubobjectKind::RaytracingPipelineConfig {
                max_trace_recursion_depth: w0.max(1),
                flags: if kind_raw == 12 { w1 } else { 0 },
            },
            11 => {
                let any_hit_export = non_empty_c_str(string_buf, w1 as usize)?;
                let closest_hit_export = non_empty_c_str(string_buf, w2 as usize)?;
                let intersection_export = non_empty_c_str(string_buf, w3 as usize)?;
                for s in [&any_hit_export, &closest_hit_export, &intersection_export]
                    .into_iter()
                    .flatten()
                {
                    decoded_bytes = decoded_bytes.saturating_add(s.len());
                    if decoded_bytes > MAX_RDAT_DECODED_BYTES {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "DXIL RDAT decoded payload exceeds memory safety limit",
                        ));
                    }
                }
                DxilRdatSubobjectKind::HitGroup {
                    hit_group_type: w0,
                    any_hit_export,
                    closest_hit_export,
                    intersection_export,
                }
            }
            _ => continue,
        };
        out.push(DxilRdatSubobject { name, kind });
    }
    Ok(out)
}

/// Parses a serialized D3D12 Root Signature (`RTS0` chunk or DXR `RDAT` embedded root signature)
/// supporting both `D3D_ROOT_SIGNATURE_VERSION_1_0` (1) and `D3D_ROOT_SIGNATURE_VERSION_1_1` (2).
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d12/root-signature-versions
pub fn parse_rts0_payload(payload: &[u8]) -> Result<DxbcRootSignature, AlError> {
    if payload.len() > MAX_CONTAINER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("RTS0 payload exceeds 16 MiB cap ({} bytes)", payload.len()),
        ));
    }
    if payload.len() < 24 {
        return Err(AlError::parse(
            "shader::dxbc",
            "RTS0 payload shorter than 24-byte header",
        ));
    }
    let version = read_u32_le(payload, 0)?;
    if version != 1 && version != 2 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("unsupported RTS0 root signature version {version}"),
        ));
    }
    let num_parameters = read_u32_le(payload, 4)? as usize;
    let params_off = read_u32_le(payload, 8)? as usize;
    let num_static_samplers = read_u32_le(payload, 12)? as usize;
    let samplers_off = read_u32_le(payload, 16)? as usize;
    let flags = read_u32_le(payload, 20)?;

    if num_parameters > MAX_ROOT_SIGNATURE_PARAMS {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("RTS0 parameter count {num_parameters} exceeds limit"),
        ));
    }
    if num_static_samplers > MAX_ROOT_SIGNATURE_SAMPLERS {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("RTS0 static sampler count {num_static_samplers} exceeds limit"),
        ));
    }

    let mut parameters = Vec::with_capacity(num_parameters);
    if num_parameters > 0 {
        let params_end = num_parameters
            .checked_mul(12)
            .and_then(|v| params_off.checked_add(v))
            .ok_or_else(|| AlError::parse("shader::dxbc", "RTS0 parameter table overflow"))?;
        if params_off < 24 || params_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "RTS0 parameter table exceeds payload bounds",
            ));
        }
        let mut total_ranges = 0usize;
        for idx in 0..num_parameters {
            let base = params_off + idx * 12;
            let param_type = read_u32_le(payload, base)?;
            let shader_visibility = read_u32_le(payload, base + 4)?;
            if shader_visibility > 7 {
                return Err(AlError::parse(
                    "shader::dxbc",
                    format!("RTS0 parameter[{idx}] invalid shader visibility {shader_visibility}"),
                ));
            }
            let data_off = read_u32_le(payload, base + 8)? as usize;
            if data_off < 24 || data_off > payload.len() {
                return Err(AlError::parse(
                    "shader::dxbc",
                    format!("RTS0 parameter[{idx}] payload offset {data_off} out of bounds"),
                ));
            }
            let kind = match param_type {
                0 => {
                    let hdr_end = data_off.checked_add(8).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "RTS0 table offset overflow")
                    })?;
                    if hdr_end > payload.len() {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "RTS0 descriptor table header exceeds payload bounds",
                        ));
                    }
                    let num_ranges = read_u32_le(payload, data_off)? as usize;
                    let ranges_off = read_u32_le(payload, data_off + 4)? as usize;
                    total_ranges = total_ranges.saturating_add(num_ranges);
                    if total_ranges > MAX_ROOT_SIGNATURE_RANGES {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "RTS0 cumulative descriptor range count exceeds limit",
                        ));
                    }
                    let range_stride = if version == 2 { 24 } else { 20 };
                    let mut ranges = Vec::with_capacity(num_ranges);
                    if num_ranges > 0 {
                        let ranges_end = num_ranges
                            .checked_mul(range_stride)
                            .and_then(|v| ranges_off.checked_add(v))
                            .ok_or_else(|| {
                                AlError::parse(
                                    "shader::dxbc",
                                    "RTS0 descriptor range table overflow",
                                )
                            })?;
                        if ranges_off < 24 || ranges_end > payload.len() {
                            return Err(AlError::parse(
                                "shader::dxbc",
                                "RTS0 descriptor range table exceeds payload bounds",
                            ));
                        }
                        for r_idx in 0..num_ranges {
                            let rb = ranges_off + r_idx * range_stride;
                            let range_type = read_u32_le(payload, rb)?;
                            if range_type > 3 {
                                return Err(AlError::parse(
                                    "shader::dxbc",
                                    format!("RTS0 invalid descriptor range type {range_type}"),
                                ));
                            }
                            let num_descriptors = read_u32_le(payload, rb + 4)?;
                            let base_shader_register = read_u32_le(payload, rb + 8)?;
                            let register_space = read_u32_le(payload, rb + 12)?;
                            let (r_flags, offset_in_table) = if version == 2 {
                                (
                                    read_u32_le(payload, rb + 16)?,
                                    read_u32_le(payload, rb + 20)?,
                                )
                            } else {
                                (0, read_u32_le(payload, rb + 16)?)
                            };
                            ranges.push(DxbcDescriptorRange {
                                range_type,
                                num_descriptors,
                                base_shader_register,
                                register_space,
                                flags: r_flags,
                                offset_in_descriptors_from_table_start: offset_in_table,
                            });
                        }
                    }
                    DxbcRootParameterKind::DescriptorTable { ranges }
                }
                1 => {
                    let end = data_off.checked_add(12).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "RTS0 constants offset overflow")
                    })?;
                    if end > payload.len() {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "RTS0 32-bit constants payload exceeds bounds",
                        ));
                    }
                    DxbcRootParameterKind::Constants32Bit {
                        shader_register: read_u32_le(payload, data_off)?,
                        register_space: read_u32_le(payload, data_off + 4)?,
                        num_32bit_values: read_u32_le(payload, data_off + 8)?,
                    }
                }
                2..=4 => {
                    let desc_size = if version == 2 { 12 } else { 8 };
                    let end = data_off.checked_add(desc_size).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "RTS0 root descriptor offset overflow")
                    })?;
                    if end > payload.len() {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "RTS0 root descriptor payload exceeds bounds",
                        ));
                    }
                    let shader_register = read_u32_le(payload, data_off)?;
                    let register_space = read_u32_le(payload, data_off + 4)?;
                    let d_flags = if version == 2 {
                        read_u32_le(payload, data_off + 8)?
                    } else {
                        0
                    };
                    match param_type {
                        2 => DxbcRootParameterKind::Cbv {
                            shader_register,
                            register_space,
                            flags: d_flags,
                        },
                        3 => DxbcRootParameterKind::Srv {
                            shader_register,
                            register_space,
                            flags: d_flags,
                        },
                        _ => DxbcRootParameterKind::Uav {
                            shader_register,
                            register_space,
                            flags: d_flags,
                        },
                    }
                }
                _ => {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        format!("unknown RTS0 root parameter type {param_type}"),
                    ));
                }
            };
            parameters.push(DxbcRootParameter {
                shader_visibility,
                kind,
            });
        }
    }

    let mut static_samplers = Vec::with_capacity(num_static_samplers);
    if num_static_samplers > 0 {
        let samplers_end = num_static_samplers
            .checked_mul(52)
            .and_then(|v| samplers_off.checked_add(v))
            .ok_or_else(|| AlError::parse("shader::dxbc", "RTS0 static sampler table overflow"))?;
        if samplers_off < 24 || samplers_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "RTS0 static sampler table exceeds payload bounds",
            ));
        }
        for idx in 0..num_static_samplers {
            let sb = samplers_off + idx * 52;
            let shader_visibility = read_u32_le(payload, sb + 48)?;
            if shader_visibility > 7 {
                return Err(AlError::parse(
                    "shader::dxbc",
                    format!("RTS0 static sampler[{idx}] invalid visibility {shader_visibility}"),
                ));
            }
            static_samplers.push(DxbcStaticSampler {
                filter: read_u32_le(payload, sb)?,
                address_u: read_u32_le(payload, sb + 4)?,
                address_v: read_u32_le(payload, sb + 8)?,
                address_w: read_u32_le(payload, sb + 12)?,
                mip_lod_bias_bits: read_u32_le(payload, sb + 16)?,
                max_anisotropy: read_u32_le(payload, sb + 20)?,
                comparison_func: read_u32_le(payload, sb + 24)?,
                border_color: read_u32_le(payload, sb + 28)?,
                min_lod_bits: read_u32_le(payload, sb + 32)?,
                max_lod_bits: read_u32_le(payload, sb + 36)?,
                shader_register: read_u32_le(payload, sb + 40)?,
                register_space: read_u32_le(payload, sb + 44)?,
                shader_visibility,
            });
        }
    }

    Ok(DxbcRootSignature {
        version,
        flags,
        parameters,
        static_samplers,
    })
}

/// Extracts and parses an embedded `RTS0` root signature chunk from a `DXBC` container, if present.
pub fn parse_dxbc_root_signature(dxbc_bytes: &[u8]) -> Result<Option<DxbcRootSignature>, AlError> {
    let container = parse_dxbc_container(dxbc_bytes)?;
    let mut rts0_chunk = None;
    for chunk in &container.chunks {
        if &chunk.fourcc == b"RTS0" {
            if rts0_chunk.is_some() {
                return Err(AlError::parse(
                    "shader::dxbc",
                    "duplicate RTS0 chunk in DXBC container",
                ));
            }
            rts0_chunk = Some(chunk);
        }
    }
    match rts0_chunk {
        Some(chunk) => Ok(Some(parse_rts0_payload(&chunk.payload)?)),
        None => Ok(None),
    }
}

/// Parses a DXIL `PSV0` (Pipeline State Validation) chunk payload (v0/v1/v2/v3).
// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/DxilContainer/DxilPipelineStateValidation.h
pub fn parse_psv0_payload(payload: &[u8]) -> Result<DxilPsv0Info, AlError> {
    if payload.len() > MAX_CONTAINER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("PSV0 chunk exceeds 16 MiB cap ({} bytes)", payload.len()),
        ));
    }
    if payload.len() < 4 {
        return Err(AlError::parse(
            "shader::dxbc",
            "PSV0 chunk shorter than 4-byte runtime_info_size header",
        ));
    }
    let runtime_info_size = read_u32_le(payload, 0)? as usize;
    if runtime_info_size < 24 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("PSV0 runtime_info_size {runtime_info_size} < 24"),
        ));
    }
    let mut cursor = 4usize
        .checked_add(runtime_info_size)
        .ok_or_else(|| AlError::parse("shader::dxbc", "PSV0 runtime_info_size overflow"))?;
    if cursor > payload.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "PSV0 runtime info extends past chunk bounds",
        ));
    }

    let stage_info_words = [
        read_u32_le(payload, 4)?,
        read_u32_le(payload, 8)?,
        read_u32_le(payload, 12)?,
        read_u32_le(payload, 16)?,
    ];
    let min_wave_lane_count = read_u32_le(payload, 20)?;
    let max_wave_lane_count = read_u32_le(payload, 24)?;

    let mut shader_stage = None;
    let mut uses_view_id = false;
    let mut sig_input_elements = 0u8;
    let mut sig_output_elements = 0u8;
    let mut sig_patch_const_or_prim_elements = 0u8;
    let mut sig_input_vectors = 0u8;
    let mut sig_output_vectors = [0u8; 4];
    let mut num_threads = None;
    let mut entry_name_off = None;

    if runtime_info_size >= 36 {
        shader_stage = Some(payload[28]);
        uses_view_id = payload[29] != 0;
        sig_input_elements = payload[32];
        sig_output_elements = payload[33];
        sig_patch_const_or_prim_elements = payload[34];
        sig_input_vectors = payload[35];
        sig_output_vectors = [payload[36], payload[37], payload[38], payload[39]];
    }
    if runtime_info_size >= 48 {
        num_threads = Some([
            read_u32_le(payload, 40)?,
            read_u32_le(payload, 44)?,
            read_u32_le(payload, 48)?,
        ]);
    }
    if runtime_info_size >= 52 {
        entry_name_off = Some(read_u32_le(payload, 52)?);
    }

    if payload.len().saturating_sub(cursor) < 4 {
        return Err(AlError::parse(
            "shader::dxbc",
            "PSV0 missing resource_count field",
        ));
    }
    let resource_count = read_u32_le(payload, cursor)? as usize;
    cursor += 4;
    if resource_count > MAX_PSV0_RESOURCES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("PSV0 resource_count {resource_count} exceeds limit"),
        ));
    }

    let mut resources = Vec::with_capacity(resource_count);
    if resource_count > 0 {
        if payload.len().saturating_sub(cursor) < 4 {
            return Err(AlError::parse(
                "shader::dxbc",
                "PSV0 missing resource_bind_info_size field",
            ));
        }
        let res_bind_size = read_u32_le(payload, cursor)? as usize;
        cursor += 4;
        if res_bind_size < 16 {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("PSV0 resource_bind_info_size {res_bind_size} < 16"),
            ));
        }
        let res_table_end = resource_count
            .checked_mul(res_bind_size)
            .and_then(|v| cursor.checked_add(v))
            .ok_or_else(|| AlError::parse("shader::dxbc", "PSV0 resource table overflow"))?;
        if res_table_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "PSV0 resource table exceeds chunk bounds",
            ));
        }
        for idx in 0..resource_count {
            let rb = cursor + idx * res_bind_size;
            let res_type = read_u32_le(payload, rb)?;
            let space = read_u32_le(payload, rb + 4)?;
            let lower_bound = read_u32_le(payload, rb + 8)?;
            let upper_bound = read_u32_le(payload, rb + 12)?;
            let (res_kind, res_flags) = if res_bind_size >= 24 {
                (
                    read_u32_le(payload, rb + 16)?,
                    read_u32_le(payload, rb + 20)?,
                )
            } else {
                (0, 0)
            };
            resources.push(DxilPsv0ResourceBindInfo {
                res_type,
                space,
                lower_bound,
                upper_bound,
                res_kind,
                res_flags,
            });
        }
        cursor = res_table_end;
    }

    let mut entry_function_name = None;
    let mut input_elements = Vec::new();
    let mut output_elements = Vec::new();
    let mut patch_const_or_prim_elements = Vec::new();

    if runtime_info_size >= 36 && cursor < payload.len() {
        if payload.len().saturating_sub(cursor) < 4 {
            return Err(AlError::parse(
                "shader::dxbc",
                "PSV0 truncated string_table_size",
            ));
        }
        let string_table_size = read_u32_le(payload, cursor)? as usize;
        cursor += 4;
        if string_table_size > MAX_PSV0_TABLE_BYTES {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("PSV0 string_table_size {string_table_size} exceeds limit"),
            ));
        }
        let str_end = cursor
            .checked_add(string_table_size)
            .ok_or_else(|| AlError::parse("shader::dxbc", "PSV0 string table overflow"))?;
        if str_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "PSV0 string table exceeds chunk bounds",
            ));
        }
        let string_table = &payload[cursor..str_end];
        cursor = str_end;

        if let Some(off) = entry_name_off {
            if !string_table.is_empty() {
                entry_function_name = non_empty_c_str(string_table, off as usize)?;
            }
        }

        if payload.len().saturating_sub(cursor) < 4 {
            return Err(AlError::parse(
                "shader::dxbc",
                "PSV0 truncated semantic_index_table_entries",
            ));
        }
        let sem_idx_count = read_u32_le(payload, cursor)? as usize;
        cursor += 4;
        if sem_idx_count > MAX_PSV0_SEMANTIC_INDICES {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("PSV0 semantic_index_table_entries {sem_idx_count} exceeds limit"),
            ));
        }
        let sem_idx_end = sem_idx_count
            .checked_mul(4)
            .and_then(|v| cursor.checked_add(v))
            .ok_or_else(|| AlError::parse("shader::dxbc", "PSV0 semantic index table overflow"))?;
        if sem_idx_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "PSV0 semantic index table exceeds chunk bounds",
            ));
        }
        let mut semantic_index_table = Vec::with_capacity(sem_idx_count);
        for i in 0..sem_idx_count {
            semantic_index_table.push(read_u32_le(payload, cursor + i * 4)?);
        }
        cursor = sem_idx_end;

        let total_sig_elems = sig_input_elements as usize
            + sig_output_elements as usize
            + sig_patch_const_or_prim_elements as usize;
        if total_sig_elems > 0 {
            if payload.len().saturating_sub(cursor) < 4 {
                return Err(AlError::parse(
                    "shader::dxbc",
                    "PSV0 truncated sig_element_size",
                ));
            }
            let sig_elem_size = read_u32_le(payload, cursor)? as usize;
            cursor += 4;
            if sig_elem_size < 16 {
                return Err(AlError::parse(
                    "shader::dxbc",
                    format!("PSV0 sig_element_size {sig_elem_size} < 16"),
                ));
            }
            let sig_end = total_sig_elems
                .checked_mul(sig_elem_size)
                .and_then(|v| cursor.checked_add(v))
                .ok_or_else(|| AlError::parse("shader::dxbc", "PSV0 signature table overflow"))?;
            if sig_end > payload.len() {
                return Err(AlError::parse(
                    "shader::dxbc",
                    "PSV0 signature table exceeds chunk bounds",
                ));
            }
            let mut decoded_str_bytes = 0usize;
            let mut decode_sig_elem = |idx: usize| -> Result<DxilPsv0SignatureElement, AlError> {
                let eb = cursor + idx * sig_elem_size;
                let name_off = read_u32_le(payload, eb)? as usize;
                let idx_off = read_u32_le(payload, eb + 4)? as usize;
                let rows = payload[eb + 8];
                let start_row = payload[eb + 9];
                let cols_and_start = payload[eb + 10];
                let semantic_kind = payload[eb + 11];
                let component_type = payload[eb + 12];
                let interpolation_mode = payload[eb + 13];
                let dynamic_mask_and_stream = payload[eb + 14];

                let semantic_name = if string_table.is_empty() && name_off == 0 {
                    String::new()
                } else {
                    read_c_str(string_table, name_off)?
                };
                decoded_str_bytes = decoded_str_bytes.saturating_add(semantic_name.len());
                if decoded_str_bytes > MAX_SIG_STRING_BYTES {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "PSV0 signature semantic string budget exceeded",
                    ));
                }
                let semantic_indexes = if rows == 0 || semantic_index_table.is_empty() {
                    Vec::new()
                } else {
                    let row_end = idx_off.checked_add(rows as usize).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "PSV0 semantic index range overflow")
                    })?;
                    let slice = semantic_index_table.get(idx_off..row_end).ok_or_else(|| {
                        AlError::parse(
                            "shader::dxbc",
                            "PSV0 semantic index range exceeds semantic_index_table",
                        )
                    })?;
                    slice.to_vec()
                };
                Ok(DxilPsv0SignatureElement {
                    semantic_name,
                    semantic_indexes,
                    rows,
                    start_row,
                    cols_and_start,
                    semantic_kind,
                    component_type,
                    interpolation_mode,
                    dynamic_mask_and_stream,
                })
            };

            let in_cnt = sig_input_elements as usize;
            let out_cnt = sig_output_elements as usize;
            let pc_cnt = sig_patch_const_or_prim_elements as usize;
            input_elements.reserve(in_cnt);
            for i in 0..in_cnt {
                input_elements.push(decode_sig_elem(i)?);
            }
            output_elements.reserve(out_cnt);
            for i in 0..out_cnt {
                output_elements.push(decode_sig_elem(in_cnt + i)?);
            }
            patch_const_or_prim_elements.reserve(pc_cnt);
            for i in 0..pc_cnt {
                patch_const_or_prim_elements.push(decode_sig_elem(in_cnt + out_cnt + i)?);
            }
        }
    }

    Ok(DxilPsv0Info {
        runtime_info_size: runtime_info_size as u32,
        stage_info_words,
        min_wave_lane_count,
        max_wave_lane_count,
        shader_stage,
        uses_view_id,
        sig_input_elements,
        sig_output_elements,
        sig_patch_const_or_prim_elements,
        sig_input_vectors,
        sig_output_vectors,
        num_threads,
        entry_function_name,
        resources,
        input_elements,
        output_elements,
        patch_const_or_prim_elements,
    })
}

/// Extracts and parses a `PSV0` (Pipeline State Validation) chunk from a `DXBC` container, if present.
pub fn parse_dxil_psv0(dxbc_bytes: &[u8]) -> Result<Option<DxilPsv0Info>, AlError> {
    let container = parse_dxbc_container(dxbc_bytes)?;
    let mut psv0_chunk = None;
    for chunk in &container.chunks {
        if &chunk.fourcc == b"PSV0" {
            if psv0_chunk.is_some() {
                return Err(AlError::parse(
                    "shader::dxbc",
                    "duplicate PSV0 chunk in DXBC container",
                ));
            }
            psv0_chunk = Some(chunk);
        }
    }
    match psv0_chunk {
        Some(chunk) => Ok(Some(parse_psv0_payload(&chunk.payload)?)),
        None => Ok(None),
    }
}

/// Parses a standard Microsoft `DXBC` container and extracts `ISGN`/`OSGN`/`RDEF`/`SHEX`/`SHDR`/`DXIL`.
pub fn parse_dxbc_container(bytes: &[u8]) -> Result<DxbcContainer, AlError> {
    if bytes.len() < DXBC_HEADER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("DXBC container too short ({} < 32 bytes)", bytes.len()),
        ));
    }
    if bytes.len() > MAX_CONTAINER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("DXBC container exceeds 16 MiB cap ({} bytes)", bytes.len()),
        ));
    }
    if bytes[0..4] != DXBC_MAGIC {
        return Err(AlError::parse(
            "shader::dxbc",
            "invalid DXBC magic (expected 'DXBC')",
        ));
    }

    let mut md5_digest = [0u8; 16];
    md5_digest.copy_from_slice(&bytes[4..20]);
    let version_major = read_u16_le(bytes, 20)?;
    let version_minor = read_u16_le(bytes, 22)?;
    let total_size = read_u32_le(bytes, 24)?;
    let chunk_count = read_u32_le(bytes, 28)? as usize;

    let total_usize = total_size as usize;
    if total_usize < DXBC_HEADER_BYTES || total_usize > bytes.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "invalid DXBC total_size {total_size} for {} byte buffer",
                bytes.len()
            ),
        ));
    }
    if chunk_count == 0 || chunk_count > MAX_CHUNK_COUNT {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid DXBC chunk count {chunk_count}"),
        ));
    }
    let table_end =
        DXBC_HEADER_BYTES
            .checked_add(chunk_count.checked_mul(4).ok_or_else(|| {
                AlError::parse("shader::dxbc", "DXBC chunk table length overflow")
            })?)
            .ok_or_else(|| AlError::parse("shader::dxbc", "DXBC chunk table offset overflow"))?;
    if table_end > total_usize {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXBC chunk offset table extends past total_size",
        ));
    }

    let bounded = &bytes[..total_usize];
    let mut chunks = Vec::with_capacity(chunk_count);
    let mut total_chunk_bytes = 0usize;
    for idx in 0..chunk_count {
        let offset = read_u32_le(bounded, DXBC_HEADER_BYTES + idx * 4)?;
        let off_usize = offset as usize;
        let hdr_end = off_usize
            .checked_add(8)
            .ok_or_else(|| AlError::parse("shader::dxbc", "DXBC chunk header offset overflow"))?;
        if off_usize < table_end || hdr_end > total_usize {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("DXBC chunk[{idx}] header at 0x{offset:x} out of bounds"),
            ));
        }
        let fourcc = [
            bounded[off_usize],
            bounded[off_usize + 1],
            bounded[off_usize + 2],
            bounded[off_usize + 3],
        ];
        let chunk_size = read_u32_le(bounded, off_usize + 4)? as usize;
        let payload_end = hdr_end
            .checked_add(chunk_size)
            .ok_or_else(|| AlError::parse("shader::dxbc", "DXBC chunk payload size overflow"))?;
        if payload_end > total_usize {
            return Err(AlError::parse(
                "shader::dxbc",
                format!(
                    "DXBC chunk `{}` payload [{}..{}] exceeds total_size {}",
                    String::from_utf8_lossy(&fourcc),
                    hdr_end,
                    payload_end,
                    total_usize
                ),
            ));
        }
        total_chunk_bytes = total_chunk_bytes.saturating_add(chunk_size);
        if total_chunk_bytes > MAX_TOTAL_CHUNK_PAYLOAD_BYTES {
            return Err(AlError::parse(
                "shader::dxbc",
                "DXBC cumulative chunk payload size exceeds safety limit",
            ));
        }
        chunks.push(DxbcChunk {
            fourcc,
            offset,
            payload: bounded[hdr_end..payload_end].to_vec(),
        });
    }

    let mut input_signature = Vec::new();
    let mut output_signature = Vec::new();
    let mut patch_constant_signature = Vec::new();
    let mut constant_buffers = Vec::new();
    let mut resource_bindings = Vec::new();
    let mut creator = None;
    let mut dxil_info = None;
    let mut sm5_program = None;

    let mut saw_isgn = false;
    let mut saw_osgn = false;
    let mut saw_pcsg = false;
    let mut saw_rdef = false;
    for chunk in &chunks {
        match &chunk.fourcc {
            b"ISGN" | b"ISG1" => {
                if saw_isgn {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "duplicate input signature chunk (ISGN/ISG1) in DXBC container",
                    ));
                }
                saw_isgn = true;
                let stride = if &chunk.fourcc == b"ISG1" { 32 } else { 24 };
                input_signature = parse_signature_chunk(&chunk.payload, stride)?;
            }
            b"OSGN" | b"OSG5" | b"OSG1" => {
                if saw_osgn {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "duplicate output signature chunk (OSGN/OSG5/OSG1) in DXBC container",
                    ));
                }
                saw_osgn = true;
                let stride = match &chunk.fourcc {
                    b"OSG5" => 28,
                    b"OSG1" => 32,
                    _ => 24,
                };
                output_signature = parse_signature_chunk(&chunk.payload, stride)?;
            }
            b"PCSG" | b"PSG1" => {
                if saw_pcsg {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "duplicate patch constant signature chunk (PCSG/PSG1) in DXBC container",
                    ));
                }
                saw_pcsg = true;
                let stride = if &chunk.fourcc == b"PSG1" { 32 } else { 24 };
                patch_constant_signature = parse_signature_chunk(&chunk.payload, stride)?;
            }
            b"RDEF" => {
                if saw_rdef {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "duplicate RDEF chunk in DXBC container",
                    ));
                }
                saw_rdef = true;
                let (cbs, rbs, cr) = parse_rdef_chunk(&chunk.payload)?;
                constant_buffers = cbs;
                resource_bindings = rbs;
                creator = cr;
            }
            b"SHEX" | b"SHDR" => {
                if sm5_program.is_some() {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "duplicate SHEX/SHDR chunk in DXBC container",
                    ));
                }
                sm5_program = Some(parse_sm5_program(&chunk.payload)?);
            }
            b"DXIL" => {
                if dxil_info.is_some() {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "duplicate DXIL chunk in DXBC container",
                    ));
                }
                dxil_info = Some(parse_dxil_chunk(&chunk.payload)?);
            }
            _ => {}
        }
    }

    Ok(DxbcContainer {
        md5_digest,
        version_major,
        version_minor,
        total_size,
        chunks,
        input_signature,
        output_signature,
        patch_constant_signature,
        constant_buffers,
        resource_bindings,
        creator,
        dxil_info,
        sm5_program,
    })
}

/// Parses a raw DXBC signature chunk payload (`ISGN`/`OSGN`/`PCSG` stride=24, `OSG5` stride=28,
/// `ISG1`/`OSG1`/`PSG1` stride=32) with strict bounds and string-budget enforcement.
pub fn parse_dxbc_signature_payload(
    payload: &[u8],
    default_stride: usize,
) -> Result<Vec<DxbcSignatureElement>, AlError> {
    if !matches!(default_stride, 24 | 28 | 32) {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid signature element stride {default_stride}"),
        ));
    }
    parse_signature_chunk(payload, default_stride)
}

fn parse_signature_chunk(
    payload: &[u8],
    default_stride: usize,
) -> Result<Vec<DxbcSignatureElement>, AlError> {
    if payload.len() > MAX_CONTAINER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "ISGN/OSGN/PCSG chunk exceeds 16 MiB cap ({} bytes)",
                payload.len()
            ),
        ));
    }
    if payload.len() < 8 {
        return Err(AlError::parse(
            "shader::dxbc",
            "ISGN/OSGN/PCSG chunk shorter than 8-byte header",
        ));
    }
    let elem_count = read_u32_le(payload, 0)? as usize;
    let header_off = read_u32_le(payload, 4)? as usize;
    if elem_count == 0 {
        return Ok(Vec::new());
    }
    if elem_count > MAX_SIG_ELEMENTS {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("ISGN/OSGN/PCSG element count {elem_count} exceeds {MAX_SIG_ELEMENTS} limit"),
        ));
    }
    if header_off < 8 || header_off > payload.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "ISGN/OSGN/PCSG element offset out of bounds",
        ));
    }
    // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-sm5
    // OSG5 (28 B): Stream(4) + 24 B base; ISG1/OSG1/PSG1 (32 B): Stream(4) + 24 B base + MinPrecision(4).
    let extra_prefix = match default_stride {
        28 | 32 => 4,
        _ => 0,
    };
    let table_bytes = elem_count
        .checked_mul(default_stride)
        .and_then(|v| header_off.checked_add(v))
        .ok_or_else(|| AlError::parse("shader::dxbc", "ISGN/OSGN/PCSG size overflow"))?;
    if table_bytes > payload.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "ISGN/OSGN/PCSG element table exceeds chunk bounds",
        ));
    }

    let mut out = Vec::with_capacity(elem_count);
    let mut total_string_bytes = 0usize;
    for idx in 0..elem_count {
        let base = header_off + idx * default_stride + extra_prefix;
        let name_off = read_u32_le(payload, base)? as usize;
        let semantic_name = read_c_str(payload, name_off)?;
        total_string_bytes = total_string_bytes.saturating_add(semantic_name.len());
        if total_string_bytes > MAX_SIG_STRING_BYTES {
            return Err(AlError::parse(
                "shader::dxbc",
                "ISGN/OSGN/PCSG semantic string budget exceeded",
            ));
        }
        let semantic_index = read_u32_le(payload, base + 4)?;
        let system_value_type = read_u32_le(payload, base + 8)?;
        let component_type = read_u32_le(payload, base + 12)?;
        let register = read_u32_le(payload, base + 16)?;
        let mask = payload[base + 20];
        let rw_mask = payload[base + 21];
        out.push(DxbcSignatureElement {
            semantic_name,
            semantic_index,
            system_value_type,
            component_type,
            register,
            mask,
            rw_mask,
        });
    }
    Ok(out)
}

pub type ParsedRdefData = (
    Vec<DxbcConstantBufferDesc>,
    Vec<DxbcResourceBindingDesc>,
    Option<String>,
);

/// Parses a raw DXBC `RDEF` (Resource Definition / reflection) chunk payload with strict bounds
/// and cumulative string-budget enforcement.
pub fn parse_rdef_payload(payload: &[u8]) -> Result<ParsedRdefData, AlError> {
    parse_rdef_chunk(payload)
}

fn parse_rdef_chunk(payload: &[u8]) -> Result<ParsedRdefData, AlError> {
    if payload.len() > MAX_CONTAINER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("RDEF chunk exceeds 16 MiB cap ({} bytes)", payload.len()),
        ));
    }
    if payload.len() < 28 {
        return Err(AlError::parse(
            "shader::dxbc",
            "RDEF chunk shorter than 28-byte header",
        ));
    }
    let cb_count = read_u32_le(payload, 0)? as usize;
    let cb_offset = read_u32_le(payload, 4)? as usize;
    let rb_count = read_u32_le(payload, 8)? as usize;
    let rb_offset = read_u32_le(payload, 12)? as usize;
    let target_ver = read_u32_le(payload, 16)?;
    let creator_offset = read_u32_le(payload, 24)? as usize;
    let is_rd11 = ((target_ver & 0xFFFF) >= 0x0501)
        && payload.len() >= 60
        && (payload.get(28..32) == Some(b"RD11") || read_u32_le(payload, 28)? == 0x2544_1313);
    let rb_stride = if is_rd11 {
        let declared = read_u32_le(payload, 40)? as usize;
        if declared >= 40 {
            declared
        } else {
            40
        }
    } else {
        32
    };

    let creator = if creator_offset > 0 && creator_offset < payload.len() {
        read_c_str(payload, creator_offset).ok()
    } else {
        None
    };

    let mut total_name_bytes = creator.as_ref().map_or(0, String::len);
    let mut cbs = Vec::with_capacity(cb_count.min(256));
    if cb_count > 0 {
        if cb_count > MAX_RDEF_ENTRIES {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("RDEF constant buffer count {cb_count} exceeds {MAX_RDEF_ENTRIES} limit"),
            ));
        }
        if cb_offset < 28 {
            return Err(AlError::parse(
                "shader::dxbc",
                "RDEF constant buffer table overlaps 28-byte header",
            ));
        }
        let cb_end = cb_count
            .checked_mul(24)
            .and_then(|v| cb_offset.checked_add(v))
            .ok_or_else(|| AlError::parse("shader::dxbc", "RDEF constant buffer table overflow"))?;
        if cb_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "RDEF constant buffer table out of bounds",
            ));
        }
        for i in 0..cb_count {
            let base = cb_offset + i * 24;
            let name_off = read_u32_le(payload, base)? as usize;
            let name = read_c_str(payload, name_off)?;
            total_name_bytes = total_name_bytes.saturating_add(name.len());
            if total_name_bytes > MAX_RDEF_STRING_BYTES {
                return Err(AlError::parse(
                    "shader::dxbc",
                    "RDEF cumulative string bytes exceed safety limit",
                ));
            }
            cbs.push(DxbcConstantBufferDesc {
                name,
                buffer_type: read_u32_le(payload, base + 4)?,
                variables: read_u32_le(payload, base + 8)?,
                size_bytes: read_u32_le(payload, base + 16)?,
                flags: read_u32_le(payload, base + 20)?,
            });
        }
    }

    let mut rbs = Vec::with_capacity(rb_count.min(256));
    if rb_count > 0 {
        if rb_count > MAX_RDEF_ENTRIES {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("RDEF resource binding count {rb_count} exceeds {MAX_RDEF_ENTRIES} limit"),
            ));
        }
        if rb_offset < 28 {
            return Err(AlError::parse(
                "shader::dxbc",
                "RDEF resource binding table overlaps 28-byte header",
            ));
        }
        let rb_end = rb_count
            .checked_mul(rb_stride)
            .and_then(|v| rb_offset.checked_add(v))
            .ok_or_else(|| {
                AlError::parse("shader::dxbc", "RDEF resource binding table overflow")
            })?;
        if rb_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "RDEF resource binding table out of bounds",
            ));
        }
        for i in 0..rb_count {
            let base = rb_offset + i * rb_stride;
            let name_off = read_u32_le(payload, base)? as usize;
            let name = read_c_str(payload, name_off)?;
            total_name_bytes = total_name_bytes.saturating_add(name.len());
            if total_name_bytes > MAX_RDEF_STRING_BYTES {
                return Err(AlError::parse(
                    "shader::dxbc",
                    "RDEF cumulative string bytes exceed safety limit",
                ));
            }
            rbs.push(DxbcResourceBindingDesc {
                name,
                shader_input_type: read_u32_le(payload, base + 4)?,
                return_type: read_u32_le(payload, base + 8)?,
                dimension: read_u32_le(payload, base + 12)?,
                num_samples: read_u32_le(payload, base + 16)?,
                bind_point: read_u32_le(payload, base + 20)?,
                bind_count: read_u32_le(payload, base + 24)?,
                flags: read_u32_le(payload, base + 28)?,
            });
        }
    }

    Ok((cbs, rbs, creator))
}

fn parse_dxil_chunk(payload: &[u8]) -> Result<DxilHeaderInfo, AlError> {
    if payload.len() < 24 {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL chunk shorter than 24-byte program header",
        ));
    }
    let ver = read_u32_le(payload, 0)?;
    let size_u32 = read_u32_le(payload, 4)?;
    let dxil_magic = read_u32_le(payload, 8)?;
    let dxil_ver = read_u32_le(payload, 12)?;
    let bitcode_offset = read_u32_le(payload, 16)?;
    let bitcode_size = read_u32_le(payload, 20)?;

    if dxil_magic != DXIL_PROGRAM_MAGIC {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid DXIL program header magic 0x{dxil_magic:08x}"),
        ));
    }
    let declared_bytes = (size_u32 as usize)
        .checked_mul(4)
        .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL size_in_uint32 overflow"))?;
    if declared_bytes < 24 || declared_bytes > payload.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL header size_in_uint32 out of chunk bounds",
        ));
    }
    let bc_start = 8usize
        .checked_add(bitcode_offset as usize)
        .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL bitcode offset overflow"))?;
    let bc_end = bc_start
        .checked_add(bitcode_size as usize)
        .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL bitcode size overflow"))?;
    if bc_start < 24 || bc_end > declared_bytes || bitcode_size < 4 {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL LLVM bitcode span out of chunk bounds",
        ));
    }
    let bc_magic = read_u32_le(payload, bc_start)?;
    let has_llvm_bitcode_magic = bc_magic == DXIL_LLVM_BITCODE_MAGIC;
    if !has_llvm_bitcode_magic {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid DXIL LLVM bitcode magic 0x{bc_magic:08x}"),
        ));
    }

    let program_stage = DxbcProgramStage::from_raw((ver >> 16) as u16)?;
    Ok(DxilHeaderInfo {
        program_stage,
        sm_major: ((ver >> 4) & 0xF) as u8,
        sm_minor: (ver & 0xF) as u8,
        dxil_version_major: ((dxil_ver >> 8) & 0xFF) as u8,
        dxil_version_minor: (dxil_ver & 0xFF) as u8,
        bitcode_offset,
        bitcode_size,
        has_llvm_bitcode_magic,
    })
}

fn decode_opcode(raw: u16) -> Sm5Opcode {
    match raw {
        SM5_OP_ADD => Sm5Opcode::Add,
        SM5_OP_AND => Sm5Opcode::And,
        SM5_OP_BREAK => Sm5Opcode::Break,
        SM5_OP_BREAKC => Sm5Opcode::Breakc,
        SM5_OP_CASE => Sm5Opcode::Case,
        SM5_OP_CONTINUE => Sm5Opcode::Continue,
        SM5_OP_CONTINUEC => Sm5Opcode::Continuec,
        SM5_OP_DEFAULT => Sm5Opcode::Default,
        SM5_OP_DERIV_RTX => Sm5Opcode::DerivRtx,
        SM5_OP_DERIV_RTY => Sm5Opcode::DerivRty,
        SM5_OP_DISCARD => Sm5Opcode::Discard,
        SM5_OP_DIV => Sm5Opcode::Div,
        SM5_OP_DP2 => Sm5Opcode::Dp2,
        SM5_OP_DP3 => Sm5Opcode::Dp3,
        SM5_OP_DP4 => Sm5Opcode::Dp4,
        SM5_OP_ELSE => Sm5Opcode::Else,
        SM5_OP_EQ => Sm5Opcode::Eq,
        SM5_OP_ENDIF => Sm5Opcode::Endif,
        SM5_OP_ENDLOOP => Sm5Opcode::Endloop,
        SM5_OP_ENDSWITCH => Sm5Opcode::Endswitch,
        SM5_OP_EXP => Sm5Opcode::Exp,
        SM5_OP_FRC => Sm5Opcode::Frc,
        SM5_OP_FTOI => Sm5Opcode::Ftoi,
        SM5_OP_FTOU => Sm5Opcode::Ftou,
        SM5_OP_GE => Sm5Opcode::Ge,
        SM5_OP_IADD => Sm5Opcode::Iadd,
        SM5_OP_IF => Sm5Opcode::If,
        SM5_OP_IEQ => Sm5Opcode::Ieq,
        SM5_OP_IGE => Sm5Opcode::Ige,
        SM5_OP_ILT => Sm5Opcode::Ilt,
        SM5_OP_IMAD => Sm5Opcode::Imad,
        SM5_OP_IMUL => Sm5Opcode::Imul,
        SM5_OP_IMAX => Sm5Opcode::Imax,
        SM5_OP_IMIN => Sm5Opcode::Imin,
        SM5_OP_INE => Sm5Opcode::Ine,
        SM5_OP_INEG => Sm5Opcode::Ineg,
        SM5_OP_ISHL => Sm5Opcode::Ishl,
        SM5_OP_ISHR => Sm5Opcode::Ishr,
        SM5_OP_ITOF => Sm5Opcode::Itof,
        SM5_OP_LD => Sm5Opcode::Ld,
        SM5_OP_LD_MS => Sm5Opcode::LdMs,
        SM5_OP_LOG => Sm5Opcode::Log,
        SM5_OP_LOOP => Sm5Opcode::Loop,
        SM5_OP_LT => Sm5Opcode::Lt,
        SM5_OP_MAD => Sm5Opcode::Mad,
        SM5_OP_MIN => Sm5Opcode::Min,
        SM5_OP_MAX => Sm5Opcode::Max,
        SM5_OP_CUSTOMDATA => Sm5Opcode::CustomData,
        SM5_OP_MOV => Sm5Opcode::Mov,
        SM5_OP_MOVC => Sm5Opcode::Movc,
        SM5_OP_MUL => Sm5Opcode::Mul,
        SM5_OP_NE => Sm5Opcode::Ne,
        SM5_OP_NOP => Sm5Opcode::Nop,
        SM5_OP_NOT => Sm5Opcode::Not,
        SM5_OP_OR => Sm5Opcode::Or,
        SM5_OP_RESINFO => Sm5Opcode::Resinfo,
        SM5_OP_RET => Sm5Opcode::Ret,
        SM5_OP_RETC => Sm5Opcode::Retc,
        SM5_OP_ROUND_NE => Sm5Opcode::RoundNe,
        SM5_OP_ROUND_NI => Sm5Opcode::RoundNi,
        SM5_OP_ROUND_PI => Sm5Opcode::RoundPi,
        SM5_OP_ROUND_Z => Sm5Opcode::RoundZ,
        SM5_OP_RSQ => Sm5Opcode::Rsq,
        SM5_OP_SAMPLE => Sm5Opcode::Sample,
        SM5_OP_SAMPLE_C => Sm5Opcode::SampleC,
        SM5_OP_SAMPLE_C_LZ => Sm5Opcode::SampleCLz,
        SM5_OP_SAMPLE_L => Sm5Opcode::SampleL,
        SM5_OP_SAMPLE_D => Sm5Opcode::SampleD,
        SM5_OP_SAMPLE_B => Sm5Opcode::SampleB,
        SM5_OP_SQRT => Sm5Opcode::Sqrt,
        SM5_OP_SWITCH => Sm5Opcode::Switch,
        SM5_OP_SINCOS => Sm5Opcode::Sincos,
        SM5_OP_UDIV => Sm5Opcode::Udiv,
        SM5_OP_ULT => Sm5Opcode::Ult,
        SM5_OP_UGE => Sm5Opcode::Uge,
        SM5_OP_UMUL => Sm5Opcode::Umul,
        SM5_OP_UMAD => Sm5Opcode::Umad,
        SM5_OP_UMAX => Sm5Opcode::Umax,
        SM5_OP_UMIN => Sm5Opcode::Umin,
        SM5_OP_USHR => Sm5Opcode::Ushr,
        SM5_OP_UTOF => Sm5Opcode::Utof,
        SM5_OP_XOR => Sm5Opcode::Xor,
        SM5_OP_CUT => Sm5Opcode::Cut,
        SM5_OP_EMIT => Sm5Opcode::Emit,
        SM5_OP_EMIT_THEN_CUT => Sm5Opcode::EmitThenCut,
        SM5_OP_DCL_RESOURCE => Sm5Opcode::DclResource,
        SM5_OP_DCL_CONSTANT_BUFFER => Sm5Opcode::DclConstantBuffer,
        SM5_OP_DCL_SAMPLER => Sm5Opcode::DclSampler,
        SM5_OP_DCL_OUTPUT_TOPOLOGY => Sm5Opcode::DclOutputTopology,
        SM5_OP_DCL_INPUT_PRIMITIVE => Sm5Opcode::DclGsInputPrimitive,
        SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT => Sm5Opcode::DclMaxOutputVertexCount,
        SM5_OP_DCL_GS_INSTANCE_COUNT => Sm5Opcode::DclGsInstanceCount,
        SM5_OP_DCL_STREAM => Sm5Opcode::DclStream,
        SM5_OP_EMIT_STREAM => Sm5Opcode::EmitStream,
        SM5_OP_CUT_STREAM => Sm5Opcode::CutStream,
        SM5_OP_EMIT_THEN_CUT_STREAM => Sm5Opcode::EmitThenCutStream,
        SM5_OP_DERIV_RTX_COARSE => Sm5Opcode::DerivRtxCoarse,
        SM5_OP_DERIV_RTX_FINE => Sm5Opcode::DerivRtxFine,
        SM5_OP_DERIV_RTY_COARSE => Sm5Opcode::DerivRtyCoarse,
        SM5_OP_DERIV_RTY_FINE => Sm5Opcode::DerivRtyFine,
        SM5_OP_EVAL_SNAPPED => Sm5Opcode::EvalSnapped,
        SM5_OP_EVAL_SAMPLE_INDEX => Sm5Opcode::EvalSampleIndex,
        SM5_OP_EVAL_CENTROID => Sm5Opcode::EvalCentroid,
        SM5_OP_DCL_INPUT => Sm5Opcode::DclInput,
        SM5_OP_DCL_INPUT_SGV => Sm5Opcode::DclInputSgv,
        SM5_OP_DCL_INPUT_SIV => Sm5Opcode::DclInputSiv,
        SM5_OP_DCL_INPUT_PS => Sm5Opcode::DclInputPs,
        SM5_OP_DCL_INPUT_PS_SGV => Sm5Opcode::DclInputPsSgv,
        SM5_OP_DCL_INPUT_PS_SIV => Sm5Opcode::DclInputPsSiv,
        SM5_OP_DCL_OUTPUT => Sm5Opcode::DclOutput,
        SM5_OP_DCL_OUTPUT_SGV => Sm5Opcode::DclOutputSgv,
        SM5_OP_DCL_OUTPUT_SIV => Sm5Opcode::DclOutputSiv,
        SM5_OP_DCL_TEMPS => Sm5Opcode::DclTemps,
        SM5_OP_DCL_INDEXABLE_TEMP => Sm5Opcode::DclIndexableTemp,
        SM5_OP_DCL_INDEX_RANGE => Sm5Opcode::DclIndexRange,
        SM5_OP_DCL_GLOBAL_FLAGS => Sm5Opcode::DclGlobalFlags,
        SM5_OP_LOD => Sm5Opcode::Lod,
        SM5_OP_GATHER4 => Sm5Opcode::Gather4,
        SM5_OP_GATHER4_C => Sm5Opcode::Gather4C,
        SM5_OP_GATHER4_PO => Sm5Opcode::Gather4Po,
        SM5_OP_GATHER4_PO_C => Sm5Opcode::Gather4PoC,
        SM5_OP_SAMPLE_POS => Sm5Opcode::SamplePos,
        SM5_OP_SAMPLE_INFO => Sm5Opcode::SampleInfo,
        SM5_OP_BUFINFO => Sm5Opcode::Bufinfo,
        SM5_OP_HS_DECLS => Sm5Opcode::HsDecls,
        SM5_OP_HS_CONTROL_POINT_PHASE => Sm5Opcode::HsControlPointPhase,
        SM5_OP_HS_FORK_PHASE => Sm5Opcode::HsForkPhase,
        SM5_OP_HS_JOIN_PHASE => Sm5Opcode::HsJoinPhase,
        SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT => Sm5Opcode::DclInputControlPointCount,
        SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT => Sm5Opcode::DclOutputControlPointCount,
        SM5_OP_DCL_TESS_DOMAIN => Sm5Opcode::DclTessellatorDomain,
        SM5_OP_DCL_TESS_PARTITIONING => Sm5Opcode::DclTessellatorPartitioning,
        SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE => Sm5Opcode::DclTessellatorOutputPrimitive,
        SM5_OP_DCL_HS_MAX_TESSFACTOR => Sm5Opcode::DclHsMaxTessfactor,
        SM5_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT => Sm5Opcode::DclHsForkPhaseInstanceCount,
        SM5_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT => Sm5Opcode::DclHsJoinPhaseInstanceCount,
        SM5_OP_RCP => Sm5Opcode::Rcp,
        SM5_OP_F32TOF16 => Sm5Opcode::F32tof16,
        SM5_OP_F16TOF32 => Sm5Opcode::F16tof32,
        SM5_OP_UADDC => Sm5Opcode::Uaddc,
        SM5_OP_USUBB => Sm5Opcode::Usubb,
        SM5_OP_COUNTBITS => Sm5Opcode::Countbits,
        SM5_OP_FIRSTBIT_HI => Sm5Opcode::FirstbitHi,
        SM5_OP_FIRSTBIT_LO => Sm5Opcode::FirstbitLo,
        SM5_OP_FIRSTBIT_SHI => Sm5Opcode::FirstbitShi,
        SM5_OP_UBFE => Sm5Opcode::Ubfe,
        SM5_OP_IBFE => Sm5Opcode::Ibfe,
        SM5_OP_BFI => Sm5Opcode::Bfi,
        SM5_OP_BFREV => Sm5Opcode::Bfrev,
        SM5_OP_DCL_THREAD_GROUP => Sm5Opcode::DclThreadGroup,
        SM5_OP_DCL_UAV_TYPED => Sm5Opcode::DclUavTyped,
        SM5_OP_DCL_UAV_RAW => Sm5Opcode::DclUavRaw,
        SM5_OP_DCL_UAV_STRUCTURED => Sm5Opcode::DclUavStructured,
        SM5_OP_DCL_TGSM_RAW => Sm5Opcode::DclTgsmRaw,
        SM5_OP_DCL_TGSM_STRUCTURED => Sm5Opcode::DclTgsmStructured,
        SM5_OP_DCL_RESOURCE_RAW => Sm5Opcode::DclResourceRaw,
        SM5_OP_DCL_RESOURCE_STRUCTURED => Sm5Opcode::DclResourceStructured,
        SM5_OP_LD_UAV_TYPED => Sm5Opcode::LdUavTyped,
        SM5_OP_STORE_UAV_TYPED => Sm5Opcode::StoreUavTyped,
        SM5_OP_LD_RAW => Sm5Opcode::LdRaw,
        SM5_OP_STORE_RAW => Sm5Opcode::StoreRaw,
        SM5_OP_LD_STRUCTURED => Sm5Opcode::LdStructured,
        SM5_OP_STORE_STRUCTURED => Sm5Opcode::StoreStructured,
        SM5_OP_ATOMIC_AND => Sm5Opcode::AtomicAnd,
        SM5_OP_ATOMIC_OR => Sm5Opcode::AtomicOr,
        SM5_OP_ATOMIC_XOR => Sm5Opcode::AtomicXor,
        SM5_OP_ATOMIC_CMP_STORE => Sm5Opcode::AtomicCmpStore,
        SM5_OP_ATOMIC_IADD => Sm5Opcode::AtomicIadd,
        SM5_OP_ATOMIC_IMAX => Sm5Opcode::AtomicImax,
        SM5_OP_ATOMIC_IMIN => Sm5Opcode::AtomicImin,
        SM5_OP_ATOMIC_UMAX => Sm5Opcode::AtomicUmax,
        SM5_OP_ATOMIC_UMIN => Sm5Opcode::AtomicUmin,
        SM5_OP_IMM_ATOMIC_ALLOC => Sm5Opcode::ImmAtomicAlloc,
        SM5_OP_IMM_ATOMIC_CONSUME => Sm5Opcode::ImmAtomicConsume,
        SM5_OP_IMM_ATOMIC_IADD => Sm5Opcode::ImmAtomicIadd,
        SM5_OP_IMM_ATOMIC_AND => Sm5Opcode::ImmAtomicAnd,
        SM5_OP_IMM_ATOMIC_OR => Sm5Opcode::ImmAtomicOr,
        SM5_OP_IMM_ATOMIC_XOR => Sm5Opcode::ImmAtomicXor,
        SM5_OP_IMM_ATOMIC_EXCH => Sm5Opcode::ImmAtomicExch,
        SM5_OP_IMM_ATOMIC_CMP_EXCH => Sm5Opcode::ImmAtomicCmpExch,
        SM5_OP_IMM_ATOMIC_IMAX => Sm5Opcode::ImmAtomicImax,
        SM5_OP_IMM_ATOMIC_IMIN => Sm5Opcode::ImmAtomicImin,
        SM5_OP_IMM_ATOMIC_UMAX => Sm5Opcode::ImmAtomicUmax,
        SM5_OP_IMM_ATOMIC_UMIN => Sm5Opcode::ImmAtomicUmin,
        SM5_OP_SYNC => Sm5Opcode::Sync,
        SM5_OP_WAVE_GET_LANE_COUNT => Sm5Opcode::WaveGetLaneCount,
        SM5_OP_WAVE_GET_LANE_INDEX => Sm5Opcode::WaveGetLaneIndex,
        SM5_OP_WAVE_IS_FIRST_LANE => Sm5Opcode::WaveIsFirstLane,
        SM5_OP_WAVE_ACTIVE_ALL_TRUE => Sm5Opcode::WaveActiveAllTrue,
        SM5_OP_WAVE_ACTIVE_ANY_TRUE => Sm5Opcode::WaveActiveAnyTrue,
        SM5_OP_WAVE_ACTIVE_BALLOT => Sm5Opcode::WaveActiveBallot,
        SM5_OP_WAVE_ACTIVE_ISUM => Sm5Opcode::WaveActiveIsum,
        SM5_OP_WAVE_ACTIVE_FSUM => Sm5Opcode::WaveActiveFsum,
        SM5_OP_WAVE_ACTIVE_IMUL => Sm5Opcode::WaveActiveImul,
        SM5_OP_WAVE_ACTIVE_FMUL => Sm5Opcode::WaveActiveFmul,
        SM5_OP_WAVE_ACTIVE_SMIN => Sm5Opcode::WaveActiveSmin,
        SM5_OP_WAVE_ACTIVE_UMIN => Sm5Opcode::WaveActiveUmin,
        SM5_OP_WAVE_ACTIVE_FMIN => Sm5Opcode::WaveActiveFmin,
        SM5_OP_WAVE_ACTIVE_SMAX => Sm5Opcode::WaveActiveSmax,
        SM5_OP_WAVE_ACTIVE_UMAX => Sm5Opcode::WaveActiveUmax,
        SM5_OP_WAVE_ACTIVE_FMAX => Sm5Opcode::WaveActiveFmax,
        SM5_OP_WAVE_ACTIVE_AND => Sm5Opcode::WaveActiveAnd,
        SM5_OP_WAVE_ACTIVE_OR => Sm5Opcode::WaveActiveOr,
        SM5_OP_WAVE_ACTIVE_XOR => Sm5Opcode::WaveActiveXor,
        SM5_OP_WAVE_PREFIX_ISUM => Sm5Opcode::WavePrefixIsum,
        SM5_OP_WAVE_PREFIX_FSUM => Sm5Opcode::WavePrefixFsum,
        SM5_OP_WAVE_PREFIX_COUNT_BITS => Sm5Opcode::WavePrefixCountBits,
        SM5_OP_WAVE_READ_LANE_AT => Sm5Opcode::WaveReadLaneAt,
        SM5_OP_WAVE_READ_LANE_FIRST => Sm5Opcode::WaveReadLaneFirst,
        SM5_OP_QUAD_READ_ACROSS_X => Sm5Opcode::QuadReadAcrossX,
        SM5_OP_QUAD_READ_ACROSS_Y => Sm5Opcode::QuadReadAcrossY,
        SM5_OP_QUAD_READ_ACROSS_DIAG => Sm5Opcode::QuadReadAcrossDiag,
        SM5_OP_QUAD_READ_LANE_AT => Sm5Opcode::QuadReadLaneAt,
        SM5_OP_WAVE_ACTIVE_ALL_EQUAL => Sm5Opcode::WaveActiveAllEqual,
        SM5_OP_WAVE_ACTIVE_COUNT_BITS => Sm5Opcode::WaveActiveCountBits,
        SM5_OP_WAVE_PREFIX_IMUL => Sm5Opcode::WavePrefixImul,
        SM5_OP_WAVE_PREFIX_FMUL => Sm5Opcode::WavePrefixFmul,
        SM5_OP_WAVE_MULTI_PREFIX_ISUM => Sm5Opcode::WaveMultiPrefixIsum,
        SM5_OP_WAVE_MULTI_PREFIX_FSUM => Sm5Opcode::WaveMultiPrefixFsum,
        SM5_OP_WAVE_MULTI_PREFIX_IMUL => Sm5Opcode::WaveMultiPrefixImul,
        SM5_OP_WAVE_MULTI_PREFIX_FMUL => Sm5Opcode::WaveMultiPrefixFmul,
        SM5_OP_WAVE_MULTI_PREFIX_AND => Sm5Opcode::WaveMultiPrefixAnd,
        SM5_OP_WAVE_MULTI_PREFIX_OR => Sm5Opcode::WaveMultiPrefixOr,
        SM5_OP_WAVE_MULTI_PREFIX_XOR => Sm5Opcode::WaveMultiPrefixXor,
        SM5_OP_WAVE_MULTI_PREFIX_COUNT_BITS => Sm5Opcode::WaveMultiPrefixCountBits,
        SM5_OP_WAVE_MULTI_PREFIX_I64SUM => Sm5Opcode::WaveMultiPrefixI64sum,
        SM5_OP_WAVE_MULTI_PREFIX_DSUM => Sm5Opcode::WaveMultiPrefixDsum,
        SM5_OP_WAVE_MULTI_PREFIX_I64MUL => Sm5Opcode::WaveMultiPrefixI64mul,
        SM5_OP_WAVE_MULTI_PREFIX_DMUL => Sm5Opcode::WaveMultiPrefixDmul,
        SM5_OP_WAVE_MULTI_PREFIX_I64AND => Sm5Opcode::WaveMultiPrefixI64and,
        SM5_OP_WAVE_MULTI_PREFIX_I64OR => Sm5Opcode::WaveMultiPrefixI64or,
        SM5_OP_WAVE_MULTI_PREFIX_I64XOR => Sm5Opcode::WaveMultiPrefixI64xor,
        SM5_OP_WAVE_ACTIVE_I64SUM => Sm5Opcode::WaveActiveI64sum,
        SM5_OP_WAVE_ACTIVE_DSUM => Sm5Opcode::WaveActiveDsum,
        SM5_OP_WAVE_ACTIVE_I64MUL => Sm5Opcode::WaveActiveI64mul,
        SM5_OP_WAVE_ACTIVE_DMUL => Sm5Opcode::WaveActiveDmul,
        SM5_OP_WAVE_ACTIVE_I64SMIN => Sm5Opcode::WaveActiveI64smin,
        SM5_OP_WAVE_ACTIVE_U64MIN => Sm5Opcode::WaveActiveU64min,
        SM5_OP_WAVE_ACTIVE_DMIN => Sm5Opcode::WaveActiveDmin,
        SM5_OP_WAVE_ACTIVE_I64SMAX => Sm5Opcode::WaveActiveI64smax,
        SM5_OP_WAVE_ACTIVE_U64MAX => Sm5Opcode::WaveActiveU64max,
        SM5_OP_WAVE_ACTIVE_DMAX => Sm5Opcode::WaveActiveDmax,
        SM5_OP_WAVE_ACTIVE_I64AND => Sm5Opcode::WaveActiveI64and,
        SM5_OP_WAVE_ACTIVE_I64OR => Sm5Opcode::WaveActiveI64or,
        SM5_OP_WAVE_ACTIVE_I64XOR => Sm5Opcode::WaveActiveI64xor,
        SM5_OP_WAVE_PREFIX_I64SUM => Sm5Opcode::WavePrefixI64sum,
        SM5_OP_WAVE_PREFIX_DSUM => Sm5Opcode::WavePrefixDsum,
        SM5_OP_WAVE_PREFIX_I64MUL => Sm5Opcode::WavePrefixI64mul,
        SM5_OP_WAVE_PREFIX_DMUL => Sm5Opcode::WavePrefixDmul,
        SM5_OP_WAVE_READ_LANE_AT_64 => Sm5Opcode::WaveReadLaneAt64,
        SM5_OP_WAVE_READ_LANE_AT_F64 => Sm5Opcode::WaveReadLaneAtF64,
        SM5_OP_WAVE_READ_LANE_FIRST_64 => Sm5Opcode::WaveReadLaneFirst64,
        SM5_OP_WAVE_READ_LANE_FIRST_F64 => Sm5Opcode::WaveReadLaneFirstF64,
        SM5_OP_WAVE_ACTIVE_I16SUM => Sm5Opcode::WaveActiveI16sum,
        SM5_OP_WAVE_ACTIVE_F16SUM => Sm5Opcode::WaveActiveF16sum,
        SM5_OP_WAVE_ACTIVE_I16MUL => Sm5Opcode::WaveActiveI16mul,
        SM5_OP_WAVE_ACTIVE_F16MUL => Sm5Opcode::WaveActiveF16mul,
        SM5_OP_WAVE_ACTIVE_I16SMIN => Sm5Opcode::WaveActiveI16smin,
        SM5_OP_WAVE_ACTIVE_U16MIN => Sm5Opcode::WaveActiveU16min,
        SM5_OP_WAVE_ACTIVE_F16MIN => Sm5Opcode::WaveActiveF16min,
        SM5_OP_WAVE_ACTIVE_I16SMAX => Sm5Opcode::WaveActiveI16smax,
        SM5_OP_WAVE_ACTIVE_U16MAX => Sm5Opcode::WaveActiveU16max,
        SM5_OP_WAVE_ACTIVE_F16MAX => Sm5Opcode::WaveActiveF16max,
        SM5_OP_WAVE_ACTIVE_I16AND => Sm5Opcode::WaveActiveI16and,
        SM5_OP_WAVE_ACTIVE_I16OR => Sm5Opcode::WaveActiveI16or,
        SM5_OP_WAVE_ACTIVE_I16XOR => Sm5Opcode::WaveActiveI16xor,
        SM5_OP_WAVE_PREFIX_I16SUM => Sm5Opcode::WavePrefixI16sum,
        SM5_OP_WAVE_PREFIX_F16SUM => Sm5Opcode::WavePrefixF16sum,
        SM5_OP_WAVE_PREFIX_I16MUL => Sm5Opcode::WavePrefixI16mul,
        SM5_OP_WAVE_PREFIX_F16MUL => Sm5Opcode::WavePrefixF16mul,
        SM5_OP_WAVE_READ_LANE_AT_I16 => Sm5Opcode::WaveReadLaneAtI16,
        SM5_OP_WAVE_READ_LANE_AT_U16 => Sm5Opcode::WaveReadLaneAtU16,
        SM5_OP_WAVE_READ_LANE_AT_F16 => Sm5Opcode::WaveReadLaneAtF16,
        SM5_OP_WAVE_READ_LANE_FIRST_I16 => Sm5Opcode::WaveReadLaneFirstI16,
        SM5_OP_WAVE_READ_LANE_FIRST_U16 => Sm5Opcode::WaveReadLaneFirstU16,
        SM5_OP_WAVE_READ_LANE_FIRST_F16 => Sm5Opcode::WaveReadLaneFirstF16,
        SM5_OP_WAVE_MATCH => Sm5Opcode::WaveMatch,
        SM5_OP_QUAD_READ_ACROSS_X_64 => Sm5Opcode::QuadReadAcrossX64,
        SM5_OP_QUAD_READ_ACROSS_X_F64 => Sm5Opcode::QuadReadAcrossXF64,
        SM5_OP_QUAD_READ_ACROSS_Y_64 => Sm5Opcode::QuadReadAcrossY64,
        SM5_OP_QUAD_READ_ACROSS_Y_F64 => Sm5Opcode::QuadReadAcrossYF64,
        SM5_OP_QUAD_READ_ACROSS_DIAG_64 => Sm5Opcode::QuadReadAcrossDiag64,
        SM5_OP_QUAD_READ_ACROSS_DIAG_F64 => Sm5Opcode::QuadReadAcrossDiagF64,
        SM5_OP_QUAD_READ_LANE_AT_64 => Sm5Opcode::QuadReadLaneAt64,
        SM5_OP_QUAD_READ_LANE_AT_F64 => Sm5Opcode::QuadReadLaneAtF64,
        SM5_OP_QUAD_READ_ACROSS_X_I16 => Sm5Opcode::QuadReadAcrossXI16,
        SM5_OP_QUAD_READ_ACROSS_X_U16 => Sm5Opcode::QuadReadAcrossXU16,
        SM5_OP_QUAD_READ_ACROSS_X_F16 => Sm5Opcode::QuadReadAcrossXF16,
        SM5_OP_QUAD_READ_ACROSS_Y_I16 => Sm5Opcode::QuadReadAcrossYI16,
        SM5_OP_QUAD_READ_ACROSS_Y_U16 => Sm5Opcode::QuadReadAcrossYU16,
        SM5_OP_QUAD_READ_ACROSS_Y_F16 => Sm5Opcode::QuadReadAcrossYF16,
        SM5_OP_QUAD_READ_ACROSS_DIAG_I16 => Sm5Opcode::QuadReadAcrossDiagI16,
        SM5_OP_QUAD_READ_ACROSS_DIAG_U16 => Sm5Opcode::QuadReadAcrossDiagU16,
        SM5_OP_QUAD_READ_ACROSS_DIAG_F16 => Sm5Opcode::QuadReadAcrossDiagF16,
        SM5_OP_QUAD_READ_LANE_AT_I16 => Sm5Opcode::QuadReadLaneAtI16,
        SM5_OP_QUAD_READ_LANE_AT_U16 => Sm5Opcode::QuadReadLaneAtU16,
        SM5_OP_QUAD_READ_LANE_AT_F16 => Sm5Opcode::QuadReadLaneAtF16,
        SM5_OP_F32_TO_F64 => Sm5Opcode::F32ToF64,
        SM5_OP_F64_TO_F32 => Sm5Opcode::F64ToF32,
        SM5_OP_F64_TO_I32 => Sm5Opcode::F64ToI32,
        SM5_OP_F64_TO_U32 => Sm5Opcode::F64ToU32,
        SM5_OP_I32_TO_F64 => Sm5Opcode::I32ToF64,
        SM5_OP_U32_TO_F64 => Sm5Opcode::U32ToF64,
        SM5_OP_F64_TO_I64 => Sm5Opcode::F64ToI64,
        SM5_OP_F64_TO_U64 => Sm5Opcode::F64ToU64,
        SM5_OP_I64_TO_F64 => Sm5Opcode::I64ToF64,
        SM5_OP_U64_TO_F64 => Sm5Opcode::U64ToF64,
        SM5_OP_F32_TO_I64 => Sm5Opcode::F32ToI64,
        SM5_OP_F32_TO_U64 => Sm5Opcode::F32ToU64,
        SM5_OP_I64_TO_F32 => Sm5Opcode::I64ToF32,
        SM5_OP_U64_TO_F32 => Sm5Opcode::U64ToF32,
        SM5_OP_F64_NE_ZERO => Sm5Opcode::F64NeZero,
        SM5_OP_DADD => Sm5Opcode::Dadd,
        SM5_OP_DSUB => Sm5Opcode::Dsub,
        SM5_OP_DMUL => Sm5Opcode::Dmul,
        SM5_OP_DDIV => Sm5Opcode::Ddiv,
        SM5_OP_DREM => Sm5Opcode::Drem,
        SM5_OP_DNEG => Sm5Opcode::Dneg,
        SM5_OP_DEQ => Sm5Opcode::Deq,
        SM5_OP_DNE => Sm5Opcode::Dne,
        SM5_OP_DLT => Sm5Opcode::Dlt,
        SM5_OP_DLE => Sm5Opcode::Dle,
        SM5_OP_DGE => Sm5Opcode::Dge,
        SM5_OP_DGT => Sm5Opcode::Dgt,
        SM5_OP_DFMA => Sm5Opcode::Dfma,
        SM5_OP_DMIN => Sm5Opcode::Dmin,
        SM5_OP_DMAX => Sm5Opcode::Dmax,
        SM5_OP_DABS => Sm5Opcode::Dabs,
        SM5_OP_DRCP => Sm5Opcode::Drcp,
        SM5_OP_DSQRT => Sm5Opcode::Dsqrt,
        SM5_OP_DFLOOR => Sm5Opcode::Dfloor,
        SM5_OP_DCEIL => Sm5Opcode::Dceil,
        SM5_OP_DTRUNC => Sm5Opcode::Dtrunc,
        SM5_OP_DFRAC => Sm5Opcode::Dfrac,
        SM5_OP_RAY_QUERY_TRACE_RAY_INLINE => Sm5Opcode::RayQueryTraceRayInline,
        SM5_OP_RAY_QUERY_PROCEED => Sm5Opcode::RayQueryProceed,
        SM5_OP_RAY_QUERY_ABORT => Sm5Opcode::RayQueryAbort,
        SM5_OP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT => {
            Sm5Opcode::RayQueryCommitNonOpaqueTriangleHit
        }
        SM5_OP_RAY_QUERY_COMMITTED_STATUS => Sm5Opcode::RayQueryCommittedStatus,
        SM5_OP_RAY_QUERY_COMMITTED_RAY_T => Sm5Opcode::RayQueryCommittedRayT,
        SM5_OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS => {
            Sm5Opcode::RayQueryCommittedTriangleBarycentrics
        }
        SM5_OP_RAY_QUERY_COMMITTED_INSTANCE_ID => Sm5Opcode::RayQueryCommittedInstanceId,
        SM5_OP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX => Sm5Opcode::RayQueryCommittedPrimitiveIndex,
        SM5_OP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX => Sm5Opcode::RayQueryCommittedGeometryIndex,
        SM5_OP_RAY_QUERY_CANDIDATE_TYPE => Sm5Opcode::RayQueryCandidateType,
        SM5_OP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T => Sm5Opcode::RayQueryCandidateTriangleRayT,
        SM5_OP_CHECK_ACCESS_FULLY_MAPPED => Sm5Opcode::CheckAccessFullyMapped,
        SM5_OP_SPARSE_SAMPLE => Sm5Opcode::SparseSample,
        SM5_OP_SPARSE_SAMPLE_L => Sm5Opcode::SparseSampleL,
        SM5_OP_SPARSE_SAMPLE_B => Sm5Opcode::SparseSampleB,
        SM5_OP_SPARSE_SAMPLE_D => Sm5Opcode::SparseSampleD,
        SM5_OP_SPARSE_SAMPLE_C => Sm5Opcode::SparseSampleC,
        SM5_OP_SPARSE_SAMPLE_C_LZ => Sm5Opcode::SparseSampleCLz,
        SM5_OP_SPARSE_LD => Sm5Opcode::SparseLd,
        SM5_OP_SPARSE_GATHER4 => Sm5Opcode::SparseGather4,
        SM5_OP_SPARSE_GATHER4_C => Sm5Opcode::SparseGather4C,
        SM5_OP_SPARSE_GATHER4_PO => Sm5Opcode::SparseGather4Po,
        SM5_OP_SPARSE_GATHER4_PO_C => Sm5Opcode::SparseGather4PoC,
        SM5_OP_GATHER4_CONST_OFFSETS => Sm5Opcode::Gather4ConstOffsets,
        SM5_OP_GATHER4_CONST_OFFSETS_C => Sm5Opcode::Gather4ConstOffsetsC,
        SM5_OP_SPARSE_GATHER4_CONST_OFFSETS => Sm5Opcode::SparseGather4ConstOffsets,
        SM5_OP_SPARSE_GATHER4_CONST_OFFSETS_C => Sm5Opcode::SparseGather4ConstOffsetsC,
        SM5_OP_ATOMIC64_IADD => Sm5Opcode::Atomic64Iadd,
        SM5_OP_ATOMIC64_AND => Sm5Opcode::Atomic64And,
        SM5_OP_ATOMIC64_OR => Sm5Opcode::Atomic64Or,
        SM5_OP_ATOMIC64_XOR => Sm5Opcode::Atomic64Xor,
        SM5_OP_ATOMIC64_IMIN => Sm5Opcode::Atomic64Imin,
        SM5_OP_ATOMIC64_UMIN => Sm5Opcode::Atomic64Umin,
        SM5_OP_ATOMIC64_IMAX => Sm5Opcode::Atomic64Imax,
        SM5_OP_ATOMIC64_UMAX => Sm5Opcode::Atomic64Umax,
        SM5_OP_ATOMIC64_CMP_STORE => Sm5Opcode::Atomic64CmpStore,
        SM5_OP_IMM_ATOMIC64_IADD => Sm5Opcode::ImmAtomic64Iadd,
        SM5_OP_IMM_ATOMIC64_AND => Sm5Opcode::ImmAtomic64And,
        SM5_OP_IMM_ATOMIC64_OR => Sm5Opcode::ImmAtomic64Or,
        SM5_OP_IMM_ATOMIC64_XOR => Sm5Opcode::ImmAtomic64Xor,
        SM5_OP_IMM_ATOMIC64_EXCH => Sm5Opcode::ImmAtomic64Exch,
        SM5_OP_IMM_ATOMIC64_CMP_EXCH => Sm5Opcode::ImmAtomic64CmpExch,
        SM5_OP_IMM_ATOMIC64_IMIN => Sm5Opcode::ImmAtomic64Imin,
        SM5_OP_IMM_ATOMIC64_UMIN => Sm5Opcode::ImmAtomic64Umin,
        SM5_OP_IMM_ATOMIC64_IMAX => Sm5Opcode::ImmAtomic64Imax,
        SM5_OP_IMM_ATOMIC64_UMAX => Sm5Opcode::ImmAtomic64Umax,
        other => Sm5Opcode::Unknown(other),
    }
}

const MAX_OPERAND_NESTING: usize = 8;

fn parse_operand(
    words: &[u32],
    cursor: &mut usize,
    stage: DxbcProgramStage,
) -> Result<Sm5Operand, AlError> {
    parse_operand_depth(words, cursor, stage, 0)
}

fn parse_operand_depth(
    words: &[u32],
    cursor: &mut usize,
    stage: DxbcProgramStage,
    depth: usize,
) -> Result<Sm5Operand, AlError> {
    if depth >= MAX_OPERAND_NESTING {
        return Err(AlError::parse(
            "shader::dxbc",
            "SM5 nested relative operand depth exceeds safety limit",
        ));
    }
    let token = *words
        .get(*cursor)
        .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 operand token"))?;
    *cursor += 1;

    let num_components = match token & 0x3 {
        0 => 0,
        1 => 1,
        2 => 4,
        _ => {
            return Err(AlError::parse(
                "shader::dxbc",
                "unsupported SM5 N-component operand",
            ));
        }
    };
    let sel_mode = (token >> 2) & 0x3;
    let mut write_mask = 0xFu8;
    let mut swizzle = [0u8, 1, 2, 3];
    if num_components == 4 {
        match sel_mode {
            0 => {
                write_mask = ((token >> 4) & 0xF) as u8;
            }
            1 => {
                let s = (token >> 4) & 0xFF;
                swizzle = [
                    (s & 0x3) as u8,
                    ((s >> 2) & 0x3) as u8,
                    ((s >> 4) & 0x3) as u8,
                    ((s >> 6) & 0x3) as u8,
                ];
            }
            2 => {
                let c = ((token >> 4) & 0x3) as u8;
                swizzle = [c, c, c, c];
                write_mask = 1u8 << c;
            }
            _ => {}
        }
    }

    let reg_raw = ((token >> 12) & 0xFF) as u8;
    let reg_type = Sm5RegType::from_raw(reg_raw);
    let index_dim = ((token >> 20) & 0x3) as usize;
    let ext = (token >> 31) != 0;

    let mut negate = false;
    let mut abs = false;
    if ext {
        let mut more = true;
        while more {
            let ext_tok = *words
                .get(*cursor)
                .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 extended operand"))?;
            *cursor += 1;
            let ext_type = ext_tok & 0x3F;
            if ext_type == 1 {
                let mods = (ext_tok >> 6) & 0xFF;
                negate = (mods & 0x1) != 0;
                abs = (mods & 0x2) != 0;
            }
            more = (ext_tok >> 31) != 0;
        }
    }

    let mut indices = Vec::with_capacity(index_dim);
    let mut rel_index = None;
    let mut rel_index_dim = None;
    for dim in 0..index_dim {
        let rep = (token >> (22 + dim * 3)) & 0x7;
        // Spec: https://microsoft.github.io/DirectX-Specs/d3d/archive/D3D11_3_FunctionalSpec.htm
        // GS inputs can select a vertex dynamically. Sm5Operand retains only immediate
        // indices, so discarding the relative term here would select the wrong vertex.
        if stage == DxbcProgramStage::Geometry
            && reg_type == Sm5RegType::Input
            && matches!(rep, 2 | 3)
        {
            return Err(AlError::new(
                al_core::ErrorKind::Unsupported,
                "shader::dxbc",
                "relative GS input addressing requires dynamic index lowering",
            ));
        }
        match rep {
            0 => {
                let idx = *words
                    .get(*cursor)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 imm32 index"))?;
                *cursor += 1;
                indices.push(idx);
            }
            2 => {
                // Relative indexing `[reg]`
                let rel = parse_operand_depth(words, cursor, stage, depth + 1)?;
                rel_index = Some(Box::new(rel));
                rel_index_dim = Some(dim as u8);
                indices.push(0);
            }
            3 => {
                // Spec: D3D10_SB_OPERAND_INDEX_IMMEDIATE32_PLUS_RELATIVE encodes imm32 FIRST,
                // followed by the nested relative operand token.
                let idx = *words.get(*cursor).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "truncated SM5 relative offset")
                })?;
                *cursor += 1;
                let rel = parse_operand_depth(words, cursor, stage, depth + 1)?;
                rel_index = Some(Box::new(rel));
                rel_index_dim = Some(dim as u8);
                indices.push(idx);
            }
            _ => {
                return Err(AlError::parse(
                    "shader::dxbc",
                    format!("unsupported SM5 operand index representation {rep}"),
                ));
            }
        }
    }

    let mut imm32 = [0u32; 4];
    if reg_type == Sm5RegType::Immediate32 {
        let count = usize::from(num_components.max(1));
        for slot in imm32.iter_mut().take(count) {
            *slot = *words.get(*cursor).ok_or_else(|| {
                AlError::parse("shader::dxbc", "truncated SM5 immediate32 literal")
            })?;
            *cursor += 1;
        }
        if count == 1 {
            imm32 = [imm32[0]; 4];
        }
    }

    Ok(Sm5Operand {
        reg_type,
        num_components,
        write_mask,
        swizzle,
        indices,
        imm32,
        negate,
        abs,
        rel_index,
        rel_index_dim,
    })
}

/// Decodes an SM4/SM5 (`SHEX`/`SHDR`) chunk payload into a structured [`Sm5Program`].
pub fn parse_sm5_program(payload: &[u8]) -> Result<Sm5Program, AlError> {
    if payload.len() > MAX_CONTAINER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "SHEX/SHDR payload exceeds 16 MiB cap ({} bytes)",
                payload.len()
            ),
        ));
    }
    if payload.len() < 8 || (payload.len() % 4) != 0 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid SHEX/SHDR byte length {}", payload.len()),
        ));
    }
    let word_count = payload.len() / 4;
    let mut words = Vec::with_capacity(word_count);
    for chunk in payload.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let ver = words[0];
    let declared_len = words[1] as usize;
    if declared_len < 2 || declared_len > words.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "SHEX/SHDR declared dword length {} out of bounds ({} available)",
                declared_len,
                words.len()
            ),
        ));
    }
    let stage = DxbcProgramStage::from_raw((ver >> 16) as u16)?;
    let sm_major = ((ver >> 4) & 0xF) as u8;
    let sm_minor = (ver & 0xF) as u8;

    let mut instructions = Vec::new();
    let mut pc = 2usize;
    while pc < declared_len {
        if instructions.len() >= MAX_SM5_INSTRUCTIONS {
            return Err(AlError::parse(
                "shader::dxbc",
                "SM5 instruction count exceeds safety limit",
            ));
        }
        let op_tok = words[pc];
        let raw_opcode = (op_tok & 0x7FF) as u16;
        let opcode = decode_opcode(raw_opcode);
        let saturate = ((op_tok >> 13) & 0x1) != 0;
        let mut inst_len = ((op_tok >> 24) & 0x7F) as usize;
        // Spec: D3D10_SB_OPCODE_CUSTOMDATA (0x35) stores its DWORD length in `words[pc + 1]`
        // (bits [30:24] of `op_tok` are 0). Also tolerate legacy 0x6B length-in-word[1] encoding.
        if (raw_opcode == SM5_OP_CUSTOMDATA || raw_opcode == 0x6B) && inst_len == 0 {
            inst_len = *words
                .get(pc + 1)
                .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 CUSTOMDATA length"))?
                as usize;
            if inst_len < 2 || inst_len > declared_len - pc {
                return Err(AlError::parse(
                    "shader::dxbc",
                    format!(
                        "SM5 CUSTOMDATA at dword {pc} has invalid length {inst_len} (program len {declared_len})"
                    ),
                ));
            }
            instructions.push(Sm5Instruction {
                opcode,
                saturate: false,
                raw_words: words[pc..pc + inst_len].to_vec(),
                operands: Vec::new(),
                scalar_args: Vec::new(),
            });
            pc += inst_len;
            continue;
        }
        if inst_len == 0 || inst_len > declared_len - pc {
            return Err(AlError::parse(
                "shader::dxbc",
                format!(
                    "SM5 instruction at dword {pc} has invalid length {inst_len} (program len {declared_len})"
                ),
            ));
        }
        let raw_words = words[pc..pc + inst_len].to_vec();
        let mut cursor = pc + 1;
        let mut ext_more = (op_tok >> 31) != 0;
        while ext_more {
            let ext = *words
                .get(cursor)
                .filter(|_| cursor < pc + inst_len)
                .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 extended opcode"))?;
            cursor += 1;
            ext_more = (ext >> 31) != 0;
        }

        let inst_end = pc + inst_len;
        let mut operands = Vec::new();
        let mut scalar_args = Vec::new();
        match opcode {
            Sm5Opcode::DclGlobalFlags
            | Sm5Opcode::HsDecls
            | Sm5Opcode::HsControlPointPhase
            | Sm5Opcode::HsForkPhase
            | Sm5Opcode::HsJoinPhase
            | Sm5Opcode::DclInputControlPointCount
            | Sm5Opcode::DclOutputControlPointCount
            | Sm5Opcode::DclTessellatorDomain
            | Sm5Opcode::DclTessellatorPartitioning
            | Sm5Opcode::DclTessellatorOutputPrimitive
            | Sm5Opcode::Ret
            | Sm5Opcode::Emit
            | Sm5Opcode::Cut
            | Sm5Opcode::Break
            | Sm5Opcode::Continue
            | Sm5Opcode::Default
            | Sm5Opcode::Else
            | Sm5Opcode::Endif
            | Sm5Opcode::Endloop
            | Sm5Opcode::Endswitch
            | Sm5Opcode::Loop
            | Sm5Opcode::Nop
            | Sm5Opcode::Sync => {}
            Sm5Opcode::DclTemps
            | Sm5Opcode::DclIndexableTemp
            | Sm5Opcode::DclThreadGroup
            | Sm5Opcode::DclGsInputPrimitive
            | Sm5Opcode::DclOutputTopology
            | Sm5Opcode::DclMaxOutputVertexCount
            | Sm5Opcode::DclGsInstanceCount
            | Sm5Opcode::DclHsMaxTessfactor
            | Sm5Opcode::DclHsForkPhaseInstanceCount
            | Sm5Opcode::DclHsJoinPhaseInstanceCount => {
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            Sm5Opcode::DclIndexRange => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor, stage)?);
                }
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            Sm5Opcode::DclConstantBuffer | Sm5Opcode::DclSampler => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor, stage)?);
                }
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            Sm5Opcode::DclResource | Sm5Opcode::DclUavTyped => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor, stage)?);
                }
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            Sm5Opcode::DclResourceRaw
            | Sm5Opcode::DclUavRaw
            | Sm5Opcode::DclTgsmRaw
            | Sm5Opcode::DclResourceStructured
            | Sm5Opcode::DclUavStructured
            | Sm5Opcode::DclTgsmStructured => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor, stage)?);
                }
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            Sm5Opcode::DclInput | Sm5Opcode::DclInputPs | Sm5Opcode::DclOutput => {
                if cursor < inst_end {
                    let operand = parse_operand(&words[..inst_end], &mut cursor, stage)?;
                    if operand.reg_type == Sm5RegType::GsInstanceId
                        && (opcode != Sm5Opcode::DclInput
                            || operand.num_components != 1
                            || cursor != inst_end)
                    {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "expected a single scalar dcl_input vGSInstanceID",
                        ));
                    }
                    operands.push(operand);
                }
            }
            Sm5Opcode::DclInputSgv
            | Sm5Opcode::DclInputSiv
            | Sm5Opcode::DclInputPsSgv
            | Sm5Opcode::DclInputPsSiv
            | Sm5Opcode::DclOutputSgv
            | Sm5Opcode::DclOutputSiv => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor, stage)?);
                }
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            _ => {
                while cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor, stage)?);
                }
            }
        }

        instructions.push(Sm5Instruction {
            opcode,
            saturate,
            raw_words,
            operands,
            scalar_args,
        });
        pc = inst_end;
    }

    Ok(Sm5Program {
        stage,
        sm_major,
        sm_minor,
        dword_count: declared_len as u32,
        instructions,
    })
}

/// Lowers a parsed [`DxbcContainer`] (with `SHEX`/`SHDR` SM5 or `DXIL` SM6 bitcode) into
/// a validated SPIR-V 1.5 binary for `wave_target`.
pub fn lower_dxbc_to_spirv(
    container: &DxbcContainer,
    name: &str,
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledDxbcShader, AlError> {
    if container.sm5_program.is_some() {
        let lowered =
            crate::sm5_spirv::lower_sm5_dxbc_to_spirv(container, name, wave_target, recorder)?;
        return Ok(CompiledDxbcShader {
            name: name.to_owned(),
            stage: lowered.stage,
            wave_target,
            decoded_instruction_count: container
                .sm5_program
                .as_ref()
                .map_or(0, |p| p.instructions.len()),
            lowered_ir_ops: lowered.lowered_ops,
            has_dxil: container.dxil_info.is_some(),
            bindings: lowered.bindings,
            workgroup_size: lowered.workgroup_size,
            input_signature: container.input_signature.clone(),
            output_signature: container.output_signature.clone(),
            spirv: lowered.spirv,
        });
    }
    if container.dxil_info.is_some() {
        let lowered =
            crate::dxil::lower_dxil_container_to_spirv(container, name, wave_target, recorder)?;
        return Ok(CompiledDxbcShader {
            name: name.to_owned(),
            stage: lowered.stage,
            wave_target,
            decoded_instruction_count: lowered.decoded_instructions,
            lowered_ir_ops: lowered.lowered_ops,
            has_dxil: true,
            bindings: lowered.bindings,
            workgroup_size: lowered.workgroup_size,
            input_signature: container.input_signature.clone(),
            output_signature: container.output_signature.clone(),
            spirv: lowered.spirv,
        });
    }
    Err(AlError::parse(
        "shader::dxbc",
        "DXBC container missing SHEX/SHDR and DXIL chunks",
    ))
}

/// Parses raw DXBC container bytes, lowers to SPIR-V 1.5, and caches/reloads the
/// validated binary seamlessly through [`LocalShaderCache`] (`ALSC v2`) when provided.
pub fn compile_dxbc_to_spirv(
    dxbc_bytes: &[u8],
    shader_name: &str,
    wave_target: WaveTarget,
    cache: Option<&LocalShaderCache>,
    device_ids: (u32, u32, u32),
    recorder: Option<&FlightRecorder>,
) -> Result<(CompiledDxbcShader, Option<CachedShaderArtifact>), AlError> {
    let container = parse_dxbc_container(dxbc_bytes)?;
    compile_dxbc_container_with_cache(
        &container,
        dxbc_bytes,
        shader_name,
        wave_target,
        cache,
        device_ids,
        recorder,
    )
}

/// Shared DXBC/DXIL container lowering + `LocalShaderCache` driver used by both
/// [`compile_dxbc_to_spirv`] and [`crate::dxil::compile_dxil_to_spirv`].
pub(crate) fn compile_dxbc_container_with_cache(
    container: &DxbcContainer,
    source_bytes: &[u8],
    shader_name: &str,
    wave_target: WaveTarget,
    cache: Option<&LocalShaderCache>,
    device_ids: (u32, u32, u32),
    recorder: Option<&FlightRecorder>,
) -> Result<(CompiledDxbcShader, Option<CachedShaderArtifact>), AlError> {
    let is_sm5 = container.sm5_program.is_some();
    let has_dxil = container.dxil_info.is_some();
    let mut decoded_instruction_count = container
        .sm5_program
        .as_ref()
        .map_or(0, |p| p.instructions.len());
    let (stage, source_tag) = if is_sm5 {
        let st = container
            .sm5_program
            .as_ref()
            .unwrap()
            .stage
            .to_shader_stage()
            .map_err(|msg| {
                AlError::new(
                    al_core::ErrorKind::Unsupported,
                    "shader::dxbc",
                    format!("unsupported DXBC stage `{msg}`"),
                )
            })?;
        (st, "DXBC-SM5-V8")
    } else if has_dxil {
        let (dxil_stage, _wg, _bindings) =
            crate::dxil::extract_dxil_spirv_bindings_and_wg(container)?;
        (dxil_stage, "DXBC-DXIL-V12")
    } else {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXBC container missing SHEX/SHDR and DXIL chunks",
        ));
    };

    if let Some(cache_ref) = cache {
        let key_in = ShaderCacheBytesKeyInput {
            source_tag,
            source_bytes,
            wave_target,
            compiler_version: DEFAULT_COMPILER_VERSION,
            device_vendor_id: device_ids.0,
            device_id: device_ids.1,
            driver_version: device_ids.2,
        };
        let mut lowered_ir_ops = 0usize;
        let artifact = cache_ref.load_or_compile_bytes(shader_name, &key_in, recorder, || {
            let compiled = lower_dxbc_to_spirv(container, shader_name, wave_target, recorder)?;
            lowered_ir_ops = compiled.lowered_ir_ops;
            Ok((
                compiled.decoded_instruction_count,
                compiled.spirv.words,
                compiled.spirv.validation,
            ))
        })?;
        let validation = validate_spirv(&artifact.spirv_words)?;
        if !is_sm5 {
            decoded_instruction_count = artifact.rdna2_instruction_count;
        }
        let (bindings, workgroup_size) = if is_sm5 {
            (
                extract_dxbc_spirv_bindings(container),
                extract_dxbc_workgroup_size(container),
            )
        } else {
            let (_st, wg, b) = crate::dxil::extract_dxil_spirv_bindings_and_wg(container)?;
            (b, wg)
        };
        let compiled = CompiledDxbcShader {
            name: shader_name.to_owned(),
            stage,
            wave_target,
            decoded_instruction_count,
            lowered_ir_ops,
            has_dxil,
            bindings,
            workgroup_size,
            input_signature: container.input_signature.clone(),
            output_signature: container.output_signature.clone(),
            spirv: SpirvCompileResult {
                words: artifact.spirv_words.clone(),
                validation,
            },
        };
        return Ok((compiled, Some(artifact)));
    }

    let compiled = lower_dxbc_to_spirv(container, shader_name, wave_target, recorder)?;
    Ok((compiled, None))
}

// ---- Pure-Rust DXBC Container & SM5.0 Synthetic Program Builders ----

/// Packs arbitrary named chunks into a standard Microsoft `DXBC` container.
#[must_use]
pub fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_and_offsets = DXBC_HEADER_BYTES + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_and_offsets;
    for &(_fourcc, payload) in chunks {
        offsets.push(cursor as u32);
        cursor += 8 + payload.len();
    }
    let total_size = cursor as u32;
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(&DXBC_MAGIC);
    // Deterministic 128-bit digest tag over container body (parsed cleanly as MD5 field)
    let mut body = Vec::with_capacity(cursor.saturating_sub(20));
    body.extend_from_slice(&1u16.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&total_size.to_le_bytes());
    body.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in &offsets {
        body.extend_from_slice(&off.to_le_bytes());
    }
    for &(fourcc, payload) in chunks {
        body.extend_from_slice(fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
    }
    let digest = al_core::sha256(&body);
    out.extend_from_slice(&digest[..16]);
    out.extend_from_slice(&body);
    out
}

/// Encodes an `ISGN` or `OSGN` chunk payload from `(semantic_name, index, sysval, comp_type, reg, mask)`.
#[must_use]
pub fn encode_dxbc_signature_chunk(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let header_off = 8usize;
    let table_len = elements.len() * 24;
    let mut strings = Vec::new();
    let mut name_offsets = Vec::with_capacity(elements.len());
    for &(name, _, _, _, _, _) in elements {
        name_offsets.push((header_off + table_len + strings.len()) as u32);
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
    }
    while (header_off + table_len + strings.len()) % 4 != 0 {
        strings.push(0);
    }
    let mut out = Vec::with_capacity(header_off + table_len + strings.len());
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    out.extend_from_slice(&(header_off as u32).to_le_bytes());
    for (i, &(_, sem_idx, sysval, comp_ty, reg, mask)) in elements.iter().enumerate() {
        out.extend_from_slice(&name_offsets[i].to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sysval.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(mask);
        out.push(mask);
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&strings);
    out
}

/// Encodes a standard `RDEF` chunk payload containing constant buffers, resource bindings, and creator string.
#[must_use]
pub fn encode_dxbc_rdef_chunk(
    cbs: &[DxbcConstantBufferDesc],
    rbs: &[DxbcResourceBindingDesc],
    program_type: u16,
    creator: &str,
) -> Vec<u8> {
    let header_len = 28usize;
    let cb_offset = if cbs.is_empty() { 0 } else { header_len };
    let rb_start = header_len + cbs.len() * 24;
    let rb_offset = if rbs.is_empty() { 0 } else { rb_start };
    let str_base = rb_start + rbs.len() * 32;

    let mut strings = Vec::new();
    let mut push_str = |s: &str| -> u32 {
        let off = (str_base + strings.len()) as u32;
        strings.extend_from_slice(s.as_bytes());
        strings.push(0);
        off
    };

    let cb_name_offs: Vec<u32> = cbs.iter().map(|c| push_str(&c.name)).collect();
    let rb_name_offs: Vec<u32> = rbs.iter().map(|r| push_str(&r.name)).collect();
    let creator_off = push_str(creator);
    while (str_base + strings.len()) % 4 != 0 {
        strings.push(0);
    }

    let mut out = Vec::with_capacity(str_base + strings.len());
    out.extend_from_slice(&(cbs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(cb_offset as u32).to_le_bytes());
    out.extend_from_slice(&(rbs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(rb_offset as u32).to_le_bytes());
    let target_ver = (u32::from(program_type) << 16) | 0x0500;
    out.extend_from_slice(&target_ver.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&creator_off.to_le_bytes());

    for (i, cb) in cbs.iter().enumerate() {
        out.extend_from_slice(&cb_name_offs[i].to_le_bytes());
        out.extend_from_slice(&cb.buffer_type.to_le_bytes());
        out.extend_from_slice(&cb.variables.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&cb.size_bytes.to_le_bytes());
        out.extend_from_slice(&cb.flags.to_le_bytes());
    }
    for (i, rb) in rbs.iter().enumerate() {
        out.extend_from_slice(&rb_name_offs[i].to_le_bytes());
        out.extend_from_slice(&rb.shader_input_type.to_le_bytes());
        out.extend_from_slice(&rb.return_type.to_le_bytes());
        out.extend_from_slice(&rb.dimension.to_le_bytes());
        out.extend_from_slice(&rb.num_samples.to_le_bytes());
        out.extend_from_slice(&rb.bind_point.to_le_bytes());
        out.extend_from_slice(&rb.bind_count.to_le_bytes());
        out.extend_from_slice(&rb.flags.to_le_bytes());
    }
    out.extend_from_slice(&strings);
    out
}

/// Encodes an SM5.1 (`RD11`) `RDEF` chunk payload with per-resource register space and symbol ID.
#[must_use]
pub(crate) fn encode_dxbc_rdef_chunk_sm51(
    cbs: &[DxbcConstantBufferDesc],
    rbs: &[(DxbcResourceBindingDesc, u32, u32)],
    program_type: u16,
    creator: &str,
) -> Vec<u8> {
    let header_len = 60usize;
    let cb_offset = if cbs.is_empty() { 0 } else { header_len };
    let rb_start = header_len + cbs.len() * 24;
    let rb_offset = if rbs.is_empty() { 0 } else { rb_start };
    let str_base = rb_start + rbs.len() * 40;

    let mut strings = Vec::new();
    let mut push_str = |s: &str| -> u32 {
        let off = (str_base + strings.len()) as u32;
        strings.extend_from_slice(s.as_bytes());
        strings.push(0);
        off
    };

    let cb_name_offs: Vec<u32> = cbs.iter().map(|c| push_str(&c.name)).collect();
    let rb_name_offs: Vec<u32> = rbs.iter().map(|(r, _, _)| push_str(&r.name)).collect();
    let creator_off = push_str(creator);
    while (str_base + strings.len()) % 4 != 0 {
        strings.push(0);
    }

    let mut out = Vec::with_capacity(str_base + strings.len());
    out.extend_from_slice(&(cbs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(cb_offset as u32).to_le_bytes());
    out.extend_from_slice(&(rbs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(rb_offset as u32).to_le_bytes());
    let target_ver = (u32::from(program_type) << 16) | 0x0501;
    out.extend_from_slice(&target_ver.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&creator_off.to_le_bytes());
    out.extend_from_slice(b"RD11");
    out.extend_from_slice(&(header_len as u32).to_le_bytes());
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&36u32.to_le_bytes());
    out.extend_from_slice(&12u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    for (i, cb) in cbs.iter().enumerate() {
        out.extend_from_slice(&cb_name_offs[i].to_le_bytes());
        out.extend_from_slice(&cb.buffer_type.to_le_bytes());
        out.extend_from_slice(&cb.variables.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&cb.size_bytes.to_le_bytes());
        out.extend_from_slice(&cb.flags.to_le_bytes());
    }
    for (i, (rb, space, u_id)) in rbs.iter().enumerate() {
        out.extend_from_slice(&rb_name_offs[i].to_le_bytes());
        out.extend_from_slice(&rb.shader_input_type.to_le_bytes());
        out.extend_from_slice(&rb.return_type.to_le_bytes());
        out.extend_from_slice(&rb.dimension.to_le_bytes());
        out.extend_from_slice(&rb.num_samples.to_le_bytes());
        out.extend_from_slice(&rb.bind_point.to_le_bytes());
        out.extend_from_slice(&rb.bind_count.to_le_bytes());
        out.extend_from_slice(&rb.flags.to_le_bytes());
        out.extend_from_slice(&space.to_le_bytes());
        out.extend_from_slice(&u_id.to_le_bytes());
    }
    out.extend_from_slice(&strings);
    out
}

/// Builds a canonical SM5.0 Vertex Shader `DXBC` container matching `al-rhi`'s
/// 3D vertex interface (`POSITION` loc 0, `TEXCOORD0` loc 1, `COLOR0` loc 2 -> `SV_Position`,
/// `TEXCOORD0`, `COLOR0`) using real `dcl_input`, `dcl_output_siv`, `dcl_output`, `mov`, `min`, `max`, `ret`.
#[must_use]
pub fn build_m8_3d_vertex_dxbc() -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
        ("COLOR", 0, 0, 3, 2, 0x0F),
    ]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
        ("COLOR", 0, 0, 3, 2, 0x0F),
    ]);

    // Exact SM5.0 vs_5_0 words:
    // dcl_globalFlags refactoringAllowed
    // dcl_input v0.xyzw; dcl_input v1.xy; dcl_input v2.xyzw
    // dcl_output_siv o0.xyzw, position; dcl_output o1.xy; dcl_output o2.xyzw
    // mov o0.xyzw, v0.xyzw
    // mov o1.xy, v1.xyxx
    // mov_sat o2.xyzw, v2.xyzw
    // ret
    let shex_words: Vec<u32> = vec![
        0x0001_0050,
        0, // length placeholder
        0x0100_086A,
        0x0300_005F,
        0x0010_10F2,
        0,
        0x0300_005F,
        0x0010_1032,
        1,
        0x0300_005F,
        0x0010_10F2,
        2,
        0x0400_0067,
        0x0010_20F2,
        0,
        1,
        0x0300_0065,
        0x0010_2032,
        1,
        0x0300_0065,
        0x0010_20F2,
        2,
        0x0500_0036,
        0x0010_20F2,
        0,
        0x0010_1E46,
        0,
        0x0500_0036,
        0x0010_2032,
        1,
        0x0010_1046,
        1,
        0x0500_2036,
        0x0010_20F2,
        2,
        0x0010_1E46,
        2,
        0x0100_003E,
    ];
    let shex = finalize_shex_words(shex_words);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Builds a canonical SM5.0 Pixel Shader `DXBC` container matching `al-rhi`'s
/// 3D textured+lit fragment interface (`TEXCOORD0` loc 0, `COLOR0` loc 1, `t0`, `s0` -> `SV_Target`)
/// using real `dcl_sampler`, `dcl_resource`, `dcl_input_ps`, `dcl_output`, `dcl_temps`, `sample`, `mul_sat`, `ret`.
#[must_use]
pub fn build_m8_3d_pixel_dxbc() -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
        ("COLOR", 0, 0, 3, 2, 0x0F),
    ]);
    // Spec: d3dcommon.h D3D_NAME_TARGET = 64 (68 is DEPTH_LESS_EQUAL).
    let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 64, 3, 0, 0x0F)]);

    let shex_words: Vec<u32> = vec![
        0x0000_0050,
        0,
        0x0100_086A,
        0x0300_005A,
        0x0010_6000,
        0, // dcl_sampler s0
        0x0400_1858,
        0x0010_7000,
        0,
        0x0000_5555, // dcl_resource_texture2d (float4) t0
        0x0300_1062,
        0x0010_1032,
        1, // dcl_input_ps linear v1.xy
        0x0300_1062,
        0x0010_10F2,
        2, // dcl_input_ps linear v2.xyzw
        0x0300_0065,
        0x0010_20F2,
        0, // dcl_output o0.xyzw
        0x0200_0068,
        1, // dcl_temps 1
        // sample r0.xyzw, v1.xyxx, t0.xyzw, s0
        0x0900_0045,
        0x0010_00F2,
        0,
        0x0010_1046,
        1,
        0x0010_7E46,
        0,
        0x0010_6000,
        0,
        // mul_sat o0.xyzw, r0.xyzw, v2.xyzw
        0x0700_2038,
        0x0010_20F2,
        0,
        0x0010_0E46,
        0,
        0x0010_1E46,
        2,
        0x0100_003E,
    ];
    let shex = finalize_shex_words(shex_words);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Builds a canonical SM5.0 Compute Shader `DXBC` container (`cb0`, `t0`, `u0`, `vThreadID.x`,
/// `ld_structured`, `mad`, `store_structured`, `ret`) matching `cs_5_0` bytecode layout.
#[must_use]
pub fn build_m8_compute_mad_dxbc() -> Vec<u8> {
    let shex_words: Vec<u32> = vec![
        0x0005_0050,
        0,
        0x0100_086A,
        0x0400_0059,
        0x0020_8E46,
        0,
        1, // dcl_constantbuffer CB0[1]
        0x0400_00A2,
        0x0010_7000,
        0,
        4, // dcl_resource_structured t0, 4
        0x0400_009E,
        0x0011_E000,
        0,
        4, // dcl_uav_structured u0, 4
        0x0200_005F,
        0x0002_0012, // dcl_input vThreadID.x
        0x0200_0068,
        1, // dcl_temps 1
        0x0400_009B,
        64,
        1,
        1, // dcl_thread_group 64, 1, 1
        // ld_structured r0.x, vThreadID.x, l(0), t0.xxxx
        0x0800_00A7,
        0x0010_0012,
        0,
        0x0002_000A,
        0x0000_4001,
        0,
        0x0010_7006,
        0,
        // mad r0.x, r0.x, cb0[0].x, cb0[0].y
        0x0B00_0032,
        0x0010_0012,
        0,
        0x0010_000A,
        0,
        0x0020_800A,
        0,
        0,
        0x0020_801A,
        0,
        0,
        // store_structured u0.x, vThreadID.x, l(0), r0.x
        0x0800_00A8,
        0x0011_E012,
        0,
        0x0002_000A,
        0x0000_4001,
        0,
        0x0010_000A,
        0,
        0x0100_003E,
    ];
    let shex = finalize_shex_words(shex_words);
    build_dxbc_container(&[(b"SHEX", &shex)])
}

fn finalize_shex_words(mut words: Vec<u32>) -> Vec<u8> {
    words[1] = words.len() as u32;
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[cfg(test)]
pub(crate) fn spec_audit_sm5_opcodes() -> Vec<(&'static str, u16)> {
    vec![
        ("SM5_OP_ADD", SM5_OP_ADD),
        ("SM5_OP_AND", SM5_OP_AND),
        ("SM5_OP_BREAK", SM5_OP_BREAK),
        ("SM5_OP_BREAKC", SM5_OP_BREAKC),
        ("SM5_OP_CASE", SM5_OP_CASE),
        ("SM5_OP_CONTINUE", SM5_OP_CONTINUE),
        ("SM5_OP_CONTINUEC", SM5_OP_CONTINUEC),
        ("SM5_OP_CUT", SM5_OP_CUT),
        ("SM5_OP_DEFAULT", SM5_OP_DEFAULT),
        ("SM5_OP_DERIV_RTX", SM5_OP_DERIV_RTX),
        ("SM5_OP_DERIV_RTY", SM5_OP_DERIV_RTY),
        ("SM5_OP_DISCARD", SM5_OP_DISCARD),
        ("SM5_OP_DIV", SM5_OP_DIV),
        ("SM5_OP_DP2", SM5_OP_DP2),
        ("SM5_OP_DP3", SM5_OP_DP3),
        ("SM5_OP_DP4", SM5_OP_DP4),
        ("SM5_OP_ELSE", SM5_OP_ELSE),
        ("SM5_OP_EMIT", SM5_OP_EMIT),
        ("SM5_OP_EMIT_THEN_CUT", SM5_OP_EMIT_THEN_CUT),
        ("SM5_OP_ENDIF", SM5_OP_ENDIF),
        ("SM5_OP_ENDLOOP", SM5_OP_ENDLOOP),
        ("SM5_OP_ENDSWITCH", SM5_OP_ENDSWITCH),
        ("SM5_OP_EQ", SM5_OP_EQ),
        ("SM5_OP_EXP", SM5_OP_EXP),
        ("SM5_OP_FRC", SM5_OP_FRC),
        ("SM5_OP_FTOI", SM5_OP_FTOI),
        ("SM5_OP_FTOU", SM5_OP_FTOU),
        ("SM5_OP_GE", SM5_OP_GE),
        ("SM5_OP_IADD", SM5_OP_IADD),
        ("SM5_OP_IF", SM5_OP_IF),
        ("SM5_OP_IEQ", SM5_OP_IEQ),
        ("SM5_OP_IGE", SM5_OP_IGE),
        ("SM5_OP_ILT", SM5_OP_ILT),
        ("SM5_OP_IMAD", SM5_OP_IMAD),
        ("SM5_OP_IMAX", SM5_OP_IMAX),
        ("SM5_OP_IMIN", SM5_OP_IMIN),
        ("SM5_OP_IMUL", SM5_OP_IMUL),
        ("SM5_OP_INE", SM5_OP_INE),
        ("SM5_OP_INEG", SM5_OP_INEG),
        ("SM5_OP_ISHL", SM5_OP_ISHL),
        ("SM5_OP_ISHR", SM5_OP_ISHR),
        ("SM5_OP_ITOF", SM5_OP_ITOF),
        ("SM5_OP_LD", SM5_OP_LD),
        ("SM5_OP_LD_MS", SM5_OP_LD_MS),
        ("SM5_OP_LOG", SM5_OP_LOG),
        ("SM5_OP_LOOP", SM5_OP_LOOP),
        ("SM5_OP_LT", SM5_OP_LT),
        ("SM5_OP_MAD", SM5_OP_MAD),
        ("SM5_OP_MIN", SM5_OP_MIN),
        ("SM5_OP_MAX", SM5_OP_MAX),
        ("SM5_OP_CUSTOMDATA", SM5_OP_CUSTOMDATA),
        ("SM5_OP_MOV", SM5_OP_MOV),
        ("SM5_OP_MOVC", SM5_OP_MOVC),
        ("SM5_OP_MUL", SM5_OP_MUL),
        ("SM5_OP_NE", SM5_OP_NE),
        ("SM5_OP_NOP", SM5_OP_NOP),
        ("SM5_OP_NOT", SM5_OP_NOT),
        ("SM5_OP_OR", SM5_OP_OR),
        ("SM5_OP_RESINFO", SM5_OP_RESINFO),
        ("SM5_OP_RET", SM5_OP_RET),
        ("SM5_OP_RETC", SM5_OP_RETC),
        ("SM5_OP_ROUND_NE", SM5_OP_ROUND_NE),
        ("SM5_OP_ROUND_NI", SM5_OP_ROUND_NI),
        ("SM5_OP_ROUND_PI", SM5_OP_ROUND_PI),
        ("SM5_OP_ROUND_Z", SM5_OP_ROUND_Z),
        ("SM5_OP_RSQ", SM5_OP_RSQ),
        ("SM5_OP_SAMPLE", SM5_OP_SAMPLE),
        ("SM5_OP_SAMPLE_C", SM5_OP_SAMPLE_C),
        ("SM5_OP_SAMPLE_C_LZ", SM5_OP_SAMPLE_C_LZ),
        ("SM5_OP_SAMPLE_L", SM5_OP_SAMPLE_L),
        ("SM5_OP_SAMPLE_D", SM5_OP_SAMPLE_D),
        ("SM5_OP_SAMPLE_B", SM5_OP_SAMPLE_B),
        ("SM5_OP_SQRT", SM5_OP_SQRT),
        ("SM5_OP_SWITCH", SM5_OP_SWITCH),
        ("SM5_OP_SINCOS", SM5_OP_SINCOS),
        ("SM5_OP_UDIV", SM5_OP_UDIV),
        ("SM5_OP_ULT", SM5_OP_ULT),
        ("SM5_OP_UGE", SM5_OP_UGE),
        ("SM5_OP_UMUL", SM5_OP_UMUL),
        ("SM5_OP_UMAD", SM5_OP_UMAD),
        ("SM5_OP_UMAX", SM5_OP_UMAX),
        ("SM5_OP_UMIN", SM5_OP_UMIN),
        ("SM5_OP_USHR", SM5_OP_USHR),
        ("SM5_OP_UTOF", SM5_OP_UTOF),
        ("SM5_OP_XOR", SM5_OP_XOR),
        ("SM5_OP_DCL_RESOURCE", SM5_OP_DCL_RESOURCE),
        ("SM5_OP_DCL_CONSTANT_BUFFER", SM5_OP_DCL_CONSTANT_BUFFER),
        ("SM5_OP_DCL_SAMPLER", SM5_OP_DCL_SAMPLER),
        ("SM5_OP_DCL_INDEX_RANGE", SM5_OP_DCL_INDEX_RANGE),
        ("SM5_OP_DCL_OUTPUT_TOPOLOGY", SM5_OP_DCL_OUTPUT_TOPOLOGY),
        ("SM5_OP_DCL_INPUT_PRIMITIVE", SM5_OP_DCL_INPUT_PRIMITIVE),
        (
            "SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT",
            SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT,
        ),
        ("SM5_OP_DCL_INPUT", SM5_OP_DCL_INPUT),
        ("SM5_OP_DCL_INPUT_SGV", SM5_OP_DCL_INPUT_SGV),
        ("SM5_OP_DCL_INPUT_SIV", SM5_OP_DCL_INPUT_SIV),
        ("SM5_OP_DCL_INPUT_PS", SM5_OP_DCL_INPUT_PS),
        ("SM5_OP_DCL_INPUT_PS_SGV", SM5_OP_DCL_INPUT_PS_SGV),
        ("SM5_OP_DCL_INPUT_PS_SIV", SM5_OP_DCL_INPUT_PS_SIV),
        ("SM5_OP_DCL_OUTPUT", SM5_OP_DCL_OUTPUT),
        ("SM5_OP_DCL_OUTPUT_SGV", SM5_OP_DCL_OUTPUT_SGV),
        ("SM5_OP_DCL_OUTPUT_SIV", SM5_OP_DCL_OUTPUT_SIV),
        ("SM5_OP_DCL_TEMPS", SM5_OP_DCL_TEMPS),
        ("SM5_OP_DCL_INDEXABLE_TEMP", SM5_OP_DCL_INDEXABLE_TEMP),
        ("SM5_OP_DCL_GLOBAL_FLAGS", SM5_OP_DCL_GLOBAL_FLAGS),
        ("SM5_OP_LOD", SM5_OP_LOD),
        ("SM5_OP_GATHER4", SM5_OP_GATHER4),
        ("SM5_OP_HS_DECLS", SM5_OP_HS_DECLS),
        (
            "SM5_OP_HS_CONTROL_POINT_PHASE",
            SM5_OP_HS_CONTROL_POINT_PHASE,
        ),
        ("SM5_OP_HS_FORK_PHASE", SM5_OP_HS_FORK_PHASE),
        ("SM5_OP_HS_JOIN_PHASE", SM5_OP_HS_JOIN_PHASE),
        ("SM5_OP_EMIT_STREAM", SM5_OP_EMIT_STREAM),
        ("SM5_OP_CUT_STREAM", SM5_OP_CUT_STREAM),
        ("SM5_OP_EMIT_THEN_CUT_STREAM", SM5_OP_EMIT_THEN_CUT_STREAM),
        ("SM5_OP_BUFINFO", SM5_OP_BUFINFO),
        ("SM5_OP_DERIV_RTX_COARSE", SM5_OP_DERIV_RTX_COARSE),
        ("SM5_OP_DERIV_RTX_FINE", SM5_OP_DERIV_RTX_FINE),
        ("SM5_OP_DERIV_RTY_COARSE", SM5_OP_DERIV_RTY_COARSE),
        ("SM5_OP_DERIV_RTY_FINE", SM5_OP_DERIV_RTY_FINE),
        ("SM5_OP_GATHER4_C", SM5_OP_GATHER4_C),
        ("SM5_OP_GATHER4_PO", SM5_OP_GATHER4_PO),
        ("SM5_OP_GATHER4_PO_C", SM5_OP_GATHER4_PO_C),
        ("SM5_OP_RCP", SM5_OP_RCP),
        ("SM5_OP_F32TOF16", SM5_OP_F32TOF16),
        ("SM5_OP_F16TOF32", SM5_OP_F16TOF32),
        ("SM5_OP_UADDC", SM5_OP_UADDC),
        ("SM5_OP_USUBB", SM5_OP_USUBB),
        ("SM5_OP_COUNTBITS", SM5_OP_COUNTBITS),
        ("SM5_OP_FIRSTBIT_HI", SM5_OP_FIRSTBIT_HI),
        ("SM5_OP_FIRSTBIT_LO", SM5_OP_FIRSTBIT_LO),
        ("SM5_OP_FIRSTBIT_SHI", SM5_OP_FIRSTBIT_SHI),
        ("SM5_OP_UBFE", SM5_OP_UBFE),
        ("SM5_OP_IBFE", SM5_OP_IBFE),
        ("SM5_OP_BFI", SM5_OP_BFI),
        ("SM5_OP_BFREV", SM5_OP_BFREV),
        ("SM5_OP_DCL_STREAM", SM5_OP_DCL_STREAM),
        (
            "SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT",
            SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT,
        ),
        (
            "SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT",
            SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT,
        ),
        ("SM5_OP_DCL_TESS_DOMAIN", SM5_OP_DCL_TESS_DOMAIN),
        ("SM5_OP_DCL_TESS_PARTITIONING", SM5_OP_DCL_TESS_PARTITIONING),
        (
            "SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE",
            SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE,
        ),
        ("SM5_OP_DCL_HS_MAX_TESSFACTOR", SM5_OP_DCL_HS_MAX_TESSFACTOR),
        (
            "SM5_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT",
            SM5_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT,
        ),
        (
            "SM5_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT",
            SM5_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT,
        ),
        ("SM5_OP_DCL_THREAD_GROUP", SM5_OP_DCL_THREAD_GROUP),
        ("SM5_OP_DCL_UAV_TYPED", SM5_OP_DCL_UAV_TYPED),
        ("SM5_OP_DCL_UAV_RAW", SM5_OP_DCL_UAV_RAW),
        ("SM5_OP_DCL_UAV_STRUCTURED", SM5_OP_DCL_UAV_STRUCTURED),
        ("SM5_OP_DCL_TGSM_RAW", SM5_OP_DCL_TGSM_RAW),
        ("SM5_OP_DCL_TGSM_STRUCTURED", SM5_OP_DCL_TGSM_STRUCTURED),
        ("SM5_OP_DCL_RESOURCE_RAW", SM5_OP_DCL_RESOURCE_RAW),
        (
            "SM5_OP_DCL_RESOURCE_STRUCTURED",
            SM5_OP_DCL_RESOURCE_STRUCTURED,
        ),
        ("SM5_OP_LD_UAV_TYPED", SM5_OP_LD_UAV_TYPED),
        ("SM5_OP_STORE_UAV_TYPED", SM5_OP_STORE_UAV_TYPED),
        ("SM5_OP_LD_RAW", SM5_OP_LD_RAW),
        ("SM5_OP_STORE_RAW", SM5_OP_STORE_RAW),
        ("SM5_OP_LD_STRUCTURED", SM5_OP_LD_STRUCTURED),
        ("SM5_OP_STORE_STRUCTURED", SM5_OP_STORE_STRUCTURED),
        ("SM5_OP_ATOMIC_AND", SM5_OP_ATOMIC_AND),
        ("SM5_OP_ATOMIC_OR", SM5_OP_ATOMIC_OR),
        ("SM5_OP_ATOMIC_XOR", SM5_OP_ATOMIC_XOR),
        ("SM5_OP_ATOMIC_CMP_STORE", SM5_OP_ATOMIC_CMP_STORE),
        ("SM5_OP_ATOMIC_IADD", SM5_OP_ATOMIC_IADD),
        ("SM5_OP_ATOMIC_IMAX", SM5_OP_ATOMIC_IMAX),
        ("SM5_OP_ATOMIC_IMIN", SM5_OP_ATOMIC_IMIN),
        ("SM5_OP_ATOMIC_UMAX", SM5_OP_ATOMIC_UMAX),
        ("SM5_OP_ATOMIC_UMIN", SM5_OP_ATOMIC_UMIN),
        ("SM5_OP_IMM_ATOMIC_ALLOC", SM5_OP_IMM_ATOMIC_ALLOC),
        ("SM5_OP_IMM_ATOMIC_CONSUME", SM5_OP_IMM_ATOMIC_CONSUME),
        ("SM5_OP_IMM_ATOMIC_IADD", SM5_OP_IMM_ATOMIC_IADD),
        ("SM5_OP_IMM_ATOMIC_AND", SM5_OP_IMM_ATOMIC_AND),
        ("SM5_OP_IMM_ATOMIC_OR", SM5_OP_IMM_ATOMIC_OR),
        ("SM5_OP_IMM_ATOMIC_XOR", SM5_OP_IMM_ATOMIC_XOR),
        ("SM5_OP_IMM_ATOMIC_EXCH", SM5_OP_IMM_ATOMIC_EXCH),
        ("SM5_OP_IMM_ATOMIC_CMP_EXCH", SM5_OP_IMM_ATOMIC_CMP_EXCH),
        ("SM5_OP_IMM_ATOMIC_IMAX", SM5_OP_IMM_ATOMIC_IMAX),
        ("SM5_OP_IMM_ATOMIC_IMIN", SM5_OP_IMM_ATOMIC_IMIN),
        ("SM5_OP_IMM_ATOMIC_UMAX", SM5_OP_IMM_ATOMIC_UMAX),
        ("SM5_OP_IMM_ATOMIC_UMIN", SM5_OP_IMM_ATOMIC_UMIN),
        ("SM5_OP_SYNC", SM5_OP_SYNC),
        ("SM5_OP_DCL_GS_INSTANCE_COUNT", SM5_OP_DCL_GS_INSTANCE_COUNT),
    ]
}

#[cfg(test)]
pub(crate) fn spec_audit_sm5_reg_types() -> Vec<(&'static str, u8)> {
    vec![
        ("REG_TEMP", REG_TEMP),
        ("REG_INPUT", REG_INPUT),
        ("REG_OUTPUT", REG_OUTPUT),
        ("REG_INDEXABLE_TEMP", REG_INDEXABLE_TEMP),
        ("REG_IMMEDIATE32", REG_IMMEDIATE32),
        ("REG_SAMPLER", REG_SAMPLER),
        ("REG_RESOURCE", REG_RESOURCE),
        ("REG_CONSTANT_BUFFER", REG_CONSTANT_BUFFER),
        (
            "REG_IMMEDIATE_CONSTANT_BUFFER",
            REG_IMMEDIATE_CONSTANT_BUFFER,
        ),
        ("REG_INPUT_PRIMITIVE_ID", REG_INPUT_PRIMITIVE_ID),
        ("REG_OUTPUT_DEPTH", REG_OUTPUT_DEPTH),
        ("REG_NULL", REG_NULL),
        ("REG_OUTPUT_CONTROL_POINT_ID", REG_OUTPUT_CONTROL_POINT_ID),
        ("REG_INPUT_FORK_INSTANCE_ID", REG_INPUT_FORK_INSTANCE_ID),
        ("REG_INPUT_JOIN_INSTANCE_ID", REG_INPUT_JOIN_INSTANCE_ID),
        ("REG_INPUT_CONTROL_POINT", REG_INPUT_CONTROL_POINT),
        ("REG_OUTPUT_CONTROL_POINT", REG_OUTPUT_CONTROL_POINT),
        ("REG_INPUT_PATCH_CONSTANT", REG_INPUT_PATCH_CONSTANT),
        ("REG_INPUT_DOMAIN_POINT", REG_INPUT_DOMAIN_POINT),
        ("REG_UNORDERED_ACCESS_VIEW", REG_UNORDERED_ACCESS_VIEW),
        ("REG_TGSM", REG_TGSM),
        ("REG_THREAD_ID", REG_THREAD_ID),
        ("REG_THREAD_GROUP_ID", REG_THREAD_GROUP_ID),
        ("REG_THREAD_ID_IN_GROUP", REG_THREAD_ID_IN_GROUP),
        (
            "REG_THREAD_ID_IN_GROUP_FLATTENED",
            REG_THREAD_ID_IN_GROUP_FLATTENED,
        ),
        ("REG_INPUT_GS_INSTANCE_ID", REG_INPUT_GS_INSTANCE_ID),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parses_and_lowers_dxbc_vertex_pixel_and_compute_containers_to_spirv_1_5() {
        let vs_dxbc = build_m8_3d_vertex_dxbc();
        let vs_parsed = parse_dxbc_container(&vs_dxbc).expect("parse VS DXBC");
        assert_eq!(vs_parsed.input_signature.len(), 3);
        assert_eq!(vs_parsed.output_signature.len(), 3);
        let vs_prog = vs_parsed.sm5_program.as_ref().unwrap();
        assert_eq!(vs_prog.stage, DxbcProgramStage::Vertex);
        let vs_spv = lower_dxbc_to_spirv(&vs_parsed, "test_dxbc_vs", WaveTarget::Wave32, None)
            .expect("lower VS DXBC");
        assert_eq!(vs_spv.spirv.words[0], crate::SPIRV_MAGIC);
        assert_eq!(vs_spv.spirv.words[1], crate::SPIRV_VERSION_1_5);

        let ps_dxbc = build_m8_3d_pixel_dxbc();
        let ps_parsed = parse_dxbc_container(&ps_dxbc).expect("parse PS DXBC");
        assert_eq!(ps_parsed.input_signature.len(), 3);
        assert_eq!(ps_parsed.output_signature.len(), 1);
        let ps_spv = lower_dxbc_to_spirv(&ps_parsed, "test_dxbc_ps", WaveTarget::Wave32, None)
            .expect("lower PS DXBC");
        assert!(ps_spv.spirv.validation.uses_image_sampling);

        let cs_dxbc = build_m8_compute_mad_dxbc();
        let cs_parsed = parse_dxbc_container(&cs_dxbc).expect("parse CS DXBC");
        let cs_spv = lower_dxbc_to_spirv(&cs_parsed, "test_dxbc_cs", WaveTarget::Wave64, None)
            .expect("lower CS DXBC");
        assert_eq!(cs_spv.stage, ShaderStage::Compute);
        assert!(cs_spv.spirv.validation.uses_uniform_buffers);
    }

    #[test]
    fn lowers_dp3_dp4_add_mul_mad_min_max_rsq_in_vertex_dxbc() {
        let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0x0F)]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 3, 0, 0x0F)]);
        // vs_5_0 exercising cb0[0], dp3, dp4, rsq, add, mul, mad, min, max, ret
        let shex_words: Vec<u32> = vec![
            0x0001_0050,
            0,
            0x0400_0059,
            0x0020_8E46,
            0,
            2, // dcl_constantbuffer CB0[2]
            0x0300_005F,
            0x0010_10F2,
            0, // dcl_input v0.xyzw
            0x0400_0067,
            0x0010_20F2,
            0,
            1, // dcl_output_siv o0.xyzw, position
            0x0200_0068,
            1, // dcl_temps 1
            // dp3 r0.x, v0.xyzx, cb0[0].xyzx
            0x0800_0010,
            0x0010_0012,
            0,
            0x0010_1246,
            0,
            0x0020_8246,
            0,
            0,
            // max r0.x, r0.x, l(0.001)
            0x0700_0034,
            0x0010_0012,
            0,
            0x0010_000A,
            0,
            0x0000_4001,
            0x3A83_126F,
            // rsq r0.x, r0.x
            0x0500_0044,
            0x0010_0012,
            0,
            0x0010_000A,
            0,
            // dp4 r0.y, v0.xyzw, cb0[1].xyzw
            0x0800_0011,
            0x0010_0022,
            0,
            0x0010_1E46,
            0,
            0x0020_8E46,
            0,
            1,
            // min r0.z, r0.x, r0.y
            0x0700_0033,
            0x0010_0042,
            0,
            0x0010_000A,
            0,
            0x0010_001A,
            0,
            // add r0.x, v0.x, cb0[0].x
            0x0800_0000,
            0x0010_0012,
            0,
            0x0010_100A,
            0,
            0x0020_800A,
            0,
            0,
            // mul r0.y, v0.y, cb0[1].y
            0x0800_0038,
            0x0010_0022,
            0,
            0x0010_101A,
            0,
            0x0020_801A,
            0,
            1,
            // mad o0.xyzw, r0.xyzw, l(1.0,1.0,1.0,1.0), l(0.0,0.0,0.0,1.0)
            0x0F00_0032,
            0x0010_20F2,
            0,
            0x0010_0E46,
            0,
            0x0000_4002,
            0x3F80_0000,
            0x3F80_0000,
            0x3F80_0000,
            0x3F80_0000,
            0x0000_4002,
            0,
            0,
            0,
            0x3F80_0000,
            0x0100_003E,
        ];
        let shex = finalize_shex_words(shex_words);
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let parsed = parse_dxbc_container(&dxbc).expect("parse math VS");
        let compiled = lower_dxbc_to_spirv(&parsed, "math_vs", WaveTarget::Wave32, None)
            .expect("lower math VS");
        assert!(compiled.spirv.validation.uses_uniform_buffers);
        assert!(compiled.lowered_ir_ops >= 15);
    }

    #[test]
    fn dxbc_caches_seamlessly_in_alsc_v2_and_detects_dxil_and_rejects_malformed() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cache_dir = std::env::temp_dir().join(format!("al_dxbc_cache_test_{uniq}"));
        let cache = LocalShaderCache::new(&cache_dir).expect("create ALSC v2 cache");
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "test-dxbc-cache",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        let vs_dxbc = build_m8_3d_vertex_dxbc();
        let (cold, art_cold) = compile_dxbc_to_spirv(
            &vs_dxbc,
            "m8_vs_dxbc",
            WaveTarget::Wave32,
            Some(&cache),
            (0x10de, 0x2803, 1),
            Some(&recorder),
        )
        .expect("cold compile");
        assert!(!art_cold.as_ref().unwrap().cache_hit);

        let (warm, art_warm) = compile_dxbc_to_spirv(
            &vs_dxbc,
            "m8_vs_dxbc",
            WaveTarget::Wave32,
            Some(&cache),
            (0x10de, 0x2803, 1),
            Some(&recorder),
        )
        .expect("warm reload");
        assert!(art_warm.as_ref().unwrap().cache_hit);
        assert_eq!(cold.spirv.words, warm.spirv.words);
        let _ = std::fs::remove_dir_all(&cache_dir);

        // Valid DXIL container header + LLVM bitcode magic detection
        let mut dxil_payload = Vec::new();
        dxil_payload.extend_from_slice(&0x0001_0060u32.to_le_bytes()); // VS 6.0
        dxil_payload.extend_from_slice(&7u32.to_le_bytes()); // 7 uint32s = 28B
        dxil_payload.extend_from_slice(&DXIL_PROGRAM_MAGIC.to_le_bytes());
        dxil_payload.extend_from_slice(&0x0000_0100u32.to_le_bytes());
        dxil_payload.extend_from_slice(&16u32.to_le_bytes()); // bitcode offset from magic
        dxil_payload.extend_from_slice(&4u32.to_le_bytes());
        dxil_payload.extend_from_slice(&DXIL_LLVM_BITCODE_MAGIC.to_le_bytes());
        let dxil_container = build_dxbc_container(&[(b"DXIL", &dxil_payload)]);
        let dxil_parsed = parse_dxbc_container(&dxil_container).expect("parse DXIL header");
        let info = dxil_parsed.dxil_info.expect("dxil_info populated");
        assert_eq!(info.program_stage, DxbcProgramStage::Vertex);
        assert_eq!(info.sm_major, 6);
        assert!(info.has_llvm_bitcode_magic);

        // Malformed / truncated DXBC containers must fail safely
        assert!(parse_dxbc_container(&[]).is_err());
        assert!(parse_dxbc_container(b"NOPE012345678901234567890123456789").is_err());
        assert!(parse_dxbc_container(&vs_dxbc[..24]).is_err());

        let mut bad_offset = vs_dxbc.clone();
        bad_offset[32..36].copy_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
        assert!(parse_dxbc_container(&bad_offset).is_err());

        let mut truncated = vs_dxbc;
        truncated.truncate(truncated.len() - 8);
        assert!(parse_dxbc_container(&truncated).is_err());
    }

    #[test]
    fn dxbc_isg1_customdata_and_imm32_plus_relative_parse_per_spec() {
        // 1. 32-byte ISG1 chunk: Stream(0), NameOffset(4), SemanticIndex(8), SystemValue(12),
        //    CompType(16), Register(20), Mask(24), RWMask(25), Pad(26), MinPrecision(28).
        let mut isg1 = Vec::new();
        isg1.extend_from_slice(&1u32.to_le_bytes()); // elem_count = 1
        isg1.extend_from_slice(&8u32.to_le_bytes()); // header_off = 8
        let name_off = 8u32 + 32u32;
        isg1.extend_from_slice(&0u32.to_le_bytes()); // Stream = 0
        isg1.extend_from_slice(&name_off.to_le_bytes()); // NameOffset
        isg1.extend_from_slice(&2u32.to_le_bytes()); // SemanticIndex = 2
        isg1.extend_from_slice(&0u32.to_le_bytes()); // SystemValue = 0
        isg1.extend_from_slice(&3u32.to_le_bytes()); // CompType = FLOAT32 (3)
        isg1.extend_from_slice(&4u32.to_le_bytes()); // Register = 4
        isg1.extend_from_slice(&[0x0F, 0x0F, 0, 0]); // Mask, RWMask, Pad
        isg1.extend_from_slice(&0u32.to_le_bytes()); // MinPrecision = 0
        isg1.extend_from_slice(b"TEXCOORD\0\0\0\0");
        let container_bytes = build_dxbc_container(&[(b"ISG1", &isg1)]);
        let parsed = parse_dxbc_container(&container_bytes).expect("parse ISG1");
        assert_eq!(parsed.input_signature.len(), 1);
        assert_eq!(parsed.input_signature[0].semantic_name, "TEXCOORD");
        assert_eq!(parsed.input_signature[0].semantic_index, 2);
        assert_eq!(parsed.input_signature[0].component_type, 3);
        assert_eq!(parsed.input_signature[0].register, 4);

        // 2. SHEX with D3D10_SB_OPCODE_CUSTOMDATA (0x6B, len in word[1]) and
        //    IMMEDIATE32_PLUS_RELATIVE (rep=3: imm32 BEFORE nested relative operand).
        //    Encode: customdata (6 dwords) + mov r0.x, cb0[r1.x + 5].x + ret.
        let mut shex_words: Vec<u32> = vec![
            0x0001_0050, // VS 5.0
            0,           // placeholder total dword len
            // CUSTOMDATA (opcode 0x6B, bits [30:24]=0, word[1]=6 dwords total)
            0x6B,
            6,
        ];
        shex_words.extend_from_slice(&[0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000]);
        // mov (opcode 0x36, len=6):
        //   dst = r0.x (4-comp, mask=0x1, type=0 Temp, 1D imm32 -> 2 words)
        //   src = cb0[r1.x + 5].x (4-comp, swizzle=0, type=8 CB, 2D: dim0=imm32(0), dim1=imm32+rel(3) ->
        //         token, imm32(0), imm32(5), rel_token(r1.x), rel_idx(1) -> 5 words? Total 1+2+5=8 dwords)
        let mov_op = 0x36u32 | (8u32 << 24);
        let dst_r0_x = 2u32 | (0x1u32 << 4) | (1u32 << 20); // 4-comp, mask, r, 1D imm32
        let src_cb_rel = 2u32
            | (1u32 << 2) // swizzle mode
            | (8u32 << 12) // ConstantBuffer
            | (2u32 << 20) // 2D
            | (3u32 << 25); // dim1 rep = 3 (IMMEDIATE32_PLUS_RELATIVE)
        let rel_r1_x = 2u32 | (2u32 << 2) | (1u32 << 20); // 4-comp, select1(x=0), Temp, 1D imm32
        shex_words.extend_from_slice(&[mov_op, dst_r0_x, 0, src_cb_rel, 0, 5, rel_r1_x, 1]);
        // ret (opcode 0x3E, len=1)
        shex_words.push(0x3Eu32 | (1u32 << 24));
        let total = shex_words.len() as u32;
        shex_words[1] = total;

        let mut shex_bytes = Vec::with_capacity(shex_words.len() * 4);
        for w in &shex_words {
            shex_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let prog = parse_sm5_program(&shex_bytes).expect("parse CUSTOMDATA + imm32+rel");
        assert_eq!(prog.instructions.len(), 3);
        assert_eq!(prog.instructions[0].opcode, Sm5Opcode::Unknown(0x6B));
        assert_eq!(prog.instructions[0].raw_words.len(), 6);
        assert_eq!(prog.instructions[1].opcode, Sm5Opcode::Mov);
        assert_eq!(prog.instructions[1].operands[1].indices, vec![0, 5]);
        assert_eq!(prog.instructions[2].opcode, Sm5Opcode::Ret);
    }

    #[test]
    fn dxil_rdat_library_subobjects_parse_all_dxr_kinds() {
        // Build a valid RDAT v0x10 payload with StringBuffer(1), IndexArrays(2),
        // RawBytes(5), and SubobjectTable(6).
        let mut strings = Vec::new();
        let mut push_str = |s: &str| -> u32 {
            let off = strings.len() as u32;
            strings.extend_from_slice(s.as_bytes());
            strings.push(0);
            off
        };
        let off_empty = push_str("");
        let off_global_rs = push_str("MyGlobalRS");
        let off_local_rs = push_str("MyLocalRS");
        let off_hg = push_str("MyHitGroup");
        let off_assoc = push_str("MyAssoc");
        let off_scfg = push_str("MyShaderCfg");
        let off_pcfg = push_str("MyPipeCfg");
        let off_chit = push_str("MyClosestHit");
        while strings.len() % 4 != 0 {
            strings.push(0);
        }

        let idx_arr_words: [u32; 2] = [1, off_hg];
        let mut idx_bytes = Vec::new();
        for w in idx_arr_words {
            idx_bytes.extend_from_slice(&w.to_le_bytes());
        }

        let global_rts0 = vec![
            2u8, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0,
        ];
        let local_rts0 = vec![
            2u8, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0x80, 0, 0, 0,
        ];
        let mut raw_bytes = Vec::new();
        let g_off = raw_bytes.len() as u32;
        raw_bytes.extend_from_slice(&global_rts0);
        let l_off = raw_bytes.len() as u32;
        raw_bytes.extend_from_slice(&local_rts0);

        let mut sub_table = Vec::new();
        sub_table.extend_from_slice(&6u32.to_le_bytes()); // 6 records
        sub_table.extend_from_slice(&24u32.to_le_bytes()); // stride = 24
        let mut push_rec = |kind: u32, name: u32, w0: u32, w1: u32, w2: u32, w3: u32| {
            for w in [kind, name, w0, w1, w2, w3] {
                sub_table.extend_from_slice(&w.to_le_bytes());
            }
        };
        push_rec(1, off_global_rs, g_off, global_rts0.len() as u32, 0, 0);
        push_rec(2, off_local_rs, l_off, local_rts0.len() as u32, 0, 0);
        push_rec(11, off_hg, 0, off_empty, off_chit, off_empty);
        push_rec(8, off_assoc, off_local_rs, 0, 0, 0);
        push_rec(9, off_scfg, 16, 8, 0, 0);
        push_rec(10, off_pcfg, 2, 0, 0, 0);

        let parts: [(u32, &[u8]); 4] = [
            (1, &strings),
            (2, &idx_bytes),
            (5, &raw_bytes),
            (6, &sub_table),
        ];
        let mut rdat = Vec::new();
        rdat.extend_from_slice(&0x10u32.to_le_bytes());
        rdat.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        let off_base = 8 + parts.len() * 4;
        let mut cursor = off_base;
        for &(_, data) in &parts {
            rdat.extend_from_slice(&(cursor as u32).to_le_bytes());
            cursor += 8 + data.len();
        }
        for &(pt, data) in &parts {
            rdat.extend_from_slice(&pt.to_le_bytes());
            rdat.extend_from_slice(&(data.len() as u32).to_le_bytes());
            rdat.extend_from_slice(data);
        }

        let dxbc = build_dxbc_container(&[(b"RDAT", &rdat)]);
        let parsed = parse_dxil_rdat_subobjects(&dxbc).expect("parse RDAT");
        assert_eq!(parsed.len(), 6);
        assert_eq!(parsed[0].name, "MyGlobalRS");
        assert_eq!(
            parsed[0].kind,
            DxilRdatSubobjectKind::GlobalRootSignature {
                serialized_rts0: global_rts0
            }
        );
        assert_eq!(
            parsed[2].kind,
            DxilRdatSubobjectKind::HitGroup {
                hit_group_type: 0,
                any_hit_export: None,
                closest_hit_export: Some("MyClosestHit".to_owned()),
                intersection_export: None,
            }
        );
        assert_eq!(
            parsed[3].kind,
            DxilRdatSubobjectKind::SubobjectToExportsAssociation {
                subobject_to_associate: "MyLocalRS".to_owned(),
                exports: vec!["MyHitGroup".to_owned()],
            }
        );
        assert_eq!(
            parsed[4].kind,
            DxilRdatSubobjectKind::RaytracingShaderConfig {
                max_payload_size_bytes: 16,
                max_attribute_size_bytes: 8,
            }
        );
        assert_eq!(
            parsed[5].kind,
            DxilRdatSubobjectKind::RaytracingPipelineConfig {
                max_trace_recursion_depth: 2,
                flags: 0,
            }
        );
    }
}
