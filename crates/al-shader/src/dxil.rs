//! Pure-Rust zero-dependency Shader Model 6.0+ DXIL (`LLVM 3.7` Bitcode) parser & SPIR-V 1.5 compiler.
//!
//! Reads standard Microsoft `DXBC` containers holding a `DXIL` chunk (`BC\xc0\xde` bitcode),
//! decodes LLVM 3.7 bitcode streams (variable-width `VBR`, `Fixed`, `Char6`, `Array`, and `Blob`
//! abbreviations, `BLOCKINFO_BLOCK`, `TYPE_BLOCK`, `CONSTANTS_BLOCK`, `VALUE_SYMTAB_BLOCK`,
//! `METADATA_BLOCK`, and `FUNCTION_BLOCK`), extracts `!dx.shaderModel` / `!dx.entryPoints` /
//! `!dx.resources` metadata, and lowers SM6.x vertex, pixel, and compute shaders directly to
//! validated Vulkan 1.4 / SPIR-V 1.5 matching `al-shader`'s collision-free Set 0 descriptor layout.
// Spec: https://llvm.org/docs/BitCodeFormat.html
// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst

use crate::dxbc::{
    DxbcBindingKind, DxbcContainer, DxbcProgramStage, DxbcSignatureElement, DxbcSpirvBinding,
    DXIL_LLVM_BITCODE_MAGIC,
};
use crate::ir::ShaderStage;
use crate::passes::WaveTarget;
use crate::sm5_spirv::{
    spirv_binding_for_cbv, spirv_binding_for_sampler, spirv_binding_for_srv, spirv_binding_for_uav,
    spirv_binding_for_uav_counter, SPIRV_BINDING_BINDLESS_BUF_ARRAY,
    SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY, SPIRV_BINDING_BINDLESS_TEX_ARRAY,
};
use crate::spirv::{validate_spirv, SpirvCompileResult, SPIRV_MAGIC, SPIRV_VERSION_1_5};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

#[path = "dxil_cfg.rs"]
mod dxil_cfg;

// ---- Safety & Structural Bounds ----

const MAX_BITCODE_BYTES: usize = 16 * 1024 * 1024;
const MAX_BLOCK_DEPTH: usize = 16;
const MAX_RECORDS: usize = 262_144;
const MAX_ABBREVS_PER_BLOCK: usize = 4096;
const MAX_TYPES: usize = 16_384;
const MAX_METADATA: usize = 65_536;
const MAX_VALUES: usize = 131_072;

// ---- LLVM 3.7 Bitcode Block & Record Constants ----

const END_BLOCK: u32 = 0;
const ENTER_SUBBLOCK: u32 = 1;
const DEFINE_ABBREV: u32 = 2;
const UNABBREV_RECORD: u32 = 3;

const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const PARAMATTR_BLOCK_ID: u32 = 9;
const PARAMATTR_GROUP_BLOCK_ID: u32 = 10;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const METADATA_ATTACHMENT_ID: u32 = 16;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const USELIST_BLOCK_ID: u32 = 18;

const BLOCKINFO_CODE_SETBID: u32 = 1;

const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_GLOBALVAR: u32 = 7;
const MODULE_CODE_FUNCTION: u32 = 8;
const MODULE_CODE_ALIAS: u32 = 9;
const MODULE_CODE_ALIAS_NEW: u32 = 14;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_LABEL: u32 = 5;
const TYPE_CODE_OPAQUE: u32 = 6;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_FUNCTION_OLD: u32 = 9;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_ARRAY: u32 = 11;
const TYPE_CODE_VECTOR: u32 = 12;
const TYPE_CODE_METADATA: u32 = 16;
const TYPE_CODE_STRUCT_ANON: u32 = 18;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_NULL: u32 = 2;
const CST_CODE_UNDEF: u32 = 3;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_WIDE_INTEGER: u32 = 5;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;
const CST_CODE_STRING: u32 = 8;
const CST_CODE_CSTRING: u32 = 9;
const CST_CODE_CE_CAST: u32 = 11;
const CST_CODE_CE_GEP: u32 = 12;
const CST_CODE_CE_INBOUNDS_GEP: u32 = 20;
const CST_CODE_DATA: u32 = 22;
const CST_CODE_CE_GEP_32: u32 = 32;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_DISTINCT_NODE: u32 = 5;
const METADATA_KIND: u32 = 6;
const METADATA_LOCATION: u32 = 7;
const METADATA_OLD_NODE: u32 = 8;
const METADATA_OLD_FN_NODE: u32 = 9;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_GEP_OLD: u32 = 4;
const FUNC_CODE_INST_EXTRACTELT: u32 = 6;
const FUNC_CODE_INST_INSERTELT: u32 = 7;
const FUNC_CODE_INST_SHUFFLEVEC: u32 = 8;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_SWITCH: u32 = 12;
const FUNC_CODE_INST_UNREACHABLE: u32 = 15;
const FUNC_CODE_INST_PHI: u32 = 16;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_STORE_OLD: u32 = 24;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_INSERTVAL: u32 = 27;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_INBOUNDS_GEP_OLD: u32 = 30;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_FENCE: u32 = 35;
const FUNC_CODE_INST_ATOMICRMW: u32 = 38;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;

// ---- DXIL `dx.op.*` Opcode Numbers (`DxilConstants.h`) ----
// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/DXIL/DxilConstants.h

const DXOP_LOAD_INPUT: u32 = 4;
const DXOP_STORE_OUTPUT: u32 = 5;
const DXOP_FABS: u32 = 6;
const DXOP_SATURATE: u32 = 7;
const DXOP_ISNAN: u32 = 8;
const DXOP_ISINF: u32 = 9;
const DXOP_COS: u32 = 12;
const DXOP_SIN: u32 = 13;
const DXOP_TAN: u32 = 14;
const DXOP_ACOS: u32 = 15;
const DXOP_ASIN: u32 = 16;
const DXOP_ATAN: u32 = 17;
const DXOP_EXP: u32 = 21;
const DXOP_FRC: u32 = 22;
const DXOP_LOG: u32 = 23;
const DXOP_SQRT: u32 = 24;
const DXOP_RSQRT: u32 = 25;
const DXOP_ROUND_NE: u32 = 26;
const DXOP_ROUND_NI: u32 = 27;
const DXOP_ROUND_PI: u32 = 28;
const DXOP_ROUND_Z: u32 = 29;
const DXOP_BFREV: u32 = 30;
const DXOP_COUNTBITS: u32 = 31;
const DXOP_FIRSTBIT_LO: u32 = 32;
const DXOP_FIRSTBIT_HI: u32 = 33;
const DXOP_FIRSTBIT_SHI: u32 = 34;
const DXOP_FMAX: u32 = 35;
const DXOP_FMIN: u32 = 36;
const DXOP_IMAX: u32 = 37;
const DXOP_IMIN: u32 = 38;
const DXOP_UMAX: u32 = 39;
const DXOP_UMIN: u32 = 40;
const DXOP_UDIV: u32 = 42;
const DXOP_FMAD: u32 = 46;
const DXOP_FMA: u32 = 47;
const DXOP_IMAD: u32 = 48;
const DXOP_UMAD: u32 = 49;
const DXOP_IBFE: u32 = 51;
const DXOP_UBFE: u32 = 52;
const DXOP_BFI: u32 = 53;
const DXOP_DOT2: u32 = 54;
const DXOP_DOT3: u32 = 55;
const DXOP_DOT4: u32 = 56;
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_CBUFFER_LOAD: u32 = 58;
const DXOP_CBUFFER_LOAD_LEGACY: u32 = 59;
const DXOP_SAMPLE: u32 = 60;
const DXOP_SAMPLE_BIAS: u32 = 61;
const DXOP_SAMPLE_LEVEL: u32 = 62;
const DXOP_SAMPLE_GRAD: u32 = 63;
const DXOP_SAMPLE_CMP: u32 = 64;
const DXOP_SAMPLE_CMP_LZ: u32 = 65;
const DXOP_TEXTURE_LOAD: u32 = 66;
const DXOP_TEXTURE_STORE: u32 = 67;
const DXOP_BUFFER_LOAD: u32 = 68;
const DXOP_BUFFER_STORE: u32 = 69;
const DXOP_BUFFER_UPDATE_COUNTER: u32 = 70;
const DXOP_GET_DIMENSIONS: u32 = 72;
const DXOP_TEXTURE_GATHER: u32 = 73;
const DXOP_TEXTURE_GATHER_CMP: u32 = 74;
const DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION: u32 = 75;
const DXOP_RENDER_TARGET_GET_SAMPLE_POSITION: u32 = 76;
const DXOP_RENDER_TARGET_GET_SAMPLE_COUNT: u32 = 77;
const DXOP_ATOMIC_BINOP: u32 = 78;
const DXOP_ATOMIC_CMP_XCHG: u32 = 79;
const DXOP_BARRIER: u32 = 80;
const DXOP_CALCULATE_LOD: u32 = 81;
const DXOP_DISCARD: u32 = 82;
const DXOP_DERIV_COARSE_X: u32 = 83;
const DXOP_DERIV_COARSE_Y: u32 = 84;
const DXOP_DERIV_FINE_X: u32 = 85;
const DXOP_DERIV_FINE_Y: u32 = 86;
const DXOP_COVERAGE: u32 = 91;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_GROUP_ID: u32 = 94;
const DXOP_THREAD_ID_IN_GROUP: u32 = 95;
const DXOP_FLATTENED_THREAD_ID_IN_GROUP: u32 = 96;
const DXOP_EMIT_STREAM: u32 = 97;
const DXOP_CUT_STREAM: u32 = 98;
const DXOP_EMIT_THEN_CUT_STREAM: u32 = 99;
const DXOP_WAVE_IS_FIRST_LANE: u32 = 110;
const DXOP_WAVE_GET_LANE_INDEX: u32 = 111;
const DXOP_WAVE_GET_LANE_COUNT: u32 = 112;
const DXOP_WAVE_ANY_TRUE: u32 = 113;
const DXOP_WAVE_ALL_TRUE: u32 = 114;
const DXOP_WAVE_ACTIVE_ALL_EQUAL: u32 = 115;
const DXOP_WAVE_ACTIVE_BALLOT: u32 = 116;
const DXOP_WAVE_READ_LANE_AT: u32 = 117;
const DXOP_WAVE_READ_LANE_FIRST: u32 = 118;
const DXOP_WAVE_ACTIVE_OP: u32 = 119;
const DXOP_WAVE_ACTIVE_BIT: u32 = 120;
const DXOP_WAVE_PREFIX_OP: u32 = 121;
const DXOP_QUAD_READ_LANE_AT: u32 = 122;
const DXOP_QUAD_OP: u32 = 123;
const DXOP_LEGACY_F32_TO_F16: u32 = 130;
const DXOP_LEGACY_F16_TO_F32: u32 = 131;
const DXOP_WAVE_ALL_BIT_COUNT: u32 = 135;
const DXOP_WAVE_PREFIX_BIT_COUNT: u32 = 136;
const DXOP_VIEW_ID: u32 = 138;
const DXOP_RAW_BUFFER_LOAD: u32 = 139;
const DXOP_RAW_BUFFER_STORE: u32 = 140;
const DXOP_INSTANCE_ID: u32 = 142;
const DXOP_HIT_KIND: u32 = 143;
const DXOP_RAY_FLAGS: u32 = 144;
const DXOP_DISPATCH_RAYS_INDEX: u32 = 145;
const DXOP_DISPATCH_RAYS_DIMENSIONS: u32 = 146;
const DXOP_WORLD_RAY_ORIGIN: u32 = 147;
const DXOP_WORLD_RAY_DIRECTION: u32 = 148;
const DXOP_OBJECT_RAY_ORIGIN: u32 = 149;
const DXOP_OBJECT_RAY_DIRECTION: u32 = 150;
const DXOP_OBJECT_TO_WORLD: u32 = 151;
const DXOP_WORLD_TO_OBJECT: u32 = 152;
const DXOP_RAY_TMIN: u32 = 153;
const DXOP_RAY_TCURRENT: u32 = 154;
const DXOP_TRACE_RAY: u32 = 157;
const DXOP_REPORT_HIT: u32 = 158;
const DXOP_CREATE_HANDLE_FOR_LIB: u32 = 160;
const DXOP_PRIMITIVE_INDEX: u32 = 161;
const DXOP_SET_MESH_OUTPUT_COUNTS: u32 = 168;
const DXOP_EMIT_INDICES: u32 = 169;
const DXOP_GET_MESH_PAYLOAD: u32 = 170;
const DXOP_STORE_VERTEX_OUTPUT: u32 = 171;
const DXOP_STORE_PRIMITIVE_OUTPUT: u32 = 172;
const DXOP_DISPATCH_MESH: u32 = 173;
// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/DXIL/DxilConstants.h (DXR 1.1 RayQuery)
const DXOP_ALLOCATE_RAY_QUERY: u32 = 178;
const DXOP_RAY_QUERY_TRACE_RAY_INLINE: u32 = 179;
const DXOP_RAY_QUERY_PROCEED: u32 = 180;
const DXOP_RAY_QUERY_ABORT: u32 = 181;
const DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT: u32 = 182;
const DXOP_RAY_QUERY_COMMIT_PROCEDURAL_PRIMITIVE_HIT: u32 = 183;
const DXOP_RAY_QUERY_COMMITTED_STATUS: u32 = 184;
const DXOP_RAY_QUERY_CANDIDATE_TYPE: u32 = 185;
const DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4: u32 = 186;
const DXOP_RAY_QUERY_CANDIDATE_WORLD_TO_OBJECT_3X4: u32 = 187;
const DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4: u32 = 188;
const DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4: u32 = 189;
const DXOP_RAY_QUERY_CANDIDATE_PROCEDURAL_PRIMITIVE_NON_OPAQUE: u32 = 190;
const DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_FRONT_FACE: u32 = 191;
const DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE: u32 = 192;
const DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_BARYCENTRICS: u32 = 193;
const DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 194;
const DXOP_RAY_QUERY_RAY_FLAGS: u32 = 195;
const DXOP_RAY_QUERY_WORLD_RAY_ORIGIN: u32 = 196;
const DXOP_RAY_QUERY_WORLD_RAY_DIRECTION: u32 = 197;
const DXOP_RAY_QUERY_RAY_TMIN: u32 = 198;
const DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T: u32 = 199;
const DXOP_RAY_QUERY_COMMITTED_RAY_T: u32 = 200;
const DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX: u32 = 201;
const DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID: u32 = 202;
const DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX: u32 = 203;
const DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX: u32 = 204;
const DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN: u32 = 205;
const DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_DIRECTION: u32 = 206;
const DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX: u32 = 207;
const DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID: u32 = 208;
const DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX: u32 = 209;
const DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX: u32 = 210;
const DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN: u32 = 211;
const DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION: u32 = 212;
const DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX: u32 = 214;
const DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX: u32 = 215;
const DXOP_ANNOTATE_HANDLE: u32 = 216;
const DXOP_CREATE_HANDLE_FROM_BINDING: u32 = 217;
const DXOP_CREATE_HANDLE_FROM_HEAP: u32 = 218;

// ---- SPIR-V 1.5 Core & GLSL.std.450 Constants ----

const OP_UNDEF: u16 = 1;
const OP_EXTENSION: u16 = 10;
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
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_CONSTANT_NULL: u16 = 46;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 137;
const OP_S_REM: u16 = 138;
const OP_F_REM: u16 = 140;
const OP_DOT: u16 = 148;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_LOGICAL_EQUAL: u16 = 164;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_S_LESS_THAN_EQUAL: u16 = 179;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_EQUAL: u16 = 181;
const OP_F_ORD_NOT_EQUAL: u16 = 182;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_UNORD_LESS_THAN: u16 = 185;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_UNORD_GREATER_THAN: u16 = 187;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_I_SUB: u16 = 235;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_RAY_QUERY_GET_RAY_TMIN_KHR: u16 = 6016;
const OP_RAY_QUERY_GET_RAY_FLAGS_KHR: u16 = 6017;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR: u16 = 6020;
const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR: u16 = 6021;
const OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR: u16 = 6025;
const OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR: u16 = 6026;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR: u16 = 6027;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR: u16 = 6028;
const OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR: u16 = 6029;
const OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR: u16 = 6030;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;
const OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR: u16 = 6032;

const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_F_ABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_TAN: u32 = 15;
const GLSL_ASIN: u32 = 16;
const GLSL_ACOS: u32 = 17;
const GLSL_ATAN: u32 = 18;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
#[allow(dead_code)]
const GLSL_F_MIN: u32 = 37;
const GLSL_U_MIN: u32 = 38;
const GLSL_S_MIN: u32 = 39;
#[allow(dead_code)]
const GLSL_F_MAX: u32 = 40;
const GLSL_U_MAX: u32 = 41;
const GLSL_S_MAX: u32 = 42;
#[allow(dead_code)]
const GLSL_F_CLAMP: u32 = 43;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;
const GLSL_N_MIN: u32 = 79;
const GLSL_N_MAX: u32 = 80;
const GLSL_N_CLAMP: u32 = 81;

const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_IMAGE_MS_ARRAY: u32 = 48;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_INPUT_POINTS: u32 = 19;
const EXEC_MODE_INPUT_LINES: u32 = 20;
const EXEC_MODE_INPUT_LINES_ADJACENCY: u32 = 21;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_INPUT_TRIANGLES_ADJACENCY: u32 = 23;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
const EXEC_MODE_OUTPUT_LINE_STRIP: u32 = 28;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_PRIVATE: u32 = 6;
const SC_FUNCTION: u32 = 7;
const SC_IMAGE: u32 = 11;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_SHADER_RECORD_BUFFER_KHR: u32 = 5343;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

const DEC_SPEC_ID: u32 = 1;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_INVARIANT: u32 = 43;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const DEC_NON_UNIFORM: u32 = 5300;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_PRIMITIVE_POINT_INDICES_EXT: u32 = 5294;
const BUILTIN_PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
const BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;
const BUILTIN_LAUNCH_ID_KHR: u32 = 5319;
const BUILTIN_LAUNCH_SIZE_KHR: u32 = 5320;
const BUILTIN_WORLD_RAY_ORIGIN_KHR: u32 = 5321;
const BUILTIN_WORLD_RAY_DIRECTION_KHR: u32 = 5322;
const BUILTIN_OBJECT_RAY_ORIGIN_KHR: u32 = 5323;
const BUILTIN_OBJECT_RAY_DIRECTION_KHR: u32 = 5324;
const BUILTIN_RAY_TMIN_KHR: u32 = 5325;
const BUILTIN_RAY_TMAX_KHR: u32 = 5326;
const BUILTIN_INSTANCE_CUSTOM_INDEX_KHR: u32 = 5327;
const BUILTIN_OBJECT_TO_WORLD_KHR: u32 = 5330;
const BUILTIN_WORLD_TO_OBJECT_KHR: u32 = 5331;
const BUILTIN_HIT_KIND_KHR: u32 = 5333;
const BUILTIN_INCOMING_RAY_FLAGS_KHR: u32 = 5351;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const GROUP_OP_REDUCE: u32 = 0;
const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;
const SEMANTICS_ACQUIRE_RELEASE_WORKGROUP: u32 = 0x0108;
const IMAGE_OPERAND_BIAS: u32 = 0x01;
const IMAGE_OPERAND_LOD: u32 = 0x02;
const IMAGE_OPERAND_GRAD: u32 = 0x04;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x08;
const IMAGE_OPERAND_OFFSET: u32 = 0x10;
const IMAGE_OPERAND_SAMPLE: u32 = 0x40;
const RAY_QUERY_INTERSECTION_CANDIDATE: u32 = 0;
const RAY_QUERY_INTERSECTION_COMMITTED: u32 = 1;

// ---- Bitcode Bitstream Reader ----

#[derive(Debug, Clone)]
enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array(Box<AbbrevOp>),
    Char6,
    Blob,
}

#[derive(Debug, Clone)]
struct AbbrevDef {
    ops: Vec<AbbrevOp>,
}

#[derive(Debug, Clone)]
struct BitcodeRecord {
    code: u32,
    ops: Vec<u64>,
    blob: Vec<u8>,
}

struct BitstreamReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitstreamReader<'a> {
    fn new(data: &'a [u8]) -> Result<Self, AlError> {
        if data.len() > MAX_BITCODE_BYTES {
            return Err(AlError::parse(
                "shader::dxil",
                format!("DXIL bitcode exceeds {} byte safety cap", MAX_BITCODE_BYTES),
            ));
        }
        if data.len() < 4 || (data.len() % 4) != 0 {
            return Err(AlError::parse(
                "shader::dxil",
                format!(
                    "DXIL bitcode byte length {} must be >= 4 and dword-aligned",
                    data.len()
                ),
            ));
        }
        let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if magic != DXIL_LLVM_BITCODE_MAGIC {
            return Err(AlError::parse(
                "shader::dxil",
                format!("invalid LLVM bitcode magic 0x{magic:08x}"),
            ));
        }
        Ok(Self {
            data,
            bit_pos: 32,
            total_bits: data.len() * 8,
        })
    }

    fn read_bits(&mut self, n: u32, end_bits: usize) -> Result<u64, AlError> {
        if n > 64 {
            return Err(AlError::parse("shader::dxil", "bit read width > 64"));
        }
        let next = self
            .bit_pos
            .checked_add(n as usize)
            .ok_or_else(|| AlError::parse("shader::dxil", "bitstream offset overflow"))?;
        if next > end_bits || next > self.total_bits {
            return Err(AlError::parse(
                "shader::dxil",
                "unexpected end of DXIL bitcode stream",
            ));
        }
        let mut out = 0u64;
        for i in 0..n {
            let bp = self.bit_pos + i as usize;
            let byte = self.data[bp >> 3];
            let bit = u64::from((byte >> (bp & 7)) & 1);
            out |= bit << i;
        }
        self.bit_pos = next;
        Ok(out)
    }

    fn read_vbr_u128(&mut self, width: u32, end_bits: usize) -> Result<u128, AlError> {
        if !(2..=32).contains(&width) {
            return Err(AlError::parse(
                "shader::dxil",
                format!("invalid VBR width {width}"),
            ));
        }
        let payload_bits = width - 1;
        let payload_mask = (1u64 << payload_bits) - 1;
        let cont_bit = 1u64 << payload_bits;
        let mut acc = 0u128;
        let mut shift = 0u32;
        for _ in 0..16 {
            let chunk = self.read_bits(width, end_bits)?;
            let low = u128::from(chunk & payload_mask);
            if shift >= 128 {
                return Err(AlError::parse("shader::dxil", "VBR integer overflow"));
            }
            acc |= low << shift;
            if (chunk & cont_bit) == 0 {
                return Ok(acc);
            }
            shift += payload_bits;
        }
        Err(AlError::parse(
            "shader::dxil",
            "unterminated VBR integer in DXIL bitstream",
        ))
    }

    fn read_vbr(&mut self, width: u32, end_bits: usize) -> Result<u64, AlError> {
        Ok(self.read_vbr_u128(width, end_bits)? as u64)
    }

    fn align_32(&mut self, end_bits: usize) -> Result<(), AlError> {
        let rem = self.bit_pos & 31;
        if rem != 0 {
            let pad = 32 - rem;
            let next = self
                .bit_pos
                .checked_add(pad)
                .ok_or_else(|| AlError::parse("shader::dxil", "align32 overflow"))?;
            if next > end_bits || next > self.total_bits {
                return Err(AlError::parse(
                    "shader::dxil",
                    "DXIL bitstream truncated during align32",
                ));
            }
            self.bit_pos = next;
        }
        Ok(())
    }

    fn read_char6(&mut self, end_bits: usize) -> Result<u8, AlError> {
        let v = self.read_bits(6, end_bits)? as u8;
        Ok(match v {
            0..=25 => b'a' + v,
            26..=51 => b'A' + (v - 26),
            52..=61 => b'0' + (v - 52),
            62 => b'.',
            _ => b'_',
        })
    }

    fn read_abbrev_scalar(&mut self, op: &AbbrevOp, end_bits: usize) -> Result<u64, AlError> {
        match op {
            AbbrevOp::Literal(v) => Ok(*v),
            AbbrevOp::Fixed(w) => self.read_bits(*w, end_bits),
            AbbrevOp::Vbr(w) => self.read_vbr(*w, end_bits),
            AbbrevOp::Char6 => Ok(u64::from(self.read_char6(end_bits)?)),
            AbbrevOp::Array(_) | AbbrevOp::Blob => Err(AlError::parse(
                "shader::dxil",
                "nested Array/Blob encoding inside scalar abbreviation operand",
            )),
        }
    }

    fn read_single_abbrev_op(&mut self, end_bits: usize) -> Result<AbbrevOp, AlError> {
        let is_literal = self.read_bits(1, end_bits)?;
        if is_literal != 0 {
            let lit = self.read_vbr(8, end_bits)?;
            return Ok(AbbrevOp::Literal(lit));
        }
        let enc = self.read_bits(3, end_bits)?;
        match enc {
            1 => {
                let w = self.read_vbr(5, end_bits)? as u32;
                if w > 64 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("Fixed abbrev width {w} > 64"),
                    ));
                }
                Ok(AbbrevOp::Fixed(w))
            }
            2 => {
                let w = self.read_vbr(5, end_bits)? as u32;
                if !(2..=32).contains(&w) {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("VBR abbrev width {w} out of range 2..=32"),
                    ));
                }
                Ok(AbbrevOp::Vbr(w))
            }
            3 => Ok(AbbrevOp::Array(Box::new(AbbrevOp::Literal(0)))),
            4 => Ok(AbbrevOp::Char6),
            5 => Ok(AbbrevOp::Blob),
            other => Err(AlError::parse(
                "shader::dxil",
                format!("unknown abbreviation encoding {other}"),
            )),
        }
    }

    fn read_abbrev_def_llvm(&mut self, end_bits: usize) -> Result<AbbrevDef, AlError> {
        let num_ops = self.read_vbr(5, end_bits)? as usize;
        if num_ops == 0 || num_ops > 256 {
            return Err(AlError::parse(
                "shader::dxil",
                format!("invalid DEFINE_ABBREV operand count {num_ops}"),
            ));
        }
        let mut ops = Vec::with_capacity(num_ops);
        let mut i = 0usize;
        while i < num_ops {
            let is_literal = self.read_bits(1, end_bits)?;
            if is_literal != 0 {
                let lit = self.read_vbr(8, end_bits)?;
                ops.push(AbbrevOp::Literal(lit));
                i += 1;
                continue;
            }
            let enc = self.read_bits(3, end_bits)?;
            match enc {
                1 => {
                    let w = self.read_vbr(5, end_bits)? as u32;
                    if w > 64 {
                        return Err(AlError::parse("shader::dxil", "Fixed width > 64"));
                    }
                    ops.push(AbbrevOp::Fixed(w));
                    i += 1;
                }
                2 => {
                    let w = self.read_vbr(5, end_bits)? as u32;
                    if !(2..=32).contains(&w) {
                        return Err(AlError::parse("shader::dxil", "VBR width invalid"));
                    }
                    ops.push(AbbrevOp::Vbr(w));
                    i += 1;
                }
                3 => {
                    if i + 2 != num_ops {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "Array abbreviation operand must appear second-to-last",
                        ));
                    }
                    let elem = self.read_single_abbrev_op(end_bits)?;
                    if matches!(elem, AbbrevOp::Array(_) | AbbrevOp::Blob) {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "Array element encoding cannot be Array or Blob",
                        ));
                    }
                    ops.push(AbbrevOp::Array(Box::new(elem)));
                    i += 2;
                }
                4 => {
                    ops.push(AbbrevOp::Char6);
                    i += 1;
                }
                5 => {
                    if i + 1 != num_ops {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "Blob abbreviation operand must appear last",
                        ));
                    }
                    ops.push(AbbrevOp::Blob);
                    i += 1;
                }
                other => {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("unknown abbreviation encoding {other}"),
                    ));
                }
            }
        }
        Ok(AbbrevDef { ops })
    }

    fn read_abbreviated_record(
        &mut self,
        def: &AbbrevDef,
        end_bits: usize,
    ) -> Result<BitcodeRecord, AlError> {
        if def.ops.is_empty() {
            return Err(AlError::parse("shader::dxil", "empty abbreviation"));
        }
        let code = self.read_abbrev_scalar(&def.ops[0], end_bits)? as u32;
        let mut ops = Vec::new();
        let mut blob = Vec::new();
        for op in &def.ops[1..] {
            match op {
                AbbrevOp::Array(elem_op) => {
                    let len = self.read_vbr(6, end_bits)? as usize;
                    let max_array_len = if matches!(&**elem_op, AbbrevOp::Literal(_)) {
                        1024
                    } else {
                        262_144
                    };
                    if len > max_array_len {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "bitcode array length overflow",
                        ));
                    }
                    ops.reserve(len.min(1024));
                    for _ in 0..len {
                        ops.push(self.read_abbrev_scalar(elem_op, end_bits)?);
                    }
                }
                AbbrevOp::Blob => {
                    let len = self.read_vbr(6, end_bits)? as usize;
                    self.align_32(end_bits)?;
                    let byte_off = self.bit_pos >> 3;
                    let byte_end = byte_off
                        .checked_add(len)
                        .ok_or_else(|| AlError::parse("shader::dxil", "blob length overflow"))?;
                    if byte_end * 8 > end_bits || byte_end > self.data.len() {
                        return Err(AlError::parse("shader::dxil", "blob exceeds block bounds"));
                    }
                    blob = self.data[byte_off..byte_end].to_vec();
                    self.bit_pos = byte_end * 8;
                    self.align_32(end_bits)?;
                }
                scalar => {
                    ops.push(self.read_abbrev_scalar(scalar, end_bits)?);
                }
            }
        }
        Ok(BitcodeRecord { code, ops, blob })
    }
}

// ---- Parsed Bitcode Block Tree ----

#[derive(Debug, Clone)]
enum BitcodeItem {
    Record(BitcodeRecord),
    Block(BitcodeBlock),
}

#[derive(Debug, Clone)]
struct BitcodeBlock {
    id: u32,
    items: Vec<BitcodeItem>,
}

fn parse_bitcode_stream(bytes: &[u8]) -> Result<Vec<BitcodeBlock>, AlError> {
    let mut r = BitstreamReader::new(bytes)?;
    let mut block_info_abbrevs: BTreeMap<u32, Vec<AbbrevDef>> = BTreeMap::new();
    let mut top_blocks = Vec::new();
    let mut record_count = 0usize;

    while r.bit_pos < r.total_bits {
        let total_bits = r.total_bits;
        let abbrev_id = r.read_bits(2, total_bits)? as u32;
        if abbrev_id != ENTER_SUBBLOCK {
            return Err(AlError::parse(
                "shader::dxil",
                format!("expected ENTER_SUBBLOCK at top level, got abbrev {abbrev_id}"),
            ));
        }
        let blk = parse_subblock(
            &mut r,
            total_bits,
            0,
            &mut block_info_abbrevs,
            &mut record_count,
        )?;
        if blk.id != BLOCKINFO_BLOCK_ID {
            top_blocks.push(blk);
        }
    }

    if top_blocks.is_empty() {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL bitcode stream contains no MODULE_BLOCK",
        ));
    }
    Ok(top_blocks)
}

fn parse_subblock(
    r: &mut BitstreamReader<'_>,
    parent_end_bits: usize,
    depth: usize,
    block_info_abbrevs: &mut BTreeMap<u32, Vec<AbbrevDef>>,
    record_count: &mut usize,
) -> Result<BitcodeBlock, AlError> {
    if depth >= MAX_BLOCK_DEPTH {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL bitcode block nesting exceeds safety limit",
        ));
    }
    let block_id = r.read_vbr(8, parent_end_bits)? as u32;
    let abbrev_width = r.read_vbr(4, parent_end_bits)? as u32;
    if !(2..=32).contains(&abbrev_width) {
        return Err(AlError::parse(
            "shader::dxil",
            format!("invalid block abbrev width {abbrev_width}"),
        ));
    }
    r.align_32(parent_end_bits)?;
    let len_words = r.read_bits(32, parent_end_bits)? as usize;
    let block_end_bits = r
        .bit_pos
        .checked_add(
            len_words
                .checked_mul(32)
                .ok_or_else(|| AlError::parse("shader::dxil", "block bit length overflow"))?,
        )
        .ok_or_else(|| AlError::parse("shader::dxil", "block end offset overflow"))?;
    if block_end_bits > parent_end_bits || block_end_bits > r.total_bits {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL subblock declared length exceeds parent bounds",
        ));
    }

    let mut local_abbrevs = block_info_abbrevs
        .get(&block_id)
        .cloned()
        .unwrap_or_default();
    let mut current_bid = 0u32;
    let mut items = Vec::new();

    loop {
        if r.bit_pos >= block_end_bits {
            return Err(AlError::parse(
                "shader::dxil",
                format!("DXIL block {block_id} missing END_BLOCK"),
            ));
        }
        *record_count += 1;
        if *record_count > MAX_RECORDS {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL record count exceeds safety limit",
            ));
        }
        let abbrev_id = r.read_bits(abbrev_width, block_end_bits)? as u32;
        match abbrev_id {
            END_BLOCK => {
                r.align_32(block_end_bits)?;
                if r.bit_pos < block_end_bits {
                    r.bit_pos = block_end_bits;
                }
                return Ok(BitcodeBlock {
                    id: block_id,
                    items,
                });
            }
            ENTER_SUBBLOCK => {
                let sub = parse_subblock(
                    r,
                    block_end_bits,
                    depth + 1,
                    block_info_abbrevs,
                    record_count,
                )?;
                if sub.id != BLOCKINFO_BLOCK_ID {
                    items.push(BitcodeItem::Block(sub));
                }
            }
            DEFINE_ABBREV => {
                let def = r.read_abbrev_def_llvm(block_end_bits)?;
                if block_id == BLOCKINFO_BLOCK_ID {
                    let list = block_info_abbrevs.entry(current_bid).or_default();
                    if list.len() >= MAX_ABBREVS_PER_BLOCK {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "BLOCKINFO abbrev limit exceeded",
                        ));
                    }
                    list.push(def);
                } else {
                    if local_abbrevs.len() >= MAX_ABBREVS_PER_BLOCK {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "block abbrev limit exceeded",
                        ));
                    }
                    local_abbrevs.push(def);
                }
            }
            UNABBREV_RECORD => {
                let code = r.read_vbr(6, block_end_bits)? as u32;
                let num_ops = r.read_vbr(6, block_end_bits)? as usize;
                if num_ops > 262_144 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "unabbrev operand count overflow",
                    ));
                }
                let mut ops = Vec::with_capacity(num_ops.min(1024));
                for _ in 0..num_ops {
                    ops.push(r.read_vbr(6, block_end_bits)?);
                }
                if block_id == BLOCKINFO_BLOCK_ID
                    && code == BLOCKINFO_CODE_SETBID
                    && !ops.is_empty()
                {
                    current_bid = ops[0] as u32;
                } else if block_id != BLOCKINFO_BLOCK_ID {
                    items.push(BitcodeItem::Record(BitcodeRecord {
                        code,
                        ops,
                        blob: Vec::new(),
                    }));
                }
            }
            idx => {
                let abbrev_idx = (idx - 4) as usize;
                let def = local_abbrevs.get(abbrev_idx).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxil",
                        format!("unknown abbreviation ID {idx} in block {block_id}"),
                    )
                })?;
                let rec = r.read_abbreviated_record(def, block_end_bits)?;
                if block_id != BLOCKINFO_BLOCK_ID {
                    items.push(BitcodeItem::Record(rec));
                }
            }
        }
    }
}

// ---- LLVM 3.7 IR Representation ----

#[derive(Debug, Clone, PartialEq, Eq)]
enum LlvmType {
    Void,
    Half,
    Float,
    Double,
    Label,
    Opaque,
    Metadata,
    Integer(u32),
    Pointer {
        pointee: usize,
        addr_space: u32,
    },
    Array {
        len: u64,
        elem: usize,
    },
    Vector {
        len: u32,
        elem: usize,
    },
    Function {
        is_vararg: bool,
        ret: usize,
        params: Vec<usize>,
    },
    Struct {
        name: Option<String>,
        is_packed: bool,
        fields: Vec<usize>,
    },
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum LlvmConstant {
    Null,
    Undef,
    Int(u64),
    FloatBits(u32),
    DoubleBits(u64),
    Aggregate(Vec<usize>),
    Bytes(Vec<u8>),
    Data(Vec<u64>),
    ConstExprGep { base: usize, indices: Vec<usize> },
    ConstExprCast { val: usize },
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum LlvmValueKind {
    GlobalVar { ty: usize, init: Option<usize> },
    FunctionDecl { fn_ty: usize, is_proto: bool },
    FuncArg { ty: usize, arg_index: u32 },
    Constant { ty: usize, val: LlvmConstant },
    Inst { ty: usize },
    ForwardRef { ty: usize },
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct LlvmValue {
    ty: usize,
    name: Option<String>,
    kind: LlvmValueKind,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum MetadataItem {
    String(String),
    Value { ty: usize, val_id: usize },
    Node(Vec<Option<usize>>),
    Location,
    Null,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum IrInstruction {
    BinOp {
        res_id: usize,
        ty: usize,
        op: u32,
        lhs: usize,
        rhs: usize,
    },
    Cast {
        res_id: usize,
        dst_ty: usize,
        op: u32,
        val: usize,
    },
    Cmp {
        res_id: usize,
        ty: usize,
        lhs: usize,
        rhs: usize,
        pred: u32,
    },
    Select {
        res_id: usize,
        ty: usize,
        cond: usize,
        t_val: usize,
        f_val: usize,
    },
    ExtractVal {
        res_id: usize,
        ty: usize,
        agg: usize,
        indices: Vec<u32>,
    },
    InsertVal {
        res_id: usize,
        ty: usize,
        agg: usize,
        val: usize,
        indices: Vec<u32>,
    },
    ExtractElt {
        res_id: usize,
        ty: usize,
        vec: usize,
        idx: usize,
    },
    InsertElt {
        res_id: usize,
        ty: usize,
        vec: usize,
        elt: usize,
        idx: usize,
    },
    Alloca {
        res_id: usize,
        elem_ty: usize,
        ptr_ty: usize,
    },
    Load {
        res_id: usize,
        ty: usize,
        ptr: usize,
    },
    Store {
        ptr: usize,
        val: usize,
    },
    AtomicRmw {
        res_id: usize,
        ty: usize,
        op: u32,
        ptr: usize,
        val: usize,
    },
    Gep {
        res_id: usize,
        ptr_ty: usize,
        base: usize,
        indices: Vec<usize>,
    },
    Phi {
        res_id: usize,
        ty: usize,
        incoming: Vec<(usize, usize)>, // (val_id, pred_bb)
    },
    Call {
        res_id: Option<usize>,
        ret_ty: usize,
        callee_id: usize,
        callee_name: String,
        args: Vec<usize>,
    },
    Ret {
        val: Option<usize>,
    },
    Br {
        target_bb: usize,
    },
    CondBr {
        true_bb: usize,
        false_bb: usize,
        cond: usize,
    },
    Switch {
        cond: usize,
        default_bb: usize,
        cases: Vec<(u64, usize)>,
    },
    Unreachable,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct ParsedFunction {
    fn_val_id: usize,
    name: String,
    fn_ty: usize,
    values: Vec<LlvmValue>,
    blocks: Vec<Vec<IrInstruction>>,
}

// ---- DXIL Metadata Structures ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DxilResClass {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct DxilResDesc {
    class: DxilResClass,
    range_id: u32,
    global_val_id: Option<usize>,
    reg: u32,
    space: u32,
    range_size: u32,
    shape: u32, // 1=1D, 2=2D, 3=2DMS, 4=3D, 5=Cube, 6=1DArray, 7=2DArray, 8=2DMSArray, 9=CubeArray, 10=TypedBuffer, 11=RawBuffer, 12=StructuredBuffer, 16=RTAccelerationStructure
    elem_type: u32, // 4=I32, 5=U32, 9=F32
    stride_bytes: u32,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct DxilSigElem {
    sig_id: u32,
    semantic_name: String,
    semantic_index: u32,
    sys_val_kind: u32,
    comp_type: u32, // 1=u32, 2=i32, 3=f32
    rows: u32,
    cols: u32,
    start_row: u32,
    start_col: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DxilGsState {
    input_primitive: u32,
    max_vertex_count: u32,
    active_stream_mask: u32,
    output_topology: u32,
    instance_count: u32,
}

impl Default for DxilGsState {
    fn default() -> Self {
        Self {
            input_primitive: 1,
            max_vertex_count: 4,
            active_stream_mask: 1,
            output_topology: 5,
            instance_count: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DxilMsState {
    max_vertex_count: u32,
    max_primitive_count: u32,
    output_topology: u32, // 1=line, 2=triangle
    payload_size_bytes: u32,
}

impl Default for DxilMsState {
    fn default() -> Self {
        Self {
            max_vertex_count: 128,
            max_primitive_count: 128,
            output_topology: 2,
            payload_size_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct DxilAsState {
    payload_size_bytes: u32,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct ParsedDxilModule {
    stage: ShaderStage,
    sm_major: u8,
    sm_minor: u8,
    workgroup_size: [u32; 3],
    gs_state: Option<DxilGsState>,
    ms_state: Option<DxilMsState>,
    as_state: Option<DxilAsState>,
    types: Vec<LlvmType>,
    module_values: Vec<LlvmValue>,
    metadata: Vec<MetadataItem>,
    named_metadata: BTreeMap<String, Vec<usize>>,
    inputs: Vec<DxilSigElem>,
    outputs: Vec<DxilSigElem>,
    prim_outputs: Vec<DxilSigElem>,
    resources: Vec<DxilResDesc>,
    entry_function: Option<ParsedFunction>,
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/lib/Bitcode/Reader/BitcodeReader.cpp
fn decode_sign_rotated_vbr(v: u64) -> i64 {
    if v == 1 {
        return i64::MIN;
    }
    let mag = (v >> 1) as i64;
    if (v & 1) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    }
}

fn record_string(ops: &[u64], blob: &[u8]) -> String {
    if !blob.is_empty() {
        return String::from_utf8_lossy(blob).into_owned();
    }
    let bytes: Vec<u8> = ops.iter().map(|&v| (v & 0xFF) as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn parse_types_block(blk: &BitcodeBlock, types: &mut Vec<LlvmType>) -> Result<(), AlError> {
    let mut struct_name_pending: Option<String> = None;
    for item in &blk.items {
        let BitcodeItem::Record(rec) = item else {
            continue;
        };
        if types.len() >= MAX_TYPES {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL type table exceeds safety limit",
            ));
        }
        match rec.code {
            TYPE_CODE_NUMENTRY => {
                let n = rec.ops.first().copied().unwrap_or(0) as usize;
                if n > MAX_TYPES {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "NUMENTRY exceeds type safety cap",
                    ));
                }
                types.reserve(n.min(1024));
            }
            TYPE_CODE_VOID => types.push(LlvmType::Void),
            TYPE_CODE_HALF => types.push(LlvmType::Half),
            TYPE_CODE_FLOAT => types.push(LlvmType::Float),
            TYPE_CODE_DOUBLE => types.push(LlvmType::Double),
            TYPE_CODE_LABEL => types.push(LlvmType::Label),
            TYPE_CODE_OPAQUE => {
                types.push(LlvmType::Opaque);
                struct_name_pending = None;
            }
            TYPE_CODE_METADATA => types.push(LlvmType::Metadata),
            TYPE_CODE_INTEGER => {
                let width = rec.ops.first().copied().unwrap_or(32) as u32;
                types.push(LlvmType::Integer(width));
            }
            TYPE_CODE_POINTER => {
                let pointee = rec.ops.first().copied().unwrap_or(0) as usize;
                let addr_space = rec.ops.get(1).copied().unwrap_or(0) as u32;
                types.push(LlvmType::Pointer {
                    pointee,
                    addr_space,
                });
            }
            TYPE_CODE_ARRAY => {
                let len = rec.ops.first().copied().unwrap_or(1);
                let elem = rec.ops.get(1).copied().unwrap_or(0) as usize;
                types.push(LlvmType::Array { len, elem });
            }
            TYPE_CODE_VECTOR => {
                let len = rec.ops.first().copied().unwrap_or(4) as u32;
                let elem = rec.ops.get(1).copied().unwrap_or(0) as usize;
                types.push(LlvmType::Vector { len, elem });
            }
            TYPE_CODE_FUNCTION_OLD => {
                let is_vararg = rec.ops.first().copied().unwrap_or(0) != 0;
                let ret = rec.ops.get(2).copied().unwrap_or(0) as usize;
                let params = rec
                    .ops
                    .get(3..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                types.push(LlvmType::Function {
                    is_vararg,
                    ret,
                    params,
                });
            }
            TYPE_CODE_FUNCTION => {
                let is_vararg = rec.ops.first().copied().unwrap_or(0) != 0;
                let ret = rec.ops.get(1).copied().unwrap_or(0) as usize;
                let params = rec
                    .ops
                    .get(2..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                types.push(LlvmType::Function {
                    is_vararg,
                    ret,
                    params,
                });
            }
            TYPE_CODE_STRUCT_NAME => {
                struct_name_pending = Some(record_string(&rec.ops, &rec.blob));
            }
            TYPE_CODE_STRUCT_ANON => {
                let is_packed = rec.ops.first().copied().unwrap_or(0) != 0;
                let fields = rec
                    .ops
                    .get(1..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                types.push(LlvmType::Struct {
                    name: None,
                    is_packed,
                    fields,
                });
            }
            TYPE_CODE_STRUCT_NAMED => {
                let is_packed = rec.ops.first().copied().unwrap_or(0) != 0;
                let fields = rec
                    .ops
                    .get(1..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                types.push(LlvmType::Struct {
                    name: struct_name_pending.take(),
                    is_packed,
                    fields,
                });
            }
            _ => {
                types.push(LlvmType::Opaque);
            }
        }
    }
    Ok(())
}

fn parse_constants_block(
    blk: &BitcodeBlock,
    types: &[LlvmType],
    values: &mut Vec<LlvmValue>,
) -> Result<(), AlError> {
    let mut cur_ty = 0usize;
    for item in &blk.items {
        let BitcodeItem::Record(rec) = item else {
            continue;
        };
        if values.len() >= MAX_VALUES {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL value table exceeds safety limit",
            ));
        }
        match rec.code {
            CST_CODE_SETTYPE => {
                cur_ty = rec.ops.first().copied().unwrap_or(0) as usize;
            }
            CST_CODE_NULL => {
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Null,
                    },
                });
            }
            CST_CODE_UNDEF => {
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Undef,
                    },
                });
            }
            CST_CODE_INTEGER => {
                let raw = rec.ops.first().copied().unwrap_or(0);
                let signed = decode_sign_rotated_vbr(raw);
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Int(signed as u64),
                    },
                });
            }
            CST_CODE_WIDE_INTEGER => {
                let raw = rec.ops.first().copied().unwrap_or(0);
                let signed = decode_sign_rotated_vbr(raw);
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Int(signed as u64),
                    },
                });
            }
            CST_CODE_FLOAT => {
                let raw = rec.ops.first().copied().unwrap_or(0);
                let val = match types.get(cur_ty) {
                    Some(LlvmType::Double) => LlvmConstant::DoubleBits(raw),
                    _ => LlvmConstant::FloatBits(raw as u32),
                };
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant { ty: cur_ty, val },
                });
            }
            CST_CODE_AGGREGATE => {
                let elems = rec.ops.iter().map(|&v| v as usize).collect();
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Aggregate(elems),
                    },
                });
            }
            CST_CODE_STRING | CST_CODE_CSTRING => {
                let mut bytes: Vec<u8> = rec.ops.iter().map(|&v| (v & 0xFF) as u8).collect();
                if rec.code == CST_CODE_CSTRING {
                    bytes.push(0);
                }
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Bytes(bytes),
                    },
                });
            }
            CST_CODE_DATA => {
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Data(rec.ops.clone()),
                    },
                });
            }
            CST_CODE_CE_CAST => {
                let val = rec.ops.get(2).copied().unwrap_or(0) as usize;
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::ConstExprCast { val },
                    },
                });
            }
            CST_CODE_CE_GEP | CST_CODE_CE_INBOUNDS_GEP | CST_CODE_CE_GEP_32 => {
                // LLVM 3.7: optional explicit pointee type if ops.len() is odd, followed by (op_ty, op_val) pairs.
                // Modern LLVM CST_CODE_CE_GEP(32): [pointee_ty, flags, (op_ty, op_val)...] when len >= 4 and rec.code == 32.
                let start = if rec.code == CST_CODE_CE_GEP_32 && rec.ops.len() >= 4 {
                    2
                } else if (rec.ops.len() % 2) == 1 {
                    1
                } else {
                    0
                };
                let mut pair_vals = Vec::new();
                let mut i = start;
                while i + 1 < rec.ops.len() {
                    pair_vals.push(rec.ops[i + 1] as usize);
                    i += 2;
                }
                let base = pair_vals.first().copied().unwrap_or(0);
                let indices = if pair_vals.len() > 1 {
                    pair_vals[1..].to_vec()
                } else {
                    Vec::new()
                };
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::ConstExprGep { base, indices },
                    },
                });
            }
            _ => {
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Null,
                    },
                });
            }
        }
    }
    Ok(())
}

fn parse_value_symtab_block(blk: &BitcodeBlock, values: &mut [LlvmValue]) {
    for item in &blk.items {
        let BitcodeItem::Record(rec) = item else {
            continue;
        };
        if rec.code == VST_CODE_ENTRY && !rec.ops.is_empty() {
            let val_id = rec.ops[0] as usize;
            let name = record_string(&rec.ops[1..], &rec.blob);
            if let Some(slot) = values.get_mut(val_id) {
                slot.name = Some(name);
            }
        }
    }
}

fn parse_metadata_block(
    blk: &BitcodeBlock,
    metadata: &mut Vec<MetadataItem>,
    named_metadata: &mut BTreeMap<String, Vec<usize>>,
) -> Result<(), AlError> {
    let mut pending_name: Option<String> = None;
    for item in &blk.items {
        let BitcodeItem::Record(rec) = item else {
            continue;
        };
        if metadata.len() >= MAX_METADATA {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL metadata exceeds safety limit",
            ));
        }
        match rec.code {
            METADATA_STRING => {
                metadata.push(MetadataItem::String(record_string(&rec.ops, &rec.blob)));
            }
            METADATA_VALUE => {
                let ty = rec.ops.first().copied().unwrap_or(0) as usize;
                let val_id = rec.ops.get(1).copied().unwrap_or(0) as usize;
                metadata.push(MetadataItem::Value { ty, val_id });
            }
            METADATA_NODE | METADATA_DISTINCT_NODE => {
                let elems = rec
                    .ops
                    .iter()
                    .map(|&v| if v == 0 { None } else { Some((v - 1) as usize) })
                    .collect();
                metadata.push(MetadataItem::Node(elems));
            }
            METADATA_NAME => {
                pending_name = Some(record_string(&rec.ops, &rec.blob));
            }
            METADATA_NAMED_NODE => {
                if let Some(name) = pending_name.take() {
                    let ids: Vec<usize> = rec.ops.iter().map(|&v| v as usize).collect();
                    named_metadata.insert(name, ids);
                }
            }
            METADATA_KIND => {}
            METADATA_LOCATION => {
                metadata.push(MetadataItem::Location);
            }
            METADATA_OLD_NODE | METADATA_OLD_FN_NODE => {
                metadata.push(MetadataItem::Null);
            }
            11..=30 => {
                metadata.push(MetadataItem::Null);
            }
            _ => {}
        }
    }
    Ok(())
}

fn md_as_node(metadata: &[MetadataItem], id: Option<usize>) -> Option<&[Option<usize>]> {
    match metadata.get(id?)? {
        MetadataItem::Node(items) => Some(items.as_slice()),
        _ => None,
    }
}

fn md_as_str(metadata: &[MetadataItem], id: Option<usize>) -> Option<&str> {
    match metadata.get(id?)? {
        MetadataItem::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn md_as_int(metadata: &[MetadataItem], values: &[LlvmValue], id: Option<usize>) -> Option<i64> {
    let MetadataItem::Value { val_id, .. } = metadata.get(id?)? else {
        return None;
    };
    let val = values.get(*val_id)?;
    match &val.kind {
        LlvmValueKind::Constant {
            val: LlvmConstant::Int(v),
            ..
        } => Some(*v as i64),
        LlvmValueKind::Constant {
            val: LlvmConstant::Null,
            ..
        } => Some(0),
        _ => None,
    }
}

fn md_as_func_val_id(metadata: &[MetadataItem], id: Option<usize>) -> Option<usize> {
    let MetadataItem::Value { val_id, .. } = metadata.get(id?)? else {
        return None;
    };
    Some(*val_id)
}

/// Entry point metadata discovered inside a DXIL `lib_6_*` library container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilLibraryEntryDesc {
    pub export_name: String,
    pub raw_name: String,
    pub stage: ShaderStage,
}

#[derive(Debug, Clone)]
struct DxilLibraryEntryMeta {
    fn_val_id: usize,
    export_name: String,
    raw_name: String,
    stage: ShaderStage,
}

struct ExtractedDxilMeta {
    stage: ShaderStage,
    sm_major: u8,
    sm_minor: u8,
    workgroup_size: [u32; 3],
    gs_state: Option<DxilGsState>,
    ms_state: Option<DxilMsState>,
    as_state: Option<DxilAsState>,
    entry_fn_val_id: Option<usize>,
    lib_entries: Vec<DxilLibraryEntryMeta>,
    inputs: Vec<DxilSigElem>,
    outputs: Vec<DxilSigElem>,
    prim_outputs: Vec<DxilSigElem>,
    resources: Vec<DxilResDesc>,
}

fn extract_dxil_metadata(
    header_hint: Option<(ShaderStage, u8, u8)>,
    container_inputs: &[DxbcSignatureElement],
    container_outputs: &[DxbcSignatureElement],
    values: &[LlvmValue],
    metadata: &[MetadataItem],
    named_metadata: &BTreeMap<String, Vec<usize>>,
) -> ExtractedDxilMeta {
    let mut stage = header_hint.map_or(ShaderStage::Fragment, |h| h.0);
    let mut sm_major = header_hint.map_or(6, |h| h.1);
    let mut sm_minor = header_hint.map_or(0, |h| h.2);

    if let Some(sm_nodes) = named_metadata.get("dx.shaderModel") {
        if let Some(elems) = md_as_node(metadata, sm_nodes.first().copied()) {
            if let Some(s) = md_as_str(metadata, elems.first().copied().flatten()) {
                stage = match s {
                    "vs" => ShaderStage::Vertex,
                    "ps" => ShaderStage::Fragment,
                    "cs" => ShaderStage::Compute,
                    "gs" => ShaderStage::Geometry,
                    "hs" => ShaderStage::Hull,
                    "ds" => ShaderStage::Domain,
                    "as" => ShaderStage::Amplification,
                    "ms" => ShaderStage::Mesh,
                    _ => stage,
                };
            }
            if let Some(maj) = md_as_int(metadata, values, elems.get(1).copied().flatten()) {
                sm_major = maj as u8;
            }
            if let Some(min) = md_as_int(metadata, values, elems.get(2).copied().flatten()) {
                sm_minor = min as u8;
            }
        }
    }

    let mut workgroup_size = [1u32, 1, 1];
    let mut gs_state: Option<DxilGsState> = None;
    let mut ms_state: Option<DxilMsState> = None;
    let mut as_state: Option<DxilAsState> = None;
    let mut entry_fn_val_id = None;
    let mut lib_entries = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut prim_outputs = Vec::new();
    let mut resources = Vec::new();

    if let Some(eps) = named_metadata.get("dx.entryPoints") {
        for &ep_md_id in eps {
            let Some(ep) = md_as_node(metadata, Some(ep_md_id)) else {
                continue;
            };
            let ep_fn_id = md_as_func_val_id(metadata, ep.first().copied().flatten());
            if entry_fn_val_id.is_none() {
                entry_fn_val_id = ep_fn_id;
            }
            if inputs.is_empty() && outputs.is_empty() {
                if let Some(sigs) = md_as_node(metadata, ep.get(2).copied().flatten()) {
                    if let Some(in_list) = md_as_node(metadata, sigs.first().copied().flatten()) {
                        for &item in in_list {
                            if let Some(se) = parse_dxil_sig_elem(metadata, values, item) {
                                inputs.push(se);
                            }
                        }
                    }
                    if let Some(out_list) = md_as_node(metadata, sigs.get(1).copied().flatten()) {
                        for &item in out_list {
                            if let Some(se) = parse_dxil_sig_elem(metadata, values, item) {
                                outputs.push(se);
                            }
                        }
                    }
                    if let Some(prim_list) = md_as_node(metadata, sigs.get(2).copied().flatten()) {
                        for &item in prim_list {
                            if let Some(se) = parse_dxil_sig_elem(metadata, values, item) {
                                prim_outputs.push(se);
                            }
                        }
                    }
                }
            }
            if resources.is_empty() {
                if let Some(res_node) = md_as_node(metadata, ep.get(3).copied().flatten()) {
                    parse_dxil_resources_node(metadata, values, res_node, &mut resources);
                }
            }
            let mut ep_shader_kind: Option<ShaderStage> = None;
            if let Some(props) = md_as_node(metadata, ep.get(4).copied().flatten()) {
                let mut i = 0usize;
                while i + 1 < props.len() {
                    let tag = md_as_int(metadata, values, props[i]);
                    if tag == Some(4) {
                        if let Some(nt) = md_as_node(metadata, props[i + 1]) {
                            let x = md_as_int(metadata, values, nt.first().copied().flatten())
                                .unwrap_or(1)
                                .max(1) as u32;
                            let y = md_as_int(metadata, values, nt.get(1).copied().flatten())
                                .unwrap_or(1)
                                .max(1) as u32;
                            let z = md_as_int(metadata, values, nt.get(2).copied().flatten())
                                .unwrap_or(1)
                                .max(1) as u32;
                            workgroup_size = [x, y, z];
                        }
                    } else if tag == Some(1) {
                        // DXIL kDxilGSStateTag: !{inputPrimitive, maxVertexCount, activeStreamMask, outputTopology, instanceCount}
                        if let Some(gs) = md_as_node(metadata, props[i + 1]) {
                            let input_primitive =
                                md_as_int(metadata, values, gs.first().copied().flatten())
                                    .unwrap_or(1) as u32;
                            let max_vertex_count =
                                md_as_int(metadata, values, gs.get(1).copied().flatten())
                                    .unwrap_or(4)
                                    .max(1) as u32;
                            let active_stream_mask =
                                md_as_int(metadata, values, gs.get(2).copied().flatten())
                                    .unwrap_or(1) as u32;
                            let output_topology =
                                md_as_int(metadata, values, gs.get(3).copied().flatten())
                                    .unwrap_or(5) as u32;
                            let instance_count =
                                md_as_int(metadata, values, gs.get(4).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                            gs_state = Some(DxilGsState {
                                input_primitive,
                                max_vertex_count,
                                active_stream_mask,
                                output_topology,
                                instance_count,
                            });
                        }
                    } else if tag == Some(8) {
                        // DXIL kDxilShaderKindTag (Raytracing pipeline stage kinds)
                        if let Some(sk) = md_as_int(metadata, values, props[i + 1]) {
                            ep_shader_kind = match sk {
                                0 => Some(ShaderStage::Fragment),
                                1 => Some(ShaderStage::Vertex),
                                2 => Some(ShaderStage::Geometry),
                                3 => Some(ShaderStage::Hull),
                                4 => Some(ShaderStage::Domain),
                                5 => Some(ShaderStage::Compute),
                                7 => Some(ShaderStage::RayGeneration),
                                8 => Some(ShaderStage::Intersection),
                                9 => Some(ShaderStage::AnyHit),
                                10 => Some(ShaderStage::ClosestHit),
                                11 => Some(ShaderStage::Miss),
                                12 => Some(ShaderStage::Callable),
                                13 => Some(ShaderStage::Mesh),
                                14 => Some(ShaderStage::Amplification),
                                _ => None,
                            };
                        }
                    } else if tag == Some(9) {
                        // DXIL kDxilMSStateTag: !{!{wg_x, wg_y, wg_z}, maxVerts, maxPrims, outTopology, payloadBytes}
                        if let Some(ms) = md_as_node(metadata, props[i + 1]) {
                            if let Some(nt) = md_as_node(metadata, ms.first().copied().flatten()) {
                                let x = md_as_int(metadata, values, nt.first().copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                let y = md_as_int(metadata, values, nt.get(1).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                let z = md_as_int(metadata, values, nt.get(2).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                workgroup_size = [x, y, z];
                            }
                            let max_vertex_count =
                                md_as_int(metadata, values, ms.get(1).copied().flatten())
                                    .unwrap_or(128)
                                    .max(1) as u32;
                            let max_primitive_count =
                                md_as_int(metadata, values, ms.get(2).copied().flatten())
                                    .unwrap_or(128)
                                    .max(1) as u32;
                            let output_topology =
                                md_as_int(metadata, values, ms.get(3).copied().flatten())
                                    .unwrap_or(2) as u32;
                            let payload_size_bytes =
                                md_as_int(metadata, values, ms.get(4).copied().flatten())
                                    .unwrap_or(0)
                                    .max(0) as u32;
                            ms_state = Some(DxilMsState {
                                max_vertex_count,
                                max_primitive_count,
                                output_topology,
                                payload_size_bytes,
                            });
                        }
                    } else if tag == Some(10) {
                        // DXIL kDxilASStateTag: !{!{wg_x, wg_y, wg_z}, payloadBytes}
                        if let Some(as_node) = md_as_node(metadata, props[i + 1]) {
                            if let Some(nt) =
                                md_as_node(metadata, as_node.first().copied().flatten())
                            {
                                let x = md_as_int(metadata, values, nt.first().copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                let y = md_as_int(metadata, values, nt.get(1).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                let z = md_as_int(metadata, values, nt.get(2).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                workgroup_size = [x, y, z];
                            }
                            let payload_size_bytes =
                                md_as_int(metadata, values, as_node.get(1).copied().flatten())
                                    .unwrap_or(0)
                                    .max(0) as u32;
                            as_state = Some(DxilAsState { payload_size_bytes });
                        }
                    }
                    i += 2;
                }
            }
            if let Some(fn_vid) = ep_fn_id {
                let raw_name = values
                    .get(fn_vid)
                    .and_then(|v| v.name.clone())
                    .unwrap_or_else(|| format!("entry_{fn_vid}"));
                let raw_export = md_as_str(metadata, ep.get(1).copied().flatten())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&raw_name);
                let export_name = demangle_dxil_export_name(raw_export);
                let ep_stage = ep_shader_kind.unwrap_or(stage);
                lib_entries.push(DxilLibraryEntryMeta {
                    fn_val_id: fn_vid,
                    export_name,
                    raw_name,
                    stage: ep_stage,
                });
            }
        }
    }

    if resources.is_empty() {
        if let Some(res_nodes) = named_metadata.get("dx.resources") {
            if let Some(res_node) = md_as_node(metadata, res_nodes.first().copied()) {
                parse_dxil_resources_node(metadata, values, res_node, &mut resources);
            }
        }
    }

    if inputs.is_empty() && !container_inputs.is_empty() {
        for (idx, s) in container_inputs.iter().enumerate() {
            inputs.push(DxilSigElem {
                sig_id: idx as u32,
                semantic_name: s.semantic_name.clone(),
                semantic_index: s.semantic_index,
                sys_val_kind: s.system_value_type,
                comp_type: s.component_type,
                rows: 1,
                cols: 4,
                start_row: s.register,
                start_col: 0,
            });
        }
    }
    if outputs.is_empty() && !container_outputs.is_empty() {
        for (idx, s) in container_outputs.iter().enumerate() {
            outputs.push(DxilSigElem {
                sig_id: idx as u32,
                semantic_name: s.semantic_name.clone(),
                semantic_index: s.semantic_index,
                sys_val_kind: s.system_value_type,
                comp_type: s.component_type,
                rows: 1,
                cols: 4,
                start_row: s.register,
                start_col: 0,
            });
        }
    }

    ExtractedDxilMeta {
        stage,
        sm_major,
        sm_minor,
        workgroup_size,
        gs_state,
        ms_state,
        as_state,
        entry_fn_val_id,
        lib_entries,
        inputs,
        outputs,
        prim_outputs,
        resources,
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#signature-element
fn normalize_dxil_semantic_kind_to_d3d_name(semantic_kind: u32) -> u32 {
    match semantic_kind {
        1 => 6,   // VertexID -> D3D_NAME_VERTEX_ID
        2 => 8,   // InstanceID -> D3D_NAME_INSTANCE_ID
        3 => 1,   // Position -> D3D_NAME_POSITION
        13 => 9,  // IsFrontFace -> D3D_NAME_IS_FRONT_FACE
        16 => 64, // Target -> D3D_NAME_TARGET
        17 => 65, // Depth -> D3D_NAME_DEPTH
        _ => 0,
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/DXIL/DxilConstants.h
fn normalize_dxil_comp_type_to_dxbc(comp_type: u32) -> u32 {
    match comp_type {
        4 => 2, // DXIL I32 -> DXBC SINT32 (2)
        5 => 1, // DXIL U32 -> DXBC UINT32 (1)
        9 => 3, // DXIL F32 -> DXBC FLOAT32 (3)
        other => other,
    }
}

fn parse_dxil_sig_elem(
    metadata: &[MetadataItem],
    values: &[LlvmValue],
    id: Option<usize>,
) -> Option<DxilSigElem> {
    let fields = md_as_node(metadata, id)?;
    let sig_id = md_as_int(metadata, values, fields.first().copied().flatten())? as u32;
    let semantic_name = md_as_str(metadata, fields.get(1).copied().flatten())
        .unwrap_or("TEXCOORD")
        .to_owned();
    let raw_comp_type =
        md_as_int(metadata, values, fields.get(2).copied().flatten()).unwrap_or(9) as u32;
    let comp_type = normalize_dxil_comp_type_to_dxbc(raw_comp_type);
    // Field 3 is DXIL SemanticKind (field 5 is InterpolationMode).
    let raw_sem_kind =
        md_as_int(metadata, values, fields.get(3).copied().flatten()).unwrap_or(0) as u32;
    let sys_val_kind = normalize_dxil_semantic_kind_to_d3d_name(raw_sem_kind);
    let semantic_index = md_as_node(metadata, fields.get(4).copied().flatten())
        .and_then(|n| md_as_int(metadata, values, n.first().copied().flatten()))
        .unwrap_or(0) as u32;
    let rows = md_as_int(metadata, values, fields.get(6).copied().flatten()).unwrap_or(1) as u32;
    let cols = md_as_int(metadata, values, fields.get(7).copied().flatten()).unwrap_or(4) as u32;
    let start_row = md_as_int(metadata, values, fields.get(8).copied().flatten())
        .unwrap_or(sig_id as i64) as u32;
    let start_col =
        md_as_int(metadata, values, fields.get(9).copied().flatten()).unwrap_or(0) as u32;
    Some(DxilSigElem {
        sig_id,
        semantic_name,
        semantic_index,
        sys_val_kind,
        comp_type,
        rows,
        cols,
        start_row,
        start_col,
    })
}

fn parse_dxil_resources_node(
    metadata: &[MetadataItem],
    values: &[LlvmValue],
    res_node: &[Option<usize>],
    out: &mut Vec<DxilResDesc>,
) {
    let classes = [
        (0usize, DxilResClass::Srv),
        (1usize, DxilResClass::Uav),
        (2usize, DxilResClass::Cbv),
        (3usize, DxilResClass::Sampler),
    ];
    for (slot_idx, class) in classes {
        let Some(list) = md_as_node(metadata, res_node.get(slot_idx).copied().flatten()) else {
            continue;
        };
        for &entry_id in list {
            let Some(fields) = md_as_node(metadata, entry_id) else {
                continue;
            };
            let range_id =
                md_as_int(metadata, values, fields.first().copied().flatten()).unwrap_or(0) as u32;
            let global_val_id = md_as_func_val_id(metadata, fields.get(1).copied().flatten());
            let space =
                md_as_int(metadata, values, fields.get(3).copied().flatten()).unwrap_or(0) as u32;
            let reg =
                md_as_int(metadata, values, fields.get(4).copied().flatten()).unwrap_or(0) as u32;
            let range_size =
                md_as_int(metadata, values, fields.get(5).copied().flatten()).unwrap_or(1) as u32;
            let shape =
                md_as_int(metadata, values, fields.get(6).copied().flatten()).unwrap_or(2) as u32;
            let mut stride_bytes = 4u32;
            let mut elem_type = 9u32;
            if matches!(class, DxilResClass::Srv | DxilResClass::Uav) {
                let tags_idx = if class == DxilResClass::Uav { 10 } else { 8 };
                if let Some(tags) = md_as_node(metadata, fields.get(tags_idx).copied().flatten()) {
                    let mut ti = 0usize;
                    while ti + 1 < tags.len() {
                        match md_as_int(metadata, values, tags[ti]) {
                            Some(0) => {
                                if let Some(et) = md_as_int(metadata, values, tags[ti + 1]) {
                                    elem_type = et as u32;
                                }
                            }
                            Some(1) => {
                                if let Some(sb) = md_as_int(metadata, values, tags[ti + 1]) {
                                    stride_bytes = (sb as u32).max(4);
                                }
                            }
                            _ => {}
                        }
                        ti += 2;
                    }
                }
            }
            out.push(DxilResDesc {
                class,
                range_id,
                global_val_id,
                reg,
                space,
                range_size,
                shape,
                elem_type,
                stride_bytes,
            });
        }
    }
}

fn read_val_id_rel(
    raw_op: u64,
    cur_val_id: usize,
    use_relative: bool,
    values: &[LlvmValue],
) -> Result<usize, AlError> {
    if !use_relative {
        let idx = usize::try_from(raw_op)
            .map_err(|_| AlError::parse("shader::dxil", "value ID overflows usize"))?;
        if idx >= MAX_VALUES {
            return Err(AlError::parse(
                "shader::dxil",
                format!("out-of-range value ID {idx} (limit {MAX_VALUES})"),
            ));
        }
        return Ok(idx);
    }
    let delta = raw_op as usize;
    if delta <= cur_val_id {
        let idx = cur_val_id - delta;
        if idx < values.len() {
            return Ok(idx);
        }
    }
    // Two's complement forward reference fallback (32-bit wrap in BitcodeWriter)
    let wrapped = (cur_val_id as u32).wrapping_sub(raw_op as u32) as usize;
    if wrapped < MAX_VALUES {
        return Ok(wrapped);
    }
    Err(AlError::parse(
        "shader::dxil",
        format!("out-of-range relative value ID {raw_op} at cursor {cur_val_id}"),
    ))
}

fn read_val_type_pair(
    ops: &[u64],
    cursor: &mut usize,
    cur_val_id: usize,
    use_relative: bool,
    values: &mut Vec<LlvmValue>,
) -> Result<(usize, usize), AlError> {
    let raw = *ops
        .get(*cursor)
        .ok_or_else(|| AlError::parse("shader::dxil", "truncated value-type pair operand"))?;
    *cursor += 1;
    let val_id = read_val_id_rel(raw, cur_val_id, use_relative, values)?;
    if let Some(v) = values.get(val_id) {
        return Ok((val_id, v.ty));
    }
    let explicit_ty = *ops
        .get(*cursor)
        .ok_or_else(|| AlError::parse("shader::dxil", "missing forward-ref type ID"))?
        as usize;
    *cursor += 1;
    while values.len() <= val_id {
        values.push(LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::ForwardRef { ty: 0 },
        });
    }
    values[val_id] = LlvmValue {
        ty: explicit_ty,
        name: None,
        kind: LlvmValueKind::ForwardRef { ty: explicit_ty },
    };
    Ok((val_id, explicit_ty))
}

fn read_plain_val(
    ops: &[u64],
    cursor: &mut usize,
    cur_val_id: usize,
    use_relative: bool,
    fallback_ty: usize,
    values: &mut Vec<LlvmValue>,
) -> Result<usize, AlError> {
    let raw = *ops
        .get(*cursor)
        .ok_or_else(|| AlError::parse("shader::dxil", "truncated value operand"))?;
    *cursor += 1;
    let val_id = read_val_id_rel(raw, cur_val_id, use_relative, values)?;
    if val_id >= values.len() {
        while values.len() <= val_id {
            values.push(LlvmValue {
                ty: fallback_ty,
                name: None,
                kind: LlvmValueKind::ForwardRef { ty: fallback_ty },
            });
        }
    }
    Ok(val_id)
}

fn push_inst_value(values: &mut Vec<LlvmValue>, slot_id: usize, ty: usize) {
    while values.len() <= slot_id {
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
    }
    values[slot_id].ty = ty;
    values[slot_id].kind = LlvmValueKind::Inst { ty };
}

fn find_or_insert_ptr_type(types: &mut Vec<LlvmType>, pointee: usize, addr_space: u32) -> usize {
    if let Some(pos) = types.iter().position(|t| {
        matches!(
            t,
            LlvmType::Pointer {
                pointee: p,
                addr_space: a
            } if *p == pointee && *a == addr_space
        )
    }) {
        return pos;
    }
    let idx = types.len();
    types.push(LlvmType::Pointer {
        pointee,
        addr_space,
    });
    idx
}

fn parse_function_block(
    blk: &BitcodeBlock,
    fn_val_id: usize,
    fn_name: String,
    fn_ty: usize,
    types: &mut Vec<LlvmType>,
    module_values: &[LlvmValue],
    use_relative: bool,
) -> Result<ParsedFunction, AlError> {
    let mut values = module_values.to_vec();
    let param_tys = match types.get(fn_ty) {
        Some(LlvmType::Function { params, .. }) => params.clone(),
        _ => Vec::new(),
    };
    for (idx, &pty) in param_tys.iter().enumerate() {
        values.push(LlvmValue {
            ty: pty,
            name: None,
            kind: LlvmValueKind::FuncArg {
                ty: pty,
                arg_index: idx as u32,
            },
        });
    }
    let mut cur_val_id = values.len();
    let mut blocks: Vec<Vec<IrInstruction>> = vec![Vec::new()];
    let mut cur_bb = 0usize;

    for item in &blk.items {
        match item {
            BitcodeItem::Block(sub) if sub.id == CONSTANTS_BLOCK_ID => {
                let start = values.len();
                parse_constants_block(sub, types, &mut values)?;
                cur_val_id += values.len() - start;
            }
            BitcodeItem::Block(sub) if sub.id == VALUE_SYMTAB_BLOCK_ID => {
                parse_value_symtab_block(sub, &mut values);
            }
            BitcodeItem::Block(_) => {}
            BitcodeItem::Record(rec) => {
                while cur_bb >= blocks.len() {
                    blocks.push(Vec::new());
                }
                match rec.code {
                    FUNC_CODE_DECLAREBLOCKS => {
                        let n = rec.ops.first().copied().unwrap_or(1).max(1) as usize;
                        if n > 16_384 {
                            return Err(AlError::parse("shader::dxil", "too many basic blocks"));
                        }
                        if blocks.len() < n {
                            blocks.resize_with(n, Vec::new);
                        }
                    }
                    FUNC_CODE_INST_BINOP => {
                        let mut c = 0usize;
                        let (lhs, ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let rhs = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            ty,
                            &mut values,
                        )?;
                        let op = *rec.ops.get(c).unwrap_or(&0) as u32;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ty);
                        blocks[cur_bb].push(IrInstruction::BinOp {
                            res_id,
                            ty,
                            op,
                            lhs,
                            rhs,
                        });
                    }
                    FUNC_CODE_INST_CAST => {
                        let mut c = 0usize;
                        let (val, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let dst_ty = *rec.ops.get(c).unwrap_or(&0) as usize;
                        let op = *rec.ops.get(c + 1).unwrap_or(&0) as u32;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, dst_ty);
                        blocks[cur_bb].push(IrInstruction::Cast {
                            res_id,
                            dst_ty,
                            op,
                            val,
                        });
                    }
                    FUNC_CODE_INST_CMP2 => {
                        let mut c = 0usize;
                        let (lhs, op_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let rhs = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            op_ty,
                            &mut values,
                        )?;
                        let pred = *rec.ops.get(c).unwrap_or(&0) as u32;
                        let bool_ty = types
                            .iter()
                            .position(|t| *t == LlvmType::Integer(1))
                            .unwrap_or(op_ty);
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, bool_ty);
                        blocks[cur_bb].push(IrInstruction::Cmp {
                            res_id,
                            ty: bool_ty,
                            lhs,
                            rhs,
                            pred,
                        });
                    }
                    FUNC_CODE_INST_VSELECT => {
                        let mut c = 0usize;
                        let (t_val, ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let f_val = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            ty,
                            &mut values,
                        )?;
                        let cond = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            0,
                            &mut values,
                        )?;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ty);
                        blocks[cur_bb].push(IrInstruction::Select {
                            res_id,
                            ty,
                            cond,
                            t_val,
                            f_val,
                        });
                    }
                    FUNC_CODE_INST_EXTRACTVAL => {
                        let mut c = 0usize;
                        let (agg, agg_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let indices: Vec<u32> = rec.ops[c..].iter().map(|&v| v as u32).collect();
                        let mut ty = agg_ty;
                        for &idx in &indices {
                            ty = match types.get(ty) {
                                Some(LlvmType::Struct { fields, .. }) => {
                                    fields.get(idx as usize).copied().unwrap_or(0)
                                }
                                Some(LlvmType::Array { elem, .. }) => *elem,
                                _ => 0,
                            };
                        }
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ty);
                        blocks[cur_bb].push(IrInstruction::ExtractVal {
                            res_id,
                            ty,
                            agg,
                            indices,
                        });
                    }
                    FUNC_CODE_INST_INSERTVAL => {
                        let mut c = 0usize;
                        let (agg, agg_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let (val, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let indices: Vec<u32> = rec.ops[c..].iter().map(|&v| v as u32).collect();
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, agg_ty);
                        blocks[cur_bb].push(IrInstruction::InsertVal {
                            res_id,
                            ty: agg_ty,
                            agg,
                            val,
                            indices,
                        });
                    }
                    FUNC_CODE_INST_EXTRACTELT => {
                        let mut c = 0usize;
                        let (vec, vec_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let (idx, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elem_ty = match types.get(vec_ty) {
                            Some(LlvmType::Vector { elem, .. }) => *elem,
                            _ => 0,
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, elem_ty);
                        blocks[cur_bb].push(IrInstruction::ExtractElt {
                            res_id,
                            ty: elem_ty,
                            vec,
                            idx,
                        });
                    }
                    FUNC_CODE_INST_INSERTELT => {
                        let mut c = 0usize;
                        let (vec, vec_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elt = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            0,
                            &mut values,
                        )?;
                        let (idx, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, vec_ty);
                        blocks[cur_bb].push(IrInstruction::InsertElt {
                            res_id,
                            ty: vec_ty,
                            vec,
                            elt,
                            idx,
                        });
                    }
                    FUNC_CODE_INST_SHUFFLEVEC => {
                        let mut c = 0usize;
                        let (v1, v1_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let _v2 = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            v1_ty,
                            &mut values,
                        )?;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, v1_ty);
                        let _ = v1;
                    }
                    FUNC_CODE_INST_ALLOCA => {
                        let ty0 = *rec.ops.first().unwrap_or(&0) as usize;
                        let align_and_flags = rec.ops.get(3).copied().unwrap_or(0);
                        let explicit_type = (align_and_flags & (1 << 6)) != 0;
                        let (elem_ty, ptr_ty) = if explicit_type
                            || !matches!(types.get(ty0), Some(LlvmType::Pointer { .. }))
                        {
                            let pty = find_or_insert_ptr_type(types, ty0, 0);
                            (ty0, pty)
                        } else {
                            let elem = match types.get(ty0) {
                                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                                _ => ty0,
                            };
                            (elem, ty0)
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ptr_ty);
                        blocks[cur_bb].push(IrInstruction::Alloca {
                            res_id,
                            elem_ty,
                            ptr_ty,
                        });
                    }
                    FUNC_CODE_INST_LOAD => {
                        let mut c = 0usize;
                        let (ptr, ptr_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elem_ty = if rec.ops.len().saturating_sub(c) >= 3 {
                            rec.ops[c] as usize
                        } else {
                            match types.get(ptr_ty) {
                                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                                _ => 0,
                            }
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, elem_ty);
                        blocks[cur_bb].push(IrInstruction::Load {
                            res_id,
                            ty: elem_ty,
                            ptr,
                        });
                    }
                    FUNC_CODE_INST_STORE | FUNC_CODE_INST_STORE_OLD => {
                        let mut c = 0usize;
                        let (ptr, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let (val, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        blocks[cur_bb].push(IrInstruction::Store { ptr, val });
                    }
                    FUNC_CODE_INST_ATOMICRMW => {
                        let mut c = 0usize;
                        let (ptr, ptr_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elem_ty = match types.get(ptr_ty) {
                            Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                            _ => 0,
                        };
                        let val = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            elem_ty,
                            &mut values,
                        )?;
                        let op = *rec.ops.get(c).unwrap_or(&0) as u32;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, elem_ty);
                        blocks[cur_bb].push(IrInstruction::AtomicRmw {
                            res_id,
                            ty: elem_ty,
                            op,
                            ptr,
                            val,
                        });
                    }
                    FUNC_CODE_INST_FENCE => {
                        // Memory ordering + sync scope only (void instruction; does not allocate a value ID).
                    }
                    FUNC_CODE_INST_GEP
                    | FUNC_CODE_INST_GEP_OLD
                    | FUNC_CODE_INST_INBOUNDS_GEP_OLD => {
                        let mut c = if rec.code == FUNC_CODE_INST_GEP { 2 } else { 0 };
                        if rec.code == FUNC_CODE_INST_GEP && rec.ops.len() >= 2 {
                            // [inbounds, elem_ty, ptr_pair, indices...]
                        } else {
                            c = 0;
                        }
                        let (base, ptr_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let mut indices = Vec::new();
                        while c < rec.ops.len() {
                            let (idx, _) = read_val_type_pair(
                                &rec.ops,
                                &mut c,
                                cur_val_id,
                                use_relative,
                                &mut values,
                            )?;
                            indices.push(idx);
                        }
                        let base_addr_space = match types.get(ptr_ty) {
                            Some(LlvmType::Pointer { addr_space, .. }) => *addr_space,
                            _ => 0,
                        };
                        let mut walked_elem_ty =
                            if rec.code == FUNC_CODE_INST_GEP && rec.ops.len() >= 2 {
                                rec.ops[1] as usize
                            } else {
                                match types.get(ptr_ty) {
                                    Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                                    _ => 0,
                                }
                            };
                        for &idx_val in indices.iter().skip(1) {
                            walked_elem_ty = match types.get(walked_elem_ty) {
                                Some(LlvmType::Array { elem, .. })
                                | Some(LlvmType::Vector { elem, .. }) => *elem,
                                Some(LlvmType::Struct { fields, .. }) => {
                                    let ci = resolve_const_u32_in_values(idx_val, &values)
                                        .unwrap_or(0)
                                        as usize;
                                    fields.get(ci).copied().unwrap_or(walked_elem_ty)
                                }
                                _ => break,
                            };
                        }
                        let res_ptr_ty = if walked_elem_ty != 0 {
                            find_or_insert_ptr_type(types, walked_elem_ty, base_addr_space)
                        } else {
                            ptr_ty
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, res_ptr_ty);
                        blocks[cur_bb].push(IrInstruction::Gep {
                            res_id,
                            ptr_ty: res_ptr_ty,
                            base,
                            indices,
                        });
                    }
                    FUNC_CODE_INST_PHI => {
                        let ty = *rec.ops.first().unwrap_or(&0) as usize;
                        let mut incoming = Vec::new();
                        let mut c = 1usize;
                        while c + 1 < rec.ops.len() {
                            let raw_v = rec.ops[c];
                            let bb = rec.ops[c + 1] as usize;
                            let val_id = if use_relative {
                                let delta = decode_sign_rotated_vbr(raw_v);
                                let computed = (cur_val_id as i64).wrapping_sub(delta);
                                if computed < 0 || computed as usize >= MAX_VALUES {
                                    return Err(AlError::parse(
                                        "shader::dxil",
                                        "PHI incoming value ID out of bounds",
                                    ));
                                }
                                computed as usize
                            } else {
                                let id = usize::try_from(raw_v).map_err(|_| {
                                    AlError::parse(
                                        "shader::dxil",
                                        "PHI incoming value ID out of bounds",
                                    )
                                })?;
                                if id >= MAX_VALUES {
                                    return Err(AlError::parse(
                                        "shader::dxil",
                                        "PHI incoming value ID out of bounds",
                                    ));
                                }
                                id
                            };
                            while values.len() <= val_id {
                                values.push(LlvmValue {
                                    ty,
                                    name: None,
                                    kind: LlvmValueKind::ForwardRef { ty },
                                });
                            }
                            incoming.push((val_id, bb));
                            c += 2;
                        }
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ty);
                        blocks[cur_bb].push(IrInstruction::Phi {
                            res_id,
                            ty,
                            incoming,
                        });
                    }
                    FUNC_CODE_INST_CALL => {
                        let cc_info = rec.ops.get(1).copied().unwrap_or(0);
                        let mut c = 2usize;
                        // Spec: LLVM 3.7 BitcodeReader.cpp — CALL_FMF (bit 17) precedes explicit fn type & callee.
                        if (cc_info & (1 << 17)) != 0 {
                            c += 1;
                        }
                        let explicit_fn_ty = if (cc_info & (1 << 15)) != 0 {
                            let fty = *rec.ops.get(c).unwrap_or(&0) as usize;
                            c += 1;
                            Some(fty)
                        } else {
                            None
                        };
                        let (callee_id, callee_val_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let fty_idx =
                            explicit_fn_ty.unwrap_or_else(|| match types.get(callee_val_ty) {
                                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                                _ => callee_val_ty,
                            });
                        let (ret_ty, param_tys_fn, is_vararg) = match types.get(fty_idx) {
                            Some(LlvmType::Function {
                                is_vararg,
                                ret,
                                params,
                            }) => (*ret, params.clone(), *is_vararg),
                            _ => (0, Vec::new(), false),
                        };
                        let mut args = Vec::new();
                        let mut arg_idx = 0usize;
                        while c < rec.ops.len() {
                            if let Some(&pty) = param_tys_fn.get(arg_idx) {
                                if matches!(types.get(pty), Some(LlvmType::Metadata)) {
                                    c += 1;
                                    arg_idx += 1;
                                    continue;
                                }
                                let v = read_plain_val(
                                    &rec.ops,
                                    &mut c,
                                    cur_val_id,
                                    use_relative,
                                    pty,
                                    &mut values,
                                )?;
                                args.push(v);
                            } else if is_vararg {
                                let (v, _) = read_val_type_pair(
                                    &rec.ops,
                                    &mut c,
                                    cur_val_id,
                                    use_relative,
                                    &mut values,
                                )?;
                                args.push(v);
                            } else {
                                let v = read_plain_val(
                                    &rec.ops,
                                    &mut c,
                                    cur_val_id,
                                    use_relative,
                                    0,
                                    &mut values,
                                )?;
                                args.push(v);
                            }
                            arg_idx += 1;
                        }
                        let callee_name = values
                            .get(callee_id)
                            .and_then(|v| v.name.clone())
                            .unwrap_or_default();
                        let is_void = matches!(types.get(ret_ty), Some(LlvmType::Void) | None);
                        let res_id = if is_void {
                            None
                        } else {
                            let id = cur_val_id;
                            cur_val_id += 1;
                            push_inst_value(&mut values, id, ret_ty);
                            Some(id)
                        };
                        blocks[cur_bb].push(IrInstruction::Call {
                            res_id,
                            ret_ty,
                            callee_id,
                            callee_name,
                            args,
                        });
                    }
                    FUNC_CODE_INST_RET => {
                        let val = if rec.ops.is_empty() {
                            None
                        } else {
                            let mut c = 0usize;
                            let (v, _) = read_val_type_pair(
                                &rec.ops,
                                &mut c,
                                cur_val_id,
                                use_relative,
                                &mut values,
                            )?;
                            Some(v)
                        };
                        blocks[cur_bb].push(IrInstruction::Ret { val });
                        cur_bb += 1;
                    }
                    FUNC_CODE_INST_BR => {
                        if rec.ops.len() == 1 {
                            blocks[cur_bb].push(IrInstruction::Br {
                                target_bb: rec.ops[0] as usize,
                            });
                        } else if rec.ops.len() >= 3 {
                            let true_bb = rec.ops[0] as usize;
                            let false_bb = rec.ops[1] as usize;
                            let mut c = 2usize;
                            let cond = read_plain_val(
                                &rec.ops,
                                &mut c,
                                cur_val_id,
                                use_relative,
                                0,
                                &mut values,
                            )?;
                            blocks[cur_bb].push(IrInstruction::CondBr {
                                true_bb,
                                false_bb,
                                cond,
                            });
                        }
                        cur_bb += 1;
                    }
                    FUNC_CODE_INST_SWITCH => {
                        let cond = rec
                            .ops
                            .get(1)
                            .map(|&raw| read_val_id_rel(raw, cur_val_id, use_relative, &values))
                            .transpose()?
                            .unwrap_or(0);
                        let default_bb = rec.ops.get(2).copied().unwrap_or(0) as usize;
                        let mut cases = Vec::new();
                        let mut c = 3usize;
                        while c + 1 < rec.ops.len() {
                            // In LLVM 3.7 bitcode, FUNC_CODE_INST_SWITCH encodes the condition operand
                            // relative to cur_val_id when use_relative is set, whereas case constants
                            // are always stored as absolute ValueList indices.
                            let case_val_id = rec.ops[c] as usize;
                            let case_val = match values.get(case_val_id).map(|v| &v.kind) {
                                Some(LlvmValueKind::Constant {
                                    val: LlvmConstant::Int(v),
                                    ..
                                }) => *v,
                                _ => 0,
                            };
                            let bb = rec.ops[c + 1] as usize;
                            cases.push((case_val, bb));
                            c += 2;
                        }
                        blocks[cur_bb].push(IrInstruction::Switch {
                            cond,
                            default_bb,
                            cases,
                        });
                        cur_bb += 1;
                    }
                    FUNC_CODE_INST_UNREACHABLE => {
                        blocks[cur_bb].push(IrInstruction::Unreachable);
                        cur_bb += 1;
                    }
                    _ => {}
                }
            }
        }
    }

    // Drop trailing empty placeholder block if any
    while blocks.len() > 1 && blocks.last().is_some_and(Vec::is_empty) {
        blocks.pop();
    }

    Ok(ParsedFunction {
        fn_val_id,
        name: fn_name,
        fn_ty,
        values,
        blocks,
    })
}

fn parse_dxil_module(
    bitcode: &[u8],
    header_hint: Option<(ShaderStage, u8, u8)>,
    container_inputs: &[DxbcSignatureElement],
    container_outputs: &[DxbcSignatureElement],
) -> Result<ParsedDxilModule, AlError> {
    parse_dxil_module_for_entry(
        bitcode,
        header_hint,
        container_inputs,
        container_outputs,
        None,
    )
    .map(|(m, _)| m)
}

fn parse_dxil_module_for_entry(
    bitcode: &[u8],
    header_hint: Option<(ShaderStage, u8, u8)>,
    container_inputs: &[DxbcSignatureElement],
    container_outputs: &[DxbcSignatureElement],
    target_export: Option<&str>,
) -> Result<(ParsedDxilModule, Vec<DxilLibraryEntryMeta>), AlError> {
    let top_blocks = parse_bitcode_stream(bitcode)?;
    let module_blk = top_blocks
        .iter()
        .find(|b| b.id == MODULE_BLOCK_ID)
        .ok_or_else(|| AlError::parse("shader::dxil", "missing LLVM MODULE_BLOCK"))?;

    let mut use_relative = false;
    let mut types = Vec::new();
    let mut values = Vec::new();
    let mut metadata = Vec::new();
    let mut named_metadata = BTreeMap::new();
    let mut defined_fn_queue: Vec<(usize, usize)> = Vec::new();
    let mut fn_blocks: Vec<&BitcodeBlock> = Vec::new();

    for item in &module_blk.items {
        match item {
            BitcodeItem::Record(rec) => match rec.code {
                MODULE_CODE_VERSION => {
                    let ver = rec.ops.first().copied().unwrap_or(0);
                    use_relative = ver >= 1;
                }
                MODULE_CODE_GLOBALVAR => {
                    if values.len() >= MAX_VALUES {
                        return Err(AlError::parse("shader::dxil", "value limit exceeded"));
                    }
                    let raw_ty = rec.ops.first().copied().unwrap_or(0) as usize;
                    let flags = rec.ops.get(1).copied().unwrap_or(0);
                    // Spec: LLVM 3.7 BitcodeReader.cpp — `(flags & 2) != 0` means `raw_ty` is the explicit
                    // value/pointee type and must be wrapped in a Pointer; `(flags & 2) == 0` is already Pointer.
                    let explicit_ty = (flags & 2) != 0;
                    let ptr_ty = if explicit_ty {
                        let aspace = (flags >> 2) as u32;
                        let new_idx = types.len();
                        types.push(LlvmType::Pointer {
                            pointee: raw_ty,
                            addr_space: aspace,
                        });
                        new_idx
                    } else {
                        raw_ty
                    };
                    let init = rec.ops.get(2).copied().and_then(|v| {
                        if v == 0 {
                            None
                        } else {
                            Some((v - 1) as usize)
                        }
                    });
                    values.push(LlvmValue {
                        ty: ptr_ty,
                        name: None,
                        kind: LlvmValueKind::GlobalVar { ty: ptr_ty, init },
                    });
                }
                MODULE_CODE_FUNCTION => {
                    if values.len() >= MAX_VALUES {
                        return Err(AlError::parse("shader::dxil", "value limit exceeded"));
                    }
                    let raw_ty = rec.ops.first().copied().unwrap_or(0) as usize;
                    let is_proto = rec.ops.get(2).copied().unwrap_or(0) != 0;
                    let fn_ty = match types.get(raw_ty) {
                        Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                        _ => raw_ty,
                    };
                    let val_id = values.len();
                    values.push(LlvmValue {
                        ty: raw_ty,
                        name: None,
                        kind: LlvmValueKind::FunctionDecl { fn_ty, is_proto },
                    });
                    if !is_proto {
                        defined_fn_queue.push((val_id, fn_ty));
                    }
                }
                MODULE_CODE_ALIAS | MODULE_CODE_ALIAS_NEW => {
                    let ty = rec.ops.first().copied().unwrap_or(0) as usize;
                    values.push(LlvmValue {
                        ty,
                        name: None,
                        kind: LlvmValueKind::GlobalVar { ty, init: None },
                    });
                }
                _ => {}
            },
            BitcodeItem::Block(sub) => match sub.id {
                TYPE_BLOCK_ID_NEW => parse_types_block(sub, &mut types)?,
                CONSTANTS_BLOCK_ID => parse_constants_block(sub, &types, &mut values)?,
                VALUE_SYMTAB_BLOCK_ID => parse_value_symtab_block(sub, &mut values),
                METADATA_BLOCK_ID => {
                    parse_metadata_block(sub, &mut metadata, &mut named_metadata)?;
                }
                FUNCTION_BLOCK_ID => fn_blocks.push(sub),
                PARAMATTR_BLOCK_ID
                | PARAMATTR_GROUP_BLOCK_ID
                | METADATA_ATTACHMENT_ID
                | USELIST_BLOCK_ID => {}
                _ => {}
            },
        }
    }

    let ExtractedDxilMeta {
        mut stage,
        sm_major,
        sm_minor,
        workgroup_size,
        gs_state,
        ms_state,
        as_state,
        mut entry_fn_val_id,
        lib_entries,
        inputs,
        outputs,
        prim_outputs,
        resources,
    } = extract_dxil_metadata(
        header_hint,
        container_inputs,
        container_outputs,
        &values,
        &metadata,
        &named_metadata,
    );

    if let Some(target_name) = target_export {
        if let Some(matched) = lib_entries
            .iter()
            .find(|e| e.export_name == target_name || e.raw_name == target_name)
        {
            stage = matched.stage;
            entry_fn_val_id = Some(matched.fn_val_id);
        } else {
            return Err(AlError::parse(
                "shader::dxil",
                format!("DXIL library export `{target_name}` not found"),
            ));
        }
    }

    let mut parsed_fns = Vec::new();
    for (idx, blk) in fn_blocks.into_iter().enumerate() {
        let Some(&(fn_val_id, fn_ty)) = defined_fn_queue.get(idx) else {
            return Err(AlError::parse(
                "shader::dxil",
                "FUNCTION_BLOCK has no matching defined MODULE_CODE_FUNCTION",
            ));
        };
        let fn_name = values
            .get(fn_val_id)
            .and_then(|v| v.name.clone())
            .unwrap_or_else(|| format!("fn_{idx}"));
        if target_export.is_some() && Some(fn_val_id) != entry_fn_val_id {
            continue;
        }
        let pf = parse_function_block(
            blk,
            fn_val_id,
            fn_name,
            fn_ty,
            &mut types,
            &values,
            use_relative,
        )?;
        parsed_fns.push(pf);
    }

    let entry_function = if let Some(target_id) = entry_fn_val_id {
        parsed_fns
            .iter()
            .find(|f| f.fn_val_id == target_id)
            .cloned()
            .or_else(|| parsed_fns.into_iter().next())
    } else {
        parsed_fns.into_iter().next()
    };

    if entry_function.is_none() && target_export.is_some() {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL module contains no matching library entry function body",
        ));
    }
    if entry_function.is_none() && target_export.is_none() && lib_entries.is_empty() {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL module contains no entry function body",
        ));
    }

    Ok((
        ParsedDxilModule {
            stage,
            sm_major,
            sm_minor,
            workgroup_size,
            gs_state,
            ms_state,
            as_state,
            types,
            module_values: values,
            metadata,
            named_metadata,
            inputs,
            outputs,
            prim_outputs,
            resources,
            entry_function,
        },
        lib_entries,
    ))
}

/// Extracts reflection bindings and compute workgroup size from a `DXIL` chunk payload.
pub fn extract_dxil_spirv_bindings_and_wg(
    container: &DxbcContainer,
) -> Result<(ShaderStage, [u32; 3], Vec<DxbcSpirvBinding>), AlError> {
    let bitcode = extract_dxil_bitcode_slice(container)?;
    let hint = container.dxil_info.as_ref().and_then(|i| {
        i.program_stage
            .to_shader_stage()
            .ok()
            .map(|st| (st, i.sm_major, i.sm_minor))
    });
    let module = parse_dxil_module(
        bitcode,
        hint,
        &container.input_signature,
        &container.output_signature,
    )?;
    let bindings = collect_dxil_bindings(&module)?;
    Ok((module.stage, module.workgroup_size, bindings))
}

fn resolve_const_u32_in_values(val_id: usize, func_values: &[LlvmValue]) -> Option<u32> {
    let v = func_values.get(val_id)?;
    match &v.kind {
        LlvmValueKind::Constant {
            val: LlvmConstant::Int(n),
            ..
        } => Some(*n as u32),
        LlvmValueKind::Constant {
            val: LlvmConstant::Null,
            ..
        } => Some(0),
        _ => None,
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferupdatecounter
fn decode_counter_update(args: &[usize], values: &[LlvmValue]) -> Result<(usize, u32), AlError> {
    let &[_, handle, increment] = args else {
        return Err(AlError::parse(
            "shader::dxil",
            "invalid bufferUpdateCounter operands",
        ));
    };
    let delta = match resolve_const_u32_in_values(increment, values) {
        Some(1) => 1,
        Some(255 | u32::MAX) => u32::MAX, // i8 -1, with or without sign extension
        _ => {
            return Err(AlError::parse(
                "shader::dxil",
                "expected counter increment +1 or -1",
            ))
        }
    };
    Ok((handle, delta))
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#createhandlefrombinding
// Reflection and lowering must agree on both the absolute index and the NonUniform flag.
fn decode_register_handle(
    opcode: u32,
    args: &[usize],
    values: &[LlvmValue],
    resources: &[DxilResDesc],
) -> Result<DxilLoweredVal, AlError> {
    decode_register_handle_and_resource(opcode, args, values, resources).map(|(handle, _)| handle)
}

fn decode_register_handle_and_resource<'a>(
    opcode: u32,
    args: &[usize],
    values: &[LlvmValue],
    resources: &'a [DxilResDesc],
) -> Result<(DxilLoweredVal, Option<&'a DxilResDesc>), AlError> {
    let constant = |id| resolve_const_u32_in_values(id, values);
    let class_of = |raw| match raw {
        0 => Ok(DxilResClass::Srv),
        1 => Ok(DxilResClass::Uav),
        2 => Ok(DxilResClass::Cbv),
        3 => Ok(DxilResClass::Sampler),
        _ => Err(AlError::parse(
            "shader::dxil",
            format!("invalid resource class {raw}"),
        )),
    };
    let (class, resource, index_val_id, flag, space, base) = match (opcode, args) {
        (DXOP_CREATE_HANDLE_FROM_BINDING, &[_, binding, index, flag]) => {
            let (lower, upper, space, cls) = decode_dxil_res_bind(binding, values)?;
            let class = class_of(cls)?;
            // ResBind uses an inclusive upper bound. An unbounded declaration has
            // UINT_MAX for both the size in metadata and the upper bound in ResBind.
            let resource = resources.iter().find(|r| {
                r.class == class
                    && r.reg == lower
                    && r.space == space
                    && if r.range_size == u32::MAX {
                        upper == u32::MAX
                    } else {
                        r.range_size.checked_sub(1) == Some(upper - lower)
                    }
            });
            // With no metadata we can infer a single register, but not the descriptor
            // array type. Treating the range as a scalar would silently lose its index.
            if resource.is_none() && (lower != upper || !resources.is_empty()) {
                let message = format!(
                    "ResBind {class:?} space {space} [{lower}, {upper}] does not match dx.resources"
                );
                return Err(AlError::parse("shader::dxil", message));
            }
            (class, resource, index, flag, space, lower)
        }
        // Older synthetic createHandleFromBinding fixtures use the five-argument createHandle layout.
        (DXOP_CREATE_HANDLE | DXOP_CREATE_HANDLE_FROM_BINDING, &[_, cls, range, index, flag]) => {
            let class = class_of(constant(cls).ok_or_else(|| {
                AlError::parse("shader::dxil", "expected constant resource class")
            })?)?;
            let range_id = constant(range)
                .ok_or_else(|| AlError::parse("shader::dxil", "expected constant range ID"))?;
            let resource = resources
                .iter()
                .find(|r| r.class == class && r.range_id == range_id);
            let space = resource.map_or(0, |r| r.space);
            let base = resource.map_or(0, |r| r.reg);
            (class, resource, index, flag, space, base)
        }
        _ => {
            return Err(AlError::parse(
                "shader::dxil",
                "invalid register handle operands",
            ))
        }
    };
    let non_uniform = match constant(flag) {
        Some(0) => false,
        Some(1 | u32::MAX) => true, // LLVM i1 true can be sign-extended.
        _ => {
            return Err(AlError::parse(
                "shader::dxil",
                "expected constant i1 NonUniform flag",
            ))
        }
    };
    let mut reg = constant(index_val_id).unwrap_or(base);
    if let Some(r) = resource {
        if class == DxilResClass::Srv && !matches!(r.shape, 10..=12 | 16) && r.range_size > 1 {
            return Ok((
                DxilLoweredVal::TextureArrayHandle {
                    space,
                    base_reg: r.reg,
                    index_val_id,
                    non_uniform,
                },
                resource,
            ));
        }
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_descriptor_range
        // An unbounded buffer SRV includes the last register even when starting at t0.
        let unbounded_buffer_srv =
            class == DxilResClass::Srv && matches!(r.shape, 10..=12) && r.range_size == u32::MAX;
        if reg < r.reg || (!unbounded_buffer_srv && reg - r.reg >= r.range_size.max(1)) {
            reg = r.reg;
        }
    }
    Ok((DxilLoweredVal::Handle { class, space, reg }, resource))
}

#[derive(Default)]
struct ResolvedDxilResourceSlots {
    cb_slots: BTreeMap<(u32, u32), u32>,
    local_cbv_slots: BTreeMap<u32, (u32, u32)>,
    tex_slots: BTreeMap<(u32, u32), (u32, u32)>, // (space, reg) -> (shape, elem_type)
    tex_array_slots: BTreeMap<(u32, u32), (u32, u32)>, // (space, reg) -> (shape, elem_type)
    tex_array_non_uniform: BTreeSet<(u32, u32)>,
    accel_slots: BTreeSet<(u32, u32)>,
    samp_slots: BTreeSet<(u32, u32)>,
    // A buffer inferred from a call without dx.resources has no declared shape.
    srv_buf_slots: BTreeMap<(u32, u32), (u32, Option<u32>)>, // (space, reg) -> (stride_bytes, shape)
    uav_buf_slots: BTreeMap<(u32, u32), (u32, Option<u32>)>, // (space, reg) -> (stride_bytes, shape)
    uav_img_slots: BTreeMap<(u32, u32), (u32, u32)>,         // (space, reg) -> (shape, elem_type)
    uav_counter_slots: BTreeSet<(u32, u32)>,
}

/// Unifies `!dx.resources` metadata and instruction-level handle scans (`createHandle`,
/// `bufferLoad`/`rawBufferLoad`, `bufferStore`/`rawBufferStore`) so reflection bindings and
/// SPIR-V interface variables never diverge on standalone DXIL modules or `lib_6_3` exports.
fn resolve_dxil_resource_slots_scoped(
    resources: &[DxilResDesc],
    func: Option<&ParsedFunction>,
    is_library_entry: bool,
    local_cbv_byte_offsets: &BTreeMap<u32, u32>,
) -> Result<ResolvedDxilResourceSlots, AlError> {
    let mut slots = ResolvedDxilResourceSlots::default();
    let mut tex_array_ranges: Vec<(u32, u32, u32)> = Vec::new();
    let used_res_indices: Option<BTreeSet<usize>> = if is_library_entry {
        let mut used = BTreeSet::new();
        if let Some(f) = func {
            for blk in &f.blocks {
                for inst in blk {
                    if let IrInstruction::Load { ptr, .. } = inst {
                        if let Some((idx, _)) = resources
                            .iter()
                            .enumerate()
                            .find(|(_, r)| r.global_val_id == Some(*ptr))
                        {
                            used.insert(idx);
                        }
                    }
                }
            }
        }
        Some(used)
    } else {
        None
    };

    for (idx, res) in resources.iter().enumerate() {
        if let Some(used) = used_res_indices.as_ref() {
            if !used.contains(&idx) {
                continue;
            }
        }
        let key = (res.space, res.reg);
        match res.class {
            DxilResClass::Cbv => {
                let vec4s = res
                    .stride_bytes
                    .div_ceil(16)
                    .max(if is_library_entry { 1 } else { 4 });
                if res.space == 0 {
                    if let Some(&byte_off) = local_cbv_byte_offsets.get(&res.reg) {
                        slots.local_cbv_slots.insert(res.reg, (byte_off, vec4s));
                        continue;
                    }
                }
                slots.cb_slots.insert(key, vec4s);
            }
            DxilResClass::Srv => {
                if res.shape == 16 {
                    slots.accel_slots.insert(key);
                } else if matches!(res.shape, 10..=12) {
                    slots
                        .srv_buf_slots
                        .insert(key, (res.stride_bytes, Some(res.shape)));
                } else if res.range_size > 1 {
                    slots
                        .tex_array_slots
                        .insert(key, (res.shape, res.elem_type));
                    tex_array_ranges.push((res.space, res.reg, res.range_size));
                } else {
                    slots.tex_slots.insert(key, (res.shape, res.elem_type));
                }
            }
            DxilResClass::Sampler => {
                slots.samp_slots.insert(key);
            }
            DxilResClass::Uav => {
                if matches!(res.shape, 1..=9) {
                    slots.uav_img_slots.insert(key, (res.shape, res.elem_type));
                } else {
                    slots
                        .uav_buf_slots
                        .insert(key, (res.stride_bytes, Some(res.shape)));
                }
            }
        }
    }

    let in_tex_array = |sp: u32, r: u32| {
        tex_array_ranges
            .iter()
            .any(|&(s, base, sz)| s == sp && r >= base && (sz == u32::MAX || r - base < sz))
    };

    if let Some(func) = func {
        // Index definitions once, independent of block order, instead of rescanning for each use.
        let mut handles = BTreeMap::new();
        let mut annotations = BTreeMap::new();
        let mut image_members = BTreeSet::new();
        for inst in func.blocks.iter().flatten() {
            let IrInstruction::Call {
                res_id: Some(id),
                callee_name,
                args,
                ..
            } = inst
            else {
                continue;
            };
            if !callee_name.starts_with("dx.op.createHandle")
                && !callee_name.starts_with("dx.op.annotateHandle")
            {
                continue;
            }
            let opcode = args
                .first()
                .and_then(|&id| resolve_const_u32_in_values(id, &func.values))
                .unwrap_or_else(|| infer_dxop_from_name(callee_name));
            // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#operations-via-external-functions
            // An annotation adds properties without changing the source binding.
            if opcode == DXOP_ANNOTATE_HANDLE {
                if let &[_, source, _] = args.as_slice() {
                    annotations.insert(*id, source);
                }
                continue;
            }
            if !matches!(opcode, DXOP_CREATE_HANDLE | DXOP_CREATE_HANDLE_FROM_BINDING) {
                continue;
            }
            let (handle, resource) =
                decode_register_handle_and_resource(opcode, args, &func.values, resources)?;
            match handle {
                DxilLoweredVal::TextureArrayHandle {
                    space,
                    base_reg,
                    non_uniform: true,
                    ..
                } => {
                    slots.tex_array_non_uniform.insert((space, base_reg));
                }
                DxilLoweredVal::Handle { class, space, reg } => {
                    let key = (space, reg);
                    handles.insert(*id, (class, space, reg));
                    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#shader-resources
                    // Shape and stride describe the entire range. Materialize only
                    // referenced registers, even for an unbounded declaration.
                    if let Some(res) = resource
                        .filter(|r| r.class == DxilResClass::Srv && matches!(r.shape, 10..=12))
                    {
                        slots
                            .srv_buf_slots
                            .insert(key, (res.stride_bytes, Some(res.shape)));
                    }
                    match class {
                        DxilResClass::Srv
                            if !slots.srv_buf_slots.contains_key(&key)
                                && !slots.accel_slots.contains(&key)
                                && !in_tex_array(space, reg) =>
                        {
                            slots.tex_slots.entry(key).or_insert((2, 9));
                        }
                        DxilResClass::Uav if !slots.uav_img_slots.contains_key(&key) => {
                            // Only the base image slot is materialized. Keep its declared
                            // kind for counter validation on other members of the range.
                            if resource.is_some_and(|r| matches!(r.shape, 1..=9)) {
                                image_members.insert(key);
                            }
                            // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#rawbufferstore
                            // An append index counts elements of the declared buffer, even
                            // when this handle selects a non-base register in the range.
                            let layout = resource
                                .filter(|r| matches!(r.shape, 10..=12))
                                .map_or((4, None), |r| (r.stride_bytes, Some(r.shape)));
                            slots.uav_buf_slots.entry(key).or_insert(layout);
                        }
                        DxilResClass::Cbv
                            if space != 0 || !local_cbv_byte_offsets.contains_key(&reg) =>
                        {
                            slots.cb_slots.entry(key).or_insert(4);
                        }
                        DxilResClass::Sampler => {
                            slots.samp_slots.insert(key);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        for inst in func.blocks.iter().flatten() {
            let IrInstruction::Call {
                callee_name, args, ..
            } = inst
            else {
                continue;
            };
            if callee_name.starts_with("dx.op.bufferUpdateCounter") {
                let (operand, _) = decode_counter_update(args, &func.values)?;
                let mut source = operand;
                // Consume each edge once, so cycles end at an unresolved handle.
                // Cache resolved aliases for other updates sharing the same chain.
                let mut aliases = Vec::new();
                while let Some(parent) = annotations.remove(&source) {
                    aliases.push(source);
                    source = parent;
                }
                let Some(&(class, space, reg)) = handles.get(&source) else {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("bufferUpdateCounter: unresolved handle %{operand}"),
                    ));
                };
                if class != DxilResClass::Uav {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("bufferUpdateCounter: expected UAV, got {class:?} space {space} register {reg}"),
                    ));
                }
                if image_members.contains(&(space, reg))
                    || !slots.uav_buf_slots.contains_key(&(space, reg))
                {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("expected buffer UAV for bufferUpdateCounter at space {space} register u{reg}"),
                    ));
                }
                for alias in aliases {
                    handles.insert(alias, (DxilResClass::Uav, space, reg));
                }
                slots.uav_counter_slots.insert((space, reg));
            } else if callee_name.starts_with("dx.op.bufferLoad")
                || callee_name.starts_with("dx.op.rawBufferLoad")
            {
                if let Some(&(DxilResClass::Srv, space, reg)) =
                    args.get(1).and_then(|id| handles.get(id))
                {
                    let key = (space, reg);
                    slots.tex_slots.remove(&key);
                    slots.srv_buf_slots.entry(key).or_insert((4, None));
                }
            }
        }
    }

    Ok(slots)
}

#[derive(Default)]
struct DxilBindingPlan {
    cb: BTreeMap<(u32, u32), u32>,
    accel: BTreeMap<(u32, u32), u32>,
    tex: BTreeMap<(u32, u32), u32>,
    tex_array: BTreeMap<(u32, u32), u32>,
    srv_buf: BTreeMap<(u32, u32), u32>,
    samp: BTreeMap<(u32, u32), u32>,
    uav_buf: BTreeMap<(u32, u32), u32>,
    uav_img: BTreeMap<(u32, u32), u32>,
    uav_counter: BTreeMap<(u32, u32), u32>,
    bindings: Vec<DxbcSpirvBinding>,
}

fn build_dxil_binding_plan(
    slots: &ResolvedDxilResourceSlots,
    bindless: &BindlessUsageInfo,
) -> DxilBindingPlan {
    let mut plan = DxilBindingPlan::default();
    let mut ext_seq = 0u32;
    let mut assign = |space: u32, reg: u32, limit: u32, std_fn: fn(u32) -> u32| -> u32 {
        if space == 0 && reg < limit {
            std_fn(reg)
        } else {
            ext_seq += 1;
            ext_seq * 1000
        }
    };

    for (&(space, reg), &vec4s) in &slots.cb_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_cbv);
        plan.cb.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::ConstantBuffer,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: vec4s,
        });
    }
    for &(space, reg) in &slots.accel_slots {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.accel.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::AccelerationStructure,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in slots.tex_slots.keys() {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.tex.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::TextureSrv,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in slots.tex_array_slots.keys() {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.tex_array.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::TextureSrvArray,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for (&(space, reg), &(stride, _)) in &slots.srv_buf_slots {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.srv_buf.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredSrv,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride.max(4),
        });
    }
    for &(space, reg) in &slots.samp_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_sampler);
        plan.samp.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::Sampler,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for (&(space, reg), &(stride, _)) in &slots.uav_buf_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav);
        plan.uav_buf.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredUav,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride.max(4),
        });
    }
    for &(space, reg) in slots.uav_img_slots.keys() {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav);
        plan.uav_img.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StorageImage,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in &slots.uav_counter_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav_counter);
        plan.uav_counter.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::UavCounter,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 4,
        });
    }
    if bindless.uses_tex {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::BindlessTextureArray,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_TEX_ARRAY,
            vec4_count_or_stride: 0,
        });
    }
    if bindless.uses_buf {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::BindlessStorageBufferArray,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_BUF_ARRAY,
            vec4_count_or_stride: 4,
        });
    }
    if bindless.uses_sampler {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::BindlessSamplerArray,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
            vec4_count_or_stride: 0,
        });
    }
    plan.bindings.sort_by_key(|b| b.spirv_binding);
    plan.bindings.dedup_by_key(|b| b.spirv_binding);
    plan
}

fn collect_dxil_bindings(module: &ParsedDxilModule) -> Result<Vec<DxbcSpirvBinding>, AlError> {
    collect_dxil_bindings_scoped(module, false, &BTreeMap::new())
}

fn collect_dxil_bindings_scoped(
    module: &ParsedDxilModule,
    is_library_entry: bool,
    local_cbv_byte_offsets: &BTreeMap<u32, u32>,
) -> Result<Vec<DxbcSpirvBinding>, AlError> {
    let slots = resolve_dxil_resource_slots_scoped(
        &module.resources,
        module.entry_function.as_ref(),
        is_library_entry,
        local_cbv_byte_offsets,
    )?;
    let bindless = detect_module_bindless_usage(module);
    Ok(build_dxil_binding_plan(&slots, &bindless).bindings)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BindlessHeapResKind {
    Unknown,
    Texture,
    Buffer,
    CBuffer,
    Sampler,
}

impl BindlessHeapResKind {
    fn from_resource_properties_word0(w0: u32) -> Self {
        match w0 & 0xFF {
            1..=9 => Self::Texture,
            10..=12 | 15 => Self::Buffer,
            13 => Self::CBuffer,
            14 => Self::Sampler,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BindlessUsageInfo {
    uses_tex: bool,
    uses_buf: bool,
    uses_sampler: bool,
    non_uniform_tex_or_smp: bool,
    non_uniform_buf: bool,
}

impl BindlessUsageInfo {
    fn uses_any(self) -> bool {
        self.uses_tex || self.uses_buf || self.uses_sampler
    }
}

fn resolve_func_const_u32(val_id: usize, values: &[LlvmValue]) -> Option<u32> {
    match &values.get(val_id)?.kind {
        LlvmValueKind::Constant {
            val: LlvmConstant::Int(n),
            ..
        } => Some(*n as u32),
        LlvmValueKind::Constant {
            val: LlvmConstant::Null,
            ..
        } => Some(0),
        _ => None,
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#resource-properties
fn decode_dxil_resource_properties(val_id: usize, values: &[LlvmValue]) -> Option<(u32, u32)> {
    match &values.get(val_id)?.kind {
        LlvmValueKind::Constant {
            val: LlvmConstant::Aggregate(elems),
            ..
        } => {
            let w0 = elems
                .first()
                .and_then(|&id| resolve_func_const_u32(id, values))?;
            let w1 = elems
                .get(1)
                .and_then(|&id| resolve_func_const_u32(id, values))
                .unwrap_or(0);
            Some((w0, w1))
        }
        LlvmValueKind::Constant {
            val: LlvmConstant::Int(w0),
            ..
        } => Some((*w0 as u32, 0)),
        _ => None,
    }
}

fn decode_dxil_resource_properties_word0(val_id: usize, values: &[LlvmValue]) -> Option<u32> {
    decode_dxil_resource_properties(val_id, values).map(|(w0, _)| w0)
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#createhandlefrombinding
// `%dx.types.ResBind = type { i32 lowerBound, i32 upperBound, i32 spaceID, i8 resClass }`
fn decode_dxil_res_bind(
    val_id: usize,
    values: &[LlvmValue],
) -> Result<(u32, u32, u32, u32), AlError> {
    let field = |id, name| {
        resolve_func_const_u32(id, values).ok_or_else(|| {
            AlError::parse("shader::dxil", format!("expected constant ResBind {name}"))
        })
    };
    match values.get(val_id).map(|v| &v.kind) {
        // A zero-initialized ResBind represents the single SRV t0 in space 0.
        Some(LlvmValueKind::Constant {
            val: LlvmConstant::Null,
            ..
        }) => Ok((0, 0, 0, 0)),
        Some(LlvmValueKind::Constant {
            val: LlvmConstant::Aggregate(elems),
            ..
        }) => {
            let &[lo, hi, space, class] = elems.as_slice() else {
                return Err(AlError::parse(
                    "shader::dxil",
                    "ResBind expects four fields",
                ));
            };
            let lower = field(lo, "lower bound")?;
            let upper = field(hi, "upper bound")?;
            if lower > upper {
                return Err(AlError::parse("shader::dxil", "reversed ResBind bounds"));
            }
            Ok((lower, upper, field(space, "space")?, field(class, "class")?))
        }
        _ => Err(AlError::parse("shader::dxil", "expected constant ResBind")),
    }
}

/// Scans DXIL entry function calls for SM 6.6 `createHandleFromHeap` and `annotateHandle`
/// instructions, tracking heap kind, `ResourceProperties`, and `NonUniformResourceIndex`.
fn detect_module_bindless_usage(module: &ParsedDxilModule) -> BindlessUsageInfo {
    detect_bindless_usage_in_func(module.entry_function.as_ref())
}

fn detect_bindless_usage_in_func(entry: Option<&ParsedFunction>) -> BindlessUsageInfo {
    let Some(entry) = entry else {
        return BindlessUsageInfo::default();
    };
    // res_id -> (is_sampler_heap, non_uniform, annotated_kind)
    let mut heap_handles: BTreeMap<usize, (bool, bool, BindlessHeapResKind)> = BTreeMap::new();
    let mut info = BindlessUsageInfo::default();

    for blk in &entry.blocks {
        for inst in blk {
            if let IrInstruction::Call {
                res_id: Some(rid),
                callee_name,
                args,
                ..
            } = inst
            {
                let opcode = args
                    .first()
                    .and_then(|&a| resolve_func_const_u32(a, &entry.values))
                    .unwrap_or_else(|| infer_dxop_from_name(callee_name));
                if opcode == DXOP_CREATE_HANDLE_FROM_HEAP {
                    let is_sampler = args
                        .get(2)
                        .and_then(|&a| resolve_func_const_u32(a, &entry.values))
                        .is_some_and(|v| v != 0);
                    let non_uniform = args
                        .get(3)
                        .and_then(|&a| resolve_func_const_u32(a, &entry.values))
                        .unwrap_or(1)
                        != 0;
                    let kind = if is_sampler {
                        BindlessHeapResKind::Sampler
                    } else {
                        BindlessHeapResKind::Unknown
                    };
                    heap_handles.insert(*rid, (is_sampler, non_uniform, kind));
                } else if opcode == DXOP_ANNOTATE_HANDLE {
                    if let Some(&src) = args.get(1) {
                        if let Some(&(mut is_smp, nu, mut kind)) = heap_handles.get(&src) {
                            if let Some(w0) = args.get(2).and_then(|&p| {
                                decode_dxil_resource_properties_word0(p, &entry.values)
                            }) {
                                let decoded =
                                    BindlessHeapResKind::from_resource_properties_word0(w0);
                                if decoded != BindlessHeapResKind::Unknown {
                                    kind = decoded;
                                    if kind == BindlessHeapResKind::Sampler {
                                        is_smp = true;
                                    }
                                }
                            }
                            heap_handles.insert(*rid, (is_smp, nu, kind));
                            match kind {
                                BindlessHeapResKind::Texture => {
                                    info.uses_tex = true;
                                    if nu {
                                        info.non_uniform_tex_or_smp = true;
                                    }
                                }
                                BindlessHeapResKind::Buffer | BindlessHeapResKind::CBuffer => {
                                    info.uses_buf = true;
                                    if nu {
                                        info.non_uniform_buf = true;
                                    }
                                }
                                BindlessHeapResKind::Sampler => {
                                    info.uses_sampler = true;
                                    if nu {
                                        info.non_uniform_tex_or_smp = true;
                                    }
                                }
                                BindlessHeapResKind::Unknown => {}
                            }
                        }
                    }
                }
            }
        }
    }
    if heap_handles.is_empty() {
        return BindlessUsageInfo::default();
    }

    for &(is_smp, nu, _) in heap_handles.values() {
        if is_smp {
            info.uses_sampler = true;
            if nu {
                info.non_uniform_tex_or_smp = true;
            }
        }
    }

    for blk in &entry.blocks {
        for inst in blk {
            if let IrInstruction::Call {
                callee_name, args, ..
            } = inst
            {
                let opcode = args
                    .first()
                    .and_then(|&a| resolve_func_const_u32(a, &entry.values))
                    .unwrap_or_else(|| infer_dxop_from_name(callee_name));
                match opcode {
                    DXOP_SAMPLE
                    | DXOP_SAMPLE_BIAS
                    | DXOP_SAMPLE_LEVEL
                    | DXOP_SAMPLE_GRAD
                    | DXOP_SAMPLE_CMP
                    | DXOP_SAMPLE_CMP_LZ
                    | DXOP_TEXTURE_GATHER
                    | DXOP_TEXTURE_GATHER_CMP
                    | DXOP_CALCULATE_LOD => {
                        if let Some(&tex_arg) = args.get(1) {
                            if let Some(&(false, nu, _)) = heap_handles.get(&tex_arg) {
                                info.uses_tex = true;
                                if nu {
                                    info.non_uniform_tex_or_smp = true;
                                }
                            }
                        }
                        if let Some(&smp_arg) = args.get(2) {
                            if let Some(&(true, nu, _)) = heap_handles.get(&smp_arg) {
                                info.uses_sampler = true;
                                if nu {
                                    info.non_uniform_tex_or_smp = true;
                                }
                            }
                        }
                    }
                    DXOP_TEXTURE_LOAD | DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION => {
                        if let Some(&tex_arg) = args.get(1) {
                            if let Some(&(false, nu, _)) = heap_handles.get(&tex_arg) {
                                info.uses_tex = true;
                                if nu {
                                    info.non_uniform_tex_or_smp = true;
                                }
                            }
                        }
                    }
                    DXOP_GET_DIMENSIONS => {
                        if let Some(&res_arg) = args.get(1) {
                            if let Some(&(false, nu, kind)) = heap_handles.get(&res_arg) {
                                if kind == BindlessHeapResKind::Buffer {
                                    info.uses_buf = true;
                                    if nu {
                                        info.non_uniform_buf = true;
                                    }
                                } else {
                                    info.uses_tex = true;
                                    if nu {
                                        info.non_uniform_tex_or_smp = true;
                                    }
                                }
                            }
                        }
                    }
                    DXOP_BUFFER_LOAD
                    | DXOP_RAW_BUFFER_LOAD
                    | DXOP_BUFFER_STORE
                    | DXOP_RAW_BUFFER_STORE
                    | DXOP_ATOMIC_BINOP
                    | DXOP_ATOMIC_CMP_XCHG
                    | DXOP_CBUFFER_LOAD
                    | DXOP_CBUFFER_LOAD_LEGACY => {
                        if let Some(&buf_arg) = args.get(1) {
                            if let Some(&(false, nu, _)) = heap_handles.get(&buf_arg) {
                                info.uses_buf = true;
                                if nu {
                                    info.non_uniform_buf = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if heap_handles.values().any(|&(s, _, _)| !s) && !info.uses_tex && !info.uses_buf {
        info.uses_tex = true;
        if heap_handles.values().any(|&(s, nu, _)| !s && nu) {
            info.non_uniform_tex_or_smp = true;
        }
    }
    info
}

pub(crate) fn extract_dxil_bitcode_slice(container: &DxbcContainer) -> Result<&[u8], AlError> {
    let chunk = container
        .chunks
        .iter()
        .find(|c| &c.fourcc == b"DXIL")
        .ok_or_else(|| AlError::parse("shader::dxil", "DXBC container missing DXIL chunk"))?;
    let info = container
        .dxil_info
        .as_ref()
        .ok_or_else(|| AlError::parse("shader::dxil", "DXIL header metadata missing"))?;
    let start = 8usize + info.bitcode_offset as usize;
    let end = start + info.bitcode_size as usize;
    chunk
        .payload
        .get(start..end)
        .ok_or_else(|| AlError::parse("shader::dxil", "DXIL bitcode span out of chunk bounds"))
}

// ---- SPIR-V 1.5 Lowering ----

struct SpvEmitter {
    next_id: u32,
    caps: Vec<u32>,
    extensions: Vec<u32>,
    ext_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types_globals: Vec<u32>,
    body: Vec<u32>,
    declared_caps: BTreeSet<u32>,
    declared_exts: BTreeSet<String>,
}

impl SpvEmitter {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            extensions: Vec::new(),
            ext_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_globals: Vec::new(),
            body: Vec::new(),
            declared_caps: BTreeSet::new(),
            declared_exts: BTreeSet::new(),
        }
    }

    fn cap(&mut self, c: u32) {
        if self.declared_caps.insert(c) {
            Self::inst(&mut self.caps, OP_CAPABILITY, &[c]);
        }
    }

    fn ext(&mut self, name: &str) {
        if self.declared_exts.insert(name.to_owned()) {
            let words = encode_spv_str(name);
            Self::inst(&mut self.extensions, OP_EXTENSION, &words);
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn inst(dst: &mut Vec<u32>, op: u16, operands: &[u32]) {
        let wc = (1 + operands.len()) as u32;
        dst.push((wc << 16) | u32::from(op));
        dst.extend_from_slice(operands);
    }

    fn dec(&mut self, target: u32, d: u32, args: &[u32]) {
        let mut ops = vec![target, d];
        ops.extend_from_slice(args);
        Self::inst(&mut self.decorations, OP_DECORATE, &ops);
    }

    fn member_dec(&mut self, st: u32, member: u32, d: u32, args: &[u32]) {
        let mut ops = vec![st, member, d];
        ops.extend_from_slice(args);
        Self::inst(&mut self.decorations, OP_MEMBER_DECORATE, &ops);
    }

    fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(
            5 + self.caps.len()
                + self.extensions.len()
                + self.ext_imports.len()
                + self.memory_model.len()
                + self.entry_points.len()
                + self.exec_modes.len()
                + self.decorations.len()
                + self.types_globals.len()
                + self.body.len(),
        );
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_5);
        out.push(0x414C_4458); // "ALDX"
        out.push(self.next_id);
        out.push(0);
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.extensions);
        out.extend_from_slice(&self.ext_imports);
        out.extend_from_slice(&self.memory_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.decorations);
        out.extend_from_slice(&self.types_globals);
        out.extend_from_slice(&self.body);
        out
    }
}

fn encode_spv_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while (bytes.len() % 4) != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[derive(Debug, Clone)]
enum DxilLoweredVal {
    Scalar {
        spv_id: u32,
        spv_ty: u32,
    },
    Struct(Vec<DxilLoweredVal>),
    Handle {
        class: DxilResClass,
        space: u32,
        reg: u32,
    },
    TextureArrayHandle {
        space: u32,
        base_reg: u32,
        index_val_id: usize,
        non_uniform: bool,
    },
    BindlessHandle {
        is_sampler_heap: bool,
        index_val_id: usize,
        non_uniform: bool,
        res_kind: BindlessHeapResKind,
        struct_stride_bytes: u32,
    },
    Ptr {
        var_id: u32,
        elem_spv_ty: u32,
        storage_class: u32,
    },
    RayQuery,
}

type PhiEdgeMap = BTreeMap<(usize, usize), Vec<(u32, u32, usize)>>;

#[derive(Debug, Clone)]
enum DxilSpillSlot {
    Scalar { var_id: u32, spv_ty: u32 },
    Struct(Vec<DxilSpillSlot>),
    Gep { base: usize, indices: Vec<usize> },
    None,
}

struct CrossBlockSpillPlan {
    bb_reloads: Vec<Vec<usize>>,
    needed_spills: BTreeSet<usize>,
    gep_defs: BTreeMap<usize, (usize, Vec<usize>)>,
}

fn ir_inst_def_id(inst: &IrInstruction) -> Option<usize> {
    match inst {
        IrInstruction::BinOp { res_id, .. }
        | IrInstruction::Cast { res_id, .. }
        | IrInstruction::Cmp { res_id, .. }
        | IrInstruction::Select { res_id, .. }
        | IrInstruction::ExtractVal { res_id, .. }
        | IrInstruction::InsertVal { res_id, .. }
        | IrInstruction::ExtractElt { res_id, .. }
        | IrInstruction::InsertElt { res_id, .. }
        | IrInstruction::Load { res_id, .. }
        | IrInstruction::AtomicRmw { res_id, .. }
        | IrInstruction::Gep { res_id, .. }
        | IrInstruction::Phi { res_id, .. } => Some(*res_id),
        IrInstruction::Call { res_id, .. } => *res_id,
        IrInstruction::Alloca { .. }
        | IrInstruction::Store { .. }
        | IrInstruction::Ret { .. }
        | IrInstruction::Br { .. }
        | IrInstruction::CondBr { .. }
        | IrInstruction::Switch { .. }
        | IrInstruction::Unreachable => None,
    }
}

fn ir_inst_operand_ids(inst: &IrInstruction, out: &mut Vec<usize>) {
    match inst {
        IrInstruction::BinOp { lhs, rhs, .. } | IrInstruction::Cmp { lhs, rhs, .. } => {
            out.push(*lhs);
            out.push(*rhs);
        }
        IrInstruction::Cast { val, .. }
        | IrInstruction::ExtractVal { agg: val, .. }
        | IrInstruction::Load { ptr: val, .. }
        | IrInstruction::CondBr { cond: val, .. }
        | IrInstruction::Switch { cond: val, .. } => out.push(*val),
        IrInstruction::Select {
            cond, t_val, f_val, ..
        } => {
            out.push(*cond);
            out.push(*t_val);
            out.push(*f_val);
        }
        IrInstruction::InsertVal { agg, val, .. } => {
            out.push(*agg);
            out.push(*val);
        }
        IrInstruction::ExtractElt { vec, idx, .. } => {
            out.push(*vec);
            out.push(*idx);
        }
        IrInstruction::InsertElt { vec, elt, idx, .. } => {
            out.push(*vec);
            out.push(*elt);
            out.push(*idx);
        }
        IrInstruction::Store { ptr, val } | IrInstruction::AtomicRmw { ptr, val, .. } => {
            out.push(*ptr);
            out.push(*val);
        }
        IrInstruction::Gep { base, indices, .. } => {
            out.push(*base);
            out.extend_from_slice(indices);
        }
        IrInstruction::Call { args, .. } => out.extend_from_slice(args),
        IrInstruction::Ret { val: Some(v) } => out.push(*v),
        IrInstruction::Alloca { .. }
        | IrInstruction::Phi { .. }
        | IrInstruction::Ret { val: None }
        | IrInstruction::Br { .. }
        | IrInstruction::Unreachable => {}
    }
}

fn block_successors(blk: &[IrInstruction]) -> Vec<usize> {
    let mut succs = Vec::new();
    for inst in blk {
        match inst {
            IrInstruction::Br { target_bb } => succs.push(*target_bb),
            IrInstruction::CondBr {
                true_bb, false_bb, ..
            } => {
                succs.push(*true_bb);
                succs.push(*false_bb);
            }
            IrInstruction::Switch {
                default_bb, cases, ..
            } => {
                succs.push(*default_bb);
                for &(_, target_bb) in cases {
                    succs.push(target_bb);
                }
            }
            _ => {}
        }
    }
    succs
}

fn compute_block_rpo(blocks: &[Vec<IrInstruction>]) -> (Vec<usize>, Vec<bool>) {
    let n = blocks.len();
    let mut visited = vec![false; n];
    let mut post_order = Vec::with_capacity(n);
    if n > 0 {
        let succ_lists: Vec<Vec<usize>> = blocks.iter().map(|b| block_successors(b)).collect();
        let mut stack: Vec<(usize, usize)> = Vec::new();
        visited[0] = true;
        stack.push((0, 0));
        while let Some((bb, cursor)) = stack.last_mut() {
            let succs = &succ_lists[*bb];
            if *cursor < succs.len() {
                let nxt = succs[*cursor];
                *cursor += 1;
                if nxt < n && !visited[nxt] {
                    visited[nxt] = true;
                    stack.push((nxt, 0));
                }
            } else {
                post_order.push(*bb);
                stack.pop();
            }
        }
    }
    post_order.reverse();
    (post_order, visited)
}

fn build_cross_block_spill_plan(
    blocks: &[Vec<IrInstruction>],
    rpo_order: &[usize],
    reachable: &[bool],
) -> CrossBlockSpillPlan {
    let n = blocks.len();
    let mut def_bb: BTreeMap<usize, usize> = BTreeMap::new();
    let mut def_order: BTreeMap<usize, usize> = BTreeMap::new();
    let mut gep_defs: BTreeMap<usize, (usize, Vec<usize>)> = BTreeMap::new();
    let mut handle_deps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut raw_uses: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];

    let mut order_seq = 0usize;
    for &bb_idx in rpo_order {
        for inst in &blocks[bb_idx] {
            if let Some(res_id) = ir_inst_def_id(inst) {
                def_bb.insert(res_id, bb_idx);
                def_order.insert(res_id, order_seq);
                order_seq += 1;
            }
            match inst {
                IrInstruction::Gep {
                    res_id,
                    base,
                    indices,
                    ..
                } => {
                    gep_defs.insert(*res_id, (*base, indices.clone()));
                }
                IrInstruction::Call {
                    res_id: Some(rid),
                    callee_name,
                    args,
                    ..
                } if callee_name.starts_with("dx.op.createHandle")
                    || callee_name.starts_with("dx.op.annotateHandle")
                    || callee_name.starts_with("dx.op.allocateRayQuery") =>
                {
                    handle_deps.insert(*rid, args.clone());
                }
                IrInstruction::Phi { incoming, .. } => {
                    // Incoming values are resolved inside `pred_bb` along outgoing branches.
                    for &(val_id, pred_bb) in incoming {
                        if pred_bb < n && reachable[pred_bb] {
                            raw_uses[pred_bb].insert(val_id);
                        }
                    }
                    continue;
                }
                _ => {}
            }
            let mut ops = Vec::new();
            ir_inst_operand_ids(inst, &mut ops);
            for op_id in ops {
                raw_uses[bb_idx].insert(op_id);
            }
        }
    }

    let mut bb_reloads: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut needed_spills: BTreeSet<usize> = BTreeSet::new();
    for &bb_idx in rpo_order {
        let mut queue: Vec<usize> = raw_uses[bb_idx].iter().copied().collect();
        let mut need: BTreeSet<usize> = BTreeSet::new();
        let mut seen: BTreeSet<usize> = BTreeSet::new();
        while let Some(vid) = queue.pop() {
            if !seen.insert(vid) {
                continue;
            }
            let Some(&dbb) = def_bb.get(&vid) else {
                continue;
            };
            if dbb == bb_idx {
                continue;
            }
            if let Some((base, indices)) = gep_defs.get(&vid) {
                queue.push(*base);
                queue.extend_from_slice(indices);
            }
            if let Some(deps) = handle_deps.get(&vid) {
                for &d in deps {
                    queue.push(d);
                }
            }
            if !handle_deps.contains_key(&vid) {
                need.insert(vid);
                needed_spills.insert(vid);
            }
        }
        let mut list: Vec<usize> = need.into_iter().collect();
        list.sort_by_key(|vid| {
            (
                u8::from(gep_defs.contains_key(vid)),
                def_order.get(vid).copied().unwrap_or(usize::MAX),
            )
        });
        bb_reloads[bb_idx] = list;
    }

    CrossBlockSpillPlan {
        bb_reloads,
        needed_spills,
        gep_defs,
    }
}

struct DxilSpirvCtx<'a> {
    module: &'a ParsedDxilModule,
    is_library_entry: bool,
    local_cbv_byte_offsets: BTreeMap<u32, u32>,
    spv: SpvEmitter,
    glsl_id: u32,
    t_void: u32,
    t_bool: u32,
    t_i32: u32,
    t_u32: u32,
    t_f32: u32,
    t_v2f32: u32,
    t_v3f32: u32,
    t_v4f32: u32,
    t_v2u32: u32,
    t_v3u32: u32,
    t_v4u32: u32,
    t_img2d: u32,
    t_sampler: u32,
    t_accel: Option<u32>,
    t_ray_query: Option<u32>,
    t_ssbo: Option<u32>,
    t_mat4x3f32: Option<u32>,
    rt_sample_count_spec_id: Option<u32>,
    ray_query_vars: BTreeMap<usize, u32>,
    u32_consts: BTreeMap<u32, u32>,
    i32_consts: BTreeMap<u32, u32>,
    f32_consts: BTreeMap<u32, u32>,
    array_types: BTreeMap<(u32, u32), u32>,
    vec_types: BTreeMap<(u32, u32), u32>,
    image_types: BTreeMap<(u8, u32, bool, u32), u32>,
    sampled_image_types: BTreeMap<u32, u32>,
    llvm_spv_types: BTreeMap<usize, u32>,
    ptr_types: BTreeMap<(u32, u32), u32>,

    cb_vars: BTreeMap<(u32, u32), (u32, u32)>,
    shader_record_var: Option<(u32, u32, BTreeMap<u32, u32>)>,
    tex_vars: BTreeMap<(u32, u32), (u32, u32, u32, u32)>,
    tex_array_vars: BTreeMap<(u32, u32), (u32, u32, u32, u32)>,
    accel_vars: BTreeMap<(u32, u32), u32>,
    uav_img_vars: BTreeMap<(u32, u32), (u32, u32, u32, u32)>,
    sampler_vars: BTreeMap<(u32, u32), u32>,
    srv_buf_vars: BTreeMap<(u32, u32), (u32, u32, Option<u32>)>,
    uav_buf_vars: BTreeMap<(u32, u32), (u32, u32, Option<u32>)>,
    uav_counter_vars: BTreeMap<(u32, u32), u32>,
    bindless_tex_var: Option<u32>,
    bindless_buf_var: Option<u32>,
    bindless_sampler_var: Option<u32>,

    in_loc_vars: BTreeMap<u32, u32>,
    out_loc_vars: BTreeMap<u32, u32>,
    out_prim_loc_vars: BTreeMap<u32, u32>,
    in_pos_var: Option<u32>,
    in_front_facing: Option<u32>,
    out_pos_var: Option<u32>,
    out_prim_indices_var: Option<u32>,
    out_cull_prim_var: Option<u32>,
    mesh_payload_var: Option<(u32, u32)>,
    out_depth_var: Option<u32>,
    in_vertex_id: Option<u32>,
    in_instance_id: Option<u32>,
    in_global_id: Option<u32>,
    in_group_id: Option<u32>,
    in_local_id: Option<u32>,
    in_local_index: Option<u32>,
    in_subgroup_local_id: Option<u32>,
    in_subgroup_size: Option<u32>,
    in_sample_mask: Option<u32>,
    in_launch_id: Option<u32>,
    in_launch_size: Option<u32>,
    in_world_ray_origin: Option<u32>,
    in_world_ray_direction: Option<u32>,
    in_object_ray_origin: Option<u32>,
    in_object_ray_direction: Option<u32>,
    in_object_to_world: Option<u32>,
    in_world_to_object: Option<u32>,
    in_ray_tmin: Option<u32>,
    in_ray_tmax: Option<u32>,
    in_primitive_id: Option<u32>,
    in_ray_flags: Option<u32>,
    in_hit_kind: Option<u32>,
    in_instance_id_custom: Option<u32>,
    out_hit_attr_var: Option<(u32, u32)>,
    out_shadows: BTreeMap<u32, u32>, // loc -> Function vec4 variable written during shader, copied before return

    val_map: BTreeMap<usize, DxilLoweredVal>,
    phi_vars: BTreeMap<usize, (u32, u32)>, // phi res_id -> (var_id, spv_ty)
    alloca_vars: BTreeMap<usize, (u32, u32)>,
    bb_labels: Vec<u32>,
    func_vars_buf: Vec<u32>,
    body_ops: usize,
    block_terminated: bool,
    active_spill_set: BTreeSet<usize>,
    active_gep_defs: BTreeMap<usize, (usize, Vec<usize>)>,
    active_spilled_slots: BTreeMap<usize, DxilSpillSlot>,
    cur_bb: usize,
    cur_def_blocks: BTreeMap<usize, usize>,
    cur_block_reloads: BTreeMap<usize, DxilLoweredVal>,
    loop_exit_vars: BTreeMap<usize, u32>,
    loop_exit_indices: BTreeMap<(usize, usize), usize>,
    non_uniform_cf_depth: u32,
}

impl<'a> DxilSpirvCtx<'a> {
    fn new(module: &'a ParsedDxilModule) -> Self {
        Self::new_with_options(module, false, &BTreeMap::new())
    }

    fn new_with_options(
        module: &'a ParsedDxilModule,
        is_library_entry: bool,
        local_cbv_byte_offsets: &BTreeMap<u32, u32>,
    ) -> Self {
        let mut spv = SpvEmitter::new();
        spv.cap(CAP_SHADER);
        let glsl_id = spv.alloc();
        let mut ext_ops = vec![glsl_id];
        ext_ops.extend_from_slice(&encode_spv_str("GLSL.std.450"));
        SpvEmitter::inst(&mut spv.ext_imports, OP_EXT_INST_IMPORT, &ext_ops);
        SpvEmitter::inst(&mut spv.memory_model, OP_MEMORY_MODEL, &[0, 1]);

        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_i32 = spv.alloc();
        let t_u32 = spv.alloc();
        let t_f32 = spv.alloc();
        let t_v2f32 = spv.alloc();
        let t_v3f32 = spv.alloc();
        let t_v4f32 = spv.alloc();
        let t_v2u32 = spv.alloc();
        let t_v3u32 = spv.alloc();
        let t_v4u32 = spv.alloc();
        let t_img2d = spv.alloc();
        let t_sampler = spv.alloc();
        let t_sampled_img2d = spv.alloc();

        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VOID, &[t_void]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_BOOL, &[t_bool]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VECTOR, &[t_v3f32, t_f32, 3]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VECTOR, &[t_v2u32, t_u32, 2]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VECTOR, &[t_v3u32, t_u32, 3]);
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VECTOR, &[t_v4u32, t_u32, 4]);
        SpvEmitter::inst(
            &mut spv.types_globals,
            OP_TYPE_IMAGE,
            &[t_img2d, t_f32, 1, 2, 0, 0, 1, 0],
        );
        SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_SAMPLER, &[t_sampler]);
        SpvEmitter::inst(
            &mut spv.types_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[t_sampled_img2d, t_img2d],
        );

        let mut vec_types = BTreeMap::new();
        vec_types.insert((t_f32, 2), t_v2f32);
        vec_types.insert((t_f32, 3), t_v3f32);
        vec_types.insert((t_f32, 4), t_v4f32);
        vec_types.insert((t_u32, 2), t_v2u32);
        vec_types.insert((t_u32, 3), t_v3u32);
        vec_types.insert((t_u32, 4), t_v4u32);
        let mut image_types = BTreeMap::new();
        image_types.insert((0, 2, false, 0), t_img2d);
        let mut sampled_image_types = BTreeMap::new();
        sampled_image_types.insert(t_img2d, t_sampled_img2d);

        Self {
            module,
            is_library_entry,
            local_cbv_byte_offsets: local_cbv_byte_offsets.clone(),
            spv,
            glsl_id,
            t_void,
            t_bool,
            t_i32,
            t_u32,
            t_f32,
            t_v2f32,
            t_v3f32,
            t_v4f32,
            t_v2u32,
            t_v3u32,
            t_v4u32,
            t_img2d,
            t_sampler,
            t_accel: None,
            t_ray_query: None,
            t_ssbo: None,
            t_mat4x3f32: None,
            rt_sample_count_spec_id: None,
            ray_query_vars: BTreeMap::new(),
            u32_consts: BTreeMap::new(),
            i32_consts: BTreeMap::new(),
            f32_consts: BTreeMap::new(),
            array_types: BTreeMap::new(),
            vec_types,
            image_types,
            sampled_image_types,
            llvm_spv_types: BTreeMap::new(),
            ptr_types: BTreeMap::new(),
            cb_vars: BTreeMap::new(),
            shader_record_var: None,
            tex_vars: BTreeMap::new(),
            tex_array_vars: BTreeMap::new(),
            accel_vars: BTreeMap::new(),
            uav_img_vars: BTreeMap::new(),
            sampler_vars: BTreeMap::new(),
            srv_buf_vars: BTreeMap::new(),
            uav_buf_vars: BTreeMap::new(),
            uav_counter_vars: BTreeMap::new(),
            bindless_tex_var: None,
            bindless_buf_var: None,
            bindless_sampler_var: None,
            in_loc_vars: BTreeMap::new(),
            out_loc_vars: BTreeMap::new(),
            out_prim_loc_vars: BTreeMap::new(),
            in_pos_var: None,
            in_front_facing: None,
            out_pos_var: None,
            out_prim_indices_var: None,
            out_cull_prim_var: None,
            mesh_payload_var: None,
            out_depth_var: None,
            in_vertex_id: None,
            in_instance_id: None,
            in_global_id: None,
            in_group_id: None,
            in_local_id: None,
            in_local_index: None,
            in_subgroup_local_id: None,
            in_subgroup_size: None,
            in_sample_mask: None,
            in_launch_id: None,
            in_launch_size: None,
            in_world_ray_origin: None,
            in_world_ray_direction: None,
            in_object_ray_origin: None,
            in_object_ray_direction: None,
            in_object_to_world: None,
            in_world_to_object: None,
            in_ray_tmin: None,
            in_ray_tmax: None,
            in_primitive_id: None,
            in_ray_flags: None,
            in_hit_kind: None,
            in_instance_id_custom: None,
            out_hit_attr_var: None,
            out_shadows: BTreeMap::new(),
            val_map: BTreeMap::new(),
            phi_vars: BTreeMap::new(),
            alloca_vars: BTreeMap::new(),
            bb_labels: Vec::new(),
            func_vars_buf: Vec::new(),
            body_ops: 0,
            block_terminated: false,
            active_spill_set: BTreeSet::new(),
            active_gep_defs: BTreeMap::new(),
            active_spilled_slots: BTreeMap::new(),
            cur_bb: 0,
            cur_def_blocks: BTreeMap::new(),
            cur_block_reloads: BTreeMap::new(),
            loop_exit_vars: BTreeMap::new(),
            loop_exit_indices: BTreeMap::new(),
            non_uniform_cf_depth: 0,
        }
    }

    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[self.t_u32, id, val],
        );
        self.u32_consts.insert(val, id);
        id
    }

    fn const_i32_global(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.i32_consts.get(&val) {
            return id;
        }
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[self.t_i32, id, val],
        );
        self.i32_consts.insert(val, id);
        id
    }

    fn const_f32_global(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.f32_consts.get(&bits) {
            return id;
        }
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[self.t_f32, id, bits],
        );
        self.f32_consts.insert(bits, id);
        id
    }

    fn array_type(&mut self, elem_spv_ty: u32, len: u32) -> u32 {
        let len_eff = len.max(1);
        if let Some(&id) = self.array_types.get(&(elem_spv_ty, len_eff)) {
            return id;
        }
        let len_c = self.const_u32(len_eff);
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_ARRAY,
            &[id, elem_spv_ty, len_c],
        );
        self.array_types.insert((elem_spv_ty, len_eff), id);
        id
    }

    fn materialize_spv_type(&mut self, llvm_ty: usize) -> u32 {
        if let Some(&cached) = self.llvm_spv_types.get(&llvm_ty) {
            return cached;
        }
        let spv_ty = match self.module.types.get(llvm_ty).cloned() {
            Some(LlvmType::Array { len, elem }) => {
                let elem_spv = self.materialize_spv_type(elem);
                self.array_type(elem_spv, (len as u32).max(1))
            }
            Some(LlvmType::Struct { fields, .. }) => {
                let f_spv: Vec<u32> = fields
                    .iter()
                    .map(|&f| self.materialize_spv_type(f))
                    .collect();
                let id = self.spv.alloc();
                let mut ops = vec![id];
                ops.extend_from_slice(&f_spv);
                SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_STRUCT, &ops);
                id
            }
            _ => self.llvm_ty_to_spv(llvm_ty),
        };
        self.llvm_spv_types.insert(llvm_ty, spv_ty);
        spv_ty
    }

    fn materialize_spv_const(
        &mut self,
        val_id: usize,
        expected_llvm_ty: Option<usize>,
        values: &[LlvmValue],
    ) -> u32 {
        let Some(v) = values.get(val_id) else {
            let spv_ty = expected_llvm_ty.map_or(self.t_f32, |t| self.materialize_spv_type(t));
            let id = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.types_globals, OP_CONSTANT_NULL, &[spv_ty, id]);
            return id;
        };
        let eff_ty = expected_llvm_ty.unwrap_or(v.ty);
        let spv_ty = self.materialize_spv_type(eff_ty);
        match &v.kind {
            LlvmValueKind::Constant { val, .. } => match val {
                LlvmConstant::Null => {
                    let id = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.types_globals, OP_CONSTANT_NULL, &[spv_ty, id]);
                    id
                }
                LlvmConstant::Undef => {
                    let id = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.types_globals, OP_UNDEF, &[spv_ty, id]);
                    id
                }
                LlvmConstant::Int(iv) => {
                    if spv_ty == self.t_i32 {
                        self.const_i32_global(*iv as u32)
                    } else if spv_ty == self.t_f32 {
                        self.const_f32_global(*iv as u32)
                    } else {
                        self.const_u32(*iv as u32)
                    }
                }
                LlvmConstant::FloatBits(bits) => self.const_f32_global(*bits),
                LlvmConstant::DoubleBits(bits) => {
                    let f = f64::from_bits(*bits) as f32;
                    self.const_f32_global(f.to_bits())
                }
                LlvmConstant::Data(raw_ops) => {
                    let elem_ty = match self.module.types.get(eff_ty) {
                        Some(LlvmType::Array { elem, .. }) => Some(*elem),
                        Some(LlvmType::Vector { elem, .. }) => Some(*elem),
                        _ => None,
                    };
                    let elem_spv = elem_ty.map_or(self.t_f32, |et| self.materialize_spv_type(et));
                    let elems: Vec<u32> = raw_ops
                        .iter()
                        .map(|&raw| {
                            if elem_spv == self.t_f32 {
                                self.const_f32_global(raw as u32)
                            } else if elem_spv == self.t_i32 {
                                self.const_i32_global(raw as u32)
                            } else {
                                self.const_u32(raw as u32)
                            }
                        })
                        .collect();
                    let id = self.spv.alloc();
                    let mut ops = vec![spv_ty, id];
                    ops.extend_from_slice(&elems);
                    SpvEmitter::inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
                    id
                }
                LlvmConstant::Aggregate(elem_ids) => {
                    let elem_ty = match self.module.types.get(eff_ty) {
                        Some(LlvmType::Array { elem, .. }) => Some(*elem),
                        Some(LlvmType::Vector { elem, .. }) => Some(*elem),
                        _ => None,
                    };
                    let elems: Vec<u32> = elem_ids
                        .iter()
                        .enumerate()
                        .map(|(i, &eid)| {
                            let ft = if elem_ty.is_some() {
                                elem_ty
                            } else if let Some(LlvmType::Struct { fields, .. }) =
                                self.module.types.get(eff_ty)
                            {
                                fields.get(i).copied()
                            } else {
                                None
                            };
                            self.materialize_spv_const(eid, ft, values)
                        })
                        .collect();
                    let id = self.spv.alloc();
                    let mut ops = vec![spv_ty, id];
                    ops.extend_from_slice(&elems);
                    SpvEmitter::inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
                    id
                }
                _ => {
                    let id = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.types_globals, OP_CONSTANT_NULL, &[spv_ty, id]);
                    id
                }
            },
            _ => {
                let id = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.types_globals, OP_CONSTANT_NULL, &[spv_ty, id]);
                id
            }
        }
    }

    fn gs_input_vertex_count(&self) -> u32 {
        match self.module.gs_state.map_or(1, |g| g.input_primitive) {
            1 => 1,
            2 => 2,
            3 => 3,
            6 => 4,
            7 => 6,
            _ => 1,
        }
    }

    fn walk_gep_pointee_llvm_ty(
        &self,
        mut ty: usize,
        chain_indices: &[usize],
        values: &[LlvmValue],
    ) -> usize {
        for &idx_val in chain_indices {
            ty = match self.module.types.get(ty) {
                Some(LlvmType::Array { elem, .. }) => *elem,
                Some(LlvmType::Vector { elem, .. }) => *elem,
                Some(LlvmType::Struct { fields, .. }) => {
                    let ci = self.resolve_const_u32(idx_val, values).unwrap_or(0) as usize;
                    fields.get(ci).copied().unwrap_or(ty)
                }
                _ => break,
            };
        }
        ty
    }

    fn lower_gep_chain(
        &mut self,
        base_val: usize,
        indices: &[usize],
        func_values: &[LlvmValue],
    ) -> Option<(u32, u32, u32)> {
        let (base_var, base_elem_spv_ty, sc) = self.resolve_ptr_val(base_val, func_values)?;
        let base_ptr_llvm_ty = func_values.get(base_val).map(|v| v.ty).unwrap_or(0);
        let base_pointee_llvm_ty = match self.module.types.get(base_ptr_llvm_ty) {
            Some(LlvmType::Pointer { pointee, .. }) => *pointee,
            _ => 0,
        };
        let chain_indices = if indices.len() >= 2 {
            &indices[1..]
        } else {
            &[][..]
        };
        if chain_indices.is_empty() {
            return Some((base_var, base_elem_spv_ty, sc));
        }
        let res_pointee_llvm_ty =
            self.walk_gep_pointee_llvm_ty(base_pointee_llvm_ty, chain_indices, func_values);
        let res_elem_spv_ty = self.materialize_spv_type(res_pointee_llvm_ty);
        let res_ptr_ty = self.ptr_type(sc, res_elem_spv_ty);
        let spv_indices: Vec<u32> = chain_indices
            .iter()
            .map(|&idx| {
                self.resolve_val_scalar(idx, func_values, Some(self.t_u32))
                    .0
            })
            .collect();
        let out_ptr = self.spv.alloc();
        let mut ops = vec![res_ptr_ty, out_ptr, base_var];
        ops.extend_from_slice(&spv_indices);
        SpvEmitter::inst(&mut self.spv.body, OP_ACCESS_CHAIN, &ops);
        Some((out_ptr, res_elem_spv_ty, sc))
    }

    fn resolve_ptr_val(
        &mut self,
        ptr_val: usize,
        func_values: &[LlvmValue],
    ) -> Option<(u32, u32, u32)> {
        if let Some(DxilLoweredVal::Ptr {
            var_id,
            elem_spv_ty,
            storage_class,
        }) = self.lookup_val(ptr_val, func_values)
        {
            return Some((var_id, elem_spv_ty, storage_class));
        }
        if let Some(v) = func_values.get(ptr_val).cloned() {
            if let LlvmValueKind::Constant { val, .. } = v.kind {
                match val {
                    LlvmConstant::ConstExprGep { base, indices } => {
                        return self.lower_gep_chain(base, &indices, func_values);
                    }
                    LlvmConstant::ConstExprCast { val } => {
                        return self.resolve_ptr_val(val, func_values);
                    }
                    _ => {}
                }
            }
        }
        None
    }

    fn const_f32(&mut self, val: f32) -> u32 {
        let cu = self.const_u32(val.to_bits());
        let id = self.spv.alloc();
        SpvEmitter::inst(&mut self.spv.body, OP_BITCAST, &[self.t_f32, id, cu]);
        id
    }

    fn vector_type(&mut self, comp_spv_ty: u32, len: u32) -> u32 {
        if len <= 1 {
            return comp_spv_ty;
        }
        if let Some(&id) = self.vec_types.get(&(comp_spv_ty, len)) {
            return id;
        }
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_VECTOR,
            &[id, comp_spv_ty, len],
        );
        self.vec_types.insert((comp_spv_ty, len), id);
        id
    }

    fn elem_comp_ty(&self, elem_type: u32) -> (u8, u32) {
        match elem_type {
            4 => (1, self.t_i32),
            5 => (2, self.t_u32),
            _ => (0, self.t_f32),
        }
    }

    fn get_image_type(&mut self, elem_type: u32, shape: u32, is_uav: bool, img_fmt: u32) -> u32 {
        let (comp_kind, comp_ty) = self.elem_comp_ty(elem_type);
        let norm_shape = match shape {
            1..=9 => shape,
            _ => 2,
        };
        let key = (comp_kind, norm_shape, is_uav, img_fmt);
        if let Some(&id) = self.image_types.get(&key) {
            return id;
        }
        let (dim, arrayed, ms) = match norm_shape {
            1 => (0, 0, 0),
            6 => (0, 1, 0),
            3 => (1, 0, 1),
            7 => (1, 1, 0),
            8 => (1, 1, 1),
            4 => (2, 0, 0),
            5 => (3, 0, 0),
            9 => (3, 1, 0),
            _ => (1, 0, 0),
        };
        if dim == 0 {
            if is_uav {
                self.spv.cap(CAP_IMAGE_1D);
            } else {
                self.spv.cap(CAP_SAMPLED_1D);
            }
        }
        if dim == 3 && arrayed == 1 {
            self.spv.cap(CAP_SAMPLED_CUBE_ARRAY);
        }
        if ms == 1 && arrayed == 1 {
            self.spv.cap(CAP_IMAGE_MS_ARRAY);
        }
        if is_uav && img_fmt == 0 {
            self.spv.cap(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            self.spv.cap(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        }
        let sampled = if is_uav { 2 } else { 1 };
        // Use Depth=2 ("no indication") for sampled images so both normal Sample and Dref SampleCmp ops validate cleanly.
        let depth_op = if is_uav { 0 } else { 2 };
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_IMAGE,
            &[id, comp_ty, dim, depth_op, arrayed, ms, sampled, img_fmt],
        );
        self.image_types.insert(key, id);
        id
    }

    fn get_sampled_image_type(&mut self, t_img: u32) -> u32 {
        if let Some(&id) = self.sampled_image_types.get(&t_img) {
            return id;
        }
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[id, t_img],
        );
        self.sampled_image_types.insert(t_img, id);
        id
    }

    fn is_undef_val(&self, val_id: usize, values: &[LlvmValue]) -> bool {
        matches!(
            values.get(val_id).map(|v| &v.kind),
            Some(LlvmValueKind::Constant {
                val: LlvmConstant::Undef,
                ..
            }) | None
        )
    }

    fn const_ivec(&mut self, vals: &[i32]) -> u32 {
        if vals.len() <= 1 {
            return self.const_i32_global(*vals.first().unwrap_or(&0) as u32);
        }
        let c_ids: Vec<u32> = vals
            .iter()
            .map(|&v| self.const_i32_global(v as u32))
            .collect();
        let vec_ty = self.vector_type(self.t_i32, vals.len() as u32);
        let id = self.spv.alloc();
        let mut ops = vec![vec_ty, id];
        ops.extend_from_slice(&c_ids);
        SpvEmitter::inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        id
    }

    fn ptr_type(&mut self, sc: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ptr_types.get(&(sc, pointee)) {
            return id;
        }
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_POINTER,
            &[id, sc, pointee],
        );
        self.ptr_types.insert((sc, pointee), id);
        id
    }

    fn llvm_ty_to_spv(&self, llvm_ty: usize) -> u32 {
        match self.module.types.get(llvm_ty) {
            Some(LlvmType::Float | LlvmType::Half | LlvmType::Double) => self.t_f32,
            Some(LlvmType::Integer(1)) => self.t_bool,
            Some(LlvmType::Integer(_)) => self.t_i32,
            Some(LlvmType::Vector { len: 2, .. }) => self.t_v2f32,
            Some(LlvmType::Vector { len: 3, .. }) => self.t_v3f32,
            Some(LlvmType::Vector { len: 4, elem }) => {
                if matches!(self.module.types.get(*elem), Some(LlvmType::Integer(_))) {
                    self.t_v4u32
                } else {
                    self.t_v4f32
                }
            }
            _ => self.t_f32,
        }
    }

    fn bitcast_to(&mut self, dst_ty: u32, id: u32, cur_ty: u32) -> u32 {
        if dst_ty == cur_ty {
            return id;
        }
        if dst_ty == self.t_bool {
            let as_u = self.bitcast_to(self.t_u32, id, cur_ty);
            let z = self.const_u32(0);
            let b = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_NOT_EQUAL,
                &[self.t_bool, b, as_u, z],
            );
            return b;
        }
        if cur_ty == self.t_bool {
            let one = self.const_u32(1);
            let zero = self.const_u32(0);
            let as_u = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_u32, as_u, id, one, zero],
            );
            return self.bitcast_to(dst_ty, as_u, self.t_u32);
        }
        let out = self.spv.alloc();
        SpvEmitter::inst(&mut self.spv.body, OP_BITCAST, &[dst_ty, out, id]);
        out
    }

    fn glsl_ext(&mut self, ty: u32, inst: u32, args: &[u32]) -> u32 {
        let id = self.spv.alloc();
        let mut ops = vec![ty, id, self.glsl_id, inst];
        ops.extend_from_slice(args);
        SpvEmitter::inst(&mut self.spv.body, OP_EXT_INST, &ops);
        self.body_ops += 1;
        id
    }

    fn resolve_val_scalar(
        &mut self,
        val_id: usize,
        func_values: &[LlvmValue],
        want_ty: Option<u32>,
    ) -> (u32, u32) {
        if let Some(DxilLoweredVal::Scalar { spv_id, spv_ty }) =
            self.lookup_val(val_id, func_values)
        {
            return match want_ty {
                Some(w) if w != spv_ty => (self.bitcast_to(w, spv_id, spv_ty), w),
                _ => (spv_id, spv_ty),
            };
        }
        if let Some(v) = func_values.get(val_id) {
            if let LlvmValueKind::Constant { ty, val } = &v.kind {
                if matches!(
                    val,
                    LlvmConstant::Null
                        | LlvmConstant::Undef
                        | LlvmConstant::Data(_)
                        | LlvmConstant::Aggregate(_)
                ) && !matches!(
                    self.module.types.get(*ty),
                    Some(
                        LlvmType::Float | LlvmType::Half | LlvmType::Double | LlvmType::Integer(_)
                    )
                ) {
                    let mat_ty = self.materialize_spv_type(*ty);
                    let id = self.materialize_spv_const(val_id, Some(*ty), func_values);
                    return match want_ty {
                        Some(w) if w != mat_ty => (self.bitcast_to(w, id, mat_ty), w),
                        _ => (id, mat_ty),
                    };
                }
                let spv_ty = want_ty.unwrap_or_else(|| self.llvm_ty_to_spv(*ty));
                let id = match val {
                    LlvmConstant::Null | LlvmConstant::Undef => {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    }
                    LlvmConstant::Int(iv) => {
                        let cu = self.const_u32(*iv as u32);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    }
                    LlvmConstant::FloatBits(bits) => {
                        let cu = self.const_u32(*bits);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    }
                    LlvmConstant::DoubleBits(bits) => {
                        let f = f64::from_bits(*bits) as f32;
                        let cu = self.const_u32(f.to_bits());
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    }
                    _ => {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    }
                };
                return (id, spv_ty);
            }
        }
        let ty = want_ty.unwrap_or(self.t_f32);
        let cu = self.const_u32(0);
        (self.bitcast_to(ty, cu, self.t_u32), ty)
    }

    fn resolve_const_u32(&self, val_id: usize, func_values: &[LlvmValue]) -> Option<u32> {
        resolve_const_u32_in_values(val_id, func_values)
    }

    fn setup_interface_and_resources(
        &mut self,
        func: &ParsedFunction,
    ) -> Result<(Vec<u32>, BTreeSet<usize>), AlError> {
        let mut iface_vars = Vec::new();
        let mut slots = resolve_dxil_resource_slots_scoped(
            &self.module.resources,
            Some(func),
            self.is_library_entry,
            &self.local_cbv_byte_offsets,
        )?;
        let bindless = detect_bindless_usage_in_func(Some(func));
        let plan = build_dxil_binding_plan(&slots, &bindless);
        let local_cbv_slots = std::mem::take(&mut slots.local_cbv_slots);
        let cb_slots = std::mem::take(&mut slots.cb_slots);
        let tex_slots = std::mem::take(&mut slots.tex_slots);
        let tex_array_slots = std::mem::take(&mut slots.tex_array_slots);
        let tex_array_non_uniform = std::mem::take(&mut slots.tex_array_non_uniform);
        let accel_slots = std::mem::take(&mut slots.accel_slots);
        let samp_slots = std::mem::take(&mut slots.samp_slots);
        let srv_buf_slots = std::mem::take(&mut slots.srv_buf_slots);
        let uav_buf_slots = std::mem::take(&mut slots.uav_buf_slots);
        let uav_img_slots = std::mem::take(&mut slots.uav_img_slots);
        let uav_counter_slots = std::mem::take(&mut slots.uav_counter_slots);
        let mut scan_handles: BTreeMap<usize, (DxilResClass, u32, u32)> = BTreeMap::new();
        let mut atomic_uav_imgs: BTreeSet<(u32, u32)> = BTreeSet::new();

        let mut uses_tid = false;
        let mut uses_gid = false;
        let mut uses_gtid = false;
        let mut uses_flat_tid = false;
        let mut uses_wave_lane_idx = false;
        let mut uses_wave_lane_count = false;
        let mut uses_sample_mask = false;
        let mut uses_launch_id = false;
        let mut uses_launch_size = false;
        let mut uses_world_origin = false;
        let mut uses_world_dir = false;
        let mut uses_object_origin = false;
        let mut uses_object_dir = false;
        let mut uses_object_to_world = false;
        let mut uses_world_to_object = false;
        let mut uses_ray_tmin = false;
        let mut uses_ray_tmax = false;
        let mut uses_prim_id = false;
        let mut uses_ray_flags = false;
        let mut uses_hit_kind = false;
        let mut uses_instance_id_custom = false;
        let mut uses_trace_ray = false;
        let mut uses_ray_query = false;
        let mut uses_tex_store = false;
        let mut payload_alloca_ids: BTreeSet<usize> = BTreeSet::new();
        let mut hit_attr_pointee: Option<usize> = None;
        let mut task_payload_globals: BTreeSet<usize> = BTreeSet::new();
        let mut mesh_payload_pointee: Option<usize> = None;
        let mut gep_roots: BTreeMap<usize, usize> = BTreeMap::new();
        for blk in &func.blocks {
            for inst in blk {
                if let IrInstruction::Gep { res_id, base, .. } = inst {
                    gep_roots.insert(*res_id, *base);
                }
            }
        }
        for blk in &func.blocks {
            for inst in blk {
                if let IrInstruction::Load { res_id, ptr, .. } = inst {
                    if let Some(res) = self
                        .module
                        .resources
                        .iter()
                        .find(|r| r.global_val_id == Some(*ptr))
                    {
                        scan_handles.insert(*res_id, (res.class, res.space, res.reg));
                    }
                    continue;
                }
                if let IrInstruction::Call {
                    res_id,
                    callee_name,
                    args,
                    ret_ty,
                    ..
                } = inst
                {
                    let op_scan = args
                        .first()
                        .and_then(|&id| self.resolve_const_u32(id, &func.values))
                        .unwrap_or_else(|| infer_dxop_from_name(callee_name));
                    if matches!(
                        op_scan,
                        DXOP_CREATE_HANDLE | DXOP_CREATE_HANDLE_FROM_BINDING
                    ) {
                        if let Some(rid) = res_id {
                            if let Ok(DxilLoweredVal::Handle { class, space, reg }) =
                                decode_register_handle(
                                    op_scan,
                                    args,
                                    &func.values,
                                    &self.module.resources,
                                )
                            {
                                scan_handles.insert(*rid, (class, space, reg));
                            }
                        }
                    } else if op_scan == DXOP_ANNOTATE_HANDLE {
                        if let (Some(rid), Some(&src)) = (res_id, args.get(1)) {
                            if let Some(&h) = scan_handles.get(&src) {
                                scan_handles.insert(*rid, h);
                            }
                        }
                    } else if matches!(op_scan, DXOP_ATOMIC_BINOP | DXOP_ATOMIC_CMP_XCHG) {
                        if let Some(&(DxilResClass::Uav, space, reg)) =
                            args.get(1).and_then(|id| scan_handles.get(id))
                        {
                            atomic_uav_imgs.insert((space, reg));
                        }
                    }
                    if matches!(
                        op_scan,
                        DXOP_ALLOCATE_RAY_QUERY
                            ..=DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION
                                | DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX
                                | DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX
                    ) {
                        uses_ray_query = true;
                    }
                    if op_scan == DXOP_WAVE_GET_LANE_INDEX {
                        uses_wave_lane_idx = true;
                    } else if op_scan == DXOP_WAVE_GET_LANE_COUNT {
                        uses_wave_lane_count = true;
                    } else if op_scan == DXOP_COVERAGE {
                        uses_sample_mask = true;
                    } else if op_scan == DXOP_DISPATCH_RAYS_INDEX {
                        uses_launch_id = true;
                    } else if op_scan == DXOP_DISPATCH_RAYS_DIMENSIONS {
                        uses_launch_size = true;
                    } else if op_scan == DXOP_WORLD_RAY_ORIGIN {
                        uses_world_origin = true;
                    } else if op_scan == DXOP_WORLD_RAY_DIRECTION {
                        uses_world_dir = true;
                    } else if op_scan == DXOP_OBJECT_RAY_ORIGIN {
                        uses_object_origin = true;
                    } else if op_scan == DXOP_OBJECT_RAY_DIRECTION {
                        uses_object_dir = true;
                    } else if op_scan == DXOP_OBJECT_TO_WORLD {
                        uses_object_to_world = true;
                    } else if op_scan == DXOP_WORLD_TO_OBJECT {
                        uses_world_to_object = true;
                    } else if op_scan == DXOP_RAY_TMIN {
                        uses_ray_tmin = true;
                    } else if op_scan == DXOP_RAY_TCURRENT {
                        uses_ray_tmax = true;
                    } else if op_scan == DXOP_PRIMITIVE_INDEX {
                        uses_prim_id = true;
                    } else if op_scan == DXOP_RAY_FLAGS {
                        uses_ray_flags = true;
                    } else if op_scan == DXOP_HIT_KIND {
                        uses_hit_kind = true;
                    } else if op_scan == DXOP_INSTANCE_ID {
                        uses_instance_id_custom = true;
                    } else if op_scan == DXOP_REPORT_HIT {
                        if hit_attr_pointee.is_none() {
                            if let Some(&attr_arg) = args.get(3) {
                                if let Some(val) = func.values.get(attr_arg) {
                                    if let Some(LlvmType::Pointer { pointee, .. }) =
                                        self.module.types.get(val.ty)
                                    {
                                        hit_attr_pointee = Some(*pointee);
                                    }
                                }
                            }
                        }
                    } else if op_scan == DXOP_TEXTURE_STORE {
                        uses_tex_store = true;
                    } else if op_scan == DXOP_DISPATCH_MESH {
                        if let Some(&p_arg) = args.get(4) {
                            let mut cur = p_arg;
                            for _ in 0..8 {
                                if let Some(&parent) = gep_roots.get(&cur) {
                                    cur = parent;
                                } else {
                                    break;
                                }
                            }
                            task_payload_globals.insert(cur);
                        }
                    } else if op_scan == DXOP_GET_MESH_PAYLOAD && mesh_payload_pointee.is_none() {
                        if let Some(LlvmType::Pointer { pointee, .. }) =
                            self.module.types.get(*ret_ty)
                        {
                            mesh_payload_pointee = Some(*pointee);
                        }
                    } else if op_scan == DXOP_TRACE_RAY {
                        uses_trace_ray = true;
                        if let Some(&p_arg) = args.get(15) {
                            let mut cur = p_arg;
                            for _ in 0..8 {
                                if let Some(&parent) = gep_roots.get(&cur) {
                                    cur = parent;
                                } else {
                                    break;
                                }
                            }
                            payload_alloca_ids.insert(cur);
                        }
                    } else if op_scan == DXOP_THREAD_ID_IN_GROUP
                        || callee_name.starts_with("dx.op.threadIdInGroup")
                    {
                        uses_gtid = true;
                    } else if op_scan == DXOP_THREAD_ID || callee_name.starts_with("dx.op.threadId")
                    {
                        uses_tid = true;
                    } else if op_scan == DXOP_GROUP_ID || callee_name.starts_with("dx.op.groupId") {
                        uses_gid = true;
                    } else if op_scan == DXOP_FLATTENED_THREAD_ID_IN_GROUP
                        || callee_name.starts_with("dx.op.flattenedThreadIdInGroup")
                    {
                        uses_flat_tid = true;
                    }
                }
            }
        }

        let is_rt_stage = matches!(
            self.module.stage,
            ShaderStage::RayGeneration
                | ShaderStage::Intersection
                | ShaderStage::AnyHit
                | ShaderStage::ClosestHit
                | ShaderStage::Miss
                | ShaderStage::Callable
        );
        if is_rt_stage || uses_trace_ray {
            self.spv.cap(CAP_RAY_TRACING_KHR);
            self.spv.ext("SPV_KHR_ray_tracing");
        }
        if uses_ray_query {
            self.spv.cap(CAP_RAY_QUERY_KHR);
            self.spv.ext("SPV_KHR_ray_query");
            let t_rq = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_RAY_QUERY_KHR, &[t_rq]);
            self.t_ray_query = Some(t_rq);
        }
        if matches!(
            self.module.stage,
            ShaderStage::Amplification | ShaderStage::Mesh
        ) {
            self.spv.cap(CAP_MESH_SHADING_EXT);
            self.spv.ext("SPV_EXT_mesh_shader");
        }

        // Local Root Signature CBVs mapped to ShaderRecordBufferKHR
        if !local_cbv_slots.is_empty() {
            let max_vec4s = local_cbv_slots
                .values()
                .map(|&(byte_off, vec4s)| (byte_off / 16) + vec4s)
                .max()
                .unwrap_or(1)
                .max(1);
            let len_id = self.const_u32(max_vec4s);
            let t_arr = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_ARRAY,
                &[t_arr, self.t_v4u32, len_id],
            );
            self.spv.dec(t_arr, DEC_ARRAY_STRIDE, &[16]);
            let t_struct = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_STRUCT,
                &[t_struct, t_arr],
            );
            self.spv.dec(t_struct, DEC_BLOCK, &[]);
            self.spv.member_dec(t_struct, 0, DEC_OFFSET, &[0]);

            let ptr_struct = self.ptr_type(SC_SHADER_RECORD_BUFFER_KHR, t_struct);
            let ptr_elem = self.ptr_type(SC_SHADER_RECORD_BUFFER_KHR, self.t_v4u32);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_struct, var_id, SC_SHADER_RECORD_BUFFER_KHR],
            );
            let offsets: BTreeMap<u32, u32> = local_cbv_slots
                .into_iter()
                .map(|(reg, (byte_off, _))| (reg, byte_off))
                .collect();
            self.shader_record_var = Some((var_id, ptr_elem, offsets));
            iface_vars.push(var_id);
        }

        // CBVs (b#)
        for key in cb_slots.keys().copied() {
            let len_id = self.const_u32(4096);
            let t_arr = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_ARRAY,
                &[t_arr, self.t_v4u32, len_id],
            );
            self.spv.dec(t_arr, DEC_ARRAY_STRIDE, &[16]);
            let t_struct = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_STRUCT,
                &[t_struct, t_arr],
            );
            self.spv.dec(t_struct, DEC_BLOCK, &[]);
            self.spv.member_dec(t_struct, 0, DEC_OFFSET, &[0]);

            let ptr_struct = self.ptr_type(SC_UNIFORM, t_struct);
            let ptr_elem = self.ptr_type(SC_UNIFORM, self.t_v4u32);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_struct, var_id, SC_UNIFORM],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.cb.get(&key).copied().unwrap_or(0);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.cb_vars.insert(key, (var_id, ptr_elem));
            iface_vars.push(var_id);
        }

        // Texture SRVs (t#)
        for (key, (shape, elem_type)) in tex_slots {
            let t_img = self.get_image_type(elem_type, shape, false, 0);
            let ptr_img = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_img, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.tex.get(&key).copied().unwrap_or(16);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.tex_vars.insert(key, (var_id, shape, elem_type, t_img));
            iface_vars.push(var_id);
        }

        // Acceleration Structures (t# AS)
        if !accel_slots.is_empty() {
            let t_accel = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_ACCELERATION_STRUCTURE_KHR,
                &[t_accel],
            );
            self.t_accel = Some(t_accel);
            let ptr_accel = self.ptr_type(SC_UNIFORM_CONSTANT, t_accel);
            for key in accel_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_accel, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.accel.get(&key).copied().unwrap_or(16);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.accel_vars.insert(key, var_id);
                iface_vars.push(var_id);
            }
        }

        // Storage Image UAVs (u# RWTexture*)
        let _ = uses_tex_store;
        for (key, (shape, elem_type)) in uav_img_slots {
            let is_atomic = atomic_uav_imgs.contains(&key);
            let (eff_elem, img_fmt) = if is_atomic {
                let et = if elem_type == 4 { 4 } else { 5 };
                let fmt = if et == 4 { 24 } else { 33 };
                (et, fmt)
            } else {
                (elem_type, 0)
            };
            let t_simg = self.get_image_type(eff_elem, shape, true, img_fmt);
            let ptr_simg = self.ptr_type(SC_UNIFORM_CONSTANT, t_simg);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_simg, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.uav_img.get(&key).copied().unwrap_or(64);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.uav_img_vars
                .insert(key, (var_id, shape, eff_elem, t_simg));
            iface_vars.push(var_id);
        }

        // Samplers (s#)
        let ptr_samp = self.ptr_type(SC_UNIFORM_CONSTANT, self.t_sampler);
        for key in samp_slots {
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_samp, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.samp.get(&key).copied().unwrap_or(48);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.sampler_vars.insert(key, var_id);
            iface_vars.push(var_id);
        }

        // SM 6.6 dynamic bindless descriptor arrays & descriptor-table Texture[] arrays
        let uses_bindless_tex = bindless.uses_tex;
        let uses_bindless_buf = bindless.uses_buf;
        let uses_bindless_sampler = bindless.uses_sampler;
        let uses_tex_arrays = !tex_array_slots.is_empty();
        let non_uniform_tex_arrays = !tex_array_non_uniform.is_empty();
        if bindless.uses_any() || uses_tex_arrays {
            self.spv.ext("SPV_EXT_descriptor_indexing");
            if bindless.non_uniform_tex_or_smp || bindless.non_uniform_buf || non_uniform_tex_arrays
            {
                self.spv.cap(CAP_SHADER_NON_UNIFORM);
            }
            self.spv.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
            if uses_bindless_tex || uses_bindless_sampler || uses_tex_arrays {
                self.spv.cap(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_tex_or_smp || non_uniform_tex_arrays {
                    self.spv.cap(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
                }
            }
            if uses_bindless_buf {
                self.spv.cap(CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_buf {
                    self.spv.cap(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
                }
            }
        }
        if uses_bindless_tex || uses_tex_arrays {
            let mut rt_ptr_cache: BTreeMap<u32, u32> = BTreeMap::new();
            let mut get_rt_ptr = |spv: &mut SpvEmitter,
                                  ptr_types: &mut BTreeMap<(u32, u32), u32>,
                                  elem_ty: u32|
             -> u32 {
                if let Some(&p) = rt_ptr_cache.get(&elem_ty) {
                    return p;
                }
                let t_rt = spv.alloc();
                SpvEmitter::inst(
                    &mut spv.types_globals,
                    OP_TYPE_RUNTIME_ARRAY,
                    &[t_rt, elem_ty],
                );
                let p = if let Some(&cached) = ptr_types.get(&(SC_UNIFORM_CONSTANT, t_rt)) {
                    cached
                } else {
                    let id = spv.alloc();
                    SpvEmitter::inst(
                        &mut spv.types_globals,
                        OP_TYPE_POINTER,
                        &[id, SC_UNIFORM_CONSTANT, t_rt],
                    );
                    ptr_types.insert((SC_UNIFORM_CONSTANT, t_rt), id);
                    id
                };
                rt_ptr_cache.insert(elem_ty, p);
                p
            };
            for (key, (shape, elem_type)) in tex_array_slots {
                let t_img = self.get_image_type(elem_type, shape, false, 0);
                let ptr_rt_img = get_rt_ptr(&mut self.spv, &mut self.ptr_types, t_img);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_rt_img, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.tex_array.get(&key).copied().unwrap_or(16);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.tex_array_vars
                    .insert(key, (var_id, shape, elem_type, t_img));
                iface_vars.push(var_id);
            }
            if uses_bindless_tex {
                let ptr_rt_img = get_rt_ptr(&mut self.spv, &mut self.ptr_types, self.t_img2d);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_rt_img, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.spv
                    .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_TEX_ARRAY]);
                self.bindless_tex_var = Some(var_id);
                iface_vars.push(var_id);
            }
        }
        if uses_bindless_sampler {
            let t_rt_smp = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_smp, self.t_sampler],
            );
            let ptr_rt_smp = self.ptr_type(SC_UNIFORM_CONSTANT, t_rt_smp);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_rt_smp, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            self.spv
                .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY]);
            self.bindless_sampler_var = Some(var_id);
            iface_vars.push(var_id);
        }

        // Structured/Raw SRVs, UAVs, UAV counters & bindless SSBO heap
        if !srv_buf_slots.is_empty()
            || !uav_buf_slots.is_empty()
            || !uav_counter_slots.is_empty()
            || uses_bindless_buf
        {
            let t_rt_arr = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_arr, self.t_u32],
            );
            self.spv.dec(t_rt_arr, DEC_ARRAY_STRIDE, &[4]);
            let t_ssbo = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_STRUCT,
                &[t_ssbo, t_rt_arr],
            );
            self.spv.dec(t_ssbo, DEC_BLOCK, &[]);
            self.spv.member_dec(t_ssbo, 0, DEC_OFFSET, &[0]);
            self.t_ssbo = Some(t_ssbo);
            let ptr_ssbo = self.ptr_type(SC_STORAGE_BUFFER, t_ssbo);

            for (key, (stride, shape)) in srv_buf_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ssbo, var_id, SC_STORAGE_BUFFER],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.srv_buf.get(&key).copied().unwrap_or(16);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.srv_buf_vars
                    .insert(key, (var_id, (stride / 4).max(1), shape));
                iface_vars.push(var_id);
            }
            for (key, (stride, shape)) in uav_buf_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ssbo, var_id, SC_STORAGE_BUFFER],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.uav_buf.get(&key).copied().unwrap_or(64);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.uav_buf_vars
                    .insert(key, (var_id, (stride / 4).max(1), shape));
                iface_vars.push(var_id);
            }
            for key in uav_counter_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ssbo, var_id, SC_STORAGE_BUFFER],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.uav_counter.get(&key).copied().unwrap_or(84);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.uav_counter_vars.insert(key, var_id);
                iface_vars.push(var_id);
            }
            if uses_bindless_buf {
                let t_rt_ssbo = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_RUNTIME_ARRAY,
                    &[t_rt_ssbo, t_ssbo],
                );
                let ptr_rt_ssbo = self.ptr_type(SC_STORAGE_BUFFER, t_rt_ssbo);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_rt_ssbo, var_id, SC_STORAGE_BUFFER],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.spv
                    .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_BUF_ARRAY]);
                self.bindless_buf_var = Some(var_id);
                iface_vars.push(var_id);
            }
        }

        // Compute Builtins
        let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
        let ptr_in_v3u32 = self.ptr_type(SC_INPUT, self.t_v3u32);
        let ptr_in_v3f32 = self.ptr_type(SC_INPUT, self.t_v3f32);
        let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
        let ptr_in_v4f32 = self.ptr_type(SC_INPUT, self.t_v4f32);
        let ptr_out_v4f32 = self.ptr_type(SC_OUTPUT, self.t_v4f32);
        let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);

        if is_rt_stage {
            if uses_launch_id {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAUNCH_ID_KHR]);
                self.in_launch_id = Some(v);
                iface_vars.push(v);
            }
            if uses_launch_size {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAUNCH_SIZE_KHR]);
                self.in_launch_size = Some(v);
                iface_vars.push(v);
            }
            if uses_world_origin {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3f32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_WORLD_RAY_ORIGIN_KHR]);
                self.in_world_ray_origin = Some(v);
                iface_vars.push(v);
            }
            if uses_world_dir {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3f32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_WORLD_RAY_DIRECTION_KHR]);
                self.in_world_ray_direction = Some(v);
                iface_vars.push(v);
            }
            if uses_ray_tmin {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_f32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_RAY_TMIN_KHR]);
                self.in_ray_tmin = Some(v);
                iface_vars.push(v);
            }
            if uses_ray_tmax {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_f32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_RAY_TMAX_KHR]);
                self.in_ray_tmax = Some(v);
                iface_vars.push(v);
            }
            if uses_prim_id {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                self.in_primitive_id = Some(v);
                iface_vars.push(v);
            }
            if uses_object_origin {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3f32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_OBJECT_RAY_ORIGIN_KHR]);
                self.in_object_ray_origin = Some(v);
                iface_vars.push(v);
            }
            if uses_object_dir {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3f32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_OBJECT_RAY_DIRECTION_KHR]);
                self.in_object_ray_direction = Some(v);
                iface_vars.push(v);
            }
            if uses_object_to_world || uses_world_to_object {
                let t_mat = self.ensure_mat4x3f32();
                let ptr_in_mat = self.ptr_type(SC_INPUT, t_mat);
                if uses_object_to_world {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_mat, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_OBJECT_TO_WORLD_KHR]);
                    self.in_object_to_world = Some(v);
                    iface_vars.push(v);
                }
                if uses_world_to_object {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_mat, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_WORLD_TO_OBJECT_KHR]);
                    self.in_world_to_object = Some(v);
                    iface_vars.push(v);
                }
            }
            if uses_ray_flags {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_INCOMING_RAY_FLAGS_KHR]);
                self.in_ray_flags = Some(v);
                iface_vars.push(v);
            }
            if uses_hit_kind {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_HIT_KIND_KHR]);
                self.in_hit_kind = Some(v);
                iface_vars.push(v);
            }
            if uses_instance_id_custom {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_INSTANCE_CUSTOM_INDEX_KHR]);
                self.in_instance_id_custom = Some(v);
                iface_vars.push(v);
            }
            if let Some(attr_pt_ty) = hit_attr_pointee {
                let attr_spv_ty = self.materialize_spv_type(attr_pt_ty);
                let ptr_ty = self.ptr_type(SC_HIT_ATTRIBUTE_KHR, attr_spv_ty);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, SC_HIT_ATTRIBUTE_KHR],
                );
                iface_vars.push(var_id);
                self.out_hit_attr_var = Some((var_id, attr_spv_ty));
            }
        }

        if matches!(
            self.module.stage,
            ShaderStage::Compute | ShaderStage::Amplification | ShaderStage::Mesh
        ) {
            if uses_tid {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_GLOBAL_INVOCATION_ID]);
                self.in_global_id = Some(v);
                iface_vars.push(v);
            }
            if uses_gid {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);
                self.in_group_id = Some(v);
                iface_vars.push(v);
            }
            if uses_gtid {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);
                self.in_local_id = Some(v);
                iface_vars.push(v);
            }
            if uses_flat_tid {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_INDEX]);
                self.in_local_index = Some(v);
                iface_vars.push(v);
            }
        }

        // Cross-stage SM 6.0+ Wave BuiltIns
        if uses_wave_lane_idx {
            self.spv.cap(CAP_GROUP_NON_UNIFORM);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.spv
                .dec(v, DEC_BUILTIN, &[BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID]);
            self.in_subgroup_local_id = Some(v);
            iface_vars.push(v);
        }
        if uses_wave_lane_count {
            self.spv.cap(CAP_GROUP_NON_UNIFORM);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SUBGROUP_SIZE]);
            self.in_subgroup_size = Some(v);
            iface_vars.push(v);
        }
        if uses_sample_mask && self.module.stage == ShaderStage::Fragment {
            let arr_u32_1 = self.array_type(self.t_u32, 1);
            let ptr_in_mask = self.ptr_type(SC_INPUT, arr_u32_1);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_mask, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_MASK]);
            self.in_sample_mask = Some(v);
            iface_vars.push(v);
        }

        // Global variables (`addrspace(3)` workgroup shared memory & initialized constant arrays)
        for (vid, val) in func.values.iter().enumerate() {
            let LlvmValueKind::GlobalVar { ty, init } = val.kind else {
                continue;
            };
            let Some(LlvmType::Pointer {
                pointee,
                addr_space,
            }) = self.module.types.get(ty).cloned()
            else {
                continue;
            };
            if addr_space == 3 {
                let sc = if self.module.stage == ShaderStage::Amplification
                    && task_payload_globals.contains(&vid)
                {
                    SC_TASK_PAYLOAD_WORKGROUP_EXT
                } else {
                    SC_WORKGROUP
                };
                let pointee_spv = self.materialize_spv_type(pointee);
                let ptr_ty = self.ptr_type(sc, pointee_spv);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, sc],
                );
                self.val_map.insert(
                    vid,
                    DxilLoweredVal::Ptr {
                        var_id,
                        elem_spv_ty: pointee_spv,
                        storage_class: sc,
                    },
                );
                iface_vars.push(var_id);
            } else if addr_space == 0 {
                if let Some(init_id) = init {
                    let pointee_spv = self.materialize_spv_type(pointee);
                    let init_const =
                        self.materialize_spv_const(init_id, Some(pointee), &func.values);
                    let ptr_ty = self.ptr_type(SC_PRIVATE, pointee_spv);
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, var_id, SC_PRIVATE, init_const],
                    );
                    self.val_map.insert(
                        vid,
                        DxilLoweredVal::Ptr {
                            var_id,
                            elem_spv_ty: pointee_spv,
                            storage_class: SC_PRIVATE,
                        },
                    );
                    iface_vars.push(var_id);
                }
            }
        }

        // Stage Inputs
        let mut created_in_locs = BTreeSet::new();
        let is_gs = self.module.stage == ShaderStage::Geometry;
        let gs_in_verts = if is_gs {
            self.gs_input_vertex_count()
        } else {
            1
        };
        let gs_in_arr_ty = if is_gs {
            Some(self.array_type(self.t_v4f32, gs_in_verts))
        } else {
            None
        };
        let gs_ptr_in_arr = gs_in_arr_ty.map(|at| self.ptr_type(SC_INPUT, at));
        let ptr_in_bool = self.ptr_type(SC_INPUT, self.t_bool);
        for inp in &self.module.inputs {
            let is_pos =
                inp.sys_val_kind == 1 || inp.semantic_name.eq_ignore_ascii_case("SV_POSITION");
            let is_vid =
                inp.sys_val_kind == 6 || inp.semantic_name.eq_ignore_ascii_case("SV_VERTEXID");
            let is_iid =
                inp.sys_val_kind == 8 || inp.semantic_name.eq_ignore_ascii_case("SV_INSTANCEID");
            let is_front_face =
                inp.sys_val_kind == 9 || inp.semantic_name.eq_ignore_ascii_case("SV_ISFRONTFACE");
            if self.module.stage == ShaderStage::Vertex && is_vid {
                if self.in_vertex_id.is_none() {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_u32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VERTEX_INDEX]);
                    self.in_vertex_id = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Vertex && is_iid {
                if self.in_instance_id.is_none() {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_u32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_INSTANCE_INDEX]);
                    self.in_instance_id = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_pos {
                if self.in_pos_var.is_none() {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_v4f32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_COORD]);
                    self.in_pos_var = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_front_face {
                if self.in_front_facing.is_none() {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_bool, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_FRONT_FACING]);
                    self.in_front_facing = Some(v);
                    iface_vars.push(v);
                }
            } else if is_gs && is_pos {
                if self.in_pos_var.is_none() {
                    // Spec: Vulkan VUID-Position-Position-04321 requires GS Input BuiltIn Position
                    // to be a member of a Block-decorated OpTypeStruct (`gl_PerVertex`), arrayed
                    // by the input primitive vertex count.
                    let t_per_vtx = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_TYPE_STRUCT,
                        &[t_per_vtx, self.t_v4f32],
                    );
                    self.spv.dec(t_per_vtx, DEC_BLOCK, &[]);
                    self.spv
                        .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                    let arr_ty = self.array_type(t_per_vtx, gs_in_verts);
                    let ptr_ty = self.ptr_type(SC_INPUT, arr_ty);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_INPUT],
                    );
                    self.in_pos_var = Some(v);
                    iface_vars.push(v);
                }
            } else if created_in_locs.insert(inp.start_row) {
                let ptr_ty = gs_ptr_in_arr.unwrap_or(ptr_in_v4f32);
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_LOCATION, &[inp.start_row]);
                if self.module.stage == ShaderStage::Fragment && matches!(inp.comp_type, 1 | 2) {
                    self.spv.dec(v, DEC_FLAT, &[]);
                }
                self.in_loc_vars.insert(inp.start_row, v);
                iface_vars.push(v);
            }
        }

        // Incoming TaskPayloadWorkgroupEXT variable for Mesh shaders
        if self.module.stage == ShaderStage::Mesh {
            if let Some(pointee_llvm) = mesh_payload_pointee {
                let pointee_spv = self.materialize_spv_type(pointee_llvm);
                let ptr_ty = self.ptr_type(SC_TASK_PAYLOAD_WORKGROUP_EXT, pointee_spv);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, SC_TASK_PAYLOAD_WORKGROUP_EXT],
                );
                self.mesh_payload_var = Some((var_id, pointee_spv));
                iface_vars.push(var_id);
            }
        }

        // Stage Outputs
        if self.module.stage == ShaderStage::Mesh {
            let ms = self.module.ms_state.unwrap_or_default();
            let max_verts = ms.max_vertex_count.max(1);
            let max_prims = ms.max_primitive_count.max(1);
            let mut created_out_locs = BTreeSet::new();
            for outp in &self.module.outputs {
                let is_pos = outp.sys_val_kind == 1
                    || outp.semantic_name.eq_ignore_ascii_case("SV_POSITION");
                if is_pos {
                    if self.out_pos_var.is_none() {
                        let t_per_vtx = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_TYPE_STRUCT,
                            &[t_per_vtx, self.t_v4f32],
                        );
                        self.spv.dec(t_per_vtx, DEC_BLOCK, &[]);
                        self.spv
                            .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                        let arr_ty = self.array_type(t_per_vtx, max_verts);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_INVARIANT, &[]);
                        self.out_pos_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if created_out_locs.insert(outp.start_row) {
                    let arr_ty = self.array_type(self.t_v4f32, max_verts);
                    let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_OUTPUT],
                    );
                    self.spv.dec(v, DEC_LOCATION, &[outp.start_row]);
                    if matches!(outp.comp_type, 1 | 2) {
                        self.spv.dec(v, DEC_FLAT, &[]);
                    }
                    self.out_loc_vars.insert(outp.start_row, v);
                    iface_vars.push(v);
                }
            }
            let mut created_prim_locs = BTreeSet::new();
            for prim_out in &self.module.prim_outputs {
                let is_cull = prim_out
                    .semantic_name
                    .eq_ignore_ascii_case("SV_CULLPRIMITIVE");
                if is_cull {
                    if self.out_cull_prim_var.is_none() {
                        let arr_ty = self.array_type(self.t_bool, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_CULL_PRIMITIVE_EXT]);
                        self.out_cull_prim_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if created_prim_locs.insert(prim_out.start_row) {
                    let arr_ty = self.array_type(self.t_v4f32, max_prims);
                    let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_OUTPUT],
                    );
                    self.spv.dec(v, DEC_LOCATION, &[prim_out.start_row]);
                    self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                    if matches!(prim_out.comp_type, 1 | 2) {
                        self.spv.dec(v, DEC_FLAT, &[]);
                    }
                    self.out_prim_loc_vars.insert(prim_out.start_row, v);
                    iface_vars.push(v);
                }
            }
            let (idx_elem_ty, idx_builtin) = match ms.output_topology {
                1 => (self.t_v2u32, BUILTIN_PRIMITIVE_LINE_INDICES_EXT),
                3 => (self.t_u32, BUILTIN_PRIMITIVE_POINT_INDICES_EXT),
                _ => (self.t_v3u32, BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT),
            };
            let idx_arr_ty = self.array_type(idx_elem_ty, max_prims);
            let idx_ptr_ty = self.ptr_type(SC_OUTPUT, idx_arr_ty);
            let idx_var = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[idx_ptr_ty, idx_var, SC_OUTPUT],
            );
            self.spv.dec(idx_var, DEC_BUILTIN, &[idx_builtin]);
            self.out_prim_indices_var = Some(idx_var);
            iface_vars.push(idx_var);
        } else {
            let mut created_out_locs = BTreeSet::new();
            for outp in &self.module.outputs {
                let is_pos = outp.sys_val_kind == 1
                    || outp.semantic_name.eq_ignore_ascii_case("SV_POSITION");
                let is_depth = outp.sys_val_kind == 65
                    || outp.sys_val_kind == 17
                    || outp.semantic_name.eq_ignore_ascii_case("SV_DEPTH");
                if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry
                ) && is_pos
                {
                    if self.out_pos_var.is_none() {
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_v4f32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_POSITION]);
                        self.spv.dec(v, DEC_INVARIANT, &[]);
                        self.out_pos_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if self.module.stage == ShaderStage::Fragment && is_depth {
                    if self.out_depth_var.is_none() {
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_f32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_DEPTH]);
                        self.out_depth_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if created_out_locs.insert(outp.start_row) {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_out_v4f32, v, SC_OUTPUT],
                    );
                    self.spv.dec(v, DEC_LOCATION, &[outp.start_row]);
                    self.out_loc_vars.insert(outp.start_row, v);
                    iface_vars.push(v);
                }
            }

            // Ensure at least output 0 exists if Fragment/Vertex stores outputs without explicit signature metadata
            if self.module.stage == ShaderStage::Fragment && self.out_loc_vars.is_empty() {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_out_v4f32, v, SC_OUTPUT],
                );
                self.spv.dec(v, DEC_LOCATION, &[0]);
                self.out_loc_vars.insert(0, v);
                iface_vars.push(v);
            }
        }

        Ok((iface_vars, payload_alloca_ids))
    }

    fn get_or_alloc_out_shadow(&mut self, key: u32) -> u32 {
        if let Some(&v) = self.out_shadows.get(&key) {
            return v;
        }
        let ptr_fn_v4 = self.ptr_type(SC_FUNCTION, self.t_v4f32);
        let var_id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.func_vars_buf,
            OP_VARIABLE,
            &[ptr_fn_v4, var_id, SC_FUNCTION],
        );
        self.out_shadows.insert(key, var_id);
        var_id
    }

    fn lower_function(&mut self, func: &ParsedFunction) -> Result<(), AlError> {
        let (mut iface_vars, payload_alloca_ids) = self.setup_interface_and_resources(func)?;

        // Allocate RayPayloadKHR allocas and ClosestHit/Miss/AnyHit interface variables BEFORE OP_ENTRY_POINT.
        let is_rt_stage = matches!(
            self.module.stage,
            ShaderStage::RayGeneration
                | ShaderStage::Intersection
                | ShaderStage::AnyHit
                | ShaderStage::ClosestHit
                | ShaderStage::Miss
                | ShaderStage::Callable
        );
        if is_rt_stage {
            for (vid, val) in func.values.iter().enumerate() {
                if let LlvmValueKind::FuncArg { ty, arg_index } = val.kind {
                    let pointee = match self.module.types.get(ty) {
                        Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                        _ => ty,
                    };
                    let pointee_spv = self.materialize_spv_type(pointee);
                    let sc = if arg_index == 0 {
                        SC_INCOMING_RAY_PAYLOAD_KHR
                    } else {
                        SC_HIT_ATTRIBUTE_KHR
                    };
                    let ptr_ty = self.ptr_type(sc, pointee_spv);
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, var_id, sc],
                    );
                    if sc == SC_INCOMING_RAY_PAYLOAD_KHR {
                        self.spv.dec(var_id, DEC_LOCATION, &[0]);
                    }
                    iface_vars.push(var_id);
                    self.val_map.insert(
                        vid,
                        DxilLoweredVal::Ptr {
                            var_id,
                            elem_spv_ty: pointee_spv,
                            storage_class: sc,
                        },
                    );
                }
            }
        }
        let mut next_payload_loc = 0u32;
        for blk in &func.blocks {
            for inst in blk {
                if let IrInstruction::Alloca {
                    res_id, elem_ty, ..
                } = inst
                {
                    if payload_alloca_ids.contains(res_id) {
                        let spv_ty = self.materialize_spv_type(*elem_ty);
                        let ptr_ty = self.ptr_type(SC_RAY_PAYLOAD_KHR, spv_ty);
                        let var_id = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, var_id, SC_RAY_PAYLOAD_KHR],
                        );
                        self.spv.dec(var_id, DEC_LOCATION, &[next_payload_loc]);
                        next_payload_loc += 1;
                        iface_vars.push(var_id);
                        self.alloca_vars.insert(*res_id, (var_id, spv_ty));
                        self.val_map.insert(
                            *res_id,
                            DxilLoweredVal::Ptr {
                                var_id,
                                elem_spv_ty: spv_ty,
                                storage_class: SC_RAY_PAYLOAD_KHR,
                            },
                        );
                    }
                }
            }
        }

        let t_fn_void = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_void, self.t_void],
        );

        let main_id = self.spv.alloc();
        let exec_model = match self.module.stage {
            ShaderStage::Vertex => EXEC_MODEL_VERTEX,
            ShaderStage::Geometry => {
                self.spv.cap(CAP_GEOMETRY);
                EXEC_MODEL_GEOMETRY
            }
            ShaderStage::Fragment => EXEC_MODEL_FRAGMENT,
            ShaderStage::Compute => EXEC_MODEL_GL_COMPUTE,
            ShaderStage::Amplification => EXEC_MODEL_TASK_EXT,
            ShaderStage::Mesh => EXEC_MODEL_MESH_EXT,
            ShaderStage::RayGeneration => EXEC_MODEL_RAY_GENERATION_KHR,
            ShaderStage::Intersection => EXEC_MODEL_INTERSECTION_KHR,
            ShaderStage::AnyHit => EXEC_MODEL_ANY_HIT_KHR,
            ShaderStage::ClosestHit => EXEC_MODEL_CLOSEST_HIT_KHR,
            ShaderStage::Miss => EXEC_MODEL_MISS_KHR,
            ShaderStage::Callable => EXEC_MODEL_CALLABLE_KHR,
            other => {
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "shader::dxil",
                    format!("DXIL stage {other:?} unsupported for SPIR-V 1.5 lowering"),
                ));
            }
        };
        let mut ep_ops = vec![exec_model, main_id];
        ep_ops.extend_from_slice(&encode_spv_str("main"));
        ep_ops.extend_from_slice(&iface_vars);
        SpvEmitter::inst(&mut self.spv.entry_points, OP_ENTRY_POINT, &ep_ops);

        match self.module.stage {
            ShaderStage::Geometry => {
                let gs = self.module.gs_state.unwrap_or_default();
                let in_mode = match gs.input_primitive {
                    1 => EXEC_MODE_INPUT_POINTS,
                    2 => EXEC_MODE_INPUT_LINES,
                    3 => EXEC_MODE_TRIANGLES,
                    6 => EXEC_MODE_INPUT_LINES_ADJACENCY,
                    7 => EXEC_MODE_INPUT_TRIANGLES_ADJACENCY,
                    _ => EXEC_MODE_INPUT_POINTS,
                };
                let out_mode = match gs.output_topology {
                    1 => EXEC_MODE_OUTPUT_POINTS,
                    3 => EXEC_MODE_OUTPUT_LINE_STRIP,
                    _ => EXEC_MODE_OUTPUT_TRIANGLE_STRIP,
                };
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, EXEC_MODE_INVOCATIONS, gs.instance_count.max(1)],
                );
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, in_mode],
                );
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_OUTPUT_VERTICES,
                        gs.max_vertex_count.max(1),
                    ],
                );
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, out_mode],
                );
            }
            ShaderStage::Fragment => {
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
                );
                if self.out_depth_var.is_some() {
                    SpvEmitter::inst(
                        &mut self.spv.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, EXEC_MODE_DEPTH_REPLACING],
                    );
                }
            }
            ShaderStage::Compute | ShaderStage::Amplification => {
                let wg = self.module.workgroup_size;
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_LOCAL_SIZE,
                        wg[0].max(1),
                        wg[1].max(1),
                        wg[2].max(1),
                    ],
                );
            }
            ShaderStage::Mesh => {
                let wg = self.module.workgroup_size;
                let ms = self.module.ms_state.unwrap_or_default();
                let out_topo_mode = match ms.output_topology {
                    1 => EXEC_MODE_OUTPUT_LINES_EXT,
                    3 => EXEC_MODE_OUTPUT_POINTS,
                    _ => EXEC_MODE_OUTPUT_TRIANGLES_EXT,
                };
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_LOCAL_SIZE,
                        wg[0].max(1),
                        wg[1].max(1),
                        wg[2].max(1),
                    ],
                );
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_OUTPUT_VERTICES,
                        ms.max_vertex_count.max(1),
                    ],
                );
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_OUTPUT_PRIMITIVES_EXT,
                        ms.max_primitive_count.max(1),
                    ],
                );
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, out_topo_mode],
                );
            }
            _ => {}
        }

        // Validate all CFG branch targets are within `func.blocks` before lowering.
        let num_blocks = func.blocks.len();
        for blk in &func.blocks {
            for inst in blk {
                let bad_target = match inst {
                    IrInstruction::Br { target_bb } => {
                        (*target_bb >= num_blocks).then_some(*target_bb)
                    }
                    IrInstruction::CondBr {
                        true_bb, false_bb, ..
                    } => {
                        if *true_bb >= num_blocks {
                            Some(*true_bb)
                        } else if *false_bb >= num_blocks {
                            Some(*false_bb)
                        } else {
                            None
                        }
                    }
                    IrInstruction::Switch {
                        default_bb, cases, ..
                    } => {
                        if *default_bb >= num_blocks {
                            Some(*default_bb)
                        } else {
                            cases.iter().map(|&(_, bb)| bb).find(|&bb| bb >= num_blocks)
                        }
                    }
                    _ => None,
                };
                if let Some(target_bb) = bad_target {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("DXIL branch target block {target_bb} >= block count {num_blocks}"),
                    ));
                }
            }
        }

        // Pre-allocate Function-scope variables for PHIs and Allocas
        for blk in &func.blocks {
            for inst in blk {
                match inst {
                    IrInstruction::Phi { res_id, ty, .. } => {
                        let spv_ty = self.llvm_ty_to_spv(*ty);
                        let ptr_ty = self.ptr_type(SC_FUNCTION, spv_ty);
                        let var_id = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.func_vars_buf,
                            OP_VARIABLE,
                            &[ptr_ty, var_id, SC_FUNCTION],
                        );
                        self.phi_vars.insert(*res_id, (var_id, spv_ty));
                    }
                    IrInstruction::Alloca {
                        res_id, elem_ty, ..
                    } if !payload_alloca_ids.contains(res_id) => {
                        let spv_ty = self.materialize_spv_type(*elem_ty);
                        let ptr_ty = self.ptr_type(SC_FUNCTION, spv_ty);
                        let var_id = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.func_vars_buf,
                            OP_VARIABLE,
                            &[ptr_ty, var_id, SC_FUNCTION],
                        );
                        self.alloca_vars.insert(*res_id, (var_id, spv_ty));
                        self.val_map.insert(
                            *res_id,
                            DxilLoweredVal::Ptr {
                                var_id,
                                elem_spv_ty: spv_ty,
                                storage_class: SC_FUNCTION,
                            },
                        );
                    }
                    _ => {}
                }
            }
        }

        // Pre-allocate output shadows (for Vertex position / outputs and Fragment outputs; not Mesh arrayed outputs)
        if self.module.stage != ShaderStage::Mesh {
            if let Some(_p) = self.out_pos_var {
                self.get_or_alloc_out_shadow(u32::MAX);
            }
            let locs: Vec<u32> = self.out_loc_vars.keys().copied().collect();
            for loc in locs {
                self.get_or_alloc_out_shadow(loc);
            }
        }

        // Allocate block labels
        let num_bbs = func.blocks.len().max(1);
        for _ in 0..num_bbs {
            self.bb_labels.push(self.spv.alloc());
        }

        // Collect outgoing PHI writes per (pred_bb, target_bb)
        let mut phi_stores: PhiEdgeMap = BTreeMap::new();
        for (target_bb, blk) in func.blocks.iter().enumerate() {
            for inst in blk {
                if let IrInstruction::Phi {
                    res_id, incoming, ..
                } = inst
                {
                    let (var_id, spv_ty) = self.phi_vars[res_id];
                    for &(val_id, pred_bb) in incoming {
                        phi_stores
                            .entry((pred_bb, target_bb))
                            .or_default()
                            .push((var_id, spv_ty, val_id));
                    }
                }
            }
        }

        // Emit entry block + CFG blocks.
        // For multi-block CFGs, emit structured SelectionMerge/LoopMerge when simple diamond or
        // wrap in a structured loop+switch dispatcher when arbitrary CFGs exist so spirv-val passes 100%.
        let is_single_block = func.blocks.len() == 1;
        let mut entry_body = Vec::new();
        std::mem::swap(&mut self.spv.body, &mut entry_body);

        if is_single_block {
            self.emit_block_instructions(0, &func.blocks[0], &func.values, &phi_stores, None)?;
        } else if let Some(diamond) = Self::detect_single_diamond(&func.blocks) {
            self.emit_structured_diamond(&func.blocks, &func.values, &phi_stores, diamond)?;
        } else if self.try_emit_structured_cfg(&func.blocks, &func.values, &phi_stores)? {
            // Emitted via reducible structured CFG builder.
        } else {
            self.emit_structured_state_machine(&func.blocks, &func.values, &phi_stores)?;
        }

        let mut body_insts = Vec::new();
        std::mem::swap(&mut self.spv.body, &mut body_insts);

        // Assemble final function: OpFunction -> Entry Label -> Function OpVariables -> body_insts -> OpFunctionEnd
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_FUNCTION,
            &[self.t_void, main_id, 0, t_fn_void],
        );
        let start_lbl = if is_single_block {
            self.bb_labels[0]
        } else {
            self.spv.alloc()
        };
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[start_lbl]);
        self.spv.body.extend_from_slice(&self.func_vars_buf);
        if !is_single_block {
            // Jump from entry variable-decl block into first block / dispatcher
            if let Some(first_lbl) = body_insts
                .first()
                .and_then(|_| self.bb_labels.first().copied())
            {
                if body_insts.len() >= 2 && (body_insts[0] & 0xFFFF) == u32::from(OP_LABEL) {
                    let target = body_insts[1];
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[target]);
                } else {
                    let _ = first_lbl;
                }
            }
        }
        // Note: in single-block mode, start_lbl WAS already emitted at the top of `func_vars_buf`,
        // so strip duplicate leading OP_LABEL(start_lbl) from `body_insts` if present.
        if is_single_block
            && body_insts.len() >= 2
            && body_insts[0] == ((2 << 16) | u32::from(OP_LABEL))
            && body_insts[1] == start_lbl
        {
            self.spv.body.extend_from_slice(&body_insts[2..]);
        } else {
            self.spv.body.extend_from_slice(&body_insts);
        }
        if self.module.stage == ShaderStage::Mesh {
            self.coalesce_mesh_vec4_stores();
        }
        SpvEmitter::inst(&mut self.spv.body, OP_FUNCTION_END, &[]);
        Ok(())
    }

    /// Coalesces per-component scalar `OpAccessChain` + `OpStore` writes to `MeshEXT` `vec4`
    /// output arrays (`gl_MeshPerVertex[i].gl_Position` and per-vertex/per-primitive `Location`
    /// arrays) into whole-`vec4` `OpStore`s within each basic block.
    ///
    /// Hardware Vulkan drivers accept scalar component writes, while software rasterizers such as
    /// Mesa llvmpipe (26.0.8) fail to rasterize or corrupt memory on partial scalar `Output`
    /// stores in `MeshEXT` shaders.
    fn coalesce_mesh_vec4_stores(&mut self) {
        let mut target_vars: BTreeMap<u32, bool> = BTreeMap::new();
        if let Some(pos_var) = self.out_pos_var {
            target_vars.insert(pos_var, true);
        }
        for &v in self.out_loc_vars.values() {
            target_vars.insert(v, false);
        }
        for &v in self.out_prim_loc_vars.values() {
            target_vars.insert(v, false);
        }
        if target_vars.is_empty() {
            return;
        }
        let mut const_to_col: BTreeMap<u32, usize> = BTreeMap::new();
        for c in 0u32..4 {
            if let Some(&cid) = self.u32_consts.get(&c) {
                const_to_col.insert(cid, c as usize);
            }
        }
        if const_to_col.is_empty() {
            return;
        }
        let zero_f = self.const_f32_global(0);
        let c0_u32 = self.const_u32(0);
        let ptr_out_v4 = self.ptr_type(SC_OUTPUT, self.t_v4f32);
        let t_v4f32 = self.t_v4f32;
        let body = std::mem::take(&mut self.spv.body);
        let mut out: Vec<u32> = Vec::with_capacity(body.len());
        let mut pending: BTreeMap<(u32, bool, u32), [Option<u32>; 4]> = BTreeMap::new();
        let mut order: Vec<(u32, bool, u32)> = Vec::new();
        let mut elem_aliases: BTreeMap<u32, u32> = BTreeMap::new();

        let flush = |out: &mut Vec<u32>,
                     pending: &mut BTreeMap<(u32, bool, u32), [Option<u32>; 4]>,
                     order: &mut Vec<(u32, bool, u32)>,
                     spv: &mut SpvEmitter| {
            for key in order.drain(..) {
                if let Some(comps) = pending.remove(&key) {
                    let (out_var, is_pos, elem_idx) = key;
                    let vec_id = spv.alloc();
                    SpvEmitter::inst(
                        out,
                        OP_COMPOSITE_CONSTRUCT,
                        &[
                            t_v4f32,
                            vec_id,
                            comps[0].unwrap_or(zero_f),
                            comps[1].unwrap_or(zero_f),
                            comps[2].unwrap_or(zero_f),
                            comps[3].unwrap_or(zero_f),
                        ],
                    );
                    let ptr_id = spv.alloc();
                    if is_pos {
                        SpvEmitter::inst(
                            out,
                            OP_ACCESS_CHAIN,
                            &[ptr_out_v4, ptr_id, out_var, elem_idx, c0_u32],
                        );
                    } else {
                        SpvEmitter::inst(
                            out,
                            OP_ACCESS_CHAIN,
                            &[ptr_out_v4, ptr_id, out_var, elem_idx],
                        );
                    }
                    SpvEmitter::inst(out, OP_STORE, &[ptr_id, vec_id]);
                }
            }
        };

        let mut i = 0usize;
        while i < body.len() {
            let wc = ((body[i] >> 16) as usize).max(1);
            let op = (body[i] & 0xFFFF) as u16;
            let end = (i + wc).min(body.len());
            // Track trivial bitcast/copy aliases so repeated `resolve_val_scalar(gtid)` calls
            // map to the same canonical index key for coalescing.
            if (op == OP_BITCAST || op == 83) && wc == 4 {
                let res_id = body[i + 2];
                let src_id = body[i + 3];
                let root = elem_aliases.get(&src_id).copied().unwrap_or(src_id);
                elem_aliases.insert(res_id, root);
            }
            if matches!(
                op,
                OP_LABEL
                    | OP_BRANCH
                    | OP_BRANCH_CONDITIONAL
                    | OP_SWITCH
                    | OP_RETURN
                    | 254 // OpReturnValue
                    | 255 // OpUnreachable
                    | OP_SELECTION_MERGE
                    | OP_LOOP_MERGE
                    | OP_CONTROL_BARRIER
                    | 225 // OpMemoryBarrier
                    | OP_KILL
            ) {
                flush(&mut out, &mut pending, &mut order, &mut self.spv);
                out.extend_from_slice(&body[i..end]);
                i = end;
                continue;
            }
            // Match adjacent (OpAccessChain ptr_out_f32 -> scalar comp, OpStore ptr val)
            if op == OP_ACCESS_CHAIN && i + wc < body.len() {
                let next_wc = ((body[end] >> 16) as usize).max(1);
                let next_op = (body[end] & 0xFFFF) as u16;
                if next_op == OP_STORE && next_wc == 3 && end + next_wc <= body.len() {
                    let ac_ptr_id = body[i + 2];
                    let store_ptr_id = body[end + 1];
                    let store_val_id = body[end + 2];
                    if ac_ptr_id == store_ptr_id {
                        let var_id = body[i + 3];
                        if let Some(&is_pos) = target_vars.get(&var_id) {
                            let matched = if is_pos && wc == 7 {
                                const_to_col
                                    .get(&body[i + 6])
                                    .copied()
                                    .map(|col| (body[i + 4], col))
                            } else if !is_pos && wc == 6 {
                                const_to_col
                                    .get(&body[i + 5])
                                    .copied()
                                    .map(|col| (body[i + 4], col))
                            } else {
                                None
                            };
                            if let Some((elem_idx, col)) = matched {
                                let canon_idx =
                                    elem_aliases.get(&elem_idx).copied().unwrap_or(elem_idx);
                                let key = (var_id, is_pos, canon_idx);
                                let slot = pending.entry(key).or_insert_with(|| {
                                    order.push(key);
                                    [None; 4]
                                });
                                slot[col] = Some(store_val_id);
                                i = end + next_wc;
                                continue;
                            }
                        }
                    }
                }
            }
            out.extend_from_slice(&body[i..end]);
            i = end;
        }
        flush(&mut out, &mut pending, &mut order, &mut self.spv);
        self.spv.body = out;
    }

    fn detect_single_diamond(blocks: &[Vec<IrInstruction>]) -> Option<(usize, usize, usize)> {
        if blocks.len() == 4 {
            if let Some(IrInstruction::CondBr {
                true_bb: 1,
                false_bb: 2,
                ..
            }) = blocks[0].last()
            {
                let b1_ok = matches!(blocks[1].last(), Some(IrInstruction::Br { target_bb: 3 }));
                let b2_ok = matches!(blocks[2].last(), Some(IrInstruction::Br { target_bb: 3 }));
                let b3_ok = matches!(blocks[3].last(), Some(IrInstruction::Ret { .. }));
                if b1_ok && b2_ok && b3_ok {
                    return Some((1, 2, 3));
                }
            }
        }
        None
    }

    fn emit_structured_diamond(
        &mut self,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        (t_bb, f_bb, merge_bb): (usize, usize, usize),
    ) -> Result<(), AlError> {
        self.emit_block_instructions(
            0,
            &blocks[0],
            func_values,
            phi_stores,
            Some(self.bb_labels[merge_bb]),
        )?;
        let saved_cf = self.non_uniform_cf_depth;
        self.non_uniform_cf_depth += 1;
        let arm_res = (|| -> Result<(), AlError> {
            self.emit_block_instructions(t_bb, &blocks[t_bb], func_values, phi_stores, None)?;
            self.emit_block_instructions(f_bb, &blocks[f_bb], func_values, phi_stores, None)?;
            Ok(())
        })();
        self.non_uniform_cf_depth = saved_cf;
        arm_res?;
        self.emit_block_instructions(merge_bb, &blocks[merge_bb], func_values, phi_stores, None)?;
        Ok(())
    }

    fn emit_structured_state_machine(
        &mut self,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
    ) -> Result<(), AlError> {
        let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
        let state_var = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.func_vars_buf,
            OP_VARIABLE,
            &[ptr_fn_u32, state_var, SC_FUNCTION],
        );

        // Compute RPO order from entry block `0` so every dominator is emitted before its dominated uses,
        // and collect cross-block SSA values that must spill to Function variables across switch arms.
        let (rpo_order, reachable) = compute_block_rpo(blocks);
        let cross_plan = build_cross_block_spill_plan(blocks, &rpo_order, &reachable);

        let loop_hdr = self.spv.alloc();
        let loop_body = self.spv.alloc();
        let loop_cont = self.spv.alloc();
        let loop_merge = self.spv.alloc();
        let switch_merge = self.spv.alloc();
        let init_lbl = self.spv.alloc();
        let default_lbl = self.spv.alloc();

        let c0 = self.const_u32(0);
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[init_lbl]);
        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[state_var, c0]);
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[loop_hdr]);

        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[loop_hdr]);
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_LOOP_MERGE,
            &[loop_merge, loop_cont, 0],
        );
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[loop_body]);

        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[loop_body]);
        let cur_state = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_LOAD,
            &[self.t_u32, cur_state, state_var],
        );
        SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[switch_merge, 0]);
        let mut sw_ops = vec![cur_state, default_lbl];
        for (i, &bb_lbl) in self.bb_labels.iter().take(blocks.len()).enumerate() {
            sw_ops.push(i as u32);
            sw_ops.push(bb_lbl);
        }
        SpvEmitter::inst(&mut self.spv.body, OP_SWITCH, &sw_ops);

        let saved_cf = self.non_uniform_cf_depth;
        self.non_uniform_cf_depth += 1;
        let mut spilled_slots: BTreeMap<usize, DxilSpillSlot> = BTreeMap::new();
        for &bb_idx in &rpo_order {
            let blk = &blocks[bb_idx];
            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[self.bb_labels[bb_idx]]);
            self.block_terminated = false;
            for &vid in &cross_plan.bb_reloads[bb_idx] {
                if let Some(slot) = spilled_slots.get(&vid).cloned() {
                    if let Some(restored) = self.reload_slot_to_val(&slot, func_values) {
                        self.val_map.insert(vid, restored);
                    }
                }
            }
            for inst in blk {
                match inst {
                    IrInstruction::Phi { res_id, .. } => {
                        let (var_id, spv_ty) = self.phi_vars[res_id];
                        let loaded = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[spv_ty, loaded, var_id]);
                        self.val_map.insert(
                            *res_id,
                            DxilLoweredVal::Scalar {
                                spv_id: loaded,
                                spv_ty,
                            },
                        );
                    }
                    IrInstruction::Br { target_bb } => {
                        if !self.block_terminated {
                            self.emit_phi_stores_for_edge(
                                bb_idx,
                                *target_bb,
                                func_values,
                                phi_stores,
                            );
                            let next_c = self.const_u32(*target_bb as u32);
                            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[state_var, next_c]);
                            SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[switch_merge]);
                        }
                    }
                    IrInstruction::CondBr {
                        true_bb,
                        false_bb,
                        cond,
                    } => {
                        if !self.block_terminated {
                            let (cond_id, _) =
                                self.resolve_val_scalar(*cond, func_values, Some(self.t_bool));
                            let t_c = self.const_u32(*true_bb as u32);
                            let f_c = self.const_u32(*false_bb as u32);
                            let t_stores = phi_stores.get(&(bb_idx, *true_bb));
                            let f_stores = phi_stores.get(&(bb_idx, *false_bb));
                            if t_stores.is_none() && f_stores.is_none() {
                                let next_s = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_SELECT,
                                    &[self.t_u32, next_s, cond_id, t_c, f_c],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_STORE,
                                    &[state_var, next_s],
                                );
                                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[switch_merge]);
                            } else {
                                let tl = self.spv.alloc();
                                let fl = self.spv.alloc();
                                let ml = self.spv.alloc();
                                SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[ml, 0]);
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BRANCH_CONDITIONAL,
                                    &[cond_id, tl, fl],
                                );
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[tl]);
                                self.emit_phi_stores_for_edge(
                                    bb_idx,
                                    *true_bb,
                                    func_values,
                                    phi_stores,
                                );
                                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[state_var, t_c]);
                                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[ml]);
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[fl]);
                                self.emit_phi_stores_for_edge(
                                    bb_idx,
                                    *false_bb,
                                    func_values,
                                    phi_stores,
                                );
                                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[state_var, f_c]);
                                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[ml]);
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[ml]);
                                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[switch_merge]);
                            }
                        }
                    }
                    IrInstruction::Switch {
                        cond,
                        default_bb,
                        cases,
                    } => {
                        if !self.block_terminated {
                            let (cond_id, _) =
                                self.resolve_val_scalar(*cond, func_values, Some(self.t_u32));
                            let arm_merge = self.spv.alloc();
                            let def_arm = self.spv.alloc();
                            let mut arm_lbls = Vec::with_capacity(cases.len());
                            let mut ops = vec![cond_id, def_arm];
                            for &(val, target_bb) in cases {
                                let lbl = self.spv.alloc();
                                ops.push(val as u32);
                                ops.push(lbl);
                                arm_lbls.push((lbl, target_bb));
                            }
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_SELECTION_MERGE,
                                &[arm_merge, 0],
                            );
                            SpvEmitter::inst(&mut self.spv.body, OP_SWITCH, &ops);
                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[def_arm]);
                            self.emit_phi_stores_for_edge(
                                bb_idx,
                                *default_bb,
                                func_values,
                                phi_stores,
                            );
                            let def_c = self.const_u32(*default_bb as u32);
                            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[state_var, def_c]);
                            SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[arm_merge]);
                            for (lbl, target_bb) in arm_lbls {
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[lbl]);
                                self.emit_phi_stores_for_edge(
                                    bb_idx,
                                    target_bb,
                                    func_values,
                                    phi_stores,
                                );
                                let tc = self.const_u32(target_bb as u32);
                                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[state_var, tc]);
                                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[arm_merge]);
                            }
                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[arm_merge]);
                            SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[switch_merge]);
                        }
                    }
                    IrInstruction::Ret { .. } | IrInstruction::Unreachable => {
                        if !self.block_terminated {
                            if !matches!(
                                self.module.stage,
                                ShaderStage::Geometry | ShaderStage::Mesh
                            ) {
                                self.flush_output_shadows();
                            }
                            SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[loop_merge]);
                        }
                    }
                    other => self.emit_non_terminator_inst(other, func_values)?,
                }
                if let Some(res_id) = ir_inst_def_id(inst) {
                    if cross_plan.needed_spills.contains(&res_id) {
                        if let Some(val) = self.val_map.get(&res_id).cloned() {
                            let gep_def = cross_plan.gep_defs.get(&res_id).cloned();
                            let slot = self.spill_val_to_slot(&val, gep_def);
                            spilled_slots.insert(res_id, slot);
                        }
                    }
                }
            }
        }
        for (bb_idx, &is_reach) in reachable.iter().enumerate() {
            if !is_reach {
                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[self.bb_labels[bb_idx]]);
                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[loop_merge]);
            }
        }

        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[default_lbl]);
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[loop_merge]);
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[switch_merge]);
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[loop_cont]);
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[loop_cont]);
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[loop_hdr]);
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[loop_merge]);
        SpvEmitter::inst(&mut self.spv.body, OP_RETURN, &[]);
        self.non_uniform_cf_depth = saved_cf;
        Ok(())
    }

    fn spill_val_to_slot(
        &mut self,
        val: &DxilLoweredVal,
        gep_def: Option<(usize, Vec<usize>)>,
    ) -> DxilSpillSlot {
        match val {
            DxilLoweredVal::Scalar { spv_id, spv_ty } => {
                let ptr_ty = self.ptr_type(SC_FUNCTION, *spv_ty);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.func_vars_buf,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, SC_FUNCTION],
                );
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[var_id, *spv_id]);
                DxilSpillSlot::Scalar {
                    var_id,
                    spv_ty: *spv_ty,
                }
            }
            DxilLoweredVal::Struct(elems) => {
                let slots = elems
                    .iter()
                    .map(|el| self.spill_val_to_slot(el, None))
                    .collect();
                DxilSpillSlot::Struct(slots)
            }
            DxilLoweredVal::Ptr { .. } => {
                if let Some((base, indices)) = gep_def {
                    DxilSpillSlot::Gep { base, indices }
                } else {
                    DxilSpillSlot::None
                }
            }
            DxilLoweredVal::Handle { .. }
            | DxilLoweredVal::TextureArrayHandle { .. }
            | DxilLoweredVal::BindlessHandle { .. }
            | DxilLoweredVal::RayQuery => DxilSpillSlot::None,
        }
    }

    fn reload_slot_to_val(
        &mut self,
        slot: &DxilSpillSlot,
        func_values: &[LlvmValue],
    ) -> Option<DxilLoweredVal> {
        match slot {
            DxilSpillSlot::Scalar { var_id, spv_ty } => {
                let loaded = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[*spv_ty, loaded, *var_id]);
                Some(DxilLoweredVal::Scalar {
                    spv_id: loaded,
                    spv_ty: *spv_ty,
                })
            }
            DxilSpillSlot::Struct(slots) => {
                let mut elems = Vec::with_capacity(slots.len());
                for s in slots {
                    elems.push(self.reload_slot_to_val(s, func_values)?);
                }
                Some(DxilLoweredVal::Struct(elems))
            }
            DxilSpillSlot::Gep { base, indices } => {
                let (var_id, elem_spv_ty, storage_class) =
                    self.lower_gep_chain(*base, indices, func_values)?;
                Some(DxilLoweredVal::Ptr {
                    var_id,
                    elem_spv_ty,
                    storage_class,
                })
            }
            DxilSpillSlot::None => None,
        }
    }

    /// Resolves a lowered SSA value for the current SPIR-V block, reloading cross-block spills on demand.
    fn lookup_val(&mut self, val_id: usize, func_values: &[LlvmValue]) -> Option<DxilLoweredVal> {
        if let Some(cached) = self.cur_block_reloads.get(&val_id).cloned() {
            return Some(cached);
        }
        if self.cur_def_blocks.get(&val_id).copied() != Some(self.cur_bb) {
            if let Some(slot) = self.active_spilled_slots.get(&val_id).cloned() {
                if let Some(loaded_val) = self.reload_slot_to_val(&slot, func_values) {
                    self.cur_block_reloads.insert(val_id, loaded_val.clone());
                    return Some(loaded_val);
                }
            }
        }
        self.val_map.get(&val_id).cloned()
    }

    fn emit_phi_stores_for_edge(
        &mut self,
        pred_bb: usize,
        target_bb: usize,
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
    ) {
        if let Some(entries) = phi_stores.get(&(pred_bb, target_bb)) {
            for &(var_id, spv_ty, val_id) in entries {
                let (v, _) = self.resolve_val_scalar(val_id, func_values, Some(spv_ty));
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[var_id, v]);
            }
        }
    }

    fn emit_block_instructions(
        &mut self,
        bb_idx: usize,
        blk: &[IrInstruction],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        selection_merge_lbl: Option<u32>,
    ) -> Result<(), AlError> {
        let lbl = self.bb_labels[bb_idx];
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[lbl]);
        self.block_terminated = false;
        for inst in blk {
            match inst {
                IrInstruction::Phi { res_id, .. } => {
                    let (var_id, spv_ty) = self.phi_vars[res_id];
                    let loaded = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[spv_ty, loaded, var_id]);
                    self.val_map.insert(
                        *res_id,
                        DxilLoweredVal::Scalar {
                            spv_id: loaded,
                            spv_ty,
                        },
                    );
                }
                IrInstruction::Br { target_bb } => {
                    if !self.block_terminated {
                        self.emit_phi_stores_for_edge(bb_idx, *target_bb, func_values, phi_stores);
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_BRANCH,
                            &[self.bb_labels[*target_bb]],
                        );
                    }
                }
                IrInstruction::CondBr {
                    true_bb,
                    false_bb,
                    cond,
                } => {
                    if !self.block_terminated {
                        self.emit_phi_stores_for_edge(bb_idx, *true_bb, func_values, phi_stores);
                        self.emit_phi_stores_for_edge(bb_idx, *false_bb, func_values, phi_stores);
                        let (cond_id, _) =
                            self.resolve_val_scalar(*cond, func_values, Some(self.t_bool));
                        if let Some(ml) = selection_merge_lbl {
                            SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[ml, 0]);
                        }
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_BRANCH_CONDITIONAL,
                            &[cond_id, self.bb_labels[*true_bb], self.bb_labels[*false_bb]],
                        );
                    }
                }
                IrInstruction::Ret { .. } => {
                    if !self.block_terminated {
                        if !matches!(self.module.stage, ShaderStage::Geometry | ShaderStage::Mesh) {
                            self.flush_output_shadows();
                        }
                        SpvEmitter::inst(&mut self.spv.body, OP_RETURN, &[]);
                    }
                }
                IrInstruction::Unreachable => {
                    if !self.block_terminated {
                        if !matches!(self.module.stage, ShaderStage::Geometry | ShaderStage::Mesh) {
                            self.flush_output_shadows();
                        }
                        SpvEmitter::inst(&mut self.spv.body, OP_RETURN, &[]);
                    }
                }
                other => self.emit_non_terminator_inst(other, func_values)?,
            }
        }
        Ok(())
    }

    fn flush_output_shadows(&mut self) {
        if let (Some(pos_var), Some(&shadow)) = (self.out_pos_var, self.out_shadows.get(&u32::MAX))
        {
            let v = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_v4f32, v, shadow]);
            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[pos_var, v]);
        }
        let pairs: Vec<(u32, u32)> = self.out_loc_vars.iter().map(|(&k, &v)| (k, v)).collect();
        for (loc, out_var) in pairs {
            if let Some(&shadow) = self.out_shadows.get(&loc) {
                let v = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_v4f32, v, shadow]);
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[out_var, v]);
            }
        }
    }

    fn emit_non_terminator_inst(
        &mut self,
        inst: &IrInstruction,
        func_values: &[LlvmValue],
    ) -> Result<(), AlError> {
        if self.block_terminated {
            return Ok(());
        }
        match inst {
            IrInstruction::BinOp {
                res_id,
                ty,
                op,
                lhs,
                rhs,
            } => {
                let want_spv = self.llvm_ty_to_spv(*ty);
                let is_float = want_spv == self.t_f32;
                let is_bool = want_spv == self.t_bool;
                let (l, _) = self.resolve_val_scalar(*lhs, func_values, Some(want_spv));
                let (r, _) = self.resolve_val_scalar(*rhs, func_values, Some(want_spv));
                // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/llvm/Bitcode/LLVMBitCodes.h
                // LLVM 3.7 `llvm::bitc::BinaryOpcodes` overloads integer and float ops by operand type.
                let spv_op = match op {
                    0 => {
                        if is_float {
                            OP_F_ADD
                        } else {
                            OP_I_ADD
                        }
                    }
                    1 => {
                        if is_float {
                            OP_F_SUB
                        } else {
                            OP_I_SUB
                        }
                    }
                    2 => {
                        if is_float {
                            OP_F_MUL
                        } else {
                            OP_I_MUL
                        }
                    }
                    3 => OP_U_DIV,
                    4 => {
                        if is_float {
                            OP_F_DIV
                        } else {
                            OP_S_DIV
                        }
                    }
                    5 => OP_U_MOD,
                    6 => {
                        if is_float {
                            OP_F_REM
                        } else {
                            OP_S_REM
                        }
                    }
                    7 => OP_SHIFT_LEFT_LOGICAL,
                    8 => OP_SHIFT_RIGHT_LOGICAL,
                    9 => OP_SHIFT_RIGHT_ARITHMETIC,
                    10 if is_bool => OP_LOGICAL_AND,
                    10 => OP_BITWISE_AND,
                    11 if is_bool => OP_LOGICAL_OR,
                    11 => OP_BITWISE_OR,
                    12 if is_bool => OP_LOGICAL_NOT_EQUAL,
                    12 => OP_BITWISE_XOR,
                    _ if is_bool => OP_LOGICAL_EQUAL,
                    _ if is_float => OP_F_ADD,
                    _ => OP_I_ADD,
                };
                // SPIR-V 1.5 requires unsigned integer Result Type (`Signedness = 0`) for OpUDiv/OpUMod.
                let out = if matches!(spv_op, OP_U_DIV | OP_U_MOD) && want_spv != self.t_u32 {
                    let lu = self.bitcast_to(self.t_u32, l, want_spv);
                    let ru = self.bitcast_to(self.t_u32, r, want_spv);
                    let u_out = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, spv_op, &[self.t_u32, u_out, lu, ru]);
                    self.bitcast_to(want_spv, u_out, self.t_u32)
                } else {
                    let res = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, spv_op, &[want_spv, res, l, r]);
                    res
                };
                self.body_ops += 1;
                self.val_map.insert(
                    *res_id,
                    DxilLoweredVal::Scalar {
                        spv_id: out,
                        spv_ty: want_spv,
                    },
                );
            }
            IrInstruction::Cast {
                res_id,
                dst_ty,
                op,
                val,
            } => {
                let dst_spv = self.llvm_ty_to_spv(*dst_ty);
                let (src_id, src_spv) = self.resolve_val_scalar(*val, func_values, None);
                let out = match op {
                    3 => {
                        let r = self.spv.alloc();
                        let f = self.bitcast_to(self.t_f32, src_id, src_spv);
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_CONVERT_F_TO_U,
                            &[self.t_u32, r, f],
                        );
                        self.bitcast_to(dst_spv, r, self.t_u32)
                    }
                    4 => {
                        let r = self.spv.alloc();
                        let f = self.bitcast_to(self.t_f32, src_id, src_spv);
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_CONVERT_F_TO_S,
                            &[self.t_i32, r, f],
                        );
                        self.bitcast_to(dst_spv, r, self.t_i32)
                    }
                    5 => {
                        let r = self.spv.alloc();
                        let u = self.bitcast_to(self.t_u32, src_id, src_spv);
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_CONVERT_U_TO_F,
                            &[self.t_f32, r, u],
                        );
                        self.bitcast_to(dst_spv, r, self.t_f32)
                    }
                    6 => {
                        let r = self.spv.alloc();
                        let i = self.bitcast_to(self.t_i32, src_id, src_spv);
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_CONVERT_S_TO_F,
                            &[self.t_f32, r, i],
                        );
                        self.bitcast_to(dst_spv, r, self.t_f32)
                    }
                    _ => self.bitcast_to(dst_spv, src_id, src_spv),
                };
                self.body_ops += 1;
                self.val_map.insert(
                    *res_id,
                    DxilLoweredVal::Scalar {
                        spv_id: out,
                        spv_ty: dst_spv,
                    },
                );
            }
            IrInstruction::Cmp {
                res_id,
                lhs,
                rhs,
                pred,
                ..
            } => {
                let is_int_cmp = *pred >= 32;
                let op_ty = if is_int_cmp { self.t_i32 } else { self.t_f32 };
                let (l, _) = self.resolve_val_scalar(*lhs, func_values, Some(op_ty));
                let (r, _) = self.resolve_val_scalar(*rhs, func_values, Some(op_ty));
                let spv_op = match pred {
                    1 => OP_F_ORD_EQUAL,
                    2 => OP_F_ORD_GREATER_THAN,
                    3 => OP_F_ORD_GREATER_THAN_EQUAL,
                    4 => OP_F_ORD_LESS_THAN,
                    5 => OP_F_ORD_LESS_THAN_EQUAL,
                    6 => OP_F_ORD_NOT_EQUAL,
                    9 => OP_F_UNORD_EQUAL,
                    10 => OP_F_UNORD_GREATER_THAN,
                    11 => OP_F_UNORD_GREATER_THAN_EQUAL,
                    12 => OP_F_UNORD_LESS_THAN,
                    13 => OP_F_UNORD_LESS_THAN_EQUAL,
                    14 => OP_F_UNORD_NOT_EQUAL,
                    32 => OP_I_EQUAL,
                    33 => OP_I_NOT_EQUAL,
                    34 => OP_U_GREATER_THAN,
                    35 => OP_U_GREATER_THAN_EQUAL,
                    36 => OP_U_LESS_THAN,
                    37 => OP_U_LESS_THAN_EQUAL,
                    38 => OP_S_GREATER_THAN,
                    39 => OP_S_GREATER_THAN_EQUAL,
                    40 => OP_S_LESS_THAN,
                    41 => OP_S_LESS_THAN_EQUAL,
                    _ if is_int_cmp => OP_I_EQUAL,
                    _ => OP_F_ORD_EQUAL,
                };
                let out = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, spv_op, &[self.t_bool, out, l, r]);
                self.body_ops += 1;
                self.val_map.insert(
                    *res_id,
                    DxilLoweredVal::Scalar {
                        spv_id: out,
                        spv_ty: self.t_bool,
                    },
                );
            }
            IrInstruction::Select {
                res_id,
                ty,
                cond,
                t_val,
                f_val,
            } => {
                let spv_ty = self.llvm_ty_to_spv(*ty);
                let (c, _) = self.resolve_val_scalar(*cond, func_values, Some(self.t_bool));
                let (tv, _) = self.resolve_val_scalar(*t_val, func_values, Some(spv_ty));
                let (fv, _) = self.resolve_val_scalar(*f_val, func_values, Some(spv_ty));
                let out = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_SELECT, &[spv_ty, out, c, tv, fv]);
                self.body_ops += 1;
                self.val_map.insert(
                    *res_id,
                    DxilLoweredVal::Scalar {
                        spv_id: out,
                        spv_ty,
                    },
                );
            }
            IrInstruction::ExtractVal {
                res_id,
                ty,
                agg,
                indices,
            } => {
                let idx = indices.first().copied().unwrap_or(0) as usize;
                match self.lookup_val(*agg, func_values) {
                    Some(DxilLoweredVal::Struct(elems)) => {
                        if let Some(el) = elems.get(idx).cloned() {
                            self.val_map.insert(*res_id, el);
                            return Ok(());
                        }
                    }
                    // Spec: DXIL `dx.op.waveActiveBallot` returns `%dx.types.fouri32` (struct of 4 i32)
                    // which real DXC accesses via `extractvalue`; extract lane from `t_v4u32` ballot.
                    Some(DxilLoweredVal::Scalar { spv_id, spv_ty }) if spv_ty == self.t_v4u32 => {
                        let want_ty = self.llvm_ty_to_spv(*ty);
                        let lane = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_EXTRACT,
                            &[self.t_u32, lane, spv_id, (idx as u32).min(3)],
                        );
                        let out = self.bitcast_to(want_ty, lane, self.t_u32);
                        self.body_ops += 1;
                        self.val_map.insert(
                            *res_id,
                            DxilLoweredVal::Scalar {
                                spv_id: out,
                                spv_ty: want_ty,
                            },
                        );
                        return Ok(());
                    }
                    _ => {}
                }
                let spv_ty = self.llvm_ty_to_spv(*ty);
                let cu = self.const_u32(0);
                let out = self.bitcast_to(spv_ty, cu, self.t_u32);
                self.val_map.insert(
                    *res_id,
                    DxilLoweredVal::Scalar {
                        spv_id: out,
                        spv_ty,
                    },
                );
            }
            IrInstruction::ExtractElt {
                res_id,
                ty,
                vec,
                idx,
            } => {
                let spv_ty = self.llvm_ty_to_spv(*ty);
                let lane = self.resolve_const_u32(*idx, func_values).unwrap_or(0);
                let out = match self.lookup_val(*vec, func_values) {
                    Some(DxilLoweredVal::Struct(elems)) => {
                        if let Some(DxilLoweredVal::Scalar {
                            spv_id,
                            spv_ty: ety,
                        }) = elems.get(lane as usize)
                        {
                            self.bitcast_to(spv_ty, *spv_id, *ety)
                        } else {
                            let cu = self.const_u32(0);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    }
                    Some(DxilLoweredVal::Scalar {
                        spv_id,
                        spv_ty: vty,
                    }) if vty == self.t_v2f32
                        || vty == self.t_v3f32
                        || vty == self.t_v4f32
                        || vty == self.t_v3u32
                        || vty == self.t_v4u32 =>
                    {
                        let comp_ty = if vty == self.t_v3u32 || vty == self.t_v4u32 {
                            self.t_u32
                        } else {
                            self.t_f32
                        };
                        let max_lane = if vty == self.t_v2f32 {
                            1
                        } else if vty == self.t_v3f32 || vty == self.t_v3u32 {
                            2
                        } else {
                            3
                        };
                        let ex = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_EXTRACT,
                            &[comp_ty, ex, spv_id, lane.min(max_lane)],
                        );
                        self.bitcast_to(spv_ty, ex, comp_ty)
                    }
                    _ => {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    }
                };
                self.val_map.insert(
                    *res_id,
                    DxilLoweredVal::Scalar {
                        spv_id: out,
                        spv_ty,
                    },
                );
            }
            IrInstruction::InsertElt {
                res_id,
                ty,
                vec,
                elt,
                idx,
            } => {
                let spv_ty = self.llvm_ty_to_spv(*ty);
                let len = match self.module.types.get(*ty) {
                    Some(LlvmType::Vector { len, .. }) => (*len as usize).clamp(2, 4),
                    _ => 4,
                };
                let elem_ty = if spv_ty == self.t_v3u32 || spv_ty == self.t_v4u32 {
                    self.t_u32
                } else {
                    self.t_f32
                };
                let lane = self.resolve_const_u32(*idx, func_values).unwrap_or(0) as usize;
                let (new_elt, _) = self.resolve_val_scalar(*elt, func_values, Some(elem_ty));
                let mut lanes = Vec::with_capacity(len);
                let existing = self.lookup_val(*vec, func_values);
                for i in 0..len {
                    if i == lane {
                        lanes.push(new_elt);
                    } else if let Some(DxilLoweredVal::Scalar {
                        spv_id,
                        spv_ty: vty,
                    }) = existing
                    {
                        if vty == spv_ty {
                            let ex = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_COMPOSITE_EXTRACT,
                                &[elem_ty, ex, spv_id, i as u32],
                            );
                            lanes.push(ex);
                        } else {
                            let cu = self.const_u32(0);
                            lanes.push(self.bitcast_to(elem_ty, cu, self.t_u32));
                        }
                    } else {
                        let cu = self.const_u32(0);
                        lanes.push(self.bitcast_to(elem_ty, cu, self.t_u32));
                    }
                }
                let out = self.spv.alloc();
                let mut ops = vec![spv_ty, out];
                ops.extend_from_slice(&lanes);
                SpvEmitter::inst(&mut self.spv.body, OP_COMPOSITE_CONSTRUCT, &ops);
                self.val_map.insert(
                    *res_id,
                    DxilLoweredVal::Scalar {
                        spv_id: out,
                        spv_ty,
                    },
                );
            }
            IrInstruction::Load { res_id, ty, ptr } => {
                if let Some(res) = self
                    .module
                    .resources
                    .iter()
                    .find(|r| r.global_val_id == Some(*ptr))
                {
                    self.val_map.insert(
                        *res_id,
                        DxilLoweredVal::Handle {
                            class: res.class,
                            space: res.space,
                            reg: res.reg,
                        },
                    );
                    return Ok(());
                }
                let spv_ty = self.materialize_spv_type(*ty);
                if let Some((var_id, elem_spv_ty, _)) = self.resolve_ptr_val(*ptr, func_values) {
                    let loaded = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[elem_spv_ty, loaded, var_id]);
                    let cast = self.bitcast_to(spv_ty, loaded, elem_spv_ty);
                    self.val_map.insert(
                        *res_id,
                        DxilLoweredVal::Scalar {
                            spv_id: cast,
                            spv_ty,
                        },
                    );
                } else {
                    let cu = self.const_u32(0);
                    let z = self.bitcast_to(spv_ty, cu, self.t_u32);
                    self.val_map
                        .insert(*res_id, DxilLoweredVal::Scalar { spv_id: z, spv_ty });
                }
            }
            IrInstruction::Store { ptr, val } => {
                if let Some((var_id, elem_spv_ty, _)) = self.resolve_ptr_val(*ptr, func_values) {
                    let (v, _) = self.resolve_val_scalar(*val, func_values, Some(elem_spv_ty));
                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[var_id, v]);
                }
            }
            IrInstruction::AtomicRmw {
                res_id,
                ty,
                op,
                ptr,
                val,
            } => {
                let spv_ty = self.materialize_spv_type(*ty);
                if let Some((ptr_id, elem_spv_ty, sc)) = self.resolve_ptr_val(*ptr, func_values) {
                    let (v, _) = self.resolve_val_scalar(*val, func_values, Some(elem_spv_ty));
                    let scope = self.const_u32(if sc == SC_WORKGROUP {
                        SCOPE_WORKGROUP
                    } else {
                        SCOPE_DEVICE
                    });
                    let sem = self.const_u32(0);
                    let spv_op = match *op {
                        0 => OP_ATOMIC_EXCHANGE,
                        1 => OP_ATOMIC_I_ADD,
                        2 => OP_ATOMIC_I_SUB,
                        3 => OP_ATOMIC_AND,
                        5 => OP_ATOMIC_OR,
                        6 => OP_ATOMIC_XOR,
                        7 => OP_ATOMIC_S_MAX,
                        8 => OP_ATOMIC_S_MIN,
                        9 => OP_ATOMIC_U_MAX,
                        10 => OP_ATOMIC_U_MIN,
                        _ => OP_ATOMIC_EXCHANGE,
                    };
                    let out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        spv_op,
                        &[elem_spv_ty, out, ptr_id, scope, sem, v],
                    );
                    let cast = self.bitcast_to(spv_ty, out, elem_spv_ty);
                    self.val_map.insert(
                        *res_id,
                        DxilLoweredVal::Scalar {
                            spv_id: cast,
                            spv_ty,
                        },
                    );
                } else {
                    let cu = self.const_u32(0);
                    let z = self.bitcast_to(spv_ty, cu, self.t_u32);
                    self.val_map
                        .insert(*res_id, DxilLoweredVal::Scalar { spv_id: z, spv_ty });
                }
            }
            IrInstruction::Gep {
                res_id,
                base,
                indices,
                ..
            } => {
                if let Some((var_id, elem_spv_ty, storage_class)) =
                    self.lower_gep_chain(*base, indices, func_values)
                {
                    self.val_map.insert(
                        *res_id,
                        DxilLoweredVal::Ptr {
                            var_id,
                            elem_spv_ty,
                            storage_class,
                        },
                    );
                }
            }
            IrInstruction::Call {
                res_id,
                ret_ty,
                callee_name,
                args,
                ..
            } => {
                self.emit_dxil_call(*res_id, *ret_ty, callee_name, args, func_values)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn load_image_handle(
        &mut self,
        handle_val: usize,
        func_values: &[LlvmValue],
    ) -> Option<(u32, bool, u32, u32, bool)> {
        match self.lookup_val(handle_val, func_values) {
            Some(DxilLoweredVal::Handle { class, space, reg }) => {
                let &(var_id, shape, elem_type, t_img) = if class == DxilResClass::Uav {
                    self.uav_img_vars.get(&(space, reg))?
                } else {
                    self.tex_vars.get(&(space, reg))?
                };
                let img = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[t_img, img, var_id]);
                Some((img, false, shape, elem_type, class == DxilResClass::Uav))
            }
            Some(DxilLoweredVal::TextureArrayHandle {
                space,
                base_reg,
                index_val_id,
                non_uniform,
            }) => {
                let &(arr_var, shape, elem_type, t_img) =
                    self.tex_array_vars.get(&(space, base_reg))?;
                let (raw_idx_u, _) =
                    self.resolve_val_scalar(index_val_id, func_values, Some(self.t_u32));
                let rel_idx = if base_reg > 0 {
                    let base_c = self.const_u32(base_reg);
                    let rel = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_I_SUB,
                        &[self.t_u32, rel, raw_idx_u, base_c],
                    );
                    rel
                } else {
                    raw_idx_u
                };
                let ptr_ty = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
                let ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_ty, ptr, arr_var, rel_idx],
                );
                let img = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[t_img, img, ptr]);
                if non_uniform {
                    self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                    self.spv.dec(img, DEC_NON_UNIFORM, &[]);
                }
                Some((img, non_uniform, shape, elem_type, false))
            }
            Some(DxilLoweredVal::BindlessHandle {
                is_sampler_heap: false,
                index_val_id,
                non_uniform,
                ..
            }) => {
                let heap_var = self.bindless_tex_var?;
                let (idx_u, _) =
                    self.resolve_val_scalar(index_val_id, func_values, Some(self.t_u32));
                let ptr_ty = self.ptr_type(SC_UNIFORM_CONSTANT, self.t_img2d);
                let ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_ty, ptr, heap_var, idx_u],
                );
                let img = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_img2d, img, ptr]);
                if non_uniform {
                    self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                    self.spv.dec(img, DEC_NON_UNIFORM, &[]);
                }
                Some((img, non_uniform, 2, 9, false))
            }
            _ => None,
        }
    }

    fn load_sampler_handle(
        &mut self,
        handle_val: usize,
        func_values: &[LlvmValue],
    ) -> Option<(u32, bool)> {
        match self.lookup_val(handle_val, func_values) {
            Some(DxilLoweredVal::Handle { space, reg, .. }) => {
                let &s_var = self.sampler_vars.get(&(space, reg))?;
                let smp = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_sampler, smp, s_var]);
                Some((smp, false))
            }
            Some(DxilLoweredVal::BindlessHandle {
                is_sampler_heap: true,
                index_val_id,
                non_uniform,
                ..
            }) => {
                let heap_var = self.bindless_sampler_var?;
                let (idx_u, _) =
                    self.resolve_val_scalar(index_val_id, func_values, Some(self.t_u32));
                let ptr_ty = self.ptr_type(SC_UNIFORM_CONSTANT, self.t_sampler);
                let ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_ty, ptr, heap_var, idx_u],
                );
                let smp = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_sampler, smp, ptr]);
                if non_uniform {
                    self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                    self.spv.dec(smp, DEC_NON_UNIFORM, &[]);
                }
                Some((smp, non_uniform))
            }
            _ => None,
        }
    }

    fn build_tex_float_vec(
        &mut self,
        dims: usize,
        c_args: &[usize],
        func_values: &[LlvmValue],
    ) -> u32 {
        let mut ids = [0u32; 4];
        for (i, slot) in ids.iter_mut().enumerate().take(dims.min(4)) {
            *slot = self
                .resolve_val_scalar(
                    c_args.get(i).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_f32),
                )
                .0;
        }
        if dims <= 1 {
            return ids[0];
        }
        let vty = self.vector_type(self.t_f32, dims as u32);
        let out = self.spv.alloc();
        let mut ops = vec![vty, out];
        ops.extend_from_slice(&ids[..dims]);
        SpvEmitter::inst(&mut self.spv.body, OP_COMPOSITE_CONSTRUCT, &ops);
        out
    }

    fn build_tex_coord_int(
        &mut self,
        shape: u32,
        c_args: &[usize],
        off_args: Option<&[usize]>,
        func_values: &[LlvmValue],
    ) -> u32 {
        let dims = match shape {
            1 => 1usize,
            6 | 2 | 3 => 2usize,
            _ => 3usize,
        };
        let mut ids = [0u32; 3];
        for (i, slot) in ids.iter_mut().enumerate().take(dims) {
            let mut c = self
                .resolve_val_scalar(
                    c_args.get(i).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_i32),
                )
                .0;
            if let Some(oa) = off_args {
                if let Some(&o_id) = oa.get(i) {
                    if !self.is_undef_val(o_id, func_values)
                        && self.resolve_const_u32(o_id, func_values) != Some(0)
                    {
                        let (off_v, _) =
                            self.resolve_val_scalar(o_id, func_values, Some(self.t_i32));
                        let added = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_I_ADD,
                            &[self.t_i32, added, c, off_v],
                        );
                        c = added;
                    }
                }
            }
            *slot = c;
        }
        if dims <= 1 {
            return ids[0];
        }
        let vty = self.vector_type(self.t_i32, dims as u32);
        let out = self.spv.alloc();
        let mut ops = vec![vty, out];
        ops.extend_from_slice(&ids[..dims]);
        SpvEmitter::inst(&mut self.spv.body, OP_COMPOSITE_CONSTRUCT, &ops);
        out
    }

    fn push_vec4_extract_comps(
        &mut self,
        res_vec: u32,
        vec_elem_ty: u32,
        ret_elem_ty: u32,
        comps: &mut Vec<DxilLoweredVal>,
    ) {
        for c in 0..4u32 {
            let sc = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_COMPOSITE_EXTRACT,
                &[vec_elem_ty, sc, res_vec, c],
            );
            let cast = self.bitcast_to(ret_elem_ty, sc, vec_elem_ty);
            comps.push(DxilLoweredVal::Scalar {
                spv_id: cast,
                spv_ty: ret_elem_ty,
            });
        }
    }

    fn resret_elem_spv_ty(&self, ret_ty: usize) -> u32 {
        match self.module.types.get(ret_ty) {
            Some(LlvmType::Struct { fields, .. }) => fields
                .first()
                .map_or(self.t_f32, |&ft| self.llvm_ty_to_spv(ft)),
            _ => self.t_f32,
        }
    }

    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferload
    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferstore
    // Both opcode families take byte addresses for RawBuffer. Without a declaration,
    // keep the opcode fallback because BufferLoad/Store can also index typed elements.
    fn buffer_uses_byte_address(shape: Option<u32>, opcode: u32) -> bool {
        match shape {
            Some(11) => true,
            Some(10 | 12) => false,
            _ => matches!(opcode, DXOP_RAW_BUFFER_LOAD | DXOP_RAW_BUFFER_STORE),
        }
    }

    fn buffer_base_word_idx(&mut self, is_raw: bool, stride_words: u32, idx: u32, off: u32) -> u32 {
        let c2 = self.const_u32(2);
        if is_raw {
            let w = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.t_u32, w, idx, c2],
            );
            w
        } else {
            let stride_c = self.const_u32(stride_words.max(1));
            let mul = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_MUL,
                &[self.t_u32, mul, idx, stride_c],
            );
            let off_w = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.t_u32, off_w, off, c2],
            );
            let sum = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_I_ADD, &[self.t_u32, sum, mul, off_w]);
            sum
        }
    }

    fn ensure_mat4x3f32(&mut self) -> u32 {
        if let Some(t) = self.t_mat4x3f32 {
            return t;
        }
        let t_mat = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_MATRIX,
            &[t_mat, self.t_v3f32, 4],
        );
        self.t_mat4x3f32 = Some(t_mat);
        t_mat
    }

    fn get_or_alloc_rt_sample_count_spec_const(&mut self) -> u32 {
        if let Some(id) = self.rt_sample_count_spec_id {
            return id;
        }
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_SPEC_CONSTANT,
            &[self.t_u32, id, 1],
        );
        self.spv.dec(id, DEC_SPEC_ID, &[0]);
        self.rt_sample_count_spec_id = Some(id);
        id
    }

    // Spec: D3D11/D3D12 Standard Multisample Pattern (integer grid coordinates in [-8, 7] / 16.0).
    fn emit_standard_msaa_sample_pos(
        &mut self,
        sample_count_u: u32,
        sample_idx_u: u32,
    ) -> (u32, u32) {
        const P2: &[(i32, i32)] = &[(4, 4), (-4, -4)];
        const P4: &[(i32, i32)] = &[(-2, -6), (6, -2), (-6, 2), (2, 6)];
        const P8: &[(i32, i32)] = &[
            (1, -3),
            (-1, 3),
            (5, 1),
            (-3, -5),
            (-5, 5),
            (-7, -1),
            (3, 7),
            (7, -7),
        ];
        const P16: &[(i32, i32)] = &[
            (1, 1),
            (-1, -3),
            (-3, 2),
            (4, -1),
            (-5, -2),
            (2, 5),
            (5, 3),
            (3, -5),
            (-2, 6),
            (0, -7),
            (-4, -6),
            (-6, 4),
            (-8, 0),
            (7, -4),
            (6, 7),
            (-7, -8),
        ];
        let emit_table_lookup = |this: &mut Self, table: &[(i32, i32)]| -> (u32, u32) {
            let mut cur_x = this.const_f32_global((table[0].0 as f32 / 16.0).to_bits());
            let mut cur_y = this.const_f32_global((table[0].1 as f32 / 16.0).to_bits());
            for (i, &(ix, iy)) in table.iter().enumerate().skip(1) {
                let idx_c = this.const_u32(i as u32);
                let eq = this.spv.alloc();
                SpvEmitter::inst(
                    &mut this.spv.body,
                    OP_I_EQUAL,
                    &[this.t_bool, eq, sample_idx_u, idx_c],
                );
                let tx = this.const_f32_global((ix as f32 / 16.0).to_bits());
                let ty = this.const_f32_global((iy as f32 / 16.0).to_bits());
                let nx = this.spv.alloc();
                SpvEmitter::inst(
                    &mut this.spv.body,
                    OP_SELECT,
                    &[this.t_f32, nx, eq, tx, cur_x],
                );
                let ny = this.spv.alloc();
                SpvEmitter::inst(
                    &mut this.spv.body,
                    OP_SELECT,
                    &[this.t_f32, ny, eq, ty, cur_y],
                );
                cur_x = nx;
                cur_y = ny;
            }
            (cur_x, cur_y)
        };
        let mut out_x = self.const_f32_global(0.0f32.to_bits());
        let mut out_y = self.const_f32_global(0.0f32.to_bits());
        for (cnt, table) in [(2u32, P2), (4, P4), (8, P8), (16, P16)] {
            let (tx, ty) = emit_table_lookup(self, table);
            let cnt_c = self.const_u32(cnt);
            let is_cnt = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_EQUAL,
                &[self.t_bool, is_cnt, sample_count_u, cnt_c],
            );
            let nx = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_f32, nx, is_cnt, tx, out_x],
            );
            let ny = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_f32, ny, is_cnt, ty, out_y],
            );
            out_x = nx;
            out_y = ny;
        }
        (out_x, out_y)
    }

    fn resolve_ray_query_var(&self, rq_arg: usize) -> Result<u32, AlError> {
        self.ray_query_vars.get(&rq_arg).copied().ok_or_else(|| {
            AlError::parse(
                "shader::dxil",
                format!("unresolved RayQuery handle %{rq_arg}"),
            )
        })
    }

    fn emit_vec_comp_extract(
        &mut self,
        vec_id: u32,
        vec_len: u32,
        comp_arg: usize,
        func_values: &[LlvmValue],
    ) -> Result<u32, AlError> {
        if let Some(c) = self.resolve_const_u32(comp_arg, func_values) {
            if c >= vec_len {
                return Err(AlError::parse(
                    "shader::dxil",
                    format!("RayQuery vector component {c} out of range for length {vec_len}"),
                ));
            }
            let sc = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_COMPOSITE_EXTRACT,
                &[self.t_f32, sc, vec_id, c],
            );
            return Ok(sc);
        }
        let (comp_u, _) = self.resolve_val_scalar(comp_arg, func_values, Some(self.t_u32));
        let mut cur = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_COMPOSITE_EXTRACT,
            &[self.t_f32, cur, vec_id, 0],
        );
        for c in 1..vec_len {
            let elem = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_COMPOSITE_EXTRACT,
                &[self.t_f32, elem, vec_id, c],
            );
            let idx_c = self.const_u32(c);
            let eq = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_EQUAL,
                &[self.t_bool, eq, comp_u, idx_c],
            );
            let next = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_f32, next, eq, elem, cur],
            );
            cur = next;
        }
        Ok(cur)
    }

    fn emit_mat3x4_elem(
        &mut self,
        mat_id: u32,
        row_arg: usize,
        col_arg: usize,
        func_values: &[LlvmValue],
    ) -> Result<u32, AlError> {
        let row_c = self.resolve_const_u32(row_arg, func_values);
        let col_c = self.resolve_const_u32(col_arg, func_values);
        if let Some(r) = row_c {
            if r >= 3 {
                return Err(AlError::parse(
                    "shader::dxil",
                    format!("RayQuery 3x4 matrix row {r} out of range (expected 0..3)"),
                ));
            }
        }
        if let Some(c) = col_c {
            if c >= 4 {
                return Err(AlError::parse(
                    "shader::dxil",
                    format!("RayQuery 3x4 matrix col {c} out of range (expected 0..4)"),
                ));
            }
        }
        if let (Some(r), Some(c)) = (row_c, col_c) {
            let sc = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_COMPOSITE_EXTRACT,
                &[self.t_f32, sc, mat_id, c, r],
            );
            return Ok(sc);
        }
        let (col_u, _) = self.resolve_val_scalar(col_arg, func_values, Some(self.t_u32));
        let mut col_vec = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_COMPOSITE_EXTRACT,
            &[self.t_v3f32, col_vec, mat_id, 0],
        );
        for c in 1..4u32 {
            let cv = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_COMPOSITE_EXTRACT,
                &[self.t_v3f32, cv, mat_id, c],
            );
            let idx_c = self.const_u32(c);
            let eq = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_EQUAL,
                &[self.t_bool, eq, col_u, idx_c],
            );
            let next = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_v3f32, next, eq, cv, col_vec],
            );
            col_vec = next;
        }
        self.emit_vec_comp_extract(col_vec, 3, row_arg, func_values)
    }

    fn emit_dxil_call(
        &mut self,
        res_id: Option<usize>,
        ret_ty: usize,
        callee_name: &str,
        args: &[usize],
        func_values: &[LlvmValue],
    ) -> Result<(), AlError> {
        let opcode = args
            .first()
            .and_then(|&a| self.resolve_const_u32(a, func_values))
            .unwrap_or_else(|| infer_dxop_from_name(callee_name));

        match opcode {
            DXOP_CREATE_HANDLE_FOR_LIB => {
                if let Some(rid) = res_id {
                    let arg1 = args.get(1).copied().unwrap_or(0);
                    if let Some(h) = self.lookup_val(arg1, func_values) {
                        self.val_map.insert(rid, h);
                    }
                }
            }
            DXOP_CREATE_HANDLE | DXOP_CREATE_HANDLE_FROM_BINDING => {
                let handle =
                    decode_register_handle(opcode, args, func_values, &self.module.resources)?;
                if let Some(rid) = res_id {
                    self.val_map.insert(rid, handle);
                }
            }
            DXOP_ANNOTATE_HANDLE => {
                if let Some(rid) = res_id {
                    if let Some(mut h) = args
                        .get(1)
                        .copied()
                        .and_then(|a| self.lookup_val(a, func_values))
                    {
                        if let DxilLoweredVal::BindlessHandle {
                            is_sampler_heap,
                            res_kind,
                            struct_stride_bytes,
                            ..
                        } = &mut h
                        {
                            if let Some((w0, w1)) = args
                                .get(2)
                                .and_then(|&p| decode_dxil_resource_properties(p, func_values))
                            {
                                let decoded =
                                    BindlessHeapResKind::from_resource_properties_word0(w0);
                                if decoded != BindlessHeapResKind::Unknown {
                                    *res_kind = decoded;
                                    if decoded == BindlessHeapResKind::Sampler {
                                        *is_sampler_heap = true;
                                    }
                                }
                                // ResourceProperties word1 holds StructStrideInBytes for StructuredBuffer (kind 12).
                                if (w0 & 0xFF) == 12 && w1 > 0 {
                                    *struct_stride_bytes = w1;
                                }
                            }
                        }
                        self.val_map.insert(rid, h);
                    }
                }
            }
            DXOP_CREATE_HANDLE_FROM_HEAP => {
                if let Some(rid) = res_id {
                    let index_val_id = args.get(1).copied().unwrap_or(0);
                    let is_sampler_heap = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .is_some_and(|v| v != 0);
                    let non_uniform = args
                        .get(3)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(1)
                        != 0;
                    let res_kind = if is_sampler_heap {
                        BindlessHeapResKind::Sampler
                    } else {
                        BindlessHeapResKind::Unknown
                    };
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::BindlessHandle {
                            is_sampler_heap,
                            index_val_id,
                            non_uniform,
                            res_kind,
                            struct_stride_bytes: 0,
                        },
                    );
                }
            }
            DXOP_LOAD_INPUT => {
                if let Some(rid) = res_id {
                    let sig_id = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    let col = args
                        .get(3)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(3);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let sig = self.module.inputs.iter().find(|s| s.sig_id == sig_id);
                    let is_pos = sig.is_some_and(|s| {
                        s.sys_val_kind == 1 || s.semantic_name.eq_ignore_ascii_case("SV_POSITION")
                    });
                    let is_vid = sig.is_some_and(|s| {
                        s.sys_val_kind == 6 || s.semantic_name.eq_ignore_ascii_case("SV_VERTEXID")
                    });
                    let is_iid = sig.is_some_and(|s| {
                        s.sys_val_kind == 8 || s.semantic_name.eq_ignore_ascii_case("SV_INSTANCEID")
                    });
                    let is_front_face = sig.is_some_and(|s| {
                        s.sys_val_kind == 9
                            || s.semantic_name.eq_ignore_ascii_case("SV_ISFRONTFACE")
                    });
                    let loc = sig.map_or(sig_id, |s| s.start_row);
                    let col_eff = sig.map_or(col, |s| (s.start_col + col).min(3));

                    let val = if self.module.stage == ShaderStage::Vertex && is_vid {
                        if let Some(var_id) = self.in_vertex_id {
                            let u = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                            self.bitcast_to(spv_ty, u, self.t_u32)
                        } else {
                            self.const_u32(0)
                        }
                    } else if self.module.stage == ShaderStage::Vertex && is_iid {
                        if let Some(var_id) = self.in_instance_id {
                            let u = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                            self.bitcast_to(spv_ty, u, self.t_u32)
                        } else {
                            self.const_u32(0)
                        }
                    } else if self.module.stage == ShaderStage::Geometry {
                        let var_opt = if is_pos {
                            self.in_pos_var
                        } else {
                            self.in_loc_vars.get(&loc).copied()
                        };
                        if let Some(var_id) = var_opt {
                            let (vtx_u, _) = self.resolve_val_scalar(
                                args.get(4).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            );
                            let ptr_in_v4 = self.ptr_type(SC_INPUT, self.t_v4f32);
                            let elem_ptr = self.spv.alloc();
                            if is_pos {
                                let c0 = self.const_u32(0);
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_in_v4, elem_ptr, var_id, vtx_u, c0],
                                );
                            } else {
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_in_v4, elem_ptr, var_id, vtx_u],
                                );
                            }
                            let v4 = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_v4f32, v4, elem_ptr],
                            );
                            let sc = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_COMPOSITE_EXTRACT,
                                &[self.t_f32, sc, v4, col_eff],
                            );
                            self.bitcast_to(spv_ty, sc, self.t_f32)
                        } else {
                            let cu = self.const_u32(0);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    } else if self.module.stage == ShaderStage::Fragment && is_pos {
                        if let Some(var_id) = self.in_pos_var {
                            let v4 = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_v4f32, v4, var_id],
                            );
                            let sc = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_COMPOSITE_EXTRACT,
                                &[self.t_f32, sc, v4, col_eff],
                            );
                            self.bitcast_to(spv_ty, sc, self.t_f32)
                        } else {
                            self.const_f32(0.0)
                        }
                    } else if self.module.stage == ShaderStage::Fragment && is_front_face {
                        if let Some(var_id) = self.in_front_facing {
                            let b = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_bool, b, var_id],
                            );
                            self.bitcast_to(spv_ty, b, self.t_bool)
                        } else {
                            let cu = self.const_u32(1);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    } else if let Some(&var_id) = self.in_loc_vars.get(&loc) {
                        let v4 = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_v4f32, v4, var_id]);
                        let sc = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_EXTRACT,
                            &[self.t_f32, sc, v4, col_eff],
                        );
                        self.bitcast_to(spv_ty, sc, self.t_f32)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_STORE_OUTPUT => {
                let sig_id = args
                    .get(1)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0);
                let col = args
                    .get(3)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0)
                    .min(3);
                let val_arg = args.get(4).copied().unwrap_or(0);
                let sig = self.module.outputs.iter().find(|s| s.sig_id == sig_id);
                let is_pos = sig.is_some_and(|s| {
                    s.sys_val_kind == 1 || s.semantic_name.eq_ignore_ascii_case("SV_POSITION")
                });
                let is_depth = sig.is_some_and(|s| {
                    s.sys_val_kind == 65
                        || s.sys_val_kind == 17
                        || s.semantic_name.eq_ignore_ascii_case("SV_DEPTH")
                });
                let loc = sig.map_or(sig_id, |s| s.start_row);
                let col_eff = sig.map_or(col, |s| (s.start_col + col).min(3));

                let (v_f, _) = self.resolve_val_scalar(val_arg, func_values, Some(self.t_f32));
                if self.module.stage == ShaderStage::Fragment && is_depth {
                    if let Some(dv) = self.out_depth_var {
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[dv, v_f]);
                    }
                } else {
                    let key = if matches!(
                        self.module.stage,
                        ShaderStage::Vertex | ShaderStage::Geometry
                    ) && is_pos
                    {
                        u32::MAX
                    } else {
                        loc
                    };
                    let shadow = self.get_or_alloc_out_shadow(key);
                    let ptr_fn_f32 = self.ptr_type(SC_FUNCTION, self.t_f32);
                    let col_c = self.const_u32(col_eff);
                    let elem_ptr = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_fn_f32, elem_ptr, shadow, col_c],
                    );
                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_f]);
                }
                self.body_ops += 1;
            }
            DXOP_CBUFFER_LOAD_LEGACY | DXOP_CBUFFER_LOAD => {
                if let Some(rid) = res_id {
                    let vec_idx = args
                        .get(2)
                        .map(|&a| self.resolve_val_scalar(a, func_values, Some(self.t_u32)).0)
                        .unwrap_or_else(|| self.const_u32(0));
                    let elem_spv_ty = match self.module.types.get(ret_ty) {
                        Some(LlvmType::Struct { fields, .. }) => fields
                            .first()
                            .map_or(self.t_f32, |&ft| self.llvm_ty_to_spv(ft)),
                        _ => self.t_f32,
                    };
                    let mut comps = Vec::with_capacity(4);
                    match args
                        .get(1)
                        .copied()
                        .and_then(|a| self.lookup_val(a, func_values))
                    {
                        Some(DxilLoweredVal::BindlessHandle {
                            is_sampler_heap: false,
                            index_val_id,
                            non_uniform,
                            ..
                        }) if self.bindless_buf_var.is_some() => {
                            let buf_var = self.bindless_buf_var.unwrap();
                            let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                            let c0 = self.const_u32(0);
                            let c4 = self.const_u32(4);
                            let (h_u, _) = self.resolve_val_scalar(
                                index_val_id,
                                func_values,
                                Some(self.t_u32),
                            );
                            let base_word = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_I_MUL,
                                &[self.t_u32, base_word, vec_idx, c4],
                            );
                            for c in 0..4u32 {
                                let cc = self.const_u32(c);
                                let word_idx = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_ADD,
                                    &[self.t_u32, word_idx, base_word, cc],
                                );
                                let ptr = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_u32, ptr, buf_var, h_u, c0, word_idx],
                                );
                                if non_uniform {
                                    self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                                }
                                let raw_u = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_LOAD,
                                    &[self.t_u32, raw_u, ptr],
                                );
                                let sc = self.bitcast_to(elem_spv_ty, raw_u, self.t_u32);
                                comps.push(DxilLoweredVal::Scalar {
                                    spv_id: sc,
                                    spv_ty: elem_spv_ty,
                                });
                            }
                        }
                        handle_opt => {
                            let (space, reg) = match handle_opt {
                                Some(DxilLoweredVal::Handle { space, reg, .. }) => (space, reg),
                                _ => (0, 0),
                            };
                            if let Some((srb_var, ptr_v4, byte_off)) = (space == 0)
                                .then_some(self.shader_record_var.as_ref())
                                .flatten()
                                .and_then(|(v, p, m)| m.get(&reg).map(|&bo| (*v, *p, bo)))
                            {
                                let c0 = self.const_u32(0);
                                if byte_off % 16 == 0 {
                                    let eff_vec_idx = if (byte_off / 16) > 0 {
                                        let off_c = self.const_u32(byte_off / 16);
                                        let sum = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_I_ADD,
                                            &[self.t_u32, sum, vec_idx, off_c],
                                        );
                                        sum
                                    } else {
                                        vec_idx
                                    };
                                    let ptr = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_ACCESS_CHAIN,
                                        &[ptr_v4, ptr, srb_var, c0, eff_vec_idx],
                                    );
                                    let v4u = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_LOAD,
                                        &[self.t_v4u32, v4u, ptr],
                                    );
                                    for c in 0..4u32 {
                                        let sc_u = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.t_u32, sc_u, v4u, c],
                                        );
                                        let sc = self.bitcast_to(elem_spv_ty, sc_u, self.t_u32);
                                        comps.push(DxilLoweredVal::Scalar {
                                            spv_id: sc,
                                            spv_ty: elem_spv_ty,
                                        });
                                    }
                                } else {
                                    let ptr_u =
                                        self.ptr_type(SC_SHADER_RECORD_BUFFER_KHR, self.t_u32);
                                    let c4 = self.const_u32(4);
                                    let base_dw = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_I_MUL,
                                        &[self.t_u32, base_dw, vec_idx, c4],
                                    );
                                    let off_dw_c = self.const_u32(byte_off / 4);
                                    let start_dw = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_I_ADD,
                                        &[self.t_u32, start_dw, base_dw, off_dw_c],
                                    );
                                    let c3 = self.const_u32(3);
                                    for c in 0..4u32 {
                                        let dw = if c == 0 {
                                            start_dw
                                        } else {
                                            let cc = self.const_u32(c);
                                            let d = self.spv.alloc();
                                            SpvEmitter::inst(
                                                &mut self.spv.body,
                                                OP_I_ADD,
                                                &[self.t_u32, d, start_dw, cc],
                                            );
                                            d
                                        };
                                        let v_idx = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_U_DIV,
                                            &[self.t_u32, v_idx, dw, c4],
                                        );
                                        let lane = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_BITWISE_AND,
                                            &[self.t_u32, lane, dw, c3],
                                        );
                                        let ptr = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_ACCESS_CHAIN,
                                            &[ptr_u, ptr, srb_var, c0, v_idx, lane],
                                        );
                                        let sc_u = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_LOAD,
                                            &[self.t_u32, sc_u, ptr],
                                        );
                                        let sc = self.bitcast_to(elem_spv_ty, sc_u, self.t_u32);
                                        comps.push(DxilLoweredVal::Scalar {
                                            spv_id: sc,
                                            spv_ty: elem_spv_ty,
                                        });
                                    }
                                }
                            } else if let Some(&(cb_var, ptr_v4)) = self.cb_vars.get(&(space, reg))
                            {
                                let c0 = self.const_u32(0);
                                let ptr = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_v4, ptr, cb_var, c0, vec_idx],
                                );
                                let v4u = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_LOAD,
                                    &[self.t_v4u32, v4u, ptr],
                                );
                                for c in 0..4u32 {
                                    let sc_u = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.t_u32, sc_u, v4u, c],
                                    );
                                    let sc = self.bitcast_to(elem_spv_ty, sc_u, self.t_u32);
                                    comps.push(DxilLoweredVal::Scalar {
                                        spv_id: sc,
                                        spv_ty: elem_spv_ty,
                                    });
                                }
                            } else {
                                for _ in 0..4 {
                                    let cu = self.const_u32(0);
                                    let sc = self.bitcast_to(elem_spv_ty, cu, self.t_u32);
                                    comps.push(DxilLoweredVal::Scalar {
                                        spv_id: sc,
                                        spv_ty: elem_spv_ty,
                                    });
                                }
                            }
                        }
                    }
                    self.body_ops += 1;
                    self.val_map.insert(rid, DxilLoweredVal::Struct(comps));
                }
            }
            DXOP_DOT2 | DXOP_DOT3 | DXOP_DOT4 => {
                if let Some(rid) = res_id {
                    let n = match opcode {
                        DXOP_DOT2 => 2usize,
                        DXOP_DOT3 => 3usize,
                        _ => 4usize,
                    };
                    let mut a_ids = Vec::with_capacity(n);
                    let mut b_ids = Vec::with_capacity(n);
                    for i in 0..n {
                        let a_val = args.get(1 + i).copied().unwrap_or(0);
                        let b_val = args.get(1 + n + i).copied().unwrap_or(0);
                        a_ids.push(
                            self.resolve_val_scalar(a_val, func_values, Some(self.t_f32))
                                .0,
                        );
                        b_ids.push(
                            self.resolve_val_scalar(b_val, func_values, Some(self.t_f32))
                                .0,
                        );
                    }
                    let vec_ty = match n {
                        2 => self.t_v2f32,
                        3 => self.t_v3f32,
                        _ => self.t_v4f32,
                    };
                    let va = self.spv.alloc();
                    let vb = self.spv.alloc();
                    let mut ca = vec![vec_ty, va];
                    ca.extend_from_slice(&a_ids);
                    let mut cb = vec![vec_ty, vb];
                    cb.extend_from_slice(&b_ids);
                    SpvEmitter::inst(&mut self.spv.body, OP_COMPOSITE_CONSTRUCT, &ca);
                    SpvEmitter::inst(&mut self.spv.body, OP_COMPOSITE_CONSTRUCT, &cb);
                    let dot_id = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_DOT, &[self.t_f32, dot_id, va, vb]);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: dot_id,
                            spv_ty: self.t_f32,
                        },
                    );
                }
            }
            DXOP_COS | DXOP_SIN | DXOP_TAN | DXOP_ACOS | DXOP_ASIN | DXOP_ATAN | DXOP_EXP
            | DXOP_FRC | DXOP_LOG | DXOP_SQRT | DXOP_RSQRT | DXOP_ROUND_NE | DXOP_ROUND_NI
            | DXOP_ROUND_PI | DXOP_ROUND_Z | DXOP_FABS | DXOP_SATURATE | DXOP_ISNAN
            | DXOP_ISINF | DXOP_BFREV | DXOP_COUNTBITS | DXOP_FIRSTBIT_LO | DXOP_FIRSTBIT_HI
            | DXOP_FIRSTBIT_SHI | DXOP_DERIV_COARSE_X | DXOP_DERIV_COARSE_Y | DXOP_DERIV_FINE_X
            | DXOP_DERIV_FINE_Y => {
                if let Some(rid) = res_id {
                    let arg0 = args.get(1).copied().unwrap_or(0);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = match opcode {
                        DXOP_SATURATE => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let z = self.const_f32(0.0);
                            let o = self.const_f32(1.0);
                            self.glsl_ext(self.t_f32, GLSL_N_CLAMP, &[x, z, o])
                        }
                        DXOP_ISNAN => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_IS_NAN, &[self.t_bool, id, x]);
                            id
                        }
                        DXOP_ISINF => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_IS_INF, &[self.t_bool, id, x]);
                            id
                        }
                        DXOP_BFREV => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_u32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_BIT_REVERSE,
                                &[self.t_u32, id, x],
                            );
                            self.bitcast_to(spv_ty, id, self.t_u32)
                        }
                        DXOP_COUNTBITS => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_u32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_BIT_COUNT,
                                &[self.t_u32, id, x],
                            );
                            self.bitcast_to(spv_ty, id, self.t_u32)
                        }
                        DXOP_FIRSTBIT_LO => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_i32));
                            let r = self.glsl_ext(self.t_i32, GLSL_FIND_I_LSB, &[x]);
                            self.bitcast_to(spv_ty, r, self.t_i32)
                        }
                        DXOP_FIRSTBIT_HI => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_u32));
                            // DXIL `firstbitHi(x)` counts leading zero bits from the MSB (31 - findUMsb(x)),
                            // and returns -1 (0xFFFFFFFF) when x == 0.
                            let msb = self.glsl_ext(self.t_u32, GLSL_FIND_U_MSB, &[x]);
                            let c0 = self.const_u32(0);
                            let c31 = self.const_u32(31);
                            let c_neg1 = self.const_u32(u32::MAX);
                            let inv = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_I_SUB,
                                &[self.t_u32, inv, c31, msb],
                            );
                            let is_zero = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_I_EQUAL,
                                &[self.t_bool, is_zero, x, c0],
                            );
                            let sel = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_SELECT,
                                &[self.t_u32, sel, is_zero, c_neg1, inv],
                            );
                            self.bitcast_to(spv_ty, sel, self.t_u32)
                        }
                        DXOP_FIRSTBIT_SHI => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_i32));
                            // DXIL `firstbitSHi(x)` returns (31 - findSMsb(x)) for x not in {0, -1},
                            // and -1 when x == 0 or x == -1 (where GLSL `FindSMsb` returns -1).
                            let msb = self.glsl_ext(self.t_i32, GLSL_FIND_S_MSB, &[x]);
                            let c0 = self.const_i32_global(0);
                            let c31 = self.const_i32_global(31);
                            let c_neg1 = self.const_i32_global(u32::MAX);
                            let inv = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_I_SUB,
                                &[self.t_i32, inv, c31, msb],
                            );
                            let is_none = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_S_LESS_THAN,
                                &[self.t_bool, is_none, msb, c0],
                            );
                            let sel = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_SELECT,
                                &[self.t_i32, sel, is_none, c_neg1, inv],
                            );
                            self.bitcast_to(spv_ty, sel, self.t_i32)
                        }
                        DXOP_DERIV_COARSE_X | DXOP_DERIV_FINE_X => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_DPDX, &[self.t_f32, id, x]);
                            id
                        }
                        DXOP_DERIV_COARSE_Y | DXOP_DERIV_FINE_Y => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_DPDY, &[self.t_f32, id, x]);
                            id
                        }
                        DXOP_LOG => {
                            // D3D11/12 log2(+/-0.0) returns -Inf (GLSL.std.450 Log2 is undefined for x <= 0).
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let raw = self.glsl_ext(self.t_f32, GLSL_LOG2, &[x]);
                            let f0 = self.const_f32(0.0);
                            let neg_inf = self.const_f32(f32::NEG_INFINITY);
                            let is_zero = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_F_ORD_EQUAL,
                                &[self.t_bool, is_zero, x, f0],
                            );
                            let sel = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_SELECT,
                                &[self.t_f32, sel, is_zero, neg_inf, raw],
                            );
                            sel
                        }
                        _ => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let glsl = match opcode {
                                DXOP_COS => GLSL_COS,
                                DXOP_SIN => GLSL_SIN,
                                DXOP_TAN => GLSL_TAN,
                                DXOP_ACOS => GLSL_ACOS,
                                DXOP_ASIN => GLSL_ASIN,
                                DXOP_ATAN => GLSL_ATAN,
                                DXOP_EXP => GLSL_EXP2,
                                DXOP_FRC => GLSL_FRACT,
                                DXOP_SQRT => GLSL_SQRT,
                                DXOP_RSQRT => GLSL_INVERSE_SQRT,
                                DXOP_ROUND_NE => GLSL_ROUND_EVEN,
                                DXOP_ROUND_NI => GLSL_FLOOR,
                                DXOP_ROUND_PI => GLSL_CEIL,
                                DXOP_ROUND_Z => GLSL_TRUNC,
                                _ => GLSL_F_ABS,
                            };
                            self.glsl_ext(self.t_f32, glsl, &[x])
                        }
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_FMAX | DXOP_FMIN | DXOP_IMAX | DXOP_IMIN | DXOP_UMAX | DXOP_UMIN | DXOP_UDIV => {
                if let Some(rid) = res_id {
                    let a = args.get(1).copied().unwrap_or(0);
                    let b = args.get(2).copied().unwrap_or(0);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = match opcode {
                        DXOP_FMAX | DXOP_FMIN => {
                            let (x, _) = self.resolve_val_scalar(a, func_values, Some(self.t_f32));
                            let (y, _) = self.resolve_val_scalar(b, func_values, Some(self.t_f32));
                            let g = if opcode == DXOP_FMAX {
                                GLSL_N_MAX
                            } else {
                                GLSL_N_MIN
                            };
                            self.glsl_ext(self.t_f32, g, &[x, y])
                        }
                        DXOP_IMAX | DXOP_IMIN => {
                            let (x, _) = self.resolve_val_scalar(a, func_values, Some(self.t_i32));
                            let (y, _) = self.resolve_val_scalar(b, func_values, Some(self.t_i32));
                            let g = if opcode == DXOP_IMAX {
                                GLSL_S_MAX
                            } else {
                                GLSL_S_MIN
                            };
                            let r = self.glsl_ext(self.t_i32, g, &[x, y]);
                            self.bitcast_to(spv_ty, r, self.t_i32)
                        }
                        DXOP_UMAX | DXOP_UMIN => {
                            let (x, _) = self.resolve_val_scalar(a, func_values, Some(self.t_u32));
                            let (y, _) = self.resolve_val_scalar(b, func_values, Some(self.t_u32));
                            let g = if opcode == DXOP_UMAX {
                                GLSL_U_MAX
                            } else {
                                GLSL_U_MIN
                            };
                            let r = self.glsl_ext(self.t_u32, g, &[x, y]);
                            self.bitcast_to(spv_ty, r, self.t_u32)
                        }
                        _ => {
                            let (x, _) = self.resolve_val_scalar(a, func_values, Some(self.t_u32));
                            let (y, _) = self.resolve_val_scalar(b, func_values, Some(self.t_u32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_U_DIV, &[self.t_u32, id, x, y]);
                            self.bitcast_to(spv_ty, id, self.t_u32)
                        }
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_FMAD | DXOP_FMA | DXOP_IMAD | DXOP_UMAD | DXOP_IBFE | DXOP_UBFE => {
                if let Some(rid) = res_id {
                    let a = args.get(1).copied().unwrap_or(0);
                    let b = args.get(2).copied().unwrap_or(0);
                    let c = args.get(3).copied().unwrap_or(0);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = match opcode {
                        DXOP_FMAD | DXOP_FMA => {
                            let (va, _) = self.resolve_val_scalar(a, func_values, Some(self.t_f32));
                            let (vb, _) = self.resolve_val_scalar(b, func_values, Some(self.t_f32));
                            let (vc, _) = self.resolve_val_scalar(c, func_values, Some(self.t_f32));
                            let mul = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_F_MUL,
                                &[self.t_f32, mul, va, vb],
                            );
                            let add = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_F_ADD,
                                &[self.t_f32, add, mul, vc],
                            );
                            add
                        }
                        DXOP_IMAD | DXOP_UMAD => {
                            let (va, _) = self.resolve_val_scalar(a, func_values, Some(self.t_u32));
                            let (vb, _) = self.resolve_val_scalar(b, func_values, Some(self.t_u32));
                            let (vc, _) = self.resolve_val_scalar(c, func_values, Some(self.t_u32));
                            let mul = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_I_MUL,
                                &[self.t_u32, mul, va, vb],
                            );
                            let add = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_I_ADD,
                                &[self.t_u32, add, mul, vc],
                            );
                            self.bitcast_to(spv_ty, add, self.t_u32)
                        }
                        _ => {
                            let op_ty = if opcode == DXOP_IBFE {
                                self.t_i32
                            } else {
                                self.t_u32
                            };
                            let spv_op = if opcode == DXOP_IBFE {
                                OP_BIT_FIELD_S_EXTRACT
                            } else {
                                OP_BIT_FIELD_U_EXTRACT
                            };
                            let (w, _) = self.resolve_val_scalar(a, func_values, Some(self.t_u32));
                            let (off, _) =
                                self.resolve_val_scalar(b, func_values, Some(self.t_u32));
                            let (base, _) = self.resolve_val_scalar(c, func_values, Some(op_ty));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                spv_op,
                                &[op_ty, id, base, off, w],
                            );
                            self.bitcast_to(spv_ty, id, op_ty)
                        }
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_BFI => {
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (w, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (off, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (ins, _) = self.resolve_val_scalar(
                        args.get(3).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (base, _) = self.resolve_val_scalar(
                        args.get(4).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BIT_FIELD_INSERT,
                        &[self.t_u32, id, base, ins, off, w],
                    );
                    let cast = self.bitcast_to(spv_ty, id, self.t_u32);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: cast,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_SAMPLE
            | DXOP_SAMPLE_BIAS
            | DXOP_SAMPLE_LEVEL
            | DXOP_SAMPLE_GRAD
            | DXOP_SAMPLE_CMP
            | DXOP_SAMPLE_CMP_LZ
            | DXOP_TEXTURE_GATHER
            | DXOP_TEXTURE_GATHER_CMP => {
                if let Some(rid) = res_id {
                    let tex_arg = args.get(1).copied().unwrap_or(0);
                    let smp_arg = args.get(2).copied().unwrap_or(0);
                    let elem_ty = self.resret_elem_spv_ty(ret_ty);
                    let mut comps = Vec::with_capacity(4);
                    if let (Some((img, img_nu, shape, elem_type, _)), Some((smp, smp_nu))) = (
                        self.load_image_handle(tex_arg, func_values),
                        self.load_sampler_handle(smp_arg, func_values),
                    ) {
                        let coord_dims = match shape {
                            1 => 1usize,
                            6 | 2 => 2usize,
                            7 | 4 | 5 => 3usize,
                            9 => 4usize,
                            _ => 2usize,
                        };
                        let grad_dims = match shape {
                            1 | 6 => 1usize,
                            2 | 7 => 2usize,
                            _ => 3usize,
                        };
                        let spatial_dims = match shape {
                            1 | 6 => 1usize,
                            2 | 7 => 2usize,
                            4 => 3usize,
                            _ => 0usize,
                        };
                        let uv = self.build_tex_float_vec(
                            coord_dims,
                            args.get(3..).unwrap_or(&[]),
                            func_values,
                        );
                        let mut const_off = None;
                        let mut dyn_off = None;
                        if spatial_dims > 0 {
                            let mut offs = [0i32; 3];
                            let mut any_nz = false;
                            let mut is_dyn = false;
                            for (i, slot) in offs.iter_mut().enumerate().take(spatial_dims) {
                                if let Some(&oid) = args.get(7 + i) {
                                    if !self.is_undef_val(oid, func_values) {
                                        if let Some(v) = self.resolve_const_u32(oid, func_values) {
                                            *slot = v as i32;
                                            if *slot != 0 {
                                                any_nz = true;
                                            }
                                        } else {
                                            is_dyn = true;
                                        }
                                    }
                                }
                            }
                            if is_dyn
                                && matches!(opcode, DXOP_TEXTURE_GATHER | DXOP_TEXTURE_GATHER_CMP)
                            {
                                let mut ids = Vec::with_capacity(spatial_dims);
                                for i in 0..spatial_dims {
                                    let oid = args.get(7 + i).copied().unwrap_or(0);
                                    let id = if self.is_undef_val(oid, func_values) {
                                        self.const_i32_global(0)
                                    } else {
                                        self.resolve_val_scalar(oid, func_values, Some(self.t_i32))
                                            .0
                                    };
                                    ids.push(id);
                                }
                                let off_id = if ids.len() == 1 {
                                    ids[0]
                                } else {
                                    let vty = self.vector_type(self.t_i32, ids.len() as u32);
                                    let vid = self.spv.alloc();
                                    let mut ops = vec![vty, vid];
                                    ops.extend_from_slice(&ids);
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_CONSTRUCT,
                                        &ops,
                                    );
                                    vid
                                };
                                self.spv.cap(CAP_IMAGE_GATHER_EXTENDED);
                                dyn_off = Some(off_id);
                            } else if any_nz {
                                const_off = Some(self.const_ivec(&offs[..spatial_dims]));
                            }
                        }
                        let t_img = self.get_image_type(elem_type, shape, false, 0);
                        let t_sampled_img = self.get_sampled_image_type(t_img);
                        let si = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_SAMPLED_IMAGE,
                            &[t_sampled_img, si, img, smp],
                        );
                        if img_nu || smp_nu {
                            self.spv.dec(si, DEC_NON_UNIFORM, &[]);
                        }
                        let (_, img_comp_ty) = self.elem_comp_ty(elem_type);
                        let res_vec4_ty = self.vector_type(img_comp_ty, 4);
                        let is_non_fragment = self.module.stage != ShaderStage::Fragment;
                        let (res_vec, out_comp_ty) = match opcode {
                            DXOP_SAMPLE_LEVEL => {
                                let (lod, _) = self.resolve_val_scalar(
                                    args.get(10).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_f32),
                                );
                                let out = self.spv.alloc();
                                let mut ops =
                                    vec![res_vec4_ty, out, si, uv, IMAGE_OPERAND_LOD, lod];
                                if let Some(co) = const_off {
                                    ops[4] |= IMAGE_OPERAND_CONST_OFFSET;
                                    ops.push(co);
                                }
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                    &ops,
                                );
                                (out, img_comp_ty)
                            }
                            DXOP_SAMPLE_GRAD => {
                                let ddx = self.build_tex_float_vec(
                                    grad_dims,
                                    args.get(10..).unwrap_or(&[]),
                                    func_values,
                                );
                                let ddy = self.build_tex_float_vec(
                                    grad_dims,
                                    args.get(13..).unwrap_or(&[]),
                                    func_values,
                                );
                                let out = self.spv.alloc();
                                let mut ops =
                                    vec![res_vec4_ty, out, si, uv, IMAGE_OPERAND_GRAD, ddx, ddy];
                                if let Some(co) = const_off {
                                    ops[4] |= IMAGE_OPERAND_CONST_OFFSET;
                                    ops.push(co);
                                }
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                    &ops,
                                );
                                (out, img_comp_ty)
                            }
                            DXOP_SAMPLE_BIAS => {
                                let (bias, _) = self.resolve_val_scalar(
                                    args.get(10).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_f32),
                                );
                                let out = self.spv.alloc();
                                let (op_code, operand_bit) = if is_non_fragment {
                                    (OP_IMAGE_SAMPLE_EXPLICIT_LOD, IMAGE_OPERAND_LOD)
                                } else {
                                    (OP_IMAGE_SAMPLE_IMPLICIT_LOD, IMAGE_OPERAND_BIAS)
                                };
                                let mut ops = vec![res_vec4_ty, out, si, uv, operand_bit, bias];
                                if let Some(co) = const_off {
                                    ops[4] |= IMAGE_OPERAND_CONST_OFFSET;
                                    ops.push(co);
                                }
                                SpvEmitter::inst(&mut self.spv.body, op_code, &ops);
                                (out, img_comp_ty)
                            }
                            DXOP_SAMPLE_CMP | DXOP_SAMPLE_CMP_LZ => {
                                let (dref, _) = self.resolve_val_scalar(
                                    args.get(10).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_f32),
                                );
                                let sc = self.spv.alloc();
                                // Implicit-LOD comparison sampling (`OpImageSampleDrefImplicitLod`) has
                                // undefined quad derivatives inside non-uniform control flow / loops and is
                                // invalid in non-fragment stages; use explicit LOD 0.0 there so depth/shadow
                                // PCF loops lower cleanly to `OpImageSampleDrefExplicitLod`.
                                let force_explicit_lz = opcode == DXOP_SAMPLE_CMP_LZ
                                    || is_non_fragment
                                    || self.non_uniform_cf_depth > 0;
                                if force_explicit_lz {
                                    let lz = self.const_f32(0.0);
                                    let mut ops =
                                        vec![self.t_f32, sc, si, uv, dref, IMAGE_OPERAND_LOD, lz];
                                    if let Some(co) = const_off {
                                        ops[5] |= IMAGE_OPERAND_CONST_OFFSET;
                                        ops.push(co);
                                    }
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                        &ops,
                                    );
                                } else {
                                    let mut ops = vec![self.t_f32, sc, si, uv, dref];
                                    if let Some(co) = const_off {
                                        ops.push(IMAGE_OPERAND_CONST_OFFSET);
                                        ops.push(co);
                                    }
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                                        &ops,
                                    );
                                }
                                let out = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_CONSTRUCT,
                                    &[self.t_v4f32, out, sc, sc, sc, sc],
                                );
                                (out, self.t_f32)
                            }
                            DXOP_TEXTURE_GATHER => {
                                let ch = args
                                    .get(9)
                                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                                    .unwrap_or(0)
                                    .min(3);
                                let comp = self.const_u32(ch);
                                let out = self.spv.alloc();
                                let mut ops = vec![res_vec4_ty, out, si, uv, comp];
                                if let Some(co) = const_off {
                                    ops.push(IMAGE_OPERAND_CONST_OFFSET);
                                    ops.push(co);
                                } else if let Some(doff) = dyn_off {
                                    ops.push(IMAGE_OPERAND_OFFSET);
                                    ops.push(doff);
                                }
                                SpvEmitter::inst(&mut self.spv.body, OP_IMAGE_GATHER, &ops);
                                (out, img_comp_ty)
                            }
                            DXOP_TEXTURE_GATHER_CMP => {
                                let (dref, _) = self.resolve_val_scalar(
                                    args.get(10).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_f32),
                                );
                                let out = self.spv.alloc();
                                let mut ops = vec![self.t_v4f32, out, si, uv, dref];
                                if let Some(co) = const_off {
                                    ops.push(IMAGE_OPERAND_CONST_OFFSET);
                                    ops.push(co);
                                } else if let Some(doff) = dyn_off {
                                    ops.push(IMAGE_OPERAND_OFFSET);
                                    ops.push(doff);
                                }
                                SpvEmitter::inst(&mut self.spv.body, OP_IMAGE_DREF_GATHER, &ops);
                                (out, self.t_f32)
                            }
                            _ => {
                                let out = self.spv.alloc();
                                if is_non_fragment {
                                    let lz = self.const_f32(0.0);
                                    let mut ops =
                                        vec![res_vec4_ty, out, si, uv, IMAGE_OPERAND_LOD, lz];
                                    if let Some(co) = const_off {
                                        ops[4] |= IMAGE_OPERAND_CONST_OFFSET;
                                        ops.push(co);
                                    }
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                        &ops,
                                    );
                                } else {
                                    let mut ops = vec![res_vec4_ty, out, si, uv];
                                    if let Some(co) = const_off {
                                        ops.push(IMAGE_OPERAND_CONST_OFFSET);
                                        ops.push(co);
                                    }
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                                        &ops,
                                    );
                                }
                                (out, img_comp_ty)
                            }
                        };
                        self.push_vec4_extract_comps(res_vec, out_comp_ty, elem_ty, &mut comps);
                    } else {
                        let cu = self.const_u32(0);
                        for _ in 0..4 {
                            let z = self.bitcast_to(elem_ty, cu, self.t_u32);
                            comps.push(DxilLoweredVal::Scalar {
                                spv_id: z,
                                spv_ty: elem_ty,
                            });
                        }
                    }
                    self.body_ops += 1;
                    self.val_map.insert(rid, DxilLoweredVal::Struct(comps));
                }
            }
            DXOP_TEXTURE_LOAD => {
                if let Some(rid) = res_id {
                    let tex_arg = args.get(1).copied().unwrap_or(0);
                    let mip_arg = args.get(2).copied().unwrap_or(0);
                    let ret_elem_ty = self.resret_elem_spv_ty(ret_ty);
                    let mut comps = Vec::with_capacity(4);
                    if let Some((img, _, shape, elem_type, is_uav)) =
                        self.load_image_handle(tex_arg, func_values)
                    {
                        let coord = self.build_tex_coord_int(
                            shape,
                            args.get(3..).unwrap_or(&[]),
                            args.get(6..),
                            func_values,
                        );
                        let (_, img_comp_ty) = self.elem_comp_ty(elem_type);
                        let res_vec4_ty = self.vector_type(img_comp_ty, 4);
                        let res_vec = self.spv.alloc();
                        if is_uav {
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_READ,
                                &[res_vec4_ty, res_vec, img, coord],
                            );
                        } else if matches!(shape, 3 | 8) {
                            let samp = if self.is_undef_val(mip_arg, func_values) {
                                self.const_i32_global(0)
                            } else {
                                self.resolve_val_scalar(mip_arg, func_values, Some(self.t_i32))
                                    .0
                            };
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_FETCH,
                                &[res_vec4_ty, res_vec, img, coord, IMAGE_OPERAND_SAMPLE, samp],
                            );
                        } else {
                            let lod = if self.is_undef_val(mip_arg, func_values) {
                                self.const_i32_global(0)
                            } else {
                                self.resolve_val_scalar(mip_arg, func_values, Some(self.t_i32))
                                    .0
                            };
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_FETCH,
                                &[res_vec4_ty, res_vec, img, coord, IMAGE_OPERAND_LOD, lod],
                            );
                        }
                        self.push_vec4_extract_comps(res_vec, img_comp_ty, ret_elem_ty, &mut comps);
                    } else {
                        let cu = self.const_u32(0);
                        for _ in 0..4 {
                            let z = self.bitcast_to(ret_elem_ty, cu, self.t_u32);
                            comps.push(DxilLoweredVal::Scalar {
                                spv_id: z,
                                spv_ty: ret_elem_ty,
                            });
                        }
                    }
                    self.body_ops += 1;
                    self.val_map.insert(rid, DxilLoweredVal::Struct(comps));
                }
            }
            DXOP_GET_DIMENSIONS => {
                if let Some(rid) = res_id {
                    let handle_arg = args.get(1).copied().unwrap_or(0);
                    let mip_arg = args.get(2).copied().unwrap_or(0);
                    let mut dims_out = [self.const_i32_global(0); 4];
                    if let Some((img, _, shape, _, is_uav)) =
                        self.load_image_handle(handle_arg, func_values)
                    {
                        self.spv.cap(CAP_IMAGE_QUERY);
                        let q_dims = match shape {
                            1 => 1u32,
                            6 | 2 | 3 | 5 => 2u32,
                            _ => 3u32,
                        };
                        let q_ty = self.vector_type(self.t_u32, q_dims);
                        let sz_id = self.spv.alloc();
                        if is_uav || matches!(shape, 3 | 8) {
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_QUERY_SIZE,
                                &[q_ty, sz_id, img],
                            );
                            if matches!(shape, 3 | 8) {
                                // Spec: DXIL GetDimensions returns sampleCount in lane 3 for Texture2DMS/2DMSArray.
                                let samples_u = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_QUERY_SAMPLES,
                                    &[self.t_u32, samples_u, img],
                                );
                                dims_out[3] = self.bitcast_to(self.t_i32, samples_u, self.t_u32);
                            } else {
                                dims_out[3] = self.const_i32_global(1);
                            }
                        } else {
                            let mip = if self.is_undef_val(mip_arg, func_values) {
                                self.const_i32_global(0)
                            } else {
                                self.resolve_val_scalar(mip_arg, func_values, Some(self.t_i32))
                                    .0
                            };
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_QUERY_SIZE_LOD,
                                &[q_ty, sz_id, img, mip],
                            );
                            let lvls_u = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_QUERY_LEVELS,
                                &[self.t_u32, lvls_u, img],
                            );
                            dims_out[3] = self.bitcast_to(self.t_i32, lvls_u, self.t_u32);
                        }
                        if q_dims == 1 {
                            dims_out[0] = self.bitcast_to(self.t_i32, sz_id, self.t_u32);
                        } else {
                            for (i, slot) in dims_out.iter_mut().enumerate().take(q_dims as usize) {
                                let c_u = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[self.t_u32, c_u, sz_id, i as u32],
                                );
                                *slot = self.bitcast_to(self.t_i32, c_u, self.t_u32);
                            }
                        }
                    } else if let Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: false,
                        index_val_id,
                        non_uniform,
                        res_kind,
                        struct_stride_bytes,
                    }) = self.lookup_val(handle_arg, func_values)
                    {
                        if let (Some(buf_var), Some(t_ssbo)) = (self.bindless_buf_var, self.t_ssbo)
                        {
                            let (h_u, _) = self.resolve_val_scalar(
                                index_val_id,
                                func_values,
                                Some(self.t_u32),
                            );
                            let ptr_ssbo = self.ptr_type(SC_STORAGE_BUFFER, t_ssbo);
                            let elem_ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ssbo, elem_ptr, buf_var, h_u],
                            );
                            if non_uniform {
                                self.spv.dec(elem_ptr, DEC_NON_UNIFORM, &[]);
                            }
                            let word_cnt = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ARRAY_LENGTH,
                                &[self.t_u32, word_cnt, elem_ptr, 0],
                            );
                            let is_raw = struct_stride_bytes == 0;
                            if is_raw {
                                let c4 = self.const_u32(4);
                                let bytes = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_MUL,
                                    &[self.t_u32, bytes, word_cnt, c4],
                                );
                                dims_out[0] = self.bitcast_to(self.t_i32, bytes, self.t_u32);
                            } else {
                                let stride_words = (struct_stride_bytes / 4).max(1);
                                let cnt_u = if stride_words > 1 {
                                    let sw = self.const_u32(stride_words);
                                    let q = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_U_DIV,
                                        &[self.t_u32, q, word_cnt, sw],
                                    );
                                    q
                                } else {
                                    word_cnt
                                };
                                dims_out[0] = self.bitcast_to(self.t_i32, cnt_u, self.t_u32);
                                if res_kind == BindlessHeapResKind::Buffer {
                                    dims_out[1] =
                                        self.const_i32_global(stride_words.saturating_mul(4));
                                }
                            }
                        }
                    } else if let Some(DxilLoweredVal::Handle { class, space, reg }) =
                        self.lookup_val(handle_arg, func_values)
                    {
                        let info = if class == DxilResClass::Uav {
                            self.uav_buf_vars.get(&(space, reg)).copied()
                        } else {
                            self.srv_buf_vars.get(&(space, reg)).copied()
                        };
                        if let Some((buf_var, stride_words, shape)) = info {
                            let shape = shape.unwrap_or(11);
                            let word_cnt = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ARRAY_LENGTH,
                                &[self.t_u32, word_cnt, buf_var, 0],
                            );
                            if shape == 11 {
                                let c4 = self.const_u32(4);
                                let bytes = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_MUL,
                                    &[self.t_u32, bytes, word_cnt, c4],
                                );
                                dims_out[0] = self.bitcast_to(self.t_i32, bytes, self.t_u32);
                            } else {
                                let cnt_u = if stride_words > 1 {
                                    let sw = self.const_u32(stride_words);
                                    let q = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_U_DIV,
                                        &[self.t_u32, q, word_cnt, sw],
                                    );
                                    q
                                } else {
                                    word_cnt
                                };
                                dims_out[0] = self.bitcast_to(self.t_i32, cnt_u, self.t_u32);
                                if shape == 12 {
                                    dims_out[1] =
                                        self.const_i32_global(stride_words.saturating_mul(4));
                                }
                            }
                        }
                    }
                    let comps = dims_out
                        .into_iter()
                        .map(|spv_id| DxilLoweredVal::Scalar {
                            spv_id,
                            spv_ty: self.t_i32,
                        })
                        .collect();
                    self.body_ops += 1;
                    self.val_map.insert(rid, DxilLoweredVal::Struct(comps));
                }
            }
            DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION => {
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "texture2DMSGetSamplePosition requires 3 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let tex_arg = args[1];
                let sample_arg = args[2];
                let (img, _, shape, _, _) = self
                    .load_image_handle(tex_arg, func_values)
                    .ok_or_else(|| {
                        AlError::parse(
                            "shader::dxil",
                            "texture2DMSGetSamplePosition: unresolved MSAA texture handle",
                        )
                    })?;
                if !matches!(shape, 3 | 8) {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "texture2DMSGetSamplePosition: expected Texture2DMS/2DMSArray shape (3/8), got {shape}"
                        ),
                    ));
                }
                self.spv.cap(CAP_IMAGE_QUERY);
                let sample_count_u = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_IMAGE_QUERY_SAMPLES,
                    &[self.t_u32, sample_count_u, img],
                );
                let (sample_idx_u, _) =
                    self.resolve_val_scalar(sample_arg, func_values, Some(self.t_u32));
                let (px, py) = self.emit_standard_msaa_sample_pos(sample_count_u, sample_idx_u);
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Struct(vec![
                            DxilLoweredVal::Scalar {
                                spv_id: px,
                                spv_ty: self.t_f32,
                            },
                            DxilLoweredVal::Scalar {
                                spv_id: py,
                                spv_ty: self.t_f32,
                            },
                        ]),
                    );
                }
            }
            DXOP_RENDER_TARGET_GET_SAMPLE_POSITION => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "renderTargetGetSamplePosition requires 2 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rt_sc = self.get_or_alloc_rt_sample_count_spec_const();
                let (sample_idx_u, _) =
                    self.resolve_val_scalar(args[1], func_values, Some(self.t_u32));
                let (px, py) = self.emit_standard_msaa_sample_pos(rt_sc, sample_idx_u);
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Struct(vec![
                            DxilLoweredVal::Scalar {
                                spv_id: px,
                                spv_ty: self.t_f32,
                            },
                            DxilLoweredVal::Scalar {
                                spv_id: py,
                                spv_ty: self.t_f32,
                            },
                        ]),
                    );
                }
            }
            DXOP_RENDER_TARGET_GET_SAMPLE_COUNT => {
                if let Some(rid) = res_id {
                    let rt_sc = self.get_or_alloc_rt_sample_count_spec_const();
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, rt_sc, self.t_u32);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_CALCULATE_LOD => {
                if args.len() < 7 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("calculateLOD requires 7 args (got {})", args.len()),
                    ));
                }
                let (img, img_nu, shape, elem_type, _) = self
                    .load_image_handle(args[1], func_values)
                    .ok_or_else(|| {
                        AlError::parse("shader::dxil", "calculateLOD: unresolved texture handle")
                    })?;
                let (smp, smp_nu) =
                    self.load_sampler_handle(args[2], func_values)
                        .ok_or_else(|| {
                            AlError::parse(
                                "shader::dxil",
                                "calculateLOD: unresolved sampler handle",
                            )
                        })?;
                self.spv.cap(CAP_IMAGE_QUERY);
                // Spec: OpImageQueryLod takes non-array coordinate components (1D/1DArray=1, 2D/2DArray=2, 3D/Cube/CubeArray=3).
                let coord_dims = match shape {
                    1 | 6 => 1usize,
                    2 | 7 => 2usize,
                    _ => 3usize,
                };
                let uv = self.build_tex_float_vec(coord_dims, &args[3..6], func_values);
                let t_img = self.get_image_type(elem_type, shape, false, 0);
                let t_sampled_img = self.get_sampled_image_type(t_img);
                let si = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_SAMPLED_IMAGE,
                    &[t_sampled_img, si, img, smp],
                );
                if img_nu || smp_nu {
                    self.spv.dec(si, DEC_NON_UNIFORM, &[]);
                }
                let lod2 = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_IMAGE_QUERY_LOD,
                    &[self.t_v2f32, lod2, si, uv],
                );
                let out_f32 = if let Some(clamped_c) = self.resolve_const_u32(args[6], func_values)
                {
                    let comp_idx = if clamped_c != 0 { 0 } else { 1 };
                    let sc = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.t_f32, sc, lod2, comp_idx],
                    );
                    sc
                } else {
                    let (clamped_b, _) =
                        self.resolve_val_scalar(args[6], func_values, Some(self.t_bool));
                    let clamped_v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.t_f32, clamped_v, lod2, 0],
                    );
                    let unclamped_v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.t_f32, unclamped_v, lod2, 1],
                    );
                    let sel = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_SELECT,
                        &[self.t_f32, sel, clamped_b, clamped_v, unclamped_v],
                    );
                    sel
                };
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, out_f32, self.t_f32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_ATOMIC_CMP_XCHG => {
                if args.len() < 7 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("atomicCompareExchange requires 7 args (got {})", args.len()),
                    ));
                }
                let handle_val = args[1];
                let cmp_val_arg = args[5];
                let new_val_arg = args[6];
                let scope = self.const_u32(SCOPE_DEVICE);
                let sem = self.const_u32(0);
                // Spec: OpAtomicCompareExchange operand order is (pointer, scope, equalSem, unequalSem, value, comparator).
                let res_pair: Option<(u32, u32)> = match self.lookup_val(handle_val, func_values) {
                    Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: false,
                        index_val_id,
                        non_uniform,
                        struct_stride_bytes,
                        ..
                    }) => {
                        let buf_var = self.bindless_buf_var.ok_or_else(|| {
                            AlError::parse(
                                "shader::dxil",
                                "atomicCompareExchange: missing bindless buffer heap",
                            )
                        })?;
                        let is_raw = struct_stride_bytes == 0;
                        let stride_words = (struct_stride_bytes / 4).max(1);
                        let (c0_u, _) =
                            self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
                        let (c1_u, _) =
                            self.resolve_val_scalar(args[3], func_values, Some(self.t_u32));
                        let word_idx = self.buffer_base_word_idx(is_raw, stride_words, c0_u, c1_u);
                        let (h_u, _) =
                            self.resolve_val_scalar(index_val_id, func_values, Some(self.t_u32));
                        let c0 = self.const_u32(0);
                        let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                        let ptr = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_u32, ptr, buf_var, h_u, c0, word_idx],
                        );
                        if non_uniform {
                            self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                        }
                        let (cmp_v, _) =
                            self.resolve_val_scalar(cmp_val_arg, func_values, Some(self.t_u32));
                        let (new_v, _) =
                            self.resolve_val_scalar(new_val_arg, func_values, Some(self.t_u32));
                        let out = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ATOMIC_COMPARE_EXCHANGE,
                            &[self.t_u32, out, ptr, scope, sem, sem, new_v, cmp_v],
                        );
                        Some((out, self.t_u32))
                    }
                    Some(DxilLoweredVal::Handle {
                        class: DxilResClass::Uav,
                        space,
                        reg,
                    }) => {
                        if let Some(&(buf_var, stride_words, shape)) =
                            self.uav_buf_vars.get(&(space, reg))
                        {
                            let (c0_u, _) =
                                self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
                            let (c1_u, _) =
                                self.resolve_val_scalar(args[3], func_values, Some(self.t_u32));
                            let shape = shape.unwrap_or(11);
                            let word_idx = if shape == 10 {
                                c0_u
                            } else {
                                self.buffer_base_word_idx(shape == 11, stride_words, c0_u, c1_u)
                            };
                            let c0 = self.const_u32(0);
                            let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                            let ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_u32, ptr, buf_var, c0, word_idx],
                            );
                            let (cmp_v, _) =
                                self.resolve_val_scalar(cmp_val_arg, func_values, Some(self.t_u32));
                            let (new_v, _) =
                                self.resolve_val_scalar(new_val_arg, func_values, Some(self.t_u32));
                            let out = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ATOMIC_COMPARE_EXCHANGE,
                                &[self.t_u32, out, ptr, scope, sem, sem, new_v, cmp_v],
                            );
                            Some((out, self.t_u32))
                        } else if let Some(&(img_var, shape, elem_type, _)) =
                            self.uav_img_vars.get(&(space, reg))
                        {
                            let (_, img_comp_ty) = self.elem_comp_ty(elem_type);
                            let ptr_ty = self.ptr_type(SC_IMAGE, img_comp_ty);
                            let coord =
                                self.build_tex_coord_int(shape, &args[2..5], None, func_values);
                            let samp = self.const_u32(0);
                            let t_ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_TEXEL_POINTER,
                                &[ptr_ty, t_ptr, img_var, coord, samp],
                            );
                            let (cmp_v, _) = self.resolve_val_scalar(
                                cmp_val_arg,
                                func_values,
                                Some(img_comp_ty),
                            );
                            let (new_v, _) = self.resolve_val_scalar(
                                new_val_arg,
                                func_values,
                                Some(img_comp_ty),
                            );
                            let out = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ATOMIC_COMPARE_EXCHANGE,
                                &[img_comp_ty, out, t_ptr, scope, sem, sem, new_v, cmp_v],
                            );
                            Some((out, img_comp_ty))
                        } else {
                            return Err(AlError::parse(
                                "shader::dxil",
                                format!("atomicCompareExchange: missing UAV binding space {space} u{reg}"),
                            ));
                        }
                    }
                    _ => {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "atomicCompareExchange: unresolved UAV handle",
                        ));
                    }
                };
                self.body_ops += 1;
                if let (Some(rid), Some((id, id_ty))) = (res_id, res_pair) {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, id, id_ty);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_ATOMIC_BINOP => {
                let handle_val = args.get(1).copied().unwrap_or(0);
                let atomic_op = args
                    .get(2)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0);
                let spv_atomic = match atomic_op {
                    0 => OP_ATOMIC_I_ADD,
                    1 => OP_ATOMIC_AND,
                    2 => OP_ATOMIC_OR,
                    3 => OP_ATOMIC_XOR,
                    4 => OP_ATOMIC_S_MIN,
                    5 => OP_ATOMIC_S_MAX,
                    6 => OP_ATOMIC_U_MIN,
                    7 => OP_ATOMIC_U_MAX,
                    _ => OP_ATOMIC_EXCHANGE,
                };
                let scope = self.const_u32(SCOPE_DEVICE);
                let sem = self.const_u32(0);
                let new_val_arg = args.get(6).copied().unwrap_or(0);
                let mut res_pair: Option<(u32, u32)> = None;
                match self.lookup_val(handle_val, func_values) {
                    Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: false,
                        index_val_id,
                        non_uniform,
                        struct_stride_bytes,
                        ..
                    }) => {
                        if let Some(buf_var) = self.bindless_buf_var {
                            let is_raw = struct_stride_bytes == 0;
                            let stride_words = (struct_stride_bytes / 4).max(1);
                            let (c0_u, _) = self.resolve_val_scalar(
                                args.get(3).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            );
                            let (c1_u, _) = self.resolve_val_scalar(
                                args.get(4).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            );
                            let word_idx =
                                self.buffer_base_word_idx(is_raw, stride_words, c0_u, c1_u);
                            let (h_u, _) = self.resolve_val_scalar(
                                index_val_id,
                                func_values,
                                Some(self.t_u32),
                            );
                            let c0 = self.const_u32(0);
                            let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                            let ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_u32, ptr, buf_var, h_u, c0, word_idx],
                            );
                            if non_uniform {
                                self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                            }
                            let (nv, _) =
                                self.resolve_val_scalar(new_val_arg, func_values, Some(self.t_u32));
                            let out = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                spv_atomic,
                                &[self.t_u32, out, ptr, scope, sem, nv],
                            );
                            res_pair = Some((out, self.t_u32));
                        }
                    }
                    Some(DxilLoweredVal::Handle {
                        class: DxilResClass::Uav,
                        space,
                        reg,
                    }) => {
                        if let Some(&(buf_var, stride_words, shape)) =
                            self.uav_buf_vars.get(&(space, reg))
                        {
                            let (c0_u, _) = self.resolve_val_scalar(
                                args.get(3).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            );
                            let (c1_u, _) = self.resolve_val_scalar(
                                args.get(4).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            );
                            let shape = shape.unwrap_or(11);
                            let word_idx = if shape == 10 {
                                c0_u
                            } else {
                                self.buffer_base_word_idx(shape == 11, stride_words, c0_u, c1_u)
                            };
                            let c0 = self.const_u32(0);
                            let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                            let ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_u32, ptr, buf_var, c0, word_idx],
                            );
                            let (nv, _) =
                                self.resolve_val_scalar(new_val_arg, func_values, Some(self.t_u32));
                            let out = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                spv_atomic,
                                &[self.t_u32, out, ptr, scope, sem, nv],
                            );
                            res_pair = Some((out, self.t_u32));
                        } else if let Some(&(img_var, shape, elem_type, _)) =
                            self.uav_img_vars.get(&(space, reg))
                        {
                            let (_, img_comp_ty) = self.elem_comp_ty(elem_type);
                            let ptr_ty = self.ptr_type(SC_IMAGE, img_comp_ty);
                            let coord = self.build_tex_coord_int(
                                shape,
                                args.get(3..).unwrap_or(&[]),
                                None,
                                func_values,
                            );
                            let samp = self.const_u32(0);
                            let t_ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_TEXEL_POINTER,
                                &[ptr_ty, t_ptr, img_var, coord, samp],
                            );
                            let (nv, _) = self.resolve_val_scalar(
                                new_val_arg,
                                func_values,
                                Some(img_comp_ty),
                            );
                            let out = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                spv_atomic,
                                &[img_comp_ty, out, t_ptr, scope, sem, nv],
                            );
                            res_pair = Some((out, img_comp_ty));
                        }
                    }
                    _ => {}
                }
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = match res_pair {
                        Some((id, id_ty)) => self.bitcast_to(spv_ty, id, id_ty),
                        None => {
                            let cu = self.const_u32(0);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    };
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_COVERAGE => {
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let mask_u32 = if let Some(var_id) = self.in_sample_mask {
                        let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
                        let c0 = self.const_u32(0);
                        let ptr = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_in_u32, ptr, var_id, c0],
                        );
                        let loaded = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, loaded, ptr]);
                        loaded
                    } else {
                        self.const_u32(1)
                    };
                    let out = self.bitcast_to(spv_ty, mask_u32, self.t_u32);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_LEGACY_F32_TO_F16 => {
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (fv, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_f32),
                    );
                    let f0 = self.const_f32(0.0);
                    let vec2 = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[self.t_v2f32, vec2, fv, f0],
                    );
                    let packed = self.glsl_ext(self.t_u32, GLSL_PACK_HALF_2X16, &[vec2]);
                    let mask16 = self.const_u32(0xFFFF);
                    let masked = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BITWISE_AND,
                        &[self.t_u32, masked, packed, mask16],
                    );
                    let out = self.bitcast_to(spv_ty, masked, self.t_u32);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_LEGACY_F16_TO_F32 => {
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (uv, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let vec2 = self.glsl_ext(self.t_v2f32, GLSL_UNPACK_HALF_2X16, &[uv]);
                    let f32_out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.t_f32, f32_out, vec2, 0],
                    );
                    let out = self.bitcast_to(spv_ty, f32_out, self.t_f32);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_VIEW_ID => {
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let z = self.const_i32_global(0);
                    let out = self.bitcast_to(spv_ty, z, self.t_i32);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_THREAD_ID | DXOP_GROUP_ID | DXOP_THREAD_ID_IN_GROUP => {
                if let Some(rid) = res_id {
                    let comp = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(2);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let builtin_var = match opcode {
                        DXOP_THREAD_ID => self.in_global_id,
                        DXOP_GROUP_ID => self.in_group_id,
                        _ => self.in_local_id,
                    };
                    let val = if let Some(var_id) = builtin_var {
                        let v3 = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_v3u32, v3, var_id]);
                        let sc = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_EXTRACT,
                            &[self.t_u32, sc, v3, comp],
                        );
                        self.bitcast_to(spv_ty, sc, self.t_u32)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_FLATTENED_THREAD_ID_IN_GROUP => {
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let val = if let Some(var_id) = self.in_local_index {
                        let u = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                        self.bitcast_to(spv_ty, u, self.t_u32)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_BUFFER_LOAD | DXOP_RAW_BUFFER_LOAD => {
                if let Some(rid) = res_id {
                    let handle_val = args.get(1).copied().unwrap_or(0);
                    let elem_spv_ty = match self.module.types.get(ret_ty) {
                        Some(LlvmType::Struct { fields, .. }) => fields
                            .first()
                            .map_or(self.t_f32, |&ft| self.llvm_ty_to_spv(ft)),
                        _ => self.t_f32,
                    };
                    let (idx, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (off, _) = self.resolve_val_scalar(
                        args.get(3).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let target = match self.lookup_val(handle_val, func_values) {
                        Some(DxilLoweredVal::BindlessHandle {
                            is_sampler_heap: false,
                            index_val_id,
                            non_uniform,
                            struct_stride_bytes,
                            ..
                        }) => self.bindless_buf_var.map(|bv| {
                            let is_raw = struct_stride_bytes == 0 && opcode == DXOP_RAW_BUFFER_LOAD;
                            let sw = (struct_stride_bytes / 4).max(1);
                            (bv, sw, is_raw, Some((index_val_id, non_uniform)))
                        }),
                        Some(DxilLoweredVal::Handle { class, space, reg }) => {
                            let info = if class == DxilResClass::Uav {
                                self.uav_buf_vars.get(&(space, reg)).copied()
                            } else {
                                self.srv_buf_vars.get(&(space, reg)).copied()
                            };
                            info.map(|(v, sw, shape)| {
                                (v, sw, Self::buffer_uses_byte_address(shape, opcode), None)
                            })
                        }
                        _ => None,
                    };
                    let load_mask = if opcode == DXOP_RAW_BUFFER_LOAD {
                        args.get(4)
                            .and_then(|&a| self.resolve_const_u32(a, func_values))
                            .unwrap_or(0xF)
                    } else {
                        0xF
                    };
                    let mut comps = Vec::with_capacity(4);
                    if let Some((buf_var, stride_words, is_raw, bindless_idx)) = target {
                        let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                        let c0 = self.const_u32(0);
                        let base_word = self.buffer_base_word_idx(is_raw, stride_words, idx, off);
                        let heap_idx = bindless_idx.map(|(id, nu)| {
                            (
                                self.resolve_val_scalar(id, func_values, Some(self.t_u32)).0,
                                nu,
                            )
                        });
                        for c in 0..4u32 {
                            if (load_mask & (1u32 << c)) == 0 {
                                let cu = self.const_u32(0);
                                let sc = self.bitcast_to(elem_spv_ty, cu, self.t_u32);
                                comps.push(DxilLoweredVal::Scalar {
                                    spv_id: sc,
                                    spv_ty: elem_spv_ty,
                                });
                                continue;
                            }
                            let cc = self.const_u32(c);
                            let word_idx = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_I_ADD,
                                &[self.t_u32, word_idx, base_word, cc],
                            );
                            let ptr = self.spv.alloc();
                            if let Some((h_u, non_uniform)) = heap_idx {
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_u32, ptr, buf_var, h_u, c0, word_idx],
                                );
                                if non_uniform {
                                    self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                                }
                            } else {
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_u32, ptr, buf_var, c0, word_idx],
                                );
                            }
                            let raw_u = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_u32, raw_u, ptr],
                            );
                            let sc = self.bitcast_to(elem_spv_ty, raw_u, self.t_u32);
                            comps.push(DxilLoweredVal::Scalar {
                                spv_id: sc,
                                spv_ty: elem_spv_ty,
                            });
                        }
                    } else {
                        for _ in 0..4 {
                            let cu = self.const_u32(0);
                            let sc = self.bitcast_to(elem_spv_ty, cu, self.t_u32);
                            comps.push(DxilLoweredVal::Scalar {
                                spv_id: sc,
                                spv_ty: elem_spv_ty,
                            });
                        }
                    }
                    self.body_ops += 1;
                    self.val_map.insert(rid, DxilLoweredVal::Struct(comps));
                }
            }
            DXOP_BUFFER_STORE | DXOP_RAW_BUFFER_STORE => {
                let handle_val = args.get(1).copied().unwrap_or(0);
                let target = match self.lookup_val(handle_val, func_values) {
                    Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: false,
                        index_val_id,
                        non_uniform,
                        struct_stride_bytes,
                        ..
                    }) => self.bindless_buf_var.map(|bv| {
                        let is_raw = struct_stride_bytes == 0 && opcode == DXOP_RAW_BUFFER_STORE;
                        let sw = (struct_stride_bytes / 4).max(1);
                        (bv, sw, is_raw, Some((index_val_id, non_uniform)))
                    }),
                    Some(DxilLoweredVal::Handle { space, reg, .. }) => self
                        .uav_buf_vars
                        .get(&(space, reg))
                        .copied()
                        .map(|(v, sw, shape)| {
                            (v, sw, Self::buffer_uses_byte_address(shape, opcode), None)
                        }),
                    _ => None,
                };
                if let Some((buf_var, stride_words, is_raw, bindless_idx)) = target {
                    let (idx, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (off, _) = self.resolve_val_scalar(
                        args.get(3).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let mask = args
                        .get(8)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0xF);
                    let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                    let c0 = self.const_u32(0);
                    let base_word = self.buffer_base_word_idx(is_raw, stride_words, idx, off);
                    let heap_idx = bindless_idx.map(|(id, nu)| {
                        (
                            self.resolve_val_scalar(id, func_values, Some(self.t_u32)).0,
                            nu,
                        )
                    });
                    for c in 0..4u32 {
                        if (mask & (1 << c)) == 0 {
                            continue;
                        }
                        let (val_u, _) = self.resolve_val_scalar(
                            args.get(4 + c as usize).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        let cc = self.const_u32(c);
                        let word_idx = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_I_ADD,
                            &[self.t_u32, word_idx, base_word, cc],
                        );
                        let ptr = self.spv.alloc();
                        if let Some((h_u, non_uniform)) = heap_idx {
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_u32, ptr, buf_var, h_u, c0, word_idx],
                            );
                            if non_uniform {
                                self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                            }
                        } else {
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_u32, ptr, buf_var, c0, word_idx],
                            );
                        }
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ptr, val_u]);
                    }
                    self.body_ops += 1;
                }
            }
            DXOP_BUFFER_UPDATE_COUNTER => {
                let (handle, increment) = decode_counter_update(args, func_values)?;
                let Some(DxilLoweredVal::Handle {
                    class: DxilResClass::Uav,
                    space,
                    reg,
                }) = self.lookup_val(handle, func_values)
                else {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "unresolved UAV counter handle",
                    ));
                };
                let &counter_var = self
                    .uav_counter_vars
                    .get(&(space, reg))
                    .ok_or_else(|| AlError::parse("shader::dxil", "missing UAV counter binding"))?;
                let delta = self.const_u32(increment);
                let scope = self.const_u32(SCOPE_DEVICE);
                let sem = self.const_u32(0);
                let c0 = self.const_u32(0);
                let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                let ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_u32, ptr, counter_var, c0, c0],
                );
                let old = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ATOMIC_I_ADD,
                    &[self.t_u32, old, ptr, scope, sem, delta],
                );
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/sm5-object-rwstructuredbuffer-decrementcounter
                    let out_u = if increment == u32::MAX {
                        let c1 = self.const_u32(1);
                        let post = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_I_SUB,
                            &[self.t_u32, post, old, c1],
                        );
                        post
                    } else {
                        old
                    };
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, out_u, self.t_u32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_IS_FIRST_LANE => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let elect = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_ELECT,
                        &[self.t_bool, elect, scope],
                    );
                    let out = self.bitcast_to(spv_ty, elect, self.t_bool);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_GET_LANE_INDEX => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let loaded = if let Some(var_id) = self.in_subgroup_local_id {
                        let u = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                        self.bitcast_to(spv_ty, u, self.t_u32)
                    } else {
                        let z = self.const_u32(0);
                        self.bitcast_to(spv_ty, z, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: loaded,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_GET_LANE_COUNT => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let loaded = if let Some(var_id) = self.in_subgroup_size {
                        let u = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                        self.bitcast_to(spv_ty, u, self.t_u32)
                    } else {
                        let z = self.const_u32(32);
                        self.bitcast_to(spv_ty, z, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: loaded,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_ANY_TRUE | DXOP_WAVE_ALL_TRUE => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_VOTE);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (cond, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_bool),
                    );
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let spv_op = if opcode == DXOP_WAVE_ANY_TRUE {
                        OP_GROUP_NON_UNIFORM_ANY
                    } else {
                        OP_GROUP_NON_UNIFORM_ALL
                    };
                    let vote = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        spv_op,
                        &[self.t_bool, vote, scope, cond],
                    );
                    let out = self.bitcast_to(spv_ty, vote, self.t_bool);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_ACTIVE_ALL_EQUAL => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("waveActiveAllEqual requires 2 args (got {})", args.len()),
                    ));
                }
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_VOTE);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let val_ty = func_values
                        .get(args[1])
                        .map(|v| self.llvm_ty_to_spv(v.ty))
                        .unwrap_or(self.t_i32);
                    let (val, _) = self.resolve_val_scalar(args[1], func_values, Some(val_ty));
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let eq = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_ALL_EQUAL,
                        &[self.t_bool, eq, scope, val],
                    );
                    let out = self.bitcast_to(spv_ty, eq, self.t_bool);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_ACTIVE_BALLOT => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                    let (cond, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_bool),
                    );
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let ballot = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[self.t_v4u32, ballot, scope, cond],
                    );
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: ballot,
                            spv_ty: self.t_v4u32,
                        },
                    );
                }
            }
            DXOP_WAVE_READ_LANE_AT => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(spv_ty),
                    );
                    let (lane, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_SHUFFLE,
                        &[spv_ty, out, scope, expr, lane],
                    );
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_READ_LANE_FIRST => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(spv_ty),
                    );
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                        &[spv_ty, out, scope, expr],
                    );
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_ACTIVE_OP => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(spv_ty),
                    );
                    let op_kind = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    let is_unsigned = args
                        .get(3)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .is_some_and(|v| v != 0);
                    let is_float = spv_ty == self.t_f32
                        || spv_ty == self.t_v2f32
                        || spv_ty == self.t_v3f32
                        || spv_ty == self.t_v4f32;
                    let (emit_ty, emit_expr, spv_op) = match (op_kind, is_float, is_unsigned) {
                        (0, true, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_F_ADD),
                        (0, false, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_I_ADD),
                        (1, true, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_F_MUL),
                        (1, false, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_I_MUL),
                        (2, true, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_F_MIN),
                        (2, false, true) => {
                            let target_ty = if spv_ty == self.t_i32 {
                                self.t_u32
                            } else {
                                spv_ty
                            };
                            let e = self.bitcast_to(target_ty, expr, spv_ty);
                            (target_ty, e, OP_GROUP_NON_UNIFORM_U_MIN)
                        }
                        (2, false, false) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_S_MIN),
                        (3, true, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_F_MAX),
                        (3, false, true) => {
                            let target_ty = if spv_ty == self.t_i32 {
                                self.t_u32
                            } else {
                                spv_ty
                            };
                            let e = self.bitcast_to(target_ty, expr, spv_ty);
                            (target_ty, e, OP_GROUP_NON_UNIFORM_U_MAX)
                        }
                        (3, false, false) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_S_MAX),
                        (4, false, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_BITWISE_AND),
                        (5, false, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_BITWISE_OR),
                        (6, false, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_BITWISE_XOR),
                        (_, true, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_F_ADD),
                        (_, false, _) => (spv_ty, expr, OP_GROUP_NON_UNIFORM_I_ADD),
                    };
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let raw_out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        spv_op,
                        &[emit_ty, raw_out, scope, GROUP_OP_REDUCE, emit_expr],
                    );
                    let out = self.bitcast_to(spv_ty, raw_out, emit_ty);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_ACTIVE_BIT => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(spv_ty),
                    );
                    let bit_op = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    let spv_op = match bit_op {
                        1 => OP_GROUP_NON_UNIFORM_BITWISE_OR,
                        2 => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                        _ => OP_GROUP_NON_UNIFORM_BITWISE_AND,
                    };
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        spv_op,
                        &[spv_ty, out, scope, GROUP_OP_REDUCE, expr],
                    );
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_PREFIX_OP => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(spv_ty),
                    );
                    let op_kind = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    let is_float = matches!(
                        spv_ty,
                        t if t == self.t_f32 || t == self.t_v2f32 || t == self.t_v3f32 || t == self.t_v4f32
                    );
                    let spv_op = match (op_kind, is_float) {
                        (1, true) => OP_GROUP_NON_UNIFORM_F_MUL,
                        (1, false) => OP_GROUP_NON_UNIFORM_I_MUL,
                        (_, true) => OP_GROUP_NON_UNIFORM_F_ADD,
                        (_, false) => OP_GROUP_NON_UNIFORM_I_ADD,
                    };
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        spv_op,
                        &[spv_ty, out, scope, GROUP_OP_EXCLUSIVE_SCAN, expr],
                    );
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_WAVE_ALL_BIT_COUNT | DXOP_WAVE_PREFIX_BIT_COUNT => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (pred, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_bool),
                    );
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let ballot = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[self.t_v4u32, ballot, scope, pred],
                    );
                    let group_op = if opcode == DXOP_WAVE_PREFIX_BIT_COUNT {
                        GROUP_OP_EXCLUSIVE_SCAN
                    } else {
                        GROUP_OP_REDUCE
                    };
                    let cnt = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                        &[self.t_u32, cnt, scope, group_op, ballot],
                    );
                    let out = self.bitcast_to(spv_ty, cnt, self.t_u32);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_QUAD_READ_LANE_AT => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_QUAD);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (val, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(spv_ty),
                    );
                    let (quad_lane, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        &[spv_ty, out, scope, val, quad_lane],
                    );
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_QUAD_OP => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_QUAD);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (val, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(spv_ty),
                    );
                    // DXIL QuadOp dir: 0=ReadAcrossX (Horizontal), 1=ReadAcrossY (Vertical), 2=ReadAcrossDiagonal.
                    let dir_val = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(2);
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let dir_id = self.const_u32(dir_val);
                    let out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[spv_ty, out, scope, val, dir_id],
                    );
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_BARRIER => {
                let scope = self.const_u32(SCOPE_WORKGROUP);
                let sem = self.const_u32(SEMANTICS_ACQUIRE_RELEASE_WORKGROUP);
                SpvEmitter::inst(&mut self.spv.body, OP_CONTROL_BARRIER, &[scope, scope, sem]);
                self.body_ops += 1;
            }
            DXOP_EMIT_STREAM => {
                self.flush_output_shadows();
                SpvEmitter::inst(&mut self.spv.body, OP_EMIT_VERTEX, &[]);
                self.body_ops += 1;
            }
            DXOP_CUT_STREAM => {
                SpvEmitter::inst(&mut self.spv.body, OP_END_PRIMITIVE, &[]);
                self.body_ops += 1;
            }
            DXOP_EMIT_THEN_CUT_STREAM => {
                self.flush_output_shadows();
                SpvEmitter::inst(&mut self.spv.body, OP_EMIT_VERTEX, &[]);
                SpvEmitter::inst(&mut self.spv.body, OP_END_PRIMITIVE, &[]);
                self.body_ops += 1;
            }
            DXOP_DISCARD => {
                let (cond, _) = self.resolve_val_scalar(
                    args.get(1).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_bool),
                );
                let kill_lbl = self.spv.alloc();
                let cont_lbl = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[cont_lbl, 0]);
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_BRANCH_CONDITIONAL,
                    &[cond, kill_lbl, cont_lbl],
                );
                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[kill_lbl]);
                SpvEmitter::inst(&mut self.spv.body, OP_KILL, &[]);
                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[cont_lbl]);
                self.body_ops += 1;
            }
            DXOP_TEXTURE_STORE => {
                let handle_val = args.get(1).copied().unwrap_or(0);
                if let Some(DxilLoweredVal::Handle { space, reg, .. }) =
                    self.lookup_val(handle_val, func_values)
                {
                    if let Some(&(img_var, shape, elem_type, t_simg)) =
                        self.uav_img_vars.get(&(space, reg))
                    {
                        let coord = self.build_tex_coord_int(
                            shape,
                            args.get(2..).unwrap_or(&[]),
                            None,
                            func_values,
                        );
                        let (_, img_comp_ty) = self.elem_comp_ty(elem_type);
                        let vec4_ty = self.vector_type(img_comp_ty, 4);
                        let mut ch = [0u32; 4];
                        for (i, slot) in ch.iter_mut().enumerate() {
                            *slot = self
                                .resolve_val_scalar(
                                    args.get(5 + i).copied().unwrap_or(0),
                                    func_values,
                                    Some(img_comp_ty),
                                )
                                .0;
                        }
                        let texel = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[vec4_ty, texel, ch[0], ch[1], ch[2], ch[3]],
                        );
                        let img = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[t_simg, img, img_var]);
                        SpvEmitter::inst(&mut self.spv.body, OP_IMAGE_WRITE, &[img, coord, texel]);
                        self.body_ops += 1;
                    }
                }
            }
            DXOP_DISPATCH_RAYS_INDEX
            | DXOP_DISPATCH_RAYS_DIMENSIONS
            | DXOP_WORLD_RAY_ORIGIN
            | DXOP_WORLD_RAY_DIRECTION
            | DXOP_OBJECT_RAY_ORIGIN
            | DXOP_OBJECT_RAY_DIRECTION => {
                if let Some(rid) = res_id {
                    let comp = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(2);
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let (vec_var, vec_ty, comp_ty) = match opcode {
                        DXOP_DISPATCH_RAYS_INDEX => (self.in_launch_id, self.t_v3u32, self.t_u32),
                        DXOP_DISPATCH_RAYS_DIMENSIONS => {
                            (self.in_launch_size, self.t_v3u32, self.t_u32)
                        }
                        DXOP_WORLD_RAY_ORIGIN => {
                            (self.in_world_ray_origin, self.t_v3f32, self.t_f32)
                        }
                        DXOP_WORLD_RAY_DIRECTION => {
                            (self.in_world_ray_direction, self.t_v3f32, self.t_f32)
                        }
                        DXOP_OBJECT_RAY_ORIGIN => {
                            (self.in_object_ray_origin, self.t_v3f32, self.t_f32)
                        }
                        _ => (self.in_object_ray_direction, self.t_v3f32, self.t_f32),
                    };
                    let val = if let Some(var_id) = vec_var {
                        let v3 = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[vec_ty, v3, var_id]);
                        let sc = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_EXTRACT,
                            &[comp_ty, sc, v3, comp],
                        );
                        self.bitcast_to(spv_ty, sc, comp_ty)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_OBJECT_TO_WORLD | DXOP_WORLD_TO_OBJECT => {
                if let Some(rid) = res_id {
                    let (row_id, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (col_id, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let mat_var = if opcode == DXOP_OBJECT_TO_WORLD {
                        self.in_object_to_world
                    } else {
                        self.in_world_to_object
                    };
                    let val = if let Some(var_id) = mat_var {
                        let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                        let elem_ptr = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_in_f32, elem_ptr, var_id, col_id, row_id],
                        );
                        let f = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, elem_ptr]);
                        self.bitcast_to(spv_ty, f, self.t_f32)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_TMIN | DXOP_RAY_TCURRENT => {
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let var_opt = if opcode == DXOP_RAY_TMIN {
                        self.in_ray_tmin
                    } else {
                        self.in_ray_tmax
                    };
                    let val = if let Some(var_id) = var_opt {
                        let f = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, var_id]);
                        self.bitcast_to(spv_ty, f, self.t_f32)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_PRIMITIVE_INDEX | DXOP_RAY_FLAGS | DXOP_HIT_KIND | DXOP_INSTANCE_ID => {
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let var_opt = match opcode {
                        DXOP_PRIMITIVE_INDEX => self.in_primitive_id,
                        DXOP_RAY_FLAGS => self.in_ray_flags,
                        DXOP_HIT_KIND => self.in_hit_kind,
                        _ => self.in_instance_id_custom,
                    };
                    let val = if let Some(var_id) = var_opt {
                        let u = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                        self.bitcast_to(spv_ty, u, self.t_u32)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_REPORT_HIT => {
                let (t_hit, _) = self.resolve_val_scalar(
                    args.get(1).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_f32),
                );
                let (hit_kind, _) = self.resolve_val_scalar(
                    args.get(2).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_u32),
                );
                if let Some((attr_var, attr_spv_ty)) = self.out_hit_attr_var {
                    let attr_arg = args.get(3).copied().unwrap_or(0);
                    if let Some((src_var, src_elem_ty, _)) =
                        self.resolve_ptr_val(attr_arg, func_values)
                    {
                        let loaded = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_LOAD,
                            &[src_elem_ty, loaded, src_var],
                        );
                        let val_to_store = if src_elem_ty != attr_spv_ty {
                            self.bitcast_to(attr_spv_ty, loaded, src_elem_ty)
                        } else {
                            loaded
                        };
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[attr_var, val_to_store]);
                    }
                }
                let hit_b = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_REPORT_INTERSECTION_KHR,
                    &[self.t_bool, hit_b, t_hit, hit_kind],
                );
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, hit_b, self.t_bool);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_TRACE_RAY => {
                let as_arg = args.get(1).copied().unwrap_or(0);
                if let (Some(DxilLoweredVal::Handle { space, reg, .. }), Some(t_accel)) =
                    (self.lookup_val(as_arg, func_values), self.t_accel)
                {
                    if let Some(&as_var) = self.accel_vars.get(&(space, reg)) {
                        let as_id = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[t_accel, as_id, as_var]);
                        let (ray_flags, _) = self.resolve_val_scalar(
                            args.get(2).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        let (raw_mask, _) = self.resolve_val_scalar(
                            args.get(3).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        let c_ff = self.const_u32(0xFF);
                        let cull_mask = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_BITWISE_AND,
                            &[self.t_u32, cull_mask, raw_mask, c_ff],
                        );
                        let (sbt_off, _) = self.resolve_val_scalar(
                            args.get(4).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        let (sbt_stride, _) = self.resolve_val_scalar(
                            args.get(5).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        let (miss_idx, _) = self.resolve_val_scalar(
                            args.get(6).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        let (ox, _) = self.resolve_val_scalar(
                            args.get(7).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_f32),
                        );
                        let (oy, _) = self.resolve_val_scalar(
                            args.get(8).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_f32),
                        );
                        let (oz, _) = self.resolve_val_scalar(
                            args.get(9).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_f32),
                        );
                        let orig = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[self.t_v3f32, orig, ox, oy, oz],
                        );
                        let (tmin, _) = self.resolve_val_scalar(
                            args.get(10).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_f32),
                        );
                        let (dx, _) = self.resolve_val_scalar(
                            args.get(11).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_f32),
                        );
                        let (dy, _) = self.resolve_val_scalar(
                            args.get(12).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_f32),
                        );
                        let (dz, _) = self.resolve_val_scalar(
                            args.get(13).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_f32),
                        );
                        let dir = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[self.t_v3f32, dir, dx, dy, dz],
                        );
                        let (tmax, _) = self.resolve_val_scalar(
                            args.get(14).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_f32),
                        );
                        let payload_arg = args.get(15).copied().unwrap_or(0);
                        if let Some((payload_var, _, _)) =
                            self.resolve_ptr_val(payload_arg, func_values)
                        {
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_TRACE_RAY_KHR,
                                &[
                                    as_id,
                                    ray_flags,
                                    cull_mask,
                                    sbt_off,
                                    sbt_stride,
                                    miss_idx,
                                    orig,
                                    tmin,
                                    dir,
                                    tmax,
                                    payload_var,
                                ],
                            );
                            self.body_ops += 1;
                        }
                    }
                }
            }
            DXOP_SET_MESH_OUTPUT_COUNTS => {
                let (vcnt, _) = self.resolve_val_scalar(
                    args.get(1).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_u32),
                );
                let (pcnt, _) = self.resolve_val_scalar(
                    args.get(2).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_u32),
                );
                SpvEmitter::inst(&mut self.spv.body, OP_SET_MESH_OUTPUTS_EXT, &[vcnt, pcnt]);
                self.body_ops += 1;
            }
            DXOP_EMIT_INDICES => {
                if let Some(idx_var) = self.out_prim_indices_var {
                    let (prim_idx, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (i0, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (i1, _) = self.resolve_val_scalar(
                        args.get(3).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let (i2, _) = self.resolve_val_scalar(
                        args.get(4).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let out_topo = self.module.ms_state.map_or(2, |ms| ms.output_topology);
                    let (elem_ty, val_id) = if out_topo == 1 {
                        let v2 = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[self.t_v2u32, v2, i0, i1],
                        );
                        (self.t_v2u32, v2)
                    } else if out_topo == 3 {
                        (self.t_u32, i0)
                    } else {
                        let v3 = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[self.t_v3u32, v3, i0, i1, i2],
                        );
                        (self.t_v3u32, v3)
                    };
                    let ptr_out = self.ptr_type(SC_OUTPUT, elem_ty);
                    let elem_ptr = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_out, elem_ptr, idx_var, prim_idx],
                    );
                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, val_id]);
                    self.body_ops += 1;
                }
            }
            DXOP_GET_MESH_PAYLOAD => {
                if let (Some(rid), Some((var_id, elem_spv_ty))) = (res_id, self.mesh_payload_var) {
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Ptr {
                            var_id,
                            elem_spv_ty,
                            storage_class: SC_TASK_PAYLOAD_WORKGROUP_EXT,
                        },
                    );
                    self.body_ops += 1;
                }
            }
            DXOP_STORE_VERTEX_OUTPUT | DXOP_STORE_PRIMITIVE_OUTPUT => {
                let sig_id = args
                    .get(1)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0);
                let row = args
                    .get(2)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0);
                let col = args
                    .get(3)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0)
                    .min(3);
                let val_arg = args.get(4).copied().unwrap_or(0);
                let elem_idx_arg = args.get(5).copied().unwrap_or(0);
                self.store_mesh_output_elem(
                    opcode == DXOP_STORE_PRIMITIVE_OUTPUT,
                    sig_id,
                    row,
                    col,
                    val_arg,
                    elem_idx_arg,
                    func_values,
                );
                self.body_ops += 1;
            }
            DXOP_ALLOCATE_RAY_QUERY => {
                if let Some(rid) = res_id {
                    let t_rq = self.t_ray_query.ok_or_else(|| {
                        AlError::parse("shader::dxil", "allocateRayQuery: missing RayQuery type")
                    })?;
                    let ptr_rq = self.ptr_type(SC_FUNCTION, t_rq);
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.func_vars_buf,
                        OP_VARIABLE,
                        &[ptr_rq, var_id, SC_FUNCTION],
                    );
                    self.ray_query_vars.insert(rid, var_id);
                    self.val_map.insert(rid, DxilLoweredVal::RayQuery);
                    self.body_ops += 1;
                }
            }
            DXOP_RAY_QUERY_TRACE_RAY_INLINE => {
                if args.len() < 13 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery_TraceRayInline requires 13 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let (Some(DxilLoweredVal::Handle { space, reg, .. }), Some(t_accel)) =
                    (self.lookup_val(args[2], func_values), self.t_accel)
                else {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "rayQuery_TraceRayInline: unresolved acceleration structure handle",
                    ));
                };
                let &as_var = self.accel_vars.get(&(space, reg)).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxil",
                        format!("rayQuery_TraceRayInline: missing AS binding space {space} t{reg}"),
                    )
                })?;
                let as_id = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[t_accel, as_id, as_var]);
                let (ray_flags, _) =
                    self.resolve_val_scalar(args[3], func_values, Some(self.t_u32));
                let (raw_mask, _) = self.resolve_val_scalar(args[4], func_values, Some(self.t_u32));
                let c_ff = self.const_u32(0xFF);
                let cull_mask = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_BITWISE_AND,
                    &[self.t_u32, cull_mask, raw_mask, c_ff],
                );
                let (ox, _) = self.resolve_val_scalar(args[5], func_values, Some(self.t_f32));
                let (oy, _) = self.resolve_val_scalar(args[6], func_values, Some(self.t_f32));
                let (oz, _) = self.resolve_val_scalar(args[7], func_values, Some(self.t_f32));
                let orig = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.t_v3f32, orig, ox, oy, oz],
                );
                let (tmin, _) = self.resolve_val_scalar(args[8], func_values, Some(self.t_f32));
                let (dx, _) = self.resolve_val_scalar(args[9], func_values, Some(self.t_f32));
                let (dy, _) = self.resolve_val_scalar(args[10], func_values, Some(self.t_f32));
                let (dz, _) = self.resolve_val_scalar(args[11], func_values, Some(self.t_f32));
                let dir = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.t_v3f32, dir, dx, dy, dz],
                );
                let (tmax, _) = self.resolve_val_scalar(args[12], func_values, Some(self.t_f32));
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[rq_var, as_id, ray_flags, cull_mask, orig, tmin, dir, tmax],
                );
                self.body_ops += 1;
            }
            DXOP_RAY_QUERY_PROCEED => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("rayQuery_Proceed requires 2 args (got {})", args.len()),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let proceeded = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_RAY_QUERY_PROCEED_KHR,
                    &[self.t_bool, proceeded, rq_var],
                );
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, proceeded, self.t_bool);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_ABORT => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("rayQuery_Abort requires 2 args (got {})", args.len()),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                SpvEmitter::inst(&mut self.spv.body, OP_RAY_QUERY_TERMINATE_KHR, &[rq_var]);
                self.body_ops += 1;
            }
            DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery_CommitNonOpaqueTriangleHit requires 2 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR,
                    &[rq_var],
                );
                self.body_ops += 1;
            }
            DXOP_RAY_QUERY_COMMIT_PROCEDURAL_PRIMITIVE_HIT => {
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery_CommitProceduralPrimitiveHit requires 3 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let (t_hit, _) = self.resolve_val_scalar(args[2], func_values, Some(self.t_f32));
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_RAY_QUERY_GENERATE_INTERSECTION_KHR,
                    &[rq_var, t_hit],
                );
                self.body_ops += 1;
            }
            DXOP_RAY_QUERY_COMMITTED_STATUS | DXOP_RAY_QUERY_CANDIDATE_TYPE => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("rayQuery status query requires 2 args (got {})", args.len()),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let isec = self.const_u32(if opcode == DXOP_RAY_QUERY_COMMITTED_STATUS {
                    RAY_QUERY_INTERSECTION_COMMITTED
                } else {
                    RAY_QUERY_INTERSECTION_CANDIDATE
                });
                let kind_u = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                    &[self.t_u32, kind_u, rq_var, isec],
                );
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, kind_u, self.t_u32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4
            | DXOP_RAY_QUERY_CANDIDATE_WORLD_TO_OBJECT_3X4
            | DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4
            | DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4 => {
                if args.len() < 4 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("rayQuery matrix query requires 4 args (got {})", args.len()),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let is_committed = matches!(
                    opcode,
                    DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4
                        | DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4
                );
                let is_o2w = matches!(
                    opcode,
                    DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4
                        | DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4
                );
                let t_mat = self.ensure_mat4x3f32();
                let isec = self.const_u32(if is_committed {
                    RAY_QUERY_INTERSECTION_COMMITTED
                } else {
                    RAY_QUERY_INTERSECTION_CANDIDATE
                });
                let spv_op = if is_o2w {
                    OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR
                } else {
                    OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR
                };
                let mat_id = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, spv_op, &[t_mat, mat_id, rq_var, isec]);
                let sc = self.emit_mat3x4_elem(mat_id, args[2], args[3], func_values)?;
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, sc, self.t_f32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_CANDIDATE_PROCEDURAL_PRIMITIVE_NON_OPAQUE => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery_CandidateProceduralPrimitiveNonOpaque requires 2 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let is_opaque = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR,
                    &[self.t_bool, is_opaque, rq_var],
                );
                // Spec: SPIR-V returns true when AABB is opaque; DXIL returns true when NON-opaque.
                let is_non_opaque = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_LOGICAL_NOT,
                    &[self.t_bool, is_non_opaque, is_opaque],
                );
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, is_non_opaque, self.t_bool);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_FRONT_FACE
            | DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery frontFace query requires 2 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let isec =
                    self.const_u32(if opcode == DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE {
                        RAY_QUERY_INTERSECTION_COMMITTED
                    } else {
                        RAY_QUERY_INTERSECTION_CANDIDATE
                    });
                let ff = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
                    &[self.t_bool, ff, rq_var, isec],
                );
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, ff, self.t_bool);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_BARYCENTRICS
            | DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS => {
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery barycentrics query requires 3 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let isec = self.const_u32(
                    if opcode == DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS {
                        RAY_QUERY_INTERSECTION_COMMITTED
                    } else {
                        RAY_QUERY_INTERSECTION_CANDIDATE
                    },
                );
                let bary2 = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                    &[self.t_v2f32, bary2, rq_var, isec],
                );
                let sc = self.emit_vec_comp_extract(bary2, 2, args[2], func_values)?;
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, sc, self.t_f32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_RAY_FLAGS | DXOP_RAY_QUERY_RAY_TMIN => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery ray state query requires 2 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let (spv_op, raw_ty) = if opcode == DXOP_RAY_QUERY_RAY_FLAGS {
                    (OP_RAY_QUERY_GET_RAY_FLAGS_KHR, self.t_u32)
                } else {
                    (OP_RAY_QUERY_GET_RAY_TMIN_KHR, self.t_f32)
                };
                let val = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, spv_op, &[raw_ty, val, rq_var]);
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, val, raw_ty);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_WORLD_RAY_ORIGIN | DXOP_RAY_QUERY_WORLD_RAY_DIRECTION => {
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery world ray query requires 3 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let spv_op = if opcode == DXOP_RAY_QUERY_WORLD_RAY_ORIGIN {
                    OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR
                } else {
                    OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR
                };
                let v3 = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, spv_op, &[self.t_v3f32, v3, rq_var]);
                let sc = self.emit_vec_comp_extract(v3, 3, args[2], func_values)?;
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, sc, self.t_f32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN
            | DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_DIRECTION
            | DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN
            | DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION => {
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery object ray query requires 3 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let is_committed = matches!(
                    opcode,
                    DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN
                        | DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION
                );
                let is_origin = matches!(
                    opcode,
                    DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN
                        | DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN
                );
                let isec = self.const_u32(if is_committed {
                    RAY_QUERY_INTERSECTION_COMMITTED
                } else {
                    RAY_QUERY_INTERSECTION_CANDIDATE
                });
                let spv_op = if is_origin {
                    OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR
                } else {
                    OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR
                };
                let v3 = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    spv_op,
                    &[self.t_v3f32, v3, rq_var, isec],
                );
                let sc = self.emit_vec_comp_extract(v3, 3, args[2], func_values)?;
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, sc, self.t_f32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T
            | DXOP_RAY_QUERY_COMMITTED_RAY_T
            | DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX
            | DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID
            | DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX
            | DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX
            | DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX
            | DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID
            | DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX
            | DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX
            | DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX
            | DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "rayQuery intersection scalar query requires 2 args (got {})",
                            args.len()
                        ),
                    ));
                }
                let rq_var = self.resolve_ray_query_var(args[1])?;
                let (spv_op, raw_ty, is_committed) = match opcode {
                    DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T => {
                        (OP_RAY_QUERY_GET_INTERSECTION_T_KHR, self.t_f32, false)
                    }
                    DXOP_RAY_QUERY_COMMITTED_RAY_T => {
                        (OP_RAY_QUERY_GET_INTERSECTION_T_KHR, self.t_f32, true)
                    }
                    DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX => (
                        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
                        self.t_u32,
                        false,
                    ),
                    DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX => (
                        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
                        self.t_u32,
                        true,
                    ),
                    DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID => (
                        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
                        self.t_u32,
                        false,
                    ),
                    DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID => (
                        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
                        self.t_u32,
                        true,
                    ),
                    DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX => (
                        OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
                        self.t_u32,
                        false,
                    ),
                    DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX => (
                        OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
                        self.t_u32,
                        true,
                    ),
                    DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX => (
                        OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
                        self.t_u32,
                        false,
                    ),
                    DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX => (
                        OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
                        self.t_u32,
                        true,
                    ),
                    DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX => (
                        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR,
                        self.t_u32,
                        false,
                    ),
                    _ => (
                        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR,
                        self.t_u32,
                        true,
                    ),
                };
                let isec = self.const_u32(if is_committed {
                    RAY_QUERY_INTERSECTION_COMMITTED
                } else {
                    RAY_QUERY_INTERSECTION_CANDIDATE
                });
                let val = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, spv_op, &[raw_ty, val, rq_var, isec]);
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, val, raw_ty);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_DISPATCH_MESH => {
                let (gx, _) = self.resolve_val_scalar(
                    args.get(1).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_u32),
                );
                let (gy, _) = self.resolve_val_scalar(
                    args.get(2).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_u32),
                );
                let (gz, _) = self.resolve_val_scalar(
                    args.get(3).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_u32),
                );
                let payload_var = args
                    .get(4)
                    .and_then(|&p| self.resolve_ptr_val(p, func_values))
                    .and_then(|(var_id, _, sc)| {
                        (sc == SC_TASK_PAYLOAD_WORKGROUP_EXT).then_some(var_id)
                    });
                if let Some(pv) = payload_var {
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_EMIT_MESH_TASKS_EXT,
                        &[gx, gy, gz, pv],
                    );
                } else {
                    SpvEmitter::inst(&mut self.spv.body, OP_EMIT_MESH_TASKS_EXT, &[gx, gy, gz]);
                }
                self.body_ops += 1;
                self.block_terminated = true;
            }
            _ => {}
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn store_mesh_output_elem(
        &mut self,
        is_primitive: bool,
        sig_id: u32,
        row: u32,
        col: u32,
        val_arg: usize,
        elem_idx_arg: usize,
        func_values: &[LlvmValue],
    ) {
        let sig_list = if is_primitive {
            &self.module.prim_outputs
        } else {
            &self.module.outputs
        };
        let sig = sig_list.iter().find(|s| s.sig_id == sig_id);
        let is_pos = !is_primitive
            && sig.is_some_and(|s| {
                s.sys_val_kind == 1 || s.semantic_name.eq_ignore_ascii_case("SV_POSITION")
            });
        let is_cull = is_primitive
            && sig.is_some_and(|s| s.semantic_name.eq_ignore_ascii_case("SV_CULLPRIMITIVE"));
        let loc = sig.map_or(sig_id.saturating_add(row), |s| {
            s.start_row.saturating_add(row)
        });
        let col_eff = sig.map_or(col, |s| (s.start_col + col).min(3));
        let (elem_idx, _) = self.resolve_val_scalar(elem_idx_arg, func_values, Some(self.t_u32));

        if is_cull {
            if let Some(cull_var) = self.out_cull_prim_var {
                let (v_b, _) = self.resolve_val_scalar(val_arg, func_values, Some(self.t_bool));
                let ptr_out_bool = self.ptr_type(SC_OUTPUT, self.t_bool);
                let elem_ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_out_bool, elem_ptr, cull_var, elem_idx],
                );
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_b]);
            }
            return;
        }

        let (v_f, _) = self.resolve_val_scalar(val_arg, func_values, Some(self.t_f32));
        let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
        let col_c = self.const_u32(col_eff);
        let elem_ptr = self.spv.alloc();
        if is_pos {
            if let Some(pos_var) = self.out_pos_var {
                let c0 = self.const_u32(0);
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_out_f32, elem_ptr, pos_var, elem_idx, c0, col_c],
                );
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_f]);
            }
        } else {
            let var_opt = if is_primitive {
                self.out_prim_loc_vars.get(&loc).copied()
            } else {
                self.out_loc_vars.get(&loc).copied()
            };
            if let Some(out_var) = var_opt {
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_out_f32, elem_ptr, out_var, elem_idx, col_c],
                );
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_f]);
            }
        }
    }
}

fn infer_dxop_from_name(name: &str) -> u32 {
    if name.starts_with("dx.op.loadInput") {
        DXOP_LOAD_INPUT
    } else if name.starts_with("dx.op.storeOutput") {
        DXOP_STORE_OUTPUT
    } else if name.starts_with("dx.op.createHandleFromHeap") {
        DXOP_CREATE_HANDLE_FROM_HEAP
    } else if name.starts_with("dx.op.createHandleFromBinding") {
        DXOP_CREATE_HANDLE_FROM_BINDING
    } else if name.starts_with("dx.op.annotateHandle") {
        DXOP_ANNOTATE_HANDLE
    } else if name.starts_with("dx.op.createHandleForLib") {
        DXOP_CREATE_HANDLE_FOR_LIB
    } else if name.starts_with("dx.op.createHandle") {
        DXOP_CREATE_HANDLE
    } else if name.starts_with("dx.op.textureStore") {
        DXOP_TEXTURE_STORE
    } else if name.starts_with("dx.op.dispatchRaysIndex") {
        DXOP_DISPATCH_RAYS_INDEX
    } else if name.starts_with("dx.op.dispatchRaysDimensions") {
        DXOP_DISPATCH_RAYS_DIMENSIONS
    } else if name.starts_with("dx.op.worldRayOrigin") {
        DXOP_WORLD_RAY_ORIGIN
    } else if name.starts_with("dx.op.worldRayDirection") {
        DXOP_WORLD_RAY_DIRECTION
    } else if name.starts_with("dx.op.objectRayOrigin") {
        DXOP_OBJECT_RAY_ORIGIN
    } else if name.starts_with("dx.op.objectRayDirection") {
        DXOP_OBJECT_RAY_DIRECTION
    } else if name.starts_with("dx.op.objectToWorld") {
        DXOP_OBJECT_TO_WORLD
    } else if name.starts_with("dx.op.worldToObject") {
        DXOP_WORLD_TO_OBJECT
    } else if name.starts_with("dx.op.rayFlags") {
        DXOP_RAY_FLAGS
    } else if name.starts_with("dx.op.hitKind") {
        DXOP_HIT_KIND
    } else if name.starts_with("dx.op.instanceID") {
        DXOP_INSTANCE_ID
    } else if name.starts_with("dx.op.reportHit") {
        DXOP_REPORT_HIT
    } else if name.starts_with("dx.op.rayTMin") {
        DXOP_RAY_TMIN
    } else if name.starts_with("dx.op.rayTCurrent") {
        DXOP_RAY_TCURRENT
    } else if name.starts_with("dx.op.traceRay") {
        DXOP_TRACE_RAY
    } else if name.starts_with("dx.op.primitiveIndex") {
        DXOP_PRIMITIVE_INDEX
    } else if name.starts_with("dx.op.cbufferLoadLegacy") {
        DXOP_CBUFFER_LOAD_LEGACY
    } else if name.starts_with("dx.op.cbufferLoad") {
        DXOP_CBUFFER_LOAD
    } else if name.starts_with("dx.op.dot2") {
        DXOP_DOT2
    } else if name.starts_with("dx.op.dot3") {
        DXOP_DOT3
    } else if name.starts_with("dx.op.dot4") {
        DXOP_DOT4
    } else if name.starts_with("dx.op.textureGatherCmp") {
        DXOP_TEXTURE_GATHER_CMP
    } else if name.starts_with("dx.op.textureGather") {
        DXOP_TEXTURE_GATHER
    } else if name.starts_with("dx.op.coverage") {
        DXOP_COVERAGE
    } else if name.starts_with("dx.op.legacyF32ToF16") {
        DXOP_LEGACY_F32_TO_F16
    } else if name.starts_with("dx.op.legacyF16ToF32") {
        DXOP_LEGACY_F16_TO_F32
    } else if name.starts_with("dx.op.sampleLevel") {
        DXOP_SAMPLE_LEVEL
    } else if name.starts_with("dx.op.sampleBias") {
        DXOP_SAMPLE_BIAS
    } else if name.starts_with("dx.op.sampleGrad") {
        DXOP_SAMPLE_GRAD
    } else if name.starts_with("dx.op.sampleCmpLevelZero") {
        DXOP_SAMPLE_CMP_LZ
    } else if name.starts_with("dx.op.sampleCmp") {
        DXOP_SAMPLE_CMP
    } else if name.starts_with("dx.op.sample") {
        DXOP_SAMPLE
    } else if name.starts_with("dx.op.textureLoad") {
        DXOP_TEXTURE_LOAD
    } else if name.starts_with("dx.op.textureStore") {
        DXOP_TEXTURE_STORE
    } else if name.starts_with("dx.op.getDimensions") {
        DXOP_GET_DIMENSIONS
    } else if name.starts_with("dx.op.texture2DMSGetSamplePosition") {
        DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION
    } else if name.starts_with("dx.op.renderTargetGetSamplePosition") {
        DXOP_RENDER_TARGET_GET_SAMPLE_POSITION
    } else if name.starts_with("dx.op.renderTargetGetSampleCount") {
        DXOP_RENDER_TARGET_GET_SAMPLE_COUNT
    } else if name.starts_with("dx.op.calculateLOD") {
        DXOP_CALCULATE_LOD
    } else if name.starts_with("dx.op.atomicCompareExchange") {
        DXOP_ATOMIC_CMP_XCHG
    } else if name.starts_with("dx.op.atomicBinOp") {
        DXOP_ATOMIC_BINOP
    } else if name.starts_with("dx.op.viewID") || name.starts_with("dx.op.viewId") {
        DXOP_VIEW_ID
    } else if name.starts_with("dx.op.threadIdInGroup") {
        DXOP_THREAD_ID_IN_GROUP
    } else if name.starts_with("dx.op.threadId") {
        DXOP_THREAD_ID
    } else if name.starts_with("dx.op.groupId") {
        DXOP_GROUP_ID
    } else if name.starts_with("dx.op.flattenedThreadIdInGroup") {
        DXOP_FLATTENED_THREAD_ID_IN_GROUP
    } else if name.starts_with("dx.op.waveIsFirstLane") {
        DXOP_WAVE_IS_FIRST_LANE
    } else if name.starts_with("dx.op.waveGetLaneIndex") {
        DXOP_WAVE_GET_LANE_INDEX
    } else if name.starts_with("dx.op.waveGetLaneCount") {
        DXOP_WAVE_GET_LANE_COUNT
    } else if name.starts_with("dx.op.waveAnyTrue") {
        DXOP_WAVE_ANY_TRUE
    } else if name.starts_with("dx.op.waveAllTrue") {
        DXOP_WAVE_ALL_TRUE
    } else if name.starts_with("dx.op.waveActiveAllEqual") {
        DXOP_WAVE_ACTIVE_ALL_EQUAL
    } else if name.starts_with("dx.op.waveActiveBallot") {
        DXOP_WAVE_ACTIVE_BALLOT
    } else if name.starts_with("dx.op.waveReadLaneAt") {
        DXOP_WAVE_READ_LANE_AT
    } else if name.starts_with("dx.op.waveReadLaneFirst") {
        DXOP_WAVE_READ_LANE_FIRST
    } else if name.starts_with("dx.op.waveActiveOp") {
        DXOP_WAVE_ACTIVE_OP
    } else if name.starts_with("dx.op.waveActiveBit") {
        DXOP_WAVE_ACTIVE_BIT
    } else if name.starts_with("dx.op.wavePrefixOp") {
        DXOP_WAVE_PREFIX_OP
    } else if name.starts_with("dx.op.quadReadLaneAt") {
        DXOP_QUAD_READ_LANE_AT
    } else if name.starts_with("dx.op.quadOp") {
        DXOP_QUAD_OP
    } else if name.starts_with("dx.op.bufferLoad") {
        DXOP_BUFFER_LOAD
    } else if name.starts_with("dx.op.bufferStore") {
        DXOP_BUFFER_STORE
    } else if name.starts_with("dx.op.bufferUpdateCounter") {
        DXOP_BUFFER_UPDATE_COUNTER
    } else if name.starts_with("dx.op.rawBufferLoad") {
        DXOP_RAW_BUFFER_LOAD
    } else if name.starts_with("dx.op.rawBufferStore") {
        DXOP_RAW_BUFFER_STORE
    } else if name.starts_with("dx.op.barrier") {
        DXOP_BARRIER
    } else if name.starts_with("dx.op.emitStream") {
        DXOP_EMIT_STREAM
    } else if name.starts_with("dx.op.cutStream") {
        DXOP_CUT_STREAM
    } else if name.starts_with("dx.op.emitThenCutStream") {
        DXOP_EMIT_THEN_CUT_STREAM
    } else if name.starts_with("dx.op.setMeshOutputCounts") {
        DXOP_SET_MESH_OUTPUT_COUNTS
    } else if name.starts_with("dx.op.emitIndices") {
        DXOP_EMIT_INDICES
    } else if name.starts_with("dx.op.getMeshPayload") {
        DXOP_GET_MESH_PAYLOAD
    } else if name.starts_with("dx.op.storeVertexOutput") {
        DXOP_STORE_VERTEX_OUTPUT
    } else if name.starts_with("dx.op.storePrimitiveOutput") {
        DXOP_STORE_PRIMITIVE_OUTPUT
    } else if name.starts_with("dx.op.dispatchMesh") {
        DXOP_DISPATCH_MESH
    } else if name.starts_with("dx.op.allocateRayQuery") {
        DXOP_ALLOCATE_RAY_QUERY
    } else if name.starts_with("dx.op.rayQuery_TraceRayInline") {
        DXOP_RAY_QUERY_TRACE_RAY_INLINE
    } else if name.starts_with("dx.op.rayQuery_Proceed") {
        DXOP_RAY_QUERY_PROCEED
    } else if name.starts_with("dx.op.rayQuery_Abort") {
        DXOP_RAY_QUERY_ABORT
    } else if name.starts_with("dx.op.rayQuery_CommitNonOpaqueTriangleHit") {
        DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT
    } else if name.starts_with("dx.op.rayQuery_CommitProceduralPrimitiveHit") {
        DXOP_RAY_QUERY_COMMIT_PROCEDURAL_PRIMITIVE_HIT
    } else if name.starts_with("dx.op.rayQuery_CommittedStatus") {
        DXOP_RAY_QUERY_COMMITTED_STATUS
    } else if name.starts_with("dx.op.rayQuery_CandidateType") {
        DXOP_RAY_QUERY_CANDIDATE_TYPE
    } else if name.starts_with("dx.op.rayQuery_CandidateObjectToWorld3x4") {
        DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4
    } else if name.starts_with("dx.op.rayQuery_CandidateWorldToObject3x4") {
        DXOP_RAY_QUERY_CANDIDATE_WORLD_TO_OBJECT_3X4
    } else if name.starts_with("dx.op.rayQuery_CommittedObjectToWorld3x4") {
        DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4
    } else if name.starts_with("dx.op.rayQuery_CommittedWorldToObject3x4") {
        DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4
    } else if name.starts_with("dx.op.rayQuery_CandidateProceduralPrimitiveNonOpaque") {
        DXOP_RAY_QUERY_CANDIDATE_PROCEDURAL_PRIMITIVE_NON_OPAQUE
    } else if name.starts_with("dx.op.rayQuery_CandidateTriangleFrontFace") {
        DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_FRONT_FACE
    } else if name.starts_with("dx.op.rayQuery_CommittedTriangleFrontFace") {
        DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE
    } else if name.starts_with("dx.op.rayQuery_CandidateTriangleBarycentrics") {
        DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_BARYCENTRICS
    } else if name.starts_with("dx.op.rayQuery_CommittedTriangleBarycentrics") {
        DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS
    } else if name.starts_with("dx.op.rayQuery_RayFlags") {
        DXOP_RAY_QUERY_RAY_FLAGS
    } else if name.starts_with("dx.op.rayQuery_WorldRayOrigin") {
        DXOP_RAY_QUERY_WORLD_RAY_ORIGIN
    } else if name.starts_with("dx.op.rayQuery_WorldRayDirection") {
        DXOP_RAY_QUERY_WORLD_RAY_DIRECTION
    } else if name.starts_with("dx.op.rayQuery_RayTMin") {
        DXOP_RAY_QUERY_RAY_TMIN
    } else if name.starts_with("dx.op.rayQuery_CandidateTriangleRayT") {
        DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T
    } else if name.starts_with("dx.op.rayQuery_CommittedRayT") {
        DXOP_RAY_QUERY_COMMITTED_RAY_T
    } else if name.starts_with("dx.op.rayQuery_CandidateInstanceIndex") {
        DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX
    } else if name.starts_with("dx.op.rayQuery_CandidateInstanceID") {
        DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID
    } else if name.starts_with("dx.op.rayQuery_CandidateGeometryIndex") {
        DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX
    } else if name.starts_with("dx.op.rayQuery_CandidatePrimitiveIndex") {
        DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX
    } else if name.starts_with("dx.op.rayQuery_CandidateObjectRayOrigin") {
        DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN
    } else if name.starts_with("dx.op.rayQuery_CandidateObjectRayDirection") {
        DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_DIRECTION
    } else if name.starts_with("dx.op.rayQuery_CommittedInstanceIndex") {
        DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX
    } else if name.starts_with("dx.op.rayQuery_CommittedInstanceID") {
        DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID
    } else if name.starts_with("dx.op.rayQuery_CommittedGeometryIndex") {
        DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX
    } else if name.starts_with("dx.op.rayQuery_CommittedPrimitiveIndex") {
        DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX
    } else if name.starts_with("dx.op.rayQuery_CommittedObjectRayOrigin") {
        DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN
    } else if name.starts_with("dx.op.rayQuery_CommittedObjectRayDirection") {
        DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION
    } else if name.starts_with("dx.op.rayQuery_CandidateInstanceContributionToHitGroupIndex") {
        DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX
    } else if name.starts_with("dx.op.rayQuery_CommittedInstanceContributionToHitGroupIndex") {
        DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX
    } else if name.starts_with("dx.op.discard") {
        DXOP_DISCARD
    } else {
        0
    }
}

/// Output produced by [`lower_dxil_container_to_spirv`].
#[derive(Debug, Clone)]
pub struct LoweredDxilShader {
    pub stage: ShaderStage,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<DxbcSpirvBinding>,
    pub lowered_ops: usize,
    pub decoded_instructions: usize,
    pub spirv: SpirvCompileResult,
}

/// Compiles either a `DXBC`-wrapped `DXIL` container or raw LLVM 3.7 bitcode (`BC\xc0\xde`)
/// into validated SPIR-V 1.5, routing through [`LocalShaderCache`] when provided.
pub fn compile_dxil_to_spirv(
    bytes: &[u8],
    shader_name: &str,
    wave_target: WaveTarget,
    cache: Option<&crate::cache::LocalShaderCache>,
    device_ids: (u32, u32, u32),
    recorder: Option<&FlightRecorder>,
) -> Result<
    (
        crate::dxbc::CompiledDxbcShader,
        Option<crate::cache::CachedShaderArtifact>,
    ),
    AlError,
> {
    if bytes.starts_with(b"DXBC") {
        let container = crate::dxbc::parse_dxbc_container(bytes)?;
        if container.dxil_info.is_none() {
            return Err(AlError::parse(
                "shader::dxil",
                "DXBC container supplied to compile_dxil_to_spirv has no DXIL chunk",
            ));
        }
        return crate::dxbc::compile_dxbc_container_with_cache(
            &container,
            bytes,
            shader_name,
            wave_target,
            cache,
            device_ids,
            recorder,
        );
    }

    let magic = bytes
        .get(0..4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    if magic != Some(DXIL_LLVM_BITCODE_MAGIC) {
        return Err(AlError::parse(
            "shader::dxil",
            "expected DXBC container with DXIL chunk or raw LLVM bitcode (BC\\xc0\\xde)",
        ));
    }

    let parsed = parse_dxil_module(bytes, None, &[], &[])?;
    let prog_stage = match parsed.stage {
        ShaderStage::Vertex => DxbcProgramStage::Vertex,
        ShaderStage::Geometry => DxbcProgramStage::Geometry,
        ShaderStage::Fragment => DxbcProgramStage::Pixel,
        ShaderStage::Compute => DxbcProgramStage::Compute,
        ShaderStage::Amplification => DxbcProgramStage::Amplification,
        ShaderStage::Mesh => DxbcProgramStage::Mesh,
        other => {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "shader::dxil",
                format!("unsupported DXIL stage `{other:?}`"),
            ));
        }
    };
    let dxil_chunk =
        wrap_bitcode_as_dxil_chunk(prog_stage, parsed.sm_major, parsed.sm_minor, bytes);
    let synthetic_dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let container = crate::dxbc::parse_dxbc_container(&synthetic_dxbc)?;
    crate::dxbc::compile_dxbc_container_with_cache(
        &container,
        bytes,
        shader_name,
        wave_target,
        cache,
        device_ids,
        recorder,
    )
}

/// Parses and lowers a `DXIL` chunk inside `container` into validated SPIR-V 1.5 words.
pub fn lower_dxil_container_to_spirv(
    container: &DxbcContainer,
    name: &str,
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<LoweredDxilShader, AlError> {
    let t0 = Instant::now();
    let bitcode = extract_dxil_bitcode_slice(container)?;
    let hint = container.dxil_info.as_ref().and_then(|i| {
        i.program_stage
            .to_shader_stage()
            .ok()
            .map(|st| (st, i.sm_major, i.sm_minor))
    });
    let module = parse_dxil_module(
        bitcode,
        hint,
        &container.input_signature,
        &container.output_signature,
    )?;
    let entry = module
        .entry_function
        .as_ref()
        .ok_or_else(|| AlError::parse("shader::dxil", "missing DXIL entry function"))?;
    let decoded_instructions: usize = entry.blocks.iter().map(Vec::len).sum();
    let bindings = collect_dxil_bindings(&module)?;

    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(entry)?;
    let body_ops = ctx.body_ops;
    let words = crate::spv_opt::optimize_spirv(ctx.spv.finish())?;
    let validation = validate_spirv(&words)?;

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert("shader".to_owned(), TelemetryValue::Str(name.to_owned()));
        fields.insert(
            "sm_version".to_owned(),
            TelemetryValue::Str(format!("{}.{}", module.sm_major, module.sm_minor)),
        );
        fields.insert(
            "wave_target".to_owned(),
            TelemetryValue::Str(format!("{wave_target:?}")),
        );
        fields.insert(
            "decoded_instructions".to_owned(),
            TelemetryValue::U64(decoded_instructions as u64),
        );
        fields.insert(
            "spirv_words".to_owned(),
            TelemetryValue::U64(words.len() as u64),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "shader.dxil_to_spirv",
            Some(t0.elapsed().as_micros() as u64),
            format!(
                "DXIL SM{}.{} `{name}` ({:?}) -> {} SPIR-V 1.5 words ({} bindings)",
                module.sm_major,
                module.sm_minor,
                module.stage,
                words.len(),
                bindings.len()
            ),
            fields,
        );
    }

    Ok(LoweredDxilShader {
        stage: module.stage,
        workgroup_size: module.workgroup_size,
        bindings,
        lowered_ops: body_ops,
        decoded_instructions,
        spirv: SpirvCompileResult { words, validation },
    })
}

/// Extracts the unmangled HLSL identifier from a DXIL `\x01?Func@@...` mangled symbol name.
fn demangle_dxil_export_name(name: &str) -> String {
    let trimmed = name.trim_start_matches('\u{1}');
    if let Some(after_q) = trimmed.strip_prefix('?') {
        if let Some(ident) = after_q
            .split("@@")
            .next()
            .and_then(|head| head.split('@').next())
        {
            if !ident.is_empty() {
                return ident.to_owned();
            }
        }
    }
    trimmed.to_owned()
}

/// Enumerates all ray tracing / compute / graphics entry points exported by a DXIL `lib_6_*` module.
pub fn inspect_dxil_library_entries(bytes: &[u8]) -> Result<Vec<DxilLibraryEntryDesc>, AlError> {
    let bitcode_storage: Vec<u8>;
    let bitcode = if bytes.starts_with(b"DXBC") {
        let container = crate::dxbc::parse_dxbc_container(bytes)?;
        extract_dxil_bitcode_slice(&container)?.to_vec()
    } else {
        let magic = bytes
            .get(0..4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if magic != Some(DXIL_LLVM_BITCODE_MAGIC) {
            return Err(AlError::parse(
                "shader::dxil",
                "expected DXBC container or LLVM bitcode in inspect_dxil_library_entries",
            ));
        }
        bitcode_storage = bytes.to_vec();
        bitcode_storage
    };
    let (_module, entries) = parse_dxil_module_for_entry(&bitcode, None, &[], &[], None)?;
    Ok(entries
        .into_iter()
        .map(|e| DxilLibraryEntryDesc {
            export_name: e.export_name,
            raw_name: e.raw_name,
            stage: e.stage,
        })
        .collect())
}

/// Compiles a single DXIL `lib_6_3` export (`RayGeneration`, `ClosestHit`, `AnyHit`, `Intersection`,
/// or miss entry point) into validated SPIR-V 1.5, lowering `local_cbv_byte_offsets` to
/// `ShaderRecordBufferKHR`.
pub fn compile_dxil_library_entry_to_spirv(
    bytes: &[u8],
    export_name: &str,
    local_cbv_byte_offsets: &BTreeMap<u32, u32>,
    wave_target: WaveTarget,
    cache: Option<&crate::cache::LocalShaderCache>,
    device_ids: (u32, u32, u32),
    recorder: Option<&FlightRecorder>,
) -> Result<
    (
        crate::dxbc::CompiledDxbcShader,
        Option<crate::cache::CachedShaderArtifact>,
    ),
    AlError,
> {
    let _ = (cache, device_ids);
    let t0 = Instant::now();
    let bitcode_vec = if bytes.starts_with(b"DXBC") {
        let container = crate::dxbc::parse_dxbc_container(bytes)?;
        extract_dxil_bitcode_slice(&container)?.to_vec()
    } else {
        let magic = bytes
            .get(0..4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if magic != Some(DXIL_LLVM_BITCODE_MAGIC) {
            return Err(AlError::parse(
                "shader::dxil",
                "expected DXBC container or raw LLVM bitcode in compile_dxil_library_entry_to_spirv",
            ));
        }
        bytes.to_vec()
    };
    let (module, _) = parse_dxil_module_for_entry(&bitcode_vec, None, &[], &[], Some(export_name))?;
    let entry = module
        .entry_function
        .as_ref()
        .ok_or_else(|| AlError::parse("shader::dxil", "missing DXIL library entry function"))?;
    let decoded_instruction_count: usize = entry.blocks.iter().map(Vec::len).sum();
    let bindings = collect_dxil_bindings_scoped(&module, true, local_cbv_byte_offsets)?;

    let mut ctx = DxilSpirvCtx::new_with_options(&module, true, local_cbv_byte_offsets);
    ctx.lower_function(entry)?;
    let lowered_ir_ops = ctx.body_ops;
    let words = crate::spv_opt::optimize_spirv(ctx.spv.finish())?;
    let validation = validate_spirv(&words)?;

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert(
            "export".to_owned(),
            TelemetryValue::Str(export_name.to_owned()),
        );
        fields.insert(
            "spirv_words".to_owned(),
            TelemetryValue::U64(words.len() as u64),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "shader.dxil_lib_entry_to_spirv",
            Some(t0.elapsed().as_micros() as u64),
            format!(
                "DXIL lib export `{export_name}` ({:?}) -> {} SPIR-V words ({} bindings)",
                module.stage,
                words.len(),
                bindings.len()
            ),
            fields,
        );
    }

    Ok((
        crate::dxbc::CompiledDxbcShader {
            name: export_name.to_owned(),
            stage: module.stage,
            wave_target,
            decoded_instruction_count,
            lowered_ir_ops,
            has_dxil: true,
            bindings,
            workgroup_size: module.workgroup_size,
            input_signature: Vec::new(),
            output_signature: Vec::new(),
            spirv: SpirvCompileResult { words, validation },
        },
        None,
    ))
}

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

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::LocalShaderCache;
    use crate::dxbc::{compile_dxbc_to_spirv, lower_dxbc_to_spirv, parse_dxbc_container};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn lowers_sm6_dxil_vertex_pixel_and_compute_to_valid_spirv_1_5() {
        let vs_dxbc = build_m8_dxil_vertex_dxbc();
        let vs_c = parse_dxbc_container(&vs_dxbc).expect("parse DXIL VS");
        assert!(vs_c.dxil_info.is_some());
        let vs =
            lower_dxbc_to_spirv(&vs_c, "sm6_vs", WaveTarget::Wave32, None).expect("lower DXIL VS");
        assert_eq!(vs.stage, ShaderStage::Vertex);
        assert!(vs.has_dxil);
        assert_eq!(vs.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(vs.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(vs
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::ConstantBuffer && b.spirv_binding == 0));

        let ps_dxbc = build_m8_dxil_pixel_dxbc();
        let ps_c = parse_dxbc_container(&ps_dxbc).expect("parse DXIL PS");
        let ps =
            lower_dxbc_to_spirv(&ps_c, "sm6_ps", WaveTarget::Wave32, None).expect("lower DXIL PS");
        assert_eq!(ps.stage, ShaderStage::Fragment);
        assert!(ps.has_dxil);
        assert!(ps.spirv.validation.uses_image_sampling);
        assert!(ps
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::TextureSrv && b.spirv_binding == 16));
        assert!(ps
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::Sampler && b.spirv_binding == 48));

        let cs_dxbc = build_m8_dxil_compute_dxbc();
        let cs_c = parse_dxbc_container(&cs_dxbc).expect("parse DXIL CS");
        let cs =
            lower_dxbc_to_spirv(&cs_c, "sm6_cs", WaveTarget::Wave64, None).expect("lower DXIL CS");
        assert_eq!(cs.stage, ShaderStage::Compute);
        assert!(cs.has_dxil);
        assert_eq!(cs.workgroup_size, [8, 1, 1]);
        assert!(cs.spirv.validation.selection_merge_count >= 1);
        assert!(cs
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::StructuredSrv && b.spirv_binding == 16));
        assert!(cs
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::StructuredUav && b.spirv_binding == 64));
        assert!(cs
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::ConstantBuffer && b.spirv_binding == 0));
    }

    #[test]
    fn dxil_lib_6_3_raytracing_entries_and_spirv_lowering_validate() {
        let dxbc = build_m10_dxil_raytracing_lib_dxbc();
        let entries = inspect_dxil_library_entries(&dxbc).expect("inspect lib_6_3 entries");
        assert_eq!(entries.len(), 3);
        assert!(entries
            .iter()
            .any(|e| e.export_name == "MyRaygenShader" && e.stage == ShaderStage::RayGeneration));
        assert!(entries
            .iter()
            .any(|e| e.export_name == "MyClosestHitShader" && e.stage == ShaderStage::ClosestHit));
        assert!(entries
            .iter()
            .any(|e| e.export_name == "MyMissShader" && e.stage == ShaderStage::Miss));

        let local_cbvs = BTreeMap::new();
        let (rg, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            "MyRaygenShader",
            &local_cbvs,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile DXIL RayGeneration entry");
        assert_eq!(rg.stage, ShaderStage::RayGeneration);
        assert!(
            rg.bindings
                .iter()
                .any(|b| b.kind == DxbcBindingKind::AccelerationStructure && b.spirv_binding == 16),
            "expected AccelerationStructure binding@16, got {:?}",
            rg.bindings
        );
        assert!(
            rg.bindings
                .iter()
                .any(|b| b.kind == DxbcBindingKind::StorageImage && b.spirv_binding == 64),
            "expected StorageImage binding@64, got {:?}",
            rg.bindings
        );
        let rg_insts = decode_spv_insts(&rg.spirv.words);
        assert!(rg_insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_RAY_TRACING_KHR]));
        assert!(rg_insts.iter().any(|(op, _)| *op == OP_TRACE_RAY_KHR));
        assert!(rg_insts.iter().any(|(op, _)| *op == OP_F_DIV));
        assert!(rg_insts.iter().any(|(op, _)| *op == OP_IMAGE_WRITE));

        let (ch, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            "MyClosestHitShader",
            &local_cbvs,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile DXIL ClosestHit entry");
        assert_eq!(ch.stage, ShaderStage::ClosestHit);

        let (ms, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            "MyMissShader",
            &local_cbvs,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile DXIL Miss entry");
        assert_eq!(ms.stage, ShaderStage::Miss);
    }

    #[test]
    fn dxil_caches_in_alsc_v2_with_exact_reflection_on_warm_hit() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("al_dxil_alsc_{}_{}", std::process::id(), uniq));
        let cache = LocalShaderCache::new(&dir).expect("create temp ALSC v2");
        let cs_dxbc = build_m8_dxil_compute_dxbc();

        let (cold, art_cold) = compile_dxbc_to_spirv(
            &cs_dxbc,
            "dxil_cs_cache",
            WaveTarget::Wave32,
            Some(&cache),
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("cold DXIL compile");
        let cold_artifact = art_cold.expect("cold artifact");
        assert!(!cold_artifact.cache_hit);
        // The same DXIL bytes used to select a module with word-indexed raw accesses.
        let (_, old_key) =
            LocalShaderCache::compute_bytes_key(&crate::cache::ShaderCacheBytesKeyInput {
                source_tag: "DXBC-DXIL-V12",
                source_bytes: &cs_dxbc,
                wave_target: WaveTarget::Wave32,
                compiler_version: "al-shader-0.1.0-m14.210",
                device_vendor_id: 0x10DE,
                device_id: 0x2803,
                driver_version: 1,
            });
        assert_ne!(cold_artifact.key_hex, old_key);

        let (warm, art_warm) = compile_dxbc_to_spirv(
            &cs_dxbc,
            "dxil_cs_cache",
            WaveTarget::Wave32,
            Some(&cache),
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("warm DXIL reload");
        assert!(art_warm.expect("warm artifact").cache_hit);
        assert_eq!(cold.spirv.words, warm.spirv.words);
        assert_eq!(cold.bindings, warm.bindings);
        assert_eq!(cold.workgroup_size, [8, 1, 1]);
        assert_eq!(warm.workgroup_size, [8, 1, 1]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn dxil_bitcode_blob_and_malformed_streams_are_handled_safely() {
        // Test Blob abbreviation roundtrip cleanly
        let mut w = BitcodeWriter::new();
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        w.write_abbrev_blob_def(4, u64::from(METADATA_STRING));
        w.write_abbrev_blob_record(4, 4, b"dxil-blob-ok");
        w.end_subblock(4, mdb);
        w.end_subblock(2, mb);
        let stream = w.finish();
        let blks = parse_bitcode_stream(&stream).expect("parse blob stream");
        let mut mds = Vec::new();
        let mut nmd = BTreeMap::new();
        if let BitcodeItem::Block(m) = &blks[0].items[0] {
            parse_metadata_block(m, &mut mds, &mut nmd).expect("parse metadata blob");
        }
        assert!(matches!(mds.first(), Some(MetadataItem::String(s)) if s == "dxil-blob-ok"));

        // Malformed cases: bad magic, truncated stream, OOB subblock words, unknown abbrev
        assert!(parse_bitcode_stream(&[0xDE, 0xAD, 0xBE, 0xEF]).is_err());
        assert!(parse_bitcode_stream(&stream[..8]).is_err());

        let mut bad_sublen = BitcodeWriter::new();
        bad_sublen.write_bits(u64::from(ENTER_SUBBLOCK), 2);
        bad_sublen.write_vbr(u64::from(MODULE_BLOCK_ID), 8);
        bad_sublen.write_vbr(4, 4);
        bad_sublen.align_32();
        let mut bad_bytes = bad_sublen.finish();
        bad_bytes.extend_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
        assert!(parse_bitcode_stream(&bad_bytes).is_err());

        let mut bad_abbrev = BitcodeWriter::new();
        let mb2 = bad_abbrev.enter_subblock(2, MODULE_BLOCK_ID, 4);
        bad_abbrev.write_bits(12, 4); // undefined abbrev ID 12
        bad_abbrev.end_subblock(2, mb2);
        assert!(parse_bitcode_stream(&bad_abbrev.finish()).is_err());
    }

    #[test]
    fn dxil_official_llvm37_encodings_binop_fmf_globalvar_sig_and_udiv_spirv() {
        // 1. decode_sign_rotated_vbr(1) must return i64::MIN per LLVM 3.7 bitcode spec.
        assert_eq!(decode_sign_rotated_vbr(0), 0);
        assert_eq!(decode_sign_rotated_vbr(1), i64::MIN);
        assert_eq!(decode_sign_rotated_vbr(2), 1);
        assert_eq!(decode_sign_rotated_vbr(3), -1);

        // 2. parse_dxil_sig_elem reads SemanticKind from field 3 (not InterpMode at field 5)
        //    and normalizes DXIL SemanticKind / CompType to DXBC D3D_NAME / component type.
        let values = vec![
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(0),
                },
            }, // 0: sig_id = 0
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(4),
                },
            }, // 1: DXIL CompType::I32 (4)
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(2),
                },
            }, // 2: DXIL SemanticKind::InstanceID (2)
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(1),
                },
            }, // 3: InterpMode::Constant (1) — must NOT be mistaken for SV_Position!
        ];
        let metadata = vec![
            MetadataItem::Value { ty: 0, val_id: 0 }, // 0: sig_id = 0
            MetadataItem::String("SV_InstanceID".to_owned()), // 1
            MetadataItem::Value { ty: 0, val_id: 1 }, // 2: comp_type = 4 (I32)
            MetadataItem::Value { ty: 0, val_id: 2 }, // 3: SemanticKind = 2 (InstanceID)
            MetadataItem::Node(vec![Some(0)]),        // 4: semantic_index = [0]
            MetadataItem::Value { ty: 0, val_id: 3 }, // 5: InterpMode = 1 (Constant)
            MetadataItem::Value { ty: 0, val_id: 3 }, // 6: rows = 1
            MetadataItem::Value { ty: 0, val_id: 3 }, // 7: cols = 1
            MetadataItem::Value { ty: 0, val_id: 0 }, // 8: start_row = 0
            MetadataItem::Value { ty: 0, val_id: 0 }, // 9: start_col = 0
            MetadataItem::Node(vec![
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(6),
                Some(7),
                Some(8),
                Some(9),
            ]), // 10: sig elem node
        ];
        let sig = parse_dxil_sig_elem(&metadata, &values, Some(10)).expect("sig elem");
        assert_eq!(sig.sys_val_kind, 8); // D3D_NAME_INSTANCE_ID
        assert_eq!(sig.comp_type, 2); // DXBC SINT32 (triggers Flat decoration)

        // 3. Hand-assembled LLVM 3.7 bitcode exercising:
        //    - MODULE_CODE_GLOBALVAR with explicitType=1 (`flags = 2 | (3 << 2)`) -> Pointer(f32, addrspace=3)
        //    - FUNC_CODE_INST_CALL with CALL_FMF (`cc_info = 1 << 17`) + extra FMF word before callee
        //    - Official DXIL opcodes: FAbs=6, Saturate=7, Sin=13, Sqrt=24
        //    - Official LLVM 3.7 BinaryOpcodes: 0=FAdd, 2=FMul, 3=UDiv (emits OpUDiv on unsigned t_u32)
        let mut w = BitcodeWriter::new();
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]); // relative value IDs

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 3: void()
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1]); // 4: f32(i32, f32) [dx.op.unary.f32]
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5: %dx.types.Handle
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 2, 2]); // 6: dummy
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 3]); // 7: float addrspace(3)*
        w.end_subblock(4, tb);

        // GlobalVar #0: explicitType = 1 (flags = 2 | (3 << 2) = 14) with pointee type 1 (f32)
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
        // Function #1: main, Function #2: dx.op.unary.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[3, 0, 0, 0]);
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 1, 0]);

        // Constants starting at val_id = 3:
        // 3: i32 6 (FAbs), 4: i32 13 (Sin), 5: i32 24 (Sqrt), 6: i32 10, 7: i32 3, 8: f32 2.0, 9: f32 4.0
        let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        for iv in [6i64, 13, 24, 10, 3] {
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
        }
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]); // 8
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(4.0f32.to_bits())]); // 9
        w.end_subblock(4, cb);

        let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, sname) in [(1u64, "main"), (2, "dx.op.unary.f32")] {
            let mut ops = vec![vid];
            ops.extend(sname.bytes().map(u64::from));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, vst);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = 10usize;
        let rel = |c: usize, id: usize| (c - id) as u64;
        // 10: load float from GlobalVar #0 (addrspace 3) so inputs are non-constant
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 0), 1, 0, 0]);
        let gv_f = cur;
        cur += 1;
        // 11: fmul gv_f * 4.0 (LLVM 3.7 BINOP_MUL = 2)
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, gv_f), rel(cur, 9), 2]);
        let prod = cur;
        cur += 1;
        // 12: fadd prod + 2.0 (LLVM 3.7 BINOP_ADD = 0)
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, prod), rel(cur, 8), 0]);
        let sum = cur;
        cur += 1;
        // 13: cast fptoui gv_f -> i32 (op=3)
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, gv_f), 2, 3]);
        let gv_u = cur;
        cur += 1;
        // 14: udiv gv_u / 3 (LLVM 3.7 BINOP_UDIV = 3)
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, gv_u), rel(cur, 7), 3]);
        let udiv_v = cur;
        cur += 1;
        // 15: call dx.op.unary.f32(6=FAbs, sum) with CALL_FMF (cc_info = 1 << 17, fmf = 0x1F)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 1u64 << 17, 0x1F, rel(cur, 2), rel(cur, 3), rel(cur, sum)],
        );
        let abs_v = cur;
        cur += 1;
        // 16: call dx.op.unary.f32(13=Sin, abs_v) with CALL_FMF
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                1u64 << 17,
                0x1F,
                rel(cur, 2),
                rel(cur, 4),
                rel(cur, abs_v),
            ],
        );
        let sin_v = cur;
        cur += 1;
        // 17: call dx.op.unary.f32(24=Sqrt, sin_v)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 2), rel(cur, 5), rel(cur, sin_v)],
        );
        let sqrt_v = cur;
        cur += 1;
        // 18: uitofp udiv_v -> f32 (op=5)
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, udiv_v), 1, 5]);
        let udiv_f = cur;
        cur += 1;
        // 19: fadd sqrt_v + udiv_f
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, sqrt_v), rel(cur, udiv_f), 0],
        );
        let total = cur;
        cur += 1;
        // store total into GlobalVar #0 so all ops remain live
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, 0), rel(cur, total), 0, 0],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);

        let bc = w.finish();
        let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
        let container_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
        let container = parse_dxbc_container(&container_bytes).expect("parse container");
        let parsed = parse_dxil_module(
            &bc,
            Some((ShaderStage::Compute, 6, 0)),
            &container.input_signature,
            &container.output_signature,
        )
        .expect("parse dxil module");

        // Verify GlobalVar #0 was wrapped in Pointer { pointee: 1 (Float), addr_space: 3 }.
        assert!(matches!(
            parsed.types.get(parsed.module_values[0].ty),
            Some(LlvmType::Pointer {
                pointee: 1,
                addr_space: 3
            })
        ));

        // Lower to SPIR-V and verify valid SPIR-V with OpFMul, OpFAdd, OpUDiv, FAbs, Sin, Sqrt.
        let lowered =
            lower_dxil_container_to_spirv(&container, "dxil_spec_audit", WaveTarget::Wave32, None)
                .expect("lower dxil to spirv");
        validate_spirv(&lowered.spirv.words).expect("valid SPIR-V 1.5");

        let mut saw_fmul = false;
        let mut saw_fadd = false;
        let mut saw_udiv = false;
        let mut saw_fabs = false;
        let mut saw_sin = false;
        let mut saw_sqrt = false;
        let mut idx = 5usize;
        while idx < lowered.spirv.words.len() {
            let hdr = lowered.spirv.words[idx];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_F_MUL {
                saw_fmul = true;
            } else if op == OP_F_ADD {
                saw_fadd = true;
            } else if op == OP_U_DIV {
                saw_udiv = true;
            } else if op == OP_EXT_INST && wc >= 5 {
                match lowered.spirv.words[idx + 4] {
                    GLSL_F_ABS => saw_fabs = true,
                    GLSL_SIN => saw_sin = true,
                    GLSL_SQRT => saw_sqrt = true,
                    _ => {}
                }
            }
            idx += wc.max(1);
        }
        assert!(saw_fmul && saw_fadd && saw_udiv && saw_fabs && saw_sin && saw_sqrt);
    }

    #[test]
    fn dxil_sm66_bindless_descriptor_heap_and_compile_dxil_to_spirv_roundtrip() {
        // SM 6.6 Pixel Shader reading ResourceDescriptorHeap[idx] texture + buffer and SamplerDescriptorHeap[0].
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 1]); // 8: storeOutput
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 9: createHandleFromHeap
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 5, 1, 1]); // 10: sample
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2]); // 11: rawBufferLoad
        w.end_subblock(4, tb);

        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0 main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1 storeOutput
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2 createHandleFromHeap
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3 sample
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4 rawBufferLoad

        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5: i32 6
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0usize, "main"),
            (1, "dx.op.storeOutput.f32"),
            (2, "dx.op.createHandleFromHeap"),
            (3, "dx.op.sample.f32"),
            (4, "dx.op.rawBufferLoad.f32"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[2, 5]); // 1: i32 6
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2: {"ps", 6, 6}
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w.end_subblock(4, mdb);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(218)]); // 6: CREATE_HANDLE_FROM_HEAP
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 7: tex heap idx 2
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 8: buf heap idx 3
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: i32 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(60)]); // 10: SAMPLE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(139)]); // 11: RAW_BUFFER_LOAD
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 12: STORE_OUTPUT
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 13: i1 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 14: i1 1
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 15: f32 0.5
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 16: i8 0
        w.end_subblock(4, fcb);

        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 17: h_tex = call createHandleFromHeap(218, idx=2, sampler=0, nonUniform=1)
        let c = 17usize;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(c, 2),
                rel(c, 6),
                rel(c, 7),
                rel(c, 13),
                rel(c, 14),
            ],
        );
        // Inst 18: h_smp = call createHandleFromHeap(218, idx=0, sampler=1, nonUniform=1)
        let c = 18usize;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(c, 2),
                rel(c, 6),
                rel(c, 9),
                rel(c, 14),
                rel(c, 14),
            ],
        );
        // Inst 19: h_buf = call createHandleFromHeap(218, idx=3, sampler=0, nonUniform=1)
        let c = 19usize;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(c, 2),
                rel(c, 6),
                rel(c, 8),
                rel(c, 13),
                rel(c, 14),
            ],
        );
        // Inst 20: smp_ret = call sample(60, h_tex, h_smp, 0.5, 0.5)
        let c = 20usize;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(c, 3),
                rel(c, 10),
                rel(c, 17),
                rel(c, 18),
                rel(c, 15),
                rel(c, 15),
            ],
        );
        // Inst 21: buf_ret = call rawBufferLoad(139, h_buf, 0, 0)
        let c = 21usize;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(c, 4),
                rel(c, 11),
                rel(c, 19),
                rel(c, 9),
                rel(c, 9),
            ],
        );
        // Inst 22: extractval smp_ret, 0
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(22, 20), 0]);
        // Inst 23: extractval buf_ret, 0
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(23, 21), 0]);
        // Inst 24: fadd r22, r23
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(24, 22), rel(24, 23), 1]);
        // Inst 25: storeOutput(5, sig=0, row=0, col=0, val=24)
        let c = 25usize;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(c, 1),
                rel(c, 12),
                rel(c, 9),
                rel(c, 9),
                rel(c, 16),
                rel(c, 24),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);
        let raw_bitcode = w.finish();

        // Test raw bitcode auto-wrapping path in compile_dxil_to_spirv
        let (compiled_raw, _) = compile_dxil_to_spirv(
            &raw_bitcode,
            "sm66_bindless_ps_raw",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile raw SM6.6 bindless DXIL bitcode");
        assert!(compiled_raw.has_dxil);
        assert!(compiled_raw.spirv.validation.uses_bindless_descriptors);
        assert!(compiled_raw.bindings.iter().any(|b| {
            b.kind == DxbcBindingKind::BindlessTextureArray
                && b.spirv_binding == SPIRV_BINDING_BINDLESS_TEX_ARRAY
        }));
        assert!(compiled_raw.bindings.iter().any(|b| {
            b.kind == DxbcBindingKind::BindlessStorageBufferArray
                && b.spirv_binding == SPIRV_BINDING_BINDLESS_BUF_ARRAY
        }));
        assert!(compiled_raw.bindings.iter().any(|b| {
            b.kind == DxbcBindingKind::BindlessSamplerArray
                && b.spirv_binding == SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY
        }));

        // Also test DXBC-wrapped DXIL container path through compile_dxil_to_spirv
        let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 6, &raw_bitcode);
        let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
        let (compiled_dxbc, _) = compile_dxil_to_spirv(
            &dxbc,
            "sm66_bindless_ps_dxbc",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile DXBC-wrapped SM6.6 bindless DXIL");
        assert_eq!(compiled_raw.spirv.words, compiled_dxbc.spirv.words);
    }

    #[test]
    fn dxil_wave_intrinsics_read_lane_ballot_and_prefix_sum_emit_valid_spirv() {
        // Compute Shader (SM 6.0) invoking waveActiveBallot, waveReadLaneAt, wavePrefixOp (sum).
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);

        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
        w.write_unabbrev(4, TYPE_CODE_VECTOR, &[4, 1]); // 4: <4 x i32>
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void()
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 2]); // 7: <4 x i32>(i32, i1) ballot
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1]); // 8: i32(i32, i32, i32) readLaneAt
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 3, 2]); // 9: i32(i32, i32, i8, i1) prefixOp
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 10: createHandle
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3]); // 11: rawBufferStore
        w.end_subblock(4, tb);

        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0 cs_main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1 waveActiveBallot
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2 waveReadLaneAt
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3 wavePrefixOp
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4 createHandle
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 5 rawBufferStore

        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 6: i32 6
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 7: i32 32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: i32 1
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0usize, "cs_main"),
            (1, "dx.op.waveActiveBallot"),
            (2, "dx.op.waveReadLaneAt.i32"),
            (3, "dx.op.wavePrefixOp.i32"),
            (4, "dx.op.createHandle"),
            (5, "dx.op.rawBufferStore.i32"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // 1: i32 6
        w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // 2: i32 1
        w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // 3: i32 32
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 4: {"cs", 6, 1}
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
        w.write_unabbrev(4, METADATA_NODE, &[4, 2, 2]); // 5: numthreads(32, 1, 1)
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0, 6]); // 6: entry tuple + tag? keep simple:
        let _ = 5;
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 7
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[7]);
        w.end_subblock(4, mdb);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 9: CREATE_HANDLE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(116)]); // 10: WAVE_ACTIVE_BALLOT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(117)]); // 11: WAVE_READ_LANE_AT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(121)]); // 12: WAVE_PREFIX_OP
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 13: RAW_BUFFER_STORE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14: i32 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 15: i32 4 (lane)
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 16: i1 1
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 17: i1 0
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 18: i8 1 (UAV class)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 19: i8 0 (sum)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 20: i8 1 (mask)
        w.end_subblock(4, fcb);

        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 21: uav = createHandle(57, UAV=1, range=0, reg=0, nonUniform=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(21, 4),
                rel(21, 9),
                rel(21, 18),
                rel(21, 14),
                rel(21, 14),
                rel(21, 17),
            ],
        );
        // Inst 22: ballot = waveActiveBallot(116, true)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(22, 1), rel(22, 10), rel(22, 16)],
        );
        // Inst 23: lane0 = extractelement ballot, 0
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTELT, &[rel(23, 22), rel(23, 14)]);
        // Inst 24: read = waveReadLaneAt(117, lane0, lane=4)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(24, 2), rel(24, 11), rel(24, 23), rel(24, 15)],
        );
        // Inst 25: prefix = wavePrefixOp(121, read, opKind=0, isSigned=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(25, 3),
                rel(25, 12),
                rel(25, 24),
                rel(25, 19),
                rel(25, 17),
            ],
        );
        // Inst 26: rawBufferStore(140, uav, idx=0, off=0, v0=prefix, v1=0, v2=0, v3=0, mask=1)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(26, 5),
                rel(26, 13),
                rel(26, 21),
                rel(26, 14),
                rel(26, 14),
                rel(26, 25),
                rel(26, 14),
                rel(26, 14),
                rel(26, 14),
                rel(26, 20),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);

        let raw_bitcode = w.finish();
        let (compiled, _) = compile_dxil_to_spirv(
            &raw_bitcode,
            "wave_intrinsics_cs",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile DXIL wave intrinsics shader");
        assert!(compiled.spirv.validation.uses_subgroup_ops);

        let ops: Vec<u16> = compiled.spirv.words[5..]
            .iter()
            .scan(0usize, |skip, &word| {
                if *skip > 0 {
                    *skip -= 1;
                    return Some(None);
                }
                let wc = (word >> 16) as usize;
                *skip = wc.saturating_sub(1);
                Some(Some((word & 0xFFFF) as u16))
            })
            .flatten()
            .collect();
        assert!(ops.contains(&OP_GROUP_NON_UNIFORM_BALLOT));
        assert!(ops.contains(&OP_GROUP_NON_UNIFORM_SHUFFLE));
        assert!(ops.contains(&OP_GROUP_NON_UNIFORM_I_ADD));
    }

    fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
        let mut out = Vec::new();
        let mut idx = 5usize;
        while idx < words.len() {
            let w0 = words[idx];
            let wc = (w0 >> 16) as usize;
            let op = (w0 & 0xFFFF) as u16;
            out.push((op, words[idx + 1..idx + wc].to_vec()));
            idx += wc.max(1);
        }
        out
    }

    fn build_sm66_annotate_bindless_ps_bitcode(non_uniform: bool) -> Vec<u8> {
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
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
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 1]); // 10: storeOutput
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 11: createHandleFromHeap
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 7]); // 12: annotateHandle
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 5, 1, 1]); // 13: sample
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 2, 5, 2]); // 14: cbufferLoadLegacy
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2]); // 15: rawBufferLoad
        w.end_subblock(4, tb);

        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 0, 0]); // 0 main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 1 storeOutput
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 2 createHandleFromHeap
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 3 annotateHandle
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 4 sample
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 5 cbufferLoadLegacy
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 6 rawBufferLoad

        // Module constant 7: i32 6 (before entry metadata)
        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7: i32 6
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0usize, "main"),
            (1, "dx.op.storeOutput.f32"),
            (2, "dx.op.createHandleFromHeap"),
            (3, "dx.op.annotateHandle"),
            (4, "dx.op.sample.f32"),
            (5, "dx.op.cbufferLoadLegacy.f32"),
            (6, "dx.op.rawBufferLoad.f32"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // 1: i32 6
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w.end_subblock(4, mdb);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(218)]); // 8: CREATE_HANDLE_FROM_HEAP
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(216)]); // 9: ANNOTATE_HANDLE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(60)]); // 10: SAMPLE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(59)]); // 11: CBUFFER_LOAD_LEGACY
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(139)]); // 12: RAW_BUFFER_LOAD
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 13: STORE_OUTPUT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14: i32 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 15: tex idx=2 / tex2d prop word0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 16: buf idx=3
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 17: cb idx=5
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(12)]); // 18: prop StructuredBuffer (12)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(13)]); // 19: prop CBuffer (13)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(14)]); // 20: prop Sampler (14)
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 21: i1 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 22: i1 1
        w.write_unabbrev(
            4,
            CST_CODE_INTEGER,
            &[encode_signed_vbr(i64::from(non_uniform))],
        ); // 23: nonUniform flag
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 24: f32 0.5
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 25: i8 0
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[15, 14]); // 26: props Tex2D {2, 0}
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[18, 14]); // 27: props StructuredBuffer {12, 0}
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[19, 14]); // 28: props CBuffer {13, 0}
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[20, 14]); // 29: props Sampler {14, 0}
        w.end_subblock(4, fcb);

        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 30..33: createHandleFromHeap + annotateHandle for Tex2D, Sampler, CBuffer, StructuredBuffer
        // Inst 30: raw_tex = createHandleFromHeap(218, 2, 0, nonUniform)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(30, 2),
                rel(30, 8),
                rel(30, 15),
                rel(30, 21),
                rel(30, 23),
            ],
        );
        // Inst 31: h_tex = annotateHandle(216, raw_tex, props_tex)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(31, 3), rel(31, 9), rel(31, 30), rel(31, 26)],
        );
        // Inst 32: raw_smp = createHandleFromHeap(218, 0, 1, nonUniform)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(32, 2),
                rel(32, 8),
                rel(32, 14),
                rel(32, 22),
                rel(32, 23),
            ],
        );
        // Inst 33: h_smp = annotateHandle(216, raw_smp, props_smp)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(33, 3), rel(33, 9), rel(33, 32), rel(33, 29)],
        );
        // Inst 34: raw_cb = createHandleFromHeap(218, 5, 0, nonUniform)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(34, 2),
                rel(34, 8),
                rel(34, 17),
                rel(34, 21),
                rel(34, 23),
            ],
        );
        // Inst 35: h_cb = annotateHandle(216, raw_cb, props_cb)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(35, 3), rel(35, 9), rel(35, 34), rel(35, 28)],
        );
        // Inst 36: raw_buf = createHandleFromHeap(218, 3, 0, nonUniform)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(36, 2),
                rel(36, 8),
                rel(36, 16),
                rel(36, 21),
                rel(36, 23),
            ],
        );
        // Inst 37: h_buf = annotateHandle(216, raw_buf, props_buf)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(37, 3), rel(37, 9), rel(37, 36), rel(37, 27)],
        );
        // Inst 38: smp_ret = sample(60, h_tex, h_smp, 0.5, 0.5)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(38, 4),
                rel(38, 10),
                rel(38, 31),
                rel(38, 33),
                rel(38, 24),
                rel(38, 24),
            ],
        );
        // Inst 39: cb_ret = cbufferLoadLegacy(59, h_cb, 0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(39, 5), rel(39, 11), rel(39, 35), rel(39, 14)],
        );
        // Inst 40: buf_ret = rawBufferLoad(139, h_buf, 0, 0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(40, 6),
                rel(40, 12),
                rel(40, 37),
                rel(40, 14),
                rel(40, 14),
            ],
        );
        // Inst 41..43: extracts
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(41, 38), 0]);
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(42, 39), 0]);
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(43, 40), 0]);
        // Inst 44, 45: fadd
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(44, 41), rel(44, 42), 1]);
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(45, 44), rel(45, 43), 1]);
        // Inst 46: storeOutput(5, 0, 0, 0, v45)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(46, 1),
                rel(46, 13),
                rel(46, 14),
                rel(46, 14),
                rel(46, 25),
                rel(46, 45),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);
        w.finish()
    }

    #[test]
    fn dxil_sm66_annotate_handle_uniform_vs_non_uniform_and_cbuffer_bindless() {
        // 1. Uniform dynamic index (`nonUniform = 0`): must NOT emit ShaderNonUniform or DEC_NON_UNIFORM
        let uniform_bc = build_sm66_annotate_bindless_ps_bitcode(false);
        let (uniform_compiled, _) = compile_dxil_to_spirv(
            &uniform_bc,
            "sm66_annotate_uniform_ps",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile uniform SM6.6 annotateHandle DXIL");
        assert!(uniform_compiled.spirv.validation.uses_bindless_descriptors);
        assert!(!uniform_compiled.spirv.validation.uses_subgroup_ops);
        let insts_u = decode_spv_insts(&uniform_compiled.spirv.words);
        let caps_u: Vec<u32> = insts_u
            .iter()
            .filter(|(op, _)| *op == OP_CAPABILITY)
            .map(|(_, ops)| ops[0])
            .collect();
        assert!(caps_u.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(caps_u.contains(&CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
        assert!(caps_u.contains(&CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING));
        assert!(!caps_u.contains(&CAP_SHADER_NON_UNIFORM));
        assert!(!caps_u.contains(&CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
        assert!(!caps_u.contains(&CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
        assert!(!caps_u.contains(&CAP_GROUP_NON_UNIFORM));
        assert!(!insts_u
            .iter()
            .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM)));

        // 2. NonUniform dynamic index (`nonUniform = 1`): must emit ShaderNonUniform + DEC_NON_UNIFORM
        let nu_bc = build_sm66_annotate_bindless_ps_bitcode(true);
        let (nu_compiled, _) = compile_dxil_to_spirv(
            &nu_bc,
            "sm66_annotate_nonuniform_ps",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile non-uniform SM6.6 annotateHandle DXIL");
        assert!(nu_compiled.spirv.validation.uses_bindless_descriptors);
        let insts_nu = decode_spv_insts(&nu_compiled.spirv.words);
        let caps_nu: Vec<u32> = insts_nu
            .iter()
            .filter(|(op, _)| *op == OP_CAPABILITY)
            .map(|(_, ops)| ops[0])
            .collect();
        assert!(caps_nu.contains(&CAP_SHADER_NON_UNIFORM));
        assert!(caps_nu.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(caps_nu.contains(&CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
        assert!(caps_nu.contains(&CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
        assert!(!caps_nu.contains(&CAP_GROUP_NON_UNIFORM));
        let non_uniform_decs = insts_nu
            .iter()
            .filter(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM))
            .count();
        assert!(
            non_uniform_decs >= 7,
            "expected NonUniform on texture, sampler, sampledImage, cbuffer, and buffer pointers/loads, got {non_uniform_decs}"
        );
    }

    #[test]
    fn dxil_sm66_all_wave_intrinsics_emit_exact_spirv_ops_and_no_spurious_caps() {
        // Compute Shader (SM 6.6) exercising ALL 10 SM6.0-6.6 wave intrinsics.
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[19]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
        w.write_unabbrev(4, TYPE_CODE_VECTOR, &[4, 2]); // 5: <4 x i32>
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 6
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: main
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2]); // 8: (i32) -> i1 (waveIsFirstLane)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 9: (i32) -> i32 (laneIdx/laneCount)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 3]); // 10: (i32, i1) -> i1 (any/all)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 3]); // 11: (i32, i1) -> <4 x i32> (ballot)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 2]); // 12: (i32, i32, i32) -> i32 (readLaneAt)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 4, 4]); // 13: (i32, i32, i8, i8) -> i32 (activeOp/prefixOp)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 4, 4]); // 14: (i32, f32, i8, i8) -> f32 (activeOp/prefixOp f32)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 4]); // 15: (i32, i32, i8) -> i32 (waveActiveBit)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 2, 2, 2, 3]); // 16: createHandle
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 2, 2, 2, 2, 4]); // 17: rawBufferStore
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 18: (i32, i32) -> i32 (waveReadLaneFirst)
        w.end_subblock(4, tb);

        // Functions 0..15
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0 main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1 waveIsFirstLane
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2 waveGetLaneIndex
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3 waveGetLaneCount
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4 waveAnyTrue
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 5 waveAllTrue
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 6 waveActiveBallot
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 7 waveReadLaneAt
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 8 waveReadLaneFirst
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 9 waveActiveOp.i32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 10 waveActiveOp.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 11 waveActiveBit.i32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 12 wavePrefixOp.i32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 13 wavePrefixOp.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 14 createHandle
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 15 rawBufferStore

        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 16: i32 6
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 17: i32 1
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0usize, "main"),
            (1, "dx.op.waveIsFirstLane"),
            (2, "dx.op.waveGetLaneIndex"),
            (3, "dx.op.waveGetLaneCount"),
            (4, "dx.op.waveAnyTrue"),
            (5, "dx.op.waveAllTrue"),
            (6, "dx.op.waveActiveBallot"),
            (7, "dx.op.waveReadLaneAt.i32"),
            (8, "dx.op.waveReadLaneFirst.i32"),
            (9, "dx.op.waveActiveOp.i32"),
            (10, "dx.op.waveActiveOp.f32"),
            (11, "dx.op.waveActiveBit.i32"),
            (12, "dx.op.wavePrefixOp.i32"),
            (13, "dx.op.wavePrefixOp.f32"),
            (14, "dx.op.createHandle"),
            (15, "dx.op.rawBufferStore.i32"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 1: i32 6
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w.end_subblock(4, mdb);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        // Function constants starting at value index 18:
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 18: CREATE_HANDLE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 19: RAW_BUFFER_STORE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(110)]); // 20: WAVE_IS_FIRST_LANE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(111)]); // 21: WAVE_GET_LANE_INDEX
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(112)]); // 22: WAVE_GET_LANE_COUNT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(113)]); // 23: WAVE_ANY_TRUE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(114)]); // 24: WAVE_ALL_TRUE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(116)]); // 25: WAVE_ACTIVE_BALLOT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(117)]); // 26: WAVE_READ_LANE_AT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(118)]); // 27: WAVE_READ_LANE_FIRST
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(119)]); // 28: WAVE_ACTIVE_OP
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(120)]); // 29: WAVE_ACTIVE_BIT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(121)]); // 30: WAVE_PREFIX_OP
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 31: i32 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 32: i32 4 (lane)
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 33: i1 0
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 34: i8 0 (Sum/Signed/And)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 35: i8 1 (Product/Unsigned/Or/mask)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 36: i8 2 (Min/Xor)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 37: i8 3 (Max)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 38: i8 1 (UAV class)
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.5f32.to_bits())]); // 39: f32 1.5
        w.end_subblock(4, fcb);

        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 40: uav = createHandle(57, UAV=1, 0, 0, 0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(40, 14),
                rel(40, 18),
                rel(40, 38),
                rel(40, 31),
                rel(40, 31),
                rel(40, 33),
            ],
        );
        // Inst 41: first = waveIsFirstLane(110)
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(41, 1), rel(41, 20)]);
        // Inst 42: lidx = waveGetLaneIndex(111)
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(42, 2), rel(42, 21)]);
        // Inst 43: lcnt = waveGetLaneCount(112)
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(43, 3), rel(43, 22)]);
        // Inst 44: anyt = waveAnyTrue(113, first)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(44, 4), rel(44, 23), rel(44, 41)],
        );
        // Inst 45: allt = waveAllTrue(114, anyt)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(45, 5), rel(45, 24), rel(45, 44)],
        );
        // Inst 46: bal = waveActiveBallot(116, allt)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(46, 6), rel(46, 25), rel(46, 45)],
        );
        // Inst 47: lane0 = extractelement bal, 0
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTELT, &[rel(47, 46), rel(47, 31)]);
        // Inst 48: r_at = waveReadLaneAt(117, lane0, lane=4)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(48, 7), rel(48, 26), rel(48, 47), rel(48, 32)],
        );
        // Inst 49: r_first = waveReadLaneFirst(118, r_at)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(49, 8), rel(49, 27), rel(49, 48)],
        );
        // Inst 50..55: WaveActiveOp.i32: Sum(0,0), Prod(1,0), SMin(2,0), UMin(2,1), SMax(3,0), UMax(3,1)
        let i_ops = [(34, 34), (35, 34), (36, 34), (36, 35), (37, 34), (37, 35)];
        for (idx_i, (opk, sgn)) in i_ops.iter().enumerate() {
            let c = 50 + idx_i;
            let prev = c - 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(c, 9),
                    rel(c, 28),
                    rel(c, prev),
                    rel(c, *opk),
                    rel(c, *sgn),
                ],
            );
        }
        // Inst 56..59: WaveActiveOp.f32: Sum(0,0), Prod(1,0), FMin(2,0), FMax(3,0)
        for (idx_f, opk) in [34, 35, 36, 37].iter().enumerate() {
            let c = 56 + idx_f;
            let src = if idx_f == 0 { 39 } else { c - 1 };
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(c, 10),
                    rel(c, 28),
                    rel(c, src),
                    rel(c, *opk),
                    rel(c, 34),
                ],
            );
        }
        // Inst 60..62: WaveActiveBit.i32: And(0), Or(1), Xor(2)
        for (idx_b, opk) in [34, 35, 36].iter().enumerate() {
            let c = 60 + idx_b;
            let src = if idx_b == 0 { 55 } else { c - 1 };
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(c, 11), rel(c, 29), rel(c, src), rel(c, *opk)],
            );
        }
        // Inst 63..64: WavePrefixOp.i32: Sum(0), Prod(1)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(63, 12),
                rel(63, 30),
                rel(63, 62),
                rel(63, 34),
                rel(63, 34),
            ],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(64, 12),
                rel(64, 30),
                rel(64, 63),
                rel(64, 35),
                rel(64, 34),
            ],
        );
        // Inst 65..66: WavePrefixOp.f32: Sum(0), Prod(1)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(65, 13),
                rel(65, 30),
                rel(65, 59),
                rel(65, 34),
                rel(65, 34),
            ],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(66, 13),
                rel(66, 30),
                rel(66, 65),
                rel(66, 35),
                rel(66, 34),
            ],
        );
        // Inst 67: rawBufferStore(140, uav, 0, 0, v0=64, v1=42, v2=43, v3=31, mask=1)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(67, 15),
                rel(67, 19),
                rel(67, 40),
                rel(67, 31),
                rel(67, 31),
                rel(67, 64),
                rel(67, 42),
                rel(67, 43),
                rel(67, 31),
                rel(67, 35),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);

        let raw_bitcode = w.finish();
        let (compiled, _) = compile_dxil_to_spirv(
            &raw_bitcode,
            "all_wave_intrinsics_cs",
            WaveTarget::Wave64,
            None,
            (0x1002, 0x73DF, 1),
            None,
        )
        .expect("compile full SM6.6 wave intrinsics DXIL");
        assert!(compiled.spirv.validation.uses_subgroup_ops);
        assert!(!compiled.spirv.validation.uses_bindless_descriptors);

        let insts = decode_spv_insts(&compiled.spirv.words);
        let caps: Vec<u32> = insts
            .iter()
            .filter(|(op, _)| *op == OP_CAPABILITY)
            .map(|(_, ops)| ops[0])
            .collect();
        for cap in [
            CAP_GROUP_NON_UNIFORM,
            CAP_GROUP_NON_UNIFORM_VOTE,
            CAP_GROUP_NON_UNIFORM_ARITHMETIC,
            CAP_GROUP_NON_UNIFORM_BALLOT,
            CAP_GROUP_NON_UNIFORM_SHUFFLE,
        ] {
            assert!(caps.contains(&cap), "missing capability {cap}");
        }
        assert!(!caps.contains(&CAP_SHADER_NON_UNIFORM));
        assert!(!caps.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(insts.iter().any(|(op, ops)| {
            *op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
        }));
        assert!(insts.iter().any(|(op, ops)| {
            *op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_SUBGROUP_SIZE)
        }));
        let ops: Vec<u16> = insts.iter().map(|(op, _)| *op).collect();
        for spv_op in [
            OP_GROUP_NON_UNIFORM_ELECT,
            OP_GROUP_NON_UNIFORM_ALL,
            OP_GROUP_NON_UNIFORM_ANY,
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
            OP_GROUP_NON_UNIFORM_BALLOT,
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            OP_GROUP_NON_UNIFORM_I_ADD,
            OP_GROUP_NON_UNIFORM_F_ADD,
            OP_GROUP_NON_UNIFORM_I_MUL,
            OP_GROUP_NON_UNIFORM_F_MUL,
            OP_GROUP_NON_UNIFORM_S_MIN,
            OP_GROUP_NON_UNIFORM_U_MIN,
            OP_GROUP_NON_UNIFORM_F_MIN,
            OP_GROUP_NON_UNIFORM_S_MAX,
            OP_GROUP_NON_UNIFORM_U_MAX,
            OP_GROUP_NON_UNIFORM_F_MAX,
            OP_GROUP_NON_UNIFORM_BITWISE_AND,
            OP_GROUP_NON_UNIFORM_BITWISE_OR,
            OP_GROUP_NON_UNIFORM_BITWISE_XOR,
        ] {
            assert!(ops.contains(&spv_op), "missing SPIR-V opcode {spv_op}");
        }

        // Verify a minimal wave shader (WaveGetLaneIndex only) does NOT emit Vote/Arithmetic/Ballot/Shuffle caps
        let mut w_min = BitcodeWriter::new();
        let bi2 = w_min.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w_min.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w_min.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w_min.end_subblock(3, bi2);
        let mb2 = w_min.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w_min.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let tb2 = w_min.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w_min.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
        w_min.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w_min.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
        w_min.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
        w_min.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
        write_str_rec(&mut w_min, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
        w_min.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
        w_min.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: main
        w_min.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1]); // 6: waveGetLaneIndex
        w_min.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 1, 1, 1, 2]); // 7: createHandle
        w_min.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 3]); // 8: rawBufferStore
        w_min.end_subblock(4, tb2);
        w_min.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0 main
        w_min.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1 waveGetLaneIndex
        w_min.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2 createHandle
        w_min.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3 rawBufferStore
        let mcb2 = w_min.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w_min.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 4
        w_min.end_subblock(4, mcb2);
        let st2 = w_min.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0usize, "main"),
            (1, "dx.op.waveGetLaneIndex"),
            (2, "dx.op.createHandle"),
            (3, "dx.op.rawBufferStore.i32"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w_min.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w_min.end_subblock(4, st2);
        let mdb2 = w_min.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w_min, 4, METADATA_STRING, "cs"); // 0
        w_min.write_unabbrev(4, METADATA_VALUE, &[1, 4]); // 1
        w_min.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
        write_str_rec(&mut w_min, 4, METADATA_NAME, "dx.shaderModel");
        w_min.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
        w_min.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
        write_str_rec(&mut w_min, 4, METADATA_NAME, "dx.entryPoints");
        w_min.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w_min.end_subblock(4, mdb2);
        let fb2 = w_min.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w_min.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb2 = w_min.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w_min.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 5
        w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 6
        w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(111)]); // 7
        w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8
        w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9
        w_min.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 10
        w_min.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 11
        w_min.end_subblock(4, fcb2);
        // Inst 12: uav = createHandle
        w_min.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(12, 2),
                rel(12, 5),
                rel(12, 9),
                rel(12, 8),
                rel(12, 8),
                rel(12, 10),
            ],
        );
        // Inst 13: lane = waveGetLaneIndex
        w_min.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(13, 1), rel(13, 7)]);
        // Inst 14: rawBufferStore
        w_min.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(14, 3),
                rel(14, 6),
                rel(14, 12),
                rel(14, 8),
                rel(14, 8),
                rel(14, 13),
                rel(14, 8),
                rel(14, 8),
                rel(14, 8),
                rel(14, 11),
            ],
        );
        w_min.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w_min.end_subblock(4, fb2);
        w_min.end_subblock(2, mb2);

        let (min_compiled, _) = compile_dxil_to_spirv(
            &w_min.finish(),
            "wave_lane_idx_only",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile laneIdx-only shader");
        let min_caps: Vec<u32> = decode_spv_insts(&min_compiled.spirv.words)
            .iter()
            .filter(|(op, _)| *op == OP_CAPABILITY)
            .map(|(_, ops)| ops[0])
            .collect();
        assert!(min_caps.contains(&CAP_GROUP_NON_UNIFORM));
        assert!(!min_caps.contains(&CAP_GROUP_NON_UNIFORM_VOTE));
        assert!(!min_caps.contains(&CAP_GROUP_NON_UNIFORM_ARITHMETIC));
        assert!(!min_caps.contains(&CAP_GROUP_NON_UNIFORM_BALLOT));
        assert!(!min_caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE));
    }

    #[test]
    fn dxil_parses_uav_tags_at_field_10_and_lowers_uav_counter_and_tex_srv_array() {
        // 1. Verify UAV metadata parser reads stride tags from fields[10] (not fields[8] hasCounter)
        // and recognizes Texture2D SRV arrays with range_size > 1.
        let values = vec![
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(0),
                },
            }, // 0: reg=0, space=0, is_rov=0
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(1),
                },
            }, // 1: count=1, hasCounter=1, tag=ElementStride
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(24),
                },
            }, // 2: stride=24
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(11),
                },
            }, // 3: shape=StructuredBuffer (11)
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(2),
                },
            }, // 4: shape=Texture2D (2)
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(16),
                },
            }, // 5: range_size=16
        ];
        let metadata = vec![
            MetadataItem::Value { ty: 0, val_id: 0 },   // 0: 0
            MetadataItem::Value { ty: 0, val_id: 1 },   // 1: 1
            MetadataItem::Value { ty: 0, val_id: 2 },   // 2: 24
            MetadataItem::Value { ty: 0, val_id: 3 },   // 3: 11
            MetadataItem::Value { ty: 0, val_id: 4 },   // 4: 2
            MetadataItem::Value { ty: 0, val_id: 5 },   // 5: 16
            MetadataItem::Node(vec![Some(1), Some(2)]), // 6: tags !{i32 1, i32 24}
            // 7: SRV Texture2D[16] at t1 (9 fields: id, var, name, space, reg, count, shape, sample_cnt, tags)
            MetadataItem::Node(vec![
                Some(0),
                None,
                None,
                Some(0),
                Some(1),
                Some(5),
                Some(4),
                Some(0),
                None,
            ]),
            // 8: UAV AppendStructuredBuffer<IndirectCommand> stride=24 at u0 (11 fields: fields[8]=hasCounter=1, fields[9]=isRov=0, fields[10]=tags)
            MetadataItem::Node(vec![
                Some(0),
                None,
                None,
                Some(0),
                Some(0),
                Some(1),
                Some(3),
                Some(0),
                Some(1),
                Some(0),
                Some(6),
            ]),
            MetadataItem::Node(vec![Some(7)]), // 9: srvs list
            MetadataItem::Node(vec![Some(8)]), // 10: uavs list
        ];
        let mut res_out = Vec::new();
        parse_dxil_resources_node(
            &metadata,
            &values,
            &[Some(9), Some(10), None, None],
            &mut res_out,
        );
        let srv_arr = res_out
            .iter()
            .find(|r| r.class == DxilResClass::Srv)
            .expect("SRV array parsed");
        assert_eq!(srv_arr.reg, 1);
        assert_eq!(srv_arr.range_size, 16);
        assert_eq!(srv_arr.shape, 2);
        let uav = res_out
            .iter()
            .find(|r| r.class == DxilResClass::Uav)
            .expect("UAV parsed");
        assert_eq!(uav.reg, 0);
        assert_eq!(uav.stride_bytes, 24);

        // 2. Verify dx.op.createHandle (UAV u0) + dx.op.bufferUpdateCounter(70, +1) lowers to UavCounter (84) + OpAtomicIAdd.
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);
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

        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: createHandle
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: bufferUpdateCounter
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: rawBufferStore

        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 4: i32 6
        w.end_subblock(4, mcb);
        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0usize, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.bufferUpdateCounter"),
            (3, "dx.op.rawBufferStore.i32"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);
        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[1, 4]); // 1
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w.end_subblock(4, mdb);
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 5: CREATE_HANDLE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(70)]); // 6: BUFFER_UPDATE_COUNTER
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 7: RAW_BUFFER_STORE
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8: i32 0
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: i1 0
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: i8 1 (UAV / inc / mask=1)
        w.end_subblock(4, fcb);

        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 11: uav = createHandle(57, class=1(UAV), range_id=0, idx=0, non_uniform=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(11, 1),
                rel(11, 5),
                rel(11, 10),
                rel(11, 8),
                rel(11, 8),
                rel(11, 9),
            ],
        );
        // Inst 12: cnt = bufferUpdateCounter(70, uav, inc=+1)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(12, 2), rel(12, 6), rel(12, 11), rel(12, 10)],
        );
        // Inst 13: rawBufferStore(140, uav, idx=cnt, off=0, v0=cnt, 0, 0, 0, mask=1, align=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(13, 3),
                rel(13, 7),
                rel(13, 11),
                rel(13, 12),
                rel(13, 8),
                rel(13, 12),
                rel(13, 8),
                rel(13, 8),
                rel(13, 8),
                rel(13, 10),
                rel(13, 8),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);

        let (compiled, _) = compile_dxil_to_spirv(
            &w.finish(),
            "append_counter_cs",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile bufferUpdateCounter CS");
        assert!(compiled.bindings.iter().any(|b| {
            b.kind == DxbcBindingKind::UavCounter
                && b.register == 0
                && b.spirv_binding == crate::spirv_binding_for_uav_counter(0)
        }));
        assert!(compiled
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0));
        let insts = decode_spv_insts(&compiled.spirv.words);
        assert!(insts.iter().any(|(op, _)| *op == OP_ATOMIC_I_ADD));
    }

    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#operations-via-external-functions
    // Two counter UAVs at u1 in different spaces. Store the returned indices in u2.
    fn counter_bitcode(annotated: bool) -> Vec<u8> {
        let mut w = BitcodeWriter::new();
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]);
        for bits in [32, 8, 1] {
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[bits]);
        }
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]);
        for (name, fields) in [
            ("dx.types.Handle", &[0, 4][..]),
            ("dx.types.ResBind", &[0, 1, 1, 1, 2]),
            ("dx.types.ResourceProperties", &[0, 1, 1]),
        ] {
            write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, name);
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, fields);
        }
        let funcs: [(&str, &[u64]); 5] = [
            ("main", &[0, 0]),
            ("dx.op.createHandleFromBinding", &[0, 5, 1, 6, 1, 3]),
            ("dx.op.annotateHandle", &[0, 5, 1, 5, 7]),
            ("dx.op.bufferUpdateCounter", &[0, 1, 1, 5, 2]),
            (
                "dx.op.rawBufferStore.i32",
                &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 2, 1],
            ),
        ];
        for (_, sig) in funcs {
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, sig);
        }
        w.end_subblock(4, tb);
        for id in 0..5 {
            w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8 + id, 0, u64::from(id != 0), 0]);
        }
        let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        for (ty, ints) in [
            (1, &[0i64, 1, 2, 4, 12, 217, 216, 70, 140, 36876][..]), // IDs 5..14
            (2, &[1, -1]),                                           // IDs 15, 16
            (3, &[0]),                                               // ID 17
        ] {
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[ty]);
            for &v in ints {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
        }
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]);
        for binding in [[6, 6, 5, 15], [6, 6, 6, 15], [7, 7, 5, 15]] {
            w.write_unabbrev(4, CST_CODE_AGGREGATE, &binding); // 18..20
        }
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[14, 8]); // 21: UAV counter, stride 4
        w.end_subblock(4, cb);
        let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (id, (name, _)) in funcs.iter().enumerate() {
            let mut fields = vec![id as u64];
            fields.extend(name.bytes().map(u64::from));
            w.write_unabbrev(4, VST_CODE_ENTRY, &fields);
        }
        w.end_subblock(4, vst);
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut next = 22;
        let mut call = |fields: &[u64]| {
            let mut data = vec![0, 0];
            data.extend(fields.iter().map(|operand| next - operand));
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &data);
            let id = next;
            if fields[0] != 4 {
                next += 1;
            }
            id
        };
        let out = call(&[1, 10, 20, 7, 17]);
        for (binding, delta, index) in [(18, 15, 5), (19, 16, 6)] {
            let raw = call(&[1, 10, binding, 6, 17]);
            let handle = if annotated {
                call(&[2, 11, raw, 21])
            } else {
                raw
            };
            let result = call(&[3, 12, handle, delta]);
            call(&[4, 13, out, index, 5, result, 5, 5, 5, 15, 8]);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        let md = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        for v in [5, 6, 7, 8, 9] {
            w.write_unabbrev(4, METADATA_VALUE, &[1, v]);
        }
        w.write_unabbrev(4, METADATA_NODE, &[2, 4]); // stride 4
        for (range, space, reg, counter) in [(1, 1, 2, 2), (2, 2, 2, 2), (3, 1, 3, 1)] {
            w.write_unabbrev(
                4,
                METADATA_NODE,
                &[range, 0, 0, space, reg, 2, 5, 1, counter, 1, 6],
            );
        }
        w.write_unabbrev(4, METADATA_NODE, &[7, 8, 9]);
        w.write_unabbrev(4, METADATA_NODE, &[0, 10, 0, 0]);
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
        w.end_subblock(4, md);
        w.end_subblock(2, mb);
        w.finish()
    }

    #[test]
    fn dxil_counter_updates_follow_annotated_registers_and_return_indices() {
        for annotated in [false, true] {
            let bc = counter_bitcode(annotated);
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bc);
            let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
            let container = parse_dxbc_container(&bytes).unwrap();
            let (_, _, reflection) = extract_dxil_spirv_bindings_and_wg(&container).unwrap();
            let (compiled, _) =
                compile_dxil_to_spirv(&bytes, "counter", WaveTarget::Wave32, None, (0, 0, 0), None)
                    .unwrap();
            assert_eq!(reflection, compiled.bindings);
            let counters: Vec<_> = reflection
                .iter()
                .filter(|b| b.kind == DxbcBindingKind::UavCounter)
                .collect();
            assert_eq!(counters.len(), 2, "annotated={annotated}");
            assert_ne!(counters[0].spirv_binding, counters[1].spirv_binding);
            let insts = decode_spv_insts(&compiled.spirv.words);
            let definition = |op, id| {
                &insts
                    .iter()
                    .find(|(code, a)| *code == op && a[1] == id)
                    .unwrap()
                    .1
            };
            let atomics: Vec<_> = insts
                .iter()
                .filter(|(op, _)| *op == OP_ATOMIC_I_ADD)
                .collect();
            let stores: Vec<_> = insts.iter().filter(|(op, _)| *op == OP_STORE).collect();
            assert_eq!((atomics.len(), stores.len()), (2, 2));
            for (i, counter) in counters.iter().enumerate() {
                assert_eq!((counter.space, counter.register), (i as u32, 1));
                let atomic = &atomics[i].1;
                let ptr = definition(OP_ACCESS_CHAIN, atomic[2]);
                assert_eq!(ptr.len(), 5);
                assert_eq!(definition(OP_CONSTANT, ptr[3])[2], 0);
                assert_eq!(definition(OP_CONSTANT, ptr[4])[2], 0);
                assert_eq!(definition(OP_CONSTANT, atomic[3])[2], SCOPE_DEVICE);
                let var = ptr[2];
                assert!(insts
                    .iter()
                    .any(|(op, a)| *op == OP_DECORATE
                        && a == &[var, DEC_BINDING, counter.spirv_binding]));
                assert_eq!(definition(OP_CONSTANT, atomic[5])[2], [1, u32::MAX][i]);
                let mut value = stores[i].1[1];
                while let Some((_, cast)) = insts
                    .iter()
                    .find(|(op, a)| *op == OP_BITCAST && a[1] == value)
                {
                    value = cast[2];
                }
                // Increment returns the old value, decrement returns the new value.
                if i == 1 {
                    let sub = definition(OP_I_SUB, value);
                    assert_eq!(definition(OP_CONSTANT, sub[3])[2], 1);
                    value = sub[2];
                }
                assert_eq!(value, atomic[1]);
            }
        }
    }

    fn counter_array_module(index: u32) -> ParsedDxilModule {
        let mut module = parse_dxil_module(
            &counter_bitcode(true),
            Some((ShaderStage::Compute, 6, 6)),
            &[],
            &[],
        )
        .unwrap();
        // Shift the second UAV declaration to u0..u1 in space 1.
        let range = &mut module.resources[1];
        range.reg = 0;
        range.range_size = 2;
        range.stride_bytes = 16;
        let f = module.entry_function.as_mut().unwrap();
        let mut constant = |ty, val| {
            let id = f.values.len();
            f.values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Constant { ty, val },
            });
            id
        };
        let index = constant(1, LlvmConstant::Int(index.into()));
        let stride = constant(1, LlvmConstant::Int(16));
        let mask = constant(2, LlvmConstant::Int(15));
        let props = constant(7, LlvmConstant::Aggregate(vec![14, stride]));
        let bind = constant(6, LlvmConstant::Aggregate(vec![5, 6, 6, 15]));
        let h = f.values.len();
        let call = |res_id, ret_ty, name: &str, args: &[usize]| IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: format!("dx.op.{name}"),
            args: args.to_vec(),
        };
        f.blocks = vec![vec![
            call(
                Some(h),
                5,
                "createHandleFromBinding",
                &[10, bind, index, 17],
            ),
            call(Some(h + 1), 5, "annotateHandle", &[11, h, props]),
            call(Some(h + 2), 1, "bufferUpdateCounter", &[12, h + 1, 15]),
            call(
                None,
                0,
                "rawBufferStore.i32",
                &[13, h + 1, h + 2, 5, 6, 7, 8, 9, mask, 8],
            ),
            IrInstruction::Ret { val: None },
        ]];
        module
    }

    #[test]
    fn dxil_counter_rejects_both_members_of_a_uav_image_array() {
        for reg in [0, 1] {
            let mut module = counter_array_module(reg);
            assert!(collect_dxil_bindings(&module).unwrap().iter().any(|b| {
                b.kind == DxbcBindingKind::UavCounter && b.space == 1 && b.register == reg
            }));
            // A buffer annotation cannot turn a declared Texture2D into a counter UAV.
            module.resources[1].shape = 2;
            let err = collect_dxil_bindings(&module).expect_err("image cannot have a counter");
            assert!(
                err.message().contains("expected buffer UAV")
                    && err.message().contains(&format!("space 1 register u{reg}")),
                "u{reg}: {err}"
            );
            let mut ctx = DxilSpirvCtx::new(&module);
            assert!(ctx
                .lower_function(module.entry_function.as_ref().unwrap())
                .is_err());
        }
    }

    #[test]
    fn dxil_counter_append_uses_selected_uav_stride_for_payload() {
        let module = counter_array_module(1);
        let bindings = collect_dxil_bindings(&module).unwrap();
        let member = |kind| {
            bindings
                .iter()
                .find(|b| b.kind == kind && b.space == 1 && b.register == 1)
                .unwrap()
        };
        let payload = member(DxbcBindingKind::StructuredUav);
        let counter = member(DxbcBindingKind::UavCounter);
        assert_eq!(payload.vec4_count_or_stride, 16);
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(module.entry_function.as_ref().unwrap())
            .unwrap();
        let words = ctx.spv.finish();
        validate_spirv(&words).unwrap();
        let insts = decode_spv_insts(&words);
        // Execute the address arithmetic for the first two counter values.
        for old in [0u32, 1] {
            let mut slots = BTreeMap::new();
            let mut pointers = BTreeMap::new();
            let mut values = BTreeMap::<u32, u32>::new();
            let mut written = vec![];
            for (op, a) in &insts {
                let v = match *op {
                    OP_CONSTANT => a[2],
                    OP_BITCAST => values[&a[2]],
                    OP_ATOMIC_I_ADD => {
                        assert_eq!(pointers[&a[2]], (counter.spirv_binding, 0));
                        old
                    }
                    OP_I_MUL => values[&a[2]] * values[&a[3]],
                    OP_I_ADD => values[&a[2]] + values[&a[3]],
                    OP_SHIFT_RIGHT_LOGICAL => values[&a[2]] >> values[&a[3]],
                    OP_ACCESS_CHAIN => {
                        pointers.insert(a[1], (slots[&a[2]], values[&a[4]]));
                        continue;
                    }
                    OP_DECORATE if a[1] == DEC_BINDING => {
                        slots.insert(a[0], a[2]);
                        continue;
                    }
                    OP_STORE => {
                        written.push(pointers[&a[0]]);
                        continue;
                    }
                    _ => continue,
                };
                values.insert(a[1], v);
            }
            assert_eq!(
                written,
                [0, 1, 2, 3].map(|lane| (payload.spirv_binding, 4 * old + lane))
            );
        }
    }

    #[test]
    fn dxil_counter_scan_resolves_legacy_aliases_out_of_order_and_rejects_bad_handles() {
        let mut module = parse_dxil_module(
            &counter_bitcode(true),
            Some((ShaderStage::Compute, 6, 6)),
            &[],
            &[],
        )
        .unwrap();
        let f = module.entry_function.as_mut().unwrap();
        let create = f.values.len();
        f.values.push(LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(u64::from(DXOP_CREATE_HANDLE)),
            },
        });
        let call = |id, name: &str, args: &[usize]| IrInstruction::Call {
            res_id: Some(id),
            ret_ty: 1,
            callee_id: 0,
            callee_name: format!("dx.op.{name}"),
            args: args.to_vec(),
        };
        let h = create + 1;
        let scan = |handle: usize, delta: usize, class: usize| {
            let mut func = f.clone();
            func.blocks = vec![
                vec![
                    call(h + 4, "bufferUpdateCounter", &[12, handle, delta]),
                    call(h + 5, "bufferUpdateCounter", &[12, handle, 16]),
                ],
                vec![
                    call(h + 2, "annotateHandle", &[11, h + 1, 21]),
                    call(h + 3, "annotateHandle", &[11, h + 3, 21]),
                    call(h + 7, "annotateHandle", &[11, h + 6, 21]),
                ],
                vec![
                    call(h + 1, "annotateHandle", &[11, h, 21]),
                    call(h, "createHandle", &[create, class, 6, 6, 17]),
                ],
            ];
            resolve_dxil_resource_slots_scoped(
                &module.resources,
                Some(&func),
                false,
                &BTreeMap::new(),
            )
        };
        assert_eq!(
            scan(h + 2, 15, 15).unwrap().uav_counter_slots,
            BTreeSet::from([(1, 1)])
        );
        let wrong_class = scan(h + 2, 15, 5).err().unwrap();
        assert!(
            wrong_class.message().contains("Srv space 0 register 1"),
            "{wrong_class}"
        );
        // Cycle, missing definition, and an annotation pointing to a missing source.
        // Report the original operand even if the alias chain ends at a different ID.
        for operand in [h + 3, h + 6, h + 7] {
            let missing = scan(operand, 15, 15).err().unwrap();
            assert!(
                missing
                    .message()
                    .contains(&format!("unresolved handle %{operand}")),
                "{missing}"
            );
        }
        assert!(scan(h + 2, 17, 15).is_err()); // invalid delta

        // Removing the uses leaves counter-capable UAV declarations and annotations only.
        f.blocks[0].retain(|inst| {
            !matches!(inst, IrInstruction::Call { callee_name, .. }
                if matches!(callee_name.as_str(), "dx.op.bufferUpdateCounter" | "dx.op.rawBufferStore.i32"))
        });
        assert!(collect_dxil_bindings(&module)
            .unwrap()
            .iter()
            .all(|b| b.kind != DxbcBindingKind::UavCounter));
    }

    #[test]
    fn dxil_counter_updates_keep_the_side_effect_without_a_result() {
        let mut module = parse_dxil_module(
            &counter_bitcode(true),
            Some((ShaderStage::Compute, 6, 6)),
            &[],
            &[],
        )
        .unwrap();
        let f = module.entry_function.as_mut().unwrap();
        f.blocks[0].retain_mut(|inst| {
            if let IrInstruction::Call {
                res_id,
                callee_name,
                ..
            } = inst
            {
                if callee_name == "dx.op.bufferUpdateCounter" {
                    *res_id = None;
                }
                return callee_name != "dx.op.rawBufferStore.i32";
            }
            true
        });
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(module.entry_function.as_ref().unwrap())
            .unwrap();
        let words = ctx.spv.finish();
        validate_spirv(&words).unwrap();
        assert_eq!(
            decode_spv_insts(&words)
                .iter()
                .filter(|(op, _)| *op == OP_ATOMIC_I_ADD)
                .count(),
            2
        );
    }

    #[test]
    fn dxil_geometry_shader_globals_gep_emit_and_cut_to_valid_spirv() {
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[11]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 3: f32
        w.write_unabbrev(4, TYPE_CODE_ARRAY, &[2, 3]); // 4: [2 x float]
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5: [2 x float]*
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 0]); // 6: float*
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 1, 1, 2, 1]); // 8: loadInput.f32
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 2, 3]); // 9: storeOutput.f32
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 2]); // 10: emitStream / cutStream
        w.end_subblock(4, tb);

        // GlobalVar [2 x float]* @offsets, init=id+1 = val 6 (module consts start at val 6? Wait: 1 global + 5 fns = 6)
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[5, 1, 7, 0, 0, 0]); // val 0: globalVar, init ref=7 -> const id 6 (+1)
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 1: gs_main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: dx.op.loadInput.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3: dx.op.storeOutput.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: dx.op.emitStream
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 5: dx.op.cutStream

        // Module-level constant initializer for @offsets: [2 x float] = [1.0, -1.0]
        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // [2 x float]
        w.write_unabbrev(
            4,
            CST_CODE_DATA,
            &[u64::from(1.0f32.to_bits()), u64::from((-1.0f32).to_bits())],
        ); // val 6
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // val 7: i32 6 (shader model 6)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // val 8: i32 1
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // val 9: i32 4
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // val 10: i32 5
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (1usize, "gs_main"),
            (2, "dx.op.loadInput.f32"),
            (3, "dx.op.storeOutput.f32"),
            (4, "dx.op.emitStream"),
            (5, "dx.op.cutStream"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "gs"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // 1: i32 6
        w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // 2: i32 1
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 3: !{!"gs", 6, 0} -> sm node? wait 0,2,2 in test above -> use 1,2,2
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // 4: i32 4 (maxVertexCount)
        w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // 5: i32 5 (triangleStrip)
                                                       // props tag 1 -> gsState tuple !{1, 4, 1, 5, 1} (metadata idx = node+1!)
        w.write_unabbrev(4, METADATA_NODE, &[3, 5, 3, 6, 3]); // 6: !{1, 4, 1, 5, 1}
        w.write_unabbrev(4, METADATA_NODE, &[3, 7]); // 7: props !{i32 1, !6}
        w.write_unabbrev(4, METADATA_VALUE, &[7, 1]); // 8: fn gs_main (value index 1)
        write_str_rec(&mut w, 4, METADATA_STRING, "gs_main"); // 9
        w.write_unabbrev(4, METADATA_NODE, &[9, 10, 0, 0, 8]); // 10: !{gs_main, !"gs_main", null, null, !props}
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
        w.end_subblock(4, mdb);

        // Function body for gs_main (function globals 0..=10 -> fcb starts at 11)
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 11: 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 12: 1
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 13: LOAD_INPUT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 14: STORE_OUTPUT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(97)]); // 15: EMIT_STREAM
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(98)]); // 16: CUT_STREAM
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i8
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 17: i8 0
                                                                        // ConstExprGep on @offsets: [pointee_ty=4, base_ty=5, base=0, idx0_ty=1, idx0=11, idx1_ty=1, idx1=12]
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // float*
        w.write_unabbrev(4, CST_CODE_CE_GEP, &[4, 5, 0, 1, 11, 1, 12]); // 18: &offsets[1]
        w.end_subblock(4, fcb);

        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 19: %x = load float, %18 (&offsets[1])
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(19, 18), 6, 0, 0]);
        // Inst 20: %v = dx.op.loadInput.f32(4, 0, 0, 0, 0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(20, 2),
                rel(20, 13),
                rel(20, 11),
                rel(20, 11),
                rel(20, 17),
                rel(20, 11),
            ],
        );
        // Inst 21: %sum = fadd %x, %v
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(21, 19), rel(21, 20), 0]);
        // Call dx.op.storeOutput.f32(5, 0, 0, 0, %sum)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(22, 3),
                rel(22, 14),
                rel(22, 11),
                rel(22, 11),
                rel(22, 17),
                rel(22, 21),
            ],
        );
        // Call dx.op.emitStream(97, 0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(22, 4), rel(22, 15), rel(22, 17)],
        );
        // Call dx.op.cutStream(98, 0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(22, 5), rel(22, 16), rel(22, 17)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);

        let (compiled, _) = compile_dxil_to_spirv(
            &w.finish(),
            "gs_dxil_test",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile DXIL GS");
        assert_eq!(compiled.stage, ShaderStage::Geometry);
        let insts = decode_spv_insts(&compiled.spirv.words);
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_GEOMETRY)));
        assert!(insts.iter().any(|(op, _)| *op == OP_CONSTANT_COMPOSITE));
        assert!(insts.iter().any(|(op, _)| *op == OP_EMIT_VERTEX));
        assert!(insts.iter().any(|(op, _)| *op == OP_END_PRIMITIVE));
    }

    #[test]
    fn dxil_state_machine_spills_cross_block_ssa_for_strict_dominance() {
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[6]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 3: void ()
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 4: i32 (i32, i32) -> threadId
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 0]); // 5: i32*
        w.end_subblock(4, tb);

        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[3, 0, 0, 0]); // 0: cs_main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 1, 0]); // 1: dx.op.threadId.i32

        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 2: sm 6
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 3: 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 4: 8
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 5: 1
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [(0usize, "cs_main"), (1, "dx.op.threadId.i32")] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[1, 2]); // 1: i32 6
        w.write_unabbrev(4, METADATA_VALUE, &[1, 3]); // 2: i32 0
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{!"cs", 6, 0}
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w.write_unabbrev(4, METADATA_VALUE, &[3, 0]); // 4: fn cs_main
        write_str_rec(&mut w, 4, METADATA_STRING, "cs_main"); // 5
        w.write_unabbrev(4, METADATA_NODE, &[5, 6, 0, 0, 0]); // 6: !{cs_main, !"cs_main", null, null, null}
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[6]);
        w.end_subblock(4, mdb);

        // 5-block irreducible CFG (forces state-machine lowering):
        // bb0: %t = call threadId(93, 0); %sum = add %t, 1; %c = icmp eq %sum, 0; br i1 %c, bb1, bb2
        // bb1: %v1 = add %sum, 7; br i1 %c, bb2, bb3  <-- two-entry cycle 1 <-> 2!
        // bb2: %v2 = add %sum, 9; br i1 %c, bb1, bb3
        // bb3: %p = phi [%v1, bb1], [%v2, bb2]; br bb4
        // bb4: ret void
        // Values: 0..1 module (2), 2..5 mod consts -> fn consts start at 6
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[5]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 6: THREAD_ID
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: 1
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 9: 7
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 10: 9
        w.end_subblock(4, fcb);

        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 11 (bb0): %t = threadId(93, 0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(11, 1), rel(11, 6), rel(11, 7)],
        );
        // Inst 12 (bb0): %sum = add %t, 1
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(12, 11), rel(12, 8), 0]);
        // Inst 13 (bb0): %c = icmp eq %sum, 0 (pred=32 EQ)
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(13, 12), rel(13, 7), 32]);
        // Terminator bb0: CondBr(cond=%c, true=1, false=2)
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(14, 13)]);
        // Inst 14 (bb1): %v1 = add %sum, 7; CondBr(%c, bb2, bb3)
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(14, 12), rel(14, 9), 0]);
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[2, 3, rel(15, 13)]);
        // Inst 15 (bb2): %v2 = add %sum, 9; CondBr(%c, bb1, bb3)
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(15, 12), rel(15, 10), 0]);
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 3, rel(16, 13)]);
        // Inst 16 (bb3): phi [%v1, bb1], [%v2, bb2]
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_PHI,
            &[1, encode_signed_vbr(-2), 1, encode_signed_vbr(-1), 2],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[4]);
        // bb4: ret
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);

        let (compiled, _) = compile_dxil_to_spirv(
            &w.finish(),
            "cross_block_dom_cs",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile multi-block CS");
        let insts = decode_spv_insts(&compiled.spirv.words);
        assert!(insts.iter().any(|(op, _)| *op == OP_SWITCH));
        // Verify strict block-local SSA dominance: once inside OpSwitch arms, no operand ID
        // computed in one arm is ever referenced inside another arm without an OpLoad spill.
        let mut global_and_entry_defs = std::collections::BTreeSet::new();
        let mut arm_defs = std::collections::BTreeSet::new();
        let mut in_func = false;
        let mut blk_idx = 0usize;
        for (op, ops) in &insts {
            if *op == OP_FUNCTION {
                in_func = true;
                continue;
            }
            if *op == OP_LABEL {
                blk_idx += 1;
                arm_defs.clear();
                continue;
            }
            if !in_func || blk_idx <= 4 {
                // Global section + entry/loop header/switch header blocks
                if matches!(
                    *op,
                    OP_TYPE_VOID..=OP_TYPE_FUNCTION
                        | OP_CONSTANT..=OP_CONSTANT_NULL
                        | OP_VARIABLE
                        | OP_LOAD
                        | OP_FUNCTION
                ) {
                    if let Some(&id) = ops.get(if *op <= OP_TYPE_FUNCTION { 0 } else { 1 }) {
                        global_and_entry_defs.insert(id);
                    }
                }
                continue;
            }
            if matches!(
                *op,
                OP_LOAD
                    | OP_BITCAST
                    | OP_COMPOSITE_EXTRACT
                    | OP_COMPOSITE_CONSTRUCT
                    | OP_I_ADD
                    | OP_I_EQUAL
                    | OP_SELECT
            ) {
                for &oid in ops.iter().skip(2) {
                    if *op == OP_COMPOSITE_EXTRACT && oid == ops[3] {
                        continue; // literal lane index
                    }
                    assert!(
                        global_and_entry_defs.contains(&oid) || arm_defs.contains(&oid),
                        "cross-block op {op} operand {oid} used without block-local dominance",
                    );
                }
                arm_defs.insert(ops[1]);
            }
        }
    }

    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#createhandlefrombinding
    fn sm66_texture_array_bitcode(non_uniform: bool) -> Vec<u8> {
        texture_array_with_binding(
            non_uniform,
            &[5, 8, 5, 16],
            if non_uniform { 19 } else { 18 },
            true,
        )
    }

    fn texture_array_with_binding(
        non_uniform: bool,
        binding: &[u64],
        flag: u64,
        with_resources: bool,
    ) -> Vec<u8> {
        let mut w = BitcodeWriter::new();
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]);
        for bits in [32, 8, 1] {
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[bits]);
        }
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 5
        for (name, fields) in [
            ("dx.types.Handle", &[0, 5][..]),
            ("dx.types.ResBind", &[0, 1, 1, 1, 2][..]),
            ("dx.types.ResourceProperties", &[0, 1, 1][..]),
            ("dx.types.ResRet.f32", &[0, 4, 4, 4, 4, 1][..]),
        ] {
            write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, name);
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, fields);
        }
        let (index_name, index_op) = if non_uniform {
            ("dx.op.threadId.i32", DXOP_THREAD_ID)
        } else {
            ("dx.op.groupId.i32", DXOP_GROUP_ID)
        };
        let funcs: [(&str, &[u64]); 5] = [
            ("main", &[0, 0]),
            ("dx.op.createHandleFromBinding", &[0, 6, 1, 7, 1, 3]),
            ("dx.op.annotateHandle", &[0, 6, 1, 6, 8]),
            (index_name, &[0, 1, 1, 1]),
            (
                "dx.op.sampleLevel.f32",
                &[0, 9, 1, 6, 6, 4, 4, 4, 4, 1, 1, 1, 4],
            ),
        ];
        for (_, sig) in funcs {
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, sig);
        }
        w.end_subblock(4, tb);
        for i in 0..funcs.len() as u64 {
            w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10 + i, 0, u64::from(i > 0), 0]);
        }
        let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        let ints = [
            0i64,
            1,
            2,
            3,
            4,
            14,
            217,
            216,
            i64::from(index_op),
            62,
            1033,
        ];
        for (ty, constants) in [
            (1, &ints[..]),    // IDs 5..=15
            (2, &[0, 3][..]),  // IDs 16,17
            (3, &[0, -1][..]), // IDs 18,19
        ] {
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[ty]);
            for &v in constants {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
        }
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
        w.write_unabbrev(4, CST_CODE_AGGREGATE, binding); // 20: t0..3, space0
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[5, 5, 5, 17]); // 21: s0, space0
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[8]);
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[7, 15]); // 22: Texture2D<float4>
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[10, 5]); // 23: Sampler
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
        w.write_unabbrev(4, CST_CODE_FLOAT, &[0]); // 24
        w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 25
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 26
        w.end_subblock(4, cb);
        // 27: groupshared f32 sink so sampleLevel is live without adding resource bindings
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 14, 0, 0, 0, 0]);
        let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (id, (name, _)) in funcs.iter().enumerate() {
            let mut fields = vec![id as u64];
            fields.extend(name.bytes().map(u64::from));
            w.write_unabbrev(4, VST_CODE_ENTRY, &fields);
        }
        w.end_subblock(4, vst);
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut call = |id: u64, fields: &[u64]| {
            let mut data = vec![0, 0];
            data.extend(fields.iter().map(|&x| id - x));
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &data);
        };
        // t[threadId.x] or t[groupId.x], sampled at LOD 0 with s0.
        call(28, &[3, 13, 5]);
        let index = if binding == [5, 5, 5, 16] { 5 } else { 28 }; // t0 or dynamic
        call(29, &[1, 11, 20, index, flag]);
        call(30, &[2, 12, 29, 22]);
        call(31, &[1, 11, 21, 5, 18]);
        call(32, &[2, 12, 31, 23]);
        call(33, &[4, 14, 30, 32, 24, 24, 25, 25, 5, 5, 26, 24]);
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[34 - 33, 0]); // 34
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[35 - 27, 35 - 34, 0, 0]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        let md = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        for v in [5, 6, 7, 9] {
            w.write_unabbrev(4, METADATA_VALUE, &[1, v]);
        }
        w.write_unabbrev(4, METADATA_NODE, &[1, 0, 0, 1, 1, 4, 3, 1, 0]); // id4: t0[4] Texture2D
        w.write_unabbrev(4, METADATA_NODE, &[1, 0, 0, 1, 1, 2, 1, 0]); // id5: s0
        w.write_unabbrev(4, METADATA_NODE, &[5]);
        w.write_unabbrev(4, METADATA_NODE, &[6]);
        w.write_unabbrev(4, METADATA_NODE, &[7, 0, 0, 8]);
        if with_resources {
            write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
            w.write_unabbrev(4, METADATA_NAMED_NODE, &[8]);
        }
        // dx.entryPoints with numthreads(4, 1, 1) so threadId.x can diverge within one group.
        write_str_rec(&mut w, 4, METADATA_STRING, "main");
        w.write_unabbrev(4, METADATA_VALUE, &[10, 0]);
        w.write_unabbrev(4, METADATA_NODE, &[4, 2, 2]);
        w.write_unabbrev(4, METADATA_NODE, &[4, 12]);
        w.write_unabbrev(4, METADATA_NODE, &[11, 10, 0, 0, 13]);
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
        w.end_subblock(4, md);
        w.end_subblock(2, mb);

        w.finish()
    }

    // Spec: https://github.khronos.org/SPIRV-Registry/extensions/EXT/SPV_EXT_descriptor_indexing.html
    #[test]
    fn dxil_sm66_resbind_texture_array_matches_non_uniform_capabilities() {
        for non_uniform in [false, true] {
            let bitcode = sm66_texture_array_bitcode(non_uniform);
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
            let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
            let container = parse_dxbc_container(&bytes).unwrap();
            let lowered =
                lower_dxil_container_to_spirv(&container, "srv_array", WaveTarget::Wave32, None)
                    .unwrap();
            let insts = decode_spv_insts(&lowered.spirv.words);
            let has_cap = |cap| {
                insts
                    .iter()
                    .any(|(op, args)| *op == OP_CAPABILITY && args[0] == cap)
            };
            assert!(has_cap(CAP_RUNTIME_DESCRIPTOR_ARRAY));
            assert!(has_cap(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
            assert_eq!(has_cap(CAP_SHADER_NON_UNIFORM), non_uniform);
            assert_eq!(
                has_cap(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
                non_uniform
            );
            assert!(!has_cap(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
            let sample = insts
                .iter()
                .find(|(op, _)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD)
                .expect("sample must survive lowering");
            // Follow the sampled image back to the descriptor access, excluding the sampler.
            let definition = |op, id| {
                &insts
                    .iter()
                    .find(|(code, args)| *code == op && args[1] == id)
                    .unwrap()
                    .1
            };
            let combined = sample.1[2];
            let image = definition(OP_SAMPLED_IMAGE, combined)[2];
            let ptr = definition(OP_LOAD, image)[2];
            let index = definition(OP_ACCESS_CHAIN, ptr)[3];
            assert_eq!(lowered.workgroup_size, [4, 1, 1]);
            // Ignore signedness conversions and trace the index to the correct builtin's x lane.
            let mut source = index;
            while let Some((_, cast)) = insts
                .iter()
                .find(|(op, args)| *op == OP_BITCAST && args[1] == source)
            {
                source = cast[2];
            }
            let extract = definition(OP_COMPOSITE_EXTRACT, source);
            assert_eq!(&extract[3..], &[0]);
            let input = definition(OP_LOAD, extract[2])[2];
            let builtin = if non_uniform {
                BUILTIN_GLOBAL_INVOCATION_ID
            } else {
                BUILTIN_WORKGROUP_ID
            };
            assert!(insts
                .iter()
                .any(|(op, args)| *op == OP_DECORATE && args == &[input, DEC_BUILTIN, builtin]));
            let decorated: BTreeSet<_> = insts
                .iter()
                .filter(|(op, args)| *op == OP_DECORATE && args[1] == DEC_NON_UNIFORM)
                .map(|(_, args)| args[0])
                .collect();
            if non_uniform {
                assert_eq!(decorated, BTreeSet::from([ptr, image, combined]));
            } else {
                assert!(decorated.is_empty());
            }
            assert_eq!(lowered.bindings.len(), 2);
            assert_eq!(lowered.bindings[0].kind, DxbcBindingKind::TextureSrvArray);
            assert_eq!(lowered.bindings[1].kind, DxbcBindingKind::Sampler);
        }
    }

    #[test]
    fn dxil_sm66_resbind_rejects_malformed_handles_before_sampling() {
        for (binding, flag, reason) in [
            (&[5, 8, 5][..], 19, "four fields"),
            (&[5, 8, 5, 16, 5], 19, "four fields"),
            (&[5, 8, 5, 9], 19, "class"),
            (&[5, 8, 5, 26], 19, "class"),
            (&[26, 8, 5, 16], 19, "lower"),
            (&[8, 5, 5, 16], 19, "bounds"),
            (&[5, 8, 5, 16], 26, "NonUniform"),
            (&[6, 8, 5, 16], 19, "Srv space 0 [1, 3]"),
            (&[5, 7, 5, 16], 19, "Srv space 0 [0, 2]"),
            (&[5, 8, 6, 16], 19, "Srv space 1 [0, 3]"),
        ] {
            let code = texture_array_with_binding(true, binding, flag, true);
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &code);
            let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
            let err = compile_dxbc_to_spirv(
                &bytes,
                "bad_binding",
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            )
            .unwrap_err();
            let container = parse_dxbc_container(&bytes).unwrap();
            let reflection = extract_dxil_spirv_bindings_and_wg(&container).unwrap_err();
            assert!(err.to_string().contains(reason), "{err}");
            assert_eq!(reflection.to_string(), err.to_string());
        }
    }

    #[test]
    fn dxil_sm66_resbind_does_not_collapse_an_undeclared_array_to_a_scalar() {
        let compile = |binding: &[u64]| {
            let code = texture_array_with_binding(true, binding, 19, false);
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &code);
            let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
            let container = parse_dxbc_container(&bytes).unwrap();
            (
                extract_dxil_spirv_bindings_and_wg(&container),
                compile_dxbc_to_spirv(
                    &bytes,
                    "no_metadata",
                    WaveTarget::Wave32,
                    None,
                    (0, 0, 0),
                    None,
                ),
            )
        };
        let (reflection, shader) = compile(&[5, 8, 5, 16]);
        for error in [reflection.unwrap_err(), shader.unwrap_err()] {
            assert!(error.to_string().contains("dx.resources"), "{error}");
        }
        // A single register still works without resource metadata.
        let (reflection, shader) = compile(&[5, 5, 5, 16]);
        assert_eq!(reflection.unwrap().2, shader.unwrap().0.bindings);
    }

    #[test]
    fn dxil_sm66_resbind_unbounded_range_uses_absolute_register_without_overflow() {
        let mut module = parse_dxil_module(
            &sm66_texture_array_bitcode(false),
            Some((ShaderStage::Compute, 6, 6)),
            &[],
            &[],
        )
        .unwrap();
        module.resources = vec![DxilResDesc {
            class: DxilResClass::Srv,
            range_id: 0,
            global_val_id: None,
            reg: 2,
            space: 0,
            range_size: u32::MAX,
            shape: 12,
            elem_type: 9,
            stride_bytes: 4,
        }];
        // Resolve the handle only. No array of buffer descriptors is required.
        let values = [
            LlvmConstant::Int(DXOP_CREATE_HANDLE_FROM_BINDING.into()),
            LlvmConstant::Int(0),
            LlvmConstant::Int(2),
            LlvmConstant::Int(3),
            LlvmConstant::Int(u32::MAX.into()),
            LlvmConstant::Aggregate(vec![2, 4, 1, 1]),
            LlvmConstant::Aggregate(vec![1, 4, 1, 1]), // t0..unbounded
            LlvmConstant::Aggregate(vec![1, 2, 1, 1]), // t0..t2
            LlvmConstant::Int(DXOP_CREATE_HANDLE.into()),
        ]
        .into_iter()
        .map(|val| LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant { ty: 0, val },
        })
        .collect::<Vec<_>>();
        let mut ctx = DxilSpirvCtx::new(&module);
        for (index, expected) in [(2, 2), (3, 3), (4, u32::MAX), (1, 2)] {
            ctx.emit_dxil_call(
                Some(9),
                0,
                "dx.op.createHandleFromBinding",
                &[0, 5, index, 1],
                &values,
            )
            .unwrap();
            assert!(matches!(
                ctx.val_map[&9],
                DxilLoweredVal::Handle {
                    class: DxilResClass::Srv,
                    reg,
                    ..
                } if reg == expected
            ));
        }

        // Only the unbounded declaration includes UINT_MAX at base zero.
        module.resources[0].reg = 0;
        for (size, binding, expected) in [(u32::MAX, 6, u32::MAX), (3, 7, 0)] {
            module.resources[0].range_size = size;
            for (opcode, args) in [
                (DXOP_CREATE_HANDLE_FROM_BINDING, &[0, binding, 4, 1][..]),
                (DXOP_CREATE_HANDLE, &[8, 1, 1, 4, 1]),
            ] {
                let handle =
                    decode_register_handle(opcode, args, &values, &module.resources).unwrap();
                let DxilLoweredVal::Handle { reg, .. } = handle else {
                    panic!("expected a structured-buffer handle");
                };
                assert_eq!(reg, expected);
            }
        }
    }

    #[test]
    fn dxil_sm66_resbind_and_legacy_array_operands_agree() {
        let module = parse_dxil_module(
            &sm66_texture_array_bitcode(true),
            Some((ShaderStage::Compute, 6, 6)),
            &[],
            &[],
        )
        .unwrap();
        let values = &module.entry_function.as_ref().unwrap().values;
        // The legacy encoding supplies SRV class and range ID separately.
        for (op, args) in [
            (DXOP_CREATE_HANDLE, &[11, 16, 5, 27, 19][..]),
            (DXOP_CREATE_HANDLE_FROM_BINDING, &[11, 16, 5, 27, 19]),
            (DXOP_CREATE_HANDLE_FROM_BINDING, &[11, 20, 27, 19]),
        ] {
            assert!(matches!(
                decode_register_handle(op, args, values, &module.resources),
                Ok(DxilLoweredVal::TextureArrayHandle {
                    space: 0,
                    base_reg: 0,
                    index_val_id: 27,
                    non_uniform: true
                })
            ));
        }
    }

    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#rawbufferload
    // Model both direct and annotated reads of t2[1].y and t3[1].y.
    fn structured_array_bitcode(annotate: bool) -> Vec<u8> {
        let mut w = BitcodeWriter::new();
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]);
        for bits in [32, 8, 1] {
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[bits]);
        }
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]);
        for (name, fields) in [
            ("dx.types.Handle", &[0, 4][..]),
            ("dx.types.ResBind", &[0, 1, 1, 1, 2]),
            ("dx.types.ResourceProperties", &[0, 1, 1]),
            ("dx.types.ResRet.i32", &[0, 1, 1, 1, 1, 1]),
            ("dx.types.Dimensions", &[0, 1, 1, 1, 1]),
        ] {
            write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, name);
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, fields);
        }
        let funcs: [(&str, &[u64]); 5] = [
            ("main", &[0, 0]),
            ("dx.op.createHandleFromBinding", &[0, 5, 1, 6, 1, 3]),
            ("dx.op.annotateHandle", &[0, 5, 1, 5, 7]),
            ("dx.op.rawBufferLoad.i32", &[0, 8, 1, 5, 1, 1, 2, 1]),
            ("dx.op.getDimensions", &[0, 9, 1, 5, 1]),
        ];
        for (_, sig) in funcs {
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, sig);
        }
        w.end_subblock(4, tb);
        for id in 0..5 {
            w.write_unabbrev(
                4,
                MODULE_CODE_FUNCTION,
                &[10 + id, 0, u64::from(id != 0), 0],
            );
        }
        let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        for (ty, ints) in [
            (1, &[0i64, 1, 2, 3, 4, 12, 16, 217, 216, 139, 72, 524][..]), // IDs 5..=16
            (2, &[0, 1]),                                                 // class, mask
            (3, &[0]),                                                    // uniform
        ] {
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[ty]);
            for &v in ints {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
        }
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]);
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[7, 8, 5, 17]); // 20: t2..t3
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[16, 11]); // 21: structured, stride 16
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 22: no mip level
        w.end_subblock(4, cb);
        // 23..=26: groupshared i32 sinks so both member loads and getDimensions stay live
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
        let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (id, (name, _)) in funcs.iter().enumerate() {
            let mut fields = vec![id as u64];
            fields.extend(name.bytes().map(u64::from));
            w.write_unabbrev(4, VST_CODE_ENTRY, &fields);
        }
        w.end_subblock(4, vst);
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut next = 27;
        let emit_call = |w: &mut BitcodeWriter, next: &mut u64, fields: &[u64]| -> u64 {
            let mut args = vec![0, 0];
            args.extend(fields.iter().map(|operand| *next - operand));
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &args);
            *next += 1;
            *next - 1
        };
        for (slot, index) in [7u64, 8].into_iter().enumerate() {
            let handle = emit_call(&mut w, &mut next, &[1, 12, 20, index, 19]);
            let srv = if annotate {
                emit_call(&mut w, &mut next, &[2, 13, handle, 21])
            } else {
                handle
            };
            let ld = emit_call(&mut w, &mut next, &[3, 14, srv, 6, 9, 18, 9]);
            w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[next - ld, 0]);
            let elt = next;
            next += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_STORE,
                &[next - (23 + slot as u64), next - elt, 0, 0],
            );
            let dims = emit_call(&mut w, &mut next, &[4, 15, srv, 22]);
            w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[next - dims, 0]);
            let dim_x = next;
            next += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_STORE,
                &[next - (25 + slot as u64), next - dim_x, 0, 0],
            );
        }
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        let md = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        for value in [5, 6, 7, 10, 11] {
            w.write_unabbrev(4, METADATA_VALUE, &[1, value]);
        }
        w.write_unabbrev(4, METADATA_NODE, &[2, 5]); // tag 1, stride 16
        w.write_unabbrev(4, METADATA_NODE, &[1, 0, 0, 1, 3, 3, 4, 1, 6]); // t2[2]
        w.write_unabbrev(4, METADATA_NODE, &[7]);
        w.write_unabbrev(4, METADATA_NODE, &[8, 0, 0, 0]);
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[8]);
        w.end_subblock(4, md);
        w.end_subblock(2, mb);
        w.finish()
    }

    // Map each SSBO pointer to its binding and evaluated word offset.
    fn buffer_word_addresses(words: &[u32], variant: &str) -> BTreeMap<u32, (u32, u32)> {
        let mut bindings = BTreeMap::new();
        let mut values = BTreeMap::<u32, u32>::new();
        let mut addresses = BTreeMap::new();
        for (op, a) in decode_spv_insts(words) {
            let operand = |instruction: &str, id: u32| {
                *values.get(&id).unwrap_or_else(|| {
                    panic!(
                        "{variant}, {instruction} %{} missing word operand %{id}",
                        a[1]
                    )
                })
            };
            let value = match op {
                OP_CONSTANT => a[2],
                OP_I_ADD => operand("OpIAdd", a[2]) + operand("OpIAdd", a[3]),
                OP_I_MUL => operand("OpIMul", a[2]) * operand("OpIMul", a[3]),
                OP_SHIFT_RIGHT_LOGICAL => {
                    operand("OpShiftRightLogical", a[2]) >> operand("OpShiftRightLogical", a[3])
                }
                OP_DECORATE if a[1] == DEC_BINDING => {
                    bindings.insert(a[0], a[2]);
                    continue;
                }
                OP_ACCESS_CHAIN => {
                    assert_eq!(a.len(), 5, "{variant}, OpAccessChain operands {a:?}");
                    assert_eq!(
                        operand("OpAccessChain", a[3]),
                        0,
                        "{variant}, OpAccessChain %{} member",
                        a[1]
                    );
                    let binding = *bindings.get(&a[2]).unwrap_or_else(|| {
                        panic!(
                            "{variant}, OpAccessChain %{} missing Binding for %{}",
                            a[1], a[2]
                        )
                    });
                    addresses.insert(a[1], (binding, operand("OpAccessChain", a[4])));
                    continue;
                }
                _ => continue,
            };
            values.insert(a[1], value);
        }
        addresses
    }

    fn buffer_load_words(words: &[u32], variant: &str) -> Vec<(u32, u32)> {
        let addresses = buffer_word_addresses(words, variant);
        decode_spv_insts(words)
            .into_iter()
            .filter(|(op, _)| *op == OP_LOAD)
            .map(|(_, a)| addresses[&a[2]])
            .collect()
    }

    #[test]
    fn dxil_buffer_load_and_store_word_addresses_follow_resource_shape() {
        // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferload
        // shape, stride in bytes, c0, c1, expected first word, use RawBuffer opcodes
        for (shape, stride, index, offset, word, raw_ops) in [
            (Some(11), 4, 0, 0, 0, false),
            (Some(11), 4, 4, 0, 1, false),
            (Some(11), 4, 12, 0, 3, false),
            (Some(11), 4, 12, 0, 3, true),
            (Some(10), 4, 7, 0, 7, false),
            (Some(12), 4, 4, 0, 4, false),
            (Some(12), 16, 2, 4, 9, false),
            (Some(12), 16, 2, 4, 9, true),
            (None, 4, 4, 0, 4, false),
            (None, 4, 4, 0, 1, true),
        ] {
            let mut module = parse_dxil_module(
                &structured_array_bitcode(false),
                Some((ShaderStage::Compute, 6, 6)),
                &[],
                &[],
            )
            .unwrap();
            let template = module.resources.remove(0);
            if let Some(shape) = shape {
                for class in [DxilResClass::Srv, DxilResClass::Uav] {
                    module.resources.push(DxilResDesc {
                        class,
                        reg: 0,
                        range_size: 1,
                        shape,
                        stride_bytes: stride,
                        ..template.clone()
                    });
                }
            }
            let f = module.entry_function.as_mut().unwrap();
            let (load, store) = if raw_ops {
                (DXOP_RAW_BUFFER_LOAD, DXOP_RAW_BUFFER_STORE)
            } else {
                (DXOP_BUFFER_LOAD, DXOP_BUFFER_STORE)
            };
            // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferstore
            let mask = if shape == Some(11) { 3 } else { 1 };
            let mut constant = |v: u32| {
                let id = f.values.len();
                f.values.push(LlvmValue {
                    ty: 1,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: 1,
                        val: LlvmConstant::Int(v.into()),
                    },
                });
                id
            };
            let [zero, one, four, create] = [0, 1, 4, DXOP_CREATE_HANDLE].map(&mut constant);
            let [ld, st, c0, c1, write_mask] = [load, store, index, offset, mask].map(constant);
            let srv = f.values.len();
            let uav = srv + 1;
            let call = |res_id, ret_ty, name: &str, args: &[usize]| IrInstruction::Call {
                res_id,
                ret_ty,
                callee_id: 0,
                callee_name: format!("dx.op.{name}"),
                args: args.to_vec(),
            };
            let mut read = vec![ld, srv, c0, c1];
            let x = uav + 2;
            let y = uav + 4;
            let mut write = vec![st, uav, c0, c1, x, zero, zero, zero, write_mask];
            let (read_name, write_name) = if raw_ops {
                read.extend([one, four]);
                write.push(four);
                ("rawBufferLoad.i32", "rawBufferStore.i32")
            } else {
                ("bufferLoad.i32", "bufferStore.i32")
            };
            let handle = |id, class| {
                call(
                    Some(id),
                    5,
                    "createHandle",
                    &[create, class, zero, zero, zero],
                )
            };
            let first_lane = |agg, res_id| IrInstruction::ExtractVal {
                res_id,
                ty: 1,
                agg,
                indices: vec![0],
            };
            let mut block = vec![
                handle(srv, zero),
                handle(uav, one),
                call(Some(uav + 1), 8, read_name, &read),
                first_lane(uav + 1, x),
            ];
            if mask == 3 {
                read[1] = uav;
                block.push(call(Some(uav + 3), 8, read_name, &read));
                block.push(first_lane(uav + 3, y));
                write[5] = y;
            }
            block.push(call(None, 0, write_name, &write));
            block.push(IrInstruction::Ret { val: None });
            f.blocks = vec![block];
            let mut ctx = DxilSpirvCtx::new(&module);
            ctx.lower_function(module.entry_function.as_ref().unwrap())
                .unwrap();
            let words = ctx.spv.finish();
            validate_spirv(&words).unwrap();
            let variant = format!("shape={shape:?}, c0={index}, c1={offset}, op={load}/{store}");
            // Follow only values that reach a store. Unused legacy load lanes can disappear.
            let addresses = buffer_word_addresses(&words, &variant);
            let mut sources = BTreeMap::new();
            let mut copies = Vec::new();
            for (op, a) in decode_spv_insts(&words) {
                match op {
                    OP_LOAD => {
                        sources.insert(a[1], addresses[&a[2]]);
                    }
                    OP_BITCAST if sources.contains_key(&a[2]) => {
                        sources.insert(a[1], sources[&a[2]]);
                    }
                    OP_STORE => copies.push((sources[&a[1]], addresses[&a[0]])),
                    _ => {}
                }
            }
            let mut expected = vec![((16, word), (64, word))];
            if mask == 3 {
                expected.push(((64, word), (64, word + 1)));
            }
            assert_eq!(copies, expected, "{variant}");
        }
    }

    #[test]
    fn dxil_structured_array_reflects_and_loads_each_member() {
        for annotate in [false, true] {
            let bc = structured_array_bitcode(annotate);
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bc);
            let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
            let container = parse_dxbc_container(&bytes).unwrap();
            let (_, _, reflection) = extract_dxil_spirv_bindings_and_wg(&container).unwrap();
            let (compiled, _) = compile_dxil_to_spirv(
                &bytes,
                "structured_array",
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            )
            .unwrap();
            assert_eq!(compiled.bindings, reflection);
            assert_eq!(reflection.len(), 2);
            for (srv, reg) in reflection.iter().zip([2, 3]) {
                assert_eq!(srv.kind, DxbcBindingKind::StructuredSrv);
                assert_eq!(
                    (srv.space, srv.register, srv.spirv_binding),
                    (0, reg, 16 + reg)
                );
                assert_eq!(srv.vec4_count_or_stride, 16, "t{reg}, annotate={annotate}");
            }
            let words = &compiled.spirv.words;
            let variant = format!("annotate={annotate}");
            assert_eq!(
                buffer_load_words(words, &variant),
                [(18, 5), (19, 5)],
                "{variant}, OpLoad binding and word"
            );
            let insts = decode_spv_insts(words);
            let mut queried = BTreeSet::new();
            for (_, length) in insts.iter().filter(|(op, _)| *op == OP_ARRAY_LENGTH) {
                let (_, decoration) = insts
                    .iter()
                    .find(|(op, a)| *op == OP_DECORATE && a[0] == length[2] && a[1] == DEC_BINDING)
                    .unwrap_or_else(|| {
                        panic!(
                            "{variant}, OpArrayLength missing Binding for %{}",
                            length[2]
                        )
                    });
                let binding = decoration[2];
                queried.insert(binding);
                let (_, division) = insts
                    .iter()
                    .find(|(op, a)| *op == OP_U_DIV && a[2] == length[1])
                    .unwrap_or_else(|| {
                        panic!(
                            "{variant}, binding {binding} missing OpUDiv for OpArrayLength %{}",
                            length[1]
                        )
                    });
                let (_, divisor) = insts
                    .iter()
                    .find(|(op, a)| *op == OP_CONSTANT && a[1] == division[3])
                    .unwrap_or_else(|| {
                        panic!(
                            "{variant}, binding {binding} missing OpConstant %{} for OpUDiv",
                            division[3]
                        )
                    });
                assert_eq!(
                    divisor[2], 4,
                    "{variant}, binding {binding} GetDimensions OpUDiv divisor %{}",
                    division[3]
                );
            }
            assert_eq!(
                queried,
                BTreeSet::from([18, 19]),
                "{variant}, OpArrayLength bindings"
            );
        }
    }

    #[test]
    fn dxil_structured_array_legacy_slots_are_sparse_and_space_scoped() {
        for (base, count, reg, stride) in [
            (2, 1, 2, 4),
            (2, 2, 3, 4),
            (0, 3, 0, 8),
            (4, 3, 5, 12),
            (7, 3, 9, 16),
            (u32::MAX - 2, 3, u32::MAX, 32),
            (2, u32::MAX, u32::MAX, 16),
            (0, u32::MAX, u32::MAX, 16),
        ] {
            let mut module = parse_dxil_module(
                &structured_array_bitcode(false),
                Some((ShaderStage::Compute, 6, 6)),
                &[],
                &[],
            )
            .unwrap();
            let srv = &mut module.resources[0];
            srv.reg = base;
            srv.range_size = count;
            srv.stride_bytes = stride;
            // Keep a ByteAddressBuffer at the very same register in space 1.
            let raw = DxilResDesc {
                range_id: 1,
                space: 1,
                shape: 11,
                stride_bytes: 4,
                ..srv.clone()
            };
            module.resources.push(raw);
            let f = module.entry_function.as_mut().unwrap();
            let mut constant = |v: u32| {
                let id = f.values.len();
                f.values.push(LlvmValue {
                    ty: 1,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: 1,
                        val: LlvmConstant::Int(v.into()),
                    },
                });
                id
            };
            let [zero, one, four, index, create, load] =
                [0, 1, 4, reg, DXOP_CREATE_HANDLE, DXOP_RAW_BUFFER_LOAD].map(&mut constant);
            let h = f.values.len();
            let call = |id, ret_ty, name: &str, args: &[usize]| IrInstruction::Call {
                res_id: Some(id),
                ret_ty,
                callee_id: 0,
                callee_name: format!("dx.op.{name}"),
                args: args.to_vec(),
            };
            f.blocks = vec![vec![
                call(h, 5, "createHandle", &[create, zero, zero, index, zero]),
                call(
                    h + 1,
                    8,
                    "rawBufferLoad.i32",
                    &[load, h, one, zero, one, four],
                ),
                call(h + 2, 5, "createHandle", &[create, zero, one, index, zero]),
                call(
                    h + 3,
                    8,
                    "rawBufferLoad.i32",
                    &[load, h + 2, four, zero, one, four],
                ),
                IrInstruction::Ret { val: None },
            ]];
            let slots = resolve_dxil_resource_slots_scoped(
                &module.resources,
                Some(f),
                false,
                &BTreeMap::new(),
            )
            .unwrap();
            assert!(slots.tex_slots.is_empty());
            assert_eq!(slots.srv_buf_slots.len(), if base == reg { 2 } else { 4 });
            assert_eq!(slots.srv_buf_slots[&(0, reg)], (stride, Some(12)));
            assert_eq!(slots.srv_buf_slots[&(1, reg)], (4, Some(11)));

            let reflected = collect_dxil_bindings(&module).unwrap();
            let binding = |space| {
                reflected
                    .iter()
                    .find(|b| b.space == space && b.register == reg)
                    .unwrap()
                    .spirv_binding
            };
            assert_ne!(binding(0), binding(1));
            let mut ctx = DxilSpirvCtx::new(&module);
            ctx.lower_function(module.entry_function.as_ref().unwrap())
                .unwrap();
            let words = ctx.spv.finish();
            validate_spirv(&words).unwrap();
            assert_eq!(
                buffer_load_words(&words, &format!("legacy t{reg}, stride={stride}")),
                [(binding(0), stride / 4), (binding(1), 1)]
            );
        }
    }

    #[test]
    fn dxil_sm66_resbind_ballot_extractval_structured_stride_mask_and_gs_per_vertex_block() {
        // 1. decode_dxil_res_bind & decode_dxil_resource_properties helpers.
        let vals = vec![
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(2),
                },
            }, // 0: lower=2
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(5),
                },
            }, // 1: upper=5
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(0),
                },
            }, // 2: space=0
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(1),
                },
            }, // 3: resClass=1 (UAV)
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Aggregate(vec![0, 1, 2, 3]),
                },
            }, // 4: ResBind
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(12),
                },
            }, // 5: word0=StructuredBuffer(12)
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Int(16),
                },
            }, // 6: word1=structStride=16
            LlvmValue {
                ty: 0,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 0,
                    val: LlvmConstant::Aggregate(vec![5, 6]),
                },
            }, // 7: ResourceProperties
        ];
        assert_eq!(decode_dxil_res_bind(4, &vals).unwrap(), (2, 5, 0, 1));
        assert_eq!(decode_dxil_resource_properties(7, &vals), Some((12, 16)));

        // 2. SM6.6 compute shader using:
        //    - createHandleFromBinding(217, %dx.types.ResBind{0,0,0,0}, 0, false) for StructuredBuffer t0 (stride=16)
        //    - rawBufferLoad(139, h, idx=1, off=4, mask=1, align=4) -> must emit OpIMul (stride) & only 1 SSBO OpLoad!
        //    - waveActiveBallot(116, true) + extractvalue %dx.types.fouri32 %b, 0 -> must emit OpCompositeExtract!
        let mut w = BitcodeWriter::new();
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4: %dx.types.Handle
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 2]); // 5: %dx.types.ResBind
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 6: %dx.types.fouri32
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 1]); // 7: %dx.types.ResRet.i32
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: void()
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 5, 1, 3]); // 9: createHandleFromBinding
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 4, 1, 1, 2, 1]); // 10: rawBufferLoad.i32
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 3]); // 11: waveActiveBallot
        w.end_subblock(4, tb);

        // Functions: 0=main, 1=createHandleFromBinding, 2=rawBufferLoad.i32, 3=waveActiveBallot
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]);
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]);
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]);
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]);

        // Constants starting at val_id 4:
        // 4:i32 0, 5:i32 1, 6:i32 4, 7:i32 12, 8:i32 16, 9:i32 116(ballot), 10:i32 139(rawLoad), 11:i32 217(createFromBinding)
        // 12:i8 0, 13:i8 1, 14:i1 0, 15:i1 1, 16:ResBind{0,0,0,0}
        let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        for iv in [0i64, 1, 4, 12, 16, 116, 139, 217] {
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
        }
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 12: i8 0 (SRV)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 13: i8 1 (mask=1)
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 14: i1 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(-1)]); // 15: i1 1
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]);
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &[4, 4, 4, 12]); // 16: ResBind{0,0,0,SRV}
        w.end_subblock(4, cb);
        // 17: groupshared i32 sink so rawBufferLoad and ballot extracts remain live
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);

        let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, sname) in [
            (0u64, "main"),
            (1, "dx.op.createHandleFromBinding"),
            (2, "dx.op.rawBufferLoad.i32"),
            (3, "dx.op.waveActiveBallot"),
        ] {
            let mut ops = vec![vid];
            ops.extend(sname.bytes().map(u64::from));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, vst);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = 18usize;
        let rel = |c: usize, id: usize| (c - id) as u64;
        // 18: load dynamic element index from groupshared val 17 so stride multiply isn't const-folded
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 17), 1, 0, 0]);
        let dyn_idx = cur;
        cur += 1;
        // 19: h = createHandleFromBinding(217, ResBind{0,0,0,0}, 0, false)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 11),
                rel(cur, 16),
                rel(cur, 4),
                rel(cur, 14),
            ],
        );
        let h_srv = cur;
        cur += 1;
        // 20: ret = rawBufferLoad(139, h_srv, idx=dyn_idx, off=4, mask=1, align=4)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 2),
                rel(cur, 10),
                rel(cur, h_srv),
                rel(cur, dyn_idx),
                rel(cur, 6),
                rel(cur, 13),
                rel(cur, 6),
            ],
        );
        let load_ret = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, load_ret), 0]);
        let mut acc = cur;
        cur += 1;
        // ballot = waveActiveBallot(116, true)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 3), rel(cur, 9), rel(cur, 15)],
        );
        let ballot_v = cur;
        cur += 1;
        // Exercise all four uint32 words of the WaveActiveBallot result.
        for word in 0..4 {
            w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ballot_v), word]);
            let w_id = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, acc), rel(cur, w_id), 0]);
            acc = cur;
            cur += 1;
        }
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, 17), rel(cur, acc), 0, 0],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);

        // Minimal dx.resources metadata declaring SRV t0 as StructuredBuffer (shape=12) with stride=16.
        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "t0"); // md 0
        w.write_unabbrev(4, METADATA_VALUE, &[1, 4]); // md 1: i32 0
        w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // md 2: i32 1
        w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 3: i32 12 (StructuredBuffer)
        w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 4: i32 16 (stride)
                                                      // md 5: srv0 = [range_id=0, null, "t0", space=0, reg=0, size=1, shape=12, sample=0, props=[1, 16]]
        w.write_unabbrev(4, METADATA_NODE, &[3, 5]); // md 5: [1 (stride tag), 16]
        w.write_unabbrev(4, METADATA_NODE, &[2, 0, 1, 2, 2, 3, 4, 2, 6]); // md 6: srv0
        w.write_unabbrev(4, METADATA_NODE, &[7]); // md 7: srvs list
        w.write_unabbrev(4, METADATA_NODE, &[8, 0, 0, 0]); // md 8: dx.resources
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[8]);
        w.end_subblock(4, mdb);
        w.end_subblock(2, mb);

        let bc = w.finish();
        let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bc);
        let container_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
        let container = parse_dxbc_container(&container_bytes).expect("parse SM6.6 container");
        let lowered =
            lower_dxil_container_to_spirv(&container, "dxil_sm66_spec", WaveTarget::Wave32, None)
                .expect("lower SM6.6 compute");
        validate_spirv(&lowered.spirv.words).expect("valid SM6.6 SPIR-V");

        let mut saw_imul = false;
        let mut access_ptrs = BTreeSet::new();
        let mut ssbo_load_count = 0usize;
        let mut ballot_id = 0u32;
        let mut extracted_words = Vec::new();
        let mut idx = 5usize;
        while idx < lowered.spirv.words.len() {
            let hdr = lowered.spirv.words[idx];
            let wc = ((hdr >> 16) as usize).max(1);
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_I_MUL {
                saw_imul = true;
            } else if op == OP_ACCESS_CHAIN && wc >= 3 {
                access_ptrs.insert(lowered.spirv.words[idx + 2]);
            } else if op == OP_LOAD
                && wc >= 4
                && access_ptrs.contains(&lowered.spirv.words[idx + 3])
            {
                ssbo_load_count += 1;
            } else if op == OP_GROUP_NON_UNIFORM_BALLOT && wc >= 3 {
                ballot_id = lowered.spirv.words[idx + 2];
            } else if op == OP_COMPOSITE_EXTRACT
                && wc >= 5
                && ballot_id != 0
                && lowered.spirv.words[idx + 3] == ballot_id
            {
                extracted_words.push(lowered.spirv.words[idx + 4]);
            }
            idx += wc;
        }
        assert!(
            saw_imul,
            "StructuredBuffer rawBufferLoad must emit OpIMul stride"
        );
        assert_eq!(
            ssbo_load_count, 1,
            "rawBufferLoad mask=1 must only issue 1 SSBO OpLoad"
        );
        assert_eq!(extracted_words, [0, 1, 2, 3]);

        // 3. DXIL Geometry Shader with SV_Position input must use Block-decorated OpTypeStruct
        //    (OpMemberDecorate BuiltIn Position) per Vulkan VUID-Position-Position-04321.
        let mut gw = BitcodeWriter::new();
        let gmb = gw.enter_subblock(2, MODULE_BLOCK_ID, 4);
        gw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let gtb = gw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        gw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[2]);
        gw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        gw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 1: void()
        gw.end_subblock(4, gtb);
        gw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[1, 0, 0, 0]);
        let gvst = gw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        let mut gops = vec![0u64];
        gops.extend(b"main".iter().map(|&b| u64::from(b)));
        gw.write_unabbrev(4, VST_CODE_ENTRY, &gops);
        gw.end_subblock(4, gvst);
        let gfb = gw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        gw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        gw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        gw.end_subblock(4, gfb);
        gw.end_subblock(2, gmb);
        let gs_bc = gw.finish();
        let gs_dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Geometry, 6, 0, &gs_bc);
        let gs_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &gs_dxil_chunk)]);
        let mut gs_with_pos = parse_dxbc_container(&gs_bytes).expect("parse GS container");
        gs_with_pos
            .input_signature
            .push(crate::dxbc::DxbcSignatureElement {
                semantic_name: "SV_POSITION".to_owned(),
                semantic_index: 0,
                system_value_type: 1,
                component_type: 3,
                register: 0,
                mask: 0x0F,
                rw_mask: 0x0F,
            });
        let gs_spv =
            lower_dxil_container_to_spirv(&gs_with_pos, "dxil_gs_pos", WaveTarget::Wave32, None)
                .expect("lower DXIL GS with SV_Position");
        validate_spirv(&gs_spv.spirv.words).expect("valid DXIL GS SPIR-V");
        let mut saw_member_pos = false;
        let mut idx = 5usize;
        while idx < gs_spv.spirv.words.len() {
            let hdr = gs_spv.spirv.words[idx];
            let wc = ((hdr >> 16) as usize).max(1);
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_MEMBER_DECORATE
                && wc >= 5
                && gs_spv.spirv.words[idx + 3] == DEC_BUILTIN
                && gs_spv.spirv.words[idx + 4] == BUILTIN_POSITION
            {
                saw_member_pos = true;
            }
            idx += wc;
        }
        assert!(
            saw_member_pos,
            "GS Input BuiltIn Position must use OpMemberDecorate on a Block struct"
        );
    }

    #[test]
    fn dxil_ms_6_5_and_as_6_5_lower_to_valid_mesh_shader_spirv() {
        // 1. Amplification Shader (`as_6_5`, prog=14) exercising threadId, wavePrefixBitCount(136),
        //    waveAllBitCount(135), addrspace(3) payload promotion -> TaskPayloadWorkgroupEXT, and dispatchMesh(173).
        let mut aw = BitcodeWriter::new();
        let amb = aw.enter_subblock(2, MODULE_BLOCK_ID, 4);
        aw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let atb = aw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        aw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
        aw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
        aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 1: i1
        aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
        aw.write_unabbrev(4, TYPE_CODE_ARRAY, &[32, 2]); // 3: [32 x i32]
        write_str_rec(&mut aw, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
        aw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 4: %struct.Payload
        aw.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 3]); // 5: %struct.Payload addrspace(3)*
        aw.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 6: i32 addrspace(3)*
        aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
        aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 8: i32 (i32, i32) [threadId]
        aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 1]); // 9: i32 (i32, i1) [waveBitCount]
        aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 5]); // 10: void (i32,i32,i32,i32,Payload addrspace(3)*)
        aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 11: i8
        aw.end_subblock(4, atb);

        // Module values:
        // 0: s_Payload (global addrspace(3) %struct.Payload, flags = (3<<2)|2 = 14)
        aw.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 14, 0, 0]);
        // 1: @main
        aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]);
        // 2: @dx.op.threadId.i32
        aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]);
        // 3: @dx.op.wavePrefixOp
        aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]);
        // 4: @dx.op.waveAllOp
        aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]);
        // 5: @dx.op.dispatchMesh.struct.Payload
        aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]);

        let acb = aw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        aw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 6: 0
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 7: 1
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 8: 93
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(135)]); // 9: 135
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(136)]); // 10: 136
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(173)]); // 11: 173
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 12: 32
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(128)]); // 13: 128
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 14: 6
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 15: 5
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 16: 10
        aw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i1
        aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 17: true
        aw.end_subblock(4, acb);

        let avst = aw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for &(vid, sname) in &[
            (0u64, "s_Payload"),
            (1, "main"),
            (2, "dx.op.threadId.i32"),
            (3, "dx.op.wavePrefixOp"),
            (4, "dx.op.waveAllOp"),
            (5, "dx.op.dispatchMesh.struct.Payload"),
        ] {
            let mut ops = vec![vid];
            ops.extend(sname.bytes().map(u64::from));
            aw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        aw.end_subblock(4, avst);

        let afb = aw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        aw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut acur = 18usize;
        let arel = |c: usize, id: usize| (c - id) as u64;
        // 18: dtid = threadId(93, 0)
        aw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, arel(acur, 2), arel(acur, 8), arel(acur, 6)],
        );
        let dtid = acur;
        acur += 1;
        // 19: prefix = wavePrefixOp(136, true)
        aw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, arel(acur, 3), arel(acur, 10), arel(acur, 17)],
        );
        let prefix = acur;
        acur += 1;
        // 20: gep s_Payload, 0, 0, prefix
        aw.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[
                1,
                4,
                arel(acur, 0),
                arel(acur, 6),
                arel(acur, 6),
                arel(acur, prefix),
            ],
        );
        let p_slot = acur;
        acur += 1;
        // store dtid -> p_slot
        aw.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[arel(acur, p_slot), arel(acur, dtid), 0, 0],
        );
        // 21: total = waveAllOp(135, true)
        aw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, arel(acur, 4), arel(acur, 9), arel(acur, 17)],
        );
        let total = acur;
        acur += 1;
        // dispatchMesh(173, total, 1, 1, s_Payload)
        aw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                arel(acur, 5),
                arel(acur, 11),
                arel(acur, total),
                arel(acur, 7),
                arel(acur, 7),
                arel(acur, 0),
            ],
        );
        aw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        aw.end_subblock(4, afb);

        // AS Metadata
        let amdb = aw.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut aw, 4, METADATA_STRING, "as"); // md 0 (1-based)
        aw.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // md 1: i32 6
        aw.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // md 2: i32 5
        aw.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: !{"as", 6, 5}
        write_str_rec(&mut aw, 4, METADATA_STRING, "main"); // md 4
        aw.write_unabbrev(4, METADATA_VALUE, &[7, 1]); // md 5: @main
        aw.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // md 6: i32 32
        aw.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 7: i32 1
        aw.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // md 8: i32 10 (kDxilASStateTag)
        aw.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // md 9: i32 128
        aw.write_unabbrev(4, METADATA_NODE, &[7, 8, 8]); // md 10: !{32, 1, 1}
        aw.write_unabbrev(4, METADATA_NODE, &[11, 10]); // md 11: !{!{32,1,1}, 128}
        aw.write_unabbrev(4, METADATA_NODE, &[9, 12]); // md 12: !{10, md11}
        aw.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 13]); // md 13: ep
        write_str_rec(&mut aw, 4, METADATA_NAME, "dx.shaderModel");
        aw.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        write_str_rec(&mut aw, 4, METADATA_NAME, "dx.entryPoints");
        aw.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
        aw.end_subblock(4, amdb);
        aw.end_subblock(2, amb);

        let as_bc = aw.finish();
        let as_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Amplification, 6, 5, &as_bc);
        let as_container_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &as_chunk)]);
        let as_container = parse_dxbc_container(&as_container_bytes).expect("parse AS container");
        let as_spv =
            lower_dxil_container_to_spirv(&as_container, "dxil_as_6_5", WaveTarget::Wave32, None)
                .expect("lower DXIL as_6_5");
        assert_eq!(as_spv.stage, ShaderStage::Amplification);
        assert_eq!(as_spv.workgroup_size, [32, 1, 1]);
        validate_spirv(&as_spv.spirv.words).expect("valid DXIL as_6_5 SPIR-V");

        let mut saw_task_ep = false;
        let mut saw_mesh_cap = false;
        let mut saw_ballot_cnt = 0usize;
        let mut saw_task_payload_var = false;
        let mut saw_emit_tasks = false;
        let mut aidx = 5usize;
        while aidx < as_spv.spirv.words.len() {
            let hdr = as_spv.spirv.words[aidx];
            let wc = ((hdr >> 16) as usize).max(1);
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_CAPABILITY
                && as_spv.spirv.words.get(aidx + 1) == Some(&CAP_MESH_SHADING_EXT)
            {
                saw_mesh_cap = true;
            } else if op == OP_ENTRY_POINT
                && as_spv.spirv.words.get(aidx + 1) == Some(&EXEC_MODEL_TASK_EXT)
            {
                saw_task_ep = true;
            } else if op == OP_VARIABLE
                && as_spv.spirv.words.get(aidx + 3) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT)
            {
                saw_task_payload_var = true;
            } else if op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT {
                saw_ballot_cnt += 1;
            } else if op == OP_EMIT_MESH_TASKS_EXT {
                saw_emit_tasks = true;
            }
            aidx += wc;
        }
        assert!(saw_mesh_cap && saw_task_ep && saw_task_payload_var && saw_emit_tasks);
        assert_eq!(
            saw_ballot_cnt, 2,
            "must lower both WavePrefixBitCount and WaveAllBitCount"
        );

        // 2. Mesh Shader (`ms_6_5`, prog=13) with getMeshPayload(170), setMeshOutputCounts(168),
        //    storeVertexOutput(171) [SV_Position + Flat int COLOR0], storePrimitiveOutput(172) [PerPrimitive], emitIndices(169).
        let mut mw = BitcodeWriter::new();
        let mmb = mw.enter_subblock(2, MODULE_BLOCK_ID, 4);
        mw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
        let mtb = mw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        mw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
        mw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
        mw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: float
        mw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
        mw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
        mw.write_unabbrev(4, TYPE_CODE_ARRAY, &[32, 2]); // 4: [32 x i32]
        write_str_rec(&mut mw, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
        mw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5: %struct.Payload
        mw.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 6: %struct.Payload*
        mw.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 7: i32*
        mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: void ()
        mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2]); // 9: %struct.Payload* (i32) [getMeshPayload]
        mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 10: void (i32, i32, i32) [setMeshOutputCounts]
        mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 11: void (i32,i32,i32,i32,i32) [emitIndices]
        mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1, 2]); // 12: void (i32,i32,i32,i8,float,i32) [storeOutput.f32]
        mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 2, 2]); // 13: void (i32,i32,i32,i8,i32,i32) [storeOutput.i32]
        mw.end_subblock(4, mtb);

        mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]); // 0: @main
        mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 1: getMeshPayload
        mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 2: setMeshOutputCounts
        mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 3: emitIndices
        mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 4: storeVertexOutput.f32
        mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 5: storeVertexOutput.i32
        mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 6: storePrimitiveOutput.f32

        let mcb = mw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        mw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: 0
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: 1
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 9: 2
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 10: 3
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 11: 6
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 12: 5
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 13: 9 (kDxilMSStateTag / float comp)
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(64)]); // 14: 64
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(126)]); // 15: 126
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(128)]); // 16: 128
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(168)]); // 17: 168
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(169)]); // 18: 169
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(170)]); // 19: 170
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(171)]); // 20: 171
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(172)]); // 21: 172
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 22: 4 (interp / row)
        mw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
        mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 23: i8 0
        mw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
        mw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 24: 1.0f
        mw.end_subblock(4, mcb);

        let mvst = mw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for &(vid, sname) in &[
            (0u64, "main"),
            (1, "dx.op.getMeshPayload.struct.Payload"),
            (2, "dx.op.setMeshOutputCounts"),
            (3, "dx.op.emitIndices"),
            (4, "dx.op.storeVertexOutput.f32"),
            (5, "dx.op.storeVertexOutput.i32"),
            (6, "dx.op.storePrimitiveOutput.f32"),
        ] {
            let mut ops = vec![vid];
            ops.extend(sname.bytes().map(u64::from));
            mw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        mw.end_subblock(4, mvst);

        let mfb = mw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        mw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut mcur = 25usize;
        let mrel = |c: usize, id: usize| (c - id) as u64;
        // 25: payload = getMeshPayload(170)
        mw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, mrel(mcur, 1), mrel(mcur, 19)],
        );
        let pl = mcur;
        mcur += 1;
        // 26: elem_ptr = gep payload, 0, 0, 0
        mw.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[
                1,
                5,
                mrel(mcur, pl),
                mrel(mcur, 7),
                mrel(mcur, 7),
                mrel(mcur, 7),
            ],
        );
        let elem_ptr = mcur;
        mcur += 1;
        // 27: meshlet_idx = load elem_ptr
        mw.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[mrel(mcur, elem_ptr), 0, 0]);
        let m_idx = mcur;
        mcur += 1;
        // setMeshOutputCounts(168, 3, 1)
        mw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                mrel(mcur, 2),
                mrel(mcur, 17),
                mrel(mcur, 10),
                mrel(mcur, 8),
            ],
        );
        // storeVertexOutput.f32(171, sig=0[SV_Pos], row=0, col=0, val=1.0, vtx=0)
        mw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                mrel(mcur, 4),
                mrel(mcur, 20),
                mrel(mcur, 7),
                mrel(mcur, 7),
                mrel(mcur, 23),
                mrel(mcur, 24),
                mrel(mcur, 7),
            ],
        );
        // storeVertexOutput.i32(171, sig=1[COLOR0], row=0, col=0, val=m_idx, vtx=0)
        mw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                mrel(mcur, 5),
                mrel(mcur, 20),
                mrel(mcur, 8),
                mrel(mcur, 7),
                mrel(mcur, 23),
                mrel(mcur, m_idx),
                mrel(mcur, 7),
            ],
        );
        // storePrimitiveOutput.f32(172, sig=0[PRIMCOLOR], row=0, col=0, val=1.0, prim=0)
        mw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                mrel(mcur, 6),
                mrel(mcur, 21),
                mrel(mcur, 7),
                mrel(mcur, 7),
                mrel(mcur, 23),
                mrel(mcur, 24),
                mrel(mcur, 7),
            ],
        );
        // emitIndices(169, 0, 0, 1, 2)
        mw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                mrel(mcur, 3),
                mrel(mcur, 18),
                mrel(mcur, 7),
                mrel(mcur, 7),
                mrel(mcur, 8),
                mrel(mcur, 9),
            ],
        );
        mw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        mw.end_subblock(4, mfb);

        // MS Metadata including vertex sigs (SV_Position + uint COLOR0) & primitive sig (PRIMCOLOR) & kDxilMSStateTag(9)
        let mmdb = mw.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut mw, 4, METADATA_STRING, "ms"); // md 0 (1-based: 1)
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // md 1 (2): i32 6
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // md 2 (3): i32 5
        mw.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3 (4): !{"ms", 6, 5}
        write_str_rec(&mut mw, 4, METADATA_STRING, "main"); // md 4 (5)
        mw.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 5 (6): @main
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 6 (7): i32 0
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 7 (8): i32 1
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // md 8 (9): i32 2
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // md 9 (10): i32 3
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // md 10 (11): i32 5 (U32 comp_type)
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // md 11 (12): i32 9 (F32 comp_type / MSStateTag)
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 22]); // md 12 (13): i32 4 (Flat / rows=4)
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // md 13 (14): i32 64
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // md 14 (15): i32 126
        mw.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // md 15 (16): i32 128
        write_str_rec(&mut mw, 4, METADATA_STRING, "SV_Position"); // md 16 (17)
        write_str_rec(&mut mw, 4, METADATA_STRING, "COLOR"); // md 17 (18)
        write_str_rec(&mut mw, 4, METADATA_STRING, "PRIMCOLOR"); // md 18 (19)
        mw.write_unabbrev(4, METADATA_NODE, &[7]); // md 19 (20): !{0} sem idx
                                                   // sig 0: SV_Position: [sig=0(7), name=17, comp=9(12), semkind=3(10), idx={0}(20), interp=4(13), rows=1(8), cols=4(13), srow=0(7), scol=0(7)]
        mw.write_unabbrev(4, METADATA_NODE, &[7, 17, 12, 10, 20, 13, 8, 13, 7, 7]); // md 20 (21)
                                                                                    // sig 1: COLOR0 (uint U32=5(11), start_row=1(8)):
        mw.write_unabbrev(4, METADATA_NODE, &[8, 18, 11, 7, 20, 8, 8, 8, 8, 7]); // md 21 (22)
                                                                                 // prim sig 0: PRIMCOLOR (float F32=9(12), start_row=2(9)):
        mw.write_unabbrev(4, METADATA_NODE, &[7, 19, 12, 7, 20, 13, 8, 13, 9, 7]); // md 22 (23)
        mw.write_unabbrev(4, METADATA_NODE, &[21, 22]); // md 23 (24): vtx_out_list
        mw.write_unabbrev(4, METADATA_NODE, &[23]); // md 24 (25): prim_out_list
        mw.write_unabbrev(4, METADATA_NODE, &[0, 24, 25]); // md 25 (26): !{null, vtx, prim}
        mw.write_unabbrev(4, METADATA_NODE, &[16, 8, 8]); // md 26 (27): !{128, 1, 1}
        mw.write_unabbrev(4, METADATA_NODE, &[27, 14, 15, 9, 16]); // md 27 (28): !{!{128,1,1}, 64, 126, 2, 128}
        mw.write_unabbrev(4, METADATA_NODE, &[12, 28]); // md 28 (29): !{9, md27}
        mw.write_unabbrev(4, METADATA_NODE, &[6, 5, 26, 0, 29]); // md 29 (30): ep
        write_str_rec(&mut mw, 4, METADATA_NAME, "dx.shaderModel");
        mw.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        write_str_rec(&mut mw, 4, METADATA_NAME, "dx.entryPoints");
        mw.write_unabbrev(4, METADATA_NAMED_NODE, &[29]);
        mw.end_subblock(4, mmdb);
        mw.end_subblock(2, mmb);

        let ms_bc = mw.finish();
        let ms_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Mesh, 6, 5, &ms_bc);
        let ms_container_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &ms_chunk)]);
        let ms_container = parse_dxbc_container(&ms_container_bytes).expect("parse MS container");
        let ms_spv =
            lower_dxil_container_to_spirv(&ms_container, "dxil_ms_6_5", WaveTarget::Wave32, None)
                .expect("lower DXIL ms_6_5");
        assert_eq!(ms_spv.stage, ShaderStage::Mesh);
        assert_eq!(ms_spv.workgroup_size, [128, 1, 1]);
        validate_spirv(&ms_spv.spirv.words).expect("valid DXIL ms_6_5 SPIR-V");

        let mut saw_mesh_ep = false;
        let mut saw_set_outputs = false;
        let mut saw_per_prim = false;
        let mut saw_flat = false;
        let mut saw_tri_indices = false;
        let mut saw_payload_var = false;
        let mut midx = 5usize;
        while midx < ms_spv.spirv.words.len() {
            let hdr = ms_spv.spirv.words[midx];
            let wc = ((hdr >> 16) as usize).max(1);
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_ENTRY_POINT
                && ms_spv.spirv.words.get(midx + 1) == Some(&EXEC_MODEL_MESH_EXT)
            {
                saw_mesh_ep = true;
            } else if op == OP_SET_MESH_OUTPUTS_EXT {
                saw_set_outputs = true;
            } else if op == OP_DECORATE
                && ms_spv.spirv.words.get(midx + 2) == Some(&DEC_PER_PRIMITIVE_EXT)
            {
                saw_per_prim = true;
            } else if op == OP_DECORATE && ms_spv.spirv.words.get(midx + 2) == Some(&DEC_FLAT) {
                saw_flat = true;
            } else if op == OP_DECORATE
                && ms_spv.spirv.words.get(midx + 2) == Some(&DEC_BUILTIN)
                && ms_spv.spirv.words.get(midx + 3) == Some(&BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT)
            {
                saw_tri_indices = true;
            } else if op == OP_VARIABLE
                && ms_spv.spirv.words.get(midx + 3) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT)
            {
                saw_payload_var = true;
            }
            midx += wc;
        }
        assert!(
            saw_mesh_ep
                && saw_set_outputs
                && saw_per_prim
                && saw_flat
                && saw_tri_indices
                && saw_payload_var,
            "missing MeshEXT SPIR-V emission items: ep={saw_mesh_ep} set={saw_set_outputs} per_prim={saw_per_prim} flat={saw_flat} tri={saw_tri_indices} payload={saw_payload_var}"
        );
    }

    #[test]
    fn dxil_sm6_quad_swap_and_quad_broadcast_emit_valid_spirv() {
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);

        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 3: float
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 1, 1, 2, 1]); // 5: loadInput.f32
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 3, 2]); // 6: quadOp.f32(i32, f32, i8)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 3, 1]); // 7: quadReadLaneAt.f32(i32, f32, i32)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 2, 3]); // 8: storeOutput.f32
        w.end_subblock(4, tb);

        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0 ps_main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1 loadInput.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2 quadOp.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3 quadReadLaneAt.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 4 storeOutput.f32

        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5: i32 6
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 6: i32 0
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0usize, "ps_main"),
            (1, "dx.op.loadInput.f32"),
            (2, "dx.op.quadOp.f32"),
            (3, "dx.op.quadReadLaneAt.f32"),
            (4, "dx.op.storeOutput.f32"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // 0 (1-based: 1)
        w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // 1 (2): i32 6
        w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // 2 (3): i32 0
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3 (4): {"ps", 6, 0}
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 4 (5): entry tuple
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[5]);
        w.end_subblock(4, mdb);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 7: LOAD_INPUT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 8: STORE_OUTPUT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(123)]); // 9: QUAD_OP
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(122)]); // 10: QUAD_READ_LANE_AT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 11: i32 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 12: i32 3 (lane 3)
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 13: i8 0 (col / ReadAcrossX)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 14: i8 1 (ReadAcrossY)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 15: i8 2 (ReadAcrossDiagonal)
        w.end_subblock(4, fcb);

        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 16: x = loadInput(4, sig=0, row=0, col=0, vertex=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(16, 1),
                rel(16, 7),
                rel(16, 11),
                rel(16, 11),
                rel(16, 13),
                rel(16, 11),
            ],
        );
        // Inst 17: qx = quadOp(123, x, 0=Horizontal)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(17, 2), rel(17, 9), rel(17, 16), rel(17, 13)],
        );
        // Inst 18: qy = quadOp(123, qx, 1=Vertical)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(18, 2), rel(18, 9), rel(18, 17), rel(18, 14)],
        );
        // Inst 19: qd = quadOp(123, qy, 2=Diagonal)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(19, 2), rel(19, 9), rel(19, 18), rel(19, 15)],
        );
        // Inst 20: qb = quadReadLaneAt(122, qd, 3)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(20, 3), rel(20, 10), rel(20, 19), rel(20, 12)],
        );
        // Inst 21: storeOutput(5, sig=0, row=0, col=0, qb)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(21, 4),
                rel(21, 8),
                rel(21, 11),
                rel(21, 11),
                rel(21, 13),
                rel(21, 20),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);

        let raw_bc = w.finish();
        let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &raw_bc);
        let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
        let (compiled, _) = compile_dxil_to_spirv(
            &dxbc,
            "sm6_quad_ps",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile SM6.0 quad intrinsics pixel shader");
        assert_eq!(compiled.stage, ShaderStage::Fragment);
        validate_spirv(&compiled.spirv.words).expect("valid SM6.0 quad SPIR-V");

        let mut saw_quad_cap = false;
        let mut quad_swap_count = 0usize;
        let mut quad_bcast_count = 0usize;
        let mut idx = 5usize;
        while idx < compiled.spirv.words.len() {
            let hdr = compiled.spirv.words[idx];
            let wc = ((hdr >> 16) as usize).max(1);
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_CAPABILITY
                && compiled.spirv.words.get(idx + 1) == Some(&CAP_GROUP_NON_UNIFORM_QUAD)
            {
                saw_quad_cap = true;
            } else if op == OP_GROUP_NON_UNIFORM_QUAD_SWAP {
                quad_swap_count += 1;
            } else if op == OP_GROUP_NON_UNIFORM_QUAD_BROADCAST {
                quad_bcast_count += 1;
            }
            idx += wc;
        }
        assert!(
            saw_quad_cap && quad_swap_count == 3 && quad_bcast_count == 1,
            "expected Quad cap + 3 swaps + 1 broadcast: cap={saw_quad_cap} swaps={quad_swap_count} bcast={quad_bcast_count}"
        );
    }

    #[test]
    fn dxil_sm6_switch_absolute_case_constants_with_relative_ids() {
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
        w.end_subblock(3, bi);

        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]); // use_relative = true

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[6]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 3: void()
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1, 2, 1]); // 4: loadInput.i32
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 2, 1]); // 5: storeOutput.i32
        w.end_subblock(4, tb);

        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[3, 0, 0, 0]); // 0 ps_main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 1, 0]); // 1 loadInput.i32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 2 storeOutput.i32

        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 3: 6
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 4: 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 5: case 2
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6: case 5
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 7: case 9
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8: LOAD_INPUT
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 9: STORE_OUTPUT
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 10: i8 0
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (0usize, "ps_main"),
            (1, "dx.op.loadInput.i32"),
            (2, "dx.op.storeOutput.i32"),
        ] {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "ps");
        w.write_unabbrev(4, METADATA_VALUE, &[1, 3]);
        w.write_unabbrev(4, METADATA_VALUE, &[1, 4]);
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]);
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]);
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[5]);
        w.end_subblock(4, mdb);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[6]);
        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Inst 11 (bb0): cond = loadInput(4, sig=0, row=0, col=0, undef=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(11, 1),
                rel(11, 8),
                rel(11, 4),
                rel(11, 4),
                rel(11, 10),
                rel(11, 4),
            ],
        );
        // Terminator (bb0): switch i32 %cond, label %bb4 [ i32 2 -> 1, i32 5 -> 2, i32 9 -> 3 ]
        // cond uses relative ID (cur_val_id=12 -> rel=1 -> 11); case constants use absolute IDs (5, 6, 7).
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_SWITCH,
            &[1, rel(12, 11), 4, 5, 1, 6, 2, 7, 3],
        );
        // bb1, bb2, bb3, bb4 -> br bb5
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[5]);
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[5]);
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[5]);
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[5]);
        // Inst 12 (bb5): %phi = phi [5, bb1], [6, bb2], [7, bb3], [4, bb4]
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_PHI,
            &[
                1,
                encode_signed_vbr((12isize - 5isize) as i64),
                1,
                encode_signed_vbr((12isize - 6isize) as i64),
                2,
                encode_signed_vbr((12isize - 7isize) as i64),
                3,
                encode_signed_vbr((12isize - 4isize) as i64),
                4,
            ],
        );
        // Inst 13 (bb5): storeOutput(5, sig=0, row=0, col=0, phi)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(13, 2),
                rel(13, 9),
                rel(13, 4),
                rel(13, 4),
                rel(13, 10),
                rel(13, 12),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);

        let raw_bc = w.finish();
        let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &raw_bc);
        let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
        let (compiled, _) = compile_dxil_to_spirv(
            &dxbc,
            "sm6_switch_abs_cases_ps",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile SM6.0 switch shader");
        validate_spirv(&compiled.spirv.words).expect("valid SM6.0 switch SPIR-V");

        let mut switch_literals: Vec<u32> = Vec::new();
        let mut idx = 5usize;
        while idx < compiled.spirv.words.len() {
            let hdr = compiled.spirv.words[idx];
            let wc = ((hdr >> 16) as usize).max(1);
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_SWITCH && wc >= 3 {
                let pairs = &compiled.spirv.words[idx + 3..idx + wc];
                if pairs.len() == 6 {
                    for chunk in pairs.chunks_exact(2) {
                        switch_literals.push(chunk[0]);
                    }
                }
            }
            idx += wc;
        }
        assert_eq!(switch_literals, vec![2, 5, 9]);
    }

    #[test]
    fn dxil_is_6_3_intersection_and_multi_payload_compile_and_validate() {
        let mut w = BitcodeWriter::new();
        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        // Types (0..24):
        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[25]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
        w.write_unabbrev(4, TYPE_CODE_VECTOR, &[3, 1]); // 5: <3 x f32>
        write_str_rec(
            &mut w,
            4,
            TYPE_CODE_STRUCT_NAME,
            "struct.ProceduralPrimitiveAttributes",
        );
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 6
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.RayPayload");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 7
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.ShadowRayPayload");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 8
        write_str_rec(
            &mut w,
            4,
            TYPE_CODE_STRUCT_NAME,
            "struct.RaytracingAccelerationStructure",
        );
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 9
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 10: Scene*
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 11: Attrib*
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 12: <3 x f32>*
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 13: RayPayload*
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 14: ShadowRayPayload*
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 15
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 16: void()
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 3]); // 17: f32(i32, i8)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 3]); // 18: f32(i32, i32, i8)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 19: i32(i32)
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 1, 2, 11]); // 20: reportHit
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 15, 2, 9]); // 21: createHandleForLib
        w.write_unabbrev(
            4,
            TYPE_CODE_FUNCTION,
            &[0, 0, 2, 15, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 13],
        ); // 22: traceRay RayPayload
        w.write_unabbrev(
            4,
            TYPE_CODE_FUNCTION,
            &[0, 0, 2, 15, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 14],
        ); // 23: traceRay ShadowRayPayload
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 13, 11]); // 24: chs(Payload*, Attrib*)
        w.end_subblock(4, tb);

        // Global (0) and functions (1..10):
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[10, 0, 0, 0, 0, 0]); // 0: @Scene
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 0, 0]); // 1: MyIntersectionShader
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[24, 0, 0, 0]); // 2: MyClosestHitRecursive
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 3: createHandleForLib
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 4: objectRayOrigin
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 5: objectRayDirection
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 6: objectToWorld
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 7: rayFlags
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 1, 0]); // 8: reportHit
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[22, 0, 1, 0]); // 9: traceRay RayPayload
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[23, 0, 1, 0]); // 10: traceRay ShadowRayPayload

        // Module constants (11..30):
        let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
        for iv in [
            0i64, 1, 2, 3, 6, 8, 9, 10, 16, 144, 149, 150, 151, 157, 158, 160, 255,
        ] {
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
        }
        // 11:0, 12:1, 13:2, 14:3, 15:6, 16:8, 17:9, 18:10, 19:16, 20:144, 21:149, 22:150, 23:151, 24:157, 25:158, 26:160, 27:255
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 28: i8 0
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
        for fv in [0.0f32, 1.0, 100.0] {
            w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(fv.to_bits())]);
        }
        // 29:0.0, 30:1.0, 31:100.0
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // <3 x f32>
        w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 32: <3 x f32> undef
        w.end_subblock(4, cb);

        let is_mangled = "\u{1}?MyIntersectionShader@@YAXXZ";
        let ch_mangled =
            "\u{1}?MyClosestHitRecursive@@YAXURayPayload@@UProceduralPrimitiveAttributes@@@Z";
        let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, sname) in [
            (0u64, "Scene"),
            (1, is_mangled),
            (2, ch_mangled),
            (
                3,
                "dx.op.createHandleForLib.struct.RaytracingAccelerationStructure",
            ),
            (4, "dx.op.objectRayOrigin.f32"),
            (5, "dx.op.objectRayDirection.f32"),
            (6, "dx.op.objectToWorld.f32"),
            (7, "dx.op.rayFlags.i32"),
            (8, "dx.op.reportHit.struct.ProceduralPrimitiveAttributes"),
            (9, "dx.op.traceRay.struct.RayPayload"),
            (10, "dx.op.traceRay.struct.ShadowRayPayload"),
        ] {
            let mut ops = vec![vid];
            ops.extend(sname.bytes().map(u64::from));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, vst);

        let rel = |c: u64, id: u64| c - id;

        // Body 0: MyIntersectionShader (cur starts at 33)
        let fb0 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = 33u64;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[6, 5, 11, 3]); // 33: attr
        let attr_ptr = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 4), rel(cur, 21), rel(cur, 28)],
        ); // 34: objectRayOrigin
        let ox = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 5), rel(cur, 22), rel(cur, 28)],
        ); // 35: objectRayDirection
        let dx = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 6), rel(cur, 23), rel(cur, 11), rel(cur, 28)],
        ); // 36: objectToWorld
        let m00 = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 7), rel(cur, 20)]); // 37: rayFlags
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_INSERTELT,
            &[rel(cur, 32), rel(cur, ox), rel(cur, 11)],
        ); // 38
        let v1 = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_INSERTELT,
            &[rel(cur, v1), rel(cur, dx), rel(cur, 12)],
        ); // 39
        let v2 = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_INSERTELT,
            &[rel(cur, v2), rel(cur, m00), rel(cur, 13)],
        ); // 40
        let norm_v = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 6, rel(cur, attr_ptr), rel(cur, 11), rel(cur, 11)],
        ); // 41
        let field_ptr = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, field_ptr), rel(cur, norm_v), 0, 0],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 8),
                rel(cur, 25),
                rel(cur, 30),
                rel(cur, 11),
                rel(cur, attr_ptr),
            ],
        ); // 42: reportHit -> i1
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb0);

        // Body 1: MyClosestHitRecursive (args 33, 34; cur starts at 35)
        let fb1 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur1 = 35u64;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[7, 5, 13, 3]); // 35: RayPayload
        let rp = cur1;
        cur1 += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[8, 2, 14, 3]); // 36: ShadowRayPayload
        let sp = cur1;
        cur1 += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur1, 0), 9, 0, 0]); // 37: @Scene
        let sc = cur1;
        cur1 += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur1, 3), rel(cur1, 26), rel(cur1, sc)],
        ); // 38: Handle
        let h_as = cur1;
        cur1 += 1;
        for (fn_id, pl_id) in [(9u64, rp), (10u64, sp)] {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur1, fn_id),
                    rel(cur1, 24),
                    rel(cur1, h_as),
                    rel(cur1, 11),
                    rel(cur1, 27),
                    rel(cur1, 11),
                    rel(cur1, 12),
                    rel(cur1, 11),
                    rel(cur1, 29),
                    rel(cur1, 29),
                    rel(cur1, 29),
                    rel(cur1, 29),
                    rel(cur1, 29),
                    rel(cur1, 29),
                    rel(cur1, 30),
                    rel(cur1, 31),
                    rel(cur1, pl_id),
                ],
            );
        }
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb1);

        // Metadata (1-based MD node IDs)
        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // 0 (1)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // 1 (2): i32 6
        w.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // 2 (3): i32 3
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3 (4): dx.shaderModel
        w.write_unabbrev(4, METADATA_VALUE, &[10, 0]); // 4 (5): @Scene
        write_str_rec(&mut w, 4, METADATA_STRING, "Scene"); // 5 (6)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 6 (7): i32 0
        w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 7 (8): i32 1
        w.write_unabbrev(4, METADATA_VALUE, &[2, 19]); // 8 (9): i32 16 (RTAS)
        w.write_unabbrev(4, METADATA_NODE, &[7, 5, 6, 7, 7, 8, 9, 0]); // 9 (10): srv0
        w.write_unabbrev(4, METADATA_NODE, &[10]); // 10 (11): srvs
        w.write_unabbrev(4, METADATA_NODE, &[11, 0, 0, 0]); // 11 (12): res
        w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 12 (13): i32 8 (ShaderKind & Intersection)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 18]); // 13 (14): i32 10 (ClosestHit)
        w.write_unabbrev(4, METADATA_NODE, &[13, 13]); // 14 (15): is props {8, 8}
        w.write_unabbrev(4, METADATA_NODE, &[13, 14]); // 15 (16): ch props {8, 10}
        w.write_unabbrev(4, METADATA_VALUE, &[16, 1]); // 16 (17): fn MyIntersectionShader
        write_str_rec(&mut w, 4, METADATA_STRING, is_mangled); // 17 (18)
        w.write_unabbrev(4, METADATA_NODE, &[17, 18, 0, 12, 15]); // 18 (19): ep is
        w.write_unabbrev(4, METADATA_VALUE, &[24, 2]); // 19 (20): fn MyClosestHitRecursive
        write_str_rec(&mut w, 4, METADATA_STRING, ch_mangled); // 20 (21)
        w.write_unabbrev(4, METADATA_NODE, &[20, 21, 0, 12, 16]); // 21 (22): ep ch
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[18, 21]);
        w.end_subblock(4, mdb);
        w.end_subblock(2, mb);

        let bitcode = w.finish();
        let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Library, 6, 3, &bitcode);
        let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);

        let entries = inspect_dxil_library_entries(&dxbc).expect("inspect is_6_3 lib");
        assert_eq!(entries.len(), 2);

        let no_local = BTreeMap::new();
        let (is_comp, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            "MyIntersectionShader",
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile MyIntersectionShader");
        assert_eq!(is_comp.stage, ShaderStage::Intersection);
        validate_spirv(&is_comp.spirv.words).expect("valid Intersection SPIR-V");

        let mut saw_is_ep = false;
        let mut saw_report = false;
        let mut saw_mat = false;
        let mut saw_obj_orig = false;
        let mut saw_obj_dir = false;
        let mut saw_obj_to_world = false;
        let mut saw_ray_flags = false;
        let mut saw_hit_attr = false;
        let mut idx = 5usize;
        while idx < is_comp.spirv.words.len() {
            let hdr = is_comp.spirv.words[idx];
            let wc = ((hdr >> 16) as usize).max(1);
            let op = (hdr & 0xFFFF) as u16;
            let ops = &is_comp.spirv.words[idx + 1..idx + wc];
            if op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_INTERSECTION_KHR) {
                saw_is_ep = true;
            } else if op == OP_REPORT_INTERSECTION_KHR {
                saw_report = true;
            } else if op == OP_TYPE_MATRIX {
                saw_mat = true;
            } else if op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) {
                match ops.get(2) {
                    Some(&v) if v == BUILTIN_OBJECT_RAY_ORIGIN_KHR => saw_obj_orig = true,
                    Some(&v) if v == BUILTIN_OBJECT_RAY_DIRECTION_KHR => saw_obj_dir = true,
                    Some(&v) if v == BUILTIN_OBJECT_TO_WORLD_KHR => saw_obj_to_world = true,
                    Some(&v) if v == BUILTIN_INCOMING_RAY_FLAGS_KHR => saw_ray_flags = true,
                    _ => {}
                }
            } else if op == OP_VARIABLE && ops.get(2) == Some(&SC_HIT_ATTRIBUTE_KHR) {
                saw_hit_attr = true;
            }
            idx += wc;
        }
        assert!(
            saw_is_ep
                && saw_report
                && saw_mat
                && saw_obj_orig
                && saw_obj_dir
                && saw_obj_to_world
                && saw_ray_flags
                && saw_hit_attr
        );

        let (ch_comp, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            "MyClosestHitRecursive",
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile MyClosestHitRecursive");
        assert_eq!(ch_comp.stage, ShaderStage::ClosestHit);
        validate_spirv(&ch_comp.spirv.words).expect("valid recursive ClosestHit SPIR-V");

        let mut payload_vars = Vec::new();
        let mut payload_locs = BTreeMap::new();
        let mut trace_count = 0usize;
        idx = 5;
        while idx < ch_comp.spirv.words.len() {
            let hdr = ch_comp.spirv.words[idx];
            let wc = ((hdr >> 16) as usize).max(1);
            let op = (hdr & 0xFFFF) as u16;
            let ops = &ch_comp.spirv.words[idx + 1..idx + wc];
            if op == OP_VARIABLE && ops.get(2) == Some(&SC_RAY_PAYLOAD_KHR) {
                if let Some(&vid) = ops.get(1) {
                    payload_vars.push(vid);
                }
            } else if op == OP_DECORATE && ops.get(1) == Some(&DEC_LOCATION) {
                if let (Some(&vid), Some(&loc)) = (ops.first(), ops.get(2)) {
                    payload_locs.insert(vid, loc);
                }
            } else if op == OP_TRACE_RAY_KHR {
                trace_count += 1;
            }
            idx += wc;
        }
        assert_eq!(trace_count, 2);
        assert_eq!(payload_vars.len(), 2);
        assert_eq!(payload_locs.get(&payload_vars[0]), Some(&0));
        assert_eq!(payload_locs.get(&payload_vars[1]), Some(&1));
    }

    #[test]
    fn dxil_high_reg_and_nonzero_space_bindings_map_distinctly() {
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(1),  // 1
            LlvmType::Integer(8),  // 2
            LlvmType::Integer(32), // 3
            LlvmType::Float,       // 4
        ];
        let values = vec![
            LlvmValue {
                ty: 3,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 3,
                    val: LlvmConstant::Int(0),
                },
            },
            LlvmValue {
                ty: 3,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 3,
                    val: LlvmConstant::Int(1),
                },
            },
            LlvmValue {
                ty: 3,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 3,
                    val: LlvmConstant::Int(1_700_000_000),
                },
            },
            LlvmValue {
                ty: 3,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 3,
                    val: LlvmConstant::Int(2),
                },
            },
            LlvmValue {
                ty: 3,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 3,
                    val: LlvmConstant::Int(200_000),
                },
            },
            LlvmValue {
                ty: 1,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 1,
                    val: LlvmConstant::Int(0),
                },
            },
            LlvmValue {
                ty: 3,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 3,
                    val: LlvmConstant::Int(57),
                },
            },
        ];
        let entry = ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks: vec![vec![IrInstruction::Ret { val: None }]],
        };
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Fragment,
            sm_major: 6,
            sm_minor: 0,
            workgroup_size: [1, 1, 1],
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            gs_state: None,
            ms_state: None,
            as_state: None,
            inputs: Vec::new(),
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
            }],
            prim_outputs: Vec::new(),
            resources: vec![
                DxilResDesc {
                    class: DxilResClass::Cbv,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 0,
                    range_size: 1,
                    shape: 13,
                    elem_type: 9,
                    stride_bytes: 64,
                },
                DxilResDesc {
                    class: DxilResClass::Cbv,
                    range_id: 1,
                    global_val_id: None,
                    reg: 1_700_000_000,
                    space: 0,
                    range_size: 1,
                    shape: 13,
                    elem_type: 9,
                    stride_bytes: 64,
                },
                DxilResDesc {
                    class: DxilResClass::Srv,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 2,
                    range_size: 1,
                    shape: 2,
                    elem_type: 9,
                    stride_bytes: 4,
                },
                DxilResDesc {
                    class: DxilResClass::Uav,
                    range_id: 0,
                    global_val_id: None,
                    reg: 200_000,
                    space: 0,
                    range_size: 1,
                    shape: 11,
                    elem_type: 9,
                    stride_bytes: 4,
                },
            ],
            entry_function: Some(entry),
        };
        let bindings = collect_dxil_bindings(&module).expect("collect bindings");
        assert!(bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::ConstantBuffer
                && b.space == 0
                && b.register == 0
                && b.spirv_binding == 0));
        assert!(bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::ConstantBuffer
                && b.space == 0
                && b.register == 1_700_000_000
                && b.spirv_binding == 1000));
        assert!(bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::TextureSrv
                && b.space == 2
                && b.register == 0
                && b.spirv_binding == 2000));
        assert!(bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::StructuredUav
                && b.space == 0
                && b.register == 200_000
                && b.spirv_binding == 3000));

        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func).expect("lower");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V");
        let spv_bindings: BTreeSet<u32> = decode_spv_insts(&words)
            .into_iter()
            .filter_map(|(op, ops)| {
                (op == OP_DECORATE && ops.get(1) == Some(&DEC_BINDING)).then(|| ops[2])
            })
            .collect();
        for b in &bindings {
            assert!(spv_bindings.contains(&b.spirv_binding));
        }
    }

    #[test]
    fn dxil_non2d_textures_sample_grad_load_dims_atomics_and_viewid_validate() {
        let mut values = Vec::new();
        let mut push_int = |v: u64, ty: usize| -> usize {
            let id = values.len();
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty,
                    val: LlvmConstant::Int(v),
                },
            });
            id
        };
        let push_f32 = |vals: &mut Vec<LlvmValue>, f: f32| -> usize {
            let id = vals.len();
            vals.push(LlvmValue {
                ty: 4,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 4,
                    val: LlvmConstant::FloatBits(f.to_bits()),
                },
            });
            id
        };
        let c_false = push_int(0, 1);
        let op_create = push_int(u64::from(DXOP_CREATE_HANDLE), 3);
        let op_sample = push_int(u64::from(DXOP_SAMPLE), 3);
        let op_grad = push_int(u64::from(DXOP_SAMPLE_GRAD), 3);
        let op_load = push_int(u64::from(DXOP_TEXTURE_LOAD), 3);
        let op_dims = push_int(u64::from(DXOP_GET_DIMENSIONS), 3);
        let op_atom = push_int(u64::from(DXOP_ATOMIC_BINOP), 3);
        let op_view = push_int(u64::from(DXOP_VIEW_ID), 3);
        let c0 = push_int(0, 3);
        let c1 = push_int(1, 3);
        let c2 = push_int(2, 3);
        let c3 = push_int(3, 3);
        let c8 = push_int(8, 3);
        let f_half = push_f32(&mut values, 0.5);
        let undef_i = values.len();
        values.push(LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Undef,
            },
        });
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(1),  // 1
            LlvmType::Integer(8),  // 2
            LlvmType::Integer(32), // 3
            LlvmType::Float,       // 4
            LlvmType::Struct {
                name: None,
                is_packed: false,
                fields: vec![4, 4, 4, 4, 3],
            }, // 5: ResRet.f32
            LlvmType::Struct {
                name: None,
                is_packed: false,
                fields: vec![3, 3, 3, 3, 3],
            }, // 6: ResRet.i32 / Dimensions
        ];
        let mut next_vid = values.len();
        let mut alloc_inst = |ty: usize| -> usize {
            let id = next_vid;
            next_vid += 1;
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Inst { ty },
            });
            id
        };
        let h_arr = alloc_inst(0);
        let h_cube = alloc_inst(0);
        let h_3d = alloc_inst(0);
        let h_smp = alloc_inst(0);
        let h_uav_buf = alloc_inst(0);
        let h_uav_img = alloc_inst(0);
        let r_samp = alloc_inst(5);
        let r_grad = alloc_inst(5);
        let r_load_srv = alloc_inst(6);
        let r_load_uav = alloc_inst(6);
        let r_dims = alloc_inst(6);
        let r_atom_buf = alloc_inst(3);
        let r_atom_img = alloc_inst(3);
        let r_view = alloc_inst(3);
        let call =
            |res_id: usize, ret_ty: usize, callee: &str, args: Vec<usize>| IrInstruction::Call {
                res_id: Some(res_id),
                ret_ty,
                callee_id: 0,
                callee_name: callee.to_owned(),
                args,
            };
        let blk = vec![
            call(
                h_arr,
                0,
                "dx.op.createHandle",
                vec![op_create, c0, c0, c0, c_false],
            ),
            call(
                h_cube,
                0,
                "dx.op.createHandle",
                vec![op_create, c0, c1, c1, c_false],
            ),
            call(
                h_3d,
                0,
                "dx.op.createHandle",
                vec![op_create, c0, c2, c2, c_false],
            ),
            call(
                h_smp,
                0,
                "dx.op.createHandle",
                vec![op_create, c3, c0, c0, c_false],
            ),
            call(
                h_uav_buf,
                0,
                "dx.op.createHandle",
                vec![op_create, c1, c0, c0, c_false],
            ),
            call(
                h_uav_img,
                0,
                "dx.op.createHandle",
                vec![op_create, c1, c1, c1, c_false],
            ),
            call(
                r_samp,
                5,
                "dx.op.sample.f32",
                vec![
                    op_sample, h_arr, h_smp, f_half, f_half, f_half, undef_i, undef_i, undef_i,
                    undef_i, undef_i,
                ],
            ),
            call(
                r_grad,
                5,
                "dx.op.sampleGrad.f32",
                vec![
                    op_grad, h_cube, h_smp, f_half, f_half, f_half, undef_i, undef_i, undef_i,
                    undef_i, f_half, f_half, f_half, f_half, f_half, f_half, undef_i,
                ],
            ),
            call(
                r_load_srv,
                6,
                "dx.op.textureLoad.i32",
                vec![
                    op_load, h_3d, undef_i, c1, c1, c1, undef_i, undef_i, undef_i,
                ],
            ),
            call(
                r_load_uav,
                6,
                "dx.op.textureLoad.i32",
                vec![
                    op_load, h_uav_img, undef_i, c1, c1, undef_i, undef_i, undef_i, undef_i,
                ],
            ),
            call(
                r_dims,
                6,
                "dx.op.getDimensions",
                vec![op_dims, h_arr, undef_i],
            ),
            call(
                r_atom_buf,
                3,
                "dx.op.atomicBinOp.i32",
                vec![op_atom, h_uav_buf, c0, c8, undef_i, undef_i, c1],
            ),
            call(
                r_atom_img,
                3,
                "dx.op.atomicBinOp.i32",
                vec![op_atom, h_uav_img, c8, c1, c1, undef_i, c2],
            ),
            call(r_view, 3, "dx.op.viewID.i32", vec![op_view]),
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Fragment,
            sm_major: 6,
            sm_minor: 0,
            workgroup_size: [1, 1, 1],
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            gs_state: None,
            ms_state: None,
            as_state: None,
            inputs: Vec::new(),
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
            }],
            prim_outputs: Vec::new(),
            resources: vec![
                DxilResDesc {
                    class: DxilResClass::Srv,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 0,
                    range_size: 1,
                    shape: 7,
                    elem_type: 9,
                    stride_bytes: 4,
                },
                DxilResDesc {
                    class: DxilResClass::Srv,
                    range_id: 1,
                    global_val_id: None,
                    reg: 1,
                    space: 0,
                    range_size: 1,
                    shape: 5,
                    elem_type: 9,
                    stride_bytes: 4,
                },
                DxilResDesc {
                    class: DxilResClass::Srv,
                    range_id: 2,
                    global_val_id: None,
                    reg: 2,
                    space: 0,
                    range_size: 1,
                    shape: 4,
                    elem_type: 5,
                    stride_bytes: 4,
                },
                DxilResDesc {
                    class: DxilResClass::Sampler,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 0,
                    range_size: 1,
                    shape: 14,
                    elem_type: 0,
                    stride_bytes: 0,
                },
                DxilResDesc {
                    class: DxilResClass::Uav,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 0,
                    range_size: 1,
                    shape: 11,
                    elem_type: 5,
                    stride_bytes: 4,
                },
                DxilResDesc {
                    class: DxilResClass::Uav,
                    range_id: 1,
                    global_val_id: None,
                    reg: 1,
                    space: 0,
                    range_size: 1,
                    shape: 2,
                    elem_type: 5,
                    stride_bytes: 4,
                },
            ],
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values,
                blocks: vec![blk],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func).expect("lower non-2d & new dxops");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V");
        let insts = decode_spv_insts(&words);
        for req_op in [
            OP_IMAGE_SAMPLE_IMPLICIT_LOD,
            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
            OP_IMAGE_FETCH,
            OP_IMAGE_READ,
            OP_IMAGE_QUERY_SIZE_LOD,
            OP_IMAGE_QUERY_LEVELS,
            OP_ATOMIC_I_ADD,
            OP_ATOMIC_EXCHANGE,
            OP_IMAGE_TEXEL_POINTER,
        ] {
            assert!(
                insts.iter().any(|(op, _)| *op == req_op),
                "missing opcode {req_op}"
            );
        }
    }

    fn build_dxil_fragment_test_base() -> (Vec<LlvmType>, Vec<LlvmValue>) {
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(1),  // 1
            LlvmType::Integer(32), // 2
            LlvmType::Float,       // 3
            LlvmType::Function {
                is_vararg: false,
                ret: 0,
                params: Vec::new(),
            }, // 4
        ];
        let values = Vec::new();
        (types, values)
    }

    fn push_dxil_i32(values: &mut Vec<LlvmValue>, v: u64) -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty: 2,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 2,
                val: LlvmConstant::Int(v),
            },
        });
        id
    }

    fn push_dxil_f32(values: &mut Vec<LlvmValue>, v: f32) -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::FloatBits(v.to_bits()),
            },
        });
        id
    }

    fn push_dxil_inst(values: &mut Vec<LlvmValue>, ty: usize) -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    }

    #[test]
    fn dxil_bool_bitwise_emits_logical_ops() {
        let (types, mut values) = build_dxil_fragment_test_base();
        let c0 = push_dxil_i32(&mut values, 0);
        let c1 = push_dxil_i32(&mut values, 1);
        let op_load = push_dxil_i32(&mut values, DXOP_LOAD_INPUT as u64);
        let op_store = push_dxil_i32(&mut values, DXOP_STORE_OUTPUT as u64);
        let f_half = push_dxil_f32(&mut values, 0.5);
        let f_one = push_dxil_f32(&mut values, 1.0);
        let f_zero = push_dxil_f32(&mut values, 0.0);

        let in0 = push_dxil_inst(&mut values, 3);
        let in1 = push_dxil_inst(&mut values, 3);
        let cmp0 = push_dxil_inst(&mut values, 1);
        let cmp1 = push_dxil_inst(&mut values, 1);
        let b_and = push_dxil_inst(&mut values, 1);
        let b_or = push_dxil_inst(&mut values, 1);
        let b_xor = push_dxil_inst(&mut values, 1);
        let b_final = push_dxil_inst(&mut values, 1);
        let sel_val = push_dxil_inst(&mut values, 3);

        let block = vec![
            IrInstruction::Call {
                res_id: Some(in0),
                ret_ty: 3,
                callee_id: 0,
                callee_name: "dx.op.loadInput.f32".to_owned(),
                args: vec![op_load, c0, c0, c0, c0],
            },
            IrInstruction::Call {
                res_id: Some(in1),
                ret_ty: 3,
                callee_id: 0,
                callee_name: "dx.op.loadInput.f32".to_owned(),
                args: vec![op_load, c0, c0, c1, c0],
            },
            IrInstruction::Cmp {
                res_id: cmp0,
                ty: 1,
                lhs: in0,
                rhs: f_half,
                pred: 1,
            },
            IrInstruction::Cmp {
                res_id: cmp1,
                ty: 1,
                lhs: in1,
                rhs: f_half,
                pred: 1,
            },
            IrInstruction::BinOp {
                res_id: b_and,
                ty: 1,
                op: 10,
                lhs: cmp0,
                rhs: cmp1,
            },
            IrInstruction::BinOp {
                res_id: b_or,
                ty: 1,
                op: 11,
                lhs: cmp0,
                rhs: cmp1,
            },
            IrInstruction::BinOp {
                res_id: b_xor,
                ty: 1,
                op: 12,
                lhs: b_and,
                rhs: b_or,
            },
            IrInstruction::BinOp {
                res_id: b_final,
                ty: 1,
                op: 11,
                lhs: b_xor,
                rhs: b_or,
            },
            IrInstruction::Select {
                res_id: sel_val,
                ty: 3,
                cond: b_final,
                t_val: f_one,
                f_val: f_zero,
            },
            IrInstruction::Call {
                res_id: None,
                ret_ty: 0,
                callee_id: 0,
                callee_name: "dx.op.storeOutput.f32".to_owned(),
                args: vec![op_store, c0, c0, c0, sel_val],
            },
            IrInstruction::Ret { val: None },
        ];

        let mut module = ParsedDxilModule {
            stage: ShaderStage::Fragment,
            sm_major: 6,
            sm_minor: 0,
            workgroup_size: [1, 1, 1],
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            gs_state: None,
            ms_state: None,
            as_state: None,
            inputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 2,
                start_row: 0,
                start_col: 0,
            }],
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
            }],
            prim_outputs: Vec::new(),
            resources: Vec::new(),
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 4,
                values,
                blocks: vec![block],
            }),
        };

        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func).expect("lower bool binops");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for bool logical ops");

        let insts = decode_spv_insts(&words);
        for req_op in [OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOGICAL_NOT_EQUAL] {
            assert!(
                insts.iter().any(|(op, _)| *op == req_op),
                "expected boolean logical opcode {req_op}"
            );
        }
        for bad_op in [OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR] {
            assert!(
                !insts.iter().any(|(op, _)| *op == bad_op),
                "unexpected integer bitwise opcode {bad_op} on bools"
            );
        }
    }

    #[test]
    fn dxil_fmin_fmax_saturate_use_nmin_nmax_nclamp_and_log_zero_neg_inf() {
        let (types, mut values) = build_dxil_fragment_test_base();
        let c0 = push_dxil_i32(&mut values, 0);
        let c1 = push_dxil_i32(&mut values, 1);
        let op_load = push_dxil_i32(&mut values, DXOP_LOAD_INPUT as u64);
        let op_store = push_dxil_i32(&mut values, DXOP_STORE_OUTPUT as u64);
        let op_fmin = push_dxil_i32(&mut values, DXOP_FMIN as u64);
        let op_fmax = push_dxil_i32(&mut values, DXOP_FMAX as u64);
        let op_sat = push_dxil_i32(&mut values, DXOP_SATURATE as u64);
        let op_log = push_dxil_i32(&mut values, DXOP_LOG as u64);

        let in0 = push_dxil_inst(&mut values, 3);
        let in1 = push_dxil_inst(&mut values, 3);
        let mn = push_dxil_inst(&mut values, 3);
        let mx = push_dxil_inst(&mut values, 3);
        let sat = push_dxil_inst(&mut values, 3);
        let lg = push_dxil_inst(&mut values, 3);

        let block = vec![
            IrInstruction::Call {
                res_id: Some(in0),
                ret_ty: 3,
                callee_id: 0,
                callee_name: "dx.op.loadInput.f32".to_owned(),
                args: vec![op_load, c0, c0, c0, c0],
            },
            IrInstruction::Call {
                res_id: Some(in1),
                ret_ty: 3,
                callee_id: 0,
                callee_name: "dx.op.loadInput.f32".to_owned(),
                args: vec![op_load, c0, c0, c1, c0],
            },
            IrInstruction::Call {
                res_id: Some(mn),
                ret_ty: 3,
                callee_id: 0,
                callee_name: "dx.op.binary.f32".to_owned(),
                args: vec![op_fmin, in0, in1],
            },
            IrInstruction::Call {
                res_id: Some(mx),
                ret_ty: 3,
                callee_id: 0,
                callee_name: "dx.op.binary.f32".to_owned(),
                args: vec![op_fmax, mn, in1],
            },
            IrInstruction::Call {
                res_id: Some(sat),
                ret_ty: 3,
                callee_id: 0,
                callee_name: "dx.op.unary.f32".to_owned(),
                args: vec![op_sat, mx],
            },
            IrInstruction::Call {
                res_id: Some(lg),
                ret_ty: 3,
                callee_id: 0,
                callee_name: "dx.op.unary.f32".to_owned(),
                args: vec![op_log, sat],
            },
            IrInstruction::Call {
                res_id: None,
                ret_ty: 0,
                callee_id: 0,
                callee_name: "dx.op.storeOutput.f32".to_owned(),
                args: vec![op_store, c0, c0, c0, lg],
            },
            IrInstruction::Ret { val: None },
        ];

        let mut module = ParsedDxilModule {
            stage: ShaderStage::Fragment,
            sm_major: 6,
            sm_minor: 0,
            workgroup_size: [1, 1, 1],
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            gs_state: None,
            ms_state: None,
            as_state: None,
            inputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 2,
                start_row: 0,
                start_col: 0,
            }],
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
            }],
            prim_outputs: Vec::new(),
            resources: Vec::new(),
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 4,
                values,
                blocks: vec![block],
            }),
        };

        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func).expect("lower fmin/fmax/sat/log");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for fmin/fmax/saturate/log");

        let insts = decode_spv_insts(&words);
        for glsl_op in [GLSL_N_MIN, GLSL_N_MAX, GLSL_N_CLAMP] {
            assert!(
                insts
                    .iter()
                    .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3) == Some(&glsl_op)),
                "missing GLSL.std.450 op {glsl_op}"
            );
        }
        assert!(
            insts.iter().any(|(op, _)| *op == OP_F_ORD_EQUAL),
            "expected log(0) zero check via OP_F_ORD_EQUAL"
        );
        assert!(
            insts.iter().any(|(op, _)| *op == OP_SELECT),
            "expected log(0) OP_SELECT"
        );
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CONSTANT && ops.get(2) == Some(&0xFF80_0000)),
            "expected -Infinity float constant 0xFF800000 for log(0)"
        );
    }

    #[test]
    fn dxil_depth_sample_and_sample_cmp_share_depth2_image_and_validate() {
        let mut values = Vec::<LlvmValue>::new();
        let mut push_int = |v: u64, ty: usize| -> usize {
            let id = values.len();
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty,
                    val: LlvmConstant::Int(v),
                },
            });
            id
        };
        let push_f32 = |vals: &mut Vec<LlvmValue>, f: f32| -> usize {
            let id = vals.len();
            vals.push(LlvmValue {
                ty: 4,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 4,
                    val: LlvmConstant::FloatBits(f.to_bits()),
                },
            });
            id
        };
        let c_false = push_int(0, 1);
        let op_create = push_int(u64::from(DXOP_CREATE_HANDLE), 3);
        let op_sample = push_int(u64::from(DXOP_SAMPLE), 3);
        let op_cmp = push_int(u64::from(DXOP_SAMPLE_CMP), 3);
        let op_cmp_lz = push_int(u64::from(DXOP_SAMPLE_CMP_LZ), 3);
        let op_store = push_int(u64::from(DXOP_STORE_OUTPUT), 3);
        let c0 = push_int(0, 3);
        let c3 = push_int(3, 3);
        let f_half = push_f32(&mut values, 0.5);
        let undef_i = values.len();
        values.push(LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Undef,
            },
        });
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(1),  // 1
            LlvmType::Integer(8),  // 2
            LlvmType::Integer(32), // 3
            LlvmType::Float,       // 4
            LlvmType::Struct {
                name: None,
                is_packed: false,
                fields: vec![4, 4, 4, 4, 3],
            }, // 5: ResRet.f32
        ];
        let mut next_vid = values.len();
        let mut alloc_inst = |ty: usize| -> usize {
            let id = next_vid;
            next_vid += 1;
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Inst { ty },
            });
            id
        };
        let h_tex = alloc_inst(0);
        let h_smp_norm = alloc_inst(0);
        let h_smp_cmp = alloc_inst(0);
        let r_samp = alloc_inst(5);
        let r_cmp = alloc_inst(5);
        let r_cmp_lz = alloc_inst(5);
        let call = |res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>| {
            IrInstruction::Call {
                res_id,
                ret_ty,
                callee_id: 0,
                callee_name: callee.to_owned(),
                args,
            }
        };
        let blk = vec![
            call(
                Some(h_tex),
                0,
                "dx.op.createHandle",
                vec![op_create, c0, c0, c0, c_false],
            ),
            call(
                Some(h_smp_norm),
                0,
                "dx.op.createHandle",
                vec![op_create, c3, c0, c0, c_false],
            ),
            call(
                Some(h_smp_cmp),
                0,
                "dx.op.createHandle",
                vec![op_create, c3, c0, c0, c_false],
            ),
            call(
                Some(r_samp),
                5,
                "dx.op.sample.f32",
                vec![
                    op_sample, h_tex, h_smp_norm, f_half, f_half, undef_i, undef_i, undef_i,
                    undef_i, undef_i, undef_i,
                ],
            ),
            call(
                Some(r_cmp),
                5,
                "dx.op.sampleCmp.f32",
                vec![
                    op_cmp, h_tex, h_smp_cmp, f_half, f_half, undef_i, undef_i, undef_i, undef_i,
                    undef_i, f_half, undef_i,
                ],
            ),
            call(
                Some(r_cmp_lz),
                5,
                "dx.op.sampleCmpLevelZero.f32",
                vec![
                    op_cmp_lz, h_tex, h_smp_cmp, f_half, f_half, undef_i, undef_i, undef_i,
                    undef_i, undef_i, f_half,
                ],
            ),
            call(
                None,
                0,
                "dx.op.storeOutput.f32",
                vec![op_store, c0, c0, c0, f_half],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Fragment,
            sm_major: 6,
            sm_minor: 0,
            workgroup_size: [1, 1, 1],
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            gs_state: None,
            ms_state: None,
            as_state: None,
            inputs: Vec::new(),
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
            }],
            prim_outputs: Vec::new(),
            resources: vec![
                DxilResDesc {
                    class: DxilResClass::Srv,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 0,
                    range_size: 1,
                    shape: 2, // Texture2D
                    elem_type: 9,
                    stride_bytes: 4,
                },
                DxilResDesc {
                    class: DxilResClass::Sampler,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 0,
                    range_size: 1,
                    shape: 14,
                    elem_type: 0,
                    stride_bytes: 0,
                },
            ],
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values,
                blocks: vec![blk],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower sample + sampleCmp + sampleCmpLevelZero");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for depth sampleCmp");

        let insts = decode_spv_insts(&words);
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(3) == Some(&2)),
            "expected sampled OpTypeImage Depth=2 for DXIL Texture2D"
        );
        for req_op in [
            OP_IMAGE_SAMPLE_IMPLICIT_LOD,
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
        ] {
            assert!(
                insts.iter().any(|(op, _)| *op == req_op),
                "missing DXIL shadow SPIR-V opcode {req_op}"
            );
        }
    }

    #[test]
    fn dxil_sample_cmp_inside_non_uniform_selection_uses_explicit_lod() {
        let mut values = Vec::<LlvmValue>::new();
        let mut push_int = |v: u64, ty: usize| -> usize {
            let id = values.len();
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty,
                    val: LlvmConstant::Int(v),
                },
            });
            id
        };
        let push_f32 = |vals: &mut Vec<LlvmValue>, f: f32| -> usize {
            let id = vals.len();
            vals.push(LlvmValue {
                ty: 4,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 4,
                    val: LlvmConstant::FloatBits(f.to_bits()),
                },
            });
            id
        };
        let c_false = push_int(0, 1);
        let op_create = push_int(u64::from(DXOP_CREATE_HANDLE), 3);
        let op_load_in = push_int(u64::from(DXOP_LOAD_INPUT), 3);
        let op_cmp = push_int(u64::from(DXOP_SAMPLE_CMP), 3);
        let op_store = push_int(u64::from(DXOP_STORE_OUTPUT), 3);
        let c0 = push_int(0, 3);
        let c3 = push_int(3, 3);
        let f_half = push_f32(&mut values, 0.5);
        let undef_i = values.len();
        values.push(LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Undef,
            },
        });
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(1),  // 1
            LlvmType::Integer(8),  // 2
            LlvmType::Integer(32), // 3
            LlvmType::Float,       // 4
            LlvmType::Struct {
                name: None,
                is_packed: false,
                fields: vec![4, 4, 4, 4, 3],
            }, // 5: ResRet.f32
        ];
        let mut next_vid = values.len();
        let mut alloc_inst = |ty: usize| -> usize {
            let id = next_vid;
            next_vid += 1;
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Inst { ty },
            });
            id
        };
        let v_in = alloc_inst(4);
        let v_cond = alloc_inst(1);
        let h_tex = alloc_inst(0);
        let h_smp_cmp = alloc_inst(0);
        let r_cmp = alloc_inst(5);
        let v_sample = alloc_inst(4);
        let v_phi = alloc_inst(4);
        let call = |res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>| {
            IrInstruction::Call {
                res_id,
                ret_ty,
                callee_id: 0,
                callee_name: callee.to_owned(),
                args,
            }
        };
        let bb0 = vec![
            call(
                Some(v_in),
                4,
                "dx.op.loadInput.f32",
                vec![op_load_in, c0, c0, c0, c0],
            ),
            IrInstruction::Cmp {
                res_id: v_cond,
                ty: 1,
                lhs: v_in,
                rhs: f_half,
                pred: 1,
            },
            call(
                Some(h_tex),
                0,
                "dx.op.createHandle",
                vec![op_create, c0, c0, c0, c_false],
            ),
            call(
                Some(h_smp_cmp),
                0,
                "dx.op.createHandle",
                vec![op_create, c3, c0, c0, c_false],
            ),
            IrInstruction::CondBr {
                true_bb: 1,
                false_bb: 2,
                cond: v_cond,
            },
        ];
        let bb1 = vec![
            call(
                Some(r_cmp),
                5,
                "dx.op.sampleCmp.f32",
                vec![
                    op_cmp, h_tex, h_smp_cmp, f_half, f_half, undef_i, undef_i, undef_i, undef_i,
                    undef_i, f_half, undef_i,
                ],
            ),
            IrInstruction::ExtractVal {
                res_id: v_sample,
                ty: 4,
                agg: r_cmp,
                indices: vec![0],
            },
            IrInstruction::Br { target_bb: 2 },
        ];
        let bb2 = vec![
            IrInstruction::Phi {
                res_id: v_phi,
                ty: 4,
                incoming: vec![(v_sample, 1), (f_half, 0)],
            },
            call(
                None,
                0,
                "dx.op.storeOutput.f32",
                vec![op_store, c0, c0, c0, v_phi],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Fragment,
            sm_major: 6,
            sm_minor: 0,
            workgroup_size: [1, 1, 1],
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            gs_state: None,
            ms_state: None,
            as_state: None,
            inputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 1,
                start_row: 0,
                start_col: 0,
            }],
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
            }],
            prim_outputs: Vec::new(),
            resources: vec![
                DxilResDesc {
                    class: DxilResClass::Srv,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 0,
                    range_size: 1,
                    shape: 2,
                    elem_type: 9,
                    stride_bytes: 4,
                },
                DxilResDesc {
                    class: DxilResClass::Sampler,
                    range_id: 0,
                    global_val_id: None,
                    reg: 0,
                    space: 0,
                    range_size: 1,
                    shape: 14,
                    elem_type: 0,
                    stride_bytes: 0,
                },
            ],
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values,
                blocks: vec![bb0, bb1, bb2],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower sampleCmp inside non-uniform selection");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for non-uniform sampleCmp");

        let insts = decode_spv_insts(&words);
        assert!(
            insts
                .iter()
                .any(|(op, _)| *op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "expected explicit-LOD comparison sample inside non-uniform selection"
        );
        assert!(
            !insts
                .iter()
                .any(|(op, _)| *op == OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
            "must not emit implicit-LOD comparison sample inside non-uniform selection"
        );
    }

    #[test]
    fn dxil_firstbit_hi_and_shi_invert_msb_to_leading_zero_count() {
        let mut values = Vec::<LlvmValue>::new();
        let mut push_int = |v: u64, ty: usize| -> usize {
            let id = values.len();
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty,
                    val: LlvmConstant::Int(v),
                },
            });
            id
        };
        let op_load_in = push_int(u64::from(DXOP_LOAD_INPUT), 3);
        let op_hi = push_int(u64::from(DXOP_FIRSTBIT_HI), 3);
        let op_shi = push_int(u64::from(DXOP_FIRSTBIT_SHI), 3);
        let op_store = push_int(u64::from(DXOP_STORE_OUTPUT), 3);
        let c0 = push_int(0, 3);
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(1),  // 1
            LlvmType::Integer(8),  // 2
            LlvmType::Integer(32), // 3
        ];
        let mut next_vid = values.len();
        let mut alloc_inst = |ty: usize| -> usize {
            let id = next_vid;
            next_vid += 1;
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Inst { ty },
            });
            id
        };
        let v_in = alloc_inst(3);
        let v_hi = alloc_inst(3);
        let v_shi = alloc_inst(3);
        let v_sum = alloc_inst(3);
        let call = |res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>| {
            IrInstruction::Call {
                res_id,
                ret_ty,
                callee_id: 0,
                callee_name: callee.to_owned(),
                args,
            }
        };
        let blk = vec![
            call(
                Some(v_in),
                3,
                "dx.op.loadInput.i32",
                vec![op_load_in, c0, c0, c0, c0],
            ),
            call(Some(v_hi), 3, "dx.op.firstbitHi.i32", vec![op_hi, v_in]),
            call(Some(v_shi), 3, "dx.op.firstbitSHi.i32", vec![op_shi, v_in]),
            IrInstruction::BinOp {
                res_id: v_sum,
                ty: 3,
                op: 0,
                lhs: v_hi,
                rhs: v_shi,
            },
            call(
                None,
                0,
                "dx.op.storeOutput.i32",
                vec![op_store, c0, c0, c0, v_sum],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Fragment,
            sm_major: 6,
            sm_minor: 0,
            workgroup_size: [1, 1, 1],
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            gs_state: None,
            ms_state: None,
            as_state: None,
            inputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 1,
                rows: 1,
                cols: 1,
                start_row: 0,
                start_col: 0,
            }],
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 1,
                rows: 1,
                cols: 1,
                start_row: 0,
                start_col: 0,
            }],
            prim_outputs: Vec::new(),
            resources: Vec::new(),
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values,
                blocks: vec![blk],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower firstbitHi + firstbitSHi");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for firstbitHi/firstbitSHi");

        let insts = decode_spv_insts(&words);
        let ext_insts: Vec<u32> = insts
            .iter()
            .filter_map(|(op, ops)| (*op == OP_EXT_INST).then(|| ops.get(3).copied()).flatten())
            .collect();
        assert!(ext_insts.contains(&GLSL_FIND_U_MSB));
        assert!(ext_insts.contains(&GLSL_FIND_S_MSB));
        assert!(insts.iter().filter(|(op, _)| *op == OP_I_SUB).count() >= 2);
        assert!(insts.iter().filter(|(op, _)| *op == OP_SELECT).count() >= 2);
    }

    #[test]
    fn dxil_fragment_is_front_face_lowers_to_builtin_front_facing() {
        assert_eq!(normalize_dxil_semantic_kind_to_d3d_name(13), 9);

        let mut values = Vec::<LlvmValue>::new();
        let mut push_int = |v: u64, ty: usize| -> usize {
            let id = values.len();
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty,
                    val: LlvmConstant::Int(v),
                },
            });
            id
        };
        let op_load_in = push_int(u64::from(DXOP_LOAD_INPUT), 3);
        let op_store = push_int(u64::from(DXOP_STORE_OUTPUT), 3);
        let c0 = push_int(0, 3);
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(1),  // 1
            LlvmType::Integer(8),  // 2
            LlvmType::Integer(32), // 3
        ];
        let mut next_vid = values.len();
        let mut alloc_inst = |ty: usize| -> usize {
            let id = next_vid;
            next_vid += 1;
            values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Inst { ty },
            });
            id
        };
        let v_front_b = alloc_inst(1);
        let v_front_u = alloc_inst(3);
        let call = |res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>| {
            IrInstruction::Call {
                res_id,
                ret_ty,
                callee_id: 0,
                callee_name: callee.to_owned(),
                args,
            }
        };
        let blk = vec![
            call(
                Some(v_front_b),
                1,
                "dx.op.loadInput.i1",
                vec![op_load_in, c0, c0, c0, c0],
            ),
            call(
                Some(v_front_u),
                3,
                "dx.op.loadInput.i32",
                vec![op_load_in, c0, c0, c0, c0],
            ),
            call(
                None,
                0,
                "dx.op.storeOutput.i32",
                vec![op_store, c0, c0, c0, v_front_u],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Fragment,
            sm_major: 6,
            sm_minor: 0,
            workgroup_size: [1, 1, 1],
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            gs_state: None,
            ms_state: None,
            as_state: None,
            inputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_IsFrontFace".to_owned(),
                semantic_index: 0,
                sys_val_kind: normalize_dxil_semantic_kind_to_d3d_name(13),
                comp_type: 1,
                rows: 1,
                cols: 1,
                start_row: 0,
                start_col: 0,
            }],
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 64,
                comp_type: 1,
                rows: 1,
                cols: 1,
                start_row: 0,
                start_col: 0,
            }],
            prim_outputs: Vec::new(),
            resources: Vec::new(),
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values,
                blocks: vec![blk],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower SV_IsFrontFace input");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for SV_IsFrontFace");

        let insts = decode_spv_insts(&words);
        assert!(
            insts.iter().any(|(op, ops)| *op == OP_DECORATE
                && ops.get(1..) == Some(&[DEC_BUILTIN, BUILTIN_FRONT_FACING])),
            "expected OpDecorate BuiltIn FrontFacing (17)"
        );
    }

    fn spv_const_u32_map(insts: &[(u16, Vec<u32>)]) -> BTreeMap<u32, u32> {
        insts
            .iter()
            .filter(|(op, ops)| *op == OP_CONSTANT && ops.len() >= 3)
            .map(|(_, ops)| (ops[1], ops[2]))
            .collect()
    }

    fn spv_caps(insts: &[(u16, Vec<u32>)]) -> BTreeSet<u32> {
        insts
            .iter()
            .filter_map(|(op, ops)| {
                (*op == OP_CAPABILITY)
                    .then(|| ops.first().copied())
                    .flatten()
            })
            .collect()
    }

    fn spv_def_map(insts: &[(u16, Vec<u32>)]) -> BTreeMap<u32, (u16, Vec<u32>)> {
        let mut map = BTreeMap::new();
        for (op, ops) in insts {
            let rid = match *op {
                OP_TYPE_VOID
                | OP_TYPE_BOOL
                | OP_TYPE_INT
                | OP_TYPE_FLOAT
                | OP_TYPE_VECTOR
                | OP_TYPE_MATRIX
                | OP_TYPE_IMAGE
                | OP_TYPE_SAMPLER
                | OP_TYPE_SAMPLED_IMAGE
                | OP_TYPE_ARRAY
                | OP_TYPE_RUNTIME_ARRAY
                | OP_TYPE_STRUCT
                | OP_TYPE_POINTER
                | OP_TYPE_FUNCTION
                | OP_TYPE_RAY_QUERY_KHR
                | OP_TYPE_ACCELERATION_STRUCTURE_KHR
                | OP_LABEL => ops.first().copied(),
                OP_CONSTANT
                | OP_CONSTANT_COMPOSITE
                | OP_SPEC_CONSTANT
                | OP_VARIABLE
                | OP_LOAD
                | OP_ACCESS_CHAIN
                | OP_ARRAY_LENGTH
                | OP_COMPOSITE_CONSTRUCT
                | OP_COMPOSITE_EXTRACT
                | OP_SAMPLED_IMAGE
                | OP_IMAGE_SAMPLE_EXPLICIT_LOD
                | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                | OP_IMAGE_FETCH
                | OP_IMAGE_GATHER
                | OP_IMAGE_DREF_GATHER
                | OP_IMAGE_READ
                | OP_IMAGE_QUERY_SIZE_LOD
                | OP_IMAGE_QUERY_SIZE
                | OP_IMAGE_QUERY_LOD
                | OP_IMAGE_QUERY_LEVELS
                | OP_IMAGE_QUERY_SAMPLES
                | OP_IMAGE_TEXEL_POINTER
                | OP_BITCAST
                | OP_I_ADD
                | OP_F_ADD
                | OP_I_SUB
                | OP_F_SUB
                | OP_I_MUL
                | OP_F_MUL
                | OP_U_DIV
                | OP_SELECT
                | OP_I_EQUAL
                | OP_I_NOT_EQUAL
                | OP_LOGICAL_NOT
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_BITWISE_AND
                | OP_ATOMIC_EXCHANGE
                | OP_ATOMIC_COMPARE_EXCHANGE
                | OP_ATOMIC_I_ADD
                | OP_ATOMIC_S_MIN
                | OP_ATOMIC_U_MIN
                | OP_ATOMIC_S_MAX
                | OP_ATOMIC_U_MAX
                | OP_ATOMIC_AND
                | OP_ATOMIC_OR
                | OP_ATOMIC_XOR
                | OP_GROUP_NON_UNIFORM_ELECT
                | OP_GROUP_NON_UNIFORM_ALL
                | OP_GROUP_NON_UNIFORM_ANY
                | OP_GROUP_NON_UNIFORM_ALL_EQUAL
                | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                | OP_GROUP_NON_UNIFORM_BALLOT
                | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
                | OP_GROUP_NON_UNIFORM_SHUFFLE
                | OP_GROUP_NON_UNIFORM_I_ADD
                | OP_GROUP_NON_UNIFORM_F_ADD
                | OP_GROUP_NON_UNIFORM_I_MUL
                | OP_GROUP_NON_UNIFORM_F_MUL
                | OP_GROUP_NON_UNIFORM_S_MIN
                | OP_GROUP_NON_UNIFORM_U_MIN
                | OP_GROUP_NON_UNIFORM_F_MIN
                | OP_GROUP_NON_UNIFORM_S_MAX
                | OP_GROUP_NON_UNIFORM_U_MAX
                | OP_GROUP_NON_UNIFORM_F_MAX
                | OP_GROUP_NON_UNIFORM_BITWISE_AND
                | OP_GROUP_NON_UNIFORM_BITWISE_OR
                | OP_GROUP_NON_UNIFORM_BITWISE_XOR
                | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                | OP_GROUP_NON_UNIFORM_QUAD_SWAP
                | OP_RAY_QUERY_PROCEED_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
                | OP_RAY_QUERY_GET_RAY_TMIN_KHR
                | OP_RAY_QUERY_GET_RAY_FLAGS_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_T_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR
                | OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR
                | OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR => ops.get(1).copied(),
                _ => None,
            };
            if let Some(id) = rid {
                map.insert(id, (*op, ops.clone()));
            }
        }
        map
    }

    fn entry271_base_types() -> Vec<LlvmType> {
        vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(32), // 1: i32
            LlvmType::Integer(1),  // 2: i1
            LlvmType::Float,       // 3: f32
            LlvmType::Struct {
                name: Some("dx.types.Handle".to_owned()),
                fields: vec![1],
                is_packed: false,
            }, // 4: Handle
            LlvmType::Struct {
                name: Some("dx.types.ResRet.f32".to_owned()),
                fields: vec![3, 3, 3, 3, 1],
                is_packed: false,
            }, // 5: ResRet.f32
            LlvmType::Struct {
                name: Some("dx.types.Dimensions".to_owned()),
                fields: vec![1, 1, 1, 1],
                is_packed: false,
            }, // 6: Dimensions
            LlvmType::Struct {
                name: Some("dx.types.SamplePos".to_owned()),
                fields: vec![3, 3],
                is_packed: false,
            }, // 7: SamplePos
            LlvmType::Struct {
                name: Some("dx.types.fouri32".to_owned()),
                fields: vec![1, 1, 1, 1],
                is_packed: false,
            }, // 8: fouri32
            LlvmType::Struct {
                name: Some("dx.types.ResourceProperties".to_owned()),
                fields: vec![1, 1],
                is_packed: false,
            }, // 9: ResourceProperties
        ]
    }

    fn push_c_u32(values: &mut Vec<LlvmValue>, v: u32) -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(u64::from(v)),
            },
        });
        id
    }

    fn push_c_i1(values: &mut Vec<LlvmValue>, v: bool) -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty: 2,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 2,
                val: LlvmConstant::Int(u64::from(v)),
            },
        });
        id
    }

    fn push_c_f32(values: &mut Vec<LlvmValue>, v: f32) -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::FloatBits(v.to_bits()),
            },
        });
        id
    }

    fn push_undef(values: &mut Vec<LlvmValue>, ty: usize) -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Constant {
                ty,
                val: LlvmConstant::Undef,
            },
        });
        id
    }

    fn push_inst_val(values: &mut Vec<LlvmValue>, ty: usize) -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    }

    fn mk_call(
        res_id: Option<usize>,
        ret_ty: usize,
        callee: &str,
        args: Vec<usize>,
    ) -> IrInstruction {
        IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: callee.to_owned(),
            args,
        }
    }

    fn mk_test_module(
        stage: ShaderStage,
        resources: Vec<DxilResDesc>,
        values: Vec<LlvmValue>,
        blocks: Vec<Vec<IrInstruction>>,
    ) -> ParsedDxilModule {
        ParsedDxilModule {
            stage,
            sm_major: 6,
            sm_minor: 6,
            workgroup_size: [64, 1, 1],
            gs_state: None,
            ms_state: None,
            as_state: None,
            types: entry271_base_types(),
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            prim_outputs: Vec::new(),
            resources,
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values,
                blocks,
            }),
        }
    }

    #[test]
    fn entry271_texture_gather_dyn_offset_calc_lod_and_msaa_queries() {
        let mut values = Vec::new();
        let c0 = push_c_u32(&mut values, 0);
        let c1 = push_c_u32(&mut values, 1);
        let c2 = push_c_u32(&mut values, 2);
        let c3 = push_c_u32(&mut values, 3);
        let c4 = push_c_u32(&mut values, 4);
        let c_neg1 = push_c_u32(&mut values, (-1i32) as u32);
        let cf0 = push_c_f32(&mut values, 0.25);
        let cf1 = push_c_f32(&mut values, 0.75);
        let cf_cmp = push_c_f32(&mut values, 0.5);
        let cb_true = push_c_i1(&mut values, true);
        let cb_false = push_c_i1(&mut values, false);
        let undef_f = push_undef(&mut values, 3);
        let undef_i = push_undef(&mut values, 1);

        let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
        let op_tid = push_c_u32(&mut values, DXOP_THREAD_ID);
        let op_gather = push_c_u32(&mut values, DXOP_TEXTURE_GATHER);
        let op_gather_cmp = push_c_u32(&mut values, DXOP_TEXTURE_GATHER_CMP);
        let op_load = push_c_u32(&mut values, DXOP_TEXTURE_LOAD);
        let op_dims = push_c_u32(&mut values, DXOP_GET_DIMENSIONS);
        let op_sample_grad = push_c_u32(&mut values, DXOP_SAMPLE_GRAD);
        let op_sample_cmp_lz = push_c_u32(&mut values, DXOP_SAMPLE_CMP_LZ);
        let op_calc_lod = push_c_u32(&mut values, DXOP_CALCULATE_LOD);
        let op_tex2dms_sp = push_c_u32(&mut values, DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION);
        let op_rt_sp = push_c_u32(&mut values, DXOP_RENDER_TARGET_GET_SAMPLE_POSITION);
        let op_rt_sc = push_c_u32(&mut values, DXOP_RENDER_TARGET_GET_SAMPLE_COUNT);
        let op_tex_store = push_c_u32(&mut values, DXOP_TEXTURE_STORE);

        let h_tex2d = push_inst_val(&mut values, 4); // t0
        let h_texms = push_inst_val(&mut values, 4); // t1
        let h_texarr = push_inst_val(&mut values, 4); // t2
        let h_tex3d = push_inst_val(&mut values, 4); // t3
        let h_texcube = push_inst_val(&mut values, 4); // t4
        let h_smp = push_inst_val(&mut values, 4); // s0
        let h_uav = push_inst_val(&mut values, 4); // u0

        let dyn_x = push_inst_val(&mut values, 1);
        let dyn_bool = push_inst_val(&mut values, 2);
        let r_g_const = push_inst_val(&mut values, 5);
        let r_g_dyn = push_inst_val(&mut values, 5);
        let r_g_cmp_dyn = push_inst_val(&mut values, 5);
        let r_ld_ms = push_inst_val(&mut values, 5);
        let r_ld_off = push_inst_val(&mut values, 5);
        let r_dim_ms = push_inst_val(&mut values, 6);
        let r_dim_arr = push_inst_val(&mut values, 6);
        let r_dim_3d = push_inst_val(&mut values, 6);
        let r_dim_cube = push_inst_val(&mut values, 6);
        let r_dim_uav = push_inst_val(&mut values, 6);
        let r_grad = push_inst_val(&mut values, 5);
        let r_cmp_lz = push_inst_val(&mut values, 5);
        let r_lod_c = push_inst_val(&mut values, 3);
        let r_lod_u = push_inst_val(&mut values, 3);
        let r_lod_dyn = push_inst_val(&mut values, 3);
        let r_ms_sp = push_inst_val(&mut values, 7);
        let r_rt_sp = push_inst_val(&mut values, 7);
        let r_rt_sc = push_inst_val(&mut values, 1);
        let r_ms_sp_x = push_inst_val(&mut values, 3);
        let r_rt_sp_y = push_inst_val(&mut values, 3);
        let r_ms_cnt = push_inst_val(&mut values, 1);
        let r_sum_lod = push_inst_val(&mut values, 3);

        let resources = vec![
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Srv,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 2,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            }, // Texture2D
            DxilResDesc {
                range_id: 1,
                class: DxilResClass::Srv,
                space: 0,
                reg: 1,
                range_size: 1,
                shape: 3,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            }, // Texture2DMS
            DxilResDesc {
                range_id: 2,
                class: DxilResClass::Srv,
                space: 0,
                reg: 2,
                range_size: 1,
                shape: 7,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            }, // Texture2DArray
            DxilResDesc {
                range_id: 3,
                class: DxilResClass::Srv,
                space: 0,
                reg: 3,
                range_size: 1,
                shape: 4,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            }, // Texture3D
            DxilResDesc {
                range_id: 4,
                class: DxilResClass::Srv,
                space: 0,
                reg: 4,
                range_size: 1,
                shape: 5,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            }, // TextureCube
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Sampler,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 14,
                elem_type: 0,
                stride_bytes: 0,
                global_val_id: None,
            },
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Uav,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 2,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            }, // RWTexture2D
        ];

        let blk = vec![
            mk_call(
                Some(h_tex2d),
                4,
                "dx.op.createHandle",
                vec![op_create, c0, c0, c0, cb_false],
            ),
            mk_call(
                Some(h_texms),
                4,
                "dx.op.createHandle",
                vec![op_create, c0, c1, c1, cb_false],
            ),
            mk_call(
                Some(h_texarr),
                4,
                "dx.op.createHandle",
                vec![op_create, c0, c2, c2, cb_false],
            ),
            mk_call(
                Some(h_tex3d),
                4,
                "dx.op.createHandle",
                vec![op_create, c0, c3, c3, cb_false],
            ),
            mk_call(
                Some(h_texcube),
                4,
                "dx.op.createHandle",
                vec![op_create, c0, c4, c4, cb_false],
            ),
            mk_call(
                Some(h_smp),
                4,
                "dx.op.createHandle",
                vec![op_create, c3, c0, c0, cb_false],
            ),
            mk_call(
                Some(h_uav),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c0, c0, cb_false],
            ),
            mk_call(Some(dyn_x), 1, "dx.op.threadId.i32", vec![op_tid, c0]),
            IrInstruction::Cmp {
                res_id: dyn_bool,
                ty: 2,
                lhs: dyn_x,
                rhs: c0,
                pred: 32,
            },
            // Gather const offset & dynamic offset
            mk_call(
                Some(r_g_const),
                5,
                "dx.op.textureGather.f32",
                vec![
                    op_gather, h_tex2d, h_smp, cf0, cf1, undef_f, undef_f, c1, c_neg1, c2,
                ],
            ),
            mk_call(
                Some(r_g_dyn),
                5,
                "dx.op.textureGather.f32",
                vec![
                    op_gather, h_tex2d, h_smp, cf0, cf1, undef_f, undef_f, dyn_x, c1, c0,
                ],
            ),
            mk_call(
                Some(r_g_cmp_dyn),
                5,
                "dx.op.textureGatherCmp.f32",
                vec![
                    op_gather_cmp,
                    h_tex2d,
                    h_smp,
                    cf0,
                    cf1,
                    undef_f,
                    undef_f,
                    dyn_x,
                    c0,
                    c0,
                    cf_cmp,
                ],
            ),
            // TextureLoad MSAA sample index & offset
            mk_call(
                Some(r_ld_ms),
                5,
                "dx.op.textureLoad.f32",
                vec![
                    op_load, h_texms, c2, dyn_x, c1, undef_i, c1, c_neg1, undef_i,
                ],
            ),
            mk_call(
                Some(r_ld_off),
                5,
                "dx.op.textureLoad.f32",
                vec![op_load, h_tex2d, c0, dyn_x, c1, undef_i, c1, c2, undef_i],
            ),
            // GetDimensions across shapes
            mk_call(
                Some(r_dim_ms),
                6,
                "dx.op.getDimensions",
                vec![op_dims, h_texms, undef_i],
            ),
            mk_call(
                Some(r_dim_arr),
                6,
                "dx.op.getDimensions",
                vec![op_dims, h_texarr, c0],
            ),
            mk_call(
                Some(r_dim_3d),
                6,
                "dx.op.getDimensions",
                vec![op_dims, h_tex3d, c0],
            ),
            mk_call(
                Some(r_dim_cube),
                6,
                "dx.op.getDimensions",
                vec![op_dims, h_texcube, c0],
            ),
            mk_call(
                Some(r_dim_uav),
                6,
                "dx.op.getDimensions",
                vec![op_dims, h_uav, undef_i],
            ),
            // SampleGrad & SampleCmpLevelZero
            mk_call(
                Some(r_grad),
                5,
                "dx.op.sampleGrad.f32",
                vec![
                    op_sample_grad,
                    h_tex2d,
                    h_smp,
                    cf0,
                    cf1,
                    undef_f,
                    undef_f,
                    c0,
                    c0,
                    undef_i,
                    cf0,
                    cf1,
                    undef_f,
                    cf1,
                    cf0,
                    undef_f,
                ],
            ),
            mk_call(
                Some(r_cmp_lz),
                5,
                "dx.op.sampleCmpLevelZero.f32",
                vec![
                    op_sample_cmp_lz,
                    h_tex2d,
                    h_smp,
                    cf0,
                    cf1,
                    undef_f,
                    undef_f,
                    c1,
                    c0,
                    undef_i,
                    cf_cmp,
                ],
            ),
            // CalculateLOD (clamped, unclamped, dynamic)
            mk_call(
                Some(r_lod_c),
                3,
                "dx.op.calculateLOD.f32",
                vec![op_calc_lod, h_tex2d, h_smp, cf0, cf1, undef_f, cb_true],
            ),
            mk_call(
                Some(r_lod_u),
                3,
                "dx.op.calculateLOD.f32",
                vec![op_calc_lod, h_tex2d, h_smp, cf0, cf1, undef_f, cb_false],
            ),
            mk_call(
                Some(r_lod_dyn),
                3,
                "dx.op.calculateLOD.f32",
                vec![op_calc_lod, h_tex2d, h_smp, cf0, cf1, undef_f, dyn_bool],
            ),
            // Sample positions & count
            mk_call(
                Some(r_ms_sp),
                7,
                "dx.op.texture2DMSGetSamplePosition",
                vec![op_tex2dms_sp, h_texms, dyn_x],
            ),
            mk_call(
                Some(r_rt_sp),
                7,
                "dx.op.renderTargetGetSamplePosition",
                vec![op_rt_sp, dyn_x],
            ),
            mk_call(
                Some(r_rt_sc),
                1,
                "dx.op.renderTargetGetSampleCount",
                vec![op_rt_sc],
            ),
            IrInstruction::ExtractVal {
                res_id: r_ms_sp_x,
                ty: 3,
                agg: r_ms_sp,
                indices: vec![0],
            },
            IrInstruction::ExtractVal {
                res_id: r_rt_sp_y,
                ty: 3,
                agg: r_rt_sp,
                indices: vec![1],
            },
            IrInstruction::ExtractVal {
                res_id: r_ms_cnt,
                ty: 1,
                agg: r_dim_ms,
                indices: vec![3],
            },
            IrInstruction::BinOp {
                res_id: r_sum_lod,
                ty: 3,
                op: 0,
                lhs: r_lod_c,
                rhs: r_lod_u,
            },
            mk_call(
                None,
                0,
                "dx.op.textureStore.f32",
                vec![
                    op_tex_store,
                    h_uav,
                    c0,
                    c0,
                    undef_i,
                    r_sum_lod,
                    r_ms_sp_x,
                    r_rt_sp_y,
                    r_lod_dyn,
                    r_rt_sc,
                ],
            ),
            mk_call(
                None,
                0,
                "dx.op.textureStore.f32",
                vec![
                    op_tex_store,
                    h_uav,
                    c1,
                    c0,
                    undef_i,
                    r_g_const,
                    r_g_dyn,
                    r_g_cmp_dyn,
                    r_ms_cnt,
                    c0,
                ],
            ),
            IrInstruction::Ret { val: None },
        ];

        let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower SM6 texture/LOD/MSAA shader");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for SM6 texture/LOD/MSAA shader");

        let insts = decode_spv_insts(&words);
        let caps = spv_caps(&insts);
        assert!(caps.contains(&CAP_IMAGE_QUERY), "missing ImageQuery cap");
        assert!(
            caps.contains(&CAP_IMAGE_GATHER_EXTENDED),
            "missing ImageGatherExtended cap"
        );

        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_IMAGE_GATHER
                && ops.get(5) == Some(&IMAGE_OPERAND_CONST_OFFSET)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_IMAGE_GATHER && ops.get(5) == Some(&IMAGE_OPERAND_OFFSET)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_IMAGE_DREF_GATHER
                && ops.get(5) == Some(&IMAGE_OPERAND_OFFSET)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_IMAGE_FETCH && ops.get(4) == Some(&IMAGE_OPERAND_SAMPLE)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
                && (ops.get(4).copied().unwrap_or(0) & IMAGE_OPERAND_GRAD) != 0));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                && (ops.get(5).copied().unwrap_or(0) & IMAGE_OPERAND_LOD) != 0));
        assert_eq!(
            insts
                .iter()
                .filter(|(op, _)| *op == OP_IMAGE_QUERY_LOD)
                .count(),
            3
        );
        assert!(insts.iter().filter(|(op, _)| *op == OP_IMAGE_QUERY_SAMPLES).count() >= 2, "expected OpImageQuerySamples for both GetDimensions(Texture2DMS) and Texture2DMSGetSamplePosition");
        assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_QUERY_SIZE));
        assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_QUERY_SIZE_LOD));
        assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_QUERY_LEVELS));
        assert!(insts.iter().any(|(op, _)| *op == OP_SPEC_CONSTANT));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_SPEC_ID)));

        // Trace ImageWrite operand back to real OpImageQueryLod, OpImageQuerySamples, and OpSpecConstant.
        let defs = spv_def_map(&insts);
        let img_writes: Vec<&Vec<u32>> = insts
            .iter()
            .filter_map(|(op, ops)| (*op == OP_IMAGE_WRITE).then_some(ops))
            .collect();
        assert_eq!(img_writes.len(), 2);
        let w0_texel = defs
            .get(&img_writes[0][2])
            .expect("texel composite construct");
        assert_eq!(w0_texel.0, OP_COMPOSITE_CONSTRUCT);
        let ch0 = defs
            .get(&w0_texel.1[2])
            .expect("sum of clamped and unclamped lod");
        assert_eq!(ch0.0, OP_F_ADD);
        let lod0_def = defs.get(&ch0.1[2]).expect("clamped lod extract");
        assert_eq!(lod0_def.0, OP_COMPOSITE_EXTRACT);
        assert_eq!(lod0_def.1[3], 0, "clamped LOD must extract component 0");
        let lod1_def = defs.get(&ch0.1[3]).expect("unclamped lod extract");
        assert_eq!(lod1_def.0, OP_COMPOSITE_EXTRACT);
        assert_eq!(lod1_def.1[3], 1, "unclamped LOD must extract component 1");
        assert_eq!(
            defs.get(&lod0_def.1[2]).map(|d| d.0),
            Some(OP_IMAGE_QUERY_LOD)
        );
        assert_eq!(
            defs.get(&lod1_def.1[2]).map(|d| d.0),
            Some(OP_IMAGE_QUERY_LOD)
        );
    }

    #[test]
    fn entry271_wave_all_equal_and_sm6_wave_intrinsics_wave32_wave64() {
        let mut values = Vec::new();
        let c0 = push_c_u32(&mut values, 0);
        let c1 = push_c_u32(&mut values, 1);
        let c2 = push_c_u32(&mut values, 2);
        let c3 = push_c_u32(&mut values, 3);
        let cf1 = push_c_f32(&mut values, 1.5);
        let undef_i = push_undef(&mut values, 1);

        let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
        let op_tid = push_c_u32(&mut values, DXOP_THREAD_ID);
        let op_lane_idx = push_c_u32(&mut values, DXOP_WAVE_GET_LANE_INDEX);
        let op_lane_cnt = push_c_u32(&mut values, DXOP_WAVE_GET_LANE_COUNT);
        let op_all_eq = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_ALL_EQUAL);
        let op_ballot = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_BALLOT);
        let op_read_at = push_c_u32(&mut values, DXOP_WAVE_READ_LANE_AT);
        let op_read_first = push_c_u32(&mut values, DXOP_WAVE_READ_LANE_FIRST);
        let op_active_op = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_OP);
        let op_active_bit = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_BIT);
        let op_prefix_op = push_c_u32(&mut values, DXOP_WAVE_PREFIX_OP);
        let op_quad_at = push_c_u32(&mut values, DXOP_QUAD_READ_LANE_AT);
        let op_quad_op = push_c_u32(&mut values, DXOP_QUAD_OP);
        let op_buf_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

        let h_uav = push_inst_val(&mut values, 4);
        let tid = push_inst_val(&mut values, 1);
        let b_pred = push_inst_val(&mut values, 2);
        let lane_idx = push_inst_val(&mut values, 1);
        let lane_cnt = push_inst_val(&mut values, 1);
        let eq_i = push_inst_val(&mut values, 2);
        let eq_f = push_inst_val(&mut values, 2);
        let eq_b = push_inst_val(&mut values, 2);
        let ballot = push_inst_val(&mut values, 8);
        let ballot_hi = push_inst_val(&mut values, 1); // upper 32 bits for Wave64
        let rl_at = push_inst_val(&mut values, 1);
        let rl_first = push_inst_val(&mut values, 1);
        let w_sum = push_inst_val(&mut values, 1);
        let w_umin = push_inst_val(&mut values, 1);
        let w_and = push_inst_val(&mut values, 1);
        let w_or = push_inst_val(&mut values, 1);
        let w_xor = push_inst_val(&mut values, 1);
        let p_sum = push_inst_val(&mut values, 1);
        let p_prod = push_inst_val(&mut values, 3);
        let q_at = push_inst_val(&mut values, 1);
        let q_swap_x = push_inst_val(&mut values, 1);
        let q_swap_y = push_inst_val(&mut values, 1);
        let q_swap_d = push_inst_val(&mut values, 1);

        let resources = vec![DxilResDesc {
            range_id: 0,
            class: DxilResClass::Uav,
            space: 0,
            reg: 0,
            range_size: 1,
            shape: 11,
            elem_type: 5,
            stride_bytes: 0,
            global_val_id: None,
        }];
        let cb_false = push_c_i1(&mut values, false);
        let blk = vec![
            mk_call(
                Some(h_uav),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c0, c0, cb_false],
            ),
            mk_call(Some(tid), 1, "dx.op.threadId.i32", vec![op_tid, c0]),
            IrInstruction::Cmp {
                res_id: b_pred,
                ty: 2,
                lhs: tid,
                rhs: c0,
                pred: 32,
            },
            mk_call(
                Some(lane_idx),
                1,
                "dx.op.waveGetLaneIndex",
                vec![op_lane_idx],
            ),
            mk_call(
                Some(lane_cnt),
                1,
                "dx.op.waveGetLaneCount",
                vec![op_lane_cnt],
            ),
            mk_call(
                Some(eq_i),
                2,
                "dx.op.waveActiveAllEqual.i32",
                vec![op_all_eq, tid],
            ),
            mk_call(
                Some(eq_f),
                2,
                "dx.op.waveActiveAllEqual.f32",
                vec![op_all_eq, cf1],
            ),
            mk_call(
                Some(eq_b),
                2,
                "dx.op.waveActiveAllEqual.i1",
                vec![op_all_eq, b_pred],
            ),
            mk_call(
                Some(ballot),
                8,
                "dx.op.waveActiveBallot",
                vec![op_ballot, b_pred],
            ),
            IrInstruction::ExtractVal {
                res_id: ballot_hi,
                ty: 1,
                agg: ballot,
                indices: vec![1],
            },
            mk_call(
                Some(rl_at),
                1,
                "dx.op.waveReadLaneAt.i32",
                vec![op_read_at, tid, c1],
            ),
            mk_call(
                Some(rl_first),
                1,
                "dx.op.waveReadLaneFirst.i32",
                vec![op_read_first, tid],
            ),
            mk_call(
                Some(w_sum),
                1,
                "dx.op.waveActiveOp.i32",
                vec![op_active_op, tid, c0, c0],
            ),
            mk_call(
                Some(w_umin),
                1,
                "dx.op.waveActiveOp.i32",
                vec![op_active_op, tid, c2, c1],
            ),
            mk_call(
                Some(w_and),
                1,
                "dx.op.waveActiveBit.i32",
                vec![op_active_bit, tid, c0],
            ),
            mk_call(
                Some(w_or),
                1,
                "dx.op.waveActiveBit.i32",
                vec![op_active_bit, tid, c1],
            ),
            mk_call(
                Some(w_xor),
                1,
                "dx.op.waveActiveBit.i32",
                vec![op_active_bit, tid, c2],
            ),
            mk_call(
                Some(p_sum),
                1,
                "dx.op.wavePrefixOp.i32",
                vec![op_prefix_op, tid, c0, c0],
            ),
            mk_call(
                Some(p_prod),
                3,
                "dx.op.wavePrefixOp.f32",
                vec![op_prefix_op, cf1, c1, c0],
            ),
            mk_call(
                Some(q_at),
                1,
                "dx.op.quadReadLaneAt.i32",
                vec![op_quad_at, tid, c2],
            ),
            mk_call(
                Some(q_swap_x),
                1,
                "dx.op.quadOp.i32",
                vec![op_quad_op, tid, c0],
            ),
            mk_call(
                Some(q_swap_y),
                1,
                "dx.op.quadOp.i32",
                vec![op_quad_op, tid, c1],
            ),
            mk_call(
                Some(q_swap_d),
                1,
                "dx.op.quadOp.i32",
                vec![op_quad_op, tid, c2],
            ),
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.i32",
                vec![
                    op_buf_store,
                    h_uav,
                    c0,
                    undef_i,
                    lane_idx,
                    lane_cnt,
                    ballot_hi,
                    eq_i,
                    c3,
                ],
            ),
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.i32",
                vec![
                    op_buf_store,
                    h_uav,
                    c1,
                    undef_i,
                    rl_at,
                    rl_first,
                    w_sum,
                    w_umin,
                    c3,
                ],
            ),
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.i32",
                vec![
                    op_buf_store,
                    h_uav,
                    c2,
                    undef_i,
                    w_and,
                    w_or,
                    w_xor,
                    p_sum,
                    c3,
                ],
            ),
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.i32",
                vec![
                    op_buf_store,
                    h_uav,
                    c3,
                    undef_i,
                    q_at,
                    q_swap_x,
                    q_swap_y,
                    q_swap_d,
                    c3,
                ],
            ),
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.f32",
                vec![op_buf_store, h_uav, c0, undef_i, p_prod, eq_f, eq_b, c0, c1],
            ),
            IrInstruction::Ret { val: None },
        ];

        let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower SM6 wave/quad shader");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for SM6 wave/quad shader");

        let insts = decode_spv_insts(&words);
        let caps = spv_caps(&insts);
        for cap in [
            CAP_GROUP_NON_UNIFORM,
            CAP_GROUP_NON_UNIFORM_VOTE,
            CAP_GROUP_NON_UNIFORM_ARITHMETIC,
            CAP_GROUP_NON_UNIFORM_BALLOT,
            CAP_GROUP_NON_UNIFORM_SHUFFLE,
            CAP_GROUP_NON_UNIFORM_QUAD,
        ] {
            assert!(
                caps.contains(&cap),
                "missing GroupNonUniform capability {cap}"
            );
        }
        let consts = spv_const_u32_map(&insts);
        let all_eq_ops: Vec<&Vec<u32>> = insts
            .iter()
            .filter_map(|(op, ops)| (*op == OP_GROUP_NON_UNIFORM_ALL_EQUAL).then_some(ops))
            .collect();
        assert_eq!(
            all_eq_ops.len(),
            3,
            "expected 3 OpGroupNonUniformAllEqual instructions"
        );
        for ops in all_eq_ops {
            assert_eq!(consts.get(&ops[2]), Some(&SCOPE_SUBGROUP));
        }
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_I_ADD
                && consts.get(&ops[2]) == Some(&SCOPE_SUBGROUP)
                && ops[3] == GROUP_OP_EXCLUSIVE_SCAN));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_F_MUL
                && consts.get(&ops[2]) == Some(&SCOPE_SUBGROUP)
                && ops[3] == GROUP_OP_EXCLUSIVE_SCAN));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                && consts.get(&ops[2]) == Some(&SCOPE_SUBGROUP)));
        assert_eq!(
            insts
                .iter()
                .filter(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_QUAD_SWAP
                    && consts.get(&ops[2]) == Some(&SCOPE_SUBGROUP))
                .count(),
            3
        );
        assert!(insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BITWISE_AND));
        assert!(insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BITWISE_OR));
        assert!(insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BITWISE_XOR));
        assert!(insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE));
        assert!(insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
        assert!(insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_U_MIN));
        // Wave64 ballot lane extraction reads component 1 from v4u32 ballot.
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_COMPOSITE_EXTRACT && ops.get(3) == Some(&1)));
        assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.get(1..) == Some(&[DEC_BUILTIN, BUILTIN_SUBGROUP_SIZE])));
        assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.get(1..) == Some(&[DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID])));
    }

    #[test]
    fn entry271_dxr11_ray_query_full_intrinsics_and_operand_tracing() {
        let mut values = Vec::new();
        let c0 = push_c_u32(&mut values, 0);
        let c1 = push_c_u32(&mut values, 1);
        let c2 = push_c_u32(&mut values, 2);
        let c3 = push_c_u32(&mut values, 3);
        let c_mask = push_c_u32(&mut values, 0x1FF);
        let cf0 = push_c_f32(&mut values, 0.0);
        let cf1 = push_c_f32(&mut values, 1.0);
        let cf_tmin = push_c_f32(&mut values, 0.01);
        let cf_tmax = push_c_f32(&mut values, 100.0);
        let cb_false = push_c_i1(&mut values, false);
        let undef_i = push_undef(&mut values, 1);

        let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
        let op_alloc_rq = push_c_u32(&mut values, DXOP_ALLOCATE_RAY_QUERY);
        let op_trace = push_c_u32(&mut values, DXOP_RAY_QUERY_TRACE_RAY_INLINE);
        let op_proceed = push_c_u32(&mut values, DXOP_RAY_QUERY_PROCEED);
        let op_abort = push_c_u32(&mut values, DXOP_RAY_QUERY_ABORT);
        let op_commit_tri = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT);
        let op_commit_proc =
            push_c_u32(&mut values, DXOP_RAY_QUERY_COMMIT_PROCEDURAL_PRIMITIVE_HIT);
        let op_c_stat = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_STATUS);
        let op_cand_ty = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_TYPE);
        let op_cand_o2w = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4);
        let op_cand_w2o = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_WORLD_TO_OBJECT_3X4);
        let op_comm_o2w = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4);
        let op_comm_w2o = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4);
        let op_non_op = push_c_u32(
            &mut values,
            DXOP_RAY_QUERY_CANDIDATE_PROCEDURAL_PRIMITIVE_NON_OPAQUE,
        );
        let op_cand_ff = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_FRONT_FACE);
        let op_comm_ff = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE);
        let op_cand_bary = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_BARYCENTRICS);
        let op_comm_bary = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS);
        let op_rflags = push_c_u32(&mut values, DXOP_RAY_QUERY_RAY_FLAGS);
        let op_worig = push_c_u32(&mut values, DXOP_RAY_QUERY_WORLD_RAY_ORIGIN);
        let op_wdir = push_c_u32(&mut values, DXOP_RAY_QUERY_WORLD_RAY_DIRECTION);
        let op_tmin = push_c_u32(&mut values, DXOP_RAY_QUERY_RAY_TMIN);
        let op_cand_t = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T);
        let op_comm_t = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_RAY_T);
        let op_cand_iidx = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX);
        let op_cand_iid = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID);
        let op_cand_geo = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX);
        let op_cand_prim = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX);
        let op_cand_oorig = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN);
        let op_cand_odir = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_DIRECTION);
        let op_comm_iidx = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX);
        let op_comm_iid = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID);
        let op_comm_geo = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX);
        let op_comm_prim = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX);
        let op_comm_oorig = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN);
        let op_comm_odir = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION);
        let op_cand_sbt = push_c_u32(
            &mut values,
            DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX,
        );
        let op_comm_sbt = push_c_u32(
            &mut values,
            DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX,
        );
        let op_buf_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

        let h_as = push_inst_val(&mut values, 4);
        let h_uav = push_inst_val(&mut values, 4);
        let rq = push_inst_val(&mut values, 1);
        let proceeded = push_inst_val(&mut values, 2);
        let v_ids: Vec<usize> = (0..31).map(|_| push_inst_val(&mut values, 3)).collect();

        let resources = vec![
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Srv,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 16,
                elem_type: 0,
                stride_bytes: 0,
                global_val_id: None,
            }, // AccelerationStructure
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Uav,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 11,
                elem_type: 5,
                stride_bytes: 0,
                global_val_id: None,
            },
        ];

        // Put Proceed() loop across basic blocks to confirm RayQuery handle survives CFG lowering.
        let bb0 = vec![
            mk_call(
                Some(h_as),
                4,
                "dx.op.createHandle",
                vec![op_create, c0, c0, c0, cb_false],
            ),
            mk_call(
                Some(h_uav),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c0, c0, cb_false],
            ),
            mk_call(Some(rq), 1, "dx.op.allocateRayQuery", vec![op_alloc_rq, c0]),
            mk_call(
                None,
                0,
                "dx.op.rayQuery_TraceRayInline",
                vec![
                    op_trace, rq, h_as, c0, c_mask, cf0, cf0, cf0, cf_tmin, cf0, cf0, cf1, cf_tmax,
                ],
            ),
            mk_call(
                Some(proceeded),
                2,
                "dx.op.rayQuery_Proceed",
                vec![op_proceed, rq],
            ),
            IrInstruction::CondBr {
                cond: proceeded,
                true_bb: 1,
                false_bb: 2,
            },
        ];
        let bb1 = vec![
            mk_call(
                Some(v_ids[0]),
                1,
                "dx.op.rayQuery_CandidateType",
                vec![op_cand_ty, rq],
            ),
            mk_call(
                Some(v_ids[1]),
                2,
                "dx.op.rayQuery_CandidateProceduralPrimitiveNonOpaque",
                vec![op_non_op, rq],
            ),
            mk_call(
                Some(v_ids[2]),
                2,
                "dx.op.rayQuery_CandidateTriangleFrontFace",
                vec![op_cand_ff, rq],
            ),
            mk_call(
                Some(v_ids[3]),
                3,
                "dx.op.rayQuery_CandidateTriangleBarycentrics",
                vec![op_cand_bary, rq, c1],
            ),
            mk_call(
                Some(v_ids[4]),
                3,
                "dx.op.rayQuery_CandidateObjectToWorld3x4",
                vec![op_cand_o2w, rq, c1, c3],
            ),
            mk_call(
                Some(v_ids[5]),
                3,
                "dx.op.rayQuery_CandidateWorldToObject3x4",
                vec![op_cand_w2o, rq, c2, c0],
            ),
            mk_call(
                Some(v_ids[6]),
                3,
                "dx.op.rayQuery_CandidateTriangleRayT",
                vec![op_cand_t, rq],
            ),
            mk_call(
                Some(v_ids[7]),
                1,
                "dx.op.rayQuery_CandidateInstanceIndex",
                vec![op_cand_iidx, rq],
            ),
            mk_call(
                Some(v_ids[8]),
                1,
                "dx.op.rayQuery_CandidateInstanceID",
                vec![op_cand_iid, rq],
            ),
            mk_call(
                Some(v_ids[9]),
                1,
                "dx.op.rayQuery_CandidateGeometryIndex",
                vec![op_cand_geo, rq],
            ),
            mk_call(
                Some(v_ids[10]),
                1,
                "dx.op.rayQuery_CandidatePrimitiveIndex",
                vec![op_cand_prim, rq],
            ),
            mk_call(
                Some(v_ids[11]),
                3,
                "dx.op.rayQuery_CandidateObjectRayOrigin",
                vec![op_cand_oorig, rq, c0],
            ),
            mk_call(
                Some(v_ids[12]),
                3,
                "dx.op.rayQuery_CandidateObjectRayDirection",
                vec![op_cand_odir, rq, c2],
            ),
            mk_call(
                Some(v_ids[13]),
                1,
                "dx.op.rayQuery_CandidateInstanceContributionToHitGroupIndex",
                vec![op_cand_sbt, rq],
            ),
            mk_call(
                None,
                0,
                "dx.op.rayQuery_CommitNonOpaqueTriangleHit",
                vec![op_commit_tri, rq],
            ),
            mk_call(
                None,
                0,
                "dx.op.rayQuery_CommitProceduralPrimitiveHit",
                vec![op_commit_proc, rq, v_ids[6]],
            ),
            mk_call(None, 0, "dx.op.rayQuery_Abort", vec![op_abort, rq]),
            IrInstruction::Br { target_bb: 2 },
        ];
        let bb2 = vec![
            mk_call(
                Some(v_ids[14]),
                1,
                "dx.op.rayQuery_CommittedStatus",
                vec![op_c_stat, rq],
            ),
            mk_call(
                Some(v_ids[15]),
                2,
                "dx.op.rayQuery_CommittedTriangleFrontFace",
                vec![op_comm_ff, rq],
            ),
            mk_call(
                Some(v_ids[16]),
                3,
                "dx.op.rayQuery_CommittedTriangleBarycentrics",
                vec![op_comm_bary, rq, c0],
            ),
            mk_call(
                Some(v_ids[17]),
                3,
                "dx.op.rayQuery_CommittedObjectToWorld3x4",
                vec![op_comm_o2w, rq, c0, c3],
            ),
            mk_call(
                Some(v_ids[18]),
                3,
                "dx.op.rayQuery_CommittedWorldToObject3x4",
                vec![op_comm_w2o, rq, c2, c1],
            ),
            mk_call(
                Some(v_ids[19]),
                1,
                "dx.op.rayQuery_RayFlags",
                vec![op_rflags, rq],
            ),
            mk_call(
                Some(v_ids[20]),
                3,
                "dx.op.rayQuery_WorldRayOrigin",
                vec![op_worig, rq, c1],
            ),
            mk_call(
                Some(v_ids[21]),
                3,
                "dx.op.rayQuery_WorldRayDirection",
                vec![op_wdir, rq, c2],
            ),
            mk_call(
                Some(v_ids[22]),
                3,
                "dx.op.rayQuery_RayTMin",
                vec![op_tmin, rq],
            ),
            mk_call(
                Some(v_ids[23]),
                3,
                "dx.op.rayQuery_CommittedRayT",
                vec![op_comm_t, rq],
            ),
            mk_call(
                Some(v_ids[24]),
                1,
                "dx.op.rayQuery_CommittedInstanceIndex",
                vec![op_comm_iidx, rq],
            ),
            mk_call(
                Some(v_ids[25]),
                1,
                "dx.op.rayQuery_CommittedInstanceID",
                vec![op_comm_iid, rq],
            ),
            mk_call(
                Some(v_ids[26]),
                1,
                "dx.op.rayQuery_CommittedGeometryIndex",
                vec![op_comm_geo, rq],
            ),
            mk_call(
                Some(v_ids[27]),
                1,
                "dx.op.rayQuery_CommittedPrimitiveIndex",
                vec![op_comm_prim, rq],
            ),
            mk_call(
                Some(v_ids[28]),
                3,
                "dx.op.rayQuery_CommittedObjectRayOrigin",
                vec![op_comm_oorig, rq, c1],
            ),
            mk_call(
                Some(v_ids[29]),
                3,
                "dx.op.rayQuery_CommittedObjectRayDirection",
                vec![op_comm_odir, rq, c0],
            ),
            mk_call(
                Some(v_ids[30]),
                1,
                "dx.op.rayQuery_CommittedInstanceContributionToHitGroupIndex",
                vec![op_comm_sbt, rq],
            ),
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.f32",
                vec![
                    op_buf_store,
                    h_uav,
                    c0,
                    undef_i,
                    v_ids[16],
                    v_ids[17],
                    v_ids[18],
                    v_ids[23],
                    c3,
                ],
            ),
            IrInstruction::Ret { val: None },
        ];

        let mut module =
            mk_test_module(ShaderStage::Compute, resources, values, vec![bb0, bb1, bb2]);
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower DXR 1.1 RayQuery shader");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for DXR 1.1 RayQuery shader");

        let insts = decode_spv_insts(&words);
        let caps = spv_caps(&insts);
        assert!(caps.contains(&CAP_RAY_QUERY_KHR));
        assert!(!caps.contains(&CAP_RAY_TRACING_KHR));
        for req_op in [
            OP_TYPE_RAY_QUERY_KHR,
            OP_RAY_QUERY_INITIALIZE_KHR,
            OP_RAY_QUERY_PROCEED_KHR,
            OP_RAY_QUERY_TERMINATE_KHR,
            OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR,
            OP_RAY_QUERY_GENERATE_INTERSECTION_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
            OP_RAY_QUERY_GET_RAY_FLAGS_KHR,
            OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR,
            OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR,
            OP_RAY_QUERY_GET_RAY_TMIN_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR,
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR,
            OP_LOGICAL_NOT,
        ] {
            assert!(
                insts.iter().any(|(op, _)| *op == req_op),
                "missing RayQuery SPIR-V opcode {req_op}"
            );
        }
        // Verify AABB non-opaque inversion consumes CandidateAABBOpaqueKHR directly.
        let defs = spv_def_map(&insts);
        assert!(insts.iter().any(|(op, ops)| {
            *op == OP_LOGICAL_NOT
                && defs.get(&ops[2]).map(|d| d.0)
                    == Some(OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR)
        }));
        // Verify committed ObjectToWorld3x4(row=0, col=3) extracts [col=3, row=0].
        assert!(insts.iter().any(|(op, ops)| {
            *op == OP_COMPOSITE_EXTRACT
                && ops.len() == 5
                && ops[3] == 3
                && ops[4] == 0
                && defs.get(&ops[2]).map(|d| d.0)
                    == Some(OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR)
        }));
    }

    #[test]
    fn entry271_atomic_binop_and_cmp_xchg_buffers_and_typed_uav() {
        let mut values = Vec::new();
        let c0 = push_c_u32(&mut values, 0);
        let c1 = push_c_u32(&mut values, 1);
        let c2 = push_c_u32(&mut values, 2);
        let c4 = push_c_u32(&mut values, 4);
        let c8 = push_c_u32(&mut values, 8);
        let c_cmp = push_c_u32(&mut values, 0x1111);
        let c_new = push_c_u32(&mut values, 0x2222);
        let cb_false = push_c_i1(&mut values, false);
        let undef_i = push_undef(&mut values, 1);

        let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
        let op_heap = push_c_u32(&mut values, DXOP_CREATE_HANDLE_FROM_HEAP);
        let op_ann = push_c_u32(&mut values, DXOP_ANNOTATE_HANDLE);
        let op_bin = push_c_u32(&mut values, DXOP_ATOMIC_BINOP);
        let op_cas = push_c_u32(&mut values, DXOP_ATOMIC_CMP_XCHG);
        let op_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

        // ResourceProperties for RWByteAddressBuffer (kind 11 = 11, stride 0)
        let rp_raw = values.len();
        values.push(LlvmValue {
            ty: 9,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 9,
                val: LlvmConstant::Aggregate(vec![c0, c0]),
            },
        });
        let c_rp_w0 = push_c_u32(&mut values, 11 | (1 << 12)); // raw buffer + UAV flag
        let rp_raw_uav = values.len();
        values.push(LlvmValue {
            ty: 9,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 9,
                val: LlvmConstant::Aggregate(vec![c_rp_w0, c0]),
            },
        });
        let _ = rp_raw;

        let h_raw = push_inst_val(&mut values, 4);
        let h_struct = push_inst_val(&mut values, 4);
        let h_img = push_inst_val(&mut values, 4);
        let h_heap = push_inst_val(&mut values, 4);
        let h_heap_ann = push_inst_val(&mut values, 4);
        let r0 = push_inst_val(&mut values, 1);
        let r1 = push_inst_val(&mut values, 1);
        let r2 = push_inst_val(&mut values, 1);
        let r3 = push_inst_val(&mut values, 1);
        let r4 = push_inst_val(&mut values, 1);

        let resources = vec![
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Uav,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 11,
                elem_type: 5,
                stride_bytes: 0,
                global_val_id: None,
            }, // RWByteAddressBuffer
            DxilResDesc {
                range_id: 1,
                class: DxilResClass::Uav,
                space: 0,
                reg: 1,
                range_size: 1,
                shape: 12,
                elem_type: 5,
                stride_bytes: 16,
                global_val_id: None,
            }, // RWStructuredBuffer
            DxilResDesc {
                range_id: 2,
                class: DxilResClass::Uav,
                space: 0,
                reg: 2,
                range_size: 1,
                shape: 2,
                elem_type: 5,
                stride_bytes: 0,
                global_val_id: None,
            }, // RWTexture2D<uint>
        ];
        let blk = vec![
            mk_call(
                Some(h_raw),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c0, c0, cb_false],
            ),
            mk_call(
                Some(h_struct),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c1, c1, cb_false],
            ),
            mk_call(
                Some(h_img),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c2, c2, cb_false],
            ),
            mk_call(
                Some(h_heap),
                4,
                "dx.op.createHandleFromHeap",
                vec![op_heap, c0, cb_false, cb_false],
            ),
            mk_call(
                Some(h_heap_ann),
                4,
                "dx.op.annotateHandle",
                vec![op_ann, h_heap, rp_raw_uav],
            ),
            mk_call(
                Some(r0),
                1,
                "dx.op.atomicCompareExchange.i32",
                vec![op_cas, h_raw, c8, undef_i, undef_i, c_cmp, c_new],
            ),
            mk_call(
                Some(r1),
                1,
                "dx.op.atomicCompareExchange.i32",
                vec![op_cas, h_struct, c1, c4, undef_i, c_cmp, c_new],
            ),
            mk_call(
                Some(r2),
                1,
                "dx.op.atomicCompareExchange.i32",
                vec![op_cas, h_img, c1, c2, undef_i, c_cmp, c_new],
            ),
            mk_call(
                Some(r3),
                1,
                "dx.op.atomicCompareExchange.i32",
                vec![op_cas, h_heap_ann, c4, undef_i, undef_i, c_cmp, c_new],
            ),
            mk_call(
                Some(r4),
                1,
                "dx.op.atomicBinOp.i32",
                vec![op_bin, h_raw, c0, c0, undef_i, undef_i, c1],
            ),
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.i32",
                vec![op_store, h_raw, c0, undef_i, r0, r1, r2, r3, c_cmp],
            ),
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.i32",
                vec![op_store, h_raw, c4, undef_i, r4, c0, c0, c0, c1],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower atomic CAS + BinOp shader");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for atomic CAS + BinOp shader");

        let insts = decode_spv_insts(&words);
        let consts = spv_const_u32_map(&insts);
        let cas_ops: Vec<&Vec<u32>> = insts
            .iter()
            .filter_map(|(op, ops)| (*op == OP_ATOMIC_COMPARE_EXCHANGE).then_some(ops))
            .collect();
        assert_eq!(
            cas_ops.len(),
            4,
            "expected 4 OpAtomicCompareExchange ops (raw, struct, img, bindless)"
        );
        for ops in cas_ops {
            // SPIR-V operand order: value (new = 0x2222) at index 6, comparator (cmp = 0x1111) at index 7.
            assert_eq!(
                consts.get(&ops[6]),
                Some(&0x2222),
                "value operand must be newValue"
            );
            assert_eq!(
                consts.get(&ops[7]),
                Some(&0x1111),
                "comparator operand must be compareValue"
            );
        }
        assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_TEXEL_POINTER));
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(7) == Some(&33)),
            "atomic RWTexture2D<uint> must use R32ui image format (33)"
        );
    }

    #[test]
    fn entry271_bindless_buffer_get_dimensions() {
        let mut values = Vec::new();
        let c0 = push_c_u32(&mut values, 0);
        let c1 = push_c_u32(&mut values, 1);
        let c_stride = push_c_u32(&mut values, 16);
        let c_rp_struct = push_c_u32(&mut values, 12 | (1 << 12)); // StructuredBuffer UAV
        let c_rp_raw = push_c_u32(&mut values, 11 | (1 << 12)); // RawBuffer UAV
        let cb_false = push_c_i1(&mut values, false);
        let cb_true = push_c_i1(&mut values, true);
        let undef_i = push_undef(&mut values, 1);

        let rp_struct = values.len();
        values.push(LlvmValue {
            ty: 9,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 9,
                val: LlvmConstant::Aggregate(vec![c_rp_struct, c_stride]),
            },
        });
        let rp_raw = values.len();
        values.push(LlvmValue {
            ty: 9,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 9,
                val: LlvmConstant::Aggregate(vec![c_rp_raw, c0]),
            },
        });

        let op_heap = push_c_u32(&mut values, DXOP_CREATE_HANDLE_FROM_HEAP);
        let op_ann = push_c_u32(&mut values, DXOP_ANNOTATE_HANDLE);
        let op_dims = push_c_u32(&mut values, DXOP_GET_DIMENSIONS);
        let op_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

        let h0 = push_inst_val(&mut values, 4);
        let h_struct = push_inst_val(&mut values, 4);
        let h1 = push_inst_val(&mut values, 4);
        let h_raw = push_inst_val(&mut values, 4);
        let d_struct = push_inst_val(&mut values, 6);
        let d_raw = push_inst_val(&mut values, 6);
        let n_structs = push_inst_val(&mut values, 1);
        let stride_out = push_inst_val(&mut values, 1);
        let raw_bytes = push_inst_val(&mut values, 1);

        let blk = vec![
            mk_call(
                Some(h0),
                4,
                "dx.op.createHandleFromHeap",
                vec![op_heap, c0, cb_false, cb_true],
            ),
            mk_call(
                Some(h_struct),
                4,
                "dx.op.annotateHandle",
                vec![op_ann, h0, rp_struct],
            ),
            mk_call(
                Some(h1),
                4,
                "dx.op.createHandleFromHeap",
                vec![op_heap, c1, cb_false, cb_false],
            ),
            mk_call(
                Some(h_raw),
                4,
                "dx.op.annotateHandle",
                vec![op_ann, h1, rp_raw],
            ),
            mk_call(
                Some(d_struct),
                6,
                "dx.op.getDimensions",
                vec![op_dims, h_struct, undef_i],
            ),
            mk_call(
                Some(d_raw),
                6,
                "dx.op.getDimensions",
                vec![op_dims, h_raw, undef_i],
            ),
            IrInstruction::ExtractVal {
                res_id: n_structs,
                ty: 1,
                agg: d_struct,
                indices: vec![0],
            },
            IrInstruction::ExtractVal {
                res_id: stride_out,
                ty: 1,
                agg: d_struct,
                indices: vec![1],
            },
            IrInstruction::ExtractVal {
                res_id: raw_bytes,
                ty: 1,
                agg: d_raw,
                indices: vec![0],
            },
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.i32",
                vec![
                    op_store, h_raw, c0, undef_i, n_structs, stride_out, raw_bytes, c0, c1,
                ],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = mk_test_module(ShaderStage::Compute, Vec::new(), values, vec![blk]);
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower bindless buffer GetDimensions");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for bindless buffer GetDimensions");

        let insts = decode_spv_insts(&words);
        assert_eq!(
            insts
                .iter()
                .filter(|(op, _)| *op == OP_ARRAY_LENGTH)
                .count(),
            2
        );
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM)));
    }

    #[test]
    fn entry271_malformed_operands_rejected() {
        let lower_one =
            |resources: Vec<DxilResDesc>, values: Vec<LlvmValue>, blk: Vec<IrInstruction>| {
                let mut m = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
                let f = m.entry_function.take().unwrap();
                let mut ctx = DxilSpirvCtx::new(&m);
                ctx.lower_function(&f)
            };

        // Missing arg for texture2DMSGetSamplePosition
        {
            let mut v = Vec::new();
            let op = push_c_u32(&mut v, DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION);
            let res = push_inst_val(&mut v, 7);
            assert!(lower_one(
                Vec::new(),
                v,
                vec![
                    mk_call(Some(res), 7, "dx.op.texture2DMSGetSamplePosition", vec![op]),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
        // Non-MSAA texture passed to texture2DMSGetSamplePosition
        {
            let mut v = Vec::new();
            let c0 = push_c_u32(&mut v, 0);
            let cb = push_c_i1(&mut v, false);
            let op_c = push_c_u32(&mut v, DXOP_CREATE_HANDLE);
            let op_sp = push_c_u32(&mut v, DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION);
            let h = push_inst_val(&mut v, 4);
            let res = push_inst_val(&mut v, 7);
            let r = vec![DxilResDesc {
                range_id: 0,
                class: DxilResClass::Srv,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 2,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            }];
            assert!(lower_one(
                r,
                v,
                vec![
                    mk_call(Some(h), 4, "dx.op.createHandle", vec![op_c, c0, c0, c0, cb]),
                    mk_call(
                        Some(res),
                        7,
                        "dx.op.texture2DMSGetSamplePosition",
                        vec![op_sp, h, c0]
                    ),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
        // Missing arg for calculateLOD
        {
            let mut v = Vec::new();
            let op = push_c_u32(&mut v, DXOP_CALCULATE_LOD);
            let res = push_inst_val(&mut v, 3);
            assert!(lower_one(
                Vec::new(),
                v,
                vec![
                    mk_call(Some(res), 3, "dx.op.calculateLOD.f32", vec![op]),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
        // Missing arg for atomicCompareExchange
        {
            let mut v = Vec::new();
            let op = push_c_u32(&mut v, DXOP_ATOMIC_CMP_XCHG);
            let res = push_inst_val(&mut v, 1);
            assert!(lower_one(
                Vec::new(),
                v,
                vec![
                    mk_call(Some(res), 1, "dx.op.atomicCompareExchange.i32", vec![op]),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
        // Missing arg for waveActiveAllEqual
        {
            let mut v = Vec::new();
            let op = push_c_u32(&mut v, DXOP_WAVE_ACTIVE_ALL_EQUAL);
            let res = push_inst_val(&mut v, 2);
            assert!(lower_one(
                Vec::new(),
                v,
                vec![
                    mk_call(Some(res), 2, "dx.op.waveActiveAllEqual.i32", vec![op]),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
        // Unresolved RayQuery handle
        {
            let mut v = Vec::new();
            let op = push_c_u32(&mut v, DXOP_RAY_QUERY_PROCEED);
            let bogus = push_c_u32(&mut v, 99);
            let res = push_inst_val(&mut v, 2);
            assert!(lower_one(
                Vec::new(),
                v,
                vec![
                    mk_call(Some(res), 2, "dx.op.rayQuery_Proceed", vec![op, bogus]),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
        // Out-of-range matrix row=3 on rayQuery_CommittedObjectToWorld3x4
        {
            let mut v = Vec::new();
            let c0 = push_c_u32(&mut v, 0);
            let c3 = push_c_u32(&mut v, 3);
            let op_a = push_c_u32(&mut v, DXOP_ALLOCATE_RAY_QUERY);
            let op_m = push_c_u32(&mut v, DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4);
            let rq = push_inst_val(&mut v, 1);
            let res = push_inst_val(&mut v, 3);
            assert!(lower_one(
                Vec::new(),
                v,
                vec![
                    mk_call(Some(rq), 1, "dx.op.allocateRayQuery", vec![op_a, c0]),
                    mk_call(
                        Some(res),
                        3,
                        "dx.op.rayQuery_CommittedObjectToWorld3x4",
                        vec![op_m, rq, c3, c0]
                    ),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
        // Out-of-range barycentric component=2 on rayQuery_CommittedTriangleBarycentrics
        {
            let mut v = Vec::new();
            let c0 = push_c_u32(&mut v, 0);
            let c2 = push_c_u32(&mut v, 2);
            let op_a = push_c_u32(&mut v, DXOP_ALLOCATE_RAY_QUERY);
            let op_b = push_c_u32(&mut v, DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS);
            let rq = push_inst_val(&mut v, 1);
            let res = push_inst_val(&mut v, 3);
            assert!(lower_one(
                Vec::new(),
                v,
                vec![
                    mk_call(Some(rq), 1, "dx.op.allocateRayQuery", vec![op_a, c0]),
                    mk_call(
                        Some(res),
                        3,
                        "dx.op.rayQuery_CommittedTriangleBarycentrics",
                        vec![op_b, rq, c2]
                    ),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
        // Missing args for rayQuery_TraceRayInline
        {
            let mut v = Vec::new();
            let op = push_c_u32(&mut v, DXOP_RAY_QUERY_TRACE_RAY_INLINE);
            assert!(lower_one(
                Vec::new(),
                v,
                vec![
                    mk_call(None, 0, "dx.op.rayQuery_TraceRayInline", vec![op]),
                    IrInstruction::Ret { val: None }
                ]
            )
            .is_err());
        }
    }
}
