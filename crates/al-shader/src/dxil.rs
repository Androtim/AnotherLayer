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
    SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY, SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY,
    SPIRV_BINDING_BINDLESS_TEX_ARRAY,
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
const MAX_TOTAL_BITCODE_OPS: usize = 4_194_304;
const MAX_TOTAL_BLOB_BYTES: usize = MAX_BITCODE_BYTES;
const MAX_ABBREVS_PER_BLOCK: usize = 4096;
const MAX_TYPES: usize = 16_384;
const MAX_METADATA: usize = 65_536;
const MAX_VALUES: usize = 131_072;
const MAX_FUNCTIONS: usize = 1024;
const MAX_TOTAL_FN_VALUES: usize = 524_288;
const MAX_BASIC_BLOCKS: usize = 16_384;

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
const FUNC_CODE_INST_CMPXCHG_OLD: u32 = 36;
const FUNC_CODE_INST_CMPXCHG: u32 = 37;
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
const DXOP_ISFINITE: u32 = 10;
const DXOP_ISNORMAL: u32 = 11;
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
// Spec: DxilConstants.h / hctdb.py: 42 = UMul (struct return), 43 = UDiv (struct return).
const DXOP_UDIV: u32 = 43;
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
// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/DXIL/DxilConstants.h
const DXOP_CHECK_ACCESS_FULLY_MAPPED: u32 = 71;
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
const DXOP_EVAL_SNAPPED: u32 = 87;
const DXOP_EVAL_SAMPLE_INDEX: u32 = 88;
const DXOP_EVAL_CENTROID: u32 = 89;
const DXOP_SAMPLE_INDEX: u32 = 90;
const DXOP_COVERAGE: u32 = 91;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_GROUP_ID: u32 = 94;
const DXOP_THREAD_ID_IN_GROUP: u32 = 95;
const DXOP_FLATTENED_THREAD_ID_IN_GROUP: u32 = 96;
const DXOP_EMIT_STREAM: u32 = 97;
const DXOP_CUT_STREAM: u32 = 98;
const DXOP_EMIT_THEN_CUT_STREAM: u32 = 99;
const DXOP_GS_INSTANCE_ID: u32 = 100;
const DXOP_LOAD_OUTPUT_CONTROL_POINT: u32 = 103;
const DXOP_LOAD_PATCH_CONSTANT: u32 = 104;
const DXOP_DOMAIN_LOCATION: u32 = 105;
const DXOP_STORE_PATCH_CONSTANT: u32 = 106;
const DXOP_OUTPUT_CONTROL_POINT_ID: u32 = 107;
const DXOP_PRIMITIVE_ID: u32 = 108;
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
const DXOP_INSTANCE_ID: u32 = 141;
const DXOP_INSTANCE_INDEX: u32 = 142;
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
const DXOP_IGNORE_HIT: u32 = 155;
const DXOP_ACCEPT_HIT_AND_END_SEARCH: u32 = 156;
const DXOP_TRACE_RAY: u32 = 157;
const DXOP_REPORT_HIT: u32 = 158;
const DXOP_CALL_SHADER: u32 = 159;
const DXOP_CREATE_HANDLE_FOR_LIB: u32 = 160;
const DXOP_PRIMITIVE_INDEX: u32 = 161;
const DXOP_DOT2_ADD_HALF: u32 = 162;
const DXOP_DOT4_ADD_I8_PACKED: u32 = 163;
const DXOP_DOT4_ADD_U8_PACKED: u32 = 164;
const DXOP_WAVE_MATCH: u32 = 165;
const DXOP_WAVE_MULTI_PREFIX_OP: u32 = 166;
const DXOP_WAVE_MULTI_PREFIX_BIT_COUNT: u32 = 167;
const DXOP_SET_MESH_OUTPUT_COUNTS: u32 = 168;
const DXOP_EMIT_INDICES: u32 = 169;
const DXOP_GET_MESH_PAYLOAD: u32 = 170;
const DXOP_STORE_VERTEX_OUTPUT: u32 = 171;
const DXOP_STORE_PRIMITIVE_OUTPUT: u32 = 172;
const DXOP_DISPATCH_MESH: u32 = 173;
const DXOP_UNPACK_4X8: u32 = 219;
const DXOP_PACK_4X8: u32 = 220;
const DXOP_IS_HELPER_LANE: u32 = 221;
const DXOP_QUAD_VOTE: u32 = 222;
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
const DXOP_GEOMETRY_INDEX: u32 = 213;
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
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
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
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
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
const OP_EMIT_STREAM_VERTEX: u16 = 220;
const OP_END_STREAM_PRIMITIVE: u16 = 221;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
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
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_IMAGE_SPARSE_READ: u16 = 320;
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
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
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
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;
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
const GLSL_S_CLAMP: u32 = 45;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;
const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;
const GLSL_N_MIN: u32 = 79;
const GLSL_N_MAX: u32 = 80;
const GLSL_N_CLAMP: u32 = 81;

const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT64_IMAGE_EXT: u32 = 5016;
const IMAGE_FORMAT_R32I: u32 = 24;
const IMAGE_FORMAT_R32UI: u32 = 33;
const IMAGE_FORMAT_R64UI: u32 = 40;
const IMAGE_FORMAT_R64I: u32 = 41;
const CAP_INT16: u32 = 22;
const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
const CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 28;
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_IMAGE_MS_ARRAY: u32 = 48;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_MIN_LOD: u32 = 42;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_GEOMETRY_STREAMS: u32 = 54;
const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
#[allow(dead_code)]
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
#[allow(dead_code)]
const CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4434;
const CAP_MULTI_VIEW: u32 = 4439;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5306;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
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
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_SPACING_FRACTIONAL_EVEN: u32 = 2;
const EXEC_MODE_SPACING_FRACTIONAL_ODD: u32 = 3;
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_VERTEX_ORDER_CCW: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_POINT_MODE: u32 = 10;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_INPUT_POINTS: u32 = 19;
const EXEC_MODE_INPUT_LINES: u32 = 20;
const EXEC_MODE_INPUT_LINES_ADJACENCY: u32 = 21;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_INPUT_TRIANGLES_ADJACENCY: u32 = 23;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_ISOLINES: u32 = 25;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
const EXEC_MODE_OUTPUT_LINE_STRIP: u32 = 28;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;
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
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_SHADER_RECORD_BUFFER_KHR: u32 = 5343;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

const DEC_SPEC_ID: u32 = 1;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_PATCH: u32 = 15;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_INVARIANT: u32 = 18;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const DEC_NON_UNIFORM: u32 = 5300;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_INSTANCE_ID: u32 = 6;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_VIEW_INDEX: u32 = 4440;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;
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
const BUILTIN_RAY_GEOMETRY_INDEX_KHR: u32 = 5352;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const GROUP_OP_REDUCE: u32 = 0;
const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;
const SEMANTICS_ACQUIRE_RELEASE: u32 = 0x0008;
const SEMANTICS_UNIFORM_MEMORY: u32 = 0x0040;
const SEMANTICS_WORKGROUP_MEMORY: u32 = 0x0100;
const SEMANTICS_IMAGE_MEMORY: u32 = 0x0800;
const SEMANTICS_ACQUIRE_RELEASE_WORKGROUP: u32 = 0x0108;
const IMAGE_OPERAND_BIAS: u32 = 0x01;
const IMAGE_OPERAND_LOD: u32 = 0x02;
const IMAGE_OPERAND_GRAD: u32 = 0x04;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x08;
const IMAGE_OPERAND_OFFSET: u32 = 0x10;
const IMAGE_OPERAND_SAMPLE: u32 = 0x40;
const IMAGE_OPERAND_MIN_LOD: u32 = 0x80;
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
        total_ops: &mut usize,
        total_blob_bytes: &mut usize,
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
                    let is_zero_bit =
                        matches!(&**elem_op, AbbrevOp::Literal(_) | AbbrevOp::Fixed(0));
                    let max_array_len = if is_zero_bit { 1024 } else { 262_144 };
                    if len > max_array_len {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "bitcode array length overflow",
                        ));
                    }
                    *total_ops = total_ops.saturating_add(len);
                    if *total_ops > MAX_TOTAL_BITCODE_OPS {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "DXIL bitcode total operand count exceeds safety limit",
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
                    if byte_end > end_bits / 8 || byte_end > self.data.len() {
                        return Err(AlError::parse("shader::dxil", "blob exceeds block bounds"));
                    }
                    *total_blob_bytes = total_blob_bytes.saturating_add(len);
                    if *total_blob_bytes > MAX_TOTAL_BLOB_BYTES {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "DXIL bitcode cumulative blob bytes exceed safety limit",
                        ));
                    }
                    blob = self.data[byte_off..byte_end].to_vec();
                    self.bit_pos = byte_end * 8;
                    self.align_32(end_bits)?;
                }
                scalar => {
                    *total_ops = total_ops.saturating_add(1);
                    if *total_ops > MAX_TOTAL_BITCODE_OPS {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "DXIL bitcode total operand count exceeds safety limit",
                        ));
                    }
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
    let mut total_ops = 0usize;
    let mut total_blob_bytes = 0usize;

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
            &mut total_ops,
            &mut total_blob_bytes,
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
    total_ops: &mut usize,
    total_blob_bytes: &mut usize,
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
                    total_ops,
                    total_blob_bytes,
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
                *total_ops = total_ops.saturating_add(num_ops);
                if *total_ops > MAX_TOTAL_BITCODE_OPS {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "DXIL bitcode total operand count exceeds safety limit",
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
                let rec =
                    r.read_abbreviated_record(def, block_end_bits, total_ops, total_blob_bytes)?;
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
    HalfBits(u16),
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
    AtomicCmpXchg {
        res_id: usize,
        elem_ty: usize,
        ptr: usize,
        cmp: usize,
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
    /// DXIL InterpolationMode (metadata field 5): 1=const, 2=linear, 3=centroid,
    /// 4=nopersp, 5=nopersp centroid, 6=sample, 7=nopersp sample.
    interp_mode: u32,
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

#[derive(Debug, Clone, Copy, PartialEq)]
struct DxilHsState {
    patch_const_fn_val_id: Option<usize>,
    input_cp_count: u32,
    output_cp_count: u32,
    domain: u32,           // 1=isoline, 2=tri, 3=quad
    partitioning: u32,     // 1=integer, 2=pow2, 3=frac_odd, 4=frac_even
    output_primitive: u32, // 1=point, 2=line, 3=tri_cw, 4=tri_ccw
    max_tess_factor: f32,
}

impl Default for DxilHsState {
    fn default() -> Self {
        Self {
            patch_const_fn_val_id: None,
            input_cp_count: 3,
            output_cp_count: 3,
            domain: 2,
            partitioning: 1,
            output_primitive: 3,
            max_tess_factor: 64.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DxilDsState {
    domain: u32, // 1=isoline, 2=tri, 3=quad
    input_cp_count: u32,
}

impl Default for DxilDsState {
    fn default() -> Self {
        Self {
            domain: 2,
            input_cp_count: 3,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct ParsedDxilModule {
    stage: ShaderStage,
    sm_major: u8,
    sm_minor: u8,
    workgroup_size: [u32; 3],
    gs_state: Option<DxilGsState>,
    hs_state: Option<DxilHsState>,
    ds_state: Option<DxilDsState>,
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
    patch_constant_function: Option<ParsedFunction>,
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
                    Some(LlvmType::Half) => LlvmConstant::HalfBits(raw as u16),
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
    hs_state: Option<DxilHsState>,
    ds_state: Option<DxilDsState>,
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
    let mut hs_state: Option<DxilHsState> = None;
    let mut ds_state: Option<DxilDsState> = None;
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
                    } else if tag == Some(2) {
                        // DXIL kDxilDSStateTag: !{tessellatorDomain, inputControlPoints}
                        if let Some(ds) = md_as_node(metadata, props[i + 1]) {
                            let domain = md_as_int(metadata, values, ds.first().copied().flatten())
                                .unwrap_or(2)
                                .clamp(1, 3) as u32;
                            let input_cp_count =
                                md_as_int(metadata, values, ds.get(1).copied().flatten())
                                    .unwrap_or(if domain == 3 {
                                        4
                                    } else if domain == 1 {
                                        2
                                    } else {
                                        3
                                    })
                                    .clamp(1, 32) as u32;
                            ds_state = Some(DxilDsState {
                                domain,
                                input_cp_count,
                            });
                        }
                    } else if tag == Some(3) {
                        // DXIL kDxilHSStateTag: !{pcfFn, inCP, outCP, domain, part, outPrim, maxTess}
                        if let Some(hs) = md_as_node(metadata, props[i + 1]) {
                            let patch_const_fn_val_id =
                                md_as_func_val_id(metadata, hs.first().copied().flatten());
                            let input_cp_count =
                                md_as_int(metadata, values, hs.get(1).copied().flatten())
                                    .unwrap_or(3)
                                    .clamp(1, 32) as u32;
                            let output_cp_count =
                                md_as_int(metadata, values, hs.get(2).copied().flatten())
                                    .unwrap_or(input_cp_count as i64)
                                    .clamp(1, 32) as u32;
                            let domain = md_as_int(metadata, values, hs.get(3).copied().flatten())
                                .unwrap_or(2)
                                .clamp(1, 3) as u32;
                            let partitioning =
                                md_as_int(metadata, values, hs.get(4).copied().flatten())
                                    .unwrap_or(1)
                                    .clamp(1, 4) as u32;
                            let output_primitive =
                                md_as_int(metadata, values, hs.get(5).copied().flatten())
                                    .unwrap_or(if domain == 1 { 2 } else { 3 })
                                    .clamp(1, 4) as u32;
                            let max_tess_factor = hs
                                .get(6)
                                .copied()
                                .flatten()
                                .and_then(|mid| match metadata.get(mid) {
                                    Some(MetadataItem::Value { val_id, .. }) => {
                                        values.get(*val_id).and_then(|v| match &v.kind {
                                            LlvmValueKind::Constant {
                                                val: LlvmConstant::FloatBits(bits),
                                                ..
                                            } => Some(f32::from_bits(*bits)),
                                            _ => None,
                                        })
                                    }
                                    _ => None,
                                })
                                .unwrap_or(64.0)
                                .clamp(1.0, 64.0);
                            hs_state = Some(DxilHsState {
                                patch_const_fn_val_id,
                                input_cp_count,
                                output_cp_count,
                                domain,
                                partitioning,
                                output_primitive,
                                max_tess_factor,
                            });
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
                interp_mode: 0,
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
                interp_mode: 0,
            });
        }
    }

    ExtractedDxilMeta {
        stage,
        sm_major,
        sm_minor,
        workgroup_size,
        gs_state,
        hs_state,
        ds_state,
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
// Maps DXIL::SemanticKind to D3D_NAME (d3dcommon.h).
// Note: SemanticKind::OutputControlPointID (8) and DomainLocation (9) have no D3D_NAME
// equivalent (D3D_NAME 8 = INSTANCE_ID, 9 = IS_FRONT_FACE), so they return 0.
// SemanticKind::ViewID (27) has no D3D_NAME equivalent; SemanticKind::Barycentrics (28)
// maps to D3D_NAME_BARYCENTRICS (23).
fn normalize_dxil_semantic_kind_to_d3d_name(semantic_kind: u32) -> u32 {
    match semantic_kind {
        1 => 6,   // VertexID -> D3D_NAME_VERTEX_ID
        2 => 8,   // InstanceID -> D3D_NAME_INSTANCE_ID
        3 => 1,   // Position -> D3D_NAME_POSITION
        4 => 4,   // RenderTargetArrayIndex -> D3D_NAME_RENDER_TARGET_ARRAY_INDEX
        5 => 5,   // ViewPortArrayIndex -> D3D_NAME_VIEWPORT_ARRAY_INDEX
        6 => 2,   // ClipDistance -> D3D_NAME_CLIP_DISTANCE
        7 => 3,   // CullDistance -> D3D_NAME_CULL_DISTANCE
        10 => 7,  // PrimitiveID -> D3D_NAME_PRIMITIVE_ID
        12 => 10, // SampleIndex -> D3D_NAME_SAMPLE_INDEX
        13 => 9,  // IsFrontFace -> D3D_NAME_IS_FRONT_FACE
        14 => 66, // Coverage -> D3D_NAME_COVERAGE
        15 => 70, // InnerCoverage -> D3D_NAME_INNER_COVERAGE
        16 => 64, // Target -> D3D_NAME_TARGET
        17 => 65, // Depth -> D3D_NAME_DEPTH
        18 => 68, // DepthLessEqual -> D3D_NAME_DEPTH_LESS_EQUAL
        19 => 67, // DepthGreaterEqual -> D3D_NAME_DEPTH_GREATER_EQUAL
        20 => 69, // StencilRef -> D3D_NAME_STENCIL_REF
        25 => 13, // TessFactor -> FinalTriEdge (domain-agnostic marker)
        26 => 14, // InsideTessFactor -> FinalTriInside
        28 => 23, // Barycentrics -> D3D_NAME_BARYCENTRICS
        29 => 24, // ShadingRate -> D3D_NAME_SHADINGRATE
        30 => 25, // CullPrimitive -> D3D_NAME_CULLPRIMITIVE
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
    let interp_mode =
        md_as_int(metadata, values, fields.get(5).copied().flatten()).unwrap_or(0) as u32;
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
        interp_mode,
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

fn push_inst_value(values: &mut Vec<LlvmValue>, slot_id: usize, ty: usize) -> Result<(), AlError> {
    if slot_id >= MAX_VALUES {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL instruction value ID exceeds safety limit",
        ));
    }
    while values.len() <= slot_id {
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
    }
    values[slot_id].ty = ty;
    values[slot_id].kind = LlvmValueKind::Inst { ty };
    Ok(())
}

fn find_or_insert_ptr_type(
    types: &mut Vec<LlvmType>,
    pointee: usize,
    addr_space: u32,
) -> Result<usize, AlError> {
    if let Some(pos) = types.iter().position(|t| {
        matches!(
            t,
            LlvmType::Pointer {
                pointee: p,
                addr_space: a
            } if *p == pointee && *a == addr_space
        )
    }) {
        return Ok(pos);
    }
    if types.len() >= MAX_TYPES {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL type table exceeds safety limit",
        ));
    }
    let idx = types.len();
    types.push(LlvmType::Pointer {
        pointee,
        addr_space,
    });
    Ok(idx)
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
                if cur_bb >= MAX_BASIC_BLOCKS {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "DXIL basic block count exceeds safety limit",
                    ));
                }
                while cur_bb >= blocks.len() {
                    blocks.push(Vec::new());
                }
                match rec.code {
                    FUNC_CODE_DECLAREBLOCKS => {
                        let n = rec.ops.first().copied().unwrap_or(1).max(1) as usize;
                        if n > MAX_BASIC_BLOCKS {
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
                        push_inst_value(&mut values, res_id, ty)?;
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
                        push_inst_value(&mut values, res_id, dst_ty)?;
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
                        push_inst_value(&mut values, res_id, bool_ty)?;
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
                        push_inst_value(&mut values, res_id, ty)?;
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
                        push_inst_value(&mut values, res_id, ty)?;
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
                        push_inst_value(&mut values, res_id, agg_ty)?;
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
                        push_inst_value(&mut values, res_id, elem_ty)?;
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
                        push_inst_value(&mut values, res_id, vec_ty)?;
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
                        push_inst_value(&mut values, res_id, v1_ty)?;
                        let _ = v1;
                    }
                    FUNC_CODE_INST_ALLOCA => {
                        let ty0 = *rec.ops.first().unwrap_or(&0) as usize;
                        let align_and_flags = rec.ops.get(3).copied().unwrap_or(0);
                        let explicit_type = (align_and_flags & (1 << 6)) != 0;
                        let (elem_ty, ptr_ty) = if explicit_type
                            || !matches!(types.get(ty0), Some(LlvmType::Pointer { .. }))
                        {
                            let pty = find_or_insert_ptr_type(types, ty0, 0)?;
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
                        push_inst_value(&mut values, res_id, ptr_ty)?;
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
                        push_inst_value(&mut values, res_id, elem_ty)?;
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
                    FUNC_CODE_INST_CMPXCHG | FUNC_CODE_INST_CMPXCHG_OLD => {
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
                        let cmp = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            elem_ty,
                            &mut values,
                        )?;
                        let val = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            elem_ty,
                            &mut values,
                        )?;
                        let res_ty = types
                            .iter()
                            .position(|t| match t {
                                LlvmType::Struct { fields, .. } if fields.len() == 2 => {
                                    fields[0] == elem_ty
                                        && matches!(
                                            types.get(fields[1]),
                                            Some(LlvmType::Integer(1))
                                        )
                                }
                                _ => false,
                            })
                            .unwrap_or(0);
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, res_ty)?;
                        blocks[cur_bb].push(IrInstruction::AtomicCmpXchg {
                            res_id,
                            elem_ty,
                            ptr,
                            cmp,
                            val,
                        });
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
                        push_inst_value(&mut values, res_id, elem_ty)?;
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
                            find_or_insert_ptr_type(types, walked_elem_ty, base_addr_space)?
                        } else {
                            ptr_ty
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, res_ptr_ty)?;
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
                        push_inst_value(&mut values, res_id, ty)?;
                        blocks[cur_bb].push(IrInstruction::Phi {
                            res_id,
                            ty,
                            incoming,
                        });
                    }
                    FUNC_CODE_INST_CALL => {
                        let cc_info = rec.ops.get(1).copied().unwrap_or(0);
                        let mut c = 2usize;
                        // Spec: LLVM 3.7 BitcodeReader.cpp â€” CALL_FMF (bit 17) precedes explicit fn type & callee.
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
                            push_inst_value(&mut values, id, ret_ty)?;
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
                    // Spec: LLVM 3.7 BitcodeReader.cpp â€” `(flags & 2) != 0` means `raw_ty` is the explicit
                    // value/pointee type and must be wrapped in a Pointer; `(flags & 2) == 0` is already Pointer.
                    let explicit_ty = (flags & 2) != 0;
                    let ptr_ty = if explicit_ty {
                        if types.len() >= MAX_TYPES {
                            return Err(AlError::parse(
                                "shader::dxil",
                                "DXIL type table exceeds safety limit",
                            ));
                        }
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
                    if values.len() >= MAX_VALUES {
                        return Err(AlError::parse("shader::dxil", "value limit exceeded"));
                    }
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
        hs_state,
        ds_state,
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

    if fn_blocks.len() > MAX_FUNCTIONS {
        return Err(AlError::parse(
            "shader::dxil",
            format!(
                "DXIL function block count {} exceeds {MAX_FUNCTIONS} limit",
                fn_blocks.len()
            ),
        ));
    }
    let mut parsed_fns = Vec::new();
    let mut total_fn_values = 0usize;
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
        total_fn_values = total_fn_values.saturating_add(pf.values.len());
        if total_fn_values > MAX_TOTAL_FN_VALUES {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL cumulative function value table exceeds safety limit",
            ));
        }
        parsed_fns.push(pf);
    }

    let patch_constant_function = hs_state
        .and_then(|hs| hs.patch_const_fn_val_id)
        .and_then(|pcf_id| parsed_fns.iter().find(|f| f.fn_val_id == pcf_id).cloned());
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
            hs_state,
            ds_state,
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
            patch_constant_function,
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
                        r.range_size.checked_sub(1) == upper.checked_sub(lower)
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
                    if let Some(res) = resource.filter(|r| r.class == DxilResClass::Srv) {
                        if res.shape == 16 {
                            slots.accel_slots.insert(key);
                        } else if matches!(res.shape, 10..=12) {
                            slots
                                .srv_buf_slots
                                .insert(key, (res.stride_bytes, Some(res.shape)));
                        }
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
    if bindless.uses_storage_img {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StorageImage,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY,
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

// DXIL ResourceProperties.RawDword0 IsUAV flag (bit 12).
const DXIL_RP_FLAG_IS_UAV: u32 = 1 << 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BindlessHeapResKind {
    Unknown,
    Texture,
    StorageImage,
    Buffer,
    CBuffer,
    Sampler,
    AccelerationStructure,
}

impl BindlessHeapResKind {
    fn from_resource_properties_word0(w0: u32) -> Self {
        let is_uav = (w0 & DXIL_RP_FLAG_IS_UAV) != 0;
        match w0 & 0xFF {
            1..=9 if is_uav => Self::StorageImage,
            1..=9 => Self::Texture,
            10..=12 | 15 => Self::Buffer,
            13 => Self::CBuffer,
            14 => Self::Sampler,
            16 => Self::AccelerationStructure,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BindlessUsageInfo {
    uses_tex: bool,
    uses_storage_img: bool,
    uses_buf: bool,
    uses_cbuf: bool,
    uses_sampler: bool,
    non_uniform_tex_or_smp: bool,
    non_uniform_storage_img: bool,
    non_uniform_buf: bool,
    non_uniform_cbuf: bool,
}

impl BindlessUsageInfo {
    fn uses_any(self) -> bool {
        self.uses_tex
            || self.uses_storage_img
            || self.uses_buf
            || self.uses_cbuf
            || self.uses_sampler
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
    let mut annotated_sources: BTreeSet<usize> = BTreeSet::new();
    let mut info = BindlessUsageInfo::default();

    // Fixed-point scan handles out-of-order annotateHandle chains and Phi/Select handle merges.
    for _ in 0..8 {
        let mut changed = false;
        for blk in &entry.blocks {
            for inst in blk {
                match inst {
                    IrInstruction::Call {
                        res_id: Some(rid),
                        callee_name,
                        args,
                        ..
                    } => {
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
                            let entry_val = (is_sampler, non_uniform, kind);
                            if heap_handles.get(rid).copied() != Some(entry_val) {
                                heap_handles.insert(*rid, entry_val);
                                changed = true;
                            }
                        } else if opcode == DXOP_ANNOTATE_HANDLE {
                            if let Some(&src) = args.get(1) {
                                annotated_sources.insert(src);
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
                                    let entry_val = (is_smp, nu, kind);
                                    if heap_handles.get(rid).copied() != Some(entry_val) {
                                        heap_handles.insert(*rid, entry_val);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    IrInstruction::Select {
                        res_id,
                        t_val,
                        f_val,
                        ..
                    } => {
                        let mut merged: Option<(bool, bool, BindlessHeapResKind)> = None;
                        for &cand in [t_val, f_val].iter() {
                            if let Some(&(is_smp, nu, kind)) = heap_handles.get(cand) {
                                merged = Some(match merged {
                                    None => (is_smp, nu, kind),
                                    Some((ps, pnu, pk)) => (
                                        ps || is_smp,
                                        pnu || nu,
                                        if pk != BindlessHeapResKind::Unknown {
                                            pk
                                        } else {
                                            kind
                                        },
                                    ),
                                });
                            }
                        }
                        if let Some(entry_val) = merged {
                            if heap_handles.get(res_id).copied() != Some(entry_val) {
                                heap_handles.insert(*res_id, entry_val);
                                changed = true;
                            }
                        }
                    }
                    IrInstruction::Phi {
                        res_id, incoming, ..
                    } => {
                        let mut merged: Option<(bool, bool, BindlessHeapResKind)> = None;
                        for &(val_id, _) in incoming {
                            if let Some(&(is_smp, nu, kind)) = heap_handles.get(&val_id) {
                                merged = Some(match merged {
                                    None => (is_smp, nu, kind),
                                    Some((ps, pnu, pk)) => (
                                        ps || is_smp,
                                        pnu || nu,
                                        if pk != BindlessHeapResKind::Unknown {
                                            pk
                                        } else {
                                            kind
                                        },
                                    ),
                                });
                            }
                        }
                        if let Some(entry_val) = merged {
                            if heap_handles.get(res_id).copied() != Some(entry_val) {
                                heap_handles.insert(*res_id, entry_val);
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    if heap_handles.is_empty() {
        return BindlessUsageInfo::default();
    }

    for &(is_smp, nu, kind) in heap_handles.values() {
        match kind {
            BindlessHeapResKind::Texture => {
                info.uses_tex = true;
                if nu {
                    info.non_uniform_tex_or_smp = true;
                }
            }
            BindlessHeapResKind::StorageImage => {
                info.uses_storage_img = true;
                if nu {
                    info.non_uniform_storage_img = true;
                }
            }
            BindlessHeapResKind::Buffer => {
                info.uses_buf = true;
                if nu {
                    info.non_uniform_buf = true;
                }
            }
            BindlessHeapResKind::CBuffer => {
                info.uses_buf = true;
                info.uses_cbuf = true;
                if nu {
                    info.non_uniform_buf = true;
                    info.non_uniform_cbuf = true;
                }
            }
            BindlessHeapResKind::Sampler => {
                info.uses_sampler = true;
                if nu {
                    info.non_uniform_tex_or_smp = true;
                }
            }
            BindlessHeapResKind::AccelerationStructure | BindlessHeapResKind::Unknown => {}
        }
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
                            if let Some(&(false, nu, kind)) = heap_handles.get(&tex_arg) {
                                if kind == BindlessHeapResKind::StorageImage {
                                    info.uses_storage_img = true;
                                    if nu {
                                        info.non_uniform_storage_img = true;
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
                    DXOP_TEXTURE_STORE => {
                        if let Some(&tex_arg) = args.get(1) {
                            if let Some(&(false, nu, _)) = heap_handles.get(&tex_arg) {
                                info.uses_storage_img = true;
                                if nu {
                                    info.non_uniform_storage_img = true;
                                }
                            }
                        }
                    }
                    DXOP_GET_DIMENSIONS => {
                        if let Some(&res_arg) = args.get(1) {
                            if let Some(&(false, nu, kind)) = heap_handles.get(&res_arg) {
                                match kind {
                                    BindlessHeapResKind::Buffer | BindlessHeapResKind::CBuffer => {
                                        info.uses_buf = true;
                                        if nu {
                                            info.non_uniform_buf = true;
                                        }
                                        if kind == BindlessHeapResKind::CBuffer {
                                            info.uses_cbuf = true;
                                            if nu {
                                                info.non_uniform_cbuf = true;
                                            }
                                        }
                                    }
                                    BindlessHeapResKind::StorageImage => {
                                        info.uses_storage_img = true;
                                        if nu {
                                            info.non_uniform_storage_img = true;
                                        }
                                    }
                                    BindlessHeapResKind::AccelerationStructure
                                    | BindlessHeapResKind::Sampler => {}
                                    BindlessHeapResKind::Texture | BindlessHeapResKind::Unknown => {
                                        info.uses_tex = true;
                                        if nu {
                                            info.non_uniform_tex_or_smp = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    DXOP_BUFFER_LOAD
                    | DXOP_RAW_BUFFER_LOAD
                    | DXOP_BUFFER_STORE
                    | DXOP_RAW_BUFFER_STORE => {
                        if let Some(&buf_arg) = args.get(1) {
                            if let Some(&(false, nu, _)) = heap_handles.get(&buf_arg) {
                                info.uses_buf = true;
                                if nu {
                                    info.non_uniform_buf = true;
                                }
                            }
                        }
                    }
                    DXOP_ATOMIC_BINOP | DXOP_ATOMIC_CMP_XCHG => {
                        if let Some(&res_arg) = args.get(1) {
                            if let Some(&(false, nu, kind)) = heap_handles.get(&res_arg) {
                                if kind == BindlessHeapResKind::StorageImage {
                                    info.uses_storage_img = true;
                                    if nu {
                                        info.non_uniform_storage_img = true;
                                    }
                                } else {
                                    info.uses_buf = true;
                                    if nu {
                                        info.non_uniform_buf = true;
                                    }
                                }
                            }
                        }
                    }
                    DXOP_CBUFFER_LOAD | DXOP_CBUFFER_LOAD_LEGACY => {
                        if let Some(&buf_arg) = args.get(1) {
                            if let Some(&(false, nu, _)) = heap_handles.get(&buf_arg) {
                                info.uses_buf = true;
                                info.uses_cbuf = true;
                                if nu {
                                    info.non_uniform_buf = true;
                                    info.non_uniform_cbuf = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let has_unannotated_non_as_resource = heap_handles.iter().any(|(id, &(s, _, k))| {
        !s && !annotated_sources.contains(id) && k != BindlessHeapResKind::AccelerationStructure
    });
    if has_unannotated_non_as_resource && !info.uses_tex && !info.uses_storage_img && !info.uses_buf
    {
        info.uses_tex = true;
        if heap_handles.iter().any(|(id, &(s, nu, k))| {
            !s && nu
                && !annotated_sources.contains(id)
                && k != BindlessHeapResKind::AccelerationStructure
        }) {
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
        raw_kind: u32,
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
        | IrInstruction::AtomicCmpXchg { res_id, .. }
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
        IrInstruction::AtomicCmpXchg { ptr, cmp, val, .. } => {
            out.push(*ptr);
            out.push(*cmp);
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

/// Options controlling DXIL to SPIR-V lowering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DxilLowerOptions {
    /// When true on a Fragment shader, maps `SV_Target0` to `(Location 0, Index 0)`
    /// and `SV_Target1` (when present) to `(Location 0, Index 1)` for dual-source blending.
    pub dual_source_blending: bool,
}

struct DxilSpirvCtx<'a> {
    module: &'a ParsedDxilModule,
    is_library_entry: bool,
    lower_options: DxilLowerOptions,
    local_cbv_byte_offsets: BTreeMap<u32, u32>,
    spv: SpvEmitter,
    glsl_id: u32,
    t_void: u32,
    t_bool: u32,
    t_i32: u32,
    t_u32: u32,
    t_f32: u32,
    t_f16: Option<u32>,
    t_f64: Option<u32>,
    t_i16: Option<u32>,
    t_u16: Option<u32>,
    t_i64: Option<u32>,
    t_u64: Option<u32>,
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
    t_ssbo_u64: Option<u32>,
    t_mat4x3f32: Option<u32>,
    rt_sample_count_spec_id: Option<u32>,
    ray_query_vars: BTreeMap<usize, u32>,
    u32_consts: BTreeMap<u32, u32>,
    i32_consts: BTreeMap<u32, u32>,
    f32_consts: BTreeMap<u32, u32>,
    f16_consts: BTreeMap<u16, u32>,
    f64_consts: BTreeMap<u64, u32>,
    i16_consts: BTreeMap<u16, u32>,
    u16_consts: BTreeMap<u16, u32>,
    i64_consts: BTreeMap<u64, u32>,
    u64_consts: BTreeMap<u64, u32>,
    array_types: BTreeMap<(u32, u32), u32>,
    vec_types: BTreeMap<(u32, u32), u32>,
    image_types: BTreeMap<(u8, u32, bool, u32), u32>,
    sampled_image_types: BTreeMap<u32, u32>,
    sparse_res_struct_types: BTreeMap<u32, u32>,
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
    uav_buf_bindings: BTreeMap<(u32, u32), u32>,
    uav_buf_u64_vars: BTreeMap<(u32, u32), (u32, u32, Option<u32>)>,
    uav_counter_vars: BTreeMap<(u32, u32), u32>,
    bindless_tex_var: Option<u32>,
    bindless_storage_img_var: Option<u32>,
    bindless_buf_var: Option<u32>,
    bindless_buf_u64_var: Option<u32>,
    bindless_sampler_var: Option<u32>,
    extra_iface_vars: Vec<u32>,

    in_loc_vars: BTreeMap<u32, u32>,
    out_loc_vars: BTreeMap<u32, u32>,
    out_prim_loc_vars: BTreeMap<u32, u32>,
    in_pos_var: Option<u32>,
    in_front_facing: Option<u32>,
    in_sample_id: Option<u32>,
    in_barycentrics: Option<u32>,
    in_layer_var: Option<u32>,
    in_viewport_index_var: Option<u32>,
    out_sample_mask: Option<u32>,
    out_stencil_ref: Option<u32>,
    out_layer_var: Option<u32>,
    out_viewport_index_var: Option<u32>,
    out_prim_layer_var: Option<u32>,
    out_prim_viewport_index_var: Option<u32>,
    depth_out_mode: u8, // 0=none, 1=replace, 2=greater, 3=less
    in_tess_coord: Option<u32>,
    in_prim_id: Option<u32>,
    in_invocation_id: Option<u32>,
    tess_level_outer_var: Option<u32>,
    tess_level_inner_var: Option<u32>,
    hs_out_pos_arr_var: Option<u32>,
    hs_out_patch_vars: BTreeMap<u32, u32>,
    ds_in_patch_vars: BTreeMap<u32, u32>,
    in_cp_arr_len: u32,
    out_cp_arr_len: u32,
    out_pos_var: Option<u32>,
    out_prim_indices_var: Option<u32>,
    out_cull_prim_var: Option<u32>,
    out_prim_id_var: Option<u32>,
    prim_loc_map: BTreeMap<u32, u32>,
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
    in_view_id: Option<u32>,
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
    in_rt_instance_index: Option<u32>,
    in_geometry_index: Option<u32>,
    out_hit_attr_var: Option<(u32, u32)>,
    out_shadows: BTreeMap<u32, u32>, // loc -> Function vec4 variable written during shader, copied before return
    gs_use_streams: bool,

    val_map: BTreeMap<usize, DxilLoweredVal>,
    phi_vars: BTreeMap<usize, (u32, u32)>, // phi res_id -> (var_id, spv_ty)
    alloca_vars: BTreeMap<usize, (u32, u32)>,
    rt_var_roots: BTreeMap<u32, u32>,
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
    uses_compute_derivs: bool,
    sparse_status_calls: BTreeSet<usize>,
    uses_demote_for_discard: bool,
    bindless_idx_overrides: BTreeMap<usize, u32>,
}

struct DxilInterfaceSetup {
    iface_vars: Vec<u32>,
    payload_alloca_ids: BTreeSet<usize>,
    callable_data_alloca_ids: BTreeSet<usize>,
    task_payload_alloca_ids: BTreeSet<usize>,
}

impl<'a> DxilSpirvCtx<'a> {
    #[cfg(test)]
    fn new(module: &'a ParsedDxilModule) -> Self {
        Self::new_with_options(module, false, &BTreeMap::new(), DxilLowerOptions::default())
    }

    fn new_with_options(
        module: &'a ParsedDxilModule,
        is_library_entry: bool,
        local_cbv_byte_offsets: &BTreeMap<u32, u32>,
        lower_options: DxilLowerOptions,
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

        let needs_i16 = module
            .types
            .iter()
            .any(|t| matches!(t, LlvmType::Integer(16)));
        let (t_i16, t_u16) = if needs_i16 {
            spv.cap(CAP_INT16);
            let ti = spv.alloc();
            let tu = spv.alloc();
            SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_INT, &[ti, 16, 1]);
            SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_INT, &[tu, 16, 0]);
            (Some(ti), Some(tu))
        } else {
            (None, None)
        };

        Self {
            module,
            is_library_entry,
            lower_options,
            local_cbv_byte_offsets: local_cbv_byte_offsets.clone(),
            spv,
            glsl_id,
            t_void,
            t_bool,
            t_i32,
            t_u32,
            t_f32,
            t_f16: None,
            t_f64: None,
            t_i16,
            t_u16,
            t_i64: None,
            t_u64: None,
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
            t_ssbo_u64: None,
            t_mat4x3f32: None,
            rt_sample_count_spec_id: None,
            ray_query_vars: BTreeMap::new(),
            u32_consts: BTreeMap::new(),
            i32_consts: BTreeMap::new(),
            f32_consts: BTreeMap::new(),
            f16_consts: BTreeMap::new(),
            f64_consts: BTreeMap::new(),
            i16_consts: BTreeMap::new(),
            u16_consts: BTreeMap::new(),
            i64_consts: BTreeMap::new(),
            u64_consts: BTreeMap::new(),
            array_types: BTreeMap::new(),
            vec_types,
            image_types,
            sampled_image_types,
            sparse_res_struct_types: BTreeMap::new(),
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
            uav_buf_bindings: BTreeMap::new(),
            uav_buf_u64_vars: BTreeMap::new(),
            uav_counter_vars: BTreeMap::new(),
            bindless_tex_var: None,
            bindless_storage_img_var: None,
            bindless_buf_var: None,
            bindless_buf_u64_var: None,
            bindless_sampler_var: None,
            extra_iface_vars: Vec::new(),
            in_loc_vars: BTreeMap::new(),
            out_loc_vars: BTreeMap::new(),
            out_prim_loc_vars: BTreeMap::new(),
            in_pos_var: None,
            in_front_facing: None,
            in_sample_id: None,
            in_barycentrics: None,
            in_layer_var: None,
            in_viewport_index_var: None,
            out_sample_mask: None,
            out_stencil_ref: None,
            out_layer_var: None,
            out_viewport_index_var: None,
            out_prim_layer_var: None,
            out_prim_viewport_index_var: None,
            depth_out_mode: 0,
            in_tess_coord: None,
            in_prim_id: None,
            in_invocation_id: None,
            tess_level_outer_var: None,
            tess_level_inner_var: None,
            hs_out_pos_arr_var: None,
            hs_out_patch_vars: BTreeMap::new(),
            ds_in_patch_vars: BTreeMap::new(),
            in_cp_arr_len: 1,
            out_cp_arr_len: 1,
            out_pos_var: None,
            out_prim_indices_var: None,
            out_cull_prim_var: None,
            out_prim_id_var: None,
            prim_loc_map: BTreeMap::new(),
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
            in_view_id: None,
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
            in_rt_instance_index: None,
            in_geometry_index: None,
            out_hit_attr_var: None,
            out_shadows: BTreeMap::new(),
            gs_use_streams: false,
            val_map: BTreeMap::new(),
            phi_vars: BTreeMap::new(),
            alloca_vars: BTreeMap::new(),
            rt_var_roots: BTreeMap::new(),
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
            uses_compute_derivs: false,
            sparse_status_calls: BTreeSet::new(),
            uses_demote_for_discard: false,
            bindless_idx_overrides: BTreeMap::new(),
        }
    }

    fn sparse_res_struct_type(&mut self, texel_ty: u32) -> u32 {
        if let Some(&id) = self.sparse_res_struct_types.get(&texel_ty) {
            return id;
        }
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_STRUCT,
            &[id, self.t_u32, texel_ty],
        );
        self.sparse_res_struct_types.insert(texel_ty, id);
        id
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
            _ => self.ensure_llvm_ty_to_spv(llvm_ty),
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
                    if Some(spv_ty) == self.t_i64 {
                        self.const_i64_global(*iv)
                    } else if Some(spv_ty) == self.t_u64 {
                        self.const_u64_global(*iv)
                    } else if Some(spv_ty) == self.t_f64 {
                        self.const_f64_global(*iv)
                    } else if Some(spv_ty) == self.t_i16 {
                        self.const_i16_global(*iv as u16)
                    } else if Some(spv_ty) == self.t_u16 {
                        self.const_u16_global(*iv as u16)
                    } else if Some(spv_ty) == self.t_f16 {
                        self.const_f16_global(*iv as u16)
                    } else if spv_ty == self.t_i32 {
                        self.const_i32_global(*iv as u32)
                    } else if spv_ty == self.t_f32 {
                        self.const_f32_global(*iv as u32)
                    } else {
                        self.const_u32(*iv as u32)
                    }
                }
                LlvmConstant::HalfBits(bits) => self.const_f16_global(*bits),
                LlvmConstant::FloatBits(bits) => self.const_f32_global(*bits),
                LlvmConstant::DoubleBits(bits) => {
                    if Some(spv_ty) == self.t_f64 {
                        self.const_f64_global(*bits)
                    } else {
                        let f = f64::from_bits(*bits) as f32;
                        self.const_f32_global(f.to_bits())
                    }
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
                            if Some(elem_spv) == self.t_f64 {
                                self.const_f64_global(raw)
                            } else if Some(elem_spv) == self.t_i64 {
                                self.const_i64_global(raw)
                            } else if Some(elem_spv) == self.t_u64 {
                                self.const_u64_global(raw)
                            } else if Some(elem_spv) == self.t_f16 {
                                self.const_f16_global(raw as u16)
                            } else if Some(elem_spv) == self.t_i16 {
                                self.const_i16_global(raw as u16)
                            } else if Some(elem_spv) == self.t_u16 {
                                self.const_u16_global(raw as u16)
                            } else if elem_spv == self.t_f32 {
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
        if let Some(&root) = self.rt_var_roots.get(&base_var) {
            self.rt_var_roots.insert(out_ptr, root);
        }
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

    fn elem_comp_ty(&mut self, elem_type: u32) -> (u8, u32) {
        match elem_type {
            4 => (1, self.t_i32),
            5 => (2, self.t_u32),
            6 => (3, self.ensure_i64_type()),
            7 => (4, self.ensure_u64_type()),
            _ => (0, self.t_f32),
        }
    }

    fn get_image_type(&mut self, elem_type: u32, shape: u32, is_uav: bool, img_fmt: u32) -> u32 {
        let (comp_kind, comp_ty) = self.elem_comp_ty(elem_type);
        let norm_shape = match shape {
            1..=10 => shape,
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
            10 => (5, 0, 0),
            _ => (1, 0, 0),
        };
        if dim == 0 {
            if is_uav {
                self.spv.cap(CAP_IMAGE_1D);
            } else {
                self.spv.cap(CAP_SAMPLED_1D);
            }
        }
        if dim == 5 {
            if is_uav {
                self.spv.cap(CAP_IMAGE_BUFFER);
            } else {
                self.spv.cap(CAP_SAMPLED_BUFFER);
            }
        }
        if dim == 3 && arrayed == 1 {
            if is_uav {
                self.spv.cap(CAP_IMAGE_CUBE_ARRAY);
            } else {
                self.spv.cap(CAP_SAMPLED_CUBE_ARRAY);
            }
        }
        if ms == 1 && arrayed == 1 {
            self.spv.cap(CAP_IMAGE_MS_ARRAY);
        }
        if is_uav && img_fmt == 0 {
            self.spv.cap(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            self.spv.cap(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        }
        if img_fmt == IMAGE_FORMAT_R64UI
            || img_fmt == IMAGE_FORMAT_R64I
            || matches!(elem_type, 6 | 7)
        {
            self.spv.cap(CAP_INT64);
            self.spv.cap(CAP_INT64_IMAGE_EXT);
            self.spv.ext("SPV_EXT_shader_image_int64");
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

    fn ensure_f16_type(&mut self) -> u32 {
        self.t_f16.unwrap_or_else(|| {
            self.spv.cap(CAP_FLOAT16);
            let id = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_FLOAT, &[id, 16]);
            self.t_f16 = Some(id);
            id
        })
    }

    fn ensure_f64_type(&mut self) -> u32 {
        self.t_f64.unwrap_or_else(|| {
            self.spv.cap(CAP_FLOAT64);
            let id = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_FLOAT, &[id, 64]);
            self.t_f64 = Some(id);
            id
        })
    }

    fn ensure_i16_type(&mut self) -> u32 {
        self.t_i16.unwrap_or_else(|| {
            let _ = self.ensure_u16_type();
            self.t_i16.unwrap()
        })
    }

    fn ensure_u16_type(&mut self) -> u32 {
        self.t_u16.unwrap_or_else(|| {
            self.spv.cap(CAP_INT16);
            let ti = self.spv.alloc();
            let tu = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_INT, &[ti, 16, 1]);
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_INT, &[tu, 16, 0]);
            self.t_i16 = Some(ti);
            self.t_u16 = Some(tu);
            tu
        })
    }

    fn ensure_i64_type(&mut self) -> u32 {
        self.t_i64.unwrap_or_else(|| {
            self.spv.cap(CAP_INT64);
            let ti = self.spv.alloc();
            let tu = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_INT, &[ti, 64, 1]);
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_INT, &[tu, 64, 0]);
            self.t_i64 = Some(ti);
            self.t_u64 = Some(tu);
            ti
        })
    }

    fn ensure_u64_type(&mut self) -> u32 {
        self.t_u64.unwrap_or_else(|| {
            let _ = self.ensure_i64_type();
            self.t_u64.unwrap()
        })
    }

    fn const_i64_global(&mut self, bits: u64) -> u32 {
        if let Some(&id) = self.i64_consts.get(&bits) {
            return id;
        }
        let ty = self.ensure_i64_type();
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.i64_consts.insert(bits, id);
        id
    }

    fn const_u64_global(&mut self, bits: u64) -> u32 {
        if let Some(&id) = self.u64_consts.get(&bits) {
            return id;
        }
        let ty = self.ensure_u64_type();
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.u64_consts.insert(bits, id);
        id
    }

    fn is_int64_llvm_ty(&self, llvm_ty: usize) -> bool {
        matches!(self.module.types.get(llvm_ty), Some(LlvmType::Integer(64)))
    }

    fn ensure_ssbo_u64_type(&mut self) -> u32 {
        if let Some(t) = self.t_ssbo_u64 {
            return t;
        }
        let t_u64 = self.ensure_u64_type();
        let t_rt_arr = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[t_rt_arr, t_u64],
        );
        self.spv.dec(t_rt_arr, DEC_ARRAY_STRIDE, &[8]);
        let t_ssbo_u64 = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_STRUCT,
            &[t_ssbo_u64, t_rt_arr],
        );
        self.spv.dec(t_ssbo_u64, DEC_BLOCK, &[]);
        self.spv.member_dec(t_ssbo_u64, 0, DEC_OFFSET, &[0]);
        self.t_ssbo_u64 = Some(t_ssbo_u64);
        t_ssbo_u64
    }

    fn ensure_uav_buf_u64_var(&mut self, space: u32, reg: u32) -> Option<(u32, u32, Option<u32>)> {
        if let Some(&v) = self.uav_buf_u64_vars.get(&(space, reg)) {
            return Some(v);
        }
        let &(_, stride_words, shape) = self.uav_buf_vars.get(&(space, reg))?;
        let spv_b = self.uav_buf_bindings.get(&(space, reg)).copied()?;
        let t_ssbo_u64 = self.ensure_ssbo_u64_type();
        let ptr_ssbo_u64 = self.ptr_type(SC_STORAGE_BUFFER, t_ssbo_u64);
        let var_id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_VARIABLE,
            &[ptr_ssbo_u64, var_id, SC_STORAGE_BUFFER],
        );
        self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
        self.uav_buf_u64_vars
            .insert((space, reg), (var_id, stride_words, shape));
        self.extra_iface_vars.push(var_id);
        Some((var_id, stride_words, shape))
    }

    fn ensure_bindless_buf_u64_var(&mut self) -> Option<u32> {
        if let Some(v) = self.bindless_buf_u64_var {
            return Some(v);
        }
        let _ = self.bindless_buf_var?;
        let t_ssbo_u64 = self.ensure_ssbo_u64_type();
        let t_rt_ssbo_u64 = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[t_rt_ssbo_u64, t_ssbo_u64],
        );
        let ptr_rt_ssbo_u64 = self.ptr_type(SC_STORAGE_BUFFER, t_rt_ssbo_u64);
        let var_id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_VARIABLE,
            &[ptr_rt_ssbo_u64, var_id, SC_STORAGE_BUFFER],
        );
        self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.spv
            .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_BUF_ARRAY]);
        self.bindless_buf_u64_var = Some(var_id);
        self.extra_iface_vars.push(var_id);
        Some(var_id)
    }

    fn buffer_base_elem64_idx(
        &mut self,
        is_raw: bool,
        stride_words: u32,
        idx: u32,
        off: u32,
    ) -> u32 {
        let c3 = self.const_u32(3);
        if is_raw {
            let w = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.t_u32, w, idx, c3],
            );
            w
        } else {
            let stride_bytes = self.const_u32(stride_words.max(1).saturating_mul(4));
            let byte_base = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_MUL,
                &[self.t_u32, byte_base, idx, stride_bytes],
            );
            let byte_off = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_ADD,
                &[self.t_u32, byte_off, byte_base, off],
            );
            let w = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.t_u32, w, byte_off, c3],
            );
            w
        }
    }

    fn const_f16_global(&mut self, bits: u16) -> u32 {
        if let Some(&id) = self.f16_consts.get(&bits) {
            return id;
        }
        let ty = self.ensure_f16_type();
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[ty, id, u32::from(bits)],
        );
        self.f16_consts.insert(bits, id);
        id
    }

    fn const_f64_global(&mut self, bits: u64) -> u32 {
        if let Some(&id) = self.f64_consts.get(&bits) {
            return id;
        }
        let ty = self.ensure_f64_type();
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.f64_consts.insert(bits, id);
        id
    }

    fn const_i16_global(&mut self, bits: u16) -> u32 {
        if let Some(&id) = self.i16_consts.get(&bits) {
            return id;
        }
        let ty = self.t_i16.unwrap_or_else(|| {
            self.spv.cap(CAP_INT16);
            let ti = self.spv.alloc();
            let tu = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_INT, &[ti, 16, 1]);
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_INT, &[tu, 16, 0]);
            self.t_i16 = Some(ti);
            self.t_u16 = Some(tu);
            ti
        });
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[ty, id, u32::from(bits)],
        );
        self.i16_consts.insert(bits, id);
        id
    }

    fn const_u16_global(&mut self, bits: u16) -> u32 {
        if let Some(&id) = self.u16_consts.get(&bits) {
            return id;
        }
        let ty = self.ensure_u16_type();
        let id = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.types_globals,
            OP_CONSTANT,
            &[ty, id, u32::from(bits)],
        );
        self.u16_consts.insert(bits, id);
        id
    }

    fn type_bit_width(&self, ty: u32) -> u32 {
        if Some(ty) == self.t_f16 || Some(ty) == self.t_i16 || Some(ty) == self.t_u16 {
            16
        } else if Some(ty) == self.t_f64 || Some(ty) == self.t_i64 || Some(ty) == self.t_u64 {
            64
        } else if ty == self.t_bool {
            1
        } else {
            32
        }
    }

    fn is_float_scalar_ty(&self, ty: u32) -> bool {
        ty == self.t_f32 || Some(ty) == self.t_f16 || Some(ty) == self.t_f64
    }

    fn llvm_ty_to_spv(&self, llvm_ty: usize) -> u32 {
        match self.module.types.get(llvm_ty) {
            Some(LlvmType::Half) => self.t_f16.unwrap_or(self.t_f32),
            Some(LlvmType::Double) => self.t_f64.unwrap_or(self.t_f32),
            Some(LlvmType::Float) => self.t_f32,
            Some(LlvmType::Integer(1)) => self.t_bool,
            Some(LlvmType::Integer(16)) => self.t_i16.unwrap_or(self.t_i32),
            Some(LlvmType::Integer(64)) => self.t_i64.unwrap_or(self.t_i32),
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

    /// Maps an LLVM type to SPIR-V while lazily declaring 16-bit and 64-bit scalar types.
    fn ensure_llvm_ty_to_spv(&mut self, llvm_ty: usize) -> u32 {
        match self.module.types.get(llvm_ty) {
            Some(LlvmType::Half) => self.ensure_f16_type(),
            Some(LlvmType::Double) => self.ensure_f64_type(),
            Some(LlvmType::Integer(16)) => self.ensure_i16_type(),
            Some(LlvmType::Integer(64)) => self.ensure_i64_type(),
            _ => self.llvm_ty_to_spv(llvm_ty),
        }
    }

    fn bitcast_to(&mut self, dst_ty: u32, id: u32, cur_ty: u32) -> u32 {
        if dst_ty == cur_ty {
            return id;
        }
        if dst_ty == self.t_bool {
            let as_u = if self.type_bit_width(cur_ty) == 16 {
                let u16_ty = self.ensure_u16_type();
                let raw_u16 = self.bitcast_to(u16_ty, id, cur_ty);
                let z16 = self.const_u16_global(0);
                let b = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_I_NOT_EQUAL,
                    &[self.t_bool, b, raw_u16, z16],
                );
                return b;
            } else if self.type_bit_width(cur_ty) == 64 {
                let u64_ty = self.ensure_u64_type();
                let raw_u64 = self.bitcast_to(u64_ty, id, cur_ty);
                let z64 = self.const_u64_global(0);
                let b = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_I_NOT_EQUAL,
                    &[self.t_bool, b, raw_u64, z64],
                );
                return b;
            } else {
                self.bitcast_to(self.t_u32, id, cur_ty)
            };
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
        let cur_w = self.type_bit_width(cur_ty);
        let dst_w = self.type_bit_width(dst_ty);
        if cur_w != dst_w {
            let cur_is_f = self.is_float_scalar_ty(cur_ty);
            let dst_is_f = self.is_float_scalar_ty(dst_ty);
            if cur_is_f && dst_is_f {
                let out = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_F_CONVERT, &[dst_ty, out, id]);
                return out;
            }
            if !cur_is_f && !dst_is_f {
                let op = if Some(dst_ty) == self.t_i16
                    || dst_ty == self.t_i32
                    || Some(dst_ty) == self.t_i64
                {
                    OP_S_CONVERT
                } else {
                    OP_U_CONVERT
                };
                let out = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, op, &[dst_ty, out, id]);
                return out;
            }
            // Cross-kind AND cross-width: convert width first in matching kind, then bitcast.
            if cur_is_f {
                let same_w_int = if cur_w == 16 {
                    self.ensure_u16_type()
                } else if cur_w == 64 {
                    self.ensure_u64_type()
                } else {
                    self.t_u32
                };
                let as_int = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_BITCAST, &[same_w_int, as_int, id]);
                return self.bitcast_to(dst_ty, as_int, same_w_int);
            } else {
                let same_w_f = if cur_w == 16 {
                    self.ensure_f16_type()
                } else if cur_w == 64 {
                    let narrowed = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_U_CONVERT,
                        &[self.t_u32, narrowed, id],
                    );
                    return self.bitcast_to(dst_ty, narrowed, self.t_u32);
                } else {
                    self.t_f32
                };
                let as_f = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_BITCAST, &[same_w_f, as_f, id]);
                return self.bitcast_to(dst_ty, as_f, same_w_f);
            }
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
        if let Some(&spv_id) = self.bindless_idx_overrides.get(&val_id) {
            return match want_ty {
                Some(w) if w != self.t_u32 => (self.bitcast_to(w, spv_id, self.t_u32), w),
                _ => (spv_id, self.t_u32),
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
                let spv_ty = want_ty.unwrap_or_else(|| self.ensure_llvm_ty_to_spv(*ty));
                let id = match val {
                    LlvmConstant::Null | LlvmConstant::Undef => {
                        if Some(spv_ty) == self.t_f16 {
                            self.const_f16_global(0)
                        } else if Some(spv_ty) == self.t_f64 {
                            self.const_f64_global(0)
                        } else if Some(spv_ty) == self.t_i16 {
                            self.const_i16_global(0)
                        } else if Some(spv_ty) == self.t_u16 {
                            self.const_u16_global(0)
                        } else if Some(spv_ty) == self.t_i64 {
                            self.const_i64_global(0)
                        } else if Some(spv_ty) == self.t_u64 {
                            self.const_u64_global(0)
                        } else {
                            let cu = self.const_u32(0);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    }
                    LlvmConstant::Int(iv) => {
                        if Some(spv_ty) == self.t_i16 {
                            self.const_i16_global(*iv as u16)
                        } else if Some(spv_ty) == self.t_u16 {
                            self.const_u16_global(*iv as u16)
                        } else if Some(spv_ty) == self.t_i64 {
                            self.const_i64_global(*iv)
                        } else if Some(spv_ty) == self.t_u64 {
                            self.const_u64_global(*iv)
                        } else if Some(spv_ty) == self.t_f16 {
                            let c16 = self.const_u16_global(*iv as u16);
                            self.bitcast_to(spv_ty, c16, self.t_u16.unwrap())
                        } else if Some(spv_ty) == self.t_f64 {
                            let c64 = self.const_u64_global(*iv);
                            self.bitcast_to(spv_ty, c64, self.t_u64.unwrap())
                        } else {
                            let bits32 = match (spv_ty == self.t_i32, self.module.types.get(*ty)) {
                                (true, Some(LlvmType::Integer(bits)))
                                    if *bits > 0 && *bits < 32 =>
                                {
                                    let shift = 64 - *bits;
                                    (((*iv) << shift) as i64 >> shift) as u32
                                }
                                _ => *iv as u32,
                            };
                            let cu = self.const_u32(bits32);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    }
                    LlvmConstant::HalfBits(bits) => {
                        let native_f16 = self.ensure_f16_type();
                        let cf16 = self.const_f16_global(*bits);
                        if spv_ty == native_f16 {
                            cf16
                        } else {
                            self.bitcast_to(spv_ty, cf16, native_f16)
                        }
                    }
                    LlvmConstant::FloatBits(bits) => {
                        let cu = self.const_u32(*bits);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    }
                    LlvmConstant::DoubleBits(bits) => {
                        let native_f64 = self.ensure_f64_type();
                        let cf64 = self.const_f64_global(*bits);
                        if spv_ty == native_f64 {
                            cf64
                        } else {
                            self.bitcast_to(spv_ty, cf64, native_f64)
                        }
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
    ) -> Result<DxilInterfaceSetup, AlError> {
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
        let mut atomic_uav_imgs: BTreeMap<(u32, u32), bool> = BTreeMap::new();

        let mut uses_tid = false;
        let mut uses_gid = false;
        let mut uses_gtid = false;
        let mut uses_flat_tid = false;
        let mut uses_view_id = false;
        let mut uses_wave_lane_idx = false;
        let mut uses_wave_lane_count = false;
        let mut uses_sample_mask = false;
        let mut uses_sample_id = false;
        let mut uses_eval_ops = false;
        let mut uses_sample_rate_shading = false;
        let mut uses_out_sample_mask = false;
        let mut uses_out_stencil_ref = false;
        let mut uses_barycentrics = false;
        if self.module.stage == ShaderStage::Fragment {
            for inp in &self.module.inputs {
                if inp.sys_val_kind == 10
                    || inp.semantic_name.eq_ignore_ascii_case("SV_SAMPLEINDEX")
                {
                    uses_sample_id = true;
                    uses_sample_rate_shading = true;
                }
                if inp.sys_val_kind == 66 || inp.semantic_name.eq_ignore_ascii_case("SV_COVERAGE") {
                    uses_sample_mask = true;
                }
                if inp.sys_val_kind == 23
                    || inp.semantic_name.eq_ignore_ascii_case("SV_BARYCENTRICS")
                {
                    uses_barycentrics = true;
                }
                if matches!(inp.interp_mode, 6 | 7) {
                    uses_sample_rate_shading = true;
                }
            }
            for outp in &self.module.outputs {
                if outp.sys_val_kind == 66 || outp.semantic_name.eq_ignore_ascii_case("SV_COVERAGE")
                {
                    uses_out_sample_mask = true;
                }
                if outp.sys_val_kind == 69
                    || outp.semantic_name.eq_ignore_ascii_case("SV_STENCILREF")
                {
                    uses_out_stencil_ref = true;
                }
            }
        }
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
        let mut uses_gs_instance_id = false;
        let mut uses_multi_stream_gs = self.module.stage == ShaderStage::Geometry
            && self
                .module
                .gs_state
                .is_some_and(|g| (g.active_stream_mask & !1) != 0);
        let mut uses_ray_flags = false;
        let mut uses_hit_kind = false;
        let mut uses_instance_id_custom = false;
        let mut uses_rt_instance_index = false;
        let mut uses_geometry_index = false;
        let mut uses_trace_ray = false;
        let mut uses_ray_query = false;
        let mut uses_tex_store = false;
        let mut uses_compute_derivs = false;
        let mut uses_is_helper_lane = false;
        let mut uses_quad_or_deriv = false;
        let mut sparse_status_calls: BTreeSet<usize> = BTreeSet::new();
        let mut payload_alloca_ids: BTreeSet<usize> = BTreeSet::new();
        let mut callable_data_alloca_ids: BTreeSet<usize> = BTreeSet::new();
        let mut hit_attr_pointee: Option<usize> = None;
        let mut task_payload_globals: BTreeSet<usize> = BTreeSet::new();
        let mut mesh_payload_pointee: Option<usize> = None;
        let mut gep_roots: BTreeMap<usize, usize> = BTreeMap::new();
        for blk in &func.blocks {
            for inst in blk {
                match inst {
                    IrInstruction::ExtractVal { agg, indices, .. } => {
                        if indices.first() == Some(&4) {
                            sparse_status_calls.insert(*agg);
                        }
                    }
                    IrInstruction::Gep { res_id, base, .. } => {
                        gep_roots.insert(*res_id, *base);
                    }
                    IrInstruction::Cast {
                        res_id,
                        op: 11 | 12,
                        val,
                        ..
                    } => {
                        gep_roots.insert(*res_id, *val);
                    }
                    _ => {}
                }
            }
        }
        // Fixed-point handle propagation so out-of-order or chained dx.op.annotateHandle
        // calls still resolve handles (e.g. for atomic_uav_imgs detection).
        for _ in 0..8 {
            let mut changed = false;
            for blk in &func.blocks {
                for inst in blk {
                    if let IrInstruction::Load { res_id, ptr, .. } = inst {
                        if let Some(res) = self
                            .module
                            .resources
                            .iter()
                            .find(|r| r.global_val_id == Some(*ptr))
                        {
                            let val = (res.class, res.space, res.reg);
                            if scan_handles.insert(*res_id, val) != Some(val) {
                                changed = true;
                            }
                        }
                        continue;
                    }
                    if let IrInstruction::Call {
                        res_id: Some(rid),
                        callee_name,
                        args,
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
                            if let Ok(DxilLoweredVal::Handle { class, space, reg }) =
                                decode_register_handle(
                                    op_scan,
                                    args,
                                    &func.values,
                                    &self.module.resources,
                                )
                            {
                                let val = (class, space, reg);
                                if scan_handles.insert(*rid, val) != Some(val) {
                                    changed = true;
                                }
                            }
                        } else if op_scan == DXOP_ANNOTATE_HANDLE {
                            if let Some(&src) = args.get(1) {
                                if let Some(&h) = scan_handles.get(&src) {
                                    if scan_handles.insert(*rid, h) != Some(h) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    } else if let IrInstruction::Select {
                        res_id,
                        t_val,
                        f_val,
                        ..
                    } = inst
                    {
                        if let Some(&h) =
                            scan_handles.get(t_val).or_else(|| scan_handles.get(f_val))
                        {
                            if scan_handles.insert(*res_id, h) != Some(h) {
                                changed = true;
                            }
                        }
                    } else if let IrInstruction::Phi {
                        res_id, incoming, ..
                    } = inst
                    {
                        if let Some(&h) = incoming.iter().find_map(|(v, _)| scan_handles.get(v)) {
                            if scan_handles.insert(*res_id, h) != Some(h) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for blk in &func.blocks {
            for inst in blk {
                if let IrInstruction::Call {
                    res_id: _,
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
                    if matches!(op_scan, DXOP_ATOMIC_BINOP | DXOP_ATOMIC_CMP_XCHG) {
                        if let Some(&(DxilResClass::Uav, space, reg)) =
                            args.get(1).and_then(|id| scan_handles.get(id))
                        {
                            let is_i64 = self.is_int64_llvm_ty(*ret_ty);
                            let entry = atomic_uav_imgs.entry((space, reg)).or_insert(false);
                            *entry |= is_i64;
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
                    if matches!(
                        op_scan,
                        DXOP_WAVE_GET_LANE_INDEX
                            | DXOP_WAVE_MULTI_PREFIX_OP
                            | DXOP_WAVE_MULTI_PREFIX_BIT_COUNT
                    ) {
                        uses_wave_lane_idx = true;
                    } else if op_scan == DXOP_WAVE_GET_LANE_COUNT {
                        uses_wave_lane_count = true;
                    } else if op_scan == DXOP_COVERAGE {
                        uses_sample_mask = true;
                    } else if op_scan == DXOP_SAMPLE_INDEX {
                        uses_sample_id = true;
                        uses_sample_rate_shading = true;
                    } else if matches!(
                        op_scan,
                        DXOP_EVAL_SNAPPED | DXOP_EVAL_SAMPLE_INDEX | DXOP_EVAL_CENTROID
                    ) {
                        uses_eval_ops = true;
                        uses_sample_rate_shading = true;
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
                    } else if op_scan == DXOP_INSTANCE_INDEX {
                        uses_rt_instance_index = true;
                    } else if op_scan == DXOP_GEOMETRY_INDEX {
                        uses_geometry_index = true;
                    } else if op_scan == DXOP_CALL_SHADER {
                        if let Some(&c_arg) = args.get(2) {
                            let mut cur = c_arg;
                            let mut visited = BTreeSet::new();
                            while visited.insert(cur) {
                                if let Some(&parent) = gep_roots.get(&cur) {
                                    cur = parent;
                                } else {
                                    break;
                                }
                            }
                            callable_data_alloca_ids.insert(cur);
                        }
                    } else if op_scan == DXOP_REPORT_HIT {
                        if hit_attr_pointee.is_none() {
                            if let Some(&attr_arg) = args.get(3) {
                                let mut cur = attr_arg;
                                let mut visited = BTreeSet::new();
                                while visited.insert(cur) {
                                    if let Some(&parent) = gep_roots.get(&cur) {
                                        cur = parent;
                                    } else {
                                        break;
                                    }
                                }
                                let chosen = if func
                                    .values
                                    .get(attr_arg)
                                    .and_then(|v| self.module.types.get(v.ty))
                                    .is_some_and(|t| {
                                        matches!(t, LlvmType::Pointer { pointee, .. } if matches!(self.module.types.get(*pointee), Some(LlvmType::Struct { .. })))
                                    }) {
                                    attr_arg
                                } else {
                                    cur
                                };
                                if let Some(val) = func.values.get(chosen) {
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
                            let mut visited = BTreeSet::new();
                            while visited.insert(cur) {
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
                            let mut visited = BTreeSet::new();
                            while visited.insert(cur) {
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
                    } else if op_scan == DXOP_VIEW_ID
                        || callee_name.starts_with("dx.op.viewID")
                        || callee_name.starts_with("dx.op.viewId")
                    {
                        uses_view_id = true;
                    } else if op_scan == DXOP_GS_INSTANCE_ID
                        || callee_name.starts_with("dx.op.gsInstanceID")
                    {
                        uses_gs_instance_id = true;
                    } else if op_scan == DXOP_PRIMITIVE_ID
                        && matches!(
                            self.module.stage,
                            ShaderStage::Geometry | ShaderStage::Fragment
                        )
                    {
                        uses_prim_id = true;
                    } else if self.module.stage == ShaderStage::Geometry
                        && matches!(
                            op_scan,
                            DXOP_EMIT_STREAM | DXOP_CUT_STREAM | DXOP_EMIT_THEN_CUT_STREAM
                        )
                    {
                        if let Some(stream_id) = args
                            .get(1)
                            .and_then(|&a| self.resolve_const_u32(a, &func.values))
                        {
                            if stream_id > 0 {
                                uses_multi_stream_gs = true;
                            }
                        }
                    } else if op_scan == DXOP_IS_HELPER_LANE
                        || callee_name.starts_with("dx.op.isHelperLane")
                    {
                        uses_is_helper_lane = true;
                    } else if matches!(
                        op_scan,
                        DXOP_QUAD_READ_LANE_AT
                            | DXOP_QUAD_OP
                            | DXOP_QUAD_VOTE
                            | DXOP_DERIV_COARSE_X
                            | DXOP_DERIV_COARSE_Y
                            | DXOP_DERIV_FINE_X
                            | DXOP_DERIV_FINE_Y
                    ) {
                        uses_quad_or_deriv = true;
                        if matches!(
                            op_scan,
                            DXOP_DERIV_COARSE_X
                                | DXOP_DERIV_COARSE_Y
                                | DXOP_DERIV_FINE_X
                                | DXOP_DERIV_FINE_Y
                        ) && matches!(
                            self.module.stage,
                            ShaderStage::Compute | ShaderStage::Mesh | ShaderStage::Amplification
                        ) {
                            uses_compute_derivs = true;
                        }
                    }
                }
            }
        }
        self.sparse_status_calls = sparse_status_calls;
        self.uses_demote_for_discard = self.module.stage == ShaderStage::Fragment
            && (uses_is_helper_lane || uses_quad_or_deriv);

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
        if uses_compute_derivs {
            self.uses_compute_derivs = true;
            self.spv.ext("SPV_KHR_compute_shader_derivatives");
            self.spv.cap(CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR);
        }
        if self.module.stage == ShaderStage::Fragment {
            if uses_sample_rate_shading || uses_sample_id || uses_eval_ops {
                self.spv.cap(CAP_SAMPLE_RATE_SHADING);
            }
            if uses_eval_ops {
                self.spv.cap(CAP_INTERPOLATION_FUNCTION);
            }
            if uses_out_stencil_ref {
                self.spv.ext("SPV_EXT_shader_stencil_export");
                self.spv.cap(CAP_STENCIL_EXPORT_EXT);
            }
            if uses_barycentrics {
                self.spv.ext("SPV_KHR_fragment_shader_barycentric");
                self.spv.cap(CAP_FRAGMENT_BARYCENTRIC_KHR);
            }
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
            let (eff_elem, img_fmt) = if let Some(&has_i64_atom) = atomic_uav_imgs.get(&key) {
                match elem_type {
                    6 => (6, IMAGE_FORMAT_R64I),
                    7 => (7, IMAGE_FORMAT_R64UI),
                    _ if has_i64_atom => (7, IMAGE_FORMAT_R64UI),
                    4 => (4, IMAGE_FORMAT_R32I),
                    _ => (5, IMAGE_FORMAT_R32UI),
                }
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
        let uses_bindless_storage_img = bindless.uses_storage_img;
        let uses_bindless_buf = bindless.uses_buf;
        let uses_bindless_cbuf = bindless.uses_cbuf;
        let uses_bindless_sampler = bindless.uses_sampler;
        let uses_tex_arrays = !tex_array_slots.is_empty();
        let non_uniform_tex_arrays = !tex_array_non_uniform.is_empty();
        if bindless.uses_any() || uses_tex_arrays {
            self.spv.ext("SPV_EXT_descriptor_indexing");
            if bindless.non_uniform_tex_or_smp
                || bindless.non_uniform_storage_img
                || bindless.non_uniform_buf
                || bindless.non_uniform_cbuf
                || non_uniform_tex_arrays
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
            if uses_bindless_storage_img {
                self.spv.cap(CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_storage_img {
                    self.spv.cap(CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
                }
            }
            if uses_bindless_buf {
                self.spv.cap(CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_buf {
                    self.spv.cap(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
                }
            }
            if uses_bindless_cbuf {
                self.spv.cap(CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_cbuf {
                    self.spv.cap(CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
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
        if uses_bindless_storage_img {
            let t_simg = self.get_image_type(9, 2, true, 1);
            let t_rt_simg = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_simg, t_simg],
            );
            let ptr_rt_simg = self.ptr_type(SC_UNIFORM_CONSTANT, t_rt_simg);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_rt_simg, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            self.spv.dec(
                var_id,
                DEC_BINDING,
                &[SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY],
            );
            self.bindless_storage_img_var = Some(var_id);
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
                self.uav_buf_bindings.insert(key, spv_b);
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
            if uses_rt_instance_index {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_INSTANCE_ID]);
                self.in_rt_instance_index = Some(v);
                iface_vars.push(v);
            }
            if uses_geometry_index {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_RAY_GEOMETRY_INDEX_KHR]);
                self.in_geometry_index = Some(v);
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
        if uses_view_id {
            self.spv.cap(CAP_MULTI_VIEW);
            let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_i32, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VIEW_INDEX]);
            if self.module.stage == ShaderStage::Fragment {
                self.spv.dec(v, DEC_FLAT, &[]);
            }
            self.in_view_id = Some(v);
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
        if uses_sample_id && self.module.stage == ShaderStage::Fragment {
            let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_ID]);
            self.in_sample_id = Some(v);
            iface_vars.push(v);
        }
        if uses_out_sample_mask && self.module.stage == ShaderStage::Fragment {
            let arr_u32_1 = self.array_type(self.t_u32, 1);
            let ptr_out_mask = self.ptr_type(SC_OUTPUT, arr_u32_1);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_out_mask, v, SC_OUTPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_MASK]);
            self.out_sample_mask = Some(v);
            iface_vars.push(v);
        }
        if uses_out_stencil_ref && self.module.stage == ShaderStage::Fragment {
            let ptr_out_u32 = self.ptr_type(SC_OUTPUT, self.t_u32);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_out_u32, v, SC_OUTPUT],
            );
            self.spv
                .dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_STENCIL_REF_EXT]);
            self.out_stencil_ref = Some(v);
            iface_vars.push(v);
        }

        // Global variables (`addrspace(3)` workgroup shared memory & initialized constant arrays)
        let mut promoted_task_payload_global = false;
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
                    && !promoted_task_payload_global
                {
                    promoted_task_payload_global = true;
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
                if sc == SC_TASK_PAYLOAD_WORKGROUP_EXT {
                    self.rt_var_roots.insert(var_id, var_id);
                }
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
        let is_hs = self.module.stage == ShaderStage::Hull;
        let is_ds = self.module.stage == ShaderStage::Domain;
        let is_tess = is_hs || is_ds;
        if is_hs {
            let hs = self.module.hs_state.unwrap_or_default();
            self.in_cp_arr_len = hs.input_cp_count.clamp(1, 32);
            self.out_cp_arr_len = hs.output_cp_count.clamp(1, 32);
            let v_inv = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v_inv, SC_INPUT],
            );
            self.spv.dec(v_inv, DEC_BUILTIN, &[BUILTIN_INVOCATION_ID]);
            self.in_invocation_id = Some(v_inv);
            iface_vars.push(v_inv);
            let v_pid = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v_pid, SC_INPUT],
            );
            self.spv.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
            self.in_prim_id = Some(v_pid);
            iface_vars.push(v_pid);
            let t_arr4 = self.array_type(self.t_f32, 4);
            let p_out_arr4 = self.ptr_type(SC_OUTPUT, t_arr4);
            let v_outer = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[p_out_arr4, v_outer, SC_OUTPUT],
            );
            self.spv
                .dec(v_outer, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_OUTER]);
            self.spv.dec(v_outer, DEC_PATCH, &[]);
            self.tess_level_outer_var = Some(v_outer);
            iface_vars.push(v_outer);
            if hs.domain != 1 {
                let t_arr2 = self.array_type(self.t_f32, 2);
                let p_out_arr2 = self.ptr_type(SC_OUTPUT, t_arr2);
                let v_inner = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[p_out_arr2, v_inner, SC_OUTPUT],
                );
                self.spv
                    .dec(v_inner, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_INNER]);
                self.spv.dec(v_inner, DEC_PATCH, &[]);
                self.tess_level_inner_var = Some(v_inner);
                iface_vars.push(v_inner);
            }
            let mut created_pc = BTreeSet::new();
            for pc in &self.module.prim_outputs {
                let is_tf = pc.sys_val_kind == 13
                    || pc.sys_val_kind == 14
                    || pc.semantic_name.eq_ignore_ascii_case("SV_TESSFACTOR")
                    || pc.semantic_name.eq_ignore_ascii_case("SV_INSIDETESSFACTOR");
                if !is_tf {
                    for r in 0..pc.rows.max(1) {
                        let loc = pc.start_row.saturating_add(r);
                        if created_pc.insert(loc) {
                            let v = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.types_globals,
                                OP_VARIABLE,
                                &[ptr_out_v4f32, v, SC_OUTPUT],
                            );
                            self.spv.dec(v, DEC_LOCATION, &[loc]);
                            self.spv.dec(v, DEC_PATCH, &[]);
                            self.hs_out_patch_vars.insert(loc, v);
                            iface_vars.push(v);
                        }
                    }
                }
            }
        } else if is_ds {
            let ds = self.module.ds_state.unwrap_or_default();
            self.in_cp_arr_len = ds.input_cp_count.clamp(1, 32);
            let ptr_in_v3f32 = self.ptr_type(SC_INPUT, self.t_v3f32);
            let v_tc = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_v3f32, v_tc, SC_INPUT],
            );
            self.spv.dec(v_tc, DEC_BUILTIN, &[BUILTIN_TESS_COORD]);
            self.in_tess_coord = Some(v_tc);
            iface_vars.push(v_tc);
            let v_pid = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v_pid, SC_INPUT],
            );
            self.spv.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
            self.in_prim_id = Some(v_pid);
            iface_vars.push(v_pid);
            let t_arr4 = self.array_type(self.t_f32, 4);
            let p_in_arr4 = self.ptr_type(SC_INPUT, t_arr4);
            let v_outer = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[p_in_arr4, v_outer, SC_INPUT],
            );
            self.spv
                .dec(v_outer, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_OUTER]);
            self.spv.dec(v_outer, DEC_PATCH, &[]);
            self.tess_level_outer_var = Some(v_outer);
            iface_vars.push(v_outer);
            if ds.domain != 1 {
                let t_arr2 = self.array_type(self.t_f32, 2);
                let p_in_arr2 = self.ptr_type(SC_INPUT, t_arr2);
                let v_inner = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[p_in_arr2, v_inner, SC_INPUT],
                );
                self.spv
                    .dec(v_inner, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_INNER]);
                self.spv.dec(v_inner, DEC_PATCH, &[]);
                self.tess_level_inner_var = Some(v_inner);
                iface_vars.push(v_inner);
            }
            let mut created_pc = BTreeSet::new();
            for pc in &self.module.prim_outputs {
                let is_tf = pc.sys_val_kind == 13
                    || pc.sys_val_kind == 14
                    || pc.semantic_name.eq_ignore_ascii_case("SV_TESSFACTOR")
                    || pc.semantic_name.eq_ignore_ascii_case("SV_INSIDETESSFACTOR");
                if !is_tf {
                    for r in 0..pc.rows.max(1) {
                        let loc = pc.start_row.saturating_add(r);
                        if created_pc.insert(loc) {
                            let v = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.types_globals,
                                OP_VARIABLE,
                                &[ptr_in_v4f32, v, SC_INPUT],
                            );
                            self.spv.dec(v, DEC_LOCATION, &[loc]);
                            self.spv.dec(v, DEC_PATCH, &[]);
                            self.ds_in_patch_vars.insert(loc, v);
                            iface_vars.push(v);
                        }
                    }
                }
            }
        }
        let in_arr_verts = if is_gs {
            if uses_multi_stream_gs {
                self.spv.cap(CAP_GEOMETRY_STREAMS);
                self.gs_use_streams = true;
            }
            let gs_sig_uses_inv = self.module.inputs.iter().any(|s| {
                s.sys_val_kind == 8 || s.semantic_name.eq_ignore_ascii_case("SV_GSINSTANCEID")
            });
            let gs_sig_uses_pid = self.module.inputs.iter().any(|s| {
                s.sys_val_kind == 7 || s.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID")
            });
            if (uses_gs_instance_id
                || gs_sig_uses_inv
                || self.module.gs_state.is_some_and(|g| g.instance_count > 1))
                && self.in_invocation_id.is_none()
            {
                let v_inv = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v_inv, SC_INPUT],
                );
                self.spv.dec(v_inv, DEC_BUILTIN, &[BUILTIN_INVOCATION_ID]);
                self.in_invocation_id = Some(v_inv);
                iface_vars.push(v_inv);
            }
            if (uses_prim_id || gs_sig_uses_pid) && self.in_primitive_id.is_none() {
                let v_pid = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v_pid, SC_INPUT],
                );
                self.spv.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                self.in_primitive_id = Some(v_pid);
                iface_vars.push(v_pid);
            }
            self.gs_input_vertex_count()
        } else if is_tess {
            self.in_cp_arr_len
        } else {
            if uses_prim_id
                && self.module.stage == ShaderStage::Fragment
                && self.in_primitive_id.is_none()
            {
                self.spv.cap(CAP_GEOMETRY);
                let v_pid = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v_pid, SC_INPUT],
                );
                self.spv.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                self.in_primitive_id = Some(v_pid);
                iface_vars.push(v_pid);
            }
            1
        };
        let gs_in_arr_ty = if is_gs || is_tess {
            Some(self.array_type(self.t_v4f32, in_arr_verts))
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
            let is_sample_index =
                inp.sys_val_kind == 10 || inp.semantic_name.eq_ignore_ascii_case("SV_SAMPLEINDEX");
            let is_coverage =
                inp.sys_val_kind == 66 || inp.semantic_name.eq_ignore_ascii_case("SV_COVERAGE");
            let is_bary =
                inp.sys_val_kind == 23 || inp.semantic_name.eq_ignore_ascii_case("SV_BARYCENTRICS");
            let is_layer = inp.sys_val_kind == 4
                || inp
                    .semantic_name
                    .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX");
            let is_viewport_index = inp.sys_val_kind == 5
                || inp
                    .semantic_name
                    .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX");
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
            } else if self.module.stage == ShaderStage::Fragment && is_sample_index {
                // Already declared as `self.in_sample_id` above.
            } else if self.module.stage == ShaderStage::Fragment && is_coverage {
                // Already declared as `self.in_sample_mask` (u32[1] array) above.
            } else if self.module.stage == ShaderStage::Fragment && is_bary {
                if self.in_barycentrics.is_none() {
                    let ptr_in_v3f32 = self.ptr_type(SC_INPUT, self.t_v3f32);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_v3f32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_BARY_COORD_KHR]);
                    match inp.interp_mode {
                        4 => self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]),
                        3 => self.spv.dec(v, DEC_CENTROID, &[]),
                        5 => {
                            self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]);
                            self.spv.dec(v, DEC_CENTROID, &[]);
                        }
                        6 => self.spv.dec(v, DEC_SAMPLE, &[]),
                        7 => {
                            self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]);
                            self.spv.dec(v, DEC_SAMPLE, &[]);
                        }
                        _ => {}
                    }
                    self.in_barycentrics = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_layer {
                if self.in_layer_var.is_none() {
                    self.spv.cap(CAP_GEOMETRY);
                    let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_i32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAYER]);
                    self.spv.dec(v, DEC_FLAT, &[]);
                    self.in_layer_var = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_viewport_index {
                if self.in_viewport_index_var.is_none() {
                    self.spv.cap(CAP_MULTI_VIEWPORT);
                    let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_i32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VIEWPORT_INDEX]);
                    self.spv.dec(v, DEC_FLAT, &[]);
                    self.in_viewport_index_var = Some(v);
                    iface_vars.push(v);
                }
            } else if (is_gs || is_tess) && is_pos {
                if self.in_pos_var.is_none() {
                    // Spec: Vulkan requires arrayed Input BuiltIn Position to be a member of a
                    // Block-decorated OpTypeStruct (`gl_PerVertex`).
                    let t_per_vtx = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_TYPE_STRUCT,
                        &[t_per_vtx, self.t_v4f32],
                    );
                    self.spv.dec(t_per_vtx, DEC_BLOCK, &[]);
                    self.spv
                        .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                    let arr_ty = self.array_type(t_per_vtx, in_arr_verts);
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
            } else {
                let row_count = inp.rows.max(1);
                for row_off in 0..row_count {
                    let row_loc = inp.start_row.saturating_add(row_off);
                    if created_in_locs.insert(row_loc) {
                        let ptr_ty = gs_ptr_in_arr.unwrap_or(ptr_in_v4f32);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_INPUT],
                        );
                        self.spv.dec(v, DEC_LOCATION, &[row_loc]);
                        if self.module.stage == ShaderStage::Fragment {
                            match inp.interp_mode {
                                1 => self.spv.dec(v, DEC_FLAT, &[]),
                                3 => self.spv.dec(v, DEC_CENTROID, &[]),
                                4 => self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]),
                                5 => {
                                    self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]);
                                    self.spv.dec(v, DEC_CENTROID, &[]);
                                }
                                6 => self.spv.dec(v, DEC_SAMPLE, &[]),
                                7 => {
                                    self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]);
                                    self.spv.dec(v, DEC_SAMPLE, &[]);
                                }
                                _ if matches!(inp.comp_type, 1 | 2) => {
                                    self.spv.dec(v, DEC_FLAT, &[]);
                                }
                                _ => {}
                            }
                        }
                        self.in_loc_vars.insert(row_loc, v);
                        iface_vars.push(v);
                    }
                }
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
                self.rt_var_roots.insert(var_id, var_id);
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
                } else {
                    for r in 0..outp.rows.max(1) {
                        let loc = outp.start_row.saturating_add(r);
                        if created_out_locs.insert(loc) {
                            let arr_ty = self.array_type(self.t_v4f32, max_verts);
                            let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                            let v = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.types_globals,
                                OP_VARIABLE,
                                &[ptr_ty, v, SC_OUTPUT],
                            );
                            self.spv.dec(v, DEC_LOCATION, &[loc]);
                            if matches!(outp.comp_type, 1 | 2) {
                                self.spv.dec(v, DEC_FLAT, &[]);
                            }
                            self.out_loc_vars.insert(loc, v);
                            iface_vars.push(v);
                        }
                    }
                }
            }
            let mut created_prim_locs = BTreeSet::new();
            let mut used_vert_locs = BTreeSet::new();
            let mut max_vert_end = 0u32;
            for outp in &self.module.outputs {
                let is_pos = outp.sys_val_kind == 1
                    || outp.semantic_name.eq_ignore_ascii_case("SV_POSITION");
                if !is_pos {
                    for r in 0..outp.rows.max(1) {
                        let l = outp.start_row.saturating_add(r);
                        used_vert_locs.insert(l);
                        max_vert_end = max_vert_end.max(l.saturating_add(1));
                    }
                }
            }
            let prim_collides = self.module.prim_outputs.iter().any(|po| {
                let is_cull = po.sys_val_kind == 25
                    || po.semantic_name.eq_ignore_ascii_case("SV_CULLPRIMITIVE");
                let is_pid =
                    po.sys_val_kind == 7 || po.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID");
                let is_layer = po.sys_val_kind == 4
                    || po
                        .semantic_name
                        .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX");
                let is_vp = po.sys_val_kind == 5
                    || po
                        .semantic_name
                        .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX");
                !is_cull
                    && !is_pid
                    && !is_layer
                    && !is_vp
                    && (0..po.rows.max(1))
                        .any(|r| used_vert_locs.contains(&po.start_row.saturating_add(r)))
            });
            let mut next_prim_loc = max_vert_end;
            for prim_out in &self.module.prim_outputs {
                let is_cull = prim_out.sys_val_kind == 25
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_CULLPRIMITIVE");
                let is_pid = prim_out.sys_val_kind == 7
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_PRIMITIVEID");
                let is_layer = prim_out.sys_val_kind == 4
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX");
                let is_vp = prim_out.sys_val_kind == 5
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX");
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
                        // VUID-CullPrimitiveEXT-CullPrimitiveEXT-07038: must also carry PerPrimitiveEXT.
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_cull_prim_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_pid {
                    if self.out_prim_id_var.is_none() {
                        let arr_ty = self.array_type(self.t_u32, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_prim_id_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_layer {
                    if self.out_prim_layer_var.is_none() {
                        self.spv.cap(CAP_SHADER_LAYER);
                        let arr_ty = self.array_type(self.t_i32, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAYER]);
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_prim_layer_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_vp {
                    if self.out_prim_viewport_index_var.is_none() {
                        self.spv.cap(CAP_SHADER_VIEWPORT_INDEX);
                        let arr_ty = self.array_type(self.t_i32, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VIEWPORT_INDEX]);
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_prim_viewport_index_var = Some(v);
                        iface_vars.push(v);
                    }
                } else {
                    let loc = if prim_collides {
                        let assigned = next_prim_loc;
                        next_prim_loc = next_prim_loc.saturating_add(prim_out.rows.max(1));
                        assigned
                    } else {
                        prim_out.start_row
                    };
                    self.prim_loc_map.insert(prim_out.sig_id, loc);
                    for r in 0..prim_out.rows.max(1) {
                        let rloc = loc.saturating_add(r);
                        if created_prim_locs.insert(rloc) {
                            let arr_ty = self.array_type(self.t_v4f32, max_prims);
                            let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                            let v = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.types_globals,
                                OP_VARIABLE,
                                &[ptr_ty, v, SC_OUTPUT],
                            );
                            self.spv.dec(v, DEC_LOCATION, &[rloc]);
                            self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                            if matches!(prim_out.comp_type, 1 | 2) {
                                self.spv.dec(v, DEC_FLAT, &[]);
                            }
                            self.out_prim_loc_vars.insert(rloc, v);
                            iface_vars.push(v);
                        }
                    }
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
                let is_depth_eq =
                    outp.sys_val_kind == 65 || outp.semantic_name.eq_ignore_ascii_case("SV_DEPTH");
                let is_depth_ge = outp.sys_val_kind == 67
                    || outp
                        .semantic_name
                        .eq_ignore_ascii_case("SV_DEPTHGREATEREQUAL");
                let is_depth_le = outp.sys_val_kind == 68
                    || outp.semantic_name.eq_ignore_ascii_case("SV_DEPTHLESSEQUAL");
                let is_depth = is_depth_eq || is_depth_ge || is_depth_le;
                let is_coverage_out = outp.sys_val_kind == 66
                    || outp.semantic_name.eq_ignore_ascii_case("SV_COVERAGE");
                let is_stencil_out = outp.sys_val_kind == 69
                    || outp.semantic_name.eq_ignore_ascii_case("SV_STENCILREF");
                let is_layer_out = outp.sys_val_kind == 4
                    || outp
                        .semantic_name
                        .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX");
                let is_vp_out = outp.sys_val_kind == 5
                    || outp
                        .semantic_name
                        .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX");
                if is_hs && is_pos {
                    if self.hs_out_pos_arr_var.is_none() {
                        let t_per_vtx = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_TYPE_STRUCT,
                            &[t_per_vtx, self.t_v4f32],
                        );
                        self.spv.dec(t_per_vtx, DEC_BLOCK, &[]);
                        self.spv
                            .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                        let arr_ty = self.array_type(t_per_vtx, self.out_cp_arr_len);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.hs_out_pos_arr_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_hs && created_out_locs.insert(outp.start_row) {
                    let arr_ty = self.array_type(self.t_v4f32, self.out_cp_arr_len);
                    let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_OUTPUT],
                    );
                    self.spv.dec(v, DEC_LOCATION, &[outp.start_row]);
                    self.out_loc_vars.insert(outp.start_row, v);
                    iface_vars.push(v);
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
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
                    if is_depth_ge {
                        self.depth_out_mode = 2;
                    } else if is_depth_le {
                        self.depth_out_mode = 3;
                    } else if self.depth_out_mode == 0 {
                        self.depth_out_mode = 1;
                    }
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
                } else if self.module.stage == ShaderStage::Fragment
                    && (is_coverage_out || is_stencil_out)
                {
                    // Declared as `out_sample_mask` / `out_stencil_ref` above.
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                ) && is_layer_out
                {
                    if self.out_layer_var.is_none() {
                        if matches!(self.module.stage, ShaderStage::Vertex | ShaderStage::Domain) {
                            self.spv.cap(CAP_SHADER_LAYER);
                            self.spv.cap(CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT);
                            self.spv.ext("SPV_EXT_shader_viewport_index_layer");
                        } else {
                            self.spv.cap(CAP_GEOMETRY);
                        }
                        let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_i32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAYER]);
                        self.out_layer_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                ) && is_vp_out
                {
                    if self.out_viewport_index_var.is_none() {
                        if matches!(self.module.stage, ShaderStage::Vertex | ShaderStage::Domain) {
                            self.spv.cap(CAP_SHADER_VIEWPORT_INDEX);
                            self.spv.cap(CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT);
                            self.spv.ext("SPV_EXT_shader_viewport_index_layer");
                        } else {
                            self.spv.cap(CAP_MULTI_VIEWPORT);
                        }
                        let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_i32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VIEWPORT_INDEX]);
                        self.out_viewport_index_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if created_out_locs.insert(outp.start_row) {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_out_v4f32, v, SC_OUTPUT],
                    );
                    if self.module.stage == ShaderStage::Fragment
                        && self.lower_options.dual_source_blending
                    {
                        let has_row0 = self.module.outputs.iter().any(|o| o.start_row == 0);
                        if outp.start_row == 0 {
                            self.spv.dec(v, DEC_LOCATION, &[0]);
                            self.spv.dec(v, DEC_INDEX, &[0]);
                        } else if outp.start_row == 1 && has_row0 {
                            self.spv.dec(v, DEC_LOCATION, &[0]);
                            self.spv.dec(v, DEC_INDEX, &[1]);
                        } else {
                            self.spv.dec(v, DEC_LOCATION, &[outp.start_row]);
                        }
                    } else {
                        self.spv.dec(v, DEC_LOCATION, &[outp.start_row]);
                    }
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

        let task_payload_alloca_ids =
            if self.module.stage == ShaderStage::Amplification && !promoted_task_payload_global {
                task_payload_globals
            } else {
                BTreeSet::new()
            };
        Ok(DxilInterfaceSetup {
            iface_vars,
            payload_alloca_ids,
            callable_data_alloca_ids,
            task_payload_alloca_ids,
        })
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
        let DxilInterfaceSetup {
            mut iface_vars,
            payload_alloca_ids,
            callable_data_alloca_ids,
            task_payload_alloca_ids,
        } = self.setup_interface_and_resources(func)?;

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
                    let sc = match (self.module.stage, arg_index) {
                        (ShaderStage::Callable, 0) => SC_INCOMING_CALLABLE_DATA_KHR,
                        (ShaderStage::Miss | ShaderStage::AnyHit | ShaderStage::ClosestHit, 0) => {
                            SC_INCOMING_RAY_PAYLOAD_KHR
                        }
                        (ShaderStage::AnyHit | ShaderStage::ClosestHit, 1) => SC_HIT_ATTRIBUTE_KHR,
                        _ => continue,
                    };
                    let pointee = match self.module.types.get(ty) {
                        Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                        _ => ty,
                    };
                    let pointee_spv = self.materialize_spv_type(pointee);
                    let ptr_ty = self.ptr_type(sc, pointee_spv);
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, var_id, sc],
                    );
                    if sc == SC_INCOMING_RAY_PAYLOAD_KHR || sc == SC_INCOMING_CALLABLE_DATA_KHR {
                        self.spv.dec(var_id, DEC_LOCATION, &[0]);
                    }
                    iface_vars.push(var_id);
                    self.rt_var_roots.insert(var_id, var_id);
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
        let mut next_callable_loc = 0u32;
        let mut promoted_task_payload_alloca = false;
        let mut promoted_task_allocas: BTreeSet<usize> = BTreeSet::new();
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
                        self.rt_var_roots.insert(var_id, var_id);
                        self.alloca_vars.insert(*res_id, (var_id, spv_ty));
                        self.val_map.insert(
                            *res_id,
                            DxilLoweredVal::Ptr {
                                var_id,
                                elem_spv_ty: spv_ty,
                                storage_class: SC_RAY_PAYLOAD_KHR,
                            },
                        );
                    } else if callable_data_alloca_ids.contains(res_id) {
                        let spv_ty = self.materialize_spv_type(*elem_ty);
                        let ptr_ty = self.ptr_type(SC_CALLABLE_DATA_KHR, spv_ty);
                        let var_id = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, var_id, SC_CALLABLE_DATA_KHR],
                        );
                        self.spv.dec(var_id, DEC_LOCATION, &[next_callable_loc]);
                        next_callable_loc += 1;
                        iface_vars.push(var_id);
                        self.rt_var_roots.insert(var_id, var_id);
                        self.alloca_vars.insert(*res_id, (var_id, spv_ty));
                        self.val_map.insert(
                            *res_id,
                            DxilLoweredVal::Ptr {
                                var_id,
                                elem_spv_ty: spv_ty,
                                storage_class: SC_CALLABLE_DATA_KHR,
                            },
                        );
                    } else if task_payload_alloca_ids.contains(res_id)
                        && !promoted_task_payload_alloca
                    {
                        promoted_task_payload_alloca = true;
                        promoted_task_allocas.insert(*res_id);
                        let spv_ty = self.materialize_spv_type(*elem_ty);
                        let ptr_ty = self.ptr_type(SC_TASK_PAYLOAD_WORKGROUP_EXT, spv_ty);
                        let var_id = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, var_id, SC_TASK_PAYLOAD_WORKGROUP_EXT],
                        );
                        iface_vars.push(var_id);
                        self.alloca_vars.insert(*res_id, (var_id, spv_ty));
                        self.rt_var_roots.insert(var_id, var_id);
                        self.val_map.insert(
                            *res_id,
                            DxilLoweredVal::Ptr {
                                var_id,
                                elem_spv_ty: spv_ty,
                                storage_class: SC_TASK_PAYLOAD_WORKGROUP_EXT,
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
            ShaderStage::Hull => {
                self.spv.cap(CAP_TESSELLATION);
                EXEC_MODEL_TESSELLATION_CONTROL
            }
            ShaderStage::Domain => {
                self.spv.cap(CAP_TESSELLATION);
                EXEC_MODEL_TESSELLATION_EVALUATION
            }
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

        match self.module.stage {
            ShaderStage::Hull => {
                let hs = self.module.hs_state.unwrap_or_default();
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_OUTPUT_VERTICES,
                        hs.output_cp_count.clamp(1, 32),
                    ],
                );
            }
            ShaderStage::Domain => {
                let ds = self.module.ds_state.unwrap_or_default();
                let dom_mode = match ds.domain {
                    1 => EXEC_MODE_ISOLINES,
                    3 => EXEC_MODE_QUADS,
                    _ => EXEC_MODE_TRIANGLES,
                };
                let (part, out_prim) = if let Some(hs) = self.module.hs_state {
                    (hs.partitioning, hs.output_primitive)
                } else {
                    (1, if ds.domain == 1 { 2 } else { 3 })
                };
                let spacing_mode = match part {
                    3 => EXEC_MODE_SPACING_FRACTIONAL_ODD,
                    4 => EXEC_MODE_SPACING_FRACTIONAL_EVEN,
                    _ => EXEC_MODE_SPACING_EQUAL,
                };
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, dom_mode],
                );
                SpvEmitter::inst(
                    &mut self.spv.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, spacing_mode],
                );
                let prim_mode = match out_prim {
                    1 => Some(EXEC_MODE_POINT_MODE),
                    2 => None,
                    4 if ds.domain != 1 => Some(EXEC_MODE_VERTEX_ORDER_CCW),
                    _ if ds.domain != 1 => Some(EXEC_MODE_VERTEX_ORDER_CW),
                    _ => None,
                };
                if let Some(pm) = prim_mode {
                    SpvEmitter::inst(&mut self.spv.exec_modes, OP_EXECUTION_MODE, &[main_id, pm]);
                }
            }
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
                    if self.depth_out_mode == 2 {
                        SpvEmitter::inst(
                            &mut self.spv.exec_modes,
                            OP_EXECUTION_MODE,
                            &[main_id, EXEC_MODE_DEPTH_GREATER],
                        );
                    } else if self.depth_out_mode == 3 {
                        SpvEmitter::inst(
                            &mut self.spv.exec_modes,
                            OP_EXECUTION_MODE,
                            &[main_id, EXEC_MODE_DEPTH_LESS],
                        );
                    }
                }
                if self.out_stencil_ref.is_some() {
                    SpvEmitter::inst(
                        &mut self.spv.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, EXEC_MODE_STENCIL_REF_REPLACING_EXT],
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
                if self.uses_compute_derivs {
                    SpvEmitter::inst(
                        &mut self.spv.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
                    );
                }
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
                if self.uses_compute_derivs {
                    SpvEmitter::inst(
                        &mut self.spv.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
                    );
                }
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
                        let spv_ty = self.ensure_llvm_ty_to_spv(*ty);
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
                    } if !payload_alloca_ids.contains(res_id)
                        && !callable_data_alloca_ids.contains(res_id)
                        && !promoted_task_allocas.contains(res_id) =>
                    {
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

        // Pre-allocate output shadows (skip arrayed stage outputs for Hull and Mesh)
        if !matches!(self.module.stage, ShaderStage::Hull | ShaderStage::Mesh) {
            if let Some(_p) = self.out_pos_var {
                self.get_or_alloc_out_shadow(u32::MAX);
            }
            if let Some(_l) = self.out_layer_var {
                self.get_or_alloc_out_shadow(u32::MAX - 1);
            }
            if let Some(_vp) = self.out_viewport_index_var {
                self.get_or_alloc_out_shadow(u32::MAX - 2);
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
        if self.module.stage == ShaderStage::Hull {
            if let Some(pcf) = self.module.patch_constant_function.clone() {
                if self.spv.body.last().copied() == Some((1 << 16) | u32::from(OP_RETURN)) {
                    self.spv.body.pop();
                    let scope = self.const_u32(SCOPE_WORKGROUP);
                    let sem = self.const_u32(SEMANTICS_ACQUIRE_RELEASE_WORKGROUP);
                    SpvEmitter::inst(&mut self.spv.body, OP_CONTROL_BARRIER, &[scope, scope, sem]);
                    let v_inv = self.in_invocation_id.expect("HS invocation id");
                    let inv = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, inv, v_inv]);
                    let c0 = self.const_u32(0);
                    let is_zero = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_I_EQUAL,
                        &[self.t_bool, is_zero, inv, c0],
                    );
                    let then_lbl = self.spv.alloc();
                    let merge_lbl = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BRANCH_CONDITIONAL,
                        &[is_zero, then_lbl, merge_lbl],
                    );
                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[then_lbl]);
                    let saved_vals = std::mem::take(&mut self.val_map);
                    self.block_terminated = false;
                    if let Some(entry_blk) = pcf.blocks.first() {
                        for inst in entry_blk {
                            if self.block_terminated {
                                break;
                            }
                            match inst {
                                IrInstruction::Ret { .. }
                                | IrInstruction::Br { .. }
                                | IrInstruction::CondBr { .. }
                                | IrInstruction::Switch { .. }
                                | IrInstruction::Unreachable => {
                                    break;
                                }
                                other => {
                                    self.emit_non_terminator_inst(other, &pcf.values)?;
                                }
                            }
                        }
                    }
                    self.val_map = saved_vals;
                    if !self.block_terminated {
                        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[merge_lbl]);
                    } else if self.spv.body.last().copied()
                        == Some((1 << 16) | u32::from(OP_RETURN))
                    {
                        self.spv.body.pop();
                        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[merge_lbl]);
                    }
                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[merge_lbl]);
                    SpvEmitter::inst(&mut self.spv.body, OP_RETURN, &[]);
                }
            }
        }
        SpvEmitter::inst(&mut self.spv.body, OP_FUNCTION_END, &[]);
        ep_ops.extend_from_slice(&self.extra_iface_vars);
        SpvEmitter::inst(&mut self.spv.entry_points, OP_ENTRY_POINT, &ep_ops);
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
                    | OP_SET_MESH_OUTPUTS_EXT
                    | OP_EMIT_MESH_TASKS_EXT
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
                                ShaderStage::Hull | ShaderStage::Geometry | ShaderStage::Mesh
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
                        if !matches!(
                            self.module.stage,
                            ShaderStage::Hull | ShaderStage::Geometry | ShaderStage::Mesh
                        ) {
                            self.flush_output_shadows();
                        }
                        SpvEmitter::inst(&mut self.spv.body, OP_RETURN, &[]);
                    }
                }
                IrInstruction::Unreachable => {
                    if !self.block_terminated {
                        if !matches!(
                            self.module.stage,
                            ShaderStage::Hull | ShaderStage::Geometry | ShaderStage::Mesh
                        ) {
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
        if matches!(self.module.stage, ShaderStage::Hull | ShaderStage::Mesh) {
            return;
        }
        if let (Some(pos_var), Some(&shadow)) = (self.out_pos_var, self.out_shadows.get(&u32::MAX))
        {
            let v = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_v4f32, v, shadow]);
            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[pos_var, v]);
        }
        if let (Some(layer_var), Some(&shadow)) =
            (self.out_layer_var, self.out_shadows.get(&(u32::MAX - 1)))
        {
            let v = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_v4f32, v, shadow]);
            let s0 = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_COMPOSITE_EXTRACT,
                &[self.t_f32, s0, v, 0],
            );
            let i0 = self.bitcast_to(self.t_i32, s0, self.t_f32);
            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[layer_var, i0]);
        }
        if let (Some(vp_var), Some(&shadow)) = (
            self.out_viewport_index_var,
            self.out_shadows.get(&(u32::MAX - 2)),
        ) {
            let v = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_v4f32, v, shadow]);
            let s0 = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_COMPOSITE_EXTRACT,
                &[self.t_f32, s0, v, 0],
            );
            let i0 = self.bitcast_to(self.t_i32, s0, self.t_f32);
            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[vp_var, i0]);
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
                let want_spv = self.ensure_llvm_ty_to_spv(*ty);
                let is_float = self.is_float_scalar_ty(want_spv);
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
                    let u_ty = match self.type_bit_width(want_spv) {
                        16 => self.ensure_u16_type(),
                        64 => self.ensure_u64_type(),
                        _ => self.t_u32,
                    };
                    if want_spv == u_ty {
                        let res = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, spv_op, &[u_ty, res, l, r]);
                        res
                    } else {
                        let lu = self.bitcast_to(u_ty, l, want_spv);
                        let ru = self.bitcast_to(u_ty, r, want_spv);
                        let u_out = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, spv_op, &[u_ty, u_out, lu, ru]);
                        self.bitcast_to(want_spv, u_out, u_ty)
                    }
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
                if matches!(op, 11 | 12) {
                    if let Some(ptr_val) = self.lookup_val(*val, func_values) {
                        if matches!(ptr_val, DxilLoweredVal::Ptr { .. }) {
                            self.val_map.insert(*res_id, ptr_val);
                            return Ok(());
                        }
                    }
                }
                let dst_spv = self.ensure_llvm_ty_to_spv(*dst_ty);
                let (src_id, src_spv) = self.resolve_val_scalar(*val, func_values, None);
                let src_w = self.type_bit_width(src_spv);
                let dst_w = self.type_bit_width(dst_spv);
                let out = match op {
                    0 => {
                        // Trunc (e.g. i32 -> i16)
                        if src_w != dst_w
                            && !self.is_float_scalar_ty(src_spv)
                            && !self.is_float_scalar_ty(dst_spv)
                            && src_spv != self.t_bool
                            && dst_spv != self.t_bool
                        {
                            let r = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_U_CONVERT,
                                &[dst_spv, r, src_id],
                            );
                            r
                        } else {
                            self.bitcast_to(dst_spv, src_id, src_spv)
                        }
                    }
                    1 => {
                        // ZExt (e.g. i16 -> i32, i1 -> i32)
                        if src_w != dst_w
                            && src_spv != self.t_bool
                            && dst_spv != self.t_bool
                            && !self.is_float_scalar_ty(src_spv)
                            && !self.is_float_scalar_ty(dst_spv)
                        {
                            let r = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_U_CONVERT,
                                &[dst_spv, r, src_id],
                            );
                            r
                        } else {
                            self.bitcast_to(dst_spv, src_id, src_spv)
                        }
                    }
                    2 => {
                        // SExt (e.g. i16 -> i32)
                        if src_w != dst_w
                            && src_spv != self.t_bool
                            && dst_spv != self.t_bool
                            && !self.is_float_scalar_ty(src_spv)
                            && !self.is_float_scalar_ty(dst_spv)
                        {
                            let r = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_S_CONVERT,
                                &[dst_spv, r, src_id],
                            );
                            r
                        } else {
                            self.bitcast_to(dst_spv, src_id, src_spv)
                        }
                    }
                    3 => {
                        let f_ty = match src_w {
                            16 => self.ensure_f16_type(),
                            64 => self.ensure_f64_type(),
                            _ => self.t_f32,
                        };
                        let u_ty = match dst_w {
                            16 => self.ensure_u16_type(),
                            64 => self.ensure_u64_type(),
                            _ => self.t_u32,
                        };
                        let f = if self.is_float_scalar_ty(src_spv) {
                            src_id
                        } else {
                            self.bitcast_to(f_ty, src_id, src_spv)
                        };
                        let r = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_CONVERT_F_TO_U, &[u_ty, r, f]);
                        self.bitcast_to(dst_spv, r, u_ty)
                    }
                    4 => {
                        let f_ty = match src_w {
                            16 => self.ensure_f16_type(),
                            64 => self.ensure_f64_type(),
                            _ => self.t_f32,
                        };
                        let i_ty = match dst_w {
                            16 => self.ensure_i16_type(),
                            64 => self.ensure_i64_type(),
                            _ => self.t_i32,
                        };
                        let f = if self.is_float_scalar_ty(src_spv) {
                            src_id
                        } else {
                            self.bitcast_to(f_ty, src_id, src_spv)
                        };
                        let r = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_CONVERT_F_TO_S, &[i_ty, r, f]);
                        self.bitcast_to(dst_spv, r, i_ty)
                    }
                    5 => {
                        let u_ty = match src_w {
                            16 => self.ensure_u16_type(),
                            64 => self.ensure_u64_type(),
                            _ => self.t_u32,
                        };
                        let f_ty = match dst_w {
                            16 => self.ensure_f16_type(),
                            64 => self.ensure_f64_type(),
                            _ => self.t_f32,
                        };
                        let u = self.bitcast_to(u_ty, src_id, src_spv);
                        let r = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_CONVERT_U_TO_F, &[f_ty, r, u]);
                        self.bitcast_to(dst_spv, r, f_ty)
                    }
                    6 => {
                        let i_ty = match src_w {
                            16 => self.ensure_i16_type(),
                            64 => self.ensure_i64_type(),
                            _ => self.t_i32,
                        };
                        let f_ty = match dst_w {
                            16 => self.ensure_f16_type(),
                            64 => self.ensure_f64_type(),
                            _ => self.t_f32,
                        };
                        let i = self.bitcast_to(i_ty, src_id, src_spv);
                        let r = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_CONVERT_S_TO_F, &[f_ty, r, i]);
                        self.bitcast_to(dst_spv, r, f_ty)
                    }
                    7 | 8 => {
                        // FPTrunc (7: f32 -> f16) / FPExt (8: f16 -> f32)
                        if self.is_float_scalar_ty(src_spv)
                            && self.is_float_scalar_ty(dst_spv)
                            && src_w != dst_w
                        {
                            let r = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_F_CONVERT,
                                &[dst_spv, r, src_id],
                            );
                            r
                        } else {
                            self.bitcast_to(dst_spv, src_id, src_spv)
                        }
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
                let lhs_spv_w = match self.lookup_val(*lhs, func_values) {
                    Some(DxilLoweredVal::Scalar { spv_ty, .. }) => {
                        match self.type_bit_width(spv_ty) {
                            16 => Some(16u32),
                            64 => Some(64u32),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let rhs_spv_w = match self.lookup_val(*rhs, func_values) {
                    Some(DxilLoweredVal::Scalar { spv_ty, .. }) => {
                        match self.type_bit_width(spv_ty) {
                            16 => Some(16u32),
                            64 => Some(64u32),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let lhs_llvm_w = func_values
                    .get(*lhs)
                    .and_then(|v| self.module.types.get(v.ty))
                    .and_then(|t| match t {
                        LlvmType::Half | LlvmType::Integer(16) => Some(16u32),
                        LlvmType::Double | LlvmType::Integer(64) => Some(64u32),
                        _ => None,
                    });
                let rhs_llvm_w = func_values
                    .get(*rhs)
                    .and_then(|v| self.module.types.get(v.ty))
                    .and_then(|t| match t {
                        LlvmType::Half | LlvmType::Integer(16) => Some(16u32),
                        LlvmType::Double | LlvmType::Integer(64) => Some(64u32),
                        _ => None,
                    });
                let cmp_w = lhs_spv_w
                    .or(lhs_llvm_w)
                    .or(rhs_spv_w)
                    .or(rhs_llvm_w)
                    .unwrap_or(32);
                let op_ty = if is_int_cmp {
                    match cmp_w {
                        16 => self.ensure_i16_type(),
                        64 => self.ensure_i64_type(),
                        _ => self.t_i32,
                    }
                } else {
                    match cmp_w {
                        16 => self.ensure_f16_type(),
                        64 => self.ensure_f64_type(),
                        _ => self.t_f32,
                    }
                };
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
                if let (
                    Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: s_t,
                        index_val_id: idx_t,
                        non_uniform: nu_t,
                        res_kind: rk_t,
                        raw_kind: raw_t,
                        struct_stride_bytes: st_t,
                    }),
                    Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: s_f,
                        index_val_id: idx_f,
                        non_uniform: nu_f,
                        res_kind: rk_f,
                        raw_kind: raw_f,
                        struct_stride_bytes: st_f,
                    }),
                ) = (
                    self.lookup_val(*t_val, func_values),
                    self.lookup_val(*f_val, func_values),
                ) {
                    if s_t == s_f {
                        let (c, _) = self.resolve_val_scalar(*cond, func_values, Some(self.t_bool));
                        let (tv, _) = self.resolve_val_scalar(idx_t, func_values, Some(self.t_u32));
                        let (fv, _) = self.resolve_val_scalar(idx_f, func_values, Some(self.t_u32));
                        let sel_idx = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_SELECT,
                            &[self.t_u32, sel_idx, c, tv, fv],
                        );
                        self.bindless_idx_overrides.insert(*res_id, sel_idx);
                        self.body_ops += 1;
                        self.val_map.insert(
                            *res_id,
                            DxilLoweredVal::BindlessHandle {
                                is_sampler_heap: s_t,
                                index_val_id: *res_id,
                                non_uniform: nu_t || nu_f,
                                res_kind: if rk_t != BindlessHeapResKind::Unknown {
                                    rk_t
                                } else {
                                    rk_f
                                },
                                raw_kind: if raw_t != 0 { raw_t } else { raw_f },
                                struct_stride_bytes: if st_t != 0 { st_t } else { st_f },
                            },
                        );
                        return Ok(());
                    }
                }
                let spv_ty = self.ensure_llvm_ty_to_spv(*ty);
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
                        let want_ty = self.ensure_llvm_ty_to_spv(*ty);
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
                let spv_ty = self.ensure_llvm_ty_to_spv(*ty);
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
                let spv_ty = self.ensure_llvm_ty_to_spv(*ty);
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
                let spv_ty = self.ensure_llvm_ty_to_spv(*ty);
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
                    let z = if Some(spv_ty) == self.t_i64 {
                        self.const_i64_global(0)
                    } else if Some(spv_ty) == self.t_u64 {
                        self.const_u64_global(0)
                    } else if Some(spv_ty) == self.t_f64 {
                        self.const_f64_global(0)
                    } else if Some(spv_ty) == self.t_f16 {
                        self.const_f16_global(0)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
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
            IrInstruction::AtomicCmpXchg {
                res_id,
                elem_ty,
                ptr,
                cmp,
                val,
            } => {
                let spv_elem_ty = self.materialize_spv_type(*elem_ty);
                if let Some((ptr_id, ptr_elem_spv_ty, sc)) = self.resolve_ptr_val(*ptr, func_values)
                {
                    if self.type_bit_width(ptr_elem_spv_ty) == 64 {
                        self.spv.cap(CAP_INT64_ATOMICS);
                    }
                    let (cmp_v, _) =
                        self.resolve_val_scalar(*cmp, func_values, Some(ptr_elem_spv_ty));
                    let (new_v, _) =
                        self.resolve_val_scalar(*val, func_values, Some(ptr_elem_spv_ty));
                    let scope = self.const_u32(if sc == SC_WORKGROUP {
                        SCOPE_WORKGROUP
                    } else {
                        SCOPE_DEVICE
                    });
                    let sem = self.const_u32(0);
                    let out = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        &[ptr_elem_spv_ty, out, ptr_id, scope, sem, sem, new_v, cmp_v],
                    );
                    let eq = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_I_EQUAL,
                        &[self.t_bool, eq, out, cmp_v],
                    );
                    let cast = self.bitcast_to(spv_elem_ty, out, ptr_elem_spv_ty);
                    self.val_map.insert(
                        *res_id,
                        DxilLoweredVal::Struct(vec![
                            DxilLoweredVal::Scalar {
                                spv_id: cast,
                                spv_ty: spv_elem_ty,
                            },
                            DxilLoweredVal::Scalar {
                                spv_id: eq,
                                spv_ty: self.t_bool,
                            },
                        ]),
                    );
                } else {
                    let z = if Some(spv_elem_ty) == self.t_i64 {
                        self.const_i64_global(0)
                    } else if Some(spv_elem_ty) == self.t_u64 {
                        self.const_u64_global(0)
                    } else if Some(spv_elem_ty) == self.t_f64 {
                        self.const_f64_global(0)
                    } else if Some(spv_elem_ty) == self.t_f16 {
                        self.const_f16_global(0)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_elem_ty, cu, self.t_u32)
                    };
                    let f = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_CONSTANT_FALSE,
                        &[self.t_bool, f],
                    );
                    self.val_map.insert(
                        *res_id,
                        DxilLoweredVal::Struct(vec![
                            DxilLoweredVal::Scalar {
                                spv_id: z,
                                spv_ty: spv_elem_ty,
                            },
                            DxilLoweredVal::Scalar {
                                spv_id: f,
                                spv_ty: self.t_bool,
                            },
                        ]),
                    );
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
                    if self.type_bit_width(elem_spv_ty) == 64 {
                        self.spv.cap(CAP_INT64_ATOMICS);
                    }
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
                        other => {
                            return Err(AlError::parse(
                                "shader::dxil",
                                format!("unsupported atomicrmw opcode {other}"),
                            ));
                        }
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
                    let z = if Some(spv_ty) == self.t_i64 {
                        self.const_i64_global(0)
                    } else if Some(spv_ty) == self.t_u64 {
                        self.const_u64_global(0)
                    } else if Some(spv_ty) == self.t_f64 {
                        self.const_f64_global(0)
                    } else if Some(spv_ty) == self.t_f16 {
                        self.const_f16_global(0)
                    } else {
                        let cu = self.const_u32(0);
                        self.bitcast_to(spv_ty, cu, self.t_u32)
                    };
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
                res_kind,
                ..
            }) if !matches!(
                res_kind,
                BindlessHeapResKind::Buffer
                    | BindlessHeapResKind::CBuffer
                    | BindlessHeapResKind::Sampler
                    | BindlessHeapResKind::AccelerationStructure
            ) =>
            {
                let is_uav = res_kind == BindlessHeapResKind::StorageImage;
                let (heap_var, t_img) = if is_uav {
                    (
                        self.bindless_storage_img_var?,
                        self.get_image_type(9, 2, true, 1),
                    )
                } else {
                    (self.bindless_tex_var?, self.t_img2d)
                };
                let (idx_u, _) =
                    self.resolve_val_scalar(index_val_id, func_values, Some(self.t_u32));
                let ptr_ty = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
                let ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_ty, ptr, heap_var, idx_u],
                );
                let img = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[t_img, img, ptr]);
                if non_uniform {
                    self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                    self.spv.dec(img, DEC_NON_UNIFORM, &[]);
                }
                Some((img, non_uniform, 2, 9, is_uav))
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
            1 | 10 => 1usize,
            6 | 2 | 3 => 2usize,
            9 => 4usize,
            _ => 3usize,
        };
        let offset_dims = match shape {
            1 | 6 | 10 => 1usize,
            2 | 3 | 7 | 8 => 2usize,
            4 => 3usize,
            _ => 0usize,
        };
        let mut ids = [0u32; 4];
        for (i, slot) in ids.iter_mut().enumerate().take(dims) {
            let mut c = self
                .resolve_val_scalar(
                    c_args.get(i).copied().unwrap_or(0),
                    func_values,
                    Some(self.t_i32),
                )
                .0;
            if i < offset_dims {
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

    fn resret_elem_spv_ty(&mut self, ret_ty: usize) -> u32 {
        let first_ft = match self.module.types.get(ret_ty) {
            Some(LlvmType::Struct { fields, .. }) => fields.first().copied(),
            _ => None,
        };
        first_ft.map_or(self.t_f32, |ft| self.ensure_llvm_ty_to_spv(ft))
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

    fn buffer_byte_offset(&mut self, is_raw: bool, stride_words: u32, idx: u32, off: u32) -> u32 {
        if is_raw {
            idx
        } else {
            let stride_bytes = self.const_u32(stride_words.max(1).saturating_mul(4));
            let mul = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_MUL,
                &[self.t_u32, mul, idx, stride_bytes],
            );
            let sum = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_I_ADD, &[self.t_u32, sum, mul, off]);
            sum
        }
    }

    fn emit_buf_ptr_u32(
        &mut self,
        ptr_u32: u32,
        buf_var: u32,
        heap_idx: Option<(u32, bool)>,
        c0: u32,
        word_idx: u32,
    ) -> u32 {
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
        ptr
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
                            raw_kind,
                            struct_stride_bytes,
                            ..
                        } = &mut h
                        {
                            if let Some((w0, w1)) = args
                                .get(2)
                                .and_then(|&p| decode_dxil_resource_properties(p, func_values))
                            {
                                let rk = w0 & 0xFF;
                                if rk != 0 {
                                    *raw_kind = rk;
                                }
                                let decoded =
                                    BindlessHeapResKind::from_resource_properties_word0(w0);
                                if decoded != BindlessHeapResKind::Unknown {
                                    *res_kind = decoded;
                                    if decoded == BindlessHeapResKind::Sampler {
                                        *is_sampler_heap = true;
                                    }
                                }
                                // ResourceProperties word1 holds StructStrideInBytes for StructuredBuffer (kind 12).
                                if rk == 12 && w1 > 0 {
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
                            raw_kind: if is_sampler_heap { 14 } else { 0 },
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
                    let row_const = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values));
                    let col = args
                        .get(3)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(3);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let sig = self.module.inputs.iter().find(|s| s.sig_id == sig_id);
                    let is_pos = sig.is_some_and(|s| {
                        s.sys_val_kind == 1 || s.semantic_name.eq_ignore_ascii_case("SV_POSITION")
                    });
                    let is_vid = sig.is_some_and(|s| {
                        s.sys_val_kind == 6 || s.semantic_name.eq_ignore_ascii_case("SV_VERTEXID")
                    });
                    let is_prim_id_sig = sig.is_some_and(|s| {
                        s.sys_val_kind == 7
                            || s.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID")
                    });
                    let is_iid = sig.is_some_and(|s| {
                        s.sys_val_kind == 8 || s.semantic_name.eq_ignore_ascii_case("SV_INSTANCEID")
                    });
                    let is_gs_inv_sig = sig.is_some_and(|s| {
                        s.sys_val_kind == 8
                            || s.semantic_name.eq_ignore_ascii_case("SV_GSINSTANCEID")
                    });
                    let is_front_face = sig.is_some_and(|s| {
                        s.sys_val_kind == 9
                            || s.semantic_name.eq_ignore_ascii_case("SV_ISFRONTFACE")
                    });
                    let is_sample_index = sig.is_some_and(|s| {
                        s.sys_val_kind == 10
                            || s.semantic_name.eq_ignore_ascii_case("SV_SAMPLEINDEX")
                    });
                    let is_coverage = sig.is_some_and(|s| {
                        s.sys_val_kind == 66 || s.semantic_name.eq_ignore_ascii_case("SV_COVERAGE")
                    });
                    let is_bary = sig.is_some_and(|s| {
                        s.sys_val_kind == 23
                            || s.semantic_name.eq_ignore_ascii_case("SV_BARYCENTRICS")
                    });
                    let is_layer = sig.is_some_and(|s| {
                        s.sys_val_kind == 4
                            || s.semantic_name
                                .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX")
                    });
                    let is_viewport_index = sig.is_some_and(|s| {
                        s.sys_val_kind == 5
                            || s.semantic_name
                                .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX")
                    });
                    let base_row = sig.map_or(sig_id, |s| s.start_row);
                    let row_count = sig.map_or(1, |s| s.rows.max(1));
                    let loc = base_row.saturating_add(row_const.unwrap_or(0));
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
                    } else if self.module.stage == ShaderStage::Geometry && is_gs_inv_sig {
                        if let Some(var_id) = self.in_invocation_id {
                            let u = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                            self.bitcast_to(spv_ty, u, self.t_u32)
                        } else {
                            let cu = self.const_u32(0);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    } else if self.module.stage == ShaderStage::Geometry && is_prim_id_sig {
                        if let Some(var_id) = self.in_primitive_id.or(self.in_prim_id) {
                            let u = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                            self.bitcast_to(spv_ty, u, self.t_u32)
                        } else {
                            let cu = self.const_u32(0);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    } else if matches!(
                        self.module.stage,
                        ShaderStage::Geometry | ShaderStage::Hull | ShaderStage::Domain
                    ) {
                        let max_verts = if self.module.stage == ShaderStage::Geometry {
                            self.gs_input_vertex_count()
                        } else {
                            self.in_cp_arr_len
                        };
                        let (vtx_raw, _) = self.resolve_val_scalar(
                            args.get(4).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        let max_v_c = self.const_u32(max_verts.saturating_sub(1));
                        let vtx_u = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_EXT_INST,
                            &[
                                self.t_u32,
                                vtx_u,
                                self.glsl_id,
                                GLSL_U_MIN,
                                vtx_raw,
                                max_v_c,
                            ],
                        );
                        let ptr_in_v4 = self.ptr_type(SC_INPUT, self.t_v4f32);
                        if is_pos {
                            if let Some(var_id) = self.in_pos_var {
                                let c0 = self.const_u32(0);
                                let elem_ptr = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_in_v4, elem_ptr, var_id, vtx_u, c0],
                                );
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
                        } else if row_const.is_none() && row_count > 1 {
                            let (row_u, _) = self.resolve_val_scalar(
                                args.get(2).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            );
                            let mut acc = self.const_f32_global(0);
                            for r in 0..row_count {
                                if let Some(&var_id) =
                                    self.in_loc_vars.get(&base_row.saturating_add(r))
                                {
                                    let elem_ptr = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_ACCESS_CHAIN,
                                        &[ptr_in_v4, elem_ptr, var_id, vtx_u],
                                    );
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
                                    let rc = self.const_u32(r);
                                    let eq = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_I_EQUAL,
                                        &[self.t_bool, eq, row_u, rc],
                                    );
                                    let sel = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SELECT,
                                        &[self.t_f32, sel, eq, sc, acc],
                                    );
                                    acc = sel;
                                }
                            }
                            self.bitcast_to(spv_ty, acc, self.t_f32)
                        } else if let Some(&var_id) = self.in_loc_vars.get(&loc) {
                            let elem_ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_in_v4, elem_ptr, var_id, vtx_u],
                            );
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
                    } else if self.module.stage == ShaderStage::Fragment && is_sample_index {
                        if let Some(var_id) = self.in_sample_id {
                            let u = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, var_id]);
                            self.bitcast_to(spv_ty, u, self.t_u32)
                        } else {
                            let cu = self.const_u32(0);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    } else if self.module.stage == ShaderStage::Fragment && is_coverage {
                        if let Some(var_id) = self.in_sample_mask {
                            let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
                            let c0 = self.const_u32(0);
                            let ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_in_u32, ptr, var_id, c0],
                            );
                            let loaded = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_u32, loaded, ptr],
                            );
                            self.bitcast_to(spv_ty, loaded, self.t_u32)
                        } else {
                            let cu = self.const_u32(1);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    } else if self.module.stage == ShaderStage::Fragment && is_bary {
                        if let Some(var_id) = self.in_barycentrics {
                            let v3 = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_v3f32, v3, var_id],
                            );
                            let sc = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_COMPOSITE_EXTRACT,
                                &[self.t_f32, sc, v3, col_eff.min(2)],
                            );
                            self.bitcast_to(spv_ty, sc, self.t_f32)
                        } else {
                            self.const_f32(0.0)
                        }
                    } else if self.module.stage == ShaderStage::Fragment && is_layer {
                        if let Some(var_id) = self.in_layer_var {
                            let iv = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_i32, iv, var_id],
                            );
                            self.bitcast_to(spv_ty, iv, self.t_i32)
                        } else {
                            let cu = self.const_u32(0);
                            self.bitcast_to(spv_ty, cu, self.t_u32)
                        }
                    } else if self.module.stage == ShaderStage::Fragment && is_viewport_index {
                        if let Some(var_id) = self.in_viewport_index_var {
                            let iv = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_i32, iv, var_id],
                            );
                            self.bitcast_to(spv_ty, iv, self.t_i32)
                        } else {
                            let cu = self.const_u32(0);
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
                let row_const = args
                    .get(2)
                    .and_then(|&a| self.resolve_const_u32(a, func_values));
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
                    matches!(s.sys_val_kind, 65 | 67 | 68)
                        || s.semantic_name.eq_ignore_ascii_case("SV_DEPTH")
                        || s.semantic_name.eq_ignore_ascii_case("SV_DEPTHGREATEREQUAL")
                        || s.semantic_name.eq_ignore_ascii_case("SV_DEPTHLESSEQUAL")
                });
                let is_coverage_out = sig.is_some_and(|s| {
                    s.sys_val_kind == 66 || s.semantic_name.eq_ignore_ascii_case("SV_COVERAGE")
                });
                let is_stencil_out = sig.is_some_and(|s| {
                    s.sys_val_kind == 69 || s.semantic_name.eq_ignore_ascii_case("SV_STENCILREF")
                });
                let is_layer_out = sig.is_some_and(|s| {
                    s.sys_val_kind == 4
                        || s.semantic_name
                            .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX")
                });
                let is_vp_out = sig.is_some_and(|s| {
                    s.sys_val_kind == 5
                        || s.semantic_name
                            .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX")
                });
                let base_row = sig.map_or(sig_id, |s| s.start_row);
                let row_count = sig.map_or(1, |s| s.rows.max(1));
                let loc = base_row.saturating_add(row_const.unwrap_or(0));
                let col_eff = sig.map_or(col, |s| (s.start_col + col).min(3));

                let (v_f, _) = self.resolve_val_scalar(val_arg, func_values, Some(self.t_f32));
                if self.module.stage == ShaderStage::Fragment && is_depth {
                    if let Some(dv) = self.out_depth_var {
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[dv, v_f]);
                    }
                } else if self.module.stage == ShaderStage::Fragment && is_coverage_out {
                    if let Some(mv) = self.out_sample_mask {
                        let (v_u, _) =
                            self.resolve_val_scalar(val_arg, func_values, Some(self.t_u32));
                        let ptr_out_u32 = self.ptr_type(SC_OUTPUT, self.t_u32);
                        let c0 = self.const_u32(0);
                        let elem = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_out_u32, elem, mv, c0],
                        );
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem, v_u]);
                    }
                } else if self.module.stage == ShaderStage::Fragment && is_stencil_out {
                    if let Some(sv) = self.out_stencil_ref {
                        let (v_u, _) =
                            self.resolve_val_scalar(val_arg, func_values, Some(self.t_u32));
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[sv, v_u]);
                    }
                } else if self.module.stage == ShaderStage::Hull {
                    let inv_u = if let Some(v_inv) = self.in_invocation_id {
                        let id = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, id, v_inv]);
                        let max_c = self.const_u32(self.out_cp_arr_len.saturating_sub(1));
                        let clamped = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_EXT_INST,
                            &[self.t_u32, clamped, self.glsl_id, GLSL_U_MIN, id, max_c],
                        );
                        clamped
                    } else {
                        self.const_u32(0)
                    };
                    let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
                    let col_c = self.const_u32(col_eff);
                    let elem_ptr = self.spv.alloc();
                    if is_pos {
                        if let Some(pos_var) = self.hs_out_pos_arr_var {
                            let c0 = self.const_u32(0);
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_out_f32, elem_ptr, pos_var, inv_u, c0, col_c],
                            );
                            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_f]);
                        }
                    } else if row_const.is_none() && row_count > 1 {
                        let (row_u, _) = self.resolve_val_scalar(
                            args.get(2).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        for r in 0..row_count {
                            if let Some(&out_var) =
                                self.out_loc_vars.get(&base_row.saturating_add(r))
                            {
                                let rc = self.const_u32(r);
                                let eq = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_EQUAL,
                                    &[self.t_bool, eq, row_u, rc],
                                );
                                let then_lbl = self.spv.alloc();
                                let merge_lbl = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_SELECTION_MERGE,
                                    &[merge_lbl, 0],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BRANCH_CONDITIONAL,
                                    &[eq, then_lbl, merge_lbl],
                                );
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[then_lbl]);
                                let ep = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_out_f32, ep, out_var, inv_u, col_c],
                                );
                                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ep, v_f]);
                                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[merge_lbl]);
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[merge_lbl]);
                            }
                        }
                    } else if let Some(&out_var) = self.out_loc_vars.get(&loc) {
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_out_f32, elem_ptr, out_var, inv_u, col_c],
                        );
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_f]);
                    }
                } else {
                    let key = if matches!(
                        self.module.stage,
                        ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                    ) && is_pos
                    {
                        u32::MAX
                    } else if matches!(
                        self.module.stage,
                        ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                    ) && is_layer_out
                    {
                        u32::MAX - 1
                    } else if matches!(
                        self.module.stage,
                        ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                    ) && is_vp_out
                    {
                        u32::MAX - 2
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
                        Some(LlvmType::Struct { fields, .. }) => fields.first().copied(),
                        _ => None,
                    }
                    .map_or(self.t_f32, |ft| self.ensure_llvm_ty_to_spv(ft));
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
                            let (h_u, _) = self.resolve_val_scalar(
                                index_val_id,
                                func_values,
                                Some(self.t_u32),
                            );
                            let is_scalar_ret = opcode == DXOP_CBUFFER_LOAD
                                && !matches!(
                                    self.module.types.get(ret_ty),
                                    Some(LlvmType::Struct { .. })
                                );
                            if is_scalar_ret {
                                let scalar_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                                let c2 = self.const_u32(2);
                                let word_idx = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_SHIFT_RIGHT_LOGICAL,
                                    &[self.t_u32, word_idx, vec_idx, c2],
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
                                let sc = self.bitcast_to(scalar_ty, raw_u, self.t_u32);
                                self.body_ops += 1;
                                self.val_map.insert(
                                    rid,
                                    DxilLoweredVal::Scalar {
                                        spv_id: sc,
                                        spv_ty: scalar_ty,
                                    },
                                );
                                return Ok(());
                            }
                            let c4 = self.const_u32(4);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, dot_id, self.t_f32);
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
            DXOP_COS | DXOP_SIN | DXOP_TAN | DXOP_ACOS | DXOP_ASIN | DXOP_ATAN | DXOP_EXP
            | DXOP_FRC | DXOP_LOG | DXOP_SQRT | DXOP_RSQRT | DXOP_ROUND_NE | DXOP_ROUND_NI
            | DXOP_ROUND_PI | DXOP_ROUND_Z | DXOP_FABS | DXOP_SATURATE | DXOP_ISNAN
            | DXOP_ISINF | DXOP_ISFINITE | DXOP_ISNORMAL | DXOP_BFREV | DXOP_COUNTBITS
            | DXOP_FIRSTBIT_LO | DXOP_FIRSTBIT_HI | DXOP_FIRSTBIT_SHI | DXOP_DERIV_COARSE_X
            | DXOP_DERIV_COARSE_Y | DXOP_DERIV_FINE_X | DXOP_DERIV_FINE_Y => {
                if let Some(rid) = res_id {
                    let arg0 = args.get(1).copied().unwrap_or(0);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = match opcode {
                        DXOP_SATURATE => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let z = self.const_f32(0.0);
                            let o = self.const_f32(1.0);
                            let r = self.glsl_ext(self.t_f32, GLSL_N_CLAMP, &[x, z, o]);
                            self.bitcast_to(spv_ty, r, self.t_f32)
                        }
                        DXOP_ISNAN => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_IS_NAN, &[self.t_bool, id, x]);
                            self.bitcast_to(spv_ty, id, self.t_bool)
                        }
                        DXOP_ISINF => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_IS_INF, &[self.t_bool, id, x]);
                            self.bitcast_to(spv_ty, id, self.t_bool)
                        }
                        DXOP_ISFINITE => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let is_nan = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IS_NAN,
                                &[self.t_bool, is_nan, x],
                            );
                            let is_inf = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IS_INF,
                                &[self.t_bool, is_inf, x],
                            );
                            let non_fin = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOGICAL_OR,
                                &[self.t_bool, non_fin, is_nan, is_inf],
                            );
                            let fin = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOGICAL_NOT,
                                &[self.t_bool, fin, non_fin],
                            );
                            self.bitcast_to(spv_ty, fin, self.t_bool)
                        }
                        DXOP_ISNORMAL => {
                            // Inspect raw IEEE-754 exponent bits directly so f16 subnormals are
                            // not promoted into f32 normals and flush-to-zero cannot skew results.
                            let arg_is_f16 = func_values
                                .get(arg0)
                                .and_then(|v| self.module.types.get(v.ty))
                                .is_some_and(|t| matches!(t, LlvmType::Half));
                            let res_b = if arg_is_f16 {
                                let f16_ty = self.ensure_f16_type();
                                let u16_ty = self.ensure_u16_type();
                                let (x, _) =
                                    self.resolve_val_scalar(arg0, func_values, Some(f16_ty));
                                let bits = self.bitcast_to(u16_ty, x, f16_ty);
                                let exp_mask = self.const_u16_global(0x7C00);
                                let zero = self.const_u16_global(0);
                                let exp = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BITWISE_AND,
                                    &[u16_ty, exp, bits, exp_mask],
                                );
                                let nz = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_NOT_EQUAL,
                                    &[self.t_bool, nz, exp, zero],
                                );
                                let ninf = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_NOT_EQUAL,
                                    &[self.t_bool, ninf, exp, exp_mask],
                                );
                                let ok = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_LOGICAL_AND,
                                    &[self.t_bool, ok, nz, ninf],
                                );
                                ok
                            } else {
                                let (x, _) =
                                    self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                                let bits = self.bitcast_to(self.t_u32, x, self.t_f32);
                                let exp_mask = self.const_u32(0x7F80_0000);
                                let zero = self.const_u32(0);
                                let exp = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BITWISE_AND,
                                    &[self.t_u32, exp, bits, exp_mask],
                                );
                                let nz = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_NOT_EQUAL,
                                    &[self.t_bool, nz, exp, zero],
                                );
                                let ninf = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_NOT_EQUAL,
                                    &[self.t_bool, ninf, exp, exp_mask],
                                );
                                let ok = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_LOGICAL_AND,
                                    &[self.t_bool, ok, nz, ninf],
                                );
                                ok
                            };
                            self.bitcast_to(spv_ty, res_b, self.t_bool)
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
                            self.bitcast_to(spv_ty, id, self.t_f32)
                        }
                        DXOP_DERIV_COARSE_Y | DXOP_DERIV_FINE_Y => {
                            let (x, _) =
                                self.resolve_val_scalar(arg0, func_values, Some(self.t_f32));
                            let id = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_DPDY, &[self.t_f32, id, x]);
                            self.bitcast_to(spv_ty, id, self.t_f32)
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
                            self.bitcast_to(spv_ty, sel, self.t_f32)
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
                            let r = self.glsl_ext(self.t_f32, glsl, &[x]);
                            self.bitcast_to(spv_ty, r, self.t_f32)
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = match opcode {
                        DXOP_FMAX | DXOP_FMIN => {
                            let (x, _) = self.resolve_val_scalar(a, func_values, Some(self.t_f32));
                            let (y, _) = self.resolve_val_scalar(b, func_values, Some(self.t_f32));
                            let g = if opcode == DXOP_FMAX {
                                GLSL_N_MAX
                            } else {
                                GLSL_N_MIN
                            };
                            let r = self.glsl_ext(self.t_f32, g, &[x, y]);
                            self.bitcast_to(spv_ty, r, self.t_f32)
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = match opcode {
                        DXOP_FMAD => {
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
                            self.bitcast_to(spv_ty, add, self.t_f32)
                        }
                        DXOP_FMA => {
                            // DXIL `fma` requires single-rounding fused multiply-add.
                            let (va, _) = self.resolve_val_scalar(a, func_values, Some(self.t_f32));
                            let (vb, _) = self.resolve_val_scalar(b, func_values, Some(self.t_f32));
                            let (vc, _) = self.resolve_val_scalar(c, func_values, Some(self.t_f32));
                            let fma = self.glsl_ext(self.t_f32, GLSL_FMA, &[va, vb, vc]);
                            self.bitcast_to(spv_ty, fma, self.t_f32)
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
                            // DXIL masks width and offset to 5 bits (0..=31) and SPIR-V requires offset + count <= 32.
                            let c31 = self.const_u32(31);
                            let c32 = self.const_u32(32);
                            let off5 = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_BITWISE_AND,
                                &[self.t_u32, off5, off, c31],
                            );
                            let wid5 = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_BITWISE_AND,
                                &[self.t_u32, wid5, w, c31],
                            );
                            let rem = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_I_SUB,
                                &[self.t_u32, rem, c32, off5],
                            );
                            let eff_w = self.glsl_ext(self.t_u32, GLSL_U_MIN, &[wid5, rem]);
                            let id = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                spv_op,
                                &[op_ty, id, base, off5, eff_w],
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    // DXIL masks width and offset to 5 bits (0..=31) and SPIR-V requires offset + count <= 32.
                    let c31 = self.const_u32(31);
                    let c32 = self.const_u32(32);
                    let off5 = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BITWISE_AND,
                        &[self.t_u32, off5, off, c31],
                    );
                    let wid5 = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BITWISE_AND,
                        &[self.t_u32, wid5, w, c31],
                    );
                    let rem = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_I_SUB, &[self.t_u32, rem, c32, off5]);
                    let eff_w = self.glsl_ext(self.t_u32, GLSL_U_MIN, &[wid5, rem]);
                    let id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BIT_FIELD_INSERT,
                        &[self.t_u32, id, base, ins, off5, eff_w],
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
                    let is_sparse = self.sparse_status_calls.contains(&rid);
                    let mut sparse_status_id: Option<u32> = None;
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
                                if is_sparse {
                                    self.spv.cap(CAP_SPARSE_RESIDENCY);
                                    let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                    let sp_res = self.spv.alloc();
                                    ops[0] = t_sparse;
                                    ops[1] = sp_res;
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                        &ops,
                                    );
                                    let st = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.t_u32, st, sp_res, 0],
                                    );
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[res_vec4_ty, out, sp_res, 1],
                                    );
                                    sparse_status_id = Some(st);
                                } else {
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                        &ops,
                                    );
                                }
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
                                if let Some(cid) = args.get(16).copied() {
                                    if !self.is_undef_val(cid, func_values) {
                                        let (ml, _) = self.resolve_val_scalar(
                                            cid,
                                            func_values,
                                            Some(self.t_f32),
                                        );
                                        self.spv.cap(CAP_MIN_LOD);
                                        ops[4] |= IMAGE_OPERAND_MIN_LOD;
                                        ops.push(ml);
                                    }
                                }
                                if is_sparse {
                                    self.spv.cap(CAP_SPARSE_RESIDENCY);
                                    let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                    let sp_res = self.spv.alloc();
                                    ops[0] = t_sparse;
                                    ops[1] = sp_res;
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                        &ops,
                                    );
                                    let st = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.t_u32, st, sp_res, 0],
                                    );
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[res_vec4_ty, out, sp_res, 1],
                                    );
                                    sparse_status_id = Some(st);
                                } else {
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                        &ops,
                                    );
                                }
                                (out, img_comp_ty)
                            }
                            DXOP_SAMPLE_BIAS => {
                                let (bias, _) = self.resolve_val_scalar(
                                    args.get(10).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_f32),
                                );
                                let out = self.spv.alloc();
                                let (op_code, operand_bit, lod_val) = if is_non_fragment {
                                    // SPIR-V forbids combining MinLod with explicit Lod; clamp via FMax.
                                    let eff_lod = if let Some(cid) = args.get(11).copied() {
                                        if !self.is_undef_val(cid, func_values) {
                                            let (ml, _) = self.resolve_val_scalar(
                                                cid,
                                                func_values,
                                                Some(self.t_f32),
                                            );
                                            self.glsl_ext(self.t_f32, GLSL_N_MAX, &[bias, ml])
                                        } else {
                                            bias
                                        }
                                    } else {
                                        bias
                                    };
                                    (OP_IMAGE_SAMPLE_EXPLICIT_LOD, IMAGE_OPERAND_LOD, eff_lod)
                                } else {
                                    (OP_IMAGE_SAMPLE_IMPLICIT_LOD, IMAGE_OPERAND_BIAS, bias)
                                };
                                let mut ops = vec![res_vec4_ty, out, si, uv, operand_bit, lod_val];
                                if let Some(co) = const_off {
                                    ops[4] |= IMAGE_OPERAND_CONST_OFFSET;
                                    ops.push(co);
                                }
                                if !is_non_fragment {
                                    if let Some(cid) = args.get(11).copied() {
                                        if !self.is_undef_val(cid, func_values) {
                                            let (ml, _) = self.resolve_val_scalar(
                                                cid,
                                                func_values,
                                                Some(self.t_f32),
                                            );
                                            self.spv.cap(CAP_MIN_LOD);
                                            ops[4] |= IMAGE_OPERAND_MIN_LOD;
                                            ops.push(ml);
                                        }
                                    }
                                }
                                if is_sparse {
                                    self.spv.cap(CAP_SPARSE_RESIDENCY);
                                    let sp_op = if is_non_fragment {
                                        OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
                                    } else {
                                        OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
                                    };
                                    let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                    let sp_res = self.spv.alloc();
                                    ops[0] = t_sparse;
                                    ops[1] = sp_res;
                                    SpvEmitter::inst(&mut self.spv.body, sp_op, &ops);
                                    let st = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.t_u32, st, sp_res, 0],
                                    );
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[res_vec4_ty, out, sp_res, 1],
                                    );
                                    sparse_status_id = Some(st);
                                } else {
                                    SpvEmitter::inst(&mut self.spv.body, op_code, &ops);
                                }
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
                                    if is_sparse {
                                        self.spv.cap(CAP_SPARSE_RESIDENCY);
                                        let t_sparse = self.sparse_res_struct_type(self.t_f32);
                                        let sp_res = self.spv.alloc();
                                        ops[0] = t_sparse;
                                        ops[1] = sp_res;
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD,
                                            &ops,
                                        );
                                        let st = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.t_u32, st, sp_res, 0],
                                        );
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.t_f32, sc, sp_res, 1],
                                        );
                                        sparse_status_id = Some(st);
                                    } else {
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                            &ops,
                                        );
                                    }
                                } else {
                                    let mut ops = vec![self.t_f32, sc, si, uv, dref];
                                    let mut mask = 0u32;
                                    let mut extra = Vec::new();
                                    if let Some(co) = const_off {
                                        mask |= IMAGE_OPERAND_CONST_OFFSET;
                                        extra.push(co);
                                    }
                                    if opcode == DXOP_SAMPLE_CMP {
                                        if let Some(cid) = args.get(11).copied() {
                                            if !self.is_undef_val(cid, func_values) {
                                                let (ml, _) = self.resolve_val_scalar(
                                                    cid,
                                                    func_values,
                                                    Some(self.t_f32),
                                                );
                                                self.spv.cap(CAP_MIN_LOD);
                                                mask |= IMAGE_OPERAND_MIN_LOD;
                                                extra.push(ml);
                                            }
                                        }
                                    }
                                    if mask != 0 {
                                        ops.push(mask);
                                        ops.extend_from_slice(&extra);
                                    }
                                    if is_sparse {
                                        self.spv.cap(CAP_SPARSE_RESIDENCY);
                                        let t_sparse = self.sparse_res_struct_type(self.t_f32);
                                        let sp_res = self.spv.alloc();
                                        ops[0] = t_sparse;
                                        ops[1] = sp_res;
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD,
                                            &ops,
                                        );
                                        let st = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.t_u32, st, sp_res, 0],
                                        );
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.t_f32, sc, sp_res, 1],
                                        );
                                        sparse_status_id = Some(st);
                                    } else {
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                                            &ops,
                                        );
                                    }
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
                                if is_sparse {
                                    self.spv.cap(CAP_SPARSE_RESIDENCY);
                                    let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                    let sp_res = self.spv.alloc();
                                    ops[0] = t_sparse;
                                    ops[1] = sp_res;
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SPARSE_GATHER,
                                        &ops,
                                    );
                                    let st = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.t_u32, st, sp_res, 0],
                                    );
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[res_vec4_ty, out, sp_res, 1],
                                    );
                                    sparse_status_id = Some(st);
                                } else {
                                    SpvEmitter::inst(&mut self.spv.body, OP_IMAGE_GATHER, &ops);
                                }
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
                                if is_sparse {
                                    self.spv.cap(CAP_SPARSE_RESIDENCY);
                                    let t_sparse = self.sparse_res_struct_type(self.t_v4f32);
                                    let sp_res = self.spv.alloc();
                                    ops[0] = t_sparse;
                                    ops[1] = sp_res;
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_SPARSE_DREF_GATHER,
                                        &ops,
                                    );
                                    let st = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.t_u32, st, sp_res, 0],
                                    );
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.t_v4f32, out, sp_res, 1],
                                    );
                                    sparse_status_id = Some(st);
                                } else {
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_IMAGE_DREF_GATHER,
                                        &ops,
                                    );
                                }
                                (out, self.t_f32)
                            }
                            _ => {
                                let out = self.spv.alloc();
                                if is_non_fragment {
                                    let lz = self.const_f32(0.0);
                                    // SPIR-V forbids combining MinLod with explicit Lod; clamp via FMax.
                                    let eff_lod = if let Some(cid) = args.get(10).copied() {
                                        if !self.is_undef_val(cid, func_values) {
                                            let (ml, _) = self.resolve_val_scalar(
                                                cid,
                                                func_values,
                                                Some(self.t_f32),
                                            );
                                            self.glsl_ext(self.t_f32, GLSL_N_MAX, &[lz, ml])
                                        } else {
                                            lz
                                        }
                                    } else {
                                        lz
                                    };
                                    let mut ops =
                                        vec![res_vec4_ty, out, si, uv, IMAGE_OPERAND_LOD, eff_lod];
                                    if let Some(co) = const_off {
                                        ops[4] |= IMAGE_OPERAND_CONST_OFFSET;
                                        ops.push(co);
                                    }
                                    if is_sparse {
                                        self.spv.cap(CAP_SPARSE_RESIDENCY);
                                        let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                        let sp_res = self.spv.alloc();
                                        ops[0] = t_sparse;
                                        ops[1] = sp_res;
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                            &ops,
                                        );
                                        let st = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.t_u32, st, sp_res, 0],
                                        );
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[res_vec4_ty, out, sp_res, 1],
                                        );
                                        sparse_status_id = Some(st);
                                    } else {
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                            &ops,
                                        );
                                    }
                                } else {
                                    let mut ops = vec![res_vec4_ty, out, si, uv];
                                    let mut mask = 0u32;
                                    let mut extra = Vec::new();
                                    if let Some(co) = const_off {
                                        mask |= IMAGE_OPERAND_CONST_OFFSET;
                                        extra.push(co);
                                    }
                                    if let Some(cid) = args.get(10).copied() {
                                        if !self.is_undef_val(cid, func_values) {
                                            let (ml, _) = self.resolve_val_scalar(
                                                cid,
                                                func_values,
                                                Some(self.t_f32),
                                            );
                                            self.spv.cap(CAP_MIN_LOD);
                                            mask |= IMAGE_OPERAND_MIN_LOD;
                                            extra.push(ml);
                                        }
                                    }
                                    if mask != 0 {
                                        ops.push(mask);
                                        ops.extend_from_slice(&extra);
                                    }
                                    if is_sparse {
                                        self.spv.cap(CAP_SPARSE_RESIDENCY);
                                        let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                        let sp_res = self.spv.alloc();
                                        ops[0] = t_sparse;
                                        ops[1] = sp_res;
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD,
                                            &ops,
                                        );
                                        let st = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.t_u32, st, sp_res, 0],
                                        );
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[res_vec4_ty, out, sp_res, 1],
                                        );
                                        sparse_status_id = Some(st);
                                    } else {
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                                            &ops,
                                        );
                                    }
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
                    if is_sparse {
                        let st_id = sparse_status_id.unwrap_or_else(|| self.const_u32(0));
                        comps.push(DxilLoweredVal::Scalar {
                            spv_id: st_id,
                            spv_ty: self.t_u32,
                        });
                    }
                    self.body_ops += 1;
                    self.val_map.insert(rid, DxilLoweredVal::Struct(comps));
                }
            }
            DXOP_TEXTURE_LOAD => {
                if let Some(rid) = res_id {
                    let is_sparse = self.sparse_status_calls.contains(&rid);
                    let mut sparse_status_id: Option<u32> = None;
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
                            if is_sparse {
                                self.spv.cap(CAP_SPARSE_RESIDENCY);
                                let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                let sp_res = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_SPARSE_READ,
                                    &[t_sparse, sp_res, img, coord],
                                );
                                let st = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[self.t_u32, st, sp_res, 0],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[res_vec4_ty, res_vec, sp_res, 1],
                                );
                                sparse_status_id = Some(st);
                            } else {
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_READ,
                                    &[res_vec4_ty, res_vec, img, coord],
                                );
                            }
                        } else if matches!(shape, 3 | 8) {
                            let samp = if self.is_undef_val(mip_arg, func_values) {
                                self.const_i32_global(0)
                            } else {
                                self.resolve_val_scalar(mip_arg, func_values, Some(self.t_i32))
                                    .0
                            };
                            if is_sparse {
                                self.spv.cap(CAP_SPARSE_RESIDENCY);
                                let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                let sp_res = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_SPARSE_FETCH,
                                    &[t_sparse, sp_res, img, coord, IMAGE_OPERAND_SAMPLE, samp],
                                );
                                let st = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[self.t_u32, st, sp_res, 0],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[res_vec4_ty, res_vec, sp_res, 1],
                                );
                                sparse_status_id = Some(st);
                            } else {
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_FETCH,
                                    &[res_vec4_ty, res_vec, img, coord, IMAGE_OPERAND_SAMPLE, samp],
                                );
                            }
                        } else if shape == 10 {
                            // Spec: Dim=Buffer OpImageFetch must not include an Lod image operand.
                            if is_sparse {
                                self.spv.cap(CAP_SPARSE_RESIDENCY);
                                let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                let sp_res = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_SPARSE_FETCH,
                                    &[t_sparse, sp_res, img, coord],
                                );
                                let st = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[self.t_u32, st, sp_res, 0],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[res_vec4_ty, res_vec, sp_res, 1],
                                );
                                sparse_status_id = Some(st);
                            } else {
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_FETCH,
                                    &[res_vec4_ty, res_vec, img, coord],
                                );
                            }
                        } else {
                            let lod = if self.is_undef_val(mip_arg, func_values) {
                                self.const_i32_global(0)
                            } else {
                                self.resolve_val_scalar(mip_arg, func_values, Some(self.t_i32))
                                    .0
                            };
                            if is_sparse {
                                self.spv.cap(CAP_SPARSE_RESIDENCY);
                                let t_sparse = self.sparse_res_struct_type(res_vec4_ty);
                                let sp_res = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_SPARSE_FETCH,
                                    &[t_sparse, sp_res, img, coord, IMAGE_OPERAND_LOD, lod],
                                );
                                let st = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[self.t_u32, st, sp_res, 0],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[res_vec4_ty, res_vec, sp_res, 1],
                                );
                                sparse_status_id = Some(st);
                            } else {
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_IMAGE_FETCH,
                                    &[res_vec4_ty, res_vec, img, coord, IMAGE_OPERAND_LOD, lod],
                                );
                            }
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
                    if is_sparse {
                        let st_id = sparse_status_id.unwrap_or_else(|| self.const_u32(0));
                        comps.push(DxilLoweredVal::Scalar {
                            spv_id: st_id,
                            spv_ty: self.t_u32,
                        });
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
                            1 | 10 => 1u32,
                            6 | 2 | 3 | 5 => 2u32,
                            _ => 3u32,
                        };
                        let q_ty = self.vector_type(self.t_u32, q_dims);
                        let sz_id = self.spv.alloc();
                        if is_uav || matches!(shape, 3 | 8 | 10) {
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
                            } else if shape == 10 {
                                dims_out[3] = self.const_i32_global(0);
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
                        raw_kind,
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
                            let is_raw = raw_kind == 11 || struct_stride_bytes == 0;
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                let is_i64_atomic = self.is_int64_llvm_ty(ret_ty);
                let scope = self.const_u32(SCOPE_DEVICE);
                let sem = self.const_u32(0);
                // Spec: OpAtomicCompareExchange operand order is (pointer, scope, equalSem, unequalSem, value, comparator).
                let res_pair: Option<(u32, u32)> = match self.lookup_val(handle_val, func_values) {
                    Some(DxilLoweredVal::BindlessHandle {
                        res_kind: BindlessHeapResKind::StorageImage,
                        ..
                    }) => {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "atomicCompareExchange on bindless storage image requires typed integer image binding",
                        ));
                    }
                    Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: false,
                        index_val_id,
                        non_uniform,
                        raw_kind,
                        struct_stride_bytes,
                        ..
                    }) => {
                        let elem_atom_ty = if is_i64_atomic {
                            self.spv.cap(CAP_INT64_ATOMICS);
                            self.ensure_u64_type()
                        } else {
                            self.t_u32
                        };
                        let buf_var = if is_i64_atomic {
                            self.ensure_bindless_buf_u64_var()
                        } else {
                            self.bindless_buf_var
                        }
                        .ok_or_else(|| {
                            AlError::parse(
                                "shader::dxil",
                                "atomicCompareExchange: missing bindless buffer heap",
                            )
                        })?;
                        let is_raw = raw_kind == 11 || (raw_kind != 12 && struct_stride_bytes == 0);
                        let stride_words = (struct_stride_bytes / 4).max(1);
                        let (c0_u, _) =
                            self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
                        let (c1_u, _) =
                            self.resolve_val_scalar(args[3], func_values, Some(self.t_u32));
                        let elem_idx = if is_i64_atomic {
                            self.buffer_base_elem64_idx(is_raw, stride_words, c0_u, c1_u)
                        } else {
                            self.buffer_base_word_idx(is_raw, stride_words, c0_u, c1_u)
                        };
                        let (h_u, _) =
                            self.resolve_val_scalar(index_val_id, func_values, Some(self.t_u32));
                        let c0 = self.const_u32(0);
                        let ptr_elem = self.ptr_type(SC_STORAGE_BUFFER, elem_atom_ty);
                        let ptr = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_elem, ptr, buf_var, h_u, c0, elem_idx],
                        );
                        if non_uniform {
                            self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                        }
                        let (cmp_v, _) =
                            self.resolve_val_scalar(cmp_val_arg, func_values, Some(elem_atom_ty));
                        let (new_v, _) =
                            self.resolve_val_scalar(new_val_arg, func_values, Some(elem_atom_ty));
                        let out = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ATOMIC_COMPARE_EXCHANGE,
                            &[elem_atom_ty, out, ptr, scope, sem, sem, new_v, cmp_v],
                        );
                        Some((out, elem_atom_ty))
                    }
                    Some(DxilLoweredVal::Handle {
                        class: DxilResClass::Uav,
                        space,
                        reg,
                    }) => {
                        let buf_info = if is_i64_atomic {
                            self.ensure_uav_buf_u64_var(space, reg)
                        } else {
                            self.uav_buf_vars.get(&(space, reg)).copied()
                        };
                        if let Some((buf_var, stride_words, shape)) = buf_info {
                            let elem_atom_ty = if is_i64_atomic {
                                self.spv.cap(CAP_INT64_ATOMICS);
                                self.ensure_u64_type()
                            } else {
                                self.t_u32
                            };
                            let (c0_u, _) =
                                self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
                            let (c1_u, _) =
                                self.resolve_val_scalar(args[3], func_values, Some(self.t_u32));
                            let shape = shape.unwrap_or(11);
                            let elem_idx = if shape == 10 {
                                c0_u
                            } else if is_i64_atomic {
                                self.buffer_base_elem64_idx(shape == 11, stride_words, c0_u, c1_u)
                            } else {
                                self.buffer_base_word_idx(shape == 11, stride_words, c0_u, c1_u)
                            };
                            let c0 = self.const_u32(0);
                            let ptr_elem = self.ptr_type(SC_STORAGE_BUFFER, elem_atom_ty);
                            let ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_elem, ptr, buf_var, c0, elem_idx],
                            );
                            let (cmp_v, _) = self.resolve_val_scalar(
                                cmp_val_arg,
                                func_values,
                                Some(elem_atom_ty),
                            );
                            let (new_v, _) = self.resolve_val_scalar(
                                new_val_arg,
                                func_values,
                                Some(elem_atom_ty),
                            );
                            let out = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ATOMIC_COMPARE_EXCHANGE,
                                &[elem_atom_ty, out, ptr, scope, sem, sem, new_v, cmp_v],
                            );
                            Some((out, elem_atom_ty))
                        } else if let Some(&(img_var, shape, elem_type, _)) =
                            self.uav_img_vars.get(&(space, reg))
                        {
                            let (_, img_comp_ty) = self.elem_comp_ty(elem_type);
                            if self.type_bit_width(img_comp_ty) == 64 {
                                self.spv.cap(CAP_INT64);
                                self.spv.cap(CAP_INT64_ATOMICS);
                            }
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
                    let spv_ty = if is_i64_atomic {
                        self.ensure_i64_type()
                    } else {
                        self.ensure_llvm_ty_to_spv(ret_ty)
                    };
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
                if args.len() < 7 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("atomicBinOp requires 7 args (got {})", args.len()),
                    ));
                }
                let handle_val = args[1];
                let atomic_op = self
                    .resolve_const_u32(args[2], func_values)
                    .ok_or_else(|| {
                        AlError::parse(
                            "shader::dxil",
                            "atomicBinOp requires a constant opcode in args[2]",
                        )
                    })?;
                let spv_atomic = match atomic_op {
                    0 => OP_ATOMIC_I_ADD,
                    1 => OP_ATOMIC_AND,
                    2 => OP_ATOMIC_OR,
                    3 => OP_ATOMIC_XOR,
                    4 => OP_ATOMIC_S_MIN,
                    5 => OP_ATOMIC_S_MAX,
                    6 => OP_ATOMIC_U_MIN,
                    7 => OP_ATOMIC_U_MAX,
                    8 => OP_ATOMIC_EXCHANGE,
                    other => {
                        return Err(AlError::parse(
                            "shader::dxil",
                            format!("atomicBinOp unsupported opcode {other} (expected 0..=8)"),
                        ));
                    }
                };
                let is_i64_atomic = self.is_int64_llvm_ty(ret_ty);
                let scope = self.const_u32(SCOPE_DEVICE);
                let sem = self.const_u32(0);
                let new_val_arg = args[6];
                let res_pair: Option<(u32, u32)>;
                match self.lookup_val(handle_val, func_values) {
                    Some(DxilLoweredVal::BindlessHandle {
                        res_kind: BindlessHeapResKind::StorageImage,
                        ..
                    }) => {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "atomicBinOp on bindless storage image requires typed integer image binding",
                        ));
                    }
                    Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: false,
                        index_val_id,
                        non_uniform,
                        raw_kind,
                        struct_stride_bytes,
                        ..
                    }) => {
                        let buf_var = if is_i64_atomic {
                            self.ensure_bindless_buf_u64_var()
                        } else {
                            self.bindless_buf_var
                        }
                        .ok_or_else(|| {
                            AlError::parse(
                                "shader::dxil",
                                "atomicBinOp: missing bindless buffer heap",
                            )
                        })?;
                        let elem_atom_ty = if is_i64_atomic {
                            self.spv.cap(CAP_INT64_ATOMICS);
                            self.ensure_u64_type()
                        } else {
                            self.t_u32
                        };
                        let is_raw = raw_kind == 11 || (raw_kind != 12 && struct_stride_bytes == 0);
                        let stride_words = (struct_stride_bytes / 4).max(1);
                        let (c0_u, _) =
                            self.resolve_val_scalar(args[3], func_values, Some(self.t_u32));
                        let (c1_u, _) =
                            self.resolve_val_scalar(args[4], func_values, Some(self.t_u32));
                        let elem_idx = if is_i64_atomic {
                            self.buffer_base_elem64_idx(is_raw, stride_words, c0_u, c1_u)
                        } else {
                            self.buffer_base_word_idx(is_raw, stride_words, c0_u, c1_u)
                        };
                        let (h_u, _) =
                            self.resolve_val_scalar(index_val_id, func_values, Some(self.t_u32));
                        let c0 = self.const_u32(0);
                        let ptr_elem = self.ptr_type(SC_STORAGE_BUFFER, elem_atom_ty);
                        let ptr = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_elem, ptr, buf_var, h_u, c0, elem_idx],
                        );
                        if non_uniform {
                            self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                        }
                        let (nv, _) =
                            self.resolve_val_scalar(new_val_arg, func_values, Some(elem_atom_ty));
                        let out = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            spv_atomic,
                            &[elem_atom_ty, out, ptr, scope, sem, nv],
                        );
                        res_pair = Some((out, elem_atom_ty));
                    }
                    Some(DxilLoweredVal::Handle {
                        class: DxilResClass::Uav,
                        space,
                        reg,
                    }) => {
                        let buf_info = if is_i64_atomic {
                            self.ensure_uav_buf_u64_var(space, reg)
                        } else {
                            self.uav_buf_vars.get(&(space, reg)).copied()
                        };
                        if let Some((buf_var, stride_words, shape)) = buf_info {
                            let elem_atom_ty = if is_i64_atomic {
                                self.spv.cap(CAP_INT64_ATOMICS);
                                self.ensure_u64_type()
                            } else {
                                self.t_u32
                            };
                            let (c0_u, _) =
                                self.resolve_val_scalar(args[3], func_values, Some(self.t_u32));
                            let (c1_u, _) =
                                self.resolve_val_scalar(args[4], func_values, Some(self.t_u32));
                            let shape = shape.unwrap_or(11);
                            let elem_idx = if shape == 10 {
                                c0_u
                            } else if is_i64_atomic {
                                self.buffer_base_elem64_idx(shape == 11, stride_words, c0_u, c1_u)
                            } else {
                                self.buffer_base_word_idx(shape == 11, stride_words, c0_u, c1_u)
                            };
                            let c0 = self.const_u32(0);
                            let ptr_elem = self.ptr_type(SC_STORAGE_BUFFER, elem_atom_ty);
                            let ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_elem, ptr, buf_var, c0, elem_idx],
                            );
                            let (nv, _) = self.resolve_val_scalar(
                                new_val_arg,
                                func_values,
                                Some(elem_atom_ty),
                            );
                            let out = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                spv_atomic,
                                &[elem_atom_ty, out, ptr, scope, sem, nv],
                            );
                            res_pair = Some((out, elem_atom_ty));
                        } else if let Some(&(img_var, shape, elem_type, _)) =
                            self.uav_img_vars.get(&(space, reg))
                        {
                            let (_, img_comp_ty) = self.elem_comp_ty(elem_type);
                            if self.type_bit_width(img_comp_ty) == 64 {
                                self.spv.cap(CAP_INT64);
                                self.spv.cap(CAP_INT64_ATOMICS);
                            }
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
                        } else {
                            return Err(AlError::parse(
                                "shader::dxil",
                                format!("atomicBinOp: missing UAV binding space {space} u{reg}"),
                            ));
                        }
                    }
                    _ => {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "atomicBinOp: unresolved UAV handle",
                        ));
                    }
                }
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = if is_i64_atomic {
                        self.ensure_i64_type()
                    } else {
                        self.ensure_llvm_ty_to_spv(ret_ty)
                    };
                    let out = match res_pair {
                        Some((id, id_ty)) => self.bitcast_to(spv_ty, id, id_ty),
                        None if is_i64_atomic => self.const_i64_global(0),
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
            DXOP_SAMPLE_INDEX => {
                if let Some(rid) = res_id {
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let id_u32 = if let Some(var_id) = self.in_sample_id {
                        let loaded = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_LOAD,
                            &[self.t_u32, loaded, var_id],
                        );
                        loaded
                    } else {
                        self.const_u32(0)
                    };
                    let out = self.bitcast_to(spv_ty, id_u32, self.t_u32);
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
            DXOP_EVAL_CENTROID | DXOP_EVAL_SAMPLE_INDEX | DXOP_EVAL_SNAPPED => {
                if self.module.stage != ShaderStage::Fragment {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "dx.op.eval* attribute interpolation intrinsics are only valid in pixel shaders",
                    ));
                }
                let min_args = match opcode {
                    DXOP_EVAL_CENTROID => 4,
                    DXOP_EVAL_SAMPLE_INDEX => 5,
                    DXOP_EVAL_SNAPPED => 6,
                    _ => unreachable!(),
                };
                if args.len() < min_args {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "dx.op.eval* opcode {opcode} requires at least {min_args} args (got {})",
                            args.len()
                        ),
                    ));
                }
                if let Some(rid) = res_id {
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let sig = self.module.inputs.iter().find(|s| s.sig_id == sig_id);
                    let loc = sig.map_or(sig_id.saturating_add(row), |s| {
                        s.start_row.saturating_add(row)
                    });
                    let col_eff = sig.map_or(col, |s| (s.start_col + col).min(3));
                    let out_f32 = if let Some(&var_id) = self.in_loc_vars.get(&loc) {
                        let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                        let col_c = self.const_u32(col_eff);
                        let elem_ptr = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_in_f32, elem_ptr, var_id, col_c],
                        );
                        let res_f = self.spv.alloc();
                        match opcode {
                            DXOP_EVAL_CENTROID => {
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_EXT_INST,
                                    &[
                                        self.t_f32,
                                        res_f,
                                        self.glsl_id,
                                        GLSL_INTERPOLATE_AT_CENTROID,
                                        elem_ptr,
                                    ],
                                );
                            }
                            DXOP_EVAL_SAMPLE_INDEX => {
                                let (sample_i, _) = self.resolve_val_scalar(
                                    args.get(4).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_i32),
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_EXT_INST,
                                    &[
                                        self.t_f32,
                                        res_f,
                                        self.glsl_id,
                                        GLSL_INTERPOLATE_AT_SAMPLE,
                                        elem_ptr,
                                        sample_i,
                                    ],
                                );
                            }
                            DXOP_EVAL_SNAPPED => {
                                let (ox_i, _) = self.resolve_val_scalar(
                                    args.get(4).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_i32),
                                );
                                let (oy_i, _) = self.resolve_val_scalar(
                                    args.get(5).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_i32),
                                );
                                let ox_f = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_CONVERT_S_TO_F,
                                    &[self.t_f32, ox_f, ox_i],
                                );
                                let oy_f = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_CONVERT_S_TO_F,
                                    &[self.t_f32, oy_f, oy_i],
                                );
                                let inv16 = self.const_f32(1.0 / 16.0);
                                let dx = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_F_MUL,
                                    &[self.t_f32, dx, ox_f, inv16],
                                );
                                let dy = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_F_MUL,
                                    &[self.t_f32, dy, oy_f, inv16],
                                );
                                let off_v2 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_COMPOSITE_CONSTRUCT,
                                    &[self.t_v2f32, off_v2, dx, dy],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_EXT_INST,
                                    &[
                                        self.t_f32,
                                        res_f,
                                        self.glsl_id,
                                        GLSL_INTERPOLATE_AT_OFFSET,
                                        elem_ptr,
                                        off_v2,
                                    ],
                                );
                            }
                            _ => unreachable!(),
                        }
                        res_f
                    } else {
                        self.const_f32(0.0)
                    };
                    let out = self.bitcast_to(spv_ty, out_f32, self.t_f32);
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
            DXOP_COVERAGE => {
                if let Some(rid) = res_id {
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let raw = if let Some(vv) = self.in_view_id {
                        let out_id = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_i32, out_id, vv]);
                        out_id
                    } else {
                        self.const_i32_global(0)
                    };
                    let out = self.bitcast_to(spv_ty, raw, self.t_i32);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                            .map_or(self.t_f32, |&ft| self.ensure_llvm_ty_to_spv(ft)),
                        _ => self.t_f32,
                    };
                    let elem_bits = self.type_bit_width(elem_spv_ty);
                    let idx_arg = args.get(2).copied().unwrap_or(0);
                    let off_arg = args.get(3).copied().unwrap_or(0);
                    let (idx, _) = self.resolve_val_scalar(idx_arg, func_values, Some(self.t_u32));
                    let (off, _) = self.resolve_val_scalar(off_arg, func_values, Some(self.t_u32));
                    let target = match self.lookup_val(handle_val, func_values) {
                        Some(DxilLoweredVal::BindlessHandle {
                            is_sampler_heap: false,
                            index_val_id,
                            non_uniform,
                            raw_kind,
                            struct_stride_bytes,
                            ..
                        }) => self.bindless_buf_var.map(|bv| {
                            let is_raw = Self::buffer_uses_byte_address(
                                (raw_kind != 0).then_some(raw_kind),
                                opcode,
                            );
                            let sw = (struct_stride_bytes / 4).max(1);
                            (
                                bv,
                                sw,
                                is_raw,
                                raw_kind == 10,
                                Some((index_val_id, non_uniform)),
                            )
                        }),
                        Some(DxilLoweredVal::Handle { class, space, reg }) => {
                            let info = if class == DxilResClass::Uav {
                                self.uav_buf_vars.get(&(space, reg)).copied()
                            } else {
                                self.srv_buf_vars.get(&(space, reg)).copied()
                            };
                            info.map(|(v, sw, shape)| {
                                (
                                    v,
                                    sw,
                                    Self::buffer_uses_byte_address(shape, opcode),
                                    shape == Some(10),
                                    None,
                                )
                            })
                        }
                        _ => None,
                    };
                    let load_mask = if opcode == DXOP_RAW_BUFFER_LOAD {
                        args.get(4)
                            .and_then(|&a| self.resolve_const_u32(a, func_values))
                            .unwrap_or(0xF)
                            & 0xF
                    } else {
                        0xF
                    };
                    let align_bytes = if opcode == DXOP_RAW_BUFFER_LOAD {
                        args.get(5)
                            .and_then(|&a| self.resolve_const_u32(a, func_values))
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let mut comps = Vec::with_capacity(4);
                    if load_mask == 0 {
                        for _ in 0..4 {
                            let sc = if Some(elem_spv_ty) == self.t_f64 {
                                self.const_f64_global(0)
                            } else if Some(elem_spv_ty) == self.t_i64 {
                                self.const_i64_global(0)
                            } else if Some(elem_spv_ty) == self.t_u64 {
                                self.const_u64_global(0)
                            } else if Some(elem_spv_ty) == self.t_f16 {
                                self.const_f16_global(0)
                            } else if Some(elem_spv_ty) == self.t_i16 {
                                self.const_i16_global(0)
                            } else if Some(elem_spv_ty) == self.t_u16 {
                                self.const_u16_global(0)
                            } else {
                                let cu = self.const_u32(0);
                                self.bitcast_to(elem_spv_ty, cu, self.t_u32)
                            };
                            comps.push(DxilLoweredVal::Scalar {
                                spv_id: sc,
                                spv_ty: elem_spv_ty,
                            });
                        }
                    } else if let Some((buf_var, stride_words, is_raw, is_typed, bindless_idx)) =
                        target
                    {
                        let eff_stride_words = if is_typed && elem_bits == 64 {
                            stride_words.max(2)
                        } else {
                            stride_words
                        };
                        let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                        let c0 = self.const_u32(0);
                        let heap_idx = bindless_idx.map(|(id, nu)| {
                            (
                                self.resolve_val_scalar(id, func_values, Some(self.t_u32)).0,
                                nu,
                            )
                        });
                        if elem_bits == 16 {
                            let u16_ty = self.ensure_u16_type();
                            let c2 = self.const_u32(2);
                            let c3 = self.const_u32(3);
                            let c16 = self.const_u32(16);
                            let known_sub = if is_raw {
                                self.resolve_const_u32(idx_arg, func_values)
                                    .map(|v| v & 3)
                                    .or_else(|| (align_bytes >= 4).then_some(0))
                            } else {
                                self.resolve_const_u32(off_arg, func_values).map(|v| v & 3)
                            };
                            if is_raw {
                                if let Some(sub) = known_sub {
                                    if (sub & 1) != 0 {
                                        return Err(AlError::parse(
                                            "shader::dxil",
                                            format!("16-bit rawBufferLoad requires 2-byte aligned offset (got sub-dword offset {sub})"),
                                        ));
                                    }
                                }
                            }
                            let base_word = known_sub.map(|_| {
                                self.buffer_base_word_idx(is_raw, eff_stride_words, idx, off)
                            });
                            let base_byte = known_sub.is_none().then(|| {
                                self.buffer_byte_offset(is_raw, eff_stride_words, idx, off)
                            });
                            let mut cached_word: Option<(u32, u32)> = None;
                            for c in 0..4u32 {
                                if (load_mask & (1u32 << c)) == 0 {
                                    let z16 = self.const_u16_global(0);
                                    let sc = self.bitcast_to(elem_spv_ty, z16, u16_ty);
                                    comps.push(DxilLoweredVal::Scalar {
                                        spv_id: sc,
                                        spv_ty: elem_spv_ty,
                                    });
                                    continue;
                                }
                                let shifted = if let (Some(sub), Some(bw)) = (known_sub, base_word)
                                {
                                    let comp_sub = sub + c * 2;
                                    let word_delta = comp_sub >> 2;
                                    let raw_u = match cached_word {
                                        Some((d, id)) if d == word_delta => id,
                                        _ => {
                                            let word_idx = if word_delta == 0 {
                                                bw
                                            } else {
                                                let cc = self.const_u32(word_delta);
                                                let wi = self.spv.alloc();
                                                SpvEmitter::inst(
                                                    &mut self.spv.body,
                                                    OP_I_ADD,
                                                    &[self.t_u32, wi, bw, cc],
                                                );
                                                wi
                                            };
                                            let ptr = self.emit_buf_ptr_u32(
                                                ptr_u32, buf_var, heap_idx, c0, word_idx,
                                            );
                                            let v = self.spv.alloc();
                                            SpvEmitter::inst(
                                                &mut self.spv.body,
                                                OP_LOAD,
                                                &[self.t_u32, v, ptr],
                                            );
                                            cached_word = Some((word_delta, v));
                                            v
                                        }
                                    };
                                    if (comp_sub & 2) != 0 {
                                        let sh = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_SHIFT_RIGHT_LOGICAL,
                                            &[self.t_u32, sh, raw_u, c16],
                                        );
                                        sh
                                    } else {
                                        raw_u
                                    }
                                } else {
                                    let bb = base_byte.unwrap();
                                    let comp_byte = if c == 0 {
                                        bb
                                    } else {
                                        let co = self.const_u32(c * 2);
                                        let cb = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_I_ADD,
                                            &[self.t_u32, cb, bb, co],
                                        );
                                        cb
                                    };
                                    let word_idx = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SHIFT_RIGHT_LOGICAL,
                                        &[self.t_u32, word_idx, comp_byte, c2],
                                    );
                                    let ptr = self
                                        .emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, word_idx);
                                    let raw_u = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_LOAD,
                                        &[self.t_u32, raw_u, ptr],
                                    );
                                    let byte_in_w = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_BITWISE_AND,
                                        &[self.t_u32, byte_in_w, comp_byte, c2],
                                    );
                                    let shift_bits = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SHIFT_LEFT_LOGICAL,
                                        &[self.t_u32, shift_bits, byte_in_w, c3],
                                    );
                                    let sh = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SHIFT_RIGHT_LOGICAL,
                                        &[self.t_u32, sh, raw_u, shift_bits],
                                    );
                                    sh
                                };
                                let low16 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_U_CONVERT,
                                    &[u16_ty, low16, shifted],
                                );
                                let sc = self.bitcast_to(elem_spv_ty, low16, u16_ty);
                                comps.push(DxilLoweredVal::Scalar {
                                    spv_id: sc,
                                    spv_ty: elem_spv_ty,
                                });
                            }
                        } else if elem_bits == 64 {
                            let base_word =
                                self.buffer_base_word_idx(is_raw, eff_stride_words, idx, off);
                            let t_u64 = self.ensure_u64_type();
                            let c32 = self.const_u32(32);
                            for c in 0..4u32 {
                                if (load_mask & (1u32 << c)) == 0 {
                                    let z64 = self.const_u64_global(0);
                                    let sc = self.bitcast_to(elem_spv_ty, z64, t_u64);
                                    comps.push(DxilLoweredVal::Scalar {
                                        spv_id: sc,
                                        spv_ty: elem_spv_ty,
                                    });
                                    continue;
                                }
                                let lo_off = self.const_u32(c * 2);
                                let hi_off = self.const_u32(c * 2 + 1);
                                let lo_idx = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_ADD,
                                    &[self.t_u32, lo_idx, base_word, lo_off],
                                );
                                let hi_idx = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_ADD,
                                    &[self.t_u32, hi_idx, base_word, hi_off],
                                );
                                let lo_ptr =
                                    self.emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, lo_idx);
                                let hi_ptr =
                                    self.emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, hi_idx);
                                let lo_u32 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_LOAD,
                                    &[self.t_u32, lo_u32, lo_ptr],
                                );
                                let hi_u32 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_LOAD,
                                    &[self.t_u32, hi_u32, hi_ptr],
                                );
                                let lo64 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_U_CONVERT,
                                    &[t_u64, lo64, lo_u32],
                                );
                                let hi64 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_U_CONVERT,
                                    &[t_u64, hi64, hi_u32],
                                );
                                let hi_sh = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_SHIFT_LEFT_LOGICAL,
                                    &[t_u64, hi_sh, hi64, c32],
                                );
                                let combined = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BITWISE_OR,
                                    &[t_u64, combined, lo64, hi_sh],
                                );
                                let sc = self.bitcast_to(elem_spv_ty, combined, t_u64);
                                comps.push(DxilLoweredVal::Scalar {
                                    spv_id: sc,
                                    spv_ty: elem_spv_ty,
                                });
                            }
                        } else {
                            let base_word =
                                self.buffer_base_word_idx(is_raw, eff_stride_words, idx, off);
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
                                let ptr =
                                    self.emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, word_idx);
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
                    } else {
                        for _ in 0..4 {
                            let sc = if elem_bits == 64 {
                                let z64 = self.const_u64_global(0);
                                let t_u64 = self.ensure_u64_type();
                                self.bitcast_to(elem_spv_ty, z64, t_u64)
                            } else if elem_bits == 16 {
                                let z16 = self.const_u16_global(0);
                                let u16_ty = self.ensure_u16_type();
                                self.bitcast_to(elem_spv_ty, z16, u16_ty)
                            } else {
                                let cu = self.const_u32(0);
                                self.bitcast_to(elem_spv_ty, cu, self.t_u32)
                            };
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
                        raw_kind,
                        struct_stride_bytes,
                        ..
                    }) => self.bindless_buf_var.map(|bv| {
                        let is_raw = Self::buffer_uses_byte_address(
                            (raw_kind != 0).then_some(raw_kind),
                            opcode,
                        );
                        let sw = (struct_stride_bytes / 4).max(1);
                        (
                            bv,
                            sw,
                            is_raw,
                            raw_kind == 10,
                            Some((index_val_id, non_uniform)),
                        )
                    }),
                    Some(DxilLoweredVal::Handle { space, reg, .. }) => self
                        .uav_buf_vars
                        .get(&(space, reg))
                        .copied()
                        .map(|(v, sw, shape)| {
                            (
                                v,
                                sw,
                                Self::buffer_uses_byte_address(shape, opcode),
                                shape == Some(10),
                                None,
                            )
                        }),
                    _ => None,
                };
                if let Some((buf_var, stride_words, is_raw, is_typed, bindless_idx)) = target {
                    let idx_arg = args.get(2).copied().unwrap_or(0);
                    let off_arg = args.get(3).copied().unwrap_or(0);
                    let (idx, _) = self.resolve_val_scalar(idx_arg, func_values, Some(self.t_u32));
                    let (off, _) = self.resolve_val_scalar(off_arg, func_values, Some(self.t_u32));
                    let mask = args
                        .get(8)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0xF)
                        & 0xF;
                    let align_bytes = if opcode == DXOP_RAW_BUFFER_STORE {
                        args.get(9)
                            .and_then(|&a| self.resolve_const_u32(a, func_values))
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    if mask != 0 {
                        let elem_bits = (0..4usize)
                            .filter(|&c| (mask & (1u32 << c)) != 0)
                            .find_map(|c| {
                                let val_id = args.get(4 + c).copied()?;
                                let ty_id = func_values.get(val_id)?.ty;
                                match self.module.types.get(ty_id) {
                                    Some(LlvmType::Half | LlvmType::Integer(16)) => Some(16u32),
                                    Some(LlvmType::Double | LlvmType::Integer(64)) => Some(64u32),
                                    _ => Some(32u32),
                                }
                            })
                            .unwrap_or(32);
                        let eff_stride_words = if is_typed && elem_bits == 64 {
                            stride_words.max(2)
                        } else {
                            stride_words
                        };
                        let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                        let c0 = self.const_u32(0);
                        let heap_idx = bindless_idx.map(|(id, nu)| {
                            (
                                self.resolve_val_scalar(id, func_values, Some(self.t_u32)).0,
                                nu,
                            )
                        });
                        if elem_bits == 16 {
                            let u16_ty = self.ensure_u16_type();
                            let c2 = self.const_u32(2);
                            let c3 = self.const_u32(3);
                            let c16 = self.const_u32(16);
                            let known_sub = if is_raw {
                                self.resolve_const_u32(idx_arg, func_values)
                                    .map(|v| v & 3)
                                    .or_else(|| (align_bytes >= 4).then_some(0))
                            } else {
                                self.resolve_const_u32(off_arg, func_values).map(|v| v & 3)
                            };
                            if is_raw {
                                if let Some(sub) = known_sub {
                                    if (sub & 1) != 0 {
                                        return Err(AlError::parse(
                                            "shader::dxil",
                                            format!("16-bit rawBufferStore requires 2-byte aligned offset (got sub-dword offset {sub})"),
                                        ));
                                    }
                                }
                            }
                            let base_word = known_sub.map(|_| {
                                self.buffer_base_word_idx(is_raw, eff_stride_words, idx, off)
                            });
                            let base_byte = known_sub.is_none().then(|| {
                                self.buffer_byte_offset(is_raw, eff_stride_words, idx, off)
                            });
                            let mut c = 0u32;
                            while c < 4 {
                                if (mask & (1u32 << c)) == 0 {
                                    c += 1;
                                    continue;
                                }
                                let (val_lo16, _) = self.resolve_val_scalar(
                                    args.get(4 + c as usize).copied().unwrap_or(0),
                                    func_values,
                                    Some(u16_ty),
                                );
                                let lo_zext = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_U_CONVERT,
                                    &[self.t_u32, lo_zext, val_lo16],
                                );
                                if let (Some(sub), Some(bw)) = (known_sub, base_word) {
                                    let comp_sub = sub + c * 2;
                                    let word_delta = comp_sub >> 2;
                                    let is_hi = (comp_sub & 2) != 0;
                                    let word_idx = if word_delta == 0 {
                                        bw
                                    } else {
                                        let cc = self.const_u32(word_delta);
                                        let wi = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_I_ADD,
                                            &[self.t_u32, wi, bw, cc],
                                        );
                                        wi
                                    };
                                    let ptr = self
                                        .emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, word_idx);
                                    if !is_hi && c + 1 < 4 && (mask & (1u32 << (c + 1))) != 0 {
                                        // Pack aligned 16-bit pair into a single 32-bit store.
                                        let (val_hi16, _) = self.resolve_val_scalar(
                                            args.get(5 + c as usize).copied().unwrap_or(0),
                                            func_values,
                                            Some(u16_ty),
                                        );
                                        let hi_zext = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_U_CONVERT,
                                            &[self.t_u32, hi_zext, val_hi16],
                                        );
                                        let hi_sh = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_SHIFT_LEFT_LOGICAL,
                                            &[self.t_u32, hi_sh, hi_zext, c16],
                                        );
                                        let packed = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_BITWISE_OR,
                                            &[self.t_u32, packed, lo_zext, hi_sh],
                                        );
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_STORE,
                                            &[ptr, packed],
                                        );
                                        c += 2;
                                        continue;
                                    }
                                    // Unpaired 16-bit store: RMW preserving adjacent half-word.
                                    let clear_mask = if is_hi {
                                        self.const_u32(0x0000_FFFF)
                                    } else {
                                        self.const_u32(0xFFFF_0000)
                                    };
                                    let ins_bits = if is_hi {
                                        let sh = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_SHIFT_LEFT_LOGICAL,
                                            &[self.t_u32, sh, lo_zext, c16],
                                        );
                                        sh
                                    } else {
                                        lo_zext
                                    };
                                    let old_w = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_LOAD,
                                        &[self.t_u32, old_w, ptr],
                                    );
                                    let cleared = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_BITWISE_AND,
                                        &[self.t_u32, cleared, old_w, clear_mask],
                                    );
                                    let merged = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_BITWISE_OR,
                                        &[self.t_u32, merged, cleared, ins_bits],
                                    );
                                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ptr, merged]);
                                } else {
                                    let bb = base_byte.unwrap();
                                    let comp_byte = if c == 0 {
                                        bb
                                    } else {
                                        let co = self.const_u32(c * 2);
                                        let cb = self.spv.alloc();
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_I_ADD,
                                            &[self.t_u32, cb, bb, co],
                                        );
                                        cb
                                    };
                                    let word_idx = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SHIFT_RIGHT_LOGICAL,
                                        &[self.t_u32, word_idx, comp_byte, c2],
                                    );
                                    let ptr = self
                                        .emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, word_idx);
                                    let byte_in_w = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_BITWISE_AND,
                                        &[self.t_u32, byte_in_w, comp_byte, c2],
                                    );
                                    let is_hi = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_I_NOT_EQUAL,
                                        &[self.t_bool, is_hi, byte_in_w, c0],
                                    );
                                    let m_hi = self.const_u32(0x0000_FFFF);
                                    let m_lo = self.const_u32(0xFFFF_0000);
                                    let clear_mask = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SELECT,
                                        &[self.t_u32, clear_mask, is_hi, m_hi, m_lo],
                                    );
                                    let shift_bits = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SHIFT_LEFT_LOGICAL,
                                        &[self.t_u32, shift_bits, byte_in_w, c3],
                                    );
                                    let ins_bits = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SHIFT_LEFT_LOGICAL,
                                        &[self.t_u32, ins_bits, lo_zext, shift_bits],
                                    );
                                    let old_w = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_LOAD,
                                        &[self.t_u32, old_w, ptr],
                                    );
                                    let cleared = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_BITWISE_AND,
                                        &[self.t_u32, cleared, old_w, clear_mask],
                                    );
                                    let merged = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_BITWISE_OR,
                                        &[self.t_u32, merged, cleared, ins_bits],
                                    );
                                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ptr, merged]);
                                }
                                c += 1;
                            }
                        } else if elem_bits == 64 {
                            let base_word =
                                self.buffer_base_word_idx(is_raw, eff_stride_words, idx, off);
                            let t_u64 = self.ensure_u64_type();
                            let c32 = self.const_u32(32);
                            for c in 0..4u32 {
                                if (mask & (1u32 << c)) == 0 {
                                    continue;
                                }
                                let (val_u64, _) = self.resolve_val_scalar(
                                    args.get(4 + c as usize).copied().unwrap_or(0),
                                    func_values,
                                    Some(t_u64),
                                );
                                let lo_u32 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_U_CONVERT,
                                    &[self.t_u32, lo_u32, val_u64],
                                );
                                let hi64 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_SHIFT_RIGHT_LOGICAL,
                                    &[t_u64, hi64, val_u64, c32],
                                );
                                let hi_u32 = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_U_CONVERT,
                                    &[self.t_u32, hi_u32, hi64],
                                );
                                let lo_off = self.const_u32(c * 2);
                                let hi_off = self.const_u32(c * 2 + 1);
                                let lo_idx = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_ADD,
                                    &[self.t_u32, lo_idx, base_word, lo_off],
                                );
                                let hi_idx = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_ADD,
                                    &[self.t_u32, hi_idx, base_word, hi_off],
                                );
                                let lo_ptr =
                                    self.emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, lo_idx);
                                let hi_ptr =
                                    self.emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, hi_idx);
                                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[lo_ptr, lo_u32]);
                                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[hi_ptr, hi_u32]);
                            }
                        } else {
                            let base_word =
                                self.buffer_base_word_idx(is_raw, eff_stride_words, idx, off);
                            for c in 0..4u32 {
                                if (mask & (1u32 << c)) == 0 {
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
                                let ptr =
                                    self.emit_buf_ptr_u32(ptr_u32, buf_var, heap_idx, c0, word_idx);
                                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ptr, val_u]);
                            }
                        }
                        self.body_ops += 1;
                    }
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let val_ty = func_values
                        .get(args[1])
                        .map(|v| self.ensure_llvm_ty_to_spv(v.ty))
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
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("waveReadLaneAt requires 3 args (got {})", args.len()),
                    ));
                }
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(args[1], func_values, Some(spv_ty));
                    let (lane, _) = self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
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
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("waveReadLaneFirst requires 2 args (got {})", args.len()),
                    ));
                }
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(args[1], func_values, Some(spv_ty));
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let is_float = self.is_float_scalar_ty(spv_ty)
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
                            } else if Some(spv_ty) == self.t_i64 {
                                self.ensure_u64_type()
                            } else if Some(spv_ty) == self.t_i16 {
                                self.ensure_u16_type()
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
                            } else if Some(spv_ty) == self.t_i64 {
                                self.ensure_u64_type()
                            } else if Some(spv_ty) == self.t_i16 {
                                self.ensure_u16_type()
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
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("waveActiveBit requires 3 args (got {})", args.len()),
                    ));
                }
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(args[1], func_values, Some(spv_ty));
                    let bit_op = self.resolve_const_u32(args[2], func_values).unwrap_or(0);
                    let spv_op = match bit_op {
                        0 => OP_GROUP_NON_UNIFORM_BITWISE_AND,
                        1 => OP_GROUP_NON_UNIFORM_BITWISE_OR,
                        2 => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                        _ => {
                            return Err(AlError::parse(
                                "shader::dxil",
                                format!("unsupported waveActiveBit op kind {bit_op}"),
                            ));
                        }
                    };
                    // OpGroupNonUniformBitwise* requires an integer result/value type.
                    let (emit_ty, emit_expr) =
                        if spv_ty == self.t_bool || self.is_float_scalar_ty(spv_ty) {
                            (self.t_u32, self.bitcast_to(self.t_u32, expr, spv_ty))
                        } else {
                            (spv_ty, expr)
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
            DXOP_WAVE_PREFIX_OP => {
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let (expr, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(spv_ty),
                    );
                    let op_kind = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    let is_float = self.is_float_scalar_ty(spv_ty)
                        || spv_ty == self.t_v2f32
                        || spv_ty == self.t_v3f32
                        || spv_ty == self.t_v4f32;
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("quadReadLaneAt requires 3 args (got {})", args.len()),
                    ));
                }
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_QUAD);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let (val, _) = self.resolve_val_scalar(args[1], func_values, Some(spv_ty));
                    let (quad_lane, _) =
                        self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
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
            DXOP_CHECK_ACCESS_FULLY_MAPPED => {
                if args.len() < 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "checkAccessFullyMapped requires 2 args (got {})",
                            args.len()
                        ),
                    ));
                }
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_SPARSE_RESIDENCY);
                    let (status, _) =
                        self.resolve_val_scalar(args[1], func_values, Some(self.t_u32));
                    let out_b = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_IMAGE_SPARSE_TEXELS_RESIDENT,
                        &[self.t_bool, out_b, status],
                    );
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, out_b, self.t_bool);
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
            DXOP_IS_HELPER_LANE => {
                if let Some(rid) = res_id {
                    let out_b = if self.module.stage == ShaderStage::Fragment {
                        self.spv.cap(CAP_DEMOTE_TO_HELPER_INVOCATION);
                        self.spv.ext("SPV_EXT_demote_to_helper_invocation");
                        let id = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_IS_HELPER_INVOCATION_EXT,
                            &[self.t_bool, id],
                        );
                        id
                    } else {
                        let id = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_CONSTANT_FALSE,
                            &[self.t_bool, id],
                        );
                        id
                    };
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, out_b, self.t_bool);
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
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("quadOp requires 3 args (got {})", args.len()),
                    ));
                }
                // DXIL QuadOp dir: 0=ReadAcrossX (Horizontal), 1=ReadAcrossY (Vertical), 2=ReadAcrossDiagonal.
                let dir_val = self
                    .resolve_const_u32(args[2], func_values)
                    .ok_or_else(|| {
                        AlError::parse(
                            "shader::dxil",
                            "dx.op.quadOp direction must be a constant integer in 0..=2",
                        )
                    })?;
                if dir_val > 2 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("invalid dx.op.quadOp direction {dir_val} (expected 0..=2)"),
                    ));
                }
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_QUAD);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let (val, _) = self.resolve_val_scalar(args[1], func_values, Some(spv_ty));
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
            DXOP_QUAD_VOTE => {
                // SM 6.7 dx.op.quadVote(op=222, i1 cond, i8 kind): 0 = QuadAny, 1 = QuadAll.
                // Lowered via core SPIR-V 1.3 GroupNonUniformQuadSwap (horizontal + vertical)
                // so SPV_KHR_quad_control is not required.
                if let Some(rid) = res_id {
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_QUAD);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let (cond, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_bool),
                    );
                    let op_kind = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    if op_kind > 1 {
                        return Err(AlError::parse(
                            "shader::dxil",
                            format!("invalid dx.op.quadVote op kind {op_kind} (expected 0 or 1)"),
                        ));
                    }
                    let combine_op = if op_kind == 1 {
                        OP_LOGICAL_AND
                    } else {
                        OP_LOGICAL_OR
                    };
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let dir_h = self.const_u32(0);
                    let dir_v = self.const_u32(1);
                    let swap_h = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[self.t_bool, swap_h, scope, cond, dir_h],
                    );
                    let pair = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        combine_op,
                        &[self.t_bool, pair, cond, swap_h],
                    );
                    let swap_v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[self.t_bool, swap_v, scope, pair, dir_v],
                    );
                    let quad_res = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        combine_op,
                        &[self.t_bool, quad_res, pair, swap_v],
                    );
                    let out = self.bitcast_to(spv_ty, quad_res, self.t_bool);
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
                // DXIL BarrierMode bits (DxilConstants.h):
                // 0x1 = SyncThreadGroup, 0x2 = UAVFenceGlobal, 0x4 = UAVFenceThreadGroup, 0x8 = TGSMFence.
                let mode = args
                    .get(1)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0);
                if mode == 0 {
                    let scope = self.const_u32(SCOPE_WORKGROUP);
                    let sem = self.const_u32(SEMANTICS_ACQUIRE_RELEASE_WORKGROUP);
                    SpvEmitter::inst(&mut self.spv.body, OP_CONTROL_BARRIER, &[scope, scope, sem]);
                } else {
                    let sync_group = (mode & 0x1) != 0;
                    let uav_global = (mode & 0x2) != 0;
                    let uav_group = (mode & 0x4) != 0;
                    let tgsm_fence = (mode & 0x8) != 0;
                    let mut sem_bits = 0u32;
                    if tgsm_fence {
                        sem_bits |= SEMANTICS_WORKGROUP_MEMORY;
                    }
                    if uav_global || uav_group {
                        sem_bits |= SEMANTICS_UNIFORM_MEMORY | SEMANTICS_IMAGE_MEMORY;
                    }
                    if sem_bits != 0 {
                        sem_bits |= SEMANTICS_ACQUIRE_RELEASE;
                    }
                    let mem_scope = self.const_u32(if uav_global {
                        SCOPE_DEVICE
                    } else {
                        SCOPE_WORKGROUP
                    });
                    let sem = self.const_u32(sem_bits);
                    if sync_group {
                        let exec_scope = self.const_u32(SCOPE_WORKGROUP);
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_CONTROL_BARRIER,
                            &[exec_scope, mem_scope, sem],
                        );
                    } else if sem_bits != 0 {
                        SpvEmitter::inst(&mut self.spv.body, OP_MEMORY_BARRIER, &[mem_scope, sem]);
                    }
                }
                self.body_ops += 1;
            }
            DXOP_DOMAIN_LOCATION => {
                if let Some(rid) = res_id {
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let comp = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(2);
                    let val = if let Some(v_tc) = self.in_tess_coord {
                        let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                        let ci = self.const_u32(comp);
                        let ep = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_in_f32, ep, v_tc, ci],
                        );
                        let f = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, ep]);
                        self.bitcast_to(spv_ty, f, self.t_f32)
                    } else {
                        let z = self.const_f32_global(0);
                        self.bitcast_to(spv_ty, z, self.t_f32)
                    };
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                    self.body_ops += 1;
                }
            }
            DXOP_OUTPUT_CONTROL_POINT_ID | DXOP_GS_INSTANCE_ID => {
                if let Some(rid) = res_id {
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let val = if let Some(v_inv) = self.in_invocation_id {
                        let u = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, v_inv]);
                        self.bitcast_to(spv_ty, u, self.t_u32)
                    } else {
                        let z = self.const_u32(0);
                        self.bitcast_to(spv_ty, z, self.t_u32)
                    };
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                    self.body_ops += 1;
                }
            }
            DXOP_PRIMITIVE_ID => {
                if let Some(rid) = res_id {
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let val = if let Some(v_pid) = self.in_prim_id.or(self.in_primitive_id) {
                        let u = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, u, v_pid]);
                        self.bitcast_to(spv_ty, u, self.t_u32)
                    } else {
                        self.const_u32(0)
                    };
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                    self.body_ops += 1;
                }
            }
            DXOP_LOAD_OUTPUT_CONTROL_POINT => {
                if let Some(rid) = res_id {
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
                    let cp_raw = self
                        .resolve_val_scalar(
                            args.get(4).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        )
                        .0;
                    let max_cp = self.const_u32(if self.module.stage == ShaderStage::Hull {
                        self.out_cp_arr_len.saturating_sub(1)
                    } else {
                        self.in_cp_arr_len.saturating_sub(1)
                    });
                    let cp_idx = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_EXT_INST,
                        &[self.t_u32, cp_idx, self.glsl_id, GLSL_U_MIN, cp_raw, max_cp],
                    );
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let sig = if self.module.stage == ShaderStage::Hull {
                        self.module.outputs.iter().find(|s| s.sig_id == sig_id)
                    } else {
                        self.module.inputs.iter().find(|s| s.sig_id == sig_id)
                    };
                    let is_pos = sig.is_some_and(|s| {
                        s.sys_val_kind == 1 || s.semantic_name.eq_ignore_ascii_case("SV_POSITION")
                    });
                    let loc = sig.map_or(sig_id, |s| s.start_row.saturating_add(row));
                    let col_eff = sig.map_or(col, |s| (s.start_col + col).min(3));
                    let col_c = self.const_u32(col_eff);
                    let val = if self.module.stage == ShaderStage::Hull {
                        let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
                        if is_pos {
                            if let Some(pos_var) = self.hs_out_pos_arr_var {
                                let c0 = self.const_u32(0);
                                let ep = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_out_f32, ep, pos_var, cp_idx, c0, col_c],
                                );
                                let f = self.spv.alloc();
                                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, ep]);
                                self.bitcast_to(spv_ty, f, self.t_f32)
                            } else {
                                let z = self.const_f32_global(0);
                                self.bitcast_to(spv_ty, z, self.t_f32)
                            }
                        } else if let Some(&ov) = self.out_loc_vars.get(&loc) {
                            let ep = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_out_f32, ep, ov, cp_idx, col_c],
                            );
                            let f = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, ep]);
                            self.bitcast_to(spv_ty, f, self.t_f32)
                        } else {
                            let z = self.const_f32_global(0);
                            self.bitcast_to(spv_ty, z, self.t_f32)
                        }
                    } else {
                        let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                        if is_pos {
                            if let Some(pos_var) = self.in_pos_var {
                                let c0 = self.const_u32(0);
                                let ep = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_in_f32, ep, pos_var, cp_idx, c0, col_c],
                                );
                                let f = self.spv.alloc();
                                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, ep]);
                                self.bitcast_to(spv_ty, f, self.t_f32)
                            } else {
                                let z = self.const_f32_global(0);
                                self.bitcast_to(spv_ty, z, self.t_f32)
                            }
                        } else if let Some(&iv) = self.in_loc_vars.get(&loc) {
                            let ep = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_in_f32, ep, iv, cp_idx, col_c],
                            );
                            let f = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, ep]);
                            self.bitcast_to(spv_ty, f, self.t_f32)
                        } else {
                            let z = self.const_f32_global(0);
                            self.bitcast_to(spv_ty, z, self.t_f32)
                        }
                    };
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                    self.body_ops += 1;
                }
            }
            DXOP_LOAD_PATCH_CONSTANT => {
                if let Some(rid) = res_id {
                    let sig_id = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    let row_const = args
                        .get(2)
                        .and_then(|&a| self.resolve_const_u32(a, func_values));
                    let col = args
                        .get(3)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(3);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let sig = self.module.prim_outputs.iter().find(|s| s.sig_id == sig_id);
                    let is_outer = sig.is_some_and(|s| {
                        s.sys_val_kind == 13
                            || s.semantic_name.eq_ignore_ascii_case("SV_TESSFACTOR")
                    });
                    let is_inner = sig.is_some_and(|s| {
                        s.sys_val_kind == 14
                            || s.semantic_name.eq_ignore_ascii_case("SV_INSIDETESSFACTOR")
                    });
                    let is_hs = self.module.stage == ShaderStage::Hull;
                    let sc_patch = if is_hs { SC_OUTPUT } else { SC_INPUT };
                    let ptr_f32 = self.ptr_type(sc_patch, self.t_f32);
                    let val = if is_outer {
                        if let Some(v_o) = self.tess_level_outer_var {
                            let ci = match row_const {
                                Some(r) => self.const_u32(r.min(3)),
                                None => {
                                    let (row_u, _) = self.resolve_val_scalar(
                                        args.get(2).copied().unwrap_or(0),
                                        func_values,
                                        Some(self.t_u32),
                                    );
                                    let c3 = self.const_u32(3);
                                    let clamped = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_EXT_INST,
                                        &[self.t_u32, clamped, self.glsl_id, GLSL_U_MIN, row_u, c3],
                                    );
                                    clamped
                                }
                            };
                            let ep = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_f32, ep, v_o, ci],
                            );
                            let f = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, ep]);
                            self.bitcast_to(spv_ty, f, self.t_f32)
                        } else {
                            let z = self.const_f32_global(0);
                            self.bitcast_to(spv_ty, z, self.t_f32)
                        }
                    } else if is_inner {
                        if let Some(v_i) = self.tess_level_inner_var {
                            let ci = match row_const {
                                Some(r) => self.const_u32(r.min(1)),
                                None => {
                                    let (row_u, _) = self.resolve_val_scalar(
                                        args.get(2).copied().unwrap_or(0),
                                        func_values,
                                        Some(self.t_u32),
                                    );
                                    let c1 = self.const_u32(1);
                                    let clamped = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_EXT_INST,
                                        &[self.t_u32, clamped, self.glsl_id, GLSL_U_MIN, row_u, c1],
                                    );
                                    clamped
                                }
                            };
                            let ep = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_f32, ep, v_i, ci],
                            );
                            let f = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, ep]);
                            self.bitcast_to(spv_ty, f, self.t_f32)
                        } else {
                            let z = self.const_f32_global(0);
                            self.bitcast_to(spv_ty, z, self.t_f32)
                        }
                    } else {
                        let base_row = sig.map_or(sig_id, |s| s.start_row);
                        let row_count = sig.map_or(1, |s| s.rows.max(1));
                        let col_eff = sig.map_or(col, |s| (s.start_col + col).min(3));
                        let ci = self.const_u32(col_eff);
                        if row_const.is_none() && row_count > 1 {
                            let (row_u, _) = self.resolve_val_scalar(
                                args.get(2).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            );
                            let mut acc = self.const_f32_global(0);
                            for r in 0..row_count {
                                let pv_opt = if is_hs {
                                    self.hs_out_patch_vars
                                        .get(&base_row.saturating_add(r))
                                        .copied()
                                } else {
                                    self.ds_in_patch_vars
                                        .get(&base_row.saturating_add(r))
                                        .copied()
                                };
                                if let Some(pv) = pv_opt {
                                    let ep = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_ACCESS_CHAIN,
                                        &[ptr_f32, ep, pv, ci],
                                    );
                                    let f = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_LOAD,
                                        &[self.t_f32, f, ep],
                                    );
                                    let rc = self.const_u32(r);
                                    let eq = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_I_EQUAL,
                                        &[self.t_bool, eq, row_u, rc],
                                    );
                                    let sel = self.spv.alloc();
                                    SpvEmitter::inst(
                                        &mut self.spv.body,
                                        OP_SELECT,
                                        &[self.t_f32, sel, eq, f, acc],
                                    );
                                    acc = sel;
                                }
                            }
                            self.bitcast_to(spv_ty, acc, self.t_f32)
                        } else {
                            let loc = base_row.saturating_add(row_const.unwrap_or(0));
                            let pv_opt = if is_hs {
                                self.hs_out_patch_vars.get(&loc).copied()
                            } else {
                                self.ds_in_patch_vars.get(&loc).copied()
                            };
                            if let Some(pv) = pv_opt {
                                let ep = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_f32, ep, pv, ci],
                                );
                                let f = self.spv.alloc();
                                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_f32, f, ep]);
                                self.bitcast_to(spv_ty, f, self.t_f32)
                            } else {
                                let z = self.const_f32_global(0);
                                self.bitcast_to(spv_ty, z, self.t_f32)
                            }
                        }
                    };
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: val,
                            spv_ty,
                        },
                    );
                    self.body_ops += 1;
                }
            }
            DXOP_STORE_PATCH_CONSTANT => {
                let sig_id = args
                    .get(1)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0);
                let row_const = args
                    .get(2)
                    .and_then(|&a| self.resolve_const_u32(a, func_values));
                let col = args
                    .get(3)
                    .and_then(|&a| self.resolve_const_u32(a, func_values))
                    .unwrap_or(0)
                    .min(3);
                let val_arg = args.get(4).copied().unwrap_or(0);
                let (v_f, _) = self.resolve_val_scalar(val_arg, func_values, Some(self.t_f32));
                let sig = self.module.prim_outputs.iter().find(|s| s.sig_id == sig_id);
                let is_outer = sig.is_some_and(|s| {
                    s.sys_val_kind == 13 || s.semantic_name.eq_ignore_ascii_case("SV_TESSFACTOR")
                });
                let is_inner = sig.is_some_and(|s| {
                    s.sys_val_kind == 14
                        || s.semantic_name.eq_ignore_ascii_case("SV_INSIDETESSFACTOR")
                });
                let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
                if is_outer {
                    if let Some(v_o) = self.tess_level_outer_var {
                        let ci = match row_const {
                            Some(r) => self.const_u32(r.min(3)),
                            None => {
                                let (row_u, _) = self.resolve_val_scalar(
                                    args.get(2).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_u32),
                                );
                                let c3 = self.const_u32(3);
                                let clamped = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_EXT_INST,
                                    &[self.t_u32, clamped, self.glsl_id, GLSL_U_MIN, row_u, c3],
                                );
                                clamped
                            }
                        };
                        let ep = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_out_f32, ep, v_o, ci],
                        );
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ep, v_f]);
                    }
                } else if is_inner {
                    if let Some(v_i) = self.tess_level_inner_var {
                        let ci = match row_const {
                            Some(r) => self.const_u32(r.min(1)),
                            None => {
                                let (row_u, _) = self.resolve_val_scalar(
                                    args.get(2).copied().unwrap_or(0),
                                    func_values,
                                    Some(self.t_u32),
                                );
                                let c1 = self.const_u32(1);
                                let clamped = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_EXT_INST,
                                    &[self.t_u32, clamped, self.glsl_id, GLSL_U_MIN, row_u, c1],
                                );
                                clamped
                            }
                        };
                        let ep = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_out_f32, ep, v_i, ci],
                        );
                        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ep, v_f]);
                    }
                } else {
                    let base_row = sig.map_or(sig_id, |s| s.start_row);
                    let row_count = sig.map_or(1, |s| s.rows.max(1));
                    let col_eff = sig.map_or(col, |s| (s.start_col + col).min(3));
                    let ci = self.const_u32(col_eff);
                    if row_const.is_none() && row_count > 1 {
                        let (row_u, _) = self.resolve_val_scalar(
                            args.get(2).copied().unwrap_or(0),
                            func_values,
                            Some(self.t_u32),
                        );
                        for r in 0..row_count {
                            if let Some(&pv) =
                                self.hs_out_patch_vars.get(&base_row.saturating_add(r))
                            {
                                let rc = self.const_u32(r);
                                let eq = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_I_EQUAL,
                                    &[self.t_bool, eq, row_u, rc],
                                );
                                let then_lbl = self.spv.alloc();
                                let merge_lbl = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_SELECTION_MERGE,
                                    &[merge_lbl, 0],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BRANCH_CONDITIONAL,
                                    &[eq, then_lbl, merge_lbl],
                                );
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[then_lbl]);
                                let ep = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_out_f32, ep, pv, ci],
                                );
                                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ep, v_f]);
                                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[merge_lbl]);
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[merge_lbl]);
                            }
                        }
                    } else {
                        let loc = base_row.saturating_add(row_const.unwrap_or(0));
                        if let Some(&pv) = self.hs_out_patch_vars.get(&loc) {
                            let ep = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_out_f32, ep, pv, ci],
                            );
                            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ep, v_f]);
                        }
                    }
                }
                self.body_ops += 1;
            }
            DXOP_EMIT_STREAM => {
                if self.module.stage == ShaderStage::Geometry {
                    let stream_id = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(3);
                    self.flush_output_shadows();
                    if self.gs_use_streams {
                        let stream_c = self.const_u32(stream_id);
                        SpvEmitter::inst(&mut self.spv.body, OP_EMIT_STREAM_VERTEX, &[stream_c]);
                    } else {
                        SpvEmitter::inst(&mut self.spv.body, OP_EMIT_VERTEX, &[]);
                    }
                    self.body_ops += 1;
                }
            }
            DXOP_CUT_STREAM => {
                if self.module.stage == ShaderStage::Geometry {
                    let stream_id = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(3);
                    if self.gs_use_streams {
                        let stream_c = self.const_u32(stream_id);
                        SpvEmitter::inst(&mut self.spv.body, OP_END_STREAM_PRIMITIVE, &[stream_c]);
                    } else {
                        SpvEmitter::inst(&mut self.spv.body, OP_END_PRIMITIVE, &[]);
                    }
                    self.body_ops += 1;
                }
            }
            DXOP_EMIT_THEN_CUT_STREAM => {
                if self.module.stage == ShaderStage::Geometry {
                    let stream_id = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0)
                        .min(3);
                    self.flush_output_shadows();
                    if self.gs_use_streams {
                        let stream_c = self.const_u32(stream_id);
                        SpvEmitter::inst(&mut self.spv.body, OP_EMIT_STREAM_VERTEX, &[stream_c]);
                        SpvEmitter::inst(&mut self.spv.body, OP_END_STREAM_PRIMITIVE, &[stream_c]);
                    } else {
                        SpvEmitter::inst(&mut self.spv.body, OP_EMIT_VERTEX, &[]);
                        SpvEmitter::inst(&mut self.spv.body, OP_END_PRIMITIVE, &[]);
                    }
                    self.body_ops += 1;
                }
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
                if self.uses_demote_for_discard {
                    self.spv.cap(CAP_DEMOTE_TO_HELPER_INVOCATION);
                    self.spv.ext("SPV_EXT_demote_to_helper_invocation");
                    SpvEmitter::inst(&mut self.spv.body, OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[cont_lbl]);
                } else {
                    SpvEmitter::inst(&mut self.spv.body, OP_KILL, &[]);
                }
                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[cont_lbl]);
                self.body_ops += 1;
            }
            DXOP_TEXTURE_STORE => {
                let handle_val = args.get(1).copied().unwrap_or(0);
                match self.lookup_val(handle_val, func_values) {
                    Some(DxilLoweredVal::Handle { space, reg, .. }) => {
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
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_WRITE,
                                &[img, coord, texel],
                            );
                            self.body_ops += 1;
                        }
                    }
                    Some(DxilLoweredVal::BindlessHandle {
                        is_sampler_heap: false,
                        index_val_id,
                        non_uniform,
                        ..
                    }) => {
                        if let Some(heap_var) = self.bindless_storage_img_var {
                            let t_simg = self.get_image_type(9, 2, true, 1);
                            let (idx_u, _) = self.resolve_val_scalar(
                                index_val_id,
                                func_values,
                                Some(self.t_u32),
                            );
                            let ptr_ty = self.ptr_type(SC_UNIFORM_CONSTANT, t_simg);
                            let ptr = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ptr, heap_var, idx_u],
                            );
                            let img = self.spv.alloc();
                            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[t_simg, img, ptr]);
                            if non_uniform {
                                self.spv.dec(ptr, DEC_NON_UNIFORM, &[]);
                                self.spv.dec(img, DEC_NON_UNIFORM, &[]);
                            }
                            let coord = self.build_tex_coord_int(
                                2,
                                args.get(2..).unwrap_or(&[]),
                                None,
                                func_values,
                            );
                            let vec4_ty = self.vector_type(self.t_f32, 4);
                            let mut ch = [0u32; 4];
                            for (i, slot) in ch.iter_mut().enumerate() {
                                *slot = self
                                    .resolve_val_scalar(
                                        args.get(5 + i).copied().unwrap_or(0),
                                        func_values,
                                        Some(self.t_f32),
                                    )
                                    .0;
                            }
                            let texel = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_COMPOSITE_CONSTRUCT,
                                &[vec4_ty, texel, ch[0], ch[1], ch[2], ch[3]],
                            );
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_IMAGE_WRITE,
                                &[img, coord, texel],
                            );
                            self.body_ops += 1;
                        }
                    }
                    _ => {}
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                if !matches!(
                    self.module.stage,
                    ShaderStage::Intersection | ShaderStage::AnyHit | ShaderStage::ClosestHit
                ) {
                    let op_name = if opcode == DXOP_OBJECT_TO_WORLD {
                        "objectToWorld"
                    } else {
                        "worldToObject"
                    };
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("{op_name} is invalid in stage {:?}", self.module.stage),
                    ));
                }
                if args.len() < 3 {
                    let op_name = if opcode == DXOP_OBJECT_TO_WORLD {
                        "objectToWorld"
                    } else {
                        "worldToObject"
                    };
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("{op_name} requires 3 args (got {})", args.len()),
                    ));
                }
                if let Some(r) = self.resolve_const_u32(args[1], func_values) {
                    if r >= 3 {
                        return Err(AlError::parse(
                            "shader::dxil",
                            format!("object/world matrix row {r} out of range (expected 0..3)"),
                        ));
                    }
                }
                if let Some(c) = self.resolve_const_u32(args[2], func_values) {
                    if c >= 4 {
                        return Err(AlError::parse(
                            "shader::dxil",
                            format!("object/world matrix col {c} out of range (expected 0..4)"),
                        ));
                    }
                }
                if let Some(rid) = res_id {
                    let (row_id, _) =
                        self.resolve_val_scalar(args[1], func_values, Some(self.t_u32));
                    let (col_id, _) =
                        self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
            DXOP_PRIMITIVE_INDEX | DXOP_RAY_FLAGS | DXOP_HIT_KIND | DXOP_INSTANCE_ID
            | DXOP_INSTANCE_INDEX | DXOP_GEOMETRY_INDEX => {
                if let Some(rid) = res_id {
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let var_opt = match opcode {
                        DXOP_PRIMITIVE_INDEX => self.in_primitive_id,
                        DXOP_RAY_FLAGS => self.in_ray_flags,
                        DXOP_HIT_KIND => self.in_hit_kind,
                        DXOP_INSTANCE_ID => self.in_instance_id_custom,
                        DXOP_INSTANCE_INDEX => self.in_rt_instance_index,
                        _ => self.in_geometry_index,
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
            DXOP_IGNORE_HIT => {
                if self.module.stage != ShaderStage::AnyHit {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("ignoreHit is invalid in stage {:?}", self.module.stage),
                    ));
                }
                SpvEmitter::inst(&mut self.spv.body, OP_IGNORE_INTERSECTION_KHR, &[]);
                self.body_ops += 1;
                self.block_terminated = true;
            }
            DXOP_ACCEPT_HIT_AND_END_SEARCH => {
                if self.module.stage != ShaderStage::AnyHit {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "acceptHitAndEndSearch is invalid in stage {:?}",
                            self.module.stage
                        ),
                    ));
                }
                SpvEmitter::inst(&mut self.spv.body, OP_TERMINATE_RAY_KHR, &[]);
                self.body_ops += 1;
                self.block_terminated = true;
            }
            DXOP_CALL_SHADER => {
                if !matches!(
                    self.module.stage,
                    ShaderStage::RayGeneration
                        | ShaderStage::ClosestHit
                        | ShaderStage::Miss
                        | ShaderStage::Callable
                ) {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("callShader is invalid in stage {:?}", self.module.stage),
                    ));
                }
                if args.len() < 3 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("callShader requires 3 args (got {})", args.len()),
                    ));
                }
                let (sbt_idx, _) = self.resolve_val_scalar(args[1], func_values, Some(self.t_u32));
                let (data_var, _, sc) =
                    self.resolve_ptr_val(args[2], func_values).ok_or_else(|| {
                        AlError::parse(
                            "shader::dxil",
                            "callShader: unresolved callable data pointer",
                        )
                    })?;
                if !matches!(sc, SC_CALLABLE_DATA_KHR | SC_INCOMING_CALLABLE_DATA_KHR) {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("callShader: callable data pointer has invalid storage class {sc}"),
                    ));
                }
                let root_var = self
                    .rt_var_roots
                    .get(&data_var)
                    .copied()
                    .unwrap_or(data_var);
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_EXECUTE_CALLABLE_KHR,
                    &[sbt_idx, root_var],
                );
                self.body_ops += 1;
            }
            DXOP_REPORT_HIT => {
                if self.module.stage != ShaderStage::Intersection {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("reportHit is invalid in stage {:?}", self.module.stage),
                    ));
                }
                if args.len() < 4 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("reportHit requires 4 args (got {})", args.len()),
                    ));
                }
                let (t_hit, _) = self.resolve_val_scalar(args[1], func_values, Some(self.t_f32));
                let (hit_kind, _) = self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
                let (attr_var, attr_spv_ty) = self.out_hit_attr_var.ok_or_else(|| {
                    AlError::parse(
                        "shader::dxil",
                        "reportHit: missing HitAttributeKHR output variable",
                    )
                })?;
                let (src_var, src_elem_ty, _) =
                    self.resolve_ptr_val(args[3], func_values).ok_or_else(|| {
                        AlError::parse("shader::dxil", "reportHit: unresolved attribute pointer")
                    })?;
                if src_elem_ty != attr_spv_ty {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "reportHit: attribute type mismatch (src={src_elem_ty}, dst={attr_spv_ty})"
                        ),
                    ));
                }
                let loaded = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[src_elem_ty, loaded, src_var]);
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[attr_var, loaded]);
                let hit_b = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_REPORT_INTERSECTION_KHR,
                    &[self.t_bool, hit_b, t_hit, hit_kind],
                );
                self.body_ops += 1;
                if let Some(rid) = res_id {
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                if !matches!(
                    self.module.stage,
                    ShaderStage::RayGeneration | ShaderStage::ClosestHit | ShaderStage::Miss
                ) {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("traceRay is invalid in stage {:?}", self.module.stage),
                    ));
                }
                if args.len() < 16 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("traceRay requires 16 args (got {})", args.len()),
                    ));
                }
                let as_arg = args[1];
                let (space, reg) = match self.lookup_val(as_arg, func_values) {
                    Some(DxilLoweredVal::Handle { space, reg, .. }) => (space, reg),
                    _ => {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "traceRay: unresolved acceleration structure handle",
                        ));
                    }
                };
                let t_accel = self.t_accel.ok_or_else(|| {
                    AlError::parse(
                        "shader::dxil",
                        "traceRay: missing acceleration structure type declaration",
                    )
                })?;
                let &as_var = self.accel_vars.get(&(space, reg)).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxil",
                        format!("traceRay: missing AS binding space {space} t{reg}"),
                    )
                })?;
                let as_id = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[t_accel, as_id, as_var]);
                let (ray_flags, _) =
                    self.resolve_val_scalar(args[2], func_values, Some(self.t_u32));
                let (raw_mask, _) = self.resolve_val_scalar(args[3], func_values, Some(self.t_u32));
                let c_ff = self.const_u32(0xFF);
                let cull_mask = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_BITWISE_AND,
                    &[self.t_u32, cull_mask, raw_mask, c_ff],
                );
                let (sbt_off, _) = self.resolve_val_scalar(args[4], func_values, Some(self.t_u32));
                let (sbt_stride, _) =
                    self.resolve_val_scalar(args[5], func_values, Some(self.t_u32));
                let (miss_idx, _) = self.resolve_val_scalar(args[6], func_values, Some(self.t_u32));
                let (ox, _) = self.resolve_val_scalar(args[7], func_values, Some(self.t_f32));
                let (oy, _) = self.resolve_val_scalar(args[8], func_values, Some(self.t_f32));
                let (oz, _) = self.resolve_val_scalar(args[9], func_values, Some(self.t_f32));
                let orig = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.t_v3f32, orig, ox, oy, oz],
                );
                let (tmin, _) = self.resolve_val_scalar(args[10], func_values, Some(self.t_f32));
                let (dx, _) = self.resolve_val_scalar(args[11], func_values, Some(self.t_f32));
                let (dy, _) = self.resolve_val_scalar(args[12], func_values, Some(self.t_f32));
                let (dz, _) = self.resolve_val_scalar(args[13], func_values, Some(self.t_f32));
                let dir = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.t_v3f32, dir, dx, dy, dz],
                );
                let (tmax, _) = self.resolve_val_scalar(args[14], func_values, Some(self.t_f32));
                let (payload_var, _, sc) =
                    self.resolve_ptr_val(args[15], func_values).ok_or_else(|| {
                        AlError::parse("shader::dxil", "traceRay: unresolved payload pointer")
                    })?;
                if !matches!(sc, SC_RAY_PAYLOAD_KHR | SC_INCOMING_RAY_PAYLOAD_KHR) {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("traceRay: payload pointer has invalid storage class {sc}"),
                    ));
                }
                let root_var = self
                    .rt_var_roots
                    .get(&payload_var)
                    .copied()
                    .unwrap_or(payload_var);
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_TRACE_RAY_KHR,
                    &[
                        as_id, ray_flags, cull_mask, sbt_off, sbt_stride, miss_idx, orig, tmin,
                        dir, tmax, root_var,
                    ],
                );
                self.body_ops += 1;
            }
            DXOP_DOT2_ADD_HALF => {
                if let Some(rid) = res_id {
                    let (acc, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_f32),
                    );
                    let (ax, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_f32),
                    );
                    let (ay, _) = self.resolve_val_scalar(
                        args.get(3).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_f32),
                    );
                    let (bx, _) = self.resolve_val_scalar(
                        args.get(4).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_f32),
                    );
                    let (by, _) = self.resolve_val_scalar(
                        args.get(5).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_f32),
                    );
                    let px = self.spv.alloc();
                    let py = self.spv.alloc();
                    let sum1 = self.spv.alloc();
                    let sum2 = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_F_MUL, &[self.t_f32, px, ax, bx]);
                    SpvEmitter::inst(&mut self.spv.body, OP_F_MUL, &[self.t_f32, py, ay, by]);
                    SpvEmitter::inst(&mut self.spv.body, OP_F_ADD, &[self.t_f32, sum1, acc, px]);
                    SpvEmitter::inst(&mut self.spv.body, OP_F_ADD, &[self.t_f32, sum2, sum1, py]);
                    self.body_ops += 4;
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, sum2, self.t_f32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_DOT4_ADD_I8_PACKED | DXOP_DOT4_ADD_U8_PACKED => {
                if let Some(rid) = res_id {
                    let is_signed = opcode == DXOP_DOT4_ADD_I8_PACKED;
                    let lane_ty = if is_signed { self.t_i32 } else { self.t_u32 };
                    let extract_op = if is_signed {
                        OP_BIT_FIELD_S_EXTRACT
                    } else {
                        OP_BIT_FIELD_U_EXTRACT
                    };
                    let (mut cur, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(lane_ty),
                    );
                    let (a_pk, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(lane_ty),
                    );
                    let (b_pk, _) = self.resolve_val_scalar(
                        args.get(3).copied().unwrap_or(0),
                        func_values,
                        Some(lane_ty),
                    );
                    let c8 = self.const_u32(8);
                    for byte_idx in 0u32..4 {
                        let off = self.const_u32(byte_idx * 8);
                        let ak = self.spv.alloc();
                        let bk = self.spv.alloc();
                        let prod = self.spv.alloc();
                        let next_acc = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            extract_op,
                            &[lane_ty, ak, a_pk, off, c8],
                        );
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            extract_op,
                            &[lane_ty, bk, b_pk, off, c8],
                        );
                        SpvEmitter::inst(&mut self.spv.body, OP_I_MUL, &[lane_ty, prod, ak, bk]);
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_I_ADD,
                            &[lane_ty, next_acc, cur, prod],
                        );
                        cur = next_acc;
                        self.body_ops += 4;
                    }
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, cur, lane_ty);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_PACK_4X8 => {
                if let Some(rid) = res_id {
                    let pack_mode = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    let c_ff = self.const_u32(0xFF);
                    let mut packed = self.const_u32(0);
                    for k in 0u32..4 {
                        let raw_arg = args.get(2 + k as usize).copied().unwrap_or(0);
                        let byte_u = match pack_mode {
                            1 => {
                                // PackMode::UClamp [0, 255] (HLSL pack_clamp_u8 takes signed int4)
                                let (vs, _) =
                                    self.resolve_val_scalar(raw_arg, func_values, Some(self.t_i32));
                                let lo = self.const_i32_global(0);
                                let hi = self.const_i32_global(255);
                                let clamped =
                                    self.glsl_ext(self.t_i32, GLSL_S_CLAMP, &[vs, lo, hi]);
                                self.bitcast_to(self.t_u32, clamped, self.t_i32)
                            }
                            2 => {
                                // PackMode::SClamp [-128, 127]
                                let (vs, _) =
                                    self.resolve_val_scalar(raw_arg, func_values, Some(self.t_i32));
                                let lo = self.const_i32_global((-128i32) as u32);
                                let hi = self.const_i32_global(127);
                                let clamped =
                                    self.glsl_ext(self.t_i32, GLSL_S_CLAMP, &[vs, lo, hi]);
                                let as_u = self.bitcast_to(self.t_u32, clamped, self.t_i32);
                                let masked = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BITWISE_AND,
                                    &[self.t_u32, masked, as_u, c_ff],
                                );
                                masked
                            }
                            _ => {
                                // PackMode::Trunc (low 8 bits)
                                let (vu, _) =
                                    self.resolve_val_scalar(raw_arg, func_values, Some(self.t_u32));
                                let masked = self.spv.alloc();
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BITWISE_AND,
                                    &[self.t_u32, masked, vu, c_ff],
                                );
                                masked
                            }
                        };
                        let shifted = if k == 0 {
                            byte_u
                        } else {
                            let sh = self.const_u32(k * 8);
                            let s = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_SHIFT_LEFT_LOGICAL,
                                &[self.t_u32, s, byte_u, sh],
                            );
                            s
                        };
                        packed = if k == 0 {
                            shifted
                        } else {
                            let or_id = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_BITWISE_OR,
                                &[self.t_u32, or_id, packed, shifted],
                            );
                            or_id
                        };
                        self.body_ops += 1;
                    }
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let out = self.bitcast_to(spv_ty, packed, self.t_u32);
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: out,
                            spv_ty,
                        },
                    );
                }
            }
            DXOP_UNPACK_4X8 => {
                if let Some(rid) = res_id {
                    let unpack_mode = args
                        .get(1)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    let is_signed = unpack_mode == 1;
                    let lane_ty = if is_signed { self.t_i32 } else { self.t_u32 };
                    let extract_op = if is_signed {
                        OP_BIT_FIELD_S_EXTRACT
                    } else {
                        OP_BIT_FIELD_U_EXTRACT
                    };
                    let ret_elem_bits = match self.module.types.get(ret_ty) {
                        Some(LlvmType::Struct { fields, .. }) => fields
                            .first()
                            .and_then(|&ft| match self.module.types.get(ft) {
                                Some(LlvmType::Integer(bits)) => Some(*bits),
                                _ => None,
                            })
                            .unwrap_or(32),
                        Some(LlvmType::Vector { elem, .. }) => match self.module.types.get(*elem) {
                            Some(LlvmType::Integer(bits)) => *bits,
                            _ => 32,
                        },
                        _ => 32,
                    };
                    let out_lane_ty = if ret_elem_bits == 16 {
                        let u16_ty = self.ensure_u16_type();
                        if is_signed {
                            self.t_i16.unwrap_or(u16_ty)
                        } else {
                            u16_ty
                        }
                    } else {
                        lane_ty
                    };
                    let (pk, _) = self.resolve_val_scalar(
                        args.get(2).copied().unwrap_or(0),
                        func_values,
                        Some(lane_ty),
                    );
                    let c8 = self.const_u32(8);
                    let mut lanes = Vec::with_capacity(4);
                    for k in 0u32..4 {
                        let off = self.const_u32(k * 8);
                        let lane = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            extract_op,
                            &[lane_ty, lane, pk, off, c8],
                        );
                        let out_lane = if out_lane_ty != lane_ty {
                            let cvt_op = if is_signed {
                                OP_S_CONVERT
                            } else {
                                OP_U_CONVERT
                            };
                            let narrowed = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                cvt_op,
                                &[out_lane_ty, narrowed, lane],
                            );
                            narrowed
                        } else {
                            lane
                        };
                        lanes.push(out_lane);
                        self.body_ops += 1;
                    }
                    if matches!(self.module.types.get(ret_ty), Some(LlvmType::Struct { .. })) {
                        let fields = lanes
                            .into_iter()
                            .map(|spv_id| DxilLoweredVal::Scalar {
                                spv_id,
                                spv_ty: out_lane_ty,
                            })
                            .collect();
                        self.val_map.insert(rid, DxilLoweredVal::Struct(fields));
                    } else {
                        let v4_ty = self.vector_type(out_lane_ty, 4);
                        let vec_id = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[v4_ty, vec_id, lanes[0], lanes[1], lanes[2], lanes[3]],
                        );
                        self.val_map.insert(
                            rid,
                            DxilLoweredVal::Scalar {
                                spv_id: vec_id,
                                spv_ty: v4_ty,
                            },
                        );
                    }
                }
            }
            DXOP_WAVE_MATCH => {
                if let Some(rid) = res_id {
                    // Requires only GroupNonUniform + GroupNonUniformBallot (no vendor extension).
                    // Bitwise comparison guarantees termination even when a lane holds NaN.
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                    let (cmp_val, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_u32),
                    );
                    let ptr_fn_v4u = self.ptr_type(SC_FUNCTION, self.t_v4u32);
                    let res_var = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.func_vars_buf,
                        OP_VARIABLE,
                        &[ptr_fn_v4u, res_var, SC_FUNCTION],
                    );
                    let c0 = self.const_u32(0);
                    let zero_v4 = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[self.t_v4u32, zero_v4, c0, c0, c0, c0],
                    );
                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[res_var, zero_v4]);

                    let header_lbl = self.spv.alloc();
                    let body_lbl = self.spv.alloc();
                    let matched_lbl = self.spv.alloc();
                    let sel_merge_lbl = self.spv.alloc();
                    let cont_lbl = self.spv.alloc();
                    let merge_lbl = self.spv.alloc();
                    let scope = self.const_u32(SCOPE_SUBGROUP);

                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[header_lbl]);
                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[header_lbl]);
                    SpvEmitter::inst(&mut self.spv.body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[body_lbl]);

                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[body_lbl]);
                    let cur = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                        &[self.t_u32, cur, scope, cmp_val],
                    );
                    let eq = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_I_EQUAL,
                        &[self.t_bool, eq, cmp_val, cur],
                    );
                    let bal = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[self.t_v4u32, bal, scope, eq],
                    );
                    SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[sel_merge_lbl, 0]);
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BRANCH_CONDITIONAL,
                        &[eq, matched_lbl, sel_merge_lbl],
                    );

                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[matched_lbl]);
                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[res_var, bal]);
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[merge_lbl]);

                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[sel_merge_lbl]);
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[cont_lbl]);

                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[cont_lbl]);
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[header_lbl]);

                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[merge_lbl]);
                    let res = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_v4u32, res, res_var]);
                    self.body_ops += 1;
                    self.val_map.insert(
                        rid,
                        DxilLoweredVal::Scalar {
                            spv_id: res,
                            spv_ty: self.t_v4u32,
                        },
                    );
                }
            }
            DXOP_WAVE_MULTI_PREFIX_BIT_COUNT => {
                if let Some(rid) = res_id {
                    // Exact branchless lowering for Wave32, Wave64, and Wave128 using
                    // OpGroupNonUniformBallot + mask AND + ExclusiveScan BallotBitCount.
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let (pred, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(self.t_bool),
                    );
                    let mut m_ids = [0u32; 4];
                    for (idx, slot) in m_ids.iter_mut().enumerate() {
                        *slot = self
                            .resolve_val_scalar(
                                args.get(2 + idx).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            )
                            .0;
                    }
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let ballot = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[self.t_v4u32, ballot, scope, pred],
                    );
                    let mask_vec = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[
                            self.t_v4u32,
                            mask_vec,
                            m_ids[0],
                            m_ids[1],
                            m_ids[2],
                            m_ids[3],
                        ],
                    );
                    let masked = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BITWISE_AND,
                        &[self.t_v4u32, masked, ballot, mask_vec],
                    );
                    let cnt = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                        &[self.t_u32, cnt, scope, GROUP_OP_EXCLUSIVE_SCAN, masked],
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
            DXOP_WAVE_MULTI_PREFIX_OP => {
                if let Some(rid) = res_id {
                    // Exact lowering across Wave32 and Wave64 without vendor extensions:
                    // intersect partition mask with active ballot & lanes strictly below
                    // SubgroupLocalInvocationId, then fold via convergent shuffle loop.
                    self.spv.cap(CAP_GROUP_NON_UNIFORM);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_VOTE);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                    self.spv.cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
                    let op_kind = args
                        .get(6)
                        .and_then(|&a| self.resolve_const_u32(a, func_values))
                        .unwrap_or(0);
                    if op_kind > 4 {
                        return Err(AlError::parse(
                            "shader::dxil",
                            format!(
                                "invalid dx.op.waveMultiPrefixOp kind {op_kind} (expected 0..=4)"
                            ),
                        ));
                    }
                    let is_float = self.is_float_scalar_ty(spv_ty);
                    let is_f64 = is_float && Some(spv_ty) == self.t_f64;
                    let is_i64 = !is_float && self.type_bit_width(spv_ty) == 64;
                    let op_ty = if is_f64 && matches!(op_kind, 0 | 4) {
                        self.t_f64.unwrap()
                    } else if is_float && matches!(op_kind, 0 | 4) {
                        self.t_f32
                    } else if is_i64 {
                        self.ensure_u64_type()
                    } else {
                        self.t_u32
                    };
                    let (val, _) = self.resolve_val_scalar(
                        args.get(1).copied().unwrap_or(0),
                        func_values,
                        Some(op_ty),
                    );
                    let mut m_ids = [0u32; 4];
                    for (idx, slot) in m_ids.iter_mut().enumerate() {
                        *slot = self
                            .resolve_val_scalar(
                                args.get(2 + idx).copied().unwrap_or(0),
                                func_values,
                                Some(self.t_u32),
                            )
                            .0;
                    }
                    // Identity element for DXIL::WaveMultiPrefixOpKind (0=Sum, 1=And, 2=Or, 3=Xor, 4=Product).
                    let init_id = if Some(op_ty) == self.t_f64 {
                        match op_kind {
                            4 => self.const_f64_global(1.0f64.to_bits()),
                            _ => self.const_f64_global(0.0f64.to_bits()),
                        }
                    } else if op_ty == self.t_f32 {
                        match op_kind {
                            4 => self.const_f32_global(1.0f32.to_bits()),
                            _ => self.const_f32_global(0.0f32.to_bits()),
                        }
                    } else if Some(op_ty) == self.t_u64 {
                        match op_kind {
                            4 => self.const_u64_global(1),
                            1 => self.const_u64_global(u64::MAX),
                            _ => self.const_u64_global(0),
                        }
                    } else {
                        match op_kind {
                            4 => self.const_u32(1),
                            1 => self.const_u32(u32::MAX),
                            _ => self.const_u32(0),
                        }
                    };
                    let ptr_fn_op = self.ptr_type(SC_FUNCTION, op_ty);
                    let acc_var = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.func_vars_buf,
                        OP_VARIABLE,
                        &[ptr_fn_op, acc_var, SC_FUNCTION],
                    );
                    let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
                    let rem_var = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.func_vars_buf,
                        OP_VARIABLE,
                        &[ptr_fn_u32, rem_var, SC_FUNCTION],
                    );
                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[acc_var, init_id]);

                    let lane_id = if let Some(lid_var) = self.in_subgroup_local_id {
                        let lid = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, lid, lid_var]);
                        lid
                    } else {
                        self.const_u32(0)
                    };
                    let c_true = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_CONSTANT_TRUE,
                        &[self.t_bool, c_true],
                    );
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let active_bal = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[self.t_v4u32, active_bal, scope, c_true],
                    );

                    // Cover word 0 (lanes 0..31) and word 1 (lanes 32..63); on Wave32
                    // active_bal.y is 0 so the second loop exits in 0 iterations.
                    self.emit_wave_multi_prefix_word_loop(
                        0, m_ids[0], active_bal, lane_id, val, op_ty, op_kind, acc_var, rem_var,
                    );
                    self.emit_wave_multi_prefix_word_loop(
                        1, m_ids[1], active_bal, lane_id, val, op_ty, op_kind, acc_var, rem_var,
                    );

                    let raw_res = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[op_ty, raw_res, acc_var]);
                    let out = self.bitcast_to(spv_ty, raw_res, op_ty);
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
            DXOP_SET_MESH_OUTPUT_COUNTS => {
                if self.module.stage != ShaderStage::Mesh {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!(
                            "setMeshOutputCounts is invalid in stage {:?}",
                            self.module.stage
                        ),
                    ));
                }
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
                if self.module.stage != ShaderStage::Mesh {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("emitIndices is invalid in stage {:?}", self.module.stage),
                    ));
                }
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
                if self.module.stage != ShaderStage::Mesh {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("getMeshPayload is invalid in stage {:?}", self.module.stage),
                    ));
                }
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
                if self.module.stage != ShaderStage::Mesh {
                    let op_name = if opcode == DXOP_STORE_PRIMITIVE_OUTPUT {
                        "storePrimitiveOutput"
                    } else {
                        "storeVertexOutput"
                    };
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("{op_name} is invalid in stage {:?}", self.module.stage),
                    ));
                }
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                    let spv_ty = self.ensure_llvm_ty_to_spv(ret_ty);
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
                if self.module.stage != ShaderStage::Amplification {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("dispatchMesh is invalid in stage {:?}", self.module.stage),
                    ));
                }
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
                        (sc == SC_TASK_PAYLOAD_WORKGROUP_EXT)
                            .then(|| self.rt_var_roots.get(&var_id).copied().unwrap_or(var_id))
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
            && sig.is_some_and(|s| {
                s.sys_val_kind == 25 || s.semantic_name.eq_ignore_ascii_case("SV_CULLPRIMITIVE")
            });
        let is_prim_id = is_primitive
            && sig.is_some_and(|s| {
                s.sys_val_kind == 7 || s.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID")
            });
        let is_prim_layer = is_primitive
            && sig.is_some_and(|s| {
                s.sys_val_kind == 4
                    || s.semantic_name
                        .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX")
            });
        let is_prim_vp = is_primitive
            && sig.is_some_and(|s| {
                s.sys_val_kind == 5
                    || s.semantic_name
                        .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX")
            });
        let loc = if is_primitive {
            self.prim_loc_map
                .get(&sig_id)
                .copied()
                .map(|base| base.saturating_add(row))
                .unwrap_or_else(|| {
                    sig.map_or(sig_id.saturating_add(row), |s| {
                        s.start_row.saturating_add(row)
                    })
                })
        } else {
            sig.map_or(sig_id.saturating_add(row), |s| {
                s.start_row.saturating_add(row)
            })
        };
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
        if is_prim_id {
            if let Some(pid_var) = self.out_prim_id_var {
                let (v_u, _) = self.resolve_val_scalar(val_arg, func_values, Some(self.t_u32));
                let ptr_out_u32 = self.ptr_type(SC_OUTPUT, self.t_u32);
                let elem_ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_out_u32, elem_ptr, pid_var, elem_idx],
                );
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_u]);
            }
            return;
        }
        if is_prim_layer {
            if let Some(layer_var) = self.out_prim_layer_var {
                let (v_i, _) = self.resolve_val_scalar(val_arg, func_values, Some(self.t_i32));
                let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                let elem_ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_out_i32, elem_ptr, layer_var, elem_idx],
                );
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_i]);
            }
            return;
        }
        if is_prim_vp {
            if let Some(vp_var) = self.out_prim_viewport_index_var {
                let (v_i, _) = self.resolve_val_scalar(val_arg, func_values, Some(self.t_i32));
                let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                let elem_ptr = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_out_i32, elem_ptr, vp_var, elem_idx],
                );
                SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[elem_ptr, v_i]);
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

    #[allow(clippy::too_many_arguments)]
    fn emit_wave_multi_prefix_word_loop(
        &mut self,
        word_idx: u32,
        mask_word: u32,
        active_bal: u32,
        lane_id: u32,
        val: u32,
        op_ty: u32,
        op_kind: u32,
        acc_var: u32,
        rem_var: u32,
    ) {
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c_all = self.const_u32(u32::MAX);
        let c32 = self.const_u32(32);
        let c64 = self.const_u32(64);
        let word_base = self.const_u32(word_idx * 32);

        let active_word = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_COMPOSITE_EXTRACT,
            &[self.t_u32, active_word, active_bal, word_idx],
        );

        let lt_mask = if word_idx == 0 {
            let in_w0 = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_U_LESS_THAN,
                &[self.t_bool, in_w0, lane_id, c32],
            );
            let safe_sh = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_u32, safe_sh, in_w0, lane_id, c0],
            );
            let bit = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SHIFT_LEFT_LOGICAL,
                &[self.t_u32, bit, c1, safe_sh],
            );
            let lt_lo = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_I_SUB, &[self.t_u32, lt_lo, bit, c1]);
            let lt = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_u32, lt, in_w0, lt_lo, c_all],
            );
            lt
        } else {
            let ge32 = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_U_GREATER_THAN_EQUAL,
                &[self.t_bool, ge32, lane_id, c32],
            );
            let ge64 = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_U_GREATER_THAN_EQUAL,
                &[self.t_bool, ge64, lane_id, c64],
            );
            let rel = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_SUB,
                &[self.t_u32, rel, lane_id, c32],
            );
            let rel_lo = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_u32, rel_lo, ge32, rel, c0],
            );
            let safe_rel = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_u32, safe_rel, ge64, c0, rel_lo],
            );
            let bit = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SHIFT_LEFT_LOGICAL,
                &[self.t_u32, bit, c1, safe_rel],
            );
            let lt_mid = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_I_SUB, &[self.t_u32, lt_mid, bit, c1]);
            let lt_a = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_u32, lt_a, ge32, lt_mid, c0],
            );
            let lt = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_SELECT,
                &[self.t_u32, lt, ge64, c_all, lt_a],
            );
            lt
        };

        let ma = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_BITWISE_AND,
            &[self.t_u32, ma, mask_word, active_word],
        );
        let init_rem = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_BITWISE_AND,
            &[self.t_u32, init_rem, ma, lt_mask],
        );
        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[rem_var, init_rem]);

        let scope = self.const_u32(SCOPE_SUBGROUP);
        let header_lbl = self.spv.alloc();
        let body_lbl = self.spv.alloc();
        let cont_lbl = self.spv.alloc();
        let merge_lbl = self.spv.alloc();

        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[header_lbl]);
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[header_lbl]);
        let rem = self.spv.alloc();
        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, rem, rem_var]);
        let has_bit = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_I_NOT_EQUAL,
            &[self.t_bool, has_bit, rem, c0],
        );
        let any_rem = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_GROUP_NON_UNIFORM_ANY,
            &[self.t_bool, any_rem, scope, has_bit],
        );
        SpvEmitter::inst(&mut self.spv.body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_BRANCH_CONDITIONAL,
            &[any_rem, body_lbl, merge_lbl],
        );

        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[body_lbl]);
        let lsb = self.glsl_ext(self.t_i32, GLSL_FIND_I_LSB, &[rem]);
        let lsb_u = self.bitcast_to(self.t_u32, lsb, self.t_i32);
        let abs_lane = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_I_ADD,
            &[self.t_u32, abs_lane, lsb_u, word_base],
        );
        let src_lane = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_SELECT,
            &[self.t_u32, src_lane, has_bit, abs_lane, lane_id],
        );
        let shuffled = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            &[op_ty, shuffled, scope, val, src_lane],
        );
        let cur_acc = self.spv.alloc();
        SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[op_ty, cur_acc, acc_var]);
        let is_float_op = op_ty == self.t_f32 || Some(op_ty) == self.t_f64;
        let combine_op = match (op_kind, is_float_op) {
            (0, true) => OP_F_ADD,
            (0, false) => OP_I_ADD,
            (1, false) => OP_BITWISE_AND,
            (2, false) => OP_BITWISE_OR,
            (3, false) => OP_BITWISE_XOR,
            (4, true) => OP_F_MUL,
            (4, false) => OP_I_MUL,
            (_, true) => OP_F_ADD,
            _ => OP_I_ADD,
        };
        let combined = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            combine_op,
            &[op_ty, combined, cur_acc, shuffled],
        );
        let new_acc = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_SELECT,
            &[op_ty, new_acc, has_bit, combined, cur_acc],
        );
        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[acc_var, new_acc]);

        let rem_m1 = self.spv.alloc();
        SpvEmitter::inst(&mut self.spv.body, OP_I_SUB, &[self.t_u32, rem_m1, rem, c1]);
        let cleared = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_BITWISE_AND,
            &[self.t_u32, cleared, rem, rem_m1],
        );
        let new_rem = self.spv.alloc();
        SpvEmitter::inst(
            &mut self.spv.body,
            OP_SELECT,
            &[self.t_u32, new_rem, has_bit, cleared, rem],
        );
        SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[rem_var, new_rem]);
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[cont_lbl]);

        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[cont_lbl]);
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[header_lbl]);

        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[merge_lbl]);
        self.body_ops += 1;
    }
}

fn infer_dxop_from_name(name: &str) -> u32 {
    if name.starts_with("dx.op.loadOutputControlPoint") {
        DXOP_LOAD_OUTPUT_CONTROL_POINT
    } else if name.starts_with("dx.op.loadPatchConstant") {
        DXOP_LOAD_PATCH_CONSTANT
    } else if name.starts_with("dx.op.domainLocation") {
        DXOP_DOMAIN_LOCATION
    } else if name.starts_with("dx.op.storePatchConstant") {
        DXOP_STORE_PATCH_CONSTANT
    } else if name.starts_with("dx.op.gsInstanceID") {
        DXOP_GS_INSTANCE_ID
    } else if name.starts_with("dx.op.outputControlPointID") {
        DXOP_OUTPUT_CONTROL_POINT_ID
    } else if name.starts_with("dx.op.primitiveID") {
        DXOP_PRIMITIVE_ID
    } else if name.starts_with("dx.op.loadInput") {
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
    } else if name.starts_with("dx.op.instanceIndex") {
        DXOP_INSTANCE_INDEX
    } else if name.starts_with("dx.op.geometryIndex") {
        DXOP_GEOMETRY_INDEX
    } else if name.starts_with("dx.op.ignoreHit") {
        DXOP_IGNORE_HIT
    } else if name.starts_with("dx.op.acceptHitAndEndSearch") {
        DXOP_ACCEPT_HIT_AND_END_SEARCH
    } else if name.starts_with("dx.op.callShader") {
        DXOP_CALL_SHADER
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
    } else if name.starts_with("dx.op.isNaN") {
        DXOP_ISNAN
    } else if name.starts_with("dx.op.isInf") {
        DXOP_ISINF
    } else if name.starts_with("dx.op.isFinite") {
        DXOP_ISFINITE
    } else if name.starts_with("dx.op.isNormal") {
        DXOP_ISNORMAL
    } else if name.starts_with("dx.op.bfrev") {
        DXOP_BFREV
    } else if name.starts_with("dx.op.countbits") {
        DXOP_COUNTBITS
    } else if name.starts_with("dx.op.firstbitLo") {
        DXOP_FIRSTBIT_LO
    } else if name.starts_with("dx.op.firstbitHi") {
        DXOP_FIRSTBIT_HI
    } else if name.starts_with("dx.op.firstbitSHi") {
        DXOP_FIRSTBIT_SHI
    } else if name.starts_with("dx.op.fmad") {
        DXOP_FMAD
    } else if name.starts_with("dx.op.fma") {
        DXOP_FMA
    } else if name.starts_with("dx.op.ibfe") {
        DXOP_IBFE
    } else if name.starts_with("dx.op.ubfe") {
        DXOP_UBFE
    } else if name.starts_with("dx.op.bfi") {
        DXOP_BFI
    } else if name.starts_with("dx.op.legacyF32ToF16") {
        DXOP_LEGACY_F32_TO_F16
    } else if name.starts_with("dx.op.legacyF16ToF32") {
        DXOP_LEGACY_F16_TO_F32
    } else if name.starts_with("dx.op.evalSnapped") {
        DXOP_EVAL_SNAPPED
    } else if name.starts_with("dx.op.evalSampleIndex") {
        DXOP_EVAL_SAMPLE_INDEX
    } else if name.starts_with("dx.op.evalCentroid") {
        DXOP_EVAL_CENTROID
    } else if name.starts_with("dx.op.sampleIndex") {
        DXOP_SAMPLE_INDEX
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
    } else if name.starts_with("dx.op.waveAllBitCount") {
        DXOP_WAVE_ALL_BIT_COUNT
    } else if name.starts_with("dx.op.wavePrefixBitCount") {
        DXOP_WAVE_PREFIX_BIT_COUNT
    } else if name.starts_with("dx.op.quadReadLaneAt") {
        DXOP_QUAD_READ_LANE_AT
    } else if name.starts_with("dx.op.quadVote") {
        DXOP_QUAD_VOTE
    } else if name.starts_with("dx.op.quadOp") {
        DXOP_QUAD_OP
    } else if name.starts_with("dx.op.bufferLoad") {
        DXOP_BUFFER_LOAD
    } else if name.starts_with("dx.op.bufferStore") {
        DXOP_BUFFER_STORE
    } else if name.starts_with("dx.op.bufferUpdateCounter") {
        DXOP_BUFFER_UPDATE_COUNTER
    } else if name.starts_with("dx.op.checkAccessFullyMapped") {
        DXOP_CHECK_ACCESS_FULLY_MAPPED
    } else if name.starts_with("dx.op.isHelperLane") {
        DXOP_IS_HELPER_LANE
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
    } else if name.starts_with("dx.op.dot2AddHalf") {
        DXOP_DOT2_ADD_HALF
    } else if name.starts_with("dx.op.dot4AddI8Packed") {
        DXOP_DOT4_ADD_I8_PACKED
    } else if name.starts_with("dx.op.dot4AddU8Packed") {
        DXOP_DOT4_ADD_U8_PACKED
    } else if name.starts_with("dx.op.waveMatch") {
        DXOP_WAVE_MATCH
    } else if name.starts_with("dx.op.waveMultiPrefixOp") {
        DXOP_WAVE_MULTI_PREFIX_OP
    } else if name.starts_with("dx.op.waveMultiPrefixBitCount") {
        DXOP_WAVE_MULTI_PREFIX_BIT_COUNT
    } else if name.starts_with("dx.op.unpack4x8") {
        DXOP_UNPACK_4X8
    } else if name.starts_with("dx.op.pack4x8") {
        DXOP_PACK_4X8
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
    lower_dxil_container_to_spirv_with_options(
        container,
        name,
        wave_target,
        DxilLowerOptions::default(),
        recorder,
    )
}

/// Parses and lowers a `DXIL` chunk inside `container` into validated SPIR-V 1.5 words with explicit options.
pub fn lower_dxil_container_to_spirv_with_options(
    container: &DxbcContainer,
    name: &str,
    wave_target: WaveTarget,
    options: DxilLowerOptions,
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

    let mut ctx = DxilSpirvCtx::new_with_options(&module, false, &BTreeMap::new(), options);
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

    let mut ctx = DxilSpirvCtx::new_with_options(
        &module,
        true,
        local_cbv_byte_offsets,
        DxilLowerOptions::default(),
    );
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
#[path = "dxil_tests.rs"]
mod tests;

#[cfg(test)]
pub(crate) fn spec_audit_dxop_table() -> Vec<(&'static str, u32)> {
    vec![
        ("DXOP_LOAD_INPUT", DXOP_LOAD_INPUT),
        ("DXOP_STORE_OUTPUT", DXOP_STORE_OUTPUT),
        ("DXOP_FABS", DXOP_FABS),
        ("DXOP_SATURATE", DXOP_SATURATE),
        ("DXOP_ISNAN", DXOP_ISNAN),
        ("DXOP_ISINF", DXOP_ISINF),
        ("DXOP_ISFINITE", DXOP_ISFINITE),
        ("DXOP_ISNORMAL", DXOP_ISNORMAL),
        ("DXOP_COS", DXOP_COS),
        ("DXOP_SIN", DXOP_SIN),
        ("DXOP_TAN", DXOP_TAN),
        ("DXOP_ACOS", DXOP_ACOS),
        ("DXOP_ASIN", DXOP_ASIN),
        ("DXOP_ATAN", DXOP_ATAN),
        ("DXOP_EXP", DXOP_EXP),
        ("DXOP_FRC", DXOP_FRC),
        ("DXOP_LOG", DXOP_LOG),
        ("DXOP_SQRT", DXOP_SQRT),
        ("DXOP_RSQRT", DXOP_RSQRT),
        ("DXOP_ROUND_NE", DXOP_ROUND_NE),
        ("DXOP_ROUND_NI", DXOP_ROUND_NI),
        ("DXOP_ROUND_PI", DXOP_ROUND_PI),
        ("DXOP_ROUND_Z", DXOP_ROUND_Z),
        ("DXOP_BFREV", DXOP_BFREV),
        ("DXOP_COUNTBITS", DXOP_COUNTBITS),
        ("DXOP_FIRSTBIT_LO", DXOP_FIRSTBIT_LO),
        ("DXOP_FIRSTBIT_HI", DXOP_FIRSTBIT_HI),
        ("DXOP_FIRSTBIT_SHI", DXOP_FIRSTBIT_SHI),
        ("DXOP_FMAX", DXOP_FMAX),
        ("DXOP_FMIN", DXOP_FMIN),
        ("DXOP_IMAX", DXOP_IMAX),
        ("DXOP_IMIN", DXOP_IMIN),
        ("DXOP_UMAX", DXOP_UMAX),
        ("DXOP_UMIN", DXOP_UMIN),
        ("DXOP_UDIV", DXOP_UDIV),
        ("DXOP_FMAD", DXOP_FMAD),
        ("DXOP_FMA", DXOP_FMA),
        ("DXOP_IMAD", DXOP_IMAD),
        ("DXOP_UMAD", DXOP_UMAD),
        ("DXOP_IBFE", DXOP_IBFE),
        ("DXOP_UBFE", DXOP_UBFE),
        ("DXOP_BFI", DXOP_BFI),
        ("DXOP_DOT2", DXOP_DOT2),
        ("DXOP_DOT3", DXOP_DOT3),
        ("DXOP_DOT4", DXOP_DOT4),
        ("DXOP_CREATE_HANDLE", DXOP_CREATE_HANDLE),
        ("DXOP_CBUFFER_LOAD", DXOP_CBUFFER_LOAD),
        ("DXOP_CBUFFER_LOAD_LEGACY", DXOP_CBUFFER_LOAD_LEGACY),
        ("DXOP_SAMPLE", DXOP_SAMPLE),
        ("DXOP_SAMPLE_BIAS", DXOP_SAMPLE_BIAS),
        ("DXOP_SAMPLE_LEVEL", DXOP_SAMPLE_LEVEL),
        ("DXOP_SAMPLE_GRAD", DXOP_SAMPLE_GRAD),
        ("DXOP_SAMPLE_CMP", DXOP_SAMPLE_CMP),
        ("DXOP_SAMPLE_CMP_LZ", DXOP_SAMPLE_CMP_LZ),
        ("DXOP_TEXTURE_LOAD", DXOP_TEXTURE_LOAD),
        ("DXOP_TEXTURE_STORE", DXOP_TEXTURE_STORE),
        ("DXOP_BUFFER_LOAD", DXOP_BUFFER_LOAD),
        ("DXOP_BUFFER_STORE", DXOP_BUFFER_STORE),
        ("DXOP_BUFFER_UPDATE_COUNTER", DXOP_BUFFER_UPDATE_COUNTER),
        (
            "DXOP_CHECK_ACCESS_FULLY_MAPPED",
            DXOP_CHECK_ACCESS_FULLY_MAPPED,
        ),
        ("DXOP_GET_DIMENSIONS", DXOP_GET_DIMENSIONS),
        ("DXOP_TEXTURE_GATHER", DXOP_TEXTURE_GATHER),
        ("DXOP_TEXTURE_GATHER_CMP", DXOP_TEXTURE_GATHER_CMP),
        (
            "DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION",
            DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION,
        ),
        (
            "DXOP_RENDER_TARGET_GET_SAMPLE_POSITION",
            DXOP_RENDER_TARGET_GET_SAMPLE_POSITION,
        ),
        (
            "DXOP_RENDER_TARGET_GET_SAMPLE_COUNT",
            DXOP_RENDER_TARGET_GET_SAMPLE_COUNT,
        ),
        ("DXOP_ATOMIC_BINOP", DXOP_ATOMIC_BINOP),
        ("DXOP_ATOMIC_CMP_XCHG", DXOP_ATOMIC_CMP_XCHG),
        ("DXOP_BARRIER", DXOP_BARRIER),
        ("DXOP_CALCULATE_LOD", DXOP_CALCULATE_LOD),
        ("DXOP_DISCARD", DXOP_DISCARD),
        ("DXOP_DERIV_COARSE_X", DXOP_DERIV_COARSE_X),
        ("DXOP_DERIV_COARSE_Y", DXOP_DERIV_COARSE_Y),
        ("DXOP_DERIV_FINE_X", DXOP_DERIV_FINE_X),
        ("DXOP_DERIV_FINE_Y", DXOP_DERIV_FINE_Y),
        ("DXOP_EVAL_SNAPPED", DXOP_EVAL_SNAPPED),
        ("DXOP_EVAL_SAMPLE_INDEX", DXOP_EVAL_SAMPLE_INDEX),
        ("DXOP_EVAL_CENTROID", DXOP_EVAL_CENTROID),
        ("DXOP_SAMPLE_INDEX", DXOP_SAMPLE_INDEX),
        ("DXOP_COVERAGE", DXOP_COVERAGE),
        ("DXOP_THREAD_ID", DXOP_THREAD_ID),
        ("DXOP_GROUP_ID", DXOP_GROUP_ID),
        ("DXOP_THREAD_ID_IN_GROUP", DXOP_THREAD_ID_IN_GROUP),
        (
            "DXOP_FLATTENED_THREAD_ID_IN_GROUP",
            DXOP_FLATTENED_THREAD_ID_IN_GROUP,
        ),
        ("DXOP_EMIT_STREAM", DXOP_EMIT_STREAM),
        ("DXOP_CUT_STREAM", DXOP_CUT_STREAM),
        ("DXOP_EMIT_THEN_CUT_STREAM", DXOP_EMIT_THEN_CUT_STREAM),
        ("DXOP_GS_INSTANCE_ID", DXOP_GS_INSTANCE_ID),
        (
            "DXOP_LOAD_OUTPUT_CONTROL_POINT",
            DXOP_LOAD_OUTPUT_CONTROL_POINT,
        ),
        ("DXOP_LOAD_PATCH_CONSTANT", DXOP_LOAD_PATCH_CONSTANT),
        ("DXOP_DOMAIN_LOCATION", DXOP_DOMAIN_LOCATION),
        ("DXOP_STORE_PATCH_CONSTANT", DXOP_STORE_PATCH_CONSTANT),
        ("DXOP_OUTPUT_CONTROL_POINT_ID", DXOP_OUTPUT_CONTROL_POINT_ID),
        ("DXOP_PRIMITIVE_ID", DXOP_PRIMITIVE_ID),
        ("DXOP_WAVE_IS_FIRST_LANE", DXOP_WAVE_IS_FIRST_LANE),
        ("DXOP_WAVE_GET_LANE_INDEX", DXOP_WAVE_GET_LANE_INDEX),
        ("DXOP_WAVE_GET_LANE_COUNT", DXOP_WAVE_GET_LANE_COUNT),
        ("DXOP_WAVE_ANY_TRUE", DXOP_WAVE_ANY_TRUE),
        ("DXOP_WAVE_ALL_TRUE", DXOP_WAVE_ALL_TRUE),
        ("DXOP_WAVE_ACTIVE_ALL_EQUAL", DXOP_WAVE_ACTIVE_ALL_EQUAL),
        ("DXOP_WAVE_ACTIVE_BALLOT", DXOP_WAVE_ACTIVE_BALLOT),
        ("DXOP_WAVE_READ_LANE_AT", DXOP_WAVE_READ_LANE_AT),
        ("DXOP_WAVE_READ_LANE_FIRST", DXOP_WAVE_READ_LANE_FIRST),
        ("DXOP_WAVE_ACTIVE_OP", DXOP_WAVE_ACTIVE_OP),
        ("DXOP_WAVE_ACTIVE_BIT", DXOP_WAVE_ACTIVE_BIT),
        ("DXOP_WAVE_PREFIX_OP", DXOP_WAVE_PREFIX_OP),
        ("DXOP_QUAD_READ_LANE_AT", DXOP_QUAD_READ_LANE_AT),
        ("DXOP_QUAD_OP", DXOP_QUAD_OP),
        ("DXOP_LEGACY_F32_TO_F16", DXOP_LEGACY_F32_TO_F16),
        ("DXOP_LEGACY_F16_TO_F32", DXOP_LEGACY_F16_TO_F32),
        ("DXOP_WAVE_ALL_BIT_COUNT", DXOP_WAVE_ALL_BIT_COUNT),
        ("DXOP_WAVE_PREFIX_BIT_COUNT", DXOP_WAVE_PREFIX_BIT_COUNT),
        ("DXOP_VIEW_ID", DXOP_VIEW_ID),
        ("DXOP_RAW_BUFFER_LOAD", DXOP_RAW_BUFFER_LOAD),
        ("DXOP_RAW_BUFFER_STORE", DXOP_RAW_BUFFER_STORE),
        ("DXOP_INSTANCE_ID", DXOP_INSTANCE_ID),
        ("DXOP_INSTANCE_INDEX", DXOP_INSTANCE_INDEX),
        ("DXOP_HIT_KIND", DXOP_HIT_KIND),
        ("DXOP_RAY_FLAGS", DXOP_RAY_FLAGS),
        ("DXOP_DISPATCH_RAYS_INDEX", DXOP_DISPATCH_RAYS_INDEX),
        (
            "DXOP_DISPATCH_RAYS_DIMENSIONS",
            DXOP_DISPATCH_RAYS_DIMENSIONS,
        ),
        ("DXOP_WORLD_RAY_ORIGIN", DXOP_WORLD_RAY_ORIGIN),
        ("DXOP_WORLD_RAY_DIRECTION", DXOP_WORLD_RAY_DIRECTION),
        ("DXOP_OBJECT_RAY_ORIGIN", DXOP_OBJECT_RAY_ORIGIN),
        ("DXOP_OBJECT_RAY_DIRECTION", DXOP_OBJECT_RAY_DIRECTION),
        ("DXOP_OBJECT_TO_WORLD", DXOP_OBJECT_TO_WORLD),
        ("DXOP_WORLD_TO_OBJECT", DXOP_WORLD_TO_OBJECT),
        ("DXOP_RAY_TMIN", DXOP_RAY_TMIN),
        ("DXOP_RAY_TCURRENT", DXOP_RAY_TCURRENT),
        ("DXOP_IGNORE_HIT", DXOP_IGNORE_HIT),
        (
            "DXOP_ACCEPT_HIT_AND_END_SEARCH",
            DXOP_ACCEPT_HIT_AND_END_SEARCH,
        ),
        ("DXOP_TRACE_RAY", DXOP_TRACE_RAY),
        ("DXOP_REPORT_HIT", DXOP_REPORT_HIT),
        ("DXOP_CALL_SHADER", DXOP_CALL_SHADER),
        ("DXOP_CREATE_HANDLE_FOR_LIB", DXOP_CREATE_HANDLE_FOR_LIB),
        ("DXOP_PRIMITIVE_INDEX", DXOP_PRIMITIVE_INDEX),
        ("DXOP_DOT2_ADD_HALF", DXOP_DOT2_ADD_HALF),
        ("DXOP_DOT4_ADD_I8_PACKED", DXOP_DOT4_ADD_I8_PACKED),
        ("DXOP_DOT4_ADD_U8_PACKED", DXOP_DOT4_ADD_U8_PACKED),
        ("DXOP_WAVE_MATCH", DXOP_WAVE_MATCH),
        ("DXOP_WAVE_MULTI_PREFIX_OP", DXOP_WAVE_MULTI_PREFIX_OP),
        (
            "DXOP_WAVE_MULTI_PREFIX_BIT_COUNT",
            DXOP_WAVE_MULTI_PREFIX_BIT_COUNT,
        ),
        ("DXOP_SET_MESH_OUTPUT_COUNTS", DXOP_SET_MESH_OUTPUT_COUNTS),
        ("DXOP_EMIT_INDICES", DXOP_EMIT_INDICES),
        ("DXOP_GET_MESH_PAYLOAD", DXOP_GET_MESH_PAYLOAD),
        ("DXOP_STORE_VERTEX_OUTPUT", DXOP_STORE_VERTEX_OUTPUT),
        ("DXOP_STORE_PRIMITIVE_OUTPUT", DXOP_STORE_PRIMITIVE_OUTPUT),
        ("DXOP_DISPATCH_MESH", DXOP_DISPATCH_MESH),
        ("DXOP_UNPACK_4X8", DXOP_UNPACK_4X8),
        ("DXOP_PACK_4X8", DXOP_PACK_4X8),
        ("DXOP_IS_HELPER_LANE", DXOP_IS_HELPER_LANE),
        ("DXOP_ALLOCATE_RAY_QUERY", DXOP_ALLOCATE_RAY_QUERY),
        (
            "DXOP_RAY_QUERY_TRACE_RAY_INLINE",
            DXOP_RAY_QUERY_TRACE_RAY_INLINE,
        ),
        ("DXOP_RAY_QUERY_PROCEED", DXOP_RAY_QUERY_PROCEED),
        ("DXOP_RAY_QUERY_ABORT", DXOP_RAY_QUERY_ABORT),
        (
            "DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT",
            DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT,
        ),
        (
            "DXOP_RAY_QUERY_COMMIT_PROCEDURAL_PRIMITIVE_HIT",
            DXOP_RAY_QUERY_COMMIT_PROCEDURAL_PRIMITIVE_HIT,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_STATUS",
            DXOP_RAY_QUERY_COMMITTED_STATUS,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_TYPE",
            DXOP_RAY_QUERY_CANDIDATE_TYPE,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4",
            DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_WORLD_TO_OBJECT_3X4",
            DXOP_RAY_QUERY_CANDIDATE_WORLD_TO_OBJECT_3X4,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4",
            DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4",
            DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_PROCEDURAL_PRIMITIVE_NON_OPAQUE",
            DXOP_RAY_QUERY_CANDIDATE_PROCEDURAL_PRIMITIVE_NON_OPAQUE,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_FRONT_FACE",
            DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_FRONT_FACE,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE",
            DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_BARYCENTRICS",
            DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_BARYCENTRICS,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS",
            DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS,
        ),
        ("DXOP_RAY_QUERY_RAY_FLAGS", DXOP_RAY_QUERY_RAY_FLAGS),
        (
            "DXOP_RAY_QUERY_WORLD_RAY_ORIGIN",
            DXOP_RAY_QUERY_WORLD_RAY_ORIGIN,
        ),
        (
            "DXOP_RAY_QUERY_WORLD_RAY_DIRECTION",
            DXOP_RAY_QUERY_WORLD_RAY_DIRECTION,
        ),
        ("DXOP_RAY_QUERY_RAY_TMIN", DXOP_RAY_QUERY_RAY_TMIN),
        (
            "DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T",
            DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_RAY_T",
            DXOP_RAY_QUERY_COMMITTED_RAY_T,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX",
            DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID",
            DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX",
            DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX",
            DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN",
            DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN,
        ),
        (
            "DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_DIRECTION",
            DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_DIRECTION,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX",
            DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID",
            DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX",
            DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX",
            DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN",
            DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION",
            DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION,
        ),
        ("DXOP_GEOMETRY_INDEX", DXOP_GEOMETRY_INDEX),
        (
            "DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX",
            DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX,
        ),
        (
            "DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX",
            DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX,
        ),
        ("DXOP_ANNOTATE_HANDLE", DXOP_ANNOTATE_HANDLE),
        (
            "DXOP_CREATE_HANDLE_FROM_BINDING",
            DXOP_CREATE_HANDLE_FROM_BINDING,
        ),
        ("DXOP_CREATE_HANDLE_FROM_HEAP", DXOP_CREATE_HANDLE_FROM_HEAP),
        ("DXOP_QUAD_VOTE", DXOP_QUAD_VOTE),
    ]
}

#[cfg(test)]
pub(crate) fn spec_audit_normalize_semantic_kind(sk: u32) -> u32 {
    normalize_dxil_semantic_kind_to_d3d_name(sk)
}

#[cfg(test)]
mod spv16_spec_audit_tests {
    use super::*;

    /// Locks down all SPIR-V 1.6 opcodes, enums, and GLSL.std.450 IDs against
    /// official Khronos SPIRV-Headers unified1 grammar JSONs.
    #[test]
    fn dxil_constants_match_khronos_spv16_spec() {
        assert_eq!(OP_UNDEF, 1, "Opcode::OpUndef");
        assert_eq!(OP_EXTENSION, 10, "Opcode::OpExtension");
        assert_eq!(OP_EXT_INST_IMPORT, 11, "Opcode::OpExtInstImport");
        assert_eq!(OP_EXT_INST, 12, "Opcode::OpExtInst");
        assert_eq!(OP_CONSTANT_TRUE, 41, "Opcode::OpConstantTrue");
        assert_eq!(OP_CONSTANT_FALSE, 42, "Opcode::OpConstantFalse");
        assert_eq!(OP_MEMORY_MODEL, 14, "Opcode::OpMemoryModel");
        assert_eq!(OP_ENTRY_POINT, 15, "Opcode::OpEntryPoint");
        assert_eq!(OP_EXECUTION_MODE, 16, "Opcode::OpExecutionMode");
        assert_eq!(OP_CAPABILITY, 17, "Opcode::OpCapability");
        assert_eq!(OP_TYPE_VOID, 19, "Opcode::OpTypeVoid");
        assert_eq!(OP_TYPE_BOOL, 20, "Opcode::OpTypeBool");
        assert_eq!(OP_TYPE_INT, 21, "Opcode::OpTypeInt");
        assert_eq!(OP_TYPE_FLOAT, 22, "Opcode::OpTypeFloat");
        assert_eq!(OP_TYPE_VECTOR, 23, "Opcode::OpTypeVector");
        assert_eq!(OP_TYPE_MATRIX, 24, "Opcode::OpTypeMatrix");
        assert_eq!(OP_TYPE_IMAGE, 25, "Opcode::OpTypeImage");
        assert_eq!(OP_TYPE_SAMPLER, 26, "Opcode::OpTypeSampler");
        assert_eq!(OP_TYPE_SAMPLED_IMAGE, 27, "Opcode::OpTypeSampledImage");
        assert_eq!(OP_TYPE_ARRAY, 28, "Opcode::OpTypeArray");
        assert_eq!(OP_TYPE_RUNTIME_ARRAY, 29, "Opcode::OpTypeRuntimeArray");
        assert_eq!(OP_TYPE_STRUCT, 30, "Opcode::OpTypeStruct");
        assert_eq!(OP_TYPE_POINTER, 32, "Opcode::OpTypePointer");
        assert_eq!(OP_TYPE_FUNCTION, 33, "Opcode::OpTypeFunction");
        assert_eq!(OP_CONSTANT, 43, "Opcode::OpConstant");
        assert_eq!(OP_CONSTANT_COMPOSITE, 44, "Opcode::OpConstantComposite");
        assert_eq!(OP_CONSTANT_NULL, 46, "Opcode::OpConstantNull");
        assert_eq!(OP_SPEC_CONSTANT, 50, "Opcode::OpSpecConstant");
        assert_eq!(OP_FUNCTION, 54, "Opcode::OpFunction");
        assert_eq!(OP_FUNCTION_END, 56, "Opcode::OpFunctionEnd");
        assert_eq!(OP_VARIABLE, 59, "Opcode::OpVariable");
        assert_eq!(OP_IMAGE_TEXEL_POINTER, 60, "Opcode::OpImageTexelPointer");
        assert_eq!(OP_LOAD, 61, "Opcode::OpLoad");
        assert_eq!(OP_STORE, 62, "Opcode::OpStore");
        assert_eq!(OP_ACCESS_CHAIN, 65, "Opcode::OpAccessChain");
        assert_eq!(OP_ARRAY_LENGTH, 68, "Opcode::OpArrayLength");
        assert_eq!(OP_DECORATE, 71, "Opcode::OpDecorate");
        assert_eq!(OP_MEMBER_DECORATE, 72, "Opcode::OpMemberDecorate");
        assert_eq!(OP_COMPOSITE_CONSTRUCT, 80, "Opcode::OpCompositeConstruct");
        assert_eq!(OP_COMPOSITE_EXTRACT, 81, "Opcode::OpCompositeExtract");
        assert_eq!(OP_SAMPLED_IMAGE, 86, "Opcode::OpSampledImage");
        assert_eq!(
            OP_IMAGE_SAMPLE_IMPLICIT_LOD, 87,
            "Opcode::OpImageSampleImplicitLod"
        );
        assert_eq!(
            OP_IMAGE_SAMPLE_EXPLICIT_LOD, 88,
            "Opcode::OpImageSampleExplicitLod"
        );
        assert_eq!(
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, 89,
            "Opcode::OpImageSampleDrefImplicitLod"
        );
        assert_eq!(
            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, 90,
            "Opcode::OpImageSampleDrefExplicitLod"
        );
        assert_eq!(OP_IMAGE_FETCH, 95, "Opcode::OpImageFetch");
        assert_eq!(OP_IMAGE_GATHER, 96, "Opcode::OpImageGather");
        assert_eq!(OP_IMAGE_DREF_GATHER, 97, "Opcode::OpImageDrefGather");
        assert_eq!(OP_IMAGE_READ, 98, "Opcode::OpImageRead");
        assert_eq!(OP_IMAGE_WRITE, 99, "Opcode::OpImageWrite");
        assert_eq!(OP_IMAGE_QUERY_SIZE_LOD, 103, "Opcode::OpImageQuerySizeLod");
        assert_eq!(OP_IMAGE_QUERY_SIZE, 104, "Opcode::OpImageQuerySize");
        assert_eq!(OP_IMAGE_QUERY_LOD, 105, "Opcode::OpImageQueryLod");
        assert_eq!(OP_IMAGE_QUERY_LEVELS, 106, "Opcode::OpImageQueryLevels");
        assert_eq!(OP_IMAGE_QUERY_SAMPLES, 107, "Opcode::OpImageQuerySamples");
        assert_eq!(OP_DPDX, 207, "Opcode::OpDPdx");
        assert_eq!(OP_DPDY, 208, "Opcode::OpDPdy");
        assert_eq!(OP_CONVERT_F_TO_U, 109, "Opcode::OpConvertFToU");
        assert_eq!(OP_CONVERT_F_TO_S, 110, "Opcode::OpConvertFToS");
        assert_eq!(OP_CONVERT_S_TO_F, 111, "Opcode::OpConvertSToF");
        assert_eq!(OP_CONVERT_U_TO_F, 112, "Opcode::OpConvertUToF");
        assert_eq!(OP_U_CONVERT, 113, "Opcode::OpUConvert");
        assert_eq!(OP_S_CONVERT, 114, "Opcode::OpSConvert");
        assert_eq!(OP_F_CONVERT, 115, "Opcode::OpFConvert");
        assert_eq!(OP_BITCAST, 124, "Opcode::OpBitcast");
        assert_eq!(OP_I_ADD, 128, "Opcode::OpIAdd");
        assert_eq!(OP_F_ADD, 129, "Opcode::OpFAdd");
        assert_eq!(OP_I_SUB, 130, "Opcode::OpISub");
        assert_eq!(OP_F_SUB, 131, "Opcode::OpFSub");
        assert_eq!(OP_I_MUL, 132, "Opcode::OpIMul");
        assert_eq!(OP_F_MUL, 133, "Opcode::OpFMul");
        assert_eq!(OP_U_DIV, 134, "Opcode::OpUDiv");
        assert_eq!(OP_S_DIV, 135, "Opcode::OpSDiv");
        assert_eq!(OP_F_DIV, 136, "Opcode::OpFDiv");
        assert_eq!(OP_U_MOD, 137, "Opcode::OpUMod");
        assert_eq!(OP_S_REM, 138, "Opcode::OpSRem");
        assert_eq!(OP_F_REM, 140, "Opcode::OpFRem");
        assert_eq!(OP_DOT, 148, "Opcode::OpDot");
        assert_eq!(OP_IS_NAN, 156, "Opcode::OpIsNan");
        assert_eq!(OP_IS_INF, 157, "Opcode::OpIsInf");
        assert_eq!(OP_LOGICAL_EQUAL, 164, "Opcode::OpLogicalEqual");
        assert_eq!(OP_LOGICAL_NOT_EQUAL, 165, "Opcode::OpLogicalNotEqual");
        assert_eq!(OP_LOGICAL_OR, 166, "Opcode::OpLogicalOr");
        assert_eq!(OP_LOGICAL_AND, 167, "Opcode::OpLogicalAnd");
        assert_eq!(OP_LOGICAL_NOT, 168, "Opcode::OpLogicalNot");
        assert_eq!(OP_SELECT, 169, "Opcode::OpSelect");
        assert_eq!(OP_I_EQUAL, 170, "Opcode::OpIEqual");
        assert_eq!(OP_I_NOT_EQUAL, 171, "Opcode::OpINotEqual");
        assert_eq!(OP_U_GREATER_THAN, 172, "Opcode::OpUGreaterThan");
        assert_eq!(OP_S_GREATER_THAN, 173, "Opcode::OpSGreaterThan");
        assert_eq!(OP_U_GREATER_THAN_EQUAL, 174, "Opcode::OpUGreaterThanEqual");
        assert_eq!(OP_S_GREATER_THAN_EQUAL, 175, "Opcode::OpSGreaterThanEqual");
        assert_eq!(OP_U_LESS_THAN, 176, "Opcode::OpULessThan");
        assert_eq!(OP_S_LESS_THAN, 177, "Opcode::OpSLessThan");
        assert_eq!(OP_U_LESS_THAN_EQUAL, 178, "Opcode::OpULessThanEqual");
        assert_eq!(OP_S_LESS_THAN_EQUAL, 179, "Opcode::OpSLessThanEqual");
        assert_eq!(OP_F_ORD_EQUAL, 180, "Opcode::OpFOrdEqual");
        assert_eq!(OP_F_UNORD_EQUAL, 181, "Opcode::OpFUnordEqual");
        assert_eq!(OP_F_ORD_NOT_EQUAL, 182, "Opcode::OpFOrdNotEqual");
        assert_eq!(OP_F_UNORD_NOT_EQUAL, 183, "Opcode::OpFUnordNotEqual");
        assert_eq!(OP_F_ORD_LESS_THAN, 184, "Opcode::OpFOrdLessThan");
        assert_eq!(OP_F_UNORD_LESS_THAN, 185, "Opcode::OpFUnordLessThan");
        assert_eq!(OP_F_ORD_GREATER_THAN, 186, "Opcode::OpFOrdGreaterThan");
        assert_eq!(OP_F_UNORD_GREATER_THAN, 187, "Opcode::OpFUnordGreaterThan");
        assert_eq!(OP_F_ORD_LESS_THAN_EQUAL, 188, "Opcode::OpFOrdLessThanEqual");
        assert_eq!(
            OP_F_UNORD_LESS_THAN_EQUAL, 189,
            "Opcode::OpFUnordLessThanEqual"
        );
        assert_eq!(
            OP_F_ORD_GREATER_THAN_EQUAL, 190,
            "Opcode::OpFOrdGreaterThanEqual"
        );
        assert_eq!(
            OP_F_UNORD_GREATER_THAN_EQUAL, 191,
            "Opcode::OpFUnordGreaterThanEqual"
        );
        assert_eq!(OP_SHIFT_RIGHT_LOGICAL, 194, "Opcode::OpShiftRightLogical");
        assert_eq!(
            OP_SHIFT_RIGHT_ARITHMETIC, 195,
            "Opcode::OpShiftRightArithmetic"
        );
        assert_eq!(OP_SHIFT_LEFT_LOGICAL, 196, "Opcode::OpShiftLeftLogical");
        assert_eq!(OP_BITWISE_OR, 197, "Opcode::OpBitwiseOr");
        assert_eq!(OP_BITWISE_XOR, 198, "Opcode::OpBitwiseXor");
        assert_eq!(OP_BITWISE_AND, 199, "Opcode::OpBitwiseAnd");
        assert_eq!(OP_BIT_FIELD_INSERT, 201, "Opcode::OpBitFieldInsert");
        assert_eq!(OP_BIT_FIELD_S_EXTRACT, 202, "Opcode::OpBitFieldSExtract");
        assert_eq!(OP_BIT_FIELD_U_EXTRACT, 203, "Opcode::OpBitFieldUExtract");
        assert_eq!(OP_BIT_REVERSE, 204, "Opcode::OpBitReverse");
        assert_eq!(OP_BIT_COUNT, 205, "Opcode::OpBitCount");
        assert_eq!(OP_EMIT_VERTEX, 218, "Opcode::OpEmitVertex");
        assert_eq!(OP_END_PRIMITIVE, 219, "Opcode::OpEndPrimitive");
        assert_eq!(OP_EMIT_STREAM_VERTEX, 220, "Opcode::OpEmitStreamVertex");
        assert_eq!(OP_END_STREAM_PRIMITIVE, 221, "Opcode::OpEndStreamPrimitive");
        assert_eq!(OP_CONTROL_BARRIER, 224, "Opcode::OpControlBarrier");
        assert_eq!(OP_MEMORY_BARRIER, 225, "Opcode::OpMemoryBarrier");
        assert_eq!(OP_ATOMIC_EXCHANGE, 229, "Opcode::OpAtomicExchange");
        assert_eq!(
            OP_ATOMIC_COMPARE_EXCHANGE, 230,
            "Opcode::OpAtomicCompareExchange"
        );
        assert_eq!(OP_ATOMIC_I_ADD, 234, "Opcode::OpAtomicIAdd");
        assert_eq!(OP_ATOMIC_I_SUB, 235, "Opcode::OpAtomicISub");
        assert_eq!(OP_ATOMIC_S_MIN, 236, "Opcode::OpAtomicSMin");
        assert_eq!(OP_ATOMIC_U_MIN, 237, "Opcode::OpAtomicUMin");
        assert_eq!(OP_ATOMIC_S_MAX, 238, "Opcode::OpAtomicSMax");
        assert_eq!(OP_ATOMIC_U_MAX, 239, "Opcode::OpAtomicUMax");
        assert_eq!(OP_ATOMIC_AND, 240, "Opcode::OpAtomicAnd");
        assert_eq!(OP_ATOMIC_OR, 241, "Opcode::OpAtomicOr");
        assert_eq!(OP_ATOMIC_XOR, 242, "Opcode::OpAtomicXor");
        assert_eq!(OP_LOOP_MERGE, 246, "Opcode::OpLoopMerge");
        assert_eq!(OP_SELECTION_MERGE, 247, "Opcode::OpSelectionMerge");
        assert_eq!(OP_LABEL, 248, "Opcode::OpLabel");
        assert_eq!(OP_BRANCH, 249, "Opcode::OpBranch");
        assert_eq!(OP_BRANCH_CONDITIONAL, 250, "Opcode::OpBranchConditional");
        assert_eq!(OP_SWITCH, 251, "Opcode::OpSwitch");
        assert_eq!(OP_KILL, 252, "Opcode::OpKill");
        assert_eq!(OP_RETURN, 253, "Opcode::OpReturn");
        assert_eq!(
            OP_GROUP_NON_UNIFORM_ELECT, 333,
            "Opcode::OpGroupNonUniformElect"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_ALL, 334,
            "Opcode::OpGroupNonUniformAll"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_ANY, 335,
            "Opcode::OpGroupNonUniformAny"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_ALL_EQUAL, 336,
            "Opcode::OpGroupNonUniformAllEqual"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, 338,
            "Opcode::OpGroupNonUniformBroadcastFirst"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BALLOT, 339,
            "Opcode::OpGroupNonUniformBallot"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, 342,
            "Opcode::OpGroupNonUniformBallotBitCount"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_SHUFFLE, 345,
            "Opcode::OpGroupNonUniformShuffle"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_I_ADD, 349,
            "Opcode::OpGroupNonUniformIAdd"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_F_ADD, 350,
            "Opcode::OpGroupNonUniformFAdd"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_I_MUL, 351,
            "Opcode::OpGroupNonUniformIMul"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_F_MUL, 352,
            "Opcode::OpGroupNonUniformFMul"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_S_MIN, 353,
            "Opcode::OpGroupNonUniformSMin"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_U_MIN, 354,
            "Opcode::OpGroupNonUniformUMin"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_F_MIN, 355,
            "Opcode::OpGroupNonUniformFMin"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_S_MAX, 356,
            "Opcode::OpGroupNonUniformSMax"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_U_MAX, 357,
            "Opcode::OpGroupNonUniformUMax"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_F_MAX, 358,
            "Opcode::OpGroupNonUniformFMax"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BITWISE_AND, 359,
            "Opcode::OpGroupNonUniformBitwiseAnd"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BITWISE_OR, 360,
            "Opcode::OpGroupNonUniformBitwiseOr"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BITWISE_XOR, 361,
            "Opcode::OpGroupNonUniformBitwiseXor"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, 365,
            "Opcode::OpGroupNonUniformQuadBroadcast"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_QUAD_SWAP, 366,
            "Opcode::OpGroupNonUniformQuadSwap"
        );
        assert_eq!(OP_TRACE_RAY_KHR, 4445, "Opcode::OpTraceRayKHR");
        assert_eq!(
            OP_EXECUTE_CALLABLE_KHR, 4446,
            "Opcode::OpExecuteCallableKHR"
        );
        assert_eq!(
            OP_IGNORE_INTERSECTION_KHR, 4448,
            "Opcode::OpIgnoreIntersectionKHR"
        );
        assert_eq!(OP_TERMINATE_RAY_KHR, 4449, "Opcode::OpTerminateRayKHR");
        assert_eq!(OP_TYPE_RAY_QUERY_KHR, 4472, "Opcode::OpTypeRayQueryKHR");
        assert_eq!(
            OP_RAY_QUERY_INITIALIZE_KHR, 4473,
            "Opcode::OpRayQueryInitializeKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_TERMINATE_KHR, 4474,
            "Opcode::OpRayQueryTerminateKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GENERATE_INTERSECTION_KHR, 4475,
            "Opcode::OpRayQueryGenerateIntersectionKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, 4476,
            "Opcode::OpRayQueryConfirmIntersectionKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_PROCEED_KHR, 4477,
            "Opcode::OpRayQueryProceedKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR, 4479,
            "Opcode::OpRayQueryGetIntersectionTypeKHR"
        );
        assert_eq!(OP_EMIT_MESH_TASKS_EXT, 5294, "Opcode::OpEmitMeshTasksEXT");
        assert_eq!(OP_SET_MESH_OUTPUTS_EXT, 5295, "Opcode::OpSetMeshOutputsEXT");
        assert_eq!(
            OP_REPORT_INTERSECTION_KHR, 5334,
            "Opcode::OpReportIntersectionKHR"
        );
        assert_eq!(
            OP_TYPE_ACCELERATION_STRUCTURE_KHR, 5341,
            "Opcode::OpTypeAccelerationStructureKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_RAY_TMIN_KHR, 6016,
            "Opcode::OpRayQueryGetRayTMinKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_RAY_FLAGS_KHR, 6017,
            "Opcode::OpRayQueryGetRayFlagsKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_T_KHR, 6018,
            "Opcode::OpRayQueryGetIntersectionTKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR, 6019,
            "Opcode::OpRayQueryGetIntersectionInstanceCustomIndexKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR, 6020,
            "Opcode::OpRayQueryGetIntersectionInstanceIdKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR, 6021,
            "Opcode::OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR, 6022,
            "Opcode::OpRayQueryGetIntersectionGeometryIndexKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR, 6023,
            "Opcode::OpRayQueryGetIntersectionPrimitiveIndexKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR, 6024,
            "Opcode::OpRayQueryGetIntersectionBarycentricsKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR, 6025,
            "Opcode::OpRayQueryGetIntersectionFrontFaceKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR, 6026,
            "Opcode::OpRayQueryGetIntersectionCandidateAABBOpaqueKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR, 6027,
            "Opcode::OpRayQueryGetIntersectionObjectRayDirectionKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR, 6028,
            "Opcode::OpRayQueryGetIntersectionObjectRayOriginKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR, 6029,
            "Opcode::OpRayQueryGetWorldRayDirectionKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR, 6030,
            "Opcode::OpRayQueryGetWorldRayOriginKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR, 6031,
            "Opcode::OpRayQueryGetIntersectionObjectToWorldKHR"
        );
        assert_eq!(
            OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR, 6032,
            "Opcode::OpRayQueryGetIntersectionWorldToObjectKHR"
        );
        assert_eq!(GLSL_ROUND_EVEN, 2, "GLSL.std.450::RoundEven");
        assert_eq!(GLSL_TRUNC, 3, "GLSL.std.450::Trunc");
        assert_eq!(GLSL_F_ABS, 4, "GLSL.std.450::FAbs");
        assert_eq!(GLSL_FLOOR, 8, "GLSL.std.450::Floor");
        assert_eq!(GLSL_CEIL, 9, "GLSL.std.450::Ceil");
        assert_eq!(GLSL_FRACT, 10, "GLSL.std.450::Fract");
        assert_eq!(GLSL_SIN, 13, "GLSL.std.450::Sin");
        assert_eq!(GLSL_COS, 14, "GLSL.std.450::Cos");
        assert_eq!(GLSL_TAN, 15, "GLSL.std.450::Tan");
        assert_eq!(GLSL_ASIN, 16, "GLSL.std.450::Asin");
        assert_eq!(GLSL_ACOS, 17, "GLSL.std.450::Acos");
        assert_eq!(GLSL_ATAN, 18, "GLSL.std.450::Atan");
        assert_eq!(GLSL_EXP2, 29, "GLSL.std.450::Exp2");
        assert_eq!(GLSL_LOG2, 30, "GLSL.std.450::Log2");
        assert_eq!(GLSL_SQRT, 31, "GLSL.std.450::Sqrt");
        assert_eq!(GLSL_INVERSE_SQRT, 32, "GLSL.std.450::InverseSqrt");
        assert_eq!(GLSL_F_MIN, 37, "GLSL.std.450::FMin");
        assert_eq!(GLSL_U_MIN, 38, "GLSL.std.450::UMin");
        assert_eq!(GLSL_S_MIN, 39, "GLSL.std.450::SMin");
        assert_eq!(GLSL_F_MAX, 40, "GLSL.std.450::FMax");
        assert_eq!(GLSL_U_MAX, 41, "GLSL.std.450::UMax");
        assert_eq!(GLSL_S_MAX, 42, "GLSL.std.450::SMax");
        assert_eq!(GLSL_F_CLAMP, 43, "GLSL.std.450::FClamp");
        assert_eq!(GLSL_S_CLAMP, 45, "GLSL.std.450::SClamp");
        assert_eq!(GLSL_FMA, 50, "GLSL.std.450::Fma");
        assert_eq!(GLSL_PACK_HALF_2X16, 58, "GLSL.std.450::PackHalf2x16");
        assert_eq!(GLSL_UNPACK_HALF_2X16, 62, "GLSL.std.450::UnpackHalf2x16");
        assert_eq!(GLSL_FIND_I_LSB, 73, "GLSL.std.450::FindILsb");
        assert_eq!(GLSL_FIND_S_MSB, 74, "GLSL.std.450::FindSMsb");
        assert_eq!(GLSL_FIND_U_MSB, 75, "GLSL.std.450::FindUMsb");
        assert_eq!(GLSL_N_MIN, 79, "GLSL.std.450::NMin");
        assert_eq!(GLSL_N_MAX, 80, "GLSL.std.450::NMax");
        assert_eq!(GLSL_N_CLAMP, 81, "GLSL.std.450::NClamp");
        assert_eq!(CAP_SHADER, 1, "Capability::Shader");
        assert_eq!(CAP_GEOMETRY, 2, "Capability::Geometry");
        assert_eq!(CAP_TESSELLATION, 3, "Capability::Tessellation");
        assert_eq!(CAP_FLOAT16, 9, "Capability::Float16");
        assert_eq!(CAP_INT64, 11, "Capability::Int64");
        assert_eq!(CAP_INT64_ATOMICS, 12, "Capability::Int64Atomics");
        assert_eq!(CAP_INT16, 22, "Capability::Int16");
        assert_eq!(
            CAP_IMAGE_GATHER_EXTENDED, 25,
            "Capability::ImageGatherExtended"
        );
        assert_eq!(
            CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING, 28,
            "Capability::UniformBufferArrayDynamicIndexing"
        );
        assert_eq!(
            CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING, 29,
            "Capability::SampledImageArrayDynamicIndexing"
        );
        assert_eq!(
            CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING, 30,
            "Capability::StorageBufferArrayDynamicIndexing"
        );
        assert_eq!(
            CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING, 31,
            "Capability::StorageImageArrayDynamicIndexing"
        );
        assert_eq!(CAP_SAMPLED_1D, 43, "Capability::Sampled1D");
        assert_eq!(CAP_IMAGE_1D, 44, "Capability::Image1D");
        assert_eq!(CAP_IMAGE_CUBE_ARRAY, 34, "Capability::ImageCubeArray");
        assert_eq!(CAP_SAMPLED_CUBE_ARRAY, 45, "Capability::SampledCubeArray");
        assert_eq!(CAP_SAMPLED_BUFFER, 46, "Capability::SampledBuffer");
        assert_eq!(CAP_IMAGE_BUFFER, 47, "Capability::ImageBuffer");
        assert_eq!(CAP_IMAGE_MS_ARRAY, 48, "Capability::ImageMSArray");
        assert_eq!(CAP_MIN_LOD, 42, "Capability::MinLod");
        assert_eq!(CAP_IMAGE_QUERY, 50, "Capability::ImageQuery");
        assert_eq!(CAP_GEOMETRY_STREAMS, 54, "Capability::GeometryStreams");
        assert_eq!(
            CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT, 55,
            "Capability::StorageImageReadWithoutFormat"
        );
        assert_eq!(
            CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT, 56,
            "Capability::StorageImageWriteWithoutFormat"
        );
        assert_eq!(CAP_GROUP_NON_UNIFORM, 61, "Capability::GroupNonUniform");
        assert_eq!(
            CAP_GROUP_NON_UNIFORM_VOTE, 62,
            "Capability::GroupNonUniformVote"
        );
        assert_eq!(
            CAP_GROUP_NON_UNIFORM_ARITHMETIC, 63,
            "Capability::GroupNonUniformArithmetic"
        );
        assert_eq!(
            CAP_GROUP_NON_UNIFORM_BALLOT, 64,
            "Capability::GroupNonUniformBallot"
        );
        assert_eq!(
            CAP_GROUP_NON_UNIFORM_SHUFFLE, 65,
            "Capability::GroupNonUniformShuffle"
        );
        assert_eq!(
            CAP_GROUP_NON_UNIFORM_QUAD, 68,
            "Capability::GroupNonUniformQuad"
        );
        assert_eq!(
            CAP_STORAGE_BUFFER_16BIT_ACCESS, 4433,
            "Capability::StorageBuffer16BitAccess"
        );
        assert_eq!(
            CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS, 4434,
            "Capability::UniformAndStorageBuffer16BitAccess"
        );
        assert_eq!(CAP_RAY_QUERY_KHR, 4472, "Capability::RayQueryKHR");
        assert_eq!(CAP_RAY_TRACING_KHR, 4479, "Capability::RayTracingKHR");
        assert_eq!(CAP_MESH_SHADING_EXT, 5283, "Capability::MeshShadingEXT");
        assert_eq!(
            CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR, 5288,
            "Capability::ComputeDerivativeGroupQuadsKHR"
        );
        assert_eq!(CAP_SHADER_NON_UNIFORM, 5301, "Capability::ShaderNonUniform");
        assert_eq!(
            CAP_RUNTIME_DESCRIPTOR_ARRAY, 5302,
            "Capability::RuntimeDescriptorArray"
        );
        assert_eq!(
            CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING, 5306,
            "Capability::UniformBufferArrayNonUniformIndexing"
        );
        assert_eq!(
            CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING, 5307,
            "Capability::SampledImageArrayNonUniformIndexing"
        );
        assert_eq!(
            CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING, 5308,
            "Capability::StorageBufferArrayNonUniformIndexing"
        );
        assert_eq!(
            CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING, 5309,
            "Capability::StorageImageArrayNonUniformIndexing"
        );
        assert_eq!(EXEC_MODEL_VERTEX, 0, "ExecutionModel::Vertex");
        assert_eq!(
            EXEC_MODEL_TESSELLATION_CONTROL, 1,
            "ExecutionModel::TessellationControl"
        );
        assert_eq!(
            EXEC_MODEL_TESSELLATION_EVALUATION, 2,
            "ExecutionModel::TessellationEvaluation"
        );
        assert_eq!(EXEC_MODEL_GEOMETRY, 3, "ExecutionModel::Geometry");
        assert_eq!(EXEC_MODEL_FRAGMENT, 4, "ExecutionModel::Fragment");
        assert_eq!(EXEC_MODEL_GL_COMPUTE, 5, "ExecutionModel::GLCompute");
        assert_eq!(
            EXEC_MODEL_RAY_GENERATION_KHR, 5313,
            "ExecutionModel::RayGenerationKHR"
        );
        assert_eq!(
            EXEC_MODEL_INTERSECTION_KHR, 5314,
            "ExecutionModel::IntersectionKHR"
        );
        assert_eq!(EXEC_MODEL_ANY_HIT_KHR, 5315, "ExecutionModel::AnyHitKHR");
        assert_eq!(
            EXEC_MODEL_CLOSEST_HIT_KHR, 5316,
            "ExecutionModel::ClosestHitKHR"
        );
        assert_eq!(EXEC_MODEL_MISS_KHR, 5317, "ExecutionModel::MissKHR");
        assert_eq!(EXEC_MODEL_CALLABLE_KHR, 5318, "ExecutionModel::CallableKHR");
        assert_eq!(EXEC_MODEL_TASK_EXT, 5364, "ExecutionModel::TaskEXT");
        assert_eq!(EXEC_MODEL_MESH_EXT, 5365, "ExecutionModel::MeshEXT");
        assert_eq!(EXEC_MODE_INVOCATIONS, 0, "ExecutionMode::Invocations");
        assert_eq!(EXEC_MODE_SPACING_EQUAL, 1, "ExecutionMode::SpacingEqual");
        assert_eq!(
            EXEC_MODE_SPACING_FRACTIONAL_EVEN, 2,
            "ExecutionMode::SpacingFractionalEven"
        );
        assert_eq!(
            EXEC_MODE_SPACING_FRACTIONAL_ODD, 3,
            "ExecutionMode::SpacingFractionalOdd"
        );
        assert_eq!(EXEC_MODE_VERTEX_ORDER_CW, 4, "ExecutionMode::VertexOrderCw");
        assert_eq!(
            EXEC_MODE_VERTEX_ORDER_CCW, 5,
            "ExecutionMode::VertexOrderCcw"
        );
        assert_eq!(
            EXEC_MODE_ORIGIN_UPPER_LEFT, 7,
            "ExecutionMode::OriginUpperLeft"
        );
        assert_eq!(EXEC_MODE_POINT_MODE, 10, "ExecutionMode::PointMode");
        assert_eq!(
            EXEC_MODE_DEPTH_REPLACING, 12,
            "ExecutionMode::DepthReplacing"
        );
        assert_eq!(EXEC_MODE_LOCAL_SIZE, 17, "ExecutionMode::LocalSize");
        assert_eq!(EXEC_MODE_INPUT_POINTS, 19, "ExecutionMode::InputPoints");
        assert_eq!(EXEC_MODE_INPUT_LINES, 20, "ExecutionMode::InputLines");
        assert_eq!(
            EXEC_MODE_INPUT_LINES_ADJACENCY, 21,
            "ExecutionMode::InputLinesAdjacency"
        );
        assert_eq!(EXEC_MODE_TRIANGLES, 22, "ExecutionMode::Triangles");
        assert_eq!(
            EXEC_MODE_INPUT_TRIANGLES_ADJACENCY, 23,
            "ExecutionMode::InputTrianglesAdjacency"
        );
        assert_eq!(EXEC_MODE_QUADS, 24, "ExecutionMode::Quads");
        assert_eq!(EXEC_MODE_ISOLINES, 25, "ExecutionMode::Isolines");
        assert_eq!(
            EXEC_MODE_OUTPUT_VERTICES, 26,
            "ExecutionMode::OutputVertices"
        );
        assert_eq!(EXEC_MODE_OUTPUT_POINTS, 27, "ExecutionMode::OutputPoints");
        assert_eq!(
            EXEC_MODE_OUTPUT_LINE_STRIP, 28,
            "ExecutionMode::OutputLineStrip"
        );
        assert_eq!(
            EXEC_MODE_OUTPUT_TRIANGLE_STRIP, 29,
            "ExecutionMode::OutputTriangleStrip"
        );
        assert_eq!(
            EXEC_MODE_OUTPUT_LINES_EXT, 5269,
            "ExecutionMode::OutputLinesEXT"
        );
        assert_eq!(
            EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 5270,
            "ExecutionMode::OutputPrimitivesEXT"
        );
        assert_eq!(
            EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR, 5289,
            "ExecutionMode::DerivativeGroupQuadsKHR"
        );
        assert_eq!(
            EXEC_MODE_OUTPUT_TRIANGLES_EXT, 5298,
            "ExecutionMode::OutputTrianglesEXT"
        );
        assert_eq!(SC_UNIFORM_CONSTANT, 0, "StorageClass::UniformConstant");
        assert_eq!(SC_INPUT, 1, "StorageClass::Input");
        assert_eq!(SC_UNIFORM, 2, "StorageClass::Uniform");
        assert_eq!(SC_OUTPUT, 3, "StorageClass::Output");
        assert_eq!(SC_WORKGROUP, 4, "StorageClass::Workgroup");
        assert_eq!(SC_PRIVATE, 6, "StorageClass::Private");
        assert_eq!(SC_FUNCTION, 7, "StorageClass::Function");
        assert_eq!(SC_IMAGE, 11, "StorageClass::Image");
        assert_eq!(SC_STORAGE_BUFFER, 12, "StorageClass::StorageBuffer");
        assert_eq!(SC_CALLABLE_DATA_KHR, 5328, "StorageClass::CallableDataKHR");
        assert_eq!(
            SC_INCOMING_CALLABLE_DATA_KHR, 5329,
            "StorageClass::IncomingCallableDataKHR"
        );
        assert_eq!(SC_RAY_PAYLOAD_KHR, 5338, "StorageClass::RayPayloadKHR");
        assert_eq!(SC_HIT_ATTRIBUTE_KHR, 5339, "StorageClass::HitAttributeKHR");
        assert_eq!(
            SC_INCOMING_RAY_PAYLOAD_KHR, 5342,
            "StorageClass::IncomingRayPayloadKHR"
        );
        assert_eq!(
            SC_SHADER_RECORD_BUFFER_KHR, 5343,
            "StorageClass::ShaderRecordBufferKHR"
        );
        assert_eq!(
            SC_TASK_PAYLOAD_WORKGROUP_EXT, 5402,
            "StorageClass::TaskPayloadWorkgroupEXT"
        );
        assert_eq!(DEC_SPEC_ID, 1, "Decoration::SpecId");
        assert_eq!(DEC_BLOCK, 2, "Decoration::Block");
        assert_eq!(DEC_ARRAY_STRIDE, 6, "Decoration::ArrayStride");
        assert_eq!(DEC_BUILTIN, 11, "Decoration::BuiltIn");
        assert_eq!(DEC_FLAT, 14, "Decoration::Flat");
        assert_eq!(DEC_PATCH, 15, "Decoration::Patch");
        assert_eq!(DEC_LOCATION, 30, "Decoration::Location");
        assert_eq!(DEC_INDEX, 32, "Decoration::Index");
        assert_eq!(DEC_BINDING, 33, "Decoration::Binding");
        assert_eq!(DEC_DESCRIPTOR_SET, 34, "Decoration::DescriptorSet");
        assert_eq!(DEC_OFFSET, 35, "Decoration::Offset");
        assert_eq!(DEC_INVARIANT, 18, "Decoration::Invariant");
        assert_eq!(DEC_PER_PRIMITIVE_EXT, 5271, "Decoration::PerPrimitiveEXT");
        assert_eq!(DEC_NON_UNIFORM, 5300, "Decoration::NonUniform");
        assert_eq!(BUILTIN_POSITION, 0, "BuiltIn::Position");
        assert_eq!(BUILTIN_INSTANCE_ID, 6, "BuiltIn::InstanceId");
        assert_eq!(BUILTIN_PRIMITIVE_ID, 7, "BuiltIn::PrimitiveId");
        assert_eq!(BUILTIN_INVOCATION_ID, 8, "BuiltIn::InvocationId");
        assert_eq!(BUILTIN_TESS_LEVEL_OUTER, 11, "BuiltIn::TessLevelOuter");
        assert_eq!(BUILTIN_TESS_LEVEL_INNER, 12, "BuiltIn::TessLevelInner");
        assert_eq!(BUILTIN_TESS_COORD, 13, "BuiltIn::TessCoord");
        assert_eq!(BUILTIN_FRAG_COORD, 15, "BuiltIn::FragCoord");
        assert_eq!(BUILTIN_FRONT_FACING, 17, "BuiltIn::FrontFacing");
        assert_eq!(BUILTIN_SAMPLE_MASK, 20, "BuiltIn::SampleMask");
        assert_eq!(BUILTIN_FRAG_DEPTH, 22, "BuiltIn::FragDepth");
        assert_eq!(BUILTIN_WORKGROUP_ID, 26, "BuiltIn::WorkgroupId");
        assert_eq!(
            BUILTIN_LOCAL_INVOCATION_ID, 27,
            "BuiltIn::LocalInvocationId"
        );
        assert_eq!(
            BUILTIN_GLOBAL_INVOCATION_ID, 28,
            "BuiltIn::GlobalInvocationId"
        );
        assert_eq!(
            BUILTIN_LOCAL_INVOCATION_INDEX, 29,
            "BuiltIn::LocalInvocationIndex"
        );
        assert_eq!(BUILTIN_SUBGROUP_SIZE, 36, "BuiltIn::SubgroupSize");
        assert_eq!(
            BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, 41,
            "BuiltIn::SubgroupLocalInvocationId"
        );
        assert_eq!(BUILTIN_VERTEX_INDEX, 42, "BuiltIn::VertexIndex");
        assert_eq!(BUILTIN_INSTANCE_INDEX, 43, "BuiltIn::InstanceIndex");
        assert_eq!(
            BUILTIN_PRIMITIVE_POINT_INDICES_EXT, 5294,
            "BuiltIn::PrimitivePointIndicesEXT"
        );
        assert_eq!(
            BUILTIN_PRIMITIVE_LINE_INDICES_EXT, 5295,
            "BuiltIn::PrimitiveLineIndicesEXT"
        );
        assert_eq!(
            BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT, 5296,
            "BuiltIn::PrimitiveTriangleIndicesEXT"
        );
        assert_eq!(
            BUILTIN_CULL_PRIMITIVE_EXT, 5299,
            "BuiltIn::CullPrimitiveEXT"
        );
        assert_eq!(BUILTIN_LAUNCH_ID_KHR, 5319, "BuiltIn::LaunchIdKHR");
        assert_eq!(BUILTIN_LAUNCH_SIZE_KHR, 5320, "BuiltIn::LaunchSizeKHR");
        assert_eq!(
            BUILTIN_WORLD_RAY_ORIGIN_KHR, 5321,
            "BuiltIn::WorldRayOriginKHR"
        );
        assert_eq!(
            BUILTIN_WORLD_RAY_DIRECTION_KHR, 5322,
            "BuiltIn::WorldRayDirectionKHR"
        );
        assert_eq!(
            BUILTIN_OBJECT_RAY_ORIGIN_KHR, 5323,
            "BuiltIn::ObjectRayOriginKHR"
        );
        assert_eq!(
            BUILTIN_OBJECT_RAY_DIRECTION_KHR, 5324,
            "BuiltIn::ObjectRayDirectionKHR"
        );
        assert_eq!(BUILTIN_RAY_TMIN_KHR, 5325, "BuiltIn::RayTminKHR");
        assert_eq!(BUILTIN_RAY_TMAX_KHR, 5326, "BuiltIn::RayTmaxKHR");
        assert_eq!(
            BUILTIN_INSTANCE_CUSTOM_INDEX_KHR, 5327,
            "BuiltIn::InstanceCustomIndexKHR"
        );
        assert_eq!(
            BUILTIN_OBJECT_TO_WORLD_KHR, 5330,
            "BuiltIn::ObjectToWorldKHR"
        );
        assert_eq!(
            BUILTIN_WORLD_TO_OBJECT_KHR, 5331,
            "BuiltIn::WorldToObjectKHR"
        );
        assert_eq!(BUILTIN_HIT_KIND_KHR, 5333, "BuiltIn::HitKindKHR");
        assert_eq!(
            BUILTIN_INCOMING_RAY_FLAGS_KHR, 5351,
            "BuiltIn::IncomingRayFlagsKHR"
        );
        assert_eq!(
            BUILTIN_RAY_GEOMETRY_INDEX_KHR, 5352,
            "BuiltIn::RayGeometryIndexKHR"
        );
        assert_eq!(SCOPE_DEVICE, 1, "Scope::Device");
        assert_eq!(SCOPE_WORKGROUP, 2, "Scope::Workgroup");
        assert_eq!(SCOPE_SUBGROUP, 3, "Scope::Subgroup");
        assert_eq!(GROUP_OP_REDUCE, 0, "GroupOperation::Reduce");
        assert_eq!(GROUP_OP_EXCLUSIVE_SCAN, 2, "GroupOperation::ExclusiveScan");
        assert_eq!(
            SEMANTICS_ACQUIRE_RELEASE, 0x0008,
            "MemorySemantics::AcquireRelease"
        );
        assert_eq!(
            SEMANTICS_UNIFORM_MEMORY, 0x0040,
            "MemorySemantics::UniformMemory"
        );
        assert_eq!(
            SEMANTICS_WORKGROUP_MEMORY, 0x0100,
            "MemorySemantics::WorkgroupMemory"
        );
        assert_eq!(
            SEMANTICS_IMAGE_MEMORY, 0x0800,
            "MemorySemantics::ImageMemory"
        );
        assert_eq!(
            SEMANTICS_ACQUIRE_RELEASE_WORKGROUP, 0x0108,
            "MemorySemantics::AcquireRelease|WorkgroupMemory"
        );
        assert_eq!(IMAGE_OPERAND_BIAS, 0x0001, "ImageOperands::Bias");
        assert_eq!(IMAGE_OPERAND_LOD, 0x0002, "ImageOperands::Lod");
        assert_eq!(IMAGE_OPERAND_GRAD, 0x0004, "ImageOperands::Grad");
        assert_eq!(
            IMAGE_OPERAND_CONST_OFFSET, 0x0008,
            "ImageOperands::ConstOffset"
        );
        assert_eq!(IMAGE_OPERAND_OFFSET, 0x0010, "ImageOperands::Offset");
        assert_eq!(IMAGE_OPERAND_SAMPLE, 0x0040, "ImageOperands::Sample");
        assert_eq!(IMAGE_OPERAND_MIN_LOD, 0x0080, "ImageOperands::MinLod");
        assert_eq!(
            RAY_QUERY_INTERSECTION_CANDIDATE, 0,
            "RayQueryIntersection::Candidate"
        );
        assert_eq!(
            RAY_QUERY_INTERSECTION_COMMITTED, 1,
            "RayQueryIntersection::Committed"
        );
    }
}
