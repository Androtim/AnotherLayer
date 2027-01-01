//! Direct pure-Rust HLSL AST -> SPIR-V 1.5 compiler for DirectX 12 Ultimate stages:
//! - Mesh Shaders (`ms_6_5` / `ms_6_6`) -> `SPV_EXT_mesh_shader` (`MeshEXT`)
//! - Amplification / Task Shaders (`as_6_5` / `as_6_6`) -> `SPV_EXT_mesh_shader` (`TaskEXT`)
//! - DXR 1.0/1.1 Ray-Tracing Shader Libraries (`lib_6_3` / `lib_6_5` / `lib_6_6`) -> `SPV_KHR_ray_tracing`
//!   (`RayGenerationKHR`, `IntersectionKHR`, `AnyHitKHR`, `ClosestHitKHR`, `MissKHR`, `CallableKHR`)

use std::collections::{BTreeMap, BTreeSet};

use super::ast::*;
use super::lower::{peel_descriptor_heap_index, peel_non_uniform, peel_typed_descriptor_heap};
use super::parser::dxr_builtin_const_u32;
use super::{HlslCompileError, ShaderStageKind, ShaderTarget};
use crate::dxbc::{DxbcBindingKind, DxbcSpirvBinding};
use crate::ir::ShaderStage;
use crate::sm5_spirv::{
    spirv_binding_for_cbv, spirv_binding_for_sampler, spirv_binding_for_srv, spirv_binding_for_uav,
    spirv_binding_for_uav_counter, MSAA_STANDARD_POS_16, MSAA_STANDARD_POS_2, MSAA_STANDARD_POS_4,
    MSAA_STANDARD_POS_8, SPIRV_BINDING_BINDLESS_BUF_ARRAY, SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
    SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY, SPIRV_BINDING_BINDLESS_TEX_ARRAY,
};
use crate::spirv::{validate_spirv, SpirvCompileResult, SPIRV_MAGIC, SPIRV_VERSION_1_5};

// ============================================================================
// SPIR-V 1.5 Spec Constants (aligned with `spirv.rs` / `dxil.rs`)
// ============================================================================

const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_FLOAT16: u32 = 9;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT64_IMAGE_EXT: u32 = 5016;
const CAP_INT16: u32 = 22;
const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_IMAGE_MS_ARRAY: u32 = 48;
const CAP_MIN_LOD: u32 = 42;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAP_MULTI_VIEW: u32 = 4439;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5304;
const CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5305;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5311;
const CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5312;

const ADDR_MODEL_LOGICAL: u32 = 0;
const MEM_MODEL_GLSL450: u32 = 1;

const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_IMAGE: u32 = 11;
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

const DEC_SPEC_ID: u32 = 1;
const DEC_BLOCK: u32 = 2;
const DEC_ROW_MAJOR: u32 = 4;
const DEC_COL_MAJOR: u32 = 5;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_MATRIX_STRIDE: u32 = 7;
const DEC_BUILTIN: u32 = 11;
const DEC_VOLATILE: u32 = 21;
const DEC_FLAT: u32 = 14;
const DEC_INVARIANT: u32 = 15;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const DEC_NON_UNIFORM: u32 = 5300;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_INSTANCE_ID: u32 = 6;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_VIEW_INDEX: u32 = 4440;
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

const DIM_1D: u32 = 0;
const DIM_2D: u32 = 1;
const DIM_3D: u32 = 2;
const DIM_CUBE: u32 = 3;
const DIM_BUFFER: u32 = 5;
const IMAGE_FORMAT_UNKNOWN: u32 = 0;
const IMAGE_FORMAT_RGBA32F: u32 = 1;
const IMAGE_FORMAT_R32F: u32 = 3;
const IMAGE_FORMAT_RGBA32I: u32 = 17;
const IMAGE_FORMAT_RGBA32UI: u32 = 22;
const IMAGE_FORMAT_R32I: u32 = 24;
const IMAGE_FORMAT_R32UI: u32 = 33;
const IMAGE_FORMAT_R64UI: u32 = 40;
const IMAGE_FORMAT_R64I: u32 = 41;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const GROUP_OP_REDUCE: u32 = 0;
const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;
const MEM_SEM_ACQUIRE_RELEASE: u32 = 0x8;
const MEM_SEM_UNIFORM_MEM: u32 = 0x40;
const MEM_SEM_WORKGROUP_MEM: u32 = 0x100;
const MEM_SEM_IMAGE_MEM: u32 = 0x800;

const IMAGE_OPERAND_BIAS: u32 = 0x1;
const IMAGE_OPERAND_LOD: u32 = 0x2;
const IMAGE_OPERAND_GRAD: u32 = 0x4;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x8;
const IMAGE_OPERAND_OFFSET: u32 = 0x10;
const IMAGE_OPERAND_CONST_OFFSETS: u32 = 0x20;
const IMAGE_OPERAND_SAMPLE: u32 = 0x40;
const IMAGE_OPERAND_MIN_LOD: u32 = 0x80;

// Core SPIR-V opcodes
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
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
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
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_TRANSPOSE: u16 = 84;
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
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_F_NEGATE: u16 = 127;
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
const OP_S_MOD: u16 = 138;
const OP_F_REM: u16 = 140;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_MATRIX_TIMES_SCALAR: u16 = 143;
const OP_VECTOR_TIMES_MATRIX: u16 = 144;
const OP_MATRIX_TIMES_VECTOR: u16 = 145;
const OP_MATRIX_TIMES_MATRIX: u16 = 146;
const OP_DOT: u16 = 148;
const OP_ANY: u16 = 154;
const OP_ALL: u16 = 155;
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
const OP_F_ORD_NOT_EQUAL: u16 = 182;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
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

// SPV_KHR_ray_tracing / SPV_EXT_mesh_shader opcodes
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;

// GLSL.std.450 extended instruction IDs
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_F_ABS: u32 = 4;
const GLSL_S_ABS: u32 = 5;
const GLSL_F_SIGN: u32 = 6;
const GLSL_S_SIGN: u32 = 7;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_RADIANS: u32 = 11;
const GLSL_DEGREES: u32 = 12;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_TAN: u32 = 15;
const GLSL_ASIN: u32 = 16;
const GLSL_ACOS: u32 = 17;
const GLSL_ATAN: u32 = 18;
const GLSL_SINH: u32 = 19;
const GLSL_COSH: u32 = 20;
const GLSL_TANH: u32 = 21;
const GLSL_ATAN2: u32 = 25;
const GLSL_POW: u32 = 26;
const GLSL_EXP: u32 = 27;
const GLSL_LOG: u32 = 28;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_DETERMINANT: u32 = 33;
const GLSL_F_MIN: u32 = 37;
const GLSL_U_MIN: u32 = 38;
const GLSL_S_MIN: u32 = 39;
const GLSL_F_MAX: u32 = 40;
const GLSL_U_MAX: u32 = 41;
const GLSL_S_MAX: u32 = 42;
const GLSL_F_CLAMP: u32 = 43;
const GLSL_U_CLAMP: u32 = 44;
const GLSL_S_CLAMP: u32 = 45;
const GLSL_F_MIX: u32 = 46;
const GLSL_STEP: u32 = 48;
const GLSL_SMOOTH_STEP: u32 = 49;
const GLSL_FMA: u32 = 50;
const GLSL_FREXP_STRUCT: u32 = 52;
const GLSL_LDEXP: u32 = 53;
const GLSL_UNPACK_HALF2X16: u32 = 62;
const GLSL_PACK_HALF2X16: u32 = 58;
const GLSL_LENGTH: u32 = 66;
const GLSL_DISTANCE: u32 = 67;
const GLSL_CROSS: u32 = 68;
const GLSL_NORMALIZE: u32 = 69;
const GLSL_REFLECT: u32 = 71;
const GLSL_REFRACT: u32 = 72;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_U_MSB: u32 = 75;
const GLSL_FIND_S_MSB: u32 = 74;

// ============================================================================
// Minimal SPIR-V Module Builder
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StructLayout {
    None,
    Uniform,
    Storage,
}

impl StructLayout {
    fn for_sc(sc: u32) -> Self {
        match sc {
            SC_UNIFORM => Self::Uniform,
            SC_STORAGE_BUFFER => Self::Storage,
            _ => Self::None,
        }
    }
}

fn unwrap_array_ty(mut ty: &Ty) -> &Ty {
    while let Ty::Array(inner, _) = ty {
        ty = inner;
    }
    ty
}

struct SpvBuilder {
    next_id: u32,
    caps: BTreeSet<u32>,
    exts: BTreeSet<String>,
    ext_glsl: u32,
    entry_points: Vec<Vec<u32>>,
    exec_modes: Vec<Vec<u32>>,
    annotations: Vec<u32>,
    types_globals: Vec<u32>,
    functions: Vec<u32>,
    // Cached types & constants
    t_void: u32,
    t_bool: u32,
    t_i32: u32,
    t_u32: u32,
    t_i16: u32,
    t_u16: u32,
    t_f16: u32,
    t_f32: u32,
    t_f64: u32,
    t_i64: u32,
    t_u64: u32,
    t_accel: Option<u32>,
    vec_types: BTreeMap<(u32, u8), u32>,
    mat_types: BTreeMap<(u32, u8), u32>,
    arr_types: BTreeMap<(u32, u32, Option<u32>), u32>,
    rt_arr_types: BTreeMap<(u32, u32), u32>,
    ptr_types: BTreeMap<(u32, u32), u32>,
    fn_types: BTreeMap<(u32, Vec<u32>), u32>,
    struct_types: BTreeMap<(String, StructLayout), u32>,
    image_types: BTreeMap<(u32, u32, u32, u32, u32, u32), u32>,
    t_sampler: Option<u32>,
    sampled_img_types: BTreeMap<u32, u32>,
    c_true: Option<u32>,
    c_false: Option<u32>,
    c_u32: BTreeMap<u32, u32>,
    c_i32: BTreeMap<i32, u32>,
    c_u16: BTreeMap<u16, u32>,
    c_i16: BTreeMap<i16, u32>,
    c_u64: BTreeMap<u64, u32>,
    c_i64: BTreeMap<i64, u32>,
    c_f32: BTreeMap<u32, u32>,
    c_f16: BTreeMap<u16, u32>,
    c_f64: BTreeMap<u64, u32>,
    c_null: BTreeMap<u32, u32>,
}

fn encode_str_words(s: &str) -> Vec<u32> {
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

fn push_inst(buf: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    buf.push((wc << 16) | (op as u32));
    buf.extend_from_slice(ops);
}

impl SpvBuilder {
    fn new() -> Self {
        let mut b = Self {
            next_id: 1,
            caps: BTreeSet::new(),
            exts: BTreeSet::new(),
            ext_glsl: 0,
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            annotations: Vec::new(),
            types_globals: Vec::new(),
            functions: Vec::new(),
            t_void: 0,
            t_bool: 0,
            t_i32: 0,
            t_u32: 0,
            t_i16: 0,
            t_u16: 0,
            t_f16: 0,
            t_f32: 0,
            t_f64: 0,
            t_i64: 0,
            t_u64: 0,
            t_accel: None,
            vec_types: BTreeMap::new(),
            mat_types: BTreeMap::new(),
            arr_types: BTreeMap::new(),
            rt_arr_types: BTreeMap::new(),
            ptr_types: BTreeMap::new(),
            fn_types: BTreeMap::new(),
            struct_types: BTreeMap::new(),
            image_types: BTreeMap::new(),
            t_sampler: None,
            sampled_img_types: BTreeMap::new(),
            c_true: None,
            c_false: None,
            c_u32: BTreeMap::new(),
            c_i32: BTreeMap::new(),
            c_u16: BTreeMap::new(),
            c_i16: BTreeMap::new(),
            c_u64: BTreeMap::new(),
            c_i64: BTreeMap::new(),
            c_f32: BTreeMap::new(),
            c_f16: BTreeMap::new(),
            c_f64: BTreeMap::new(),
            c_null: BTreeMap::new(),
        };
        b.caps.insert(CAP_SHADER);
        b.ext_glsl = b.alloc();
        b.t_void = b.alloc();
        push_inst(&mut b.types_globals, OP_TYPE_VOID, &[b.t_void]);
        b.t_bool = b.alloc();
        push_inst(&mut b.types_globals, OP_TYPE_BOOL, &[b.t_bool]);
        b.t_i32 = b.alloc();
        push_inst(&mut b.types_globals, OP_TYPE_INT, &[b.t_i32, 32, 1]);
        b.t_u32 = b.alloc();
        push_inst(&mut b.types_globals, OP_TYPE_INT, &[b.t_u32, 32, 0]);
        b.t_f32 = b.alloc();
        push_inst(&mut b.types_globals, OP_TYPE_FLOAT, &[b.t_f32, 32]);
        b
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn dec(&mut self, target: u32, d: u32, args: &[u32]) {
        let mut ops = Vec::with_capacity(2 + args.len());
        ops.push(target);
        ops.push(d);
        ops.extend_from_slice(args);
        push_inst(&mut self.annotations, OP_DECORATE, &ops);
    }

    fn member_dec(&mut self, target: u32, member: u32, d: u32, args: &[u32]) {
        let mut ops = Vec::with_capacity(3 + args.len());
        ops.push(target);
        ops.push(member);
        ops.push(d);
        ops.extend_from_slice(args);
        push_inst(&mut self.annotations, OP_MEMBER_DECORATE, &ops);
    }

    fn t_vec(&mut self, elem_spv: u32, n: u8) -> u32 {
        if let Some(&id) = self.vec_types.get(&(elem_spv, n)) {
            return id;
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_VECTOR,
            &[id, elem_spv, n as u32],
        );
        self.vec_types.insert((elem_spv, n), id);
        id
    }

    fn t_mat(&mut self, col_vec_spv: u32, cols: u8) -> u32 {
        if let Some(&id) = self.mat_types.get(&(col_vec_spv, cols)) {
            return id;
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_MATRIX,
            &[id, col_vec_spv, cols as u32],
        );
        self.mat_types.insert((col_vec_spv, cols), id);
        id
    }

    fn t_arr(&mut self, elem_spv: u32, len: u32, stride: Option<u32>) -> u32 {
        let len = len.max(1);
        if let Some(&id) = self.arr_types.get(&(elem_spv, len, stride)) {
            return id;
        }
        let len_id = self.const_u32(len);
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_ARRAY,
            &[id, elem_spv, len_id],
        );
        if let Some(s) = stride {
            self.dec(id, DEC_ARRAY_STRIDE, &[s]);
        }
        self.arr_types.insert((elem_spv, len, stride), id);
        id
    }

    fn t_rt_arr(&mut self, elem_spv: u32, stride: u32) -> u32 {
        if let Some(&id) = self.rt_arr_types.get(&(elem_spv, stride)) {
            return id;
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[id, elem_spv],
        );
        self.dec(id, DEC_ARRAY_STRIDE, &[stride]);
        self.rt_arr_types.insert((elem_spv, stride), id);
        id
    }

    fn t_rt_arr_unstrided(&mut self, elem_spv: u32) -> u32 {
        if let Some(&id) = self.rt_arr_types.get(&(elem_spv, 0)) {
            return id;
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[id, elem_spv],
        );
        self.rt_arr_types.insert((elem_spv, 0), id);
        id
    }

    fn t_ptr(&mut self, sc: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ptr_types.get(&(sc, pointee)) {
            return id;
        }
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_TYPE_POINTER, &[id, sc, pointee]);
        self.ptr_types.insert((sc, pointee), id);
        id
    }

    fn t_fn(&mut self, ret: u32, params: Vec<u32>) -> u32 {
        if let Some(&id) = self.fn_types.get(&(ret, params.clone())) {
            return id;
        }
        let id = self.alloc();
        let mut ops = Vec::with_capacity(2 + params.len());
        ops.push(id);
        ops.push(ret);
        ops.extend_from_slice(&params);
        push_inst(&mut self.types_globals, OP_TYPE_FUNCTION, &ops);
        self.fn_types.insert((ret, params), id);
        id
    }

    fn t_accel(&mut self) -> u32 {
        if let Some(id) = self.t_accel {
            return id;
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_ACCELERATION_STRUCTURE_KHR,
            &[id],
        );
        self.t_accel = Some(id);
        id
    }

    fn t_image(
        &mut self,
        sampled_ty: u32,
        dim: u32,
        arrayed: u32,
        sampled_flag: u32,
        fmt: u32,
    ) -> u32 {
        self.t_image_ms(sampled_ty, dim, arrayed, 0, sampled_flag, fmt)
    }

    fn t_image_ms(
        &mut self,
        sampled_ty: u32,
        dim: u32,
        arrayed: u32,
        ms: u32,
        sampled_flag: u32,
        fmt: u32,
    ) -> u32 {
        let key = (sampled_ty, dim, arrayed, ms, sampled_flag, fmt);
        if let Some(&id) = self.image_types.get(&key) {
            return id;
        }
        if dim == DIM_1D && sampled_flag == 1 {
            self.caps.insert(CAP_SAMPLED_1D);
        } else if dim == DIM_1D && sampled_flag == 2 {
            self.caps.insert(CAP_IMAGE_1D);
        }
        if dim == DIM_CUBE && arrayed == 1 {
            self.caps.insert(CAP_SAMPLED_CUBE_ARRAY);
            if sampled_flag == 2 {
                self.caps.insert(CAP_IMAGE_CUBE_ARRAY);
            }
        }
        if ms == 1 && arrayed == 1 {
            self.caps.insert(CAP_IMAGE_MS_ARRAY);
        }
        if fmt == IMAGE_FORMAT_R64UI || fmt == IMAGE_FORMAT_R64I {
            self.caps.insert(CAP_INT64);
            self.caps.insert(CAP_INT64_IMAGE_EXT);
            self.exts.insert("SPV_EXT_shader_image_int64".to_owned());
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_IMAGE,
            &[id, sampled_ty, dim, 0, arrayed, ms, sampled_flag, fmt],
        );
        self.image_types.insert(key, id);
        id
    }

    fn t_sampler(&mut self) -> u32 {
        if let Some(id) = self.t_sampler {
            return id;
        }
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_TYPE_SAMPLER, &[id]);
        self.t_sampler = Some(id);
        id
    }

    fn t_sampled_img(&mut self, img_ty: u32) -> u32 {
        if let Some(&id) = self.sampled_img_types.get(&img_ty) {
            return id;
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[id, img_ty],
        );
        self.sampled_img_types.insert(img_ty, id);
        id
    }

    fn const_bool(&mut self, v: bool) -> u32 {
        if v {
            if let Some(id) = self.c_true {
                return id;
            }
            let id = self.alloc();
            push_inst(
                &mut self.types_globals,
                OP_CONSTANT_TRUE,
                &[self.t_bool, id],
            );
            self.c_true = Some(id);
            id
        } else {
            if let Some(id) = self.c_false {
                return id;
            }
            let id = self.alloc();
            push_inst(
                &mut self.types_globals,
                OP_CONSTANT_FALSE,
                &[self.t_bool, id],
            );
            self.c_false = Some(id);
            id
        }
    }

    fn ensure_f16(&mut self) -> u32 {
        if self.t_f16 != 0 {
            return self.t_f16;
        }
        self.caps.insert(CAP_FLOAT16);
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_TYPE_FLOAT, &[id, 16]);
        self.t_f16 = id;
        id
    }

    fn const_f16_bits(&mut self, bits: u16) -> u32 {
        if let Some(&id) = self.c_f16.get(&bits) {
            return id;
        }
        let t = self.ensure_f16();
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_CONSTANT,
            &[t, id, u32::from(bits)],
        );
        self.c_f16.insert(bits, id);
        id
    }

    fn ensure_f64(&mut self) -> u32 {
        if self.t_f64 != 0 {
            return self.t_f64;
        }
        self.caps.insert(CAP_FLOAT64);
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_TYPE_FLOAT, &[id, 64]);
        self.t_f64 = id;
        id
    }

    fn ensure_u64(&mut self) -> u32 {
        if self.t_u64 != 0 {
            return self.t_u64;
        }
        self.caps.insert(CAP_INT64);
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_TYPE_INT, &[id, 64, 0]);
        self.t_u64 = id;
        id
    }

    fn ensure_i64(&mut self) -> u32 {
        if self.t_i64 != 0 {
            return self.t_i64;
        }
        self.caps.insert(CAP_INT64);
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_TYPE_INT, &[id, 64, 1]);
        self.t_i64 = id;
        id
    }

    fn ensure_u16(&mut self) -> u32 {
        if self.t_u16 != 0 {
            return self.t_u16;
        }
        self.caps.insert(CAP_INT16);
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_TYPE_INT, &[id, 16, 0]);
        self.t_u16 = id;
        id
    }

    fn ensure_i16(&mut self) -> u32 {
        if self.t_i16 != 0 {
            return self.t_i16;
        }
        self.caps.insert(CAP_INT16);
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_TYPE_INT, &[id, 16, 1]);
        self.t_i16 = id;
        id
    }

    fn const_u16(&mut self, v: u16) -> u32 {
        if let Some(&id) = self.c_u16.get(&v) {
            return id;
        }
        let t = self.ensure_u16();
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_CONSTANT, &[t, id, u32::from(v)]);
        self.c_u16.insert(v, id);
        id
    }

    fn const_i16(&mut self, v: i16) -> u32 {
        if let Some(&id) = self.c_i16.get(&v) {
            return id;
        }
        let t = self.ensure_i16();
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_CONSTANT,
            &[t, id, u32::from(v as u16)],
        );
        self.c_i16.insert(v, id);
        id
    }

    fn const_u64(&mut self, v: u64) -> u32 {
        if let Some(&id) = self.c_u64.get(&v) {
            return id;
        }
        let t = self.ensure_u64();
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_CONSTANT,
            &[t, id, v as u32, (v >> 32) as u32],
        );
        self.c_u64.insert(v, id);
        id
    }

    fn const_f64_bits(&mut self, bits: u64) -> u32 {
        if let Some(&id) = self.c_f64.get(&bits) {
            return id;
        }
        let t = self.ensure_f64();
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_CONSTANT,
            &[t, id, bits as u32, (bits >> 32) as u32],
        );
        self.c_f64.insert(bits, id);
        id
    }

    fn const_i64(&mut self, v: i64) -> u32 {
        if let Some(&id) = self.c_i64.get(&v) {
            return id;
        }
        let t = self.ensure_i64();
        let bits = v as u64;
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_CONSTANT,
            &[t, id, bits as u32, (bits >> 32) as u32],
        );
        self.c_i64.insert(v, id);
        id
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.c_u32.get(&v) {
            return id;
        }
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_CONSTANT, &[self.t_u32, id, v]);
        self.c_u32.insert(v, id);
        id
    }

    fn const_i32(&mut self, v: i32) -> u32 {
        if let Some(&id) = self.c_i32.get(&v) {
            return id;
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_CONSTANT,
            &[self.t_i32, id, v as u32],
        );
        self.c_i32.insert(v, id);
        id
    }

    fn const_f32(&mut self, v: f32) -> u32 {
        let bits = v.to_bits();
        if let Some(&id) = self.c_f32.get(&bits) {
            return id;
        }
        let id = self.alloc();
        push_inst(
            &mut self.types_globals,
            OP_CONSTANT,
            &[self.t_f32, id, bits],
        );
        self.c_f32.insert(bits, id);
        id
    }

    fn const_null(&mut self, ty_id: u32) -> u32 {
        if let Some(&id) = self.c_null.get(&ty_id) {
            return id;
        }
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_CONSTANT_NULL, &[ty_id, id]);
        self.c_null.insert(ty_id, id);
        id
    }

    fn global_var(&mut self, sc: u32, pointee: u32) -> u32 {
        let ptr_ty = self.t_ptr(sc, pointee);
        let id = self.alloc();
        push_inst(&mut self.types_globals, OP_VARIABLE, &[ptr_ty, id, sc]);
        id
    }

    fn finish(self) -> Vec<u32> {
        let mut words = Vec::with_capacity(
            5 + self.caps.len() * 2
                + self.exts.len() * 8
                + self.annotations.len()
                + self.types_globals.len()
                + self.functions.len(),
        );
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_5);
        words.push(0x000A_1000);
        words.push(self.next_id);
        words.push(0);

        for &cap in &self.caps {
            push_inst(&mut words, OP_CAPABILITY, &[cap]);
        }
        for ext in &self.exts {
            let sw = encode_str_words(ext);
            push_inst(&mut words, OP_EXTENSION, &sw);
        }
        {
            let mut ops = vec![self.ext_glsl];
            ops.extend(encode_str_words("GLSL.std.450"));
            push_inst(&mut words, OP_EXT_INST_IMPORT, &ops);
        }
        push_inst(
            &mut words,
            OP_MEMORY_MODEL,
            &[ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450],
        );
        for ep in &self.entry_points {
            push_inst(&mut words, OP_ENTRY_POINT, ep);
        }
        for em in &self.exec_modes {
            push_inst(&mut words, OP_EXECUTION_MODE, em);
        }
        words.extend_from_slice(&self.annotations);
        words.extend_from_slice(&self.types_globals);
        words.extend_from_slice(&self.functions);
        words
    }
}

// ============================================================================
// Compiler State & Types
// ============================================================================

#[derive(Debug, Clone)]
struct StructFieldInfo {
    ty: Ty,
    name: String,
    semantic: Option<Semantic>,
    packoffset: Option<(u32, u8)>,
}

#[derive(Debug, Clone)]
enum UniformMemberLayout {
    Direct(u32),
    UnpackedScalars { first: u32, count: u32 },
}

#[derive(Debug, Clone)]
struct StructInfo {
    fields: Vec<StructFieldInfo>,
}

fn rw_image_format(elem_ty: &Ty) -> u32 {
    match elem_ty {
        Ty::Scalar(ScalarTy::Uint) => IMAGE_FORMAT_R32UI,
        Ty::Scalar(ScalarTy::Int) => IMAGE_FORMAT_R32I,
        Ty::Scalar(ScalarTy::Uint64) => IMAGE_FORMAT_R64UI,
        Ty::Scalar(ScalarTy::Int64) => IMAGE_FORMAT_R64I,
        Ty::Scalar(ScalarTy::Float) => IMAGE_FORMAT_R32F,
        _ => match elem_ty.scalar_kind().unwrap_or(ScalarTy::Float) {
            ScalarTy::Uint => IMAGE_FORMAT_RGBA32UI,
            ScalarTy::Int => IMAGE_FORMAT_RGBA32I,
            _ => IMAGE_FORMAT_RGBA32F,
        },
    }
}

fn rw_image_format_for_dim(elem_ty: &Ty, dim: u32) -> u32 {
    if dim == DIM_BUFFER {
        match elem_ty.scalar_kind().unwrap_or(ScalarTy::Float) {
            ScalarTy::Uint => IMAGE_FORMAT_RGBA32UI,
            ScalarTy::Int => IMAGE_FORMAT_RGBA32I,
            ScalarTy::Uint64 => IMAGE_FORMAT_R64UI,
            ScalarTy::Int64 => IMAGE_FORMAT_R64I,
            _ => IMAGE_FORMAT_RGBA32F,
        }
    } else {
        rw_image_format(elem_ty)
    }
}

fn tex_sample_coord_comps(dim: u32, arrayed: u32) -> u8 {
    match (dim, arrayed) {
        (DIM_1D, 0) => 1,
        (DIM_1D, _) | (DIM_2D, 0) => 2,
        (DIM_2D, _) | (DIM_3D, _) | (DIM_CUBE, 0) => 3,
        _ => 4,
    }
}

fn tex_size_comps(dim: u32, arrayed: u32) -> u8 {
    match (dim, arrayed) {
        (DIM_1D, 0) => 1,
        (DIM_1D, _) | (DIM_2D, 0) | (DIM_CUBE, 0) => 2,
        _ => 3,
    }
}

fn tex_grad_offset_comps(dim: u32) -> (u8, u8) {
    match dim {
        DIM_1D => (1, 1),
        DIM_2D => (2, 2),
        DIM_3D => (3, 3),
        DIM_CUBE => (3, 0),
        _ => (2, 2),
    }
}

#[derive(Debug, Clone)]
enum ResourceBindingInfo {
    CBuffer {
        var_id: u32,
        fields: Vec<(String, Ty, UniformMemberLayout)>,
        single_value: bool,
    },
    StructuredBuf {
        var_id: u32,
        elem_ty: Ty,
        stride: u32,
        rw: bool,
        counter_var_id: Option<u32>,
    },
    ByteAddressBuf {
        var_id: u32,
        rw: bool,
        space: u32,
        spv_bind: u32,
    },
    Texture {
        var_id: u32,
        elem_ty: Ty,
        dim: u32,
        arrayed: u32,
        ms: u32,
    },
    RwTexture {
        var_id: u32,
        elem_ty: Ty,
        dim: u32,
        arrayed: u32,
        coord_comps: u8,
    },
    TypedBuf {
        var_id: u32,
        elem_ty: Ty,
        rw: bool,
    },
    Sampler {
        var_id: u32,
    },
    AccelStruct {
        var_id: u32,
    },
}

#[derive(Debug, Clone)]
struct ResourceArrayInfo {
    arr_var: u32,
    elem_spv: u32,
    sc: u32,
    template: ResourceBindingInfo,
    dyn_cap: u32,
    non_uniform_cap: u32,
    space: u32,
    spv_bind: u32,
    rw: bool,
}

#[derive(Debug, Clone)]
struct FlatMeshField {
    path: Vec<String>,
    ty: Ty,
    semantic: Option<Semantic>,
}

#[derive(Debug, Clone)]
struct MeshFieldOut {
    path: Vec<String>,
    ty: Ty,
    var_id: u32,
    is_position: bool,
}

#[derive(Debug, Clone)]
enum LValue {
    Ptr {
        id: u32,
        ty: Ty,
        sc: u32,
    },
    Swizzle {
        ptr_id: u32,
        vec_ty: Ty,
        comps: Vec<u8>,
    },
    MeshOutArray {
        is_prim: bool,
    },
    MeshOutElem {
        is_prim: bool,
        idx_id: u32,
        path: Vec<String>,
    },
    ImageElem {
        img_var: u32,
        elem_ty: Ty,
        dim: u32,
        arrayed: u32,
        coord_id: u32,
        mask: Option<Vec<u8>>,
    },
    MatRow {
        ptr_id: u32,
        sc: u32,
        elem: ScalarTy,
        rows: u8,
        cols: u8,
        row_id: u32,
        mask: Option<Vec<u8>>,
    },
    UniformUnpacked {
        base_ptr: u32,
        first_member: u32,
        count: u32,
        ty: Ty,
        mask: Option<Vec<u8>>,
    },
}

#[derive(Debug, Clone)]
struct Val {
    id: u32,
    ty: Ty,
}

#[derive(Debug, Clone)]
struct LocalVar {
    ptr_id: u32,
    ty: Ty,
    sc: u32,
    mesh_out_arr: Option<bool>, // Some(false) = vertices, Some(true) = primitives
}

#[derive(Debug, Clone, Copy)]
enum CfCtx {
    Loop { cont_label: u32, break_label: u32 },
    Switch { break_label: u32 },
}

impl CfCtx {
    const fn break_label(self) -> u32 {
        match self {
            Self::Loop { break_label, .. } | Self::Switch { break_label } => break_label,
        }
    }
}

#[derive(Debug, Clone)]
struct InlineRetCtx {
    ret_ptr: u32,
    ret_ty: Ty,
    ret_flag: u32,
    needs_flag: bool,
    merge_lbl: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MeshTopo {
    Triangle,
    Line,
    Point,
}

struct Compiler<'a> {
    source_name: &'a str,
    stage: ShaderStage,
    exec_model: u32,
    spv: SpvBuilder,
    structs: BTreeMap<String, StructInfo>,
    functions: BTreeMap<String, FunctionDecl>,
    globals: BTreeMap<String, GlobalVarDecl>,
    const_eval_ints: BTreeMap<String, i64>,
    resources: BTreeMap<String, ResourceBindingInfo>,
    resource_arrays: BTreeMap<String, ResourceArrayInfo>,
    bindless_vars: BTreeMap<String, ResourceArrayInfo>,
    used_bindless_bindings: BTreeSet<(u32, u32)>,
    non_uniform_ids: BTreeSet<u32>,
    non_uniform_vars: BTreeSet<String>,
    ro_storage_bufs: BTreeSet<u32>,
    cbuffer_field_map: BTreeMap<String, (u32, UniformMemberLayout, Ty)>, // field_name -> (cb_var_id, layout, ty)
    uniform_struct_fields: BTreeMap<String, Vec<UniformMemberLayout>>,
    groupshared_vars: BTreeMap<String, (u32, Ty, u32)>, // name -> (var_id, ty, storage_class)
    bindings: Vec<DxbcSpirvBinding>,
    interface_vars: BTreeSet<u32>,
    // Mesh/Task state
    workgroup_size: [u32; 3],
    mesh_topo: MeshTopo,
    mesh_max_verts: u32,
    mesh_max_prims: u32,
    mesh_vert_fields: Vec<MeshFieldOut>,
    mesh_prim_fields: Vec<MeshFieldOut>,
    mesh_indices_var: Option<(u32, Ty)>,
    mesh_payload_param: Option<(String, u32, Ty)>,
    task_payload_var: Option<(String, u32, Ty)>,
    // DXR state
    incoming_payload_var: Option<(String, u32, Ty)>,
    incoming_callable_var: Option<(String, u32, Ty)>,
    hit_attr_var: Option<(String, u32, Ty)>,
    ray_payload_globals: BTreeMap<String, (u32, Ty)>, // struct type key -> (global var id, ty)
    callable_data_globals: BTreeMap<String, (u32, Ty)>, // struct type key -> (global var id, ty)
    uav_buf_u64_vars: BTreeMap<u32, u32>,             // var_id -> aliased u64 SSBO var_id
    uav_buf_u32_vars: BTreeMap<u32, u32>,             // var_id -> aliased u32 SSBO var_id
    storage_buf_bindings: BTreeMap<u32, (u32, u32)>,  // var_id -> (space, spv_bind)
    builtin_vars: BTreeMap<u32, u32>,                 // builtin_id -> var_id
    // Current function emission buffers
    fn_vars: Vec<u32>,
    fn_body: Vec<u32>,
    terminated: bool,
    scopes: Vec<BTreeMap<String, LocalVar>>,
    res_alias_scopes: Vec<BTreeMap<String, ResourceBindingInfo>>,
    cf_stack: Vec<CfCtx>,
    inline_unwind_stack: Vec<u32>,
    sel_merge_reached: bool,
    cur_sel_merge_lbl: u32,
    inline_ret_slot: Option<InlineRetCtx>,
    inline_depth: usize,
    eval_depth: usize,
    rt_sample_count_spec_id: Option<u32>,
    uses_compute_derivs: bool,
}

fn err(file: &str, span: Span, code: &'static str, msg: impl Into<String>) -> HlslCompileError {
    HlslCompileError::new(file, span.line, span.col, code, msg)
}

fn scalar_is_int_or_bool(ty: &Ty) -> bool {
    matches!(
        ty.scalar_kind(),
        Some(ScalarTy::Int | ScalarTy::Uint | ScalarTy::Int64 | ScalarTy::Uint64 | ScalarTy::Bool)
    )
}

fn ty_loc_slots(ty: &Ty, structs: &BTreeMap<String, StructInfo>) -> u32 {
    match ty {
        Ty::Scalar(_) | Ty::Vec(_, _) => 1,
        Ty::Mat { cols, .. } => *cols as u32,
        Ty::Array(elem, n) => ty_loc_slots(elem, structs).saturating_mul((*n).max(1) as u32),
        Ty::Struct(name) => structs.get(name).map_or(1, |s| {
            s.fields
                .iter()
                .map(|f| ty_loc_slots(&f.ty, structs))
                .sum::<u32>()
                .max(1)
        }),
        _ => 1,
    }
}

fn align_up(v: u32, align: u32) -> u32 {
    let a = align.max(1);
    let rem = v % a;
    if rem == 0 {
        v
    } else {
        v + (a - rem)
    }
}

fn swizzle_index(ch: char) -> Option<u8> {
    match ch {
        'x' | 'r' => Some(0),
        'y' | 'g' => Some(1),
        'z' | 'b' => Some(2),
        'w' | 'a' => Some(3),
        _ => None,
    }
}

fn parse_swizzle(name: &str, vec_len: u8) -> Option<Vec<u8>> {
    if name.is_empty() || name.len() > 4 {
        return None;
    }
    let mut out = Vec::with_capacity(name.len());
    for ch in name.chars() {
        let idx = swizzle_index(ch)?;
        if idx >= vec_len {
            return None;
        }
        out.push(idx);
    }
    Some(out)
}

fn eval_const_i64_expr(e: &Expr, consts: &BTreeMap<String, i64>) -> Option<i64> {
    match &e.kind {
        ExprKind::IntLit(v) | ExprKind::Int64Lit(v) => Some(*v),
        ExprKind::UintLit(v) | ExprKind::Uint64Lit(v) => i64::try_from(*v).ok(),
        ExprKind::BoolLit(b) => Some(if *b { 1 } else { 0 }),
        ExprKind::Ident(n) => {
            if let Some(&v) = consts.get(n) {
                Some(v)
            } else {
                dxr_builtin_const_u32(n).map(|u| u as i64)
            }
        }
        ExprKind::Cast(_, inner) => eval_const_i64_expr(inner, consts),
        ExprKind::Unary(UnaryOp::Neg, x) => eval_const_i64_expr(x, consts).map(|v| -v),
        ExprKind::Unary(UnaryOp::Pos, x) => eval_const_i64_expr(x, consts),
        ExprKind::Unary(UnaryOp::BitNot, x) => eval_const_i64_expr(x, consts).map(|v| !v),
        ExprKind::Binary(op, a, b) => {
            let l = eval_const_i64_expr(a, consts)?;
            let r = eval_const_i64_expr(b, consts)?;
            match op {
                BinaryOp::Add => Some(l.wrapping_add(r)),
                BinaryOp::Sub => Some(l.wrapping_sub(r)),
                BinaryOp::Mul => Some(l.wrapping_mul(r)),
                BinaryOp::Div if r != 0 => Some(l / r),
                BinaryOp::Rem if r != 0 => Some(l % r),
                BinaryOp::BitOr => Some(l | r),
                BinaryOp::BitAnd => Some(l & r),
                BinaryOp::BitXor => Some(l ^ r),
                BinaryOp::Shl => Some(l << (r & 63)),
                BinaryOp::Shr => Some(l >> (r & 63)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn find_dispatch_mesh_payload_name(stmts: &[Stmt]) -> Option<String> {
    fn walk_expr(e: &Expr) -> Option<String> {
        match &e.kind {
            ExprKind::Call(name, args) if name == "DispatchMesh" && args.len() >= 4 => {
                if let ExprKind::Ident(p) = &args[3].kind {
                    return Some(p.clone());
                }
                None
            }
            ExprKind::Call(_, args)
            | ExprKind::Construct(_, args)
            | ExprKind::InitList(args)
            | ExprKind::Comma(args) => args.iter().find_map(walk_expr),
            ExprKind::MethodCall(recv, _, args)
            | ExprKind::TemplatedMethodCall(recv, _, _, args) => {
                walk_expr(recv).or_else(|| args.iter().find_map(walk_expr))
            }
            ExprKind::Cast(_, x) | ExprKind::Member(x, _) | ExprKind::Unary(_, x) => walk_expr(x),
            ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) | ExprKind::Assign(_, a, b) => {
                walk_expr(a).or_else(|| walk_expr(b))
            }
            ExprKind::Ternary(c, t, f) => walk_expr(c)
                .or_else(|| walk_expr(t))
                .or_else(|| walk_expr(f)),
            _ => None,
        }
    }
    fn walk_stmt(s: &Stmt) -> Option<String> {
        match s {
            Stmt::Block(v) => v.iter().find_map(walk_stmt),
            Stmt::VarDecl { items, .. } => items
                .iter()
                .filter_map(|i| i.init.as_ref())
                .find_map(walk_expr),
            Stmt::Expr(e) | Stmt::Return(Some(e), _) => walk_expr(e),
            Stmt::If {
                cond,
                then_br,
                else_br,
                ..
            } => walk_expr(cond)
                .or_else(|| walk_stmt(then_br))
                .or_else(|| else_br.as_deref().and_then(walk_stmt)),
            Stmt::For {
                init,
                cond,
                step,
                body,
                ..
            } => {
                let init_hit = match init {
                    ForInit::VarDecl { items, .. } => items
                        .iter()
                        .filter_map(|i| i.init.as_ref())
                        .find_map(walk_expr),
                    ForInit::Expr(e) => walk_expr(e),
                    ForInit::Empty => None,
                };
                init_hit
                    .or_else(|| cond.as_ref().and_then(walk_expr))
                    .or_else(|| step.as_ref().and_then(walk_expr))
                    .or_else(|| walk_stmt(body))
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
                walk_expr(cond).or_else(|| walk_stmt(body))
            }
            Stmt::Switch { expr, cases, .. } => walk_expr(expr).or_else(|| {
                cases
                    .iter()
                    .flat_map(|(_, st)| st.iter())
                    .find_map(walk_stmt)
            }),
            _ => None,
        }
    }
    stmts.iter().find_map(walk_stmt)
}

fn collect_counter_used_buffers(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    fn walk_expr(e: &Expr, out: &mut BTreeSet<String>) {
        match &e.kind {
            ExprKind::MethodCall(recv, method, args) => {
                if matches!(
                    method.as_str(),
                    "IncrementCounter" | "DecrementCounter" | "Append" | "Consume"
                ) {
                    if let ExprKind::Ident(name) = &recv.kind {
                        out.insert(name.clone());
                    }
                }
                walk_expr(recv, out);
                for a in args {
                    walk_expr(a, out);
                }
            }
            ExprKind::TemplatedMethodCall(recv, _, _, args) => {
                walk_expr(recv, out);
                for a in args {
                    walk_expr(a, out);
                }
            }
            ExprKind::Call(_, args)
            | ExprKind::Construct(_, args)
            | ExprKind::InitList(args)
            | ExprKind::Comma(args) => {
                for a in args {
                    walk_expr(a, out);
                }
            }
            ExprKind::Cast(_, x) | ExprKind::Member(x, _) | ExprKind::Unary(_, x) => {
                walk_expr(x, out);
            }
            ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) | ExprKind::Assign(_, a, b) => {
                walk_expr(a, out);
                walk_expr(b, out);
            }
            ExprKind::Ternary(c, t, f) => {
                walk_expr(c, out);
                walk_expr(t, out);
                walk_expr(f, out);
            }
            _ => {}
        }
    }
    fn walk_stmt(s: &Stmt, out: &mut BTreeSet<String>) {
        match s {
            Stmt::Block(v) => {
                for st in v {
                    walk_stmt(st, out);
                }
            }
            Stmt::VarDecl { items, .. } => {
                for i in items {
                    if let Some(init) = &i.init {
                        walk_expr(init, out);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e), _) => walk_expr(e, out),
            Stmt::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                walk_expr(cond, out);
                walk_stmt(then_br, out);
                if let Some(eb) = else_br {
                    walk_stmt(eb, out);
                }
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
                ..
            } => {
                match init {
                    ForInit::VarDecl { items, .. } => {
                        for i in items {
                            if let Some(e) = &i.init {
                                walk_expr(e, out);
                            }
                        }
                    }
                    ForInit::Expr(e) => walk_expr(e, out),
                    ForInit::Empty => {}
                }
                if let Some(c) = cond {
                    walk_expr(c, out);
                }
                if let Some(st) = step {
                    walk_expr(st, out);
                }
                walk_stmt(body, out);
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
                walk_expr(cond, out);
                walk_stmt(body, out);
            }
            Stmt::Switch { expr, cases, .. } => {
                walk_expr(expr, out);
                for (_, stmts) in cases {
                    for st in stmts {
                        walk_stmt(st, out);
                    }
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        walk_stmt(s, out);
    }
}

type DirectCall = (String, Vec<Option<String>>);

fn collect_direct_calls(stmts: &[Stmt], out: &mut Vec<DirectCall>) {
    fn walk_expr(e: &Expr, out: &mut Vec<DirectCall>) {
        match &e.kind {
            ExprKind::Call(name, args) => {
                let arg_idents = args
                    .iter()
                    .map(|a| {
                        if let ExprKind::Ident(id) = &a.kind {
                            Some(id.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                out.push((name.clone(), arg_idents));
                for a in args {
                    walk_expr(a, out);
                }
            }
            ExprKind::MethodCall(recv, _, args)
            | ExprKind::TemplatedMethodCall(recv, _, _, args) => {
                walk_expr(recv, out);
                for a in args {
                    walk_expr(a, out);
                }
            }
            ExprKind::Construct(_, args) | ExprKind::InitList(args) | ExprKind::Comma(args) => {
                for a in args {
                    walk_expr(a, out);
                }
            }
            ExprKind::Cast(_, x) | ExprKind::Member(x, _) | ExprKind::Unary(_, x) => {
                walk_expr(x, out);
            }
            ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) | ExprKind::Assign(_, a, b) => {
                walk_expr(a, out);
                walk_expr(b, out);
            }
            ExprKind::Ternary(c, t, f) => {
                walk_expr(c, out);
                walk_expr(t, out);
                walk_expr(f, out);
            }
            _ => {}
        }
    }
    fn walk_stmt(s: &Stmt, out: &mut Vec<DirectCall>) {
        match s {
            Stmt::Block(v) => {
                for st in v {
                    walk_stmt(st, out);
                }
            }
            Stmt::VarDecl { items, .. } => {
                for i in items {
                    if let Some(init) = &i.init {
                        walk_expr(init, out);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e), _) => walk_expr(e, out),
            Stmt::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                walk_expr(cond, out);
                walk_stmt(then_br, out);
                if let Some(eb) = else_br {
                    walk_stmt(eb, out);
                }
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
                ..
            } => {
                match init {
                    ForInit::VarDecl { items, .. } => {
                        for i in items {
                            if let Some(e) = &i.init {
                                walk_expr(e, out);
                            }
                        }
                    }
                    ForInit::Expr(e) => walk_expr(e, out),
                    ForInit::Empty => {}
                }
                if let Some(c) = cond {
                    walk_expr(c, out);
                }
                if let Some(st) = step {
                    walk_expr(st, out);
                }
                walk_stmt(body, out);
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
                walk_expr(cond, out);
                walk_stmt(body, out);
            }
            Stmt::Switch { expr, cases, .. } => {
                walk_expr(expr, out);
                for (_, stmts) in cases {
                    for st in stmts {
                        walk_stmt(st, out);
                    }
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        walk_stmt(s, out);
    }
}

fn propagate_counter_used_buffers(
    entry_body: &[Stmt],
    functions: &BTreeMap<String, FunctionDecl>,
    counter_used_bufs: &mut BTreeSet<String>,
) {
    let mut fn_counter_params: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut fn_calls: BTreeMap<String, Vec<DirectCall>> = BTreeMap::new();
    let mut fn_param_idx: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();

    for (fname, fdecl) in functions {
        let mut pmap = BTreeMap::new();
        for (i, p) in fdecl.params.iter().enumerate() {
            pmap.insert(p.name.clone(), i);
        }
        let mut used = BTreeSet::new();
        collect_counter_used_buffers(&fdecl.body, &mut used);
        let mut pset = BTreeSet::new();
        for name in used {
            if let Some(&idx) = pmap.get(&name) {
                pset.insert(idx);
            } else {
                counter_used_bufs.insert(name);
            }
        }
        let mut calls = Vec::new();
        collect_direct_calls(&fdecl.body, &mut calls);
        fn_counter_params.insert(fname.clone(), pset);
        fn_calls.insert(fname.clone(), calls);
        fn_param_idx.insert(fname.clone(), pmap);
    }

    let mut entry_calls = Vec::new();
    collect_direct_calls(entry_body, &mut entry_calls);

    let mut changed = true;
    while changed {
        changed = false;
        for (fname, calls) in &fn_calls {
            let pmap = &fn_param_idx[fname];
            for (callee, args) in calls {
                let Some(callee_params) = fn_counter_params.get(callee).cloned() else {
                    continue;
                };
                for idx in callee_params {
                    if let Some(Some(arg_name)) = args.get(idx) {
                        if let Some(&caller_idx) = pmap.get(arg_name) {
                            if fn_counter_params
                                .entry(fname.clone())
                                .or_default()
                                .insert(caller_idx)
                            {
                                changed = true;
                            }
                        } else if counter_used_bufs.insert(arg_name.clone()) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    for (callee, args) in &entry_calls {
        let Some(callee_params) = fn_counter_params.get(callee) else {
            continue;
        };
        for &idx in callee_params {
            if let Some(Some(arg_name)) = args.get(idx) {
                counter_used_bufs.insert(arg_name.clone());
            }
        }
    }
}

fn vec_elem_ty(ty: &Ty) -> Option<(ScalarTy, u8)> {
    match ty {
        Ty::Scalar(s) => Some((*s, 1)),
        Ty::Vec(s, n) => Some((*s, *n)),
        _ => None,
    }
}

fn make_vec_ty(s: ScalarTy, n: u8) -> Ty {
    if n <= 1 {
        Ty::Scalar(s)
    } else {
        Ty::Vec(s, n)
    }
}

fn common_scalar(a: ScalarTy, b: ScalarTy) -> ScalarTy {
    match (a, b) {
        (ScalarTy::Double, _) | (_, ScalarTy::Double) => ScalarTy::Double,
        (ScalarTy::Float, _) | (_, ScalarTy::Float) => ScalarTy::Float,
        (ScalarTy::Float16, _) | (_, ScalarTy::Float16) => ScalarTy::Float16,
        (ScalarTy::Uint64, _) | (_, ScalarTy::Uint64) => ScalarTy::Uint64,
        (ScalarTy::Int64, _) | (_, ScalarTy::Int64) => ScalarTy::Int64,
        (ScalarTy::Uint, _) | (_, ScalarTy::Uint) => ScalarTy::Uint,
        (ScalarTy::Int, _) | (_, ScalarTy::Int) => ScalarTy::Int,
        (ScalarTy::Uint16, _) | (_, ScalarTy::Uint16) => ScalarTy::Uint16,
        (ScalarTy::Int16, _) | (_, ScalarTy::Int16) => ScalarTy::Int16,
        (ScalarTy::Bool, ScalarTy::Bool) => ScalarTy::Bool,
        _ => ScalarTy::Float,
    }
}

fn stmt_contains_return(s: &Stmt) -> bool {
    match s {
        Stmt::Return(_, _) => true,
        Stmt::Block(v) => v.iter().any(stmt_contains_return),
        Stmt::If {
            then_br, else_br, ..
        } => stmt_contains_return(then_br) || else_br.as_deref().is_some_and(stmt_contains_return),
        Stmt::For { body, .. } | Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
            stmt_contains_return(body)
        }
        Stmt::Switch { cases, .. } => cases
            .iter()
            .any(|(_, v)| v.iter().any(stmt_contains_return)),
        _ => false,
    }
}

fn fn_needs_return_flag(body: &[Stmt]) -> bool {
    for (i, s) in body.iter().enumerate() {
        let is_last = i + 1 == body.len();
        match s {
            Stmt::Return(_, _) if !is_last => return true,
            Stmt::Return(_, _) => {}
            other if stmt_contains_return(other) => return true,
            _ => {}
        }
    }
    false
}

// ============================================================================
// Public Entry Point
// ============================================================================

pub(crate) struct Dx12uCompileOutput {
    pub stage: ShaderStage,
    pub bindings: Vec<DxbcSpirvBinding>,
    pub workgroup_size: [u32; 3],
    pub spirv: SpirvCompileResult,
}

pub(crate) fn compile_dx12u_hlsl_to_spirv(
    tu: TranslationUnit,
    source_name: &str,
    entry_point: &str,
    target: ShaderTarget,
) -> Result<Dx12uCompileOutput, HlslCompileError> {
    let mut structs: BTreeMap<String, StructInfo> = BTreeMap::new();
    let mut functions: BTreeMap<String, FunctionDecl> = BTreeMap::new();
    let mut globals: BTreeMap<String, GlobalVarDecl> = BTreeMap::new();
    let mut cbuffers: Vec<CBufferDecl> = Vec::new();
    let mut res_decls: Vec<ResourceDecl> = Vec::new();
    let mut const_eval_ints: BTreeMap<String, i64> = BTreeMap::new();

    for decl in tu.decls {
        match decl {
            TopDecl::Struct(s) => {
                let mut fields = Vec::new();
                if let Some(ref parent_name) = s.parent {
                    if let Some(parent) = structs.get(parent_name) {
                        fields.extend(parent.fields.clone());
                    }
                }
                for f in s.fields {
                    let f_ty = if let Some(n) = f.array_len {
                        Ty::Array(Box::new(f.ty), n)
                    } else {
                        f.ty
                    };
                    fields.push(StructFieldInfo {
                        ty: f_ty,
                        name: f.name,
                        semantic: f.semantic,
                        packoffset: f.packoffset,
                    });
                }
                structs.insert(s.name.clone(), StructInfo { fields });
            }
            TopDecl::CBuffer(cb) => cbuffers.push(cb),
            TopDecl::Resource(r) => res_decls.push(r),
            TopDecl::GlobalVar(g) => {
                if g.is_const && g.array_len.is_none() {
                    if let Some(ref ie) = g.init {
                        if let Some(v) = eval_const_i64_expr(ie, &const_eval_ints) {
                            const_eval_ints.insert(g.name.clone(), v);
                        }
                    }
                }
                globals.insert(g.name.clone(), g);
            }
            TopDecl::Function(f) => {
                functions.insert(f.name.clone(), f);
            }
        }
    }

    // Seed built-in DXR structs when not user-defined.
    structs
        .entry("RayDesc".to_owned())
        .or_insert_with(|| StructInfo {
            fields: vec![
                StructFieldInfo {
                    ty: Ty::Vec(ScalarTy::Float, 3),
                    name: "Origin".to_owned(),
                    semantic: None,
                    packoffset: None,
                },
                StructFieldInfo {
                    ty: Ty::Scalar(ScalarTy::Float),
                    name: "TMin".to_owned(),
                    semantic: None,
                    packoffset: None,
                },
                StructFieldInfo {
                    ty: Ty::Vec(ScalarTy::Float, 3),
                    name: "Direction".to_owned(),
                    semantic: None,
                    packoffset: None,
                },
                StructFieldInfo {
                    ty: Ty::Scalar(ScalarTy::Float),
                    name: "TMax".to_owned(),
                    semantic: None,
                    packoffset: None,
                },
            ],
        });
    structs
        .entry("BuiltInTriangleIntersectionAttributes".to_owned())
        .or_insert_with(|| StructInfo {
            fields: vec![StructFieldInfo {
                ty: Ty::Vec(ScalarTy::Float, 2),
                name: "barycentrics".to_owned(),
                semantic: None,
                packoffset: None,
            }],
        });

    let entry = functions.get(entry_point).cloned().ok_or_else(|| {
        err(
            source_name,
            Span::new(1, 1),
            "X3501",
            format!("entrypoint `{entry_point}` not found"),
        )
    })?;

    let (stage, exec_model) = match target.stage {
        ShaderStageKind::Mesh => (ShaderStage::Mesh, EXEC_MODEL_MESH_EXT),
        ShaderStageKind::Amplification => (ShaderStage::Amplification, EXEC_MODEL_TASK_EXT),
        ShaderStageKind::Library => {
            let shader_attr = entry
                .attrs
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case("shader"))
                .and_then(|a| a.str_args.first())
                .map(|s| s.to_ascii_lowercase())
                .ok_or_else(|| {
                    err(
                        source_name,
                        entry.span,
                        "X3500",
                        format!(
                            "DXR library entrypoint `{entry_point}` requires [shader(\"raygeneration\"|\"intersection\"|\"anyhit\"|\"closesthit\"|\"miss\"|\"callable\")] attribute"
                        ),
                    )
                })?;
            match shader_attr.as_str() {
                "raygeneration" => (ShaderStage::RayGeneration, EXEC_MODEL_RAY_GENERATION_KHR),
                "intersection" => (ShaderStage::Intersection, EXEC_MODEL_INTERSECTION_KHR),
                "closesthit" => (ShaderStage::ClosestHit, EXEC_MODEL_CLOSEST_HIT_KHR),
                "miss" => (ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
                "anyhit" => (ShaderStage::AnyHit, EXEC_MODEL_ANY_HIT_KHR),
                "callable" => (ShaderStage::Callable, EXEC_MODEL_CALLABLE_KHR),
                other => {
                    return Err(err(
                        source_name,
                        entry.span,
                        "X3500",
                        format!("unsupported [shader(\"{other}\")] stage in lib_6_x"),
                    ));
                }
            }
        }
        _ => {
            return Err(err(
                source_name,
                Span::new(1, 1),
                "X3500",
                "internal error: non-DX12U stage routed to dx12u_spirv",
            ));
        }
    };

    let mut spv = SpvBuilder::new();
    match stage {
        ShaderStage::Mesh | ShaderStage::Amplification => {
            spv.caps.insert(CAP_MESH_SHADING_EXT);
            spv.exts.insert("SPV_EXT_mesh_shader".to_owned());
        }
        ShaderStage::RayGeneration
        | ShaderStage::Intersection
        | ShaderStage::ClosestHit
        | ShaderStage::Miss
        | ShaderStage::AnyHit
        | ShaderStage::Callable => {
            spv.caps.insert(CAP_RAY_TRACING_KHR);
            spv.exts.insert("SPV_KHR_ray_tracing".to_owned());
        }
        _ => {}
    }

    let mut c = Compiler {
        source_name,
        stage,
        exec_model,
        spv,
        structs,
        functions,
        globals,
        const_eval_ints,
        resources: BTreeMap::new(),
        resource_arrays: BTreeMap::new(),
        bindless_vars: BTreeMap::new(),
        used_bindless_bindings: BTreeSet::new(),
        non_uniform_ids: BTreeSet::new(),
        non_uniform_vars: BTreeSet::new(),
        ro_storage_bufs: BTreeSet::new(),
        cbuffer_field_map: BTreeMap::new(),
        uniform_struct_fields: BTreeMap::new(),
        groupshared_vars: BTreeMap::new(),
        bindings: Vec::new(),
        interface_vars: BTreeSet::new(),
        workgroup_size: [1, 1, 1],
        mesh_topo: MeshTopo::Triangle,
        mesh_max_verts: 0,
        mesh_max_prims: 0,
        mesh_vert_fields: Vec::new(),
        mesh_prim_fields: Vec::new(),
        mesh_indices_var: None,
        mesh_payload_param: None,
        task_payload_var: None,
        incoming_payload_var: None,
        incoming_callable_var: None,
        hit_attr_var: None,
        ray_payload_globals: BTreeMap::new(),
        callable_data_globals: BTreeMap::new(),
        uav_buf_u64_vars: BTreeMap::new(),
        uav_buf_u32_vars: BTreeMap::new(),
        storage_buf_bindings: BTreeMap::new(),
        builtin_vars: BTreeMap::new(),
        fn_vars: Vec::new(),
        fn_body: Vec::new(),
        terminated: false,
        scopes: vec![BTreeMap::new()],
        res_alias_scopes: vec![BTreeMap::new()],
        cf_stack: Vec::new(),
        inline_unwind_stack: Vec::new(),
        sel_merge_reached: false,
        cur_sel_merge_lbl: 0,
        inline_ret_slot: None,
        inline_depth: 0,
        eval_depth: 0,
        rt_sample_count_spec_id: None,
        uses_compute_derivs: false,
    };

    // Emit declared cbuffers and resources.
    let mut counter_used_bufs: BTreeSet<String> = BTreeSet::new();
    collect_counter_used_buffers(&entry.body, &mut counter_used_bufs);
    propagate_counter_used_buffers(&entry.body, &c.functions, &mut counter_used_bufs);
    let mut used_b: BTreeSet<(u32, u32)> = BTreeSet::new();
    for cb in &cbuffers {
        if let Some(ref reg) = cb.register {
            if reg.kind == 'b' {
                used_b.insert((reg.space, reg.slot));
            }
        }
    }
    for r in &res_decls {
        if let Some(ref reg) = r.register {
            if reg.kind == 'b' {
                used_b.insert((reg.space, reg.slot));
            }
        }
    }
    c.emit_cbuffers(&cbuffers, &mut used_b)?;
    c.emit_resources(&res_decls, &counter_used_bufs, &mut used_b)?;

    // Determine task payload variable (for `as_6_5` / `as_6_6`).
    let task_payload_name = if stage == ShaderStage::Amplification {
        find_dispatch_mesh_payload_name(&entry.body).or_else(|| {
            c.functions
                .values()
                .find_map(|f| find_dispatch_mesh_payload_name(&f.body))
        })
    } else {
        None
    };

    // Emit groupshared globals (promoting the DispatchMesh payload to TaskPayloadWorkgroupEXT).
    let gs_list: Vec<GlobalVarDecl> = c
        .globals
        .values()
        .filter(|g| g.groupshared)
        .cloned()
        .collect();
    for g in gs_list {
        let full_ty = if let Some(n) = g.array_len {
            Ty::Array(Box::new(g.ty.clone()), n)
        } else {
            g.ty.clone()
        };
        let spv_ty = c.spv_type(&full_ty, false)?;
        let is_task_payload = task_payload_name.as_deref() == Some(g.name.as_str());
        let sc = if is_task_payload {
            SC_TASK_PAYLOAD_WORKGROUP_EXT
        } else {
            SC_WORKGROUP
        };
        let var_id = c.spv.global_var(sc, spv_ty);
        c.interface_vars.insert(var_id);
        c.groupshared_vars
            .insert(g.name.clone(), (var_id, full_ty.clone(), sc));
        if is_task_payload {
            c.task_payload_var = Some((g.name, var_id, full_ty));
        }
    }

    // Configure stage-specific execution modes & interface parameters.
    let mut exec_modes = Vec::new();
    match stage {
        ShaderStage::Mesh => c.setup_mesh_entry(&entry, &mut exec_modes)?,
        ShaderStage::Amplification => c.setup_task_entry(&entry, &mut exec_modes)?,
        ShaderStage::RayGeneration
        | ShaderStage::Intersection
        | ShaderStage::ClosestHit
        | ShaderStage::Miss
        | ShaderStage::AnyHit
        | ShaderStage::Callable => c.setup_rt_entry(&entry)?,
        _ => {}
    }

    // Create entry function.
    let fn_id = c.spv.alloc();
    let fn_ty = c.spv.t_fn(c.spv.t_void, vec![]);
    let entry_label = c.spv.alloc();

    // Emit non-folded static/const globals as function-scoped locals with optional initializers.
    // Scalar integer/bool consts already tracked in `const_eval_ints` are skipped here.
    let static_globals: Vec<GlobalVarDecl> = c
        .globals
        .values()
        .filter(|g| {
            !g.groupshared
                && !(g.is_const && g.array_len.is_none() && c.const_eval_ints.contains_key(&g.name))
        })
        .cloned()
        .collect();
    for g in static_globals {
        let full_ty = if let Some(n) = g.array_len {
            Ty::Array(Box::new(g.ty.clone()), n)
        } else {
            g.ty.clone()
        };
        let ptr_id = c.alloc_local_var(&full_ty)?;
        if let Some(ref init) = g.init {
            let v = c.emit_init_expr(&full_ty, init)?;
            push_inst(&mut c.fn_body, OP_STORE, &[ptr_id, v.id]);
        }
        c.scopes[0].insert(
            g.name.clone(),
            LocalVar {
                ptr_id,
                ty: full_ty,
                sc: SC_FUNCTION,
                mesh_out_arr: None,
            },
        );
    }

    // Bind non-special entry parameters (system values).
    c.bind_entry_sysval_params(&entry)?;

    // Lower entry body statements.
    for stmt in &entry.body {
        if c.terminated {
            break;
        }
        c.emit_stmt(stmt)?;
    }

    if !c.terminated {
        push_inst(&mut c.fn_body, OP_RETURN, &[]);
        c.terminated = true;
    }

    // Assemble function instructions.
    push_inst(
        &mut c.spv.functions,
        OP_FUNCTION,
        &[c.spv.t_void, fn_id, 0, fn_ty],
    );
    push_inst(&mut c.spv.functions, OP_LABEL, &[entry_label]);
    c.spv.functions.extend_from_slice(&c.fn_vars);
    c.spv.functions.extend_from_slice(&c.fn_body);
    push_inst(&mut c.spv.functions, OP_FUNCTION_END, &[]);

    // Emit OpEntryPoint and OpExecutionMode.
    let mut ep = vec![c.exec_model, fn_id];
    ep.extend(encode_str_words(entry_point));
    for &iv in &c.interface_vars {
        ep.push(iv);
    }
    c.spv.entry_points.push(ep);
    if c.uses_compute_derivs {
        exec_modes.push(vec![EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR]);
    }
    for em in exec_modes {
        let mut full = vec![fn_id];
        full.extend(em);
        c.spv.exec_modes.push(full);
    }

    let words = c.spv.finish();
    let validation = validate_spirv(&words).map_err(|e| {
        err(
            source_name,
            entry.span,
            "X3500",
            format!("internal SPIR-V validation failed: {e}"),
        )
    })?;

    Ok(Dx12uCompileOutput {
        stage: c.stage,
        bindings: c.bindings,
        workgroup_size: c.workgroup_size,
        spirv: SpirvCompileResult { words, validation },
    })
}

// ============================================================================
// Setup: Resources, MeshEXT, TaskEXT, RayTracingKHR
// ============================================================================

impl<'a> Compiler<'a> {
    fn emit_cbuffers(
        &mut self,
        cbuffers: &[CBufferDecl],
        used_slots: &mut BTreeSet<(u32, u32)>,
    ) -> Result<(), HlslCompileError> {
        let mut next_auto = 0u32;
        for cb in cbuffers {
            let (slot, space) = if let Some(ref reg) = cb.register {
                (reg.slot, reg.space)
            } else {
                while used_slots.contains(&(0, next_auto)) {
                    next_auto += 1;
                }
                let s = next_auto;
                used_slots.insert((0, s));
                (s, 0)
            };

            let struct_id = self.spv.alloc();
            let mut member_spv = Vec::new();
            let mut vec4_idx = 0u32;
            let mut comp = 0u8;
            let mut max_vec4 = 0u32;
            let mut fields_info = Vec::new();
            for f in &cb.fields {
                let f_ty = if let Some(n) = f.array_len {
                    Ty::Array(Box::new(f.ty.clone()), n)
                } else {
                    f.ty.clone()
                };
                let (start_v, start_c) = f.packoffset.unwrap_or((vec4_idx, comp));
                let (fv, fc, next_v, next_c) = self.hlsl_cbuffer_pack_ty(&f_ty, start_v, start_c);
                let m_off = fv * 16 + u32::from(fc) * 4;
                let layout_info =
                    self.emit_uniform_struct_field(struct_id, &mut member_spv, &f_ty, m_off)?;
                vec4_idx = next_v;
                comp = next_c;
                let end_v = if next_c > 0 { next_v + 1 } else { next_v };
                max_vec4 = max_vec4.max(end_v);
                fields_info.push((f.name.clone(), f_ty, layout_info));
            }
            if member_spv.is_empty() {
                member_spv.push(self.spv.t_vec(self.spv.t_f32, 4));
                self.spv.member_dec(struct_id, 0, DEC_OFFSET, &[0]);
                max_vec4 = 1;
            }
            let _offset = max_vec4.max(1) * 16;
            let mut ops = vec![struct_id];
            ops.extend_from_slice(&member_spv);
            push_inst(&mut self.spv.types_globals, OP_TYPE_STRUCT, &ops);
            self.spv.dec(struct_id, DEC_BLOCK, &[]);

            let var_id = self.spv.global_var(SC_UNIFORM, struct_id);
            let spv_bind = spirv_binding_for_cbv(slot);
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
            self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
            self.interface_vars.insert(var_id);

            for (fname, fty, mlay) in &fields_info {
                self.cbuffer_field_map
                    .insert(fname.clone(), (var_id, mlay.clone(), fty.clone()));
            }
            self.resources.insert(
                cb.name.clone(),
                ResourceBindingInfo::CBuffer {
                    var_id,
                    fields: fields_info,
                    single_value: false,
                },
            );
            self.bindings.push(DxbcSpirvBinding {
                kind: DxbcBindingKind::ConstantBuffer,
                register: slot,
                space,
                spirv_binding: spv_bind,
                vec4_count_or_stride: max_vec4.max(1),
            });
        }
        Ok(())
    }

    fn emit_resources(
        &mut self,
        res_decls: &[ResourceDecl],
        counter_used_bufs: &BTreeSet<String>,
        used_b: &mut BTreeSet<(u32, u32)>,
    ) -> Result<(), HlslCompileError> {
        let mut used_t: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut used_u: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut used_s: BTreeSet<(u32, u32)> = BTreeSet::new();
        for r in res_decls {
            if let Some(ref reg) = r.register {
                match reg.kind {
                    't' => {
                        used_t.insert((reg.space, reg.slot));
                    }
                    'u' => {
                        used_u.insert((reg.space, reg.slot));
                    }
                    's' => {
                        used_s.insert((reg.space, reg.slot));
                    }
                    _ => {}
                }
            }
        }
        let alloc_slot =
            |used: &mut BTreeSet<(u32, u32)>, reg: &Option<RegisterBind>| -> (u32, u32) {
                if let Some(r) = reg {
                    (r.slot, r.space)
                } else {
                    let mut s = 0u32;
                    while used.contains(&(0, s)) {
                        s += 1;
                    }
                    used.insert((0, s));
                    (s, 0)
                }
            };

        for r in res_decls {
            match &r.ty {
                Ty::RaytracingAccelerationStructure => {
                    let (slot, space) = alloc_slot(&mut used_t, &r.register);
                    let accel_ty = self.spv.t_accel();
                    let spv_bind = spirv_binding_for_srv(slot);
                    self.used_bindless_bindings.insert((space, spv_bind));
                    let var_id = if let Some(len) = r.array_len {
                        let arr_ty = self.spv.t_arr(accel_ty, len.max(1) as u32, None);
                        let vid = self.spv.global_var(SC_UNIFORM_CONSTANT, arr_ty);
                        self.resource_arrays.insert(
                            r.name.clone(),
                            ResourceArrayInfo {
                                arr_var: vid,
                                elem_spv: accel_ty,
                                sc: SC_UNIFORM_CONSTANT,
                                template: ResourceBindingInfo::AccelStruct { var_id: vid },
                                dyn_cap: 0,
                                non_uniform_cap: 0,
                                space,
                                spv_bind,
                                rw: false,
                            },
                        );
                        vid
                    } else {
                        let vid = self.spv.global_var(SC_UNIFORM_CONSTANT, accel_ty);
                        self.resources.insert(
                            r.name.clone(),
                            ResourceBindingInfo::AccelStruct { var_id: vid },
                        );
                        vid
                    };
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    self.bindings.push(DxbcSpirvBinding {
                        kind: DxbcBindingKind::AccelerationStructure,
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: 0,
                    });
                }
                Ty::StructuredBuffer(elem)
                | Ty::RwStructuredBuffer(elem)
                | Ty::AppendStructuredBuffer(elem)
                | Ty::ConsumeStructuredBuffer(elem) => {
                    let is_append_consume = matches!(
                        r.ty,
                        Ty::AppendStructuredBuffer(_) | Ty::ConsumeStructuredBuffer(_)
                    );
                    let rw = matches!(r.ty, Ty::RwStructuredBuffer(_)) || is_append_consume;
                    let (slot, space) = if rw {
                        alloc_slot(&mut used_u, &r.register)
                    } else {
                        alloc_slot(&mut used_t, &r.register)
                    };
                    let elem_spv = self.spv_type(elem, true)?;
                    if self.ty_contains_16bit(elem, 0) {
                        self.spv.caps.insert(CAP_STORAGE_BUFFER_16BIT_ACCESS);
                    }
                    let (stride, elem_align) = self.std430_size_align(elem);
                    let stride = align_up(stride.max(2), elem_align.max(2));
                    let rt_arr = self.spv.t_rt_arr(elem_spv, stride);
                    let block = self.spv.alloc();
                    push_inst(
                        &mut self.spv.types_globals,
                        OP_TYPE_STRUCT,
                        &[block, rt_arr],
                    );
                    self.spv.dec(block, DEC_BLOCK, &[]);
                    self.spv.member_dec(block, 0, DEC_OFFSET, &[0]);
                    let pointee = if let Some(len) = r.array_len {
                        self.spv.t_arr(block, len.max(1) as u32, None)
                    } else {
                        block
                    };
                    let var_id = self.spv.global_var(SC_STORAGE_BUFFER, pointee);
                    if !rw {
                        self.spv.dec(var_id, DEC_NON_WRITABLE, &[]);
                        self.ro_storage_bufs.insert(var_id);
                    }
                    let spv_bind = if rw {
                        spirv_binding_for_uav(slot)
                    } else {
                        spirv_binding_for_srv(slot)
                    };
                    self.used_bindless_bindings.insert((space, spv_bind));
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    let needs_counter = r.array_len.is_none()
                        && (is_append_consume || (rw && counter_used_bufs.contains(&r.name)));
                    let counter_var_id = if needs_counter {
                        let u32_ty = self.spv.t_u32;
                        let cnt_rt_arr = self.spv.t_rt_arr(u32_ty, 4);
                        let cnt_block = self.spv.alloc();
                        push_inst(
                            &mut self.spv.types_globals,
                            OP_TYPE_STRUCT,
                            &[cnt_block, cnt_rt_arr],
                        );
                        self.spv.dec(cnt_block, DEC_BLOCK, &[]);
                        self.spv.member_dec(cnt_block, 0, DEC_OFFSET, &[0]);
                        let cvar = self.spv.global_var(SC_STORAGE_BUFFER, cnt_block);
                        let cnt_bind = spirv_binding_for_uav_counter(slot);
                        self.used_bindless_bindings.insert((space, cnt_bind));
                        self.spv.dec(cvar, DEC_DESCRIPTOR_SET, &[space]);
                        self.spv.dec(cvar, DEC_BINDING, &[cnt_bind]);
                        self.interface_vars.insert(cvar);
                        self.bindings.push(DxbcSpirvBinding {
                            kind: DxbcBindingKind::UavCounter,
                            register: slot,
                            space,
                            spirv_binding: cnt_bind,
                            vec4_count_or_stride: 4,
                        });
                        Some(cvar)
                    } else {
                        None
                    };
                    let info = ResourceBindingInfo::StructuredBuf {
                        var_id,
                        elem_ty: (**elem).clone(),
                        stride,
                        rw,
                        counter_var_id,
                    };
                    if r.array_len.is_some() {
                        self.resource_arrays.insert(
                            r.name.clone(),
                            ResourceArrayInfo {
                                arr_var: var_id,
                                elem_spv: block,
                                sc: SC_STORAGE_BUFFER,
                                template: info,
                                dyn_cap: CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
                                non_uniform_cap: CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                                space,
                                spv_bind,
                                rw,
                            },
                        );
                    } else {
                        self.storage_buf_bindings.insert(var_id, (space, spv_bind));
                        self.resources.insert(r.name.clone(), info);
                    }
                    self.bindings.push(DxbcSpirvBinding {
                        kind: if rw {
                            DxbcBindingKind::StructuredUav
                        } else {
                            DxbcBindingKind::StructuredSrv
                        },
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: stride,
                    });
                }
                Ty::ByteAddressBuffer { rw } => {
                    let (slot, space) = if *rw {
                        alloc_slot(&mut used_u, &r.register)
                    } else {
                        alloc_slot(&mut used_t, &r.register)
                    };
                    let u32_ty = self.spv.t_u32;
                    let rt_arr = self.spv.t_rt_arr(u32_ty, 4);
                    let block = self.spv.alloc();
                    push_inst(
                        &mut self.spv.types_globals,
                        OP_TYPE_STRUCT,
                        &[block, rt_arr],
                    );
                    self.spv.dec(block, DEC_BLOCK, &[]);
                    self.spv.member_dec(block, 0, DEC_OFFSET, &[0]);
                    let pointee = if let Some(len) = r.array_len {
                        self.spv.t_arr(block, len.max(1) as u32, None)
                    } else {
                        block
                    };
                    let var_id = self.spv.global_var(SC_STORAGE_BUFFER, pointee);
                    if !rw {
                        self.spv.dec(var_id, DEC_NON_WRITABLE, &[]);
                        self.ro_storage_bufs.insert(var_id);
                    }
                    let spv_bind = if *rw {
                        spirv_binding_for_uav(slot)
                    } else {
                        spirv_binding_for_srv(slot)
                    };
                    self.used_bindless_bindings.insert((space, spv_bind));
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    let info = ResourceBindingInfo::ByteAddressBuf {
                        var_id,
                        rw: *rw,
                        space,
                        spv_bind,
                    };
                    if r.array_len.is_some() {
                        self.resource_arrays.insert(
                            r.name.clone(),
                            ResourceArrayInfo {
                                arr_var: var_id,
                                elem_spv: block,
                                sc: SC_STORAGE_BUFFER,
                                template: info,
                                dyn_cap: CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
                                non_uniform_cap: CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                                space,
                                spv_bind,
                                rw: *rw,
                            },
                        );
                    } else {
                        self.resources.insert(r.name.clone(), info);
                    }
                    self.bindings.push(DxbcSpirvBinding {
                        kind: if *rw {
                            DxbcBindingKind::StructuredUav
                        } else {
                            DxbcBindingKind::StructuredSrv
                        },
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: 4,
                    });
                }
                Ty::Texture1D(elem)
                | Ty::Texture1DArray(elem)
                | Ty::Texture2D(elem)
                | Ty::Texture2DArray(elem)
                | Ty::Texture3D(elem)
                | Ty::TextureCube(elem)
                | Ty::TextureCubeArray(elem)
                | Ty::Texture2DMS(elem)
                | Ty::Texture2DMSArray(elem) => {
                    let (dim, arrayed, ms) = match &r.ty {
                        Ty::Texture1D(_) => (DIM_1D, 0u32, 0u32),
                        Ty::Texture1DArray(_) => (DIM_1D, 1, 0),
                        Ty::Texture2D(_) => (DIM_2D, 0, 0),
                        Ty::Texture2DArray(_) => (DIM_2D, 1, 0),
                        Ty::Texture3D(_) => (DIM_3D, 0, 0),
                        Ty::TextureCube(_) => (DIM_CUBE, 0, 0),
                        Ty::TextureCubeArray(_) => (DIM_CUBE, 1, 0),
                        Ty::Texture2DMS(_) => (DIM_2D, 0, 1),
                        _ => (DIM_2D, 1, 1),
                    };
                    let (slot, space) = alloc_slot(&mut used_t, &r.register);
                    let sampled_ty = self.scalar_spv(elem.scalar_kind().unwrap_or(ScalarTy::Float));
                    let img_ty =
                        self.spv
                            .t_image_ms(sampled_ty, dim, arrayed, ms, 1, IMAGE_FORMAT_UNKNOWN);
                    let pointee = if let Some(len) = r.array_len {
                        self.spv.t_arr(img_ty, len.max(1) as u32, None)
                    } else {
                        img_ty
                    };
                    let var_id = self.spv.global_var(SC_UNIFORM_CONSTANT, pointee);
                    let spv_bind = spirv_binding_for_srv(slot);
                    self.used_bindless_bindings.insert((space, spv_bind));
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    let info = ResourceBindingInfo::Texture {
                        var_id,
                        elem_ty: (**elem).clone(),
                        dim,
                        arrayed,
                        ms,
                    };
                    if r.array_len.is_some() {
                        self.resource_arrays.insert(
                            r.name.clone(),
                            ResourceArrayInfo {
                                arr_var: var_id,
                                elem_spv: img_ty,
                                sc: SC_UNIFORM_CONSTANT,
                                template: info,
                                dyn_cap: CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
                                non_uniform_cap: CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                                space,
                                spv_bind,
                                rw: false,
                            },
                        );
                    } else {
                        self.resources.insert(r.name.clone(), info);
                    }
                    self.bindings.push(DxbcSpirvBinding {
                        kind: if r.array_len.is_some() {
                            DxbcBindingKind::TextureSrvArray
                        } else {
                            DxbcBindingKind::TextureSrv
                        },
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: 0,
                    });
                }
                Ty::RwTexture1D(elem)
                | Ty::RwTexture1DArray(elem)
                | Ty::RwTexture2D(elem)
                | Ty::RwTexture2DArray(elem)
                | Ty::RwTexture3D(elem) => {
                    let (dim, arrayed, coord_comps) = match &r.ty {
                        Ty::RwTexture1D(_) => (DIM_1D, 0u32, 1u8),
                        Ty::RwTexture1DArray(_) => (DIM_1D, 1, 2),
                        Ty::RwTexture2D(_) => (DIM_2D, 0, 2),
                        Ty::RwTexture2DArray(_) => (DIM_2D, 1, 3),
                        _ => (DIM_3D, 0, 3),
                    };
                    let (slot, space) = alloc_slot(&mut used_u, &r.register);
                    let sk = elem.scalar_kind().unwrap_or(ScalarTy::Float);
                    let sampled_ty = self.scalar_spv(sk);
                    let fmt = rw_image_format(elem);
                    let img_ty = self.spv.t_image(sampled_ty, dim, arrayed, 2, fmt);
                    let pointee = if let Some(len) = r.array_len {
                        self.spv.t_arr(img_ty, len.max(1) as u32, None)
                    } else {
                        img_ty
                    };
                    let var_id = self.spv.global_var(SC_UNIFORM_CONSTANT, pointee);
                    let spv_bind = spirv_binding_for_uav(slot);
                    self.used_bindless_bindings.insert((space, spv_bind));
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    let info = ResourceBindingInfo::RwTexture {
                        var_id,
                        elem_ty: (**elem).clone(),
                        dim,
                        arrayed,
                        coord_comps,
                    };
                    if r.array_len.is_some() {
                        self.resource_arrays.insert(
                            r.name.clone(),
                            ResourceArrayInfo {
                                arr_var: var_id,
                                elem_spv: img_ty,
                                sc: SC_UNIFORM_CONSTANT,
                                template: info,
                                dyn_cap: CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING,
                                non_uniform_cap: CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                                space,
                                spv_bind,
                                rw: true,
                            },
                        );
                    } else {
                        self.resources.insert(r.name.clone(), info);
                    }
                    self.bindings.push(DxbcSpirvBinding {
                        kind: DxbcBindingKind::StorageImage,
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: 0,
                    });
                }
                Ty::Buffer(elem) => {
                    self.spv.caps.insert(CAP_SAMPLED_BUFFER);
                    let (slot, space) = alloc_slot(&mut used_t, &r.register);
                    let sk = elem.scalar_kind().unwrap_or(ScalarTy::Float);
                    let st = self.scalar_spv(sk);
                    let img_ty = self.spv.t_image(st, DIM_BUFFER, 0, 1, IMAGE_FORMAT_UNKNOWN);
                    let pointee = if let Some(len) = r.array_len {
                        self.spv.t_arr(img_ty, len.max(1) as u32, None)
                    } else {
                        img_ty
                    };
                    let var_id = self.spv.global_var(SC_UNIFORM_CONSTANT, pointee);
                    let spv_bind = spirv_binding_for_srv(slot);
                    self.used_bindless_bindings.insert((space, spv_bind));
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    let info = ResourceBindingInfo::TypedBuf {
                        var_id,
                        elem_ty: (**elem).clone(),
                        rw: false,
                    };
                    if r.array_len.is_some() {
                        self.resource_arrays.insert(
                            r.name.clone(),
                            ResourceArrayInfo {
                                arr_var: var_id,
                                elem_spv: img_ty,
                                sc: SC_UNIFORM_CONSTANT,
                                template: info,
                                dyn_cap: CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
                                non_uniform_cap:
                                    CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                                space,
                                spv_bind,
                                rw: false,
                            },
                        );
                    } else {
                        self.resources.insert(r.name.clone(), info);
                    }
                    self.bindings.push(DxbcSpirvBinding {
                        kind: DxbcBindingKind::TexelBufferSrv,
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: 0,
                    });
                }
                Ty::RwBuffer(elem) => {
                    self.spv.caps.insert(CAP_IMAGE_BUFFER);
                    let (slot, space) = alloc_slot(&mut used_u, &r.register);
                    let sk = elem.scalar_kind().unwrap_or(ScalarTy::Float);
                    let fmt = match sk {
                        ScalarTy::Uint => IMAGE_FORMAT_RGBA32UI,
                        ScalarTy::Int => IMAGE_FORMAT_RGBA32I,
                        _ => IMAGE_FORMAT_RGBA32F,
                    };
                    let st = self.scalar_spv(sk);
                    let img_ty = self.spv.t_image(st, DIM_BUFFER, 0, 2, fmt);
                    let pointee = if let Some(len) = r.array_len {
                        self.spv.t_arr(img_ty, len.max(1) as u32, None)
                    } else {
                        img_ty
                    };
                    let var_id = self.spv.global_var(SC_UNIFORM_CONSTANT, pointee);
                    let spv_bind = spirv_binding_for_uav(slot);
                    self.used_bindless_bindings.insert((space, spv_bind));
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    let info = ResourceBindingInfo::TypedBuf {
                        var_id,
                        elem_ty: (**elem).clone(),
                        rw: true,
                    };
                    if r.array_len.is_some() {
                        self.resource_arrays.insert(
                            r.name.clone(),
                            ResourceArrayInfo {
                                arr_var: var_id,
                                elem_spv: img_ty,
                                sc: SC_UNIFORM_CONSTANT,
                                template: info,
                                dyn_cap: CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
                                non_uniform_cap:
                                    CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                                space,
                                spv_bind,
                                rw: true,
                            },
                        );
                    } else {
                        self.resources.insert(r.name.clone(), info);
                    }
                    self.bindings.push(DxbcSpirvBinding {
                        kind: DxbcBindingKind::TexelBufferUav,
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: 0,
                    });
                }
                Ty::SamplerState { .. } => {
                    let (slot, space) = alloc_slot(&mut used_s, &r.register);
                    let samp_ty = self.spv.t_sampler();
                    let pointee = if let Some(len) = r.array_len {
                        self.spv.t_arr(samp_ty, len.max(1) as u32, None)
                    } else {
                        samp_ty
                    };
                    let var_id = self.spv.global_var(SC_UNIFORM_CONSTANT, pointee);
                    let spv_bind = spirv_binding_for_sampler(slot);
                    self.used_bindless_bindings.insert((space, spv_bind));
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    let info = ResourceBindingInfo::Sampler { var_id };
                    if r.array_len.is_some() {
                        self.resource_arrays.insert(
                            r.name.clone(),
                            ResourceArrayInfo {
                                arr_var: var_id,
                                elem_spv: samp_ty,
                                sc: SC_UNIFORM_CONSTANT,
                                template: info,
                                dyn_cap: CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
                                non_uniform_cap: CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                                space,
                                spv_bind,
                                rw: false,
                            },
                        );
                    } else {
                        self.resources.insert(r.name.clone(), info);
                    }
                    self.bindings.push(DxbcSpirvBinding {
                        kind: DxbcBindingKind::Sampler,
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: 0,
                    });
                }
                Ty::ConstantBuffer(elem) => {
                    if r.array_len.is_some() {
                        return Err(err(
                            self.source_name,
                            r.span,
                            "X3500",
                            format!(
                                "ConstantBuffer array `{}` is not yet supported in DX12U HLSL stage",
                                r.name
                            ),
                        ));
                    }
                    let (slot, space) = alloc_slot(used_b, &r.register);
                    let struct_id = self.spv.alloc();
                    let mut member_spv = Vec::new();
                    let mut fields_info = Vec::new();
                    let mut vec4_idx = 0u32;
                    let mut comp = 0u8;
                    let mut max_vec4 = 0u32;
                    let single_value = match elem.as_ref() {
                        Ty::Struct(sname) => {
                            let sfields = self
                                .structs
                                .get(sname)
                                .map(|s| s.fields.clone())
                                .ok_or_else(|| {
                                    err(
                                        self.source_name,
                                        r.span,
                                        "X3000",
                                        format!("unknown struct `{sname}` in ConstantBuffer"),
                                    )
                                })?;
                            for sf in &sfields {
                                let (sv, sc) = sf.packoffset.unwrap_or((vec4_idx, comp));
                                let (fv, fc, next_v, next_c) =
                                    self.hlsl_cbuffer_pack_ty(&sf.ty, sv, sc);
                                let m_off = fv * 16 + u32::from(fc) * 4;
                                let mlay = self.emit_uniform_struct_field(
                                    struct_id,
                                    &mut member_spv,
                                    &sf.ty,
                                    m_off,
                                )?;
                                vec4_idx = next_v;
                                comp = next_c;
                                let end_v = if next_c > 0 { next_v + 1 } else { next_v };
                                max_vec4 = max_vec4.max(end_v);
                                fields_info.push((sf.name.clone(), sf.ty.clone(), mlay));
                            }
                            if member_spv.is_empty() {
                                member_spv.push(self.spv.t_vec(self.spv.t_f32, 4));
                                self.spv.member_dec(struct_id, 0, DEC_OFFSET, &[0]);
                                max_vec4 = 1;
                            }
                            false
                        }
                        other => {
                            let (_, _, next_v, next_c) = self.hlsl_cbuffer_pack_ty(other, 0, 0);
                            let mlay = self.emit_uniform_struct_field(
                                struct_id,
                                &mut member_spv,
                                other,
                                0,
                            )?;
                            max_vec4 = if next_c > 0 { next_v + 1 } else { next_v }.max(1);
                            fields_info.push((String::new(), other.clone(), mlay));
                            true
                        }
                    };
                    let offset = max_vec4.max(1) * 16;
                    let mut ops = vec![struct_id];
                    ops.extend_from_slice(&member_spv);
                    push_inst(&mut self.spv.types_globals, OP_TYPE_STRUCT, &ops);
                    self.spv.dec(struct_id, DEC_BLOCK, &[]);

                    let var_id = self.spv.global_var(SC_UNIFORM, struct_id);
                    let spv_bind = spirv_binding_for_cbv(slot);
                    self.used_bindless_bindings.insert((space, spv_bind));
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[space]);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_bind]);
                    self.interface_vars.insert(var_id);
                    self.resources.insert(
                        r.name.clone(),
                        ResourceBindingInfo::CBuffer {
                            var_id,
                            fields: fields_info,
                            single_value,
                        },
                    );
                    self.bindings.push(DxbcSpirvBinding {
                        kind: DxbcBindingKind::ConstantBuffer,
                        register: slot,
                        space,
                        spirv_binding: spv_bind,
                        vec4_count_or_stride: align_up(offset, 16) / 16,
                    });
                }
                _ => {
                    return Err(err(
                        self.source_name,
                        r.span,
                        "X3500",
                        format!(
                            "unsupported resource declaration `{}` in DX12U HLSL stage",
                            r.name
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn parse_numthreads(&mut self, entry: &FunctionDecl) -> Result<[u32; 3], HlslCompileError> {
        let attr = entry
            .attrs
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case("numthreads"))
            .ok_or_else(|| {
                err(
                    self.source_name,
                    entry.span,
                    "X3502",
                    format!(
                        "entrypoint `{}` requires [numthreads(X, Y, Z)] attribute",
                        entry.name
                    ),
                )
            })?;
        if attr.args.len() != 3 || attr.args.iter().any(|&v| v <= 0) {
            return Err(err(
                self.source_name,
                entry.span,
                "X3502",
                "[numthreads] expects 3 positive integer arguments",
            ));
        }
        Ok([
            attr.args[0] as u32,
            attr.args[1] as u32,
            attr.args[2] as u32,
        ])
    }

    fn setup_task_entry(
        &mut self,
        entry: &FunctionDecl,
        exec_modes: &mut Vec<Vec<u32>>,
    ) -> Result<(), HlslCompileError> {
        let wg = self.parse_numthreads(entry)?;
        self.workgroup_size = wg;
        exec_modes.push(vec![EXEC_MODE_LOCAL_SIZE, wg[0], wg[1], wg[2]]);
        Ok(())
    }

    fn setup_mesh_entry(
        &mut self,
        entry: &FunctionDecl,
        exec_modes: &mut Vec<Vec<u32>>,
    ) -> Result<(), HlslCompileError> {
        let wg = self.parse_numthreads(entry)?;
        self.workgroup_size = wg;
        exec_modes.push(vec![EXEC_MODE_LOCAL_SIZE, wg[0], wg[1], wg[2]]);

        let topo_str = entry
            .attrs
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case("outputtopology"))
            .and_then(|a| a.str_args.first())
            .map(|s| s.to_ascii_lowercase())
            .ok_or_else(|| {
                err(
                    self.source_name,
                    entry.span,
                    "X3502",
                    format!(
                        "mesh shader `{}` requires [outputtopology(\"triangle\"|\"line\"|\"point\")]",
                        entry.name
                    ),
                )
            })?;
        self.mesh_topo = match topo_str.as_str() {
            "triangle" => MeshTopo::Triangle,
            "line" => MeshTopo::Line,
            "point" => MeshTopo::Point,
            other => {
                return Err(err(
                    self.source_name,
                    entry.span,
                    "X3502",
                    format!("unsupported mesh shader outputtopology `{other}`"),
                ));
            }
        };

        let mut next_vert_loc = 0u32;

        // Pass 1: allocate Payload, Vertices, and Indices so all VertOut Location slots
        // are finalized before PrimOut Location allocation begins.
        for p in &entry.params {
            match p.mesh_kind {
                MeshParamKind::Payload => {
                    let payload_spv = self.spv_type(&p.ty, false)?;
                    let var_id = self
                        .spv
                        .global_var(SC_TASK_PAYLOAD_WORKGROUP_EXT, payload_spv);
                    self.interface_vars.insert(var_id);
                    self.mesh_payload_param = Some((p.name.clone(), var_id, p.ty.clone()));
                    self.scopes[0].insert(
                        p.name.clone(),
                        LocalVar {
                            ptr_id: var_id,
                            ty: p.ty.clone(),
                            sc: SC_TASK_PAYLOAD_WORKGROUP_EXT,
                            mesh_out_arr: None,
                        },
                    );
                }
                MeshParamKind::Vertices => {
                    let (elem_ty, max_v) = match &p.ty {
                        Ty::Array(inner, n) => ((**inner).clone(), (*n).max(1) as u32),
                        other => (other.clone(), 1),
                    };
                    self.mesh_max_verts = max_v;
                    let mut fields = Vec::new();
                    self.flatten_mesh_struct_fields(
                        &elem_ty,
                        p.semantic.as_ref(),
                        Vec::new(),
                        p.span,
                        "mesh vertex",
                        &mut fields,
                    )?;
                    for f in fields {
                        let is_pos = f
                            .semantic
                            .as_ref()
                            .is_some_and(|s| s.name.eq_ignore_ascii_case("SV_POSITION"));
                        if is_pos {
                            let v4 = self.spv.t_vec(self.spv.t_f32, 4);
                            let per_vtx = self.spv.alloc();
                            push_inst(&mut self.spv.types_globals, OP_TYPE_STRUCT, &[per_vtx, v4]);
                            self.spv.dec(per_vtx, DEC_BLOCK, &[]);
                            self.spv
                                .member_dec(per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                            let arr_ty = self.spv.t_arr(per_vtx, max_v, None);
                            let var_id = self.spv.global_var(SC_OUTPUT, arr_ty);
                            self.spv.dec(var_id, DEC_INVARIANT, &[]);
                            self.interface_vars.insert(var_id);
                            // Match SM5 ISGN register numbering (lower.rs flatten_sig_type):
                            // SV_Position occupies a register slot (v0 when first), advancing Location for subsequent fields.
                            next_vert_loc += ty_loc_slots(&f.ty, &self.structs);
                            self.mesh_vert_fields.push(MeshFieldOut {
                                path: f.path,
                                ty: f.ty,
                                var_id,
                                is_position: true,
                            });
                        } else {
                            let elem_spv = self.spv_type(&f.ty, false)?;
                            let arr_ty = self.spv.t_arr(elem_spv, max_v, None);
                            let var_id = self.spv.global_var(SC_OUTPUT, arr_ty);
                            self.spv.dec(var_id, DEC_LOCATION, &[next_vert_loc]);
                            next_vert_loc += ty_loc_slots(&f.ty, &self.structs);
                            if scalar_is_int_or_bool(&f.ty) {
                                self.spv.dec(var_id, DEC_FLAT, &[]);
                            }
                            self.interface_vars.insert(var_id);
                            self.mesh_vert_fields.push(MeshFieldOut {
                                path: f.path,
                                ty: f.ty,
                                var_id,
                                is_position: false,
                            });
                        }
                    }
                    self.scopes[0].insert(
                        p.name.clone(),
                        LocalVar {
                            ptr_id: 0,
                            ty: p.ty.clone(),
                            sc: SC_OUTPUT,
                            mesh_out_arr: Some(false),
                        },
                    );
                }
                MeshParamKind::Indices => {
                    let (idx_ty, max_p) = match &p.ty {
                        Ty::Array(inner, n) => ((**inner).clone(), (*n).max(1) as u32),
                        other => (other.clone(), 1),
                    };
                    self.mesh_max_prims = max_p;
                    let (expected_ty, builtin_id) = match self.mesh_topo {
                        MeshTopo::Triangle => (
                            Ty::Vec(ScalarTy::Uint, 3),
                            BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT,
                        ),
                        MeshTopo::Line => (
                            Ty::Vec(ScalarTy::Uint, 2),
                            BUILTIN_PRIMITIVE_LINE_INDICES_EXT,
                        ),
                        MeshTopo::Point => (
                            Ty::Scalar(ScalarTy::Uint),
                            BUILTIN_PRIMITIVE_POINT_INDICES_EXT,
                        ),
                    };
                    let elem_spv = self.spv_type(&expected_ty, false)?;
                    let arr_ty = self.spv.t_arr(elem_spv, max_p, None);
                    let var_id = self.spv.global_var(SC_OUTPUT, arr_ty);
                    self.spv.dec(var_id, DEC_BUILTIN, &[builtin_id]);
                    self.interface_vars.insert(var_id);
                    let _ = idx_ty;
                    self.mesh_indices_var = Some((var_id, expected_ty.clone()));
                    self.scopes[0].insert(
                        p.name.clone(),
                        LocalVar {
                            ptr_id: var_id,
                            ty: Ty::Array(Box::new(expected_ty), max_p as usize),
                            sc: SC_OUTPUT,
                            mesh_out_arr: None,
                        },
                    );
                }
                MeshParamKind::Primitives | MeshParamKind::None => {}
            }
        }

        // Pass 2: allocate PrimOut outputs strictly after all VertOut Location slots
        // so vertex and primitive attributes never collide in the shared Location space.
        let mut next_prim_loc = next_vert_loc;
        for p in &entry.params {
            if p.mesh_kind != MeshParamKind::Primitives {
                continue;
            }
            {
                let (elem_ty, max_p) = match &p.ty {
                    Ty::Array(inner, n) => ((**inner).clone(), (*n).max(1) as u32),
                    other => (other.clone(), 1),
                };
                if self.mesh_max_prims == 0 {
                    self.mesh_max_prims = max_p;
                }
                let mut fields = Vec::new();
                self.flatten_mesh_struct_fields(
                    &elem_ty,
                    p.semantic.as_ref(),
                    Vec::new(),
                    p.span,
                    "mesh primitive",
                    &mut fields,
                )?;
                for f in fields {
                    let sem_upper = f.semantic.as_ref().map(|s| s.name.to_ascii_uppercase());
                    if sem_upper.as_deref() == Some("SV_CULLPRIMITIVE") {
                        let arr_ty = self.spv.t_arr(self.spv.t_bool, max_p, None);
                        let var_id = self.spv.global_var(SC_OUTPUT, arr_ty);
                        self.spv
                            .dec(var_id, DEC_BUILTIN, &[BUILTIN_CULL_PRIMITIVE_EXT]);
                        self.spv.dec(var_id, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.interface_vars.insert(var_id);
                        self.mesh_prim_fields.push(MeshFieldOut {
                            path: f.path,
                            ty: Ty::Scalar(ScalarTy::Bool),
                            var_id,
                            is_position: false,
                        });
                    } else if sem_upper.as_deref() == Some("SV_RENDERTARGETARRAYINDEX") {
                        self.spv.caps.insert(CAP_SHADER_LAYER);
                        let arr_ty = self.spv.t_arr(self.spv.t_i32, max_p, None);
                        let var_id = self.spv.global_var(SC_OUTPUT, arr_ty);
                        self.spv.dec(var_id, DEC_BUILTIN, &[BUILTIN_LAYER]);
                        self.spv.dec(var_id, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.interface_vars.insert(var_id);
                        self.mesh_prim_fields.push(MeshFieldOut {
                            path: f.path,
                            ty: Ty::Scalar(ScalarTy::Int),
                            var_id,
                            is_position: false,
                        });
                    } else if sem_upper.as_deref() == Some("SV_PRIMITIVEID") {
                        self.spv.caps.insert(CAP_GEOMETRY);
                        let arr_ty = self.spv.t_arr(self.spv.t_u32, max_p, None);
                        let var_id = self.spv.global_var(SC_OUTPUT, arr_ty);
                        self.spv.dec(var_id, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                        self.spv.dec(var_id, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.interface_vars.insert(var_id);
                        self.mesh_prim_fields.push(MeshFieldOut {
                            path: f.path,
                            ty: Ty::Scalar(ScalarTy::Uint),
                            var_id,
                            is_position: false,
                        });
                    } else if sem_upper.as_deref() == Some("SV_VIEWPORTARRAYINDEX") {
                        self.spv.caps.insert(CAP_SHADER_VIEWPORT_INDEX);
                        let arr_ty = self.spv.t_arr(self.spv.t_i32, max_p, None);
                        let var_id = self.spv.global_var(SC_OUTPUT, arr_ty);
                        self.spv.dec(var_id, DEC_BUILTIN, &[BUILTIN_VIEWPORT_INDEX]);
                        self.spv.dec(var_id, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.interface_vars.insert(var_id);
                        self.mesh_prim_fields.push(MeshFieldOut {
                            path: f.path,
                            ty: Ty::Scalar(ScalarTy::Int),
                            var_id,
                            is_position: false,
                        });
                    } else {
                        let elem_spv = self.spv_type(&f.ty, false)?;
                        let arr_ty = self.spv.t_arr(elem_spv, max_p, None);
                        let var_id = self.spv.global_var(SC_OUTPUT, arr_ty);
                        self.spv.dec(var_id, DEC_LOCATION, &[next_prim_loc]);
                        self.spv.dec(var_id, DEC_PER_PRIMITIVE_EXT, &[]);
                        next_prim_loc += ty_loc_slots(&f.ty, &self.structs);
                        if scalar_is_int_or_bool(&f.ty) {
                            self.spv.dec(var_id, DEC_FLAT, &[]);
                        }
                        self.interface_vars.insert(var_id);
                        self.mesh_prim_fields.push(MeshFieldOut {
                            path: f.path,
                            ty: f.ty,
                            var_id,
                            is_position: false,
                        });
                    }
                }
                self.scopes[0].insert(
                    p.name.clone(),
                    LocalVar {
                        ptr_id: 0,
                        ty: p.ty.clone(),
                        sc: SC_OUTPUT,
                        mesh_out_arr: Some(true),
                    },
                );
            }
        }

        if self.mesh_max_verts == 0 {
            return Err(err(
                self.source_name,
                entry.span,
                "X3502",
                "mesh shader requires an `out vertices T verts[N]` parameter",
            ));
        }
        if self.mesh_max_prims == 0 {
            return Err(err(
                self.source_name,
                entry.span,
                "X3502",
                "mesh shader requires an `out indices` or `out primitives` parameter with size M",
            ));
        }

        let topo_mode = match self.mesh_topo {
            MeshTopo::Triangle => EXEC_MODE_OUTPUT_TRIANGLES_EXT,
            MeshTopo::Line => EXEC_MODE_OUTPUT_LINES_EXT,
            MeshTopo::Point => EXEC_MODE_OUTPUT_POINTS,
        };
        exec_modes.push(vec![EXEC_MODE_OUTPUT_VERTICES, self.mesh_max_verts]);
        exec_modes.push(vec![EXEC_MODE_OUTPUT_PRIMITIVES_EXT, self.mesh_max_prims]);
        exec_modes.push(vec![topo_mode]);
        Ok(())
    }

    fn setup_rt_entry(&mut self, entry: &FunctionDecl) -> Result<(), HlslCompileError> {
        if matches!(
            self.stage,
            ShaderStage::ClosestHit | ShaderStage::Miss | ShaderStage::AnyHit
        ) {
            if let Some(p) = entry.params.first() {
                let spv_ty = self.spv_type(&p.ty, false)?;
                let var_id = self.spv.global_var(SC_INCOMING_RAY_PAYLOAD_KHR, spv_ty);
                self.interface_vars.insert(var_id);
                self.incoming_payload_var = Some((p.name.clone(), var_id, p.ty.clone()));
                self.scopes[0].insert(
                    p.name.clone(),
                    LocalVar {
                        ptr_id: var_id,
                        ty: p.ty.clone(),
                        sc: SC_INCOMING_RAY_PAYLOAD_KHR,
                        mesh_out_arr: None,
                    },
                );
            }
            if matches!(self.stage, ShaderStage::ClosestHit | ShaderStage::AnyHit) {
                if let Some(attr_p) = entry.params.get(1) {
                    let spv_ty = self.spv_type(&attr_p.ty, false)?;
                    let var_id = self.spv.global_var(SC_HIT_ATTRIBUTE_KHR, spv_ty);
                    self.interface_vars.insert(var_id);
                    self.hit_attr_var = Some((attr_p.name.clone(), var_id, attr_p.ty.clone()));
                    self.scopes[0].insert(
                        attr_p.name.clone(),
                        LocalVar {
                            ptr_id: var_id,
                            ty: attr_p.ty.clone(),
                            sc: SC_HIT_ATTRIBUTE_KHR,
                            mesh_out_arr: None,
                        },
                    );
                }
            }
        } else if self.stage == ShaderStage::Callable {
            if let Some(p) = entry.params.first() {
                let spv_ty = self.spv_type(&p.ty, false)?;
                let var_id = self.spv.global_var(SC_INCOMING_CALLABLE_DATA_KHR, spv_ty);
                self.interface_vars.insert(var_id);
                self.incoming_callable_var = Some((p.name.clone(), var_id, p.ty.clone()));
                self.scopes[0].insert(
                    p.name.clone(),
                    LocalVar {
                        ptr_id: var_id,
                        ty: p.ty.clone(),
                        sc: SC_INCOMING_CALLABLE_DATA_KHR,
                        mesh_out_arr: None,
                    },
                );
            }
        }
        Ok(())
    }

    fn ensure_builtin_input(&mut self, builtin: u32, ty: &Ty) -> Result<u32, HlslCompileError> {
        if let Some(&v) = self.builtin_vars.get(&builtin) {
            return Ok(v);
        }
        let spv_ty = self.spv_type(ty, false)?;
        let var_id = self.spv.global_var(SC_INPUT, spv_ty);
        self.spv.dec(var_id, DEC_BUILTIN, &[builtin]);
        if builtin == BUILTIN_RAY_TMAX_KHR && self.stage == ShaderStage::Intersection {
            self.spv.dec(var_id, DEC_VOLATILE, &[]);
        }
        self.interface_vars.insert(var_id);
        self.builtin_vars.insert(builtin, var_id);
        Ok(var_id)
    }

    fn load_builtin(&mut self, builtin: u32, ty: Ty) -> Result<Val, HlslCompileError> {
        let var_id = self.ensure_builtin_input(builtin, &ty)?;
        let spv_ty = self.spv_type(&ty, false)?;
        let id = self.spv.alloc();
        push_inst(&mut self.fn_body, OP_LOAD, &[spv_ty, id, var_id]);
        Ok(Val { id, ty })
    }

    fn flatten_mesh_struct_fields(
        &self,
        ty: &Ty,
        sem: Option<&Semantic>,
        path: Vec<String>,
        span: Span,
        label: &str,
        out: &mut Vec<FlatMeshField>,
    ) -> Result<(), HlslCompileError> {
        match ty {
            Ty::Struct(sname) => {
                let sinfo = self.structs.get(sname).ok_or_else(|| {
                    err(
                        self.source_name,
                        span,
                        "X3000",
                        format!("unknown {label} struct `{sname}`"),
                    )
                })?;
                for f in &sinfo.fields {
                    let mut p = path.clone();
                    p.push(f.name.clone());
                    self.flatten_mesh_struct_fields(
                        &f.ty,
                        f.semantic.as_ref(),
                        p,
                        span,
                        label,
                        out,
                    )?;
                }
                Ok(())
            }
            other => {
                let leaf_path = if path.is_empty() {
                    vec!["value".to_owned()]
                } else {
                    path
                };
                out.push(FlatMeshField {
                    path: leaf_path,
                    ty: other.clone(),
                    semantic: sem.cloned(),
                });
                Ok(())
            }
        }
    }

    fn eval_entry_sysval_value(
        &mut self,
        ty: &Ty,
        sem: Option<&Semantic>,
        path: &str,
        is_struct_field: bool,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        match ty {
            Ty::Struct(sname) => {
                let fields = self
                    .structs
                    .get(sname)
                    .map(|s| s.fields.clone())
                    .ok_or_else(|| {
                        err(
                            self.source_name,
                            span,
                            "X3000",
                            format!("unknown struct `{sname}`"),
                        )
                    })?;
                let spv_ty = self.spv_type(ty, false)?;
                if fields.is_empty() {
                    let null_id = self.spv.alloc();
                    push_inst(
                        &mut self.spv.types_globals,
                        OP_CONSTANT_NULL,
                        &[spv_ty, null_id],
                    );
                    return Ok(Val {
                        id: null_id,
                        ty: ty.clone(),
                    });
                }
                let mut ops = Vec::with_capacity(2 + fields.len());
                let res_id = self.spv.alloc();
                ops.push(spv_ty);
                ops.push(res_id);
                for f in &fields {
                    let fpath = if path.is_empty() {
                        f.name.clone()
                    } else {
                        format!("{path}.{}", f.name)
                    };
                    let fv = self.eval_entry_sysval_value(
                        &f.ty,
                        f.semantic.as_ref(),
                        &fpath,
                        true,
                        span,
                    )?;
                    ops.push(fv.id);
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id: res_id,
                    ty: ty.clone(),
                })
            }
            Ty::Scalar(_) | Ty::Vec(_, _) => {
                let Some(sem) = sem else {
                    let msg = if is_struct_field {
                        format!("entry struct field `{path}` missing semantic")
                    } else {
                        format!("entry parameter `{path}` missing semantic")
                    };
                    return Err(err(self.source_name, span, "X3502", msg));
                };
                let up = sem.name.to_ascii_uppercase();
                match up.as_str() {
                    "SV_DISPATCHTHREADID" => {
                        let v3 = self.load_builtin(
                            BUILTIN_GLOBAL_INVOCATION_ID,
                            Ty::Vec(ScalarTy::Uint, 3),
                        )?;
                        self.coerce_val(v3, ty, span)
                    }
                    "SV_GROUPID" => {
                        let v3 =
                            self.load_builtin(BUILTIN_WORKGROUP_ID, Ty::Vec(ScalarTy::Uint, 3))?;
                        self.coerce_val(v3, ty, span)
                    }
                    "SV_GROUPTHREADID" => {
                        let v3 = self.load_builtin(
                            BUILTIN_LOCAL_INVOCATION_ID,
                            Ty::Vec(ScalarTy::Uint, 3),
                        )?;
                        self.coerce_val(v3, ty, span)
                    }
                    "SV_GROUPINDEX" => {
                        let u = self.load_builtin(
                            BUILTIN_LOCAL_INVOCATION_INDEX,
                            Ty::Scalar(ScalarTy::Uint),
                        )?;
                        self.coerce_val(u, ty, span)
                    }
                    "SV_VIEWID" if self.stage == ShaderStage::Mesh => {
                        self.spv.caps.insert(CAP_MULTI_VIEW);
                        let iv =
                            self.load_builtin(BUILTIN_VIEW_INDEX, Ty::Scalar(ScalarTy::Int))?;
                        self.coerce_val(iv, ty, span)
                    }
                    _ => {
                        let msg = if is_struct_field {
                            format!(
                                "unsupported system-value semantic `{}` on `{path}`",
                                sem.name
                            )
                        } else {
                            format!("unsupported system-value semantic `{}`", sem.name)
                        };
                        Err(err(self.source_name, span, "X3502", msg))
                    }
                }
            }
            _ => {
                let msg = if is_struct_field {
                    format!("unsupported system-value struct field type for `{path}`")
                } else {
                    format!("unsupported system-value parameter type for `{path}`")
                };
                Err(err(self.source_name, span, "X3502", msg))
            }
        }
    }

    fn bind_entry_sysval_params(&mut self, entry: &FunctionDecl) -> Result<(), HlslCompileError> {
        let is_ms_or_as = matches!(self.stage, ShaderStage::Mesh | ShaderStage::Amplification);
        for p in &entry.params {
            if p.mesh_kind != MeshParamKind::None {
                continue;
            }
            if !is_ms_or_as {
                let Some(ref sem) = p.semantic else {
                    continue;
                };
                let up = sem.name.to_ascii_uppercase();
                let val = match up.as_str() {
                    "SV_DISPATCHTHREADID" => {
                        let v3 = self.load_builtin(
                            BUILTIN_GLOBAL_INVOCATION_ID,
                            Ty::Vec(ScalarTy::Uint, 3),
                        )?;
                        self.coerce_val(v3, &p.ty, p.span)?
                    }
                    "SV_GROUPID" => {
                        let v3 =
                            self.load_builtin(BUILTIN_WORKGROUP_ID, Ty::Vec(ScalarTy::Uint, 3))?;
                        self.coerce_val(v3, &p.ty, p.span)?
                    }
                    "SV_GROUPTHREADID" => {
                        let v3 = self.load_builtin(
                            BUILTIN_LOCAL_INVOCATION_ID,
                            Ty::Vec(ScalarTy::Uint, 3),
                        )?;
                        self.coerce_val(v3, &p.ty, p.span)?
                    }
                    "SV_GROUPINDEX" => {
                        let u = self.load_builtin(
                            BUILTIN_LOCAL_INVOCATION_INDEX,
                            Ty::Scalar(ScalarTy::Uint),
                        )?;
                        self.coerce_val(u, &p.ty, p.span)?
                    }
                    _ => continue,
                };
                let ptr = self.alloc_local_var(&p.ty)?;
                push_inst(&mut self.fn_body, OP_STORE, &[ptr, val.id]);
                self.scopes[0].insert(
                    p.name.clone(),
                    LocalVar {
                        ptr_id: ptr,
                        ty: p.ty.clone(),
                        sc: SC_FUNCTION,
                        mesh_out_arr: None,
                    },
                );
                continue;
            }
            let val =
                self.eval_entry_sysval_value(&p.ty, p.semantic.as_ref(), &p.name, false, p.span)?;
            let ptr = self.alloc_local_var(&p.ty)?;
            push_inst(&mut self.fn_body, OP_STORE, &[ptr, val.id]);
            self.scopes[0].insert(
                p.name.clone(),
                LocalVar {
                    ptr_id: ptr,
                    ty: p.ty.clone(),
                    sc: SC_FUNCTION,
                    mesh_out_arr: None,
                },
            );
        }
        Ok(())
    }

    // ========================================================================
    // Type Conversion & Memory Layout
    // ========================================================================

    fn ty_contains_16bit(&self, ty: &Ty, depth: u32) -> bool {
        if depth > 16 {
            return false;
        }
        match ty {
            Ty::Scalar(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16)
            | Ty::Vec(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16, _)
            | Ty::Mat {
                elem: ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16,
                ..
            } => true,
            Ty::Array(elem, _) => self.ty_contains_16bit(elem, depth + 1),
            Ty::Struct(name) => self.structs.get(name).is_some_and(|s| {
                s.fields
                    .iter()
                    .any(|f| self.ty_contains_16bit(&f.ty, depth + 1))
            }),
            _ => false,
        }
    }

    fn scalar_spv(&mut self, s: ScalarTy) -> u32 {
        match s {
            ScalarTy::Void => self.spv.t_void,
            ScalarTy::Bool => self.spv.t_bool,
            ScalarTy::Int16 => self.spv.ensure_i16(),
            ScalarTy::Uint16 => self.spv.ensure_u16(),
            ScalarTy::Float16 => self.spv.ensure_f16(),
            ScalarTy::Int => self.spv.t_i32,
            ScalarTy::Uint => self.spv.t_u32,
            ScalarTy::Int64 => self.spv.ensure_i64(),
            ScalarTy::Uint64 => self.spv.ensure_u64(),
            ScalarTy::Float => self.spv.t_f32,
            ScalarTy::Double => self.spv.ensure_f64(),
        }
    }

    /// HLSL 16-byte register packing matching `lower.rs::pack_cbuffer_ty`.
    /// Returns `(field_vec4, field_comp, next_vec4, next_comp)`.
    fn hlsl_cbuffer_pack_ty(&self, ty: &Ty, mut v: u32, mut c: u8) -> (u32, u8, u32, u8) {
        match ty {
            Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => {
                if c + 2 > 4 {
                    v += 1;
                    c = 0;
                }
                (v, c, v, c + 2)
            }
            Ty::Scalar(_) => {
                if c > 3 {
                    v += 1;
                    c = 0;
                }
                (v, c, v, c + 1)
            }
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, n) => {
                let w = (*n).saturating_mul(2);
                if c > 0 {
                    v += 1;
                    c = 0;
                }
                let next_v = v + u32::from(w / 4);
                let next_c = w % 4;
                (v, c, next_v, next_c)
            }
            Ty::Vec(_, n) => {
                if c + *n > 4 {
                    v += 1;
                    c = 0;
                }
                (v, c, v, c + *n)
            }
            Ty::Mat {
                rows,
                cols,
                row_major,
                ..
            } => {
                if c > 0 {
                    v += 1;
                }
                let slots = if *row_major {
                    u32::from(*rows)
                } else {
                    u32::from(*cols)
                };
                (v, 0, v + slots, 0)
            }
            Ty::Array(elem, len) => {
                if c > 0 {
                    v += 1;
                }
                let start_v = v;
                let mut cur_v = v;
                for _ in 0..*len {
                    let (_, _, nv, nc) = self.hlsl_cbuffer_pack_ty(elem, cur_v, 0);
                    cur_v = if nc > 0 { nv + 1 } else { nv };
                }
                (start_v, 0, cur_v, 0)
            }
            Ty::Struct(sname) => {
                if c > 0 {
                    v += 1;
                }
                let base_v = v;
                if let Some(st) = self.structs.get(sname) {
                    let mut cur_v = base_v;
                    let mut cur_c = 0u8;
                    let mut max_end = base_v;
                    for f in &st.fields {
                        let (sv, sc) = f
                            .packoffset
                            .map_or((cur_v, cur_c), |(rv, rc)| (base_v + rv, rc));
                        let (_, _, nv, nc) = self.hlsl_cbuffer_pack_ty(&f.ty, sv, sc);
                        cur_v = nv;
                        cur_c = nc;
                        let end_v = if nc > 0 { nv + 1 } else { nv };
                        max_end = max_end.max(end_v);
                    }
                    let next_v = max_end.max(base_v + 1);
                    (base_v, 0, next_v, 0)
                } else {
                    (base_v, 0, base_v + 1, 0)
                }
            }
            _ => (v, c, v + 1, 0),
        }
    }

    fn hlsl_cbuffer_size_align(&self, ty: &Ty) -> (u32, u32) {
        match ty {
            Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => (8, 8),
            Ty::Scalar(_) => (4, 4),
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, n) => {
                let w = u32::from(*n) * 8;
                (w, if *n == 2 { 16 } else { 32 })
            }
            Ty::Vec(_, 2) => (8, 8),
            Ty::Vec(_, 3) => (12, 16),
            Ty::Vec(_, 4) => (16, 16),
            Ty::Mat {
                rows,
                cols,
                row_major,
                ..
            } => {
                let vecs = if *row_major { *rows } else { *cols };
                ((vecs as u32) * 16, 16)
            }
            Ty::Array(elem, n) => {
                let (_, _, nv, nc) = self.hlsl_cbuffer_pack_ty(elem, 0, 0);
                let elem_v = if nc > 0 { nv + 1 } else { nv }.max(1);
                let stride = elem_v * 16;
                (stride * (*n).max(1) as u32, 16)
            }
            Ty::Struct(_) => {
                let (_, _, nv, nc) = self.hlsl_cbuffer_pack_ty(ty, 0, 0);
                let vecs = if nc > 0 { nv + 1 } else { nv }.max(1);
                (vecs * 16, 16)
            }
            _ => (16, 16),
        }
    }

    fn is_std140_member_ok(ty: &Ty, offset: u32) -> bool {
        match ty {
            Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => offset % 8 == 0,
            Ty::Scalar(ScalarTy::Bool | ScalarTy::Int16 | ScalarTy::Uint16 | ScalarTy::Float16) => {
                false
            }
            Ty::Scalar(_) => offset % 4 == 0,
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, 2) => offset % 16 == 0,
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, _) => offset % 32 == 0,
            Ty::Vec(ScalarTy::Bool | ScalarTy::Int16 | ScalarTy::Uint16 | ScalarTy::Float16, _) => {
                false
            }
            Ty::Vec(_, 2) => offset % 8 == 0,
            Ty::Vec(_, _) => offset % 16 == 0,
            Ty::Mat { .. } | Ty::Array(_, _) | Ty::Struct(_) => offset % 16 == 0,
            _ => offset % 16 == 0,
        }
    }

    /// Emit one HLSL-packed field inside a `Uniform` `OpTypeStruct`.
    /// When the HLSL offset is not aligned to Vulkan std140 (e.g. `float3` at `+4` inside
    /// `struct Inner { float a; float3 b; }`), emit consecutive 4-byte-aligned scalar members
    /// so both `validate_spirv` and Vulkan drivers without `VK_EXT_scalar_block_layout`
    /// accept the block cleanly while preserving exact HLSL byte offsets.
    fn emit_uniform_struct_field(
        &mut self,
        struct_id: u32,
        member_spv: &mut Vec<u32>,
        ty: &Ty,
        m_off: u32,
    ) -> Result<UniformMemberLayout, HlslCompileError> {
        if Self::is_std140_member_ok(ty, m_off) {
            let midx = member_spv.len() as u32;
            let m_id = self.spv_type_layout(ty, StructLayout::Uniform)?;
            member_spv.push(m_id);
            self.spv.member_dec(struct_id, midx, DEC_OFFSET, &[m_off]);
            if let Ty::Mat {
                elem, row_major, ..
            } = unwrap_array_ty(ty)
            {
                if matches!(elem, ScalarTy::Float | ScalarTy::Float16 | ScalarTy::Double) {
                    self.spv
                        .member_dec(struct_id, midx, DEC_MATRIX_STRIDE, &[16]);
                    self.spv.member_dec(
                        struct_id,
                        midx,
                        if *row_major {
                            DEC_ROW_MAJOR
                        } else {
                            DEC_COL_MAJOR
                        },
                        &[],
                    );
                }
            }
            return Ok(UniformMemberLayout::Direct(midx));
        }

        let first = member_spv.len() as u32;
        let (scalar_spv, word_count) = match ty {
            Ty::Vec(s @ (ScalarTy::Float | ScalarTy::Int | ScalarTy::Uint), n) => {
                (self.scalar_spv(*s), u32::from(*n))
            }
            Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => {
                (self.spv.t_u32, 2)
            }
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, n) => {
                (self.spv.t_u32, u32::from(*n) * 2)
            }
            Ty::Scalar(ScalarTy::Bool | ScalarTy::Int16 | ScalarTy::Uint16 | ScalarTy::Float16) => {
                (self.spv.t_u32, 1)
            }
            Ty::Vec(ScalarTy::Bool | ScalarTy::Int16 | ScalarTy::Uint16 | ScalarTy::Float16, n) => {
                (self.spv.t_u32, u32::from(*n))
            }
            other => {
                let (sz, _) = self.hlsl_cbuffer_size_align(other);
                (self.spv.t_u32, (sz / 4).max(1))
            }
        };
        for j in 0..word_count {
            let midx = first + j;
            member_spv.push(scalar_spv);
            self.spv
                .member_dec(struct_id, midx, DEC_OFFSET, &[m_off + j * 4]);
        }
        Ok(UniformMemberLayout::UnpackedScalars {
            first,
            count: word_count,
        })
    }

    fn std140_size_align(&self, ty: &Ty) -> (u32, u32) {
        self.hlsl_cbuffer_size_align(ty)
    }

    fn std430_size_align(&self, ty: &Ty) -> (u32, u32) {
        match ty {
            Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => (8, 8),
            Ty::Scalar(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16) => (2, 2),
            Ty::Scalar(_) => (4, 4),
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, 2) => (16, 16),
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, 3) => (24, 32),
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, 4) => (32, 32),
            Ty::Vec(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16, 2) => (4, 4),
            Ty::Vec(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16, 3) => (6, 8),
            Ty::Vec(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16, 4) => (8, 8),
            Ty::Vec(_, 2) => (8, 8),
            Ty::Vec(_, 3) => (12, 16),
            Ty::Vec(_, 4) => (16, 16),
            Ty::Mat {
                rows,
                cols,
                row_major,
                ..
            } => {
                let vecs = if *row_major { *rows } else { *cols };
                ((vecs as u32) * 16, 16)
            }
            Ty::Array(elem, n) => {
                let (es, ea) = self.std430_size_align(elem);
                let stride = align_up(es, ea);
                (stride * (*n).max(1) as u32, ea)
            }
            Ty::Struct(name) => {
                let mut off = 0u32;
                let mut max_a = 2u32;
                let mut has_fields = false;
                if let Some(s) = self.structs.get(name) {
                    has_fields = !s.fields.is_empty();
                    for f in &s.fields {
                        let (fs, fa) = self.std430_size_align(&f.ty);
                        max_a = max_a.max(fa);
                        off = align_up(off, fa) + fs;
                    }
                }
                if !has_fields {
                    (4, 4)
                } else {
                    (align_up(off, max_a), max_a)
                }
            }
            _ => (16, 16),
        }
    }

    fn spv_type(&mut self, ty: &Ty, layout: bool) -> Result<u32, HlslCompileError> {
        self.spv_type_layout(
            ty,
            if layout {
                StructLayout::Storage
            } else {
                StructLayout::None
            },
        )
    }

    fn spv_type_layout(&mut self, ty: &Ty, layout: StructLayout) -> Result<u32, HlslCompileError> {
        match ty {
            Ty::Scalar(s) => Ok(self.scalar_spv(*s)),
            Ty::Vec(s, n) => {
                let sc = self.scalar_spv(*s);
                Ok(self.spv.t_vec(sc, *n))
            }
            Ty::Mat {
                elem, rows, cols, ..
            } => {
                let sc = self.scalar_spv(*elem);
                let col_ty = self.spv.t_vec(sc, *rows);
                if matches!(elem, ScalarTy::Float | ScalarTy::Float16 | ScalarTy::Double) {
                    Ok(self.spv.t_mat(col_ty, *cols))
                } else {
                    // SPIR-V OpTypeMatrix requires a floating-point column vector; represent
                    // integer/bool matrices as arrays of column vectors.
                    let stride = match layout {
                        StructLayout::None => None,
                        StructLayout::Uniform | StructLayout::Storage => Some(16),
                    };
                    Ok(self.spv.t_arr(col_ty, u32::from(*cols), stride))
                }
            }
            Ty::Array(elem, n) => {
                let es = self.spv_type_layout(elem, layout)?;
                let stride = match layout {
                    StructLayout::Uniform => {
                        let (sz, al) = self.std140_size_align(elem);
                        Some(align_up(sz.max(4), align_up(al, 16)))
                    }
                    StructLayout::Storage => {
                        let (sz, al) = self.std430_size_align(elem);
                        Some(align_up(sz.max(2), al.max(2)))
                    }
                    StructLayout::None => None,
                };
                Ok(self.spv.t_arr(es, *n as u32, stride))
            }
            Ty::Struct(name) => {
                let key = (name.clone(), layout);
                if let Some(&id) = self.spv.struct_types.get(&key) {
                    return Ok(id);
                }
                let info = self.structs.get(name).cloned().ok_or_else(|| {
                    err(
                        self.source_name,
                        Span::new(1, 1),
                        "X3000",
                        format!("unknown struct type `{name}`"),
                    )
                })?;
                let id = self.spv.alloc();
                self.spv.struct_types.insert(key, id);
                let mut members = Vec::with_capacity(info.fields.len());
                if layout == StructLayout::Uniform {
                    let mut vec4_idx = 0u32;
                    let mut comp = 0u8;
                    let mut field_layouts = Vec::with_capacity(info.fields.len());
                    for f in &info.fields {
                        let (sv, sc) = f.packoffset.unwrap_or((vec4_idx, comp));
                        let (fv, fc, next_v, next_c) = self.hlsl_cbuffer_pack_ty(&f.ty, sv, sc);
                        let m_off = fv * 16 + u32::from(fc) * 4;
                        let mlay =
                            self.emit_uniform_struct_field(id, &mut members, &f.ty, m_off)?;
                        vec4_idx = next_v;
                        comp = next_c;
                        field_layouts.push(mlay);
                    }
                    self.uniform_struct_fields
                        .insert(name.clone(), field_layouts);
                } else {
                    let mut off = 0u32;
                    for (idx, f) in info.fields.iter().enumerate() {
                        let mt = self.spv_type_layout(&f.ty, layout)?;
                        members.push(mt);
                        if layout == StructLayout::Storage {
                            let (sz, al) = self.std430_size_align(&f.ty);
                            off = align_up(off, al);
                            self.spv.member_dec(id, idx as u32, DEC_OFFSET, &[off]);
                            if let Ty::Mat {
                                elem, row_major, ..
                            } = unwrap_array_ty(&f.ty)
                            {
                                if matches!(
                                    elem,
                                    ScalarTy::Float | ScalarTy::Float16 | ScalarTy::Double
                                ) {
                                    self.spv
                                        .member_dec(id, idx as u32, DEC_MATRIX_STRIDE, &[16]);
                                    self.spv.member_dec(
                                        id,
                                        idx as u32,
                                        if *row_major {
                                            DEC_ROW_MAJOR
                                        } else {
                                            DEC_COL_MAJOR
                                        },
                                        &[],
                                    );
                                }
                            }
                            off += sz;
                        }
                    }
                }
                let mut ops = vec![id];
                ops.extend_from_slice(&members);
                push_inst(&mut self.spv.types_globals, OP_TYPE_STRUCT, &ops);
                Ok(id)
            }
            Ty::RaytracingAccelerationStructure => Ok(self.spv.t_accel()),
            other => Err(err(
                self.source_name,
                Span::new(1, 1),
                "X3000",
                format!("unsupported type `{other:?}` in DX12U HLSL compiler"),
            )),
        }
    }

    fn alloc_local_var(&mut self, ty: &Ty) -> Result<u32, HlslCompileError> {
        let spv_ty = self.spv_type(ty, false)?;
        let ptr_ty = self.spv.t_ptr(SC_FUNCTION, spv_ty);
        let id = self.spv.alloc();
        push_inst(&mut self.fn_vars, OP_VARIABLE, &[ptr_ty, id, SC_FUNCTION]);
        Ok(id)
    }

    fn ensure_ray_payload_global(&mut self, ty: &Ty) -> Result<u32, HlslCompileError> {
        let key = format!("{ty:?}");
        if let Some(&(vid, _)) = self.ray_payload_globals.get(&key) {
            return Ok(vid);
        }
        let spv_ty = self.spv_type(ty, false)?;
        let vid = self.spv.global_var(SC_RAY_PAYLOAD_KHR, spv_ty);
        self.interface_vars.insert(vid);
        self.ray_payload_globals.insert(key, (vid, ty.clone()));
        Ok(vid)
    }

    fn ensure_callable_data_global(&mut self, ty: &Ty) -> Result<u32, HlslCompileError> {
        let key = format!("{ty:?}");
        if let Some(&(vid, _)) = self.callable_data_globals.get(&key) {
            return Ok(vid);
        }
        let spv_ty = self.spv_type(ty, false)?;
        let vid = self.spv.global_var(SC_CALLABLE_DATA_KHR, spv_ty);
        self.interface_vars.insert(vid);
        self.callable_data_globals.insert(key, (vid, ty.clone()));
        Ok(vid)
    }

    fn ensure_hit_attr_global(&mut self, ty: &Ty, span: Span) -> Result<u32, HlslCompileError> {
        if let Some((_, vid, existing_ty)) = &self.hit_attr_var {
            if existing_ty != ty {
                return Err(err(
                    self.source_name,
                    span,
                    "X3000",
                    format!(
                        "conflicting hit attribute types in ReportHit: {existing_ty:?} vs {ty:?}"
                    ),
                ));
            }
            return Ok(*vid);
        }
        let spv_ty = self.spv_type(ty, false)?;
        let vid = self.spv.global_var(SC_HIT_ATTRIBUTE_KHR, spv_ty);
        self.interface_vars.insert(vid);
        self.hit_attr_var = Some(("__hit_attr".to_owned(), vid, ty.clone()));
        Ok(vid)
    }

    fn ensure_uav_buf_u64_var(&mut self, var_id: u32, space: u32, spv_bind: u32) -> u32 {
        if let Some(&v64) = self.uav_buf_u64_vars.get(&var_id) {
            return v64;
        }
        let t_u64 = self.spv.ensure_u64();
        let rt_arr = self.spv.t_rt_arr(t_u64, 8);
        let block = self.spv.alloc();
        push_inst(
            &mut self.spv.types_globals,
            OP_TYPE_STRUCT,
            &[block, rt_arr],
        );
        self.spv.dec(block, DEC_BLOCK, &[]);
        self.spv.member_dec(block, 0, DEC_OFFSET, &[0]);
        let v64 = self.spv.global_var(SC_STORAGE_BUFFER, block);
        self.spv.dec(v64, DEC_DESCRIPTOR_SET, &[space]);
        self.spv.dec(v64, DEC_BINDING, &[spv_bind]);
        self.interface_vars.insert(v64);
        self.uav_buf_u64_vars.insert(var_id, v64);
        v64
    }

    fn ensure_uav_buf_u32_var(&mut self, var_id: u32, space: u32, spv_bind: u32) -> u32 {
        if let Some(&v32) = self.uav_buf_u32_vars.get(&var_id) {
            return v32;
        }
        let t_u32 = self.spv.t_u32;
        let rt_arr = self.spv.t_rt_arr(t_u32, 4);
        let block = self.spv.alloc();
        push_inst(
            &mut self.spv.types_globals,
            OP_TYPE_STRUCT,
            &[block, rt_arr],
        );
        self.spv.dec(block, DEC_BLOCK, &[]);
        self.spv.member_dec(block, 0, DEC_OFFSET, &[0]);
        let v32 = self.spv.global_var(SC_STORAGE_BUFFER, block);
        self.spv.dec(v32, DEC_DESCRIPTOR_SET, &[space]);
        self.spv.dec(v32, DEC_BINDING, &[spv_bind]);
        self.interface_vars.insert(v32);
        self.uav_buf_u32_vars.insert(var_id, v32);
        v32
    }

    /// Resolve an `RWStructuredBuffer<T>` scalar/struct-field/vector-component expression to a
    /// `Pointer<StorageBuffer, u32>` using an aliased `u32` SSBO view (matching `std430_size_align`
    /// offsets). Used for float `InterlockedExchange` / `InterlockedCompareExchange` /
    /// `InterlockedCompareStore` in Logical SPIR-V where pointer bitcasts are disallowed.
    fn emit_struct_buf_word_ptr(&mut self, expr: &Expr) -> Result<Option<u32>, HlslCompileError> {
        enum Step<'e> {
            Field(String),
            Index(&'e Expr),
        }
        let mut steps = Vec::new();
        let mut cur = expr;
        loop {
            match &cur.kind {
                ExprKind::Member(base, field) => {
                    steps.push(Step::Field(field.clone()));
                    cur = base;
                }
                ExprKind::Index(base, idx) => {
                    steps.push(Step::Index(idx));
                    cur = base;
                }
                ExprKind::Ident(rname) => {
                    let Some(ResourceBindingInfo::StructuredBuf {
                        var_id,
                        elem_ty,
                        stride,
                        rw: true,
                        ..
                    }) = self.lookup_resource(rname)
                    else {
                        return Ok(None);
                    };
                    let Some(&(space, spv_bind)) = self.storage_buf_bindings.get(&var_id) else {
                        return Ok(None);
                    };
                    steps.reverse();
                    let Some(Step::Index(elem_idx_expr)) = steps.first() else {
                        return Ok(None);
                    };
                    let elem_idx_v = self.emit_expr(elem_idx_expr)?;
                    let elem_idx_u = self.coerce_val(
                        elem_idx_v,
                        &Ty::Scalar(ScalarTy::Uint),
                        elem_idx_expr.span,
                    )?;
                    let stride_words = (stride / 4).max(1);
                    let mut word_idx = if stride_words == 1 {
                        elem_idx_u.id
                    } else {
                        let cs = self.spv.const_u32(stride_words);
                        let mul = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_I_MUL,
                            &[self.spv.t_u32, mul, elem_idx_u.id, cs],
                        );
                        mul
                    };
                    let mut cur_ty = elem_ty;
                    for step in &steps[1..] {
                        match step {
                            Step::Field(field) => match cur_ty.clone() {
                                Ty::Struct(sname) => {
                                    let Some(info) = self.structs.get(&sname).cloned() else {
                                        return Ok(None);
                                    };
                                    let mut off = 0u32;
                                    let mut found = None;
                                    for f in &info.fields {
                                        let (fs, fa) = self.std430_size_align(&f.ty);
                                        off = align_up(off, fa);
                                        if f.name == *field {
                                            found = Some((off, f.ty.clone()));
                                            break;
                                        }
                                        off += fs;
                                    }
                                    let Some((foff, fty)) = found else {
                                        return Ok(None);
                                    };
                                    let fw = foff / 4;
                                    if fw != 0 {
                                        let cw = self.spv.const_u32(fw);
                                        let add = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_I_ADD,
                                            &[self.spv.t_u32, add, word_idx, cw],
                                        );
                                        word_idx = add;
                                    }
                                    cur_ty = fty;
                                }
                                Ty::Vec(s, n) => {
                                    let Some(comps) = parse_swizzle(field, n) else {
                                        return Ok(None);
                                    };
                                    if comps.len() != 1 {
                                        return Ok(None);
                                    }
                                    let fw = u32::from(comps[0]);
                                    if fw != 0 {
                                        let cw = self.spv.const_u32(fw);
                                        let add = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_I_ADD,
                                            &[self.spv.t_u32, add, word_idx, cw],
                                        );
                                        word_idx = add;
                                    }
                                    cur_ty = Ty::Scalar(s);
                                }
                                _ => return Ok(None),
                            },
                            Step::Index(ie) => {
                                let iv = self.emit_expr(ie)?;
                                let iu =
                                    self.coerce_val(iv, &Ty::Scalar(ScalarTy::Uint), ie.span)?;
                                match cur_ty.clone() {
                                    Ty::Array(sub, _) => {
                                        let (es, ea) = self.std430_size_align(&sub);
                                        let arr_stride_w = (align_up(es, ea) / 4).max(1);
                                        let delta = if arr_stride_w == 1 {
                                            iu.id
                                        } else {
                                            let cs = self.spv.const_u32(arr_stride_w);
                                            let mul = self.spv.alloc();
                                            push_inst(
                                                &mut self.fn_body,
                                                OP_I_MUL,
                                                &[self.spv.t_u32, mul, iu.id, cs],
                                            );
                                            mul
                                        };
                                        let add = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_I_ADD,
                                            &[self.spv.t_u32, add, word_idx, delta],
                                        );
                                        word_idx = add;
                                        cur_ty = *sub;
                                    }
                                    Ty::Vec(s, _) => {
                                        let add = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_I_ADD,
                                            &[self.spv.t_u32, add, word_idx, iu.id],
                                        );
                                        word_idx = add;
                                        cur_ty = Ty::Scalar(s);
                                    }
                                    _ => return Ok(None),
                                }
                            }
                        }
                    }
                    let u32_var = self.ensure_uav_buf_u32_var(var_id, space, spv_bind);
                    let c0 = self.spv.const_u32(0);
                    let ptr_ty = self.spv.t_ptr(SC_STORAGE_BUFFER, self.spv.t_u32);
                    let ac = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_ACCESS_CHAIN,
                        &[ptr_ty, ac, u32_var, c0, word_idx],
                    );
                    return Ok(Some(ac));
                }
                _ => return Ok(None),
            }
        }
    }

    fn lookup_var(&self, name: &str) -> Option<LocalVar> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    fn lookup_resource(&self, name: &str) -> Option<ResourceBindingInfo> {
        for scope in self.res_alias_scopes.iter().rev() {
            if let Some(r) = scope.get(name) {
                return Some(r.clone());
            }
        }
        self.resources.get(name).cloned()
    }

    fn has_resource(&self, name: &str) -> bool {
        self.lookup_resource(name).is_some()
    }

    fn has_resource_or_array(&self, name: &str) -> bool {
        self.lookup_resource(name).is_some() || self.resource_arrays.contains_key(name)
    }

    fn emit_load_res(&mut self, spv_ty: u32, var_id: u32) -> u32 {
        let id = self.spv.alloc();
        push_inst(&mut self.fn_body, OP_LOAD, &[spv_ty, id, var_id]);
        if self.non_uniform_ids.contains(&var_id) {
            self.spv.dec(id, DEC_NON_UNIFORM, &[]);
            self.non_uniform_ids.insert(id);
        }
        id
    }

    fn emit_sampled_img(&mut self, si_ty: u32, img_id: u32, samp_id: u32) -> u32 {
        let id = self.spv.alloc();
        push_inst(
            &mut self.fn_body,
            OP_SAMPLED_IMAGE,
            &[si_ty, id, img_id, samp_id],
        );
        if self.non_uniform_ids.contains(&img_id) || self.non_uniform_ids.contains(&samp_id) {
            self.spv.dec(id, DEC_NON_UNIFORM, &[]);
            self.non_uniform_ids.insert(id);
        }
        id
    }

    fn expr_is_non_uniform(&self, e: &Expr) -> bool {
        let (inner, nu) = peel_non_uniform(e);
        nu || matches!(&inner.kind, ExprKind::Ident(n) if self.non_uniform_vars.contains(n))
    }

    fn alloc_bindless_slot(&mut self, preferred_bind: u32) -> (u32, u32) {
        let mut space = 0u32;
        while self
            .used_bindless_bindings
            .contains(&(space, preferred_bind))
        {
            space = space.saturating_add(1);
        }
        self.used_bindless_bindings.insert((space, preferred_bind));
        (space, preferred_bind)
    }

    fn with_accessed_var(template: &ResourceBindingInfo, ac_var: u32) -> ResourceBindingInfo {
        match template.clone() {
            ResourceBindingInfo::StructuredBuf {
                elem_ty,
                stride,
                rw,
                counter_var_id,
                ..
            } => ResourceBindingInfo::StructuredBuf {
                var_id: ac_var,
                elem_ty,
                stride,
                rw,
                counter_var_id,
            },
            ResourceBindingInfo::ByteAddressBuf {
                rw,
                space,
                spv_bind,
                ..
            } => ResourceBindingInfo::ByteAddressBuf {
                var_id: ac_var,
                rw,
                space,
                spv_bind,
            },
            ResourceBindingInfo::Texture {
                elem_ty,
                dim,
                arrayed,
                ms,
                ..
            } => ResourceBindingInfo::Texture {
                var_id: ac_var,
                elem_ty,
                dim,
                arrayed,
                ms,
            },
            ResourceBindingInfo::RwTexture {
                elem_ty,
                dim,
                arrayed,
                coord_comps,
                ..
            } => ResourceBindingInfo::RwTexture {
                var_id: ac_var,
                elem_ty,
                dim,
                arrayed,
                coord_comps,
            },
            ResourceBindingInfo::TypedBuf { elem_ty, rw, .. } => ResourceBindingInfo::TypedBuf {
                var_id: ac_var,
                elem_ty,
                rw,
            },
            ResourceBindingInfo::Sampler { .. } => ResourceBindingInfo::Sampler { var_id: ac_var },
            ResourceBindingInfo::AccelStruct { .. } => {
                ResourceBindingInfo::AccelStruct { var_id: ac_var }
            }
            ResourceBindingInfo::CBuffer {
                fields,
                single_value,
                ..
            } => ResourceBindingInfo::CBuffer {
                var_id: ac_var,
                fields,
                single_value,
            },
        }
    }

    fn index_resource_array_info(
        &mut self,
        arr: &ResourceArrayInfo,
        idx_expr: &Expr,
        non_uniform: bool,
    ) -> Result<ResourceBindingInfo, HlslCompileError> {
        let iv = self.emit_expr(idx_expr)?;
        let iu = self.coerce_val(iv, &Ty::Scalar(ScalarTy::Uint), idx_expr.span)?;
        let is_nu = non_uniform || self.expr_is_non_uniform(idx_expr);
        self.spv
            .exts
            .insert("SPV_EXT_descriptor_indexing".to_owned());
        if arr.dyn_cap != 0 {
            self.spv.caps.insert(arr.dyn_cap);
        }
        if is_nu {
            self.spv.caps.insert(CAP_SHADER_NON_UNIFORM);
            if arr.non_uniform_cap != 0 {
                self.spv.caps.insert(arr.non_uniform_cap);
            }
        }
        let ptr_ty = self.spv.t_ptr(arr.sc, arr.elem_spv);
        let ac = self.spv.alloc();
        push_inst(
            &mut self.fn_body,
            OP_ACCESS_CHAIN,
            &[ptr_ty, ac, arr.arr_var, iu.id],
        );
        if is_nu {
            self.spv.dec(ac, DEC_NON_UNIFORM, &[]);
            self.non_uniform_ids.insert(ac);
        }
        if !arr.rw && arr.sc == SC_STORAGE_BUFFER {
            self.ro_storage_bufs.insert(ac);
        }
        self.storage_buf_bindings
            .insert(ac, (arr.space, arr.spv_bind));
        Ok(Self::with_accessed_var(&arr.template, ac))
    }

    fn ensure_bindless_heap_array(
        &mut self,
        ty: &Ty,
        heap: &'static str,
        span: Span,
    ) -> Result<ResourceArrayInfo, HlslCompileError> {
        if heap == "SamplerDescriptorHeap" && !matches!(ty, Ty::SamplerState { .. }) {
            return Err(err(
                self.source_name,
                span,
                "X3013",
                "SamplerDescriptorHeap can only be used as SamplerState or SamplerComparisonState",
            ));
        }
        let key = format!("{heap}:{ty:?}");
        if let Some(info) = self.bindless_vars.get(&key) {
            return Ok(info.clone());
        }
        self.spv
            .exts
            .insert("SPV_EXT_descriptor_indexing".to_owned());
        self.spv.caps.insert(CAP_RUNTIME_DESCRIPTOR_ARRAY);
        let info = match ty {
            Ty::SamplerState { .. } => {
                let samp_ty = self.spv.t_sampler();
                let rt_ty = self.spv.t_rt_arr_unstrided(samp_ty);
                let arr_var = self.spv.global_var(SC_UNIFORM_CONSTANT, rt_ty);
                let (space, spv_bind) =
                    self.alloc_bindless_slot(SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY);
                self.spv.dec(arr_var, DEC_DESCRIPTOR_SET, &[space]);
                self.spv.dec(arr_var, DEC_BINDING, &[spv_bind]);
                self.interface_vars.insert(arr_var);
                self.bindings.push(DxbcSpirvBinding {
                    kind: DxbcBindingKind::BindlessSamplerArray,
                    register: 0,
                    space,
                    spirv_binding: spv_bind,
                    vec4_count_or_stride: 0,
                });
                ResourceArrayInfo {
                    arr_var,
                    elem_spv: samp_ty,
                    sc: SC_UNIFORM_CONSTANT,
                    template: ResourceBindingInfo::Sampler { var_id: arr_var },
                    dyn_cap: CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
                    non_uniform_cap: CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                    space,
                    spv_bind,
                    rw: false,
                }
            }
            Ty::Texture1D(elem)
            | Ty::Texture1DArray(elem)
            | Ty::Texture2D(elem)
            | Ty::Texture2DArray(elem)
            | Ty::Texture3D(elem)
            | Ty::TextureCube(elem)
            | Ty::TextureCubeArray(elem)
            | Ty::Texture2DMS(elem)
            | Ty::Texture2DMSArray(elem) => {
                let (dim, arrayed, ms) = match ty {
                    Ty::Texture1D(_) => (DIM_1D, 0u32, 0u32),
                    Ty::Texture1DArray(_) => (DIM_1D, 1, 0),
                    Ty::Texture2D(_) => (DIM_2D, 0, 0),
                    Ty::Texture2DArray(_) => (DIM_2D, 1, 0),
                    Ty::Texture3D(_) => (DIM_3D, 0, 0),
                    Ty::TextureCube(_) => (DIM_CUBE, 0, 0),
                    Ty::TextureCubeArray(_) => (DIM_CUBE, 1, 0),
                    Ty::Texture2DMS(_) => (DIM_2D, 0, 1),
                    _ => (DIM_2D, 1, 1),
                };
                let sampled_ty = self.scalar_spv(elem.scalar_kind().unwrap_or(ScalarTy::Float));
                let img_ty =
                    self.spv
                        .t_image_ms(sampled_ty, dim, arrayed, ms, 1, IMAGE_FORMAT_UNKNOWN);
                let rt_ty = self.spv.t_rt_arr_unstrided(img_ty);
                let arr_var = self.spv.global_var(SC_UNIFORM_CONSTANT, rt_ty);
                let (space, spv_bind) = self.alloc_bindless_slot(SPIRV_BINDING_BINDLESS_TEX_ARRAY);
                self.spv.dec(arr_var, DEC_DESCRIPTOR_SET, &[space]);
                self.spv.dec(arr_var, DEC_BINDING, &[spv_bind]);
                self.interface_vars.insert(arr_var);
                self.bindings.push(DxbcSpirvBinding {
                    kind: DxbcBindingKind::BindlessTextureArray,
                    register: 0,
                    space,
                    spirv_binding: spv_bind,
                    vec4_count_or_stride: 0,
                });
                ResourceArrayInfo {
                    arr_var,
                    elem_spv: img_ty,
                    sc: SC_UNIFORM_CONSTANT,
                    template: ResourceBindingInfo::Texture {
                        var_id: arr_var,
                        elem_ty: (**elem).clone(),
                        dim,
                        arrayed,
                        ms,
                    },
                    dyn_cap: CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
                    non_uniform_cap: CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                    space,
                    spv_bind,
                    rw: false,
                }
            }
            Ty::RwTexture1D(elem)
            | Ty::RwTexture1DArray(elem)
            | Ty::RwTexture2D(elem)
            | Ty::RwTexture2DArray(elem)
            | Ty::RwTexture3D(elem) => {
                let (dim, arrayed, coord_comps) = match ty {
                    Ty::RwTexture1D(_) => (DIM_1D, 0u32, 1u8),
                    Ty::RwTexture1DArray(_) => (DIM_1D, 1, 2),
                    Ty::RwTexture2D(_) => (DIM_2D, 0, 2),
                    Ty::RwTexture2DArray(_) => (DIM_2D, 1, 3),
                    _ => (DIM_3D, 0, 3),
                };
                let sampled_ty = self.scalar_spv(elem.scalar_kind().unwrap_or(ScalarTy::Float));
                let fmt = rw_image_format(elem);
                let img_ty = self.spv.t_image(sampled_ty, dim, arrayed, 2, fmt);
                let rt_ty = self.spv.t_rt_arr_unstrided(img_ty);
                let arr_var = self.spv.global_var(SC_UNIFORM_CONSTANT, rt_ty);
                let (space, spv_bind) =
                    self.alloc_bindless_slot(SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY);
                self.spv.dec(arr_var, DEC_DESCRIPTOR_SET, &[space]);
                self.spv.dec(arr_var, DEC_BINDING, &[spv_bind]);
                self.interface_vars.insert(arr_var);
                self.bindings.push(DxbcSpirvBinding {
                    kind: DxbcBindingKind::StorageImage,
                    register: 0,
                    space,
                    spirv_binding: spv_bind,
                    vec4_count_or_stride: 0,
                });
                ResourceArrayInfo {
                    arr_var,
                    elem_spv: img_ty,
                    sc: SC_UNIFORM_CONSTANT,
                    template: ResourceBindingInfo::RwTexture {
                        var_id: arr_var,
                        elem_ty: (**elem).clone(),
                        dim,
                        arrayed,
                        coord_comps,
                    },
                    dyn_cap: CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING,
                    non_uniform_cap: CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                    space,
                    spv_bind,
                    rw: true,
                }
            }
            Ty::StructuredBuffer(elem) | Ty::RwStructuredBuffer(elem) => {
                let rw = matches!(ty, Ty::RwStructuredBuffer(_));
                let elem_spv = self.spv_type(elem, true)?;
                if self.ty_contains_16bit(elem, 0) {
                    self.spv.caps.insert(CAP_STORAGE_BUFFER_16BIT_ACCESS);
                }
                let (stride, elem_align) = self.std430_size_align(elem);
                let stride = align_up(stride.max(2), elem_align.max(2));
                let inner_rt = self.spv.t_rt_arr(elem_spv, stride);
                let block = self.spv.alloc();
                push_inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_STRUCT,
                    &[block, inner_rt],
                );
                self.spv.dec(block, DEC_BLOCK, &[]);
                self.spv.member_dec(block, 0, DEC_OFFSET, &[0]);
                let rt_ty = self.spv.t_rt_arr_unstrided(block);
                let arr_var = self.spv.global_var(SC_STORAGE_BUFFER, rt_ty);
                if !rw {
                    self.spv.dec(arr_var, DEC_NON_WRITABLE, &[]);
                    self.ro_storage_bufs.insert(arr_var);
                }
                let (space, spv_bind) = self.alloc_bindless_slot(SPIRV_BINDING_BINDLESS_BUF_ARRAY);
                self.spv.dec(arr_var, DEC_DESCRIPTOR_SET, &[space]);
                self.spv.dec(arr_var, DEC_BINDING, &[spv_bind]);
                self.interface_vars.insert(arr_var);
                self.bindings.push(DxbcSpirvBinding {
                    kind: DxbcBindingKind::BindlessStorageBufferArray,
                    register: 0,
                    space,
                    spirv_binding: spv_bind,
                    vec4_count_or_stride: stride,
                });
                ResourceArrayInfo {
                    arr_var,
                    elem_spv: block,
                    sc: SC_STORAGE_BUFFER,
                    template: ResourceBindingInfo::StructuredBuf {
                        var_id: arr_var,
                        elem_ty: (**elem).clone(),
                        stride,
                        rw,
                        counter_var_id: None,
                    },
                    dyn_cap: CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
                    non_uniform_cap: CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    space,
                    spv_bind,
                    rw,
                }
            }
            Ty::ByteAddressBuffer { rw } => {
                let u32_ty = self.spv.t_u32;
                let inner_rt = self.spv.t_rt_arr(u32_ty, 4);
                let block = self.spv.alloc();
                push_inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_STRUCT,
                    &[block, inner_rt],
                );
                self.spv.dec(block, DEC_BLOCK, &[]);
                self.spv.member_dec(block, 0, DEC_OFFSET, &[0]);
                let rt_ty = self.spv.t_rt_arr_unstrided(block);
                let arr_var = self.spv.global_var(SC_STORAGE_BUFFER, rt_ty);
                if !rw {
                    self.spv.dec(arr_var, DEC_NON_WRITABLE, &[]);
                    self.ro_storage_bufs.insert(arr_var);
                }
                let (space, spv_bind) = self.alloc_bindless_slot(SPIRV_BINDING_BINDLESS_BUF_ARRAY);
                self.spv.dec(arr_var, DEC_DESCRIPTOR_SET, &[space]);
                self.spv.dec(arr_var, DEC_BINDING, &[spv_bind]);
                self.interface_vars.insert(arr_var);
                self.bindings.push(DxbcSpirvBinding {
                    kind: DxbcBindingKind::BindlessStorageBufferArray,
                    register: 0,
                    space,
                    spirv_binding: spv_bind,
                    vec4_count_or_stride: 4,
                });
                ResourceArrayInfo {
                    arr_var,
                    elem_spv: block,
                    sc: SC_STORAGE_BUFFER,
                    template: ResourceBindingInfo::ByteAddressBuf {
                        var_id: arr_var,
                        rw: *rw,
                        space,
                        spv_bind,
                    },
                    dyn_cap: CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
                    non_uniform_cap: CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    space,
                    spv_bind,
                    rw: *rw,
                }
            }
            Ty::Buffer(elem) => {
                self.spv.caps.insert(CAP_SAMPLED_BUFFER);
                let st = self.scalar_spv(elem.scalar_kind().unwrap_or(ScalarTy::Float));
                let img_ty = self.spv.t_image(st, DIM_BUFFER, 0, 1, IMAGE_FORMAT_UNKNOWN);
                let rt_ty = self.spv.t_rt_arr_unstrided(img_ty);
                let arr_var = self.spv.global_var(SC_UNIFORM_CONSTANT, rt_ty);
                let (space, spv_bind) = self.alloc_bindless_slot(SPIRV_BINDING_BINDLESS_TEX_ARRAY);
                self.spv.dec(arr_var, DEC_DESCRIPTOR_SET, &[space]);
                self.spv.dec(arr_var, DEC_BINDING, &[spv_bind]);
                self.interface_vars.insert(arr_var);
                self.bindings.push(DxbcSpirvBinding {
                    kind: DxbcBindingKind::BindlessTextureArray,
                    register: 0,
                    space,
                    spirv_binding: spv_bind,
                    vec4_count_or_stride: 0,
                });
                ResourceArrayInfo {
                    arr_var,
                    elem_spv: img_ty,
                    sc: SC_UNIFORM_CONSTANT,
                    template: ResourceBindingInfo::TypedBuf {
                        var_id: arr_var,
                        elem_ty: (**elem).clone(),
                        rw: false,
                    },
                    dyn_cap: CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
                    non_uniform_cap: CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    space,
                    spv_bind,
                    rw: false,
                }
            }
            Ty::RwBuffer(elem) => {
                self.spv.caps.insert(CAP_IMAGE_BUFFER);
                let sk = elem.scalar_kind().unwrap_or(ScalarTy::Float);
                let fmt = match sk {
                    ScalarTy::Uint => IMAGE_FORMAT_RGBA32UI,
                    ScalarTy::Int => IMAGE_FORMAT_RGBA32I,
                    _ => IMAGE_FORMAT_RGBA32F,
                };
                let st = self.scalar_spv(sk);
                let img_ty = self.spv.t_image(st, DIM_BUFFER, 0, 2, fmt);
                let rt_ty = self.spv.t_rt_arr_unstrided(img_ty);
                let arr_var = self.spv.global_var(SC_UNIFORM_CONSTANT, rt_ty);
                let (space, spv_bind) =
                    self.alloc_bindless_slot(SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY);
                self.spv.dec(arr_var, DEC_DESCRIPTOR_SET, &[space]);
                self.spv.dec(arr_var, DEC_BINDING, &[spv_bind]);
                self.interface_vars.insert(arr_var);
                self.bindings.push(DxbcSpirvBinding {
                    kind: DxbcBindingKind::StorageImage,
                    register: 0,
                    space,
                    spirv_binding: spv_bind,
                    vec4_count_or_stride: 0,
                });
                ResourceArrayInfo {
                    arr_var,
                    elem_spv: img_ty,
                    sc: SC_UNIFORM_CONSTANT,
                    template: ResourceBindingInfo::TypedBuf {
                        var_id: arr_var,
                        elem_ty: (**elem).clone(),
                        rw: true,
                    },
                    dyn_cap: CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
                    non_uniform_cap: CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    space,
                    spv_bind,
                    rw: true,
                }
            }
            _ => {
                return Err(err(
                    self.source_name,
                    span,
                    "X3500",
                    format!(
                        "unsupported bindless descriptor heap type `{ty:?}` in DX12U HLSL stage"
                    ),
                ));
            }
        };
        self.bindless_vars.insert(key, info.clone());
        Ok(info)
    }

    fn resolve_resource_expr(
        &mut self,
        expr: &Expr,
    ) -> Result<Option<ResourceBindingInfo>, HlslCompileError> {
        let (inner, outer_nu) = peel_non_uniform(expr);
        if let Some((ty, heap, idx_expr, nu)) = peel_typed_descriptor_heap(expr) {
            let arr = self.ensure_bindless_heap_array(ty, heap, expr.span)?;
            return self
                .index_resource_array_info(&arr, idx_expr, outer_nu || nu)
                .map(Some);
        }
        match &inner.kind {
            ExprKind::Ident(name) => Ok(self.lookup_resource(name)),
            ExprKind::Index(base, idx_expr) => {
                let (base_inner, base_nu) = peel_non_uniform(base);
                if let ExprKind::Ident(rname) = &base_inner.kind {
                    if let Some(arr) = self.resource_arrays.get(rname).cloned() {
                        let (idx_inner, idx_nu) = peel_non_uniform(idx_expr);
                        return self
                            .index_resource_array_info(
                                &arr,
                                idx_inner,
                                outer_nu || base_nu || idx_nu,
                            )
                            .map(Some);
                    }
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn coerce_scalar(&mut self, v: Val, target: ScalarTy) -> Result<Val, HlslCompileError> {
        let Some((src, n)) = vec_elem_ty(&v.ty) else {
            return Ok(v);
        };
        if src == target {
            return Ok(v);
        }
        let dst_ty = make_vec_ty(target, n);
        let dst_spv = self.spv_type(&dst_ty, false)?;
        let op = match (src, target) {
            (ScalarTy::Float, ScalarTy::Double)
            | (ScalarTy::Double, ScalarTy::Float)
            | (ScalarTy::Float16, ScalarTy::Float | ScalarTy::Double)
            | (ScalarTy::Float | ScalarTy::Double, ScalarTy::Float16) => OP_F_CONVERT,
            (
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double,
                ScalarTy::Uint | ScalarTy::Uint16,
            ) => OP_CONVERT_F_TO_U,
            (
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double,
                ScalarTy::Int | ScalarTy::Int16,
            ) => OP_CONVERT_F_TO_S,
            (ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double, ScalarTy::Uint64) => {
                OP_CONVERT_F_TO_U
            }
            (ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double, ScalarTy::Int64) => {
                OP_CONVERT_F_TO_S
            }
            (
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64,
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double,
            ) => OP_CONVERT_S_TO_F,
            (
                ScalarTy::Uint16 | ScalarTy::Uint | ScalarTy::Uint64,
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double,
            ) => OP_CONVERT_U_TO_F,
            (ScalarTy::Int16, ScalarTy::Uint16)
            | (ScalarTy::Uint16, ScalarTy::Int16)
            | (ScalarTy::Int, ScalarTy::Uint)
            | (ScalarTy::Uint, ScalarTy::Int)
            | (ScalarTy::Int64, ScalarTy::Uint64)
            | (ScalarTy::Uint64, ScalarTy::Int64) => OP_BITCAST,
            (ScalarTy::Uint16, ScalarTy::Uint | ScalarTy::Uint64)
            | (ScalarTy::Uint, ScalarTy::Uint16 | ScalarTy::Uint64)
            | (ScalarTy::Uint64, ScalarTy::Uint16 | ScalarTy::Uint) => OP_U_CONVERT,
            (ScalarTy::Int16, ScalarTy::Int | ScalarTy::Int64)
            | (ScalarTy::Int, ScalarTy::Int16 | ScalarTy::Int64)
            | (ScalarTy::Int64, ScalarTy::Int16 | ScalarTy::Int) => OP_S_CONVERT,
            (
                ScalarTy::Uint16 | ScalarTy::Uint | ScalarTy::Uint64,
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64,
            ) => {
                let same_u = match target {
                    ScalarTy::Int16 => ScalarTy::Uint16,
                    ScalarTy::Int => ScalarTy::Uint,
                    _ => ScalarTy::Uint64,
                };
                let tmp_ty = self.spv_type(&make_vec_ty(same_u, n), false)?;
                let tmp = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_U_CONVERT, &[tmp_ty, tmp, v.id]);
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_BITCAST, &[dst_spv, id, tmp]);
                return Ok(Val { id, ty: dst_ty });
            }
            (
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64,
                ScalarTy::Uint16 | ScalarTy::Uint | ScalarTy::Uint64,
            ) => {
                let same_i = match target {
                    ScalarTy::Uint16 => ScalarTy::Int16,
                    ScalarTy::Uint => ScalarTy::Int,
                    _ => ScalarTy::Int64,
                };
                let tmp_ty = self.spv_type(&make_vec_ty(same_i, n), false)?;
                let tmp = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_S_CONVERT, &[tmp_ty, tmp, v.id]);
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_BITCAST, &[dst_spv, id, tmp]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Uint16) => {
                let c1 = self.splat_const_u16(1, n)?;
                let c0 = self.splat_const_u16(0, n)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Int16) => {
                let c1 = self.splat_const_i16(1, n)?;
                let c0 = self.splat_const_i16(0, n)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Int16 | ScalarTy::Uint16, ScalarTy::Bool) => {
                let c0 = if src == ScalarTy::Int16 {
                    self.splat_const_i16(0, n)?
                } else {
                    self.splat_const_u16(0, n)?
                };
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_I_NOT_EQUAL, &[dst_spv, id, v.id, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Uint64) => {
                let c1 = self.splat_const_u64(1, n)?;
                let c0 = self.splat_const_u64(0, n)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Int64) => {
                let c1 = self.splat_const_i64(1, n)?;
                let c0 = self.splat_const_i64(0, n)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Double) => {
                let c1 = self.splat_const_f64(1.0, n)?;
                let c0 = self.splat_const_f64(0.0, n)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Int64 | ScalarTy::Uint64, ScalarTy::Bool) => {
                let c0 = if src == ScalarTy::Int64 {
                    self.splat_const_i64(0, n)?
                } else {
                    self.splat_const_u64(0, n)?
                };
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_I_NOT_EQUAL, &[dst_spv, id, v.id, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Double, ScalarTy::Bool) => {
                let c0 = self.splat_const_f64(0.0, n)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_F_UNORD_NOT_EQUAL,
                    &[dst_spv, id, v.id, c0],
                );
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Uint) => {
                let c1 = self.splat_const_u32(1, n)?;
                let c0 = self.splat_const_u32(0, n)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Int) => {
                let c1 = self.splat_const_i32(1, n)?;
                let c0 = self.splat_const_i32(0, n)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Float) => {
                let c1 = self.splat_const_f32(1.0, n)?;
                let c0 = self.splat_const_f32(0.0, n)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Int, ScalarTy::Bool) | (ScalarTy::Uint, ScalarTy::Bool) => {
                let c0 = if src == ScalarTy::Int {
                    self.splat_const_i32(0, n)?
                } else {
                    self.splat_const_u32(0, n)?
                };
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_I_NOT_EQUAL, &[dst_spv, id, v.id, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Bool, ScalarTy::Float16) => {
                let c1 = self.splat_const_f16_bits(0x3C00, n)?; // 1.0h
                let c0 = self.splat_const_f16_bits(0x0000, n)?; // 0.0h
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_SELECT, &[dst_spv, id, v.id, c1, c0]);
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Float16, ScalarTy::Bool) => {
                let c0 = self.splat_const_f16_bits(0x0000, n)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_F_ORD_NOT_EQUAL,
                    &[dst_spv, id, v.id, c0],
                );
                return Ok(Val { id, ty: dst_ty });
            }
            (ScalarTy::Float, ScalarTy::Bool) => {
                let c0 = self.splat_const_f32(0.0, n)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_F_ORD_NOT_EQUAL,
                    &[dst_spv, id, v.id, c0],
                );
                return Ok(Val { id, ty: dst_ty });
            }
            _ => return Ok(v),
        };
        let id = self.spv.alloc();
        push_inst(&mut self.fn_body, op, &[dst_spv, id, v.id]);
        Ok(Val { id, ty: dst_ty })
    }

    fn coerce_image_coord(
        &mut self,
        v: Val,
        target: &Ty,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        if vec_elem_ty(&v.ty).is_none() {
            return Err(err(
                self.source_name,
                span,
                "X3017",
                format!(
                    "cannot convert image coordinate of type `{:?}` to `{:?}`",
                    v.ty, target
                ),
            ));
        }
        self.coerce_val(v, target, span)
    }

    fn coerce_val(&mut self, v: Val, target: &Ty, _span: Span) -> Result<Val, HlslCompileError> {
        if &v.ty == target {
            return Ok(v);
        }
        match (&v.ty, target) {
            (
                Ty::Mat {
                    elem: es,
                    rows: er,
                    cols: ec,
                    ..
                },
                Ty::Mat {
                    elem: ts,
                    rows: tr,
                    cols: tc,
                    ..
                },
            ) if *er >= *tr && *ec >= *tc => {
                let (es, er, ts, tr, tc) = (*es, *er, *ts, *tr, *tc);
                let src_col_spv = self.spv_type(&Ty::Vec(es, er), false)?;
                let dst_col_spv = self.spv_type(&Ty::Vec(ts, tr), false)?;
                let src_elem_spv = self.scalar_spv(es);
                let dst_spv = self.spv_type(target, false)?;
                let mut col_ids = Vec::with_capacity(usize::from(tc));
                for c in 0..tc {
                    let src_col = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[src_col_spv, src_col, v.id, u32::from(c)],
                    );
                    let mut row_ids = Vec::with_capacity(usize::from(tr));
                    for r in 0..tr {
                        let se = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[src_elem_spv, se, src_col, u32::from(r)],
                        );
                        let cv = self.coerce_scalar(
                            Val {
                                id: se,
                                ty: Ty::Scalar(es),
                            },
                            ts,
                        )?;
                        row_ids.push(cv.id);
                    }
                    let dst_col = self.spv.alloc();
                    let mut col_ops = vec![dst_col_spv, dst_col];
                    col_ops.extend_from_slice(&row_ids);
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &col_ops);
                    col_ids.push(dst_col);
                }
                let mat_id = self.spv.alloc();
                let mut mat_ops = vec![dst_spv, mat_id];
                mat_ops.extend_from_slice(&col_ids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &mat_ops);
                return Ok(Val {
                    id: mat_id,
                    ty: target.clone(),
                });
            }
            (
                Ty::Scalar(_),
                Ty::Mat {
                    elem: ts,
                    rows: tr,
                    cols: tc,
                    ..
                },
            ) => {
                let (ts, tr, tc) = (*ts, *tr, *tc);
                let sc = self.coerce_scalar(v, ts)?;
                let col_spv = self.spv_type(&Ty::Vec(ts, tr), false)?;
                let dst_spv = self.spv_type(target, false)?;
                let col_id = self.spv.alloc();
                let mut col_ops = vec![col_spv, col_id];
                col_ops.extend(std::iter::repeat(sc.id).take(usize::from(tr)));
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &col_ops);
                let mat_id = self.spv.alloc();
                let mut mat_ops = vec![dst_spv, mat_id];
                mat_ops.extend(std::iter::repeat(col_id).take(usize::from(tc)));
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &mat_ops);
                return Ok(Val {
                    id: mat_id,
                    ty: target.clone(),
                });
            }
            _ => {}
        }
        match (vec_elem_ty(&v.ty), vec_elem_ty(target)) {
            (Some((ss, sn)), Some((ts, tn))) => {
                let same_width = if sn == tn {
                    v
                } else if sn == 1 && tn > 1 {
                    let s_ty = make_vec_ty(ss, tn);
                    let s_spv = self.spv_type(&s_ty, false)?;
                    let comps = vec![v.id; tn as usize];
                    let id = self.spv.alloc();
                    let mut ops = vec![s_spv, id];
                    ops.extend_from_slice(&comps);
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                    Val { id, ty: s_ty }
                } else if sn > tn && tn == 1 {
                    let s_spv = self.scalar_spv(ss);
                    let id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[s_spv, id, v.id, 0],
                    );
                    Val {
                        id,
                        ty: Ty::Scalar(ss),
                    }
                } else if sn > tn {
                    let s_ty = make_vec_ty(ss, tn);
                    let s_spv = self.spv_type(&s_ty, false)?;
                    let id = self.spv.alloc();
                    let mut ops = vec![s_spv, id, v.id, v.id];
                    for k in 0..tn {
                        ops.push(k as u32);
                    }
                    push_inst(&mut self.fn_body, OP_VECTOR_SHUFFLE, &ops);
                    Val { id, ty: s_ty }
                } else {
                    // Pad missing lanes with 0.
                    let zero = self.scalar_zero(ss);
                    let s_ty = make_vec_ty(ss, tn);
                    let s_spv = self.spv_type(&s_ty, false)?;
                    let mut ops = vec![s_spv, self.spv.alloc()];
                    let id = ops[1];
                    for k in 0..tn {
                        if k < sn {
                            if sn == 1 {
                                ops.push(v.id);
                            } else {
                                let es = self.scalar_spv(ss);
                                let cid = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[es, cid, v.id, k as u32],
                                );
                                ops.push(cid);
                            }
                        } else {
                            ops.push(zero);
                        }
                    }
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                    Val { id, ty: s_ty }
                };
                self.coerce_scalar(same_width, ts)
            }
            _ => Ok(v),
        }
    }

    fn scalar_zero(&mut self, s: ScalarTy) -> u32 {
        match s {
            ScalarTy::Bool => self.spv.const_bool(false),
            ScalarTy::Int => self.spv.const_i32(0),
            ScalarTy::Uint => self.spv.const_u32(0),
            ScalarTy::Float => self.spv.const_f32(0.0),
            _ => {
                let st = self.scalar_spv(s);
                self.spv.const_null(st)
            }
        }
    }

    fn splat_const_u32(&mut self, v: u32, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_u32(v);
        if n <= 1 {
            return Ok(c);
        }
        let vt = self.spv.t_vec(self.spv.t_u32, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    fn splat_const_i32(&mut self, v: i32, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_i32(v);
        if n <= 1 {
            return Ok(c);
        }
        let vt = self.spv.t_vec(self.spv.t_i32, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    fn splat_const_f32(&mut self, v: f32, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_f32(v);
        if n <= 1 {
            return Ok(c);
        }
        let vt = self.spv.t_vec(self.spv.t_f32, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    fn splat_const_f16_bits(&mut self, bits: u16, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_f16_bits(bits);
        if n <= 1 {
            return Ok(c);
        }
        let t_f16 = self.spv.ensure_f16();
        let vt = self.spv.t_vec(t_f16, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    fn splat_const_f64(&mut self, v: f64, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_f64_bits(v.to_bits());
        if n <= 1 {
            return Ok(c);
        }
        let t_f64 = self.spv.ensure_f64();
        let vt = self.spv.t_vec(t_f64, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    fn splat_const_u64(&mut self, v: u64, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_u64(v);
        if n <= 1 {
            return Ok(c);
        }
        let t_u64 = self.spv.ensure_u64();
        let vt = self.spv.t_vec(t_u64, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    fn splat_const_i64(&mut self, v: i64, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_i64(v);
        if n <= 1 {
            return Ok(c);
        }
        let t_i64 = self.spv.ensure_i64();
        let vt = self.spv.t_vec(t_i64, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    fn splat_const_u16(&mut self, v: u16, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_u16(v);
        if n <= 1 {
            return Ok(c);
        }
        let t_u16 = self.spv.ensure_u16();
        let vt = self.spv.t_vec(t_u16, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    fn splat_const_i16(&mut self, v: i16, n: u8) -> Result<u32, HlslCompileError> {
        let c = self.spv.const_i16(v);
        if n <= 1 {
            return Ok(c);
        }
        let t_i16 = self.spv.ensure_i16();
        let vt = self.spv.t_vec(t_i16, n);
        let id = self.spv.alloc();
        let mut ops = vec![vt, id];
        ops.resize(2 + n as usize, c);
        push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        Ok(id)
    }

    // ========================================================================
    // Statements & Structured Control Flow
    // ========================================================================

    fn inline_needs_ret_flag(&self) -> bool {
        self.inline_ret_slot.as_ref().is_some_and(|r| r.needs_flag)
    }

    fn inline_unwind_target(&self) -> Option<u32> {
        let ret = self.inline_ret_slot.as_ref()?;
        Some(
            self.inline_unwind_stack
                .last()
                .copied()
                .unwrap_or(ret.merge_lbl),
        )
    }

    fn emit_inline_ret_unwind(&mut self) {
        if let Some(target) = self.inline_unwind_target() {
            if target == self.cur_sel_merge_lbl {
                self.sel_merge_reached = true;
            }
            push_inst(&mut self.fn_body, OP_BRANCH, &[target]);
            self.terminated = true;
        }
    }

    fn load_inline_ret_flag(&mut self) -> Option<u32> {
        let flag_ptr = self
            .inline_ret_slot
            .as_ref()
            .filter(|r| r.needs_flag)?
            .ret_flag;
        let out = self.spv.alloc();
        push_inst(
            &mut self.fn_body,
            OP_LOAD,
            &[self.spv.t_bool, out, flag_ptr],
        );
        Some(out)
    }

    fn emit_stmt_list(&mut self, stmts: &[Stmt]) -> Result<(), HlslCompileError> {
        let needs_flag = self.inline_needs_ret_flag();
        for (i, st) in stmts.iter().enumerate() {
            if self.terminated {
                break;
            }
            self.emit_stmt(st)?;
            if !self.terminated && needs_flag && i + 1 < stmts.len() && stmt_contains_return(st) {
                if let Some(flag_val) = self.load_inline_ret_flag() {
                    let cont_lbl = self.spv.alloc();
                    let unwind_lbl = self.spv.alloc();
                    let guard_merge = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[guard_merge, 0]);
                    push_inst(
                        &mut self.fn_body,
                        OP_BRANCH_CONDITIONAL,
                        &[flag_val, unwind_lbl, cont_lbl],
                    );

                    push_inst(&mut self.fn_body, OP_LABEL, &[unwind_lbl]);
                    self.terminated = false;
                    push_inst(&mut self.fn_body, OP_BRANCH, &[guard_merge]);

                    push_inst(&mut self.fn_body, OP_LABEL, &[cont_lbl]);
                    self.terminated = false;
                    let prev_sel = self.cur_sel_merge_lbl;
                    let prev_reached = self.sel_merge_reached;
                    self.cur_sel_merge_lbl = guard_merge;
                    self.sel_merge_reached = false;
                    self.inline_unwind_stack.push(guard_merge);
                    self.emit_stmt_list(&stmts[i + 1..])?;
                    self.inline_unwind_stack.pop();
                    if !self.terminated {
                        push_inst(&mut self.fn_body, OP_BRANCH, &[guard_merge]);
                    }
                    self.cur_sel_merge_lbl = prev_sel;
                    self.sel_merge_reached = prev_reached;

                    push_inst(&mut self.fn_body, OP_LABEL, &[guard_merge]);
                    self.terminated = false;
                    break;
                }
            }
        }
        Ok(())
    }

    fn emit_stmt(&mut self, s: &Stmt) -> Result<(), HlslCompileError> {
        if self.terminated {
            return Ok(());
        }
        if self.eval_depth >= 24 {
            return Err(err(
                self.source_name,
                Span::new(1, 1),
                "X3000",
                "HLSL SPIR-V lowering nesting depth exceeds maximum limit (24)",
            ));
        }
        self.eval_depth += 1;
        let res = self.emit_stmt_inner(s);
        self.eval_depth -= 1;
        res
    }

    fn emit_stmt_inner(&mut self, s: &Stmt) -> Result<(), HlslCompileError> {
        match s {
            Stmt::Empty => Ok(()),
            Stmt::Discard(span) => Err(err(
                self.source_name,
                *span,
                "X3020",
                "discard is only valid in pixel shaders",
            )),
            Stmt::Block(list) => {
                self.scopes.push(BTreeMap::new());
                self.res_alias_scopes.push(BTreeMap::new());
                self.emit_stmt_list(list)?;
                self.res_alias_scopes.pop();
                self.scopes.pop();
                Ok(())
            }
            Stmt::VarDecl { ty, items } => {
                if ty.is_handle_resource() {
                    for item in items {
                        let Some(ref init) = item.init else {
                            return Err(err(
                                self.source_name,
                                item.span,
                                "X3000",
                                format!(
                                    "local resource handle `{}` requires an initializer",
                                    item.name
                                ),
                            ));
                        };
                        let res_info = if let Some((heap, idx_expr, nu)) =
                            peel_descriptor_heap_index(init)
                        {
                            let arr = self.ensure_bindless_heap_array(ty, heap, init.span)?;
                            self.index_resource_array_info(&arr, idx_expr, nu)?
                        } else if let Some(resolved) = self.resolve_resource_expr(init)? {
                            resolved
                        } else {
                            return Err(err(
                                self.source_name,
                                init.span,
                                "X3000",
                                format!(
                                    "cannot initialize local resource handle `{}` from this expression",
                                    item.name
                                ),
                            ));
                        };
                        if let Some(top_res) = self.res_alias_scopes.last_mut() {
                            top_res.insert(item.name.clone(), res_info);
                        }
                    }
                    return Ok(());
                }
                for item in items {
                    let mut full_ty = ty.clone();
                    for &d in item.inner_dims.iter().rev() {
                        full_ty = Ty::Array(Box::new(full_ty), d);
                    }
                    if let Some(n) = item.array_len {
                        full_ty = Ty::Array(Box::new(full_ty), n);
                    }
                    let ptr_id = self.alloc_local_var(&full_ty)?;
                    if let Some(ref init) = item.init {
                        if peel_non_uniform(init).1 {
                            self.non_uniform_vars.insert(item.name.clone());
                        }
                        let v = self.emit_init_expr(&full_ty, init)?;
                        push_inst(&mut self.fn_body, OP_STORE, &[ptr_id, v.id]);
                    }
                    if let Some(top) = self.scopes.last_mut() {
                        top.insert(
                            item.name.clone(),
                            LocalVar {
                                ptr_id,
                                ty: full_ty,
                                sc: SC_FUNCTION,
                                mesh_out_arr: None,
                            },
                        );
                    }
                }
                Ok(())
            }
            Stmt::Expr(e) => {
                let _ = self.emit_expr(e)?;
                Ok(())
            }
            Stmt::If {
                cond,
                then_br,
                else_br,
                span,
            } => {
                let cv = self.emit_expr(cond)?;
                let cb = self.coerce_val(cv, &Ty::Scalar(ScalarTy::Bool), *span)?;
                let then_lbl = self.spv.alloc();
                let merge_lbl = self.spv.alloc();
                let has_inline = self.inline_ret_slot.is_some();
                let prev_sel = self.cur_sel_merge_lbl;
                let prev_reached = self.sel_merge_reached;
                self.cur_sel_merge_lbl = merge_lbl;
                self.sel_merge_reached = false;
                if has_inline {
                    self.inline_unwind_stack.push(merge_lbl);
                }
                if let Some(else_stmt) = else_br {
                    let else_lbl = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
                    push_inst(
                        &mut self.fn_body,
                        OP_BRANCH_CONDITIONAL,
                        &[cb.id, then_lbl, else_lbl],
                    );

                    push_inst(&mut self.fn_body, OP_LABEL, &[then_lbl]);
                    self.terminated = false;
                    self.emit_stmt(then_br)?;
                    let then_term = self.terminated;
                    if !then_term {
                        push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);
                        self.sel_merge_reached = true;
                    }

                    push_inst(&mut self.fn_body, OP_LABEL, &[else_lbl]);
                    self.terminated = false;
                    self.emit_stmt(else_stmt)?;
                    let else_term = self.terminated;
                    if !else_term {
                        push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);
                        self.sel_merge_reached = true;
                    }

                    if has_inline {
                        self.inline_unwind_stack.pop();
                    }
                    let merge_reached = self.sel_merge_reached;
                    self.cur_sel_merge_lbl = prev_sel;
                    self.sel_merge_reached = prev_reached;

                    push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
                    if merge_reached {
                        self.terminated = false;
                    } else if let Some(cf) = self.cf_stack.last().copied() {
                        push_inst(&mut self.fn_body, OP_BRANCH, &[cf.break_label()]);
                        self.terminated = true;
                    } else if has_inline {
                        self.emit_inline_ret_unwind();
                    } else {
                        push_inst(&mut self.fn_body, OP_RETURN, &[]);
                        self.terminated = true;
                    }
                } else {
                    push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
                    push_inst(
                        &mut self.fn_body,
                        OP_BRANCH_CONDITIONAL,
                        &[cb.id, then_lbl, merge_lbl],
                    );

                    push_inst(&mut self.fn_body, OP_LABEL, &[then_lbl]);
                    self.terminated = false;
                    self.emit_stmt(then_br)?;
                    if !self.terminated {
                        push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);
                    }

                    if has_inline {
                        self.inline_unwind_stack.pop();
                    }
                    self.cur_sel_merge_lbl = prev_sel;
                    self.sel_merge_reached = prev_reached;

                    push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
                    self.terminated = false;
                }
                Ok(())
            }
            Stmt::For {
                unroll: _,
                init,
                cond,
                step,
                body,
                span,
            } => {
                self.scopes.push(BTreeMap::new());
                match init {
                    ForInit::VarDecl { ty, items } => {
                        self.emit_stmt(&Stmt::VarDecl {
                            ty: ty.clone(),
                            items: items.clone(),
                        })?;
                    }
                    ForInit::Expr(e) => {
                        let _ = self.emit_expr(e)?;
                    }
                    ForInit::Empty => {}
                }
                let header_lbl = self.spv.alloc();
                let body_lbl = self.spv.alloc();
                let cont_lbl = self.spv.alloc();
                let merge_lbl = self.spv.alloc();
                let has_inline = self.inline_ret_slot.is_some();
                let body_can_ret = self.inline_needs_ret_flag() && stmt_contains_return(body);

                push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);
                push_inst(&mut self.fn_body, OP_LABEL, &[header_lbl]);
                if let Some(c) = cond {
                    let cv = self.emit_expr(c)?;
                    let cb = self.coerce_val(cv, &Ty::Scalar(ScalarTy::Bool), *span)?;
                    push_inst(&mut self.fn_body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
                    push_inst(
                        &mut self.fn_body,
                        OP_BRANCH_CONDITIONAL,
                        &[cb.id, body_lbl, merge_lbl],
                    );
                } else {
                    push_inst(&mut self.fn_body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
                    push_inst(&mut self.fn_body, OP_BRANCH, &[body_lbl]);
                }

                self.cf_stack.push(CfCtx::Loop {
                    cont_label: cont_lbl,
                    break_label: merge_lbl,
                });
                if has_inline {
                    self.inline_unwind_stack.push(merge_lbl);
                }
                push_inst(&mut self.fn_body, OP_LABEL, &[body_lbl]);
                self.terminated = false;
                self.emit_stmt(body)?;
                if !self.terminated {
                    if body_can_ret {
                        if let Some(flag_val) = self.load_inline_ret_flag() {
                            push_inst(
                                &mut self.fn_body,
                                OP_BRANCH_CONDITIONAL,
                                &[flag_val, merge_lbl, cont_lbl],
                            );
                        } else {
                            push_inst(&mut self.fn_body, OP_BRANCH, &[cont_lbl]);
                        }
                    } else {
                        push_inst(&mut self.fn_body, OP_BRANCH, &[cont_lbl]);
                    }
                }
                if has_inline {
                    self.inline_unwind_stack.pop();
                }
                self.cf_stack.pop();

                push_inst(&mut self.fn_body, OP_LABEL, &[cont_lbl]);
                self.terminated = false;
                if let Some(st) = step {
                    let _ = self.emit_expr(st)?;
                }
                push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);

                push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
                self.terminated = false;
                self.scopes.pop();
                Ok(())
            }
            Stmt::While {
                cond, body, span, ..
            } => self.emit_stmt(&Stmt::For {
                unroll: false,
                init: ForInit::Empty,
                cond: Some(cond.clone()),
                step: None,
                body: body.clone(),
                span: *span,
            }),
            Stmt::DoWhile { body, cond, span } => {
                let header_lbl = self.spv.alloc();
                let body_lbl = self.spv.alloc();
                let cont_lbl = self.spv.alloc();
                let merge_lbl = self.spv.alloc();
                let has_inline = self.inline_ret_slot.is_some();
                let body_can_ret = self.inline_needs_ret_flag() && stmt_contains_return(body);
                push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);
                push_inst(&mut self.fn_body, OP_LABEL, &[header_lbl]);
                push_inst(&mut self.fn_body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
                push_inst(&mut self.fn_body, OP_BRANCH, &[body_lbl]);

                self.cf_stack.push(CfCtx::Loop {
                    cont_label: cont_lbl,
                    break_label: merge_lbl,
                });
                if has_inline {
                    self.inline_unwind_stack.push(merge_lbl);
                }
                push_inst(&mut self.fn_body, OP_LABEL, &[body_lbl]);
                self.terminated = false;
                self.emit_stmt(body)?;
                if !self.terminated {
                    if body_can_ret {
                        if let Some(flag_val) = self.load_inline_ret_flag() {
                            push_inst(
                                &mut self.fn_body,
                                OP_BRANCH_CONDITIONAL,
                                &[flag_val, merge_lbl, cont_lbl],
                            );
                        } else {
                            push_inst(&mut self.fn_body, OP_BRANCH, &[cont_lbl]);
                        }
                    } else {
                        push_inst(&mut self.fn_body, OP_BRANCH, &[cont_lbl]);
                    }
                }
                if has_inline {
                    self.inline_unwind_stack.pop();
                }
                self.cf_stack.pop();

                push_inst(&mut self.fn_body, OP_LABEL, &[cont_lbl]);
                self.terminated = false;
                let cv = self.emit_expr(cond)?;
                let cb = self.coerce_val(cv, &Ty::Scalar(ScalarTy::Bool), *span)?;
                push_inst(
                    &mut self.fn_body,
                    OP_BRANCH_CONDITIONAL,
                    &[cb.id, header_lbl, merge_lbl],
                );
                push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
                self.terminated = false;
                Ok(())
            }
            Stmt::Switch {
                expr, cases, span, ..
            } => {
                let sv = self.emit_expr(expr)?;
                let si = self.coerce_val(sv, &Ty::Scalar(ScalarTy::Uint), *span)?;
                let merge_lbl = self.spv.alloc();
                let mut case_lbls = Vec::with_capacity(cases.len());
                let mut default_lbl = merge_lbl;
                let mut switch_ops = vec![si.id, merge_lbl];
                let mut seen_cases = BTreeSet::new();
                for (val_opt, _) in cases {
                    let lbl = self.spv.alloc();
                    case_lbls.push(lbl);
                    if let Some(cv) = val_opt {
                        let bits = *cv as u32;
                        if !seen_cases.insert(bits) {
                            return Err(err(
                                self.source_name,
                                *span,
                                "X3532",
                                format!("duplicate case value {cv} in switch statement"),
                            ));
                        }
                        switch_ops.push(bits);
                        switch_ops.push(lbl);
                    } else {
                        default_lbl = lbl;
                    }
                }
                switch_ops[1] = default_lbl;
                push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
                push_inst(&mut self.fn_body, OP_SWITCH, &switch_ops);

                let has_inline = self.inline_ret_slot.is_some();
                let needs_flag = self.inline_needs_ret_flag();
                self.cf_stack.push(CfCtx::Switch {
                    break_label: merge_lbl,
                });
                if has_inline {
                    self.inline_unwind_stack.push(merge_lbl);
                }
                for (i, (_, stmts)) in cases.iter().enumerate() {
                    let case_can_ret = needs_flag && stmts.iter().any(stmt_contains_return);
                    push_inst(&mut self.fn_body, OP_LABEL, &[case_lbls[i]]);
                    self.terminated = false;
                    self.emit_stmt_list(stmts)?;
                    if !self.terminated {
                        if let Some(&next_lbl) = case_lbls.get(i + 1) {
                            if case_can_ret {
                                if let Some(flag_val) = self.load_inline_ret_flag() {
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[flag_val, merge_lbl, next_lbl],
                                    );
                                } else {
                                    push_inst(&mut self.fn_body, OP_BRANCH, &[next_lbl]);
                                }
                            } else {
                                push_inst(&mut self.fn_body, OP_BRANCH, &[next_lbl]);
                            }
                        } else {
                            push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);
                        }
                    }
                }
                if has_inline {
                    self.inline_unwind_stack.pop();
                }
                self.cf_stack.pop();

                push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
                self.terminated = false;
                Ok(())
            }
            Stmt::Break(_) => {
                if let Some(cf) = self.cf_stack.last().copied() {
                    let target = cf.break_label();
                    if target == self.cur_sel_merge_lbl {
                        self.sel_merge_reached = true;
                    }
                    push_inst(&mut self.fn_body, OP_BRANCH, &[target]);
                    self.terminated = true;
                }
                Ok(())
            }
            Stmt::Continue(_) => {
                if let Some(cont_lbl) = self.cf_stack.iter().rev().find_map(|c| match *c {
                    CfCtx::Loop { cont_label, .. } => Some(cont_label),
                    CfCtx::Switch { .. } => None,
                }) {
                    push_inst(&mut self.fn_body, OP_BRANCH, &[cont_lbl]);
                    self.terminated = true;
                }
                Ok(())
            }
            Stmt::Return(val_opt, span) => {
                if let Some(ret) = self.inline_ret_slot.clone() {
                    if let Some(e) = val_opt {
                        let v = self.emit_expr(e)?;
                        let c = self.coerce_val(v, &ret.ret_ty, *span)?;
                        push_inst(&mut self.fn_body, OP_STORE, &[ret.ret_ptr, c.id]);
                    }
                    if ret.needs_flag {
                        let c_true = self.spv.const_bool(true);
                        push_inst(&mut self.fn_body, OP_STORE, &[ret.ret_flag, c_true]);
                    }
                    self.emit_inline_ret_unwind();
                } else {
                    push_inst(&mut self.fn_body, OP_RETURN, &[]);
                    self.terminated = true;
                }
                Ok(())
            }
        }
    }

    // ========================================================================
    // LValues & Expressions
    // ========================================================================

    fn const_ivec_offset_id(&mut self, expr: &Expr, comps: u8) -> Result<u32, HlslCompileError> {
        let mut vals = Vec::new();
        fn collect(e: &Expr, consts: &BTreeMap<String, i64>, out: &mut Vec<i32>) -> Option<()> {
            match &e.kind {
                ExprKind::Construct(_, args) | ExprKind::InitList(args) => {
                    for a in args {
                        collect(a, consts, out)?;
                    }
                    Some(())
                }
                _ => {
                    let v = eval_const_i64_expr(e, consts)?;
                    out.push(v as i32);
                    Some(())
                }
            }
        }
        if collect(expr, &self.const_eval_ints, &mut vals).is_none() || vals.is_empty() {
            return Err(err(
                self.source_name,
                expr.span,
                "X3017",
                format!("texture offset must be a constant int{comps}"),
            ));
        }
        if vals.len() == 1 && comps > 1 {
            let s = vals[0];
            vals.resize(comps as usize, s);
        }
        if vals.len() < comps as usize {
            vals.resize(comps as usize, 0);
        }
        let ids: Vec<u32> = vals
            .iter()
            .take(comps as usize)
            .map(|&v| self.spv.const_i32(v))
            .collect();
        if comps == 1 {
            Ok(ids[0])
        } else {
            let vec_ty = self.spv.t_vec(self.spv.t_i32, comps);
            let id = self.spv.alloc();
            let mut ops = vec![vec_ty, id];
            ops.extend_from_slice(&ids);
            push_inst(&mut self.spv.types_globals, OP_CONSTANT_COMPOSITE, &ops);
            Ok(id)
        }
    }

    fn resolve_sampler_var(&mut self, expr: &Expr, method: &str) -> Result<u32, HlslCompileError> {
        let is_cmp = matches!(
            method,
            "SampleCmp"
                | "SampleCmpLevelZero"
                | "GatherCmp"
                | "GatherCmpRed"
                | "GatherCmpGreen"
                | "GatherCmpBlue"
                | "GatherCmpAlpha"
        );
        if let Some((heap, idx_expr, nu)) = peel_descriptor_heap_index(expr) {
            let sty = Ty::SamplerState { comparison: is_cmp };
            let arr = self.ensure_bindless_heap_array(&sty, heap, expr.span)?;
            match self.index_resource_array_info(&arr, idx_expr, nu)? {
                ResourceBindingInfo::Sampler { var_id: sv } => return Ok(sv),
                _ => unreachable!(),
            }
        }
        if let Some(ResourceBindingInfo::Sampler { var_id: sv }) =
            self.resolve_resource_expr(expr)?
        {
            return Ok(sv);
        }
        Err(err(
            self.source_name,
            expr.span,
            "X3013",
            format!("{method} expects SamplerState, SamplerDescriptorHeap[...], or sampler array element"),
        ))
    }

    fn emit_init_expr(&mut self, target_ty: &Ty, e: &Expr) -> Result<Val, HlslCompileError> {
        if let ExprKind::InitList(elems) = &e.kind {
            return self.construct_from_list(target_ty, elems, e.span);
        }
        let v = self.emit_expr(e)?;
        self.coerce_val(v, target_ty, e.span)
    }

    fn collect_init_scalars(
        &mut self,
        expr: &Expr,
        elem: ScalarTy,
        out: &mut Vec<u32>,
    ) -> Result<(), HlslCompileError> {
        if let ExprKind::InitList(sub) = &expr.kind {
            for s in sub {
                self.collect_init_scalars(s, elem, out)?;
            }
            return Ok(());
        }
        let v = self.emit_expr(expr)?;
        let es = self.scalar_spv(elem);
        if let Ty::Mat {
            elem: me,
            rows: mr,
            cols: mc,
            ..
        } = v.ty.clone()
        {
            let col_spv = self.spv_type(&Ty::Vec(me, mr), false)?;
            let me_spv = self.scalar_spv(me);
            for r in 0..mr {
                for c in 0..mc {
                    let col_id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[col_spv, col_id, v.id, c as u32],
                    );
                    let sc_id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[me_spv, sc_id, col_id, r as u32],
                    );
                    let cv = self.coerce_scalar(
                        Val {
                            id: sc_id,
                            ty: Ty::Scalar(me),
                        },
                        elem,
                    )?;
                    out.push(cv.id);
                }
            }
        } else if let Some((_, vn)) = vec_elem_ty(&v.ty) {
            let cv = self.coerce_scalar(v, elem)?;
            if vn == 1 {
                out.push(cv.id);
            } else {
                for k in 0..vn {
                    let cid = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[es, cid, cv.id, k as u32],
                    );
                    out.push(cid);
                }
            }
        }
        Ok(())
    }

    fn construct_from_flat_scalars(
        &mut self,
        target_ty: &Ty,
        scalars: &[Val],
        cursor: &mut usize,
    ) -> Result<Val, HlslCompileError> {
        match target_ty {
            Ty::Scalar(s) => {
                if let Some(sv) = scalars.get(*cursor).cloned() {
                    *cursor += 1;
                    self.coerce_scalar(sv, *s)
                } else {
                    Ok(Val {
                        id: self.scalar_zero(*s),
                        ty: target_ty.clone(),
                    })
                }
            }
            Ty::Vec(s, n) => {
                let vspv = self.spv_type(target_ty, false)?;
                let mut ops = Vec::with_capacity((*n as usize) + 2);
                let id = self.spv.alloc();
                ops.push(vspv);
                ops.push(id);
                for _ in 0..*n {
                    let cv = if let Some(sv) = scalars.get(*cursor).cloned() {
                        *cursor += 1;
                        self.coerce_scalar(sv, *s)?.id
                    } else {
                        self.scalar_zero(*s)
                    };
                    ops.push(cv);
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id,
                    ty: target_ty.clone(),
                })
            }
            Ty::Mat {
                elem, rows, cols, ..
            } => {
                let total = (*rows as usize) * (*cols as usize);
                let mut sids = Vec::with_capacity(total);
                for _ in 0..total {
                    if let Some(sv) = scalars.get(*cursor).cloned() {
                        *cursor += 1;
                        sids.push(self.coerce_scalar(sv, *elem)?.id);
                    } else {
                        sids.push(self.scalar_zero(*elem));
                    }
                }
                let col_spv = self.spv_type(&Ty::Vec(*elem, *rows), false)?;
                let mat_spv = self.spv_type(target_ty, false)?;
                let mat_id = self.spv.alloc();
                let mut mat_ops = Vec::with_capacity((*cols as usize) + 2);
                mat_ops.push(mat_spv);
                mat_ops.push(mat_id);
                for c in 0..(*cols as usize) {
                    let col_id = self.spv.alloc();
                    let mut col_ops = Vec::with_capacity((*rows as usize) + 2);
                    col_ops.push(col_spv);
                    col_ops.push(col_id);
                    for r in 0..(*rows as usize) {
                        col_ops.push(sids[r * (*cols as usize) + c]);
                    }
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &col_ops);
                    mat_ops.push(col_id);
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &mat_ops);
                Ok(Val {
                    id: mat_id,
                    ty: target_ty.clone(),
                })
            }
            Ty::Array(elem_ty, n) => {
                let spv_ty = self.spv_type(target_ty, false)?;
                let mut ops = Vec::with_capacity(*n + 2);
                let id = self.spv.alloc();
                ops.push(spv_ty);
                ops.push(id);
                for _ in 0..*n {
                    ops.push(
                        self.construct_from_flat_scalars(elem_ty, scalars, cursor)?
                            .id,
                    );
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id,
                    ty: target_ty.clone(),
                })
            }
            Ty::Struct(sname) => {
                let fields = self
                    .structs
                    .get(sname)
                    .map(|s| s.fields.clone())
                    .unwrap_or_default();
                let spv_ty = self.spv_type(target_ty, false)?;
                let mut ops = Vec::with_capacity(fields.len() + 2);
                let id = self.spv.alloc();
                ops.push(spv_ty);
                ops.push(id);
                for f in &fields {
                    ops.push(self.construct_from_flat_scalars(&f.ty, scalars, cursor)?.id);
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id,
                    ty: target_ty.clone(),
                })
            }
            _ => {
                let spv_ty = self.spv_type(target_ty, false)?;
                Ok(Val {
                    id: self.spv.const_null(spv_ty),
                    ty: target_ty.clone(),
                })
            }
        }
    }

    fn collect_flat_init_vals(
        &mut self,
        expr: &Expr,
        out: &mut Vec<Val>,
    ) -> Result<(), HlslCompileError> {
        if let ExprKind::InitList(sub) = &expr.kind {
            for s in sub {
                self.collect_flat_init_vals(s, out)?;
            }
            return Ok(());
        }
        let v = self.emit_expr(expr)?;
        self.push_val_to_flat_scalars(v, out)?;
        Ok(())
    }

    fn push_val_to_flat_scalars(
        &mut self,
        v: Val,
        out: &mut Vec<Val>,
    ) -> Result<(), HlslCompileError> {
        match v.ty.clone() {
            Ty::Scalar(_) => out.push(v),
            Ty::Vec(s, n) => {
                let es = self.scalar_spv(s);
                for k in 0..n {
                    let cid = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[es, cid, v.id, k as u32],
                    );
                    out.push(Val {
                        id: cid,
                        ty: Ty::Scalar(s),
                    });
                }
            }
            Ty::Mat {
                elem, rows, cols, ..
            } => {
                let col_spv = self.spv_type(&Ty::Vec(elem, rows), false)?;
                let es = self.scalar_spv(elem);
                for r in 0..rows {
                    for c in 0..cols {
                        let col_id = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[col_spv, col_id, v.id, c as u32],
                        );
                        let sc_id = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[es, sc_id, col_id, r as u32],
                        );
                        out.push(Val {
                            id: sc_id,
                            ty: Ty::Scalar(elem),
                        });
                    }
                }
            }
            Ty::Array(el, n) => {
                let el_spv = self.spv_type(&el, false)?;
                for i in 0..n {
                    let id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[el_spv, id, v.id, i as u32],
                    );
                    self.push_val_to_flat_scalars(
                        Val {
                            id,
                            ty: (*el).clone(),
                        },
                        out,
                    )?;
                }
            }
            Ty::Struct(sname) => {
                let fields = self
                    .structs
                    .get(&sname)
                    .map(|s| s.fields.clone())
                    .unwrap_or_default();
                for (i, f) in fields.iter().enumerate() {
                    let f_spv = self.spv_type(&f.ty, false)?;
                    let id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[f_spv, id, v.id, i as u32],
                    );
                    self.push_val_to_flat_scalars(
                        Val {
                            id,
                            ty: f.ty.clone(),
                        },
                        out,
                    )?;
                }
            }
            _ => out.push(v),
        }
        Ok(())
    }

    fn construct_from_list(
        &mut self,
        target_ty: &Ty,
        elems: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        match target_ty {
            Ty::Struct(sname) => {
                let fields = self
                    .structs
                    .get(sname)
                    .map(|s| s.fields.clone())
                    .ok_or_else(|| {
                        err(
                            self.source_name,
                            span,
                            "X3000",
                            format!("unknown struct `{sname}`"),
                        )
                    })?;
                if !elems.is_empty() && elems.len() != fields.len() {
                    let mut scalars = Vec::new();
                    for expr in elems {
                        self.collect_flat_init_vals(expr, &mut scalars)?;
                    }
                    let mut cursor = 0usize;
                    return self.construct_from_flat_scalars(target_ty, &scalars, &mut cursor);
                }
                let spv_ty = self.spv_type(target_ty, false)?;
                let mut field_ids = Vec::with_capacity(fields.len());
                let mut ei = 0usize;
                let mut needs_flat = false;
                for f in &fields {
                    if let Some(expr) = elems.get(ei) {
                        ei += 1;
                        if matches!(f.ty, Ty::Struct(_) | Ty::Array(_, _))
                            && !matches!(expr.kind, ExprKind::InitList(_))
                        {
                            let fv = self.emit_expr(expr)?;
                            if fv.ty != f.ty {
                                needs_flat = true;
                                break;
                            }
                            field_ids.push(fv.id);
                        } else {
                            let fv = self.emit_init_expr(&f.ty, expr)?;
                            field_ids.push(fv.id);
                        }
                    } else {
                        let ft = self.spv_type(&f.ty, false)?;
                        field_ids.push(self.spv.const_null(ft));
                    }
                }
                if needs_flat {
                    let mut scalars = Vec::new();
                    for expr in elems {
                        self.collect_flat_init_vals(expr, &mut scalars)?;
                    }
                    let mut cursor = 0usize;
                    return self.construct_from_flat_scalars(target_ty, &scalars, &mut cursor);
                }
                let id = self.spv.alloc();
                let mut ops = vec![spv_ty, id];
                ops.extend_from_slice(&field_ids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id,
                    ty: target_ty.clone(),
                })
            }
            Ty::Array(elem_ty, n) => {
                let is_structured_nested = elems.len() == *n
                    && elems
                        .iter()
                        .all(|ex| matches!(ex.kind, ExprKind::InitList(_)));
                if !elems.is_empty() && elems.len() != *n && !is_structured_nested {
                    let mut scalars = Vec::new();
                    for expr in elems {
                        self.collect_flat_init_vals(expr, &mut scalars)?;
                    }
                    let mut cursor = 0usize;
                    return self.construct_from_flat_scalars(target_ty, &scalars, &mut cursor);
                }
                let spv_ty = self.spv_type(target_ty, false)?;
                let mut ids = Vec::with_capacity(*n);
                let mut needs_flat = false;
                for i in 0..*n {
                    if let Some(expr) = elems.get(i) {
                        if matches!(elem_ty.as_ref(), Ty::Struct(_) | Ty::Array(_, _))
                            && !matches!(expr.kind, ExprKind::InitList(_))
                        {
                            let ev = self.emit_expr(expr)?;
                            if ev.ty != *elem_ty.as_ref() {
                                needs_flat = true;
                                break;
                            }
                            ids.push(ev.id);
                        } else {
                            ids.push(self.emit_init_expr(elem_ty, expr)?.id);
                        }
                    } else {
                        let et = self.spv_type(elem_ty, false)?;
                        ids.push(self.spv.const_null(et));
                    }
                }
                if needs_flat {
                    let mut scalars = Vec::new();
                    for expr in elems {
                        self.collect_flat_init_vals(expr, &mut scalars)?;
                    }
                    let mut cursor = 0usize;
                    return self.construct_from_flat_scalars(target_ty, &scalars, &mut cursor);
                }
                let id = self.spv.alloc();
                let mut ops = vec![spv_ty, id];
                ops.extend_from_slice(&ids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id,
                    ty: target_ty.clone(),
                })
            }
            Ty::Mat {
                elem, rows, cols, ..
            } => {
                let mut scalar_ids = Vec::with_capacity((*rows as usize) * (*cols as usize));
                for expr in elems {
                    self.collect_init_scalars(expr, *elem, &mut scalar_ids)?;
                }
                let total = (*rows as usize) * (*cols as usize);
                if scalar_ids.len() == 1 && total > 1 {
                    let only = scalar_ids[0];
                    scalar_ids.resize(total, only);
                }
                let zero = self.scalar_zero(*elem);
                while scalar_ids.len() < total {
                    scalar_ids.push(zero);
                }
                let col_spv = self.spv_type(&Ty::Vec(*elem, *rows), false)?;
                let mat_spv = self.spv_type(target_ty, false)?;
                let mat_id = self.spv.alloc();
                let mut mat_ops = Vec::with_capacity((*cols as usize) + 2);
                mat_ops.push(mat_spv);
                mat_ops.push(mat_id);
                for c in 0..(*cols as usize) {
                    let col_id = self.spv.alloc();
                    let mut col_ops = Vec::with_capacity((*rows as usize) + 2);
                    col_ops.push(col_spv);
                    col_ops.push(col_id);
                    for r in 0..(*rows as usize) {
                        col_ops.push(scalar_ids[r * (*cols as usize) + c]);
                    }
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &col_ops);
                    mat_ops.push(col_id);
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &mat_ops);
                Ok(Val {
                    id: mat_id,
                    ty: target_ty.clone(),
                })
            }
            Ty::Vec(s, n) => {
                let mut scalar_ids = Vec::with_capacity(*n as usize);
                for expr in elems {
                    let v = self.emit_expr(expr)?;
                    if let Some((_, vn)) = vec_elem_ty(&v.ty) {
                        let cv = self.coerce_scalar(v, *s)?;
                        if vn == 1 {
                            scalar_ids.push(cv.id);
                        } else {
                            let es = self.scalar_spv(*s);
                            for k in 0..vn {
                                let cid = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[es, cid, cv.id, k as u32],
                                );
                                scalar_ids.push(cid);
                            }
                        }
                    }
                }
                if scalar_ids.len() == 1 && *n > 1 {
                    let only = scalar_ids[0];
                    scalar_ids.resize(*n as usize, only);
                }
                let zero = self.scalar_zero(*s);
                while scalar_ids.len() < *n as usize {
                    scalar_ids.push(zero);
                }
                scalar_ids.truncate(*n as usize);
                let spv_ty = self.spv_type(target_ty, false)?;
                let id = self.spv.alloc();
                let mut ops = vec![spv_ty, id];
                ops.extend_from_slice(&scalar_ids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id,
                    ty: target_ty.clone(),
                })
            }
            Ty::Scalar(_) => {
                if let Some(first) = elems.first() {
                    let v = self.emit_expr(first)?;
                    self.coerce_val(v, target_ty, span)
                } else {
                    let spv_ty = self.spv_type(target_ty, false)?;
                    Ok(Val {
                        id: self.spv.const_null(spv_ty),
                        ty: target_ty.clone(),
                    })
                }
            }
            _ => {
                let spv_ty = self.spv_type(target_ty, false)?;
                Ok(Val {
                    id: self.spv.const_null(spv_ty),
                    ty: target_ty.clone(),
                })
            }
        }
    }

    fn emit_lvalue(&mut self, e: &Expr) -> Result<LValue, HlslCompileError> {
        match &e.kind {
            ExprKind::Ident(name) => {
                if let Some(lv) = self.lookup_var(name) {
                    if let Some(is_prim) = lv.mesh_out_arr {
                        return Ok(LValue::MeshOutArray { is_prim });
                    }
                    return Ok(LValue::Ptr {
                        id: lv.ptr_id,
                        ty: lv.ty,
                        sc: lv.sc,
                    });
                }
                if let Some((var_id, ty, sc)) = self.groupshared_vars.get(name).cloned() {
                    return Ok(LValue::Ptr { id: var_id, ty, sc });
                }
                if let Some((cb_var, mlay, ty)) = self.cbuffer_field_map.get(name).cloned() {
                    return match mlay {
                        UniformMemberLayout::Direct(midx) => {
                            let m_id = self.spv.const_u32(midx);
                            let pt = self.spv_type_layout(&ty, StructLayout::Uniform)?;
                            let ptr_ty = self.spv.t_ptr(SC_UNIFORM, pt);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ac, cb_var, m_id],
                            );
                            Ok(LValue::Ptr {
                                id: ac,
                                ty,
                                sc: SC_UNIFORM,
                            })
                        }
                        UniformMemberLayout::UnpackedScalars { first, count } => {
                            Ok(LValue::UniformUnpacked {
                                base_ptr: cb_var,
                                first_member: first,
                                count,
                                ty,
                                mask: None,
                            })
                        }
                    };
                }
                if let Some(ResourceBindingInfo::CBuffer {
                    var_id,
                    fields,
                    single_value: true,
                }) = self.lookup_resource(name)
                {
                    if let Some((_, ty, mlay)) = fields.first() {
                        return match mlay {
                            UniformMemberLayout::Direct(midx) => {
                                let m_id = self.spv.const_u32(*midx);
                                let pt = self.spv_type_layout(ty, StructLayout::Uniform)?;
                                let ptr_ty = self.spv.t_ptr(SC_UNIFORM, pt);
                                let ac = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_ty, ac, var_id, m_id],
                                );
                                Ok(LValue::Ptr {
                                    id: ac,
                                    ty: ty.clone(),
                                    sc: SC_UNIFORM,
                                })
                            }
                            UniformMemberLayout::UnpackedScalars { first, count } => {
                                Ok(LValue::UniformUnpacked {
                                    base_ptr: var_id,
                                    first_member: *first,
                                    count: *count,
                                    ty: ty.clone(),
                                    mask: None,
                                })
                            }
                        };
                    }
                }
                Err(err(
                    self.source_name,
                    e.span,
                    "X3004",
                    format!("undeclared identifier `{name}`"),
                ))
            }
            ExprKind::Index(base, idx_expr) => {
                if let Some(res) = self.resolve_resource_expr(base)? {
                    match res {
                        ResourceBindingInfo::RwTexture {
                            var_id,
                            elem_ty,
                            dim,
                            arrayed,
                            coord_comps,
                        } => {
                            let cv = self.emit_expr(idx_expr)?;
                            let coord_ty = if coord_comps == 1 {
                                Ty::Scalar(ScalarTy::Int)
                            } else {
                                Ty::Vec(ScalarTy::Int, coord_comps)
                            };
                            let ci = self.coerce_image_coord(cv, &coord_ty, idx_expr.span)?;
                            return Ok(LValue::ImageElem {
                                img_var: var_id,
                                elem_ty,
                                dim,
                                arrayed,
                                coord_id: ci.id,
                                mask: None,
                            });
                        }
                        ResourceBindingInfo::TypedBuf {
                            var_id,
                            elem_ty,
                            rw: true,
                        } => {
                            let cv = self.emit_expr(idx_expr)?;
                            let ci = self.coerce_image_coord(
                                cv,
                                &Ty::Scalar(ScalarTy::Int),
                                idx_expr.span,
                            )?;
                            return Ok(LValue::ImageElem {
                                img_var: var_id,
                                elem_ty,
                                dim: DIM_BUFFER,
                                arrayed: 0,
                                coord_id: ci.id,
                                mask: None,
                            });
                        }
                        ResourceBindingInfo::StructuredBuf {
                            var_id,
                            elem_ty,
                            rw,
                            ..
                        } => {
                            let idx_v = self.emit_expr(idx_expr)?;
                            let idx_u =
                                self.coerce_val(idx_v, &Ty::Scalar(ScalarTy::Uint), idx_expr.span)?;
                            let zero = self.spv.const_u32(0);
                            let et = self.spv_type(&elem_ty, true)?;
                            let ptr_ty = self.spv.t_ptr(SC_STORAGE_BUFFER, et);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ac, var_id, zero, idx_u.id],
                            );
                            if self.non_uniform_ids.contains(&var_id) {
                                self.spv.dec(ac, DEC_NON_UNIFORM, &[]);
                                self.non_uniform_ids.insert(ac);
                            }
                            if !rw {
                                self.ro_storage_bufs.insert(ac);
                            }
                            return Ok(LValue::Ptr {
                                id: ac,
                                ty: elem_ty,
                                sc: SC_STORAGE_BUFFER,
                            });
                        }
                        _ => {}
                    }
                }
                let idx_v = self.emit_expr(idx_expr)?;
                let idx_u = self.coerce_val(idx_v, &Ty::Scalar(ScalarTy::Uint), idx_expr.span)?;
                let base_lv = self.emit_lvalue(base)?;
                match base_lv {
                    LValue::MeshOutArray { is_prim } => Ok(LValue::MeshOutElem {
                        is_prim,
                        idx_id: idx_u.id,
                        path: Vec::new(),
                    }),
                    LValue::Ptr { id, ty, sc } => match ty {
                        Ty::Array(elem, _) => {
                            let layout = StructLayout::for_sc(sc);
                            let et = self.spv_type_layout(&elem, layout)?;
                            let ptr_ty = self.spv.t_ptr(sc, et);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ac, id, idx_u.id],
                            );
                            Ok(LValue::Ptr {
                                id: ac,
                                ty: *elem,
                                sc,
                            })
                        }
                        Ty::Vec(s, _) => {
                            let es = self.scalar_spv(s);
                            let ptr_ty = self.spv.t_ptr(sc, es);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ac, id, idx_u.id],
                            );
                            Ok(LValue::Ptr {
                                id: ac,
                                ty: Ty::Scalar(s),
                                sc,
                            })
                        }
                        Ty::Mat {
                            elem, rows, cols, ..
                        } => Ok(LValue::MatRow {
                            ptr_id: id,
                            sc,
                            elem,
                            rows,
                            cols,
                            row_id: idx_u.id,
                            mask: None,
                        }),
                        other => Err(err(
                            self.source_name,
                            e.span,
                            "X3018",
                            format!("cannot index type `{other:?}`"),
                        )),
                    },
                    LValue::MatRow {
                        ptr_id,
                        sc,
                        elem,
                        row_id,
                        mask: None,
                        ..
                    } => {
                        let es = self.scalar_spv(elem);
                        let ptr_ty = self.spv.t_ptr(sc, es);
                        let ac = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_ACCESS_CHAIN,
                            &[ptr_ty, ac, ptr_id, idx_u.id, row_id],
                        );
                        Ok(LValue::Ptr {
                            id: ac,
                            ty: Ty::Scalar(elem),
                            sc,
                        })
                    }
                    other => Err(err(
                        self.source_name,
                        e.span,
                        "X3018",
                        format!("cannot index lvalue `{other:?}`"),
                    )),
                }
            }
            ExprKind::Member(base, field) => {
                // Handle cbuffer / ConstantBuffer<T> name.field syntax.
                if let ExprKind::Ident(bname) = &base.kind {
                    if let Some(ResourceBindingInfo::CBuffer {
                        var_id,
                        fields,
                        single_value: false,
                    }) = self.lookup_resource(bname)
                    {
                        if let Some((_, ty, mlay)) = fields.iter().find(|(n, _, _)| n == field) {
                            return match mlay {
                                UniformMemberLayout::Direct(midx) => {
                                    let m_id = self.spv.const_u32(*midx);
                                    let pt = self.spv_type_layout(ty, StructLayout::Uniform)?;
                                    let ptr_ty = self.spv.t_ptr(SC_UNIFORM, pt);
                                    let ac = self.spv.alloc();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_ACCESS_CHAIN,
                                        &[ptr_ty, ac, var_id, m_id],
                                    );
                                    Ok(LValue::Ptr {
                                        id: ac,
                                        ty: ty.clone(),
                                        sc: SC_UNIFORM,
                                    })
                                }
                                UniformMemberLayout::UnpackedScalars { first, count } => {
                                    Ok(LValue::UniformUnpacked {
                                        base_ptr: var_id,
                                        first_member: *first,
                                        count: *count,
                                        ty: ty.clone(),
                                        mask: None,
                                    })
                                }
                            };
                        }
                    }
                }
                let base_lv = self.emit_lvalue(base)?;
                match base_lv {
                    LValue::MeshOutElem {
                        is_prim,
                        idx_id,
                        mut path,
                    } => {
                        let list = if is_prim {
                            self.mesh_prim_fields.clone()
                        } else {
                            self.mesh_vert_fields.clone()
                        };
                        path.push(field.clone());
                        if let Some(f) = list.iter().find(|m| m.path == path) {
                            if f.is_position {
                                let v4 = self.spv.t_vec(self.spv.t_f32, 4);
                                let ptr_ty = self.spv.t_ptr(SC_OUTPUT, v4);
                                let c0 = self.spv.const_u32(0);
                                let ac = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_ty, ac, f.var_id, idx_id, c0],
                                );
                                Ok(LValue::Ptr {
                                    id: ac,
                                    ty: Ty::Vec(ScalarTy::Float, 4),
                                    sc: SC_OUTPUT,
                                })
                            } else {
                                let et = self.spv_type(&f.ty, false)?;
                                let ptr_ty = self.spv.t_ptr(SC_OUTPUT, et);
                                let ac = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_ty, ac, f.var_id, idx_id],
                                );
                                Ok(LValue::Ptr {
                                    id: ac,
                                    ty: f.ty.clone(),
                                    sc: SC_OUTPUT,
                                })
                            }
                        } else if list
                            .iter()
                            .any(|m| m.path.len() > path.len() && m.path.starts_with(&path))
                        {
                            Ok(LValue::MeshOutElem {
                                is_prim,
                                idx_id,
                                path,
                            })
                        } else {
                            Err(err(
                                self.source_name,
                                e.span,
                                "X3018",
                                format!("unknown mesh output field `{}`", path.join(".")),
                            ))
                        }
                    }
                    LValue::ImageElem {
                        img_var,
                        elem_ty,
                        dim,
                        arrayed,
                        coord_id,
                        mask: None,
                    } => {
                        let (s, n) = match elem_ty {
                            Ty::Vec(s, n) => (s, n),
                            Ty::Scalar(s) => (s, 1),
                            other => {
                                return Err(err(
                                    self.source_name,
                                    e.span,
                                    "X3018",
                                    format!("cannot swizzle image element type `{other:?}`"),
                                ));
                            }
                        };
                        let comps = parse_swizzle(field, n).ok_or_else(|| {
                            err(
                                self.source_name,
                                e.span,
                                "X3018",
                                format!("invalid write swizzle `.{field}` on image element"),
                            )
                        })?;
                        let _ = s;
                        Ok(LValue::ImageElem {
                            img_var,
                            elem_ty,
                            dim,
                            arrayed,
                            coord_id,
                            mask: Some(comps),
                        })
                    }
                    LValue::MatRow {
                        ptr_id,
                        sc,
                        elem,
                        rows,
                        cols,
                        row_id,
                        mask: None,
                    } => {
                        let comps = parse_swizzle(field, cols).ok_or_else(|| {
                            err(
                                self.source_name,
                                e.span,
                                "X3018",
                                format!("invalid write swizzle `.{field}` on matrix row"),
                            )
                        })?;
                        Ok(LValue::MatRow {
                            ptr_id,
                            sc,
                            elem,
                            rows,
                            cols,
                            row_id,
                            mask: Some(comps),
                        })
                    }
                    LValue::UniformUnpacked {
                        base_ptr,
                        first_member,
                        count,
                        ty,
                        mask: None,
                    } => {
                        let (s, n) = vec_elem_ty(&ty).ok_or_else(|| {
                            err(
                                self.source_name,
                                e.span,
                                "X3018",
                                format!("cannot swizzle unpacked uniform type `{ty:?}`"),
                            )
                        })?;
                        let comps = parse_swizzle(field, n).ok_or_else(|| {
                            err(
                                self.source_name,
                                e.span,
                                "X3018",
                                format!("invalid swizzle `.{field}` on uniform value"),
                            )
                        })?;
                        let _ = s;
                        Ok(LValue::UniformUnpacked {
                            base_ptr,
                            first_member,
                            count,
                            ty,
                            mask: Some(comps),
                        })
                    }
                    LValue::Ptr { id, ty, sc } => match ty {
                        Ty::Struct(ref sname) => {
                            let fields = self
                                .structs
                                .get(sname)
                                .map(|s| s.fields.clone())
                                .ok_or_else(|| {
                                    err(
                                        self.source_name,
                                        e.span,
                                        "X3000",
                                        format!("unknown struct `{sname}`"),
                                    )
                                })?;
                            let (midx, f) = fields
                                .iter()
                                .enumerate()
                                .find(|(_, fi)| fi.name == *field)
                                .ok_or_else(|| {
                                    err(
                                        self.source_name,
                                        e.span,
                                        "X3018",
                                        format!("struct `{sname}` has no field `{field}`"),
                                    )
                                })?;
                            let layout = StructLayout::for_sc(sc);
                            let mlay = if layout == StructLayout::Uniform {
                                let _ = self.spv_type_layout(&ty, StructLayout::Uniform)?;
                                self.uniform_struct_fields
                                    .get(sname)
                                    .and_then(|v| v.get(midx).cloned())
                                    .unwrap_or(UniformMemberLayout::Direct(midx as u32))
                            } else {
                                UniformMemberLayout::Direct(midx as u32)
                            };
                            match mlay {
                                UniformMemberLayout::Direct(spv_midx) => {
                                    let ft = self.spv_type_layout(&f.ty, layout)?;
                                    let ptr_ty = self.spv.t_ptr(sc, ft);
                                    let m_id = self.spv.const_u32(spv_midx);
                                    let ac = self.spv.alloc();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_ACCESS_CHAIN,
                                        &[ptr_ty, ac, id, m_id],
                                    );
                                    Ok(LValue::Ptr {
                                        id: ac,
                                        ty: f.ty.clone(),
                                        sc,
                                    })
                                }
                                UniformMemberLayout::UnpackedScalars { first, count } => {
                                    Ok(LValue::UniformUnpacked {
                                        base_ptr: id,
                                        first_member: first,
                                        count,
                                        ty: f.ty.clone(),
                                        mask: None,
                                    })
                                }
                            }
                        }
                        Ty::Vec(s, n) => {
                            let comps = parse_swizzle(field, n).ok_or_else(|| {
                                err(
                                    self.source_name,
                                    e.span,
                                    "X3018",
                                    format!("invalid swizzle `{field}`"),
                                )
                            })?;
                            if comps.len() == 1 {
                                let es = self.scalar_spv(s);
                                let ptr_ty = self.spv.t_ptr(sc, es);
                                let ci = self.spv.const_u32(comps[0] as u32);
                                let ac = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_ty, ac, id, ci],
                                );
                                Ok(LValue::Ptr {
                                    id: ac,
                                    ty: Ty::Scalar(s),
                                    sc,
                                })
                            } else {
                                Ok(LValue::Swizzle {
                                    ptr_id: id,
                                    vec_ty: Ty::Vec(s, n),
                                    comps,
                                })
                            }
                        }
                        other => Err(err(
                            self.source_name,
                            e.span,
                            "X3018",
                            format!("cannot access field `{field}` on `{other:?}`"),
                        )),
                    },
                    other => Err(err(
                        self.source_name,
                        e.span,
                        "X3018",
                        format!("cannot access field `{field}` on `{other:?}`"),
                    )),
                }
            }
            _ => Err(err(
                self.source_name,
                e.span,
                "X3025",
                "expression is not assignable",
            )),
        }
    }

    fn load_lvalue(&mut self, lv: &LValue) -> Result<Val, HlslCompileError> {
        match lv {
            LValue::Ptr { id, ty, sc } => {
                let layout = StructLayout::for_sc(*sc);
                let spv_ty = self.spv_type_layout(ty, layout)?;
                let out = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_LOAD, &[spv_ty, out, *id]);
                // Normalize laid-out struct/array values to non-layout type when needed.
                if layout != StructLayout::None && matches!(ty, Ty::Struct(_) | Ty::Array(_, _)) {
                    let clean_ty = self.spv_type_layout(ty, StructLayout::None)?;
                    if clean_ty != spv_ty {
                        let norm = self.copy_layout_to_plain(out, ty, layout)?;
                        return Ok(Val {
                            id: norm,
                            ty: ty.clone(),
                        });
                    }
                }
                Ok(Val {
                    id: out,
                    ty: ty.clone(),
                })
            }
            LValue::Swizzle {
                ptr_id,
                vec_ty,
                comps,
                ..
            } => {
                let vt = self.spv_type(vec_ty, false)?;
                let loaded = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_LOAD, &[vt, loaded, *ptr_id]);
                let (s, _) = vec_elem_ty(vec_ty).unwrap_or((ScalarTy::Float, 4));
                self.apply_swizzle(
                    Val {
                        id: loaded,
                        ty: vec_ty.clone(),
                    },
                    s,
                    comps,
                )
            }
            LValue::ImageElem {
                img_var,
                elem_ty,
                dim,
                arrayed,
                coord_id,
                mask,
            } => {
                let sk = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                let v4_ty = Ty::Vec(sk, 4);
                let v4_spv = self.spv_type(&v4_ty, false)?;
                let st = self.scalar_spv(sk);
                let img_spv = self.spv.t_image(
                    st,
                    *dim,
                    *arrayed,
                    2,
                    rw_image_format_for_dim(elem_ty, *dim),
                );
                let img_val = self.emit_load_res(img_spv, *img_var);
                let out = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_IMAGE_READ,
                    &[v4_spv, out, img_val, *coord_id],
                );
                let base_val =
                    self.coerce_val(Val { id: out, ty: v4_ty }, elem_ty, Span::new(1, 1))?;
                if let Some(comps) = mask {
                    self.apply_swizzle(base_val, sk, comps)
                } else {
                    Ok(base_val)
                }
            }
            LValue::MatRow {
                ptr_id,
                sc,
                elem,
                cols,
                row_id,
                mask,
                ..
            } => {
                let es = self.scalar_spv(*elem);
                let ptr_ty = self.spv.t_ptr(*sc, es);
                let mut col_vals = Vec::with_capacity(*cols as usize);
                for c in 0..(*cols as u32) {
                    let c_id = self.spv.const_u32(c);
                    let ac = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_ACCESS_CHAIN,
                        &[ptr_ty, ac, *ptr_id, c_id, *row_id],
                    );
                    let ev = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_LOAD, &[es, ev, ac]);
                    col_vals.push(ev);
                }
                let base_val = if *cols == 1 {
                    Val {
                        id: col_vals[0],
                        ty: Ty::Scalar(*elem),
                    }
                } else {
                    let row_ty = Ty::Vec(*elem, *cols);
                    let vt = self.spv_type(&row_ty, false)?;
                    let row_val = self.spv.alloc();
                    let mut ops = Vec::with_capacity(col_vals.len() + 2);
                    ops.push(vt);
                    ops.push(row_val);
                    ops.extend_from_slice(&col_vals);
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                    Val {
                        id: row_val,
                        ty: row_ty,
                    }
                };
                if let Some(comps) = mask {
                    self.apply_swizzle(base_val, *elem, comps)
                } else {
                    Ok(base_val)
                }
            }
            LValue::UniformUnpacked {
                base_ptr,
                first_member,
                count,
                ty,
                mask,
            } => {
                let raw = self.load_uniform_unpacked(*base_ptr, *first_member, *count, ty)?;
                if let Some(comps) = mask {
                    let s = raw.ty.scalar_kind().unwrap_or(ScalarTy::Float);
                    self.apply_swizzle(raw, s, comps)
                } else {
                    Ok(raw)
                }
            }
            _ => Err(err(
                self.source_name,
                Span::new(1, 1),
                "X3025",
                "cannot read write-only mesh output array",
            )),
        }
    }

    fn load_uniform_unpacked(
        &mut self,
        base_ptr: u32,
        first_member: u32,
        count: u32,
        ty: &Ty,
    ) -> Result<Val, HlslCompileError> {
        let load_word = |this: &mut Self, idx: u32, scalar_spv: u32| -> u32 {
            let ptr_ty = this.spv.t_ptr(SC_UNIFORM, scalar_spv);
            let m_id = this.spv.const_u32(idx);
            let ac = this.spv.alloc();
            push_inst(
                &mut this.fn_body,
                OP_ACCESS_CHAIN,
                &[ptr_ty, ac, base_ptr, m_id],
            );
            let val = this.spv.alloc();
            push_inst(&mut this.fn_body, OP_LOAD, &[scalar_spv, val, ac]);
            val
        };
        match ty {
            Ty::Vec(s @ (ScalarTy::Float | ScalarTy::Int | ScalarTy::Uint), n) => {
                let es = self.scalar_spv(*s);
                let mut comps = Vec::with_capacity(usize::from(*n));
                for j in 0..u32::from(*n) {
                    comps.push(load_word(self, first_member + j, es));
                }
                let vt = self.spv_type(ty, false)?;
                let out = self.spv.alloc();
                let mut ops = vec![vt, out];
                ops.extend_from_slice(&comps);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id: out,
                    ty: ty.clone(),
                })
            }
            Ty::Scalar(s @ (ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64)) => {
                let lo = load_word(self, first_member, self.spv.t_u32);
                let hi = load_word(self, first_member + 1, self.spv.t_u32);
                let v2u = self.spv.t_vec(self.spv.t_u32, 2);
                let packed = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[v2u, packed, lo, hi],
                );
                let dst = self.scalar_spv(*s);
                let out = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_BITCAST, &[dst, out, packed]);
                Ok(Val {
                    id: out,
                    ty: ty.clone(),
                })
            }
            Ty::Vec(s @ (ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64), n) => {
                let v2u = self.spv.t_vec(self.spv.t_u32, 2);
                let dst_s = self.scalar_spv(*s);
                let mut elems = Vec::with_capacity(usize::from(*n));
                for j in 0..u32::from(*n) {
                    let lo = load_word(self, first_member + j * 2, self.spv.t_u32);
                    let hi = load_word(self, first_member + j * 2 + 1, self.spv.t_u32);
                    let packed = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[v2u, packed, lo, hi],
                    );
                    let e = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITCAST, &[dst_s, e, packed]);
                    elems.push(e);
                }
                let vt = self.spv_type(ty, false)?;
                let out = self.spv.alloc();
                let mut ops = vec![vt, out];
                ops.extend_from_slice(&elems);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id: out,
                    ty: ty.clone(),
                })
            }
            Ty::Scalar(s @ (ScalarTy::Bool | ScalarTy::Int16 | ScalarTy::Uint16)) => {
                let w = load_word(self, first_member, self.spv.t_u32);
                let uval = Val {
                    id: w,
                    ty: Ty::Scalar(ScalarTy::Uint),
                };
                self.coerce_scalar(uval, *s)
            }
            Ty::Vec(s @ (ScalarTy::Bool | ScalarTy::Int16 | ScalarTy::Uint16), n) => {
                let mut elems = Vec::with_capacity(usize::from(*n));
                for j in 0..u32::from(*n) {
                    let w = load_word(self, first_member + j, self.spv.t_u32);
                    let uval = Val {
                        id: w,
                        ty: Ty::Scalar(ScalarTy::Uint),
                    };
                    elems.push(self.coerce_scalar(uval, *s)?.id);
                }
                let vt = self.spv_type(ty, false)?;
                let out = self.spv.alloc();
                let mut ops = vec![vt, out];
                ops.extend_from_slice(&elems);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Val {
                    id: out,
                    ty: ty.clone(),
                })
            }
            _ => {
                let _ = count;
                let w = load_word(self, first_member, self.spv.t_u32);
                let dst = self.spv_type(ty, false)?;
                let out = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_BITCAST, &[dst, out, w]);
                Ok(Val {
                    id: out,
                    ty: ty.clone(),
                })
            }
        }
    }

    fn copy_layout_to_plain(
        &mut self,
        val_id: u32,
        ty: &Ty,
        layout: StructLayout,
    ) -> Result<u32, HlslCompileError> {
        match ty {
            Ty::Struct(sname) => {
                let fields = self
                    .structs
                    .get(sname)
                    .map(|s| s.fields.clone())
                    .unwrap_or_default();
                let u_layouts = if layout == StructLayout::Uniform {
                    self.uniform_struct_fields.get(sname).cloned()
                } else {
                    None
                };
                let mut fids = Vec::with_capacity(fields.len());
                for (i, f) in fields.iter().enumerate() {
                    let mlay = u_layouts
                        .as_ref()
                        .and_then(|v| v.get(i).cloned())
                        .unwrap_or(UniformMemberLayout::Direct(i as u32));
                    match mlay {
                        UniformMemberLayout::Direct(spv_midx) => {
                            let ft_lay = self.spv_type_layout(&f.ty, layout)?;
                            let ex = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_COMPOSITE_EXTRACT,
                                &[ft_lay, ex, val_id, spv_midx],
                            );
                            let plain = self.copy_layout_to_plain(ex, &f.ty, layout)?;
                            fids.push(plain);
                        }
                        UniformMemberLayout::UnpackedScalars { first, count } => {
                            let mut words = Vec::with_capacity(count as usize);
                            let es = match &f.ty {
                                Ty::Vec(
                                    s @ (ScalarTy::Float | ScalarTy::Int | ScalarTy::Uint),
                                    _,
                                ) => self.scalar_spv(*s),
                                _ => self.spv.t_u32,
                            };
                            for j in 0..count {
                                let w = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[es, w, val_id, first + j],
                                );
                                words.push(w);
                            }
                            let reconstructed = match &f.ty {
                                Ty::Vec(ScalarTy::Float | ScalarTy::Int | ScalarTy::Uint, _) => {
                                    let vt = self.spv_type(&f.ty, false)?;
                                    let out = self.spv.alloc();
                                    let mut ops = vec![vt, out];
                                    ops.extend_from_slice(&words);
                                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                                    out
                                }
                                Ty::Scalar(
                                    s @ (ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64),
                                ) => {
                                    let v2u = self.spv.t_vec(self.spv.t_u32, 2);
                                    let packed = self.spv.alloc();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_COMPOSITE_CONSTRUCT,
                                        &[v2u, packed, words[0], words[1]],
                                    );
                                    let dst = self.scalar_spv(*s);
                                    let out = self.spv.alloc();
                                    push_inst(&mut self.fn_body, OP_BITCAST, &[dst, out, packed]);
                                    out
                                }
                                Ty::Vec(
                                    s @ (ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64),
                                    n,
                                ) => {
                                    let v2u = self.spv.t_vec(self.spv.t_u32, 2);
                                    let dst_s = self.scalar_spv(*s);
                                    let mut elems = Vec::with_capacity(usize::from(*n));
                                    for j in 0..usize::from(*n) {
                                        let packed = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_COMPOSITE_CONSTRUCT,
                                            &[v2u, packed, words[j * 2], words[j * 2 + 1]],
                                        );
                                        let e = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_BITCAST,
                                            &[dst_s, e, packed],
                                        );
                                        elems.push(e);
                                    }
                                    let vt = self.spv_type(&f.ty, false)?;
                                    let out = self.spv.alloc();
                                    let mut ops = vec![vt, out];
                                    ops.extend_from_slice(&elems);
                                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                                    out
                                }
                                Ty::Scalar(
                                    s @ (ScalarTy::Bool | ScalarTy::Int16 | ScalarTy::Uint16),
                                ) => {
                                    self.coerce_scalar(
                                        Val {
                                            id: words[0],
                                            ty: Ty::Scalar(ScalarTy::Uint),
                                        },
                                        *s,
                                    )?
                                    .id
                                }
                                Ty::Vec(
                                    s @ (ScalarTy::Bool | ScalarTy::Int16 | ScalarTy::Uint16),
                                    n,
                                ) => {
                                    let mut elems = Vec::with_capacity(usize::from(*n));
                                    for &w in &words {
                                        elems.push(
                                            self.coerce_scalar(
                                                Val {
                                                    id: w,
                                                    ty: Ty::Scalar(ScalarTy::Uint),
                                                },
                                                *s,
                                            )?
                                            .id,
                                        );
                                    }
                                    let vt = self.spv_type(&f.ty, false)?;
                                    let out = self.spv.alloc();
                                    let mut ops = vec![vt, out];
                                    ops.extend_from_slice(&elems);
                                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                                    out
                                }
                                _ => words[0],
                            };
                            fids.push(reconstructed);
                        }
                    }
                }
                let pt = self.spv_type_layout(ty, StructLayout::None)?;
                let out = self.spv.alloc();
                let mut ops = vec![pt, out];
                ops.extend_from_slice(&fids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            Ty::Array(elem, n) => {
                let mut eids = Vec::with_capacity(*n);
                for i in 0..*n {
                    let et_lay = self.spv_type_layout(elem, layout)?;
                    let ex = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[et_lay, ex, val_id, i as u32],
                    );
                    eids.push(self.copy_layout_to_plain(ex, elem, layout)?);
                }
                let pt = self.spv_type_layout(ty, StructLayout::None)?;
                let out = self.spv.alloc();
                let mut ops = vec![pt, out];
                ops.extend_from_slice(&eids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            _ => Ok(val_id),
        }
    }

    fn copy_plain_to_layout(
        &mut self,
        val_id: u32,
        ty: &Ty,
        layout: StructLayout,
    ) -> Result<u32, HlslCompileError> {
        match ty {
            Ty::Struct(sname) => {
                let fields = self
                    .structs
                    .get(sname)
                    .map(|s| s.fields.clone())
                    .unwrap_or_default();
                let mut fids = Vec::with_capacity(fields.len());
                for (i, f) in fields.iter().enumerate() {
                    let ft_plain = self.spv_type_layout(&f.ty, StructLayout::None)?;
                    let ex = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[ft_plain, ex, val_id, i as u32],
                    );
                    fids.push(self.copy_plain_to_layout(ex, &f.ty, layout)?);
                }
                let lt = self.spv_type_layout(ty, layout)?;
                let out = self.spv.alloc();
                let mut ops = vec![lt, out];
                ops.extend_from_slice(&fids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            Ty::Array(elem, n) => {
                let mut eids = Vec::with_capacity(*n);
                for i in 0..*n {
                    let et_plain = self.spv_type_layout(elem, StructLayout::None)?;
                    let ex = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[et_plain, ex, val_id, i as u32],
                    );
                    eids.push(self.copy_plain_to_layout(ex, elem, layout)?);
                }
                let lt = self.spv_type_layout(ty, layout)?;
                let out = self.spv.alloc();
                let mut ops = vec![lt, out];
                ops.extend_from_slice(&eids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            _ => Ok(val_id),
        }
    }

    fn store_lvalue(&mut self, lv: &LValue, val: Val, span: Span) -> Result<(), HlslCompileError> {
        match lv {
            LValue::Ptr { id, ty, sc } => {
                if *sc == SC_STORAGE_BUFFER && self.ro_storage_bufs.contains(id) {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3020",
                        "cannot store to read-only StructuredBuffer or ByteAddressBuffer",
                    ));
                }
                let layout = StructLayout::for_sc(*sc);
                let coerced = self.coerce_val(val, ty, span)?;
                let store_id = if layout != StructLayout::None
                    && matches!(ty, Ty::Struct(_) | Ty::Array(_, _))
                {
                    self.copy_plain_to_layout(coerced.id, ty, layout)?
                } else {
                    coerced.id
                };
                push_inst(&mut self.fn_body, OP_STORE, &[*id, store_id]);
                Ok(())
            }
            LValue::Swizzle {
                ptr_id,
                vec_ty,
                comps,
                ..
            } => {
                let (s, n) = vec_elem_ty(vec_ty).unwrap_or((ScalarTy::Float, 4));
                let target_rhs_ty = make_vec_ty(s, comps.len() as u8);
                let rhs = self.coerce_val(val, &target_rhs_ty, span)?;
                let vt = self.spv_type(vec_ty, false)?;
                let mut cur = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_LOAD, &[vt, cur, *ptr_id]);
                let es = self.scalar_spv(s);
                for (k, &dst_lane) in comps.iter().enumerate() {
                    let elem = if comps.len() == 1 {
                        rhs.id
                    } else {
                        let ex = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[es, ex, rhs.id, k as u32],
                        );
                        ex
                    };
                    let next = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_INSERT,
                        &[vt, next, elem, cur, dst_lane as u32],
                    );
                    cur = next;
                }
                let _ = n;
                push_inst(&mut self.fn_body, OP_STORE, &[*ptr_id, cur]);
                Ok(())
            }
            LValue::MeshOutElem {
                is_prim,
                idx_id,
                path,
            } => {
                let list = if *is_prim {
                    self.mesh_prim_fields.clone()
                } else {
                    self.mesh_vert_fields.clone()
                };
                if matches!(val.ty, Ty::Struct(_)) {
                    for f in list
                        .iter()
                        .filter(|m| m.path.len() > path.len() && m.path.starts_with(path))
                    {
                        let mut cur_id = val.id;
                        let mut cur_ty = val.ty.clone();
                        for seg in &f.path[path.len()..] {
                            let Ty::Struct(sname) = &cur_ty else {
                                return Err(err(
                                    self.source_name,
                                    span,
                                    "X3018",
                                    format!(
                                        "cannot extract mesh output field `{}`",
                                        f.path.join(".")
                                    ),
                                ));
                            };
                            let (fi, fty) = self
                                .structs
                                .get(sname)
                                .and_then(|s| {
                                    s.fields
                                        .iter()
                                        .enumerate()
                                        .find(|(_, sf)| sf.name == *seg)
                                        .map(|(idx, sf)| (idx as u32, sf.ty.clone()))
                                })
                                .ok_or_else(|| {
                                    err(
                                        self.source_name,
                                        span,
                                        "X3018",
                                        format!("unknown mesh output field `{seg}`"),
                                    )
                                })?;
                            let next_spv = self.spv_type(&fty, false)?;
                            let next_id = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_COMPOSITE_EXTRACT,
                                &[next_spv, next_id, cur_id, fi],
                            );
                            cur_id = next_id;
                            cur_ty = fty;
                        }
                        let fval = Val {
                            id: cur_id,
                            ty: cur_ty,
                        };
                        if f.is_position {
                            let c = self.coerce_val(fval, &Ty::Vec(ScalarTy::Float, 4), span)?;
                            let v4 = self.spv.t_vec(self.spv.t_f32, 4);
                            let ptr_ty = self.spv.t_ptr(SC_OUTPUT, v4);
                            let c0 = self.spv.const_u32(0);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ac, f.var_id, *idx_id, c0],
                            );
                            push_inst(&mut self.fn_body, OP_STORE, &[ac, c.id]);
                        } else {
                            let c = self.coerce_val(fval, &f.ty, span)?;
                            let et = self.spv_type(&f.ty, false)?;
                            let ptr_ty = self.spv.t_ptr(SC_OUTPUT, et);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ac, f.var_id, *idx_id],
                            );
                            push_inst(&mut self.fn_body, OP_STORE, &[ac, c.id]);
                        }
                    }
                    Ok(())
                } else if path.is_empty() {
                    if let Some(first) = list.first() {
                        let c = self.coerce_val(val, &first.ty, span)?;
                        let et = self.spv_type(&first.ty, false)?;
                        let ptr_ty = self.spv.t_ptr(SC_OUTPUT, et);
                        let ac = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_ACCESS_CHAIN,
                            &[ptr_ty, ac, first.var_id, *idx_id],
                        );
                        push_inst(&mut self.fn_body, OP_STORE, &[ac, c.id]);
                    }
                    Ok(())
                } else {
                    Ok(())
                }
            }
            LValue::ImageElem {
                img_var,
                elem_ty,
                dim,
                arrayed,
                coord_id,
                mask,
            } => {
                let sk = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                let v4_ty = Ty::Vec(sk, 4);
                let v4_spv = self.spv_type(&v4_ty, false)?;
                let st = self.scalar_spv(sk);
                let img_spv = self.spv.t_image(
                    st,
                    *dim,
                    *arrayed,
                    2,
                    rw_image_format_for_dim(elem_ty, *dim),
                );
                let img_val = self.emit_load_res(img_spv, *img_var);
                let write_id = if let Some(comps) = mask {
                    let cur = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_IMAGE_READ,
                        &[v4_spv, cur, img_val, *coord_id],
                    );
                    let sub_ty = if comps.len() == 1 {
                        Ty::Scalar(sk)
                    } else {
                        Ty::Vec(sk, comps.len() as u8)
                    };
                    let rhs = self.coerce_val(val, &sub_ty, span)?;
                    let mut acc = cur;
                    for (si, &dl) in comps.iter().enumerate() {
                        let c_id = if comps.len() == 1 {
                            rhs.id
                        } else {
                            let ex = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_COMPOSITE_EXTRACT,
                                &[st, ex, rhs.id, si as u32],
                            );
                            ex
                        };
                        let next = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_INSERT,
                            &[v4_spv, next, c_id, acc, dl as u32],
                        );
                        acc = next;
                    }
                    acc
                } else {
                    self.coerce_val(val, &v4_ty, span)?.id
                };
                push_inst(
                    &mut self.fn_body,
                    OP_IMAGE_WRITE,
                    &[img_val, *coord_id, write_id],
                );
                Ok(())
            }
            LValue::MatRow {
                ptr_id,
                sc,
                elem,
                cols,
                row_id,
                mask,
                ..
            } => {
                let target_cols: Vec<u8> = match mask {
                    Some(m) => m.clone(),
                    None => (0..*cols).collect(),
                };
                let target_ty = make_vec_ty(*elem, target_cols.len() as u8);
                let rhs = self.coerce_val(val, &target_ty, span)?;
                let es = self.scalar_spv(*elem);
                let ptr_ty = self.spv.t_ptr(*sc, es);
                for (si, &c) in target_cols.iter().enumerate() {
                    let elem_id = if target_cols.len() == 1 {
                        rhs.id
                    } else {
                        let ex = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[es, ex, rhs.id, si as u32],
                        );
                        ex
                    };
                    let c_id = self.spv.const_u32(c as u32);
                    let ac = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_ACCESS_CHAIN,
                        &[ptr_ty, ac, *ptr_id, c_id, *row_id],
                    );
                    push_inst(&mut self.fn_body, OP_STORE, &[ac, elem_id]);
                }
                Ok(())
            }
            LValue::MeshOutArray { .. } | LValue::UniformUnpacked { .. } => Err(err(
                self.source_name,
                span,
                "X3025",
                "cannot assign directly to read-only uniform or mesh output array",
            )),
        }
    }

    fn expr_rooted_in_buffer_resource(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Ident(n) => {
                self.cbuffer_field_map.contains_key(n)
                    || matches!(
                        self.lookup_resource(n),
                        Some(
                            ResourceBindingInfo::CBuffer { .. }
                                | ResourceBindingInfo::StructuredBuf { .. }
                        )
                    )
            }
            ExprKind::Member(inner, _) | ExprKind::Index(inner, _) => {
                self.expr_rooted_in_buffer_resource(inner)
            }
            _ => false,
        }
    }

    fn apply_swizzle(
        &mut self,
        base: Val,
        s: ScalarTy,
        comps: &[u8],
    ) -> Result<Val, HlslCompileError> {
        let es = self.scalar_spv(s);
        if comps.len() == 1 {
            let id = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_COMPOSITE_EXTRACT,
                &[es, id, base.id, comps[0] as u32],
            );
            Ok(Val {
                id,
                ty: Ty::Scalar(s),
            })
        } else {
            let out_ty = Ty::Vec(s, comps.len() as u8);
            let out_spv = self.spv_type(&out_ty, false)?;
            let id = self.spv.alloc();
            let mut ops = vec![out_spv, id, base.id, base.id];
            for &c in comps {
                ops.push(c as u32);
            }
            push_inst(&mut self.fn_body, OP_VECTOR_SHUFFLE, &ops);
            Ok(Val { id, ty: out_ty })
        }
    }

    fn emit_expr(&mut self, e: &Expr) -> Result<Val, HlslCompileError> {
        if self.eval_depth >= 24 {
            return Err(err(
                self.source_name,
                e.span,
                "X3000",
                "HLSL SPIR-V lowering nesting depth exceeds maximum limit (24)",
            ));
        }
        self.eval_depth += 1;
        let res = self.emit_expr_inner(e);
        self.eval_depth -= 1;
        res
    }

    fn emit_expr_inner(&mut self, e: &Expr) -> Result<Val, HlslCompileError> {
        match &e.kind {
            ExprKind::BoolLit(b) => Ok(Val {
                id: self.spv.const_bool(*b),
                ty: Ty::Scalar(ScalarTy::Bool),
            }),
            ExprKind::IntLit(v) => {
                if *v < i64::from(i32::MIN) || *v > i64::from(i32::MAX) {
                    Ok(Val {
                        id: self.spv.const_i64(*v),
                        ty: Ty::Scalar(ScalarTy::Int64),
                    })
                } else {
                    Ok(Val {
                        id: self.spv.const_i32(*v as i32),
                        ty: Ty::Scalar(ScalarTy::Int),
                    })
                }
            }
            ExprKind::UintLit(v) => {
                if *v > u64::from(u32::MAX) {
                    Ok(Val {
                        id: self.spv.const_u64(*v),
                        ty: Ty::Scalar(ScalarTy::Uint64),
                    })
                } else {
                    Ok(Val {
                        id: self.spv.const_u32(*v as u32),
                        ty: Ty::Scalar(ScalarTy::Uint),
                    })
                }
            }
            ExprKind::Int64Lit(v) => Ok(Val {
                id: self.spv.const_i64(*v),
                ty: Ty::Scalar(ScalarTy::Int64),
            }),
            ExprKind::Uint64Lit(v) => Ok(Val {
                id: self.spv.const_u64(*v),
                ty: Ty::Scalar(ScalarTy::Uint64),
            }),
            ExprKind::FloatLit(v) => Ok(Val {
                id: self.spv.const_f32(*v),
                ty: Ty::Scalar(ScalarTy::Float),
            }),
            ExprKind::Ident(name) => {
                if let Some(c) = dxr_builtin_const_u32(name) {
                    return Ok(Val {
                        id: self.spv.const_u32(c),
                        ty: Ty::Scalar(ScalarTy::Uint),
                    });
                }
                if let Some(&cv) = self.const_eval_ints.get(name) {
                    return Ok(Val {
                        id: self.spv.const_u32(cv as u32),
                        ty: Ty::Scalar(ScalarTy::Uint),
                    });
                }
                let lv = self.emit_lvalue(e)?;
                self.load_lvalue(&lv)
            }
            ExprKind::InitList(elems) => self.construct_from_list(
                &Ty::Vec(ScalarTy::Float, elems.len().clamp(1, 4) as u8),
                elems,
                e.span,
            ),
            ExprKind::Cast(ty, inner) => {
                if matches!(inner.kind, ExprKind::InitList(_)) {
                    return self.emit_init_expr(ty, inner);
                }
                if matches!(
                    &inner.kind,
                    ExprKind::IntLit(0)
                        | ExprKind::UintLit(0)
                        | ExprKind::Int64Lit(0)
                        | ExprKind::Uint64Lit(0)
                ) && matches!(ty, Ty::Struct(_) | Ty::Array(_, _))
                {
                    let spv_ty = self.spv_type(ty, false)?;
                    return Ok(Val {
                        id: self.spv.const_null(spv_ty),
                        ty: ty.clone(),
                    });
                }
                let v = self.emit_expr(inner)?;
                self.coerce_val(v, ty, e.span)
            }
            ExprKind::Construct(ty, args) => self.construct_from_list(ty, args, e.span),
            ExprKind::Comma(exprs) => {
                let mut last = Val {
                    id: self.spv.const_u32(0),
                    ty: Ty::Scalar(ScalarTy::Void),
                };
                for x in exprs {
                    last = self.emit_expr(x)?;
                }
                Ok(last)
            }
            ExprKind::Member(base, field) => {
                if let ExprKind::Ident(bname) = &base.kind {
                    if self.has_resource(bname) {
                        let lv = self.emit_lvalue(e)?;
                        return self.load_lvalue(&lv);
                    }
                }
                if self.expr_rooted_in_buffer_resource(base) {
                    let lv = self.emit_lvalue(e)?;
                    return self.load_lvalue(&lv);
                }
                let bv = self.emit_expr(base)?;
                match &bv.ty {
                    Ty::Vec(s, n) => {
                        let s = *s;
                        let comps = parse_swizzle(field, *n).ok_or_else(|| {
                            err(
                                self.source_name,
                                e.span,
                                "X3018",
                                format!("invalid swizzle `{field}`"),
                            )
                        })?;
                        self.apply_swizzle(bv, s, &comps)
                    }
                    Ty::Scalar(s) => {
                        let comps = parse_swizzle(field, 1).ok_or_else(|| {
                            err(
                                self.source_name,
                                e.span,
                                "X3018",
                                format!("invalid scalar swizzle `{field}`"),
                            )
                        })?;
                        let vec_ty = Ty::Vec(*s, comps.len() as u8);
                        if comps.len() == 1 {
                            Ok(bv)
                        } else {
                            let vt = self.spv_type(&vec_ty, false)?;
                            let id = self.spv.alloc();
                            let mut ops = vec![vt, id];
                            ops.resize(2 + comps.len(), bv.id);
                            push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                            Ok(Val { id, ty: vec_ty })
                        }
                    }
                    Ty::Struct(sname) => {
                        let fields = self
                            .structs
                            .get(sname)
                            .map(|s| s.fields.clone())
                            .ok_or_else(|| {
                                err(
                                    self.source_name,
                                    e.span,
                                    "X3000",
                                    format!("unknown struct `{sname}`"),
                                )
                            })?;
                        let (idx, f) = fields
                            .iter()
                            .enumerate()
                            .find(|(_, fi)| fi.name == *field)
                            .ok_or_else(|| {
                                err(
                                    self.source_name,
                                    e.span,
                                    "X3018",
                                    format!("struct `{sname}` has no field `{field}`"),
                                )
                            })?;
                        let ft = self.spv_type(&f.ty, false)?;
                        let id = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[ft, id, bv.id, idx as u32],
                        );
                        Ok(Val {
                            id,
                            ty: f.ty.clone(),
                        })
                    }
                    other => Err(err(
                        self.source_name,
                        e.span,
                        "X3018",
                        format!("cannot read field `{field}` from `{other:?}`"),
                    )),
                }
            }
            ExprKind::Index(base, idx_expr) => {
                if let Some(res) = self.resolve_resource_expr(base)? {
                    if let ResourceBindingInfo::TypedBuf {
                        var_id,
                        elem_ty,
                        rw: false,
                    } = res
                    {
                        let iv = self.emit_expr(idx_expr)?;
                        let ci =
                            self.coerce_image_coord(iv, &Ty::Scalar(ScalarTy::Int), idx_expr.span)?;
                        let sk = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                        let st = self.scalar_spv(sk);
                        let img_spv = self.spv.t_image(st, DIM_BUFFER, 0, 1, IMAGE_FORMAT_UNKNOWN);
                        let img_v = self.emit_load_res(img_spv, var_id);
                        let v4_ty = Ty::Vec(sk, 4);
                        let v4_spv = self.spv_type(&v4_ty, false)?;
                        let out = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_IMAGE_FETCH,
                            &[v4_spv, out, img_v, ci.id],
                        );
                        return self.coerce_val(Val { id: out, ty: v4_ty }, &elem_ty, e.span);
                    }
                    let lv = self.emit_lvalue(e)?;
                    return self.load_lvalue(&lv);
                }
                if let ExprKind::Ident(rname) = &base.kind {
                    if self.has_resource_or_array(rname) {
                        let lv = self.emit_lvalue(e)?;
                        return self.load_lvalue(&lv);
                    }
                }
                if let Ok(lv) = self.emit_lvalue(e) {
                    if matches!(
                        lv,
                        LValue::Ptr { .. } | LValue::MatRow { .. } | LValue::UniformUnpacked { .. }
                    ) {
                        return self.load_lvalue(&lv);
                    }
                }
                let bv = self.emit_expr(base)?;
                let iv = self.emit_expr(idx_expr)?;
                let iu = self.coerce_val(iv, &Ty::Scalar(ScalarTy::Uint), idx_expr.span)?;
                let ptr = self.alloc_local_var(&bv.ty)?;
                push_inst(&mut self.fn_body, OP_STORE, &[ptr, bv.id]);
                if let Ty::Mat {
                    elem, rows, cols, ..
                } = bv.ty.clone()
                {
                    let lv = LValue::MatRow {
                        ptr_id: ptr,
                        sc: SC_FUNCTION,
                        elem,
                        rows,
                        cols,
                        row_id: iu.id,
                        mask: None,
                    };
                    return self.load_lvalue(&lv);
                }
                let elem_ty = match &bv.ty {
                    Ty::Array(el, _) => (**el).clone(),
                    Ty::Vec(s, _) => Ty::Scalar(*s),
                    other => {
                        return Err(err(
                            self.source_name,
                            e.span,
                            "X3018",
                            format!("cannot index `{other:?}`"),
                        ))
                    }
                };
                let et = self.spv_type(&elem_ty, false)?;
                let pt = self.spv.t_ptr(SC_FUNCTION, et);
                let ac = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_ACCESS_CHAIN, &[pt, ac, ptr, iu.id]);
                let out = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_LOAD, &[et, out, ac]);
                Ok(Val {
                    id: out,
                    ty: elem_ty,
                })
            }
            ExprKind::Unary(op, inner) => match op {
                UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec => {
                    let lv = self.emit_lvalue(inner)?;
                    let cur = self.load_lvalue(&lv)?;
                    let sk = cur.ty.scalar_kind().unwrap_or(ScalarTy::Uint);
                    let one = match sk {
                        ScalarTy::Float16 => Val {
                            id: self.spv.const_f16_bits(0x3C00),
                            ty: Ty::Scalar(ScalarTy::Float16),
                        },
                        ScalarTy::Float => Val {
                            id: self.spv.const_f32(1.0),
                            ty: Ty::Scalar(ScalarTy::Float),
                        },
                        ScalarTy::Double => Val {
                            id: self.spv.const_f64_bits(1.0f64.to_bits()),
                            ty: Ty::Scalar(ScalarTy::Double),
                        },
                        ScalarTy::Int16 => Val {
                            id: self.spv.const_i16(1),
                            ty: Ty::Scalar(ScalarTy::Int16),
                        },
                        ScalarTy::Uint16 => Val {
                            id: self.spv.const_u16(1),
                            ty: Ty::Scalar(ScalarTy::Uint16),
                        },
                        ScalarTy::Int => Val {
                            id: self.spv.const_i32(1),
                            ty: Ty::Scalar(ScalarTy::Int),
                        },
                        ScalarTy::Int64 => Val {
                            id: self.spv.const_i64(1),
                            ty: Ty::Scalar(ScalarTy::Int64),
                        },
                        ScalarTy::Uint64 => Val {
                            id: self.spv.const_u64(1),
                            ty: Ty::Scalar(ScalarTy::Uint64),
                        },
                        _ => Val {
                            id: self.spv.const_u32(1),
                            ty: Ty::Scalar(ScalarTy::Uint),
                        },
                    };
                    let bop = if matches!(op, UnaryOp::PreInc | UnaryOp::PostInc) {
                        BinaryOp::Add
                    } else {
                        BinaryOp::Sub
                    };
                    let next = self.emit_binary(bop, cur.clone(), one, e.span)?;
                    self.store_lvalue(&lv, next.clone(), e.span)?;
                    if matches!(op, UnaryOp::PreInc | UnaryOp::PreDec) {
                        Ok(next)
                    } else {
                        Ok(cur)
                    }
                }
                UnaryOp::Pos => self.emit_expr(inner),
                UnaryOp::Neg => {
                    let v = self.emit_expr(inner)?;
                    let spv_ty = self.spv_type(&v.ty, false)?;
                    let out = self.spv.alloc();
                    let opc = if matches!(
                        v.ty.scalar_kind(),
                        Some(ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double)
                    ) {
                        OP_F_NEGATE
                    } else {
                        OP_S_NEGATE
                    };
                    push_inst(&mut self.fn_body, opc, &[spv_ty, out, v.id]);
                    Ok(Val { id: out, ty: v.ty })
                }
                UnaryOp::LogNot => {
                    let v = self.emit_expr(inner)?;
                    let vb = self.coerce_scalar(v, ScalarTy::Bool)?;
                    let spv_ty = self.spv_type(&vb.ty, false)?;
                    let out = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_LOGICAL_NOT, &[spv_ty, out, vb.id]);
                    Ok(Val { id: out, ty: vb.ty })
                }
                UnaryOp::BitNot => {
                    let v = self.emit_expr(inner)?;
                    let spv_ty = self.spv_type(&v.ty, false)?;
                    let out = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_NOT, &[spv_ty, out, v.id]);
                    Ok(Val { id: out, ty: v.ty })
                }
            },
            ExprKind::Binary(op, lhs_e, rhs_e) => {
                let lv = self.emit_expr(lhs_e)?;
                let rv = self.emit_expr(rhs_e)?;
                self.emit_binary(*op, lv, rv, e.span)
            }
            ExprKind::Ternary(cond_e, t_e, f_e) => {
                let cv = self.emit_expr(cond_e)?;
                let (_, cn) = vec_elem_ty(&cv.ty).unwrap_or((ScalarTy::Bool, 1));
                let cb = self.coerce_scalar(cv, ScalarTy::Bool)?;
                let tv = self.emit_expr(t_e)?;
                let fv = self.emit_expr(f_e)?;
                let (ts, tn) = vec_elem_ty(&tv.ty).unwrap_or((ScalarTy::Float, 1));
                let (fs, fn_) = vec_elem_ty(&fv.ty).unwrap_or((ScalarTy::Float, 1));
                let res_s = common_scalar(ts, fs);
                let res_n = tn.max(fn_).max(cn);
                let res_ty = if matches!(tv.ty, Ty::Struct(_)) {
                    tv.ty.clone()
                } else {
                    make_vec_ty(res_s, res_n)
                };
                let t2 = self.coerce_val(tv, &res_ty, t_e.span)?;
                let f2 = self.coerce_val(fv, &res_ty, f_e.span)?;
                let c2 = if cn == 1 && res_n > 1 {
                    self.coerce_val(cb, &make_vec_ty(ScalarTy::Bool, res_n), cond_e.span)?
                } else {
                    cb
                };
                let spv_ty = self.spv_type(&res_ty, false)?;
                let out = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[spv_ty, out, c2.id, t2.id, f2.id],
                );
                Ok(Val {
                    id: out,
                    ty: res_ty,
                })
            }
            ExprKind::Assign(op, lhs_e, rhs_e) => {
                let lv = self.emit_lvalue(lhs_e)?;
                let rv = self.emit_expr(rhs_e)?;
                let final_v = if *op == AssignOp::Set {
                    rv
                } else {
                    let cur = self.load_lvalue(&lv)?;
                    let bop = match op {
                        AssignOp::Add => BinaryOp::Add,
                        AssignOp::Sub => BinaryOp::Sub,
                        AssignOp::Mul => BinaryOp::Mul,
                        AssignOp::Div => BinaryOp::Div,
                        AssignOp::Rem => BinaryOp::Rem,
                        AssignOp::And => BinaryOp::BitAnd,
                        AssignOp::Or => BinaryOp::BitOr,
                        AssignOp::Xor => BinaryOp::BitXor,
                        AssignOp::Shl => BinaryOp::Shl,
                        AssignOp::Shr => BinaryOp::Shr,
                        AssignOp::Set => unreachable!(),
                    };
                    self.emit_binary(bop, cur, rv, e.span)?
                };
                self.store_lvalue(&lv, final_v.clone(), e.span)?;
                Ok(final_v)
            }
            ExprKind::Call(name, args) => self.emit_call(name, args, e.span),
            ExprKind::MethodCall(recv, method, args) => {
                self.emit_method_call(recv, method, args, e.span)
            }
            ExprKind::TemplatedMethodCall(recv, method, ty_arg, args) => {
                self.emit_templated_method_call(recv, method, ty_arg, args, e.span)
            }
        }
    }

    fn emit_binary(
        &mut self,
        op: BinaryOp,
        l: Val,
        r: Val,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        // Matrix/vector multiply support.
        if op == BinaryOp::Mul {
            let is_fp_scalar =
                |s: ScalarTy| matches!(s, ScalarTy::Float | ScalarTy::Float16 | ScalarTy::Double);
            let mat_mul_scalar = |a: ScalarTy, b: ScalarTy| -> ScalarTy {
                let cs = common_scalar(a, b);
                if is_fp_scalar(cs) {
                    cs
                } else {
                    ScalarTy::Float
                }
            };
            if let (
                Ty::Mat {
                    elem, rows, cols, ..
                },
                Ty::Vec(vs, vn),
            ) = (&l.ty, &r.ty)
            {
                let (elem, rows, cols, vs, vn) = (*elem, *rows, *cols, *vs, *vn);
                if vn != cols {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("incompatible matrix-vector multiply dimensions: {rows}x{cols} * vec{vn}"),
                    ));
                }
                let out_elem = mat_mul_scalar(elem, vs);
                let l_ty = Ty::Mat {
                    elem: out_elem,
                    rows,
                    cols,
                    row_major: false,
                };
                let lc = self.coerce_val(l, &l_ty, span)?;
                let rv = self.coerce_val(r, &Ty::Vec(out_elem, cols), span)?;
                let out_ty = Ty::Vec(out_elem, rows);
                let out_spv = self.spv_type(&out_ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_MATRIX_TIMES_VECTOR,
                    &[out_spv, id, lc.id, rv.id],
                );
                return Ok(Val { id, ty: out_ty });
            }
            if let (
                Ty::Vec(vs, vn),
                Ty::Mat {
                    elem, rows, cols, ..
                },
            ) = (&l.ty, &r.ty)
            {
                let (vs, vn, elem, rows, cols) = (*vs, *vn, *elem, *rows, *cols);
                if vn != rows {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("incompatible vector-matrix multiply dimensions: vec{vn} * {rows}x{cols}"),
                    ));
                }
                let out_elem = mat_mul_scalar(vs, elem);
                let lv = self.coerce_val(l, &Ty::Vec(out_elem, rows), span)?;
                let r_ty = Ty::Mat {
                    elem: out_elem,
                    rows,
                    cols,
                    row_major: false,
                };
                let rc = self.coerce_val(r, &r_ty, span)?;
                let out_ty = Ty::Vec(out_elem, cols);
                let out_spv = self.spv_type(&out_ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_VECTOR_TIMES_MATRIX,
                    &[out_spv, id, lv.id, rc.id],
                );
                return Ok(Val { id, ty: out_ty });
            }
            if let (
                Ty::Mat {
                    elem: s1,
                    rows: r1,
                    cols: c1,
                    ..
                },
                Ty::Mat {
                    elem: s2,
                    rows: r2,
                    cols: c2,
                    ..
                },
            ) = (&l.ty, &r.ty)
            {
                let (s1, r1, c1, s2, r2, c2) = (*s1, *r1, *c1, *s2, *r2, *c2);
                if c1 != r2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("incompatible matrix multiply dimensions: {r1}x{c1} * {r2}x{c2}"),
                    ));
                }
                let out_elem = mat_mul_scalar(s1, s2);
                let l_ty = Ty::Mat {
                    elem: out_elem,
                    rows: r1,
                    cols: c1,
                    row_major: false,
                };
                let r_ty = Ty::Mat {
                    elem: out_elem,
                    rows: r2,
                    cols: c2,
                    row_major: false,
                };
                let out_ty = Ty::Mat {
                    elem: out_elem,
                    rows: r1,
                    cols: c2,
                    row_major: false,
                };
                let lc = self.coerce_val(l, &l_ty, span)?;
                let rc = self.coerce_val(r, &r_ty, span)?;
                let out_spv = self.spv_type(&out_ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_MATRIX_TIMES_MATRIX,
                    &[out_spv, id, lc.id, rc.id],
                );
                return Ok(Val { id, ty: out_ty });
            }
            if let (
                Ty::Mat {
                    elem, rows, cols, ..
                },
                Ty::Scalar(_),
            ) = (&l.ty, &r.ty)
            {
                let (elem, rows, cols) = (*elem, *rows, *cols);
                if is_fp_scalar(elem) {
                    let rv = self.coerce_val(r, &Ty::Scalar(elem), span)?;
                    let out_spv = self.spv_type(&l.ty, false)?;
                    let id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_MATRIX_TIMES_SCALAR,
                        &[out_spv, id, l.id, rv.id],
                    );
                    return Ok(Val { id, ty: l.ty });
                }
                let rv = self.coerce_val(r, &Ty::Vec(elem, rows), span)?;
                let col_spv = self.spv_type(&Ty::Vec(elem, rows), false)?;
                let mat_spv = self.spv_type(&l.ty, false)?;
                let mul_op = if elem == ScalarTy::Bool {
                    OP_LOGICAL_AND
                } else {
                    OP_I_MUL
                };
                let mut col_ids = Vec::with_capacity(usize::from(cols));
                for c in 0..u32::from(cols) {
                    let lc = self.spv.alloc();
                    let dc = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[col_spv, lc, l.id, c],
                    );
                    push_inst(&mut self.fn_body, mul_op, &[col_spv, dc, lc, rv.id]);
                    col_ids.push(dc);
                }
                let id = self.spv.alloc();
                let mut ops = vec![mat_spv, id];
                ops.extend_from_slice(&col_ids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                return Ok(Val { id, ty: l.ty });
            }
            if let (
                Ty::Scalar(_),
                Ty::Mat {
                    elem, rows, cols, ..
                },
            ) = (&l.ty, &r.ty)
            {
                let (elem, rows, cols) = (*elem, *rows, *cols);
                if is_fp_scalar(elem) {
                    let lv = self.coerce_val(l, &Ty::Scalar(elem), span)?;
                    let out_spv = self.spv_type(&r.ty, false)?;
                    let id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_MATRIX_TIMES_SCALAR,
                        &[out_spv, id, r.id, lv.id],
                    );
                    return Ok(Val { id, ty: r.ty });
                }
                let lv = self.coerce_val(l, &Ty::Vec(elem, rows), span)?;
                let col_spv = self.spv_type(&Ty::Vec(elem, rows), false)?;
                let mat_spv = self.spv_type(&r.ty, false)?;
                let mul_op = if elem == ScalarTy::Bool {
                    OP_LOGICAL_AND
                } else {
                    OP_I_MUL
                };
                let mut col_ids = Vec::with_capacity(usize::from(cols));
                for c in 0..u32::from(cols) {
                    let rc = self.spv.alloc();
                    let dc = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[col_spv, rc, r.id, c],
                    );
                    push_inst(&mut self.fn_body, mul_op, &[col_spv, dc, lv.id, rc]);
                    col_ids.push(dc);
                }
                let id = self.spv.alloc();
                let mut ops = vec![mat_spv, id];
                ops.extend_from_slice(&col_ids);
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                return Ok(Val { id, ty: r.ty });
            }
            if let (Ty::Vec(es, _), Ty::Scalar(_)) = (&l.ty, &r.ty) {
                if *es == ScalarTy::Float {
                    let rv = self.coerce_val(r, &Ty::Scalar(ScalarTy::Float), span)?;
                    let out_spv = self.spv_type(&l.ty, false)?;
                    let id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_VECTOR_TIMES_SCALAR,
                        &[out_spv, id, l.id, rv.id],
                    );
                    return Ok(Val { id, ty: l.ty });
                }
            }
            if let (Ty::Scalar(_), Ty::Vec(es, _)) = (&l.ty, &r.ty) {
                if *es == ScalarTy::Float {
                    let lv = self.coerce_val(l, &Ty::Scalar(ScalarTy::Float), span)?;
                    let out_spv = self.spv_type(&r.ty, false)?;
                    let id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_VECTOR_TIMES_SCALAR,
                        &[out_spv, id, r.id, lv.id],
                    );
                    return Ok(Val { id, ty: r.ty });
                }
            }
        }

        // Component-wise matrix arithmetic (Add, Sub, Div, Rem) preserving Ty::Mat.
        if matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Div | BinaryOp::Rem
        ) && (matches!(l.ty, Ty::Mat { .. }) || matches!(r.ty, Ty::Mat { .. }))
        {
            let (out_elem, rows, cols) = match (&l.ty, &r.ty) {
                (
                    Ty::Mat {
                        elem: s1,
                        rows: r1,
                        cols: c1,
                        ..
                    },
                    Ty::Mat {
                        elem: s2,
                        rows: r2,
                        cols: c2,
                        ..
                    },
                ) if r1 == r2 && c1 == c2 => (common_scalar(*s1, *s2), *r1, *c1),
                (
                    Ty::Mat {
                        elem: s1,
                        rows,
                        cols,
                        ..
                    },
                    Ty::Scalar(s2),
                )
                | (
                    Ty::Scalar(s2),
                    Ty::Mat {
                        elem: s1,
                        rows,
                        cols,
                        ..
                    },
                ) => (common_scalar(*s1, *s2), *rows, *cols),
                _ => {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        "incompatible matrix operand dimensions",
                    ));
                }
            };
            let mat_ty = Ty::Mat {
                elem: out_elem,
                rows,
                cols,
                row_major: false,
            };
            let lv = self.coerce_val(l, &mat_ty, span)?;
            let rv = self.coerce_val(r, &mat_ty, span)?;
            let col_ty = Ty::Vec(out_elem, rows);
            let col_spv = self.spv_type(&col_ty, false)?;
            let mat_spv = self.spv_type(&mat_ty, false)?;
            let is_fp = matches!(
                out_elem,
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double
            );
            let is_signed = matches!(out_elem, ScalarTy::Int | ScalarTy::Int16 | ScalarTy::Int64);
            let opc = match op {
                BinaryOp::Add => {
                    if is_fp {
                        OP_F_ADD
                    } else {
                        OP_I_ADD
                    }
                }
                BinaryOp::Sub => {
                    if is_fp {
                        OP_F_SUB
                    } else {
                        OP_I_SUB
                    }
                }
                BinaryOp::Div => {
                    if is_fp {
                        OP_F_DIV
                    } else if is_signed {
                        OP_S_DIV
                    } else {
                        OP_U_DIV
                    }
                }
                BinaryOp::Rem => {
                    if is_fp {
                        OP_F_REM
                    } else if is_signed {
                        OP_S_MOD
                    } else {
                        OP_U_MOD
                    }
                }
                _ => unreachable!(),
            };
            let mut col_ids = Vec::with_capacity(usize::from(cols));
            for c in 0..u32::from(cols) {
                let lc = self.spv.alloc();
                let rc = self.spv.alloc();
                let dc = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_EXTRACT,
                    &[col_spv, lc, lv.id, c],
                );
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_EXTRACT,
                    &[col_spv, rc, rv.id, c],
                );
                push_inst(&mut self.fn_body, opc, &[col_spv, dc, lc, rc]);
                col_ids.push(dc);
            }
            let id = self.spv.alloc();
            let mut ops = vec![mat_spv, id];
            ops.extend_from_slice(&col_ids);
            push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
            return Ok(Val { id, ty: mat_ty });
        }

        let (ls, ln) = vec_elem_ty(&l.ty).unwrap_or((ScalarTy::Float, 1));
        let (rs, rn) = vec_elem_ty(&r.ty).unwrap_or((ScalarTy::Float, 1));
        let out_n = ln.max(rn);
        let cs = common_scalar(ls, rs);

        if matches!(op, BinaryOp::LogAnd | BinaryOp::LogOr) {
            let lb = self.coerce_val(l, &make_vec_ty(ScalarTy::Bool, out_n), span)?;
            let rb = self.coerce_val(r, &make_vec_ty(ScalarTy::Bool, out_n), span)?;
            let bt = self.spv_type(&lb.ty, false)?;
            let id = self.spv.alloc();
            let opc = if op == BinaryOp::LogAnd {
                OP_LOGICAL_AND
            } else {
                OP_LOGICAL_OR
            };
            push_inst(&mut self.fn_body, opc, &[bt, id, lb.id, rb.id]);
            return Ok(Val { id, ty: lb.ty });
        }

        let target_op_ty = make_vec_ty(cs, out_n);
        let lv = self.coerce_val(l, &target_op_ty, span)?;
        let rv = if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
            self.coerce_val(r, &make_vec_ty(ScalarTy::Uint, out_n), span)?
        } else {
            self.coerce_val(r, &target_op_ty, span)?
        };

        let is_cmp = matches!(
            op,
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge | BinaryOp::Eq | BinaryOp::Ne
        );
        let res_ty = if is_cmp {
            make_vec_ty(ScalarTy::Bool, out_n)
        } else {
            target_op_ty
        };
        let res_spv = self.spv_type(&res_ty, false)?;

        let opc = match op {
            BinaryOp::Add => {
                if matches!(cs, ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double) {
                    OP_F_ADD
                } else {
                    OP_I_ADD
                }
            }
            BinaryOp::Sub => {
                if matches!(cs, ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double) {
                    OP_F_SUB
                } else {
                    OP_I_SUB
                }
            }
            BinaryOp::Mul => {
                if matches!(cs, ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double) {
                    OP_F_MUL
                } else {
                    OP_I_MUL
                }
            }
            BinaryOp::Div => match cs {
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => OP_F_DIV,
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => OP_S_DIV,
                _ => OP_U_DIV,
            },
            BinaryOp::Rem => match cs {
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => OP_F_REM,
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => OP_S_MOD,
                _ => OP_U_MOD,
            },
            BinaryOp::Shl => OP_SHIFT_LEFT_LOGICAL,
            BinaryOp::Shr => {
                if matches!(cs, ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64) {
                    OP_SHIFT_RIGHT_ARITHMETIC
                } else {
                    OP_SHIFT_RIGHT_LOGICAL
                }
            }
            BinaryOp::BitAnd => OP_BITWISE_AND,
            BinaryOp::BitOr => OP_BITWISE_OR,
            BinaryOp::BitXor => OP_BITWISE_XOR,
            BinaryOp::Eq => match cs {
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => OP_F_ORD_EQUAL,
                ScalarTy::Bool => OP_LOGICAL_EQUAL,
                _ => OP_I_EQUAL,
            },
            BinaryOp::Ne => match cs {
                ScalarTy::Float16 | ScalarTy::Float => OP_F_ORD_NOT_EQUAL,
                ScalarTy::Double => OP_F_UNORD_NOT_EQUAL,
                ScalarTy::Bool => OP_LOGICAL_NOT_EQUAL,
                _ => OP_I_NOT_EQUAL,
            },
            BinaryOp::Lt => match cs {
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => OP_F_ORD_LESS_THAN,
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => OP_S_LESS_THAN,
                _ => OP_U_LESS_THAN,
            },
            BinaryOp::Le => match cs {
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => OP_F_ORD_LESS_THAN_EQUAL,
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => OP_S_LESS_THAN_EQUAL,
                _ => OP_U_LESS_THAN_EQUAL,
            },
            BinaryOp::Gt => match cs {
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => OP_F_ORD_GREATER_THAN,
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => OP_S_GREATER_THAN,
                _ => OP_U_GREATER_THAN,
            },
            BinaryOp::Ge => match cs {
                ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => {
                    OP_F_ORD_GREATER_THAN_EQUAL
                }
                ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => OP_S_GREATER_THAN_EQUAL,
                _ => OP_U_GREATER_THAN_EQUAL,
            },
            BinaryOp::LogAnd | BinaryOp::LogOr => unreachable!(),
        };
        let id = self.spv.alloc();
        push_inst(&mut self.fn_body, opc, &[res_spv, id, lv.id, rv.id]);
        Ok(Val { id, ty: res_ty })
    }

    // ========================================================================
    // Intrinsics & Helper Inlining
    // ========================================================================

    fn emit_glsl(
        &mut self,
        ext_op: u32,
        ret_ty: Ty,
        args: &[u32],
    ) -> Result<Val, HlslCompileError> {
        let spv_ty = self.spv_type(&ret_ty, false)?;
        let id = self.spv.alloc();
        let mut ops = vec![spv_ty, id, self.spv.ext_glsl, ext_op];
        ops.extend_from_slice(args);
        push_inst(&mut self.fn_body, OP_EXT_INST, &ops);
        Ok(Val { id, ty: ret_ty })
    }

    fn get_or_alloc_rt_sample_count_spec_const(&mut self) -> u32 {
        if let Some(id) = self.rt_sample_count_spec_id {
            return id;
        }
        let id = self.spv.alloc();
        push_inst(
            &mut self.spv.types_globals,
            OP_SPEC_CONSTANT,
            &[self.spv.t_u32, id, 1],
        );
        self.spv.dec(id, DEC_SPEC_ID, &[0]);
        self.rt_sample_count_spec_id = Some(id);
        id
    }

    fn emit_standard_msaa_sample_pos(
        &mut self,
        sample_count_u: u32,
        sample_idx_u: u32,
    ) -> (u32, u32) {
        let emit_table_lookup = |this: &mut Self, table: &[(i32, i32)]| -> (u32, u32) {
            let mut cur_x = this.spv.const_f32(table[0].0 as f32 / 16.0);
            let mut cur_y = this.spv.const_f32(table[0].1 as f32 / 16.0);
            for (i, &(ix, iy)) in table.iter().enumerate().skip(1) {
                let idx_c = this.spv.const_u32(i as u32);
                let eq = this.spv.alloc();
                push_inst(
                    &mut this.fn_body,
                    OP_I_EQUAL,
                    &[this.spv.t_bool, eq, sample_idx_u, idx_c],
                );
                let tx = this.spv.const_f32(ix as f32 / 16.0);
                let ty = this.spv.const_f32(iy as f32 / 16.0);
                let nx = this.spv.alloc();
                push_inst(
                    &mut this.fn_body,
                    OP_SELECT,
                    &[this.spv.t_f32, nx, eq, tx, cur_x],
                );
                let ny = this.spv.alloc();
                push_inst(
                    &mut this.fn_body,
                    OP_SELECT,
                    &[this.spv.t_f32, ny, eq, ty, cur_y],
                );
                cur_x = nx;
                cur_y = ny;
            }
            (cur_x, cur_y)
        };
        let mut out_x = self.spv.const_f32(0.0);
        let mut out_y = self.spv.const_f32(0.0);
        for (cnt, table) in [
            (2u32, MSAA_STANDARD_POS_2),
            (4, MSAA_STANDARD_POS_4),
            (8, MSAA_STANDARD_POS_8),
            (16, MSAA_STANDARD_POS_16),
        ] {
            let (tx, ty) = emit_table_lookup(self, table);
            let cnt_c = self.spv.const_u32(cnt);
            let is_cnt = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_I_EQUAL,
                &[self.spv.t_bool, is_cnt, sample_count_u, cnt_c],
            );
            let nx = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[self.spv.t_f32, nx, is_cnt, tx, out_x],
            );
            let ny = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[self.spv.t_f32, ny, is_cnt, ty, out_y],
            );
            out_x = nx;
            out_y = ny;
        }
        (out_x, out_y)
    }

    fn emit_call(
        &mut self,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let void_val = Val {
            id: 0,
            ty: Ty::Scalar(ScalarTy::Void),
        };
        match name {
            "GetRenderTargetSampleCount" => {
                if !args.is_empty() {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "GetRenderTargetSampleCount expects 0 arguments",
                    ));
                }
                let rt_sc = self.get_or_alloc_rt_sample_count_spec_const();
                Ok(Val {
                    id: rt_sc,
                    ty: Ty::Scalar(ScalarTy::Uint),
                })
            }
            "GetRenderTargetSamplePosition" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "GetRenderTargetSamplePosition expects 1 argument (sampleIndex)",
                    ));
                }
                let sv = self.emit_expr(&args[0])?;
                let su = self.coerce_val(sv, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                let rt_sc = self.get_or_alloc_rt_sample_count_spec_const();
                let (px, py) = self.emit_standard_msaa_sample_pos(rt_sc, su.id);
                let t_v2f = self.spv.t_vec(self.spv.t_f32, 2);
                let out = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[t_v2f, out, px, py],
                );
                Ok(Val {
                    id: out,
                    ty: Ty::Vec(ScalarTy::Float, 2),
                })
            }
            "CheckAccessFullyMapped" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "CheckAccessFullyMapped expects 1 argument (status)",
                    ));
                }
                self.spv.caps.insert(CAP_SPARSE_RESIDENCY);
                let sv = self.emit_expr(&args[0])?;
                let su = self.coerce_val(sv, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                let out = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_IMAGE_SPARSE_TEXELS_RESIDENT,
                    &[self.spv.t_bool, out, su.id],
                );
                Ok(Val {
                    id: out,
                    ty: Ty::Scalar(ScalarTy::Bool),
                })
            }
            "ddx" | "ddy" | "ddx_coarse" | "ddy_coarse" | "ddx_fine" | "ddy_fine" | "fwidth" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                if !matches!(self.stage, ShaderStage::Mesh | ShaderStage::Amplification) {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3500",
                        format!(
                            "`{name}` is only valid in mesh or amplification shaders in this target"
                        ),
                    ));
                }
                let raw = self.emit_expr(&args[0])?;
                let target_ty = match &raw.ty {
                    Ty::Scalar(ScalarTy::Double) | Ty::Vec(ScalarTy::Double, _) => {
                        return Err(err(
                            self.source_name,
                            args[0].span,
                            "X3017",
                            format!("`{name}` expects 32-bit float scalar or vector"),
                        ));
                    }
                    Ty::Scalar(_) => Ty::Scalar(ScalarTy::Float),
                    Ty::Vec(_, n) => Ty::Vec(ScalarTy::Float, *n),
                    _ => {
                        return Err(err(
                            self.source_name,
                            args[0].span,
                            "X3017",
                            format!("`{name}` expects float scalar or vector"),
                        ));
                    }
                };
                let fv = self.coerce_val(raw, &target_ty, args[0].span)?;
                self.uses_compute_derivs = true;
                self.spv
                    .exts
                    .insert("SPV_KHR_compute_shader_derivatives".to_owned());
                self.spv.caps.insert(CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR);
                let op = match name {
                    "ddx" => OP_DPDX,
                    "ddy" => OP_DPDY,
                    "fwidth" => OP_FWIDTH,
                    "ddx_coarse" => {
                        self.spv.caps.insert(CAP_DERIVATIVE_CONTROL);
                        OP_DPDX_COARSE
                    }
                    "ddy_coarse" => {
                        self.spv.caps.insert(CAP_DERIVATIVE_CONTROL);
                        OP_DPDY_COARSE
                    }
                    "ddx_fine" => {
                        self.spv.caps.insert(CAP_DERIVATIVE_CONTROL);
                        OP_DPDX_FINE
                    }
                    "ddy_fine" => {
                        self.spv.caps.insert(CAP_DERIVATIVE_CONTROL);
                        OP_DPDY_FINE
                    }
                    _ => unreachable!(),
                };
                let rt = self.spv_type(&target_ty, false)?;
                let out = self.spv.alloc();
                push_inst(&mut self.fn_body, op, &[rt, out, fv.id]);
                Ok(Val {
                    id: out,
                    ty: target_ty,
                })
            }
            "EvaluateAttributeAtCentroid"
            | "EvaluateAttributeAtSample"
            | "EvaluateAttributeSnapped" => Err(err(
                self.source_name,
                span,
                "X3500",
                format!("`{name}` is only valid in pixel shaders (requires InterpolationFunction)"),
            )),
            // Mesh Shader intrinsic
            "SetMeshOutputCounts" => {
                if self.stage != ShaderStage::Mesh {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3500",
                        "SetMeshOutputCounts is only valid in Mesh shaders (ms_6_5/ms_6_6)",
                    ));
                }
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "SetMeshOutputCounts expects 2 arguments (numVertices, numPrimitives)",
                    ));
                }
                let nv = self.emit_expr(&args[0])?;
                let np = self.emit_expr(&args[1])?;
                let nvu = self.coerce_val(nv, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                let npu = self.coerce_val(np, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
                push_inst(
                    &mut self.fn_body,
                    OP_SET_MESH_OUTPUTS_EXT,
                    &[nvu.id, npu.id],
                );
                Ok(void_val)
            }
            // Amplification / Task Shader intrinsic
            "DispatchMesh" => {
                if self.stage != ShaderStage::Amplification {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3500",
                        "DispatchMesh is only valid in Amplification shaders (as_6_5/as_6_6)",
                    ));
                }
                if args.len() != 3 && args.len() != 4 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "DispatchMesh expects 3 or 4 arguments (gx, gy, gz[, payload])",
                    ));
                }
                let gx = self.emit_expr(&args[0])?;
                let gy = self.emit_expr(&args[1])?;
                let gz = self.emit_expr(&args[2])?;
                let gxu = self.coerce_val(gx, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                let gyu = self.coerce_val(gy, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
                let gzu = self.coerce_val(gz, &Ty::Scalar(ScalarTy::Uint), args[2].span)?;
                if args.len() == 4 {
                    let payload_var = if let Some((_, vid, _)) = self.task_payload_var.as_ref() {
                        *vid
                    } else if let ExprKind::Ident(pn) = &args[3].kind {
                        if let Some((vid, _, SC_TASK_PAYLOAD_WORKGROUP_EXT)) =
                            self.groupshared_vars.get(pn)
                        {
                            *vid
                        } else {
                            return Err(err(
                                self.source_name,
                                args[3].span,
                                "X3500",
                                format!(
                                    "DispatchMesh payload `{pn}` must be a groupshared variable"
                                ),
                            ));
                        }
                    } else {
                        return Err(err(
                            self.source_name,
                            args[3].span,
                            "X3500",
                            "DispatchMesh payload argument must be a groupshared variable identifier",
                        ));
                    };
                    push_inst(
                        &mut self.fn_body,
                        OP_EMIT_MESH_TASKS_EXT,
                        &[gxu.id, gyu.id, gzu.id, payload_var],
                    );
                } else {
                    push_inst(
                        &mut self.fn_body,
                        OP_EMIT_MESH_TASKS_EXT,
                        &[gxu.id, gyu.id, gzu.id],
                    );
                }
                self.terminated = true;
                Ok(void_val)
            }
            // DXR Ray Tracing intrinsics
            "TraceRay" => {
                if !matches!(
                    self.stage,
                    ShaderStage::RayGeneration | ShaderStage::ClosestHit | ShaderStage::Miss
                ) {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3500",
                        "TraceRay is only valid in raygeneration, closesthit, or miss shaders",
                    ));
                }
                if args.len() != 8 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "TraceRay expects 8 arguments (tlas, flags, mask, sbtOffset, sbtStride, missIndex, ray, payload)",
                    ));
                }
                let tlas_var = if let Some(ResourceBindingInfo::AccelStruct { var_id }) =
                    self.resolve_resource_expr(&args[0])?
                {
                    var_id
                } else {
                    return Err(err(
                        self.source_name,
                        args[0].span,
                        "X3013",
                        "TraceRay arg 0 must be a RaytracingAccelerationStructure",
                    ));
                };
                let accel_ty = self.spv.t_accel();
                let tlas_val = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_LOAD, &[accel_ty, tlas_val, tlas_var]);

                let flags = self.emit_expr(&args[1])?;
                let flags_u = self.coerce_val(flags, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
                let mask = self.emit_expr(&args[2])?;
                let mask_u = self.coerce_val(mask, &Ty::Scalar(ScalarTy::Uint), args[2].span)?;
                let sbt_off = self.emit_expr(&args[3])?;
                let sbt_off_u =
                    self.coerce_val(sbt_off, &Ty::Scalar(ScalarTy::Uint), args[3].span)?;
                let sbt_str = self.emit_expr(&args[4])?;
                let sbt_str_u =
                    self.coerce_val(sbt_str, &Ty::Scalar(ScalarTy::Uint), args[4].span)?;
                let miss_idx = self.emit_expr(&args[5])?;
                let miss_idx_u =
                    self.coerce_val(miss_idx, &Ty::Scalar(ScalarTy::Uint), args[5].span)?;

                let ray = self.emit_expr(&args[6])?;
                let v3f = self.spv.t_vec(self.spv.t_f32, 3);
                let f32_ty = self.spv.t_f32;
                let ray_orig = self.spv.alloc();
                let ray_tmin = self.spv.alloc();
                let ray_dir = self.spv.alloc();
                let ray_tmax = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_EXTRACT,
                    &[v3f, ray_orig, ray.id, 0],
                );
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_EXTRACT,
                    &[f32_ty, ray_tmin, ray.id, 1],
                );
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_EXTRACT,
                    &[v3f, ray_dir, ray.id, 2],
                );
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_EXTRACT,
                    &[f32_ty, ray_tmax, ray.id, 3],
                );

                let payload_lv = self.emit_lvalue(&args[7])?;
                let (payload_var, copy_back) = match &payload_lv {
                    LValue::Ptr { id, sc, .. }
                        if matches!(*sc, SC_RAY_PAYLOAD_KHR | SC_INCOMING_RAY_PAYLOAD_KHR) =>
                    {
                        (*id, None)
                    }
                    LValue::Ptr { ty, .. } => {
                        let gvar = self.ensure_ray_payload_global(ty)?;
                        let cur = self.load_lvalue(&payload_lv)?;
                        push_inst(&mut self.fn_body, OP_STORE, &[gvar, cur.id]);
                        (gvar, Some((ty.clone(), payload_lv.clone())))
                    }
                    _ => {
                        return Err(err(
                            self.source_name,
                            args[7].span,
                            "X3025",
                            "TraceRay payload must be a variable",
                        ))
                    }
                };
                push_inst(
                    &mut self.fn_body,
                    OP_TRACE_RAY_KHR,
                    &[
                        tlas_val,
                        flags_u.id,
                        mask_u.id,
                        sbt_off_u.id,
                        sbt_str_u.id,
                        miss_idx_u.id,
                        ray_orig,
                        ray_tmin,
                        ray_dir,
                        ray_tmax,
                        payload_var,
                    ],
                );
                if let Some((pty, dst_lv)) = copy_back {
                    let pt = self.spv_type(&pty, false)?;
                    let loaded = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_LOAD, &[pt, loaded, payload_var]);
                    self.store_lvalue(
                        &dst_lv,
                        Val {
                            id: loaded,
                            ty: pty,
                        },
                        args[7].span,
                    )?;
                }
                Ok(void_val)
            }
            "DispatchRaysIndex" => {
                self.load_builtin(BUILTIN_LAUNCH_ID_KHR, Ty::Vec(ScalarTy::Uint, 3))
            }
            "DispatchRaysDimensions" => {
                self.load_builtin(BUILTIN_LAUNCH_SIZE_KHR, Ty::Vec(ScalarTy::Uint, 3))
            }
            "WorldRayOrigin" => {
                self.load_builtin(BUILTIN_WORLD_RAY_ORIGIN_KHR, Ty::Vec(ScalarTy::Float, 3))
            }
            "WorldRayDirection" => {
                self.load_builtin(BUILTIN_WORLD_RAY_DIRECTION_KHR, Ty::Vec(ScalarTy::Float, 3))
            }
            "ObjectRayOrigin" => {
                self.load_builtin(BUILTIN_OBJECT_RAY_ORIGIN_KHR, Ty::Vec(ScalarTy::Float, 3))
            }
            "ObjectRayDirection" => self.load_builtin(
                BUILTIN_OBJECT_RAY_DIRECTION_KHR,
                Ty::Vec(ScalarTy::Float, 3),
            ),
            "RayTMin" => self.load_builtin(BUILTIN_RAY_TMIN_KHR, Ty::Scalar(ScalarTy::Float)),
            "RayTCurrent" => self.load_builtin(BUILTIN_RAY_TMAX_KHR, Ty::Scalar(ScalarTy::Float)),
            "PrimitiveIndex" => self.load_builtin(BUILTIN_PRIMITIVE_ID, Ty::Scalar(ScalarTy::Uint)),
            "InstanceID" => self.load_builtin(
                BUILTIN_INSTANCE_CUSTOM_INDEX_KHR,
                Ty::Scalar(ScalarTy::Uint),
            ),
            "InstanceIndex" => self.load_builtin(BUILTIN_INSTANCE_ID, Ty::Scalar(ScalarTy::Uint)),
            "GeometryIndex" => {
                self.load_builtin(BUILTIN_RAY_GEOMETRY_INDEX_KHR, Ty::Scalar(ScalarTy::Uint))
            }
            "HitKind" => self.load_builtin(BUILTIN_HIT_KIND_KHR, Ty::Scalar(ScalarTy::Uint)),
            "RayFlags" => {
                self.load_builtin(BUILTIN_INCOMING_RAY_FLAGS_KHR, Ty::Scalar(ScalarTy::Uint))
            }
            "ObjectToWorld3x4" => self.load_builtin(
                BUILTIN_OBJECT_TO_WORLD_KHR,
                Ty::Mat {
                    elem: ScalarTy::Float,
                    rows: 3,
                    cols: 4,
                    row_major: false,
                },
            ),
            "WorldToObject3x4" => self.load_builtin(
                BUILTIN_WORLD_TO_OBJECT_KHR,
                Ty::Mat {
                    elem: ScalarTy::Float,
                    rows: 3,
                    cols: 4,
                    row_major: false,
                },
            ),
            "ReportHit" => {
                if self.stage != ShaderStage::Intersection {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3500",
                        "ReportHit is only valid in [shader(\"intersection\")] shaders",
                    ));
                }
                if args.len() != 3 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "ReportHit expects 3 arguments (tHit, hitKind, attr)",
                    ));
                }
                let t_hit_raw = self.emit_expr(&args[0])?;
                let t_hit =
                    self.coerce_val(t_hit_raw, &Ty::Scalar(ScalarTy::Float), args[0].span)?;
                let kind_raw = self.emit_expr(&args[1])?;
                let kind = self.coerce_val(kind_raw, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
                let attr = self.emit_expr(&args[2])?;
                let attr_var = self.ensure_hit_attr_global(&attr.ty, args[2].span)?;
                push_inst(&mut self.fn_body, OP_STORE, &[attr_var, attr.id]);
                let res = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_REPORT_INTERSECTION_KHR,
                    &[self.spv.t_bool, res, t_hit.id, kind.id],
                );
                Ok(Val {
                    id: res,
                    ty: Ty::Scalar(ScalarTy::Bool),
                })
            }
            "CallShader" => {
                if !matches!(
                    self.stage,
                    ShaderStage::RayGeneration
                        | ShaderStage::ClosestHit
                        | ShaderStage::Miss
                        | ShaderStage::Callable
                ) {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3500",
                        "CallShader is only valid in raygeneration, closesthit, miss, or callable shaders",
                    ));
                }
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "CallShader expects 2 arguments (shaderIndex, param)",
                    ));
                }
                let idx_raw = self.emit_expr(&args[0])?;
                let idx_u = self.coerce_val(idx_raw, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                let data_lv = self.emit_lvalue(&args[1])?;
                let (call_var, copy_back) = match &data_lv {
                    LValue::Ptr { id, sc, .. } if *sc == SC_CALLABLE_DATA_KHR => (*id, None),
                    LValue::Ptr { ty, .. } => {
                        let gvar = self.ensure_callable_data_global(ty)?;
                        let cur = self.load_lvalue(&data_lv)?;
                        push_inst(&mut self.fn_body, OP_STORE, &[gvar, cur.id]);
                        (gvar, Some((ty.clone(), data_lv.clone())))
                    }
                    _ => {
                        return Err(err(
                            self.source_name,
                            args[1].span,
                            "X3025",
                            "CallShader parameter must be a variable",
                        ))
                    }
                };
                push_inst(
                    &mut self.fn_body,
                    OP_EXECUTE_CALLABLE_KHR,
                    &[idx_u.id, call_var],
                );
                if let Some((pty, dst_lv)) = copy_back {
                    let pt = self.spv_type(&pty, false)?;
                    let loaded = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_LOAD, &[pt, loaded, call_var]);
                    self.store_lvalue(
                        &dst_lv,
                        Val {
                            id: loaded,
                            ty: pty,
                        },
                        args[1].span,
                    )?;
                }
                Ok(void_val)
            }
            "dot4add_u8packed" | "dot4add_i8packed" => {
                if args.len() != 3 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 3 arguments (a, b, acc)"),
                    ));
                }
                let is_signed = name == "dot4add_i8packed";
                let a_raw = self.emit_expr(&args[0])?;
                let a = self.coerce_val(a_raw, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                let b_raw = self.emit_expr(&args[1])?;
                let b = self.coerce_val(b_raw, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
                let acc_ty = if is_signed {
                    Ty::Scalar(ScalarTy::Int)
                } else {
                    Ty::Scalar(ScalarTy::Uint)
                };
                let acc_raw = self.emit_expr(&args[2])?;
                let mut acc = self.coerce_val(acc_raw, &acc_ty, args[2].span)?.id;
                let res_spv = if is_signed {
                    self.spv.t_i32
                } else {
                    self.spv.t_u32
                };
                let a_s = if is_signed {
                    let ai = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_i32, ai, a.id]);
                    ai
                } else {
                    a.id
                };
                let b_s = if is_signed {
                    let bi = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_i32, bi, b.id]);
                    bi
                } else {
                    b.id
                };
                let c24 = self.spv.const_u32(24);
                let c_ff = self.spv.const_u32(0xFF);
                for lane in 0u32..4u32 {
                    let (la, lb) = if is_signed {
                        let left = (3 - lane) * 8;
                        let la_sh = if left == 0 {
                            a_s
                        } else {
                            let cl = self.spv.const_u32(left);
                            let t = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_SHIFT_LEFT_LOGICAL,
                                &[self.spv.t_i32, t, a_s, cl],
                            );
                            t
                        };
                        let lb_sh = if left == 0 {
                            b_s
                        } else {
                            let cl = self.spv.const_u32(left);
                            let t = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_SHIFT_LEFT_LOGICAL,
                                &[self.spv.t_i32, t, b_s, cl],
                            );
                            t
                        };
                        let la = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_SHIFT_RIGHT_ARITHMETIC,
                            &[self.spv.t_i32, la, la_sh, c24],
                        );
                        let lb = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_SHIFT_RIGHT_ARITHMETIC,
                            &[self.spv.t_i32, lb, lb_sh, c24],
                        );
                        (la, lb)
                    } else {
                        let shift = lane * 8;
                        let la_sh = if shift == 0 {
                            a_s
                        } else {
                            let cs = self.spv.const_u32(shift);
                            let t = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.spv.t_u32, t, a_s, cs],
                            );
                            t
                        };
                        let lb_sh = if shift == 0 {
                            b_s
                        } else {
                            let cs = self.spv.const_u32(shift);
                            let t = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.spv.t_u32, t, b_s, cs],
                            );
                            t
                        };
                        let la = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_BITWISE_AND,
                            &[self.spv.t_u32, la, la_sh, c_ff],
                        );
                        let lb = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_BITWISE_AND,
                            &[self.spv.t_u32, lb, lb_sh, c_ff],
                        );
                        (la, lb)
                    };
                    let prod = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_I_MUL, &[res_spv, prod, la, lb]);
                    let sum = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_I_ADD, &[res_spv, sum, acc, prod]);
                    acc = sum;
                }
                Ok(Val {
                    id: acc,
                    ty: acc_ty,
                })
            }
            "WaveGetLaneIndex" => {
                if !args.is_empty() {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveGetLaneIndex expects 0 arguments",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.load_builtin(
                    BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
                    Ty::Scalar(ScalarTy::Uint),
                )
            }
            "WaveGetLaneCount" => {
                if !args.is_empty() {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveGetLaneCount expects 0 arguments",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.load_builtin(BUILTIN_SUBGROUP_SIZE, Ty::Scalar(ScalarTy::Uint))
            }
            "WaveIsFirstLane" => {
                if !args.is_empty() {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveIsFirstLane expects 0 arguments",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_ELECT,
                    &[self.spv.t_bool, id, scope],
                );
                Ok(Val {
                    id,
                    ty: Ty::Scalar(ScalarTy::Bool),
                })
            }
            "WaveActiveAllTrue" | "WaveActiveAnyTrue" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_VOTE);
                let raw = self.emit_expr(&args[0])?;
                let cond = self.coerce_val(raw, &Ty::Scalar(ScalarTy::Bool), args[0].span)?;
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let op = if name == "WaveActiveAllTrue" {
                    OP_GROUP_NON_UNIFORM_ALL
                } else {
                    OP_GROUP_NON_UNIFORM_ANY
                };
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    op,
                    &[self.spv.t_bool, id, scope, cond.id],
                );
                Ok(Val {
                    id,
                    ty: Ty::Scalar(ScalarTy::Bool),
                })
            }
            "WaveActiveAllEqual" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveActiveAllEqual expects 1 argument",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_VOTE);
                let val = self.emit_expr(&args[0])?;
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                match val.ty {
                    Ty::Vec(sk, n) => {
                        let comp_spv = self.scalar_spv(sk);
                        let mut parts = Vec::with_capacity(n as usize + 2);
                        let out_ty = Ty::Vec(ScalarTy::Bool, n);
                        let out_spv = self.spv_type(&out_ty, false)?;
                        let res_id = self.spv.alloc();
                        parts.push(out_spv);
                        parts.push(res_id);
                        for i in 0..u32::from(n) {
                            let c = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_COMPOSITE_EXTRACT,
                                &[comp_spv, c, val.id, i],
                            );
                            let eq = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_GROUP_NON_UNIFORM_ALL_EQUAL,
                                &[self.spv.t_bool, eq, scope, c],
                            );
                            parts.push(eq);
                        }
                        push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &parts);
                        Ok(Val {
                            id: res_id,
                            ty: out_ty,
                        })
                    }
                    _ => {
                        let id = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_GROUP_NON_UNIFORM_ALL_EQUAL,
                            &[self.spv.t_bool, id, scope, val.id],
                        );
                        Ok(Val {
                            id,
                            ty: Ty::Scalar(ScalarTy::Bool),
                        })
                    }
                }
            }
            "WaveActiveBallot" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveActiveBallot expects 1 argument",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_BALLOT);
                let raw = self.emit_expr(&args[0])?;
                let cond = self.coerce_val(raw, &Ty::Scalar(ScalarTy::Bool), args[0].span)?;
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let v4u = self.spv.t_vec(self.spv.t_u32, 4);
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_BALLOT,
                    &[v4u, id, scope, cond.id],
                );
                Ok(Val {
                    id,
                    ty: Ty::Vec(ScalarTy::Uint, 4),
                })
            }
            "WaveMatch" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveMatch expects 1 argument",
                    ));
                }
                // Requires only GroupNonUniform + GroupNonUniformBallot.
                // Bitwise comparison guarantees loop termination even for NaN floats.
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_BALLOT);
                let val = self.emit_expr(&args[0])?;
                let (sk, n) = match val.ty {
                    Ty::Scalar(s) => (s, 1u32),
                    Ty::Vec(s, count) => (s, u32::from(count)),
                    _ => {
                        return Err(err(
                            self.source_name,
                            span,
                            "X3017",
                            "`WaveMatch` expects a scalar or vector argument",
                        ));
                    }
                };
                let (cmp_spv, raw_spv) = match sk {
                    ScalarTy::Bool => (self.spv.t_u32, self.spv.t_bool),
                    ScalarTy::Uint => (self.spv.t_u32, self.spv.t_u32),
                    ScalarTy::Int => (self.spv.t_u32, self.spv.t_i32),
                    ScalarTy::Float => (self.spv.t_u32, self.spv.t_f32),
                    ScalarTy::Uint64 => {
                        let t = self.spv.ensure_u64();
                        (t, t)
                    }
                    ScalarTy::Int64 => {
                        let cu = self.spv.ensure_u64();
                        let ci = self.spv.ensure_i64();
                        (cu, ci)
                    }
                    ScalarTy::Double => {
                        let cu = self.spv.ensure_u64();
                        let cf = self.spv.ensure_f64();
                        (cu, cf)
                    }
                    ScalarTy::Uint16 => {
                        let t = self.spv.ensure_u16();
                        (t, t)
                    }
                    ScalarTy::Int16 => {
                        let cu = self.spv.ensure_u16();
                        let ci = self.spv.ensure_i16();
                        (cu, ci)
                    }
                    ScalarTy::Float16 => {
                        let cu = self.spv.ensure_u16();
                        let cf = self.spv.ensure_f16();
                        (cu, cf)
                    }
                    ScalarTy::Void => {
                        return Err(err(
                            self.source_name,
                            span,
                            "X3017",
                            "`WaveMatch` cannot take a void argument",
                        ));
                    }
                };
                let c0 = self.spv.const_u32(0);
                let c1 = self.spv.const_u32(1);
                let mut cmp_ids = Vec::with_capacity(n as usize);
                for lane in 0..n {
                    let elem_id = if n == 1 {
                        val.id
                    } else {
                        let ex = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[raw_spv, ex, val.id, lane],
                        );
                        ex
                    };
                    let cmp_id = if sk == ScalarTy::Bool {
                        let sel = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_SELECT,
                            &[self.spv.t_u32, sel, elem_id, c1, c0],
                        );
                        sel
                    } else if raw_spv == cmp_spv {
                        elem_id
                    } else {
                        let bc = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_BITCAST, &[cmp_spv, bc, elem_id]);
                        bc
                    };
                    cmp_ids.push(cmp_id);
                }
                let v4u = self.spv.t_vec(self.spv.t_u32, 4);
                let res_var = self.alloc_local_var(&Ty::Vec(ScalarTy::Uint, 4))?;
                let zero_v4 = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[v4u, zero_v4, c0, c0, c0, c0],
                );
                push_inst(&mut self.fn_body, OP_STORE, &[res_var, zero_v4]);

                let header_lbl = self.spv.alloc();
                let body_lbl = self.spv.alloc();
                let matched_lbl = self.spv.alloc();
                let sel_merge_lbl = self.spv.alloc();
                let cont_lbl = self.spv.alloc();
                let merge_lbl = self.spv.alloc();
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);

                push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);
                push_inst(&mut self.fn_body, OP_LABEL, &[header_lbl]);
                push_inst(&mut self.fn_body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
                push_inst(&mut self.fn_body, OP_BRANCH, &[body_lbl]);

                push_inst(&mut self.fn_body, OP_LABEL, &[body_lbl]);
                let mut eq_acc = 0u32;
                for cmp_id in cmp_ids {
                    let cur = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                        &[cmp_spv, cur, scope, cmp_id],
                    );
                    let eq_i = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_I_EQUAL,
                        &[self.spv.t_bool, eq_i, cmp_id, cur],
                    );
                    eq_acc = if eq_acc == 0 {
                        eq_i
                    } else {
                        let both = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_LOGICAL_AND,
                            &[self.spv.t_bool, both, eq_acc, eq_i],
                        );
                        both
                    };
                }
                let bal = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_BALLOT,
                    &[v4u, bal, scope, eq_acc],
                );
                push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[sel_merge_lbl, 0]);
                push_inst(
                    &mut self.fn_body,
                    OP_BRANCH_CONDITIONAL,
                    &[eq_acc, matched_lbl, sel_merge_lbl],
                );

                push_inst(&mut self.fn_body, OP_LABEL, &[matched_lbl]);
                push_inst(&mut self.fn_body, OP_STORE, &[res_var, bal]);
                push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);

                push_inst(&mut self.fn_body, OP_LABEL, &[sel_merge_lbl]);
                push_inst(&mut self.fn_body, OP_BRANCH, &[cont_lbl]);

                push_inst(&mut self.fn_body, OP_LABEL, &[cont_lbl]);
                push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);

                push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
                let res = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_LOAD, &[v4u, res, res_var]);
                Ok(Val {
                    id: res,
                    ty: Ty::Vec(ScalarTy::Uint, 4),
                })
            }
            "WaveActiveCountBits" | "WavePrefixCountBits" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_BALLOT);
                let raw = self.emit_expr(&args[0])?;
                let cond = self.coerce_val(raw, &Ty::Scalar(ScalarTy::Bool), args[0].span)?;
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let v4u = self.spv.t_vec(self.spv.t_u32, 4);
                let ballot = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_BALLOT,
                    &[v4u, ballot, scope, cond.id],
                );
                let group_op = if name == "WaveActiveCountBits" {
                    GROUP_OP_REDUCE
                } else {
                    GROUP_OP_EXCLUSIVE_SCAN
                };
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    &[self.spv.t_u32, id, scope, group_op, ballot],
                );
                Ok(Val {
                    id,
                    ty: Ty::Scalar(ScalarTy::Uint),
                })
            }
            "WaveActiveSum" | "WaveActiveProduct" | "WaveActiveMin" | "WaveActiveMax"
            | "WavePrefixSum" | "WavePrefixProduct" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                let val = self.emit_expr(&args[0])?;
                let sk = val.ty.scalar_kind().ok_or_else(|| {
                    err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("`{name}` expects numeric scalar or vector"),
                    )
                })?;
                if matches!(sk, ScalarTy::Bool | ScalarTy::Void) {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("`{name}` expects numeric scalar or vector"),
                    ));
                }
                let is_float = matches!(sk, ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double);
                let is_signed = matches!(sk, ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64);
                let (op, group_op) = match name {
                    "WaveActiveSum" => (
                        if is_float {
                            OP_GROUP_NON_UNIFORM_F_ADD
                        } else {
                            OP_GROUP_NON_UNIFORM_I_ADD
                        },
                        GROUP_OP_REDUCE,
                    ),
                    "WaveActiveProduct" => (
                        if is_float {
                            OP_GROUP_NON_UNIFORM_F_MUL
                        } else {
                            OP_GROUP_NON_UNIFORM_I_MUL
                        },
                        GROUP_OP_REDUCE,
                    ),
                    "WaveActiveMin" => (
                        if is_float {
                            OP_GROUP_NON_UNIFORM_F_MIN
                        } else if is_signed {
                            OP_GROUP_NON_UNIFORM_S_MIN
                        } else {
                            OP_GROUP_NON_UNIFORM_U_MIN
                        },
                        GROUP_OP_REDUCE,
                    ),
                    "WaveActiveMax" => (
                        if is_float {
                            OP_GROUP_NON_UNIFORM_F_MAX
                        } else if is_signed {
                            OP_GROUP_NON_UNIFORM_S_MAX
                        } else {
                            OP_GROUP_NON_UNIFORM_U_MAX
                        },
                        GROUP_OP_REDUCE,
                    ),
                    "WavePrefixSum" => (
                        if is_float {
                            OP_GROUP_NON_UNIFORM_F_ADD
                        } else {
                            OP_GROUP_NON_UNIFORM_I_ADD
                        },
                        GROUP_OP_EXCLUSIVE_SCAN,
                    ),
                    _ => (
                        if is_float {
                            OP_GROUP_NON_UNIFORM_F_MUL
                        } else {
                            OP_GROUP_NON_UNIFORM_I_MUL
                        },
                        GROUP_OP_EXCLUSIVE_SCAN,
                    ),
                };
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let rt = self.spv_type(&val.ty, false)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, op, &[rt, id, scope, group_op, val.id]);
                Ok(Val { id, ty: val.ty })
            }
            "WaveActiveBitAnd" | "WaveActiveBitOr" | "WaveActiveBitXor" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                let val = self.emit_expr(&args[0])?;
                let sk = val.ty.scalar_kind();
                if !matches!(
                    sk,
                    Some(
                        ScalarTy::Int16
                            | ScalarTy::Uint16
                            | ScalarTy::Int
                            | ScalarTy::Uint
                            | ScalarTy::Int64
                            | ScalarTy::Uint64
                    )
                ) {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("`{name}` expects integer scalar or vector"),
                    ));
                }
                let op = match name {
                    "WaveActiveBitAnd" => OP_GROUP_NON_UNIFORM_BITWISE_AND,
                    "WaveActiveBitOr" => OP_GROUP_NON_UNIFORM_BITWISE_OR,
                    _ => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                };
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let rt = self.spv_type(&val.ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    op,
                    &[rt, id, scope, GROUP_OP_REDUCE, val.id],
                );
                Ok(Val { id, ty: val.ty })
            }
            "WaveMultiPrefixCountBits" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveMultiPrefixCountBits expects 2 arguments (expr, mask)",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_BALLOT);
                let raw = self.emit_expr(&args[0])?;
                let cond = self.coerce_val(raw, &Ty::Scalar(ScalarTy::Bool), args[0].span)?;
                let mask_raw = self.emit_expr(&args[1])?;
                let mask = self.coerce_val(mask_raw, &Ty::Vec(ScalarTy::Uint, 4), args[1].span)?;
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let v4u = self.spv.t_vec(self.spv.t_u32, 4);
                let ballot = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_BALLOT,
                    &[v4u, ballot, scope, cond.id],
                );
                let masked = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[v4u, masked, ballot, mask.id],
                );
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    &[self.spv.t_u32, id, scope, GROUP_OP_EXCLUSIVE_SCAN, masked],
                );
                Ok(Val {
                    id,
                    ty: Ty::Scalar(ScalarTy::Uint),
                })
            }
            "WaveMultiPrefixSum"
            | "WaveMultiPrefixProduct"
            | "WaveMultiPrefixBitAnd"
            | "WaveMultiPrefixBitOr"
            | "WaveMultiPrefixBitXor" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 2 arguments (expr, mask)"),
                    ));
                }
                let is_bit_op = matches!(
                    name,
                    "WaveMultiPrefixBitAnd" | "WaveMultiPrefixBitOr" | "WaveMultiPrefixBitXor"
                );
                let val = self.emit_expr(&args[0])?;
                let sk = val.ty.scalar_kind().ok_or_else(|| {
                    err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("`{name}` expects numeric scalar or vector"),
                    )
                })?;
                if is_bit_op && matches!(sk, ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double)
                {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("`{name}` expects integer scalar or vector"),
                    ));
                }
                let mask_raw = self.emit_expr(&args[1])?;
                let mask = self.coerce_val(mask_raw, &Ty::Vec(ScalarTy::Uint, 4), args[1].span)?;
                // op_kind: 0=Sum, 1=And, 2=Or, 3=Xor, 4=Product
                let op_kind = match name {
                    "WaveMultiPrefixSum" => 0u32,
                    "WaveMultiPrefixBitAnd" => 1,
                    "WaveMultiPrefixBitOr" => 2,
                    "WaveMultiPrefixBitXor" => 3,
                    _ => 4,
                };
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_VOTE);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_BALLOT);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let lane_val = self.load_builtin(
                    BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
                    Ty::Scalar(ScalarTy::Uint),
                )?;
                let res_ty = val.ty.clone();
                match res_ty {
                    Ty::Vec(elem_sk, n) => {
                        let comp_spv = self.scalar_spv(elem_sk);
                        let out_spv = self.spv_type(&res_ty, false)?;
                        let mut parts = Vec::with_capacity(usize::from(n) + 2);
                        let out_id = self.spv.alloc();
                        parts.push(out_spv);
                        parts.push(out_id);
                        for ci in 0..u32::from(n) {
                            let c = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_COMPOSITE_EXTRACT,
                                &[comp_spv, c, val.id, ci],
                            );
                            let rc = self.emit_wave_multi_prefix_scalar(
                                c,
                                elem_sk,
                                mask.id,
                                lane_val.id,
                                op_kind,
                            )?;
                            parts.push(rc);
                        }
                        push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &parts);
                        Ok(Val {
                            id: out_id,
                            ty: res_ty,
                        })
                    }
                    Ty::Scalar(elem_sk) => {
                        let out_id = self.emit_wave_multi_prefix_scalar(
                            val.id,
                            elem_sk,
                            mask.id,
                            lane_val.id,
                            op_kind,
                        )?;
                        Ok(Val {
                            id: out_id,
                            ty: res_ty,
                        })
                    }
                    _ => Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        format!("`{name}` expects scalar or vector"),
                    )),
                }
            }
            "WaveReadLaneFirst" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveReadLaneFirst expects 1 argument",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_BALLOT);
                let val = self.emit_expr(&args[0])?;
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let rt = self.spv_type(&val.ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                    &[rt, id, scope, val.id],
                );
                Ok(Val { id, ty: val.ty })
            }
            "WaveReadLaneAt" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "WaveReadLaneAt expects 2 arguments (value, laneIndex)",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let val = self.emit_expr(&args[0])?;
                let lane_raw = self.emit_expr(&args[1])?;
                let lane = self.coerce_val(lane_raw, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let rt = self.spv_type(&val.ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[rt, id, scope, val.id, lane.id],
                );
                Ok(Val { id, ty: val.ty })
            }
            "QuadReadLaneAt" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "QuadReadLaneAt expects 2 arguments (value, quadLaneIndex)",
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_QUAD);
                let val = self.emit_expr(&args[0])?;
                let lane_raw = self.emit_expr(&args[1])?;
                let lane = self.coerce_val(lane_raw, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let rt = self.spv_type(&val.ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    &[rt, id, scope, val.id, lane.id],
                );
                Ok(Val { id, ty: val.ty })
            }
            "QuadReadAcrossX"
            | "QuadReadAcrossY"
            | "QuadReadAcrossDiagonal"
            | "QuadSwapX"
            | "QuadSwapY"
            | "QuadSwapDiagonal" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM);
                self.spv.caps.insert(CAP_GROUP_NON_UNIFORM_QUAD);
                let val = self.emit_expr(&args[0])?;
                let dir_val = match name {
                    "QuadReadAcrossX" | "QuadSwapX" => 0u32,
                    "QuadReadAcrossY" | "QuadSwapY" => 1u32,
                    _ => 2u32,
                };
                let scope = self.spv.const_u32(SCOPE_SUBGROUP);
                let dir = self.spv.const_u32(dir_val);
                let rt = self.spv_type(&val.ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                    &[rt, id, scope, val.id, dir],
                );
                Ok(Val { id, ty: val.ty })
            }
            "IgnoreHit" => {
                if self.stage != ShaderStage::AnyHit {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3500",
                        "IgnoreHit is only valid in [shader(\"anyhit\")] shaders",
                    ));
                }
                push_inst(&mut self.fn_body, OP_IGNORE_INTERSECTION_KHR, &[]);
                self.terminated = true;
                Ok(void_val)
            }
            "AcceptHitAndEndSearch" => {
                if self.stage != ShaderStage::AnyHit {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3500",
                        "AcceptHitAndEndSearch is only valid in [shader(\"anyhit\")] shaders",
                    ));
                }
                push_inst(&mut self.fn_body, OP_TERMINATE_RAY_KHR, &[]);
                self.terminated = true;
                Ok(void_val)
            }
            // Barriers
            "GroupMemoryBarrierWithGroupSync" => {
                let wg = self.spv.const_u32(SCOPE_WORKGROUP);
                let sem = self
                    .spv
                    .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEM);
                push_inst(&mut self.fn_body, OP_CONTROL_BARRIER, &[wg, wg, sem]);
                Ok(void_val)
            }
            "GroupMemoryBarrier" => {
                let wg = self.spv.const_u32(SCOPE_WORKGROUP);
                let sem = self
                    .spv
                    .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEM);
                push_inst(&mut self.fn_body, OP_MEMORY_BARRIER, &[wg, sem]);
                Ok(void_val)
            }
            "DeviceMemoryBarrierWithGroupSync" => {
                let wg = self.spv.const_u32(SCOPE_WORKGROUP);
                let dev = self.spv.const_u32(SCOPE_DEVICE);
                let sem = self
                    .spv
                    .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM | MEM_SEM_IMAGE_MEM);
                push_inst(&mut self.fn_body, OP_CONTROL_BARRIER, &[wg, dev, sem]);
                Ok(void_val)
            }
            "AllMemoryBarrierWithGroupSync" => {
                let wg = self.spv.const_u32(SCOPE_WORKGROUP);
                let dev = self.spv.const_u32(SCOPE_DEVICE);
                let sem = self.spv.const_u32(
                    MEM_SEM_ACQUIRE_RELEASE
                        | MEM_SEM_WORKGROUP_MEM
                        | MEM_SEM_UNIFORM_MEM
                        | MEM_SEM_IMAGE_MEM,
                );
                push_inst(&mut self.fn_body, OP_CONTROL_BARRIER, &[wg, dev, sem]);
                Ok(void_val)
            }
            "DeviceMemoryBarrier" => {
                let dev = self.spv.const_u32(SCOPE_DEVICE);
                let sem = self
                    .spv
                    .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM | MEM_SEM_IMAGE_MEM);
                push_inst(&mut self.fn_body, OP_MEMORY_BARRIER, &[dev, sem]);
                Ok(void_val)
            }
            "AllMemoryBarrier" => {
                let dev = self.spv.const_u32(SCOPE_DEVICE);
                let sem = self.spv.const_u32(
                    MEM_SEM_ACQUIRE_RELEASE
                        | MEM_SEM_WORKGROUP_MEM
                        | MEM_SEM_UNIFORM_MEM
                        | MEM_SEM_IMAGE_MEM,
                );
                push_inst(&mut self.fn_body, OP_MEMORY_BARRIER, &[dev, sem]);
                Ok(void_val)
            }
            // Atomics
            "InterlockedAdd"
            | "InterlockedOr"
            | "InterlockedAnd"
            | "InterlockedXor"
            | "InterlockedMin"
            | "InterlockedMax"
            | "InterlockedExchange"
            | "InterlockedCompareStore"
            | "InterlockedCompareExchange"
            | "InterlockedAdd64"
            | "InterlockedOr64"
            | "InterlockedAnd64"
            | "InterlockedXor64"
            | "InterlockedMin64"
            | "InterlockedMax64"
            | "InterlockedExchange64"
            | "InterlockedCompareStore64"
            | "InterlockedCompareExchange64" => {
                let base_name = name.strip_suffix("64").unwrap_or(name);
                let is_cmp_store = base_name == "InterlockedCompareStore";
                let is_cmp_exch = base_name == "InterlockedCompareExchange";
                let min_args = if is_cmp_store || is_cmp_exch { 3 } else { 2 };
                if args.len() < min_args {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!(
                            "`{name}` expects at least {min_args} argument(s), got {}",
                            args.len()
                        ),
                    ));
                }
                let lv = self.emit_lvalue(&args[0])?;
                let (ptr_id, ty, sc) = match lv {
                    LValue::Ptr { id, ty, sc } => (id, ty, sc),
                    LValue::ImageElem {
                        img_var,
                        elem_ty,
                        coord_id,
                        mask,
                        ..
                    } => {
                        if let Some(ref lanes) = mask {
                            if lanes.len() != 1 || lanes[0] != 0 {
                                return Err(err(
                                    self.source_name,
                                    args[0].span,
                                    "X3025",
                                    format!(
                                        "`{name}` destination swizzle on typed UAV must select `.x`"
                                    ),
                                ));
                            }
                        }
                        let sk = match elem_ty {
                            Ty::Scalar(
                                s @ (ScalarTy::Int
                                | ScalarTy::Uint
                                | ScalarTy::Int64
                                | ScalarTy::Uint64),
                            ) => s,
                            _ => {
                                return Err(err(
                                    self.source_name,
                                    args[0].span,
                                    "X3025",
                                    format!(
                                        "`{name}` on typed UAV requires scalar int, uint, int64_t, or uint64_t element type"
                                    ),
                                ));
                            }
                        };
                        let scalar_ty = Ty::Scalar(sk);
                        let st = self.scalar_spv(sk);
                        let img_ptr_ty = self.spv.t_ptr(SC_IMAGE, st);
                        let c0 = self.spv.const_i32(0);
                        let tp = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_IMAGE_TEXEL_POINTER,
                            &[img_ptr_ty, tp, img_var, coord_id, c0],
                        );
                        (tp, scalar_ty, SC_IMAGE)
                    }
                    _ => {
                        return Err(err(
                            self.source_name,
                            args[0].span,
                            "X3025",
                            "atomic target must be addressable",
                        ))
                    }
                };
                let elem_is_64 =
                    matches!(ty.scalar_kind(), Some(ScalarTy::Int64 | ScalarTy::Uint64));
                if name.ends_with("64") && !elem_is_64 {
                    return Err(err(
                        self.source_name,
                        args[0].span,
                        "X3025",
                        format!("`{name}` requires a 64-bit integer (int64_t or uint64_t) target"),
                    ));
                }
                let is_64 = elem_is_64;
                if is_64 {
                    self.spv.caps.insert(CAP_INT64);
                    self.spv.caps.insert(CAP_INT64_ATOMICS);
                }
                let is_float = ty.scalar_kind() == Some(ScalarTy::Float) && !is_64;
                let (eff_ptr_id, eff_ty, eff_rt) = if is_float {
                    if sc != SC_STORAGE_BUFFER {
                        return Err(err(
                            self.source_name,
                            args[0].span,
                            "X3025",
                            format!("`{name}` on float target requires RWStructuredBuffer element/field"),
                        ));
                    }
                    let u32_ptr = self.emit_struct_buf_word_ptr(&args[0])?.ok_or_else(|| {
                        err(
                            self.source_name,
                            args[0].span,
                            "X3025",
                            format!("`{name}` on float target must address a RWStructuredBuffer element or field"),
                        )
                    })?;
                    (u32_ptr, Ty::Scalar(ScalarTy::Uint), self.spv.t_u32)
                } else {
                    (ptr_id, ty.clone(), self.spv_type(&ty, false)?)
                };
                let rhs = self.emit_expr(&args[1])?;
                let rv = if is_float {
                    let rf = self.coerce_val(rhs, &Ty::Scalar(ScalarTy::Float), args[1].span)?;
                    let ru = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_u32, ru, rf.id]);
                    Val {
                        id: ru,
                        ty: Ty::Scalar(ScalarTy::Uint),
                    }
                } else {
                    self.coerce_val(rhs, &eff_ty, args[1].span)?
                };
                let scope_val = if matches!(sc, SC_WORKGROUP | SC_TASK_PAYLOAD_WORKGROUP_EXT) {
                    SCOPE_WORKGROUP
                } else {
                    SCOPE_DEVICE
                };
                let scope_id = self.spv.const_u32(scope_val);
                let sem_id = self.spv.const_u32(0);
                let is_signed = matches!(
                    eff_ty.scalar_kind(),
                    Some(ScalarTy::Int | ScalarTy::Int64 | ScalarTy::Int16)
                );
                let old = self.spv.alloc();
                if is_cmp_store || is_cmp_exch {
                    let nv_raw = self.emit_expr(&args[2])?;
                    let nv = if is_float {
                        let nf =
                            self.coerce_val(nv_raw, &Ty::Scalar(ScalarTy::Float), args[2].span)?;
                        let nu = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_u32, nu, nf.id]);
                        Val {
                            id: nu,
                            ty: Ty::Scalar(ScalarTy::Uint),
                        }
                    } else {
                        self.coerce_val(nv_raw, &eff_ty, args[2].span)?
                    };
                    push_inst(
                        &mut self.fn_body,
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        &[
                            eff_rt, old, eff_ptr_id, scope_id, sem_id, sem_id, nv.id, rv.id,
                        ],
                    );
                    if is_cmp_exch {
                        if let Some(orig_e) = args.get(3) {
                            let old_val = if is_float {
                                let old_f = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_BITCAST,
                                    &[self.spv.t_f32, old_f, old],
                                );
                                Val { id: old_f, ty }
                            } else {
                                Val { id: old, ty }
                            };
                            let ol = self.emit_lvalue(orig_e)?;
                            self.store_lvalue(&ol, old_val, orig_e.span)?;
                        }
                    }
                } else {
                    let opc = match base_name {
                        "InterlockedAdd" => OP_ATOMIC_I_ADD,
                        "InterlockedOr" => OP_ATOMIC_OR,
                        "InterlockedAnd" => OP_ATOMIC_AND,
                        "InterlockedXor" => OP_ATOMIC_XOR,
                        "InterlockedMin" => {
                            if is_signed {
                                OP_ATOMIC_S_MIN
                            } else {
                                OP_ATOMIC_U_MIN
                            }
                        }
                        "InterlockedMax" => {
                            if is_signed {
                                OP_ATOMIC_S_MAX
                            } else {
                                OP_ATOMIC_U_MAX
                            }
                        }
                        _ => OP_ATOMIC_EXCHANGE,
                    };
                    push_inst(
                        &mut self.fn_body,
                        opc,
                        &[eff_rt, old, eff_ptr_id, scope_id, sem_id, rv.id],
                    );
                    if let Some(orig_e) = args.get(2) {
                        let old_val = if is_float {
                            let old_f = self.spv.alloc();
                            push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_f32, old_f, old]);
                            Val { id: old_f, ty }
                        } else {
                            Val { id: old, ty }
                        };
                        let ol = self.emit_lvalue(orig_e)?;
                        self.store_lvalue(&ol, old_val, orig_e.span)?;
                    }
                }
                Ok(void_val)
            }
            // Common math intrinsics
            "abs" => {
                let x = self.emit_expr(&args[0])?;
                let op = if matches!(
                    x.ty.scalar_kind(),
                    Some(ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double)
                ) {
                    GLSL_F_ABS
                } else {
                    GLSL_S_ABS
                };
                self.emit_glsl(op, x.ty, &[x.id])
            }
            "min" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let s = common_scalar(
                    a.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                    b.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                );
                let n = vec_elem_ty(&a.ty)
                    .map_or(1, |x| x.1)
                    .max(vec_elem_ty(&b.ty).map_or(1, |x| x.1));
                let rt = make_vec_ty(s, n);
                let ac = self.coerce_val(a, &rt, args[0].span)?;
                let bc = self.coerce_val(b, &rt, args[1].span)?;
                let op = match s {
                    ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => GLSL_F_MIN,
                    ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => GLSL_S_MIN,
                    _ => GLSL_U_MIN,
                };
                self.emit_glsl(op, rt, &[ac.id, bc.id])
            }
            "max" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let s = common_scalar(
                    a.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                    b.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                );
                let n = vec_elem_ty(&a.ty)
                    .map_or(1, |x| x.1)
                    .max(vec_elem_ty(&b.ty).map_or(1, |x| x.1));
                let rt = make_vec_ty(s, n);
                let ac = self.coerce_val(a, &rt, args[0].span)?;
                let bc = self.coerce_val(b, &rt, args[1].span)?;
                let op = match s {
                    ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => GLSL_F_MAX,
                    ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => GLSL_S_MAX,
                    _ => GLSL_U_MAX,
                };
                self.emit_glsl(op, rt, &[ac.id, bc.id])
            }
            "clamp" => {
                let x = self.emit_expr(&args[0])?;
                let lo = self.emit_expr(&args[1])?;
                let hi = self.emit_expr(&args[2])?;
                let s = common_scalar(
                    common_scalar(
                        x.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                        lo.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                    ),
                    hi.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                );
                let n = vec_elem_ty(&x.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&lo.ty).map_or(1, |p| p.1))
                    .max(vec_elem_ty(&hi.ty).map_or(1, |p| p.1));
                let rt = make_vec_ty(s, n);
                let xc = self.coerce_val(x, &rt, args[0].span)?;
                let lc = self.coerce_val(lo, &rt, args[1].span)?;
                let hc = self.coerce_val(hi, &rt, args[2].span)?;
                let op = match s {
                    ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double => GLSL_F_CLAMP,
                    ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Int64 => GLSL_S_CLAMP,
                    _ => GLSL_U_CLAMP,
                };
                self.emit_glsl(op, rt, &[xc.id, lc.id, hc.id])
            }
            "saturate" => {
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let rt = make_vec_ty(ScalarTy::Float, n);
                let xc = self.coerce_val(x, &rt, args[0].span)?;
                let lo = self.splat_const_f32(0.0, n)?;
                let hi = self.splat_const_f32(1.0, n)?;
                self.emit_glsl(GLSL_F_CLAMP, rt, &[xc.id, lo, hi])
            }
            "lerp" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let t = self.emit_expr(&args[2])?;
                let n = vec_elem_ty(&a.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&b.ty).map_or(1, |p| p.1));
                let rt = make_vec_ty(ScalarTy::Float, n);
                let ac = self.coerce_val(a, &rt, args[0].span)?;
                let bc = self.coerce_val(b, &rt, args[1].span)?;
                let tc = self.coerce_val(t, &rt, args[2].span)?;
                self.emit_glsl(GLSL_F_MIX, rt, &[ac.id, bc.id, tc.id])
            }
            "smoothstep" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let x = self.emit_expr(&args[2])?;
                let n = vec_elem_ty(&a.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&b.ty).map_or(1, |p| p.1))
                    .max(vec_elem_ty(&x.ty).map_or(1, |p| p.1));
                let rt = make_vec_ty(ScalarTy::Float, n);
                let ac = self.coerce_val(a, &rt, args[0].span)?;
                let bc = self.coerce_val(b, &rt, args[1].span)?;
                let xc = self.coerce_val(x, &rt, args[2].span)?;
                self.emit_glsl(GLSL_SMOOTH_STEP, rt, &[ac.id, bc.id, xc.id])
            }
            "step" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let n = vec_elem_ty(&a.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&b.ty).map_or(1, |p| p.1));
                let rt = make_vec_ty(ScalarTy::Float, n);
                let ac = self.coerce_val(a, &rt, args[0].span)?;
                let bc = self.coerce_val(b, &rt, args[1].span)?;
                self.emit_glsl(GLSL_STEP, rt, &[ac.id, bc.id])
            }
            "dot" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let n = vec_elem_ty(&a.ty).map_or(1, |p| p.1);
                if n == 1 {
                    return self.emit_binary(BinaryOp::Mul, a, b, span);
                }
                let vt = make_vec_ty(ScalarTy::Float, n);
                let ac = self.coerce_val(a, &vt, args[0].span)?;
                let bc = self.coerce_val(b, &vt, args[1].span)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_DOT,
                    &[self.spv.t_f32, id, ac.id, bc.id],
                );
                Ok(Val {
                    id,
                    ty: Ty::Scalar(ScalarTy::Float),
                })
            }
            "cross" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let v3 = Ty::Vec(ScalarTy::Float, 3);
                let ac = self.coerce_val(a, &v3, args[0].span)?;
                let bc = self.coerce_val(b, &v3, args[1].span)?;
                self.emit_glsl(GLSL_CROSS, v3, &[ac.id, bc.id])
            }
            "length" => {
                let a = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&a.ty).map_or(1, |p| p.1);
                let ac = self.coerce_val(a, &make_vec_ty(ScalarTy::Float, n), args[0].span)?;
                self.emit_glsl(GLSL_LENGTH, Ty::Scalar(ScalarTy::Float), &[ac.id])
            }
            "distance" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let n = vec_elem_ty(&a.ty).map_or(1, |p| p.1);
                let vt = make_vec_ty(ScalarTy::Float, n);
                let ac = self.coerce_val(a, &vt, args[0].span)?;
                let bc = self.coerce_val(b, &vt, args[1].span)?;
                self.emit_glsl(GLSL_DISTANCE, Ty::Scalar(ScalarTy::Float), &[ac.id, bc.id])
            }
            "normalize" => {
                let a = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&a.ty).map_or(1, |p| p.1);
                let vt = make_vec_ty(ScalarTy::Float, n);
                let ac = self.coerce_val(a, &vt, args[0].span)?;
                self.emit_glsl(GLSL_NORMALIZE, vt, &[ac.id])
            }
            "reflect" => {
                let i = self.emit_expr(&args[0])?;
                let nrm = self.emit_expr(&args[1])?;
                let n = vec_elem_ty(&i.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&nrm.ty).map_or(1, |p| p.1));
                let vt = make_vec_ty(ScalarTy::Float, n);
                let ic = self.coerce_val(i, &vt, args[0].span)?;
                let nc = self.coerce_val(nrm, &vt, args[1].span)?;
                self.emit_glsl(GLSL_REFLECT, vt, &[ic.id, nc.id])
            }
            "refract" => {
                let i = self.emit_expr(&args[0])?;
                let nrm = self.emit_expr(&args[1])?;
                let eta = self.emit_expr(&args[2])?;
                let n = vec_elem_ty(&i.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&nrm.ty).map_or(1, |p| p.1));
                let vt = make_vec_ty(ScalarTy::Float, n);
                let ic = self.coerce_val(i, &vt, args[0].span)?;
                let nc = self.coerce_val(nrm, &vt, args[1].span)?;
                let ec = self.coerce_val(eta, &Ty::Scalar(ScalarTy::Float), args[2].span)?;
                self.emit_glsl(GLSL_REFRACT, vt, &[ic.id, nc.id, ec.id])
            }
            "rcp" => {
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let s = if x.ty.scalar_kind() == Some(ScalarTy::Double) {
                    ScalarTy::Double
                } else {
                    ScalarTy::Float
                };
                let rt = make_vec_ty(s, n);
                let xc = self.coerce_val(x, &rt, args[0].span)?;
                let one_id = if s == ScalarTy::Double {
                    self.splat_const_f64(1.0, n)?
                } else {
                    self.splat_const_f32(1.0, n)?
                };
                let one = Val { id: one_id, ty: rt };
                self.emit_binary(BinaryOp::Div, one, xc, span)
            }
            "clip" => Err(err(
                self.source_name,
                span,
                "X3020",
                "clip() is only valid in pixel shaders",
            )),
            "mad" | "fma" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let c = self.emit_expr(&args[2])?;
                let s = common_scalar(
                    common_scalar(
                        a.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                        b.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                    ),
                    c.ty.scalar_kind().unwrap_or(ScalarTy::Float),
                );
                let n = vec_elem_ty(&a.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&b.ty).map_or(1, |p| p.1))
                    .max(vec_elem_ty(&c.ty).map_or(1, |p| p.1));
                if name == "mad"
                    && matches!(
                        s,
                        ScalarTy::Int16 | ScalarTy::Int | ScalarTy::Uint16 | ScalarTy::Uint
                    )
                {
                    let rt = make_vec_ty(s, n);
                    let ac = self.coerce_val(a, &rt, args[0].span)?;
                    let bc = self.coerce_val(b, &rt, args[1].span)?;
                    let cc = self.coerce_val(c, &rt, args[2].span)?;
                    let spv_ty = self.spv_type(&rt, false)?;
                    let prod = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_I_MUL, &[spv_ty, prod, ac.id, bc.id]);
                    let sum = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_I_ADD, &[spv_ty, sum, prod, cc.id]);
                    return Ok(Val { id: sum, ty: rt });
                }
                let fsk = if s == ScalarTy::Double {
                    ScalarTy::Double
                } else {
                    ScalarTy::Float
                };
                let rt = make_vec_ty(fsk, n);
                let ac = self.coerce_val(a, &rt, args[0].span)?;
                let bc = self.coerce_val(b, &rt, args[1].span)?;
                let cc = self.coerce_val(c, &rt, args[2].span)?;
                self.emit_glsl(GLSL_FMA, rt, &[ac.id, bc.id, cc.id])
            }
            "sincos" => {
                if args.len() != 3 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`sincos` expects 3 arguments (x, out s, out c)",
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let rt = make_vec_ty(ScalarTy::Float, n);
                let xc = self.coerce_val(x, &rt, args[0].span)?;
                let s_val = self.emit_glsl(GLSL_SIN, rt.clone(), &[xc.id])?;
                let c_val = self.emit_glsl(GLSL_COS, rt, &[xc.id])?;
                let s_lv = self.emit_lvalue(&args[1])?;
                self.store_lvalue(&s_lv, s_val, args[1].span)?;
                let c_lv = self.emit_lvalue(&args[2])?;
                self.store_lvalue(&c_lv, c_val, args[2].span)?;
                Ok(void_val)
            }
            "fmod" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`fmod` expects 2 arguments (x, y)",
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let y = self.emit_expr(&args[1])?;
                let fsk = if x.ty.scalar_kind() == Some(ScalarTy::Double)
                    || y.ty.scalar_kind() == Some(ScalarTy::Double)
                {
                    ScalarTy::Double
                } else {
                    ScalarTy::Float
                };
                if let (
                    Ty::Mat {
                        rows: r1, cols: c1, ..
                    },
                    Ty::Mat {
                        rows: r2, cols: c2, ..
                    },
                ) = (&x.ty, &y.ty)
                {
                    if r1 != r2 || c1 != c2 {
                        return Err(err(
                            self.source_name,
                            span,
                            "X3017",
                            format!(
                                "incompatible matrix dimensions for fmod: {r1}x{c1} and {r2}x{c2}"
                            ),
                        ));
                    }
                    let mt = Ty::Mat {
                        elem: fsk,
                        rows: *r1,
                        cols: *c1,
                        row_major: false,
                    };
                    let xc = self.coerce_val(x, &mt, args[0].span)?;
                    let yc = self.coerce_val(y, &mt, args[1].span)?;
                    return self.emit_binary(BinaryOp::Rem, xc, yc, span);
                }
                let n = vec_elem_ty(&x.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&y.ty).map_or(1, |p| p.1));
                let rt = make_vec_ty(fsk, n);
                let xc = self.coerce_val(x, &rt, args[0].span)?;
                let yc = self.coerce_val(y, &rt, args[1].span)?;
                self.emit_binary(BinaryOp::Rem, xc, yc, span)
            }
            "modf" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`modf` expects 2 arguments (x, out ip)",
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let fsk = if x.ty.scalar_kind() == Some(ScalarTy::Double) {
                    ScalarTy::Double
                } else {
                    ScalarTy::Float
                };
                let rt = make_vec_ty(fsk, n);
                let xc = self.coerce_val(x, &rt, args[0].span)?;
                let ip = self.emit_glsl(GLSL_TRUNC, rt.clone(), &[xc.id])?;
                let ip_lv = self.emit_lvalue(&args[1])?;
                self.store_lvalue(&ip_lv, ip.clone(), args[1].span)?;
                self.emit_binary(BinaryOp::Sub, xc, ip, span)
            }
            "frexp" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`frexp` expects 2 arguments (x, out exp)",
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let fsk = if x.ty.scalar_kind() == Some(ScalarTy::Double) {
                    ScalarTy::Double
                } else {
                    ScalarTy::Float
                };
                let ft = make_vec_ty(fsk, n);
                let it = make_vec_ty(ScalarTy::Int, n);
                let xc = self.coerce_val(x, &ft, args[0].span)?;
                let f_spv = self.spv_type(&ft, false)?;
                let i_spv = self.spv_type(&it, false)?;
                let st_ty = self.spv.alloc();
                push_inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_STRUCT,
                    &[st_ty, f_spv, i_spv],
                );
                let res = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_EXT_INST,
                    &[st_ty, res, self.spv.ext_glsl, GLSL_FREXP_STRUCT, xc.id],
                );
                let sig = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_EXTRACT,
                    &[f_spv, sig, res, 0],
                );
                let exp_i = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_EXTRACT,
                    &[i_spv, exp_i, res, 1],
                );
                let exp_lv = self.emit_lvalue(&args[1])?;
                self.store_lvalue(&exp_lv, Val { id: exp_i, ty: it }, args[1].span)?;
                Ok(Val { id: sig, ty: ft })
            }
            "ldexp" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`ldexp` expects 2 arguments (x, exp)",
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let e = self.emit_expr(&args[1])?;
                let n = vec_elem_ty(&x.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&e.ty).map_or(1, |p| p.1));
                let fsk = if x.ty.scalar_kind() == Some(ScalarTy::Double) {
                    ScalarTy::Double
                } else {
                    ScalarTy::Float
                };
                let ft = make_vec_ty(fsk, n);
                let it = make_vec_ty(ScalarTy::Int, n);
                let xc = self.coerce_val(x, &ft, args[0].span)?;
                let ec = self.coerce_val(e, &it, args[1].span)?;
                self.emit_glsl(GLSL_LDEXP, ft, &[xc.id, ec.id])
            }
            "sqrt" | "rsqrt" | "radians" | "degrees" | "sin" | "cos" | "tan" | "asin" | "acos"
            | "atan" | "sinh" | "cosh" | "tanh" | "exp" | "exp2" | "log" | "log2" | "floor"
            | "ceil" | "round" | "trunc" | "frac" | "sign" => {
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let preserve_f64 = x.ty.scalar_kind() == Some(ScalarTy::Double)
                    && matches!(
                        name,
                        "sqrt" | "rsqrt" | "floor" | "ceil" | "round" | "trunc" | "frac" | "sign"
                    );
                let fsk = if preserve_f64 {
                    ScalarTy::Double
                } else {
                    ScalarTy::Float
                };
                let rt = make_vec_ty(fsk, n);
                let xc = self.coerce_val(x, &rt, args[0].span)?;
                let op = match name {
                    "sqrt" => GLSL_SQRT,
                    "rsqrt" => GLSL_INVERSE_SQRT,
                    "radians" => GLSL_RADIANS,
                    "degrees" => GLSL_DEGREES,
                    "sin" => GLSL_SIN,
                    "cos" => GLSL_COS,
                    "tan" => GLSL_TAN,
                    "asin" => GLSL_ASIN,
                    "acos" => GLSL_ACOS,
                    "atan" => GLSL_ATAN,
                    "sinh" => GLSL_SINH,
                    "cosh" => GLSL_COSH,
                    "tanh" => GLSL_TANH,
                    "exp" => GLSL_EXP,
                    "exp2" => GLSL_EXP2,
                    "log" => GLSL_LOG,
                    "log2" => GLSL_LOG2,
                    "floor" => GLSL_FLOOR,
                    "ceil" => GLSL_CEIL,
                    "round" => GLSL_ROUND_EVEN,
                    "trunc" => GLSL_TRUNC,
                    "frac" => GLSL_FRACT,
                    "sign" => {
                        if !args.is_empty() && xc.ty.scalar_kind() == Some(ScalarTy::Int) {
                            GLSL_S_SIGN
                        } else {
                            GLSL_F_SIGN
                        }
                    }
                    _ => unreachable!(),
                };
                self.emit_glsl(op, rt, &[xc.id])
            }
            "atan2" | "pow" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                let n = vec_elem_ty(&a.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&b.ty).map_or(1, |p| p.1));
                let rt = make_vec_ty(ScalarTy::Float, n);
                let ac = self.coerce_val(a, &rt, args[0].span)?;
                let bc = self.coerce_val(b, &rt, args[1].span)?;
                let op = if name == "pow" { GLSL_POW } else { GLSL_ATAN2 };
                self.emit_glsl(op, rt, &[ac.id, bc.id])
            }
            "any" | "all" => {
                let x = self.emit_expr(&args[0])?;
                let xb = self.coerce_scalar(x, ScalarTy::Bool)?;
                if matches!(xb.ty, Ty::Scalar(ScalarTy::Bool)) {
                    return Ok(xb);
                }
                let id = self.spv.alloc();
                let opc = if name == "any" { OP_ANY } else { OP_ALL };
                push_inst(&mut self.fn_body, opc, &[self.spv.t_bool, id, xb.id]);
                Ok(Val {
                    id,
                    ty: Ty::Scalar(ScalarTy::Bool),
                })
            }
            "isnan" | "isinf" | "isfinite" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                let raw = self.emit_expr(&args[0])?;
                let (float_ty, out_ty) = match &raw.ty {
                    Ty::Scalar(ScalarTy::Double) => {
                        (Ty::Scalar(ScalarTy::Double), Ty::Scalar(ScalarTy::Bool))
                    }
                    Ty::Vec(ScalarTy::Double, n) => {
                        (Ty::Vec(ScalarTy::Double, *n), Ty::Vec(ScalarTy::Bool, *n))
                    }
                    Ty::Scalar(_) => (Ty::Scalar(ScalarTy::Float), Ty::Scalar(ScalarTy::Bool)),
                    Ty::Vec(_, n) => (Ty::Vec(ScalarTy::Float, *n), Ty::Vec(ScalarTy::Bool, *n)),
                    _ => {
                        return Err(err(
                            self.source_name,
                            args[0].span,
                            "X3017",
                            format!("`{name}` expects float scalar or vector"),
                        ));
                    }
                };
                let fv = self.coerce_val(raw, &float_ty, args[0].span)?;
                let bool_spv = self.spv_type(&out_ty, false)?;
                let id = match name {
                    "isnan" => {
                        let out = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_IS_NAN, &[bool_spv, out, fv.id]);
                        out
                    }
                    "isinf" => {
                        let out = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_IS_INF, &[bool_spv, out, fv.id]);
                        out
                    }
                    _ => {
                        let nan_id = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_IS_NAN, &[bool_spv, nan_id, fv.id]);
                        let inf_id = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_IS_INF, &[bool_spv, inf_id, fv.id]);
                        let non_fin = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_LOGICAL_OR,
                            &[bool_spv, non_fin, nan_id, inf_id],
                        );
                        let fin = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_LOGICAL_NOT, &[bool_spv, fin, non_fin]);
                        fin
                    }
                };
                Ok(Val { id, ty: out_ty })
            }
            "select" => {
                let c = self.emit_expr(&args[0])?;
                let t = self.emit_expr(&args[1])?;
                let f = self.emit_expr(&args[2])?;
                let cb = self.coerce_scalar(c, ScalarTy::Bool)?;
                let ft = self.coerce_val(f, &t.ty, args[2].span)?;
                let spv_ty = self.spv_type(&t.ty, false)?;
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[spv_ty, id, cb.id, t.id, ft.id],
                );
                Ok(Val { id, ty: t.ty })
            }
            "asfloat" | "asuint" | "asint" => {
                if name == "asuint" && args.len() == 3 {
                    let x = self.emit_expr(&args[0])?;
                    if x.ty != Ty::Scalar(ScalarTy::Double) {
                        return Err(err(
                            self.source_name,
                            args[0].span,
                            "X3017",
                            "3-argument `asuint(value, out lowbits, out highbits)` requires `double`",
                        ));
                    }
                    // Bitcast f64 -> v2u32 directly so Float64 is gated independently of Int64.
                    let v2u_spv = self.spv.t_vec(self.spv.t_u32, 2);
                    let v2 = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITCAST, &[v2u_spv, v2, x.id]);
                    let lo = self.spv.alloc();
                    let hi = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.spv.t_u32, lo, v2, 0],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.spv.t_u32, hi, v2, 1],
                    );
                    let lo_lv = self.emit_lvalue(&args[1])?;
                    self.store_lvalue(
                        &lo_lv,
                        Val {
                            id: lo,
                            ty: Ty::Scalar(ScalarTy::Uint),
                        },
                        args[1].span,
                    )?;
                    let hi_lv = self.emit_lvalue(&args[2])?;
                    self.store_lvalue(
                        &hi_lv,
                        Val {
                            id: hi,
                            ty: Ty::Scalar(ScalarTy::Uint),
                        },
                        args[2].span,
                    )?;
                    return Ok(void_val);
                }
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let Some(sk) = x.ty.scalar_kind() else {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("cannot 1-argument bitcast type `{:?}` with `{name}`", x.ty),
                    ));
                };
                if sk == ScalarTy::Double {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "cannot 1-argument bitcast `double`; use `asuint(d, out lo, out hi)`",
                    ));
                }
                if matches!(x.ty, Ty::Mat { .. }) {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("cannot bitcast matrix type `{:?}` with `{name}`", x.ty),
                    ));
                }
                if !matches!(sk, ScalarTy::Float | ScalarTy::Int | ScalarTy::Uint) {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!(
                            "cannot 1-argument bitcast non-32-bit type `{:?}` with `{name}`",
                            x.ty
                        ),
                    ));
                }
                let target_s = match name {
                    "asfloat" => ScalarTy::Float,
                    "asuint" => ScalarTy::Uint,
                    _ => ScalarTy::Int,
                };
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let rt = make_vec_ty(target_s, n);
                if x.ty == rt {
                    return Ok(x);
                }
                let rspv = self.spv_type(&rt, false)?;
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_BITCAST, &[rspv, id, x.id]);
                Ok(Val { id, ty: rt })
            }
            "asdouble" => {
                if args.len() != 2 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3014",
                        "`asdouble(lowbits, highbits)` expects 2 arguments",
                    ));
                }
                let lo_raw = self.emit_expr(&args[0])?;
                let hi_raw = self.emit_expr(&args[1])?;
                if lo_raw.ty.scalar_kind() == Some(ScalarTy::Double)
                    || hi_raw.ty.scalar_kind() == Some(ScalarTy::Double)
                {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        "`asdouble(lowbits, highbits)` expects 32-bit scalar operands",
                    ));
                }
                let lo = self.coerce_val(lo_raw, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                let hi = self.coerce_val(hi_raw, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
                let v2u_spv = self.spv.t_vec(self.spv.t_u32, 2);
                let v2 = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[v2u_spv, v2, lo.id, hi.id],
                );
                let f64_spv = self.spv.ensure_f64();
                let id = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_BITCAST, &[f64_spv, id, v2]);
                Ok(Val {
                    id,
                    ty: Ty::Scalar(ScalarTy::Double),
                })
            }
            "unpack_s8s32" | "unpack_s8s16" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                let x_raw = self.emit_expr(&args[0])?;
                let x = self.coerce_val(x_raw, &Ty::Scalar(ScalarTy::Int), args[0].span)?;
                let c24 = self.spv.const_u32(24);
                let mut lanes = [0u32; 4];
                for lane in 0u32..4u32 {
                    let left = (3 - lane) * 8;
                    let shl = if left == 0 {
                        x.id
                    } else {
                        let cl = self.spv.const_u32(left);
                        let t = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_SHIFT_LEFT_LOGICAL,
                            &[self.spv.t_i32, t, x.id, cl],
                        );
                        t
                    };
                    let val = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_SHIFT_RIGHT_ARITHMETIC,
                        &[self.spv.t_i32, val, shl, c24],
                    );
                    lanes[lane as usize] = val;
                }
                let v4i = self.spv.t_vec(self.spv.t_i32, 4);
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[v4i, id, lanes[0], lanes[1], lanes[2], lanes[3]],
                );
                Ok(Val {
                    id,
                    ty: Ty::Vec(ScalarTy::Int, 4),
                })
            }
            "unpack_u8u32" | "unpack_u8u16" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                let x_raw = self.emit_expr(&args[0])?;
                let x = self.coerce_val(x_raw, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                let c_ff = self.spv.const_u32(0xFF);
                let mut lanes = [0u32; 4];
                for lane in 0u32..4u32 {
                    let shift = lane * 8;
                    let shr = if shift == 0 {
                        x.id
                    } else {
                        let cs = self.spv.const_u32(shift);
                        let t = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_SHIFT_RIGHT_LOGICAL,
                            &[self.spv.t_u32, t, x.id, cs],
                        );
                        t
                    };
                    let val = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.spv.t_u32, val, shr, c_ff],
                    );
                    lanes[lane as usize] = val;
                }
                let v4u = self.spv.t_vec(self.spv.t_u32, 4);
                let id = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[v4u, id, lanes[0], lanes[1], lanes[2], lanes[3]],
                );
                Ok(Val {
                    id,
                    ty: Ty::Vec(ScalarTy::Uint, 4),
                })
            }
            "pack_s8" | "pack_u8" | "pack_clamp_s8" | "pack_clamp_u8" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                let v_raw = self.emit_expr(&args[0])?;
                let v = self.coerce_val(v_raw, &Ty::Vec(ScalarTy::Int, 4), args[0].span)?;
                let c_ff = self.spv.const_u32(0xFF);
                let mut acc = self.spv.const_u32(0);
                for lane in 0u32..4u32 {
                    let elem_i = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.spv.t_i32, elem_i, v.id, lane],
                    );
                    let byte_u = match name {
                        "pack_clamp_s8" => {
                            let lo = self.spv.const_i32(-128);
                            let hi = self.spv.const_i32(127);
                            let cl = self
                                .emit_glsl(
                                    GLSL_S_CLAMP,
                                    Ty::Scalar(ScalarTy::Int),
                                    &[elem_i, lo, hi],
                                )?
                                .id;
                            let u = self.spv.alloc();
                            push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_u32, u, cl]);
                            let m = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_BITWISE_AND,
                                &[self.spv.t_u32, m, u, c_ff],
                            );
                            m
                        }
                        "pack_clamp_u8" => {
                            let lo = self.spv.const_i32(0);
                            let hi = self.spv.const_i32(255);
                            let cl = self
                                .emit_glsl(
                                    GLSL_S_CLAMP,
                                    Ty::Scalar(ScalarTy::Int),
                                    &[elem_i, lo, hi],
                                )?
                                .id;
                            let u = self.spv.alloc();
                            push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_u32, u, cl]);
                            u
                        }
                        _ => {
                            let u = self.spv.alloc();
                            push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_u32, u, elem_i]);
                            let m = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_BITWISE_AND,
                                &[self.spv.t_u32, m, u, c_ff],
                            );
                            m
                        }
                    };
                    let shifted = if lane == 0 {
                        byte_u
                    } else {
                        let sh = self.spv.const_u32(lane * 8);
                        let s = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_SHIFT_LEFT_LOGICAL,
                            &[self.spv.t_u32, s, byte_u, sh],
                        );
                        s
                    };
                    acc = if lane == 0 {
                        shifted
                    } else {
                        let o = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_BITWISE_OR,
                            &[self.spv.t_u32, o, acc, shifted],
                        );
                        o
                    };
                }
                Ok(Val {
                    id: acc,
                    ty: Ty::Scalar(ScalarTy::Uint),
                })
            }
            "countbits" | "reversebits" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let rt = make_vec_ty(ScalarTy::Uint, n);
                let xc = self.coerce_val(x, &rt, args[0].span)?;
                let spv_ty = self.spv_type(&rt, false)?;
                let id = self.spv.alloc();
                let opc = if name == "countbits" {
                    OP_BIT_COUNT
                } else {
                    OP_BIT_REVERSE
                };
                push_inst(&mut self.fn_body, opc, &[spv_ty, id, xc.id]);
                Ok(Val { id, ty: rt })
            }
            "firstbitlow" | "firstbithigh" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 1 argument"),
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let is_i = x.ty.scalar_kind() == Some(ScalarTy::Int);
                let op_ty = make_vec_ty(if is_i { ScalarTy::Int } else { ScalarTy::Uint }, n);
                let out_ty = make_vec_ty(ScalarTy::Uint, n);
                let xc = self.coerce_val(x, &op_ty, args[0].span)?;
                let op = if name == "firstbitlow" {
                    GLSL_FIND_I_LSB
                } else if is_i {
                    GLSL_FIND_S_MSB
                } else {
                    GLSL_FIND_U_MSB
                };
                let raw = self.emit_glsl(op, op_ty, &[xc.id])?;
                if is_i {
                    let out_spv = self.spv_type(&out_ty, false)?;
                    let bc = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITCAST, &[out_spv, bc, raw.id]);
                    Ok(Val { id: bc, ty: out_ty })
                } else {
                    Ok(raw)
                }
            }
            "bfi" => {
                if args.len() != 4 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`bfi` expects 4 arguments (width, offset, insert, base)",
                    ));
                }
                let w_raw = self.emit_expr(&args[0])?;
                let o_raw = self.emit_expr(&args[1])?;
                let ins_raw = self.emit_expr(&args[2])?;
                let base_raw = self.emit_expr(&args[3])?;
                let n = vec_elem_ty(&w_raw.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&o_raw.ty).map_or(1, |p| p.1))
                    .max(vec_elem_ty(&ins_raw.ty).map_or(1, |p| p.1))
                    .max(vec_elem_ty(&base_raw.ty).map_or(1, |p| p.1));
                let rt = make_vec_ty(ScalarTy::Uint, n);
                let w = self.coerce_val(w_raw, &rt, args[0].span)?;
                let o = self.coerce_val(o_raw, &rt, args[1].span)?;
                let ins_v = self.coerce_val(ins_raw, &rt, args[2].span)?;
                let base_v = self.coerce_val(base_raw, &rt, args[3].span)?;
                // SPIR-V requires scalar Offset and Count operands for OpBitFieldInsert.
                let u_scalar_ty = Ty::Scalar(ScalarTy::Uint);
                let u_spv = self.spv.t_u32;
                let bool_spv = self.spv.t_bool;
                let c0 = self.spv.const_u32(0);
                let c31 = self.spv.const_u32(0x1F);
                let c32 = self.spv.const_u32(32);
                let mut lane_outs = Vec::with_capacity(usize::from(n));
                for i in 0..u32::from(n) {
                    let (wi, oi, ins_i, base_i) = if n == 1 {
                        (w.id, o.id, ins_v.id, base_v.id)
                    } else {
                        let e_w = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[u_spv, e_w, w.id, i],
                        );
                        let e_o = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[u_spv, e_o, o.id, i],
                        );
                        let e_ins = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[u_spv, e_ins, ins_v.id, i],
                        );
                        let e_base = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[u_spv, e_base, base_v.id, i],
                        );
                        (e_w, e_o, e_ins, e_base)
                    };
                    let wm = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITWISE_AND, &[u_spv, wm, wi, c31]);
                    let om = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITWISE_AND, &[u_spv, om, oi, c31]);
                    let max_c = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_I_SUB, &[u_spv, max_c, c32, om]);
                    let cm = self.emit_glsl(GLSL_U_MIN, u_scalar_ty.clone(), &[wm, max_c])?;
                    let res = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_BIT_FIELD_INSERT,
                        &[u_spv, res, base_i, ins_i, om, cm.id],
                    );
                    let is_zero = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_I_EQUAL, &[bool_spv, is_zero, wm, c0]);
                    let out_i = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_SELECT,
                        &[u_spv, out_i, is_zero, base_i, res],
                    );
                    lane_outs.push(out_i);
                }
                if n == 1 {
                    Ok(Val {
                        id: lane_outs[0],
                        ty: rt,
                    })
                } else {
                    let spv_ty = self.spv_type(&rt, false)?;
                    let out = self.spv.alloc();
                    let mut ops = Vec::with_capacity(lane_outs.len() + 2);
                    ops.push(spv_ty);
                    ops.push(out);
                    ops.extend(lane_outs);
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                    Ok(Val { id: out, ty: rt })
                }
            }
            "ibfe" | "ubfe" => {
                if args.len() != 3 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        format!("`{name}` expects 3 arguments (width, offset, base)"),
                    ));
                }
                let w_raw = self.emit_expr(&args[0])?;
                let o_raw = self.emit_expr(&args[1])?;
                let base_raw = self.emit_expr(&args[2])?;
                let n = vec_elem_ty(&w_raw.ty)
                    .map_or(1, |p| p.1)
                    .max(vec_elem_ty(&o_raw.ty).map_or(1, |p| p.1))
                    .max(vec_elem_ty(&base_raw.ty).map_or(1, |p| p.1));
                let signed = name == "ibfe";
                let ut = make_vec_ty(ScalarTy::Uint, n);
                let rt = make_vec_ty(
                    if signed {
                        ScalarTy::Int
                    } else {
                        ScalarTy::Uint
                    },
                    n,
                );
                let w = self.coerce_val(w_raw, &ut, args[0].span)?;
                let o = self.coerce_val(o_raw, &ut, args[1].span)?;
                let base_v = self.coerce_val(base_raw, &rt, args[2].span)?;
                // SPIR-V requires scalar Offset and Count operands for OpBitField{S,U}Extract.
                let u_scalar_ty = Ty::Scalar(ScalarTy::Uint);
                let u_spv = self.spv.t_u32;
                let r_scalar_spv = if signed {
                    self.spv.t_i32
                } else {
                    self.spv.t_u32
                };
                let bool_spv = self.spv.t_bool;
                let c0_u = self.spv.const_u32(0);
                let c0_r = if signed { self.spv.const_i32(0) } else { c0_u };
                let c31 = self.spv.const_u32(0x1F);
                let c32 = self.spv.const_u32(32);
                let spv_op = if signed {
                    OP_BIT_FIELD_S_EXTRACT
                } else {
                    OP_BIT_FIELD_U_EXTRACT
                };
                let mut lane_outs = Vec::with_capacity(usize::from(n));
                for i in 0..u32::from(n) {
                    let (wi, oi, base_i) = if n == 1 {
                        (w.id, o.id, base_v.id)
                    } else {
                        let e_w = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[u_spv, e_w, w.id, i],
                        );
                        let e_o = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[u_spv, e_o, o.id, i],
                        );
                        let e_base = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[r_scalar_spv, e_base, base_v.id, i],
                        );
                        (e_w, e_o, e_base)
                    };
                    let wm = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITWISE_AND, &[u_spv, wm, wi, c31]);
                    let om = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_BITWISE_AND, &[u_spv, om, oi, c31]);
                    let max_c = self.spv.alloc();
                    push_inst(&mut self.fn_body, OP_I_SUB, &[u_spv, max_c, c32, om]);
                    let cm = self.emit_glsl(GLSL_U_MIN, u_scalar_ty.clone(), &[wm, max_c])?;
                    let ext = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        spv_op,
                        &[r_scalar_spv, ext, base_i, om, cm.id],
                    );
                    let is_zero = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_I_EQUAL,
                        &[bool_spv, is_zero, wm, c0_u],
                    );
                    let out_i = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_SELECT,
                        &[r_scalar_spv, out_i, is_zero, c0_r, ext],
                    );
                    lane_outs.push(out_i);
                }
                if n == 1 {
                    Ok(Val {
                        id: lane_outs[0],
                        ty: rt,
                    })
                } else {
                    let r_spv = self.spv_type(&rt, false)?;
                    let out = self.spv.alloc();
                    let mut ops = Vec::with_capacity(lane_outs.len() + 2);
                    ops.push(r_spv);
                    ops.push(out);
                    ops.extend(lane_outs);
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                    Ok(Val { id: out, ty: rt })
                }
            }
            "f16tof32" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`f16tof32` expects 1 argument",
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let ut = make_vec_ty(ScalarTy::Uint, n);
                let ft = make_vec_ty(ScalarTy::Float, n);
                let xu = self.coerce_val(x, &ut, args[0].span)?;
                if n == 1 {
                    let v2 = self.emit_glsl(
                        GLSL_UNPACK_HALF2X16,
                        Ty::Vec(ScalarTy::Float, 2),
                        &[xu.id],
                    )?;
                    let id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.spv.t_f32, id, v2.id, 0],
                    );
                    Ok(Val { id, ty: ft })
                } else {
                    let mut elems = Vec::with_capacity(n as usize);
                    for i in 0..u32::from(n) {
                        let lane = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[self.spv.t_u32, lane, xu.id, i],
                        );
                        let v2 = self.emit_glsl(
                            GLSL_UNPACK_HALF2X16,
                            Ty::Vec(ScalarTy::Float, 2),
                            &[lane],
                        )?;
                        let f = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[self.spv.t_f32, f, v2.id, 0],
                        );
                        elems.push(f);
                    }
                    let f_spv = self.spv_type(&ft, false)?;
                    let id = self.spv.alloc();
                    let mut ops = vec![f_spv, id];
                    ops.extend_from_slice(&elems);
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                    Ok(Val { id, ty: ft })
                }
            }
            "NonUniformResourceIndex" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`NonUniformResourceIndex` expects 1 argument",
                    ));
                }
                let v = self.emit_expr(&args[0])?;
                match v.ty {
                    Ty::Scalar(ScalarTy::Int | ScalarTy::Uint) => Ok(v),
                    _ => self.coerce_val(v, &Ty::Scalar(ScalarTy::Uint), args[0].span),
                }
            }
            "f32tof16" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "`f32tof16` expects 1 argument",
                    ));
                }
                let x = self.emit_expr(&args[0])?;
                let n = vec_elem_ty(&x.ty).map_or(1, |p| p.1);
                let ft = make_vec_ty(ScalarTy::Float, n);
                let ut = make_vec_ty(ScalarTy::Uint, n);
                let xf = self.coerce_val(x, &ft, args[0].span)?;
                let z = self.spv.const_f32(0.0);
                let c_lo16 = self.spv.const_u32(0xFFFF);
                let v2_spv = self.spv.t_vec(self.spv.t_f32, 2);
                if n == 1 {
                    let v2 = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[v2_spv, v2, xf.id, z],
                    );
                    let packed = self.emit_glsl(GLSL_PACK_HALF2X16, ut.clone(), &[v2])?;
                    let masked = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.spv.t_u32, masked, packed.id, c_lo16],
                    );
                    Ok(Val { id: masked, ty: ut })
                } else {
                    let mut elems = Vec::with_capacity(n as usize);
                    for i in 0..u32::from(n) {
                        let lane = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[self.spv.t_f32, lane, xf.id, i],
                        );
                        let v2 = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[v2_spv, v2, lane, z],
                        );
                        let packed =
                            self.emit_glsl(GLSL_PACK_HALF2X16, Ty::Scalar(ScalarTy::Uint), &[v2])?;
                        let masked = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_BITWISE_AND,
                            &[self.spv.t_u32, masked, packed.id, c_lo16],
                        );
                        elems.push(masked);
                    }
                    let u_spv = self.spv_type(&ut, false)?;
                    let id = self.spv.alloc();
                    let mut ops = vec![u_spv, id];
                    ops.extend_from_slice(&elems);
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                    Ok(Val { id, ty: ut })
                }
            }
            "mul" => {
                let a = self.emit_expr(&args[0])?;
                let b = self.emit_expr(&args[1])?;
                self.emit_binary(BinaryOp::Mul, a, b, span)
            }
            "transpose" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "transpose expects 1 argument",
                    ));
                }
                let m = self.emit_expr(&args[0])?;
                match m.ty {
                    Ty::Mat {
                        elem, rows, cols, ..
                    } => {
                        let out_ty = Ty::Mat {
                            elem,
                            rows: cols,
                            cols: rows,
                            row_major: false,
                        };
                        let out_spv = self.spv_type(&out_ty, false)?;
                        if matches!(elem, ScalarTy::Float | ScalarTy::Float16 | ScalarTy::Double) {
                            let id = self.spv.alloc();
                            push_inst(&mut self.fn_body, OP_TRANSPOSE, &[out_spv, id, m.id]);
                            Ok(Val { id, ty: out_ty })
                        } else {
                            // Build transposed integer/bool matrix explicitly from extracted entries.
                            let src_col_spv = self.spv_type(&Ty::Vec(elem, rows), false)?;
                            let dst_col_spv = self.spv_type(&Ty::Vec(elem, cols), false)?;
                            let elem_spv = self.scalar_spv(elem);
                            let mut entries =
                                vec![vec![0u32; usize::from(rows)]; usize::from(cols)];
                            for (c, col_entries) in entries.iter_mut().enumerate() {
                                let col_id = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[src_col_spv, col_id, m.id, c as u32],
                                );
                                for (r, slot) in col_entries.iter_mut().enumerate() {
                                    let e_id = self.spv.alloc();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[elem_spv, e_id, col_id, r as u32],
                                    );
                                    *slot = e_id;
                                }
                            }
                            let mut out_cols = Vec::with_capacity(usize::from(rows));
                            for r in 0..usize::from(rows) {
                                let col_id = self.spv.alloc();
                                let mut col_ops = vec![dst_col_spv, col_id];
                                for col_entries in &entries {
                                    col_ops.push(col_entries[r]);
                                }
                                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &col_ops);
                                out_cols.push(col_id);
                            }
                            let mat_id = self.spv.alloc();
                            let mut mat_ops = vec![out_spv, mat_id];
                            mat_ops.extend_from_slice(&out_cols);
                            push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &mat_ops);
                            Ok(Val {
                                id: mat_id,
                                ty: out_ty,
                            })
                        }
                    }
                    _ => Ok(m),
                }
            }
            "determinant" => {
                if args.len() != 1 {
                    return Err(err(
                        self.source_name,
                        span,
                        "X3013",
                        "determinant expects 1 argument",
                    ));
                }
                let m = self.emit_expr(&args[0])?;
                match m.ty {
                    Ty::Scalar(_) => self.coerce_val(m, &Ty::Scalar(ScalarTy::Float), span),
                    Ty::Mat {
                        elem, rows, cols, ..
                    } if rows == cols => {
                        let det_elem = if matches!(
                            elem,
                            ScalarTy::Float | ScalarTy::Float16 | ScalarTy::Double
                        ) {
                            elem
                        } else {
                            ScalarTy::Float
                        };
                        let fm = if det_elem == elem {
                            m
                        } else {
                            let fm_ty = Ty::Mat {
                                elem: det_elem,
                                rows,
                                cols,
                                row_major: false,
                            };
                            self.coerce_val(m, &fm_ty, span)?
                        };
                        let out_ty = Ty::Scalar(det_elem);
                        let out_spv = self.scalar_spv(det_elem);
                        let id = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_EXT_INST,
                            &[out_spv, id, self.spv.ext_glsl, GLSL_DETERMINANT, fm.id],
                        );
                        self.coerce_val(Val { id, ty: out_ty }, &Ty::Scalar(ScalarTy::Float), span)
                    }
                    _ => Err(err(
                        self.source_name,
                        span,
                        "X3017",
                        "determinant expects square matrix",
                    )),
                }
            }
            _ => {
                // User-defined helper function inlining.
                if let Some(fdecl) = self.functions.get(name).cloned() {
                    if self.inline_depth >= 8 {
                        return Err(err(
                            self.source_name,
                            span,
                            "X3500",
                            format!("helper function recursion depth exceeded for `{name}`"),
                        ));
                    }
                    return self.inline_call(&fdecl, args, span);
                }
                Err(err(
                    self.source_name,
                    span,
                    "X3004",
                    format!("unknown function or intrinsic `{name}`"),
                ))
            }
        }
    }

    fn inline_call(
        &mut self,
        fdecl: &FunctionDecl,
        args: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let mut arg_vals = Vec::with_capacity(args.len());
        let mut res_aliases = BTreeMap::new();
        let mut out_bindings = Vec::new();
        for (i, p) in fdecl.params.iter().enumerate() {
            if let Some(ae) = args.get(i) {
                if p.ty.is_handle_resource() {
                    let arg_name = match &ae.kind {
                        ExprKind::Ident(n) => n,
                        _ => {
                            return Err(err(
                                self.source_name,
                                ae.span,
                                "X3013",
                                format!(
                                    "resource parameter `{}` requires a resource identifier",
                                    p.name
                                ),
                            ))
                        }
                    };
                    let info = self.lookup_resource(arg_name).ok_or_else(|| {
                        err(
                            self.source_name,
                            ae.span,
                            "X3004",
                            format!("undeclared resource `{arg_name}`"),
                        )
                    })?;
                    res_aliases.insert(p.name.clone(), info);
                } else if matches!(p.dir, ParamDir::Out | ParamDir::InOut) {
                    let lv = self.emit_lvalue(ae)?;
                    let cur = if p.dir == ParamDir::InOut {
                        Some(self.load_lvalue(&lv)?)
                    } else {
                        None
                    };
                    let ptr = self.alloc_local_var(&p.ty)?;
                    if let Some(c) = cur {
                        let coerced = self.coerce_val(c, &p.ty, ae.span)?;
                        push_inst(&mut self.fn_body, OP_STORE, &[ptr, coerced.id]);
                    }
                    out_bindings.push((ptr, p.ty.clone(), lv, ae.span));
                    arg_vals.push((p.name.clone(), ptr, p.ty.clone()));
                } else {
                    let v = self.emit_expr(ae)?;
                    let c = self.coerce_val(v, &p.ty, ae.span)?;
                    let ptr = self.alloc_local_var(&p.ty)?;
                    push_inst(&mut self.fn_body, OP_STORE, &[ptr, c.id]);
                    arg_vals.push((p.name.clone(), ptr, p.ty.clone()));
                }
            }
        }

        let has_ret = !fdecl.ret_ty.is_void();
        let ret_ptr = if has_ret {
            Some(self.alloc_local_var(&fdecl.ret_ty)?)
        } else {
            None
        };
        let needs_flag = fn_needs_return_flag(&fdecl.body);
        let ret_flag = if needs_flag {
            let fp = self.alloc_local_var(&Ty::Scalar(ScalarTy::Bool))?;
            let c_false = self.spv.const_bool(false);
            push_inst(&mut self.fn_body, OP_STORE, &[fp, c_false]);
            fp
        } else {
            0
        };
        let merge_lbl = self.spv.alloc();
        let prev_ret = self.inline_ret_slot.replace(InlineRetCtx {
            ret_ptr: ret_ptr.unwrap_or(0),
            ret_ty: fdecl.ret_ty.clone(),
            ret_flag,
            needs_flag,
            merge_lbl,
        });
        let saved_cf = std::mem::take(&mut self.cf_stack);
        let saved_unwind = std::mem::take(&mut self.inline_unwind_stack);
        let saved_sel = self.cur_sel_merge_lbl;
        let saved_reached = self.sel_merge_reached;
        self.cur_sel_merge_lbl = 0;
        self.sel_merge_reached = false;
        self.inline_depth += 1;
        self.scopes.push(BTreeMap::new());
        self.res_alias_scopes.push(res_aliases);
        for (pname, ptr, pty) in arg_vals {
            if let Some(top) = self.scopes.last_mut() {
                top.insert(
                    pname,
                    LocalVar {
                        ptr_id: ptr,
                        ty: pty,
                        sc: SC_FUNCTION,
                        mesh_out_arr: None,
                    },
                );
            }
        }
        let body_lbl = self.spv.alloc();
        push_inst(&mut self.fn_body, OP_BRANCH, &[body_lbl]);
        push_inst(&mut self.fn_body, OP_LABEL, &[body_lbl]);
        self.terminated = false;
        self.emit_stmt_list(&fdecl.body)?;
        if !self.terminated {
            push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);
        }
        push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
        self.terminated = false;
        self.res_alias_scopes.pop();
        self.scopes.pop();
        self.inline_depth -= 1;
        self.sel_merge_reached = saved_reached;
        self.cur_sel_merge_lbl = saved_sel;
        self.inline_unwind_stack = saved_unwind;
        self.cf_stack = saved_cf;
        self.inline_ret_slot = prev_ret;

        for (ptr, pty, dst_lv, aspan) in out_bindings {
            let pt = self.spv_type(&pty, false)?;
            let loaded = self.spv.alloc();
            push_inst(&mut self.fn_body, OP_LOAD, &[pt, loaded, ptr]);
            self.store_lvalue(
                &dst_lv,
                Val {
                    id: loaded,
                    ty: pty,
                },
                aspan,
            )?;
        }
        let _ = span;
        if let Some(rp) = ret_ptr {
            let rt = self.spv_type(&fdecl.ret_ty, false)?;
            let out = self.spv.alloc();
            push_inst(&mut self.fn_body, OP_LOAD, &[rt, out, rp]);
            Ok(Val {
                id: out,
                ty: fdecl.ret_ty.clone(),
            })
        } else {
            Ok(Val {
                id: 0,
                ty: Ty::Scalar(ScalarTy::Void),
            })
        }
    }

    fn emit_wave_multi_prefix_scalar(
        &mut self,
        val_id: u32,
        sk: ScalarTy,
        mask_vec_id: u32,
        lane_id: u32,
        op_kind: u32,
    ) -> Result<u32, HlslCompileError> {
        let is_float = matches!(sk, ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double);
        let is_64 = matches!(sk, ScalarTy::Int64 | ScalarTy::Uint64 | ScalarTy::Double);
        let elem_ty = Ty::Scalar(sk);
        let spv_ty = self.scalar_spv(sk);
        let init_id = match (sk, op_kind) {
            (ScalarTy::Float16, 4) => self.spv.const_f16_bits(0x3C00),
            (ScalarTy::Float16, _) => self.spv.const_f16_bits(0x0000),
            (ScalarTy::Float, 4) => self.spv.const_f32(1.0),
            (ScalarTy::Float, _) => self.spv.const_f32(0.0),
            (ScalarTy::Double, 4) => {
                let id = self.spv.alloc();
                let bits = 1.0f64.to_bits();
                push_inst(
                    &mut self.spv.types_globals,
                    OP_CONSTANT,
                    &[spv_ty, id, bits as u32, (bits >> 32) as u32],
                );
                id
            }
            (ScalarTy::Double, _) => {
                let id = self.spv.alloc();
                push_inst(
                    &mut self.spv.types_globals,
                    OP_CONSTANT,
                    &[spv_ty, id, 0, 0],
                );
                id
            }
            (ScalarTy::Int64, 4) => self.spv.const_i64(1),
            (ScalarTy::Int64, 1) => self.spv.const_i64(-1),
            (ScalarTy::Int64, _) => self.spv.const_i64(0),
            (ScalarTy::Uint64, 4) => self.spv.const_u64(1),
            (ScalarTy::Uint64, 1) => self.spv.const_u64(u64::MAX),
            (ScalarTy::Uint64, _) => self.spv.const_u64(0),
            (ScalarTy::Int16, 4) => self.spv.const_i16(1),
            (ScalarTy::Int16, 1) => self.spv.const_i16(-1),
            (ScalarTy::Int16, _) => self.spv.const_i16(0),
            (ScalarTy::Uint16, 4) => self.spv.const_u16(1),
            (ScalarTy::Uint16, 1) => self.spv.const_u16(u16::MAX),
            (ScalarTy::Uint16, _) => self.spv.const_u16(0),
            (ScalarTy::Int, 4) => self.spv.const_i32(1),
            (ScalarTy::Int, 1) => self.spv.const_i32(-1),
            (ScalarTy::Int, _) => self.spv.const_i32(0),
            (_, 4) => self.spv.const_u32(1),
            (_, 1) => self.spv.const_u32(u32::MAX),
            _ => self.spv.const_u32(0),
        };
        let acc_var = self.alloc_local_var(&elem_ty)?;
        let rem_var = self.alloc_local_var(&Ty::Scalar(ScalarTy::Uint))?;
        push_inst(&mut self.fn_body, OP_STORE, &[acc_var, init_id]);

        let c0 = self.spv.const_u32(0);
        let c1 = self.spv.const_u32(1);
        let c_all = self.spv.const_u32(u32::MAX);
        let c_true = self.spv.const_bool(true);
        let scope = self.spv.const_u32(SCOPE_SUBGROUP);
        let v4u = self.spv.t_vec(self.spv.t_u32, 4);
        let active_bal = self.spv.alloc();
        push_inst(
            &mut self.fn_body,
            OP_GROUP_NON_UNIFORM_BALLOT,
            &[v4u, active_bal, scope, c_true],
        );

        let combine_op = match (op_kind, is_float) {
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
        let _ = is_64;

        for word_idx in 0u32..4u32 {
            let word_base = self.spv.const_u32(word_idx * 32);
            let word_next = self.spv.const_u32((word_idx + 1) * 32);
            let mask_word = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_COMPOSITE_EXTRACT,
                &[self.spv.t_u32, mask_word, mask_vec_id, word_idx],
            );
            let active_word = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_COMPOSITE_EXTRACT,
                &[self.spv.t_u32, active_word, active_bal, word_idx],
            );
            let ge_next = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_U_GREATER_THAN_EQUAL,
                &[self.spv.t_bool, ge_next, lane_id, word_next],
            );
            let lt_base = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_U_LESS_THAN,
                &[self.spv.t_bool, lt_base, lane_id, word_base],
            );
            let rel_raw = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_I_SUB,
                &[self.spv.t_u32, rel_raw, lane_id, word_base],
            );
            let rel_lo = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[self.spv.t_u32, rel_lo, lt_base, c0, rel_raw],
            );
            let safe_rel = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[self.spv.t_u32, safe_rel, ge_next, c0, rel_lo],
            );
            let bit = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SHIFT_LEFT_LOGICAL,
                &[self.spv.t_u32, bit, c1, safe_rel],
            );
            let lt_mid = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_I_SUB,
                &[self.spv.t_u32, lt_mid, bit, c1],
            );
            let lt_a = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[self.spv.t_u32, lt_a, lt_base, c0, lt_mid],
            );
            let lt_mask = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[self.spv.t_u32, lt_mask, ge_next, c_all, lt_a],
            );
            let ma = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_BITWISE_AND,
                &[self.spv.t_u32, ma, mask_word, active_word],
            );
            let init_rem = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_BITWISE_AND,
                &[self.spv.t_u32, init_rem, ma, lt_mask],
            );
            push_inst(&mut self.fn_body, OP_STORE, &[rem_var, init_rem]);

            let header_lbl = self.spv.alloc();
            let body_lbl = self.spv.alloc();
            let cont_lbl = self.spv.alloc();
            let merge_lbl = self.spv.alloc();

            push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);
            push_inst(&mut self.fn_body, OP_LABEL, &[header_lbl]);
            let rem = self.spv.alloc();
            push_inst(&mut self.fn_body, OP_LOAD, &[self.spv.t_u32, rem, rem_var]);
            let has_bit = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_I_NOT_EQUAL,
                &[self.spv.t_bool, has_bit, rem, c0],
            );
            let any_rem = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_GROUP_NON_UNIFORM_ANY,
                &[self.spv.t_bool, any_rem, scope, has_bit],
            );
            push_inst(&mut self.fn_body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
            push_inst(
                &mut self.fn_body,
                OP_BRANCH_CONDITIONAL,
                &[any_rem, body_lbl, merge_lbl],
            );

            push_inst(&mut self.fn_body, OP_LABEL, &[body_lbl]);
            let lsb = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_EXT_INST,
                &[self.spv.t_i32, lsb, self.spv.ext_glsl, GLSL_FIND_I_LSB, rem],
            );
            let lsb_u = self.spv.alloc();
            push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_u32, lsb_u, lsb]);
            let abs_lane = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_I_ADD,
                &[self.spv.t_u32, abs_lane, lsb_u, word_base],
            );
            let src_lane = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[self.spv.t_u32, src_lane, has_bit, abs_lane, lane_id],
            );
            let shuffled = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_GROUP_NON_UNIFORM_SHUFFLE,
                &[spv_ty, shuffled, scope, val_id, src_lane],
            );
            let cur_acc = self.spv.alloc();
            push_inst(&mut self.fn_body, OP_LOAD, &[spv_ty, cur_acc, acc_var]);
            let combined = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                combine_op,
                &[spv_ty, combined, cur_acc, shuffled],
            );
            let next_acc = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[spv_ty, next_acc, has_bit, combined, cur_acc],
            );
            push_inst(&mut self.fn_body, OP_STORE, &[acc_var, next_acc]);
            let rem_m1 = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_I_SUB,
                &[self.spv.t_u32, rem_m1, rem, c1],
            );
            let cleared = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_BITWISE_AND,
                &[self.spv.t_u32, cleared, rem, rem_m1],
            );
            let next_rem = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_SELECT,
                &[self.spv.t_u32, next_rem, has_bit, cleared, rem],
            );
            push_inst(&mut self.fn_body, OP_STORE, &[rem_var, next_rem]);
            push_inst(&mut self.fn_body, OP_BRANCH, &[cont_lbl]);

            push_inst(&mut self.fn_body, OP_LABEL, &[cont_lbl]);
            push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);

            push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
        }

        let out = self.spv.alloc();
        push_inst(&mut self.fn_body, OP_LOAD, &[spv_ty, out, acc_var]);
        Ok(out)
    }

    fn raw_ty_byte_size_align(&self, ty: &Ty) -> (u32, u32) {
        match ty {
            Ty::Scalar(ScalarTy::Void) => (0, 4),
            Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => (8, 8),
            Ty::Scalar(_) => (4, 4),
            Ty::Vec(s, n) => {
                let (es, ea) = self.raw_ty_byte_size_align(&Ty::Scalar(*s));
                (es * u32::from(*n), ea)
            }
            Ty::Mat {
                elem, rows, cols, ..
            } => {
                let (es, ea) = self.raw_ty_byte_size_align(&Ty::Scalar(*elem));
                (es * u32::from(*rows) * u32::from(*cols), ea)
            }
            Ty::Array(elem, len) => {
                let (es, ea) = self.raw_ty_byte_size_align(elem);
                let stride = align_up(es, ea);
                (stride * (*len as u32), ea)
            }
            Ty::Struct(sname) => {
                let mut off = 0u32;
                let mut max_a = 4u32;
                if let Some(info) = self.structs.get(sname) {
                    for f in &info.fields {
                        let (fs, fa) = self.raw_ty_byte_size_align(&f.ty);
                        max_a = max_a.max(fa);
                        off = align_up(off, fa) + fs;
                    }
                }
                (align_up(off, max_a), max_a)
            }
            _ => (4, 4),
        }
    }

    fn load_raw_word(&mut self, var_id: u32, base_word_idx: u32, extra_words: u32) -> u32 {
        let c0 = self.spv.const_u32(0);
        let pt = self.spv.t_ptr(SC_STORAGE_BUFFER, self.spv.t_u32);
        let idx = if extra_words == 0 {
            base_word_idx
        } else {
            let eo = self.spv.const_u32(extra_words);
            let sum = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_I_ADD,
                &[self.spv.t_u32, sum, base_word_idx, eo],
            );
            sum
        };
        let ac = self.spv.alloc();
        push_inst(
            &mut self.fn_body,
            OP_ACCESS_CHAIN,
            &[pt, ac, var_id, c0, idx],
        );
        let out = self.spv.alloc();
        push_inst(&mut self.fn_body, OP_LOAD, &[self.spv.t_u32, out, ac]);
        out
    }

    fn store_raw_word(&mut self, var_id: u32, base_word_idx: u32, extra_words: u32, val_u32: u32) {
        let c0 = self.spv.const_u32(0);
        let pt = self.spv.t_ptr(SC_STORAGE_BUFFER, self.spv.t_u32);
        let idx = if extra_words == 0 {
            base_word_idx
        } else {
            let eo = self.spv.const_u32(extra_words);
            let sum = self.spv.alloc();
            push_inst(
                &mut self.fn_body,
                OP_I_ADD,
                &[self.spv.t_u32, sum, base_word_idx, eo],
            );
            sum
        };
        let ac = self.spv.alloc();
        push_inst(
            &mut self.fn_body,
            OP_ACCESS_CHAIN,
            &[pt, ac, var_id, c0, idx],
        );
        push_inst(&mut self.fn_body, OP_STORE, &[ac, val_u32]);
    }

    fn load_from_raw_typed(
        &mut self,
        var_id: u32,
        base_word_idx: u32,
        byte_off: u32,
        ty: &Ty,
        span: Span,
    ) -> Result<u32, HlslCompileError> {
        match ty {
            Ty::Scalar(ScalarTy::Void) => Err(err(
                self.source_name,
                span,
                "X3017",
                "ByteAddressBuffer.Load<void> is invalid",
            )),
            Ty::Scalar(
                sk @ (ScalarTy::Uint | ScalarTy::Int | ScalarTy::Float | ScalarTy::Bool),
            ) => {
                let w = self.load_raw_word(var_id, base_word_idx, byte_off / 4);
                match sk {
                    ScalarTy::Uint => Ok(w),
                    ScalarTy::Int => {
                        let out = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_i32, out, w]);
                        Ok(out)
                    }
                    ScalarTy::Float => {
                        let out = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_BITCAST, &[self.spv.t_f32, out, w]);
                        Ok(out)
                    }
                    ScalarTy::Bool => {
                        let c0 = self.spv.const_u32(0);
                        let out = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_I_NOT_EQUAL,
                            &[self.spv.t_bool, out, w, c0],
                        );
                        Ok(out)
                    }
                    _ => unreachable!(),
                }
            }
            Ty::Scalar(sk @ (ScalarTy::Uint64 | ScalarTy::Int64 | ScalarTy::Double)) => {
                let lo = self.load_raw_word(var_id, base_word_idx, byte_off / 4);
                let hi = self.load_raw_word(var_id, base_word_idx, byte_off / 4 + 1);
                let t_u64 = self.spv.ensure_u64();
                let lo64 = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_U_CONVERT, &[t_u64, lo64, lo]);
                let hi64 = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_U_CONVERT, &[t_u64, hi64, hi]);
                let c32 = self.spv.const_u32(32);
                let hi_sh = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[t_u64, hi_sh, hi64, c32],
                );
                let v64 = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_BITWISE_OR, &[t_u64, v64, lo64, hi_sh]);
                match sk {
                    ScalarTy::Uint64 => Ok(v64),
                    ScalarTy::Int64 => {
                        let t_i64 = self.spv.ensure_i64();
                        let out = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_BITCAST, &[t_i64, out, v64]);
                        Ok(out)
                    }
                    ScalarTy::Double => {
                        let t_f64 = self.spv.ensure_f64();
                        let out = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_BITCAST, &[t_f64, out, v64]);
                        Ok(out)
                    }
                    _ => unreachable!(),
                }
            }
            Ty::Vec(sk, n) => {
                let elem_ty = Ty::Scalar(*sk);
                let (elem_sz, _) = self.raw_ty_byte_size_align(&elem_ty);
                let out_spv = self.spv_type(ty, false)?;
                let out_id = self.spv.alloc();
                let mut ops = Vec::with_capacity(usize::from(*n) + 2);
                ops.push(out_spv);
                ops.push(out_id);
                for k in 0..u32::from(*n) {
                    ops.push(self.load_from_raw_typed(
                        var_id,
                        base_word_idx,
                        byte_off + k * elem_sz,
                        &elem_ty,
                        span,
                    )?);
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out_id)
            }
            Ty::Mat {
                elem,
                rows,
                cols,
                row_major,
            } => {
                let elem_ty = Ty::Scalar(*elem);
                let (elem_sz, _) = self.raw_ty_byte_size_align(&elem_ty);
                let col_ty = Ty::Vec(*elem, *rows);
                let col_spv = self.spv_type(&col_ty, false)?;
                let mat_spv = self.spv_type(ty, false)?;
                let mut mat_ops = Vec::with_capacity(usize::from(*cols) + 2);
                let mat_id = self.spv.alloc();
                mat_ops.push(mat_spv);
                mat_ops.push(mat_id);
                for c in 0..u32::from(*cols) {
                    let col_id = self.spv.alloc();
                    let mut col_ops = Vec::with_capacity(usize::from(*rows) + 2);
                    col_ops.push(col_spv);
                    col_ops.push(col_id);
                    for r in 0..u32::from(*rows) {
                        let off = if *row_major {
                            byte_off + (r * u32::from(*cols) + c) * elem_sz
                        } else {
                            byte_off + (c * u32::from(*rows) + r) * elem_sz
                        };
                        col_ops.push(self.load_from_raw_typed(
                            var_id,
                            base_word_idx,
                            off,
                            &elem_ty,
                            span,
                        )?);
                    }
                    push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &col_ops);
                    mat_ops.push(col_id);
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &mat_ops);
                Ok(mat_id)
            }
            Ty::Struct(sname) => {
                let info = self.structs.get(sname).cloned().ok_or_else(|| {
                    err(
                        self.source_name,
                        span,
                        "X3000",
                        format!("unknown struct `{sname}`"),
                    )
                })?;
                let st_spv = self.spv_type(ty, false)?;
                let out_id = self.spv.alloc();
                let mut ops = Vec::with_capacity(info.fields.len() + 2);
                ops.push(st_spv);
                ops.push(out_id);
                let mut cur_off = 0u32;
                for f in &info.fields {
                    let (fs, fa) = self.raw_ty_byte_size_align(&f.ty);
                    cur_off = align_up(cur_off, fa);
                    ops.push(self.load_from_raw_typed(
                        var_id,
                        base_word_idx,
                        byte_off + cur_off,
                        &f.ty,
                        span,
                    )?);
                    cur_off += fs;
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out_id)
            }
            Ty::Array(elem_ty, len) => {
                let (es, ea) = self.raw_ty_byte_size_align(elem_ty);
                let stride = align_up(es, ea);
                let arr_spv = self.spv_type(ty, false)?;
                let out_id = self.spv.alloc();
                let mut ops = Vec::with_capacity(*len + 2);
                ops.push(arr_spv);
                ops.push(out_id);
                for i in 0..*len {
                    ops.push(self.load_from_raw_typed(
                        var_id,
                        base_word_idx,
                        byte_off + (i as u32) * stride,
                        elem_ty,
                        span,
                    )?);
                }
                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out_id)
            }
            _ => Err(err(
                self.source_name,
                span,
                "X3017",
                format!("unsupported ByteAddressBuffer.Load<T> type `{ty:?}`"),
            )),
        }
    }

    fn store_to_raw_typed(
        &mut self,
        var_id: u32,
        base_word_idx: u32,
        byte_off: u32,
        val_id: u32,
        ty: &Ty,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        match ty {
            Ty::Scalar(ScalarTy::Void) => Err(err(
                self.source_name,
                span,
                "X3017",
                "RWByteAddressBuffer.Store<void> is invalid",
            )),
            Ty::Scalar(
                sk @ (ScalarTy::Uint | ScalarTy::Int | ScalarTy::Float | ScalarTy::Bool),
            ) => {
                let w = match sk {
                    ScalarTy::Uint => val_id,
                    ScalarTy::Int | ScalarTy::Float => {
                        let out = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_BITCAST,
                            &[self.spv.t_u32, out, val_id],
                        );
                        out
                    }
                    ScalarTy::Bool => {
                        let c0 = self.spv.const_u32(0);
                        let c1 = self.spv.const_u32(1);
                        let out = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_SELECT,
                            &[self.spv.t_u32, out, val_id, c1, c0],
                        );
                        out
                    }
                    _ => unreachable!(),
                };
                self.store_raw_word(var_id, base_word_idx, byte_off / 4, w);
                Ok(())
            }
            Ty::Scalar(sk @ (ScalarTy::Uint64 | ScalarTy::Int64 | ScalarTy::Double)) => {
                let t_u64 = self.spv.ensure_u64();
                let v64 = match sk {
                    ScalarTy::Uint64 => val_id,
                    ScalarTy::Int64 | ScalarTy::Double => {
                        let out = self.spv.alloc();
                        push_inst(&mut self.fn_body, OP_BITCAST, &[t_u64, out, val_id]);
                        out
                    }
                    _ => unreachable!(),
                };
                let lo = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_U_CONVERT, &[self.spv.t_u32, lo, v64]);
                let c32 = self.spv.const_u32(32);
                let hi64 = self.spv.alloc();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[t_u64, hi64, v64, c32],
                );
                let hi = self.spv.alloc();
                push_inst(&mut self.fn_body, OP_U_CONVERT, &[self.spv.t_u32, hi, hi64]);
                self.store_raw_word(var_id, base_word_idx, byte_off / 4, lo);
                self.store_raw_word(var_id, base_word_idx, byte_off / 4 + 1, hi);
                Ok(())
            }
            Ty::Vec(sk, n) => {
                let elem_ty = Ty::Scalar(*sk);
                let elem_spv = self.scalar_spv(*sk);
                let (elem_sz, _) = self.raw_ty_byte_size_align(&elem_ty);
                for k in 0..u32::from(*n) {
                    let c = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[elem_spv, c, val_id, k],
                    );
                    self.store_to_raw_typed(
                        var_id,
                        base_word_idx,
                        byte_off + k * elem_sz,
                        c,
                        &elem_ty,
                        span,
                    )?;
                }
                Ok(())
            }
            Ty::Mat {
                elem,
                rows,
                cols,
                row_major,
            } => {
                let elem_ty = Ty::Scalar(*elem);
                let elem_spv = self.scalar_spv(*elem);
                let (elem_sz, _) = self.raw_ty_byte_size_align(&elem_ty);
                let col_spv = self.spv_type(&Ty::Vec(*elem, *rows), false)?;
                for c in 0..u32::from(*cols) {
                    let col_id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[col_spv, col_id, val_id, c],
                    );
                    for r in 0..u32::from(*rows) {
                        let e_id = self.spv.alloc();
                        push_inst(
                            &mut self.fn_body,
                            OP_COMPOSITE_EXTRACT,
                            &[elem_spv, e_id, col_id, r],
                        );
                        let off = if *row_major {
                            byte_off + (r * u32::from(*cols) + c) * elem_sz
                        } else {
                            byte_off + (c * u32::from(*rows) + r) * elem_sz
                        };
                        self.store_to_raw_typed(var_id, base_word_idx, off, e_id, &elem_ty, span)?;
                    }
                }
                Ok(())
            }
            Ty::Struct(sname) => {
                let info = self.structs.get(sname).cloned().ok_or_else(|| {
                    err(
                        self.source_name,
                        span,
                        "X3000",
                        format!("unknown struct `{sname}`"),
                    )
                })?;
                let mut cur_off = 0u32;
                for (idx, f) in info.fields.iter().enumerate() {
                    let (fs, fa) = self.raw_ty_byte_size_align(&f.ty);
                    cur_off = align_up(cur_off, fa);
                    let f_spv = self.spv_type(&f.ty, false)?;
                    let f_id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[f_spv, f_id, val_id, idx as u32],
                    );
                    self.store_to_raw_typed(
                        var_id,
                        base_word_idx,
                        byte_off + cur_off,
                        f_id,
                        &f.ty,
                        span,
                    )?;
                    cur_off += fs;
                }
                Ok(())
            }
            Ty::Array(elem_ty, len) => {
                let (es, ea) = self.raw_ty_byte_size_align(elem_ty);
                let stride = align_up(es, ea);
                let elem_spv = self.spv_type(elem_ty, false)?;
                for i in 0..*len {
                    let e_id = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_COMPOSITE_EXTRACT,
                        &[elem_spv, e_id, val_id, i as u32],
                    );
                    self.store_to_raw_typed(
                        var_id,
                        base_word_idx,
                        byte_off + (i as u32) * stride,
                        e_id,
                        elem_ty,
                        span,
                    )?;
                }
                Ok(())
            }
            _ => Err(err(
                self.source_name,
                span,
                "X3017",
                format!("unsupported RWByteAddressBuffer.Store<T> type `{ty:?}`"),
            )),
        }
    }

    fn emit_templated_method_call(
        &mut self,
        recv: &Expr,
        method: &str,
        ty_arg: &Ty,
        args: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let void_val = Val {
            id: 0,
            ty: Ty::Scalar(ScalarTy::Void),
        };
        if let Some(ResourceBindingInfo::ByteAddressBuf { var_id, rw, .. }) =
            self.resolve_resource_expr(recv)?
        {
            let c4 = self.spv.const_u32(4);
            return match method {
                "Load" => {
                    if args.len() != 1 {
                        return Err(err(
                            self.source_name,
                            span,
                            "X3013",
                            "ByteAddressBuffer.Load<T> expects 1 argument (byteOffset)",
                        ));
                    }
                    let bo = self.emit_expr(&args[0])?;
                    let bou = self.coerce_val(bo, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                    let base_word_idx = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_U_DIV,
                        &[self.spv.t_u32, base_word_idx, bou.id, c4],
                    );
                    let id = self.load_from_raw_typed(var_id, base_word_idx, 0, ty_arg, span)?;
                    Ok(Val {
                        id,
                        ty: ty_arg.clone(),
                    })
                }
                "Store" if rw => {
                    if args.len() != 2 {
                        return Err(err(
                            self.source_name,
                            span,
                            "X3013",
                            "RWByteAddressBuffer.Store<T> expects 2 arguments (byteOffset, value)",
                        ));
                    }
                    let bo = self.emit_expr(&args[0])?;
                    let bou = self.coerce_val(bo, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                    let val = self.emit_expr(&args[1])?;
                    let coerced = self.coerce_val(val, ty_arg, args[1].span)?;
                    let base_word_idx = self.spv.alloc();
                    push_inst(
                        &mut self.fn_body,
                        OP_U_DIV,
                        &[self.spv.t_u32, base_word_idx, bou.id, c4],
                    );
                    self.store_to_raw_typed(var_id, base_word_idx, 0, coerced.id, ty_arg, span)?;
                    Ok(void_val)
                }
                "Store" => Err(err(
                    self.source_name,
                    span,
                    "X3020",
                    "cannot call Store<T> on read-only ByteAddressBuffer",
                )),
                _ => Err(err(
                    self.source_name,
                    span,
                    "X3020",
                    format!("unsupported templated ByteAddressBuffer method `{method}<T>`"),
                )),
            };
        }
        Err(err(
            self.source_name,
            span,
            "X3020",
            format!("unsupported templated method `{method}<T>`"),
        ))
    }

    fn emit_method_call(
        &mut self,
        recv: &Expr,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let void_val = Val {
            id: 0,
            ty: Ty::Scalar(ScalarTy::Void),
        };
        if let Some(res) = self.resolve_resource_expr(recv)? {
            let rname = match &recv.kind {
                ExprKind::Ident(n) => n.as_str(),
                _ => "<descriptor>",
            };
            {
                match res {
                    ResourceBindingInfo::StructuredBuf {
                        var_id,
                        elem_ty,
                        stride,
                        rw,
                        counter_var_id,
                    } => match method {
                        "Load" => {
                            if args.is_empty() {
                                return Err(err(
                                    self.source_name,
                                    span,
                                    "X3014",
                                    "StructuredBuffer.Load expects an index argument",
                                ));
                            }
                            let idx_v = self.emit_expr(&args[0])?;
                            let idx_u =
                                self.coerce_val(idx_v, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                            let c0 = self.spv.const_u32(0);
                            let et_layout = self.spv_type(&elem_ty, true)?;
                            let ptr_ty = self.spv.t_ptr(SC_STORAGE_BUFFER, et_layout);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ac, var_id, c0, idx_u.id],
                            );
                            let lv = LValue::Ptr {
                                id: ac,
                                ty: elem_ty,
                                sc: SC_STORAGE_BUFFER,
                            };
                            return self.load_lvalue(&lv);
                        }
                        "GetDimensions" => {
                            if args.len() != 2 {
                                return Err(err(
                                    self.source_name,
                                    span,
                                    "X3014",
                                    format!(
                                        "StructuredBuffer.GetDimensions expects 2 arguments (numStructs, stride), got {}",
                                        args.len()
                                    ),
                                ));
                            }
                            let arr_len = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ARRAY_LENGTH,
                                &[self.spv.t_u32, arr_len, var_id, 0],
                            );
                            let num_lv = self.emit_lvalue(&args[0])?;
                            self.store_lvalue(
                                &num_lv,
                                Val {
                                    id: arr_len,
                                    ty: Ty::Scalar(ScalarTy::Uint),
                                },
                                args[0].span,
                            )?;
                            let stride_id = self.spv.const_u32(stride);
                            let stride_lv = self.emit_lvalue(&args[1])?;
                            self.store_lvalue(
                                &stride_lv,
                                Val {
                                    id: stride_id,
                                    ty: Ty::Scalar(ScalarTy::Uint),
                                },
                                args[1].span,
                            )?;
                            return Ok(void_val);
                        }
                        "IncrementCounter" | "DecrementCounter" => {
                            if !rw {
                                return Err(err(
                                    self.source_name,
                                    span,
                                    "X3020",
                                    format!("cannot call `{method}` on read-only StructuredBuffer"),
                                ));
                            }
                            let cvar = counter_var_id.ok_or_else(|| {
                                err(
                                    self.source_name,
                                    span,
                                    "X3000",
                                    format!("missing hidden UAV counter for `{rname}`"),
                                )
                            })?;
                            let c0 = self.spv.const_u32(0);
                            let ptr_u32 = self.spv.t_ptr(SC_STORAGE_BUFFER, self.spv.t_u32);
                            let cptr = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_u32, cptr, cvar, c0, c0],
                            );
                            let is_dec = method == "DecrementCounter";
                            let scope = self.spv.const_u32(SCOPE_DEVICE);
                            let sem = self.spv.const_u32(0);
                            let delta = self.spv.const_u32(if is_dec { u32::MAX } else { 1 });
                            let old = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ATOMIC_I_ADD,
                                &[self.spv.t_u32, old, cptr, scope, sem, delta],
                            );
                            let out = if is_dec {
                                let c1 = self.spv.const_u32(1);
                                let sub = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_I_SUB,
                                    &[self.spv.t_u32, sub, old, c1],
                                );
                                sub
                            } else {
                                old
                            };
                            return Ok(Val {
                                id: out,
                                ty: Ty::Scalar(ScalarTy::Uint),
                            });
                        }
                        "Append" => {
                            if args.len() != 1 {
                                return Err(err(
                                    self.source_name,
                                    span,
                                    "X3014",
                                    "AppendStructuredBuffer.Append expects 1 argument",
                                ));
                            }
                            let cvar = counter_var_id.ok_or_else(|| {
                                err(
                                    self.source_name,
                                    span,
                                    "X3000",
                                    format!("missing hidden UAV counter for `{rname}`"),
                                )
                            })?;
                            let c0 = self.spv.const_u32(0);
                            let ptr_u32 = self.spv.t_ptr(SC_STORAGE_BUFFER, self.spv.t_u32);
                            let cptr = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_u32, cptr, cvar, c0, c0],
                            );
                            let scope = self.spv.const_u32(SCOPE_DEVICE);
                            let sem = self.spv.const_u32(0);
                            let c1 = self.spv.const_u32(1);
                            let idx = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ATOMIC_I_ADD,
                                &[self.spv.t_u32, idx, cptr, scope, sem, c1],
                            );
                            let val = self.emit_expr(&args[0])?;
                            let et_layout = self.spv_type(&elem_ty, true)?;
                            let ptr_el = self.spv.t_ptr(SC_STORAGE_BUFFER, et_layout);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_el, ac, var_id, c0, idx],
                            );
                            let lv = LValue::Ptr {
                                id: ac,
                                ty: elem_ty,
                                sc: SC_STORAGE_BUFFER,
                            };
                            self.store_lvalue(&lv, val, args[0].span)?;
                            return Ok(void_val);
                        }
                        "Consume" => {
                            if !args.is_empty() {
                                return Err(err(
                                    self.source_name,
                                    span,
                                    "X3014",
                                    "ConsumeStructuredBuffer.Consume expects 0 arguments",
                                ));
                            }
                            let cvar = counter_var_id.ok_or_else(|| {
                                err(
                                    self.source_name,
                                    span,
                                    "X3000",
                                    format!("missing hidden UAV counter for `{rname}`"),
                                )
                            })?;
                            let c0 = self.spv.const_u32(0);
                            let ptr_u32 = self.spv.t_ptr(SC_STORAGE_BUFFER, self.spv.t_u32);
                            let cptr = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_u32, cptr, cvar, c0, c0],
                            );
                            let scope = self.spv.const_u32(SCOPE_DEVICE);
                            let sem = self.spv.const_u32(0);
                            let neg1 = self.spv.const_u32(u32::MAX);
                            let old = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ATOMIC_I_ADD,
                                &[self.spv.t_u32, old, cptr, scope, sem, neg1],
                            );
                            let c1 = self.spv.const_u32(1);
                            let idx = self.spv.alloc();
                            push_inst(&mut self.fn_body, OP_I_SUB, &[self.spv.t_u32, idx, old, c1]);
                            let et_layout = self.spv_type(&elem_ty, true)?;
                            let ptr_el = self.spv.t_ptr(SC_STORAGE_BUFFER, et_layout);
                            let ac = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_ACCESS_CHAIN,
                                &[ptr_el, ac, var_id, c0, idx],
                            );
                            let lv = LValue::Ptr {
                                id: ac,
                                ty: elem_ty,
                                sc: SC_STORAGE_BUFFER,
                            };
                            return self.load_lvalue(&lv);
                        }
                        _ => {}
                    },
                    ResourceBindingInfo::Texture {
                        var_id,
                        elem_ty,
                        dim,
                        arrayed,
                        ms,
                    } => {
                        let sk = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                        let st = self.scalar_spv(sk);
                        let img_spv =
                            self.spv
                                .t_image_ms(st, dim, arrayed, ms, 1, IMAGE_FORMAT_UNKNOWN);
                        let v4_ty = Ty::Vec(sk, 4);
                        let v4_spv = self.spv_type(&v4_ty, false)?;
                        let samp_comps = tex_sample_coord_comps(dim, arrayed);
                        let samp_coord_ty = make_vec_ty(ScalarTy::Float, samp_comps);
                        match method {
                            "Sample" | "SampleBias" | "SampleGrad" | "SampleLevel"
                            | "SampleCmp" | "SampleCmpLevelZero" => {
                                if args.len() < 2 {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        format!("{method} expects at least 2 arguments"),
                                    ));
                                }
                                let is_cmp = matches!(method, "SampleCmp" | "SampleCmpLevelZero");
                                let samp_var = self.resolve_sampler_var(&args[0], method)?;
                                let uv = self.emit_expr(&args[1])?;
                                let uvc =
                                    self.coerce_image_coord(uv, &samp_coord_ty, args[1].span)?;
                                let img_v = self.emit_load_res(img_spv, var_id);
                                let samp_ty = self.spv.t_sampler();
                                let samp_v = self.emit_load_res(samp_ty, samp_var);
                                let si_ty = self.spv.t_sampled_img(img_spv);
                                let si_v = self.emit_sampled_img(si_ty, img_v, samp_v);
                                let (grad_comps, off_comps) = tex_grad_offset_comps(dim);
                                let is_frag = self.stage == ShaderStage::Fragment;

                                // Emit optional ConstOffset and MinLod in ascending SPIR-V bit order.
                                let parse_off_and_clamp = |c: &mut Self,
                                                           off_slot: usize|
                                 -> Result<
                                    (Option<u32>, Option<u32>),
                                    HlslCompileError,
                                > {
                                    let off_id = if off_comps > 0 {
                                        if let Some(oe) = args.get(off_slot) {
                                            Some(c.const_ivec_offset_id(oe, off_comps)?)
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    let clamp_slot = if off_comps > 0 {
                                        off_slot + 1
                                    } else {
                                        off_slot
                                    };
                                    let min_lod_id = if let Some(ce) = args.get(clamp_slot) {
                                        let cv = c.emit_expr(ce)?;
                                        let cf = c.coerce_val(
                                            cv,
                                            &Ty::Scalar(ScalarTy::Float),
                                            ce.span,
                                        )?;
                                        Some(cf.id)
                                    } else {
                                        None
                                    };
                                    Ok((off_id, min_lod_id))
                                };

                                if method == "SampleLevel" || method == "SampleCmpLevelZero" {
                                    if args.len() < 3 {
                                        return Err(err(
                                            self.source_name,
                                            span,
                                            "X3013",
                                            format!("{method} expects at least 3 arguments"),
                                        ));
                                    }
                                    let off_id = if off_comps > 0 {
                                        if let Some(oe) = args.get(3) {
                                            Some(self.const_ivec_offset_id(oe, off_comps)?)
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    if is_cmp {
                                        let dref = self.emit_expr(&args[2])?;
                                        let drefc = self.coerce_image_coord(
                                            dref,
                                            &Ty::Scalar(ScalarTy::Float),
                                            args[2].span,
                                        )?;
                                        let z = self.spv.const_f32(0.0);
                                        let out = self.spv.alloc();
                                        let mut mask = IMAGE_OPERAND_LOD;
                                        let mut ops =
                                            vec![self.spv.t_f32, out, si_v, uvc.id, drefc.id, 0, z];
                                        if let Some(oid) = off_id {
                                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                                            ops.push(oid);
                                        }
                                        ops[5] = mask;
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                            &ops,
                                        );
                                        return Ok(Val {
                                            id: out,
                                            ty: Ty::Scalar(ScalarTy::Float),
                                        });
                                    } else {
                                        let lod = self.emit_expr(&args[2])?;
                                        let lodc = self.coerce_val(
                                            lod,
                                            &Ty::Scalar(ScalarTy::Float),
                                            args[2].span,
                                        )?;
                                        let out = self.spv.alloc();
                                        let mut mask = IMAGE_OPERAND_LOD;
                                        let mut ops = vec![v4_spv, out, si_v, uvc.id, 0, lodc.id];
                                        if let Some(oid) = off_id {
                                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                                            ops.push(oid);
                                        }
                                        ops[4] = mask;
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                            &ops,
                                        );
                                        return self.coerce_val(
                                            Val { id: out, ty: v4_ty },
                                            &elem_ty,
                                            span,
                                        );
                                    }
                                } else if method == "SampleGrad" {
                                    if args.len() < 4 {
                                        return Err(err(
                                            self.source_name,
                                            span,
                                            "X3013",
                                            "SampleGrad expects at least 4 arguments",
                                        ));
                                    }
                                    let grad_ty = make_vec_ty(ScalarTy::Float, grad_comps);
                                    let dxv = self.emit_expr(&args[2])?;
                                    let dxc = self.coerce_val(dxv, &grad_ty, args[2].span)?;
                                    let dyv = self.emit_expr(&args[3])?;
                                    let dyc = self.coerce_val(dyv, &grad_ty, args[3].span)?;
                                    let (off_id, min_lod_id) = parse_off_and_clamp(self, 4)?;
                                    let out = self.spv.alloc();
                                    let mut mask = IMAGE_OPERAND_GRAD;
                                    let mut ops =
                                        vec![v4_spv, out, si_v, uvc.id, 0, dxc.id, dyc.id];
                                    if let Some(oid) = off_id {
                                        mask |= IMAGE_OPERAND_CONST_OFFSET;
                                        ops.push(oid);
                                    }
                                    if let Some(ml) = min_lod_id {
                                        self.spv.caps.insert(CAP_MIN_LOD);
                                        mask |= IMAGE_OPERAND_MIN_LOD;
                                        ops.push(ml);
                                    }
                                    ops[4] = mask;
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                        &ops,
                                    );
                                    return self.coerce_val(
                                        Val { id: out, ty: v4_ty },
                                        &elem_ty,
                                        span,
                                    );
                                } else if method == "SampleBias" {
                                    if args.len() < 3 {
                                        return Err(err(
                                            self.source_name,
                                            span,
                                            "X3013",
                                            "SampleBias expects at least 3 arguments",
                                        ));
                                    }
                                    let bv = self.emit_expr(&args[2])?;
                                    let bc = self.coerce_val(
                                        bv,
                                        &Ty::Scalar(ScalarTy::Float),
                                        args[2].span,
                                    )?;
                                    let (off_id, min_lod_id) = parse_off_and_clamp(self, 3)?;
                                    let out = self.spv.alloc();
                                    if is_frag {
                                        let mut mask = IMAGE_OPERAND_BIAS;
                                        let mut ops = vec![v4_spv, out, si_v, uvc.id, 0, bc.id];
                                        if let Some(oid) = off_id {
                                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                                            ops.push(oid);
                                        }
                                        if let Some(ml) = min_lod_id {
                                            self.spv.caps.insert(CAP_MIN_LOD);
                                            mask |= IMAGE_OPERAND_MIN_LOD;
                                            ops.push(ml);
                                        }
                                        ops[4] = mask;
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                                            &ops,
                                        );
                                    } else {
                                        // SPIR-V forbids combining MinLod with explicit Lod; clamp Lod via FMax.
                                        let eff_lod = if let Some(ml) = min_lod_id {
                                            let clamped = self.spv.alloc();
                                            push_inst(
                                                &mut self.fn_body,
                                                OP_EXT_INST,
                                                &[
                                                    self.spv.t_f32,
                                                    clamped,
                                                    self.spv.ext_glsl,
                                                    GLSL_F_MAX,
                                                    bc.id,
                                                    ml,
                                                ],
                                            );
                                            clamped
                                        } else {
                                            bc.id
                                        };
                                        let mut mask = IMAGE_OPERAND_LOD;
                                        let mut ops = vec![v4_spv, out, si_v, uvc.id, 0, eff_lod];
                                        if let Some(oid) = off_id {
                                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                                            ops.push(oid);
                                        }
                                        ops[4] = mask;
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                            &ops,
                                        );
                                    }
                                    return self.coerce_val(
                                        Val { id: out, ty: v4_ty },
                                        &elem_ty,
                                        span,
                                    );
                                } else if method == "SampleCmp" {
                                    if args.len() < 3 {
                                        return Err(err(
                                            self.source_name,
                                            span,
                                            "X3013",
                                            "SampleCmp expects at least 3 arguments",
                                        ));
                                    }
                                    let dref = self.emit_expr(&args[2])?;
                                    let drefc = self.coerce_image_coord(
                                        dref,
                                        &Ty::Scalar(ScalarTy::Float),
                                        args[2].span,
                                    )?;
                                    let (off_id, min_lod_id) = parse_off_and_clamp(self, 3)?;
                                    let out = self.spv.alloc();
                                    if is_frag {
                                        let mut mask = 0u32;
                                        let mut ops =
                                            vec![self.spv.t_f32, out, si_v, uvc.id, drefc.id];
                                        let mut tail = Vec::new();
                                        if let Some(oid) = off_id {
                                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                                            tail.push(oid);
                                        }
                                        if let Some(ml) = min_lod_id {
                                            self.spv.caps.insert(CAP_MIN_LOD);
                                            mask |= IMAGE_OPERAND_MIN_LOD;
                                            tail.push(ml);
                                        }
                                        if mask != 0 {
                                            ops.push(mask);
                                            ops.extend_from_slice(&tail);
                                        }
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                                            &ops,
                                        );
                                    } else {
                                        let z = self.spv.const_f32(0.0);
                                        let eff_lod = if let Some(ml) = min_lod_id {
                                            let clamped = self.spv.alloc();
                                            push_inst(
                                                &mut self.fn_body,
                                                OP_EXT_INST,
                                                &[
                                                    self.spv.t_f32,
                                                    clamped,
                                                    self.spv.ext_glsl,
                                                    GLSL_F_MAX,
                                                    z,
                                                    ml,
                                                ],
                                            );
                                            clamped
                                        } else {
                                            z
                                        };
                                        let mut mask = IMAGE_OPERAND_LOD;
                                        let mut ops = vec![
                                            self.spv.t_f32,
                                            out,
                                            si_v,
                                            uvc.id,
                                            drefc.id,
                                            0,
                                            eff_lod,
                                        ];
                                        if let Some(oid) = off_id {
                                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                                            ops.push(oid);
                                        }
                                        ops[5] = mask;
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                            &ops,
                                        );
                                    }
                                    return Ok(Val {
                                        id: out,
                                        ty: Ty::Scalar(ScalarTy::Float),
                                    });
                                } else {
                                    // Sample
                                    let (off_id, min_lod_id) = parse_off_and_clamp(self, 2)?;
                                    let out = self.spv.alloc();
                                    if is_frag {
                                        let mut mask = 0u32;
                                        let mut ops = vec![v4_spv, out, si_v, uvc.id];
                                        let mut tail = Vec::new();
                                        if let Some(oid) = off_id {
                                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                                            tail.push(oid);
                                        }
                                        if let Some(ml) = min_lod_id {
                                            self.spv.caps.insert(CAP_MIN_LOD);
                                            mask |= IMAGE_OPERAND_MIN_LOD;
                                            tail.push(ml);
                                        }
                                        if mask != 0 {
                                            ops.push(mask);
                                            ops.extend_from_slice(&tail);
                                        }
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                                            &ops,
                                        );
                                    } else {
                                        let z = self.spv.const_f32(0.0);
                                        let eff_lod = if let Some(ml) = min_lod_id {
                                            let clamped = self.spv.alloc();
                                            push_inst(
                                                &mut self.fn_body,
                                                OP_EXT_INST,
                                                &[
                                                    self.spv.t_f32,
                                                    clamped,
                                                    self.spv.ext_glsl,
                                                    GLSL_F_MAX,
                                                    z,
                                                    ml,
                                                ],
                                            );
                                            clamped
                                        } else {
                                            z
                                        };
                                        let mut mask = IMAGE_OPERAND_LOD;
                                        let mut ops = vec![v4_spv, out, si_v, uvc.id, 0, eff_lod];
                                        if let Some(oid) = off_id {
                                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                                            ops.push(oid);
                                        }
                                        ops[4] = mask;
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                            &ops,
                                        );
                                    }
                                    return self.coerce_val(
                                        Val { id: out, ty: v4_ty },
                                        &elem_ty,
                                        span,
                                    );
                                }
                            }
                            "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped" => {
                                if self.stage != ShaderStage::Fragment {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3020",
                                        format!("`{method}` is only valid in pixel shaders"),
                                    ));
                                }
                                if args.len() != 2 {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        format!("{method} expects 2 arguments"),
                                    ));
                                }
                                self.spv.caps.insert(CAP_IMAGE_QUERY);
                                let samp_var = self.resolve_sampler_var(&args[0], method)?;
                                // Per HLSL/SPIR-V spec, OpImageQueryLod coordinates exclude the array layer.
                                let (grad_comps, _) = tex_grad_offset_comps(dim);
                                let lod_coord_ty = make_vec_ty(ScalarTy::Float, grad_comps);
                                let uv = self.emit_expr(&args[1])?;
                                let uvc = self.coerce_val(uv, &lod_coord_ty, args[1].span)?;
                                let img_v = self.emit_load_res(img_spv, var_id);
                                let samp_ty = self.spv.t_sampler();
                                let samp_v = self.emit_load_res(samp_ty, samp_var);
                                let si_ty = self.spv.t_sampled_img(img_spv);
                                let si_v = self.emit_sampled_img(si_ty, img_v, samp_v);
                                let v2f_spv = self.spv.t_vec(self.spv.t_f32, 2);
                                let q = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_IMAGE_QUERY_LOD,
                                    &[v2f_spv, q, si_v, uvc.id],
                                );
                                let lane = if method == "CalculateLevelOfDetail" {
                                    0u32
                                } else {
                                    1u32
                                };
                                let out = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[self.spv.t_f32, out, q, lane],
                                );
                                return Ok(Val {
                                    id: out,
                                    ty: Ty::Scalar(ScalarTy::Float),
                                });
                            }
                            "Gather" | "GatherRed" | "GatherGreen" | "GatherBlue"
                            | "GatherAlpha" | "GatherCmp" | "GatherCmpRed" | "GatherCmpGreen"
                            | "GatherCmpBlue" | "GatherCmpAlpha" => {
                                if !matches!(dim, DIM_2D | DIM_CUBE) {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3020",
                                        format!("`{method}` only supports Texture2D, Texture2DArray, TextureCube, and TextureCubeArray"),
                                    ));
                                }
                                let is_cmp = method.starts_with("GatherCmp");
                                if is_cmp && sk != ScalarTy::Float {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3020",
                                        format!(
                                            "`{method}` requires a floating-point texture element type, got `{sk:?}`"
                                        ),
                                    ));
                                }
                                let comp = if method.ends_with("Green") {
                                    1i32
                                } else if method.ends_with("Blue") {
                                    2i32
                                } else if method.ends_with("Alpha") {
                                    3i32
                                } else {
                                    0i32
                                };
                                let has_off = dim == DIM_2D;
                                let min_args = if is_cmp { 3usize } else { 2usize };
                                let (eff_args, status_expr) = if (has_off
                                    && (args.len() == min_args + 5 || args.len() == min_args + 2))
                                    || (!has_off && args.len() == min_args + 1)
                                {
                                    (&args[..args.len() - 1], args.last())
                                } else if has_off && args.len() == min_args + 4 {
                                    (args, None)
                                } else if has_off && args.len() == min_args + 1 {
                                    if matches!(
                                        args[min_args].kind,
                                        ExprKind::Ident(_)
                                            | ExprKind::Index(_, _)
                                            | ExprKind::Member(_, _)
                                    ) && self.const_ivec_offset_id(&args[min_args], 2).is_err()
                                    {
                                        let saved_body = self.fn_body.len();
                                        let is_status_cand = matches!(
                                            self.emit_lvalue(&args[min_args]),
                                            Ok(LValue::Ptr {
                                                ty: Ty::Scalar(ScalarTy::Uint | ScalarTy::Int),
                                                ..
                                            })
                                        );
                                        self.fn_body.truncate(saved_body);
                                        if is_status_cand {
                                            (&args[..args.len() - 1], args.last())
                                        } else {
                                            (args, None)
                                        }
                                    } else {
                                        (args, None)
                                    }
                                } else {
                                    (args, None)
                                };
                                let is_off4 = has_off && eff_args.len() == min_args + 4;
                                let max_args = min_args + if has_off { 4 } else { 0 };
                                if eff_args.len() < min_args
                                    || (eff_args.len() > min_args + usize::from(has_off)
                                        && !is_off4)
                                {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        format!(
                                            "`{method}` expects {min_args}..={max_args} argument(s), got {}",
                                            eff_args.len()
                                        ),
                                    ));
                                }
                                let samp_var = self.resolve_sampler_var(&eff_args[0], method)?;
                                let uv = self.emit_expr(&eff_args[1])?;
                                let uvc =
                                    self.coerce_image_coord(uv, &samp_coord_ty, eff_args[1].span)?;
                                let dref_id = if is_cmp {
                                    let dref = self.emit_expr(&eff_args[2])?;
                                    Some(
                                        self.coerce_val(
                                            dref,
                                            &Ty::Scalar(ScalarTy::Float),
                                            eff_args[2].span,
                                        )?
                                        .id,
                                    )
                                } else {
                                    None
                                };
                                let (img_op_mask, img_op_arg) = if is_off4 {
                                    self.spv.caps.insert(CAP_IMAGE_GATHER_EXTENDED);
                                    let mut off_ids = Vec::with_capacity(4);
                                    for i in 0..4 {
                                        off_ids.push(
                                            self.const_ivec_offset_id(&eff_args[min_args + i], 2)?,
                                        );
                                    }
                                    let v2i = self.spv.t_vec(self.spv.t_i32, 2);
                                    let arr_ty = self.spv.t_arr(v2i, 4, None);
                                    let arr_id = self.spv.alloc();
                                    push_inst(
                                        &mut self.spv.types_globals,
                                        OP_CONSTANT_COMPOSITE,
                                        &[
                                            arr_ty, arr_id, off_ids[0], off_ids[1], off_ids[2],
                                            off_ids[3],
                                        ],
                                    );
                                    (IMAGE_OPERAND_CONST_OFFSETS, Some(arr_id))
                                } else if let Some(oe) = eff_args.get(min_args) {
                                    if let Ok(co_id) = self.const_ivec_offset_id(oe, 2) {
                                        (IMAGE_OPERAND_CONST_OFFSET, Some(co_id))
                                    } else {
                                        self.spv.caps.insert(CAP_IMAGE_GATHER_EXTENDED);
                                        let ov = self.emit_expr(oe)?;
                                        let oi2 = self.coerce_val(
                                            ov,
                                            &Ty::Vec(ScalarTy::Int, 2),
                                            oe.span,
                                        )?;
                                        (IMAGE_OPERAND_OFFSET, Some(oi2.id))
                                    }
                                } else {
                                    (0u32, None)
                                };
                                let img_v = self.emit_load_res(img_spv, var_id);
                                let samp_ty = self.spv.t_sampler();
                                let samp_v = self.emit_load_res(samp_ty, samp_var);
                                let si_ty = self.spv.t_sampled_img(img_spv);
                                let si_v = self.emit_sampled_img(si_ty, img_v, samp_v);
                                let (ret_ty, ret_spv) = if is_cmp {
                                    let t = Ty::Vec(ScalarTy::Float, 4);
                                    let s = self.spv_type(&t, false)?;
                                    (t, s)
                                } else {
                                    (v4_ty, v4_spv)
                                };
                                let out = self.spv.alloc();
                                if let Some(se) = status_expr {
                                    self.spv.caps.insert(CAP_SPARSE_RESIDENCY);
                                    let st_key =
                                        (format!("__sparse_res_{ret_spv}"), StructLayout::None);
                                    let sparse_ty =
                                        if let Some(&id) = self.spv.struct_types.get(&st_key) {
                                            id
                                        } else {
                                            let id = self.spv.alloc();
                                            push_inst(
                                                &mut self.spv.types_globals,
                                                OP_TYPE_STRUCT,
                                                &[id, self.spv.t_u32, ret_spv],
                                            );
                                            self.spv.struct_types.insert(st_key, id);
                                            id
                                        };
                                    let sp_res = self.spv.alloc();
                                    let (op, third) = if let Some(dref) = dref_id {
                                        (OP_IMAGE_SPARSE_DREF_GATHER, dref)
                                    } else {
                                        (OP_IMAGE_SPARSE_GATHER, self.spv.const_i32(comp))
                                    };
                                    let mut ops = vec![sparse_ty, sp_res, si_v, uvc.id, third];
                                    if let Some(off_arg) = img_op_arg {
                                        ops.push(img_op_mask);
                                        ops.push(off_arg);
                                    }
                                    push_inst(&mut self.fn_body, op, &ops);
                                    let st_val = self.spv.alloc();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.spv.t_u32, st_val, sp_res, 0],
                                    );
                                    let slv = self.emit_lvalue(se)?;
                                    let st_v = self.coerce_val(
                                        Val {
                                            id: st_val,
                                            ty: Ty::Scalar(ScalarTy::Uint),
                                        },
                                        &Ty::Scalar(ScalarTy::Uint),
                                        se.span,
                                    )?;
                                    self.store_lvalue(&slv, st_v, se.span)?;
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[ret_spv, out, sp_res, 1],
                                    );
                                } else {
                                    let (op, third) = if let Some(dref) = dref_id {
                                        (OP_IMAGE_DREF_GATHER, dref)
                                    } else {
                                        (OP_IMAGE_GATHER, self.spv.const_i32(comp))
                                    };
                                    let mut ops = vec![ret_spv, out, si_v, uvc.id, third];
                                    if let Some(off_arg) = img_op_arg {
                                        ops.push(img_op_mask);
                                        ops.push(off_arg);
                                    }
                                    push_inst(&mut self.fn_body, op, &ops);
                                }
                                return Ok(Val {
                                    id: out,
                                    ty: ret_ty,
                                });
                            }
                            "Load" => {
                                let img_v = self.emit_load_res(img_spv, var_id);
                                let out = self.spv.alloc();
                                if ms == 1 {
                                    if args.len() < 2 || args.len() > 3 {
                                        return Err(err(
                                            self.source_name,
                                            span,
                                            "X3013",
                                            format!(
                                                "`Texture2DMS{}.Load` expects 2 or 3 argument(s), got {}",
                                                if arrayed != 0 { "Array" } else { "" },
                                                args.len()
                                            ),
                                        ));
                                    }
                                    let c_comps = tex_size_comps(dim, arrayed);
                                    let coord_ty = make_vec_ty(ScalarTy::Int, c_comps);
                                    let cv = self.emit_expr(&args[0])?;
                                    let ci =
                                        self.coerce_image_coord(cv, &coord_ty, args[0].span)?;
                                    let sv = self.emit_expr(&args[1])?;
                                    let si = self
                                        .coerce_val(sv, &Ty::Scalar(ScalarTy::Int), args[1].span)?
                                        .id;
                                    if let Some(off_expr) = args.get(2) {
                                        let off_id = self.const_ivec_offset_id(off_expr, 2)?;
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_FETCH,
                                            &[
                                                v4_spv,
                                                out,
                                                img_v,
                                                ci.id,
                                                IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_SAMPLE,
                                                off_id,
                                                si,
                                            ],
                                        );
                                    } else {
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_FETCH,
                                            &[v4_spv, out, img_v, ci.id, IMAGE_OPERAND_SAMPLE, si],
                                        );
                                    }
                                } else {
                                    let c_comps = tex_size_comps(dim, arrayed);
                                    let full_ty = make_vec_ty(ScalarTy::Int, c_comps + 1);
                                    let cv = self.emit_expr(&args[0])?;
                                    let ci = self.coerce_image_coord(cv, &full_ty, args[0].span)?;
                                    let coord = if c_comps == 1 {
                                        let x = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.spv.t_i32, x, ci.id, 0],
                                        );
                                        x
                                    } else {
                                        let vc_spv = self.spv.t_vec(self.spv.t_i32, c_comps);
                                        let xy = self.spv.alloc();
                                        let mut ops = vec![vc_spv, xy, ci.id, ci.id];
                                        for k in 0..c_comps as u32 {
                                            ops.push(k);
                                        }
                                        push_inst(&mut self.fn_body, OP_VECTOR_SHUFFLE, &ops);
                                        xy
                                    };
                                    let mip = self.spv.alloc();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.spv.t_i32, mip, ci.id, c_comps as u32],
                                    );
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_IMAGE_FETCH,
                                        &[v4_spv, out, img_v, coord, IMAGE_OPERAND_LOD, mip],
                                    );
                                }
                                return self.coerce_val(Val { id: out, ty: v4_ty }, &elem_ty, span);
                            }
                            "GetDimensions" => {
                                self.spv.caps.insert(CAP_IMAGE_QUERY);
                                let img_v = self.emit_load_res(img_spv, var_id);
                                let sz_comps = tex_size_comps(dim, arrayed);
                                let sc = sz_comps as usize;
                                let sz_ty = if sz_comps == 1 {
                                    self.spv.t_u32
                                } else {
                                    self.spv.t_vec(self.spv.t_u32, sz_comps)
                                };
                                let sz = self.spv.alloc();
                                if ms == 1 {
                                    if args.len() != sc + 1 {
                                        return Err(err(
                                            self.source_name,
                                            span,
                                            "X3013",
                                            format!(
                                                "`Texture2DMS{}.GetDimensions` expects {} argument(s), got {}",
                                                if arrayed != 0 { "Array" } else { "" },
                                                sc + 1,
                                                args.len()
                                            ),
                                        ));
                                    }
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_IMAGE_QUERY_SIZE,
                                        &[sz_ty, sz, img_v],
                                    );
                                    for (ci, arg) in args.iter().enumerate().take(sc) {
                                        let comp = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.spv.t_u32, comp, sz, ci as u32],
                                        );
                                        let lv = self.emit_lvalue(arg)?;
                                        self.store_lvalue(
                                            &lv,
                                            Val {
                                                id: comp,
                                                ty: Ty::Scalar(ScalarTy::Uint),
                                            },
                                            arg.span,
                                        )?;
                                    }
                                    if let Some(sarg) = args.get(sc) {
                                        let ns = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_QUERY_SAMPLES,
                                            &[self.spv.t_u32, ns, img_v],
                                        );
                                        let sl = self.emit_lvalue(sarg)?;
                                        self.store_lvalue(
                                            &sl,
                                            Val {
                                                id: ns,
                                                ty: Ty::Scalar(ScalarTy::Uint),
                                            },
                                            sarg.span,
                                        )?;
                                    }
                                } else {
                                    if args.len() != sc && args.len() != sc + 2 {
                                        return Err(err(
                                            self.source_name,
                                            span,
                                            "X3013",
                                            format!(
                                                "`Texture.GetDimensions` expects {sc} or {} argument(s), got {}",
                                                sc + 2,
                                                args.len()
                                            ),
                                        ));
                                    }
                                    let with_mip = args.len() == sc + 2;
                                    let (base_idx, lvl_opt) = if with_mip {
                                        let mip = self.emit_expr(&args[0])?;
                                        let mc = self.coerce_val(
                                            mip,
                                            &Ty::Scalar(ScalarTy::Int),
                                            args[0].span,
                                        )?;
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_QUERY_SIZE_LOD,
                                            &[sz_ty, sz, img_v, mc.id],
                                        );
                                        (1usize, Some(sc + 1))
                                    } else {
                                        let z = self.spv.const_i32(0);
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_QUERY_SIZE_LOD,
                                            &[sz_ty, sz, img_v, z],
                                        );
                                        (0usize, None)
                                    };
                                    if sz_comps == 1 {
                                        let wl = self.emit_lvalue(&args[base_idx])?;
                                        self.store_lvalue(
                                            &wl,
                                            Val {
                                                id: sz,
                                                ty: Ty::Scalar(ScalarTy::Uint),
                                            },
                                            args[base_idx].span,
                                        )?;
                                    } else {
                                        for ci in 0..sc {
                                            let comp = self.spv.alloc();
                                            push_inst(
                                                &mut self.fn_body,
                                                OP_COMPOSITE_EXTRACT,
                                                &[self.spv.t_u32, comp, sz, ci as u32],
                                            );
                                            let arg = &args[base_idx + ci];
                                            let lv = self.emit_lvalue(arg)?;
                                            self.store_lvalue(
                                                &lv,
                                                Val {
                                                    id: comp,
                                                    ty: Ty::Scalar(ScalarTy::Uint),
                                                },
                                                arg.span,
                                            )?;
                                        }
                                    }
                                    if let Some(li) = lvl_opt {
                                        let lv_id = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_IMAGE_QUERY_LEVELS,
                                            &[self.spv.t_u32, lv_id, img_v],
                                        );
                                        let ll = self.emit_lvalue(&args[li])?;
                                        self.store_lvalue(
                                            &ll,
                                            Val {
                                                id: lv_id,
                                                ty: Ty::Scalar(ScalarTy::Uint),
                                            },
                                            args[li].span,
                                        )?;
                                    }
                                }
                                return Ok(void_val);
                            }
                            "GetSamplePosition" if ms == 1 => {
                                if args.len() != 1 {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        "GetSamplePosition expects 1 argument (sampleIndex)",
                                    ));
                                }
                                self.spv.caps.insert(CAP_IMAGE_QUERY);
                                let img_v = self.emit_load_res(img_spv, var_id);
                                let sample_count_u = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_IMAGE_QUERY_SAMPLES,
                                    &[self.spv.t_u32, sample_count_u, img_v],
                                );
                                let sv = self.emit_expr(&args[0])?;
                                let su =
                                    self.coerce_val(sv, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                                let (px, py) =
                                    self.emit_standard_msaa_sample_pos(sample_count_u, su.id);
                                let t_v2f = self.spv.t_vec(self.spv.t_f32, 2);
                                let out = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_COMPOSITE_CONSTRUCT,
                                    &[t_v2f, out, px, py],
                                );
                                return Ok(Val {
                                    id: out,
                                    ty: Ty::Vec(ScalarTy::Float, 2),
                                });
                            }
                            _ => {}
                        }
                    }
                    ResourceBindingInfo::RwTexture {
                        var_id,
                        elem_ty,
                        dim,
                        arrayed,
                        coord_comps,
                    } => {
                        let cc = coord_comps as usize;
                        if method == "Load" && !args.is_empty() {
                            let sk = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                            let st = self.scalar_spv(sk);
                            let v4_ty = Ty::Vec(sk, 4);
                            let v4_spv = self.spv_type(&v4_ty, false)?;
                            let img_spv =
                                self.spv
                                    .t_image(st, dim, arrayed, 2, rw_image_format(&elem_ty));
                            let img_v = self.emit_load_res(img_spv, var_id);
                            let coord_ty = make_vec_ty(ScalarTy::Int, coord_comps);
                            let cv = self.emit_expr(&args[0])?;
                            let ci = self.coerce_image_coord(cv, &coord_ty, args[0].span)?;
                            let out = self.spv.alloc();
                            push_inst(
                                &mut self.fn_body,
                                OP_IMAGE_READ,
                                &[v4_spv, out, img_v, ci.id],
                            );
                            return self.coerce_val(Val { id: out, ty: v4_ty }, &elem_ty, span);
                        }
                        if method == "GetDimensions" {
                            if args.len() != cc {
                                return Err(err(
                                    self.source_name,
                                    span,
                                    "X3013",
                                    format!(
                                        "`RWTexture.GetDimensions` expects {cc} argument(s), got {}",
                                        args.len()
                                    ),
                                ));
                            }
                            self.spv.caps.insert(CAP_IMAGE_QUERY);
                            let sk = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                            let st = self.scalar_spv(sk);
                            let img_spv =
                                self.spv
                                    .t_image(st, dim, arrayed, 2, rw_image_format(&elem_ty));
                            let img_v = self.emit_load_res(img_spv, var_id);
                            let sz_ty = if coord_comps == 1 {
                                self.spv.t_u32
                            } else {
                                self.spv.t_vec(self.spv.t_u32, coord_comps)
                            };
                            let sz = self.spv.alloc();
                            push_inst(&mut self.fn_body, OP_IMAGE_QUERY_SIZE, &[sz_ty, sz, img_v]);
                            if coord_comps == 1 {
                                let wl = self.emit_lvalue(&args[0])?;
                                self.store_lvalue(
                                    &wl,
                                    Val {
                                        id: sz,
                                        ty: Ty::Scalar(ScalarTy::Uint),
                                    },
                                    args[0].span,
                                )?;
                            } else {
                                for (ci, arg) in args.iter().enumerate().take(cc) {
                                    let comp = self.spv.alloc();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_COMPOSITE_EXTRACT,
                                        &[self.spv.t_u32, comp, sz, ci as u32],
                                    );
                                    let lv = self.emit_lvalue(arg)?;
                                    self.store_lvalue(
                                        &lv,
                                        Val {
                                            id: comp,
                                            ty: Ty::Scalar(ScalarTy::Uint),
                                        },
                                        arg.span,
                                    )?;
                                }
                            }
                            return Ok(void_val);
                        }
                    }
                    ResourceBindingInfo::TypedBuf {
                        var_id,
                        elem_ty,
                        rw,
                    } => {
                        let sk = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                        let st = self.scalar_spv(sk);
                        let img_spv = if rw {
                            let fmt = match sk {
                                ScalarTy::Uint => IMAGE_FORMAT_RGBA32UI,
                                ScalarTy::Int => IMAGE_FORMAT_RGBA32I,
                                _ => IMAGE_FORMAT_RGBA32F,
                            };
                            self.spv.t_image(st, DIM_BUFFER, 0, 2, fmt)
                        } else {
                            self.spv.t_image(st, DIM_BUFFER, 0, 1, IMAGE_FORMAT_UNKNOWN)
                        };
                        let v4_ty = Ty::Vec(sk, 4);
                        let v4_spv = self.spv_type(&v4_ty, false)?;
                        match method {
                            "Load" => {
                                if args.is_empty() {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3014",
                                        "Buffer.Load expects an index argument",
                                    ));
                                }
                                let iv = self.emit_expr(&args[0])?;
                                let ci = self.coerce_image_coord(
                                    iv,
                                    &Ty::Scalar(ScalarTy::Int),
                                    args[0].span,
                                )?;
                                let img_v = self.emit_load_res(img_spv, var_id);
                                let out = self.spv.alloc();
                                let opc = if rw { OP_IMAGE_READ } else { OP_IMAGE_FETCH };
                                push_inst(&mut self.fn_body, opc, &[v4_spv, out, img_v, ci.id]);
                                return self.coerce_val(Val { id: out, ty: v4_ty }, &elem_ty, span);
                            }
                            "GetDimensions" => {
                                if args.len() != 1 {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        format!(
                                            "Buffer.GetDimensions expects 1 output argument, got {}",
                                            args.len()
                                        ),
                                    ));
                                }
                                self.spv.caps.insert(CAP_IMAGE_QUERY);
                                let img_v = self.emit_load_res(img_spv, var_id);
                                let sz = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_IMAGE_QUERY_SIZE,
                                    &[self.spv.t_u32, sz, img_v],
                                );
                                let dst_lv = self.emit_lvalue(&args[0])?;
                                self.store_lvalue(
                                    &dst_lv,
                                    Val {
                                        id: sz,
                                        ty: Ty::Scalar(ScalarTy::Uint),
                                    },
                                    args[0].span,
                                )?;
                                return Ok(void_val);
                            }
                            _ => {}
                        }
                    }
                    ResourceBindingInfo::ByteAddressBuf {
                        var_id,
                        rw,
                        space,
                        spv_bind,
                    } => {
                        let c0 = self.spv.const_u32(0);
                        let c4 = self.spv.const_u32(4);
                        let pt = self.spv.t_ptr(SC_STORAGE_BUFFER, self.spv.t_u32);
                        let load_word = |c: &mut Compiler<'a>, byte_off: u32, extra: u32| -> u32 {
                            let base_idx = c.spv.alloc();
                            push_inst(
                                &mut c.fn_body,
                                OP_U_DIV,
                                &[c.spv.t_u32, base_idx, byte_off, c4],
                            );
                            let idx = if extra == 0 {
                                base_idx
                            } else {
                                let eo = c.spv.const_u32(extra);
                                let sum = c.spv.alloc();
                                push_inst(
                                    &mut c.fn_body,
                                    OP_I_ADD,
                                    &[c.spv.t_u32, sum, base_idx, eo],
                                );
                                sum
                            };
                            let ac = c.spv.alloc();
                            push_inst(&mut c.fn_body, OP_ACCESS_CHAIN, &[pt, ac, var_id, c0, idx]);
                            let out = c.spv.alloc();
                            push_inst(&mut c.fn_body, OP_LOAD, &[c.spv.t_u32, out, ac]);
                            out
                        };
                        match method {
                            "GetDimensions" => {
                                if args.len() != 1 {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        format!(
                                            "ByteAddressBuffer.GetDimensions expects 1 output argument (dim), got {}",
                                            args.len()
                                        ),
                                    ));
                                }
                                let arr_len = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_ARRAY_LENGTH,
                                    &[self.spv.t_u32, arr_len, var_id, 0],
                                );
                                let c2 = self.spv.const_u32(2);
                                let byte_len = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_SHIFT_LEFT_LOGICAL,
                                    &[self.spv.t_u32, byte_len, arr_len, c2],
                                );
                                let dst_lv = self.emit_lvalue(&args[0])?;
                                self.store_lvalue(
                                    &dst_lv,
                                    Val {
                                        id: byte_len,
                                        ty: Ty::Scalar(ScalarTy::Uint),
                                    },
                                    args[0].span,
                                )?;
                                return Ok(void_val);
                            }
                            "Load" | "Load2" | "Load3" | "Load4" => {
                                if args.len() != 1 {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        format!(
                                            "ByteAddressBuffer.{method} expects 1 argument (byteOffset)"
                                        ),
                                    ));
                                }
                                let n = match method {
                                    "Load" => 1u8,
                                    "Load2" => 2,
                                    "Load3" => 3,
                                    _ => 4,
                                };
                                let bo = self.emit_expr(&args[0])?;
                                let bou =
                                    self.coerce_val(bo, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                                if n == 1 {
                                    let w = load_word(self, bou.id, 0);
                                    return Ok(Val {
                                        id: w,
                                        ty: Ty::Scalar(ScalarTy::Uint),
                                    });
                                }
                                let mut ws = Vec::with_capacity(n as usize);
                                for k in 0..n {
                                    ws.push(load_word(self, bou.id, k as u32));
                                }
                                let vt = self.spv.t_vec(self.spv.t_u32, n);
                                let id = self.spv.alloc();
                                let mut ops = vec![vt, id];
                                ops.extend_from_slice(&ws);
                                push_inst(&mut self.fn_body, OP_COMPOSITE_CONSTRUCT, &ops);
                                return Ok(Val {
                                    id,
                                    ty: Ty::Vec(ScalarTy::Uint, n),
                                });
                            }
                            "Store" | "Store2" | "Store3" | "Store4" if rw => {
                                if args.len() != 2 {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        format!(
                                            "RWByteAddressBuffer.{method} expects 2 arguments (byteOffset, value)"
                                        ),
                                    ));
                                }
                                let n = match method {
                                    "Store" => 1u8,
                                    "Store2" => 2,
                                    "Store3" => 3,
                                    _ => 4,
                                };
                                let bo = self.emit_expr(&args[0])?;
                                let bou =
                                    self.coerce_val(bo, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                                let val = self.emit_expr(&args[1])?;
                                let vu = self.coerce_val(
                                    val,
                                    &make_vec_ty(ScalarTy::Uint, n),
                                    args[1].span,
                                )?;
                                let base_idx = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_U_DIV,
                                    &[self.spv.t_u32, base_idx, bou.id, c4],
                                );
                                for k in 0..n {
                                    let idx = if k == 0 {
                                        base_idx
                                    } else {
                                        let ko = self.spv.const_u32(k as u32);
                                        let sum = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_I_ADD,
                                            &[self.spv.t_u32, sum, base_idx, ko],
                                        );
                                        sum
                                    };
                                    let ac = self.spv.alloc();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_ACCESS_CHAIN,
                                        &[pt, ac, var_id, c0, idx],
                                    );
                                    let comp = if n == 1 {
                                        vu.id
                                    } else {
                                        let ex = self.spv.alloc();
                                        push_inst(
                                            &mut self.fn_body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[self.spv.t_u32, ex, vu.id, k as u32],
                                        );
                                        ex
                                    };
                                    push_inst(&mut self.fn_body, OP_STORE, &[ac, comp]);
                                }
                                return Ok(void_val);
                            }
                            "InterlockedAdd"
                            | "InterlockedOr"
                            | "InterlockedAnd"
                            | "InterlockedXor"
                            | "InterlockedMin"
                            | "InterlockedMax"
                            | "InterlockedExchange"
                            | "InterlockedCompareStore"
                            | "InterlockedCompareExchange"
                            | "InterlockedAdd64"
                            | "InterlockedOr64"
                            | "InterlockedAnd64"
                            | "InterlockedXor64"
                            | "InterlockedMin64"
                            | "InterlockedMax64"
                            | "InterlockedExchange64"
                            | "InterlockedCompareStore64"
                            | "InterlockedCompareExchange64"
                                if rw =>
                            {
                                let base_name = method.strip_suffix("64").unwrap_or(method);
                                let is_cmp_store = base_name == "InterlockedCompareStore";
                                let is_cmp_exch = base_name == "InterlockedCompareExchange";
                                let min_args = if is_cmp_store || is_cmp_exch { 3 } else { 2 };
                                if args.len() < min_args {
                                    return Err(err(
                                        self.source_name,
                                        span,
                                        "X3013",
                                        format!(
                                            "`RWByteAddressBuffer.{method}` expects at least {min_args} argument(s), got {}",
                                            args.len()
                                        ),
                                    ));
                                }
                                let bo = self.emit_expr(&args[0])?;
                                let bou =
                                    self.coerce_val(bo, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                                let rhs_raw = self.emit_expr(&args[1])?;
                                let is_64 = method.ends_with("64")
                                    || matches!(
                                        rhs_raw.ty.scalar_kind(),
                                        Some(ScalarTy::Int64 | ScalarTy::Uint64)
                                    );
                                let is_signed = matches!(
                                    rhs_raw.ty.scalar_kind(),
                                    Some(ScalarTy::Int | ScalarTy::Int64)
                                );
                                let (target_var, elem_ty, elem_spv, shift_div) = if is_64 {
                                    self.spv.caps.insert(CAP_INT64);
                                    self.spv.caps.insert(CAP_INT64_ATOMICS);
                                    let v64 = self.ensure_uav_buf_u64_var(var_id, space, spv_bind);
                                    let t_u64 = self.spv.ensure_u64();
                                    (v64, Ty::Scalar(ScalarTy::Uint64), t_u64, 3u32)
                                } else {
                                    (var_id, Ty::Scalar(ScalarTy::Uint), self.spv.t_u32, 2u32)
                                };
                                let csh = self.spv.const_u32(shift_div);
                                let elem_idx = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_SHIFT_RIGHT_LOGICAL,
                                    &[self.spv.t_u32, elem_idx, bou.id, csh],
                                );
                                let ptr_el = self.spv.t_ptr(SC_STORAGE_BUFFER, elem_spv);
                                let ac = self.spv.alloc();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_el, ac, target_var, c0, elem_idx],
                                );
                                let rv = self.coerce_val(rhs_raw, &elem_ty, args[1].span)?;
                                let scope_id = self.spv.const_u32(SCOPE_DEVICE);
                                let sem_id = self.spv.const_u32(0);
                                let old = self.spv.alloc();
                                if is_cmp_store || is_cmp_exch {
                                    let nv_raw = self.emit_expr(&args[2])?;
                                    let nv = self.coerce_val(nv_raw, &elem_ty, args[2].span)?;
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_ATOMIC_COMPARE_EXCHANGE,
                                        &[
                                            elem_spv, old, ac, scope_id, sem_id, sem_id, nv.id,
                                            rv.id,
                                        ],
                                    );
                                    if is_cmp_exch {
                                        if let Some(orig_e) = args.get(3) {
                                            let ol = self.emit_lvalue(orig_e)?;
                                            self.store_lvalue(
                                                &ol,
                                                Val {
                                                    id: old,
                                                    ty: elem_ty,
                                                },
                                                orig_e.span,
                                            )?;
                                        }
                                    }
                                } else {
                                    let opc = match base_name {
                                        "InterlockedAdd" => OP_ATOMIC_I_ADD,
                                        "InterlockedOr" => OP_ATOMIC_OR,
                                        "InterlockedAnd" => OP_ATOMIC_AND,
                                        "InterlockedXor" => OP_ATOMIC_XOR,
                                        "InterlockedMin" => {
                                            if is_signed {
                                                OP_ATOMIC_S_MIN
                                            } else {
                                                OP_ATOMIC_U_MIN
                                            }
                                        }
                                        "InterlockedMax" => {
                                            if is_signed {
                                                OP_ATOMIC_S_MAX
                                            } else {
                                                OP_ATOMIC_U_MAX
                                            }
                                        }
                                        _ => OP_ATOMIC_EXCHANGE,
                                    };
                                    push_inst(
                                        &mut self.fn_body,
                                        opc,
                                        &[elem_spv, old, ac, scope_id, sem_id, rv.id],
                                    );
                                    if let Some(orig_e) = args.get(2) {
                                        let ol = self.emit_lvalue(orig_e)?;
                                        self.store_lvalue(
                                            &ol,
                                            Val {
                                                id: old,
                                                ty: elem_ty,
                                            },
                                            orig_e.span,
                                        )?;
                                    }
                                }
                                return Ok(void_val);
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        Err(err(
            self.source_name,
            span,
            "X3004",
            format!("unsupported method call `.{method}(...)` in DX12U HLSL compiler"),
        ))
    }
}
