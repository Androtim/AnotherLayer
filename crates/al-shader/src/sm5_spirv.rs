//! Direct SM4/SM5 (`DXBC` `SHEX`/`SHDR`) -> SPIR-V 1.5 compiler for full HLSL/FXC shader fidelity.
//!
//! Emits structured, raw-bit-exact Vulkan 1.4 / SPIR-V 1.5 shaders supporting:
//! - Graphics (`vs_5_0`, `ps_5_0`) and Compute (`cs_5_0`) stages
//! - Packed `ISGN`/`OSGN` registers (`v1.xy` + `v1.zw` sharing one SPIR-V `Location`)
//! - Collision-free Set 0 descriptor layout:
//!   - `b0..b15` (`Uniform`) -> bindings `0..15`
//!   - `t0..t31` (sampled `2D` images or structured `StorageBuffer`s) -> bindings `16..47`
//!   - `s0..s15` (`Sampler`) -> bindings `48..63`
//!   - `u0..u15` (`StorageBuffer` RW structured UAVs) -> bindings `64..79`
//!   - SM 6.6 bindless descriptor heaps (`ResourceDescriptorHeap[]` / `SamplerDescriptorHeap[]`) -> bindings `80..82`
//! - `groupshared` TGSM (`Workgroup` arrays) + `sync_g_t` (`OpControlBarrier`)
//! - Structured control flow (`if_z`/`if_nz`/`else`/`endif`/`loop`/`endloop`/`break`/`breakc`/`discard`/`ret`)
//! - Base-2 SM5 `exp`/`log` (`Exp2`/`Log2`), `udiv` (`0xFFFF_FFFF` on div-zero), `dp2`/`dp3`/`dp4`,
//!   `sincos`, `ubfe`/`ibfe`/`bfi`, `sample`/`sample_l`/`sample_b`/`sample_c`/`sample_c_lz` with
//!   resource swizzles, and `ld_structured`/`store_structured` on `t#`/`u#`/`g#`.

use crate::dxbc::{
    DxbcBindingKind, DxbcContainer, DxbcSpirvBinding, Sm5Instruction, Sm5Opcode, Sm5Operand,
    Sm5Program, Sm5RegType,
};
use crate::ir::ShaderStage;
use crate::passes::WaveTarget;
use crate::spirv::{validate_spirv, SpirvCompileResult, SPIRV_MAGIC, SPIRV_VERSION_1_5};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

// SPIR-V 1.5 core opcodes verified against Khronos spirv.core.grammar.json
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
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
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
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 137;
const OP_I_ADD_CARRY: u16 = 149;
const OP_I_SUB_BORROW: u16 = 150;
const OP_U_MUL_EXTENDED: u16 = 151;
const OP_S_MUL_EXTENDED: u16 = 152;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_F_ORD_EQUAL: u16 = 180;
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
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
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
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
const OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const RAY_QUERY_INTERSECTION_CANDIDATE: u32 = 0;
const RAY_QUERY_INTERSECTION_COMMITTED: u32 = 1;

// GLSL.std.450 opcodes
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_F_ABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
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
const IMAGE_FORMAT_R64UI: u32 = 40;
const IMAGE_FORMAT_R64I: u32 = 41;
const CAP_INT16: u32 = 22;
const CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 28;
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_MIN_LOD: u32 = 42;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_IMAGE_MS_ARRAY: u32 = 48;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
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
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_MULTI_VIEW: u32 = 4439;
const CAP_DRAW_PARAMETERS: u32 = 4427;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5304;
const CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5305;
const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5306;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5311;
const CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5312;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_SPACING_FRACTIONAL_EVEN: u32 = 2;
const EXEC_MODE_SPACING_FRACTIONAL_ODD: u32 = 3;
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_VERTEX_ORDER_CCW: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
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
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_SPEC_ID: u32 = 1;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_COHERENT: u32 = 23;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;
const DEC_PATCH: u32 = 15;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const DEC_NON_UNIFORM: u32 = 5300;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#InvocationId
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
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_VIEW_INDEX: u32 = 4440;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_BASE_VERTEX: u32 = 4424;
const BUILTIN_BASE_INSTANCE: u32 = 4425;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const SCOPE_INVOCATION: u32 = 4;
const GROUP_OP_REDUCE: u32 = 0;
const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;
const SEMANTICS_RELAXED: u32 = 0;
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
const IMAGE_OPERAND_CONST_OFFSETS: u32 = 0x20;
const IMAGE_OPERAND_SAMPLE: u32 = 0x40;
const IMAGE_OPERAND_MIN_LOD: u32 = 0x80;

/// Standard D3D11/D3D12 MSAA sample pattern offsets in `[-8, 7] / 16.0`.
pub(crate) const MSAA_STANDARD_POS_2: &[(i32, i32)] = &[(4, 4), (-4, -4)];
pub(crate) const MSAA_STANDARD_POS_4: &[(i32, i32)] = &[(-2, -6), (6, -2), (-6, 2), (2, 6)];
pub(crate) const MSAA_STANDARD_POS_8: &[(i32, i32)] = &[
    (1, -3),
    (-1, 3),
    (5, 1),
    (-3, -5),
    (-5, 5),
    (-7, -1),
    (3, 7),
    (7, -7),
];
pub(crate) const MSAA_STANDARD_POS_16: &[(i32, i32)] = &[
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

/// Converts a DXBC `b#` slot index into its fixed Set 0 SPIR-V binding index.
pub const fn spirv_binding_for_cbv(slot: u32) -> u32 {
    slot
}

/// Converts a DXBC `t#` slot index into its fixed Set 0 SPIR-V binding index.
pub const fn spirv_binding_for_srv(slot: u32) -> u32 {
    slot.saturating_add(16)
}

/// Converts a DXBC `s#` slot index into its fixed Set 0 SPIR-V binding index.
pub const fn spirv_binding_for_sampler(slot: u32) -> u32 {
    slot.saturating_add(48)
}

/// Converts a DXBC `u#` slot index into its fixed Set 0 SPIR-V binding index.
pub const fn spirv_binding_for_uav(slot: u32) -> u32 {
    slot.saturating_add(64)
}

/// Converts a DXBC `u#` UAV hidden atomic counter into its fixed Set 0 SPIR-V binding index.
pub const fn spirv_binding_for_uav_counter(slot: u32) -> u32 {
    slot.saturating_add(84)
}

/// Set 0 SPIR-V binding index for SM 6.6 `ResourceDescriptorHeap[]` sampled 2D images.
pub const SPIRV_BINDING_BINDLESS_TEX_ARRAY: u32 = 80;
/// Set 0 SPIR-V binding index for SM 6.6 `ResourceDescriptorHeap[]` byte-address / structured buffers.
pub const SPIRV_BINDING_BINDLESS_BUF_ARRAY: u32 = 81;
/// Set 0 SPIR-V binding index for SM 6.6 `SamplerDescriptorHeap[]` samplers.
pub const SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY: u32 = 82;
/// Set 0 SPIR-V binding index for SM 6.6 `ResourceDescriptorHeap[]` storage images (`RWTexture2D`).
pub const SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY: u32 = 83;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Sm5ResDim {
    Buffer,
    Tex1D,
    Tex2D,
    Tex2DMS,
    Tex3D,
    TexCube,
    Tex1DArray,
    Tex2DArray,
    Tex2DMSArray,
    TexCubeArray,
}

impl Sm5ResDim {
    fn from_dcl_token(op_tok: u32) -> Self {
        match (op_tok >> 11) & 0x1F {
            1 => Self::Buffer,
            2 => Self::Tex1D,
            3 => Self::Tex2D,
            4 => Self::Tex2DMS,
            5 => Self::Tex3D,
            6 => Self::TexCube,
            7 => Self::Tex1DArray,
            8 => Self::Tex2DArray,
            9 => Self::Tex2DMSArray,
            10 => Self::TexCubeArray,
            _ => Self::Tex2D,
        }
    }

    fn spv_dim_arrayed_ms(self) -> (u32, u32, u32) {
        match self {
            Self::Buffer => (5, 0, 0),
            Self::Tex1D => (0, 0, 0),
            Self::Tex2D => (1, 0, 0),
            Self::Tex2DMS => (1, 0, 1),
            Self::Tex3D => (2, 0, 0),
            Self::TexCube => (3, 0, 0),
            Self::Tex1DArray => (0, 1, 0),
            Self::Tex2DArray => (1, 1, 0),
            Self::Tex2DMSArray => (1, 1, 1),
            Self::TexCubeArray => (3, 1, 0),
        }
    }

    fn sample_coord_comps(self) -> usize {
        match self {
            Self::Buffer | Self::Tex1D => 1,
            Self::Tex2D | Self::Tex2DMS | Self::Tex1DArray => 2,
            Self::Tex3D | Self::TexCube | Self::Tex2DArray | Self::Tex2DMSArray => 3,
            Self::TexCubeArray => 4,
        }
    }

    fn grad_comps(self) -> usize {
        match self {
            Self::Buffer | Self::Tex1D | Self::Tex1DArray => 1,
            Self::Tex2D | Self::Tex2DMS | Self::Tex2DArray | Self::Tex2DMSArray => 2,
            Self::Tex3D | Self::TexCube | Self::TexCubeArray => 3,
        }
    }

    fn offset_comps(self) -> Option<usize> {
        match self {
            Self::Tex1D | Self::Tex1DArray => Some(1),
            Self::Tex2D | Self::Tex2DMS | Self::Tex2DArray | Self::Tex2DMSArray => Some(2),
            Self::Tex3D => Some(3),
            Self::Buffer | Self::TexCube | Self::TexCubeArray => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Sm5RetKind {
    F32,
    S32,
    U32,
}

impl Sm5RetKind {
    fn from_ret_word(w: u32) -> Self {
        match w & 0xF {
            3 => Self::S32,
            4 => Self::U32,
            _ => Self::F32,
        }
    }

    fn reg_val_kind(self) -> RegValKind {
        match self {
            Self::F32 => RegValKind::F32,
            Self::S32 => RegValKind::S32,
            Self::U32 => RegValKind::U32Raw,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Sm5TexDecl {
    dim: Sm5ResDim,
    ret: Sm5RetKind,
}

#[derive(Debug, Clone)]
struct ProgramDecls {
    is_sm51: bool,
    workgroup_size: [u32; 3],
    num_temps: usize,
    indexable_temps: BTreeMap<u32, (u32, u32)>,
    icb_data: Vec<[u32; 4]>,
    cb_slots: BTreeMap<(u32, u32), u32>,
    cb_arrays: BTreeMap<u32, (u32, u32, u32, u32)>, // sym_id -> (space, lo, hi, vec4s)
    tex_srvs: BTreeMap<(u32, u32), Sm5TexDecl>,
    tex_srv_arrays: BTreeMap<u32, (u32, u32, u32, Sm5TexDecl)>, // sym_id -> (space, lo, hi, decl)
    accel_srvs: BTreeSet<(u32, u32)>,
    accel_srv_arrays: BTreeMap<u32, (u32, u32, u32)>, // sym_id -> (space, lo, hi)
    ray_query_ids: BTreeSet<u32>,
    clip_dist_out_slots: BTreeMap<u32, (u8, u32)>, // reg -> (mask, base_idx)
    clip_dist_out_count: u32,
    cull_dist_out_slots: BTreeMap<u32, (u8, u32)>, // reg -> (mask, base_idx)
    cull_dist_out_count: u32,
    clip_dist_in_slots: BTreeMap<u32, (u8, u32)>, // reg -> (mask, base_idx)
    clip_dist_in_count: u32,
    cull_dist_in_slots: BTreeMap<u32, (u8, u32)>, // reg -> (mask, base_idx)
    cull_dist_in_count: u32,
    struct_srvs: BTreeMap<(u32, u32), u32>,
    struct_srv_arrays: BTreeMap<u32, (u32, u32, u32, u32, bool)>, // sym_id -> (space, lo, hi, stride, is_raw)
    raw_srvs: BTreeSet<(u32, u32)>,
    vec4_struct_srvs: BTreeSet<(u32, u32)>,
    samplers: BTreeMap<(u32, u32), bool>,
    sampler_arrays: BTreeMap<u32, (u32, u32, bool)>,
    uses_sampler_array: bool,
    uav_strides: BTreeMap<(u32, u32), u32>,
    uav_buf_arrays: BTreeMap<u32, (u32, u32, u32, u32, bool)>, // sym_id -> (space, lo, hi, stride, is_raw)
    uav_counter_slots: BTreeSet<(u32, u32)>,
    raw_uavs: BTreeSet<(u32, u32)>,
    uav_typed: BTreeMap<(u32, u32), Sm5TexDecl>,
    uav_img_arrays: BTreeMap<u32, (u32, u32, u32, Sm5TexDecl)>, // sym_id -> (space, lo, hi, decl)
    atomic_uav_imgs: BTreeSet<(u32, u32)>,
    atomic64_uav_imgs: BTreeSet<(u32, u32)>,
    atomic_uav_img_arrays: BTreeSet<u32>,
    atomic64_uav_img_arrays: BTreeSet<u32>,
    coherent_uavs: BTreeSet<(u32, u32)>,
    coherent_uav_arrays: BTreeSet<u32>,
    force_early_depth_stencil: bool,
    cb_id_space: BTreeMap<u32, u32>,
    srv_id_space: BTreeMap<u32, u32>,
    sampler_id_space: BTreeMap<u32, u32>,
    uav_id_space: BTreeMap<u32, u32>,
    tgsm_decls: BTreeMap<u32, (u32, u32)>,
    raw_tgsms: BTreeSet<u32>,
    input_regs: BTreeMap<u32, InRegInfo>,
    output_regs: BTreeMap<u32, OutRegInfo>,
    uses_depth_out: bool,
    depth_out_mode: u8, // 0=none, 1=replace, 2=greater, 3=less
    uses_coverage_in: bool,
    uses_coverage_out: bool,
    uses_stencil_ref_out: bool,
    uses_sample_rate_shading: bool,
    uses_eval_ops: bool,
    uses_min_lod: bool,
    uses_barycentrics: bool,
    uses_vertex_id: Option<(u32, u8)>,
    uses_instance_id: Option<(u32, u8)>,
    uses_view_id: Option<(u32, u8)>,
    uses_per_primitive: bool,
    uses_global_id: bool,
    uses_group_id: bool,
    uses_local_id: bool,
    uses_local_index: bool,
    uses_subgroup: bool,
    uses_subgroup_vote: bool,
    uses_subgroup_arithmetic: bool,
    uses_subgroup_ballot: bool,
    uses_subgroup_shuffle: bool,
    uses_subgroup_quad: bool,
    uses_deriv_ops: bool,
    uses_wmp_u32: bool,
    uses_wmp_f32: bool,
    uses_wmp_u64: bool,
    uses_wmp_f64: bool,
    uses_wave_match: bool,
    uses_int64_atomics: bool,
    uav_buf_u64_keys: BTreeSet<(u32, u32)>,
    tgsm_u64_slots: BTreeSet<u32>,
    uses_subgroup_size: bool,
    uses_subgroup_lane_id: bool,
    gs_input_primitive: u32,
    gs_output_topology: u32,
    gs_max_vertex_count: u32,
    gs_instance_count: u32,
    uses_gs_instance_id: bool,
    hs_meta: Option<crate::tessellation::HullShaderMetadata>,
    ds_meta: Option<crate::tessellation::DomainShaderMetadata>,
    uses_primitive_id: bool,
    uses_fork_or_join_id: bool,
    ds_patch_const_in_regs: BTreeMap<u32, InRegInfo>,
    hs_patch_const_out_regs: BTreeMap<u32, OutRegInfo>,
}

#[derive(Debug, Clone)]
struct InRegInfo {
    is_sys_pos: bool,
    is_vertex_id: bool,
    is_instance_id: bool,
    is_view_id: bool,
    is_per_primitive: bool,
    is_front_face: bool,
    is_sample_index: bool,
    is_barycentrics: bool,
    is_layer: bool,
    is_viewport_index: bool,
    is_prim_id: bool,
    is_clip_dist: bool,
    is_cull_dist: bool,
    interp_mode: u8, // D3D10_SB_INTERPOLATION_MODE: 1=const, 2=lin, 3=lin_centroid, 4=nopersp, 5=nopersp_centroid, 6=lin_sample, 7=nopersp_sample
    mask: u8,
    component_type: u32,
    tess_factor_comps: [Option<(bool, u32)>; 4],
    has_non_tess_patch_input: bool,
}

impl InRegInfo {
    fn has_outer_tess_factor(&self) -> bool {
        self.tess_factor_comps
            .iter()
            .any(|c| matches!(c, Some((false, _))))
    }

    fn has_inner_tess_factor(&self) -> bool {
        self.tess_factor_comps
            .iter()
            .any(|c| matches!(c, Some((true, _))))
    }

    fn is_tess_factor_only(&self) -> bool {
        self.tess_factor_comps.iter().any(Option::is_some) && !self.has_non_tess_patch_input
    }
}

impl Default for InRegInfo {
    fn default() -> Self {
        Self {
            is_sys_pos: false,
            is_vertex_id: false,
            is_instance_id: false,
            is_view_id: false,
            is_per_primitive: false,
            is_front_face: false,
            is_sample_index: false,
            is_barycentrics: false,
            is_layer: false,
            is_viewport_index: false,
            is_prim_id: false,
            is_clip_dist: false,
            is_cull_dist: false,
            interp_mode: 0,
            mask: 0,
            component_type: 3,
            tess_factor_comps: [None; 4],
            has_non_tess_patch_input: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct OutRegInfo {
    is_sys_pos: bool,
    is_layer: bool,
    is_viewport_index: bool,
    is_prim_id: bool,
    is_clip_dist: bool,
    is_cull_dist: bool,
    clip_cull_mask: u8,
    mask: u8,
    tess_factor_comps: [Option<(bool, u32)>; 4],
    has_non_tess_patch_output: bool,
}

impl OutRegInfo {
    fn has_inner_tess_factor(&self) -> bool {
        self.tess_factor_comps
            .iter()
            .any(|c| matches!(c, Some((true, _))))
    }

    fn is_tess_factor_only(&self) -> bool {
        self.tess_factor_comps.iter().any(Option::is_some) && !self.has_non_tess_patch_output
    }
}

/// Maps an SM5 `SHEX` `D3D10_SB_NAME` tessellation factor token (`11..=22`) to `(is_inner, idx)`.
fn tess_factor_from_sb_name(sv: u32) -> Option<(bool, u32)> {
    match sv {
        11 => Some((false, 0)), // finalQuadUeq0EdgeTessFactor
        12 => Some((false, 1)), // finalQuadVeq0EdgeTessFactor
        13 => Some((false, 2)), // finalQuadUeq1EdgeTessFactor
        14 => Some((false, 3)), // finalQuadVeq1EdgeTessFactor
        15 => Some((true, 0)),  // finalQuadUInsideTessFactor
        16 => Some((true, 1)),  // finalQuadVInsideTessFactor
        17 => Some((false, 0)), // finalTriUeq0EdgeTessFactor
        18 => Some((false, 1)), // finalTriVeq0EdgeTessFactor
        19 => Some((false, 2)), // finalTriWeq0EdgeTessFactor
        20 => Some((true, 0)),  // finalTriInsideTessFactor
        21 => Some((false, 0)), // finalLineDetailTessFactor
        22 => Some((false, 1)), // finalLineDensityTessFactor
        _ => None,
    }
}

fn assign_tess_factor_comps(slots: &mut [Option<(bool, u32)>; 4], write_mask: u8, sv: u32) -> bool {
    let Some((is_inner, base_idx)) = tess_factor_from_sb_name(sv) else {
        return false;
    };
    let mask = if write_mask == 0 {
        0x1
    } else {
        write_mask & 0xF
    };
    let max_idx = if is_inner { 1u32 } else { 3u32 };
    let mut offset = 0u32;
    for (comp, slot) in slots.iter_mut().enumerate() {
        if (mask & (1u8 << comp)) != 0 {
            if slot.is_none() {
                *slot = Some((is_inner, base_idx.saturating_add(offset).min(max_idx)));
            }
            offset = offset.saturating_add(1);
        }
    }
    true
}

fn collect_decls(container: &DxbcContainer, prog: &Sm5Program) -> Result<ProgramDecls, AlError> {
    let stage = prog.stage.to_shader_stage().map_err(|msg| {
        AlError::new(
            ErrorKind::Unsupported,
            "shader::dxbc",
            format!("DXBC stage `{msg}` not supported for SPIR-V lowering"),
        )
    })?;

    let is_sm51 = prog.sm_major > 5 || (prog.sm_major == 5 && prog.sm_minor >= 1);
    let mut workgroup_size = [1u32, 1, 1];
    let mut num_temps = 0usize;
    let mut indexable_temps: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut icb_data: Vec<[u32; 4]> = Vec::new();
    let mut cb_slots = BTreeMap::new();
    let mut cb_arrays_all: BTreeMap<u32, (u32, u32, u32, u32)> = BTreeMap::new();
    let mut dyn_cb_syms: BTreeSet<u32> = BTreeSet::new();
    let mut tex_srvs = BTreeMap::new();
    let mut tex_srv_arrays_all: BTreeMap<u32, (u32, u32, u32, Sm5TexDecl)> = BTreeMap::new();
    let mut accel_srvs = BTreeSet::new();
    let mut accel_srv_arrays_all: BTreeMap<u32, (u32, u32, u32)> = BTreeMap::new();
    let mut ray_query_ids = BTreeSet::new();
    let mut struct_srvs = BTreeMap::new();
    let mut struct_srv_arrays_all: BTreeMap<u32, (u32, u32, u32, u32, bool)> = BTreeMap::new();
    let mut raw_srvs = BTreeSet::new();
    let mut samplers = BTreeMap::new();
    let mut sampler_arrays = BTreeMap::new();
    let mut uses_sampler_array = false;
    let mut uav_strides = BTreeMap::new();
    let mut uav_buf_arrays_all: BTreeMap<u32, (u32, u32, u32, u32, bool)> = BTreeMap::new();
    let mut uav_counter_slots = BTreeSet::new();
    let mut raw_uavs = BTreeSet::new();
    let mut uav_typed = BTreeMap::new();
    let mut uav_img_arrays_all: BTreeMap<u32, (u32, u32, u32, Sm5TexDecl)> = BTreeMap::new();
    let mut atomic_uav_imgs = BTreeSet::new();
    let mut atomic64_uav_imgs = BTreeSet::new();
    let mut atomic_uav_img_arrays = BTreeSet::new();
    let mut atomic64_uav_img_arrays = BTreeSet::new();
    let mut coherent_uavs = BTreeSet::new();
    let mut coherent_uav_arrays = BTreeSet::new();
    let mut force_early_depth_stencil = false;
    let mut dyn_srv_syms: BTreeSet<u32> = BTreeSet::new();
    let mut dyn_uav_syms: BTreeSet<u32> = BTreeSet::new();
    let mut cb_id_space = BTreeMap::new();
    let mut srv_id_space = BTreeMap::new();
    let mut sampler_id_space = BTreeMap::new();
    let mut uav_id_space = BTreeMap::new();
    let mut tgsm_decls = BTreeMap::new();
    let mut raw_tgsms = BTreeSet::new();
    let mut input_regs: BTreeMap<u32, InRegInfo> = BTreeMap::new();
    let mut output_regs: BTreeMap<u32, OutRegInfo> = BTreeMap::new();
    let mut uses_depth_out = false;
    let mut depth_out_mode = 0u8;
    let mut uses_coverage_in = false;
    let mut uses_coverage_out = false;
    let mut uses_stencil_ref_out = false;
    let mut uses_sample_rate_shading = false;
    let mut uses_eval_ops = false;
    let mut uses_min_lod = false;
    let mut uses_barycentrics = false;
    let mut uses_vertex_id = None;
    let mut uses_instance_id = None;
    let mut uses_view_id = None;
    let mut uses_per_primitive = false;
    let mut uses_global_id = false;
    let mut uses_group_id = false;
    let mut uses_local_id = false;
    let mut uses_local_index = false;
    let mut uses_subgroup = false;
    let mut uses_subgroup_vote = false;
    let mut uses_subgroup_arithmetic = false;
    let mut uses_subgroup_ballot = false;
    let mut uses_subgroup_shuffle = false;
    let mut uses_subgroup_quad = false;
    let mut uses_deriv_ops = false;
    let mut uses_wmp_u32 = false;
    let mut uses_wmp_f32 = false;
    let mut uses_wmp_u64 = false;
    let mut uses_wmp_f64 = false;
    let mut uses_wave_match = false;
    let mut uses_int64_atomics = false;
    let mut uav_buf_u64_keys: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut tgsm_u64_slots: BTreeSet<u32> = BTreeSet::new();
    let mut uses_subgroup_size = false;
    let mut uses_subgroup_lane_id = false;
    let mut gs_input_primitive = 1u32;
    let mut gs_output_topology = 5u32;
    let mut gs_max_vertex_count = 4u32;
    let mut gs_instance_count = None;
    let mut declares_gs_instance_id = false;
    let mut uses_gs_instance_id = false;
    let is_sm5_gs = stage == ShaderStage::Geometry && prog.sm_major == 5;
    let hs_meta = if stage == ShaderStage::Hull {
        Some(crate::tessellation::parse_sm5_hull_metadata(prog)?)
    } else {
        None
    };
    let ds_meta = if stage == ShaderStage::Domain {
        Some(crate::tessellation::parse_sm5_domain_metadata(prog)?)
    } else {
        None
    };
    let mut uses_primitive_id = false;
    let mut uses_fork_or_join_id = false;
    let mut ds_patch_const_in_regs: BTreeMap<u32, InRegInfo> = BTreeMap::new();
    let mut hs_patch_const_out_regs: BTreeMap<u32, OutRegInfo> = BTreeMap::new();
    let mut hs_in_patch_phase = false;

    for sig in &container.input_signature {
        if sig.system_value_type == 66 || sig.semantic_name.eq_ignore_ascii_case("SV_Coverage") {
            uses_coverage_in = true;
            continue;
        }
        let e = input_regs.entry(sig.register).or_default();
        e.mask |= sig.mask;
        if matches!(sig.component_type, 1..=3) {
            e.component_type = sig.component_type;
        }
        if sig.system_value_type == 1 {
            e.is_sys_pos = true;
        } else if sig.system_value_type == 6 {
            e.is_vertex_id = true;
        } else if sig.system_value_type == 8 {
            e.is_instance_id = true;
        } else if sig.system_value_type == 27 || sig.semantic_name.eq_ignore_ascii_case("SV_ViewID")
        {
            e.is_view_id = true;
        } else if sig.system_value_type == 9
            || sig.semantic_name.eq_ignore_ascii_case("SV_IsFrontFace")
        {
            e.is_front_face = true;
        } else if sig.system_value_type == 10
            || sig.semantic_name.eq_ignore_ascii_case("SV_SampleIndex")
        {
            e.is_sample_index = true;
            uses_sample_rate_shading = true;
        } else if (sig.system_value_type == 4
            || sig
                .semantic_name
                .eq_ignore_ascii_case("SV_RenderTargetArrayIndex"))
            && stage == ShaderStage::Fragment
        {
            e.is_layer = true;
        } else if (sig.system_value_type == 5
            || sig
                .semantic_name
                .eq_ignore_ascii_case("SV_ViewportArrayIndex"))
            && stage == ShaderStage::Fragment
        {
            e.is_viewport_index = true;
        } else if (sig.system_value_type == 7
            || sig.semantic_name.eq_ignore_ascii_case("SV_PrimitiveID"))
            && stage == ShaderStage::Fragment
        {
            e.is_prim_id = true;
            uses_primitive_id = true;
        } else if (sig.system_value_type == 23
            || sig.semantic_name.eq_ignore_ascii_case("SV_Barycentrics"))
            && stage == ShaderStage::Fragment
        {
            e.is_barycentrics = true;
            uses_barycentrics = true;
        }
    }
    for sig in &container.output_signature {
        // Spec: d3dcommon.h D3D_NAME_DEPTH = 65, D3D_NAME_COVERAGE = 66,
        // D3D_NAME_DEPTH_GREATER_EQUAL = 67, D3D_NAME_DEPTH_LESS_EQUAL = 68,
        // D3D_NAME_STENCIL_REF = 69.
        if sig.system_value_type == 65 || sig.semantic_name.eq_ignore_ascii_case("SV_Depth") {
            uses_depth_out = true;
            if depth_out_mode == 0 {
                depth_out_mode = 1;
            }
            continue;
        }
        if sig.system_value_type == 67
            || sig
                .semantic_name
                .eq_ignore_ascii_case("SV_DepthGreaterEqual")
        {
            uses_depth_out = true;
            depth_out_mode = 2;
            continue;
        }
        if sig.system_value_type == 68
            || sig.semantic_name.eq_ignore_ascii_case("SV_DepthLessEqual")
        {
            uses_depth_out = true;
            depth_out_mode = 3;
            continue;
        }
        if sig.system_value_type == 66 || sig.semantic_name.eq_ignore_ascii_case("SV_Coverage") {
            uses_coverage_out = true;
            continue;
        }
        if sig.system_value_type == 69 || sig.semantic_name.eq_ignore_ascii_case("SV_StencilRef") {
            uses_stencil_ref_out = true;
            continue;
        }
        let e = output_regs.entry(sig.register).or_default();
        e.mask |= sig.mask;
        if sig.system_value_type == 1 {
            e.is_sys_pos = true;
        } else if (sig.system_value_type == 4
            || sig
                .semantic_name
                .eq_ignore_ascii_case("SV_RenderTargetArrayIndex"))
            && matches!(
                stage,
                ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
            )
        {
            e.is_layer = true;
        } else if (sig.system_value_type == 5
            || sig
                .semantic_name
                .eq_ignore_ascii_case("SV_ViewportArrayIndex"))
            && matches!(
                stage,
                ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
            )
        {
            e.is_viewport_index = true;
        } else if (sig.system_value_type == 7
            || sig.semantic_name.eq_ignore_ascii_case("SV_PrimitiveID"))
            && stage == ShaderStage::Geometry
        {
            e.is_prim_id = true;
        }
    }

    for insn in &prog.instructions {
        match insn.opcode {
            Sm5Opcode::DclTemps => {
                if let Some(&n) = insn.scalar_args.first() {
                    if n > 4096 {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("SM5 dcl_temps count {n} exceeds 4096 limit"),
                        ));
                    }
                    num_temps = num_temps.max(n as usize);
                }
            }
            Sm5Opcode::DclIndexableTemp => {
                if insn.scalar_args.len() >= 3 {
                    let slot = insn.scalar_args[0];
                    let num_regs = insn.scalar_args[1];
                    let num_comps = insn.scalar_args[2];
                    if slot >= 4096 || num_regs == 0 || num_regs > 4096 {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!(
                                "SM5 dcl_indexableTemp x{slot}[{num_regs}] exceeds safety limit"
                            ),
                        ));
                    }
                    let entry = indexable_temps.entry(slot).or_insert((0, 0));
                    entry.0 = entry.0.max(num_regs);
                    entry.1 = entry.1.max(num_comps.clamp(1, 4));
                    let total_x_regs: u64 = indexable_temps
                        .values()
                        .map(|&(regs, _)| u64::from(regs))
                        .sum();
                    if total_x_regs > 16_384 {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!(
                                "SM5 cumulative dcl_indexableTemp registers ({total_x_regs}) exceeds 16384 safety limit"
                            ),
                        ));
                    }
                }
            }
            Sm5Opcode::CustomData => {
                if let Some(&hdr) = insn.raw_words.first() {
                    let class = (hdr >> 11) & 0x1F_FFFF;
                    // D3D10_SB_CUSTOMDATA_DCL_IMMEDIATE_CONSTANT_BUFFER = 3
                    if class == 3 && insn.raw_words.len() >= 2 {
                        let data = &insn.raw_words[2..];
                        if data.len() % 4 != 0 || data.len() > 4096 * 4 {
                            return Err(AlError::parse(
                                "shader::dxbc",
                                format!(
                                    "invalid SM5 immediate constant buffer length {}",
                                    data.len()
                                ),
                            ));
                        }
                        icb_data.clear();
                        for chunk in data.chunks_exact(4) {
                            icb_data.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        }
                    }
                }
            }
            Sm5Opcode::DclThreadGroup if insn.scalar_args.len() >= 3 => {
                workgroup_size = [
                    insn.scalar_args[0].max(1),
                    insn.scalar_args[1].max(1),
                    insn.scalar_args[2].max(1),
                ];
            }
            Sm5Opcode::DclGsInputPrimitive => {
                let prim = (insn.raw_words.first().copied().unwrap_or(0) >> 11) & 0x3F;
                if prim != 0 {
                    gs_input_primitive = prim;
                }
            }
            Sm5Opcode::DclOutputTopology => {
                let topo = (insn.raw_words.first().copied().unwrap_or(0) >> 11) & 0x3F;
                if topo != 0 {
                    gs_output_topology = topo;
                }
            }
            Sm5Opcode::DclMaxOutputVertexCount => {
                if let Some(&n) = insn.scalar_args.first() {
                    gs_max_vertex_count = n.max(1);
                }
            }
            Sm5Opcode::DclGsInstanceCount => {
                // Spec: https://github.com/microsoft/DirectX-Headers/blob/main/include/directx/D3D12TokenizedProgramFormat.hpp#L1857-L1869
                // Spec: https://learn.microsoft.com/windows/win32/direct3dhlsl/dcl-input-vgsinstanceid--sm5---asm-
                if !is_sm5_gs || gs_instance_count.is_some() {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "dcl_gs_instance_count is allowed once in an SM5 geometry shader",
                    ));
                }
                match insn.scalar_args.as_slice() {
                    &[n @ 1..=32] if insn.raw_words.len() == 2 => gs_instance_count = Some(n),
                    _ => {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "dcl_gs_instance_count expects one count in 1..=32",
                        ))
                    }
                }
            }
            Sm5Opcode::DclGlobalFlags => {
                // D3D11_SB_GLOBAL_FLAG_FORCE_EARLY_DEPTH_STENCIL = (1 << 13)
                let raw_tok = insn.raw_words.first().copied().unwrap_or(0);
                if (raw_tok & (1 << 13)) != 0 {
                    force_early_depth_stencil = true;
                }
            }
            Sm5Opcode::DclConstantBuffer => {
                if let Some(op) = insn.operands.first() {
                    if is_sm51 && op.indices.len() >= 3 {
                        let sym_id = op.indices[0];
                        let lo = op.indices[1];
                        let hi_raw = op.indices[2].max(lo);
                        let hi = hi_raw.min(lo.saturating_add(63));
                        let vec4s = insn.scalar_args.first().copied().unwrap_or(1).max(1);
                        let space = insn.scalar_args.last().copied().unwrap_or(0);
                        cb_id_space.insert(sym_id, space);
                        if hi_raw > lo {
                            cb_arrays_all.insert(sym_id, (space, lo, hi_raw, vec4s));
                        }
                        for reg in lo..=hi {
                            let entry = cb_slots.entry((space, reg)).or_insert(1);
                            *entry = (*entry).max(vec4s);
                        }
                    } else {
                        let slot = op.indices.first().copied().unwrap_or(0);
                        let vec4s = op.indices.get(1).copied().unwrap_or(1).max(1);
                        let entry = cb_slots.entry((0, slot)).or_insert(1);
                        *entry = (*entry).max(vec4s);
                    }
                }
            }
            Sm5Opcode::DclResource => {
                if let Some(op) = insn.operands.first() {
                    let op_tok = insn.raw_words.first().copied().unwrap_or(0);
                    let dim_raw = (op_tok >> 11) & 0x1F;
                    if dim_raw == crate::dxbc::SM5_RES_DIM_ACCELERATION_STRUCTURE {
                        if is_sm51 && op.indices.len() >= 3 {
                            let sym_id = op.indices[0];
                            let lo = op.indices[1];
                            let hi_raw = op.indices[2].max(lo);
                            let hi = hi_raw.min(lo.saturating_add(63));
                            let space = insn.scalar_args.last().copied().unwrap_or(0);
                            srv_id_space.insert(sym_id, space);
                            if hi_raw > lo {
                                accel_srv_arrays_all.insert(sym_id, (space, lo, hi_raw));
                            }
                            for reg in lo..=hi {
                                accel_srvs.insert((space, reg));
                            }
                        } else {
                            let slot = op.indices.first().copied().unwrap_or(0);
                            accel_srvs.insert((0, slot));
                        }
                    } else {
                        let dim = Sm5ResDim::from_dcl_token(op_tok);
                        let ret = Sm5RetKind::from_ret_word(
                            insn.scalar_args.first().copied().unwrap_or(0x5555),
                        );
                        if is_sm51 && op.indices.len() >= 3 {
                            let sym_id = op.indices[0];
                            let lo = op.indices[1];
                            let hi_raw = op.indices[2].max(lo);
                            let hi = hi_raw.min(lo.saturating_add(63));
                            let space = insn.scalar_args.last().copied().unwrap_or(0);
                            srv_id_space.insert(sym_id, space);
                            if hi_raw > lo {
                                tex_srv_arrays_all
                                    .insert(sym_id, (space, lo, hi_raw, Sm5TexDecl { dim, ret }));
                            }
                            for reg in lo..=hi {
                                tex_srvs.insert((space, reg), Sm5TexDecl { dim, ret });
                            }
                        } else {
                            let slot = op.indices.first().copied().unwrap_or(0);
                            tex_srvs.insert((0, slot), Sm5TexDecl { dim, ret });
                        }
                    }
                }
            }
            Sm5Opcode::DclResourceRaw => {
                if let Some(op) = insn.operands.first() {
                    if is_sm51 && op.indices.len() >= 3 {
                        let sym_id = op.indices[0];
                        let lo = op.indices[1];
                        let hi_raw = op.indices[2].max(lo);
                        let hi = hi_raw.min(lo.saturating_add(63));
                        let space = insn.scalar_args.last().copied().unwrap_or(0);
                        srv_id_space.insert(sym_id, space);
                        if hi_raw > lo {
                            struct_srv_arrays_all.insert(sym_id, (space, lo, hi_raw, 4, true));
                        }
                        for reg in lo..=hi {
                            struct_srvs.insert((space, reg), 4);
                            raw_srvs.insert((space, reg));
                        }
                    } else {
                        let slot = op.indices.first().copied().unwrap_or(0);
                        struct_srvs.insert((0, slot), 4);
                        raw_srvs.insert((0, slot));
                    }
                }
            }
            Sm5Opcode::DclResourceStructured => {
                if let Some(op) = insn.operands.first() {
                    let stride = insn.scalar_args.first().copied().unwrap_or(16).max(2);
                    if is_sm51 && op.indices.len() >= 3 {
                        let sym_id = op.indices[0];
                        let lo = op.indices[1];
                        let hi_raw = op.indices[2].max(lo);
                        let hi = hi_raw.min(lo.saturating_add(63));
                        let space = insn.scalar_args.last().copied().unwrap_or(0);
                        srv_id_space.insert(sym_id, space);
                        if hi_raw > lo {
                            struct_srv_arrays_all
                                .insert(sym_id, (space, lo, hi_raw, stride, false));
                        }
                        for reg in lo..=hi {
                            struct_srvs.insert((space, reg), stride);
                        }
                    } else {
                        let slot = op.indices.first().copied().unwrap_or(0);
                        struct_srvs.insert((0, slot), stride);
                    }
                }
            }
            Sm5Opcode::DclUavTyped => {
                if let Some(op) = insn.operands.first() {
                    let raw_tok = insn.raw_words.first().copied().unwrap_or(0);
                    let dim = Sm5ResDim::from_dcl_token(raw_tok);
                    let is_coherent = (raw_tok & (1 << 16)) != 0;
                    let ret = Sm5RetKind::from_ret_word(
                        insn.scalar_args.first().copied().unwrap_or(0x5555),
                    );
                    if is_sm51 && op.indices.len() >= 3 {
                        let sym_id = op.indices[0];
                        let lo = op.indices[1];
                        let hi_raw = op.indices[2].max(lo);
                        let hi = hi_raw.min(lo.saturating_add(63));
                        let space = insn.scalar_args.last().copied().unwrap_or(0);
                        uav_id_space.insert(sym_id, space);
                        if hi_raw > lo {
                            uav_img_arrays_all
                                .insert(sym_id, (space, lo, hi_raw, Sm5TexDecl { dim, ret }));
                            if is_coherent {
                                coherent_uav_arrays.insert(sym_id);
                            }
                        }
                        for reg in lo..=hi {
                            uav_typed.insert((space, reg), Sm5TexDecl { dim, ret });
                            if is_coherent {
                                coherent_uavs.insert((space, reg));
                            }
                        }
                    } else {
                        let slot = op.indices.first().copied().unwrap_or(0);
                        uav_typed.insert((0, slot), Sm5TexDecl { dim, ret });
                        if is_coherent {
                            coherent_uavs.insert((0, slot));
                        }
                    }
                }
            }
            Sm5Opcode::DclUavRaw => {
                if let Some(op) = insn.operands.first() {
                    let is_coherent =
                        (insn.raw_words.first().copied().unwrap_or(0) & (1 << 16)) != 0;
                    if is_sm51 && op.indices.len() >= 3 {
                        let sym_id = op.indices[0];
                        let lo = op.indices[1];
                        let hi_raw = op.indices[2].max(lo);
                        let hi = hi_raw.min(lo.saturating_add(63));
                        let space = insn.scalar_args.last().copied().unwrap_or(0);
                        uav_id_space.insert(sym_id, space);
                        if hi_raw > lo {
                            uav_buf_arrays_all.insert(sym_id, (space, lo, hi_raw, 4, true));
                            if is_coherent {
                                coherent_uav_arrays.insert(sym_id);
                            }
                        }
                        for reg in lo..=hi {
                            uav_strides.insert((space, reg), 4);
                            raw_uavs.insert((space, reg));
                            if is_coherent {
                                coherent_uavs.insert((space, reg));
                            }
                        }
                    } else {
                        let slot = op.indices.first().copied().unwrap_or(0);
                        uav_strides.insert((0, slot), 4);
                        raw_uavs.insert((0, slot));
                        if is_coherent {
                            coherent_uavs.insert((0, slot));
                        }
                    }
                }
            }
            Sm5Opcode::DclUavStructured => {
                if let Some(op) = insn.operands.first() {
                    let is_coherent =
                        (insn.raw_words.first().copied().unwrap_or(0) & (1 << 16)) != 0;
                    let stride = insn.scalar_args.first().copied().unwrap_or(4).max(2);
                    if is_sm51 && op.indices.len() >= 3 {
                        let sym_id = op.indices[0];
                        let lo = op.indices[1];
                        let hi_raw = op.indices[2].max(lo);
                        let hi = hi_raw.min(lo.saturating_add(63));
                        let space = insn.scalar_args.last().copied().unwrap_or(0);
                        uav_id_space.insert(sym_id, space);
                        if hi_raw > lo {
                            uav_buf_arrays_all.insert(sym_id, (space, lo, hi_raw, stride, false));
                            if is_coherent {
                                coherent_uav_arrays.insert(sym_id);
                            }
                        }
                        for reg in lo..=hi {
                            uav_strides.insert((space, reg), stride);
                            if is_coherent {
                                coherent_uavs.insert((space, reg));
                            }
                        }
                    } else {
                        let slot = op.indices.first().copied().unwrap_or(0);
                        uav_strides.insert((0, slot), stride);
                        if is_coherent {
                            coherent_uavs.insert((0, slot));
                        }
                    }
                }
            }
            Sm5Opcode::DclTgsmRaw => {
                if let Some(op) = insn.operands.first() {
                    let slot = op.indices.first().copied().unwrap_or(0);
                    let byte_count = insn.scalar_args.first().copied().unwrap_or(4).max(4);
                    let word_count = byte_count.div_ceil(4).max(1);
                    tgsm_decls.insert(slot, (4, word_count));
                    raw_tgsms.insert(slot);
                }
            }
            Sm5Opcode::DclTgsmStructured => {
                if let Some(op) = insn.operands.first() {
                    let slot = op.indices.first().copied().unwrap_or(0);
                    let stride = insn.scalar_args.first().copied().unwrap_or(4).max(2);
                    let count = insn.scalar_args.get(1).copied().unwrap_or(1).max(1);
                    tgsm_decls.insert(slot, (stride, count));
                }
            }
            Sm5Opcode::DclSampler => {
                if let Some(op) = insn.operands.first() {
                    let is_cmp = ((insn.raw_words.first().copied().unwrap_or(0) >> 11) & 0xF) == 1;
                    if is_sm51 && op.indices.len() >= 3 {
                        let sym_id = op.indices[0];
                        let lo = op.indices[1];
                        let hi = op.indices[2].max(lo);
                        let space = insn.scalar_args.last().copied().unwrap_or(0);
                        sampler_id_space.insert(sym_id, space);
                        if hi > lo {
                            sampler_arrays.insert(sym_id, (space, lo, is_cmp));
                            uses_sampler_array = true;
                        } else {
                            samplers.insert((space, lo), is_cmp);
                        }
                    } else {
                        let slot = op.indices.first().copied().unwrap_or(0);
                        samplers.insert((0, slot), is_cmp);
                    }
                }
            }
            Sm5Opcode::Sample
            | Sm5Opcode::SampleL
            | Sm5Opcode::SampleD
            | Sm5Opcode::SampleB
            | Sm5Opcode::SampleC
            | Sm5Opcode::SampleCLz
            | Sm5Opcode::Gather4
            | Sm5Opcode::Gather4C
            | Sm5Opcode::Gather4Po
            | Sm5Opcode::Gather4PoC
            | Sm5Opcode::Gather4ConstOffsets
            | Sm5Opcode::Gather4ConstOffsetsC
            | Sm5Opcode::SparseGather4
            | Sm5Opcode::SparseGather4C
            | Sm5Opcode::SparseGather4Po
            | Sm5Opcode::SparseGather4PoC
            | Sm5Opcode::SparseGather4ConstOffsets
            | Sm5Opcode::SparseGather4ConstOffsetsC
            | Sm5Opcode::Lod => {
                let samp_idx = match insn.opcode {
                    Sm5Opcode::Gather4Po | Sm5Opcode::Gather4PoC | Sm5Opcode::SparseGather4 => 4,
                    Sm5Opcode::SparseGather4C => 4,
                    Sm5Opcode::SparseGather4Po | Sm5Opcode::SparseGather4PoC => 5,
                    Sm5Opcode::Gather4ConstOffsets | Sm5Opcode::Gather4ConstOffsetsC => 5,
                    Sm5Opcode::SparseGather4ConstOffsets
                    | Sm5Opcode::SparseGather4ConstOffsetsC => 6,
                    _ => 3,
                };
                if insn
                    .operands
                    .get(samp_idx)
                    .is_some_and(|op| op.rel_index.is_some())
                {
                    uses_sampler_array = true;
                }
                let min_lod_base = match insn.opcode {
                    Sm5Opcode::Sample => Some((4usize, stage == ShaderStage::Fragment)),
                    Sm5Opcode::SampleB | Sm5Opcode::SampleC => {
                        Some((5usize, stage == ShaderStage::Fragment))
                    }
                    Sm5Opcode::SampleD => Some((6usize, true)),
                    _ => None,
                };
                if let Some((base_ops, emits_min_lod_op)) = min_lod_base {
                    if emits_min_lod_op && insn.sample_min_lod_operand(base_ops).is_some() {
                        uses_min_lod = true;
                    }
                }
            }
            Sm5Opcode::SparseSample
            | Sm5Opcode::SparseSampleB
            | Sm5Opcode::SparseSampleD
            | Sm5Opcode::SparseSampleC => {
                let min_lod_base = match insn.opcode {
                    Sm5Opcode::SparseSample => (5usize, stage == ShaderStage::Fragment),
                    Sm5Opcode::SparseSampleB | Sm5Opcode::SparseSampleC => {
                        (6usize, stage == ShaderStage::Fragment)
                    }
                    Sm5Opcode::SparseSampleD => (7usize, true),
                    _ => unreachable!(),
                };
                if min_lod_base.1 && insn.sample_min_lod_operand(min_lod_base.0).is_some() {
                    uses_min_lod = true;
                }
            }
            Sm5Opcode::DclInput | Sm5Opcode::DclInputPs => {
                if let Some(op) = insn.operands.first() {
                    match op.reg_type {
                        Sm5RegType::ThreadId => uses_global_id = true,
                        Sm5RegType::ThreadGroupId => uses_group_id = true,
                        Sm5RegType::ThreadIdInGroup => uses_local_id = true,
                        Sm5RegType::ThreadIdInGroupFlattened => uses_local_index = true,
                        Sm5RegType::InputPrimitiveId => uses_primitive_id = true,
                        Sm5RegType::InputDomainPoint | Sm5RegType::OutputControlPointId => {}
                        Sm5RegType::InputForkInstanceId | Sm5RegType::InputJoinInstanceId => {
                            uses_fork_or_join_id = true
                        }
                        Sm5RegType::InputControlPoint => {
                            let reg = op.indices.get(1).copied().unwrap_or(0);
                            let e = input_regs.entry(reg).or_default();
                            e.mask |= op.write_mask.max(1);
                        }
                        Sm5RegType::InputPatchConstant if stage == ShaderStage::Domain => {
                            let reg = op.indices.first().copied().unwrap_or(0);
                            let e = ds_patch_const_in_regs.entry(reg).or_default();
                            e.mask |= op.write_mask.max(1);
                            e.has_non_tess_patch_input = true;
                        }
                        Sm5RegType::GsInstanceId => {
                            if insn.opcode != Sm5Opcode::DclInput || declares_gs_instance_id {
                                return Err(AlError::parse(
                                    "shader::dxbc",
                                    "invalid or duplicate dcl_input vGSInstanceID",
                                ));
                            }
                            declares_gs_instance_id = true;
                        }
                        Sm5RegType::InputCoverageMask => {
                            uses_coverage_in = true;
                        }
                        Sm5RegType::Input => {
                            let reg = if matches!(stage, ShaderStage::Geometry | ShaderStage::Hull)
                                && op.indices.len() >= 2
                            {
                                op.indices[1]
                            } else {
                                op.indices.first().copied().unwrap_or(0)
                            };
                            let e = input_regs.entry(reg).or_default();
                            e.mask |= op.write_mask.max(1);
                            if insn.opcode == Sm5Opcode::DclInputPs {
                                let interp = ((insn.raw_words.first().copied().unwrap_or(0) >> 11)
                                    & 0xF) as u8;
                                if interp == 8 {
                                    // Internal SM6 PS PerPrimitiveEXT + Flat marker token.
                                    e.is_per_primitive = true;
                                    e.interp_mode = 1;
                                    uses_per_primitive = true;
                                } else if interp != 0 {
                                    e.interp_mode = interp;
                                    if matches!(interp, 6 | 7) {
                                        uses_sample_rate_shading = true;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Sm5Opcode::DclInputSgv | Sm5Opcode::DclInputPsSgv => {
                if let Some(op) = insn.operands.first() {
                    if op.reg_type == Sm5RegType::Input {
                        let reg = if matches!(stage, ShaderStage::Geometry | ShaderStage::Hull)
                            && op.indices.len() >= 2
                        {
                            op.indices[1]
                        } else {
                            op.indices.first().copied().unwrap_or(0)
                        };
                        let sv = insn.scalar_args.first().copied().unwrap_or(0);
                        let e = input_regs.entry(reg).or_default();
                        e.mask |= op.write_mask.max(1);
                        if sv == 6 {
                            e.is_vertex_id = true;
                            uses_vertex_id = Some((reg, op.write_mask.max(1)));
                        } else if sv == 8 {
                            e.is_instance_id = true;
                            uses_instance_id = Some((reg, op.write_mask.max(1)));
                        } else if sv == 27 {
                            e.is_view_id = true;
                            uses_view_id = Some((reg, op.write_mask.max(1)));
                        } else if sv == 9 && stage == ShaderStage::Fragment {
                            e.is_front_face = true;
                        } else if sv == 10 && stage == ShaderStage::Fragment {
                            e.is_sample_index = true;
                            uses_sample_rate_shading = true;
                        } else if sv == 4 && stage == ShaderStage::Fragment {
                            e.is_layer = true;
                        } else if sv == 5 && stage == ShaderStage::Fragment {
                            e.is_viewport_index = true;
                        } else if sv == 7 && stage == ShaderStage::Fragment {
                            e.is_prim_id = true;
                            uses_primitive_id = true;
                        } else if sv == 23 && stage == ShaderStage::Fragment {
                            e.is_barycentrics = true;
                            uses_barycentrics = true;
                        }
                    }
                }
            }
            Sm5Opcode::HsDecls | Sm5Opcode::HsControlPointPhase => {
                hs_in_patch_phase = false;
            }
            Sm5Opcode::HsForkPhase | Sm5Opcode::HsJoinPhase => {
                hs_in_patch_phase = true;
            }
            Sm5Opcode::DclInputSiv | Sm5Opcode::DclInputPsSiv => {
                if let Some(op) = insn.operands.first() {
                    let sv = insn.scalar_args.first().copied().unwrap_or(0);
                    match op.reg_type {
                        Sm5RegType::Input => {
                            let reg = if matches!(stage, ShaderStage::Geometry | ShaderStage::Hull)
                                && op.indices.len() >= 2
                            {
                                op.indices[1]
                            } else {
                                op.indices.first().copied().unwrap_or(0)
                            };
                            let e = input_regs.entry(reg).or_default();
                            e.mask |= op.write_mask.max(1);
                            if sv == 1 {
                                e.is_sys_pos = true;
                            } else if sv == 2 {
                                e.is_clip_dist = true;
                            } else if sv == 3 {
                                e.is_cull_dist = true;
                            } else if sv == 4 && stage == ShaderStage::Fragment {
                                e.is_layer = true;
                            } else if sv == 5 && stage == ShaderStage::Fragment {
                                e.is_viewport_index = true;
                            } else if sv == 7 && stage == ShaderStage::Fragment {
                                e.is_prim_id = true;
                                uses_primitive_id = true;
                            } else if sv == 23 && stage == ShaderStage::Fragment {
                                e.is_barycentrics = true;
                                uses_barycentrics = true;
                                if insn.opcode == Sm5Opcode::DclInputPsSiv {
                                    let interp = ((insn.raw_words.first().copied().unwrap_or(0)
                                        >> 11)
                                        & 0xF)
                                        as u8;
                                    if interp != 0 {
                                        e.interp_mode = interp;
                                        if matches!(interp, 6 | 7) {
                                            uses_sample_rate_shading = true;
                                        }
                                    }
                                }
                            }
                        }
                        Sm5RegType::InputControlPoint => {
                            let reg = op.indices.get(1).copied().unwrap_or(0);
                            let e = input_regs.entry(reg).or_default();
                            e.mask |= op.write_mask.max(1);
                            if sv == 1 {
                                e.is_sys_pos = true;
                            }
                        }
                        Sm5RegType::InputPatchConstant if stage == ShaderStage::Domain => {
                            let reg = op.indices.first().copied().unwrap_or(0);
                            let e = ds_patch_const_in_regs.entry(reg).or_default();
                            e.mask |= op.write_mask.max(1);
                            if !assign_tess_factor_comps(
                                &mut e.tess_factor_comps,
                                op.write_mask,
                                sv,
                            ) {
                                e.has_non_tess_patch_input = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            Sm5Opcode::EvalCentroid | Sm5Opcode::EvalSampleIndex | Sm5Opcode::EvalSnapped => {
                if stage == ShaderStage::Fragment
                    && insn
                        .operands
                        .get(1)
                        .is_some_and(|op| op.reg_type == Sm5RegType::Input)
                {
                    uses_eval_ops = true;
                    uses_sample_rate_shading = true;
                }
            }
            Sm5Opcode::DclOutput => {
                if let Some(op) = insn.operands.first() {
                    match op.reg_type {
                        Sm5RegType::OutputDepth => {
                            uses_depth_out = true;
                            if depth_out_mode == 0 {
                                depth_out_mode = 1;
                            }
                        }
                        Sm5RegType::OutputDepthGreaterEqual => {
                            uses_depth_out = true;
                            depth_out_mode = 2;
                        }
                        Sm5RegType::OutputDepthLessEqual => {
                            uses_depth_out = true;
                            depth_out_mode = 3;
                        }
                        Sm5RegType::OutputCoverageMask => uses_coverage_out = true,
                        Sm5RegType::OutputStencilRef => uses_stencil_ref_out = true,
                        Sm5RegType::Output => {
                            let reg = op.indices.first().copied().unwrap_or(0);
                            let mask = if op.write_mask == 0 {
                                0xF
                            } else {
                                op.write_mask & 0xF
                            };
                            if stage == ShaderStage::Hull && hs_in_patch_phase {
                                let e = hs_patch_const_out_regs.entry(reg).or_default();
                                e.mask |= mask;
                                e.has_non_tess_patch_output = true;
                            } else {
                                let e = output_regs.entry(reg).or_default();
                                e.mask |= mask;
                            }
                        }
                        Sm5RegType::OutputControlPoint => {
                            let reg = op.indices.get(1).copied().unwrap_or(0);
                            let mask = if op.write_mask == 0 {
                                0xF
                            } else {
                                op.write_mask & 0xF
                            };
                            let e = output_regs.entry(reg).or_default();
                            e.mask |= mask;
                        }
                        _ => {}
                    }
                }
            }
            Sm5Opcode::DclOutputSiv | Sm5Opcode::DclOutputSgv => {
                if let Some(op) = insn.operands.first() {
                    let sv = insn.scalar_args.first().copied().unwrap_or(0);
                    if op.reg_type == Sm5RegType::Output {
                        let reg = op.indices.first().copied().unwrap_or(0);
                        let mask = if op.write_mask == 0 {
                            0xF
                        } else {
                            op.write_mask & 0xF
                        };
                        if stage == ShaderStage::Hull
                            && (hs_in_patch_phase || matches!(sv, 11..=22))
                        {
                            let e = hs_patch_const_out_regs.entry(reg).or_default();
                            e.mask |= mask;
                            if !assign_tess_factor_comps(
                                &mut e.tess_factor_comps,
                                op.write_mask,
                                sv,
                            ) {
                                e.has_non_tess_patch_output = true;
                            }
                        } else {
                            let e = output_regs.entry(reg).or_default();
                            e.mask |= mask;
                            if sv == 1 {
                                e.is_sys_pos = true;
                            } else if sv == 2 {
                                e.is_clip_dist = true;
                                e.clip_cull_mask |= mask;
                            } else if sv == 3 {
                                e.is_cull_dist = true;
                                e.clip_cull_mask |= mask;
                            } else if sv == 4 {
                                e.is_layer = true;
                            } else if sv == 5 {
                                e.is_viewport_index = true;
                            } else if sv == 7 && stage == ShaderStage::Geometry {
                                e.is_prim_id = true;
                            }
                        }
                    } else if op.reg_type == Sm5RegType::OutputControlPoint {
                        let reg = op.indices.get(1).copied().unwrap_or(0);
                        let mask = if op.write_mask == 0 {
                            0xF
                        } else {
                            op.write_mask & 0xF
                        };
                        let e = output_regs.entry(reg).or_default();
                        e.mask |= mask;
                        if sv == 1 {
                            e.is_sys_pos = true;
                        }
                    }
                }
            }
            _ => {}
        }
        for op in &insn.operands {
            if let Some(rel) = op.rel_index.as_deref() {
                if rel.reg_type == Sm5RegType::Temp {
                    let r = rel.indices.first().copied().unwrap_or(0);
                    if r < 4096 {
                        num_temps = num_temps.max((r as usize) + 1);
                    }
                }
                if is_sm51 && op.indices.len() >= 2 {
                    let sym_id = op.indices[0];
                    match op.reg_type {
                        Sm5RegType::ConstantBuffer
                            if op.indices.len() >= 3 && op.rel_index_dim == Some(1) =>
                        {
                            dyn_cb_syms.insert(sym_id);
                        }
                        Sm5RegType::Resource => {
                            dyn_srv_syms.insert(sym_id);
                        }
                        Sm5RegType::UnorderedAccessView => {
                            dyn_uav_syms.insert(sym_id);
                        }
                        _ => {}
                    }
                }
            }
            match op.reg_type {
                Sm5RegType::Temp => {
                    let r = op.indices.first().copied().unwrap_or(0);
                    if r >= 4096 {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("SM5 temp register r{r} exceeds 4096 limit"),
                        ));
                    }
                    num_temps = num_temps.max((r as usize) + 1);
                }
                Sm5RegType::ThreadId => uses_global_id = true,
                Sm5RegType::ThreadGroupId => uses_group_id = true,
                Sm5RegType::ThreadIdInGroup => uses_local_id = true,
                Sm5RegType::ThreadIdInGroupFlattened => uses_local_index = true,
                Sm5RegType::InputPrimitiveId => uses_primitive_id = true,
                Sm5RegType::InputDomainPoint | Sm5RegType::OutputControlPointId => {}
                Sm5RegType::InputForkInstanceId | Sm5RegType::InputJoinInstanceId => {
                    uses_fork_or_join_id = true
                }
                Sm5RegType::GsInstanceId => {
                    if !is_sm5_gs || !op.indices.is_empty() {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            "vGSInstanceID is a standalone SM5 geometry shader input",
                        ));
                    }
                    uses_gs_instance_id = true;
                }
                Sm5RegType::OutputDepth => {
                    uses_depth_out = true;
                    if depth_out_mode == 0 {
                        depth_out_mode = 1;
                    }
                }
                Sm5RegType::OutputDepthGreaterEqual => {
                    uses_depth_out = true;
                    depth_out_mode = 2;
                }
                Sm5RegType::OutputDepthLessEqual => {
                    uses_depth_out = true;
                    depth_out_mode = 3;
                }
                Sm5RegType::InputCoverageMask => uses_coverage_in = true,
                Sm5RegType::OutputCoverageMask => uses_coverage_out = true,
                Sm5RegType::OutputStencilRef => uses_stencil_ref_out = true,
                _ => {}
            }
        }
    }

    // The GS instance count declaration itself makes vGSInstanceID available.
    if uses_gs_instance_id && !declares_gs_instance_id && gs_instance_count.is_none() {
        return Err(AlError::parse("shader::dxbc", "undeclared vGSInstanceID"));
    }
    // Spec: https://learn.microsoft.com/windows/win32/direct3dhlsl/dcl-input-vgsinstanceid--sm5---asm-
    // dcl_maxout is per invocation. Divide first to avoid overflowing on malformed inputs.
    if let Some(count) = gs_instance_count {
        if gs_max_vertex_count > 1024 / count {
            return Err(AlError::parse(
                "shader::dxbc",
                "GS instances exceed 1024 total output vertices",
            ));
        }
    }

    if stage == ShaderStage::Vertex {
        for (&reg, info) in &input_regs {
            if info.is_vertex_id && uses_vertex_id.is_none() {
                uses_vertex_id = Some((reg, info.mask.max(1)));
            }
            if info.is_instance_id && uses_instance_id.is_none() {
                uses_instance_id = Some((reg, info.mask.max(1)));
            }
        }
    }

    for insn in &prog.instructions {
        match insn.opcode {
            Sm5Opcode::WaveGetLaneCount => {
                uses_subgroup = true;
                uses_subgroup_size = true;
            }
            Sm5Opcode::WaveGetLaneIndex => {
                uses_subgroup = true;
                uses_subgroup_lane_id = true;
            }
            Sm5Opcode::WaveIsFirstLane => {
                uses_subgroup = true;
            }
            Sm5Opcode::WaveActiveAllTrue
            | Sm5Opcode::WaveActiveAnyTrue
            | Sm5Opcode::WaveActiveAllEqual => {
                uses_subgroup = true;
                uses_subgroup_vote = true;
            }
            Sm5Opcode::WaveActiveBallot
            | Sm5Opcode::WaveActiveCountBits
            | Sm5Opcode::WavePrefixCountBits
            | Sm5Opcode::WaveReadLaneFirst
            | Sm5Opcode::WaveReadLaneFirst64
            | Sm5Opcode::WaveReadLaneFirstF64
            | Sm5Opcode::WaveReadLaneFirstI16
            | Sm5Opcode::WaveReadLaneFirstU16
            | Sm5Opcode::WaveReadLaneFirstF16 => {
                uses_subgroup = true;
                uses_subgroup_ballot = true;
            }
            Sm5Opcode::WaveMatch => {
                uses_subgroup = true;
                uses_subgroup_ballot = true;
                uses_wave_match = true;
            }
            Sm5Opcode::WaveActiveIsum
            | Sm5Opcode::WaveActiveFsum
            | Sm5Opcode::WaveActiveImul
            | Sm5Opcode::WaveActiveFmul
            | Sm5Opcode::WaveActiveSmin
            | Sm5Opcode::WaveActiveUmin
            | Sm5Opcode::WaveActiveFmin
            | Sm5Opcode::WaveActiveSmax
            | Sm5Opcode::WaveActiveUmax
            | Sm5Opcode::WaveActiveFmax
            | Sm5Opcode::WaveActiveAnd
            | Sm5Opcode::WaveActiveOr
            | Sm5Opcode::WaveActiveXor
            | Sm5Opcode::WavePrefixIsum
            | Sm5Opcode::WavePrefixFsum
            | Sm5Opcode::WavePrefixImul
            | Sm5Opcode::WavePrefixFmul
            | Sm5Opcode::WaveActiveI64sum
            | Sm5Opcode::WaveActiveDsum
            | Sm5Opcode::WaveActiveI64mul
            | Sm5Opcode::WaveActiveDmul
            | Sm5Opcode::WaveActiveI64smin
            | Sm5Opcode::WaveActiveU64min
            | Sm5Opcode::WaveActiveDmin
            | Sm5Opcode::WaveActiveI64smax
            | Sm5Opcode::WaveActiveU64max
            | Sm5Opcode::WaveActiveDmax
            | Sm5Opcode::WaveActiveI64and
            | Sm5Opcode::WaveActiveI64or
            | Sm5Opcode::WaveActiveI64xor
            | Sm5Opcode::WavePrefixI64sum
            | Sm5Opcode::WavePrefixDsum
            | Sm5Opcode::WavePrefixI64mul
            | Sm5Opcode::WavePrefixDmul
            | Sm5Opcode::WaveActiveI16sum
            | Sm5Opcode::WaveActiveF16sum
            | Sm5Opcode::WaveActiveI16mul
            | Sm5Opcode::WaveActiveF16mul
            | Sm5Opcode::WaveActiveI16smin
            | Sm5Opcode::WaveActiveU16min
            | Sm5Opcode::WaveActiveF16min
            | Sm5Opcode::WaveActiveI16smax
            | Sm5Opcode::WaveActiveU16max
            | Sm5Opcode::WaveActiveF16max
            | Sm5Opcode::WaveActiveI16and
            | Sm5Opcode::WaveActiveI16or
            | Sm5Opcode::WaveActiveI16xor
            | Sm5Opcode::WavePrefixI16sum
            | Sm5Opcode::WavePrefixF16sum
            | Sm5Opcode::WavePrefixI16mul
            | Sm5Opcode::WavePrefixF16mul => {
                uses_subgroup = true;
                uses_subgroup_arithmetic = true;
            }
            Sm5Opcode::WaveReadLaneAt
            | Sm5Opcode::WaveReadLaneAt64
            | Sm5Opcode::WaveReadLaneAtF64
            | Sm5Opcode::WaveReadLaneAtI16
            | Sm5Opcode::WaveReadLaneAtU16
            | Sm5Opcode::WaveReadLaneAtF16 => {
                uses_subgroup = true;
                uses_subgroup_shuffle = true;
            }
            Sm5Opcode::QuadReadAcrossX
            | Sm5Opcode::QuadReadAcrossY
            | Sm5Opcode::QuadReadAcrossDiag
            | Sm5Opcode::QuadReadLaneAt
            | Sm5Opcode::QuadReadAcrossX64
            | Sm5Opcode::QuadReadAcrossXF64
            | Sm5Opcode::QuadReadAcrossY64
            | Sm5Opcode::QuadReadAcrossYF64
            | Sm5Opcode::QuadReadAcrossDiag64
            | Sm5Opcode::QuadReadAcrossDiagF64
            | Sm5Opcode::QuadReadLaneAt64
            | Sm5Opcode::QuadReadLaneAtF64
            | Sm5Opcode::QuadReadAcrossXI16
            | Sm5Opcode::QuadReadAcrossXU16
            | Sm5Opcode::QuadReadAcrossXF16
            | Sm5Opcode::QuadReadAcrossYI16
            | Sm5Opcode::QuadReadAcrossYU16
            | Sm5Opcode::QuadReadAcrossYF16
            | Sm5Opcode::QuadReadAcrossDiagI16
            | Sm5Opcode::QuadReadAcrossDiagU16
            | Sm5Opcode::QuadReadAcrossDiagF16
            | Sm5Opcode::QuadReadLaneAtI16
            | Sm5Opcode::QuadReadLaneAtU16
            | Sm5Opcode::QuadReadLaneAtF16 => {
                uses_subgroup = true;
                uses_subgroup_quad = true;
            }
            Sm5Opcode::DerivRtx
            | Sm5Opcode::DerivRty
            | Sm5Opcode::DerivRtxCoarse
            | Sm5Opcode::DerivRtxFine
            | Sm5Opcode::DerivRtyCoarse
            | Sm5Opcode::DerivRtyFine => {
                uses_deriv_ops = true;
            }
            Sm5Opcode::WaveMultiPrefixCountBits => {
                uses_subgroup = true;
                uses_subgroup_ballot = true;
            }
            Sm5Opcode::WaveMultiPrefixIsum
            | Sm5Opcode::WaveMultiPrefixImul
            | Sm5Opcode::WaveMultiPrefixAnd
            | Sm5Opcode::WaveMultiPrefixOr
            | Sm5Opcode::WaveMultiPrefixXor => {
                uses_subgroup = true;
                uses_subgroup_vote = true;
                uses_subgroup_ballot = true;
                uses_subgroup_shuffle = true;
                uses_subgroup_lane_id = true;
                uses_wmp_u32 = true;
            }
            Sm5Opcode::WaveMultiPrefixFsum | Sm5Opcode::WaveMultiPrefixFmul => {
                uses_subgroup = true;
                uses_subgroup_vote = true;
                uses_subgroup_ballot = true;
                uses_subgroup_shuffle = true;
                uses_subgroup_lane_id = true;
                uses_wmp_f32 = true;
            }
            Sm5Opcode::WaveMultiPrefixI64sum
            | Sm5Opcode::WaveMultiPrefixI64mul
            | Sm5Opcode::WaveMultiPrefixI64and
            | Sm5Opcode::WaveMultiPrefixI64or
            | Sm5Opcode::WaveMultiPrefixI64xor => {
                uses_subgroup = true;
                uses_subgroup_vote = true;
                uses_subgroup_ballot = true;
                uses_subgroup_shuffle = true;
                uses_subgroup_lane_id = true;
                uses_wmp_u64 = true;
            }
            Sm5Opcode::WaveMultiPrefixDsum | Sm5Opcode::WaveMultiPrefixDmul => {
                uses_subgroup = true;
                uses_subgroup_vote = true;
                uses_subgroup_ballot = true;
                uses_subgroup_shuffle = true;
                uses_subgroup_lane_id = true;
                uses_wmp_f64 = true;
            }
            Sm5Opcode::Atomic64Iadd
            | Sm5Opcode::Atomic64And
            | Sm5Opcode::Atomic64Or
            | Sm5Opcode::Atomic64Xor
            | Sm5Opcode::Atomic64Imin
            | Sm5Opcode::Atomic64Umin
            | Sm5Opcode::Atomic64Imax
            | Sm5Opcode::Atomic64Umax
            | Sm5Opcode::Atomic64CmpStore
            | Sm5Opcode::ImmAtomic64Iadd
            | Sm5Opcode::ImmAtomic64And
            | Sm5Opcode::ImmAtomic64Or
            | Sm5Opcode::ImmAtomic64Xor
            | Sm5Opcode::ImmAtomic64Exch
            | Sm5Opcode::ImmAtomic64CmpExch
            | Sm5Opcode::ImmAtomic64Imin
            | Sm5Opcode::ImmAtomic64Umin
            | Sm5Opcode::ImmAtomic64Imax
            | Sm5Opcode::ImmAtomic64Umax => {
                uses_int64_atomics = true;
                let res_op_idx = if matches!(
                    insn.opcode,
                    Sm5Opcode::ImmAtomic64Iadd
                        | Sm5Opcode::ImmAtomic64And
                        | Sm5Opcode::ImmAtomic64Or
                        | Sm5Opcode::ImmAtomic64Xor
                        | Sm5Opcode::ImmAtomic64Exch
                        | Sm5Opcode::ImmAtomic64CmpExch
                        | Sm5Opcode::ImmAtomic64Imin
                        | Sm5Opcode::ImmAtomic64Umin
                        | Sm5Opcode::ImmAtomic64Imax
                        | Sm5Opcode::ImmAtomic64Umax
                ) {
                    1
                } else {
                    0
                };
                if let Some(s_res) = insn.operands.get(res_op_idx) {
                    match s_res.reg_type {
                        Sm5RegType::UnorderedAccessView => {
                            let key = LowerCtx::resolve_res_key(is_sm51, &uav_id_space, s_res);
                            if uav_typed.contains_key(&key) {
                                atomic_uav_imgs.insert(key);
                                atomic64_uav_imgs.insert(key);
                            } else {
                                uav_buf_u64_keys.insert(key);
                            }
                            if is_sm51 {
                                if let Some(&sym_id) = s_res.indices.first() {
                                    if uav_img_arrays_all.contains_key(&sym_id) {
                                        atomic_uav_img_arrays.insert(sym_id);
                                        atomic64_uav_img_arrays.insert(sym_id);
                                    }
                                }
                            }
                        }
                        Sm5RegType::ThreadGroupSharedMemory => {
                            let slot = s_res.indices.first().copied().unwrap_or(0);
                            tgsm_u64_slots.insert(slot);
                        }
                        _ => {}
                    }
                }
            }
            Sm5Opcode::RayQueryTraceRayInline
            | Sm5Opcode::RayQueryAbort
            | Sm5Opcode::RayQueryCommitNonOpaqueTriangleHit => {
                if let Some(op) = insn.operands.first() {
                    if op.reg_type == Sm5RegType::Immediate32 {
                        ray_query_ids.insert(op.imm32[0]);
                    }
                }
            }
            Sm5Opcode::RayQueryProceed
            | Sm5Opcode::RayQueryCommittedStatus
            | Sm5Opcode::RayQueryCommittedRayT
            | Sm5Opcode::RayQueryCommittedTriangleBarycentrics
            | Sm5Opcode::RayQueryCommittedInstanceId
            | Sm5Opcode::RayQueryCommittedPrimitiveIndex
            | Sm5Opcode::RayQueryCommittedGeometryIndex
            | Sm5Opcode::RayQueryCandidateType
            | Sm5Opcode::RayQueryCandidateTriangleRayT => {
                if let Some(op) = insn.operands.get(1) {
                    if op.reg_type == Sm5RegType::Immediate32 {
                        ray_query_ids.insert(op.imm32[0]);
                    }
                }
            }
            _ => {}
        }
        if matches!(
            insn.opcode,
            Sm5Opcode::AtomicAnd
                | Sm5Opcode::AtomicOr
                | Sm5Opcode::AtomicXor
                | Sm5Opcode::AtomicCmpStore
                | Sm5Opcode::AtomicIadd
                | Sm5Opcode::AtomicImax
                | Sm5Opcode::AtomicImin
                | Sm5Opcode::AtomicUmax
                | Sm5Opcode::AtomicUmin
                | Sm5Opcode::ImmAtomicIadd
                | Sm5Opcode::ImmAtomicAnd
                | Sm5Opcode::ImmAtomicOr
                | Sm5Opcode::ImmAtomicXor
                | Sm5Opcode::ImmAtomicExch
                | Sm5Opcode::ImmAtomicCmpExch
                | Sm5Opcode::ImmAtomicImax
                | Sm5Opcode::ImmAtomicImin
                | Sm5Opcode::ImmAtomicUmax
                | Sm5Opcode::ImmAtomicUmin
        ) {
            let res_op_idx = if matches!(
                insn.opcode,
                Sm5Opcode::ImmAtomicIadd
                    | Sm5Opcode::ImmAtomicAnd
                    | Sm5Opcode::ImmAtomicOr
                    | Sm5Opcode::ImmAtomicXor
                    | Sm5Opcode::ImmAtomicExch
                    | Sm5Opcode::ImmAtomicCmpExch
                    | Sm5Opcode::ImmAtomicImax
                    | Sm5Opcode::ImmAtomicImin
                    | Sm5Opcode::ImmAtomicUmax
                    | Sm5Opcode::ImmAtomicUmin
            ) {
                1
            } else {
                0
            };
            if let Some(s_uav) = insn.operands.get(res_op_idx) {
                if s_uav.reg_type == Sm5RegType::UnorderedAccessView {
                    let key = LowerCtx::resolve_res_key(is_sm51, &uav_id_space, s_uav);
                    if uav_typed.contains_key(&key) {
                        atomic_uav_imgs.insert(key);
                    }
                    if is_sm51 {
                        if let Some(&sym_id) = s_uav.indices.first() {
                            if uav_img_arrays_all.contains_key(&sym_id) {
                                atomic_uav_img_arrays.insert(sym_id);
                            }
                        }
                    }
                }
            }
        }
        if matches!(
            insn.opcode,
            Sm5Opcode::ImmAtomicAlloc | Sm5Opcode::ImmAtomicConsume
        ) {
            if let Some(s_uav) = insn.operands.get(1) {
                if s_uav.reg_type == Sm5RegType::UnorderedAccessView {
                    let key = if is_sm51 && s_uav.indices.len() >= 2 {
                        let sym_id = s_uav.indices[0];
                        let space = uav_id_space.get(&sym_id).copied().unwrap_or(0);
                        (space, s_uav.indices[1])
                    } else {
                        (0, s_uav.indices.first().copied().unwrap_or(0))
                    };
                    uav_counter_slots.insert(key);
                }
            }
        }
    }

    let mut vec4_struct_srvs: BTreeSet<(u32, u32)> = struct_srvs
        .iter()
        .filter(|&(_, &stride)| stride % 16 == 0)
        .map(|(&k, _)| k)
        .collect();
    if !vec4_struct_srvs.is_empty() {
        for insn in &prog.instructions {
            if insn.opcode == Sm5Opcode::LdStructured {
                if let (Some(dst), Some(s_off), Some(s_res)) = (
                    insn.operands.first(),
                    insn.operands.get(2),
                    insn.operands.get(3),
                ) {
                    if s_res.reg_type == Sm5RegType::Resource {
                        let key = LowerCtx::resolve_res_key(is_sm51, &srv_id_space, s_res);
                        if vec4_struct_srvs.contains(&key) {
                            let ok = if s_off.reg_type == Sm5RegType::Immediate32 {
                                let off_lane = if s_off.num_components <= 1 {
                                    0usize
                                } else {
                                    usize::from(s_off.swizzle[0] & 3)
                                };
                                let byte_off = s_off.imm32[off_lane];
                                if (byte_off & 3) != 0 {
                                    false
                                } else {
                                    let base_lane = (byte_off & 15) >> 2;
                                    let mut max_comp = 0u32;
                                    for lane in 0..4 {
                                        if (dst.write_mask & (1 << lane)) != 0 {
                                            let sc = if s_res.num_components <= 1 {
                                                0u32
                                            } else {
                                                u32::from(s_res.swizzle[lane] & 3)
                                            };
                                            max_comp = max_comp.max(sc);
                                        }
                                    }
                                    base_lane + max_comp < 4
                                }
                            } else {
                                false
                            };
                            if !ok {
                                vec4_struct_srvs.remove(&key);
                            }
                        }
                    }
                }
            }
        }
    }

    // Promote SM5.1 resource arrays that are dynamically indexed (or span > 64 slots)
    // to true SPIR-V descriptor arrays instead of flattened scalar bindings.
    let mut cb_arrays = BTreeMap::new();
    for (sym_id, (space, lo, hi, vec4s)) in cb_arrays_all {
        if dyn_cb_syms.contains(&sym_id) || hi.saturating_sub(lo) >= 64 {
            let cap_hi = hi.min(lo.saturating_add(63));
            for reg in lo..=cap_hi {
                cb_slots.remove(&(space, reg));
            }
            cb_arrays.insert(sym_id, (space, lo, hi, vec4s));
        }
    }
    let mut tex_srv_arrays = BTreeMap::new();
    for (sym_id, (space, lo, hi, decl)) in tex_srv_arrays_all {
        if dyn_srv_syms.contains(&sym_id) || hi.saturating_sub(lo) >= 64 {
            let cap_hi = hi.min(lo.saturating_add(63));
            for reg in lo..=cap_hi {
                tex_srvs.remove(&(space, reg));
            }
            tex_srv_arrays.insert(sym_id, (space, lo, hi, decl));
        }
    }
    let mut struct_srv_arrays = BTreeMap::new();
    for (sym_id, (space, lo, hi, stride, is_raw)) in struct_srv_arrays_all {
        if dyn_srv_syms.contains(&sym_id) || hi.saturating_sub(lo) >= 64 {
            let cap_hi = hi.min(lo.saturating_add(63));
            for reg in lo..=cap_hi {
                struct_srvs.remove(&(space, reg));
                raw_srvs.remove(&(space, reg));
                vec4_struct_srvs.remove(&(space, reg));
            }
            struct_srv_arrays.insert(sym_id, (space, lo, hi, stride, is_raw));
        }
    }
    let mut uav_buf_arrays = BTreeMap::new();
    for (sym_id, (space, lo, hi, stride, is_raw)) in uav_buf_arrays_all {
        if dyn_uav_syms.contains(&sym_id) || hi.saturating_sub(lo) >= 64 {
            let cap_hi = hi.min(lo.saturating_add(63));
            for reg in lo..=cap_hi {
                uav_strides.remove(&(space, reg));
                raw_uavs.remove(&(space, reg));
            }
            uav_buf_arrays.insert(sym_id, (space, lo, hi, stride, is_raw));
        }
    }
    let mut uav_img_arrays = BTreeMap::new();
    for (sym_id, (space, lo, hi, decl)) in uav_img_arrays_all {
        if dyn_uav_syms.contains(&sym_id) || hi.saturating_sub(lo) >= 64 {
            let cap_hi = hi.min(lo.saturating_add(63));
            for reg in lo..=cap_hi {
                uav_typed.remove(&(space, reg));
            }
            uav_img_arrays.insert(sym_id, (space, lo, hi, decl));
        }
    }

    let mut accel_srv_arrays = BTreeMap::new();
    for (sym_id, (space, lo, hi)) in accel_srv_arrays_all {
        if dyn_srv_syms.contains(&sym_id) || hi.saturating_sub(lo) >= 64 {
            let cap_hi = hi.min(lo.saturating_add(63));
            for reg in lo..=cap_hi {
                accel_srvs.remove(&(space, reg));
            }
            accel_srv_arrays.insert(sym_id, (space, lo, hi));
        }
    }

    // Pack SV_ClipDistance / SV_CullDistance registers into contiguous SPIR-V float[N] arrays (max 8 each).
    let mut clip_dist_out_slots = BTreeMap::new();
    let mut clip_dist_out_count = 0u32;
    let mut cull_dist_out_slots = BTreeMap::new();
    let mut cull_dist_out_count = 0u32;
    for (&reg, info) in &output_regs {
        if info.is_clip_dist {
            let m = if info.clip_cull_mask == 0 {
                0xF
            } else {
                info.clip_cull_mask & 0xF
            };
            clip_dist_out_slots.insert(reg, (m, clip_dist_out_count));
            clip_dist_out_count += m.count_ones();
        } else if info.is_cull_dist {
            let m = if info.clip_cull_mask == 0 {
                0xF
            } else {
                info.clip_cull_mask & 0xF
            };
            cull_dist_out_slots.insert(reg, (m, cull_dist_out_count));
            cull_dist_out_count += m.count_ones();
        }
    }
    if clip_dist_out_count > 8 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("SV_ClipDistance output exceeds maximum 8 components ({clip_dist_out_count})"),
        ));
    }
    if cull_dist_out_count > 8 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("SV_CullDistance output exceeds maximum 8 components ({cull_dist_out_count})"),
        ));
    }
    let mut clip_dist_in_slots = BTreeMap::new();
    let mut clip_dist_in_count = 0u32;
    let mut cull_dist_in_slots = BTreeMap::new();
    let mut cull_dist_in_count = 0u32;
    for (&reg, info) in &input_regs {
        if info.is_clip_dist {
            let m = if info.mask == 0 { 0xF } else { info.mask & 0xF };
            clip_dist_in_slots.insert(reg, (m, clip_dist_in_count));
            clip_dist_in_count += m.count_ones();
        } else if info.is_cull_dist {
            let m = if info.mask == 0 { 0xF } else { info.mask & 0xF };
            cull_dist_in_slots.insert(reg, (m, cull_dist_in_count));
            cull_dist_in_count += m.count_ones();
        }
    }
    if clip_dist_in_count > 8 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("SV_ClipDistance input exceeds maximum 8 components ({clip_dist_in_count})"),
        ));
    }
    if cull_dist_in_count > 8 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("SV_CullDistance input exceeds maximum 8 components ({cull_dist_in_count})"),
        ));
    }

    Ok(ProgramDecls {
        is_sm51,
        workgroup_size,
        num_temps,
        indexable_temps,
        icb_data,
        cb_slots,
        cb_arrays,
        tex_srvs,
        tex_srv_arrays,
        accel_srvs,
        accel_srv_arrays,
        ray_query_ids,
        clip_dist_out_slots,
        clip_dist_out_count,
        cull_dist_out_slots,
        cull_dist_out_count,
        clip_dist_in_slots,
        clip_dist_in_count,
        cull_dist_in_slots,
        cull_dist_in_count,
        struct_srvs,
        struct_srv_arrays,
        raw_srvs,
        vec4_struct_srvs,
        samplers,
        sampler_arrays,
        uses_sampler_array,
        uav_strides,
        uav_buf_arrays,
        uav_counter_slots,
        raw_uavs,
        uav_typed,
        uav_img_arrays,
        atomic_uav_imgs,
        atomic64_uav_imgs,
        atomic_uav_img_arrays,
        atomic64_uav_img_arrays,
        coherent_uavs,
        coherent_uav_arrays,
        force_early_depth_stencil,
        cb_id_space,
        srv_id_space,
        sampler_id_space,
        uav_id_space,
        tgsm_decls,
        raw_tgsms,
        input_regs,
        output_regs,
        uses_depth_out,
        depth_out_mode,
        uses_coverage_in,
        uses_coverage_out,
        uses_stencil_ref_out,
        uses_sample_rate_shading,
        uses_eval_ops,
        uses_min_lod,
        uses_barycentrics,
        uses_vertex_id,
        uses_instance_id,
        uses_view_id,
        uses_per_primitive,
        uses_global_id,
        uses_group_id,
        uses_local_id,
        uses_local_index,
        uses_subgroup,
        uses_subgroup_vote,
        uses_subgroup_arithmetic,
        uses_subgroup_ballot,
        uses_subgroup_shuffle,
        uses_subgroup_quad,
        uses_deriv_ops,
        uses_wmp_u32,
        uses_wmp_f32,
        uses_wmp_u64,
        uses_wmp_f64,
        uses_wave_match,
        uses_int64_atomics,
        uav_buf_u64_keys,
        tgsm_u64_slots,
        uses_subgroup_size,
        uses_subgroup_lane_id,
        gs_input_primitive,
        gs_output_topology,
        gs_max_vertex_count,
        gs_instance_count: gs_instance_count.unwrap_or(1),
        uses_gs_instance_id,
        hs_meta,
        ds_meta,
        uses_primitive_id,
        uses_fork_or_join_id,
        ds_patch_const_in_regs,
        hs_patch_const_out_regs,
    })
}

/// Options controlling SM4/SM5 DXBC to SPIR-V lowering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm5LowerOptions {
    /// When true on a Fragment shader, maps `SV_Target0` to `(Location 0, Index 0)`
    /// and `SV_Target1` (when present) to `(Location 0, Index 1)` for dual-source blending.
    pub dual_source_blending: bool,
}

/// Returns true when a parsed SM4/SM5 Fragment [`DxbcContainer`] declares both
/// `o0` (`SV_Target0`) and `o1` (`SV_Target1`), making it eligible for dual-source blending.
pub fn detect_dxbc_dual_source_outputs(container: &DxbcContainer) -> bool {
    let Some(prog) = container.sm5_program.as_ref() else {
        return false;
    };
    if prog.stage.to_shader_stage().ok() != Some(ShaderStage::Fragment) {
        return false;
    }
    let Ok(decls) = collect_decls(container, prog) else {
        return false;
    };
    decls.output_regs.contains_key(&0) && decls.output_regs.contains_key(&1)
}

/// Extracts descriptor binding reflection from a parsed [`DxbcContainer`] for Vulkan pipeline creation.
pub fn extract_dxbc_spirv_bindings(container: &DxbcContainer) -> Vec<DxbcSpirvBinding> {
    let Some(prog) = container.sm5_program.as_ref() else {
        return Vec::new();
    };
    let Ok(decls) = collect_decls(container, prog) else {
        return Vec::new();
    };
    bindings_from_decls(&decls)
}

/// Extracts compute workgroup dimensions (`[x, y, z]`) declared by `dcl_thread_group`, defaulting to `[1, 1, 1]`.
pub fn extract_dxbc_workgroup_size(container: &DxbcContainer) -> [u32; 3] {
    let Some(prog) = container.sm5_program.as_ref() else {
        return [1, 1, 1];
    };
    collect_decls(container, prog)
        .map(|d| d.workgroup_size)
        .unwrap_or([1, 1, 1])
}

type TexVarMap = BTreeMap<(u32, u32), (u32, u32, Option<u32>, Sm5TexDecl)>;
type TexArrVarMap = BTreeMap<u32, (u32, u32, Option<u32>, Sm5TexDecl, u32)>; // sym_id -> (arr_var, t_img, t_sampled, decl, lo)
type BufArrDecl = (u32, u32, u32, u32, bool); // (space, lo, hi, stride, is_raw)
type BufArrVarMap = BTreeMap<u32, (u32, u32, u32, u32, bool)>; // sym_id -> (arr_var, ptr_block_struct, stride_words, lo, is_raw)
type UavImgArrVarMap = BTreeMap<u32, (u32, u32, Sm5TexDecl, u32)>; // sym_id -> (arr_var, t_img, decl, lo)

struct ResolvedBufInfo {
    var_id: u32,
    arr_idx: Option<(u32, bool)>,
    stride_words: u32,
    stride_bytes: u32,
    is_vec4: bool,
    is_raw: bool,
}

#[derive(Default)]
struct Sm5BindingPlan {
    cb: BTreeMap<(u32, u32), u32>,
    cb_arr: BTreeMap<u32, u32>,
    tex: BTreeMap<(u32, u32), u32>,
    tex_arr: BTreeMap<u32, u32>,
    accel: BTreeMap<(u32, u32), u32>,
    accel_arr: BTreeMap<u32, u32>,
    struct_srv: BTreeMap<(u32, u32), u32>,
    struct_srv_arr: BTreeMap<u32, u32>,
    samp: BTreeMap<(u32, u32), u32>,
    uav: BTreeMap<(u32, u32), u32>,
    uav_buf_arr: BTreeMap<u32, u32>,
    uav_counter: BTreeMap<(u32, u32), u32>,
    uav_img: BTreeMap<(u32, u32), u32>,
    uav_img_arr: BTreeMap<u32, u32>,
    bindings: Vec<DxbcSpirvBinding>,
}

fn build_sm5_binding_plan(decls: &ProgramDecls) -> Sm5BindingPlan {
    let mut plan = Sm5BindingPlan::default();
    let mut ext_seq = 0u32;
    let mut assign = |space: u32, reg: u32, limit: u32, std_fn: fn(u32) -> u32| -> u32 {
        if space == 0 && reg < limit {
            std_fn(reg)
        } else {
            ext_seq += 1;
            ext_seq * 1000
        }
    };

    for (&(space, reg), &vec4s) in &decls.cb_slots {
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
    for (&sym_id, &(space, lo, hi, vec4s)) in &decls.cb_arrays {
        let spv_b = assign(space, lo, 16, spirv_binding_for_cbv);
        plan.cb_arr.insert(sym_id, spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::ConstantBuffer,
            register: lo,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: if hi == u32::MAX { 0 } else { vec4s },
        });
    }
    for (&(space, reg), decl) in &decls.tex_srvs {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.tex.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: if decl.dim == Sm5ResDim::Buffer {
                DxbcBindingKind::TexelBufferSrv
            } else {
                DxbcBindingKind::TextureSrv
            },
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for (&(space, reg), &stride) in &decls.struct_srvs {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.struct_srv.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredSrv,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride,
        });
    }
    for &(space, reg) in &decls.accel_srvs {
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
    for (&sym_id, &(space, lo, _hi)) in &decls.accel_srv_arrays {
        let spv_b = assign(space, lo, 32, spirv_binding_for_srv);
        plan.accel_arr.insert(sym_id, spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::AccelerationStructure,
            register: lo,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in decls.samplers.keys() {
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
    if decls.uses_sampler_array {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::BindlessSamplerArray,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
            vec4_count_or_stride: 0,
        });
    }
    for (&(space, reg), &stride) in &decls.uav_strides {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav);
        plan.uav.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredUav,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride,
        });
    }
    for &(space, reg) in &decls.uav_counter_slots {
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
    for (&(space, reg), decl) in &decls.uav_typed {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav);
        plan.uav_img.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: if decl.dim == Sm5ResDim::Buffer {
                DxbcBindingKind::TexelBufferUav
            } else {
                DxbcBindingKind::StorageImage
            },
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for (&sym_id, &(space, lo, hi, _decl)) in &decls.tex_srv_arrays {
        let spv_b = assign(space, lo, 32, spirv_binding_for_srv);
        plan.tex_arr.insert(sym_id, spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::TextureSrvArray,
            register: lo,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: if hi == u32::MAX {
                0
            } else {
                hi.saturating_sub(lo).saturating_add(1)
            },
        });
    }
    for (&sym_id, &(space, lo, _hi, stride, _is_raw)) in &decls.struct_srv_arrays {
        let spv_b = assign(space, lo, 32, spirv_binding_for_srv);
        plan.struct_srv_arr.insert(sym_id, spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredSrv,
            register: lo,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride,
        });
    }
    for (&sym_id, &(space, lo, _hi, stride, _is_raw)) in &decls.uav_buf_arrays {
        let spv_b = assign(space, lo, 16, spirv_binding_for_uav);
        plan.uav_buf_arr.insert(sym_id, spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredUav,
            register: lo,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride,
        });
    }
    for (&sym_id, &(space, lo, _hi, decl)) in &decls.uav_img_arrays {
        let spv_b = assign(space, lo, 16, spirv_binding_for_uav);
        plan.uav_img_arr.insert(sym_id, spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: if decl.dim == Sm5ResDim::Buffer {
                DxbcBindingKind::TexelBufferUav
            } else {
                DxbcBindingKind::StorageImage
            },
            register: lo,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    plan
}

fn bindings_from_decls(decls: &ProgramDecls) -> Vec<DxbcSpirvBinding> {
    build_sm5_binding_plan(decls).bindings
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

struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    emitted_caps: BTreeSet<u32>,
    exts: Vec<u32>,
    emitted_exts: BTreeSet<String>,
    ext_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types_globals: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            emitted_caps: BTreeSet::new(),
            exts: Vec::new(),
            emitted_exts: BTreeSet::new(),
            ext_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_globals: Vec::new(),
            body: Vec::new(),
        }
    }

    fn cap(&mut self, cap: u32) {
        if self.emitted_caps.insert(cap) {
            Self::push_inst(&mut self.caps, OP_CAPABILITY, &[cap]);
        }
    }

    fn ext(&mut self, name: &str) {
        if self.emitted_exts.insert(name.to_owned()) {
            let words = encode_str(name);
            Self::push_inst(&mut self.exts, OP_EXTENSION, &words);
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_inst(dst: &mut Vec<u32>, op: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        dst.push((wc << 16) | u32::from(op));
        dst.extend_from_slice(operands);
    }

    fn dec(&mut self, id: u32, decoration: u32, extra: &[u32]) {
        let mut ops = Vec::with_capacity(2 + extra.len());
        ops.push(id);
        ops.push(decoration);
        ops.extend_from_slice(extra);
        Self::push_inst(&mut self.decorations, OP_DECORATE, &ops);
    }

    fn member_dec(&mut self, struct_id: u32, member: u32, decoration: u32, extra: &[u32]) {
        let mut ops = Vec::with_capacity(3 + extra.len());
        ops.push(struct_id);
        ops.push(member);
        ops.push(decoration);
        ops.extend_from_slice(extra);
        Self::push_inst(&mut self.decorations, OP_MEMBER_DECORATE, &ops);
    }

    fn finish(self) -> Vec<u32> {
        let total = 5
            + self.caps.len()
            + self.exts.len()
            + self.ext_imports.len()
            + self.memory_model.len()
            + self.entry_points.len()
            + self.exec_modes.len()
            + self.decorations.len()
            + self.types_globals.len()
            + self.body.len();
        let mut out = Vec::with_capacity(total);
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_5);
        out.push(0x414C_5335); // "ALS5"
        out.push(self.next_id);
        out.push(0);
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.exts);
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegValKind {
    U32Raw,
    F32,
    S32,
}

#[derive(Debug, Clone, Copy, Default)]
struct CachedLane {
    u32_id: Option<u32>,
    f32_id: Option<u32>,
    i32_id: Option<u32>,
    bool_id: Option<u32>,
    const_bits: Option<u32>,
}

impl CachedLane {
    const fn has_any(self) -> bool {
        self.u32_id.is_some()
            || self.f32_id.is_some()
            || self.i32_id.is_some()
            || self.bool_id.is_some()
            || self.const_bits.is_some()
    }

    const fn from_u32(id: u32) -> Self {
        Self {
            u32_id: Some(id),
            f32_id: None,
            i32_id: None,
            bool_id: None,
            const_bits: None,
        }
    }

    const fn from_f32(id: u32) -> Self {
        Self {
            u32_id: None,
            f32_id: Some(id),
            i32_id: None,
            bool_id: None,
            const_bits: None,
        }
    }

    const fn from_i32(id: u32) -> Self {
        Self {
            u32_id: None,
            f32_id: None,
            i32_id: Some(id),
            bool_id: None,
            const_bits: None,
        }
    }

    const fn from_bool(id: u32) -> Self {
        Self {
            u32_id: None,
            f32_id: None,
            i32_id: None,
            bool_id: Some(id),
            const_bits: None,
        }
    }

    const fn from_const_bits(bits: u32) -> Self {
        Self {
            u32_id: None,
            f32_id: None,
            i32_id: None,
            bool_id: None,
            const_bits: Some(bits),
        }
    }

    const fn from_kind_id(kind: RegValKind, id: u32) -> Self {
        match kind {
            RegValKind::U32Raw => Self::from_u32(id),
            RegValKind::F32 => Self::from_f32(id),
            RegValKind::S32 => Self::from_i32(id),
        }
    }

    fn same_value(self, other: Self) -> bool {
        (self.const_bits.is_some() && self.const_bits == other.const_bits)
            || (self.u32_id.is_some() && self.u32_id == other.u32_id)
            || (self.f32_id.is_some() && self.f32_id == other.f32_id)
            || (self.i32_id.is_some() && self.i32_id == other.i32_id)
            || (self.bool_id.is_some() && self.bool_id == other.bool_id)
    }
}

#[derive(Debug, Clone, Default)]
struct CachedReg {
    lanes: [CachedLane; 4],
    loaded_vec_id: Option<u32>,
    dirty_mask: u8,
}

#[derive(Debug, Clone)]
struct CachedInput {
    loaded_vec_id: u32,
    native_kind: RegValKind,
    native_comp_ty: u32,
    lanes: [CachedLane; 4],
}

#[derive(Debug, Clone)]
struct CachedCb {
    loaded_vec_id: u32,
    lanes: [CachedLane; 4],
}

fn dst_mask(dst: &Sm5Operand) -> u8 {
    match dst.reg_type {
        Sm5RegType::Null => 0,
        Sm5RegType::OutputDepth
        | Sm5RegType::OutputDepthGreaterEqual
        | Sm5RegType::OutputDepthLessEqual
        | Sm5RegType::OutputCoverageMask
        | Sm5RegType::OutputStencilRef => 0x1,
        _ => dst.write_mask & 0xF,
    }
}

fn int_coord_mask(dim: Sm5ResDim) -> u8 {
    match dim {
        Sm5ResDim::Buffer | Sm5ResDim::Tex1D => 0x1,
        Sm5ResDim::Tex2D | Sm5ResDim::Tex2DMS | Sm5ResDim::Tex1DArray => 0x3,
        Sm5ResDim::TexCubeArray => 0xF,
        _ => 0x7,
    }
}

fn get_u32_const_for_flush(
    b: &mut SpvBuilder,
    t_u32: u32,
    u32_consts: &mut BTreeMap<u32, u32>,
    bits: u32,
) -> u32 {
    if let Some(&cid) = u32_consts.get(&bits) {
        cid
    } else {
        let cid = b.alloc();
        SpvBuilder::push_inst(&mut b.types_globals, OP_CONSTANT, &[t_u32, cid, bits]);
        u32_consts.insert(bits, cid);
        cid
    }
}

#[allow(clippy::too_many_arguments)]
fn flush_cached_reg_entry(
    b: &mut SpvBuilder,
    body_ops: &mut usize,
    t_u32: u32,
    t_v4u32: u32,
    u32_consts: &mut BTreeMap<u32, u32>,
    ptr: u32,
    entry: &mut CachedReg,
) {
    let dirty = entry.dirty_mask & 0xF;
    if dirty == 0 {
        return;
    }
    let mut uvals = [0u32; 4];
    for (i, lane) in entry.lanes.iter_mut().enumerate() {
        if let Some(id) = lane.u32_id {
            uvals[i] = id;
            continue;
        }
        if let Some(bits) = lane.const_bits {
            let id = get_u32_const_for_flush(b, t_u32, u32_consts, bits);
            lane.u32_id = Some(id);
            uvals[i] = id;
            continue;
        }
        if let Some(bid) = lane.bool_id {
            let c_all1 = get_u32_const_for_flush(b, t_u32, u32_consts, 0xFFFF_FFFF);
            let c_0 = get_u32_const_for_flush(b, t_u32, u32_consts, 0);
            let id = b.alloc();
            SpvBuilder::push_inst(&mut b.body, OP_SELECT, &[t_u32, id, bid, c_all1, c_0]);
            *body_ops += 1;
            lane.u32_id = Some(id);
            uvals[i] = id;
            continue;
        }
        if let Some(src) = lane.f32_id.or(lane.i32_id) {
            let id = b.alloc();
            SpvBuilder::push_inst(&mut b.body, OP_BITCAST, &[t_u32, id, src]);
            *body_ops += 1;
            lane.u32_id = Some(id);
            uvals[i] = id;
            continue;
        }
        let vec_id = match entry.loaded_vec_id {
            Some(v) => v,
            None => {
                let v = b.alloc();
                SpvBuilder::push_inst(&mut b.body, OP_LOAD, &[t_v4u32, v, ptr]);
                *body_ops += 1;
                entry.loaded_vec_id = Some(v);
                v
            }
        };
        let id = b.alloc();
        SpvBuilder::push_inst(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[t_u32, id, vec_id, i as u32],
        );
        *body_ops += 1;
        lane.u32_id = Some(id);
        uvals[i] = id;
    }
    let vec = b.alloc();
    SpvBuilder::push_inst(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[t_v4u32, vec, uvals[0], uvals[1], uvals[2], uvals[3]],
    );
    *body_ops += 1;
    SpvBuilder::push_inst(&mut b.body, OP_STORE, &[ptr, vec]);
    *body_ops += 1;
    entry.dirty_mask = 0;
}

struct LowerCtx<'a> {
    stage: ShaderStage,
    decls: &'a ProgramDecls,
    options: Sm5LowerOptions,
    b: SpvBuilder,
    glsl_id: u32,

    // Core types
    t_void: u32,
    t_bool: u32,
    t_u32: u32,
    t_i32: u32,
    t_f32: u32,
    t_v2f32: u32,
    t_v3f32: u32,
    t_v2i32: u32,
    t_v3i32: u32,
    t_v3u32: u32,
    t_v4u32: u32,
    t_v4i32: u32,
    t_v4f32: u32,
    t_u32_x2_struct: u32,
    t_i32_x2_struct: u32,
    t_sampler: u32,

    // Interned constants, pointer & image types
    u32_consts: BTreeMap<u32, u32>,
    i32_consts: BTreeMap<i32, u32>,
    f32_consts: BTreeMap<u32, u32>,
    bool_consts: (Option<u32>, Option<u32>),
    ivec_consts: BTreeMap<(u32, [i32; 3]), u32>,
    ptr_types: BTreeMap<(u32, u32), u32>,
    image_types: BTreeMap<(Sm5ResDim, Sm5RetKind, bool, u32), u32>,
    sampled_image_types: BTreeMap<u32, u32>,

    // Resource / IO vars
    cb_vars: BTreeMap<(u32, u32), (u32, u32)>, // (space, reg) -> (var_id, ptr_v4u32)
    cb_arr_vars: BTreeMap<u32, (u32, u32, u32, u32, u32)>, // sym_id -> (arr_var, ptr_struct, ptr_v4u32, lo, vec4s)
    sparse_struct_types: BTreeMap<u32, u32>, // texel_ty -> OpTypeStruct { u32, texel_ty }
    tex_vars: TexVarMap,
    tex_arr_vars: TexArrVarMap,
    sampler_vars: BTreeMap<(u32, u32), u32>,
    bindless_sampler_var: Option<u32>,
    struct_srv_vars: BTreeMap<(u32, u32), (u32, u32, bool)>, // (space, reg) -> (var_id, stride_elems, is_vec4)
    struct_srv_arr_vars: BufArrVarMap,
    uav_vars: BTreeMap<(u32, u32), (u32, u32)>, // (space, reg) -> (var_id, stride_words)
    uav_buf_arr_vars: BufArrVarMap,
    uav_counter_vars: BTreeMap<(u32, u32), u32>,
    uav_img_vars: BTreeMap<(u32, u32), (u32, u32, Sm5TexDecl)>,
    uav_img_arr_vars: UavImgArrVarMap,
    tgsm_vars: BTreeMap<u32, (u32, u32)>, // slot -> (var_id, stride_words)
    uav_buf_u64_vars: BTreeMap<(u32, u32), (u32, u32)>, // (space, reg) -> (var_id, stride_words)
    tgsm_u64_vars: BTreeMap<u32, (u32, u32)>, // slot -> (var_id, stride_words)
    t_u64: u32,
    t_i64: u32,
    t_v2u32: u32,
    const_u64_cache: BTreeMap<u64, u32>,
    t_f64: u32,
    const_f64_cache: BTreeMap<u64, u32>,
    t_f16: u32,
    t_i16: u32,
    t_u16: u32,
    wmp_rem_var: u32,
    wmp_acc_u32: u32,
    wmp_acc_f32: u32,
    wmp_acc_u64: u32,
    wmp_acc_f64: u32,
    wave_match_res_var: u32,
    t_accel_struct: Option<u32>,
    t_ray_query: Option<u32>,
    accel_vars: BTreeMap<(u32, u32), u32>,
    accel_arr_vars: BTreeMap<u32, (u32, u32)>, // sym_id -> (arr_var, lo)
    ray_query_vars: BTreeMap<u32, u32>,

    // Stage IO vars
    in_loc_vars: BTreeMap<u32, (u32, u32)>,
    out_loc_vars: BTreeMap<u32, u32>,
    out_i32_builtin_vars: BTreeMap<u32, u32>,
    in_pos_var: Option<u32>,
    in_front_facing_var: Option<u32>,
    in_sample_id_var: Option<u32>,
    rt_sample_count_spec_id: Option<u32>,
    in_sample_mask_var: Option<u32>,
    in_bary_var: Option<u32>,
    in_layer_var: Option<u32>,
    in_viewport_index_var: Option<u32>,
    clip_dist_in_var: Option<u32>,
    cull_dist_in_var: Option<u32>,
    clip_dist_out_var: Option<u32>,
    cull_dist_out_var: Option<u32>,
    out_pos_var: Option<u32>,
    out_depth_var: Option<u32>,
    out_sample_mask_var: Option<u32>,
    out_stencil_ref_var: Option<u32>,
    in_vertex_id: Option<u32>,
    in_base_vertex: Option<u32>,
    in_instance_id: Option<u32>,
    in_base_instance: Option<u32>,
    in_view_id: Option<u32>,
    in_gs_instance_id: Option<u32>,
    in_global_id: Option<u32>,
    in_group_id: Option<u32>,
    in_local_id: Option<u32>,
    in_local_index: Option<u32>,
    in_subgroup_size: Option<u32>,
    in_subgroup_local_id: Option<u32>,
    in_tess_coord: Option<u32>,
    in_prim_id: Option<u32>,
    in_invocation_id: Option<u32>,
    tess_level_outer_var: Option<u32>,
    tess_level_inner_var: Option<u32>,
    hs_out_pos_arr_var: Option<u32>,
    hs_out_loc_vars: BTreeMap<u32, u32>,
    hs_out_patch_vars: BTreeMap<u32, u32>,
    ds_in_patch_vars: BTreeMap<u32, u32>,
    in_cp_arr_len: u32,
    out_cp_arr_len: u32,
    in_hs_patch_phase: bool,
    cur_phase_exit_lbl: Option<u32>,
    cur_hs_instance_id_var: Option<u32>,

    // Function-local variables
    r_vars: Vec<u32>,
    x_vars: BTreeMap<u32, (u32, u32)>, // slot -> (var_id, num_regs)
    icb_var: Option<(u32, u32)>,       // (var_id, num_vec4s)
    o_vars: BTreeMap<u32, u32>,
    o_patch_vars: BTreeMap<u32, u32>,
    o_depth_shadow: Option<u32>,
    o_mask_shadow: Option<u32>,
    o_stencil_ref_shadow: Option<u32>,
    // Basic-block-local register / read-only load caches (flushed & cleared on every CF boundary)
    r_cache: Vec<CachedReg>,
    o_cache: BTreeMap<u32, CachedReg>,
    cb_cache: BTreeMap<((u32, u32), u32), CachedCb>,
    in_cache: BTreeMap<(u32, u32), CachedInput>,
    res_load_cache: BTreeMap<u32, u32>,
    cur_terminated: bool,
    body_ops: usize,
}

#[derive(Debug, Clone)]
enum CfScope {
    If {
        else_or_merge_lbl: u32,
        merge_lbl: u32,
        seen_else: bool,
    },
    Loop {
        header_lbl: u32,
        continue_lbl: u32,
        merge_lbl: u32,
    },
    Switch {
        merge_lbl: u32,
        label_map: BTreeMap<usize, (usize, u32)>,
        active_group: Option<usize>,
    },
}

impl<'a> LowerCtx<'a> {
    fn new(stage: ShaderStage, decls: &'a ProgramDecls, options: Sm5LowerOptions) -> Self {
        let mut b = SpvBuilder::new();
        b.cap(CAP_SHADER);
        if stage == ShaderStage::Geometry {
            b.cap(CAP_GEOMETRY);
        }
        if matches!(stage, ShaderStage::Hull | ShaderStage::Domain) {
            b.cap(CAP_TESSELLATION);
        }
        if decls.uses_subgroup {
            b.cap(CAP_GROUP_NON_UNIFORM);
        }
        if decls.uses_subgroup_vote {
            b.cap(CAP_GROUP_NON_UNIFORM_VOTE);
        }
        if decls.uses_subgroup_arithmetic {
            b.cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
        }
        if decls.uses_subgroup_ballot {
            b.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
        }
        if decls.uses_subgroup_shuffle {
            b.cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
        }
        if decls.uses_subgroup_quad {
            b.cap(CAP_GROUP_NON_UNIFORM_QUAD);
        }
        if stage == ShaderStage::Compute && decls.uses_deriv_ops {
            b.ext("SPV_KHR_compute_shader_derivatives");
            b.cap(CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR);
        }
        if decls.uses_view_id.is_some() {
            b.cap(CAP_MULTI_VIEW);
        }
        if decls.uses_per_primitive {
            b.ext("SPV_EXT_mesh_shader");
            b.cap(CAP_MESH_SHADING_EXT);
        }
        if decls.uses_int64_atomics {
            b.cap(CAP_INT64);
            b.cap(CAP_INT64_ATOMICS);
        }
        if decls.uses_min_lod {
            b.cap(CAP_MIN_LOD);
        }
        if stage == ShaderStage::Fragment {
            if decls.uses_sample_rate_shading || decls.uses_eval_ops {
                b.cap(CAP_SAMPLE_RATE_SHADING);
            }
            if decls.uses_eval_ops {
                b.cap(CAP_INTERPOLATION_FUNCTION);
            }
            if decls.uses_stencil_ref_out {
                b.ext("SPV_EXT_shader_stencil_export");
                b.cap(CAP_STENCIL_EXPORT_EXT);
            }
            if decls.uses_barycentrics {
                b.ext("SPV_KHR_fragment_shader_barycentric");
                b.cap(CAP_FRAGMENT_BARYCENTRIC_KHR);
            }
        }
        let glsl_id = b.alloc();
        let mut ext_ops = vec![glsl_id];
        ext_ops.extend_from_slice(&encode_str("GLSL.std.450"));
        SpvBuilder::push_inst(&mut b.ext_imports, OP_EXT_INST_IMPORT, &ext_ops);
        SpvBuilder::push_inst(&mut b.memory_model, OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

        let t_void = b.alloc();
        let t_bool = b.alloc();
        let t_u32 = b.alloc();
        let t_i32 = b.alloc();
        let t_f32 = b.alloc();
        let t_v2f32 = b.alloc();
        let t_v3f32 = b.alloc();
        let t_v2i32 = b.alloc();
        let t_v3i32 = b.alloc();
        let t_v3u32 = b.alloc();
        let t_v4u32 = b.alloc();
        let t_v4i32 = b.alloc();
        let t_v4f32 = b.alloc();
        let t_u32_x2_struct = b.alloc();
        let t_i32_x2_struct = b.alloc();
        let t_fn_void = b.alloc();
        let t_sampler = b.alloc();

        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VOID, &[t_void]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_BOOL, &[t_bool]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_INT, &[t_i32, 32, 1]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v3f32, t_f32, 3]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v2i32, t_i32, 2]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v3i32, t_i32, 3]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v3u32, t_u32, 3]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v4u32, t_u32, 4]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v4i32, t_i32, 4]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
        SpvBuilder::push_inst(
            &mut b.types_globals,
            OP_TYPE_STRUCT,
            &[t_u32_x2_struct, t_u32, t_u32],
        );
        SpvBuilder::push_inst(
            &mut b.types_globals,
            OP_TYPE_STRUCT,
            &[t_i32_x2_struct, t_i32, t_i32],
        );
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_FUNCTION, &[t_fn_void, t_void]);
        SpvBuilder::push_inst(&mut b.types_globals, OP_TYPE_SAMPLER, &[t_sampler]);

        let mut ctx = Self {
            stage,
            decls,
            options,
            b,
            glsl_id,
            t_void,
            t_bool,
            t_u32,
            t_i32,
            t_f32,
            t_v2f32,
            t_v3f32,
            t_v2i32,
            t_v3i32,
            t_v3u32,
            t_v4u32,
            t_v4i32,
            t_v4f32,
            t_u32_x2_struct,
            t_i32_x2_struct,
            t_sampler,
            u32_consts: BTreeMap::new(),
            i32_consts: BTreeMap::new(),
            f32_consts: BTreeMap::new(),
            bool_consts: (None, None),
            ivec_consts: BTreeMap::new(),
            ptr_types: BTreeMap::new(),
            image_types: BTreeMap::new(),
            sampled_image_types: BTreeMap::new(),
            cb_vars: BTreeMap::new(),
            cb_arr_vars: BTreeMap::new(),
            sparse_struct_types: BTreeMap::new(),
            tex_vars: BTreeMap::new(),
            tex_arr_vars: BTreeMap::new(),
            sampler_vars: BTreeMap::new(),
            bindless_sampler_var: None,
            struct_srv_vars: BTreeMap::new(),
            struct_srv_arr_vars: BTreeMap::new(),
            uav_vars: BTreeMap::new(),
            uav_buf_arr_vars: BTreeMap::new(),
            uav_counter_vars: BTreeMap::new(),
            uav_img_vars: BTreeMap::new(),
            uav_img_arr_vars: BTreeMap::new(),
            tgsm_vars: BTreeMap::new(),
            uav_buf_u64_vars: BTreeMap::new(),
            tgsm_u64_vars: BTreeMap::new(),
            t_u64: 0,
            t_i64: 0,
            t_v2u32: 0,
            const_u64_cache: BTreeMap::new(),
            t_f64: 0,
            const_f64_cache: BTreeMap::new(),
            t_f16: 0,
            t_i16: 0,
            t_u16: 0,
            wmp_rem_var: 0,
            wmp_acc_u32: 0,
            wmp_acc_f32: 0,
            wmp_acc_u64: 0,
            wmp_acc_f64: 0,
            wave_match_res_var: 0,
            t_accel_struct: None,
            t_ray_query: None,
            accel_vars: BTreeMap::new(),
            accel_arr_vars: BTreeMap::new(),
            ray_query_vars: BTreeMap::new(),
            in_loc_vars: BTreeMap::new(),
            out_loc_vars: BTreeMap::new(),
            out_i32_builtin_vars: BTreeMap::new(),
            in_pos_var: None,
            in_front_facing_var: None,
            in_sample_id_var: None,
            rt_sample_count_spec_id: None,
            in_sample_mask_var: None,
            in_bary_var: None,
            in_layer_var: None,
            in_viewport_index_var: None,
            clip_dist_in_var: None,
            cull_dist_in_var: None,
            clip_dist_out_var: None,
            cull_dist_out_var: None,
            out_pos_var: None,
            out_depth_var: None,
            out_sample_mask_var: None,
            out_stencil_ref_var: None,
            in_vertex_id: None,
            in_base_vertex: None,
            in_instance_id: None,
            in_base_instance: None,
            in_view_id: None,
            in_gs_instance_id: None,
            in_global_id: None,
            in_group_id: None,
            in_local_id: None,
            in_local_index: None,
            in_subgroup_size: None,
            in_subgroup_local_id: None,
            in_tess_coord: None,
            in_prim_id: None,
            in_invocation_id: None,
            tess_level_outer_var: None,
            tess_level_inner_var: None,
            hs_out_pos_arr_var: None,
            hs_out_loc_vars: BTreeMap::new(),
            hs_out_patch_vars: BTreeMap::new(),
            ds_in_patch_vars: BTreeMap::new(),
            in_cp_arr_len: 1,
            out_cp_arr_len: 1,
            in_hs_patch_phase: false,
            cur_phase_exit_lbl: None,
            cur_hs_instance_id_var: None,
            r_vars: Vec::new(),
            x_vars: BTreeMap::new(),
            icb_var: None,
            o_vars: BTreeMap::new(),
            o_patch_vars: BTreeMap::new(),
            o_depth_shadow: None,
            o_mask_shadow: None,
            o_stencil_ref_shadow: None,
            r_cache: Vec::new(),
            o_cache: BTreeMap::new(),
            cb_cache: BTreeMap::new(),
            in_cache: BTreeMap::new(),
            res_load_cache: BTreeMap::new(),
            cur_terminated: false,
            body_ops: 0,
        };
        ctx.setup_globals_and_entry(t_fn_void);
        ctx
    }

    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_CONSTANT,
            &[self.t_u32, id, val],
        );
        self.u32_consts.insert(val, id);
        id
    }

    fn const_i32_global(&mut self, val: i32) -> u32 {
        if let Some(&id) = self.i32_consts.get(&val) {
            return id;
        }
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_CONSTANT,
            &[self.t_i32, id, val as u32],
        );
        self.i32_consts.insert(val, id);
        id
    }

    fn const_ivec_global(&mut self, comps: usize, vals: [i32; 3]) -> u32 {
        if comps == 1 {
            return self.const_i32_global(vals[0]);
        }
        let (vec_ty, key_vals) = if comps == 2 {
            (self.t_v2i32, [vals[0], vals[1], 0])
        } else {
            (self.t_v3i32, vals)
        };
        if let Some(&id) = self.ivec_consts.get(&(vec_ty, key_vals)) {
            return id;
        }
        let c0 = self.const_i32_global(key_vals[0]);
        let c1 = self.const_i32_global(key_vals[1]);
        let id = self.b.alloc();
        if comps == 2 {
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_CONSTANT_COMPOSITE,
                &[vec_ty, id, c0, c1],
            );
        } else {
            let c2 = self.const_i32_global(key_vals[2]);
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_CONSTANT_COMPOSITE,
                &[vec_ty, id, c0, c1, c2],
            );
        }
        self.ivec_consts.insert((vec_ty, key_vals), id);
        id
    }

    fn ret_vec4_ty(&self, ret: Sm5RetKind) -> (u32, u32) {
        match ret {
            Sm5RetKind::F32 => (self.t_f32, self.t_v4f32),
            Sm5RetKind::S32 => (self.t_i32, self.t_v4i32),
            Sm5RetKind::U32 => (self.t_u32, self.t_v4u32),
        }
    }

    fn get_image_type(
        &mut self,
        dim: Sm5ResDim,
        ret: Sm5RetKind,
        is_uav: bool,
        img_fmt: u32,
    ) -> u32 {
        let key = (dim, ret, is_uav, img_fmt);
        if let Some(&id) = self.image_types.get(&key) {
            return id;
        }
        let (spv_dim, arrayed, ms) = dim.spv_dim_arrayed_ms();
        match (spv_dim, is_uav) {
            (0, false) => self.b.cap(CAP_SAMPLED_1D),
            (0, true) => self.b.cap(CAP_IMAGE_1D),
            (5, false) => self.b.cap(CAP_SAMPLED_BUFFER),
            (5, true) => self.b.cap(CAP_IMAGE_BUFFER),
            _ => {}
        }
        if spv_dim == 3 && arrayed == 1 {
            if is_uav {
                self.b.cap(CAP_IMAGE_CUBE_ARRAY);
            } else {
                self.b.cap(CAP_SAMPLED_CUBE_ARRAY);
            }
        }
        if ms == 1 && arrayed == 1 {
            self.b.cap(CAP_IMAGE_MS_ARRAY);
        }
        if is_uav && img_fmt == 0 {
            self.b.cap(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            self.b.cap(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        }
        let comp_ty = if img_fmt == IMAGE_FORMAT_R64I {
            self.b.cap(CAP_INT64);
            self.b.cap(CAP_INT64_IMAGE_EXT);
            self.b.ext("SPV_EXT_shader_image_int64");
            self.ensure_i64_type()
        } else if img_fmt == IMAGE_FORMAT_R64UI {
            self.b.cap(CAP_INT64);
            self.b.cap(CAP_INT64_IMAGE_EXT);
            self.b.ext("SPV_EXT_shader_image_int64");
            self.ensure_u64_type()
        } else {
            self.ret_vec4_ty(ret).0
        };
        let sampled = if is_uav { 2 } else { 1 };
        // Use Depth=2 ("no indication") for sampled non-buffer images so both normal Sample and Dref SampleCmp ops validate cleanly.
        let depth_op = if is_uav || spv_dim == 5 { 0 } else { 2 };
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_TYPE_IMAGE,
            &[
                id, comp_ty, spv_dim, depth_op, arrayed, ms, sampled, img_fmt,
            ],
        );
        self.image_types.insert(key, id);
        id
    }

    fn get_sampled_image_type(&mut self, t_img: u32) -> u32 {
        if let Some(&id) = self.sampled_image_types.get(&t_img) {
            return id;
        }
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[id, t_img],
        );
        self.sampled_image_types.insert(t_img, id);
        id
    }

    fn const_f32_bits(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.f32_consts.get(&bits) {
            return id;
        }
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_CONSTANT,
            &[self.t_f32, id, bits],
        );
        self.f32_consts.insert(bits, id);
        id
    }

    fn const_f32_as_f32(&mut self, val: f32) -> u32 {
        self.const_f32_bits(val.to_bits())
    }

    fn const_bool(&mut self, val: bool) -> u32 {
        let slot = if val {
            &mut self.bool_consts.1
        } else {
            &mut self.bool_consts.0
        };
        if let Some(id) = *slot {
            return id;
        }
        let id = self.b.alloc();
        let op = if val {
            OP_CONSTANT_TRUE
        } else {
            OP_CONSTANT_FALSE
        };
        SpvBuilder::push_inst(&mut self.b.types_globals, op, &[self.t_bool, id]);
        if val {
            self.bool_consts.1 = Some(id);
        } else {
            self.bool_consts.0 = Some(id);
        }
        id
    }

    fn ptr_type(&mut self, sc: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ptr_types.get(&(sc, pointee)) {
            return id;
        }
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_TYPE_POINTER,
            &[id, sc, pointee],
        );
        self.ptr_types.insert((sc, pointee), id);
        id
    }

    fn resolve_cb_key(&self, op: &Sm5Operand) -> ((u32, u32), u32) {
        if self.decls.is_sm51 && op.indices.len() >= 3 {
            let sym_id = op.indices[0];
            let reg = op.indices[1];
            let vec_idx = op.indices[2];
            let space = self.decls.cb_id_space.get(&sym_id).copied().unwrap_or(0);
            ((space, reg), vec_idx)
        } else {
            let slot = op.indices.first().copied().unwrap_or(0);
            let vec_idx = op.indices.get(1).copied().unwrap_or(0);
            ((0, slot), vec_idx)
        }
    }

    fn resolve_res_key(
        is_sm51: bool,
        id_space: &BTreeMap<u32, u32>,
        op: &Sm5Operand,
    ) -> (u32, u32) {
        if is_sm51 && op.indices.len() >= 2 {
            let sym_id = op.indices[0];
            let reg = op.indices[1];
            let space = id_space.get(&sym_id).copied().unwrap_or(0);
            (space, reg)
        } else {
            (0, op.indices.first().copied().unwrap_or(0))
        }
    }

    fn setup_globals_and_entry(&mut self, t_fn_void: u32) {
        let main_id = self.b.alloc();
        let mut iface_vars: Vec<u32> = Vec::new();
        let plan = build_sm5_binding_plan(self.decls);

        // Constant buffers (b#)
        let cbs: Vec<((u32, u32), u32)> =
            self.decls.cb_slots.iter().map(|(&k, &v)| (k, v)).collect();
        for (key, vec4s) in cbs {
            let len_id = self.const_u32(vec4s.max(1));
            let t_arr = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[t_arr, self.t_v4u32, len_id],
            );
            self.b.dec(t_arr, DEC_ARRAY_STRIDE, &[16]);

            let t_struct = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_STRUCT,
                &[t_struct, t_arr],
            );
            self.b.dec(t_struct, DEC_BLOCK, &[]);
            self.b.member_dec(t_struct, 0, DEC_OFFSET, &[0]);

            let ptr_struct = self.ptr_type(SC_UNIFORM, t_struct);
            let ptr_elem = self.ptr_type(SC_UNIFORM, self.t_v4u32);
            let var_id = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_struct, var_id, SC_UNIFORM],
            );
            self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            self.b.dec(var_id, DEC_BINDING, &[plan.cb[&key]]);
            self.cb_vars.insert(key, (var_id, ptr_elem));
            iface_vars.push(var_id);
        }
        // Constant buffer arrays (b#[lo..hi]) and SM 6.6 unbounded ConstantBuffer heaps
        if !self.decls.cb_arrays.is_empty() {
            self.b.ext("SPV_EXT_descriptor_indexing");
            self.b.cap(CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING);
            self.b.cap(CAP_SHADER_NON_UNIFORM);
            self.b.cap(CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            let cb_arrs: Vec<(u32, (u32, u32, u32, u32))> =
                self.decls.cb_arrays.iter().map(|(&k, &v)| (k, v)).collect();
            for (sym_id, (_space, lo, hi, vec4s)) in cb_arrs {
                let len_id = self.const_u32(vec4s.max(1));
                let t_vec_arr = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[t_vec_arr, self.t_v4u32, len_id],
                );
                self.b.dec(t_vec_arr, DEC_ARRAY_STRIDE, &[16]);

                let t_struct = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_STRUCT,
                    &[t_struct, t_vec_arr],
                );
                self.b.dec(t_struct, DEC_BLOCK, &[]);
                self.b.member_dec(t_struct, 0, DEC_OFFSET, &[0]);

                let t_arr = self.b.alloc();
                if hi == u32::MAX {
                    self.b.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_RUNTIME_ARRAY,
                        &[t_arr, t_struct],
                    );
                } else {
                    let count = hi.saturating_sub(lo).saturating_add(1).max(1);
                    let arr_len_id = self.const_u32(count);
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_ARRAY,
                        &[t_arr, t_struct, arr_len_id],
                    );
                }
                let ptr_arr = self.ptr_type(SC_UNIFORM, t_arr);
                let ptr_struct = self.ptr_type(SC_UNIFORM, t_struct);
                let ptr_elem = self.ptr_type(SC_UNIFORM, self.t_v4u32);
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_arr, var_id, SC_UNIFORM],
                );
                self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.b.dec(var_id, DEC_BINDING, &[plan.cb_arr[&sym_id]]);
                self.cb_arr_vars
                    .insert(sym_id, (var_id, ptr_struct, ptr_elem, lo, vec4s.max(1)));
                iface_vars.push(var_id);
            }
        }

        // Typed Texture / Buffer SRVs (t#)
        let texs: Vec<((u32, u32), Sm5TexDecl)> =
            self.decls.tex_srvs.iter().map(|(&k, &v)| (k, v)).collect();
        for (key, decl) in texs {
            let t_img = self.get_image_type(decl.dim, decl.ret, false, 0);
            let can_sample = !matches!(
                decl.dim,
                Sm5ResDim::Buffer | Sm5ResDim::Tex2DMS | Sm5ResDim::Tex2DMSArray
            );
            let t_sampled = can_sample.then(|| self.get_sampled_image_type(t_img));
            let ptr_img = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
            let var_id = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_img, var_id, SC_UNIFORM_CONSTANT],
            );
            self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            self.b.dec(var_id, DEC_BINDING, &[plan.tex[&key]]);
            self.tex_vars.insert(key, (var_id, t_img, t_sampled, decl));
            iface_vars.push(var_id);
        }
        // Sampled Texture / Buffer SRV arrays (t#[lo..hi])
        if !self.decls.tex_srv_arrays.is_empty() {
            self.b.ext("SPV_EXT_descriptor_indexing");
            self.b.cap(CAP_SHADER_NON_UNIFORM);
            let has_texel_buf = self
                .decls
                .tex_srv_arrays
                .values()
                .any(|&(_, _, _, d)| d.dim == Sm5ResDim::Buffer);
            let has_sampled_img = self
                .decls
                .tex_srv_arrays
                .values()
                .any(|&(_, _, _, d)| d.dim != Sm5ResDim::Buffer);
            if has_texel_buf {
                self.b.cap(CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
                self.b
                    .cap(CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
            if has_sampled_img {
                self.b.cap(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
                self.b.cap(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            }
            let tex_arrs: Vec<(u32, (u32, u32, u32, Sm5TexDecl))> = self
                .decls
                .tex_srv_arrays
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            for (sym_id, (_space, lo, hi, decl)) in tex_arrs {
                let t_img = self.get_image_type(decl.dim, decl.ret, false, 0);
                let can_sample = !matches!(
                    decl.dim,
                    Sm5ResDim::Buffer | Sm5ResDim::Tex2DMS | Sm5ResDim::Tex2DMSArray
                );
                let t_sampled = can_sample.then(|| self.get_sampled_image_type(t_img));
                let t_arr = self.b.alloc();
                if hi == u32::MAX {
                    self.b.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_RUNTIME_ARRAY,
                        &[t_arr, t_img],
                    );
                } else {
                    let count = hi.saturating_sub(lo).saturating_add(1).max(1);
                    let len_id = self.const_u32(count);
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_ARRAY,
                        &[t_arr, t_img, len_id],
                    );
                }
                let ptr_arr = self.ptr_type(SC_UNIFORM_CONSTANT, t_arr);
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_arr, var_id, SC_UNIFORM_CONSTANT],
                );
                self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.b.dec(var_id, DEC_BINDING, &[plan.tex_arr[&sym_id]]);
                self.tex_arr_vars
                    .insert(sym_id, (var_id, t_img, t_sampled, decl, lo));
                iface_vars.push(var_id);
            }
        }

        // Typed StorageImage / StorageTexelBuffer UAVs (u#)
        let typed_uavs: Vec<((u32, u32), Sm5TexDecl)> =
            self.decls.uav_typed.iter().map(|(&k, &v)| (k, v)).collect();
        for (key, decl) in typed_uavs {
            let img_fmt = if self.decls.atomic_uav_imgs.contains(&key) {
                if self.decls.atomic64_uav_imgs.contains(&key) {
                    if decl.ret == Sm5RetKind::S32 {
                        IMAGE_FORMAT_R64I
                    } else {
                        IMAGE_FORMAT_R64UI
                    }
                } else if decl.ret == Sm5RetKind::S32 {
                    24 // ImageFormat::R32i
                } else {
                    33 // ImageFormat::R32ui
                }
            } else {
                0
            };
            let t_img = self.get_image_type(decl.dim, decl.ret, true, img_fmt);
            let ptr_img = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
            let var_id = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_img, var_id, SC_UNIFORM_CONSTANT],
            );
            self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            self.b.dec(var_id, DEC_BINDING, &[plan.uav_img[&key]]);
            if self.decls.coherent_uavs.contains(&key) {
                self.b.dec(var_id, DEC_COHERENT, &[]);
            }
            self.uav_img_vars.insert(key, (var_id, t_img, decl));
            iface_vars.push(var_id);
        }
        // Typed StorageImage / StorageTexelBuffer UAV arrays (u#[lo..hi])
        if !self.decls.uav_img_arrays.is_empty() {
            self.b.ext("SPV_EXT_descriptor_indexing");
            self.b.cap(CAP_SHADER_NON_UNIFORM);
            let has_texel_buf = self
                .decls
                .uav_img_arrays
                .values()
                .any(|&(_, _, _, d)| d.dim == Sm5ResDim::Buffer);
            let has_storage_img = self
                .decls
                .uav_img_arrays
                .values()
                .any(|&(_, _, _, d)| d.dim != Sm5ResDim::Buffer);
            if has_texel_buf {
                self.b.cap(CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
                self.b
                    .cap(CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
            if has_storage_img {
                self.b.cap(CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
                self.b.cap(CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            }
            let img_arrs: Vec<(u32, (u32, u32, u32, Sm5TexDecl))> = self
                .decls
                .uav_img_arrays
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            for (sym_id, (_space, lo, hi, decl)) in img_arrs {
                let img_fmt = if self.decls.atomic_uav_img_arrays.contains(&sym_id) {
                    if self.decls.atomic64_uav_img_arrays.contains(&sym_id) {
                        if decl.ret == Sm5RetKind::S32 {
                            IMAGE_FORMAT_R64I
                        } else {
                            IMAGE_FORMAT_R64UI
                        }
                    } else if decl.ret == Sm5RetKind::S32 {
                        24 // ImageFormat::R32i
                    } else {
                        33 // ImageFormat::R32ui
                    }
                } else {
                    0
                };
                let t_img = self.get_image_type(decl.dim, decl.ret, true, img_fmt);
                let t_arr = self.b.alloc();
                if hi == u32::MAX {
                    self.b.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_RUNTIME_ARRAY,
                        &[t_arr, t_img],
                    );
                } else {
                    let count = hi.saturating_sub(lo).saturating_add(1).max(1);
                    let len_id = self.const_u32(count);
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_ARRAY,
                        &[t_arr, t_img, len_id],
                    );
                }
                let ptr_arr = self.ptr_type(SC_UNIFORM_CONSTANT, t_arr);
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_arr, var_id, SC_UNIFORM_CONSTANT],
                );
                self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.b
                    .dec(var_id, DEC_BINDING, &[plan.uav_img_arr[&sym_id]]);
                if self.decls.coherent_uav_arrays.contains(&sym_id) {
                    self.b.dec(var_id, DEC_COHERENT, &[]);
                }
                self.uav_img_arr_vars
                    .insert(sym_id, (var_id, t_img, decl, lo));
                iface_vars.push(var_id);
            }
        }

        // RaytracingAccelerationStructure resources (t#) & RayQueryKHR capability
        let needs_ray_query = !self.decls.accel_srvs.is_empty()
            || !self.decls.accel_srv_arrays.is_empty()
            || !self.decls.ray_query_ids.is_empty();
        if needs_ray_query {
            self.b.cap(CAP_RAY_QUERY_KHR);
            self.b.ext("SPV_KHR_ray_query");
            let t_as = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ACCELERATION_STRUCTURE_KHR,
                &[t_as],
            );
            self.t_accel_struct = Some(t_as);
            let ptr_as = self.ptr_type(SC_UNIFORM_CONSTANT, t_as);
            let accel_keys: Vec<(u32, u32)> = self.decls.accel_srvs.iter().copied().collect();
            for key in accel_keys {
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_as, var_id, SC_UNIFORM_CONSTANT],
                );
                self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.b.dec(var_id, DEC_BINDING, &[plan.accel[&key]]);
                self.accel_vars.insert(key, var_id);
                iface_vars.push(var_id);
            }
            if !self.decls.accel_srv_arrays.is_empty() {
                self.b.ext("SPV_EXT_descriptor_indexing");
                self.b.cap(CAP_SHADER_NON_UNIFORM);
                let accel_arrs: Vec<(u32, (u32, u32, u32))> = self
                    .decls
                    .accel_srv_arrays
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                for (sym_id, (_space, lo, hi)) in accel_arrs {
                    let t_arr = self.b.alloc();
                    if hi == u32::MAX {
                        self.b.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
                        SpvBuilder::push_inst(
                            &mut self.b.types_globals,
                            OP_TYPE_RUNTIME_ARRAY,
                            &[t_arr, t_as],
                        );
                    } else {
                        let count = hi.saturating_sub(lo).saturating_add(1).max(1);
                        let len_id = self.const_u32(count);
                        SpvBuilder::push_inst(
                            &mut self.b.types_globals,
                            OP_TYPE_ARRAY,
                            &[t_arr, t_as, len_id],
                        );
                    }
                    let ptr_arr = self.ptr_type(SC_UNIFORM_CONSTANT, t_arr);
                    let var_id = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_arr, var_id, SC_UNIFORM_CONSTANT],
                    );
                    self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                    self.b.dec(var_id, DEC_BINDING, &[plan.accel_arr[&sym_id]]);
                    self.accel_arr_vars.insert(sym_id, (var_id, lo));
                    iface_vars.push(var_id);
                }
            }
            if !self.decls.ray_query_ids.is_empty() {
                let t_rq = self.b.alloc();
                SpvBuilder::push_inst(&mut self.b.types_globals, OP_TYPE_RAY_QUERY_KHR, &[t_rq]);
                self.t_ray_query = Some(t_rq);
            }
        }

        // Samplers (s#)
        let samps: Vec<(u32, u32)> = self.decls.samplers.keys().copied().collect();
        let ptr_samp = self.ptr_type(SC_UNIFORM_CONSTANT, self.t_sampler);
        for key in samps {
            let var_id = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_samp, var_id, SC_UNIFORM_CONSTANT],
            );
            self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            self.b.dec(var_id, DEC_BINDING, &[plan.samp[&key]]);
            self.sampler_vars.insert(key, var_id);
            iface_vars.push(var_id);
        }
        if self.decls.uses_sampler_array {
            self.b.ext("SPV_EXT_descriptor_indexing");
            self.b.cap(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
            self.b.cap(CAP_SHADER_NON_UNIFORM);
            self.b.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
            self.b.cap(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            let t_rt_smp = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_smp, self.t_sampler],
            );
            let ptr_rt_smp = self.ptr_type(SC_UNIFORM_CONSTANT, t_rt_smp);
            let var_id = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_rt_smp, var_id, SC_UNIFORM_CONSTANT],
            );
            self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            self.b
                .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY]);
            self.bindless_sampler_var = Some(var_id);
            iface_vars.push(var_id);
        }

        // Structured SRVs (t#) & UAVs (u#) backed by StorageBuffer v4u32[] (when 16B-aligned) or u32[]
        let has_vec4_srv = !self.decls.vec4_struct_srvs.is_empty();
        let has_scalar_srv = self
            .decls
            .struct_srvs
            .keys()
            .any(|k| !self.decls.vec4_struct_srvs.contains(k));
        let ptr_ssbo_v4 = if has_vec4_srv {
            let t_rt_arr_v4 = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_arr_v4, self.t_v4u32],
            );
            self.b.dec(t_rt_arr_v4, DEC_ARRAY_STRIDE, &[16]);

            let t_ssbo_v4 = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_STRUCT,
                &[t_ssbo_v4, t_rt_arr_v4],
            );
            self.b.dec(t_ssbo_v4, DEC_BLOCK, &[]);
            self.b.member_dec(t_ssbo_v4, 0, DEC_OFFSET, &[0]);
            Some(self.ptr_type(SC_STORAGE_BUFFER, t_ssbo_v4))
        } else {
            None
        };
        let has_buf_arrays =
            !self.decls.struct_srv_arrays.is_empty() || !self.decls.uav_buf_arrays.is_empty();
        if has_scalar_srv
            || !self.decls.uav_strides.is_empty()
            || !self.decls.uav_counter_slots.is_empty()
            || !self.decls.struct_srvs.is_empty()
            || has_buf_arrays
        {
            let ssbo_types = if has_scalar_srv
                || !self.decls.uav_strides.is_empty()
                || !self.decls.uav_counter_slots.is_empty()
                || has_buf_arrays
            {
                let t_rt_arr = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_RUNTIME_ARRAY,
                    &[t_rt_arr, self.t_u32],
                );
                self.b.dec(t_rt_arr, DEC_ARRAY_STRIDE, &[4]);

                let t_ssbo = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_STRUCT,
                    &[t_ssbo, t_rt_arr],
                );
                self.b.dec(t_ssbo, DEC_BLOCK, &[]);
                self.b.member_dec(t_ssbo, 0, DEC_OFFSET, &[0]);

                Some((t_ssbo, self.ptr_type(SC_STORAGE_BUFFER, t_ssbo)))
            } else {
                None
            };
            let ptr_ssbo = ssbo_types.map(|(_, p)| p);
            let srvs: Vec<((u32, u32), u32)> = self
                .decls
                .struct_srvs
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            for (key, stride) in srvs {
                let is_v4 = self.decls.vec4_struct_srvs.contains(&key);
                let var_ty = if is_v4 {
                    ptr_ssbo_v4.unwrap()
                } else {
                    ptr_ssbo.unwrap()
                };
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[var_ty, var_id, SC_STORAGE_BUFFER],
                );
                self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.b.dec(var_id, DEC_BINDING, &[plan.struct_srv[&key]]);
                let stride_elems = if is_v4 {
                    (stride / 16).max(1)
                } else {
                    (stride / 4).max(1)
                };
                self.struct_srv_vars
                    .insert(key, (var_id, stride_elems, is_v4));
                iface_vars.push(var_id);
            }
            let uavs: Vec<((u32, u32), u32)> = self
                .decls
                .uav_strides
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            for (key, stride) in uavs {
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_ssbo.unwrap(), var_id, SC_STORAGE_BUFFER],
                );
                self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.b.dec(var_id, DEC_BINDING, &[plan.uav[&key]]);
                if self.decls.coherent_uavs.contains(&key) {
                    self.b.dec(var_id, DEC_COHERENT, &[]);
                }
                self.uav_vars.insert(key, (var_id, (stride / 4).max(1)));
                iface_vars.push(var_id);
                if self.decls.uav_buf_u64_keys.contains(&key) {
                    let (t_ssbo_u64, ptr_ssbo_u64) = self.ensure_ssbo_u64_type();
                    let _ = t_ssbo_u64;
                    let var64 = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_ssbo_u64, var64, SC_STORAGE_BUFFER],
                    );
                    self.b.dec(var64, DEC_DESCRIPTOR_SET, &[0]);
                    self.b.dec(var64, DEC_BINDING, &[plan.uav[&key]]);
                    if self.decls.coherent_uavs.contains(&key) {
                        self.b.dec(var64, DEC_COHERENT, &[]);
                    }
                    self.uav_buf_u64_vars
                        .insert(key, (var64, (stride / 4).max(1)));
                    iface_vars.push(var64);
                }
            }
            let counters: Vec<(u32, u32)> = self.decls.uav_counter_slots.iter().copied().collect();
            for key in counters {
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_ssbo.unwrap(), var_id, SC_STORAGE_BUFFER],
                );
                self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.b.dec(var_id, DEC_BINDING, &[plan.uav_counter[&key]]);
                self.uav_counter_vars.insert(key, var_id);
                iface_vars.push(var_id);
            }
            if has_buf_arrays {
                let (t_ssbo, ptr_block) = ssbo_types.unwrap();
                self.b.ext("SPV_EXT_descriptor_indexing");
                self.b.cap(CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);
                self.b.cap(CAP_SHADER_NON_UNIFORM);
                self.b.cap(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
                let srv_arrs: Vec<(u32, BufArrDecl)> = self
                    .decls
                    .struct_srv_arrays
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                for (sym_id, (_space, lo, hi, stride, is_raw)) in srv_arrs {
                    let t_arr = self.b.alloc();
                    if hi == u32::MAX {
                        self.b.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
                        SpvBuilder::push_inst(
                            &mut self.b.types_globals,
                            OP_TYPE_RUNTIME_ARRAY,
                            &[t_arr, t_ssbo],
                        );
                    } else {
                        let count = hi.saturating_sub(lo).saturating_add(1).max(1);
                        let len_id = self.const_u32(count);
                        SpvBuilder::push_inst(
                            &mut self.b.types_globals,
                            OP_TYPE_ARRAY,
                            &[t_arr, t_ssbo, len_id],
                        );
                    }
                    let ptr_arr = self.ptr_type(SC_STORAGE_BUFFER, t_arr);
                    let var_id = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_arr, var_id, SC_STORAGE_BUFFER],
                    );
                    self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                    self.b
                        .dec(var_id, DEC_BINDING, &[plan.struct_srv_arr[&sym_id]]);
                    self.struct_srv_arr_vars
                        .insert(sym_id, (var_id, ptr_block, (stride / 4).max(1), lo, is_raw));
                    iface_vars.push(var_id);
                }
                let uav_arrs: Vec<(u32, BufArrDecl)> = self
                    .decls
                    .uav_buf_arrays
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                for (sym_id, (_space, lo, hi, stride, is_raw)) in uav_arrs {
                    let t_arr = self.b.alloc();
                    if hi == u32::MAX {
                        self.b.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
                        SpvBuilder::push_inst(
                            &mut self.b.types_globals,
                            OP_TYPE_RUNTIME_ARRAY,
                            &[t_arr, t_ssbo],
                        );
                    } else {
                        let count = hi.saturating_sub(lo).saturating_add(1).max(1);
                        let len_id = self.const_u32(count);
                        SpvBuilder::push_inst(
                            &mut self.b.types_globals,
                            OP_TYPE_ARRAY,
                            &[t_arr, t_ssbo, len_id],
                        );
                    }
                    let ptr_arr = self.ptr_type(SC_STORAGE_BUFFER, t_arr);
                    let var_id = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_arr, var_id, SC_STORAGE_BUFFER],
                    );
                    self.b.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                    self.b
                        .dec(var_id, DEC_BINDING, &[plan.uav_buf_arr[&sym_id]]);
                    if self.decls.coherent_uav_arrays.contains(&sym_id) {
                        self.b.dec(var_id, DEC_COHERENT, &[]);
                    }
                    self.uav_buf_arr_vars
                        .insert(sym_id, (var_id, ptr_block, (stride / 4).max(1), lo, is_raw));
                    iface_vars.push(var_id);
                }
            }
        }

        // Workgroup TGSM (g#)
        let tgsms: Vec<(u32, u32, u32)> = self
            .decls
            .tgsm_decls
            .iter()
            .map(|(&k, &(s, c))| (k, s, c))
            .collect();
        for (slot, stride, count) in tgsms {
            let stride_words = (stride / 4).max(1);
            let total_words = stride.saturating_mul(count.max(1)).div_ceil(4).max(1);
            if self.decls.tgsm_u64_slots.contains(&slot) {
                let t_u64 = self.ensure_u64_type();
                let elem64_count = total_words.div_ceil(2).max(1);
                let len_id = self.const_u32(elem64_count);
                let t_arr = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[t_arr, t_u64, len_id],
                );
                let ptr_wg = self.ptr_type(SC_WORKGROUP, t_arr);
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_wg, var_id, SC_WORKGROUP],
                );
                self.tgsm_u64_vars.insert(slot, (var_id, stride_words));
                iface_vars.push(var_id);
            } else {
                let len_id = self.const_u32(total_words);
                let t_arr = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[t_arr, self.t_u32, len_id],
                );
                let ptr_wg = self.ptr_type(SC_WORKGROUP, t_arr);
                let var_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_wg, var_id, SC_WORKGROUP],
                );
                self.tgsm_vars.insert(slot, (var_id, stride_words));
                iface_vars.push(var_id);
            }
        }

        // Builtin inputs
        let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
        let ptr_in_v3u32 = self.ptr_type(SC_INPUT, self.t_v3u32);
        let ptr_in_v4u32 = self.ptr_type(SC_INPUT, self.t_v4u32);
        let ptr_in_v4i32 = self.ptr_type(SC_INPUT, self.t_v4i32);
        let ptr_in_v4f32 = self.ptr_type(SC_INPUT, self.t_v4f32);
        let ptr_out_v4f32 = self.ptr_type(SC_OUTPUT, self.t_v4f32);
        let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);

        if self.decls.uses_global_id {
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_v3u32, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_GLOBAL_INVOCATION_ID]);
            self.in_global_id = Some(v);
            iface_vars.push(v);
        }
        if self.decls.uses_group_id {
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_v3u32, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);
            self.in_group_id = Some(v);
            iface_vars.push(v);
        }
        if self.decls.uses_local_id {
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_v3u32, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);
            self.in_local_id = Some(v);
            iface_vars.push(v);
        }
        if self.decls.uses_local_index {
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.b
                .dec(v, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_INDEX]);
            self.in_local_index = Some(v);
            iface_vars.push(v);
        }
        if self.decls.uses_subgroup_size {
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_SUBGROUP_SIZE]);
            self.in_subgroup_size = Some(v);
            iface_vars.push(v);
        }
        if self.decls.uses_subgroup_lane_id {
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.b
                .dec(v, DEC_BUILTIN, &[BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID]);
            self.in_subgroup_local_id = Some(v);
            iface_vars.push(v);
        }
        if self.decls.uses_vertex_id.is_some() {
            self.b.cap(CAP_DRAW_PARAMETERS);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_VERTEX_INDEX]);
            self.in_vertex_id = Some(v);
            iface_vars.push(v);

            let bv = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, bv, SC_INPUT],
            );
            self.b.dec(bv, DEC_BUILTIN, &[BUILTIN_BASE_VERTEX]);
            self.in_base_vertex = Some(bv);
            iface_vars.push(bv);
        }
        if self.decls.uses_instance_id.is_some() {
            self.b.cap(CAP_DRAW_PARAMETERS);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_INSTANCE_INDEX]);
            self.in_instance_id = Some(v);
            iface_vars.push(v);

            let bi = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, bi, SC_INPUT],
            );
            self.b.dec(bi, DEC_BUILTIN, &[BUILTIN_BASE_INSTANCE]);
            self.in_base_instance = Some(bi);
            iface_vars.push(bi);
        }

        if self.decls.uses_view_id.is_some() {
            let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_i32, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_VIEW_INDEX]);
            if self.stage == ShaderStage::Fragment {
                self.b.dec(v, DEC_FLAT, &[]);
            }
            self.in_view_id = Some(v);
            iface_vars.push(v);
        }

        // Spec: https://docs.vulkan.org/spec/latest/chapters/interfaces.html#interfaces-builtin-variables-invocationid
        // SV_GSInstanceID is a scalar per invocation, separate from the per-vertex inputs.
        if self.decls.uses_gs_instance_id {
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_INVOCATION_ID]);
            self.in_gs_instance_id = Some(v);
            iface_vars.push(v);
        }

        // Stage inputs v#
        let is_gs = self.stage == ShaderStage::Geometry;
        let is_hs = self.stage == ShaderStage::Hull;
        let is_ds = self.stage == ShaderStage::Domain;
        let is_tess = is_hs || is_ds;
        if is_hs {
            let hs = self.decls.hs_meta.as_ref().expect("hs_meta present");
            self.in_cp_arr_len = hs.input_control_point_count.max(1);
            self.out_cp_arr_len = hs.output_control_point_count.max(1);
            let v_inv = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v_inv, SC_INPUT],
            );
            self.b.dec(v_inv, DEC_BUILTIN, &[BUILTIN_INVOCATION_ID]);
            self.in_invocation_id = Some(v_inv);
            iface_vars.push(v_inv);
            if self.decls.uses_primitive_id {
                let v_pid = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v_pid, SC_INPUT],
                );
                self.b.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                self.in_prim_id = Some(v_pid);
                iface_vars.push(v_pid);
            }
            let c4 = self.const_u32(4);
            let t_arr4_f32 = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[t_arr4_f32, self.t_f32, c4],
            );
            let p_out_arr4 = self.ptr_type(SC_OUTPUT, t_arr4_f32);
            let v_outer = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[p_out_arr4, v_outer, SC_OUTPUT],
            );
            self.b
                .dec(v_outer, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_OUTER]);
            self.b.dec(v_outer, DEC_PATCH, &[]);
            self.tess_level_outer_var = Some(v_outer);
            iface_vars.push(v_outer);

            if hs.domain != crate::tessellation::TessellatorDomain::Isoline
                || self
                    .decls
                    .hs_patch_const_out_regs
                    .values()
                    .any(OutRegInfo::has_inner_tess_factor)
            {
                let c2 = self.const_u32(2);
                let t_arr2_f32 = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[t_arr2_f32, self.t_f32, c2],
                );
                let p_out_arr2 = self.ptr_type(SC_OUTPUT, t_arr2_f32);
                let v_inner = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[p_out_arr2, v_inner, SC_OUTPUT],
                );
                self.b
                    .dec(v_inner, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_INNER]);
                self.b.dec(v_inner, DEC_PATCH, &[]);
                self.tess_level_inner_var = Some(v_inner);
                iface_vars.push(v_inner);
            }
        } else if is_ds {
            let ds = self.decls.ds_meta.as_ref().expect("ds_meta present");
            self.in_cp_arr_len = ds
                .input_control_point_count
                .unwrap_or_else(|| ds.domain.default_control_point_count())
                .max(1);
            let ptr_in_v3f32 = self.ptr_type(SC_INPUT, self.t_v3f32);
            let v_tc = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_v3f32, v_tc, SC_INPUT],
            );
            self.b.dec(v_tc, DEC_BUILTIN, &[BUILTIN_TESS_COORD]);
            self.in_tess_coord = Some(v_tc);
            iface_vars.push(v_tc);
            if self.decls.uses_primitive_id {
                let v_pid = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v_pid, SC_INPUT],
                );
                self.b.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                self.in_prim_id = Some(v_pid);
                iface_vars.push(v_pid);
            }
            if self
                .decls
                .ds_patch_const_in_regs
                .values()
                .any(InRegInfo::has_outer_tess_factor)
            {
                let c4 = self.const_u32(4);
                let t_arr4_f32 = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[t_arr4_f32, self.t_f32, c4],
                );
                let p_in_arr4 = self.ptr_type(SC_INPUT, t_arr4_f32);
                let v_outer = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[p_in_arr4, v_outer, SC_INPUT],
                );
                self.b
                    .dec(v_outer, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_OUTER]);
                self.b.dec(v_outer, DEC_PATCH, &[]);
                self.tess_level_outer_var = Some(v_outer);
                iface_vars.push(v_outer);
            }
            if self
                .decls
                .ds_patch_const_in_regs
                .values()
                .any(InRegInfo::has_inner_tess_factor)
            {
                let c2 = self.const_u32(2);
                let t_arr2_f32 = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[t_arr2_f32, self.t_f32, c2],
                );
                let p_in_arr2 = self.ptr_type(SC_INPUT, t_arr2_f32);
                let v_inner = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[p_in_arr2, v_inner, SC_INPUT],
                );
                self.b
                    .dec(v_inner, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_INNER]);
                self.b.dec(v_inner, DEC_PATCH, &[]);
                self.tess_level_inner_var = Some(v_inner);
                iface_vars.push(v_inner);
            }
            let pc_regs: Vec<(u32, InRegInfo)> = self
                .decls
                .ds_patch_const_in_regs
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect();
            for (reg, info) in pc_regs {
                if info.is_tess_factor_only() {
                    continue;
                }
                let v = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v4f32, v, SC_INPUT],
                );
                self.b.dec(v, DEC_LOCATION, &[reg]);
                self.b.dec(v, DEC_PATCH, &[]);
                self.ds_in_patch_vars.insert(reg, v);
                iface_vars.push(v);
            }
        }
        let gs_in_verts = match self.decls.gs_input_primitive {
            1 => 1u32,
            2 => 2,
            3 => 3,
            6 => 4,
            7 => 6,
            _ => 1,
        };
        let in_arr_len_id = if is_gs {
            Some(self.const_u32(gs_in_verts))
        } else if is_tess {
            Some(self.const_u32(self.in_cp_arr_len))
        } else {
            None
        };
        let in_regs: Vec<(u32, InRegInfo)> = self
            .decls
            .input_regs
            .iter()
            .map(|(&k, v)| (k, v.clone()))
            .collect();
        for (reg, info) in in_regs {
            if info.is_vertex_id || info.is_instance_id || info.is_view_id {
                continue;
            }
            if self.stage == ShaderStage::Fragment && info.is_front_face {
                if self.in_front_facing_var.is_none() {
                    let ptr_in_bool = self.ptr_type(SC_INPUT, self.t_bool);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_bool, v, SC_INPUT],
                    );
                    self.b.dec(v, DEC_BUILTIN, &[BUILTIN_FRONT_FACING]);
                    self.in_front_facing_var = Some(v);
                    iface_vars.push(v);
                }
                continue;
            }
            if self.stage == ShaderStage::Fragment && info.is_sample_index {
                if self.in_sample_id_var.is_none() {
                    let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_u32, v, SC_INPUT],
                    );
                    self.b.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_ID]);
                    self.in_sample_id_var = Some(v);
                    iface_vars.push(v);
                }
                continue;
            }
            if self.stage == ShaderStage::Fragment && info.is_layer {
                if self.in_layer_var.is_none() {
                    self.b.cap(CAP_GEOMETRY);
                    let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_i32, v, SC_INPUT],
                    );
                    self.b.dec(v, DEC_BUILTIN, &[BUILTIN_LAYER]);
                    self.b.dec(v, DEC_FLAT, &[]);
                    self.in_layer_var = Some(v);
                    iface_vars.push(v);
                }
                continue;
            }
            if self.stage == ShaderStage::Fragment && info.is_viewport_index {
                if self.in_viewport_index_var.is_none() {
                    self.b.cap(CAP_MULTI_VIEWPORT);
                    let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_i32, v, SC_INPUT],
                    );
                    self.b.dec(v, DEC_BUILTIN, &[BUILTIN_VIEWPORT_INDEX]);
                    self.b.dec(v, DEC_FLAT, &[]);
                    self.in_viewport_index_var = Some(v);
                    iface_vars.push(v);
                }
                continue;
            }
            if self.stage == ShaderStage::Fragment && info.is_prim_id {
                if self.in_prim_id.is_none() {
                    self.b.cap(CAP_GEOMETRY);
                    let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_u32, v, SC_INPUT],
                    );
                    self.b.dec(v, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                    self.b.dec(v, DEC_FLAT, &[]);
                    self.in_prim_id = Some(v);
                    iface_vars.push(v);
                }
                continue;
            }
            if info.is_clip_dist || info.is_cull_dist {
                continue;
            }
            if self.stage == ShaderStage::Fragment && info.is_barycentrics {
                if self.in_bary_var.is_none() {
                    let ptr_in_v3f32 = self.ptr_type(SC_INPUT, self.t_v3f32);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_v3f32, v, SC_INPUT],
                    );
                    self.b.dec(v, DEC_BUILTIN, &[BUILTIN_BARY_COORD_KHR]);
                    if matches!(info.interp_mode, 4 | 5 | 7) {
                        self.b.dec(v, DEC_NO_PERSPECTIVE, &[]);
                    }
                    if matches!(info.interp_mode, 3 | 5) {
                        self.b.dec(v, DEC_CENTROID, &[]);
                    } else if matches!(info.interp_mode, 6 | 7) {
                        self.b.dec(v, DEC_SAMPLE, &[]);
                    }
                    self.in_bary_var = Some(v);
                    iface_vars.push(v);
                }
                continue;
            }
            if info.is_sys_pos {
                if self.stage == ShaderStage::Fragment {
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_v4f32, v, SC_INPUT],
                    );
                    self.b.dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_COORD]);
                    self.in_pos_var = Some(v);
                    iface_vars.push(v);
                } else if is_gs || is_tess {
                    // Spec: Vulkan requires arrayed Input BuiltIn Position to be a member of a
                    // Block-decorated OpTypeStruct (`gl_PerVertex`).
                    let t_per_vtx = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_STRUCT,
                        &[t_per_vtx, self.t_v4f32],
                    );
                    self.b.dec(t_per_vtx, DEC_BLOCK, &[]);
                    self.b
                        .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                    let arr_ty = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_ARRAY,
                        &[arr_ty, t_per_vtx, in_arr_len_id.unwrap()],
                    );
                    let ptr_arr = self.ptr_type(SC_INPUT, arr_ty);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_arr, v, SC_INPUT],
                    );
                    self.in_pos_var = Some(v);
                    iface_vars.push(v);
                }
                continue;
            }
            let comp_ty = if self.stage == ShaderStage::Vertex {
                info.component_type
            } else {
                3
            };
            let base_vec_ty = match comp_ty {
                1 => self.t_v4u32,
                2 => self.t_v4i32,
                _ => self.t_v4f32,
            };
            let ptr_in_ty = if let Some(len_id) = in_arr_len_id {
                let arr_ty = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[arr_ty, base_vec_ty, len_id],
                );
                self.ptr_type(SC_INPUT, arr_ty)
            } else {
                match comp_ty {
                    1 => ptr_in_v4u32,
                    2 => ptr_in_v4i32,
                    _ => ptr_in_v4f32,
                }
            };
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_ty, v, SC_INPUT],
            );
            self.b.dec(v, DEC_LOCATION, &[reg]);
            if self.stage == ShaderStage::Fragment {
                if info.is_per_primitive {
                    self.b.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                }
                match info.interp_mode {
                    1 => self.b.dec(v, DEC_FLAT, &[]),
                    3 => self.b.dec(v, DEC_CENTROID, &[]),
                    4 => self.b.dec(v, DEC_NO_PERSPECTIVE, &[]),
                    5 => {
                        self.b.dec(v, DEC_NO_PERSPECTIVE, &[]);
                        self.b.dec(v, DEC_CENTROID, &[]);
                    }
                    6 => self.b.dec(v, DEC_SAMPLE, &[]),
                    7 => {
                        self.b.dec(v, DEC_NO_PERSPECTIVE, &[]);
                        self.b.dec(v, DEC_SAMPLE, &[]);
                    }
                    _ => {}
                }
            }
            self.in_loc_vars.insert(reg, (v, comp_ty));
            iface_vars.push(v);
        }
        if is_gs && self.decls.uses_primitive_id && self.in_prim_id.is_none() {
            let v_pid = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v_pid, SC_INPUT],
            );
            self.b.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
            self.in_prim_id = Some(v_pid);
            iface_vars.push(v_pid);
        }
        if self.decls.clip_dist_in_count > 0 {
            self.b.cap(CAP_CLIP_DISTANCE);
            let len_id = self.const_u32(self.decls.clip_dist_in_count);
            let arr_f = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[arr_f, self.t_f32, len_id],
            );
            let var_ty = if let Some(vtx_len) = in_arr_len_id {
                let outer = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[outer, arr_f, vtx_len],
                );
                outer
            } else {
                arr_f
            };
            let ptr_in = self.ptr_type(SC_INPUT, var_ty);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
            self.clip_dist_in_var = Some(v);
            iface_vars.push(v);
        }
        if self.decls.cull_dist_in_count > 0 {
            self.b.cap(CAP_CULL_DISTANCE);
            let len_id = self.const_u32(self.decls.cull_dist_in_count);
            let arr_f = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[arr_f, self.t_f32, len_id],
            );
            let var_ty = if let Some(vtx_len) = in_arr_len_id {
                let outer = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_TYPE_ARRAY,
                    &[outer, arr_f, vtx_len],
                );
                outer
            } else {
                arr_f
            };
            let ptr_in = self.ptr_type(SC_INPUT, var_ty);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
            self.cull_dist_in_var = Some(v);
            iface_vars.push(v);
        }

        // Stage outputs o#
        let out_cp_len_id = if is_hs {
            Some(self.const_u32(self.out_cp_arr_len))
        } else {
            None
        };
        let out_regs: Vec<(u32, OutRegInfo)> = self
            .decls
            .output_regs
            .iter()
            .map(|(&k, v)| (k, v.clone()))
            .collect();
        for (reg, info) in out_regs {
            if is_hs {
                if info.is_sys_pos {
                    let t_per_vtx = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_STRUCT,
                        &[t_per_vtx, self.t_v4f32],
                    );
                    self.b.dec(t_per_vtx, DEC_BLOCK, &[]);
                    self.b
                        .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                    let arr_ty = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_ARRAY,
                        &[arr_ty, t_per_vtx, out_cp_len_id.unwrap()],
                    );
                    let ptr_arr = self.ptr_type(SC_OUTPUT, arr_ty);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_arr, v, SC_OUTPUT],
                    );
                    self.hs_out_pos_arr_var = Some(v);
                    iface_vars.push(v);
                } else {
                    let arr_ty = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_ARRAY,
                        &[arr_ty, self.t_v4f32, out_cp_len_id.unwrap()],
                    );
                    let ptr_arr = self.ptr_type(SC_OUTPUT, arr_ty);
                    let v = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_VARIABLE,
                        &[ptr_arr, v, SC_OUTPUT],
                    );
                    self.b.dec(v, DEC_LOCATION, &[reg]);
                    self.hs_out_loc_vars.insert(reg, v);
                    iface_vars.push(v);
                }
                continue;
            }
            if info.is_sys_pos
                && matches!(
                    self.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                )
            {
                let v = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_out_v4f32, v, SC_OUTPUT],
                );
                self.b.dec(v, DEC_BUILTIN, &[BUILTIN_POSITION]);
                self.out_pos_var = Some(v);
                iface_vars.push(v);
                continue;
            }
            if info.is_clip_dist || info.is_cull_dist {
                continue;
            }
            if (info.is_layer || info.is_viewport_index || info.is_prim_id)
                && matches!(
                    self.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                )
            {
                let builtin = if info.is_layer {
                    if matches!(self.stage, ShaderStage::Vertex | ShaderStage::Domain) {
                        self.b.cap(CAP_SHADER_LAYER);
                        self.b.cap(CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT);
                        self.b.ext("SPV_EXT_shader_viewport_index_layer");
                    } else {
                        self.b.cap(CAP_GEOMETRY);
                    }
                    BUILTIN_LAYER
                } else if info.is_viewport_index {
                    if matches!(self.stage, ShaderStage::Vertex | ShaderStage::Domain) {
                        self.b.cap(CAP_SHADER_VIEWPORT_INDEX);
                        self.b.cap(CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT);
                        self.b.ext("SPV_EXT_shader_viewport_index_layer");
                    } else {
                        self.b.cap(CAP_MULTI_VIEWPORT);
                    }
                    BUILTIN_VIEWPORT_INDEX
                } else {
                    self.b.cap(CAP_GEOMETRY);
                    BUILTIN_PRIMITIVE_ID
                };
                let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                let v = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_out_i32, v, SC_OUTPUT],
                );
                self.b.dec(v, DEC_BUILTIN, &[builtin]);
                self.out_i32_builtin_vars.insert(reg, v);
                iface_vars.push(v);
                continue;
            }
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_out_v4f32, v, SC_OUTPUT],
            );
            if self.stage == ShaderStage::Fragment && self.options.dual_source_blending {
                if reg == 0 {
                    self.b.dec(v, DEC_LOCATION, &[0]);
                    self.b.dec(v, DEC_INDEX, &[0]);
                } else if reg == 1 && self.decls.output_regs.contains_key(&0) {
                    self.b.dec(v, DEC_LOCATION, &[0]);
                    self.b.dec(v, DEC_INDEX, &[1]);
                } else {
                    self.b.dec(v, DEC_LOCATION, &[reg]);
                }
            } else {
                self.b.dec(v, DEC_LOCATION, &[reg]);
            }
            self.out_loc_vars.insert(reg, v);
            iface_vars.push(v);
        }
        if self.decls.clip_dist_out_count > 0
            && matches!(
                self.stage,
                ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
            )
        {
            self.b.cap(CAP_CLIP_DISTANCE);
            let len_id = self.const_u32(self.decls.clip_dist_out_count);
            let arr_f = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[arr_f, self.t_f32, len_id],
            );
            let ptr_out = self.ptr_type(SC_OUTPUT, arr_f);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_out, v, SC_OUTPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
            self.clip_dist_out_var = Some(v);
            iface_vars.push(v);
        }
        if self.decls.cull_dist_out_count > 0
            && matches!(
                self.stage,
                ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
            )
        {
            self.b.cap(CAP_CULL_DISTANCE);
            let len_id = self.const_u32(self.decls.cull_dist_out_count);
            let arr_f = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[arr_f, self.t_f32, len_id],
            );
            let ptr_out = self.ptr_type(SC_OUTPUT, arr_f);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_out, v, SC_OUTPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
            self.cull_dist_out_var = Some(v);
            iface_vars.push(v);
        }
        if is_hs {
            let pc_outs: Vec<(u32, OutRegInfo)> = self
                .decls
                .hs_patch_const_out_regs
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect();
            for (reg, info) in pc_outs {
                if info.is_tess_factor_only() {
                    continue;
                }
                let v = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_VARIABLE,
                    &[ptr_out_v4f32, v, SC_OUTPUT],
                );
                self.b.dec(v, DEC_LOCATION, &[reg]);
                self.b.dec(v, DEC_PATCH, &[]);
                self.hs_out_patch_vars.insert(reg, v);
                iface_vars.push(v);
            }
        }

        let mut sample_mask_arr_ty: Option<u32> = None;
        if self.decls.uses_coverage_in && self.stage == ShaderStage::Fragment {
            let c1 = self.const_u32(1);
            let arr_u32_1 = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[arr_u32_1, self.t_u32, c1],
            );
            sample_mask_arr_ty = Some(arr_u32_1);
            let ptr_in_mask = self.ptr_type(SC_INPUT, arr_u32_1);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_in_mask, v, SC_INPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_MASK]);
            self.in_sample_mask_var = Some(v);
            iface_vars.push(v);
        }

        if self.decls.uses_depth_out && self.stage == ShaderStage::Fragment {
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_out_f32, v, SC_OUTPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_DEPTH]);
            self.out_depth_var = Some(v);
            iface_vars.push(v);
        }

        if self.decls.uses_coverage_out && self.stage == ShaderStage::Fragment {
            let arr_u32_1 = match sample_mask_arr_ty {
                Some(t) => t,
                None => {
                    let c1 = self.const_u32(1);
                    let t = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_ARRAY,
                        &[t, self.t_u32, c1],
                    );
                    t
                }
            };
            let ptr_out_mask = self.ptr_type(SC_OUTPUT, arr_u32_1);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_out_mask, v, SC_OUTPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_MASK]);
            self.out_sample_mask_var = Some(v);
            iface_vars.push(v);
        }

        if self.decls.uses_stencil_ref_out && self.stage == ShaderStage::Fragment {
            let ptr_out_u32 = self.ptr_type(SC_OUTPUT, self.t_u32);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_VARIABLE,
                &[ptr_out_u32, v, SC_OUTPUT],
            );
            self.b.dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_STENCIL_REF_EXT]);
            self.out_stencil_ref_var = Some(v);
            iface_vars.push(v);
        }

        // EntryPoint & ExecutionMode
        let em = match self.stage {
            ShaderStage::Vertex => EXEC_MODEL_VERTEX,
            ShaderStage::Hull => EXEC_MODEL_TESSELLATION_CONTROL,
            ShaderStage::Domain => EXEC_MODEL_TESSELLATION_EVALUATION,
            ShaderStage::Geometry => EXEC_MODEL_GEOMETRY,
            ShaderStage::Fragment => EXEC_MODEL_FRAGMENT,
            _ => EXEC_MODEL_GL_COMPUTE,
        };
        let mut ep = vec![em, main_id];
        ep.extend_from_slice(&encode_str("main"));
        ep.extend_from_slice(&iface_vars);
        SpvBuilder::push_inst(&mut self.b.entry_points, OP_ENTRY_POINT, &ep);

        match self.stage {
            ShaderStage::Hull => {
                let hs = self.decls.hs_meta.as_ref().expect("hs_meta present");
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_OUTPUT_VERTICES,
                        hs.output_control_point_count.clamp(1, 32),
                    ],
                );
            }
            ShaderStage::Domain => {
                let ds = self.decls.ds_meta.as_ref().expect("ds_meta present");
                let dom_mode = match ds.domain {
                    crate::tessellation::TessellatorDomain::Isoline => EXEC_MODE_ISOLINES,
                    crate::tessellation::TessellatorDomain::Tri => EXEC_MODE_TRIANGLES,
                    crate::tessellation::TessellatorDomain::Quad => EXEC_MODE_QUADS,
                };
                let part = ds
                    .partitioning_override
                    .unwrap_or(crate::tessellation::TessellatorPartitioning::Integer);
                let spacing_mode = match part {
                    crate::tessellation::TessellatorPartitioning::Integer
                    | crate::tessellation::TessellatorPartitioning::Pow2 => EXEC_MODE_SPACING_EQUAL,
                    crate::tessellation::TessellatorPartitioning::FractionalOdd => {
                        EXEC_MODE_SPACING_FRACTIONAL_ODD
                    }
                    crate::tessellation::TessellatorPartitioning::FractionalEven => {
                        EXEC_MODE_SPACING_FRACTIONAL_EVEN
                    }
                };
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, dom_mode],
                );
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, spacing_mode],
                );
                let prim = ds.output_primitive_override.unwrap_or(match ds.domain {
                    crate::tessellation::TessellatorDomain::Isoline => {
                        crate::tessellation::TessellatorOutputPrimitive::Line
                    }
                    crate::tessellation::TessellatorDomain::Tri
                    | crate::tessellation::TessellatorDomain::Quad => {
                        crate::tessellation::TessellatorOutputPrimitive::TriangleCw
                    }
                });
                let prim_mode = match prim {
                    crate::tessellation::TessellatorOutputPrimitive::Point => {
                        Some(EXEC_MODE_POINT_MODE)
                    }
                    crate::tessellation::TessellatorOutputPrimitive::Line => None,
                    crate::tessellation::TessellatorOutputPrimitive::TriangleCw => {
                        Some(EXEC_MODE_VERTEX_ORDER_CW)
                    }
                    crate::tessellation::TessellatorOutputPrimitive::TriangleCcw => {
                        Some(EXEC_MODE_VERTEX_ORDER_CCW)
                    }
                };
                if let Some(pm) = prim_mode {
                    SpvBuilder::push_inst(
                        &mut self.b.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, pm],
                    );
                }
            }
            ShaderStage::Geometry => {
                let in_mode = match self.decls.gs_input_primitive {
                    1 => EXEC_MODE_INPUT_POINTS,
                    2 => EXEC_MODE_INPUT_LINES,
                    3 => EXEC_MODE_TRIANGLES,
                    6 => EXEC_MODE_INPUT_LINES_ADJACENCY,
                    7 => EXEC_MODE_INPUT_TRIANGLES_ADJACENCY,
                    _ => EXEC_MODE_INPUT_POINTS,
                };
                let out_mode = match self.decls.gs_output_topology {
                    1 => EXEC_MODE_OUTPUT_POINTS,
                    3 => EXEC_MODE_OUTPUT_LINE_STRIP,
                    _ => EXEC_MODE_OUTPUT_TRIANGLE_STRIP,
                };
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, EXEC_MODE_INVOCATIONS, self.decls.gs_instance_count],
                );
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, in_mode],
                );
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_OUTPUT_VERTICES,
                        self.decls.gs_max_vertex_count.max(1),
                    ],
                );
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, out_mode],
                );
            }
            ShaderStage::Compute => {
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[
                        main_id,
                        EXEC_MODE_LOCAL_SIZE,
                        self.decls.workgroup_size[0].max(1),
                        self.decls.workgroup_size[1].max(1),
                        self.decls.workgroup_size[2].max(1),
                    ],
                );
                if self.decls.uses_deriv_ops {
                    SpvBuilder::push_inst(
                        &mut self.b.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
                    );
                }
            }
            ShaderStage::Fragment => {
                SpvBuilder::push_inst(
                    &mut self.b.exec_modes,
                    OP_EXECUTION_MODE,
                    &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
                );
                if self.decls.force_early_depth_stencil && !self.decls.uses_depth_out {
                    SpvBuilder::push_inst(
                        &mut self.b.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, EXEC_MODE_EARLY_FRAGMENT_TESTS],
                    );
                }
                if self.decls.uses_depth_out {
                    SpvBuilder::push_inst(
                        &mut self.b.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, EXEC_MODE_DEPTH_REPLACING],
                    );
                    if self.decls.depth_out_mode == 2 {
                        SpvBuilder::push_inst(
                            &mut self.b.exec_modes,
                            OP_EXECUTION_MODE,
                            &[main_id, EXEC_MODE_DEPTH_GREATER],
                        );
                    } else if self.decls.depth_out_mode == 3 {
                        SpvBuilder::push_inst(
                            &mut self.b.exec_modes,
                            OP_EXECUTION_MODE,
                            &[main_id, EXEC_MODE_DEPTH_LESS],
                        );
                    }
                }
                if self.decls.uses_stencil_ref_out {
                    SpvBuilder::push_inst(
                        &mut self.b.exec_modes,
                        OP_EXECUTION_MODE,
                        &[main_id, EXEC_MODE_STENCIL_REF_REPLACING_EXT],
                    );
                }
            }
            _ => {}
        }

        // Declare Function + Entry Block + Function Variables (all OpVariables MUST precede non-OpVariables)
        let ptr_fn_v4u32 = self.ptr_type(SC_FUNCTION, self.t_v4u32);
        let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
        let c0 = self.const_u32(0);

        SpvBuilder::push_inst(
            &mut self.b.body,
            OP_FUNCTION,
            &[self.t_void, main_id, 0, t_fn_void],
        );
        let entry_lbl = self.b.alloc();
        SpvBuilder::push_inst(&mut self.b.body, OP_LABEL, &[entry_lbl]);

        for _ in 0..self.decls.num_temps {
            let rv = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_fn_v4u32, rv, SC_FUNCTION],
            );
            self.r_vars.push(rv);
        }
        if let Some(t_rq) = self.t_ray_query {
            let ptr_fn_rq = self.ptr_type(SC_FUNCTION, t_rq);
            let rq_ids: Vec<u32> = self.decls.ray_query_ids.iter().copied().collect();
            for rq_id in rq_ids {
                let rv = self.b.alloc();
                SpvBuilder::push_inst(&mut self.b.body, OP_VARIABLE, &[ptr_fn_rq, rv, SC_FUNCTION]);
                self.ray_query_vars.insert(rq_id, rv);
            }
        }
        if self.decls.uses_wmp_u32
            || self.decls.uses_wmp_f32
            || self.decls.uses_wmp_u64
            || self.decls.uses_wmp_f64
        {
            let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
            let rem_v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_fn_u32, rem_v, SC_FUNCTION],
            );
            self.wmp_rem_var = rem_v;
            if self.decls.uses_wmp_u32 {
                let v = self.b.alloc();
                SpvBuilder::push_inst(&mut self.b.body, OP_VARIABLE, &[ptr_fn_u32, v, SC_FUNCTION]);
                self.wmp_acc_u32 = v;
            }
            if self.decls.uses_wmp_f32 {
                let ptr_fn_f32 = self.ptr_type(SC_FUNCTION, self.t_f32);
                let v = self.b.alloc();
                SpvBuilder::push_inst(&mut self.b.body, OP_VARIABLE, &[ptr_fn_f32, v, SC_FUNCTION]);
                self.wmp_acc_f32 = v;
            }
            if self.decls.uses_wmp_u64 {
                let t_u64 = self.ensure_u64_type();
                let ptr_fn_u64 = self.ptr_type(SC_FUNCTION, t_u64);
                let v = self.b.alloc();
                SpvBuilder::push_inst(&mut self.b.body, OP_VARIABLE, &[ptr_fn_u64, v, SC_FUNCTION]);
                self.wmp_acc_u64 = v;
            }
            if self.decls.uses_wmp_f64 {
                let t_f64 = self.ensure_f64_type();
                let ptr_fn_f64 = self.ptr_type(SC_FUNCTION, t_f64);
                let v = self.b.alloc();
                SpvBuilder::push_inst(&mut self.b.body, OP_VARIABLE, &[ptr_fn_f64, v, SC_FUNCTION]);
                self.wmp_acc_f64 = v;
            }
        }
        if self.decls.uses_wave_match {
            let ptr_fn_v4u32 = self.ptr_type(SC_FUNCTION, self.t_v4u32);
            let v = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_fn_v4u32, v, SC_FUNCTION],
            );
            self.wave_match_res_var = v;
        }
        self.r_cache = vec![CachedReg::default(); self.r_vars.len()];
        let zero_v4_const = {
            let id = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_CONSTANT_COMPOSITE,
                &[self.t_v4u32, id, c0, c0, c0, c0],
            );
            id
        };
        let x_decls: Vec<(u32, u32)> = self
            .decls
            .indexable_temps
            .iter()
            .map(|(&slot, &(n, _))| (slot, n.max(1)))
            .collect();
        let mut x_inits: Vec<(u32, u32)> = Vec::new();
        for (slot, num_regs) in x_decls {
            let len_id = self.const_u32(num_regs);
            let arr_ty = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[arr_ty, self.t_v4u32, len_id],
            );
            let ptr_arr_ty = self.ptr_type(SC_FUNCTION, arr_ty);
            let xv = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_arr_ty, xv, SC_FUNCTION],
            );
            let mut init_ops = Vec::with_capacity(2 + num_regs as usize);
            init_ops.push(arr_ty);
            let init_id = self.b.alloc();
            init_ops.push(init_id);
            for _ in 0..num_regs {
                init_ops.push(zero_v4_const);
            }
            SpvBuilder::push_inst(&mut self.b.types_globals, OP_CONSTANT_COMPOSITE, &init_ops);
            self.x_vars.insert(slot, (xv, num_regs));
            x_inits.push((xv, init_id));
        }
        let mut icb_init: Option<(u32, u32)> = None;
        if !self.decls.icb_data.is_empty() {
            let num_vec4s = self.decls.icb_data.len() as u32;
            let len_id = self.const_u32(num_vec4s);
            let arr_ty = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.types_globals,
                OP_TYPE_ARRAY,
                &[arr_ty, self.t_v4u32, len_id],
            );
            let ptr_arr_ty = self.ptr_type(SC_FUNCTION, arr_ty);
            let iv = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_arr_ty, iv, SC_FUNCTION],
            );
            let mut init_ops = Vec::with_capacity(2 + self.decls.icb_data.len());
            init_ops.push(arr_ty);
            let init_id = self.b.alloc();
            init_ops.push(init_id);
            for &row in &self.decls.icb_data {
                let c = [
                    self.const_u32(row[0]),
                    self.const_u32(row[1]),
                    self.const_u32(row[2]),
                    self.const_u32(row[3]),
                ];
                let row_id = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.types_globals,
                    OP_CONSTANT_COMPOSITE,
                    &[self.t_v4u32, row_id, c[0], c[1], c[2], c[3]],
                );
                init_ops.push(row_id);
            }
            SpvBuilder::push_inst(&mut self.b.types_globals, OP_CONSTANT_COMPOSITE, &init_ops);
            self.icb_var = Some((iv, num_vec4s));
            icb_init = Some((iv, init_id));
        }
        let out_keys: Vec<u32> = self.decls.output_regs.keys().copied().collect();
        for reg in out_keys {
            let ov = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_fn_v4u32, ov, SC_FUNCTION],
            );
            self.o_vars.insert(reg, ov);
        }
        if self.stage == ShaderStage::Hull {
            let patch_keys: Vec<u32> = self.decls.hs_patch_const_out_regs.keys().copied().collect();
            for reg in patch_keys {
                let ov = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.body,
                    OP_VARIABLE,
                    &[ptr_fn_v4u32, ov, SC_FUNCTION],
                );
                self.o_patch_vars.insert(reg, ov);
            }
            if self.decls.uses_fork_or_join_id {
                let iv = self.b.alloc();
                SpvBuilder::push_inst(
                    &mut self.b.body,
                    OP_VARIABLE,
                    &[ptr_fn_u32, iv, SC_FUNCTION],
                );
                self.cur_hs_instance_id_var = Some(iv);
            }
        }
        if self.decls.uses_depth_out && self.stage == ShaderStage::Fragment {
            let dv = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_fn_u32, dv, SC_FUNCTION],
            );
            self.o_depth_shadow = Some(dv);
        }
        if self.decls.uses_coverage_out && self.stage == ShaderStage::Fragment {
            let mv = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_fn_u32, mv, SC_FUNCTION],
            );
            self.o_mask_shadow = Some(mv);
        }
        if self.decls.uses_stencil_ref_out && self.stage == ShaderStage::Fragment {
            let sv = self.b.alloc();
            SpvBuilder::push_inst(
                &mut self.b.body,
                OP_VARIABLE,
                &[ptr_fn_u32, sv, SC_FUNCTION],
            );
            self.o_stencil_ref_shadow = Some(sv);
        }

        let zero_v4 = self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v4u32, &[c0, c0, c0, c0]);
        for &rv in &self.r_vars {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[rv, zero_v4]);
        }
        for &ov in self.o_vars.values() {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[ov, zero_v4]);
        }
        for &ov in self.o_patch_vars.values() {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[ov, zero_v4]);
        }
        if let Some(iv) = self.cur_hs_instance_id_var {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[iv, c0]);
        }
        if let Some(dv) = self.o_depth_shadow {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[dv, c0]);
        }
        if let Some(mv) = self.o_mask_shadow {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[mv, c0]);
        }
        if let Some(sv) = self.o_stencil_ref_shadow {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[sv, c0]);
        }
        for (xv, init_id) in x_inits {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[xv, init_id]);
        }
        if let Some((iv, init_id)) = icb_init {
            SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[iv, init_id]);
        }
    }

    fn emit(&mut self, op: u16, res_ty: u32, args: &[u32]) -> u32 {
        let id = self.b.alloc();
        let mut ops = Vec::with_capacity(2 + args.len());
        ops.push(res_ty);
        ops.push(id);
        ops.extend_from_slice(args);
        SpvBuilder::push_inst(&mut self.b.body, op, &ops);
        self.body_ops += 1;
        id
    }

    fn emit_void(&mut self, op: u16, args: &[u32]) {
        SpvBuilder::push_inst(&mut self.b.body, op, args);
        self.body_ops += 1;
    }

    fn glsl(&mut self, glsl_op: u32, res_ty: u32, args: &[u32]) -> u32 {
        let id = self.b.alloc();
        let mut ops = Vec::with_capacity(4 + args.len());
        ops.push(res_ty);
        ops.push(id);
        ops.push(self.glsl_id);
        ops.push(glsl_op);
        ops.extend_from_slice(args);
        SpvBuilder::push_inst(&mut self.b.body, OP_EXT_INST, &ops);
        self.body_ops += 1;
        id
    }

    fn bitcast(&mut self, res_ty: u32, val: u32) -> u32 {
        self.emit(OP_BITCAST, res_ty, &[val])
    }

    fn load(&mut self, res_ty: u32, ptr: u32) -> u32 {
        self.emit(OP_LOAD, res_ty, &[ptr])
    }

    fn load_cached_resource(&mut self, res_ty: u32, var_id: u32) -> u32 {
        if let Some(&id) = self.res_load_cache.get(&var_id) {
            return id;
        }
        let id = self.load(res_ty, var_id);
        self.res_load_cache.insert(var_id, id);
        id
    }

    fn extract_swizzled_masked(
        &mut self,
        comp_ty: u32,
        vec4: u32,
        src_op: &Sm5Operand,
        mask: u8,
    ) -> [u32; 4] {
        let mut extracted = [None; 4];
        let mut out = [0u32; 4];
        for (i, dst_lane) in out.iter_mut().enumerate() {
            if (mask & (1 << i)) == 0 {
                continue;
            }
            let sc = if src_op.num_components <= 1 {
                0usize
            } else {
                usize::from(src_op.swizzle[i] & 3)
            };
            let id = match extracted[sc] {
                Some(id) => id,
                None => {
                    let id = self.emit(OP_COMPOSITE_EXTRACT, comp_ty, &[vec4, sc as u32]);
                    extracted[sc] = Some(id);
                    id
                }
            };
            *dst_lane = id;
        }
        out
    }

    fn invalidate_reg_cache(&mut self) {
        for entry in &mut self.r_cache {
            *entry = CachedReg::default();
        }
        self.o_cache.clear();
        self.cb_cache.clear();
        self.in_cache.clear();
        self.res_load_cache.clear();
    }

    fn flush_and_invalidate_reg_cache(&mut self) {
        for (idx, entry) in self.r_cache.iter_mut().enumerate() {
            if entry.dirty_mask != 0 {
                let ptr = self.r_vars[idx];
                flush_cached_reg_entry(
                    &mut self.b,
                    &mut self.body_ops,
                    self.t_u32,
                    self.t_v4u32,
                    &mut self.u32_consts,
                    ptr,
                    entry,
                );
            }
            *entry = CachedReg::default();
        }
        for (&reg, entry) in &mut self.o_cache {
            if entry.dirty_mask != 0 {
                if let Some(&ptr) = self.o_vars.get(&reg) {
                    flush_cached_reg_entry(
                        &mut self.b,
                        &mut self.body_ops,
                        self.t_u32,
                        self.t_v4u32,
                        &mut self.u32_consts,
                        ptr,
                        entry,
                    );
                }
            }
        }
        self.o_cache.clear();
        self.cb_cache.clear();
        self.in_cache.clear();
        self.res_load_cache.clear();
    }

    fn resolve_lane_id(&mut self, lane: &mut CachedLane, kind: RegValKind) -> u32 {
        match kind {
            RegValKind::U32Raw => {
                if let Some(id) = lane.u32_id {
                    return id;
                }
                let id = if let Some(bits) = lane.const_bits {
                    self.const_u32(bits)
                } else if let Some(bid) = lane.bool_id {
                    let c_all1 = self.const_u32(0xFFFF_FFFF);
                    let c0 = self.const_u32(0);
                    self.emit(OP_SELECT, self.t_u32, &[bid, c_all1, c0])
                } else {
                    let src = lane
                        .f32_id
                        .or(lane.i32_id)
                        .expect("CachedLane missing source ID");
                    self.bitcast(self.t_u32, src)
                };
                lane.u32_id = Some(id);
                id
            }
            RegValKind::F32 => {
                if let Some(id) = lane.f32_id {
                    return id;
                }
                let id = if let Some(bits) = lane.const_bits {
                    self.const_f32_bits(bits)
                } else {
                    let src = if let Some(s) = lane.u32_id.or(lane.i32_id) {
                        s
                    } else {
                        self.resolve_lane_id(lane, RegValKind::U32Raw)
                    };
                    self.bitcast(self.t_f32, src)
                };
                lane.f32_id = Some(id);
                id
            }
            RegValKind::S32 => {
                if let Some(id) = lane.i32_id {
                    return id;
                }
                let id = if let Some(bits) = lane.const_bits {
                    self.const_i32_global(bits as i32)
                } else {
                    let src = if let Some(s) = lane.u32_id.or(lane.f32_id) {
                        s
                    } else {
                        self.resolve_lane_id(lane, RegValKind::U32Raw)
                    };
                    self.bitcast(self.t_i32, src)
                };
                lane.i32_id = Some(id);
                id
            }
        }
    }

    fn ensure_input_loaded(&mut self, vtx: u32, reg: u32) -> Result<(), AlError> {
        if self.in_cache.contains_key(&(vtx, reg)) {
            return Ok(());
        }
        if let Some((view_reg, mask)) = self.decls.uses_view_id {
            if view_reg == reg {
                if let Some(vid_var) = self.in_view_id {
                    let iv = self.load(self.t_i32, vid_var);
                    let u = self.bitcast(self.t_u32, iv);
                    let lanes = [
                        if (mask & 1) != 0 {
                            CachedLane::from_u32(u)
                        } else {
                            CachedLane::from_const_bits(0)
                        },
                        if (mask & 2) != 0 {
                            CachedLane::from_u32(u)
                        } else {
                            CachedLane::from_const_bits(0)
                        },
                        if (mask & 4) != 0 {
                            CachedLane::from_u32(u)
                        } else {
                            CachedLane::from_const_bits(0)
                        },
                        if (mask & 8) != 0 {
                            CachedLane::from_u32(u)
                        } else {
                            CachedLane::from_const_bits(0)
                        },
                    ];
                    self.in_cache.insert(
                        (vtx, reg),
                        CachedInput {
                            loaded_vec_id: 0,
                            native_kind: RegValKind::U32Raw,
                            native_comp_ty: self.t_u32,
                            lanes,
                        },
                    );
                    return Ok(());
                }
            }
        }
        if self.stage == ShaderStage::Vertex {
            if let Some((vreg, mask)) = self.decls.uses_vertex_id {
                if vreg == reg {
                    if let Some(vid_var) = self.in_vertex_id {
                        let raw_v = self.load(self.t_u32, vid_var);
                        let v = if let Some(bv_var) = self.in_base_vertex {
                            let bv = self.load(self.t_u32, bv_var);
                            let sub = self.b.alloc();
                            SpvBuilder::push_inst(
                                &mut self.b.body,
                                OP_I_SUB,
                                &[self.t_u32, sub, raw_v, bv],
                            );
                            sub
                        } else {
                            raw_v
                        };
                        let lanes = [
                            if (mask & 1) != 0 {
                                CachedLane::from_u32(v)
                            } else {
                                CachedLane::from_const_bits(0)
                            },
                            if (mask & 2) != 0 {
                                CachedLane::from_u32(v)
                            } else {
                                CachedLane::from_const_bits(0)
                            },
                            if (mask & 4) != 0 {
                                CachedLane::from_u32(v)
                            } else {
                                CachedLane::from_const_bits(0)
                            },
                            if (mask & 8) != 0 {
                                CachedLane::from_u32(v)
                            } else {
                                CachedLane::from_const_bits(0)
                            },
                        ];
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: 0,
                                native_kind: RegValKind::U32Raw,
                                native_comp_ty: self.t_u32,
                                lanes,
                            },
                        );
                        return Ok(());
                    }
                }
            }
            if let Some((ireg, mask)) = self.decls.uses_instance_id {
                if ireg == reg {
                    if let Some(iid_var) = self.in_instance_id {
                        let raw_v = self.load(self.t_u32, iid_var);
                        let v = if let Some(bi_var) = self.in_base_instance {
                            let bi = self.load(self.t_u32, bi_var);
                            let sub = self.b.alloc();
                            SpvBuilder::push_inst(
                                &mut self.b.body,
                                OP_I_SUB,
                                &[self.t_u32, sub, raw_v, bi],
                            );
                            sub
                        } else {
                            raw_v
                        };
                        let lanes = [
                            if (mask & 1) != 0 {
                                CachedLane::from_u32(v)
                            } else {
                                CachedLane::from_const_bits(0)
                            },
                            if (mask & 2) != 0 {
                                CachedLane::from_u32(v)
                            } else {
                                CachedLane::from_const_bits(0)
                            },
                            if (mask & 4) != 0 {
                                CachedLane::from_u32(v)
                            } else {
                                CachedLane::from_const_bits(0)
                            },
                            if (mask & 8) != 0 {
                                CachedLane::from_u32(v)
                            } else {
                                CachedLane::from_const_bits(0)
                            },
                        ];
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: 0,
                                native_kind: RegValKind::U32Raw,
                                native_comp_ty: self.t_u32,
                                lanes,
                            },
                        );
                        return Ok(());
                    }
                }
            }
        }

        if matches!(
            self.stage,
            ShaderStage::Geometry | ShaderStage::Hull | ShaderStage::Domain
        ) {
            let c0 = self.const_u32(0);
            let c_vtx = self.const_u32(vtx);
            if self
                .decls
                .input_regs
                .get(&reg)
                .is_some_and(|i| i.is_sys_pos)
            {
                if let Some(pos_var) = self.in_pos_var {
                    let ptr_v4 = self.ptr_type(SC_INPUT, self.t_v4f32);
                    let elem = self.emit(OP_ACCESS_CHAIN, ptr_v4, &[pos_var, c_vtx, c0]);
                    let fv = self.load(self.t_v4f32, elem);
                    self.in_cache.insert(
                        (vtx, reg),
                        CachedInput {
                            loaded_vec_id: fv,
                            native_kind: RegValKind::F32,
                            native_comp_ty: self.t_f32,
                            lanes: [CachedLane::default(); 4],
                        },
                    );
                    return Ok(());
                }
            }
            if let Some(&(mask, base_idx)) = self.decls.clip_dist_in_slots.get(&reg) {
                if let Some(cd_var) = self.clip_dist_in_var {
                    let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                    let mut lanes = [CachedLane::from_const_bits(0); 4];
                    let mut off = 0u32;
                    for lane in 0..4u32 {
                        if (mask & (1 << lane)) != 0 {
                            let idx = self.const_u32(base_idx + off);
                            let elem =
                                self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[cd_var, c_vtx, idx]);
                            let fv = self.load(self.t_f32, elem);
                            lanes[lane as usize] = CachedLane::from_f32(fv);
                            off += 1;
                        }
                    }
                    self.in_cache.insert(
                        (vtx, reg),
                        CachedInput {
                            loaded_vec_id: 0,
                            native_kind: RegValKind::F32,
                            native_comp_ty: self.t_f32,
                            lanes,
                        },
                    );
                    return Ok(());
                }
            }
            if let Some(&(mask, base_idx)) = self.decls.cull_dist_in_slots.get(&reg) {
                if let Some(cd_var) = self.cull_dist_in_var {
                    let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                    let mut lanes = [CachedLane::from_const_bits(0); 4];
                    let mut off = 0u32;
                    for lane in 0..4u32 {
                        if (mask & (1 << lane)) != 0 {
                            let idx = self.const_u32(base_idx + off);
                            let elem =
                                self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[cd_var, c_vtx, idx]);
                            let fv = self.load(self.t_f32, elem);
                            lanes[lane as usize] = CachedLane::from_f32(fv);
                            off += 1;
                        }
                    }
                    self.in_cache.insert(
                        (vtx, reg),
                        CachedInput {
                            loaded_vec_id: 0,
                            native_kind: RegValKind::F32,
                            native_comp_ty: self.t_f32,
                            lanes,
                        },
                    );
                    return Ok(());
                }
            }
            if let Some(&(loc_var, comp_ty)) = self.in_loc_vars.get(&reg) {
                let (vec_ty, comp_scalar_ty, native_kind) = match comp_ty {
                    1 => (self.t_v4u32, self.t_u32, RegValKind::U32Raw),
                    2 => (self.t_v4i32, self.t_i32, RegValKind::S32),
                    _ => (self.t_v4f32, self.t_f32, RegValKind::F32),
                };
                let ptr_v4 = self.ptr_type(SC_INPUT, vec_ty);
                let elem = self.emit(OP_ACCESS_CHAIN, ptr_v4, &[loc_var, c_vtx]);
                let vec_id = self.load(vec_ty, elem);
                self.in_cache.insert(
                    (vtx, reg),
                    CachedInput {
                        loaded_vec_id: vec_id,
                        native_kind,
                        native_comp_ty: comp_scalar_ty,
                        lanes: [CachedLane::default(); 4],
                    },
                );
                return Ok(());
            }
            self.in_cache.insert(
                (vtx, reg),
                CachedInput {
                    loaded_vec_id: 0,
                    native_kind: RegValKind::U32Raw,
                    native_comp_ty: self.t_u32,
                    lanes: [CachedLane::from_const_bits(0); 4],
                },
            );
            return Ok(());
        }

        if self.stage == ShaderStage::Fragment {
            if let Some(info) = self.decls.input_regs.get(&reg) {
                if info.is_front_face {
                    if let Some(ff_var) = self.in_front_facing_var {
                        let b = self.load(self.t_bool, ff_var);
                        let c_all1 = self.const_u32(0xFFFF_FFFF);
                        let c0 = self.const_u32(0);
                        let u = self.emit(OP_SELECT, self.t_u32, &[b, c_all1, c0]);
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: 0,
                                native_kind: RegValKind::U32Raw,
                                native_comp_ty: self.t_u32,
                                lanes: [
                                    CachedLane::from_u32(u),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                ],
                            },
                        );
                        return Ok(());
                    }
                } else if info.is_sample_index {
                    if let Some(si_var) = self.in_sample_id_var {
                        let u = self.load(self.t_u32, si_var);
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: 0,
                                native_kind: RegValKind::U32Raw,
                                native_comp_ty: self.t_u32,
                                lanes: [
                                    CachedLane::from_u32(u),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                ],
                            },
                        );
                        return Ok(());
                    }
                } else if info.is_barycentrics {
                    if let Some(b_var) = self.in_bary_var {
                        let v3 = self.load(self.t_v3f32, b_var);
                        let x = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[v3, 0]);
                        let y = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[v3, 1]);
                        let z = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[v3, 2]);
                        let f0 = self.const_f32_bits(0);
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: 0,
                                native_kind: RegValKind::F32,
                                native_comp_ty: self.t_f32,
                                lanes: [
                                    CachedLane::from_f32(x),
                                    CachedLane::from_f32(y),
                                    CachedLane::from_f32(z),
                                    CachedLane::from_f32(f0),
                                ],
                            },
                        );
                        return Ok(());
                    }
                } else if info.is_layer {
                    if let Some(lv) = self.in_layer_var {
                        let iv = self.load(self.t_i32, lv);
                        let u = self.bitcast(self.t_u32, iv);
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: 0,
                                native_kind: RegValKind::U32Raw,
                                native_comp_ty: self.t_u32,
                                lanes: [
                                    CachedLane::from_u32(u),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                ],
                            },
                        );
                        return Ok(());
                    }
                } else if info.is_viewport_index {
                    if let Some(vv) = self.in_viewport_index_var {
                        let iv = self.load(self.t_i32, vv);
                        let u = self.bitcast(self.t_u32, iv);
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: 0,
                                native_kind: RegValKind::U32Raw,
                                native_comp_ty: self.t_u32,
                                lanes: [
                                    CachedLane::from_u32(u),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                ],
                            },
                        );
                        return Ok(());
                    }
                } else if info.is_prim_id {
                    if let Some(pv) = self.in_prim_id {
                        let u = self.load(self.t_u32, pv);
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: 0,
                                native_kind: RegValKind::U32Raw,
                                native_comp_ty: self.t_u32,
                                lanes: [
                                    CachedLane::from_u32(u),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                    CachedLane::from_const_bits(0),
                                ],
                            },
                        );
                        return Ok(());
                    }
                } else if info.is_clip_dist {
                    if let Some(cd_var) = self.clip_dist_in_var {
                        if let Some(&(mask, base_idx)) = self.decls.clip_dist_in_slots.get(&reg) {
                            let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                            let mut lanes = [CachedLane::from_const_bits(0); 4];
                            let mut off = 0u32;
                            for lane in 0..4u32 {
                                if (mask & (1 << lane)) != 0 {
                                    let idx = self.const_u32(base_idx + off);
                                    let elem =
                                        self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[cd_var, idx]);
                                    let fv = self.load(self.t_f32, elem);
                                    lanes[lane as usize] = CachedLane::from_f32(fv);
                                    off += 1;
                                }
                            }
                            self.in_cache.insert(
                                (vtx, reg),
                                CachedInput {
                                    loaded_vec_id: 0,
                                    native_kind: RegValKind::F32,
                                    native_comp_ty: self.t_f32,
                                    lanes,
                                },
                            );
                            return Ok(());
                        }
                    }
                } else if info.is_cull_dist {
                    if let Some(cd_var) = self.cull_dist_in_var {
                        if let Some(&(mask, base_idx)) = self.decls.cull_dist_in_slots.get(&reg) {
                            let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                            let mut lanes = [CachedLane::from_const_bits(0); 4];
                            let mut off = 0u32;
                            for lane in 0..4u32 {
                                if (mask & (1 << lane)) != 0 {
                                    let idx = self.const_u32(base_idx + off);
                                    let elem =
                                        self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[cd_var, idx]);
                                    let fv = self.load(self.t_f32, elem);
                                    lanes[lane as usize] = CachedLane::from_f32(fv);
                                    off += 1;
                                }
                            }
                            self.in_cache.insert(
                                (vtx, reg),
                                CachedInput {
                                    loaded_vec_id: 0,
                                    native_kind: RegValKind::F32,
                                    native_comp_ty: self.t_f32,
                                    lanes,
                                },
                            );
                            return Ok(());
                        }
                    }
                } else if info.is_sys_pos {
                    if let Some(pos_var) = self.in_pos_var {
                        let fv = self.load(self.t_v4f32, pos_var);
                        self.in_cache.insert(
                            (vtx, reg),
                            CachedInput {
                                loaded_vec_id: fv,
                                native_kind: RegValKind::F32,
                                native_comp_ty: self.t_f32,
                                lanes: [CachedLane::default(); 4],
                            },
                        );
                        return Ok(());
                    }
                }
            }
        }

        if let Some(&(loc_var, comp_ty)) = self.in_loc_vars.get(&reg) {
            let (vec_ty, comp_scalar_ty, native_kind) = match comp_ty {
                1 => (self.t_v4u32, self.t_u32, RegValKind::U32Raw),
                2 => (self.t_v4i32, self.t_i32, RegValKind::S32),
                _ => (self.t_v4f32, self.t_f32, RegValKind::F32),
            };
            let vec_id = self.load(vec_ty, loc_var);
            self.in_cache.insert(
                (vtx, reg),
                CachedInput {
                    loaded_vec_id: vec_id,
                    native_kind,
                    native_comp_ty: comp_scalar_ty,
                    lanes: [CachedLane::default(); 4],
                },
            );
            return Ok(());
        }

        if self.stage == ShaderStage::Fragment && reg == 0 {
            if let Some(pos_var) = self.in_pos_var {
                let fv = self.load(self.t_v4f32, pos_var);
                self.in_cache.insert(
                    (vtx, reg),
                    CachedInput {
                        loaded_vec_id: fv,
                        native_kind: RegValKind::F32,
                        native_comp_ty: self.t_f32,
                        lanes: [CachedLane::default(); 4],
                    },
                );
                return Ok(());
            }
        }

        self.in_cache.insert(
            (vtx, reg),
            CachedInput {
                loaded_vec_id: 0,
                native_kind: RegValKind::U32Raw,
                native_comp_ty: self.t_u32,
                lanes: [CachedLane::from_const_bits(0); 4],
            },
        );
        Ok(())
    }

    fn read_src_comp_lane(&mut self, op: &Sm5Operand, comp: usize) -> Result<CachedLane, AlError> {
        match op.reg_type {
            Sm5RegType::Temp => {
                let idx = op.indices.first().copied().unwrap_or(0) as usize;
                let ptr = *self.r_vars.get(idx).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("temp register r{idx} out of bounds"),
                    )
                })?;
                if self.r_cache[idx].lanes[comp].has_any() {
                    return Ok(self.r_cache[idx].lanes[comp]);
                }
                let vec_id = match self.r_cache[idx].loaded_vec_id {
                    Some(v) => v,
                    None => {
                        let v = self.load(self.t_v4u32, ptr);
                        self.r_cache[idx].loaded_vec_id = Some(v);
                        v
                    }
                };
                let elem = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[vec_id, comp as u32]);
                let lane = CachedLane::from_u32(elem);
                self.r_cache[idx].lanes[comp] = lane;
                Ok(lane)
            }
            Sm5RegType::IndexableTemp => {
                let slot = op.indices.first().copied().unwrap_or(0);
                let &(arr_var, arr_len) = self.x_vars.get(&slot).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("undeclared indexable temp register x{slot}"),
                    )
                })?;
                let base_imm = op.indices.get(1).copied().unwrap_or(0);
                let elem_ptr = self.resolve_indexed_vec_elem_ptr(
                    arr_var,
                    arr_len,
                    base_imm,
                    op.rel_index.as_deref(),
                    comp,
                )?;
                Ok(CachedLane::from_u32(self.load(self.t_u32, elem_ptr)))
            }
            Sm5RegType::ImmediateConstantBuffer => {
                let (arr_var, arr_len) = self.icb_var.ok_or_else(|| {
                    AlError::parse("shader::dxbc", "undeclared immediate constant buffer (icb)")
                })?;
                let base_imm = op.indices.first().copied().unwrap_or(0);
                let elem_ptr = self.resolve_indexed_vec_elem_ptr(
                    arr_var,
                    arr_len,
                    base_imm,
                    op.rel_index.as_deref(),
                    comp,
                )?;
                Ok(CachedLane::from_u32(self.load(self.t_u32, elem_ptr)))
            }
            Sm5RegType::Output => {
                let reg = op.indices.first().copied().unwrap_or(0);
                if self.stage == ShaderStage::Hull && self.in_hs_patch_phase {
                    if let Some(rel_op) = op.rel_index.as_deref() {
                        let val = self.read_hs_patch_reg_dyn(reg, rel_op, comp)?;
                        return Ok(CachedLane::from_u32(val));
                    }
                    let Some(&ptr) = self.o_patch_vars.get(&reg) else {
                        return Ok(CachedLane::from_const_bits(0));
                    };
                    let uv = self.load(self.t_v4u32, ptr);
                    let elem = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[uv, comp as u32]);
                    return Ok(CachedLane::from_u32(elem));
                }
                let Some(&ptr) = self.o_vars.get(&reg) else {
                    return Ok(CachedLane::from_const_bits(0));
                };
                if let Some(entry) = self.o_cache.get(&reg) {
                    if entry.lanes[comp].has_any() {
                        return Ok(entry.lanes[comp]);
                    }
                }
                let loaded_opt = self.o_cache.get(&reg).and_then(|e| e.loaded_vec_id);
                let vec_id = match loaded_opt {
                    Some(v) => v,
                    None => {
                        let v = self.load(self.t_v4u32, ptr);
                        self.o_cache.entry(reg).or_default().loaded_vec_id = Some(v);
                        v
                    }
                };
                let elem = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[vec_id, comp as u32]);
                let lane = CachedLane::from_u32(elem);
                self.o_cache.entry(reg).or_default().lanes[comp] = lane;
                Ok(lane)
            }
            Sm5RegType::InputDomainPoint => {
                if let Some(v_tc) = self.in_tess_coord {
                    if comp >= 3 {
                        return Ok(CachedLane::from_const_bits(0));
                    }
                    let v3 = self.load(self.t_v3f32, v_tc);
                    let f = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[v3, comp as u32]);
                    return Ok(CachedLane::from_f32(f));
                }
                Ok(CachedLane::from_const_bits(0))
            }
            Sm5RegType::OutputControlPointId => {
                if let Some(v_inv) = self.in_invocation_id {
                    let u = self.load(self.t_u32, v_inv);
                    return Ok(CachedLane::from_u32(u));
                }
                Ok(CachedLane::from_const_bits(0))
            }
            Sm5RegType::InputPrimitiveId => {
                if let Some(v_pid) = self.in_prim_id {
                    let u = self.load(self.t_u32, v_pid);
                    return Ok(CachedLane::from_u32(u));
                }
                Ok(CachedLane::from_const_bits(0))
            }
            Sm5RegType::InputForkInstanceId | Sm5RegType::InputJoinInstanceId => {
                if let Some(v_inst) = self.cur_hs_instance_id_var {
                    let u = self.load(self.t_u32, v_inst);
                    return Ok(CachedLane::from_u32(u));
                }
                Ok(CachedLane::from_const_bits(0))
            }
            Sm5RegType::InputControlPoint => {
                let cp_imm = op.indices.first().copied().unwrap_or(0);
                let reg = op.indices.get(1).copied().unwrap_or(0);
                let cp_idx =
                    self.resolve_cp_index_id(cp_imm, op.rel_index.as_deref(), self.in_cp_arr_len)?;
                let is_pos = self
                    .decls
                    .input_regs
                    .get(&reg)
                    .is_some_and(|i| i.is_sys_pos);
                let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                let comp_id = self.const_u32(comp as u32);
                if is_pos {
                    if let Some(pos_var) = self.in_pos_var {
                        let c0 = self.const_u32(0);
                        let elem =
                            self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[pos_var, cp_idx, c0, comp_id]);
                        let f = self.load(self.t_f32, elem);
                        return Ok(CachedLane::from_f32(f));
                    }
                } else if let Some(&(loc_var, _)) = self.in_loc_vars.get(&reg) {
                    let elem = self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[loc_var, cp_idx, comp_id]);
                    let f = self.load(self.t_f32, elem);
                    return Ok(CachedLane::from_f32(f));
                }
                Ok(CachedLane::from_const_bits(0))
            }
            Sm5RegType::OutputControlPoint => {
                let cp_imm = op.indices.first().copied().unwrap_or(0);
                let reg = op.indices.get(1).copied().unwrap_or(0);
                let cp_idx =
                    self.resolve_cp_index_id(cp_imm, op.rel_index.as_deref(), self.out_cp_arr_len)?;
                let is_pos = self
                    .decls
                    .output_regs
                    .get(&reg)
                    .is_some_and(|o| o.is_sys_pos);
                let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
                let comp_id = self.const_u32(comp as u32);
                if is_pos {
                    if let Some(pos_var) = self.hs_out_pos_arr_var {
                        let c0 = self.const_u32(0);
                        let elem = self.emit(
                            OP_ACCESS_CHAIN,
                            ptr_out_f32,
                            &[pos_var, cp_idx, c0, comp_id],
                        );
                        let f = self.load(self.t_f32, elem);
                        return Ok(CachedLane::from_f32(f));
                    }
                } else if let Some(&loc_var) = self.hs_out_loc_vars.get(&reg) {
                    let elem = self.emit(OP_ACCESS_CHAIN, ptr_out_f32, &[loc_var, cp_idx, comp_id]);
                    let f = self.load(self.t_f32, elem);
                    return Ok(CachedLane::from_f32(f));
                }
                Ok(CachedLane::from_const_bits(0))
            }
            Sm5RegType::InputPatchConstant => {
                let reg = op.indices.first().copied().unwrap_or(0);
                if self.stage == ShaderStage::Hull {
                    if let Some(rel_op) = op.rel_index.as_deref() {
                        let val = self.read_hs_patch_reg_dyn(reg, rel_op, comp)?;
                        return Ok(CachedLane::from_u32(val));
                    }
                    let Some(&ptr) = self.o_patch_vars.get(&reg) else {
                        return Ok(CachedLane::from_const_bits(0));
                    };
                    let uv = self.load(self.t_v4u32, ptr);
                    let elem = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[uv, comp as u32]);
                    return Ok(CachedLane::from_u32(elem));
                }
                if let Some(rel_op) = op.rel_index.as_deref() {
                    let val = self.read_ds_patch_reg_dyn(reg, rel_op, comp)?;
                    return Ok(CachedLane::from_f32(val));
                }
                let f = self.read_ds_patch_reg_static(reg, comp);
                Ok(CachedLane::from_f32(f))
            }
            Sm5RegType::Immediate32 => Ok(CachedLane::from_const_bits(op.imm32[comp])),
            Sm5RegType::Input => {
                if self.stage == ShaderStage::Hull && op.indices.len() >= 2 {
                    let cp_imm = op.indices[0];
                    let reg = op.indices[1];
                    let cp_idx = self.resolve_cp_index_id(
                        cp_imm,
                        op.rel_index.as_deref(),
                        self.in_cp_arr_len,
                    )?;
                    let is_pos = self
                        .decls
                        .input_regs
                        .get(&reg)
                        .is_some_and(|i| i.is_sys_pos);
                    let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
                    let comp_id = self.const_u32(comp as u32);
                    if is_pos {
                        if let Some(pos_var) = self.in_pos_var {
                            let c0 = self.const_u32(0);
                            let elem = self.emit(
                                OP_ACCESS_CHAIN,
                                ptr_in_f32,
                                &[pos_var, cp_idx, c0, comp_id],
                            );
                            let f = self.load(self.t_f32, elem);
                            return Ok(CachedLane::from_f32(f));
                        }
                    } else if let Some(&(loc_var, _)) = self.in_loc_vars.get(&reg) {
                        let elem =
                            self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[loc_var, cp_idx, comp_id]);
                        let f = self.load(self.t_f32, elem);
                        return Ok(CachedLane::from_f32(f));
                    }
                    return Ok(CachedLane::from_const_bits(0));
                }
                let (vtx, reg) = if self.stage == ShaderStage::Geometry && op.indices.len() >= 2 {
                    (op.indices[0], op.indices[1])
                } else {
                    (0, op.indices.first().copied().unwrap_or(0))
                };
                self.ensure_input_loaded(vtx, reg)?;
                let (loaded_vec_id, native_kind, native_comp_ty, existing) = {
                    let cached = self.in_cache.get(&(vtx, reg)).unwrap();
                    (
                        cached.loaded_vec_id,
                        cached.native_kind,
                        cached.native_comp_ty,
                        cached.lanes[comp],
                    )
                };
                if existing.has_any() {
                    return Ok(existing);
                }
                let elem = self.emit(
                    OP_COMPOSITE_EXTRACT,
                    native_comp_ty,
                    &[loaded_vec_id, comp as u32],
                );
                let lane = CachedLane::from_kind_id(native_kind, elem);
                self.in_cache.get_mut(&(vtx, reg)).unwrap().lanes[comp] = lane;
                Ok(lane)
            }
            Sm5RegType::ConstantBuffer => {
                if self.decls.is_sm51 && op.indices.len() >= 3 {
                    let sym_id = op.indices[0];
                    if let Some(&(arr_var, ptr_struct, ptr_elem, lo, vec4s)) =
                        self.cb_arr_vars.get(&sym_id)
                    {
                        let base_slot = op.indices[1];
                        let vec_idx = op.indices[2];
                        let base_off = base_slot.saturating_sub(lo);
                        let (cb_idx, is_dyn) = if op.rel_index_dim == Some(1) {
                            if let Some(rel_op) = op.rel_index.as_deref() {
                                let rel_comp = if rel_op.num_components <= 1 {
                                    0usize
                                } else {
                                    usize::from(rel_op.swizzle[0] & 3)
                                };
                                let mut rl = self.read_src_comp_lane(rel_op, rel_comp)?;
                                let rv = self.resolve_lane_id(&mut rl, RegValKind::U32Raw);
                                self.write_back_src_lane_cache(rel_op, rel_comp, rl);
                                let idx = if base_off != 0 {
                                    let b = self.const_u32(base_off);
                                    self.emit(OP_I_ADD, self.t_u32, &[rv, b])
                                } else {
                                    rv
                                };
                                (idx, true)
                            } else {
                                (self.const_u32(base_off), false)
                            }
                        } else {
                            (self.const_u32(base_off), false)
                        };
                        let ptr_cb = self.emit(OP_ACCESS_CHAIN, ptr_struct, &[arr_var, cb_idx]);
                        if is_dyn {
                            self.b.dec(ptr_cb, DEC_NON_UNIFORM, &[]);
                        }
                        let c0 = self.const_u32(0);
                        let ci = self.const_u32(vec_idx.min(vec4s.saturating_sub(1)));
                        let ptr = self.emit(OP_ACCESS_CHAIN, ptr_elem, &[ptr_cb, c0, ci]);
                        if is_dyn {
                            self.b.dec(ptr, DEC_NON_UNIFORM, &[]);
                        }
                        let vec_val = self.load(self.t_v4u32, ptr);
                        let elem =
                            self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[vec_val, comp as u32]);
                        return Ok(CachedLane::from_u32(elem));
                    }
                }
                let (key, vec_idx) = self.resolve_cb_key(op);
                if let Some(rel_op) = op.rel_index.as_deref() {
                    let (cb_var, ptr_elem) = *self.cb_vars.get(&key).ok_or_else(|| {
                        AlError::parse(
                            "shader::dxbc",
                            format!("undeclared constant buffer cb{} (space {})", key.1, key.0),
                        )
                    })?;
                    let rel_comp = if rel_op.num_components <= 1 {
                        0usize
                    } else {
                        usize::from(rel_op.swizzle[0] & 3)
                    };
                    let mut rl = self.read_src_comp_lane(rel_op, rel_comp)?;
                    let rv = self.resolve_lane_id(&mut rl, RegValKind::U32Raw);
                    self.write_back_src_lane_cache(rel_op, rel_comp, rl);
                    let raw_idx = if vec_idx != 0 {
                        let b = self.const_u32(vec_idx);
                        self.emit(OP_I_ADD, self.t_u32, &[rv, b])
                    } else {
                        rv
                    };
                    let vec4_len = self.decls.cb_slots.get(&key).copied().unwrap_or(1).max(1);
                    let max_idx = self.const_u32(vec4_len.saturating_sub(1));
                    let clamped_idx = self.glsl(GLSL_U_MIN, self.t_u32, &[raw_idx, max_idx]);
                    let c0 = self.const_u32(0);
                    let ptr = self.emit(OP_ACCESS_CHAIN, ptr_elem, &[cb_var, c0, clamped_idx]);
                    let vec_val = self.load(self.t_v4u32, ptr);
                    let elem = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[vec_val, comp as u32]);
                    return Ok(CachedLane::from_u32(elem));
                }
                if !self.cb_cache.contains_key(&(key, vec_idx)) {
                    let (cb_var, ptr_elem) = *self.cb_vars.get(&key).ok_or_else(|| {
                        AlError::parse(
                            "shader::dxbc",
                            format!("undeclared constant buffer cb{} (space {})", key.1, key.0),
                        )
                    })?;
                    let c0 = self.const_u32(0);
                    let ci = self.const_u32(vec_idx);
                    let ptr = self.emit(OP_ACCESS_CHAIN, ptr_elem, &[cb_var, c0, ci]);
                    let v = self.load(self.t_v4u32, ptr);
                    self.cb_cache.insert(
                        (key, vec_idx),
                        CachedCb {
                            loaded_vec_id: v,
                            lanes: [CachedLane::default(); 4],
                        },
                    );
                }
                let (loaded_vec_id, existing) = {
                    let cached = self.cb_cache.get(&(key, vec_idx)).unwrap();
                    (cached.loaded_vec_id, cached.lanes[comp])
                };
                if existing.has_any() {
                    return Ok(existing);
                }
                let elem = self.emit(
                    OP_COMPOSITE_EXTRACT,
                    self.t_u32,
                    &[loaded_vec_id, comp as u32],
                );
                let lane = CachedLane::from_u32(elem);
                self.cb_cache.get_mut(&(key, vec_idx)).unwrap().lanes[comp] = lane;
                Ok(lane)
            }
            Sm5RegType::ThreadId => {
                if comp >= 3 {
                    return Ok(CachedLane::from_const_bits(0));
                }
                let var = self.in_global_id.unwrap();
                let v = self.load_cached_resource(self.t_v3u32, var);
                Ok(CachedLane::from_u32(self.emit(
                    OP_COMPOSITE_EXTRACT,
                    self.t_u32,
                    &[v, comp as u32],
                )))
            }
            Sm5RegType::ThreadGroupId => {
                if comp >= 3 {
                    return Ok(CachedLane::from_const_bits(0));
                }
                let var = self.in_group_id.unwrap();
                let v = self.load_cached_resource(self.t_v3u32, var);
                Ok(CachedLane::from_u32(self.emit(
                    OP_COMPOSITE_EXTRACT,
                    self.t_u32,
                    &[v, comp as u32],
                )))
            }
            Sm5RegType::ThreadIdInGroup => {
                if comp >= 3 {
                    return Ok(CachedLane::from_const_bits(0));
                }
                let var = self.in_local_id.unwrap();
                let v = self.load_cached_resource(self.t_v3u32, var);
                Ok(CachedLane::from_u32(self.emit(
                    OP_COMPOSITE_EXTRACT,
                    self.t_u32,
                    &[v, comp as u32],
                )))
            }
            Sm5RegType::ThreadIdInGroupFlattened => {
                let var = self.in_local_index.unwrap();
                Ok(CachedLane::from_u32(
                    self.load_cached_resource(self.t_u32, var),
                ))
            }
            Sm5RegType::InputCoverageMask => {
                if let Some(var) = self.in_sample_mask_var {
                    let c0 = self.const_u32(0);
                    let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
                    let elem = self.emit(OP_ACCESS_CHAIN, ptr_in_u32, &[var, c0]);
                    Ok(CachedLane::from_u32(self.load(self.t_u32, elem)))
                } else {
                    Ok(CachedLane::from_const_bits(1))
                }
            }
            Sm5RegType::GsInstanceId => {
                let var = self
                    .in_gs_instance_id
                    .ok_or_else(|| AlError::parse("shader::dxbc", "missing vGSInstanceID input"))?;
                Ok(CachedLane::from_u32(
                    self.load_cached_resource(self.t_u32, var),
                ))
            }
            other => Err(AlError::parse(
                "shader::dxbc",
                format!("unsupported SM5 source register type {other:?}"),
            )),
        }
    }

    fn resolve_indexed_vec_elem_ptr(
        &mut self,
        arr_var: u32,
        arr_len: u32,
        base_imm: u32,
        rel: Option<&Sm5Operand>,
        comp: usize,
    ) -> Result<u32, AlError> {
        let idx_id = if let Some(rel_op) = rel {
            let rel_comp = if rel_op.num_components <= 1 {
                0usize
            } else {
                usize::from(rel_op.swizzle[0] & 3)
            };
            let mut lane = self.read_src_comp_lane(rel_op, rel_comp)?;
            let rv = self.resolve_lane_id(&mut lane, RegValKind::U32Raw);
            self.write_back_src_lane_cache(rel_op, rel_comp, lane);
            if base_imm != 0 {
                let b = self.const_u32(base_imm);
                self.emit(OP_I_ADD, self.t_u32, &[rv, b])
            } else {
                rv
            }
        } else {
            self.const_u32(base_imm)
        };
        let max_idx = self.const_u32(arr_len.saturating_sub(1));
        let clamped_idx = self.glsl(GLSL_U_MIN, self.t_u32, &[idx_id, max_idx]);
        let comp_id = self.const_u32(comp as u32);
        let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
        Ok(self.emit(
            OP_ACCESS_CHAIN,
            ptr_fn_u32,
            &[arr_var, clamped_idx, comp_id],
        ))
    }

    fn write_back_src_lane_cache(&mut self, op: &Sm5Operand, comp: usize, lane: CachedLane) {
        match op.reg_type {
            Sm5RegType::Temp => {
                let idx = op.indices.first().copied().unwrap_or(0) as usize;
                if let Some(entry) = self.r_cache.get_mut(idx) {
                    entry.lanes[comp] = lane;
                }
            }
            Sm5RegType::Output => {
                let reg = op.indices.first().copied().unwrap_or(0);
                if let Some(entry) = self.o_cache.get_mut(&reg) {
                    entry.lanes[comp] = lane;
                }
            }
            Sm5RegType::Input => {
                if (self.stage == ShaderStage::Hull && op.indices.len() >= 2)
                    || op.rel_index.is_some()
                {
                    return;
                }
                let (vtx, reg) = if self.stage == ShaderStage::Geometry && op.indices.len() >= 2 {
                    (op.indices[0], op.indices[1])
                } else {
                    (0, op.indices.first().copied().unwrap_or(0))
                };
                if let Some(entry) = self.in_cache.get_mut(&(vtx, reg)) {
                    entry.lanes[comp] = lane;
                }
            }
            Sm5RegType::ConstantBuffer => {
                if op.rel_index.is_some()
                    || (self.decls.is_sm51
                        && op.indices.len() >= 3
                        && self.cb_arr_vars.contains_key(&op.indices[0]))
                {
                    return;
                }
                let key = self.resolve_cb_key(op);
                if let Some(entry) = self.cb_cache.get_mut(&key) {
                    entry.lanes[comp] = lane;
                }
            }
            _ => {}
        }
    }

    fn eval_src_lanes(
        &mut self,
        op: &Sm5Operand,
        lane_mask: u8,
    ) -> Result<[CachedLane; 4], AlError> {
        let mut by_comp: [Option<CachedLane>; 4] = [None; 4];
        let mut out = [CachedLane::default(); 4];
        for (i, slot) in out.iter_mut().enumerate() {
            if (lane_mask & (1 << i)) == 0 {
                continue;
            }
            let comp = if op.num_components <= 1 {
                0usize
            } else {
                usize::from(op.swizzle[i] & 3)
            };
            let lane = match by_comp[comp] {
                Some(l) => l,
                None => {
                    let l = self.read_src_comp_lane(op, comp)?;
                    by_comp[comp] = Some(l);
                    l
                }
            };
            *slot = lane;
        }
        Ok(out)
    }

    fn eval_src_masked(
        &mut self,
        op: &Sm5Operand,
        kind: RegValKind,
        lane_mask: u8,
    ) -> Result<[u32; 4], AlError> {
        if (lane_mask & 0xF) == 0 {
            return Ok([0u32; 4]);
        }
        let effective_kind = if kind == RegValKind::U32Raw && (op.abs || op.negate) {
            RegValKind::F32
        } else {
            kind
        };
        let mut by_comp: [Option<u32>; 4] = [None; 4];
        let mut out = [0u32; 4];
        for (i, dst_lane) in out.iter_mut().enumerate() {
            if (lane_mask & (1 << i)) == 0 {
                continue;
            }
            let comp = if op.num_components <= 1 {
                0usize
            } else {
                usize::from(op.swizzle[i] & 3)
            };
            if let Some(cached_id) = by_comp[comp] {
                *dst_lane = cached_id;
                continue;
            }
            let mut lane = self.read_src_comp_lane(op, comp)?;
            let mut v = self.resolve_lane_id(&mut lane, effective_kind);
            self.write_back_src_lane_cache(op, comp, lane);

            match effective_kind {
                RegValKind::U32Raw => {}
                RegValKind::F32 => {
                    if op.abs {
                        v = self.glsl(GLSL_F_ABS, self.t_f32, &[v]);
                    }
                    if op.negate {
                        v = self.emit(OP_F_NEGATE, self.t_f32, &[v]);
                    }
                    if kind == RegValKind::U32Raw {
                        v = self.bitcast(self.t_u32, v);
                    }
                }
                RegValKind::S32 => {
                    if op.abs {
                        let c0 = self.const_u32(0);
                        let zero_i = self.bitcast(self.t_i32, c0);
                        let neg = self.emit(OP_S_NEGATE, self.t_i32, &[v]);
                        let is_neg = self.emit(OP_S_LESS_THAN, self.t_bool, &[v, zero_i]);
                        v = self.emit(OP_SELECT, self.t_i32, &[is_neg, neg, v]);
                    }
                    if op.negate {
                        v = self.emit(OP_S_NEGATE, self.t_i32, &[v]);
                    }
                }
            }
            by_comp[comp] = Some(v);
            *dst_lane = v;
        }
        Ok(out)
    }

    fn write_dst_lanes(&mut self, dst: &Sm5Operand, lanes: [CachedLane; 4]) -> Result<(), AlError> {
        let mask = dst_mask(dst);
        if mask == 0 {
            return Ok(());
        }
        if matches!(
            dst.reg_type,
            Sm5RegType::OutputDepth
                | Sm5RegType::OutputDepthGreaterEqual
                | Sm5RegType::OutputDepthLessEqual
        ) {
            if let Some(dv) = self.o_depth_shadow {
                let mut l0 = lanes[0];
                let u0 = self.resolve_lane_id(&mut l0, RegValKind::U32Raw);
                self.emit_void(OP_STORE, &[dv, u0]);
            }
            return Ok(());
        }
        if dst.reg_type == Sm5RegType::OutputCoverageMask {
            if let Some(mv) = self.o_mask_shadow {
                let mut l0 = lanes[0];
                let u0 = self.resolve_lane_id(&mut l0, RegValKind::U32Raw);
                self.emit_void(OP_STORE, &[mv, u0]);
            }
            return Ok(());
        }
        if dst.reg_type == Sm5RegType::OutputStencilRef {
            if let Some(sv) = self.o_stencil_ref_shadow {
                let mut l0 = lanes[0];
                let u0 = self.resolve_lane_id(&mut l0, RegValKind::U32Raw);
                self.emit_void(OP_STORE, &[sv, u0]);
            }
            return Ok(());
        }
        match dst.reg_type {
            Sm5RegType::Temp => {
                let idx = dst.indices.first().copied().unwrap_or(0) as usize;
                if idx >= self.r_vars.len() {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        format!("temp dst r{idx} out of bounds"),
                    ));
                }
                let entry = &mut self.r_cache[idx];
                for (i, &lane) in lanes.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        entry.lanes[i] = lane;
                    }
                }
                entry.dirty_mask |= mask;
                Ok(())
            }
            Sm5RegType::IndexableTemp => {
                let slot = dst.indices.first().copied().unwrap_or(0);
                let &(arr_var, arr_len) = self.x_vars.get(&slot).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("undeclared indexable temp dst x{slot}"),
                    )
                })?;
                let base_imm = dst.indices.get(1).copied().unwrap_or(0);
                let idx_id = if let Some(rel_op) = dst.rel_index.as_deref() {
                    let rel_comp = if rel_op.num_components <= 1 {
                        0usize
                    } else {
                        usize::from(rel_op.swizzle[0] & 3)
                    };
                    let mut rl = self.read_src_comp_lane(rel_op, rel_comp)?;
                    let rv = self.resolve_lane_id(&mut rl, RegValKind::U32Raw);
                    self.write_back_src_lane_cache(rel_op, rel_comp, rl);
                    if base_imm != 0 {
                        let b = self.const_u32(base_imm);
                        self.emit(OP_I_ADD, self.t_u32, &[rv, b])
                    } else {
                        rv
                    }
                } else {
                    self.const_u32(base_imm)
                };
                let max_idx = self.const_u32(arr_len.saturating_sub(1));
                let clamped_idx = self.glsl(GLSL_U_MIN, self.t_u32, &[idx_id, max_idx]);
                let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
                for (i, &lane) in lanes.iter().enumerate() {
                    if (mask & (1 << i)) == 0 {
                        continue;
                    }
                    let mut l = lane;
                    let val = self.resolve_lane_id(&mut l, RegValKind::U32Raw);
                    let comp_id = self.const_u32(i as u32);
                    let elem_ptr = self.emit(
                        OP_ACCESS_CHAIN,
                        ptr_fn_u32,
                        &[arr_var, clamped_idx, comp_id],
                    );
                    self.emit_void(OP_STORE, &[elem_ptr, val]);
                }
                Ok(())
            }
            Sm5RegType::Output => {
                let reg = dst.indices.first().copied().unwrap_or(0);
                if self.stage == ShaderStage::Hull && self.in_hs_patch_phase {
                    let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
                    if let Some(rel_op) = dst.rel_index.as_deref() {
                        let dyn_reg = self.eval_dyn_reg_index(reg, rel_op)?;
                        let mut vals = [0u32; 4];
                        for (i, &lane) in lanes.iter().enumerate() {
                            if (mask & (1 << i)) == 0 {
                                continue;
                            }
                            let mut l = lane;
                            vals[i] = self.resolve_lane_id(&mut l, RegValKind::U32Raw);
                        }
                        let targets: Vec<(u32, u32)> =
                            self.o_patch_vars.iter().map(|(&k, &v)| (k, v)).collect();
                        for (k, ptr) in targets {
                            let ck = self.const_u32(k);
                            let is_match = self.emit(OP_I_EQUAL, self.t_bool, &[dyn_reg, ck]);
                            for (i, &val) in vals.iter().enumerate() {
                                if (mask & (1 << i)) == 0 {
                                    continue;
                                }
                                let ci = self.const_u32(i as u32);
                                let elem = self.emit(OP_ACCESS_CHAIN, ptr_fn_u32, &[ptr, ci]);
                                let old_val = self.load(self.t_u32, elem);
                                let new_val =
                                    self.emit(OP_SELECT, self.t_u32, &[is_match, val, old_val]);
                                self.emit_void(OP_STORE, &[elem, new_val]);
                            }
                        }
                        return Ok(());
                    }
                    let Some(&ptr) = self.o_patch_vars.get(&reg) else {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("undeclared HS patch-constant output o{reg}"),
                        ));
                    };
                    for (i, &lane) in lanes.iter().enumerate() {
                        if (mask & (1 << i)) == 0 {
                            continue;
                        }
                        let mut l = lane;
                        let val = self.resolve_lane_id(&mut l, RegValKind::U32Raw);
                        let ci = self.const_u32(i as u32);
                        let elem = self.emit(OP_ACCESS_CHAIN, ptr_fn_u32, &[ptr, ci]);
                        self.emit_void(OP_STORE, &[elem, val]);
                    }
                    return Ok(());
                }
                if !self.o_vars.contains_key(&reg) {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        format!("undeclared output o{reg}"),
                    ));
                }
                let entry = self.o_cache.entry(reg).or_default();
                for (i, &lane) in lanes.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        entry.lanes[i] = lane;
                    }
                }
                entry.dirty_mask |= mask;
                Ok(())
            }
            Sm5RegType::OutputControlPoint => {
                let cp_imm = dst.indices.first().copied().unwrap_or(0);
                let reg = dst.indices.get(1).copied().unwrap_or(0);
                let cp_idx = self.resolve_cp_index_id(
                    cp_imm,
                    dst.rel_index.as_deref(),
                    self.out_cp_arr_len,
                )?;
                let is_pos = self
                    .decls
                    .output_regs
                    .get(&reg)
                    .is_some_and(|o| o.is_sys_pos);
                let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
                for (i, &lane) in lanes.iter().enumerate() {
                    if (mask & (1 << i)) == 0 {
                        continue;
                    }
                    let mut l = lane;
                    let fv = self.resolve_lane_id(&mut l, RegValKind::F32);
                    let ci = self.const_u32(i as u32);
                    if is_pos {
                        if let Some(pos_var) = self.hs_out_pos_arr_var {
                            let c0 = self.const_u32(0);
                            let elem =
                                self.emit(OP_ACCESS_CHAIN, ptr_out_f32, &[pos_var, cp_idx, c0, ci]);
                            self.emit_void(OP_STORE, &[elem, fv]);
                        }
                    } else if let Some(&loc_var) = self.hs_out_loc_vars.get(&reg) {
                        let elem = self.emit(OP_ACCESS_CHAIN, ptr_out_f32, &[loc_var, cp_idx, ci]);
                        self.emit_void(OP_STORE, &[elem, fv]);
                    }
                }
                Ok(())
            }
            other => Err(AlError::parse(
                "shader::dxbc",
                format!("unsupported SM5 destination register type {other:?}"),
            )),
        }
    }

    fn write_dst(
        &mut self,
        dst: &Sm5Operand,
        vals: [u32; 4],
        val_kind: RegValKind,
        saturate: bool,
    ) -> Result<(), AlError> {
        let mask = dst_mask(dst);
        if mask == 0 {
            return Ok(());
        }
        let mut lanes = [CachedLane::default(); 4];
        let (f0, f1) = if saturate {
            (self.const_f32_as_f32(0.0), self.const_f32_as_f32(1.0))
        } else {
            (0, 0)
        };
        for i in 0..4 {
            if (mask & (1 << i)) == 0 {
                continue;
            }
            lanes[i] = match val_kind {
                RegValKind::U32Raw => {
                    if saturate {
                        let f = self.bitcast(self.t_f32, vals[i]);
                        let cl = self.glsl(GLSL_N_CLAMP, self.t_f32, &[f, f0, f1]);
                        CachedLane::from_f32(cl)
                    } else {
                        CachedLane::from_u32(vals[i])
                    }
                }
                RegValKind::F32 => {
                    let f = if saturate {
                        self.glsl(GLSL_N_CLAMP, self.t_f32, &[vals[i], f0, f1])
                    } else {
                        vals[i]
                    };
                    CachedLane::from_f32(f)
                }
                RegValKind::S32 => CachedLane::from_i32(vals[i]),
            };
        }
        self.write_dst_lanes(dst, lanes)
    }

    fn eval_bool_cond(&mut self, op: &Sm5Operand, test_nz: bool) -> Result<u32, AlError> {
        let comp = if op.num_components <= 1 {
            0usize
        } else {
            usize::from(op.swizzle[0] & 3)
        };
        let mut lane = self.read_src_comp_lane(op, comp)?;
        if !op.abs && !op.negate {
            if let Some(bits) = lane.const_bits {
                return Ok(self.const_bool((bits != 0) == test_nz));
            }
            if let Some(bid) = lane.bool_id {
                return Ok(if test_nz {
                    bid
                } else {
                    self.emit(OP_LOGICAL_NOT, self.t_bool, &[bid])
                });
            }
        }
        let raw = if op.abs || op.negate {
            let mut f = self.resolve_lane_id(&mut lane, RegValKind::F32);
            self.write_back_src_lane_cache(op, comp, lane);
            if op.abs {
                f = self.glsl(GLSL_F_ABS, self.t_f32, &[f]);
            }
            if op.negate {
                f = self.emit(OP_F_NEGATE, self.t_f32, &[f]);
            }
            self.bitcast(self.t_u32, f)
        } else {
            let r = self.resolve_lane_id(&mut lane, RegValKind::U32Raw);
            self.write_back_src_lane_cache(op, comp, lane);
            r
        };
        let c0 = self.const_u32(0);
        Ok(self.emit(
            if test_nz { OP_I_NOT_EQUAL } else { OP_I_EQUAL },
            self.t_bool,
            &[raw, c0],
        ))
    }

    fn resolve_cp_index_id(
        &mut self,
        base_imm: u32,
        rel_op: Option<&Sm5Operand>,
        arr_len: u32,
    ) -> Result<u32, AlError> {
        let idx_id = if let Some(rel) = rel_op {
            let rel_comp = if rel.num_components <= 1 {
                0usize
            } else {
                usize::from(rel.swizzle[0] & 3)
            };
            let mut rl = self.read_src_comp_lane(rel, rel_comp)?;
            let rv = self.resolve_lane_id(&mut rl, RegValKind::U32Raw);
            self.write_back_src_lane_cache(rel, rel_comp, rl);
            if base_imm != 0 {
                let b = self.const_u32(base_imm);
                self.emit(OP_I_ADD, self.t_u32, &[rv, b])
            } else {
                rv
            }
        } else {
            self.const_u32(base_imm)
        };
        let max_idx = self.const_u32(arr_len.saturating_sub(1));
        Ok(self.glsl(GLSL_U_MIN, self.t_u32, &[idx_id, max_idx]))
    }

    fn emit_hs_cp_outputs(&mut self) -> Result<(), AlError> {
        let Some(v_inv) = self.in_invocation_id else {
            return Ok(());
        };
        let inv = self.load(self.t_u32, v_inv);
        let max_idx = self.const_u32(self.out_cp_arr_len.saturating_sub(1));
        let cp_idx = self.glsl(GLSL_U_MIN, self.t_u32, &[inv, max_idx]);
        let ptr_out_v4 = self.ptr_type(SC_OUTPUT, self.t_v4f32);
        let c0 = self.const_u32(0);
        let regs: Vec<u32> = self.o_vars.keys().copied().collect();
        for reg in regs {
            let shadow_ptr = self.o_vars[&reg];
            let has_dirty = self.o_cache.get(&reg).is_some_and(|e| e.dirty_mask != 0);
            let fv = if has_dirty {
                let mut entry = self.o_cache.remove(&reg).unwrap();
                let mut fvals = [0u32; 4];
                for (i, lane) in entry.lanes.iter_mut().enumerate() {
                    if lane.has_any() {
                        fvals[i] = self.resolve_lane_id(lane, RegValKind::F32);
                    } else {
                        let vec_id = match entry.loaded_vec_id {
                            Some(v) => v,
                            None => {
                                let v = self.load(self.t_v4u32, shadow_ptr);
                                entry.loaded_vec_id = Some(v);
                                v
                            }
                        };
                        let u = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[vec_id, i as u32]);
                        fvals[i] = self.bitcast(self.t_f32, u);
                    }
                }
                self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v4f32, &fvals)
            } else {
                let uv = self.load(self.t_v4u32, shadow_ptr);
                self.bitcast(self.t_v4f32, uv)
            };
            if self
                .decls
                .output_regs
                .get(&reg)
                .is_some_and(|o| o.is_sys_pos)
            {
                if let Some(pos_var) = self.hs_out_pos_arr_var {
                    let dst_ptr = self.emit(OP_ACCESS_CHAIN, ptr_out_v4, &[pos_var, cp_idx, c0]);
                    self.emit_void(OP_STORE, &[dst_ptr, fv]);
                }
            } else if let Some(&loc_var) = self.hs_out_loc_vars.get(&reg) {
                let dst_ptr = self.emit(OP_ACCESS_CHAIN, ptr_out_v4, &[loc_var, cp_idx]);
                self.emit_void(OP_STORE, &[dst_ptr, fv]);
            }
        }
        Ok(())
    }

    fn eval_dyn_reg_index(&mut self, base_imm: u32, rel_op: &Sm5Operand) -> Result<u32, AlError> {
        let rel_comp = if rel_op.num_components <= 1 {
            0usize
        } else {
            usize::from(rel_op.swizzle[0] & 3)
        };
        let mut rl = self.read_src_comp_lane(rel_op, rel_comp)?;
        let rv = self.resolve_lane_id(&mut rl, RegValKind::U32Raw);
        self.write_back_src_lane_cache(rel_op, rel_comp, rl);
        if base_imm != 0 {
            let b = self.const_u32(base_imm);
            Ok(self.emit(OP_I_ADD, self.t_u32, &[rv, b]))
        } else {
            Ok(rv)
        }
    }

    fn read_hs_patch_reg_dyn(
        &mut self,
        base_imm: u32,
        rel_op: &Sm5Operand,
        comp: usize,
    ) -> Result<u32, AlError> {
        let dyn_reg = self.eval_dyn_reg_index(base_imm, rel_op)?;
        let mut acc = self.const_u32(0);
        let targets: Vec<(u32, u32)> = self.o_patch_vars.iter().map(|(&k, &v)| (k, v)).collect();
        for (k, ptr) in targets {
            let uv = self.load(self.t_v4u32, ptr);
            let elem = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[uv, comp as u32]);
            let ck = self.const_u32(k);
            let is_match = self.emit(OP_I_EQUAL, self.t_bool, &[dyn_reg, ck]);
            acc = self.emit(OP_SELECT, self.t_u32, &[is_match, elem, acc]);
        }
        Ok(acc)
    }

    fn read_ds_patch_reg_static(&mut self, reg: u32, comp: usize) -> u32 {
        let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
        if let Some(info) = self.decls.ds_patch_const_in_regs.get(&reg) {
            if let Some(Some((is_inner, tf_idx))) = info.tess_factor_comps.get(comp) {
                let target = if *is_inner {
                    self.tess_level_inner_var
                } else {
                    self.tess_level_outer_var
                };
                if let Some(v_tf) = target {
                    let ci = self.const_u32((*tf_idx).min(if *is_inner { 1 } else { 3 }));
                    let elem = self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[v_tf, ci]);
                    return self.load(self.t_f32, elem);
                }
            }
        }
        if let Some(&pc_var) = self.ds_in_patch_vars.get(&reg) {
            let comp_id = self.const_u32(comp as u32);
            let elem = self.emit(OP_ACCESS_CHAIN, ptr_in_f32, &[pc_var, comp_id]);
            return self.load(self.t_f32, elem);
        }
        self.const_f32_as_f32(0.0)
    }

    fn read_ds_patch_reg_dyn(
        &mut self,
        base_imm: u32,
        rel_op: &Sm5Operand,
        comp: usize,
    ) -> Result<u32, AlError> {
        let dyn_reg = self.eval_dyn_reg_index(base_imm, rel_op)?;
        let mut regs: Vec<u32> = self.decls.ds_patch_const_in_regs.keys().copied().collect();
        for &k in self.ds_in_patch_vars.keys() {
            if !regs.contains(&k) {
                regs.push(k);
            }
        }
        regs.sort_unstable();
        let mut acc = self.const_f32_as_f32(0.0);
        for k in regs {
            let val = self.read_ds_patch_reg_static(k, comp);
            let ck = self.const_u32(k);
            let is_match = self.emit(OP_I_EQUAL, self.t_bool, &[dyn_reg, ck]);
            acc = self.emit(OP_SELECT, self.t_f32, &[is_match, val, acc]);
        }
        Ok(acc)
    }

    fn emit_hs_patch_outputs(&mut self) -> Result<(), AlError> {
        let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
        let regs: Vec<u32> = self.o_patch_vars.keys().copied().collect();
        for reg in regs {
            let shadow_ptr = self.o_patch_vars[&reg];
            let uv = self.load(self.t_v4u32, shadow_ptr);
            let fv = self.bitcast(self.t_v4f32, uv);
            if let Some(info) = self.decls.hs_patch_const_out_regs.get(&reg) {
                for (comp, slot) in info.tess_factor_comps.into_iter().enumerate() {
                    if let Some((is_inner, tf_idx)) = slot {
                        let target = if is_inner {
                            self.tess_level_inner_var
                        } else {
                            self.tess_level_outer_var
                        };
                        if let Some(v_tf) = target {
                            let s = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[fv, comp as u32]);
                            let ci = self.const_u32(tf_idx.min(if is_inner { 1 } else { 3 }));
                            let dst_ptr = self.emit(OP_ACCESS_CHAIN, ptr_out_f32, &[v_tf, ci]);
                            self.emit_void(OP_STORE, &[dst_ptr, s]);
                        }
                    }
                }
            }
            if let Some(&pc_var) = self.hs_out_patch_vars.get(&reg) {
                self.emit_void(OP_STORE, &[pc_var, fv]);
            }
        }
        Ok(())
    }

    fn lower_hs_phases(&mut self, insns: &[Sm5Instruction]) -> Result<usize, AlError> {
        enum PhaseKind {
            ControlPoint,
            Patch { instance_count: u32 },
        }
        let mut cp_insns: Option<Vec<Sm5Instruction>> = None;
        let mut patch_phases: Vec<(u32, Vec<Sm5Instruction>)> = Vec::new();
        let mut cur_kind: Option<PhaseKind> = None;
        let mut cur_buf: Vec<Sm5Instruction> = Vec::new();
        let flush_phase =
            |kind: Option<PhaseKind>,
             buf: &mut Vec<Sm5Instruction>,
             cp_out: &mut Option<Vec<Sm5Instruction>>,
             patch_out: &mut Vec<(u32, Vec<Sm5Instruction>)>| {
                if let Some(k) = kind {
                    let taken = std::mem::take(buf);
                    match k {
                        PhaseKind::ControlPoint => {
                            cp_out.get_or_insert_with(Vec::new).extend(taken);
                        }
                        PhaseKind::Patch { instance_count } => {
                            patch_out.push((instance_count.max(1), taken));
                        }
                    }
                } else {
                    buf.clear();
                }
            };
        for insn in insns {
            match insn.opcode {
                Sm5Opcode::HsDecls => {
                    flush_phase(
                        cur_kind.take(),
                        &mut cur_buf,
                        &mut cp_insns,
                        &mut patch_phases,
                    );
                }
                Sm5Opcode::HsControlPointPhase => {
                    flush_phase(
                        cur_kind.take(),
                        &mut cur_buf,
                        &mut cp_insns,
                        &mut patch_phases,
                    );
                    cur_kind = Some(PhaseKind::ControlPoint);
                }
                Sm5Opcode::HsForkPhase | Sm5Opcode::HsJoinPhase => {
                    flush_phase(
                        cur_kind.take(),
                        &mut cur_buf,
                        &mut cp_insns,
                        &mut patch_phases,
                    );
                    cur_kind = Some(PhaseKind::Patch { instance_count: 1 });
                }
                Sm5Opcode::DclHsForkPhaseInstanceCount | Sm5Opcode::DclHsJoinPhaseInstanceCount => {
                    if let Some(PhaseKind::Patch { instance_count }) = cur_kind.as_mut() {
                        *instance_count =
                            insn.scalar_args.first().copied().unwrap_or(1).clamp(1, 32);
                    }
                }
                _ => {
                    if cur_kind.is_some() {
                        cur_buf.push(insn.clone());
                    }
                }
            }
        }
        flush_phase(
            cur_kind.take(),
            &mut cur_buf,
            &mut cp_insns,
            &mut patch_phases,
        );

        // 1. Control point phase (or implicit pass-through copy when omitted).
        self.in_hs_patch_phase = false;
        if let Some(cp_body) = cp_insns {
            let cp_exit = self.b.alloc();
            self.cur_phase_exit_lbl = Some(cp_exit);
            self.lower_phase_body(&cp_body)?;
            if !self.cur_terminated {
                self.emit_hs_cp_outputs()?;
                self.invalidate_reg_cache();
                self.emit_void(OP_BRANCH, &[cp_exit]);
            } else {
                self.invalidate_reg_cache();
            }
            self.emit_void(OP_LABEL, &[cp_exit]);
            self.cur_terminated = false;
            self.cur_phase_exit_lbl = None;
        } else if let Some(v_inv) = self.in_invocation_id {
            // Pass-through HS copy: vocp[gl_InvocationID] = vicp[gl_InvocationID]
            let inv = self.load(self.t_u32, v_inv);
            let max_in = self.const_u32(self.in_cp_arr_len.saturating_sub(1));
            let in_idx = self.glsl(GLSL_U_MIN, self.t_u32, &[inv, max_in]);
            let max_out = self.const_u32(self.out_cp_arr_len.saturating_sub(1));
            let out_idx = self.glsl(GLSL_U_MIN, self.t_u32, &[inv, max_out]);
            let ptr_in_v4 = self.ptr_type(SC_INPUT, self.t_v4f32);
            let ptr_out_v4 = self.ptr_type(SC_OUTPUT, self.t_v4f32);
            let c0 = self.const_u32(0);
            if let (Some(in_p), Some(out_p)) = (self.in_pos_var, self.hs_out_pos_arr_var) {
                let sp = self.emit(OP_ACCESS_CHAIN, ptr_in_v4, &[in_p, in_idx, c0]);
                let dp = self.emit(OP_ACCESS_CHAIN, ptr_out_v4, &[out_p, out_idx, c0]);
                let val = self.load(self.t_v4f32, sp);
                self.emit_void(OP_STORE, &[dp, val]);
            }
            let loc_keys: Vec<u32> = self.hs_out_loc_vars.keys().copied().collect();
            for reg in loc_keys {
                if let Some(&(in_var, _)) = self.in_loc_vars.get(&reg) {
                    let out_var = self.hs_out_loc_vars[&reg];
                    let sp = self.emit(OP_ACCESS_CHAIN, ptr_in_v4, &[in_var, in_idx]);
                    let dp = self.emit(OP_ACCESS_CHAIN, ptr_out_v4, &[out_var, out_idx]);
                    let val = self.load(self.t_v4f32, sp);
                    self.emit_void(OP_STORE, &[dp, val]);
                }
            }
        }

        // 2. Patch-constant fork/join phases guarded by control barrier + `gl_InvocationID == 0`.
        // Vulkan SPIR-V (VUID-StandaloneSpirv-OpControlBarrier-04650) forbids WorkgroupMemory in
        // TessellationControl, and OutputMemoryKHR requires VulkanMemoryModelKHR; under GLSL450
        // use Execution=Workgroup, Memory=Invocation, Semantics=None (matching dxil.rs).
        if !patch_phases.is_empty() {
            let scope_wg = self.const_u32(SCOPE_WORKGROUP);
            let scope_inv = self.const_u32(SCOPE_INVOCATION);
            let sem_none = self.const_u32(0);
            self.emit_void(OP_CONTROL_BARRIER, &[scope_wg, scope_inv, sem_none]);
            let v_inv = self.in_invocation_id.expect("HS invocation id");
            let inv = self.load(self.t_u32, v_inv);
            let c0 = self.const_u32(0);
            let is_zero = self.emit(OP_I_EQUAL, self.t_bool, &[inv, c0]);
            let then_lbl = self.b.alloc();
            let merge_lbl = self.b.alloc();
            self.emit_void(OP_SELECTION_MERGE, &[merge_lbl, 0]);
            self.emit_void(OP_BRANCH_CONDITIONAL, &[is_zero, then_lbl, merge_lbl]);
            self.emit_void(OP_LABEL, &[then_lbl]);
            self.cur_terminated = false;
            self.in_hs_patch_phase = true;

            for (instance_count, p_body) in patch_phases {
                if instance_count > 1 {
                    if let Some(inst_var) = self.cur_hs_instance_id_var {
                        self.emit_void(OP_STORE, &[inst_var, c0]);
                        let loop_hdr = self.b.alloc();
                        let loop_body = self.b.alloc();
                        let loop_cont = self.b.alloc();
                        let loop_merge = self.b.alloc();
                        let c_cnt = self.const_u32(instance_count);
                        let c1 = self.const_u32(1);
                        self.emit_void(OP_BRANCH, &[loop_hdr]);
                        self.emit_void(OP_LABEL, &[loop_hdr]);
                        self.emit_void(OP_LOOP_MERGE, &[loop_merge, loop_cont, 0]);
                        let cur_i = self.load(self.t_u32, inst_var);
                        let cond = self.emit(OP_U_LESS_THAN, self.t_bool, &[cur_i, c_cnt]);
                        self.emit_void(OP_BRANCH_CONDITIONAL, &[cond, loop_body, loop_merge]);
                        self.emit_void(OP_LABEL, &[loop_body]);
                        self.cur_terminated = false;
                        let p_exit = self.b.alloc();
                        self.cur_phase_exit_lbl = Some(p_exit);
                        self.lower_phase_body(&p_body)?;
                        if !self.cur_terminated {
                            self.invalidate_reg_cache();
                            self.emit_void(OP_BRANCH, &[p_exit]);
                        } else {
                            self.invalidate_reg_cache();
                        }
                        self.emit_void(OP_LABEL, &[p_exit]);
                        self.cur_phase_exit_lbl = None;
                        self.emit_void(OP_BRANCH, &[loop_cont]);
                        self.emit_void(OP_LABEL, &[loop_cont]);
                        let cur_i2 = self.load(self.t_u32, inst_var);
                        let next_i = self.emit(OP_I_ADD, self.t_u32, &[cur_i2, c1]);
                        self.emit_void(OP_STORE, &[inst_var, next_i]);
                        self.emit_void(OP_BRANCH, &[loop_hdr]);
                        self.emit_void(OP_LABEL, &[loop_merge]);
                        self.cur_terminated = false;
                        continue;
                    }
                }
                let p_exit = self.b.alloc();
                self.cur_phase_exit_lbl = Some(p_exit);
                self.lower_phase_body(&p_body)?;
                if !self.cur_terminated {
                    self.invalidate_reg_cache();
                    self.emit_void(OP_BRANCH, &[p_exit]);
                } else {
                    self.invalidate_reg_cache();
                }
                self.emit_void(OP_LABEL, &[p_exit]);
                self.cur_terminated = false;
                self.cur_phase_exit_lbl = None;
            }

            self.emit_hs_patch_outputs()?;
            self.in_hs_patch_phase = false;
            self.emit_void(OP_BRANCH, &[merge_lbl]);
            self.emit_void(OP_LABEL, &[merge_lbl]);
            self.cur_terminated = false;
        }

        self.emit_void(OP_RETURN, &[]);
        self.emit_void(OP_FUNCTION_END, &[]);
        Ok(self.body_ops)
    }

    fn lower_phase_body(&mut self, insns: &[Sm5Instruction]) -> Result<(), AlError> {
        let _ = self.lower_instructions_body(insns, false)?;
        Ok(())
    }

    fn lower_instructions(&mut self, insns: &[Sm5Instruction]) -> Result<usize, AlError> {
        if self.stage == ShaderStage::Hull {
            return self.lower_hs_phases(insns);
        }
        self.lower_instructions_body(insns, true)
    }

    fn lower_instructions_body(
        &mut self,
        insns: &[Sm5Instruction],
        emit_epilogue: bool,
    ) -> Result<usize, AlError> {
        let mut cf_stack: Vec<CfScope> = Vec::new();
        let mut dead_cf_depth = 0usize;
        let mut lowered = 0usize;
        const MAX_SM5_CF_DEPTH: usize = 128;

        for (idx, insn) in insns.iter().enumerate() {
            if self.cur_terminated {
                match insn.opcode {
                    Sm5Opcode::If | Sm5Opcode::Loop | Sm5Opcode::Switch => {
                        if dead_cf_depth >= MAX_SM5_CF_DEPTH {
                            return Err(AlError::parse(
                                "shader::dxbc",
                                "SM5 control flow nesting exceeds safety limit",
                            ));
                        }
                        dead_cf_depth += 1;
                        continue;
                    }
                    Sm5Opcode::Else | Sm5Opcode::Case | Sm5Opcode::Default if dead_cf_depth > 0 => {
                        continue;
                    }
                    Sm5Opcode::Endif | Sm5Opcode::Endloop | Sm5Opcode::Endswitch
                        if dead_cf_depth > 0 =>
                    {
                        dead_cf_depth -= 1;
                        continue;
                    }
                    _ if dead_cf_depth > 0 => continue,
                    _ => {}
                }
            }
            match insn.opcode {
                Sm5Opcode::DclGlobalFlags
                | Sm5Opcode::DclConstantBuffer
                | Sm5Opcode::DclResource
                | Sm5Opcode::DclResourceRaw
                | Sm5Opcode::DclResourceStructured
                | Sm5Opcode::DclUavTyped
                | Sm5Opcode::DclUavRaw
                | Sm5Opcode::DclUavStructured
                | Sm5Opcode::DclTgsmRaw
                | Sm5Opcode::DclTgsmStructured
                | Sm5Opcode::DclSampler
                | Sm5Opcode::DclInput
                | Sm5Opcode::DclInputSgv
                | Sm5Opcode::DclInputSiv
                | Sm5Opcode::DclInputPs
                | Sm5Opcode::DclInputPsSgv
                | Sm5Opcode::DclInputPsSiv
                | Sm5Opcode::DclOutput
                | Sm5Opcode::DclOutputSgv
                | Sm5Opcode::DclOutputSiv
                | Sm5Opcode::DclTemps
                | Sm5Opcode::DclIndexableTemp
                | Sm5Opcode::DclIndexRange
                | Sm5Opcode::DclThreadGroup
                | Sm5Opcode::DclGsInputPrimitive
                | Sm5Opcode::DclOutputTopology
                | Sm5Opcode::DclMaxOutputVertexCount
                | Sm5Opcode::DclGsInstanceCount
                | Sm5Opcode::DclStream
                | Sm5Opcode::DclInputControlPointCount
                | Sm5Opcode::DclOutputControlPointCount
                | Sm5Opcode::DclTessellatorDomain
                | Sm5Opcode::DclTessellatorPartitioning
                | Sm5Opcode::DclTessellatorOutputPrimitive
                | Sm5Opcode::DclHsMaxTessfactor
                | Sm5Opcode::DclHsForkPhaseInstanceCount
                | Sm5Opcode::DclHsJoinPhaseInstanceCount
                | Sm5Opcode::HsDecls
                | Sm5Opcode::HsControlPointPhase
                | Sm5Opcode::HsForkPhase
                | Sm5Opcode::HsJoinPhase
                | Sm5Opcode::CustomData
                | Sm5Opcode::Nop => continue,

                Sm5Opcode::Case | Sm5Opcode::Default => {
                    let scope = cf_stack.last_mut().ok_or_else(|| {
                        AlError::parse("shader::dxbc", "SM5 `case`/`default` outside `switch`")
                    })?;
                    let (merge_lbl, group_idx, lbl, already_active) = match scope {
                        CfScope::Switch {
                            merge_lbl,
                            label_map,
                            active_group,
                        } => {
                            let &(g_idx, lbl) = label_map.get(&idx).ok_or_else(|| {
                                AlError::parse(
                                    "shader::dxbc",
                                    "SM5 `case`/`default` not found in switch table",
                                )
                            })?;
                            let active = *active_group == Some(g_idx);
                            *active_group = Some(g_idx);
                            (*merge_lbl, g_idx, lbl, active)
                        }
                        _ => {
                            return Err(AlError::parse(
                                "shader::dxbc",
                                "malformed SM5 `case`/`default` inside non-switch scope",
                            ));
                        }
                    };
                    let _ = group_idx;
                    if already_active {
                        continue;
                    }
                    if !self.cur_terminated {
                        self.flush_and_invalidate_reg_cache();
                        self.emit_void(OP_BRANCH, &[lbl]);
                    } else {
                        self.invalidate_reg_cache();
                    }
                    if lbl == merge_lbl {
                        // Trailing empty case/default shares the switch merge block emitted at `endswitch`.
                        self.cur_terminated = true;
                    } else {
                        self.emit_void(OP_LABEL, &[lbl]);
                        self.cur_terminated = false;
                    }
                    lowered += 1;
                    continue;
                }

                Sm5Opcode::Endswitch => {
                    let scope = cf_stack.pop().ok_or_else(|| {
                        AlError::parse("shader::dxbc", "unmatched SM5 `endswitch`")
                    })?;
                    let merge_lbl = match scope {
                        CfScope::Switch { merge_lbl, .. } => merge_lbl,
                        _ => {
                            return Err(AlError::parse(
                                "shader::dxbc",
                                "mismatched `endswitch` inside if/loop",
                            ));
                        }
                    };
                    if !self.cur_terminated {
                        self.flush_and_invalidate_reg_cache();
                        self.emit_void(OP_BRANCH, &[merge_lbl]);
                    } else {
                        self.invalidate_reg_cache();
                    }
                    self.emit_void(OP_LABEL, &[merge_lbl]);
                    self.cur_terminated = false;
                    lowered += 1;
                    continue;
                }

                Sm5Opcode::Else => {
                    let scope = cf_stack
                        .last_mut()
                        .ok_or_else(|| AlError::parse("shader::dxbc", "unmatched SM5 `else`"))?;
                    let (else_lbl, merge_lbl) = match scope {
                        CfScope::If {
                            else_or_merge_lbl,
                            merge_lbl,
                            seen_else,
                        } if !*seen_else => {
                            *seen_else = true;
                            (*else_or_merge_lbl, *merge_lbl)
                        }
                        _ => return Err(AlError::parse("shader::dxbc", "malformed SM5 `else`")),
                    };
                    if !self.cur_terminated {
                        self.flush_and_invalidate_reg_cache();
                        self.emit_void(OP_BRANCH, &[merge_lbl]);
                    } else {
                        self.invalidate_reg_cache();
                    }
                    self.emit_void(OP_LABEL, &[else_lbl]);
                    self.cur_terminated = false;
                    lowered += 1;
                    continue;
                }

                Sm5Opcode::Endif => {
                    let scope = cf_stack
                        .pop()
                        .ok_or_else(|| AlError::parse("shader::dxbc", "unmatched SM5 `endif`"))?;
                    let (else_or_merge_lbl, merge_lbl, seen_else) = match scope {
                        CfScope::If {
                            else_or_merge_lbl,
                            merge_lbl,
                            seen_else,
                        } => (else_or_merge_lbl, merge_lbl, seen_else),
                        _ => {
                            return Err(AlError::parse(
                                "shader::dxbc",
                                "mismatched `endif` inside loop",
                            ))
                        }
                    };
                    if !self.cur_terminated {
                        self.flush_and_invalidate_reg_cache();
                        self.emit_void(OP_BRANCH, &[merge_lbl]);
                    } else {
                        self.invalidate_reg_cache();
                    }
                    if !seen_else {
                        // `else_or_merge_lbl` was already equal to `merge_lbl` when there was no `else`?
                        // Wait: we emit `else_or_merge_lbl` cleanly as an empty forward block to `merge_lbl`
                        // so `OpSelectionMerge` never needs lookahead for `else`.
                        self.emit_void(OP_LABEL, &[else_or_merge_lbl]);
                        self.emit_void(OP_BRANCH, &[merge_lbl]);
                    }
                    self.emit_void(OP_LABEL, &[merge_lbl]);
                    self.cur_terminated = false;
                    lowered += 1;
                    continue;
                }

                Sm5Opcode::Endloop => {
                    let scope = cf_stack
                        .pop()
                        .ok_or_else(|| AlError::parse("shader::dxbc", "unmatched SM5 `endloop`"))?;
                    let (header_lbl, continue_lbl, merge_lbl) = match scope {
                        CfScope::Loop {
                            header_lbl,
                            continue_lbl,
                            merge_lbl,
                        } => (header_lbl, continue_lbl, merge_lbl),
                        _ => {
                            return Err(AlError::parse(
                                "shader::dxbc",
                                "mismatched `endloop` inside if",
                            ))
                        }
                    };
                    if !self.cur_terminated {
                        self.flush_and_invalidate_reg_cache();
                        self.emit_void(OP_BRANCH, &[continue_lbl]);
                    } else {
                        self.invalidate_reg_cache();
                    }
                    self.emit_void(OP_LABEL, &[continue_lbl]);
                    self.emit_void(OP_BRANCH, &[header_lbl]);
                    self.emit_void(OP_LABEL, &[merge_lbl]);
                    self.cur_terminated = false;
                    lowered += 1;
                    continue;
                }

                _ => {}
            }

            if self.cur_terminated {
                continue;
            }

            lowered += 1;
            if insn.opcode == Sm5Opcode::Switch {
                if cf_stack.len() >= MAX_SM5_CF_DEPTH {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "SM5 control flow nesting exceeds safety limit",
                    ));
                }
                self.lower_switch(insn, insns, idx + 1, &mut cf_stack)?;
                continue;
            }
            if matches!(insn.opcode, Sm5Opcode::If | Sm5Opcode::Loop)
                && cf_stack.len() >= MAX_SM5_CF_DEPTH
            {
                return Err(AlError::parse(
                    "shader::dxbc",
                    "SM5 control flow nesting exceeds safety limit",
                ));
            }
            self.lower_single_op(insn, &mut cf_stack)?;
        }

        if !cf_stack.is_empty() || dead_cf_depth != 0 {
            return Err(AlError::parse(
                "shader::dxbc",
                "unterminated SM5 control flow scope (missing endif/endloop/endswitch)",
            ));
        }

        if emit_epilogue {
            if !self.cur_terminated {
                if self.stage != ShaderStage::Geometry {
                    self.emit_epilogue_writes(true)?;
                }
                self.invalidate_reg_cache();
                self.emit_void(OP_RETURN, &[]);
            }
            self.emit_void(OP_FUNCTION_END, &[]);
        }
        let _sm5_insns_lowered = self.body_ops;
        let _ = lowered;
        Ok(self.body_ops)
    }

    fn lower_switch(
        &mut self,
        insn: &Sm5Instruction,
        insns: &[Sm5Instruction],
        start_idx: usize,
        cf_stack: &mut Vec<CfScope>,
    ) -> Result<(), AlError> {
        let sel_op = insn.operands.first().ok_or_else(|| {
            AlError::parse("shader::dxbc", "SM5 `switch` missing selector operand")
        })?;
        let sel_comp = if sel_op.num_components <= 1 {
            0usize
        } else {
            usize::from(sel_op.swizzle[0] & 3)
        };
        let mut sel_lane = self.read_src_comp_lane(sel_op, sel_comp)?;
        let sel_id = self.resolve_lane_id(&mut sel_lane, RegValKind::U32Raw);
        self.write_back_src_lane_cache(sel_op, sel_comp, sel_lane);

        // Scan forward for matching `endswitch` and group adjacent empty `case`/`default` labels
        // so empty fallthrough targets share one SPIR-V basic block cleanly.
        struct SwitchGroup {
            has_body: bool,
        }
        let mut groups: Vec<SwitchGroup> = Vec::new();
        let mut case_targets: Vec<(u32, usize)> = Vec::new();
        let mut default_group: Option<usize> = None;
        let mut insn_to_group: Vec<(usize, usize)> = Vec::new();
        let mut depth = 0usize;
        let mut found_end = false;

        for (j, cur) in insns.iter().enumerate().skip(start_idx) {
            match cur.opcode {
                Sm5Opcode::Switch => {
                    depth += 1;
                    if depth == 1 {
                        if let Some(last) = groups.last_mut() {
                            last.has_body = true;
                        }
                    }
                }
                Sm5Opcode::Endswitch => {
                    if depth == 0 {
                        found_end = true;
                        break;
                    }
                    depth -= 1;
                }
                Sm5Opcode::Case if depth == 0 => {
                    let g_idx = match groups.last() {
                        Some(last) if !last.has_body => groups.len() - 1,
                        _ => {
                            groups.push(SwitchGroup { has_body: false });
                            groups.len() - 1
                        }
                    };
                    let case_op = cur.operands.first().ok_or_else(|| {
                        AlError::parse("shader::dxbc", "SM5 `case` missing literal operand")
                    })?;
                    let lit = if case_op.reg_type == Sm5RegType::Immediate32 {
                        let c = if case_op.num_components <= 1 {
                            0usize
                        } else {
                            usize::from(case_op.swizzle[0] & 3)
                        };
                        case_op.imm32[c]
                    } else {
                        case_op.indices.first().copied().unwrap_or(0)
                    };
                    case_targets.push((lit, g_idx));
                    insn_to_group.push((j, g_idx));
                }
                Sm5Opcode::Default if depth == 0 => {
                    let g_idx = match groups.last() {
                        Some(last) if !last.has_body => groups.len() - 1,
                        _ => {
                            groups.push(SwitchGroup { has_body: false });
                            groups.len() - 1
                        }
                    };
                    if default_group.is_none() {
                        default_group = Some(g_idx);
                    }
                    insn_to_group.push((j, g_idx));
                }
                Sm5Opcode::Nop if depth == 0 => {}
                _ if depth == 0 => {
                    if let Some(last) = groups.last_mut() {
                        last.has_body = true;
                    }
                }
                _ => {}
            }
        }
        if !found_end {
            return Err(AlError::parse(
                "shader::dxbc",
                "unterminated SM5 `switch` (missing `endswitch`)",
            ));
        }

        self.flush_and_invalidate_reg_cache();
        let merge_lbl = self.b.alloc();
        let mut group_labels = Vec::with_capacity(groups.len());
        for (gi, g) in groups.iter().enumerate() {
            let is_trailing_empty = gi + 1 == groups.len() && !g.has_body;
            if is_trailing_empty {
                group_labels.push(merge_lbl);
            } else {
                group_labels.push(self.b.alloc());
            }
        }
        let default_lbl = default_group
            .map(|gi| group_labels[gi])
            .unwrap_or(merge_lbl);

        let mut sw_ops = Vec::with_capacity(2 + case_targets.len() * 2);
        sw_ops.push(sel_id);
        sw_ops.push(default_lbl);
        let mut seen_lits = BTreeSet::new();
        for (lit, g_idx) in case_targets {
            if seen_lits.insert(lit) {
                sw_ops.push(lit);
                sw_ops.push(group_labels[g_idx]);
            }
        }
        self.emit_void(OP_SELECTION_MERGE, &[merge_lbl, 0]);
        self.emit_void(OP_SWITCH, &sw_ops);
        self.cur_terminated = true;

        let mut label_map = BTreeMap::new();
        for (j, g_idx) in insn_to_group {
            label_map.insert(j, (g_idx, group_labels[g_idx]));
        }
        cf_stack.push(CfScope::Switch {
            merge_lbl,
            label_map,
            active_group: None,
        });
        Ok(())
    }

    fn lower_single_op(
        &mut self,
        insn: &Sm5Instruction,
        cf_stack: &mut Vec<CfScope>,
    ) -> Result<(), AlError> {
        let sat = insn.saturate;
        let tok = insn.raw_words.first().copied().unwrap_or(0);
        let test_nz = ((tok >> 18) & 1) != 0;

        match insn.opcode {
            Sm5Opcode::If => {
                let cond_op = insn.operands.first().ok_or_else(|| {
                    AlError::parse("shader::dxbc", "SM5 `if` missing condition operand")
                })?;
                let cond = self.eval_bool_cond(cond_op, test_nz)?;
                self.flush_and_invalidate_reg_cache();
                let then_lbl = self.b.alloc();
                let else_lbl = self.b.alloc();
                let merge_lbl = self.b.alloc();
                self.emit_void(OP_SELECTION_MERGE, &[merge_lbl, 0]);
                self.emit_void(OP_BRANCH_CONDITIONAL, &[cond, then_lbl, else_lbl]);
                self.emit_void(OP_LABEL, &[then_lbl]);
                cf_stack.push(CfScope::If {
                    else_or_merge_lbl: else_lbl,
                    merge_lbl,
                    seen_else: false,
                });
            }

            Sm5Opcode::Loop => {
                self.flush_and_invalidate_reg_cache();
                let header_lbl = self.b.alloc();
                let body_lbl = self.b.alloc();
                let continue_lbl = self.b.alloc();
                let merge_lbl = self.b.alloc();
                self.emit_void(OP_BRANCH, &[header_lbl]);
                self.emit_void(OP_LABEL, &[header_lbl]);
                self.emit_void(OP_LOOP_MERGE, &[merge_lbl, continue_lbl, 0]);
                self.emit_void(OP_BRANCH, &[body_lbl]);
                self.emit_void(OP_LABEL, &[body_lbl]);
                cf_stack.push(CfScope::Loop {
                    header_lbl,
                    continue_lbl,
                    merge_lbl,
                });
            }

            Sm5Opcode::Break => {
                let target_merge = cf_stack
                    .iter()
                    .rev()
                    .find_map(|s| match s {
                        CfScope::Loop { merge_lbl, .. } | CfScope::Switch { merge_lbl, .. } => {
                            Some(*merge_lbl)
                        }
                        _ => None,
                    })
                    .ok_or_else(|| {
                        AlError::parse("shader::dxbc", "SM5 `break` outside loop/switch")
                    })?;
                self.flush_and_invalidate_reg_cache();
                self.emit_void(OP_BRANCH, &[target_merge]);
                self.cur_terminated = true;
            }

            Sm5Opcode::Breakc => {
                let target_merge = cf_stack
                    .iter()
                    .rev()
                    .find_map(|s| match s {
                        CfScope::Loop { merge_lbl, .. } | CfScope::Switch { merge_lbl, .. } => {
                            Some(*merge_lbl)
                        }
                        _ => None,
                    })
                    .ok_or_else(|| {
                        AlError::parse("shader::dxbc", "SM5 `breakc` outside loop/switch")
                    })?;
                let cond_op = insn.operands.first().ok_or_else(|| {
                    AlError::parse("shader::dxbc", "SM5 `breakc` missing operand")
                })?;
                let cond = self.eval_bool_cond(cond_op, test_nz)?;
                self.flush_and_invalidate_reg_cache();
                let break_lbl = self.b.alloc();
                let fallthrough_lbl = self.b.alloc();
                self.emit_void(OP_SELECTION_MERGE, &[fallthrough_lbl, 0]);
                self.emit_void(OP_BRANCH_CONDITIONAL, &[cond, break_lbl, fallthrough_lbl]);
                self.emit_void(OP_LABEL, &[break_lbl]);
                self.emit_void(OP_BRANCH, &[target_merge]);
                self.emit_void(OP_LABEL, &[fallthrough_lbl]);
            }

            Sm5Opcode::Continue => {
                let loop_cont = cf_stack
                    .iter()
                    .rev()
                    .find_map(|s| match s {
                        CfScope::Loop { continue_lbl, .. } => Some(*continue_lbl),
                        _ => None,
                    })
                    .ok_or_else(|| AlError::parse("shader::dxbc", "SM5 `continue` outside loop"))?;
                self.flush_and_invalidate_reg_cache();
                self.emit_void(OP_BRANCH, &[loop_cont]);
                self.cur_terminated = true;
            }

            Sm5Opcode::Continuec => {
                let loop_cont = cf_stack
                    .iter()
                    .rev()
                    .find_map(|s| match s {
                        CfScope::Loop { continue_lbl, .. } => Some(*continue_lbl),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        AlError::parse("shader::dxbc", "SM5 `continuec` outside loop")
                    })?;
                let cond_op = insn.operands.first().ok_or_else(|| {
                    AlError::parse("shader::dxbc", "SM5 `continuec` missing operand")
                })?;
                let cond = self.eval_bool_cond(cond_op, test_nz)?;
                self.flush_and_invalidate_reg_cache();
                let cont_lbl = self.b.alloc();
                let fallthrough_lbl = self.b.alloc();
                self.emit_void(OP_SELECTION_MERGE, &[fallthrough_lbl, 0]);
                self.emit_void(OP_BRANCH_CONDITIONAL, &[cond, cont_lbl, fallthrough_lbl]);
                self.emit_void(OP_LABEL, &[cont_lbl]);
                self.emit_void(OP_BRANCH, &[loop_cont]);
                self.emit_void(OP_LABEL, &[fallthrough_lbl]);
            }

            Sm5Opcode::Discard => {
                let cond_op = insn.operands.first().ok_or_else(|| {
                    AlError::parse("shader::dxbc", "SM5 `discard` missing operand")
                })?;
                let cond = self.eval_bool_cond(cond_op, test_nz)?;
                self.flush_and_invalidate_reg_cache();
                let kill_lbl = self.b.alloc();
                let fallthrough_lbl = self.b.alloc();
                self.emit_void(OP_SELECTION_MERGE, &[fallthrough_lbl, 0]);
                self.emit_void(OP_BRANCH_CONDITIONAL, &[cond, kill_lbl, fallthrough_lbl]);
                self.emit_void(OP_LABEL, &[kill_lbl]);
                self.emit_void(OP_KILL, &[]);
                self.emit_void(OP_LABEL, &[fallthrough_lbl]);
            }

            Sm5Opcode::Ret => {
                // Emit epilogue writes and `OpReturn` directly so early returns inside
                // `if`/`loop`/`switch` remain valid structured SPIR-V without jumping past merges.
                if self.stage == ShaderStage::Hull {
                    if self.in_hs_patch_phase {
                        if !cf_stack.is_empty() || self.cur_phase_exit_lbl.is_none() {
                            self.emit_hs_patch_outputs()?;
                        }
                    } else {
                        self.emit_hs_cp_outputs()?;
                    }
                    self.invalidate_reg_cache();
                    if cf_stack.is_empty() {
                        if let Some(exit_lbl) = self.cur_phase_exit_lbl {
                            self.emit_void(OP_BRANCH, &[exit_lbl]);
                            self.cur_terminated = true;
                            return Ok(());
                        }
                    }
                    self.emit_void(OP_RETURN, &[]);
                    self.cur_terminated = true;
                    return Ok(());
                }
                if self.stage != ShaderStage::Geometry {
                    self.emit_epilogue_writes(true)?;
                }
                self.invalidate_reg_cache();
                self.emit_void(OP_RETURN, &[]);
                self.cur_terminated = true;
            }

            Sm5Opcode::Retc => {
                let cond_op = insn
                    .operands
                    .first()
                    .ok_or_else(|| AlError::parse("shader::dxbc", "SM5 `retc` missing operand"))?;
                let cond = self.eval_bool_cond(cond_op, test_nz)?;
                self.flush_and_invalidate_reg_cache();
                let ret_lbl = self.b.alloc();
                let fallthrough_lbl = self.b.alloc();
                self.emit_void(OP_SELECTION_MERGE, &[fallthrough_lbl, 0]);
                self.emit_void(OP_BRANCH_CONDITIONAL, &[cond, ret_lbl, fallthrough_lbl]);
                self.emit_void(OP_LABEL, &[ret_lbl]);
                if self.stage == ShaderStage::Hull {
                    if self.in_hs_patch_phase {
                        self.emit_hs_patch_outputs()?;
                    } else {
                        self.emit_hs_cp_outputs()?;
                    }
                    self.invalidate_reg_cache();
                    self.emit_void(OP_RETURN, &[]);
                    self.emit_void(OP_LABEL, &[fallthrough_lbl]);
                    self.cur_terminated = false;
                    return Ok(());
                }
                if self.stage != ShaderStage::Geometry {
                    self.emit_epilogue_writes(true)?;
                }
                self.invalidate_reg_cache();
                self.emit_void(OP_RETURN, &[]);
                self.emit_void(OP_LABEL, &[fallthrough_lbl]);
                self.cur_terminated = false;
            }

            Sm5Opcode::Emit | Sm5Opcode::EmitStream => {
                self.flush_and_invalidate_reg_cache();
                self.emit_epilogue_writes(false)?;
                self.emit_void(OP_EMIT_VERTEX, &[]);
            }

            Sm5Opcode::Cut | Sm5Opcode::CutStream => {
                self.emit_void(OP_END_PRIMITIVE, &[]);
            }

            Sm5Opcode::EmitThenCut | Sm5Opcode::EmitThenCutStream => {
                self.flush_and_invalidate_reg_cache();
                self.emit_epilogue_writes(false)?;
                self.emit_void(OP_EMIT_VERTEX, &[]);
                self.emit_void(OP_END_PRIMITIVE, &[]);
            }

            Sm5Opcode::Sync => {
                self.flush_and_invalidate_reg_cache();
                // D3D10_SB_OPCODE_SYNC flags live in bits [14:11]:
                // 0x1 = threads (_t), 0x2 = TGSM (_g), 0x4 = UAV group (_ugroup), 0x8 = UAV global (_uglobal).
                let flags = (insn.raw_words.first().copied().unwrap_or(0) >> 11) & 0xF;
                if flags == 0 {
                    let sg = self.const_u32(SCOPE_WORKGROUP);
                    let sem = self.const_u32(SEMANTICS_ACQUIRE_RELEASE_WORKGROUP);
                    self.emit_void(OP_CONTROL_BARRIER, &[sg, sg, sem]);
                } else {
                    let sync_threads = (flags & 0x1) != 0;
                    let sync_tgsm = (flags & 0x2) != 0;
                    let sync_uav_group = (flags & 0x4) != 0;
                    let sync_uav_global = (flags & 0x8) != 0;
                    let mut sem_bits = 0u32;
                    if sync_tgsm {
                        sem_bits |= SEMANTICS_WORKGROUP_MEMORY;
                    }
                    if sync_uav_group || sync_uav_global {
                        sem_bits |= SEMANTICS_UNIFORM_MEMORY | SEMANTICS_IMAGE_MEMORY;
                    }
                    if sem_bits != 0 {
                        sem_bits |= SEMANTICS_ACQUIRE_RELEASE;
                    }
                    let mem_scope = self.const_u32(if sync_uav_global {
                        SCOPE_DEVICE
                    } else {
                        SCOPE_WORKGROUP
                    });
                    let sem = self.const_u32(sem_bits);
                    if sync_threads {
                        let exec_scope = self.const_u32(SCOPE_WORKGROUP);
                        self.emit_void(OP_CONTROL_BARRIER, &[exec_scope, mem_scope, sem]);
                    } else if sem_bits != 0 {
                        self.emit_void(OP_MEMORY_BARRIER, &[mem_scope, sem]);
                    }
                }
            }

            Sm5Opcode::Mov => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                if sat || s0.abs || s0.negate {
                    let v = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                    self.write_dst(dst, v, RegValKind::F32, sat)?;
                } else {
                    let lanes = self.eval_src_lanes(s0, mask)?;
                    self.write_dst_lanes(dst, lanes)?;
                }
            }

            Sm5Opcode::Movc => {
                let (dst, s_cond, s_t, s_f) = ops4(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let cond_has_mod = s_cond.abs || s_cond.negate;
                let cond_lanes = if cond_has_mod {
                    let raw = self.eval_src_masked(s_cond, RegValKind::U32Raw, mask)?;
                    let mut out_c = [CachedLane::default(); 4];
                    for i in 0..4 {
                        if (mask & (1 << i)) != 0 {
                            out_c[i] = CachedLane::from_u32(raw[i]);
                        }
                    }
                    out_c
                } else {
                    self.eval_src_lanes(s_cond, mask)?
                };
                let c0 = self.const_u32(0);
                let mut cond_bool_by_comp: [Option<u32>; 4] = [None; 4];
                if sat || s_t.abs || s_t.negate || s_f.abs || s_f.negate {
                    let vt = self.eval_src_masked(s_t, RegValKind::F32, mask)?;
                    let vf = self.eval_src_masked(s_f, RegValKind::F32, mask)?;
                    let mut out = [0u32; 4];
                    for i in 0..4 {
                        if (mask & (1 << i)) == 0 {
                            continue;
                        }
                        if let Some(bits) = cond_lanes[i].const_bits {
                            out[i] = if bits != 0 { vt[i] } else { vf[i] };
                        } else if vt[i] == vf[i] {
                            out[i] = vt[i];
                        } else {
                            let comp = if s_cond.num_components <= 1 {
                                0usize
                            } else {
                                usize::from(s_cond.swizzle[i] & 3)
                            };
                            let b = match cond_bool_by_comp[comp] {
                                Some(bid) => bid,
                                None => {
                                    let bid = if let Some(bid) = cond_lanes[i].bool_id {
                                        bid
                                    } else {
                                        let mut l = cond_lanes[i];
                                        let raw = self.resolve_lane_id(&mut l, RegValKind::U32Raw);
                                        if !cond_has_mod {
                                            self.write_back_src_lane_cache(s_cond, comp, l);
                                        }
                                        self.emit(OP_I_NOT_EQUAL, self.t_bool, &[raw, c0])
                                    };
                                    cond_bool_by_comp[comp] = Some(bid);
                                    bid
                                }
                            };
                            out[i] = self.emit(OP_SELECT, self.t_f32, &[b, vt[i], vf[i]]);
                        }
                    }
                    self.write_dst(dst, out, RegValKind::F32, sat)?;
                } else {
                    let mut lt = self.eval_src_lanes(s_t, mask)?;
                    let mut lf = self.eval_src_lanes(s_f, mask)?;
                    let mut out = [CachedLane::default(); 4];
                    for i in 0..4 {
                        if (mask & (1 << i)) == 0 {
                            continue;
                        }
                        if let Some(bits) = cond_lanes[i].const_bits {
                            out[i] = if bits != 0 { lt[i] } else { lf[i] };
                            continue;
                        }
                        if lt[i].same_value(lf[i]) {
                            out[i] = lt[i];
                            continue;
                        }
                        let comp = if s_cond.num_components <= 1 {
                            0usize
                        } else {
                            usize::from(s_cond.swizzle[i] & 3)
                        };
                        let b = match cond_bool_by_comp[comp] {
                            Some(bid) => bid,
                            None => {
                                let bid = if let Some(bid) = cond_lanes[i].bool_id {
                                    bid
                                } else {
                                    let mut l = cond_lanes[i];
                                    let raw = self.resolve_lane_id(&mut l, RegValKind::U32Raw);
                                    if !cond_has_mod {
                                        self.write_back_src_lane_cache(s_cond, comp, l);
                                    }
                                    self.emit(OP_I_NOT_EQUAL, self.t_bool, &[raw, c0])
                                };
                                cond_bool_by_comp[comp] = Some(bid);
                                bid
                            }
                        };
                        if let (Some(bt), Some(bf)) = (lt[i].bool_id, lf[i].bool_id) {
                            let sel = self.emit(OP_SELECT, self.t_bool, &[b, bt, bf]);
                            out[i] = CachedLane::from_bool(sel);
                            continue;
                        }
                        let prefer_f32 = (lt[i].f32_id.is_some() || lt[i].const_bits.is_some())
                            && (lf[i].f32_id.is_some() || lf[i].const_bits.is_some())
                            && (lt[i].f32_id.is_some() || lf[i].f32_id.is_some());
                        let prefer_i32 = !prefer_f32
                            && (lt[i].i32_id.is_some() || lt[i].const_bits.is_some())
                            && (lf[i].i32_id.is_some() || lf[i].const_bits.is_some())
                            && (lt[i].i32_id.is_some() || lf[i].i32_id.is_some());
                        let (kind, sel_ty) = if prefer_f32 {
                            (RegValKind::F32, self.t_f32)
                        } else if prefer_i32 {
                            (RegValKind::S32, self.t_i32)
                        } else {
                            (RegValKind::U32Raw, self.t_u32)
                        };
                        let vt = self.resolve_lane_id(&mut lt[i], kind);
                        let vf = self.resolve_lane_id(&mut lf[i], kind);
                        let sel = self.emit(OP_SELECT, sel_ty, &[b, vt, vf]);
                        out[i] = CachedLane::from_kind_id(kind, sel);
                    }
                    self.write_dst_lanes(dst, out)?;
                }
            }

            Sm5Opcode::Add | Sm5Opcode::Mul | Sm5Opcode::Div | Sm5Opcode::Min | Sm5Opcode::Max => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::F32, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = match insn.opcode {
                            Sm5Opcode::Add => self.emit(OP_F_ADD, self.t_f32, &[a[i], b[i]]),
                            Sm5Opcode::Mul => self.emit(OP_F_MUL, self.t_f32, &[a[i], b[i]]),
                            Sm5Opcode::Div => self.emit(OP_F_DIV, self.t_f32, &[a[i], b[i]]),
                            Sm5Opcode::Min => self.glsl(GLSL_N_MIN, self.t_f32, &[a[i], b[i]]),
                            Sm5Opcode::Max => self.glsl(GLSL_N_MAX, self.t_f32, &[a[i], b[i]]),
                            _ => unreachable!(),
                        };
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, sat)?;
            }

            Sm5Opcode::Mad => {
                let (dst, s0, s1, s2) = ops4(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::F32, mask)?;
                let c = self.eval_src_masked(s2, RegValKind::F32, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.glsl(GLSL_FMA, self.t_f32, &[a[i], b[i], c[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, sat)?;
            }

            Sm5Opcode::Dp2 | Sm5Opcode::Dp3 | Sm5Opcode::Dp4 => {
                let (dst, s0, s1) = ops3(insn)?;
                if dst_mask(dst) == 0 {
                    return Ok(());
                }
                let lanes = match insn.opcode {
                    Sm5Opcode::Dp2 => 2,
                    Sm5Opcode::Dp3 => 3,
                    _ => 4,
                };
                let lane_mask = (1u8 << lanes) - 1;
                let a = self.eval_src_masked(s0, RegValKind::F32, lane_mask)?;
                let b = self.eval_src_masked(s1, RegValKind::F32, lane_mask)?;
                let mut sum = self.emit(OP_F_MUL, self.t_f32, &[a[0], b[0]]);
                for k in 1..lanes {
                    let p = self.emit(OP_F_MUL, self.t_f32, &[a[k], b[k]]);
                    sum = self.emit(OP_F_ADD, self.t_f32, &[sum, p]);
                }
                self.write_dst(dst, [sum; 4], RegValKind::F32, sat)?;
            }

            Sm5Opcode::Exp
            | Sm5Opcode::Log
            | Sm5Opcode::Sqrt
            | Sm5Opcode::Rsq
            | Sm5Opcode::Rcp
            | Sm5Opcode::Frc
            | Sm5Opcode::RoundNe
            | Sm5Opcode::RoundNi
            | Sm5Opcode::RoundPi
            | Sm5Opcode::RoundZ
            | Sm5Opcode::DerivRtx
            | Sm5Opcode::DerivRty
            | Sm5Opcode::DerivRtxCoarse
            | Sm5Opcode::DerivRtxFine
            | Sm5Opcode::DerivRtyCoarse
            | Sm5Opcode::DerivRtyFine => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                let f1 = if insn.opcode == Sm5Opcode::Rcp {
                    self.const_f32_as_f32(1.0)
                } else {
                    0
                };
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = match insn.opcode {
                            Sm5Opcode::Exp => self.glsl(GLSL_EXP2, self.t_f32, &[a[i]]),
                            Sm5Opcode::Log => {
                                let raw = self.glsl(GLSL_LOG2, self.t_f32, &[a[i]]);
                                let f0 = self.const_f32_as_f32(0.0);
                                let neg_inf = self.const_f32_as_f32(f32::NEG_INFINITY);
                                let is_zero = self.emit(OP_F_ORD_EQUAL, self.t_bool, &[a[i], f0]);
                                self.emit(OP_SELECT, self.t_f32, &[is_zero, neg_inf, raw])
                            }
                            Sm5Opcode::Sqrt => self.glsl(GLSL_SQRT, self.t_f32, &[a[i]]),
                            Sm5Opcode::Rsq => self.glsl(GLSL_INVERSE_SQRT, self.t_f32, &[a[i]]),
                            Sm5Opcode::Rcp => self.emit(OP_F_DIV, self.t_f32, &[f1, a[i]]),
                            Sm5Opcode::Frc => self.glsl(GLSL_FRACT, self.t_f32, &[a[i]]),
                            Sm5Opcode::RoundNe => self.glsl(GLSL_ROUND_EVEN, self.t_f32, &[a[i]]),
                            Sm5Opcode::RoundNi => self.glsl(GLSL_FLOOR, self.t_f32, &[a[i]]),
                            Sm5Opcode::RoundPi => self.glsl(GLSL_CEIL, self.t_f32, &[a[i]]),
                            Sm5Opcode::RoundZ => self.glsl(GLSL_TRUNC, self.t_f32, &[a[i]]),
                            Sm5Opcode::DerivRtx => self.emit(OP_DPDX, self.t_f32, &[a[i]]),
                            Sm5Opcode::DerivRtxCoarse => {
                                self.b.cap(CAP_DERIVATIVE_CONTROL);
                                self.emit(OP_DPDX_COARSE, self.t_f32, &[a[i]])
                            }
                            Sm5Opcode::DerivRtxFine => {
                                self.b.cap(CAP_DERIVATIVE_CONTROL);
                                self.emit(OP_DPDX_FINE, self.t_f32, &[a[i]])
                            }
                            Sm5Opcode::DerivRty => self.emit(OP_DPDY, self.t_f32, &[a[i]]),
                            Sm5Opcode::DerivRtyCoarse => {
                                self.b.cap(CAP_DERIVATIVE_CONTROL);
                                self.emit(OP_DPDY_COARSE, self.t_f32, &[a[i]])
                            }
                            Sm5Opcode::DerivRtyFine => {
                                self.b.cap(CAP_DERIVATIVE_CONTROL);
                                self.emit(OP_DPDY_FINE, self.t_f32, &[a[i]])
                            }
                            _ => unreachable!(),
                        };
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, sat)?;
            }

            Sm5Opcode::EvalCentroid | Sm5Opcode::EvalSampleIndex | Sm5Opcode::EvalSnapped => {
                let (dst, s_attr) = match insn.opcode {
                    Sm5Opcode::EvalCentroid => ops2(insn)?,
                    _ => {
                        let (d, a, _) = ops3(insn)?;
                        (d, a)
                    }
                };
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let attr_reg = s_attr.indices.first().copied().unwrap_or(0);
                let vec_res = if self.stage == ShaderStage::Fragment
                    && s_attr.reg_type == Sm5RegType::Input
                {
                    if let Some(&(loc_var, 3)) = self.in_loc_vars.get(&attr_reg) {
                        match insn.opcode {
                            Sm5Opcode::EvalCentroid => Some(self.glsl(
                                GLSL_INTERPOLATE_AT_CENTROID,
                                self.t_v4f32,
                                &[loc_var],
                            )),
                            Sm5Opcode::EvalSampleIndex => {
                                let (_, _, s_sample) = ops3(insn)?;
                                let sample_i =
                                    self.eval_src_masked(s_sample, RegValKind::S32, 0x1)?[0];
                                Some(self.glsl(
                                    GLSL_INTERPOLATE_AT_SAMPLE,
                                    self.t_v4f32,
                                    &[loc_var, sample_i],
                                ))
                            }
                            Sm5Opcode::EvalSnapped => {
                                let (_, _, s_off) = ops3(insn)?;
                                let off_xy = self.eval_src_masked(s_off, RegValKind::S32, 0x3)?;
                                let ox_f = self.emit(OP_CONVERT_S_TO_F, self.t_f32, &[off_xy[0]]);
                                let oy_f = self.emit(OP_CONVERT_S_TO_F, self.t_f32, &[off_xy[1]]);
                                let inv16 = self.const_f32_bits((1.0f32 / 16.0f32).to_bits());
                                let dx = self.emit(OP_F_MUL, self.t_f32, &[ox_f, inv16]);
                                let dy = self.emit(OP_F_MUL, self.t_f32, &[oy_f, inv16]);
                                let off_v2 =
                                    self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v2f32, &[dx, dy]);
                                Some(self.glsl(
                                    GLSL_INTERPOLATE_AT_OFFSET,
                                    self.t_v4f32,
                                    &[loc_var, off_v2],
                                ))
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(v4) = vec_res {
                    let mut out = [0u32; 4];
                    for (i, slot) in out.iter_mut().enumerate() {
                        if (mask & (1 << i)) != 0 {
                            let comp = u32::from(s_attr.swizzle[i].min(3));
                            *slot = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[v4, comp]);
                        }
                    }
                    self.write_dst(dst, out, RegValKind::F32, sat)?;
                } else {
                    let a = self.eval_src_masked(s_attr, RegValKind::F32, mask)?;
                    self.write_dst(dst, a, RegValKind::F32, sat)?;
                }
            }

            Sm5Opcode::Sincos => {
                let (dst_sin, dst_cos, s0) = ops3(insn)?;
                let mask_sin = dst_mask(dst_sin);
                let mask_cos = dst_mask(dst_cos);
                let mask = mask_sin | mask_cos;
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                if mask_sin != 0 {
                    let mut out = [0u32; 4];
                    for i in 0..4 {
                        if (mask_sin & (1 << i)) != 0 {
                            out[i] = self.glsl(GLSL_SIN, self.t_f32, &[a[i]]);
                        }
                    }
                    self.write_dst(dst_sin, out, RegValKind::F32, sat)?;
                }
                if mask_cos != 0 {
                    let mut out = [0u32; 4];
                    for i in 0..4 {
                        if (mask_cos & (1 << i)) != 0 {
                            out[i] = self.glsl(GLSL_COS, self.t_f32, &[a[i]]);
                        }
                    }
                    self.write_dst(dst_cos, out, RegValKind::F32, sat)?;
                }
            }

            Sm5Opcode::Eq | Sm5Opcode::Ne | Sm5Opcode::Ge | Sm5Opcode::Lt => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::F32, mask)?;
                let cmp_op = match insn.opcode {
                    Sm5Opcode::Eq => OP_F_ORD_EQUAL,
                    Sm5Opcode::Ne => OP_F_UNORD_NOT_EQUAL,
                    Sm5Opcode::Ge => OP_F_ORD_GREATER_THAN_EQUAL,
                    _ => OP_F_ORD_LESS_THAN,
                };
                let mut out = [CachedLane::default(); 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let cond = self.emit(cmp_op, self.t_bool, &[a[i], b[i]]);
                        out[i] = CachedLane::from_bool(cond);
                    }
                }
                self.write_dst_lanes(dst, out)?;
            }

            Sm5Opcode::Ieq
            | Sm5Opcode::Ine
            | Sm5Opcode::Ige
            | Sm5Opcode::Ilt
            | Sm5Opcode::Uge
            | Sm5Opcode::Ult => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let signed = matches!(insn.opcode, Sm5Opcode::Ige | Sm5Opcode::Ilt);
                let kind = if signed {
                    RegValKind::S32
                } else {
                    RegValKind::U32Raw
                };
                let a = self.eval_src_masked(s0, kind, mask)?;
                let b = self.eval_src_masked(s1, kind, mask)?;
                let cmp_op = match insn.opcode {
                    Sm5Opcode::Ieq => OP_I_EQUAL,
                    Sm5Opcode::Ine => OP_I_NOT_EQUAL,
                    Sm5Opcode::Ige => OP_S_GREATER_THAN_EQUAL,
                    Sm5Opcode::Ilt => OP_S_LESS_THAN,
                    Sm5Opcode::Uge => OP_U_GREATER_THAN_EQUAL,
                    _ => OP_U_LESS_THAN,
                };
                let mut out = [CachedLane::default(); 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let cond = self.emit(cmp_op, self.t_bool, &[a[i], b[i]]);
                        out[i] = CachedLane::from_bool(cond);
                    }
                }
                self.write_dst_lanes(dst, out)?;
            }

            Sm5Opcode::Ftoi => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.emit(OP_CONVERT_F_TO_S, self.t_i32, &[a[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::S32, false)?;
            }

            Sm5Opcode::Ftou => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.emit(OP_CONVERT_F_TO_U, self.t_u32, &[a[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Itof => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::S32, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.emit(OP_CONVERT_S_TO_F, self.t_f32, &[a[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, sat)?;
            }

            Sm5Opcode::Utof => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.emit(OP_CONVERT_U_TO_F, self.t_f32, &[a[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, sat)?;
            }

            Sm5Opcode::F32ToF64 | Sm5Opcode::I32ToF64 | Sm5Opcode::U32ToF64 => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let src_mask = ((mask & 0x3 != 0) as u8) | (((mask & 0xC != 0) as u8) << 1);
                let src_kind = match insn.opcode {
                    Sm5Opcode::F32ToF64 => RegValKind::F32,
                    Sm5Opcode::I32ToF64 => RegValKind::S32,
                    _ => RegValKind::U32Raw,
                };
                let a = self.eval_src_masked(s0, src_kind, src_mask)?;
                let t_f64 = self.ensure_f64_type();
                let t_v2u32 = self.ensure_v2u32_type();
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let d = match insn.opcode {
                            Sm5Opcode::F32ToF64 => self.emit(OP_F_CONVERT, t_f64, &[a[comp]]),
                            Sm5Opcode::I32ToF64 => self.emit(OP_CONVERT_S_TO_F, t_f64, &[a[comp]]),
                            _ => self.emit(OP_CONVERT_U_TO_F, t_f64, &[a[comp]]),
                        };
                        let v2 = self.bitcast(t_v2u32, d);
                        out[comp * 2] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[v2, 0]);
                        out[comp * 2 + 1] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[v2, 1]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::F32ToI64 | Sm5Opcode::F32ToU64 => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let src_mask = ((mask & 0x3 != 0) as u8) | (((mask & 0xC != 0) as u8) << 1);
                let a = self.eval_src_masked(s0, RegValKind::F32, src_mask)?;
                let t_u64 = self.ensure_u64_type();
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let converted_u64 = match insn.opcode {
                            Sm5Opcode::F32ToI64 => {
                                let t_i64 = self.ensure_i64_type();
                                let s = self.emit(OP_CONVERT_F_TO_S, t_i64, &[a[comp]]);
                                self.bitcast(t_u64, s)
                            }
                            _ => self.emit(OP_CONVERT_F_TO_U, t_u64, &[a[comp]]),
                        };
                        let (lo, hi) = self.unpack_u64(converted_u64);
                        out[comp * 2] = lo;
                        out[comp * 2 + 1] = hi;
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::F64ToF32
            | Sm5Opcode::F64ToI32
            | Sm5Opcode::F64ToU32
            | Sm5Opcode::F64NeZero => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let src_mask = (if (mask & 0x1) != 0 { 0x3u8 } else { 0 })
                    | (if (mask & 0x2) != 0 { 0xCu8 } else { 0 });
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, src_mask)?;
                let t_f64 = self.ensure_f64_type();
                let t_v2u32 = self.ensure_v2u32_type();
                let mut out = [0u32; 4];
                let dst_kind = match insn.opcode {
                    Sm5Opcode::F64ToF32 => RegValKind::F32,
                    Sm5Opcode::F64ToI32 => RegValKind::S32,
                    _ => RegValKind::U32Raw,
                };
                for comp in 0..2 {
                    if (mask & (1 << comp)) != 0 {
                        let v2 = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[a[comp * 2], a[comp * 2 + 1]],
                        );
                        let d = self.bitcast(t_f64, v2);
                        out[comp] = match insn.opcode {
                            Sm5Opcode::F64ToF32 => self.emit(OP_F_CONVERT, self.t_f32, &[d]),
                            Sm5Opcode::F64ToI32 => self.emit(OP_CONVERT_F_TO_S, self.t_i32, &[d]),
                            Sm5Opcode::F64ToU32 => self.emit(OP_CONVERT_F_TO_U, self.t_u32, &[d]),
                            _ => {
                                let z = self.const_f64_bits(0);
                                let b = self.emit(OP_F_UNORD_NOT_EQUAL, self.t_bool, &[d, z]);
                                let c_all1 = self.const_u32(0xFFFF_FFFF);
                                let c_zero = self.const_u32(0);
                                self.emit(OP_SELECT, self.t_u32, &[b, c_all1, c_zero])
                            }
                        };
                    }
                }
                self.write_dst(dst, out, dst_kind, false)?;
            }

            Sm5Opcode::I64ToF32 | Sm5Opcode::U64ToF32 => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let src_mask = (if (mask & 0x1) != 0 { 0x3u8 } else { 0 })
                    | (if (mask & 0x2) != 0 { 0xCu8 } else { 0 });
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, src_mask)?;
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    if (mask & (1 << comp)) != 0 {
                        let raw_u64 = self.pack_u64(a[comp * 2], a[comp * 2 + 1]);
                        out[comp] = match insn.opcode {
                            Sm5Opcode::I64ToF32 => {
                                let t_i64 = self.ensure_i64_type();
                                let s = self.bitcast(t_i64, raw_u64);
                                self.emit(OP_CONVERT_S_TO_F, self.t_f32, &[s])
                            }
                            _ => self.emit(OP_CONVERT_U_TO_F, self.t_f32, &[raw_u64]),
                        };
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, false)?;
            }

            Sm5Opcode::F64ToI64
            | Sm5Opcode::F64ToU64
            | Sm5Opcode::I64ToF64
            | Sm5Opcode::U64ToF64 => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let t_u64 = self.ensure_u64_type();
                let t_f64 = self.ensure_f64_type();
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let raw_u64 = self.pack_u64(a[comp * 2], a[comp * 2 + 1]);
                        let res_u64 = match insn.opcode {
                            Sm5Opcode::F64ToI64 => {
                                let t_i64 = self.ensure_i64_type();
                                let d = self.bitcast(t_f64, raw_u64);
                                let s = self.emit(OP_CONVERT_F_TO_S, t_i64, &[d]);
                                self.bitcast(t_u64, s)
                            }
                            Sm5Opcode::F64ToU64 => {
                                let d = self.bitcast(t_f64, raw_u64);
                                self.emit(OP_CONVERT_F_TO_U, t_u64, &[d])
                            }
                            Sm5Opcode::I64ToF64 => {
                                let t_i64 = self.ensure_i64_type();
                                let s = self.bitcast(t_i64, raw_u64);
                                let d = self.emit(OP_CONVERT_S_TO_F, t_f64, &[s]);
                                self.bitcast(t_u64, d)
                            }
                            _ => {
                                let d = self.emit(OP_CONVERT_U_TO_F, t_f64, &[raw_u64]);
                                self.bitcast(t_u64, d)
                            }
                        };
                        let (lo, hi) = self.unpack_u64(res_u64);
                        out[comp * 2] = lo;
                        out[comp * 2 + 1] = hi;
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Dneg
            | Sm5Opcode::Dabs
            | Sm5Opcode::Drcp
            | Sm5Opcode::Dsqrt
            | Sm5Opcode::Dfloor
            | Sm5Opcode::Dceil
            | Sm5Opcode::Dtrunc
            | Sm5Opcode::Dfrac => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let t_f64 = self.ensure_f64_type();
                let t_v2u32 = self.ensure_v2u32_type();
                let glsl = match insn.opcode {
                    Sm5Opcode::Dabs
                    | Sm5Opcode::Dsqrt
                    | Sm5Opcode::Dfloor
                    | Sm5Opcode::Dceil
                    | Sm5Opcode::Dtrunc
                    | Sm5Opcode::Dfrac => self.glsl_id,
                    _ => 0,
                };
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let v2 = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[a[comp * 2], a[comp * 2 + 1]],
                        );
                        let da = self.bitcast(t_f64, v2);
                        let res = match insn.opcode {
                            Sm5Opcode::Dneg => self.emit(OP_F_NEGATE, t_f64, &[da]),
                            Sm5Opcode::Drcp => {
                                let one = self.const_f64_bits(1.0f64.to_bits());
                                self.emit(OP_F_DIV, t_f64, &[one, da])
                            }
                            Sm5Opcode::Dabs => {
                                self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_F_ABS, da])
                            }
                            Sm5Opcode::Dsqrt => {
                                self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_SQRT, da])
                            }
                            Sm5Opcode::Dfloor => {
                                self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_FLOOR, da])
                            }
                            Sm5Opcode::Dceil => {
                                self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_CEIL, da])
                            }
                            Sm5Opcode::Dtrunc => {
                                self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_TRUNC, da])
                            }
                            _ => self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_FRACT, da]),
                        };
                        let rv2 = self.bitcast(t_v2u32, res);
                        out[comp * 2] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[rv2, 0]);
                        out[comp * 2 + 1] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[rv2, 1]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Dadd
            | Sm5Opcode::Dsub
            | Sm5Opcode::Dmul
            | Sm5Opcode::Ddiv
            | Sm5Opcode::Drem
            | Sm5Opcode::Dmin
            | Sm5Opcode::Dmax => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::U32Raw, mask)?;
                let t_f64 = self.ensure_f64_type();
                let t_v2u32 = self.ensure_v2u32_type();
                let glsl = self.glsl_id;
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let va = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[a[comp * 2], a[comp * 2 + 1]],
                        );
                        let vb = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[b[comp * 2], b[comp * 2 + 1]],
                        );
                        let da = self.bitcast(t_f64, va);
                        let db = self.bitcast(t_f64, vb);
                        let res = match insn.opcode {
                            Sm5Opcode::Dadd => self.emit(OP_F_ADD, t_f64, &[da, db]),
                            Sm5Opcode::Dsub => self.emit(OP_F_SUB, t_f64, &[da, db]),
                            Sm5Opcode::Dmul => self.emit(OP_F_MUL, t_f64, &[da, db]),
                            Sm5Opcode::Ddiv => self.emit(OP_F_DIV, t_f64, &[da, db]),
                            Sm5Opcode::Drem => {
                                let q = self.emit(OP_F_DIV, t_f64, &[da, db]);
                                let qt = self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_TRUNC, q]);
                                let prod = self.emit(OP_F_MUL, t_f64, &[qt, db]);
                                self.emit(OP_F_SUB, t_f64, &[da, prod])
                            }
                            Sm5Opcode::Dmin => {
                                self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_F_MIN, da, db])
                            }
                            _ => self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_F_MAX, da, db]),
                        };
                        let rv2 = self.bitcast(t_v2u32, res);
                        out[comp * 2] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[rv2, 0]);
                        out[comp * 2 + 1] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[rv2, 1]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Dfma => {
                let (dst, s0, s1, s2) = ops4(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::U32Raw, mask)?;
                let c = self.eval_src_masked(s2, RegValKind::U32Raw, mask)?;
                let t_f64 = self.ensure_f64_type();
                let t_v2u32 = self.ensure_v2u32_type();
                let glsl = self.glsl_id;
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let va = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[a[comp * 2], a[comp * 2 + 1]],
                        );
                        let vb = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[b[comp * 2], b[comp * 2 + 1]],
                        );
                        let vc = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[c[comp * 2], c[comp * 2 + 1]],
                        );
                        let da = self.bitcast(t_f64, va);
                        let db = self.bitcast(t_f64, vb);
                        let dc = self.bitcast(t_f64, vc);
                        let res = self.emit(OP_EXT_INST, t_f64, &[glsl, GLSL_FMA, da, db, dc]);
                        let rv2 = self.bitcast(t_v2u32, res);
                        out[comp * 2] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[rv2, 0]);
                        out[comp * 2 + 1] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[rv2, 1]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Deq
            | Sm5Opcode::Dne
            | Sm5Opcode::Dlt
            | Sm5Opcode::Dle
            | Sm5Opcode::Dge
            | Sm5Opcode::Dgt => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let src_mask = (if (mask & 0x1) != 0 { 0x3u8 } else { 0 })
                    | (if (mask & 0x2) != 0 { 0xCu8 } else { 0 });
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, src_mask)?;
                let b = self.eval_src_masked(s1, RegValKind::U32Raw, src_mask)?;
                let t_f64 = self.ensure_f64_type();
                let t_v2u32 = self.ensure_v2u32_type();
                let cmp_op = match insn.opcode {
                    Sm5Opcode::Deq => OP_F_ORD_EQUAL,
                    Sm5Opcode::Dne => OP_F_UNORD_NOT_EQUAL,
                    Sm5Opcode::Dlt => OP_F_ORD_LESS_THAN,
                    Sm5Opcode::Dle => OP_F_ORD_LESS_THAN_EQUAL,
                    Sm5Opcode::Dge => OP_F_ORD_GREATER_THAN_EQUAL,
                    _ => OP_F_ORD_GREATER_THAN,
                };
                let c_all1 = self.const_u32(0xFFFF_FFFF);
                let c_zero = self.const_u32(0);
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    if (mask & (1 << comp)) != 0 {
                        let va = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[a[comp * 2], a[comp * 2 + 1]],
                        );
                        let vb = self.emit(
                            OP_COMPOSITE_CONSTRUCT,
                            t_v2u32,
                            &[b[comp * 2], b[comp * 2 + 1]],
                        );
                        let da = self.bitcast(t_f64, va);
                        let db = self.bitcast(t_f64, vb);
                        let bv = self.emit(cmp_op, self.t_bool, &[da, db]);
                        out[comp] = self.emit(OP_SELECT, self.t_u32, &[bv, c_all1, c_zero]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Iadd => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::S32, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::S32, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.emit(OP_I_ADD, self.t_i32, &[a[i], b[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::S32, false)?;
            }

            Sm5Opcode::Imad | Sm5Opcode::Umad => {
                let (dst, s0, s1, s2) = ops4(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let kind = if insn.opcode == Sm5Opcode::Imad {
                    RegValKind::S32
                } else {
                    RegValKind::U32Raw
                };
                let ty = if insn.opcode == Sm5Opcode::Imad {
                    self.t_i32
                } else {
                    self.t_u32
                };
                let a = self.eval_src_masked(s0, kind, mask)?;
                let b = self.eval_src_masked(s1, kind, mask)?;
                let c = self.eval_src_masked(s2, kind, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let p = self.emit(OP_I_MUL, ty, &[a[i], b[i]]);
                        out[i] = self.emit(OP_I_ADD, ty, &[p, c[i]]);
                    }
                }
                self.write_dst(dst, out, kind, false)?;
            }

            Sm5Opcode::Imul | Sm5Opcode::Umul => {
                let (dst_hi, dst_lo, s0, s1) = ops4(insn)?;
                let signed = insn.opcode == Sm5Opcode::Imul;
                let kind = if signed {
                    RegValKind::S32
                } else {
                    RegValKind::U32Raw
                };
                let elem_ty = if signed { self.t_i32 } else { self.t_u32 };
                let mask_hi = dst_mask(dst_hi);
                let mask_lo = dst_mask(dst_lo);
                let combined = mask_hi | mask_lo;
                if combined == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, kind, combined)?;
                let b = self.eval_src_masked(s1, kind, combined)?;
                let mut out_hi = [0u32; 4];
                let mut out_lo = [0u32; 4];
                if mask_hi == 0 {
                    for i in 0..4 {
                        if (mask_lo & (1 << i)) != 0 {
                            out_lo[i] = self.emit(OP_I_MUL, elem_ty, &[a[i], b[i]]);
                        }
                    }
                } else {
                    let ext_op = if signed {
                        OP_S_MUL_EXTENDED
                    } else {
                        OP_U_MUL_EXTENDED
                    };
                    let struct_ty = if signed {
                        self.t_i32_x2_struct
                    } else {
                        self.t_u32_x2_struct
                    };
                    for i in 0..4 {
                        if (combined & (1 << i)) == 0 {
                            continue;
                        }
                        let pair = self.emit(ext_op, struct_ty, &[a[i], b[i]]);
                        if (mask_lo & (1 << i)) != 0 {
                            out_lo[i] = self.emit(OP_COMPOSITE_EXTRACT, elem_ty, &[pair, 0]);
                        }
                        if (mask_hi & (1 << i)) != 0 {
                            out_hi[i] = self.emit(OP_COMPOSITE_EXTRACT, elem_ty, &[pair, 1]);
                        }
                    }
                }
                if mask_hi != 0 {
                    self.write_dst(dst_hi, out_hi, kind, false)?;
                }
                if mask_lo != 0 {
                    self.write_dst(dst_lo, out_lo, kind, false)?;
                }
            }

            Sm5Opcode::Ineg => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::S32, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.emit(OP_S_NEGATE, self.t_i32, &[a[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::S32, false)?;
            }

            Sm5Opcode::Ishl => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::U32Raw, mask)?;
                let c31 = self.const_u32(0x1F);
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let sh = self.emit(OP_BITWISE_AND, self.t_u32, &[b[i], c31]);
                        out[i] = self.emit(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[a[i], sh]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Imin | Sm5Opcode::Imax => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::S32, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::S32, mask)?;
                let gop = if insn.opcode == Sm5Opcode::Imin {
                    GLSL_S_MIN
                } else {
                    GLSL_S_MAX
                };
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.glsl(gop, self.t_i32, &[a[i], b[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::S32, false)?;
            }

            Sm5Opcode::Umin | Sm5Opcode::Umax => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let b = self.eval_src_masked(s1, RegValKind::U32Raw, mask)?;
                let gop = if insn.opcode == Sm5Opcode::Umin {
                    GLSL_U_MIN
                } else {
                    GLSL_U_MAX
                };
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        out[i] = self.glsl(gop, self.t_u32, &[a[i], b[i]]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Ishr | Sm5Opcode::Ushr => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let signed = insn.opcode == Sm5Opcode::Ishr;
                let a = self.eval_src_masked(
                    s0,
                    if signed {
                        RegValKind::S32
                    } else {
                        RegValKind::U32Raw
                    },
                    mask,
                )?;
                let b = self.eval_src_masked(s1, RegValKind::U32Raw, mask)?;
                let c31 = self.const_u32(0x1F);
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let sh = self.emit(OP_BITWISE_AND, self.t_u32, &[b[i], c31]);
                        if signed {
                            let s = self.emit(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[a[i], sh]);
                            out[i] = self.bitcast(self.t_u32, s);
                        } else {
                            out[i] = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[a[i], sh]);
                        }
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Udiv => {
                let (dst_q, dst_r, s0, s1) = ops4(insn)?;
                let mask_q = dst_mask(dst_q);
                let mask_r = dst_mask(dst_r);
                let combined = mask_q | mask_r;
                if combined == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, combined)?;
                let b = self.eval_src_masked(s1, RegValKind::U32Raw, combined)?;
                let c0 = self.const_u32(0);
                let c1 = self.const_u32(1);
                let c_all1 = self.const_u32(0xFFFF_FFFF);
                let mut out_q = [0u32; 4];
                let mut out_r = [0u32; 4];
                for i in 0..4 {
                    if (combined & (1 << i)) == 0 {
                        continue;
                    }
                    let is_zero = self.emit(OP_I_EQUAL, self.t_bool, &[b[i], c0]);
                    let safe_b = self.emit(OP_SELECT, self.t_u32, &[is_zero, c1, b[i]]);
                    if (mask_q & (1 << i)) != 0 {
                        let q = self.emit(OP_U_DIV, self.t_u32, &[a[i], safe_b]);
                        out_q[i] = self.emit(OP_SELECT, self.t_u32, &[is_zero, c_all1, q]);
                    }
                    if (mask_r & (1 << i)) != 0 {
                        let r = self.emit(OP_U_MOD, self.t_u32, &[a[i], safe_b]);
                        out_r[i] = self.emit(OP_SELECT, self.t_u32, &[is_zero, c_all1, r]);
                    }
                }
                if mask_q != 0 {
                    self.write_dst(dst_q, out_q, RegValKind::U32Raw, false)?;
                }
                if mask_r != 0 {
                    self.write_dst(dst_r, out_r, RegValKind::U32Raw, false)?;
                }
            }

            Sm5Opcode::And | Sm5Opcode::Or | Sm5Opcode::Xor => {
                let (dst, s0, s1) = ops3(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let mut la = self.eval_src_lanes(s0, mask)?;
                let mut lb = self.eval_src_lanes(s1, mask)?;
                let sop = match insn.opcode {
                    Sm5Opcode::And => OP_BITWISE_AND,
                    Sm5Opcode::Or => OP_BITWISE_OR,
                    _ => OP_BITWISE_XOR,
                };
                let mut out = [CachedLane::default(); 4];
                for i in 0..4 {
                    if (mask & (1 << i)) == 0 {
                        continue;
                    }
                    if let (Some(b0), Some(b1)) = (la[i].bool_id, lb[i].bool_id) {
                        let lop = match insn.opcode {
                            Sm5Opcode::And => OP_LOGICAL_AND,
                            Sm5Opcode::Or => OP_LOGICAL_OR,
                            _ => OP_LOGICAL_NOT_EQUAL,
                        };
                        let res_b = self.emit(lop, self.t_bool, &[b0, b1]);
                        out[i] = CachedLane::from_bool(res_b);
                        continue;
                    }
                    if insn.opcode == Sm5Opcode::And {
                        if let Some((bid, k)) = match (la[i].bool_id, lb[i].const_bits) {
                            (Some(b), Some(k)) => Some((b, k)),
                            _ => match (lb[i].bool_id, la[i].const_bits) {
                                (Some(b), Some(k)) => Some((b, k)),
                                _ => None,
                            },
                        } {
                            out[i] = if k == 0 {
                                CachedLane::from_const_bits(0)
                            } else if k == 0xFFFF_FFFF {
                                CachedLane::from_bool(bid)
                            } else {
                                let ck = self.const_u32(k);
                                let c0 = self.const_u32(0);
                                let sel = self.emit(OP_SELECT, self.t_u32, &[bid, ck, c0]);
                                CachedLane::from_u32(sel)
                            };
                            continue;
                        }
                    } else if insn.opcode == Sm5Opcode::Or {
                        if let Some((bid, k)) = match (la[i].bool_id, lb[i].const_bits) {
                            (Some(b), Some(k)) => Some((b, k)),
                            _ => match (lb[i].bool_id, la[i].const_bits) {
                                (Some(b), Some(k)) => Some((b, k)),
                                _ => None,
                            },
                        } {
                            if k == 0 {
                                out[i] = CachedLane::from_bool(bid);
                                continue;
                            } else if k == 0xFFFF_FFFF {
                                out[i] = CachedLane::from_const_bits(0xFFFF_FFFF);
                                continue;
                            }
                        }
                    }
                    let va = self.resolve_lane_id(&mut la[i], RegValKind::U32Raw);
                    let vb = self.resolve_lane_id(&mut lb[i], RegValKind::U32Raw);
                    let res = self.emit(sop, self.t_u32, &[va, vb]);
                    out[i] = CachedLane::from_u32(res);
                }
                self.write_dst_lanes(dst, out)?;
            }

            Sm5Opcode::F32tof16 => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::F32, mask)?;
                let f0 = self.const_f32_as_f32(0.0);
                let c_lo16 = self.const_u32(0xFFFF);
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let v2 = self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v2f32, &[a[i], f0]);
                        let packed = self.glsl(GLSL_PACK_HALF_2X16, self.t_u32, &[v2]);
                        out[i] = self.emit(OP_BITWISE_AND, self.t_u32, &[packed, c_lo16]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::F16tof32 => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let v2 = self.glsl(GLSL_UNPACK_HALF_2X16, self.t_v2f32, &[a[i]]);
                        out[i] = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[v2, 0]);
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, sat)?;
            }

            Sm5Opcode::Uaddc | Sm5Opcode::Usubb => {
                let (dst_res, dst_cb, s0, s1) = ops4(insn)?;
                let mask_res = dst_mask(dst_res);
                let mask_cb = dst_mask(dst_cb);
                let combined = mask_res | mask_cb;
                if combined == 0 {
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, combined)?;
                let b = self.eval_src_masked(s1, RegValKind::U32Raw, combined)?;
                let spv_op = if insn.opcode == Sm5Opcode::Uaddc {
                    OP_I_ADD_CARRY
                } else {
                    OP_I_SUB_BORROW
                };
                let mut out_res = [0u32; 4];
                let mut out_cb = [0u32; 4];
                for i in 0..4 {
                    if (combined & (1 << i)) == 0 {
                        continue;
                    }
                    let pair = self.emit(spv_op, self.t_u32_x2_struct, &[a[i], b[i]]);
                    if (mask_res & (1 << i)) != 0 {
                        out_res[i] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[pair, 0]);
                    }
                    if (mask_cb & (1 << i)) != 0 {
                        out_cb[i] = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[pair, 1]);
                    }
                }
                if mask_res != 0 {
                    self.write_dst(dst_res, out_res, RegValKind::U32Raw, false)?;
                }
                if mask_cb != 0 {
                    self.write_dst(dst_cb, out_cb, RegValKind::U32Raw, false)?;
                }
            }

            Sm5Opcode::Not
            | Sm5Opcode::Countbits
            | Sm5Opcode::Bfrev
            | Sm5Opcode::FirstbitLo
            | Sm5Opcode::FirstbitHi
            | Sm5Opcode::FirstbitShi => {
                let (dst, s0) = ops2(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                if insn.opcode == Sm5Opcode::Not {
                    let mut la = self.eval_src_lanes(s0, mask)?;
                    let mut out = [CachedLane::default(); 4];
                    for i in 0..4 {
                        if (mask & (1 << i)) == 0 {
                            continue;
                        }
                        if let Some(b) = la[i].bool_id {
                            let nb = self.emit(OP_LOGICAL_NOT, self.t_bool, &[b]);
                            out[i] = CachedLane::from_bool(nb);
                        } else {
                            let va = self.resolve_lane_id(&mut la[i], RegValKind::U32Raw);
                            let res = self.emit(OP_NOT, self.t_u32, &[va]);
                            out[i] = CachedLane::from_u32(res);
                        }
                    }
                    self.write_dst_lanes(dst, out)?;
                    return Ok(());
                }
                let a = self.eval_src_masked(s0, RegValKind::U32Raw, mask)?;
                let c0 = self.const_u32(0);
                let c31 = self.const_u32(31);
                let c_all1 = self.const_u32(0xFFFF_FFFF);
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) == 0 {
                        continue;
                    }
                    out[i] = match insn.opcode {
                        Sm5Opcode::Countbits => self.emit(OP_BIT_COUNT, self.t_u32, &[a[i]]),
                        Sm5Opcode::Bfrev => self.emit(OP_BIT_REVERSE, self.t_u32, &[a[i]]),
                        Sm5Opcode::FirstbitLo => self.glsl(GLSL_FIND_I_LSB, self.t_u32, &[a[i]]),
                        Sm5Opcode::FirstbitHi => {
                            let msb = self.glsl(GLSL_FIND_U_MSB, self.t_u32, &[a[i]]);
                            let inv = self.emit(OP_I_SUB, self.t_u32, &[c31, msb]);
                            let is_zero = self.emit(OP_I_EQUAL, self.t_bool, &[a[i], c0]);
                            self.emit(OP_SELECT, self.t_u32, &[is_zero, c_all1, inv])
                        }
                        Sm5Opcode::FirstbitShi => {
                            let s_a = self.bitcast(self.t_i32, a[i]);
                            let s_msb = self.glsl(GLSL_FIND_S_MSB, self.t_i32, &[s_a]);
                            let u_msb = self.bitcast(self.t_u32, s_msb);
                            let inv = self.emit(OP_I_SUB, self.t_u32, &[c31, u_msb]);
                            let is_none = self.emit(OP_I_EQUAL, self.t_bool, &[u_msb, c_all1]);
                            self.emit(OP_SELECT, self.t_u32, &[is_none, c_all1, inv])
                        }
                        _ => unreachable!(),
                    };
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Ubfe | Sm5Opcode::Ibfe => {
                // SM5: dst, width, offset, base
                let (dst, s_w, s_o, s_base) = ops4(insn)?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let w = self.eval_src_masked(s_w, RegValKind::U32Raw, mask)?;
                let o = self.eval_src_masked(s_o, RegValKind::U32Raw, mask)?;
                let signed = insn.opcode == Sm5Opcode::Ibfe;
                let base = self.eval_src_masked(
                    s_base,
                    if signed {
                        RegValKind::S32
                    } else {
                        RegValKind::U32Raw
                    },
                    mask,
                )?;
                let c0 = self.const_u32(0);
                let c31 = self.const_u32(0x1F);
                let c32 = self.const_u32(32);
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) == 0 {
                        continue;
                    }
                    let wm = self.emit(OP_BITWISE_AND, self.t_u32, &[w[i], c31]);
                    let om = self.emit(OP_BITWISE_AND, self.t_u32, &[o[i], c31]);
                    let max_c = self.emit(OP_I_SUB, self.t_u32, &[c32, om]);
                    let cm = self.glsl(GLSL_U_MIN, self.t_u32, &[wm, max_c]);
                    let ext = if signed {
                        let s = self.emit(OP_BIT_FIELD_S_EXTRACT, self.t_i32, &[base[i], om, cm]);
                        self.bitcast(self.t_u32, s)
                    } else {
                        self.emit(OP_BIT_FIELD_U_EXTRACT, self.t_u32, &[base[i], om, cm])
                    };
                    let is_zero = self.emit(OP_I_EQUAL, self.t_bool, &[wm, c0]);
                    out[i] = self.emit(OP_SELECT, self.t_u32, &[is_zero, c0, ext]);
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Bfi => {
                // SM5: dst, width, offset, insert, base
                let dst = insn
                    .operands
                    .first()
                    .ok_or_else(|| AlError::parse("shader::dxbc", "bfi missing dst"))?;
                let s_w = insn
                    .operands
                    .get(1)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "bfi missing width"))?;
                let s_o = insn
                    .operands
                    .get(2)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "bfi missing offset"))?;
                let s_ins = insn
                    .operands
                    .get(3)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "bfi missing insert"))?;
                let s_base = insn
                    .operands
                    .get(4)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "bfi missing base"))?;
                let mask = dst_mask(dst);
                if mask == 0 {
                    return Ok(());
                }
                let w = self.eval_src_masked(s_w, RegValKind::U32Raw, mask)?;
                let o = self.eval_src_masked(s_o, RegValKind::U32Raw, mask)?;
                let ins_v = self.eval_src_masked(s_ins, RegValKind::U32Raw, mask)?;
                let base_v = self.eval_src_masked(s_base, RegValKind::U32Raw, mask)?;
                let c0 = self.const_u32(0);
                let c31 = self.const_u32(0x1F);
                let c32 = self.const_u32(32);
                let mut out = [0u32; 4];
                for i in 0..4 {
                    if (mask & (1 << i)) == 0 {
                        continue;
                    }
                    let wm = self.emit(OP_BITWISE_AND, self.t_u32, &[w[i], c31]);
                    let om = self.emit(OP_BITWISE_AND, self.t_u32, &[o[i], c31]);
                    let max_c = self.emit(OP_I_SUB, self.t_u32, &[c32, om]);
                    let cm = self.glsl(GLSL_U_MIN, self.t_u32, &[wm, max_c]);
                    let res = self.emit(
                        OP_BIT_FIELD_INSERT,
                        self.t_u32,
                        &[base_v[i], ins_v[i], om, cm],
                    );
                    let is_zero = self.emit(OP_I_EQUAL, self.t_bool, &[wm, c0]);
                    out[i] = self.emit(OP_SELECT, self.t_u32, &[is_zero, base_v[i], res]);
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::Sample
            | Sm5Opcode::SampleL
            | Sm5Opcode::SampleD
            | Sm5Opcode::SampleB
            | Sm5Opcode::SampleC
            | Sm5Opcode::SampleCLz => {
                let dst = insn
                    .operands
                    .first()
                    .ok_or_else(|| AlError::parse("shader::dxbc", "sample missing dst"))?;
                let s_coord = insn
                    .operands
                    .get(1)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "sample missing coord"))?;
                let s_tex = insn
                    .operands
                    .get(2)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "sample missing texture"))?;
                let s_samp = insn
                    .operands
                    .get(3)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "sample missing sampler"))?;
                let (img_val, _t_img, t_sampled_opt, decl, tex_non_uniform) =
                    self.resolve_tex_srv_for_op(s_tex)?;
                let t_sampled_img = t_sampled_opt.ok_or_else(|| {
                    let t_key =
                        Self::resolve_res_key(self.decls.is_sm51, &self.decls.srv_id_space, s_tex);
                    AlError::parse(
                        "shader::dxbc",
                        format!(
                            "cannot sample non-sampled Buffer t{} (space {})",
                            t_key.1, t_key.0
                        ),
                    )
                })?;
                let (samp_val, samp_non_uniform) = self.resolve_sampler_for_op(s_samp)?;
                let coord_comps = decl.dim.sample_coord_comps();
                let coord_mask = (1u8 << coord_comps) - 1;
                let coord_c = self.eval_src_masked(s_coord, RegValKind::F32, coord_mask)?;
                let uv = self.build_float_coord(coord_comps, coord_c);
                let const_off = self.decode_sample_const_offset(&insn.raw_words, decl.dim);
                let sampled_img = self.emit(OP_SAMPLED_IMAGE, t_sampled_img, &[img_val, samp_val]);
                if tex_non_uniform || samp_non_uniform {
                    self.b.dec(sampled_img, DEC_NON_UNIFORM, &[]);
                }
                let (ret_comp_ty, ret_vec4_ty) = self.ret_vec4_ty(decl.ret);
                let out_mask = dst_mask(dst);

                let (swizzled, out_kind): ([u32; 4], RegValKind) = match insn.opcode {
                    Sm5Opcode::Sample => {
                        let min_lod_id = match insn.sample_min_lod_operand(4) {
                            Some(op) => Some(self.eval_src_masked(op, RegValKind::F32, 0x1)?[0]),
                            None => None,
                        };
                        let texel = if self.stage == ShaderStage::Fragment {
                            let mut ops = vec![sampled_img, uv];
                            let mut mask = 0u32;
                            let mut tail = Vec::new();
                            if let Some(off_id) = const_off {
                                mask |= IMAGE_OPERAND_CONST_OFFSET;
                                tail.push(off_id);
                            }
                            if let Some(ml) = min_lod_id {
                                self.b.cap(CAP_MIN_LOD);
                                mask |= IMAGE_OPERAND_MIN_LOD;
                                tail.push(ml);
                            }
                            if mask != 0 {
                                ops.push(mask);
                                ops.extend_from_slice(&tail);
                            }
                            self.emit(OP_IMAGE_SAMPLE_IMPLICIT_LOD, ret_vec4_ty, &ops)
                        } else {
                            let f0 = self.const_f32_as_f32(0.0);
                            let eff_lod = if let Some(ml) = min_lod_id {
                                self.glsl(GLSL_F_MAX, self.t_f32, &[f0, ml])
                            } else {
                                f0
                            };
                            if let Some(off_id) = const_off {
                                self.emit(
                                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                    ret_vec4_ty,
                                    &[
                                        sampled_img,
                                        uv,
                                        IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                        eff_lod,
                                        off_id,
                                    ],
                                )
                            } else {
                                self.emit(
                                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                    ret_vec4_ty,
                                    &[sampled_img, uv, IMAGE_OPERAND_LOD, eff_lod],
                                )
                            }
                        };
                        (
                            self.extract_swizzled_masked(ret_comp_ty, texel, s_tex, out_mask),
                            decl.ret.reg_val_kind(),
                        )
                    }
                    Sm5Opcode::SampleL => {
                        let s_lod = insn.operands.get(4).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sample_l missing lod")
                        })?;
                        let lod = self.eval_src_masked(s_lod, RegValKind::F32, 0x1)?[0];
                        let texel = if let Some(off_id) = const_off {
                            self.emit(
                                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                ret_vec4_ty,
                                &[
                                    sampled_img,
                                    uv,
                                    IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                    lod,
                                    off_id,
                                ],
                            )
                        } else {
                            self.emit(
                                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                ret_vec4_ty,
                                &[sampled_img, uv, IMAGE_OPERAND_LOD, lod],
                            )
                        };
                        (
                            self.extract_swizzled_masked(ret_comp_ty, texel, s_tex, out_mask),
                            decl.ret.reg_val_kind(),
                        )
                    }
                    Sm5Opcode::SampleD => {
                        let s_ddx = insn.operands.get(4).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sample_d missing ddx")
                        })?;
                        let s_ddy = insn.operands.get(5).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sample_d missing ddy")
                        })?;
                        let min_lod_id = match insn.sample_min_lod_operand(6) {
                            Some(op) => Some(self.eval_src_masked(op, RegValKind::F32, 0x1)?[0]),
                            None => None,
                        };
                        let gc = decl.dim.grad_comps();
                        let g_mask = (1u8 << gc) - 1;
                        let ddx_c = self.eval_src_masked(s_ddx, RegValKind::F32, g_mask)?;
                        let ddy_c = self.eval_src_masked(s_ddy, RegValKind::F32, g_mask)?;
                        let dx = self.build_float_coord(gc, ddx_c);
                        let dy = self.build_float_coord(gc, ddy_c);
                        let mut mask = IMAGE_OPERAND_GRAD;
                        let mut ops = vec![sampled_img, uv, 0, dx, dy];
                        if let Some(off_id) = const_off {
                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                            ops.push(off_id);
                        }
                        if let Some(ml) = min_lod_id {
                            self.b.cap(CAP_MIN_LOD);
                            mask |= IMAGE_OPERAND_MIN_LOD;
                            ops.push(ml);
                        }
                        ops[2] = mask;
                        let texel = self.emit(OP_IMAGE_SAMPLE_EXPLICIT_LOD, ret_vec4_ty, &ops);
                        (
                            self.extract_swizzled_masked(ret_comp_ty, texel, s_tex, out_mask),
                            decl.ret.reg_val_kind(),
                        )
                    }
                    Sm5Opcode::SampleB => {
                        let s_bias = insn.operands.get(4).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sample_b missing bias")
                        })?;
                        let bias = self.eval_src_masked(s_bias, RegValKind::F32, 0x1)?[0];
                        let min_lod_id = match insn.sample_min_lod_operand(5) {
                            Some(op) => Some(self.eval_src_masked(op, RegValKind::F32, 0x1)?[0]),
                            None => None,
                        };
                        let texel = if self.stage == ShaderStage::Fragment {
                            let mut mask = IMAGE_OPERAND_BIAS;
                            let mut ops = vec![sampled_img, uv, 0, bias];
                            if let Some(off_id) = const_off {
                                mask |= IMAGE_OPERAND_CONST_OFFSET;
                                ops.push(off_id);
                            }
                            if let Some(ml) = min_lod_id {
                                self.b.cap(CAP_MIN_LOD);
                                mask |= IMAGE_OPERAND_MIN_LOD;
                                ops.push(ml);
                            }
                            ops[2] = mask;
                            self.emit(OP_IMAGE_SAMPLE_IMPLICIT_LOD, ret_vec4_ty, &ops)
                        } else {
                            let eff_lod = if let Some(ml) = min_lod_id {
                                self.glsl(GLSL_F_MAX, self.t_f32, &[bias, ml])
                            } else {
                                bias
                            };
                            if let Some(off_id) = const_off {
                                self.emit(
                                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                    ret_vec4_ty,
                                    &[
                                        sampled_img,
                                        uv,
                                        IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                        eff_lod,
                                        off_id,
                                    ],
                                )
                            } else {
                                self.emit(
                                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                    ret_vec4_ty,
                                    &[sampled_img, uv, IMAGE_OPERAND_LOD, eff_lod],
                                )
                            }
                        };
                        (
                            self.extract_swizzled_masked(ret_comp_ty, texel, s_tex, out_mask),
                            decl.ret.reg_val_kind(),
                        )
                    }
                    Sm5Opcode::SampleC => {
                        let s_ref = insn.operands.get(4).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sample_c missing dref")
                        })?;
                        let dref = self.eval_src_masked(s_ref, RegValKind::F32, 0x1)?[0];
                        let min_lod_id = match insn.sample_min_lod_operand(5) {
                            Some(op) => Some(self.eval_src_masked(op, RegValKind::F32, 0x1)?[0]),
                            None => None,
                        };
                        let d = if self.stage == ShaderStage::Fragment {
                            let mut ops = vec![sampled_img, uv, dref];
                            let mut mask = 0u32;
                            let mut tail = Vec::new();
                            if let Some(off_id) = const_off {
                                mask |= IMAGE_OPERAND_CONST_OFFSET;
                                tail.push(off_id);
                            }
                            if let Some(ml) = min_lod_id {
                                self.b.cap(CAP_MIN_LOD);
                                mask |= IMAGE_OPERAND_MIN_LOD;
                                tail.push(ml);
                            }
                            if mask != 0 {
                                ops.push(mask);
                                ops.extend_from_slice(&tail);
                            }
                            self.emit(OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t_f32, &ops)
                        } else {
                            let f0 = self.const_f32_as_f32(0.0);
                            let eff_lod = if let Some(ml) = min_lod_id {
                                self.glsl(GLSL_F_MAX, self.t_f32, &[f0, ml])
                            } else {
                                f0
                            };
                            if let Some(off_id) = const_off {
                                self.emit(
                                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                    self.t_f32,
                                    &[
                                        sampled_img,
                                        uv,
                                        dref,
                                        IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                        eff_lod,
                                        off_id,
                                    ],
                                )
                            } else {
                                self.emit(
                                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                    self.t_f32,
                                    &[sampled_img, uv, dref, IMAGE_OPERAND_LOD, eff_lod],
                                )
                            }
                        };
                        ([d, d, d, d], RegValKind::F32)
                    }
                    Sm5Opcode::SampleCLz => {
                        let s_ref = insn.operands.get(4).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sample_c_lz missing dref")
                        })?;
                        let dref = self.eval_src_masked(s_ref, RegValKind::F32, 0x1)?[0];
                        let f0 = self.const_f32_as_f32(0.0);
                        let d = if let Some(off_id) = const_off {
                            self.emit(
                                OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                self.t_f32,
                                &[
                                    sampled_img,
                                    uv,
                                    dref,
                                    IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                    f0,
                                    off_id,
                                ],
                            )
                        } else {
                            self.emit(
                                OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                self.t_f32,
                                &[sampled_img, uv, dref, IMAGE_OPERAND_LOD, f0],
                            )
                        };
                        ([d, d, d, d], RegValKind::F32)
                    }
                    _ => unreachable!(),
                };

                self.write_dst(dst, swizzled, out_kind, sat)?;
            }

            Sm5Opcode::CheckAccessFullyMapped => {
                // check_access_fully_mapped dst, srcStatus
                let (dst, s_status) = ops2(insn)?;
                self.b.cap(CAP_SPARSE_RESIDENCY);
                let code_u32 = self.eval_src_masked(s_status, RegValKind::U32Raw, 0x1)?[0];
                let resident_b =
                    self.emit(OP_IMAGE_SPARSE_TEXELS_RESIDENT, self.t_bool, &[code_u32]);
                let c_true = self.const_u32(0xFFFF_FFFF);
                let c_false = self.const_u32(0);
                let res_mask = self.emit(OP_SELECT, self.t_u32, &[resident_b, c_true, c_false]);
                self.write_dst(
                    dst,
                    [res_mask, c_false, c_false, c_false],
                    RegValKind::U32Raw,
                    false,
                )?;
            }

            Sm5Opcode::SparseSample
            | Sm5Opcode::SparseSampleL
            | Sm5Opcode::SparseSampleB
            | Sm5Opcode::SparseSampleD
            | Sm5Opcode::SparseSampleC
            | Sm5Opcode::SparseSampleCLz => {
                // sparse_sample* dst_texel, dst_status, coord, t#, s# [, extra...]
                let dst = insn
                    .operands
                    .first()
                    .ok_or_else(|| AlError::parse("shader::dxbc", "sparse_sample missing dst"))?;
                let dst_status = insn.operands.get(1).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "sparse_sample missing dst_status")
                })?;
                let s_coord = insn
                    .operands
                    .get(2)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "sparse_sample missing coord"))?;
                let s_tex = insn.operands.get(3).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "sparse_sample missing texture")
                })?;
                let s_samp = insn.operands.get(4).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "sparse_sample missing sampler")
                })?;
                self.b.cap(CAP_SPARSE_RESIDENCY);
                let (img_val, _t_img, t_sampled_opt, decl, tex_non_uniform) =
                    self.resolve_tex_srv_for_op(s_tex)?;
                let t_sampled_img = t_sampled_opt.ok_or_else(|| {
                    let t_key =
                        Self::resolve_res_key(self.decls.is_sm51, &self.decls.srv_id_space, s_tex);
                    AlError::parse(
                        "shader::dxbc",
                        format!(
                            "cannot sample non-sampled Buffer t{} (space {})",
                            t_key.1, t_key.0
                        ),
                    )
                })?;
                let (samp_val, samp_non_uniform) = self.resolve_sampler_for_op(s_samp)?;
                let coord_comps = decl.dim.sample_coord_comps();
                let coord_mask = (1u8 << coord_comps) - 1;
                let coord_c = self.eval_src_masked(s_coord, RegValKind::F32, coord_mask)?;
                let uv = self.build_float_coord(coord_comps, coord_c);
                let const_off = self.decode_sample_const_offset(&insn.raw_words, decl.dim);
                let sampled_img = self.emit(OP_SAMPLED_IMAGE, t_sampled_img, &[img_val, samp_val]);
                if tex_non_uniform || samp_non_uniform {
                    self.b.dec(sampled_img, DEC_NON_UNIFORM, &[]);
                }
                let (ret_comp_ty, ret_vec4_ty) = self.ret_vec4_ty(decl.ret);
                let out_mask = dst_mask(dst);

                let (sp_res, is_dref) = match insn.opcode {
                    Sm5Opcode::SparseSample => {
                        let min_lod_id = match insn.sample_min_lod_operand(5) {
                            Some(op) => Some(self.eval_src_masked(op, RegValKind::F32, 0x1)?[0]),
                            None => None,
                        };
                        let st = self.sparse_struct_type(ret_vec4_ty);
                        let res = if self.stage == ShaderStage::Fragment {
                            let mut ops = vec![sampled_img, uv];
                            let mut mask = 0u32;
                            let mut tail = Vec::new();
                            if let Some(off_id) = const_off {
                                mask |= IMAGE_OPERAND_CONST_OFFSET;
                                tail.push(off_id);
                            }
                            if let Some(ml) = min_lod_id {
                                self.b.cap(CAP_MIN_LOD);
                                mask |= IMAGE_OPERAND_MIN_LOD;
                                tail.push(ml);
                            }
                            if mask != 0 {
                                ops.push(mask);
                                ops.extend_from_slice(&tail);
                            }
                            self.emit(OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD, st, &ops)
                        } else {
                            let f0 = self.const_f32_as_f32(0.0);
                            let eff_lod = if let Some(ml) = min_lod_id {
                                self.glsl(GLSL_F_MAX, self.t_f32, &[f0, ml])
                            } else {
                                f0
                            };
                            if let Some(off_id) = const_off {
                                self.emit(
                                    OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                    st,
                                    &[
                                        sampled_img,
                                        uv,
                                        IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                        eff_lod,
                                        off_id,
                                    ],
                                )
                            } else {
                                self.emit(
                                    OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                    st,
                                    &[sampled_img, uv, IMAGE_OPERAND_LOD, eff_lod],
                                )
                            }
                        };
                        (res, false)
                    }
                    Sm5Opcode::SparseSampleL => {
                        let s_lod = insn.operands.get(5).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sparse_sample_l missing lod")
                        })?;
                        let lod = self.eval_src_masked(s_lod, RegValKind::F32, 0x1)?[0];
                        let st = self.sparse_struct_type(ret_vec4_ty);
                        let res = if let Some(off_id) = const_off {
                            self.emit(
                                OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                st,
                                &[
                                    sampled_img,
                                    uv,
                                    IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                    lod,
                                    off_id,
                                ],
                            )
                        } else {
                            self.emit(
                                OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                st,
                                &[sampled_img, uv, IMAGE_OPERAND_LOD, lod],
                            )
                        };
                        (res, false)
                    }
                    Sm5Opcode::SparseSampleB => {
                        let s_bias = insn.operands.get(5).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sparse_sample_b missing bias")
                        })?;
                        let bias = self.eval_src_masked(s_bias, RegValKind::F32, 0x1)?[0];
                        let min_lod_id = match insn.sample_min_lod_operand(6) {
                            Some(op) => Some(self.eval_src_masked(op, RegValKind::F32, 0x1)?[0]),
                            None => None,
                        };
                        let st = self.sparse_struct_type(ret_vec4_ty);
                        let res = if self.stage == ShaderStage::Fragment {
                            let mut mask = IMAGE_OPERAND_BIAS;
                            let mut ops = vec![sampled_img, uv, 0, bias];
                            if let Some(off_id) = const_off {
                                mask |= IMAGE_OPERAND_CONST_OFFSET;
                                ops.push(off_id);
                            }
                            if let Some(ml) = min_lod_id {
                                self.b.cap(CAP_MIN_LOD);
                                mask |= IMAGE_OPERAND_MIN_LOD;
                                ops.push(ml);
                            }
                            ops[2] = mask;
                            self.emit(OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD, st, &ops)
                        } else {
                            let eff_lod = if let Some(ml) = min_lod_id {
                                self.glsl(GLSL_F_MAX, self.t_f32, &[bias, ml])
                            } else {
                                bias
                            };
                            if let Some(off_id) = const_off {
                                self.emit(
                                    OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                    st,
                                    &[
                                        sampled_img,
                                        uv,
                                        IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                        eff_lod,
                                        off_id,
                                    ],
                                )
                            } else {
                                self.emit(
                                    OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
                                    st,
                                    &[sampled_img, uv, IMAGE_OPERAND_LOD, eff_lod],
                                )
                            }
                        };
                        (res, false)
                    }
                    Sm5Opcode::SparseSampleD => {
                        let s_ddx = insn.operands.get(5).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sparse_sample_d missing ddx")
                        })?;
                        let s_ddy = insn.operands.get(6).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sparse_sample_d missing ddy")
                        })?;
                        let min_lod_id = match insn.sample_min_lod_operand(7) {
                            Some(op) => Some(self.eval_src_masked(op, RegValKind::F32, 0x1)?[0]),
                            None => None,
                        };
                        let gc = decl.dim.grad_comps();
                        let g_mask = (1u8 << gc) - 1;
                        let ddx_c = self.eval_src_masked(s_ddx, RegValKind::F32, g_mask)?;
                        let ddy_c = self.eval_src_masked(s_ddy, RegValKind::F32, g_mask)?;
                        let dx = self.build_float_coord(gc, ddx_c);
                        let dy = self.build_float_coord(gc, ddy_c);
                        let st = self.sparse_struct_type(ret_vec4_ty);
                        let mut mask = IMAGE_OPERAND_GRAD;
                        let mut ops = vec![sampled_img, uv, 0, dx, dy];
                        if let Some(off_id) = const_off {
                            mask |= IMAGE_OPERAND_CONST_OFFSET;
                            ops.push(off_id);
                        }
                        if let Some(ml) = min_lod_id {
                            self.b.cap(CAP_MIN_LOD);
                            mask |= IMAGE_OPERAND_MIN_LOD;
                            ops.push(ml);
                        }
                        ops[2] = mask;
                        let res = self.emit(OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD, st, &ops);
                        (res, false)
                    }
                    Sm5Opcode::SparseSampleC => {
                        let s_ref = insn.operands.get(5).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sparse_sample_c missing dref")
                        })?;
                        let dref = self.eval_src_masked(s_ref, RegValKind::F32, 0x1)?[0];
                        let min_lod_id = match insn.sample_min_lod_operand(6) {
                            Some(op) => Some(self.eval_src_masked(op, RegValKind::F32, 0x1)?[0]),
                            None => None,
                        };
                        let st = self.sparse_struct_type(self.t_f32);
                        let res = if self.stage == ShaderStage::Fragment {
                            let mut ops = vec![sampled_img, uv, dref];
                            let mut mask = 0u32;
                            let mut tail = Vec::new();
                            if let Some(off_id) = const_off {
                                mask |= IMAGE_OPERAND_CONST_OFFSET;
                                tail.push(off_id);
                            }
                            if let Some(ml) = min_lod_id {
                                self.b.cap(CAP_MIN_LOD);
                                mask |= IMAGE_OPERAND_MIN_LOD;
                                tail.push(ml);
                            }
                            if mask != 0 {
                                ops.push(mask);
                                ops.extend_from_slice(&tail);
                            }
                            self.emit(OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD, st, &ops)
                        } else {
                            let f0 = self.const_f32_as_f32(0.0);
                            let eff_lod = if let Some(ml) = min_lod_id {
                                self.glsl(GLSL_F_MAX, self.t_f32, &[f0, ml])
                            } else {
                                f0
                            };
                            if let Some(off_id) = const_off {
                                self.emit(
                                    OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD,
                                    st,
                                    &[
                                        sampled_img,
                                        uv,
                                        dref,
                                        IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                        eff_lod,
                                        off_id,
                                    ],
                                )
                            } else {
                                self.emit(
                                    OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD,
                                    st,
                                    &[sampled_img, uv, dref, IMAGE_OPERAND_LOD, eff_lod],
                                )
                            }
                        };
                        (res, true)
                    }
                    Sm5Opcode::SparseSampleCLz => {
                        let s_ref = insn.operands.get(5).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "sparse_sample_c_lz missing dref")
                        })?;
                        let dref = self.eval_src_masked(s_ref, RegValKind::F32, 0x1)?[0];
                        let f0 = self.const_f32_as_f32(0.0);
                        let st = self.sparse_struct_type(self.t_f32);
                        let res = if let Some(off_id) = const_off {
                            self.emit(
                                OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD,
                                st,
                                &[
                                    sampled_img,
                                    uv,
                                    dref,
                                    IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                                    f0,
                                    off_id,
                                ],
                            )
                        } else {
                            self.emit(
                                OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD,
                                st,
                                &[sampled_img, uv, dref, IMAGE_OPERAND_LOD, f0],
                            )
                        };
                        (res, true)
                    }
                    _ => unreachable!(),
                };

                let status_code = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[sp_res, 0]);
                let c0 = self.const_u32(0);
                self.write_dst(
                    dst_status,
                    [status_code, c0, c0, c0],
                    RegValKind::U32Raw,
                    false,
                )?;
                if is_dref {
                    let d = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[sp_res, 1]);
                    self.write_dst(dst, [d, d, d, d], RegValKind::F32, sat)?;
                } else {
                    let texel = self.emit(OP_COMPOSITE_EXTRACT, ret_vec4_ty, &[sp_res, 1]);
                    let swizzled =
                        self.extract_swizzled_masked(ret_comp_ty, texel, s_tex, out_mask);
                    self.write_dst(dst, swizzled, decl.ret.reg_val_kind(), sat)?;
                }
            }

            Sm5Opcode::SparseLd => {
                // sparse_ld dst_texel, dst_status, srcAddress, t#
                let (dst, dst_status, s_coord, s_tex) = ops4(insn)?;
                self.b.cap(CAP_SPARSE_RESIDENCY);
                let (img_val, _t_img, _, decl, _) = self.resolve_tex_srv_for_op(s_tex)?;
                let coord_mask = int_coord_mask(decl.dim)
                    | if decl.dim != Sm5ResDim::Buffer {
                        0x8
                    } else {
                        0
                    };
                let coord_c = self.eval_src_masked(s_coord, RegValKind::S32, coord_mask)?;
                let coord = self.build_int_coord(decl.dim, coord_c);
                let const_off = self.decode_sample_const_offset(&insn.raw_words, decl.dim);
                let (ret_comp_ty, ret_vec4_ty) = self.ret_vec4_ty(decl.ret);
                let st = self.sparse_struct_type(ret_vec4_ty);
                let sp_res = if decl.dim == Sm5ResDim::Buffer {
                    self.emit(OP_IMAGE_SPARSE_FETCH, st, &[img_val, coord])
                } else if let Some(off_id) = const_off {
                    self.emit(
                        OP_IMAGE_SPARSE_FETCH,
                        st,
                        &[
                            img_val,
                            coord,
                            IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                            coord_c[3],
                            off_id,
                        ],
                    )
                } else {
                    self.emit(
                        OP_IMAGE_SPARSE_FETCH,
                        st,
                        &[img_val, coord, IMAGE_OPERAND_LOD, coord_c[3]],
                    )
                };
                let status_code = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[sp_res, 0]);
                let c0 = self.const_u32(0);
                self.write_dst(
                    dst_status,
                    [status_code, c0, c0, c0],
                    RegValKind::U32Raw,
                    false,
                )?;
                let texel = self.emit(OP_COMPOSITE_EXTRACT, ret_vec4_ty, &[sp_res, 1]);
                let swizzled =
                    self.extract_swizzled_masked(ret_comp_ty, texel, s_tex, dst_mask(dst));
                self.write_dst(dst, swizzled, decl.ret.reg_val_kind(), sat)?;
            }

            Sm5Opcode::SparseGather4
            | Sm5Opcode::SparseGather4C
            | Sm5Opcode::SparseGather4Po
            | Sm5Opcode::SparseGather4PoC
            | Sm5Opcode::Gather4ConstOffsets
            | Sm5Opcode::Gather4ConstOffsetsC
            | Sm5Opcode::SparseGather4ConstOffsets
            | Sm5Opcode::SparseGather4ConstOffsetsC => {
                let is_sparse = !matches!(
                    insn.opcode,
                    Sm5Opcode::Gather4ConstOffsets | Sm5Opcode::Gather4ConstOffsetsC
                );
                let is_po = matches!(
                    insn.opcode,
                    Sm5Opcode::SparseGather4Po | Sm5Opcode::SparseGather4PoC
                );
                let is_off4 = matches!(
                    insn.opcode,
                    Sm5Opcode::Gather4ConstOffsets
                        | Sm5Opcode::Gather4ConstOffsetsC
                        | Sm5Opcode::SparseGather4ConstOffsets
                        | Sm5Opcode::SparseGather4ConstOffsetsC
                );
                let is_cmp = matches!(
                    insn.opcode,
                    Sm5Opcode::SparseGather4C
                        | Sm5Opcode::SparseGather4PoC
                        | Sm5Opcode::Gather4ConstOffsetsC
                        | Sm5Opcode::SparseGather4ConstOffsetsC
                );
                let mut cur = 0usize;
                let dst = insn
                    .operands
                    .get(cur)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "gather4 missing dst"))?;
                cur += 1;
                let dst_status = if is_sparse {
                    let s = insn.operands.get(cur).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "sparse_gather4 missing dst_status")
                    })?;
                    cur += 1;
                    Some(s)
                } else {
                    None
                };
                let s_coord = insn
                    .operands
                    .get(cur)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "gather4 missing coord"))?;
                cur += 1;
                let s_po = if is_po {
                    let o = insn.operands.get(cur).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "sparse_gather4_po missing offset")
                    })?;
                    cur += 1;
                    Some(o)
                } else {
                    None
                };
                let off4_ops = if is_off4 {
                    let o01 = insn.operands.get(cur).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "gather4_const_offsets missing offsets01")
                    })?;
                    let o23 = insn.operands.get(cur + 1).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "gather4_const_offsets missing offsets23")
                    })?;
                    cur += 2;
                    Some((o01, o23))
                } else {
                    None
                };
                let s_tex = insn
                    .operands
                    .get(cur)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "gather4 missing tex"))?;
                cur += 1;
                let s_samp = insn
                    .operands
                    .get(cur)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "gather4 missing sampler"))?;
                cur += 1;
                let s_ref_opt = if is_cmp {
                    Some(insn.operands.get(cur).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "gather4_c missing refVal")
                    })?)
                } else {
                    None
                };
                if is_sparse {
                    self.b.cap(CAP_SPARSE_RESIDENCY);
                }
                let (img_val, _t_img, t_sampled_opt, decl, tex_non_uniform) =
                    self.resolve_tex_srv_for_op(s_tex)?;
                let t_sampled_img = t_sampled_opt.ok_or_else(|| {
                    let t_key =
                        Self::resolve_res_key(self.decls.is_sm51, &self.decls.srv_id_space, s_tex);
                    AlError::parse(
                        "shader::dxbc",
                        format!("cannot gather from Buffer t{} (space {})", t_key.1, t_key.0),
                    )
                })?;
                let (samp_val, samp_non_uniform) = self.resolve_sampler_for_op(s_samp)?;
                let coord_comps = decl.dim.sample_coord_comps();
                let coord_mask = (1u8 << coord_comps) - 1;
                let coord_c = self.eval_src_masked(s_coord, RegValKind::F32, coord_mask)?;
                let uv = self.build_float_coord(coord_comps, coord_c);
                let sampled_img = self.emit(OP_SAMPLED_IMAGE, t_sampled_img, &[img_val, samp_val]);
                if tex_non_uniform || samp_non_uniform {
                    self.b.dec(sampled_img, DEC_NON_UNIFORM, &[]);
                }
                let (img_op_mask, img_op_arg) = if let Some((o01, o23)) = off4_ops {
                    self.b.cap(CAP_IMAGE_GATHER_EXTENDED);
                    let p01 = o01.imm32;
                    let p23 = o23.imm32;
                    let v0 = self.const_ivec_global(2, [p01[0] as i32, p01[1] as i32, 0]);
                    let v1 = self.const_ivec_global(2, [p01[2] as i32, p01[3] as i32, 0]);
                    let v2 = self.const_ivec_global(2, [p23[0] as i32, p23[1] as i32, 0]);
                    let v3 = self.const_ivec_global(2, [p23[2] as i32, p23[3] as i32, 0]);
                    let c4 = self.const_u32(4);
                    let arr_ty = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_TYPE_ARRAY,
                        &[arr_ty, self.t_v2i32, c4],
                    );
                    let arr_id = self.b.alloc();
                    SpvBuilder::push_inst(
                        &mut self.b.types_globals,
                        OP_CONSTANT_COMPOSITE,
                        &[arr_ty, arr_id, v0, v1, v2, v3],
                    );
                    (IMAGE_OPERAND_CONST_OFFSETS, Some(arr_id))
                } else if let Some(s_off) = s_po {
                    self.b.cap(CAP_IMAGE_GATHER_EXTENDED);
                    let off_c = self.eval_src_masked(s_off, RegValKind::S32, 0x3)?;
                    let off_v2 =
                        self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v2i32, &[off_c[0], off_c[1]]);
                    (IMAGE_OPERAND_OFFSET, Some(off_v2))
                } else if let Some(const_off) =
                    self.decode_sample_const_offset(&insn.raw_words, decl.dim)
                {
                    (IMAGE_OPERAND_CONST_OFFSET, Some(const_off))
                } else {
                    (0, None)
                };
                let (out_comp_ty, out_vec4_ty, out_kind) = if is_cmp {
                    (self.t_f32, self.t_v4f32, RegValKind::F32)
                } else {
                    let (ct, vt) = self.ret_vec4_ty(decl.ret);
                    (ct, vt, decl.ret.reg_val_kind())
                };
                let gathered = if is_sparse {
                    let st = self.sparse_struct_type(out_vec4_ty);
                    let sp_res = if let Some(s_ref) = s_ref_opt {
                        let dref = self.eval_src_masked(s_ref, RegValKind::F32, 0x1)?[0];
                        if let Some(off_arg) = img_op_arg {
                            self.emit(
                                OP_IMAGE_SPARSE_DREF_GATHER,
                                st,
                                &[sampled_img, uv, dref, img_op_mask, off_arg],
                            )
                        } else {
                            self.emit(OP_IMAGE_SPARSE_DREF_GATHER, st, &[sampled_img, uv, dref])
                        }
                    } else {
                        let comp = u32::from(s_tex.swizzle[0] & 3);
                        let comp_id = self.const_u32(comp);
                        if let Some(off_arg) = img_op_arg {
                            self.emit(
                                OP_IMAGE_SPARSE_GATHER,
                                st,
                                &[sampled_img, uv, comp_id, img_op_mask, off_arg],
                            )
                        } else {
                            self.emit(OP_IMAGE_SPARSE_GATHER, st, &[sampled_img, uv, comp_id])
                        }
                    };
                    if let Some(ds) = dst_status {
                        let status_code = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[sp_res, 0]);
                        let c0 = self.const_u32(0);
                        self.write_dst(ds, [status_code, c0, c0, c0], RegValKind::U32Raw, false)?;
                    }
                    self.emit(OP_COMPOSITE_EXTRACT, out_vec4_ty, &[sp_res, 1])
                } else if let Some(s_ref) = s_ref_opt {
                    let dref = self.eval_src_masked(s_ref, RegValKind::F32, 0x1)?[0];
                    if let Some(off_arg) = img_op_arg {
                        self.emit(
                            OP_IMAGE_DREF_GATHER,
                            out_vec4_ty,
                            &[sampled_img, uv, dref, img_op_mask, off_arg],
                        )
                    } else {
                        self.emit(OP_IMAGE_DREF_GATHER, out_vec4_ty, &[sampled_img, uv, dref])
                    }
                } else {
                    let comp = u32::from(s_tex.swizzle[0] & 3);
                    let comp_id = self.const_u32(comp);
                    if let Some(off_arg) = img_op_arg {
                        self.emit(
                            OP_IMAGE_GATHER,
                            out_vec4_ty,
                            &[sampled_img, uv, comp_id, img_op_mask, off_arg],
                        )
                    } else {
                        self.emit(OP_IMAGE_GATHER, out_vec4_ty, &[sampled_img, uv, comp_id])
                    }
                };
                let mask = dst_mask(dst);
                let mut lanes = [self.const_u32(0); 4];
                for (lane, out_l) in lanes.iter_mut().enumerate() {
                    if (mask & (1 << lane)) != 0 {
                        *out_l =
                            self.emit(OP_COMPOSITE_EXTRACT, out_comp_ty, &[gathered, lane as u32]);
                    }
                }
                self.write_dst(dst, lanes, out_kind, sat)?;
            }

            Sm5Opcode::Ld => {
                // ld dst, srcAddress, t#
                let (dst, s_coord, s_tex) = ops3(insn)?;
                let (img_val, _t_img, _, decl, _) = self.resolve_tex_srv_for_op(s_tex)?;
                let coord_mask = int_coord_mask(decl.dim)
                    | if decl.dim != Sm5ResDim::Buffer {
                        0x8
                    } else {
                        0
                    };
                let coord_c = self.eval_src_masked(s_coord, RegValKind::S32, coord_mask)?;
                let coord = self.build_int_coord(decl.dim, coord_c);
                let const_off = self.decode_sample_const_offset(&insn.raw_words, decl.dim);
                let (ret_comp_ty, ret_vec4_ty) = self.ret_vec4_ty(decl.ret);
                let texel = if decl.dim == Sm5ResDim::Buffer {
                    self.emit(OP_IMAGE_FETCH, ret_vec4_ty, &[img_val, coord])
                } else if let Some(off_id) = const_off {
                    self.emit(
                        OP_IMAGE_FETCH,
                        ret_vec4_ty,
                        &[
                            img_val,
                            coord,
                            IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET,
                            coord_c[3],
                            off_id,
                        ],
                    )
                } else {
                    self.emit(
                        OP_IMAGE_FETCH,
                        ret_vec4_ty,
                        &[img_val, coord, IMAGE_OPERAND_LOD, coord_c[3]],
                    )
                };
                let swizzled =
                    self.extract_swizzled_masked(ret_comp_ty, texel, s_tex, dst_mask(dst));
                self.write_dst(dst, swizzled, decl.ret.reg_val_kind(), sat)?;
            }

            Sm5Opcode::LdUavTyped => {
                // ld_uav_typed dst, srcAddress, u#
                let (dst, s_coord, s_uav) = ops3(insn)?;
                let (img_val, _t_img, decl, _) = self.resolve_uav_img_for_op(s_uav)?;
                let coord_c =
                    self.eval_src_masked(s_coord, RegValKind::S32, int_coord_mask(decl.dim))?;
                let coord = self.build_int_coord(decl.dim, coord_c);
                let (ret_comp_ty, ret_vec4_ty) = self.ret_vec4_ty(decl.ret);
                let texel = self.emit(OP_IMAGE_READ, ret_vec4_ty, &[img_val, coord]);
                let swizzled =
                    self.extract_swizzled_masked(ret_comp_ty, texel, s_uav, dst_mask(dst));
                self.write_dst(dst, swizzled, decl.ret.reg_val_kind(), sat)?;
            }

            Sm5Opcode::StoreUavTyped => {
                // store_uav_typed u#[.mask], dstAddress, src0
                let (dst, s_coord, s_src) = ops3(insn)?;
                let (img_val, _t_img, decl, _) = self.resolve_uav_img_for_op(dst)?;
                let coord_c =
                    self.eval_src_masked(s_coord, RegValKind::S32, int_coord_mask(decl.dim))?;
                let coord = self.build_int_coord(decl.dim, coord_c);
                let src_c = self.eval_src_masked(s_src, decl.ret.reg_val_kind(), 0xF)?;
                let (_, ret_vec4_ty) = self.ret_vec4_ty(decl.ret);
                let texel = self.emit(OP_COMPOSITE_CONSTRUCT, ret_vec4_ty, &src_c);
                self.emit_void(OP_IMAGE_WRITE, &[img_val, coord, texel]);
            }

            Sm5Opcode::LdStructured => {
                // ld_structured dst, addr, byte_offset, t#/u#/g#
                let (dst, s_addr, s_off, s_res) = ops4(insn)?;
                let addr_lane = self.eval_src_lanes(s_addr, 0x1)?[0];
                let off_lane = self.eval_src_lanes(s_off, 0x1)?[0];
                let (is_wg, var_id, arr_idx_opt, stride_elems, stride_bytes, is_vec4) = match s_res
                    .reg_type
                {
                    Sm5RegType::Resource => {
                        let b = self.resolve_struct_srv_info(s_res)?;
                        (
                            false,
                            b.var_id,
                            b.arr_idx,
                            b.stride_words,
                            b.stride_bytes,
                            b.is_vec4,
                        )
                    }
                    Sm5RegType::UnorderedAccessView => {
                        let b = self.resolve_uav_buf_info(s_res)?;
                        (
                            false,
                            b.var_id,
                            b.arr_idx,
                            b.stride_words,
                            b.stride_bytes,
                            false,
                        )
                    }
                    Sm5RegType::ThreadGroupSharedMemory => {
                        let slot = s_res.indices.first().copied().unwrap_or(0);
                        if let Some(&(v64, sw)) = self.tgsm_u64_vars.get(&slot) {
                            let elem_base =
                                addr_lane.const_bits.map(|addr_c| addr_c.wrapping_mul(sw));
                            let const_word_off = off_lane.const_bits.map(|b| b >> 2);
                            let base_word = match (elem_base, const_word_off) {
                                (Some(eb), Some(wo)) => Some(eb.wrapping_add(wo)),
                                _ => None,
                            };
                            let base_word_id = if let Some(bw) = base_word {
                                self.const_u32(bw)
                            } else {
                                let addr =
                                    self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                                let eb_id = if sw == 1 {
                                    addr
                                } else {
                                    let cs = self.const_u32(sw);
                                    self.emit(OP_I_MUL, self.t_u32, &[addr, cs])
                                };
                                let byte_off =
                                    self.eval_src_masked(s_off, RegValKind::U32Raw, 0x1)?[0];
                                let c2 = self.const_u32(2);
                                let wo =
                                    self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_off, c2]);
                                self.emit(OP_I_ADD, self.t_u32, &[eb_id, wo])
                            };
                            let mut out = [0u32; 4];
                            for (lane, dst_lane) in out.iter_mut().enumerate() {
                                if (dst.write_mask & (1 << lane)) == 0 {
                                    continue;
                                }
                                let src_comp = if s_res.num_components <= 1 {
                                    0usize
                                } else {
                                    usize::from(s_res.swizzle[lane] & 3)
                                };
                                let idx = if src_comp == 0 {
                                    base_word_id
                                } else {
                                    let ck = self.const_u32(src_comp as u32);
                                    self.emit(OP_I_ADD, self.t_u32, &[base_word_id, ck])
                                };
                                *dst_lane = self.load_tgsm_u64_word(v64, idx);
                            }
                            self.write_dst(dst, out, RegValKind::U32Raw, false)?;
                            return Ok(());
                        }
                        let &(v, sw) = self.tgsm_vars.get(&slot).ok_or_else(|| {
                            AlError::parse("shader::dxbc", format!("undeclared TGSM g{slot}"))
                        })?;
                        let sb = self
                            .decls
                            .tgsm_decls
                            .get(&slot)
                            .map_or(sw.saturating_mul(4), |&(s, _)| s);
                        (true, v, None, sw, sb, false)
                    }
                    other => {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("unsupported ld_structured source {other:?}"),
                        ));
                    }
                };
                let c0 = self.const_u32(0);
                if is_vec4 {
                    let const_byte_off = off_lane
                        .const_bits
                        .expect("vec4 structured SRV requires constant byte offset");
                    let vec4_off = const_byte_off >> 4;
                    let base_lane = (const_byte_off >> 2) & 3;
                    let idx = if let Some(addr_c) = addr_lane.const_bits {
                        self.const_u32(addr_c.wrapping_mul(stride_elems).wrapping_add(vec4_off))
                    } else {
                        let addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                        let elem_base = if stride_elems == 1 {
                            addr
                        } else {
                            let c_stride = self.const_u32(stride_elems);
                            self.emit(OP_I_MUL, self.t_u32, &[addr, c_stride])
                        };
                        if vec4_off == 0 {
                            elem_base
                        } else {
                            let c_vo = self.const_u32(vec4_off);
                            self.emit(OP_I_ADD, self.t_u32, &[elem_base, c_vo])
                        }
                    };
                    let ptr_v4 = self.ptr_type(SC_STORAGE_BUFFER, self.t_v4u32);
                    let ptr = self.emit(OP_ACCESS_CHAIN, ptr_v4, &[var_id, c0, idx]);
                    let vec4_val = self.load(self.t_v4u32, ptr);
                    let mut extracted = [0u32; 4];
                    let mut out = [0u32; 4];
                    for (lane, dst_lane) in out.iter_mut().enumerate() {
                        if (dst.write_mask & (1 << lane)) == 0 {
                            continue;
                        }
                        let src_comp = if s_res.num_components <= 1 {
                            0usize
                        } else {
                            usize::from(s_res.swizzle[lane] & 3)
                        };
                        let vec_lane = (base_lane as usize) + src_comp;
                        if extracted[vec_lane] == 0 {
                            extracted[vec_lane] = self.emit(
                                OP_COMPOSITE_EXTRACT,
                                self.t_u32,
                                &[vec4_val, vec_lane as u32],
                            );
                        }
                        *dst_lane = extracted[vec_lane];
                    }
                    self.write_dst(dst, out, RegValKind::U32Raw, false)?;
                } else {
                    let (base_word, base_word_id) = self.emit_buf_word_idx(
                        addr_lane,
                        s_addr,
                        off_lane,
                        s_off,
                        stride_elems,
                        stride_bytes,
                    )?;
                    let ptr_u32 = self.ptr_type(
                        if is_wg {
                            SC_WORKGROUP
                        } else {
                            SC_STORAGE_BUFFER
                        },
                        self.t_u32,
                    );

                    let mut loaded = [0u32; 4];
                    let mut out = [0u32; 4];
                    for (lane, dst_lane) in out.iter_mut().enumerate() {
                        if (dst.write_mask & (1 << lane)) == 0 {
                            continue;
                        }
                        let src_comp = if s_res.num_components <= 1 {
                            0usize
                        } else {
                            usize::from(s_res.swizzle[lane] & 3)
                        };
                        if loaded[src_comp] == 0 {
                            let idx = if let Some(bw) = base_word {
                                self.const_u32(bw.wrapping_add(src_comp as u32))
                            } else if src_comp == 0 {
                                base_word_id
                            } else {
                                let ck = self.const_u32(src_comp as u32);
                                self.emit(OP_I_ADD, self.t_u32, &[base_word_id, ck])
                            };
                            let ptr = if is_wg {
                                self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, idx])
                            } else if let Some((ai, is_dyn)) = arr_idx_opt {
                                let p = self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, ai, c0, idx]);
                                if is_dyn {
                                    self.b.dec(p, DEC_NON_UNIFORM, &[]);
                                }
                                p
                            } else {
                                self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, c0, idx])
                            };
                            loaded[src_comp] = self.load(self.t_u32, ptr);
                        }
                        *dst_lane = loaded[src_comp];
                    }
                    self.write_dst(dst, out, RegValKind::U32Raw, false)?;
                }
            }

            Sm5Opcode::StoreStructured => {
                // store_structured u#/g#[.mask], addr, byte_offset, src
                let (dst, s_addr, s_off, s_src) = ops4(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let addr_lane = self.eval_src_lanes(s_addr, 0x1)?[0];
                let off_lane = self.eval_src_lanes(s_off, 0x1)?[0];
                let src_vals = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let (is_wg, var_id, arr_idx_opt, stride_words, stride_bytes) = match dst.reg_type {
                    Sm5RegType::UnorderedAccessView => {
                        let b = self.resolve_uav_buf_info(dst)?;
                        (false, b.var_id, b.arr_idx, b.stride_words, b.stride_bytes)
                    }
                    Sm5RegType::ThreadGroupSharedMemory => {
                        let slot = dst.indices.first().copied().unwrap_or(0);
                        if let Some(&(v64, sw)) = self.tgsm_u64_vars.get(&slot) {
                            let elem_base =
                                addr_lane.const_bits.map(|addr_c| addr_c.wrapping_mul(sw));
                            let const_word_off = off_lane.const_bits.map(|b| b >> 2);
                            let base_word_id = match (elem_base, const_word_off) {
                                (Some(eb), Some(wo)) => self.const_u32(eb.wrapping_add(wo)),
                                _ => {
                                    let addr =
                                        self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                                    let eb_id = if sw == 1 {
                                        addr
                                    } else {
                                        let cs = self.const_u32(sw);
                                        self.emit(OP_I_MUL, self.t_u32, &[addr, cs])
                                    };
                                    let byte_off =
                                        self.eval_src_masked(s_off, RegValKind::U32Raw, 0x1)?[0];
                                    let c2 = self.const_u32(2);
                                    let wo = self.emit(
                                        OP_SHIFT_RIGHT_LOGICAL,
                                        self.t_u32,
                                        &[byte_off, c2],
                                    );
                                    self.emit(OP_I_ADD, self.t_u32, &[eb_id, wo])
                                }
                            };
                            if mask == 0x3 {
                                let c1 = self.const_u32(1);
                                let e64 = self.emit(
                                    OP_SHIFT_RIGHT_LOGICAL,
                                    self.t_u32,
                                    &[base_word_id, c1],
                                );
                                let t_u64 = self.ensure_u64_type();
                                let ptr_u64 = self.ptr_type(SC_WORKGROUP, t_u64);
                                let p64 = self.emit(OP_ACCESS_CHAIN, ptr_u64, &[v64, e64]);
                                let val64 = self.pack_u64(src_vals[0], src_vals[1]);
                                self.emit_void(OP_STORE, &[p64, val64]);
                            } else {
                                for (i, &src_word) in src_vals.iter().enumerate() {
                                    if (mask & (1 << i)) == 0 {
                                        continue;
                                    }
                                    let idx = if i == 0 {
                                        base_word_id
                                    } else {
                                        let ck = self.const_u32(i as u32);
                                        self.emit(OP_I_ADD, self.t_u32, &[base_word_id, ck])
                                    };
                                    self.store_tgsm_u64_word(v64, idx, src_word);
                                }
                            }
                            return Ok(());
                        }
                        let &(v, sw) = self.tgsm_vars.get(&slot).ok_or_else(|| {
                            AlError::parse("shader::dxbc", format!("undeclared TGSM g{slot}"))
                        })?;
                        let sb = self
                            .decls
                            .tgsm_decls
                            .get(&slot)
                            .map_or(sw.saturating_mul(4), |&(s, _)| s);
                        (true, v, None, sw, sb)
                    }
                    other => {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("unsupported store_structured dst {other:?}"),
                        ));
                    }
                };
                let c0 = self.const_u32(0);
                let (base_word, base_word_id) = self.emit_buf_word_idx(
                    addr_lane,
                    s_addr,
                    off_lane,
                    s_off,
                    stride_words,
                    stride_bytes,
                )?;
                let ptr_u32 = self.ptr_type(
                    if is_wg {
                        SC_WORKGROUP
                    } else {
                        SC_STORAGE_BUFFER
                    },
                    self.t_u32,
                );

                for (i, &src_word) in src_vals.iter().enumerate() {
                    if (mask & (1 << i)) == 0 {
                        continue;
                    }
                    let idx = if let Some(bw) = base_word {
                        self.const_u32(bw.wrapping_add(i as u32))
                    } else if i == 0 {
                        base_word_id
                    } else {
                        let ck = self.const_u32(i as u32);
                        self.emit(OP_I_ADD, self.t_u32, &[base_word_id, ck])
                    };
                    let ptr = if is_wg {
                        self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, idx])
                    } else if let Some((ai, is_dyn)) = arr_idx_opt {
                        let p = self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, ai, c0, idx]);
                        if is_dyn {
                            self.b.dec(p, DEC_NON_UNIFORM, &[]);
                        }
                        p
                    } else {
                        self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, c0, idx])
                    };
                    self.emit_void(OP_STORE, &[ptr, src_word]);
                }
            }

            Sm5Opcode::LdMs => {
                // ld_ms dst, srcAddress, t#, srcSampleIndex
                let (dst, s_coord, s_tex, s_sample) = ops4(insn)?;
                let (img_val, _t_img, _, decl, _) = self.resolve_tex_srv_for_op(s_tex)?;
                let coord_c =
                    self.eval_src_masked(s_coord, RegValKind::S32, int_coord_mask(decl.dim))?;
                let coord = self.build_int_coord(decl.dim, coord_c);
                let sample_idx = self.eval_src_masked(s_sample, RegValKind::S32, 0x1)?[0];
                let const_off = self.decode_sample_const_offset(&insn.raw_words, decl.dim);
                let (ret_comp_ty, ret_vec4_ty) = self.ret_vec4_ty(decl.ret);
                let texel = if let Some(off_id) = const_off {
                    self.emit(
                        OP_IMAGE_FETCH,
                        ret_vec4_ty,
                        &[
                            img_val,
                            coord,
                            IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_SAMPLE,
                            off_id,
                            sample_idx,
                        ],
                    )
                } else {
                    self.emit(
                        OP_IMAGE_FETCH,
                        ret_vec4_ty,
                        &[img_val, coord, IMAGE_OPERAND_SAMPLE, sample_idx],
                    )
                };
                let swizzled =
                    self.extract_swizzled_masked(ret_comp_ty, texel, s_tex, dst_mask(dst));
                self.write_dst(dst, swizzled, decl.ret.reg_val_kind(), sat)?;
            }

            Sm5Opcode::Gather4
            | Sm5Opcode::Gather4C
            | Sm5Opcode::Gather4Po
            | Sm5Opcode::Gather4PoC => {
                // gather4[_c] dst, coord, t#.comp, s# [, refVal]
                // gather4_po[_c] dst, coord, offset, t#.comp, s# [, refVal]
                let has_po = matches!(insn.opcode, Sm5Opcode::Gather4Po | Sm5Opcode::Gather4PoC);
                let is_cmp = matches!(insn.opcode, Sm5Opcode::Gather4C | Sm5Opcode::Gather4PoC);
                let dst = insn
                    .operands
                    .first()
                    .ok_or_else(|| AlError::parse("shader::dxbc", "gather4 missing dst"))?;
                let s_coord = insn
                    .operands
                    .get(1)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "gather4 missing coord"))?;
                let (s_offset_opt, s_tex, s_samp, s_ref_opt) =
                    if has_po {
                        let s_off = insn.operands.get(2).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "gather4_po missing offset")
                        })?;
                        let s_t = insn.operands.get(3).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "gather4_po missing tex")
                        })?;
                        let s_s = insn.operands.get(4).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "gather4_po missing sampler")
                        })?;
                        let s_r = is_cmp.then(|| insn.operands.get(5)).flatten();
                        (Some(s_off), s_t, s_s, s_r)
                    } else {
                        let s_t = insn
                            .operands
                            .get(2)
                            .ok_or_else(|| AlError::parse("shader::dxbc", "gather4 missing tex"))?;
                        let s_s = insn.operands.get(3).ok_or_else(|| {
                            AlError::parse("shader::dxbc", "gather4 missing sampler")
                        })?;
                        let s_r = is_cmp.then(|| insn.operands.get(4)).flatten();
                        (None, s_t, s_s, s_r)
                    };
                if is_cmp && s_ref_opt.is_none() {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        "gather4_c missing reference value operand",
                    ));
                }
                let (img_val, _t_img, t_sampled_opt, decl, tex_non_uniform) =
                    self.resolve_tex_srv_for_op(s_tex)?;
                let t_sampled_img = t_sampled_opt.ok_or_else(|| {
                    let t_key =
                        Self::resolve_res_key(self.decls.is_sm51, &self.decls.srv_id_space, s_tex);
                    AlError::parse(
                        "shader::dxbc",
                        format!("cannot gather from Buffer t{} (space {})", t_key.1, t_key.0),
                    )
                })?;
                let (samp_val, samp_non_uniform) = self.resolve_sampler_for_op(s_samp)?;
                let coord_comps = decl.dim.sample_coord_comps();
                let coord_mask = (1u8 << coord_comps) - 1;
                let coord_c = self.eval_src_masked(s_coord, RegValKind::F32, coord_mask)?;
                let uv = self.build_float_coord(coord_comps, coord_c);
                let sampled_img = self.emit(OP_SAMPLED_IMAGE, t_sampled_img, &[img_val, samp_val]);
                if tex_non_uniform || samp_non_uniform {
                    self.b.dec(sampled_img, DEC_NON_UNIFORM, &[]);
                }

                let (img_op_mask, img_op_arg) = if let Some(s_off) = s_offset_opt {
                    self.b.cap(CAP_IMAGE_GATHER_EXTENDED);
                    let off_c = self.eval_src_masked(s_off, RegValKind::S32, 0x3)?;
                    let off_v2 =
                        self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v2i32, &[off_c[0], off_c[1]]);
                    (IMAGE_OPERAND_OFFSET, Some(off_v2))
                } else if let Some(const_off) =
                    self.decode_sample_const_offset(&insn.raw_words, decl.dim)
                {
                    (IMAGE_OPERAND_CONST_OFFSET, Some(const_off))
                } else {
                    (0, None)
                };

                let (out_comp_ty, out_vec4_ty, out_kind) = if is_cmp {
                    (self.t_f32, self.t_v4f32, RegValKind::F32)
                } else {
                    let (ct, vt) = self.ret_vec4_ty(decl.ret);
                    (ct, vt, decl.ret.reg_val_kind())
                };
                let gathered = if let Some(s_ref) = s_ref_opt {
                    let dref = self.eval_src_masked(s_ref, RegValKind::F32, 0x1)?[0];
                    if let Some(off_arg) = img_op_arg {
                        self.emit(
                            OP_IMAGE_DREF_GATHER,
                            out_vec4_ty,
                            &[sampled_img, uv, dref, img_op_mask, off_arg],
                        )
                    } else {
                        self.emit(OP_IMAGE_DREF_GATHER, out_vec4_ty, &[sampled_img, uv, dref])
                    }
                } else {
                    let comp_idx = u32::from(s_tex.swizzle[0] & 3);
                    let comp_id = self.const_u32(comp_idx);
                    if let Some(off_arg) = img_op_arg {
                        self.emit(
                            OP_IMAGE_GATHER,
                            out_vec4_ty,
                            &[sampled_img, uv, comp_id, img_op_mask, off_arg],
                        )
                    } else {
                        self.emit(OP_IMAGE_GATHER, out_vec4_ty, &[sampled_img, uv, comp_id])
                    }
                };
                let mask = dst_mask(dst);
                let mut lanes = [0u32; 4];
                for (lane, lane_dst) in lanes.iter_mut().enumerate() {
                    if (mask & (1 << lane)) != 0 {
                        *lane_dst =
                            self.emit(OP_COMPOSITE_EXTRACT, out_comp_ty, &[gathered, lane as u32]);
                    }
                }
                self.write_dst(dst, lanes, out_kind, sat)?;
            }

            Sm5Opcode::SamplePos => {
                // samplepos dst, (t# | rasterizer), srcSampleIndex -> (x, y, 0, 0) in [-0.5, 0.5]
                let (dst, s_target, s_sample) = ops3(insn)?;
                let sample_count_u = if s_target.reg_type == Sm5RegType::Rasterizer {
                    self.get_or_alloc_rt_sample_count_spec_const()
                } else {
                    self.b.cap(CAP_IMAGE_QUERY);
                    let (img_val, _t_img, _, decl, _) = self.resolve_tex_srv_for_op(s_target)?;
                    if !matches!(decl.dim, Sm5ResDim::Tex2DMS | Sm5ResDim::Tex2DMSArray) {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!(
                                "samplepos requires Texture2DMS/Texture2DMSArray or rasterizer, got {:?}",
                                decl.dim
                            ),
                        ));
                    }
                    self.emit(OP_IMAGE_QUERY_SAMPLES, self.t_u32, &[img_val])
                };
                let sample_idx_u = self.eval_src_masked(s_sample, RegValKind::U32Raw, 0x1)?[0];
                let (px, py) = self.emit_standard_msaa_sample_pos(sample_count_u, sample_idx_u);
                let f0 = self.const_f32_as_f32(0.0);
                let raw = [px, py, f0, f0];
                let mask = dst_mask(dst);
                let mut out = [f0; 4];
                for (lane, out_lane) in out.iter_mut().enumerate() {
                    if (mask & (1 << lane)) != 0 {
                        let sc = if s_target.num_components <= 1 {
                            0
                        } else {
                            usize::from(s_target.swizzle[lane] & 3)
                        };
                        *out_lane = raw[sc];
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, sat)?;
            }

            Sm5Opcode::SampleInfo => {
                // sampleinfo[_uint] dst, (t# | rasterizer) -> (sample_count, ...)
                let (dst, s_target) = ops2(insn)?;
                let ret_uint = ((insn.raw_words.first().copied().unwrap_or(0) >> 11) & 0x3) == 1;
                let sample_count_u = if s_target.reg_type == Sm5RegType::Rasterizer {
                    self.get_or_alloc_rt_sample_count_spec_const()
                } else {
                    self.b.cap(CAP_IMAGE_QUERY);
                    let (img_val, _t_img, _, decl, _) = self.resolve_tex_srv_for_op(s_target)?;
                    if !matches!(decl.dim, Sm5ResDim::Tex2DMS | Sm5ResDim::Tex2DMSArray) {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!(
                                "sampleinfo requires Texture2DMS/Texture2DMSArray or rasterizer, got {:?}",
                                decl.dim
                            ),
                        ));
                    }
                    self.emit(OP_IMAGE_QUERY_SAMPLES, self.t_u32, &[img_val])
                };
                if ret_uint {
                    self.write_dst(
                        dst,
                        [
                            sample_count_u,
                            sample_count_u,
                            sample_count_u,
                            sample_count_u,
                        ],
                        RegValKind::U32Raw,
                        false,
                    )?;
                } else {
                    let sc_f = self.emit(OP_CONVERT_U_TO_F, self.t_f32, &[sample_count_u]);
                    self.write_dst(dst, [sc_f, sc_f, sc_f, sc_f], RegValKind::F32, sat)?;
                }
            }

            Sm5Opcode::Lod => {
                // lod dst, coord, t#, s# -> (clamped, unclamped, 0, 0)
                let (dst, s_coord, s_tex, s_samp) = ops4(insn)?;
                self.b.cap(CAP_IMAGE_QUERY);
                let (img_val, _t_img, t_sampled_opt, decl, tex_non_uniform) =
                    self.resolve_tex_srv_for_op(s_tex)?;
                let t_sampled_img = t_sampled_opt.ok_or_else(|| {
                    let t_key =
                        Self::resolve_res_key(self.decls.is_sm51, &self.decls.srv_id_space, s_tex);
                    AlError::parse(
                        "shader::dxbc",
                        format!(
                            "cannot query lod on Buffer t{} (space {})",
                            t_key.1, t_key.0
                        ),
                    )
                })?;
                let (samp_val, samp_non_uniform) = self.resolve_sampler_for_op(s_samp)?;
                // Per SPIR-V spec, OpImageQueryLod coordinates exclude any array layer component.
                let coord_comps = decl.dim.grad_comps();
                let coord_mask = (1u8 << coord_comps) - 1;
                let coord_c = self.eval_src_masked(s_coord, RegValKind::F32, coord_mask)?;
                let uv = self.build_float_coord(coord_comps, coord_c);
                let sampled_img = self.emit(OP_SAMPLED_IMAGE, t_sampled_img, &[img_val, samp_val]);
                if tex_non_uniform || samp_non_uniform {
                    self.b.dec(sampled_img, DEC_NON_UNIFORM, &[]);
                }
                let q = self.emit(OP_IMAGE_QUERY_LOD, self.t_v2f32, &[sampled_img, uv]);
                let f0 = self.const_f32_as_f32(0.0);
                let q0 = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[q, 0]);
                let q1 = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[q, 1]);
                let raw = [q0, q1, f0, f0];
                let mask = dst_mask(dst);
                let mut out = [f0; 4];
                for (lane, out_lane) in out.iter_mut().enumerate() {
                    if (mask & (1 << lane)) != 0 {
                        let sc = if s_tex.num_components <= 1 {
                            0
                        } else {
                            usize::from(s_tex.swizzle[lane] & 3)
                        };
                        *out_lane = raw[sc];
                    }
                }
                self.write_dst(dst, out, RegValKind::F32, sat)?;
            }

            Sm5Opcode::Resinfo => {
                // resinfo[_uint|_rcpfloat] dst, srcMipLevel, t#/u#
                let (dst, s_mip, s_res) = ops3(insn)?;
                self.b.cap(CAP_IMAGE_QUERY);
                let ret_mode = (insn.raw_words.first().copied().unwrap_or(0) >> 11) & 0x3;
                let (img_val, decl, is_uav) = match s_res.reg_type {
                    Sm5RegType::Resource => {
                        let (img, _, _, d, _) = self.resolve_tex_srv_for_op(s_res)?;
                        (img, d, false)
                    }
                    Sm5RegType::UnorderedAccessView => {
                        let (img, _, d, _) = self.resolve_uav_img_for_op(s_res)?;
                        (img, d, true)
                    }
                    other => {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("unsupported resinfo resource operand {other:?}"),
                        ));
                    }
                };
                let i0 = self.const_i32_global(0);
                let i1 = self.const_i32_global(1);
                let (w, h, d_or_arr, mips_or_samples) = match decl.dim {
                    Sm5ResDim::Buffer => {
                        let sz = self.emit(OP_IMAGE_QUERY_SIZE, self.t_i32, &[img_val]);
                        (sz, i0, i0, i0)
                    }
                    Sm5ResDim::Tex2DMS => {
                        let sz = self.emit(OP_IMAGE_QUERY_SIZE, self.t_v2i32, &[img_val]);
                        let sx = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 0]);
                        let sy = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 1]);
                        let samples = self.emit(OP_IMAGE_QUERY_SAMPLES, self.t_i32, &[img_val]);
                        (sx, sy, i0, samples)
                    }
                    Sm5ResDim::Tex2DMSArray => {
                        let sz = self.emit(OP_IMAGE_QUERY_SIZE, self.t_v3i32, &[img_val]);
                        let sx = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 0]);
                        let sy = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 1]);
                        let sarr = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 2]);
                        let samples = self.emit(OP_IMAGE_QUERY_SAMPLES, self.t_i32, &[img_val]);
                        (sx, sy, sarr, samples)
                    }
                    _ => {
                        let (sz_ty, dim_comps) = match decl.dim {
                            Sm5ResDim::Tex1D => (self.t_i32, 1),
                            Sm5ResDim::Tex1DArray | Sm5ResDim::Tex2D | Sm5ResDim::TexCube => {
                                (self.t_v2i32, 2)
                            }
                            _ => (self.t_v3i32, 3),
                        };
                        let (sz, levels) = if is_uav {
                            (self.emit(OP_IMAGE_QUERY_SIZE, sz_ty, &[img_val]), i1)
                        } else {
                            let mip = self.eval_src_masked(s_mip, RegValKind::S32, 0x1)?[0];
                            let s = self.emit(OP_IMAGE_QUERY_SIZE_LOD, sz_ty, &[img_val, mip]);
                            let lv = self.emit(OP_IMAGE_QUERY_LEVELS, self.t_i32, &[img_val]);
                            (s, lv)
                        };
                        if dim_comps == 1 {
                            (sz, i0, i0, levels)
                        } else if dim_comps == 2 {
                            let sx = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 0]);
                            let sy = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 1]);
                            (sx, sy, i0, levels)
                        } else {
                            let sx = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 0]);
                            let sy = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 1]);
                            let sza = self.emit(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, 2]);
                            (sx, sy, sza, levels)
                        }
                    }
                };
                let raw_i = [w, h, d_or_arr, mips_or_samples];
                let mask = dst_mask(dst);
                let mut out = [0u32; 4];
                let out_kind = match ret_mode {
                    2 => RegValKind::U32Raw,
                    _ => RegValKind::F32,
                };
                let f0 = self.const_f32_as_f32(0.0);
                let f1 = self.const_f32_as_f32(1.0);
                for (lane, out_lane) in out.iter_mut().enumerate() {
                    if (mask & (1 << lane)) == 0 {
                        continue;
                    }
                    let sc = if s_res.num_components <= 1 {
                        0
                    } else {
                        usize::from(s_res.swizzle[lane] & 3)
                    };
                    *out_lane = match ret_mode {
                        2 => self.bitcast(self.t_u32, raw_i[sc]),
                        1 => {
                            let fv = self.emit(OP_CONVERT_S_TO_F, self.t_f32, &[raw_i[sc]]);
                            let is_z = self.emit(OP_F_ORD_EQUAL, self.t_bool, &[fv, f0]);
                            let safe_d = self.emit(OP_SELECT, self.t_f32, &[is_z, f1, fv]);
                            let rcp = self.emit(OP_F_DIV, self.t_f32, &[f1, safe_d]);
                            self.emit(OP_SELECT, self.t_f32, &[is_z, f0, rcp])
                        }
                        _ => self.emit(OP_CONVERT_S_TO_F, self.t_f32, &[raw_i[sc]]),
                    };
                }
                self.write_dst(dst, out, out_kind, sat)?;
            }

            Sm5Opcode::Bufinfo => {
                // bufinfo dst, t#/u# -> element count (or byte size for raw buffers)
                let (dst, s_res) = ops2(insn)?;
                let (block_ptr, stride_elems, stride_bytes, is_raw) = match s_res.reg_type {
                    Sm5RegType::Resource => {
                        let b = self.resolve_struct_srv_info(s_res)?;
                        let bp = if let Some((idx_u32, is_dyn)) = b.arr_idx {
                            let sym_id = s_res.indices.first().copied().unwrap_or(0);
                            let ptr_block = self.struct_srv_arr_vars[&sym_id].1;
                            let p = self.emit(OP_ACCESS_CHAIN, ptr_block, &[b.var_id, idx_u32]);
                            if is_dyn {
                                self.b.dec(p, DEC_NON_UNIFORM, &[]);
                            }
                            p
                        } else {
                            b.var_id
                        };
                        (bp, b.stride_words, b.stride_bytes, b.is_raw)
                    }
                    Sm5RegType::UnorderedAccessView => {
                        let b = self.resolve_uav_buf_info(s_res)?;
                        let bp = if let Some((idx_u32, is_dyn)) = b.arr_idx {
                            let sym_id = s_res.indices.first().copied().unwrap_or(0);
                            let ptr_block = self.uav_buf_arr_vars[&sym_id].1;
                            let p = self.emit(OP_ACCESS_CHAIN, ptr_block, &[b.var_id, idx_u32]);
                            if is_dyn {
                                self.b.dec(p, DEC_NON_UNIFORM, &[]);
                            }
                            p
                        } else {
                            b.var_id
                        };
                        (bp, b.stride_words, b.stride_bytes, b.is_raw)
                    }
                    other => {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("unsupported bufinfo resource operand {other:?}"),
                        ));
                    }
                };
                let arr_len = self.emit(OP_ARRAY_LENGTH, self.t_u32, &[block_ptr, 0]);
                let count = if is_raw {
                    let c2 = self.const_u32(2);
                    self.emit(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[arr_len, c2])
                } else if stride_bytes > 0 && stride_bytes % 4 != 0 {
                    let c2 = self.const_u32(2);
                    let total_bytes = self.emit(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[arr_len, c2]);
                    let cs = self.const_u32(stride_bytes);
                    self.emit(OP_U_DIV, self.t_u32, &[total_bytes, cs])
                } else if stride_elems <= 1 {
                    arr_len
                } else {
                    let cs = self.const_u32(stride_elems);
                    self.emit(OP_U_DIV, self.t_u32, &[arr_len, cs])
                };
                let c0 = self.const_u32(0);
                let raw = [count, c0, c0, c0];
                let mask = dst_mask(dst);
                let mut out = [c0; 4];
                for (lane, out_lane) in out.iter_mut().enumerate() {
                    if (mask & (1 << lane)) != 0 {
                        let sc = if s_res.num_components <= 1 {
                            0
                        } else {
                            usize::from(s_res.swizzle[lane] & 3)
                        };
                        *out_lane = raw[sc];
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::LdRaw => {
                // ld_raw dst, byte_addr, t#/u#/g#
                let (dst, s_addr, s_res) = ops3(insn)?;
                let (is_wg, var_id, arr_idx_opt) = match s_res.reg_type {
                    Sm5RegType::Resource => {
                        let b = self.resolve_struct_srv_info(s_res)?;
                        (false, b.var_id, b.arr_idx)
                    }
                    Sm5RegType::UnorderedAccessView => {
                        let b = self.resolve_uav_buf_info(s_res)?;
                        (false, b.var_id, b.arr_idx)
                    }
                    Sm5RegType::ThreadGroupSharedMemory => {
                        let slot = s_res.indices.first().copied().unwrap_or(0);
                        if let Some(&(v64, _)) = self.tgsm_u64_vars.get(&slot) {
                            let byte_addr =
                                self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                            let c2 = self.const_u32(2);
                            let base_word =
                                self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2]);
                            let mut out = [0u32; 4];
                            for (lane, dst_lane) in out.iter_mut().enumerate() {
                                if (dst.write_mask & (1 << lane)) == 0 {
                                    continue;
                                }
                                let sc = if s_res.num_components <= 1 {
                                    0usize
                                } else {
                                    usize::from(s_res.swizzle[lane] & 3)
                                };
                                let idx = if sc == 0 {
                                    base_word
                                } else {
                                    let ck = self.const_u32(sc as u32);
                                    self.emit(OP_I_ADD, self.t_u32, &[base_word, ck])
                                };
                                *dst_lane = self.load_tgsm_u64_word(v64, idx);
                            }
                            self.write_dst(dst, out, RegValKind::U32Raw, false)?;
                            return Ok(());
                        }
                        let &(v, _) = self.tgsm_vars.get(&slot).ok_or_else(|| {
                            AlError::parse("shader::dxbc", format!("undeclared raw TGSM g{slot}"))
                        })?;
                        (true, v, None)
                    }
                    other => {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("unsupported ld_raw source {other:?}"),
                        ));
                    }
                };
                let byte_addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                let c2 = self.const_u32(2);
                let base_word = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2]);
                let c0 = self.const_u32(0);
                let ptr_u32 = self.ptr_type(
                    if is_wg {
                        SC_WORKGROUP
                    } else {
                        SC_STORAGE_BUFFER
                    },
                    self.t_u32,
                );
                let mut loaded = [0u32; 4];
                let mut out = [0u32; 4];
                for (lane, dst_lane) in out.iter_mut().enumerate() {
                    if (dst.write_mask & (1 << lane)) == 0 {
                        continue;
                    }
                    let sc = if s_res.num_components <= 1 {
                        0usize
                    } else {
                        usize::from(s_res.swizzle[lane] & 3)
                    };
                    if loaded[sc] == 0 {
                        let idx = if sc == 0 {
                            base_word
                        } else {
                            let ck = self.const_u32(sc as u32);
                            self.emit(OP_I_ADD, self.t_u32, &[base_word, ck])
                        };
                        let ptr = if is_wg {
                            self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, idx])
                        } else if let Some((ai, is_dyn)) = arr_idx_opt {
                            let p = self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, ai, c0, idx]);
                            if is_dyn {
                                self.b.dec(p, DEC_NON_UNIFORM, &[]);
                            }
                            p
                        } else {
                            self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, c0, idx])
                        };
                        loaded[sc] = self.load(self.t_u32, ptr);
                    }
                    *dst_lane = loaded[sc];
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::StoreRaw => {
                // store_raw u#/g#[.mask], byte_addr, src
                let (dst, s_addr, s_src) = ops3(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let (is_wg, var_id, arr_idx_opt) = match dst.reg_type {
                    Sm5RegType::UnorderedAccessView => {
                        let b = self.resolve_uav_buf_info(dst)?;
                        (false, b.var_id, b.arr_idx)
                    }
                    Sm5RegType::ThreadGroupSharedMemory => {
                        let slot = dst.indices.first().copied().unwrap_or(0);
                        if let Some(&(v64, _)) = self.tgsm_u64_vars.get(&slot) {
                            let byte_addr =
                                self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                            let src_vals = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                            let c2 = self.const_u32(2);
                            let base_word =
                                self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2]);
                            if mask == 0x3 {
                                let c1 = self.const_u32(1);
                                let e64 =
                                    self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[base_word, c1]);
                                let t_u64 = self.ensure_u64_type();
                                let ptr_u64 = self.ptr_type(SC_WORKGROUP, t_u64);
                                let p64 = self.emit(OP_ACCESS_CHAIN, ptr_u64, &[v64, e64]);
                                let val64 = self.pack_u64(src_vals[0], src_vals[1]);
                                self.emit_void(OP_STORE, &[p64, val64]);
                            } else {
                                for (i, &src_word) in src_vals.iter().enumerate() {
                                    if (mask & (1 << i)) == 0 {
                                        continue;
                                    }
                                    let idx = if i == 0 {
                                        base_word
                                    } else {
                                        let ck = self.const_u32(i as u32);
                                        self.emit(OP_I_ADD, self.t_u32, &[base_word, ck])
                                    };
                                    self.store_tgsm_u64_word(v64, idx, src_word);
                                }
                            }
                            return Ok(());
                        }
                        let &(v, _) = self.tgsm_vars.get(&slot).ok_or_else(|| {
                            AlError::parse("shader::dxbc", format!("undeclared raw TGSM g{slot}"))
                        })?;
                        (true, v, None)
                    }
                    other => {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("unsupported store_raw dst {other:?}"),
                        ));
                    }
                };
                let byte_addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                let src_vals = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let c2 = self.const_u32(2);
                let base_word = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2]);
                let c0 = self.const_u32(0);
                let ptr_u32 = self.ptr_type(
                    if is_wg {
                        SC_WORKGROUP
                    } else {
                        SC_STORAGE_BUFFER
                    },
                    self.t_u32,
                );
                for (i, &src_word) in src_vals.iter().enumerate() {
                    if (mask & (1 << i)) == 0 {
                        continue;
                    }
                    let idx = if i == 0 {
                        base_word
                    } else {
                        let ck = self.const_u32(i as u32);
                        self.emit(OP_I_ADD, self.t_u32, &[base_word, ck])
                    };
                    let ptr = if is_wg {
                        self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, idx])
                    } else if let Some((ai, is_dyn)) = arr_idx_opt {
                        let p = self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, ai, c0, idx]);
                        if is_dyn {
                            self.b.dec(p, DEC_NON_UNIFORM, &[]);
                        }
                        p
                    } else {
                        self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, c0, idx])
                    };
                    self.emit_void(OP_STORE, &[ptr, src_word]);
                }
            }

            Sm5Opcode::AtomicAnd
            | Sm5Opcode::AtomicOr
            | Sm5Opcode::AtomicXor
            | Sm5Opcode::AtomicCmpStore
            | Sm5Opcode::AtomicIadd
            | Sm5Opcode::AtomicImax
            | Sm5Opcode::AtomicImin
            | Sm5Opcode::AtomicUmax
            | Sm5Opcode::AtomicUmin => {
                // atomic_<op> u#/g#, dstAddress, src0 [, src1]
                let is_cmp = insn.opcode == Sm5Opcode::AtomicCmpStore;
                let (s_res, s_addr, s_val) = ops3(insn)?;
                let (ptr_id, scope_id, is_signed_ptr) = self.resolve_atomic_ptr(s_res, s_addr)?;
                let sem_id = self.const_u32(SEMANTICS_RELAXED);
                let mut v0 = self.eval_src_masked(s_val, RegValKind::U32Raw, 0x1)?[0];
                let atom_ty = if is_signed_ptr {
                    v0 = self.bitcast(self.t_i32, v0);
                    self.t_i32
                } else {
                    self.t_u32
                };
                if is_cmp {
                    let s_new = insn.operands.get(3).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "atomic_cmp_store missing value operand")
                    })?;
                    let mut v_new = self.eval_src_masked(s_new, RegValKind::U32Raw, 0x1)?[0];
                    if is_signed_ptr {
                        v_new = self.bitcast(self.t_i32, v_new);
                    }
                    self.emit(
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        atom_ty,
                        &[ptr_id, scope_id, sem_id, sem_id, v_new, v0],
                    );
                } else {
                    let spv_op = match insn.opcode {
                        Sm5Opcode::AtomicAnd => OP_ATOMIC_AND,
                        Sm5Opcode::AtomicOr => OP_ATOMIC_OR,
                        Sm5Opcode::AtomicXor => OP_ATOMIC_XOR,
                        Sm5Opcode::AtomicIadd => OP_ATOMIC_I_ADD,
                        Sm5Opcode::AtomicImax => OP_ATOMIC_S_MAX,
                        Sm5Opcode::AtomicImin => OP_ATOMIC_S_MIN,
                        Sm5Opcode::AtomicUmax => OP_ATOMIC_U_MAX,
                        Sm5Opcode::AtomicUmin => OP_ATOMIC_U_MIN,
                        _ => unreachable!(),
                    };
                    self.emit(spv_op, atom_ty, &[ptr_id, scope_id, sem_id, v0]);
                }
            }

            Sm5Opcode::ImmAtomicAlloc | Sm5Opcode::ImmAtomicConsume => {
                // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/imm-atomic-alloc--sm5---asm-
                // imm_atomic_alloc dst, u#    -> post-increment (returns old counter value)
                // imm_atomic_consume dst, u#  -> pre-decrement  (returns old - 1)
                let (dst, s_uav) = ops2(insn)?;
                if s_uav.reg_type != Sm5RegType::UnorderedAccessView {
                    return Err(AlError::parse(
                        "shader::dxbc",
                        format!("{:?} requires UAV operand u#", insn.opcode),
                    ));
                }
                let key =
                    Self::resolve_res_key(self.decls.is_sm51, &self.decls.uav_id_space, s_uav);
                let &counter_var = self.uav_counter_vars.get(&key).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("missing UAV counter binding for u{} space {}", key.1, key.0),
                    )
                })?;
                let c0 = self.const_u32(0);
                let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                let ptr_id = self.emit(OP_ACCESS_CHAIN, ptr_u32, &[counter_var, c0, c0]);
                let scope_id = self.const_u32(SCOPE_DEVICE);
                let sem_id = self.const_u32(SEMANTICS_RELAXED);
                let is_consume = insn.opcode == Sm5Opcode::ImmAtomicConsume;
                let delta = self.const_u32(if is_consume { u32::MAX } else { 1 });
                let old_val = self.emit(
                    OP_ATOMIC_I_ADD,
                    self.t_u32,
                    &[ptr_id, scope_id, sem_id, delta],
                );
                let out_val = if is_consume {
                    let c1 = self.const_u32(1);
                    self.emit(OP_I_SUB, self.t_u32, &[old_val, c1])
                } else {
                    old_val
                };
                self.write_dst(dst, [out_val; 4], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::ImmAtomicIadd
            | Sm5Opcode::ImmAtomicAnd
            | Sm5Opcode::ImmAtomicOr
            | Sm5Opcode::ImmAtomicXor
            | Sm5Opcode::ImmAtomicExch
            | Sm5Opcode::ImmAtomicCmpExch
            | Sm5Opcode::ImmAtomicImax
            | Sm5Opcode::ImmAtomicImin
            | Sm5Opcode::ImmAtomicUmax
            | Sm5Opcode::ImmAtomicUmin => {
                // imm_atomic_<op> dst, u#/g#, dstAddress, src0 [, src1]
                let is_cmp = insn.opcode == Sm5Opcode::ImmAtomicCmpExch;
                let (dst, s_res, s_addr, s_val) = ops4(insn)?;
                let (ptr_id, scope_id, is_signed_ptr) = self.resolve_atomic_ptr(s_res, s_addr)?;
                let sem_id = self.const_u32(SEMANTICS_RELAXED);
                let mut v0 = self.eval_src_masked(s_val, RegValKind::U32Raw, 0x1)?[0];
                let atom_ty = if is_signed_ptr {
                    v0 = self.bitcast(self.t_i32, v0);
                    self.t_i32
                } else {
                    self.t_u32
                };
                let old_raw = if is_cmp {
                    let s_new = insn.operands.get(4).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "imm_atomic_cmp_exch missing value operand")
                    })?;
                    let mut v_new = self.eval_src_masked(s_new, RegValKind::U32Raw, 0x1)?[0];
                    if is_signed_ptr {
                        v_new = self.bitcast(self.t_i32, v_new);
                    }
                    self.emit(
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        atom_ty,
                        &[ptr_id, scope_id, sem_id, sem_id, v_new, v0],
                    )
                } else {
                    let spv_op = match insn.opcode {
                        Sm5Opcode::ImmAtomicIadd => OP_ATOMIC_I_ADD,
                        Sm5Opcode::ImmAtomicAnd => OP_ATOMIC_AND,
                        Sm5Opcode::ImmAtomicOr => OP_ATOMIC_OR,
                        Sm5Opcode::ImmAtomicXor => OP_ATOMIC_XOR,
                        Sm5Opcode::ImmAtomicExch => OP_ATOMIC_EXCHANGE,
                        Sm5Opcode::ImmAtomicImax => OP_ATOMIC_S_MAX,
                        Sm5Opcode::ImmAtomicImin => OP_ATOMIC_S_MIN,
                        Sm5Opcode::ImmAtomicUmax => OP_ATOMIC_U_MAX,
                        Sm5Opcode::ImmAtomicUmin => OP_ATOMIC_U_MIN,
                        _ => unreachable!(),
                    };
                    self.emit(spv_op, atom_ty, &[ptr_id, scope_id, sem_id, v0])
                };
                let old_val = if is_signed_ptr {
                    self.bitcast(self.t_u32, old_raw)
                } else {
                    old_raw
                };
                self.write_dst(dst, [old_val; 4], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveGetLaneCount => {
                let (dst,) = ops1(insn)?;
                let var = self.in_subgroup_size.ok_or_else(|| {
                    AlError::parse("shader::dxbc", "missing SubgroupSize builtin variable")
                })?;
                let v = self.load(self.t_u32, var);
                self.write_dst(dst, [v; 4], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveGetLaneIndex => {
                let (dst,) = ops1(insn)?;
                let var = self.in_subgroup_local_id.ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        "missing SubgroupLocalInvocationId builtin variable",
                    )
                })?;
                let v = self.load(self.t_u32, var);
                self.write_dst(dst, [v; 4], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveIsFirstLane => {
                let (dst,) = ops1(insn)?;
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let b = self.emit(OP_GROUP_NON_UNIFORM_ELECT, self.t_bool, &[scope]);
                let ct = self.const_u32(u32::MAX);
                let cf = self.const_u32(0);
                let m = self.emit(OP_SELECT, self.t_u32, &[b, ct, cf]);
                self.write_dst(dst, [m; 4], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveActiveAllTrue | Sm5Opcode::WaveActiveAnyTrue => {
                let (dst, s_src) = ops2(insn)?;
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let c0 = self.const_u32(0);
                let ct = self.const_u32(u32::MAX);
                let x = self.eval_src_masked(s_src, RegValKind::U32Raw, 0x1)?[0];
                let cond = self.emit(OP_I_NOT_EQUAL, self.t_bool, &[x, c0]);
                let op = if insn.opcode == Sm5Opcode::WaveActiveAllTrue {
                    OP_GROUP_NON_UNIFORM_ALL
                } else {
                    OP_GROUP_NON_UNIFORM_ANY
                };
                let b = self.emit(op, self.t_bool, &[scope, cond]);
                let m = self.emit(OP_SELECT, self.t_u32, &[b, ct, c0]);
                self.write_dst(dst, [m; 4], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveActiveBallot => {
                let (dst, s_src) = ops2(insn)?;
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let c0 = self.const_u32(0);
                let x = self.eval_src_masked(s_src, RegValKind::U32Raw, 0x1)?[0];
                let cond = self.emit(OP_I_NOT_EQUAL, self.t_bool, &[x, c0]);
                let ballot = self.emit(OP_GROUP_NON_UNIFORM_BALLOT, self.t_v4u32, &[scope, cond]);
                let mut out = [0u32; 4];
                for (lane, slot) in out.iter_mut().enumerate() {
                    if (dst.write_mask & (1 << lane)) != 0 {
                        *slot = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[ballot, lane as u32]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveMatch => {
                let (dst, s_src, s_meta) = ops3(insn)?;
                let meta = self
                    .eval_src_masked(s_meta, RegValKind::U32Raw, 0x1)
                    .ok()
                    .and_then(|_| {
                        if s_meta.reg_type == Sm5RegType::Immediate32 {
                            Some(s_meta.imm32[0])
                        } else {
                            None
                        }
                    })
                    .unwrap_or(1);
                let word_count = (meta & 0xF).clamp(1, 4) as usize;
                let mask16 = (meta & 0x100) != 0;
                let mask = ((1u8 << word_count) - 1) & 0xF;
                let raw_words = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mask_val = self.const_u32(0xFFFF);
                let mut cmp_words = [0u32; 4];
                for i in 0..word_count {
                    cmp_words[i] = if mask16 {
                        self.emit(OP_BITWISE_AND, self.t_u32, &[raw_words[i], mask_val])
                    } else {
                        raw_words[i]
                    };
                }
                let res_var = self.wave_match_res_var;
                let c0 = self.const_u32(0);
                let zero_v4 = self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v4u32, &[c0, c0, c0, c0]);
                SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[res_var, zero_v4]);

                let header_lbl = self.b.alloc();
                let body_lbl = self.b.alloc();
                let matched_lbl = self.b.alloc();
                let sel_merge_lbl = self.b.alloc();
                let cont_lbl = self.b.alloc();
                let merge_lbl = self.b.alloc();
                let scope = self.const_u32(SCOPE_SUBGROUP);

                SpvBuilder::push_inst(&mut self.b.body, OP_BRANCH, &[header_lbl]);
                SpvBuilder::push_inst(&mut self.b.body, OP_LABEL, &[header_lbl]);
                SpvBuilder::push_inst(&mut self.b.body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
                SpvBuilder::push_inst(&mut self.b.body, OP_BRANCH, &[body_lbl]);

                SpvBuilder::push_inst(&mut self.b.body, OP_LABEL, &[body_lbl]);
                let mut eq_acc = 0u32;
                for &cw in cmp_words.iter().take(word_count) {
                    let cur = self.emit(
                        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                        self.t_u32,
                        &[scope, cw],
                    );
                    let eq_i = self.emit(OP_I_EQUAL, self.t_bool, &[cw, cur]);
                    eq_acc = if eq_acc == 0 {
                        eq_i
                    } else {
                        self.emit(OP_LOGICAL_AND, self.t_bool, &[eq_acc, eq_i])
                    };
                }
                let bal = self.emit(OP_GROUP_NON_UNIFORM_BALLOT, self.t_v4u32, &[scope, eq_acc]);
                SpvBuilder::push_inst(&mut self.b.body, OP_SELECTION_MERGE, &[sel_merge_lbl, 0]);
                SpvBuilder::push_inst(
                    &mut self.b.body,
                    OP_BRANCH_CONDITIONAL,
                    &[eq_acc, matched_lbl, sel_merge_lbl],
                );

                SpvBuilder::push_inst(&mut self.b.body, OP_LABEL, &[matched_lbl]);
                SpvBuilder::push_inst(&mut self.b.body, OP_STORE, &[res_var, bal]);
                SpvBuilder::push_inst(&mut self.b.body, OP_BRANCH, &[merge_lbl]);

                SpvBuilder::push_inst(&mut self.b.body, OP_LABEL, &[sel_merge_lbl]);
                SpvBuilder::push_inst(&mut self.b.body, OP_BRANCH, &[cont_lbl]);

                SpvBuilder::push_inst(&mut self.b.body, OP_LABEL, &[cont_lbl]);
                SpvBuilder::push_inst(&mut self.b.body, OP_BRANCH, &[header_lbl]);

                SpvBuilder::push_inst(&mut self.b.body, OP_LABEL, &[merge_lbl]);
                let res = self.emit(OP_LOAD, self.t_v4u32, &[res_var]);
                let mut out = [0u32; 4];
                for (lane, slot) in out.iter_mut().enumerate() {
                    if (dst.write_mask & (1 << lane)) != 0 {
                        *slot = self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[res, lane as u32]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveActiveAllEqual => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let ct = self.const_u32(u32::MAX);
                let c0 = self.const_u32(0);
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        let b = self.emit(
                            OP_GROUP_NON_UNIFORM_ALL_EQUAL,
                            self.t_bool,
                            &[scope, srcs[lane]],
                        );
                        out[lane] = self.emit(OP_SELECT, self.t_u32, &[b, ct, c0]);
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveActiveCountBits | Sm5Opcode::WavePrefixCountBits => {
                let (dst, s_src) = ops2(insn)?;
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let c0 = self.const_u32(0);
                let x = self.eval_src_masked(s_src, RegValKind::U32Raw, 0x1)?[0];
                let cond = self.emit(OP_I_NOT_EQUAL, self.t_bool, &[x, c0]);
                let ballot = self.emit(OP_GROUP_NON_UNIFORM_BALLOT, self.t_v4u32, &[scope, cond]);
                let group_op = if insn.opcode == Sm5Opcode::WaveActiveCountBits {
                    GROUP_OP_REDUCE
                } else {
                    GROUP_OP_EXCLUSIVE_SCAN
                };
                let cnt = self.emit(
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    self.t_u32,
                    &[scope, group_op, ballot],
                );
                self.write_dst(dst, [cnt; 4], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveMultiPrefixCountBits => {
                let (dst, s_pred, s_mask) = ops3(insn)?;
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let c0 = self.const_u32(0);
                let x = self.eval_src_masked(s_pred, RegValKind::U32Raw, 0x1)?[0];
                let mask_words = self.eval_src_masked(s_mask, RegValKind::U32Raw, 0xF)?;
                let cond = self.emit(OP_I_NOT_EQUAL, self.t_bool, &[x, c0]);
                let ballot = self.emit(OP_GROUP_NON_UNIFORM_BALLOT, self.t_v4u32, &[scope, cond]);
                let mask_vec = self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v4u32, &mask_words);
                let masked = self.emit(OP_BITWISE_AND, self.t_v4u32, &[ballot, mask_vec]);
                let cnt = self.emit(
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    self.t_u32,
                    &[scope, GROUP_OP_EXCLUSIVE_SCAN, masked],
                );
                self.write_dst(dst, [cnt; 4], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveMultiPrefixIsum
            | Sm5Opcode::WaveMultiPrefixFsum
            | Sm5Opcode::WaveMultiPrefixImul
            | Sm5Opcode::WaveMultiPrefixFmul
            | Sm5Opcode::WaveMultiPrefixAnd
            | Sm5Opcode::WaveMultiPrefixOr
            | Sm5Opcode::WaveMultiPrefixXor
            | Sm5Opcode::WaveMultiPrefixI64sum
            | Sm5Opcode::WaveMultiPrefixDsum
            | Sm5Opcode::WaveMultiPrefixI64mul
            | Sm5Opcode::WaveMultiPrefixDmul
            | Sm5Opcode::WaveMultiPrefixI64and
            | Sm5Opcode::WaveMultiPrefixI64or
            | Sm5Opcode::WaveMultiPrefixI64xor => {
                let (dst, s_src, s_mask) = ops3(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let mask_words = self.eval_src_masked(s_mask, RegValKind::U32Raw, 0xF)?;
                // op_kind: 0=Sum, 1=And, 2=Or, 3=Xor, 4=Product
                let (op_kind, is_64, is_float) = match insn.opcode {
                    Sm5Opcode::WaveMultiPrefixIsum => (0u32, false, false),
                    Sm5Opcode::WaveMultiPrefixFsum => (0, false, true),
                    Sm5Opcode::WaveMultiPrefixImul => (4, false, false),
                    Sm5Opcode::WaveMultiPrefixFmul => (4, false, true),
                    Sm5Opcode::WaveMultiPrefixAnd => (1, false, false),
                    Sm5Opcode::WaveMultiPrefixOr => (2, false, false),
                    Sm5Opcode::WaveMultiPrefixXor => (3, false, false),
                    Sm5Opcode::WaveMultiPrefixI64sum => (0, true, false),
                    Sm5Opcode::WaveMultiPrefixDsum => (0, true, true),
                    Sm5Opcode::WaveMultiPrefixI64mul => (4, true, false),
                    Sm5Opcode::WaveMultiPrefixDmul => (4, true, true),
                    Sm5Opcode::WaveMultiPrefixI64and => (1, true, false),
                    Sm5Opcode::WaveMultiPrefixI64or => (2, true, false),
                    Sm5Opcode::WaveMultiPrefixI64xor => (3, true, false),
                    _ => unreachable!(),
                };
                if is_64 {
                    let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                    let (op_ty, acc_var) = if is_float {
                        (self.ensure_f64_type(), self.wmp_acc_f64)
                    } else {
                        (self.ensure_u64_type(), self.wmp_acc_u64)
                    };
                    let mut out = [0u32; 4];
                    for comp in 0..2 {
                        let lo_bit = 1u8 << (comp * 2);
                        let hi_bit = 1u8 << (comp * 2 + 1);
                        if (mask & (lo_bit | hi_bit)) != 0 {
                            let u64_val = self.pack_u64(srcs[comp * 2], srcs[comp * 2 + 1]);
                            let in_val = if is_float {
                                self.bitcast(op_ty, u64_val)
                            } else {
                                u64_val
                            };
                            let res = self.emit_wave_multi_prefix_loop(
                                in_val, mask_words, op_ty, op_kind, is_float, acc_var,
                            );
                            let res_u64 = if is_float {
                                let t_u64 = self.ensure_u64_type();
                                self.bitcast(t_u64, res)
                            } else {
                                res
                            };
                            let (lo, hi) = self.unpack_u64(res_u64);
                            out[comp * 2] = lo;
                            out[comp * 2 + 1] = hi;
                        }
                    }
                    self.write_dst(dst, out, RegValKind::U32Raw, false)?;
                } else {
                    let (kind, op_ty, acc_var) = if is_float {
                        (RegValKind::F32, self.t_f32, self.wmp_acc_f32)
                    } else {
                        (RegValKind::U32Raw, self.t_u32, self.wmp_acc_u32)
                    };
                    let srcs = self.eval_src_masked(s_src, kind, mask)?;
                    let mut out = [0u32; 4];
                    for lane in 0..4 {
                        if (mask & (1 << lane)) != 0 {
                            out[lane] = self.emit_wave_multi_prefix_loop(
                                srcs[lane], mask_words, op_ty, op_kind, is_float, acc_var,
                            );
                        }
                    }
                    self.write_dst(dst, out, kind, false)?;
                }
            }

            Sm5Opcode::WaveActiveIsum
            | Sm5Opcode::WaveActiveFsum
            | Sm5Opcode::WaveActiveImul
            | Sm5Opcode::WaveActiveFmul
            | Sm5Opcode::WaveActiveSmin
            | Sm5Opcode::WaveActiveUmin
            | Sm5Opcode::WaveActiveFmin
            | Sm5Opcode::WaveActiveSmax
            | Sm5Opcode::WaveActiveUmax
            | Sm5Opcode::WaveActiveFmax
            | Sm5Opcode::WaveActiveAnd
            | Sm5Opcode::WaveActiveOr
            | Sm5Opcode::WaveActiveXor
            | Sm5Opcode::WavePrefixIsum
            | Sm5Opcode::WavePrefixFsum
            | Sm5Opcode::WavePrefixImul
            | Sm5Opcode::WavePrefixFmul => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let (spv_op, group_op, kind, spv_ty) = match insn.opcode {
                    Sm5Opcode::WaveActiveIsum => (
                        OP_GROUP_NON_UNIFORM_I_ADD,
                        GROUP_OP_REDUCE,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WaveActiveFsum => (
                        OP_GROUP_NON_UNIFORM_F_ADD,
                        GROUP_OP_REDUCE,
                        RegValKind::F32,
                        self.t_f32,
                    ),
                    Sm5Opcode::WaveActiveImul => (
                        OP_GROUP_NON_UNIFORM_I_MUL,
                        GROUP_OP_REDUCE,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WaveActiveFmul => (
                        OP_GROUP_NON_UNIFORM_F_MUL,
                        GROUP_OP_REDUCE,
                        RegValKind::F32,
                        self.t_f32,
                    ),
                    Sm5Opcode::WaveActiveSmin => (
                        OP_GROUP_NON_UNIFORM_S_MIN,
                        GROUP_OP_REDUCE,
                        RegValKind::S32,
                        self.t_i32,
                    ),
                    Sm5Opcode::WaveActiveUmin => (
                        OP_GROUP_NON_UNIFORM_U_MIN,
                        GROUP_OP_REDUCE,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WaveActiveFmin => (
                        OP_GROUP_NON_UNIFORM_F_MIN,
                        GROUP_OP_REDUCE,
                        RegValKind::F32,
                        self.t_f32,
                    ),
                    Sm5Opcode::WaveActiveSmax => (
                        OP_GROUP_NON_UNIFORM_S_MAX,
                        GROUP_OP_REDUCE,
                        RegValKind::S32,
                        self.t_i32,
                    ),
                    Sm5Opcode::WaveActiveUmax => (
                        OP_GROUP_NON_UNIFORM_U_MAX,
                        GROUP_OP_REDUCE,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WaveActiveFmax => (
                        OP_GROUP_NON_UNIFORM_F_MAX,
                        GROUP_OP_REDUCE,
                        RegValKind::F32,
                        self.t_f32,
                    ),
                    Sm5Opcode::WaveActiveAnd => (
                        OP_GROUP_NON_UNIFORM_BITWISE_AND,
                        GROUP_OP_REDUCE,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WaveActiveOr => (
                        OP_GROUP_NON_UNIFORM_BITWISE_OR,
                        GROUP_OP_REDUCE,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WaveActiveXor => (
                        OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                        GROUP_OP_REDUCE,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WavePrefixIsum => (
                        OP_GROUP_NON_UNIFORM_I_ADD,
                        GROUP_OP_EXCLUSIVE_SCAN,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WavePrefixFsum => (
                        OP_GROUP_NON_UNIFORM_F_ADD,
                        GROUP_OP_EXCLUSIVE_SCAN,
                        RegValKind::F32,
                        self.t_f32,
                    ),
                    Sm5Opcode::WavePrefixImul => (
                        OP_GROUP_NON_UNIFORM_I_MUL,
                        GROUP_OP_EXCLUSIVE_SCAN,
                        RegValKind::U32Raw,
                        self.t_u32,
                    ),
                    Sm5Opcode::WavePrefixFmul => (
                        OP_GROUP_NON_UNIFORM_F_MUL,
                        GROUP_OP_EXCLUSIVE_SCAN,
                        RegValKind::F32,
                        self.t_f32,
                    ),
                    _ => unreachable!(),
                };
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, kind, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        out[lane] = self.emit(spv_op, spv_ty, &[scope, group_op, srcs[lane]]);
                    }
                }
                self.write_dst(dst, out, kind, false)?;
            }

            Sm5Opcode::WaveReadLaneAt => {
                let (dst, s_src, s_lane) = ops3(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let lane_id = self.eval_src_masked(s_lane, RegValKind::U32Raw, 0x1)?[0];
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        out[lane] = self.emit(
                            OP_GROUP_NON_UNIFORM_SHUFFLE,
                            self.t_u32,
                            &[scope, srcs[lane], lane_id],
                        );
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveReadLaneFirst => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        out[lane] = self.emit(
                            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                            self.t_u32,
                            &[scope, srcs[lane]],
                        );
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveActiveI64sum
            | Sm5Opcode::WaveActiveDsum
            | Sm5Opcode::WaveActiveI64mul
            | Sm5Opcode::WaveActiveDmul
            | Sm5Opcode::WaveActiveI64smin
            | Sm5Opcode::WaveActiveU64min
            | Sm5Opcode::WaveActiveDmin
            | Sm5Opcode::WaveActiveI64smax
            | Sm5Opcode::WaveActiveU64max
            | Sm5Opcode::WaveActiveDmax
            | Sm5Opcode::WaveActiveI64and
            | Sm5Opcode::WaveActiveI64or
            | Sm5Opcode::WaveActiveI64xor
            | Sm5Opcode::WavePrefixI64sum
            | Sm5Opcode::WavePrefixDsum
            | Sm5Opcode::WavePrefixI64mul
            | Sm5Opcode::WavePrefixDmul => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                // elem_kind: 0 = u64, 1 = i64, 2 = f64
                let (spv_op, group_op, elem_kind) = match insn.opcode {
                    Sm5Opcode::WaveActiveI64sum => {
                        (OP_GROUP_NON_UNIFORM_I_ADD, GROUP_OP_REDUCE, 0u8)
                    }
                    Sm5Opcode::WaveActiveDsum => (OP_GROUP_NON_UNIFORM_F_ADD, GROUP_OP_REDUCE, 2),
                    Sm5Opcode::WaveActiveI64mul => (OP_GROUP_NON_UNIFORM_I_MUL, GROUP_OP_REDUCE, 0),
                    Sm5Opcode::WaveActiveDmul => (OP_GROUP_NON_UNIFORM_F_MUL, GROUP_OP_REDUCE, 2),
                    Sm5Opcode::WaveActiveI64smin => {
                        (OP_GROUP_NON_UNIFORM_S_MIN, GROUP_OP_REDUCE, 1)
                    }
                    Sm5Opcode::WaveActiveU64min => (OP_GROUP_NON_UNIFORM_U_MIN, GROUP_OP_REDUCE, 0),
                    Sm5Opcode::WaveActiveDmin => (OP_GROUP_NON_UNIFORM_F_MIN, GROUP_OP_REDUCE, 2),
                    Sm5Opcode::WaveActiveI64smax => {
                        (OP_GROUP_NON_UNIFORM_S_MAX, GROUP_OP_REDUCE, 1)
                    }
                    Sm5Opcode::WaveActiveU64max => (OP_GROUP_NON_UNIFORM_U_MAX, GROUP_OP_REDUCE, 0),
                    Sm5Opcode::WaveActiveDmax => (OP_GROUP_NON_UNIFORM_F_MAX, GROUP_OP_REDUCE, 2),
                    Sm5Opcode::WaveActiveI64and => {
                        (OP_GROUP_NON_UNIFORM_BITWISE_AND, GROUP_OP_REDUCE, 0)
                    }
                    Sm5Opcode::WaveActiveI64or => {
                        (OP_GROUP_NON_UNIFORM_BITWISE_OR, GROUP_OP_REDUCE, 0)
                    }
                    Sm5Opcode::WaveActiveI64xor => {
                        (OP_GROUP_NON_UNIFORM_BITWISE_XOR, GROUP_OP_REDUCE, 0)
                    }
                    Sm5Opcode::WavePrefixI64sum => {
                        (OP_GROUP_NON_UNIFORM_I_ADD, GROUP_OP_EXCLUSIVE_SCAN, 0)
                    }
                    Sm5Opcode::WavePrefixDsum => {
                        (OP_GROUP_NON_UNIFORM_F_ADD, GROUP_OP_EXCLUSIVE_SCAN, 2)
                    }
                    Sm5Opcode::WavePrefixI64mul => {
                        (OP_GROUP_NON_UNIFORM_I_MUL, GROUP_OP_EXCLUSIVE_SCAN, 0)
                    }
                    Sm5Opcode::WavePrefixDmul => {
                        (OP_GROUP_NON_UNIFORM_F_MUL, GROUP_OP_EXCLUSIVE_SCAN, 2)
                    }
                    _ => unreachable!(),
                };
                let op_ty = match elem_kind {
                    2 => self.ensure_f64_type(),
                    1 => self.ensure_i64_type(),
                    _ => self.ensure_u64_type(),
                };
                let t_u64 = self.ensure_u64_type();
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let u64_val = self.pack_u64(srcs[comp * 2], srcs[comp * 2 + 1]);
                        let in_val = if elem_kind == 0 {
                            u64_val
                        } else {
                            self.bitcast(op_ty, u64_val)
                        };
                        let res = self.emit(spv_op, op_ty, &[scope, group_op, in_val]);
                        let res_u64 = if elem_kind == 0 {
                            res
                        } else {
                            self.bitcast(t_u64, res)
                        };
                        let (lo, hi) = self.unpack_u64(res_u64);
                        out[comp * 2] = lo;
                        out[comp * 2 + 1] = hi;
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveReadLaneAt64 | Sm5Opcode::WaveReadLaneAtF64 => {
                let (dst, s_src, s_lane) = ops3(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let is_f64 = insn.opcode == Sm5Opcode::WaveReadLaneAtF64;
                let op_ty = if is_f64 {
                    self.ensure_f64_type()
                } else {
                    self.ensure_u64_type()
                };
                let t_u64 = self.ensure_u64_type();
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let lane_id = self.eval_src_masked(s_lane, RegValKind::U32Raw, 0x1)?[0];
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let u64_val = self.pack_u64(srcs[comp * 2], srcs[comp * 2 + 1]);
                        let in_val = if is_f64 {
                            self.bitcast(op_ty, u64_val)
                        } else {
                            u64_val
                        };
                        let res = self.emit(
                            OP_GROUP_NON_UNIFORM_SHUFFLE,
                            op_ty,
                            &[scope, in_val, lane_id],
                        );
                        let res_u64 = if is_f64 {
                            self.bitcast(t_u64, res)
                        } else {
                            res
                        };
                        let (lo, hi) = self.unpack_u64(res_u64);
                        out[comp * 2] = lo;
                        out[comp * 2 + 1] = hi;
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveReadLaneFirst64 | Sm5Opcode::WaveReadLaneFirstF64 => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let is_f64 = insn.opcode == Sm5Opcode::WaveReadLaneFirstF64;
                let op_ty = if is_f64 {
                    self.ensure_f64_type()
                } else {
                    self.ensure_u64_type()
                };
                let t_u64 = self.ensure_u64_type();
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let u64_val = self.pack_u64(srcs[comp * 2], srcs[comp * 2 + 1]);
                        let in_val = if is_f64 {
                            self.bitcast(op_ty, u64_val)
                        } else {
                            u64_val
                        };
                        let res = self.emit(
                            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                            op_ty,
                            &[scope, in_val],
                        );
                        let res_u64 = if is_f64 {
                            self.bitcast(t_u64, res)
                        } else {
                            res
                        };
                        let (lo, hi) = self.unpack_u64(res_u64);
                        out[comp * 2] = lo;
                        out[comp * 2 + 1] = hi;
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::WaveActiveI16sum
            | Sm5Opcode::WaveActiveF16sum
            | Sm5Opcode::WaveActiveI16mul
            | Sm5Opcode::WaveActiveF16mul
            | Sm5Opcode::WaveActiveI16smin
            | Sm5Opcode::WaveActiveU16min
            | Sm5Opcode::WaveActiveF16min
            | Sm5Opcode::WaveActiveI16smax
            | Sm5Opcode::WaveActiveU16max
            | Sm5Opcode::WaveActiveF16max
            | Sm5Opcode::WaveActiveI16and
            | Sm5Opcode::WaveActiveI16or
            | Sm5Opcode::WaveActiveI16xor
            | Sm5Opcode::WavePrefixI16sum
            | Sm5Opcode::WavePrefixF16sum
            | Sm5Opcode::WavePrefixI16mul
            | Sm5Opcode::WavePrefixF16mul => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                // elem_kind: 0 = u16, 1 = i16, 2 = f16
                let (spv_op, group_op, elem_kind) = match insn.opcode {
                    Sm5Opcode::WaveActiveI16sum => {
                        (OP_GROUP_NON_UNIFORM_I_ADD, GROUP_OP_REDUCE, 0u8)
                    }
                    Sm5Opcode::WaveActiveF16sum => (OP_GROUP_NON_UNIFORM_F_ADD, GROUP_OP_REDUCE, 2),
                    Sm5Opcode::WaveActiveI16mul => (OP_GROUP_NON_UNIFORM_I_MUL, GROUP_OP_REDUCE, 0),
                    Sm5Opcode::WaveActiveF16mul => (OP_GROUP_NON_UNIFORM_F_MUL, GROUP_OP_REDUCE, 2),
                    Sm5Opcode::WaveActiveI16smin => {
                        (OP_GROUP_NON_UNIFORM_S_MIN, GROUP_OP_REDUCE, 1)
                    }
                    Sm5Opcode::WaveActiveU16min => (OP_GROUP_NON_UNIFORM_U_MIN, GROUP_OP_REDUCE, 0),
                    Sm5Opcode::WaveActiveF16min => (OP_GROUP_NON_UNIFORM_F_MIN, GROUP_OP_REDUCE, 2),
                    Sm5Opcode::WaveActiveI16smax => {
                        (OP_GROUP_NON_UNIFORM_S_MAX, GROUP_OP_REDUCE, 1)
                    }
                    Sm5Opcode::WaveActiveU16max => (OP_GROUP_NON_UNIFORM_U_MAX, GROUP_OP_REDUCE, 0),
                    Sm5Opcode::WaveActiveF16max => (OP_GROUP_NON_UNIFORM_F_MAX, GROUP_OP_REDUCE, 2),
                    Sm5Opcode::WaveActiveI16and => {
                        (OP_GROUP_NON_UNIFORM_BITWISE_AND, GROUP_OP_REDUCE, 0)
                    }
                    Sm5Opcode::WaveActiveI16or => {
                        (OP_GROUP_NON_UNIFORM_BITWISE_OR, GROUP_OP_REDUCE, 0)
                    }
                    Sm5Opcode::WaveActiveI16xor => {
                        (OP_GROUP_NON_UNIFORM_BITWISE_XOR, GROUP_OP_REDUCE, 0)
                    }
                    Sm5Opcode::WavePrefixI16sum => {
                        (OP_GROUP_NON_UNIFORM_I_ADD, GROUP_OP_EXCLUSIVE_SCAN, 0)
                    }
                    Sm5Opcode::WavePrefixF16sum => {
                        (OP_GROUP_NON_UNIFORM_F_ADD, GROUP_OP_EXCLUSIVE_SCAN, 2)
                    }
                    Sm5Opcode::WavePrefixI16mul => {
                        (OP_GROUP_NON_UNIFORM_I_MUL, GROUP_OP_EXCLUSIVE_SCAN, 0)
                    }
                    Sm5Opcode::WavePrefixF16mul => {
                        (OP_GROUP_NON_UNIFORM_F_MUL, GROUP_OP_EXCLUSIVE_SCAN, 2)
                    }
                    _ => unreachable!(),
                };
                let (op_ty, src_kind, widen_op, narrow_op, out_ty) = match elem_kind {
                    2 => (
                        self.ensure_f16_type(),
                        RegValKind::F32,
                        OP_F_CONVERT,
                        OP_F_CONVERT,
                        self.t_f32,
                    ),
                    1 => (
                        self.ensure_i16_type(),
                        RegValKind::S32,
                        OP_S_CONVERT,
                        OP_S_CONVERT,
                        self.t_i32,
                    ),
                    _ => (
                        self.ensure_u16_type(),
                        RegValKind::U32Raw,
                        OP_U_CONVERT,
                        OP_U_CONVERT,
                        self.t_u32,
                    ),
                };
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, src_kind, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        let narrowed = self.emit(narrow_op, op_ty, &[srcs[lane]]);
                        let res = self.emit(spv_op, op_ty, &[scope, group_op, narrowed]);
                        out[lane] = self.emit(widen_op, out_ty, &[res]);
                    }
                }
                self.write_dst(dst, out, src_kind, false)?;
            }

            Sm5Opcode::WaveReadLaneAtI16
            | Sm5Opcode::WaveReadLaneAtU16
            | Sm5Opcode::WaveReadLaneAtF16 => {
                let (dst, s_src, s_lane) = ops3(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let (op_ty, src_kind, widen_op, narrow_op, out_ty) = match insn.opcode {
                    Sm5Opcode::WaveReadLaneAtF16 => (
                        self.ensure_f16_type(),
                        RegValKind::F32,
                        OP_F_CONVERT,
                        OP_F_CONVERT,
                        self.t_f32,
                    ),
                    Sm5Opcode::WaveReadLaneAtI16 => (
                        self.ensure_i16_type(),
                        RegValKind::S32,
                        OP_S_CONVERT,
                        OP_S_CONVERT,
                        self.t_i32,
                    ),
                    _ => (
                        self.ensure_u16_type(),
                        RegValKind::U32Raw,
                        OP_U_CONVERT,
                        OP_U_CONVERT,
                        self.t_u32,
                    ),
                };
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, src_kind, mask)?;
                let lane_id = self.eval_src_masked(s_lane, RegValKind::U32Raw, 0x1)?[0];
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        let narrowed = self.emit(narrow_op, op_ty, &[srcs[lane]]);
                        let res = self.emit(
                            OP_GROUP_NON_UNIFORM_SHUFFLE,
                            op_ty,
                            &[scope, narrowed, lane_id],
                        );
                        out[lane] = self.emit(widen_op, out_ty, &[res]);
                    }
                }
                self.write_dst(dst, out, src_kind, false)?;
            }

            Sm5Opcode::WaveReadLaneFirstI16
            | Sm5Opcode::WaveReadLaneFirstU16
            | Sm5Opcode::WaveReadLaneFirstF16 => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let (op_ty, src_kind, widen_op, narrow_op, out_ty) = match insn.opcode {
                    Sm5Opcode::WaveReadLaneFirstF16 => (
                        self.ensure_f16_type(),
                        RegValKind::F32,
                        OP_F_CONVERT,
                        OP_F_CONVERT,
                        self.t_f32,
                    ),
                    Sm5Opcode::WaveReadLaneFirstI16 => (
                        self.ensure_i16_type(),
                        RegValKind::S32,
                        OP_S_CONVERT,
                        OP_S_CONVERT,
                        self.t_i32,
                    ),
                    _ => (
                        self.ensure_u16_type(),
                        RegValKind::U32Raw,
                        OP_U_CONVERT,
                        OP_U_CONVERT,
                        self.t_u32,
                    ),
                };
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let srcs = self.eval_src_masked(s_src, src_kind, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        let narrowed = self.emit(narrow_op, op_ty, &[srcs[lane]]);
                        let res = self.emit(
                            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                            op_ty,
                            &[scope, narrowed],
                        );
                        out[lane] = self.emit(widen_op, out_ty, &[res]);
                    }
                }
                self.write_dst(dst, out, src_kind, false)?;
            }

            Sm5Opcode::QuadReadAcrossX
            | Sm5Opcode::QuadReadAcrossY
            | Sm5Opcode::QuadReadAcrossDiag => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let dir_val = match insn.opcode {
                    Sm5Opcode::QuadReadAcrossX => 0u32,
                    Sm5Opcode::QuadReadAcrossY => 1u32,
                    Sm5Opcode::QuadReadAcrossDiag => 2u32,
                    _ => unreachable!(),
                };
                let dir = self.const_u32(dir_val);
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        out[lane] = self.emit(
                            OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                            self.t_u32,
                            &[scope, srcs[lane], dir],
                        );
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::QuadReadLaneAt => {
                let (dst, s_src, s_lane) = ops3(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let lane_id = self.eval_src_masked(s_lane, RegValKind::U32Raw, 0x1)?[0];
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        out[lane] = self.emit(
                            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                            self.t_u32,
                            &[scope, srcs[lane], lane_id],
                        );
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::QuadReadAcrossX64
            | Sm5Opcode::QuadReadAcrossXF64
            | Sm5Opcode::QuadReadAcrossY64
            | Sm5Opcode::QuadReadAcrossYF64
            | Sm5Opcode::QuadReadAcrossDiag64
            | Sm5Opcode::QuadReadAcrossDiagF64 => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let (dir_val, is_f64) = match insn.opcode {
                    Sm5Opcode::QuadReadAcrossX64 => (0u32, false),
                    Sm5Opcode::QuadReadAcrossXF64 => (0u32, true),
                    Sm5Opcode::QuadReadAcrossY64 => (1u32, false),
                    Sm5Opcode::QuadReadAcrossYF64 => (1u32, true),
                    Sm5Opcode::QuadReadAcrossDiag64 => (2u32, false),
                    Sm5Opcode::QuadReadAcrossDiagF64 => (2u32, true),
                    _ => unreachable!(),
                };
                let op_ty = if is_f64 {
                    self.ensure_f64_type()
                } else {
                    self.ensure_u64_type()
                };
                let t_u64 = self.ensure_u64_type();
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let dir = self.const_u32(dir_val);
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let u64_val = self.pack_u64(srcs[comp * 2], srcs[comp * 2 + 1]);
                        let in_val = if is_f64 {
                            self.bitcast(op_ty, u64_val)
                        } else {
                            u64_val
                        };
                        let res =
                            self.emit(OP_GROUP_NON_UNIFORM_QUAD_SWAP, op_ty, &[scope, in_val, dir]);
                        let res_u64 = if is_f64 {
                            self.bitcast(t_u64, res)
                        } else {
                            res
                        };
                        let (lo, hi) = self.unpack_u64(res_u64);
                        out[comp * 2] = lo;
                        out[comp * 2 + 1] = hi;
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::QuadReadLaneAt64 | Sm5Opcode::QuadReadLaneAtF64 => {
                let (dst, s_src, s_lane) = ops3(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let is_f64 = insn.opcode == Sm5Opcode::QuadReadLaneAtF64;
                let op_ty = if is_f64 {
                    self.ensure_f64_type()
                } else {
                    self.ensure_u64_type()
                };
                let t_u64 = self.ensure_u64_type();
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let lane_id = self.eval_src_masked(s_lane, RegValKind::U32Raw, 0x1)?[0];
                let srcs = self.eval_src_masked(s_src, RegValKind::U32Raw, mask)?;
                let mut out = [0u32; 4];
                for comp in 0..2 {
                    let lo_bit = 1u8 << (comp * 2);
                    let hi_bit = 1u8 << (comp * 2 + 1);
                    if (mask & (lo_bit | hi_bit)) != 0 {
                        let u64_val = self.pack_u64(srcs[comp * 2], srcs[comp * 2 + 1]);
                        let in_val = if is_f64 {
                            self.bitcast(op_ty, u64_val)
                        } else {
                            u64_val
                        };
                        let res = self.emit(
                            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                            op_ty,
                            &[scope, in_val, lane_id],
                        );
                        let res_u64 = if is_f64 {
                            self.bitcast(t_u64, res)
                        } else {
                            res
                        };
                        let (lo, hi) = self.unpack_u64(res_u64);
                        out[comp * 2] = lo;
                        out[comp * 2 + 1] = hi;
                    }
                }
                self.write_dst(dst, out, RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::QuadReadAcrossXI16
            | Sm5Opcode::QuadReadAcrossXU16
            | Sm5Opcode::QuadReadAcrossXF16
            | Sm5Opcode::QuadReadAcrossYI16
            | Sm5Opcode::QuadReadAcrossYU16
            | Sm5Opcode::QuadReadAcrossYF16
            | Sm5Opcode::QuadReadAcrossDiagI16
            | Sm5Opcode::QuadReadAcrossDiagU16
            | Sm5Opcode::QuadReadAcrossDiagF16 => {
                let (dst, s_src) = ops2(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let (dir_val, elem_kind) = match insn.opcode {
                    Sm5Opcode::QuadReadAcrossXI16 => (0u32, 1u8),
                    Sm5Opcode::QuadReadAcrossXU16 => (0u32, 0u8),
                    Sm5Opcode::QuadReadAcrossXF16 => (0u32, 2u8),
                    Sm5Opcode::QuadReadAcrossYI16 => (1u32, 1u8),
                    Sm5Opcode::QuadReadAcrossYU16 => (1u32, 0u8),
                    Sm5Opcode::QuadReadAcrossYF16 => (1u32, 2u8),
                    Sm5Opcode::QuadReadAcrossDiagI16 => (2u32, 1u8),
                    Sm5Opcode::QuadReadAcrossDiagU16 => (2u32, 0u8),
                    Sm5Opcode::QuadReadAcrossDiagF16 => (2u32, 2u8),
                    _ => unreachable!(),
                };
                let (op_ty, src_kind, widen_op, narrow_op, out_ty) = match elem_kind {
                    2 => (
                        self.ensure_f16_type(),
                        RegValKind::F32,
                        OP_F_CONVERT,
                        OP_F_CONVERT,
                        self.t_f32,
                    ),
                    1 => (
                        self.ensure_i16_type(),
                        RegValKind::S32,
                        OP_S_CONVERT,
                        OP_S_CONVERT,
                        self.t_i32,
                    ),
                    _ => (
                        self.ensure_u16_type(),
                        RegValKind::U32Raw,
                        OP_U_CONVERT,
                        OP_U_CONVERT,
                        self.t_u32,
                    ),
                };
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let dir = self.const_u32(dir_val);
                let srcs = self.eval_src_masked(s_src, src_kind, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        let narrowed = self.emit(narrow_op, op_ty, &[srcs[lane]]);
                        let res = self.emit(
                            OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                            op_ty,
                            &[scope, narrowed, dir],
                        );
                        out[lane] = self.emit(widen_op, out_ty, &[res]);
                    }
                }
                self.write_dst(dst, out, src_kind, false)?;
            }

            Sm5Opcode::QuadReadLaneAtI16
            | Sm5Opcode::QuadReadLaneAtU16
            | Sm5Opcode::QuadReadLaneAtF16 => {
                let (dst, s_src, s_lane) = ops3(insn)?;
                let mask = dst.write_mask & 0xF;
                if mask == 0 {
                    return Ok(());
                }
                let (op_ty, src_kind, widen_op, narrow_op, out_ty) = match insn.opcode {
                    Sm5Opcode::QuadReadLaneAtF16 => (
                        self.ensure_f16_type(),
                        RegValKind::F32,
                        OP_F_CONVERT,
                        OP_F_CONVERT,
                        self.t_f32,
                    ),
                    Sm5Opcode::QuadReadLaneAtI16 => (
                        self.ensure_i16_type(),
                        RegValKind::S32,
                        OP_S_CONVERT,
                        OP_S_CONVERT,
                        self.t_i32,
                    ),
                    _ => (
                        self.ensure_u16_type(),
                        RegValKind::U32Raw,
                        OP_U_CONVERT,
                        OP_U_CONVERT,
                        self.t_u32,
                    ),
                };
                let scope = self.const_u32(SCOPE_SUBGROUP);
                let lane_id = self.eval_src_masked(s_lane, RegValKind::U32Raw, 0x1)?[0];
                let srcs = self.eval_src_masked(s_src, src_kind, mask)?;
                let mut out = [0u32; 4];
                for lane in 0..4 {
                    if (mask & (1 << lane)) != 0 {
                        let narrowed = self.emit(narrow_op, op_ty, &[srcs[lane]]);
                        let res = self.emit(
                            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                            op_ty,
                            &[scope, narrowed, lane_id],
                        );
                        out[lane] = self.emit(widen_op, out_ty, &[res]);
                    }
                }
                self.write_dst(dst, out, src_kind, false)?;
            }

            Sm5Opcode::Atomic64Iadd
            | Sm5Opcode::Atomic64And
            | Sm5Opcode::Atomic64Or
            | Sm5Opcode::Atomic64Xor
            | Sm5Opcode::Atomic64Imin
            | Sm5Opcode::Atomic64Umin
            | Sm5Opcode::Atomic64Imax
            | Sm5Opcode::Atomic64Umax
            | Sm5Opcode::Atomic64CmpStore => {
                let is_cmp = insn.opcode == Sm5Opcode::Atomic64CmpStore;
                let (s_res, s_addr, s_val) = ops3(insn)?;
                let (ptr_id, scope_id, elem_ty) = self.resolve_atomic64_ptr(s_res, s_addr)?;
                let t_u64 = self.ensure_u64_type();
                let sem_id = self.const_u32(SEMANTICS_RELAXED);
                let v0_pair = self.eval_src_masked(s_val, RegValKind::U32Raw, 0x3)?;
                let v0_raw = self.pack_u64(v0_pair[0], v0_pair[1]);
                let v0 = if elem_ty == t_u64 {
                    v0_raw
                } else {
                    self.bitcast(elem_ty, v0_raw)
                };
                if is_cmp {
                    let s_new = insn.operands.get(3).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "atomic64_cmp_store missing value operand")
                    })?;
                    let vnew_pair = self.eval_src_masked(s_new, RegValKind::U32Raw, 0x3)?;
                    let vnew_raw = self.pack_u64(vnew_pair[0], vnew_pair[1]);
                    let v_new = if elem_ty == t_u64 {
                        vnew_raw
                    } else {
                        self.bitcast(elem_ty, vnew_raw)
                    };
                    self.emit(
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        elem_ty,
                        &[ptr_id, scope_id, sem_id, sem_id, v_new, v0],
                    );
                } else {
                    let spv_op = match insn.opcode {
                        Sm5Opcode::Atomic64Iadd => OP_ATOMIC_I_ADD,
                        Sm5Opcode::Atomic64And => OP_ATOMIC_AND,
                        Sm5Opcode::Atomic64Or => OP_ATOMIC_OR,
                        Sm5Opcode::Atomic64Xor => OP_ATOMIC_XOR,
                        Sm5Opcode::Atomic64Imin => OP_ATOMIC_S_MIN,
                        Sm5Opcode::Atomic64Umin => OP_ATOMIC_U_MIN,
                        Sm5Opcode::Atomic64Imax => OP_ATOMIC_S_MAX,
                        Sm5Opcode::Atomic64Umax => OP_ATOMIC_U_MAX,
                        _ => unreachable!(),
                    };
                    self.emit(spv_op, elem_ty, &[ptr_id, scope_id, sem_id, v0]);
                }
            }

            Sm5Opcode::ImmAtomic64Iadd
            | Sm5Opcode::ImmAtomic64And
            | Sm5Opcode::ImmAtomic64Or
            | Sm5Opcode::ImmAtomic64Xor
            | Sm5Opcode::ImmAtomic64Exch
            | Sm5Opcode::ImmAtomic64CmpExch
            | Sm5Opcode::ImmAtomic64Imin
            | Sm5Opcode::ImmAtomic64Umin
            | Sm5Opcode::ImmAtomic64Imax
            | Sm5Opcode::ImmAtomic64Umax => {
                let is_cmp = insn.opcode == Sm5Opcode::ImmAtomic64CmpExch;
                let (dst, s_res, s_addr, s_val) = ops4(insn)?;
                let (ptr_id, scope_id, elem_ty) = self.resolve_atomic64_ptr(s_res, s_addr)?;
                let t_u64 = self.ensure_u64_type();
                let sem_id = self.const_u32(SEMANTICS_RELAXED);
                let v0_pair = self.eval_src_masked(s_val, RegValKind::U32Raw, 0x3)?;
                let v0_raw = self.pack_u64(v0_pair[0], v0_pair[1]);
                let v0 = if elem_ty == t_u64 {
                    v0_raw
                } else {
                    self.bitcast(elem_ty, v0_raw)
                };
                let old64_raw = if is_cmp {
                    let s_new = insn.operands.get(4).ok_or_else(|| {
                        AlError::parse(
                            "shader::dxbc",
                            "imm_atomic64_cmp_exch missing value operand",
                        )
                    })?;
                    let vnew_pair = self.eval_src_masked(s_new, RegValKind::U32Raw, 0x3)?;
                    let vnew_raw = self.pack_u64(vnew_pair[0], vnew_pair[1]);
                    let v_new = if elem_ty == t_u64 {
                        vnew_raw
                    } else {
                        self.bitcast(elem_ty, vnew_raw)
                    };
                    self.emit(
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        elem_ty,
                        &[ptr_id, scope_id, sem_id, sem_id, v_new, v0],
                    )
                } else {
                    let spv_op = match insn.opcode {
                        Sm5Opcode::ImmAtomic64Iadd => OP_ATOMIC_I_ADD,
                        Sm5Opcode::ImmAtomic64And => OP_ATOMIC_AND,
                        Sm5Opcode::ImmAtomic64Or => OP_ATOMIC_OR,
                        Sm5Opcode::ImmAtomic64Xor => OP_ATOMIC_XOR,
                        Sm5Opcode::ImmAtomic64Exch => OP_ATOMIC_EXCHANGE,
                        Sm5Opcode::ImmAtomic64Imin => OP_ATOMIC_S_MIN,
                        Sm5Opcode::ImmAtomic64Umin => OP_ATOMIC_U_MIN,
                        Sm5Opcode::ImmAtomic64Imax => OP_ATOMIC_S_MAX,
                        Sm5Opcode::ImmAtomic64Umax => OP_ATOMIC_U_MAX,
                        _ => unreachable!(),
                    };
                    self.emit(spv_op, elem_ty, &[ptr_id, scope_id, sem_id, v0])
                };
                let old64 = if elem_ty == t_u64 {
                    old64_raw
                } else {
                    self.bitcast(t_u64, old64_raw)
                };
                let (lo, hi) = self.unpack_u64(old64);
                self.write_dst(dst, [lo, hi, lo, hi], RegValKind::U32Raw, false)?;
            }

            Sm5Opcode::RayQueryTraceRayInline => {
                // operands: [rq_id, tlas, flags, instanceMask, orig_tmin, dir_tmax]
                let s_rq = insn.operands.first().ok_or_else(|| {
                    AlError::parse("shader::dxbc", "RayQueryTraceRayInline missing rq_id")
                })?;
                let s_tlas = insn.operands.get(1).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "RayQueryTraceRayInline missing tlas")
                })?;
                let s_flags = insn.operands.get(2).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "RayQueryTraceRayInline missing flags")
                })?;
                let s_mask = insn.operands.get(3).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "RayQueryTraceRayInline missing mask")
                })?;
                let s_ot = insn.operands.get(4).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "RayQueryTraceRayInline missing orig_tmin")
                })?;
                let s_dt = insn.operands.get(5).ok_or_else(|| {
                    AlError::parse("shader::dxbc", "RayQueryTraceRayInline missing dir_tmax")
                })?;
                let rq_var = self.resolve_ray_query_var(s_rq.imm32[0])?;
                let as_id = self.resolve_accel_for_op(s_tlas)?;
                let ray_flags = self.eval_src_masked(s_flags, RegValKind::U32Raw, 0x1)?[0];
                let raw_mask = self.eval_src_masked(s_mask, RegValKind::U32Raw, 0x1)?[0];
                let c_ff = self.const_u32(0xFF);
                let cull_mask = self.emit(OP_BITWISE_AND, self.t_u32, &[raw_mask, c_ff]);
                let ot = self.eval_src_masked(s_ot, RegValKind::F32, 0xF)?;
                let orig = self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v3f32, &[ot[0], ot[1], ot[2]]);
                let tmin = ot[3];
                let dt = self.eval_src_masked(s_dt, RegValKind::F32, 0xF)?;
                let dir = self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v3f32, &[dt[0], dt[1], dt[2]]);
                let tmax = dt[3];
                self.emit_void(
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[rq_var, as_id, ray_flags, cull_mask, orig, tmin, dir, tmax],
                );
            }
            Sm5Opcode::RayQueryProceed => {
                let (dst, s_rq) = ops2(insn)?;
                let rq_var = self.resolve_ray_query_var(s_rq.imm32[0])?;
                let proceeded = self.emit(OP_RAY_QUERY_PROCEED_KHR, self.t_bool, &[rq_var]);
                let c_all1 = self.const_u32(0xFFFF_FFFF);
                let c0 = self.const_u32(0);
                let u = self.emit(OP_SELECT, self.t_u32, &[proceeded, c_all1, c0]);
                self.write_dst(dst, [u, c0, c0, c0], RegValKind::U32Raw, false)?;
            }
            Sm5Opcode::RayQueryAbort => {
                let s_rq = insn
                    .operands
                    .first()
                    .ok_or_else(|| AlError::parse("shader::dxbc", "RayQueryAbort missing rq_id"))?;
                let rq_var = self.resolve_ray_query_var(s_rq.imm32[0])?;
                self.emit_void(OP_RAY_QUERY_TERMINATE_KHR, &[rq_var]);
            }
            Sm5Opcode::RayQueryCommitNonOpaqueTriangleHit => {
                let s_rq = insn.operands.first().ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        "RayQueryCommitNonOpaqueTriangleHit missing rq_id",
                    )
                })?;
                let rq_var = self.resolve_ray_query_var(s_rq.imm32[0])?;
                self.emit_void(OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[rq_var]);
            }
            Sm5Opcode::RayQueryCommittedStatus | Sm5Opcode::RayQueryCandidateType => {
                let (dst, s_rq) = ops2(insn)?;
                let rq_var = self.resolve_ray_query_var(s_rq.imm32[0])?;
                let isec = self.const_u32(if insn.opcode == Sm5Opcode::RayQueryCommittedStatus {
                    RAY_QUERY_INTERSECTION_COMMITTED
                } else {
                    RAY_QUERY_INTERSECTION_CANDIDATE
                });
                let v = self.emit(
                    OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                    self.t_u32,
                    &[rq_var, isec],
                );
                let c0 = self.const_u32(0);
                self.write_dst(dst, [v, c0, c0, c0], RegValKind::U32Raw, false)?;
            }
            Sm5Opcode::RayQueryCommittedRayT | Sm5Opcode::RayQueryCandidateTriangleRayT => {
                let (dst, s_rq) = ops2(insn)?;
                let rq_var = self.resolve_ray_query_var(s_rq.imm32[0])?;
                let isec = self.const_u32(if insn.opcode == Sm5Opcode::RayQueryCommittedRayT {
                    RAY_QUERY_INTERSECTION_COMMITTED
                } else {
                    RAY_QUERY_INTERSECTION_CANDIDATE
                });
                let v = self.emit(
                    OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                    self.t_f32,
                    &[rq_var, isec],
                );
                let f0 = self.const_f32_as_f32(0.0);
                self.write_dst(dst, [v, f0, f0, f0], RegValKind::F32, false)?;
            }
            Sm5Opcode::RayQueryCommittedTriangleBarycentrics => {
                let (dst, s_rq) = ops2(insn)?;
                let rq_var = self.resolve_ray_query_var(s_rq.imm32[0])?;
                let isec = self.const_u32(RAY_QUERY_INTERSECTION_COMMITTED);
                let b2 = self.emit(
                    OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                    self.t_v2f32,
                    &[rq_var, isec],
                );
                let bx = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[b2, 0]);
                let by = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[b2, 1]);
                let f0 = self.const_f32_as_f32(0.0);
                self.write_dst(dst, [bx, by, f0, f0], RegValKind::F32, false)?;
            }
            Sm5Opcode::RayQueryCommittedInstanceId
            | Sm5Opcode::RayQueryCommittedPrimitiveIndex
            | Sm5Opcode::RayQueryCommittedGeometryIndex => {
                let (dst, s_rq) = ops2(insn)?;
                let rq_var = self.resolve_ray_query_var(s_rq.imm32[0])?;
                let isec = self.const_u32(RAY_QUERY_INTERSECTION_COMMITTED);
                let spv_op = match insn.opcode {
                    Sm5Opcode::RayQueryCommittedInstanceId => {
                        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR
                    }
                    Sm5Opcode::RayQueryCommittedPrimitiveIndex => {
                        OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR
                    }
                    _ => OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
                };
                let v = self.emit(spv_op, self.t_u32, &[rq_var, isec]);
                let c0 = self.const_u32(0);
                self.write_dst(dst, [v, c0, c0, c0], RegValKind::U32Raw, false)?;
            }

            other => {
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "shader::dxbc",
                    format!("unsupported SM5 opcode {other:?} in SPIR-V lowering"),
                ));
            }
        }
        Ok(())
    }

    fn emit_epilogue_writes(&mut self, at_return: bool) -> Result<(), AlError> {
        let out_regs: Vec<u32> = self.o_vars.keys().copied().collect();
        for reg in out_regs {
            let shadow_ptr = self.o_vars[&reg];
            let fv = if at_return {
                let has_dirty = self.o_cache.get(&reg).is_some_and(|e| e.dirty_mask != 0);
                if has_dirty {
                    let mut entry = self.o_cache.remove(&reg).unwrap();
                    let mut fvals = [0u32; 4];
                    for (i, lane) in entry.lanes.iter_mut().enumerate() {
                        if lane.has_any() {
                            fvals[i] = self.resolve_lane_id(lane, RegValKind::F32);
                        } else {
                            let vec_id = match entry.loaded_vec_id {
                                Some(v) => v,
                                None => {
                                    let v = self.load(self.t_v4u32, shadow_ptr);
                                    entry.loaded_vec_id = Some(v);
                                    v
                                }
                            };
                            let u =
                                self.emit(OP_COMPOSITE_EXTRACT, self.t_u32, &[vec_id, i as u32]);
                            fvals[i] = self.bitcast(self.t_f32, u);
                        }
                    }
                    self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v4f32, &fvals)
                } else {
                    let uv = self.load(self.t_v4u32, shadow_ptr);
                    self.bitcast(self.t_v4f32, uv)
                }
            } else {
                let uv = self.load(self.t_v4u32, shadow_ptr);
                self.bitcast(self.t_v4f32, uv)
            };
            if matches!(
                self.stage,
                ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
            ) && self
                .decls
                .output_regs
                .get(&reg)
                .is_some_and(|o| o.is_sys_pos)
            {
                if let Some(pos_var) = self.out_pos_var {
                    self.emit_void(OP_STORE, &[pos_var, fv]);
                }
            } else if let Some(&bi_var) = self.out_i32_builtin_vars.get(&reg) {
                let s0 = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[fv, 0]);
                let i0 = self.bitcast(self.t_i32, s0);
                self.emit_void(OP_STORE, &[bi_var, i0]);
            } else if let Some(&(mask, base_idx)) = self.decls.clip_dist_out_slots.get(&reg) {
                if let Some(cd_var) = self.clip_dist_out_var {
                    let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
                    let mut off = 0u32;
                    for lane in 0..4u32 {
                        if (mask & (1 << lane)) != 0 {
                            let s = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[fv, lane]);
                            let idx = self.const_u32(base_idx + off);
                            let elem = self.emit(OP_ACCESS_CHAIN, ptr_out_f32, &[cd_var, idx]);
                            self.emit_void(OP_STORE, &[elem, s]);
                            off += 1;
                        }
                    }
                }
            } else if let Some(&(mask, base_idx)) = self.decls.cull_dist_out_slots.get(&reg) {
                if let Some(cd_var) = self.cull_dist_out_var {
                    let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);
                    let mut off = 0u32;
                    for lane in 0..4u32 {
                        if (mask & (1 << lane)) != 0 {
                            let s = self.emit(OP_COMPOSITE_EXTRACT, self.t_f32, &[fv, lane]);
                            let idx = self.const_u32(base_idx + off);
                            let elem = self.emit(OP_ACCESS_CHAIN, ptr_out_f32, &[cd_var, idx]);
                            self.emit_void(OP_STORE, &[elem, s]);
                            off += 1;
                        }
                    }
                }
            } else if let Some(&loc_var) = self.out_loc_vars.get(&reg) {
                self.emit_void(OP_STORE, &[loc_var, fv]);
            }
        }
        if let (Some(dv_shadow), Some(dv_out)) = (self.o_depth_shadow, self.out_depth_var) {
            let du = self.load(self.t_u32, dv_shadow);
            let df = self.bitcast(self.t_f32, du);
            self.emit_void(OP_STORE, &[dv_out, df]);
        }
        if let (Some(mv_shadow), Some(mv_out)) = (self.o_mask_shadow, self.out_sample_mask_var) {
            let mu = self.load(self.t_u32, mv_shadow);
            let c0 = self.const_u32(0);
            let ptr_out_u32 = self.ptr_type(SC_OUTPUT, self.t_u32);
            let elem = self.emit(OP_ACCESS_CHAIN, ptr_out_u32, &[mv_out, c0]);
            self.emit_void(OP_STORE, &[elem, mu]);
        }
        if let (Some(sv_shadow), Some(sv_out)) =
            (self.o_stencil_ref_shadow, self.out_stencil_ref_var)
        {
            let su = self.load(self.t_u32, sv_shadow);
            self.emit_void(OP_STORE, &[sv_out, su]);
        }
        Ok(())
    }

    fn build_float_coord(&mut self, comps: usize, c: [u32; 4]) -> u32 {
        match comps {
            1 => c[0],
            2 => self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v2f32, &[c[0], c[1]]),
            3 => self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v3f32, &[c[0], c[1], c[2]]),
            _ => self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v4f32, &c),
        }
    }

    fn resolve_ray_query_var(&self, rq_id: u32) -> Result<u32, AlError> {
        self.ray_query_vars.get(&rq_id).copied().ok_or_else(|| {
            AlError::parse(
                "shader::dxbc",
                format!("undeclared RayQuery handle {rq_id}"),
            )
        })
    }

    fn sparse_struct_type(&mut self, texel_ty: u32) -> u32 {
        if let Some(&ty) = self.sparse_struct_types.get(&texel_ty) {
            return ty;
        }
        let st = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_TYPE_STRUCT,
            &[st, self.t_u32, texel_ty],
        );
        self.sparse_struct_types.insert(texel_ty, st);
        st
    }

    fn resolve_accel_for_op(&mut self, s_tlas: &Sm5Operand) -> Result<u32, AlError> {
        let t_as = self.t_accel_struct.ok_or_else(|| {
            AlError::parse(
                "shader::dxbc",
                "missing OpTypeAccelerationStructureKHR declaration",
            )
        })?;
        if self.decls.is_sm51 && s_tlas.indices.len() >= 2 {
            let sym_id = s_tlas.indices[0];
            if let Some(&(arr_var, lo)) = self.accel_arr_vars.get(&sym_id) {
                let (idx_u32, is_dyn) = self.resolve_array_elem_idx(s_tlas, lo)?;
                let ptr_as = self.ptr_type(SC_UNIFORM_CONSTANT, t_as);
                let ptr_id = self.emit(OP_ACCESS_CHAIN, ptr_as, &[arr_var, idx_u32]);
                let as_val = self.emit(OP_LOAD, t_as, &[ptr_id]);
                if is_dyn {
                    self.b.dec(ptr_id, DEC_NON_UNIFORM, &[]);
                    self.b.dec(as_val, DEC_NON_UNIFORM, &[]);
                }
                return Ok(as_val);
            }
        }
        let key = Self::resolve_res_key(self.decls.is_sm51, &self.decls.srv_id_space, s_tlas);
        let var_id = *self.accel_vars.get(&key).ok_or_else(|| {
            AlError::parse(
                "shader::dxbc",
                format!(
                    "undeclared RaytracingAccelerationStructure t{} (space {})",
                    key.1, key.0
                ),
            )
        })?;
        Ok(self.load_cached_resource(t_as, var_id))
    }

    fn resolve_sampler_for_op(&mut self, s_samp: &Sm5Operand) -> Result<(u32, bool), AlError> {
        let s_key = Self::resolve_res_key(self.decls.is_sm51, &self.decls.sampler_id_space, s_samp);
        let sym_id = s_samp.indices.first().copied().unwrap_or(0);
        let arr_info = self
            .decls
            .is_sm51
            .then(|| self.decls.sampler_arrays.get(&sym_id).copied())
            .flatten();
        if s_samp.rel_index.is_some() || arr_info.is_some() {
            let heap_var = self.bindless_sampler_var.ok_or_else(|| {
                AlError::parse("shader::dxbc", "missing bindless sampler array variable")
            })?;
            let base_slot = if self.decls.is_sm51 {
                s_samp.indices.get(1).copied().unwrap_or(0)
            } else {
                s_samp.indices.first().copied().unwrap_or(0)
            };
            let arr_lo = arr_info.map_or(0, |(_, lo, _)| lo);
            let base_off = base_slot.saturating_sub(arr_lo);
            let idx_u32 = if let Some(ref rel_op) = s_samp.rel_index {
                let rel_u = self.eval_src_masked(rel_op, RegValKind::U32Raw, 0x1)?[0];
                if base_off != 0 {
                    let c_off = self.const_u32(base_off);
                    self.emit(OP_I_ADD, self.t_u32, &[rel_u, c_off])
                } else {
                    rel_u
                }
            } else {
                self.const_u32(base_off)
            };
            let ptr_samp = self.ptr_type(SC_UNIFORM_CONSTANT, self.t_sampler);
            let ptr_id = self.emit(OP_ACCESS_CHAIN, ptr_samp, &[heap_var, idx_u32]);
            let sv = self.emit(OP_LOAD, self.t_sampler, &[ptr_id]);
            self.b.dec(ptr_id, DEC_NON_UNIFORM, &[]);
            self.b.dec(sv, DEC_NON_UNIFORM, &[]);
            Ok((sv, true))
        } else {
            let samp_var = *self.sampler_vars.get(&s_key).ok_or_else(|| {
                AlError::parse(
                    "shader::dxbc",
                    format!("undeclared sampler s{} (space {})", s_key.1, s_key.0),
                )
            })?;
            Ok((self.load_cached_resource(self.t_sampler, samp_var), false))
        }
    }

    fn resolve_array_elem_idx(
        &mut self,
        op: &Sm5Operand,
        arr_lo: u32,
    ) -> Result<(u32, bool), AlError> {
        let base_slot = if self.decls.is_sm51 {
            op.indices.get(1).copied().unwrap_or(0)
        } else {
            op.indices.first().copied().unwrap_or(0)
        };
        let base_off = base_slot.saturating_sub(arr_lo);
        if let Some(ref rel_op) = op.rel_index {
            let rel_u = self.eval_src_masked(rel_op, RegValKind::U32Raw, 0x1)?[0];
            let idx = if base_off != 0 {
                let c_off = self.const_u32(base_off);
                self.emit(OP_I_ADD, self.t_u32, &[rel_u, c_off])
            } else {
                rel_u
            };
            Ok((idx, true))
        } else {
            Ok((self.const_u32(base_off), false))
        }
    }

    fn resolve_tex_srv_for_op(
        &mut self,
        s_tex: &Sm5Operand,
    ) -> Result<(u32, u32, Option<u32>, Sm5TexDecl, bool), AlError> {
        if self.decls.is_sm51 && s_tex.indices.len() >= 2 {
            let sym_id = s_tex.indices[0];
            if let Some(&(arr_var, t_img, t_sampled, decl, lo)) = self.tex_arr_vars.get(&sym_id) {
                let (idx_u32, is_dyn) = self.resolve_array_elem_idx(s_tex, lo)?;
                let ptr_img = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
                let ptr_id = self.emit(OP_ACCESS_CHAIN, ptr_img, &[arr_var, idx_u32]);
                let img_val = self.emit(OP_LOAD, t_img, &[ptr_id]);
                if is_dyn {
                    self.b.dec(ptr_id, DEC_NON_UNIFORM, &[]);
                    self.b.dec(img_val, DEC_NON_UNIFORM, &[]);
                }
                return Ok((img_val, t_img, t_sampled, decl, is_dyn));
            }
        }
        let t_key = Self::resolve_res_key(self.decls.is_sm51, &self.decls.srv_id_space, s_tex);
        let (tex_var, t_img, t_sampled, decl) = *self.tex_vars.get(&t_key).ok_or_else(|| {
            AlError::parse(
                "shader::dxbc",
                format!("undeclared texture/buffer t{} (space {})", t_key.1, t_key.0),
            )
        })?;
        Ok((
            self.load_cached_resource(t_img, tex_var),
            t_img,
            t_sampled,
            decl,
            false,
        ))
    }

    fn resolve_uav_img_for_op(
        &mut self,
        s_uav: &Sm5Operand,
    ) -> Result<(u32, u32, Sm5TexDecl, bool), AlError> {
        if self.decls.is_sm51 && s_uav.indices.len() >= 2 {
            let sym_id = s_uav.indices[0];
            if let Some(&(arr_var, t_img, decl, lo)) = self.uav_img_arr_vars.get(&sym_id) {
                let (idx_u32, is_dyn) = self.resolve_array_elem_idx(s_uav, lo)?;
                let ptr_img = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
                let ptr_id = self.emit(OP_ACCESS_CHAIN, ptr_img, &[arr_var, idx_u32]);
                let img_val = self.emit(OP_LOAD, t_img, &[ptr_id]);
                if is_dyn {
                    self.b.dec(ptr_id, DEC_NON_UNIFORM, &[]);
                    self.b.dec(img_val, DEC_NON_UNIFORM, &[]);
                }
                return Ok((img_val, t_img, decl, is_dyn));
            }
        }
        let u_key = Self::resolve_res_key(self.decls.is_sm51, &self.decls.uav_id_space, s_uav);
        let (uav_var, t_img, decl) = *self.uav_img_vars.get(&u_key).ok_or_else(|| {
            AlError::parse(
                "shader::dxbc",
                format!("undeclared typed UAV u{} (space {})", u_key.1, u_key.0),
            )
        })?;
        Ok((self.load(t_img, uav_var), t_img, decl, false))
    }

    fn emit_buf_word_idx(
        &mut self,
        addr_lane: CachedLane,
        s_addr: &Sm5Operand,
        off_lane: CachedLane,
        s_off: &Sm5Operand,
        stride_words: u32,
        stride_bytes: u32,
    ) -> Result<(Option<u32>, u32), AlError> {
        if stride_bytes > 0 && stride_bytes % 4 != 0 {
            let const_word = match (addr_lane.const_bits, off_lane.const_bits) {
                (Some(a), Some(bo)) => Some(a.wrapping_mul(stride_bytes).wrapping_add(bo) >> 2),
                _ => None,
            };
            let word_id = if let Some(bw) = const_word {
                self.const_u32(bw)
            } else {
                let addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                let cs = self.const_u32(stride_bytes);
                let byte_base = self.emit(OP_I_MUL, self.t_u32, &[addr, cs]);
                let byte_off = self.eval_src_masked(s_off, RegValKind::U32Raw, 0x1)?[0];
                let byte_addr = self.emit(OP_I_ADD, self.t_u32, &[byte_base, byte_off]);
                let c2 = self.const_u32(2);
                self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2])
            };
            return Ok((const_word, word_id));
        }
        let elem_base = addr_lane
            .const_bits
            .map(|addr_c| addr_c.wrapping_mul(stride_words));
        let const_word_off = off_lane.const_bits.map(|b| b >> 2);
        let base_word = match (elem_base, const_word_off) {
            (Some(eb), Some(wo)) => Some(eb.wrapping_add(wo)),
            _ => None,
        };
        let base_word_id = if let Some(bw) = base_word {
            self.const_u32(bw)
        } else {
            let eb_id = if let Some(eb) = elem_base {
                self.const_u32(eb)
            } else {
                let addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                if stride_words == 1 {
                    addr
                } else {
                    let c_stride = self.const_u32(stride_words);
                    self.emit(OP_I_MUL, self.t_u32, &[addr, c_stride])
                }
            };
            if let Some(wo) = const_word_off {
                if wo == 0 {
                    eb_id
                } else {
                    let c_wo = self.const_u32(wo);
                    self.emit(OP_I_ADD, self.t_u32, &[eb_id, c_wo])
                }
            } else {
                let byte_off = self.eval_src_masked(s_off, RegValKind::U32Raw, 0x1)?[0];
                let c2 = self.const_u32(2);
                let word_off = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_off, c2]);
                self.emit(OP_I_ADD, self.t_u32, &[eb_id, word_off])
            }
        };
        Ok((base_word, base_word_id))
    }

    fn resolve_struct_srv_info(&mut self, s_res: &Sm5Operand) -> Result<ResolvedBufInfo, AlError> {
        if self.decls.is_sm51 && s_res.indices.len() >= 2 {
            let sym_id = s_res.indices[0];
            if let Some(&(arr_var, _ptr_block, stride_words, lo, is_raw)) =
                self.struct_srv_arr_vars.get(&sym_id)
            {
                let stride_bytes = self
                    .decls
                    .struct_srv_arrays
                    .get(&sym_id)
                    .map_or(stride_words.saturating_mul(4), |d| d.3);
                let ai = self.resolve_array_elem_idx(s_res, lo)?;
                return Ok(ResolvedBufInfo {
                    var_id: arr_var,
                    arr_idx: Some(ai),
                    stride_words,
                    stride_bytes,
                    is_vec4: false,
                    is_raw,
                });
            }
        }
        let key = Self::resolve_res_key(self.decls.is_sm51, &self.decls.srv_id_space, s_res);
        let &(v, sw, v4) = self.struct_srv_vars.get(&key).ok_or_else(|| {
            AlError::parse(
                "shader::dxbc",
                format!("undeclared structured SRV t{} (space {})", key.1, key.0),
            )
        })?;
        let stride_bytes = self
            .decls
            .struct_srvs
            .get(&key)
            .copied()
            .unwrap_or_else(|| sw.saturating_mul(if v4 { 16 } else { 4 }));
        Ok(ResolvedBufInfo {
            var_id: v,
            arr_idx: None,
            stride_words: sw,
            stride_bytes,
            is_vec4: v4,
            is_raw: self.decls.raw_srvs.contains(&key),
        })
    }

    fn resolve_uav_buf_info(&mut self, s_res: &Sm5Operand) -> Result<ResolvedBufInfo, AlError> {
        if self.decls.is_sm51 && s_res.indices.len() >= 2 {
            let sym_id = s_res.indices[0];
            if let Some(&(arr_var, _ptr_block, stride_words, lo, is_raw)) =
                self.uav_buf_arr_vars.get(&sym_id)
            {
                let stride_bytes = self
                    .decls
                    .uav_buf_arrays
                    .get(&sym_id)
                    .map_or(stride_words.saturating_mul(4), |d| d.3);
                let ai = self.resolve_array_elem_idx(s_res, lo)?;
                return Ok(ResolvedBufInfo {
                    var_id: arr_var,
                    arr_idx: Some(ai),
                    stride_words,
                    stride_bytes,
                    is_vec4: false,
                    is_raw,
                });
            }
        }
        let key = Self::resolve_res_key(self.decls.is_sm51, &self.decls.uav_id_space, s_res);
        let &(v, sw) = self.uav_vars.get(&key).ok_or_else(|| {
            AlError::parse(
                "shader::dxbc",
                format!("undeclared structured UAV u{} (space {})", key.1, key.0),
            )
        })?;
        let stride_bytes = self
            .decls
            .uav_strides
            .get(&key)
            .copied()
            .unwrap_or_else(|| sw.saturating_mul(4));
        Ok(ResolvedBufInfo {
            var_id: v,
            arr_idx: None,
            stride_words: sw,
            stride_bytes,
            is_vec4: false,
            is_raw: self.decls.raw_uavs.contains(&key),
        })
    }

    fn resolve_atomic_ptr(
        &mut self,
        s_res: &Sm5Operand,
        s_addr: &Sm5Operand,
    ) -> Result<(u32, u32, bool), AlError> {
        let c0 = self.const_u32(0);
        let c2 = self.const_u32(2);
        match s_res.reg_type {
            Sm5RegType::UnorderedAccessView => {
                if let Ok(b) = self.resolve_uav_buf_info(s_res) {
                    let word_idx = if b.is_raw {
                        let byte_addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                        self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2])
                    } else if b.stride_bytes > 0 && b.stride_bytes % 4 != 0 {
                        let addr_c = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x3)?;
                        let cs = self.const_u32(b.stride_bytes);
                        let byte_base = self.emit(OP_I_MUL, self.t_u32, &[addr_c[0], cs]);
                        let byte_addr = self.emit(OP_I_ADD, self.t_u32, &[byte_base, addr_c[1]]);
                        self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2])
                    } else {
                        let addr_c = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x3)?;
                        let base = if b.stride_words == 1 {
                            addr_c[0]
                        } else {
                            let cs = self.const_u32(b.stride_words);
                            self.emit(OP_I_MUL, self.t_u32, &[addr_c[0], cs])
                        };
                        let woff = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[addr_c[1], c2]);
                        self.emit(OP_I_ADD, self.t_u32, &[base, woff])
                    };
                    let ptr_u32 = self.ptr_type(SC_STORAGE_BUFFER, self.t_u32);
                    let ptr = if let Some((ai, is_dyn)) = b.arr_idx {
                        let p = self.emit(OP_ACCESS_CHAIN, ptr_u32, &[b.var_id, ai, c0, word_idx]);
                        if is_dyn {
                            self.b.dec(p, DEC_NON_UNIFORM, &[]);
                        }
                        p
                    } else {
                        self.emit(OP_ACCESS_CHAIN, ptr_u32, &[b.var_id, c0, word_idx])
                    };
                    Ok((ptr, self.const_u32(SCOPE_DEVICE), false))
                } else {
                    let key =
                        Self::resolve_res_key(self.decls.is_sm51, &self.decls.uav_id_space, s_res);
                    let (img_ptr_var, decl) = if let Some(&(v, _, d)) = self.uav_img_vars.get(&key)
                    {
                        (v, d)
                    } else if let Some(&(arr_var, t_img, d, lo)) = s_res
                        .indices
                        .first()
                        .and_then(|sym| self.uav_img_arr_vars.get(sym))
                    {
                        let (idx_u32, is_dyn) = self.resolve_array_elem_idx(s_res, lo)?;
                        let ptr_img = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
                        let p = self.emit(OP_ACCESS_CHAIN, ptr_img, &[arr_var, idx_u32]);
                        if is_dyn {
                            self.b.dec(p, DEC_NON_UNIFORM, &[]);
                        }
                        (p, d)
                    } else {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("undeclared UAV u{} (space {}) for atomic", key.1, key.0),
                        ));
                    };
                    let coord_c =
                        self.eval_src_masked(s_addr, RegValKind::S32, int_coord_mask(decl.dim))?;
                    let coord = self.build_int_coord(decl.dim, coord_c);
                    let (comp_ty, _) = self.ret_vec4_ty(decl.ret);
                    let ptr_img_texel = self.ptr_type(11 /* Image */, comp_ty);
                    let ptr = self.emit(
                        OP_IMAGE_TEXEL_POINTER,
                        ptr_img_texel,
                        &[img_ptr_var, coord, c0],
                    );
                    let is_signed_ptr = decl.ret == Sm5RetKind::S32;
                    Ok((ptr, self.const_u32(SCOPE_DEVICE), is_signed_ptr))
                }
            }
            Sm5RegType::ThreadGroupSharedMemory => {
                let slot = s_res.indices.first().copied().unwrap_or(0);
                let &(var_id, stride_words) = self.tgsm_vars.get(&slot).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("undeclared TGSM g{slot} for atomic"),
                    )
                })?;
                let is_raw = self.decls.raw_tgsms.contains(&slot);
                let stride_bytes = self
                    .decls
                    .tgsm_decls
                    .get(&slot)
                    .map_or(stride_words.saturating_mul(4), |&(s, _)| s);
                let word_idx = if is_raw {
                    let byte_addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                    self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2])
                } else if stride_bytes > 0 && stride_bytes % 4 != 0 {
                    let addr_c = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x3)?;
                    let cs = self.const_u32(stride_bytes);
                    let byte_base = self.emit(OP_I_MUL, self.t_u32, &[addr_c[0], cs]);
                    let byte_addr = self.emit(OP_I_ADD, self.t_u32, &[byte_base, addr_c[1]]);
                    self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c2])
                } else {
                    let addr_c = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x3)?;
                    let base = if stride_words == 1 {
                        addr_c[0]
                    } else {
                        let cs = self.const_u32(stride_words);
                        self.emit(OP_I_MUL, self.t_u32, &[addr_c[0], cs])
                    };
                    let woff = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[addr_c[1], c2]);
                    self.emit(OP_I_ADD, self.t_u32, &[base, woff])
                };
                let ptr_u32 = self.ptr_type(SC_WORKGROUP, self.t_u32);
                let ptr = self.emit(OP_ACCESS_CHAIN, ptr_u32, &[var_id, word_idx]);
                Ok((ptr, self.const_u32(SCOPE_WORKGROUP), false))
            }
            other => Err(AlError::parse(
                "shader::dxbc",
                format!("unsupported atomic target operand {other:?}"),
            )),
        }
    }

    fn ensure_v2u32_type(&mut self) -> u32 {
        if self.t_v2u32 != 0 {
            return self.t_v2u32;
        }
        let t = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_TYPE_VECTOR,
            &[t, self.t_u32, 2],
        );
        self.t_v2u32 = t;
        t
    }

    fn ensure_u64_type(&mut self) -> u32 {
        if self.t_u64 != 0 {
            return self.t_u64;
        }
        self.b.cap(CAP_INT64);
        let t = self.b.alloc();
        SpvBuilder::push_inst(&mut self.b.types_globals, OP_TYPE_INT, &[t, 64, 0]);
        self.t_u64 = t;
        t
    }

    fn ensure_i64_type(&mut self) -> u32 {
        if self.t_i64 != 0 {
            return self.t_i64;
        }
        self.b.cap(CAP_INT64);
        let t = self.b.alloc();
        SpvBuilder::push_inst(&mut self.b.types_globals, OP_TYPE_INT, &[t, 64, 1]);
        self.t_i64 = t;
        t
    }

    fn ensure_ssbo_u64_type(&mut self) -> (u32, u32) {
        let t_u64 = self.ensure_u64_type();
        let t_rt_arr = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[t_rt_arr, t_u64],
        );
        self.b.dec(t_rt_arr, DEC_ARRAY_STRIDE, &[8]);
        let t_ssbo = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_TYPE_STRUCT,
            &[t_ssbo, t_rt_arr],
        );
        self.b.dec(t_ssbo, DEC_BLOCK, &[]);
        self.b.member_dec(t_ssbo, 0, DEC_OFFSET, &[0]);
        let ptr_ssbo = self.ptr_type(SC_STORAGE_BUFFER, t_ssbo);
        (t_ssbo, ptr_ssbo)
    }

    fn const_u64(&mut self, val: u64) -> u32 {
        if let Some(&id) = self.const_u64_cache.get(&val) {
            return id;
        }
        let t_u64 = self.ensure_u64_type();
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_CONSTANT,
            &[t_u64, id, val as u32, (val >> 32) as u32],
        );
        self.const_u64_cache.insert(val, id);
        id
    }

    fn ensure_f64_type(&mut self) -> u32 {
        if self.t_f64 != 0 {
            return self.t_f64;
        }
        self.b.cap(CAP_FLOAT64);
        let t = self.b.alloc();
        SpvBuilder::push_inst(&mut self.b.types_globals, OP_TYPE_FLOAT, &[t, 64]);
        self.t_f64 = t;
        t
    }

    fn ensure_f16_type(&mut self) -> u32 {
        if self.t_f16 != 0 {
            return self.t_f16;
        }
        self.b.cap(CAP_FLOAT16);
        let t = self.b.alloc();
        SpvBuilder::push_inst(&mut self.b.types_globals, OP_TYPE_FLOAT, &[t, 16]);
        self.t_f16 = t;
        t
    }

    fn ensure_i16_type(&mut self) -> u32 {
        if self.t_i16 != 0 {
            return self.t_i16;
        }
        self.b.cap(CAP_INT16);
        let t = self.b.alloc();
        SpvBuilder::push_inst(&mut self.b.types_globals, OP_TYPE_INT, &[t, 16, 1]);
        self.t_i16 = t;
        t
    }

    fn ensure_u16_type(&mut self) -> u32 {
        if self.t_u16 != 0 {
            return self.t_u16;
        }
        self.b.cap(CAP_INT16);
        let t = self.b.alloc();
        SpvBuilder::push_inst(&mut self.b.types_globals, OP_TYPE_INT, &[t, 16, 0]);
        self.t_u16 = t;
        t
    }

    fn const_f64_bits(&mut self, bits: u64) -> u32 {
        if let Some(&id) = self.const_f64_cache.get(&bits) {
            return id;
        }
        let t_f64 = self.ensure_f64_type();
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_CONSTANT,
            &[t_f64, id, bits as u32, (bits >> 32) as u32],
        );
        self.const_f64_cache.insert(bits, id);
        id
    }

    fn emit_wave_multi_prefix_loop(
        &mut self,
        val: u32,
        mask_words: [u32; 4],
        op_ty: u32,
        op_kind: u32,
        is_float: bool,
        acc_var: u32,
    ) -> u32 {
        let init_id = if is_float && op_ty == self.t_f32 {
            if op_kind == 4 {
                self.const_f32_as_f32(1.0)
            } else {
                self.const_f32_as_f32(0.0)
            }
        } else if is_float {
            if op_kind == 4 {
                self.const_f64_bits(1.0f64.to_bits())
            } else {
                self.const_f64_bits(0.0f64.to_bits())
            }
        } else if op_ty == self.t_u64 && self.t_u64 != 0 {
            match op_kind {
                4 => self.const_u64(1),
                1 => self.const_u64(u64::MAX),
                _ => self.const_u64(0),
            }
        } else {
            match op_kind {
                4 => self.const_u32(1),
                1 => self.const_u32(u32::MAX),
                _ => self.const_u32(0),
            }
        };
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c_all = self.const_u32(u32::MAX);
        let c_true = self.const_bool(true);
        let scope = self.const_u32(SCOPE_SUBGROUP);
        let rem_var = self.wmp_rem_var;

        let lane_id = if let Some(lv) = self.in_subgroup_local_id {
            self.load(self.t_u32, lv)
        } else {
            c0
        };
        let active_bal = self.emit(OP_GROUP_NON_UNIFORM_BALLOT, self.t_v4u32, &[scope, c_true]);

        self.flush_and_invalidate_reg_cache();
        self.emit_void(OP_STORE, &[acc_var, init_id]);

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

        for (word_idx, &mask_word) in mask_words.iter().enumerate() {
            let word_base = self.const_u32((word_idx as u32) * 32);
            let word_next = self.const_u32(((word_idx as u32) + 1) * 32);
            let active_word = self.emit(
                OP_COMPOSITE_EXTRACT,
                self.t_u32,
                &[active_bal, word_idx as u32],
            );
            let ge_next = self.emit(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[lane_id, word_next]);
            let lt_base = self.emit(OP_U_LESS_THAN, self.t_bool, &[lane_id, word_base]);
            let rel_raw = self.emit(OP_I_SUB, self.t_u32, &[lane_id, word_base]);
            let rel_lo = self.emit(OP_SELECT, self.t_u32, &[lt_base, c0, rel_raw]);
            let safe_rel = self.emit(OP_SELECT, self.t_u32, &[ge_next, c0, rel_lo]);
            let bit = self.emit(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[c1, safe_rel]);
            let lt_mid = self.emit(OP_I_SUB, self.t_u32, &[bit, c1]);
            let lt_a = self.emit(OP_SELECT, self.t_u32, &[lt_base, c0, lt_mid]);
            let lt_mask = self.emit(OP_SELECT, self.t_u32, &[ge_next, c_all, lt_a]);
            let ma = self.emit(OP_BITWISE_AND, self.t_u32, &[mask_word, active_word]);
            let init_rem = self.emit(OP_BITWISE_AND, self.t_u32, &[ma, lt_mask]);
            self.emit_void(OP_STORE, &[rem_var, init_rem]);

            let header_lbl = self.b.alloc();
            let body_lbl = self.b.alloc();
            let cont_lbl = self.b.alloc();
            let merge_lbl = self.b.alloc();

            self.emit_void(OP_BRANCH, &[header_lbl]);
            self.emit_void(OP_LABEL, &[header_lbl]);
            let rem = self.load(self.t_u32, rem_var);
            let has_bit = self.emit(OP_I_NOT_EQUAL, self.t_bool, &[rem, c0]);
            let any_rem = self.emit(OP_GROUP_NON_UNIFORM_ANY, self.t_bool, &[scope, has_bit]);
            self.emit_void(OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
            self.emit_void(OP_BRANCH_CONDITIONAL, &[any_rem, body_lbl, merge_lbl]);

            self.emit_void(OP_LABEL, &[body_lbl]);
            let lsb = self.glsl(GLSL_FIND_I_LSB, self.t_i32, &[rem]);
            let lsb_u = self.bitcast(self.t_u32, lsb);
            let abs_lane = self.emit(OP_I_ADD, self.t_u32, &[lsb_u, word_base]);
            let src_lane = self.emit(OP_SELECT, self.t_u32, &[has_bit, abs_lane, lane_id]);
            let shuffled = self.emit(OP_GROUP_NON_UNIFORM_SHUFFLE, op_ty, &[scope, val, src_lane]);
            let cur_acc = self.load(op_ty, acc_var);
            let combined = self.emit(combine_op, op_ty, &[cur_acc, shuffled]);
            let next_acc = self.emit(OP_SELECT, op_ty, &[has_bit, combined, cur_acc]);
            self.emit_void(OP_STORE, &[acc_var, next_acc]);
            let rem_minus_1 = self.emit(OP_I_SUB, self.t_u32, &[rem, c1]);
            let cleared = self.emit(OP_BITWISE_AND, self.t_u32, &[rem, rem_minus_1]);
            let next_rem = self.emit(OP_SELECT, self.t_u32, &[has_bit, cleared, rem]);
            self.emit_void(OP_STORE, &[rem_var, next_rem]);
            self.emit_void(OP_BRANCH, &[cont_lbl]);

            self.emit_void(OP_LABEL, &[cont_lbl]);
            self.emit_void(OP_BRANCH, &[header_lbl]);

            self.emit_void(OP_LABEL, &[merge_lbl]);
        }

        self.load(op_ty, acc_var)
    }

    fn pack_u64(&mut self, lo: u32, hi: u32) -> u32 {
        let t_u64 = self.ensure_u64_type();
        let lo64 = self.emit(OP_U_CONVERT, t_u64, &[lo]);
        let hi64 = self.emit(OP_U_CONVERT, t_u64, &[hi]);
        let c32 = self.const_u32(32);
        let hi_sh = self.emit(OP_SHIFT_LEFT_LOGICAL, t_u64, &[hi64, c32]);
        self.emit(OP_BITWISE_OR, t_u64, &[lo64, hi_sh])
    }

    fn unpack_u64(&mut self, v64: u32) -> (u32, u32) {
        let t_u64 = self.ensure_u64_type();
        let lo = self.emit(OP_U_CONVERT, self.t_u32, &[v64]);
        let c32 = self.const_u32(32);
        let hi64 = self.emit(OP_SHIFT_RIGHT_LOGICAL, t_u64, &[v64, c32]);
        let hi = self.emit(OP_U_CONVERT, self.t_u32, &[hi64]);
        (lo, hi)
    }

    fn load_tgsm_u64_word(&mut self, var_id: u32, word_idx: u32) -> u32 {
        let t_u64 = self.ensure_u64_type();
        let c1 = self.const_u32(1);
        let c5 = self.const_u32(5);
        let e64 = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[word_idx, c1]);
        let ptr_u64 = self.ptr_type(SC_WORKGROUP, t_u64);
        let p = self.emit(OP_ACCESS_CHAIN, ptr_u64, &[var_id, e64]);
        let v64 = self.load(t_u64, p);
        let half = self.emit(OP_BITWISE_AND, self.t_u32, &[word_idx, c1]);
        let sh = self.emit(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[half, c5]);
        let shifted = self.emit(OP_SHIFT_RIGHT_LOGICAL, t_u64, &[v64, sh]);
        self.emit(OP_U_CONVERT, self.t_u32, &[shifted])
    }

    fn store_tgsm_u64_word(&mut self, var_id: u32, word_idx: u32, word_val: u32) {
        let t_u64 = self.ensure_u64_type();
        let c1 = self.const_u32(1);
        let c5 = self.const_u32(5);
        let e64 = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[word_idx, c1]);
        let ptr_u64 = self.ptr_type(SC_WORKGROUP, t_u64);
        let p = self.emit(OP_ACCESS_CHAIN, ptr_u64, &[var_id, e64]);
        let cur = self.load(t_u64, p);
        let half = self.emit(OP_BITWISE_AND, self.t_u32, &[word_idx, c1]);
        let sh = self.emit(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[half, c5]);
        let mask_lo = self.const_u64(0xFFFF_FFFF);
        let clear_bits = self.emit(OP_SHIFT_LEFT_LOGICAL, t_u64, &[mask_lo, sh]);
        let all1 = self.const_u64(u64::MAX);
        let keep_mask = self.emit(OP_BITWISE_XOR, t_u64, &[clear_bits, all1]);
        let cleared = self.emit(OP_BITWISE_AND, t_u64, &[cur, keep_mask]);
        let w64 = self.emit(OP_U_CONVERT, t_u64, &[word_val]);
        let ins = self.emit(OP_SHIFT_LEFT_LOGICAL, t_u64, &[w64, sh]);
        let next = self.emit(OP_BITWISE_OR, t_u64, &[cleared, ins]);
        self.emit_void(OP_STORE, &[p, next]);
    }

    fn resolve_atomic64_ptr(
        &mut self,
        s_res: &Sm5Operand,
        s_addr: &Sm5Operand,
    ) -> Result<(u32, u32, u32), AlError> {
        let t_u64 = self.ensure_u64_type();
        let c0 = self.const_u32(0);
        let c3 = self.const_u32(3);
        match s_res.reg_type {
            Sm5RegType::UnorderedAccessView => {
                let key =
                    Self::resolve_res_key(self.decls.is_sm51, &self.decls.uav_id_space, s_res);
                if let Some(&(var64, stride_words)) = self.uav_buf_u64_vars.get(&key) {
                    let is_raw = self.decls.raw_uavs.contains(&key);
                    let elem64_idx = if is_raw {
                        let byte_addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                        self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c3])
                    } else {
                        let addr_c = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x3)?;
                        let c2 = self.const_u32(2);
                        let base_words = if stride_words == 1 {
                            addr_c[0]
                        } else {
                            let cs = self.const_u32(stride_words);
                            self.emit(OP_I_MUL, self.t_u32, &[addr_c[0], cs])
                        };
                        let woff = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[addr_c[1], c2]);
                        let total_words = self.emit(OP_I_ADD, self.t_u32, &[base_words, woff]);
                        let c1 = self.const_u32(1);
                        self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[total_words, c1])
                    };
                    let ptr_u64 = self.ptr_type(SC_STORAGE_BUFFER, t_u64);
                    let ptr = self.emit(OP_ACCESS_CHAIN, ptr_u64, &[var64, c0, elem64_idx]);
                    Ok((ptr, self.const_u32(SCOPE_DEVICE), t_u64))
                } else {
                    let (img_ptr_var, decl) = if let Some(&(v, _, d)) = self.uav_img_vars.get(&key)
                    {
                        (v, d)
                    } else if let Some(&(arr_var, t_img, d, lo)) = s_res
                        .indices
                        .first()
                        .and_then(|sym| self.uav_img_arr_vars.get(sym))
                    {
                        let (idx_u32, is_dyn) = self.resolve_array_elem_idx(s_res, lo)?;
                        let ptr_img = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
                        let p = self.emit(OP_ACCESS_CHAIN, ptr_img, &[arr_var, idx_u32]);
                        if is_dyn {
                            self.b.dec(p, DEC_NON_UNIFORM, &[]);
                        }
                        (p, d)
                    } else {
                        return Err(AlError::parse(
                            "shader::dxbc",
                            format!("missing u64 UAV view for u{} space {}", key.1, key.0),
                        ));
                    };
                    let coord_c =
                        self.eval_src_masked(s_addr, RegValKind::S32, int_coord_mask(decl.dim))?;
                    let coord = self.build_int_coord(decl.dim, coord_c);
                    let elem_ty = if decl.ret == Sm5RetKind::S32 {
                        self.ensure_i64_type()
                    } else {
                        self.ensure_u64_type()
                    };
                    let ptr_img_texel = self.ptr_type(11 /* Image */, elem_ty);
                    let ptr = self.emit(
                        OP_IMAGE_TEXEL_POINTER,
                        ptr_img_texel,
                        &[img_ptr_var, coord, c0],
                    );
                    Ok((ptr, self.const_u32(SCOPE_DEVICE), elem_ty))
                }
            }
            Sm5RegType::ThreadGroupSharedMemory => {
                let slot = s_res.indices.first().copied().unwrap_or(0);
                let &(var64, stride_words) = self.tgsm_u64_vars.get(&slot).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("undeclared u64 TGSM g{slot} for atomic64"),
                    )
                })?;
                let is_raw = self.decls.raw_tgsms.contains(&slot);
                let elem64_idx = if is_raw {
                    let byte_addr = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x1)?[0];
                    self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[byte_addr, c3])
                } else {
                    let addr_c = self.eval_src_masked(s_addr, RegValKind::U32Raw, 0x3)?;
                    let c2 = self.const_u32(2);
                    let base_words = if stride_words == 1 {
                        addr_c[0]
                    } else {
                        let cs = self.const_u32(stride_words);
                        self.emit(OP_I_MUL, self.t_u32, &[addr_c[0], cs])
                    };
                    let woff = self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[addr_c[1], c2]);
                    let total_words = self.emit(OP_I_ADD, self.t_u32, &[base_words, woff]);
                    let c1 = self.const_u32(1);
                    self.emit(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[total_words, c1])
                };
                let ptr_u64 = self.ptr_type(SC_WORKGROUP, t_u64);
                let ptr = self.emit(OP_ACCESS_CHAIN, ptr_u64, &[var64, elem64_idx]);
                Ok((ptr, self.const_u32(SCOPE_WORKGROUP), t_u64))
            }
            other => Err(AlError::parse(
                "shader::dxbc",
                format!("unsupported atomic64 target operand {other:?}"),
            )),
        }
    }

    fn get_or_alloc_rt_sample_count_spec_const(&mut self) -> u32 {
        if let Some(id) = self.rt_sample_count_spec_id {
            return id;
        }
        let id = self.b.alloc();
        SpvBuilder::push_inst(
            &mut self.b.types_globals,
            OP_SPEC_CONSTANT,
            &[self.t_u32, id, 1],
        );
        self.b.dec(id, DEC_SPEC_ID, &[0]);
        self.rt_sample_count_spec_id = Some(id);
        id
    }

    // Spec: D3D11/D3D12 Standard Multisample Pattern (integer grid coordinates in [-8, 7] / 16.0).
    fn emit_standard_msaa_sample_pos(
        &mut self,
        sample_count_u: u32,
        sample_idx_u: u32,
    ) -> (u32, u32) {
        let emit_table_lookup = |this: &mut Self, table: &[(i32, i32)]| -> (u32, u32) {
            let mut cur_x = this.const_f32_as_f32(table[0].0 as f32 / 16.0);
            let mut cur_y = this.const_f32_as_f32(table[0].1 as f32 / 16.0);
            for (i, &(ix, iy)) in table.iter().enumerate().skip(1) {
                let idx_c = this.const_u32(i as u32);
                let eq = this.emit(OP_I_EQUAL, this.t_bool, &[sample_idx_u, idx_c]);
                let tx = this.const_f32_as_f32(ix as f32 / 16.0);
                let ty = this.const_f32_as_f32(iy as f32 / 16.0);
                cur_x = this.emit(OP_SELECT, this.t_f32, &[eq, tx, cur_x]);
                cur_y = this.emit(OP_SELECT, this.t_f32, &[eq, ty, cur_y]);
            }
            (cur_x, cur_y)
        };
        let mut out_x = self.const_f32_as_f32(0.0);
        let mut out_y = self.const_f32_as_f32(0.0);
        for (cnt, table) in [
            (2u32, MSAA_STANDARD_POS_2),
            (4, MSAA_STANDARD_POS_4),
            (8, MSAA_STANDARD_POS_8),
            (16, MSAA_STANDARD_POS_16),
        ] {
            let (tx, ty) = emit_table_lookup(self, table);
            let cnt_c = self.const_u32(cnt);
            let is_cnt = self.emit(OP_I_EQUAL, self.t_bool, &[sample_count_u, cnt_c]);
            out_x = self.emit(OP_SELECT, self.t_f32, &[is_cnt, tx, out_x]);
            out_y = self.emit(OP_SELECT, self.t_f32, &[is_cnt, ty, out_y]);
        }
        (out_x, out_y)
    }

    fn build_int_coord(&mut self, dim: Sm5ResDim, c: [u32; 4]) -> u32 {
        match dim {
            Sm5ResDim::Buffer | Sm5ResDim::Tex1D => c[0],
            Sm5ResDim::Tex2D | Sm5ResDim::Tex2DMS | Sm5ResDim::Tex1DArray => {
                self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v2i32, &[c[0], c[1]])
            }
            Sm5ResDim::Tex3D
            | Sm5ResDim::TexCube
            | Sm5ResDim::Tex2DArray
            | Sm5ResDim::Tex2DMSArray => {
                self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v3i32, &[c[0], c[1], c[2]])
            }
            Sm5ResDim::TexCubeArray => self.emit(OP_COMPOSITE_CONSTRUCT, self.t_v4i32, &c),
        }
    }

    fn decode_sample_const_offset(&mut self, raw_words: &[u32], dim: Sm5ResDim) -> Option<u32> {
        let comps = dim.offset_comps()?;
        let op_tok = *raw_words.first()?;
        if (op_tok >> 31) == 0 {
            return None;
        }
        let mut cursor = 1usize;
        let mut more = true;
        while more && cursor < raw_words.len() {
            let ext = raw_words[cursor];
            cursor += 1;
            more = (ext >> 31) != 0;
            if (ext & 0x3F) == 1 && ((ext >> 9) & 0xFFF) != 0 {
                let sext4 = |nib: u32| -> i32 {
                    let v = (nib & 0xF) as i32;
                    if v >= 8 {
                        v - 16
                    } else {
                        v
                    }
                };
                let vals = [sext4(ext >> 9), sext4(ext >> 13), sext4(ext >> 17)];
                return Some(self.const_ivec_global(comps, vals));
            }
        }
        None
    }
}

fn ops1(insn: &Sm5Instruction) -> Result<(&Sm5Operand,), AlError> {
    let a = insn
        .operands
        .first()
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 0"))?;
    Ok((a,))
}

fn ops2(insn: &Sm5Instruction) -> Result<(&Sm5Operand, &Sm5Operand), AlError> {
    let a = insn
        .operands
        .first()
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 0"))?;
    let b = insn
        .operands
        .get(1)
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 1"))?;
    Ok((a, b))
}

fn ops3(insn: &Sm5Instruction) -> Result<(&Sm5Operand, &Sm5Operand, &Sm5Operand), AlError> {
    let a = insn
        .operands
        .first()
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 0"))?;
    let b = insn
        .operands
        .get(1)
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 1"))?;
    let c = insn
        .operands
        .get(2)
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 2"))?;
    Ok((a, b, c))
}

fn ops4(
    insn: &Sm5Instruction,
) -> Result<(&Sm5Operand, &Sm5Operand, &Sm5Operand, &Sm5Operand), AlError> {
    let a = insn
        .operands
        .first()
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 0"))?;
    let b = insn
        .operands
        .get(1)
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 1"))?;
    let c = insn
        .operands
        .get(2)
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 2"))?;
    let d = insn
        .operands
        .get(3)
        .ok_or_else(|| AlError::parse("shader::dxbc", "missing operand 3"))?;
    Ok((a, b, c, d))
}

/// Output produced by direct SM5 -> SPIR-V lowering.
#[derive(Debug, Clone)]
pub struct Sm5LoweredOutput {
    pub stage: ShaderStage,
    pub lowered_ops: usize,
    pub spirv: SpirvCompileResult,
    pub bindings: Vec<DxbcSpirvBinding>,
    pub workgroup_size: [u32; 3],
}

/// Compiles a parsed SM4/SM5 [`DxbcContainer`] directly into validated Vulkan 1.4 / SPIR-V 1.5 bytecode.
pub fn lower_sm5_dxbc_to_spirv(
    container: &DxbcContainer,
    name: &str,
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<Sm5LoweredOutput, AlError> {
    lower_sm5_dxbc_to_spirv_with_options(
        container,
        name,
        wave_target,
        Sm5LowerOptions::default(),
        recorder,
    )
}

/// Compiles a parsed SM4/SM5 [`DxbcContainer`] into validated SPIR-V 1.5 bytecode with explicit lowering options.
pub fn lower_sm5_dxbc_to_spirv_with_options(
    container: &DxbcContainer,
    name: &str,
    wave_target: WaveTarget,
    options: Sm5LowerOptions,
    recorder: Option<&FlightRecorder>,
) -> Result<Sm5LoweredOutput, AlError> {
    let t0 = Instant::now();
    let prog = container.sm5_program.as_ref().ok_or_else(|| {
        if container.dxil_info.is_some() {
            AlError::new(
                ErrorKind::Unsupported,
                "shader::dxbc",
                "DXIL bitcode lowering requires SM5 SHEX/SHDR fallback or DXIL IR decoder",
            )
        } else {
            AlError::parse("shader::dxbc", "DXBC container missing SHEX/SHDR chunk")
        }
    })?;

    let stage = prog.stage.to_shader_stage().map_err(|msg| {
        AlError::new(
            ErrorKind::Unsupported,
            "shader::dxbc",
            format!("DXBC stage `{msg}` not supported for SPIR-V lowering"),
        )
    })?;

    let decls = collect_decls(container, prog)?;
    let bindings = bindings_from_decls(&decls);
    let wg = decls.workgroup_size;

    let mut ctx = LowerCtx::new(stage, &decls, options);
    let lowered_ops = ctx.lower_instructions(&prog.instructions)?;
    let words = crate::spv_opt::optimize_spirv(ctx.b.finish())?;
    let validation = validate_spirv(&words)?;

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert("shader".to_owned(), TelemetryValue::Str(name.to_owned()));
        fields.insert(
            "stage".to_owned(),
            TelemetryValue::Str(format!("{stage:?}")),
        );
        fields.insert(
            "sm5_insns".to_owned(),
            TelemetryValue::U64(prog.instructions.len() as u64),
        );
        fields.insert(
            "lowered_ops".to_owned(),
            TelemetryValue::U64(lowered_ops as u64),
        );
        fields.insert(
            "spirv_words".to_owned(),
            TelemetryValue::U64(words.len() as u64),
        );
        fields.insert(
            "duration_us".to_owned(),
            TelemetryValue::U64(t0.elapsed().as_micros() as u64),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "shader.dxbc_sm5_spirv_lowered",
            None,
            format!(
                "lowered DXBC `{name}` ({} SM5 insns -> {} SPIR-V words, {:?})",
                prog.instructions.len(),
                words.len(),
                wave_target
            ),
            fields,
        );
    }

    Ok(Sm5LoweredOutput {
        stage,
        lowered_ops,
        spirv: SpirvCompileResult { words, validation },
        bindings,
        workgroup_size: wg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{
        build_dxbc_container, encode_dxbc_signature_chunk, lower_dxbc_to_spirv,
        parse_dxbc_container,
    };

    fn pack_shex(stage_ver: u32, body: &[u32]) -> Vec<u8> {
        let mut words = Vec::with_capacity(2 + body.len());
        words.push(stage_ver);
        words.push((2 + body.len()) as u32);
        words.extend_from_slice(body);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn lowers_compute_tgsm_sync_loop_breakc_udiv_bitfields_to_valid_spirv_1_5() {
        // cs_5_0 exercising dcl_uav_structured, dcl_tgsm_structured, udiv(null, r0.x, ...),
        // loop / breakc_nz / endloop, sync_g_t, ld_structured, ubfe, ibfe, bfi, exp, log, div, store_structured.
        let shex = pack_shex(
            0x0005_0050,
            &[
                0x0400_009E,
                0x0011_E000,
                0,
                4, // dcl_uav_structured u0, 4
                0x0200_005F,
                0x0002_2012, // dcl_input vThreadIDInGroup.x
                0x0200_005F,
                0x0002_0012, // dcl_input vThreadID.x
                0x0200_0068,
                2, // dcl_temps 2
                0x0500_00A0,
                0x0011_F000,
                0,
                4,
                8, // dcl_tgsm_structured g0, 4, 8
                0x0400_009B,
                4,
                1,
                1, // dcl_thread_group 4, 1, 1
                // udiv null, r0.x, vThreadIDInGroup.x, l(3)
                0x0700_004E,
                0x0000_D000,
                0x0010_0012,
                0,
                0x0002_200A,
                0x0000_4001,
                3,
                // store_structured g0.x, r0.x, l(0), r0.x
                0x0900_00A8,
                0x0011_F012,
                0,
                0x0010_000A,
                0,
                0x0000_4001,
                0,
                0x0010_000A,
                0,
                // sync_g_t
                0x0100_18BE,
                // ld_structured r0.y, r0.x, l(0), g0.xxxx
                0x0900_00A7,
                0x0010_0022,
                0,
                0x0010_000A,
                0,
                0x0000_4001,
                0,
                0x0011_F006,
                0,
                // loop / ieq r1.x, r0.y, l(0) / breakc_nz r1.x / endloop
                0x0100_0030,
                0x0700_0020,
                0x0010_0012,
                1,
                0x0010_001A,
                0,
                0x0000_4001,
                0,
                0x0304_0003,
                0x0010_000A,
                1,
                0x0100_0016,
                // ubfe r1.y, l(4), l(2), r0.x
                0x0900_008A,
                0x0010_0022,
                1,
                0x0000_4001,
                4,
                0x0000_4001,
                2,
                0x0010_000A,
                0,
                // ibfe r1.z, l(4), l(2), r0.x
                0x0900_008B,
                0x0010_0042,
                1,
                0x0000_4001,
                4,
                0x0000_4001,
                2,
                0x0010_000A,
                0,
                // bfi r1.w, l(4), l(2), r1.y, r0.y
                0x0B00_008C,
                0x0010_0082,
                1,
                0x0000_4001,
                4,
                0x0000_4001,
                2,
                0x0010_001A,
                1,
                0x0010_001A,
                0,
                // utof r0.z, r1.w ; log r0.z, r0.z ; exp r0.z, r0.z ; div r0.z, r0.z, l(2.0) ; ftou r1.x, r0.z
                0x0500_0056,
                0x0010_0042,
                0,
                0x0010_003A,
                1,
                0x0500_002F,
                0x0010_0042,
                0,
                0x0010_002A,
                0,
                0x0500_0019,
                0x0010_0042,
                0,
                0x0010_002A,
                0,
                0x0700_000E,
                0x0010_0042,
                0,
                0x0010_002A,
                0,
                0x0000_4001,
                0x4000_0000,
                0x0500_001C,
                0x0010_0012,
                1,
                0x0010_002A,
                0,
                // store_structured u0.x, vThreadID.x, l(0), r1.x
                0x0800_00A8,
                0x0011_E012,
                0,
                0x0002_000A,
                0x0000_4001,
                0,
                0x0010_000A,
                1,
                // ret
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse CS DXBC");
        let compiled = lower_dxbc_to_spirv(&container, "cs_full_test", WaveTarget::Wave32, None)
            .expect("lower CS DXBC");
        assert_eq!(compiled.stage, ShaderStage::Compute);
        assert_eq!(compiled.workgroup_size, [4, 1, 1]);
        assert_eq!(compiled.bindings.len(), 1);
        assert_eq!(compiled.bindings[0].spirv_binding, spirv_binding_for_uav(0));
        assert!(compiled.spirv.validation.loop_merge_count >= 1);
    }

    #[test]
    fn lowers_vertex_sgv_packed_varyings_if_else_sample_l_and_discard() {
        // vs_5_0 with SV_VertexID (v0.x), packed outputs o1.xy + o1.zw
        let vs_isgn = encode_dxbc_signature_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x01)]);
        let vs_osgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x03),
            ("TEXCOORD", 1, 0, 3, 1, 0x0C),
        ]);
        let vs_shex = pack_shex(
            0x0001_0050,
            &[
                0x0400_0060,
                0x0010_1012,
                0,
                6, // dcl_input_sgv v0.x, vertex_id
                0x0400_0067,
                0x0010_20F2,
                0,
                1, // dcl_output_siv o0.xyzw, position
                0x0300_0065,
                0x0010_20F2,
                1, // dcl_output o1.xyzw
                0x0200_0068,
                1, // dcl_temps 1
                // ieq r0.x, v0.x, l(1) ; movc o0.xyzw, r0.xxxx, l(1.0,...), l(-1.0,...) ; mov o1.xyzw, l(0.5,...) ; ret
                0x0700_0020,
                0x0010_0012,
                0,
                0x0010_100A,
                0,
                0x0000_4001,
                1,
                0x0F00_0037,
                0x0010_20F2,
                0,
                0x0010_0006,
                0,
                0x0000_4002,
                0x3F80_0000,
                0x3F80_0000,
                0,
                0x3F80_0000,
                0x0000_4002,
                0xBF80_0000,
                0xBF80_0000,
                0,
                0x3F80_0000,
                0x0800_0036,
                0x0010_20F2,
                1,
                0x0000_4002,
                0x3F00_0000,
                0x3F00_0000,
                0x3F00_0000,
                0x3F00_0000,
                0x0100_003E,
            ],
        );
        let vs_dxbc = build_dxbc_container(&[
            (b"ISGN", &vs_isgn),
            (b"OSGN", &vs_osgn),
            (b"SHEX", &vs_shex),
        ]);
        let vs_c = parse_dxbc_container(&vs_dxbc).expect("parse VS");
        let vs_spv =
            lower_dxbc_to_spirv(&vs_c, "vs_packed", WaveTarget::Wave32, None).expect("lower VS");
        assert_eq!(vs_spv.stage, ShaderStage::Vertex);

        // ps_5_0 reading packed v1.xy & v1.zw, sample_l t0.yzwx, lt + if_nz/else/endif + discard_nz
        let ps_isgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x03),
            ("TEXCOORD", 1, 0, 3, 1, 0x0C),
        ]);
        let ps_osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        let ps_shex = pack_shex(
            0x0000_0050,
            &[
                0x0300_005A,
                0x0010_6000,
                0, // dcl_sampler s0
                0x0400_1858,
                0x0010_7000,
                0,
                0x5555, // dcl_resource t0
                0x0300_1062,
                0x0010_1032,
                1, // dcl_input_ps linear v1.xy
                0x0300_1062,
                0x0010_10C2,
                1, // dcl_input_ps linear v1.zw
                0x0300_0065,
                0x0010_20F2,
                0, // dcl_output o0.xyzw
                0x0200_0068,
                1, // dcl_temps 1
                // lt r0.x, v1.z, l(0.0) ; discard_nz r0.x
                0x0700_0031,
                0x0010_0012,
                0,
                0x0010_102A,
                1,
                0x0000_4001,
                0,
                0x0304_000D,
                0x0010_000A,
                0,
                // sample_l r0.w, v1.xyxx, t0.yzwx, s0, l(0.0)
                0x0B00_0048,
                0x0010_0082,
                0,
                0x0010_1046,
                1,
                0x0010_7396,
                0,
                0x0010_6000,
                0,
                0x0000_4001,
                0,
                // ge r0.x, r0.w, l(0.5) ; if_nz r0.x ; mov o0.xyzw, l(1.0,1.0,1.0,1.0) ; else ; mov o0.xyzw, l(0,0,0,1.0) ; endif ; ret
                0x0700_001D,
                0x0010_0012,
                0,
                0x0010_003A,
                0,
                0x0000_4001,
                0x3F00_0000,
                0x0304_001F,
                0x0010_000A,
                0,
                0x0800_0036,
                0x0010_20F2,
                0,
                0x0000_4002,
                0x3F80_0000,
                0x3F80_0000,
                0x3F80_0000,
                0x3F80_0000,
                0x0100_0012,
                0x0800_0036,
                0x0010_20F2,
                0,
                0x0000_4002,
                0,
                0,
                0,
                0x3F80_0000,
                0x0100_0015,
                0x0100_003E,
            ],
        );
        let ps_dxbc = build_dxbc_container(&[
            (b"ISGN", &ps_isgn),
            (b"OSGN", &ps_osgn),
            (b"SHEX", &ps_shex),
        ]);
        let ps_c = parse_dxbc_container(&ps_dxbc).expect("parse PS");
        let ps_spv =
            lower_dxbc_to_spirv(&ps_c, "ps_packed", WaveTarget::Wave32, None).expect("lower PS");
        assert!(ps_spv.spirv.validation.uses_image_sampling);
        assert!(ps_spv.spirv.validation.selection_merge_count >= 2);
        assert_eq!(ps_spv.bindings.len(), 2);
    }

    #[test]
    fn lowers_imul_umul_umad_ishl_ineg_and_uint_vertex_input() {
        let isgn = encode_dxbc_signature_chunk(&[("TEXCOORD", 2, 0, 1, 0, 0x01)]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 3, 0, 0x0F)]);
        let shex = pack_shex(
            0x0001_0050,
            &[
                0x0300_005F,
                0x0010_1012,
                0, // dcl_input v0.x
                0x0400_0067,
                0x0010_20F2,
                0,
                1, // dcl_output_siv o0.xyzw, position
                0x0200_0068,
                2, // dcl_temps 2
                // imul null, r0.x, v0.x, l(7)
                0x0800_0026,
                0x0000_D000,
                0x0010_0012,
                0,
                0x0010_100A,
                0,
                0x0000_4001,
                7,
                // umul r1.x, r1.y, r0.x, l(3)
                0x0900_0051,
                0x0010_0012,
                1,
                0x0010_0022,
                1,
                0x0010_000A,
                0,
                0x0000_4001,
                3,
                // ishl r0.y, r1.y, l(2)
                0x0700_0029,
                0x0010_0022,
                0,
                0x0010_001A,
                1,
                0x0000_4001,
                2,
                // ineg r0.z, r0.y
                0x0500_0028,
                0x0010_0042,
                0,
                0x0010_002A,
                0,
                // umad r0.w, r0.x, r1.x, r0.z
                0x0900_0052,
                0x0010_0082,
                0,
                0x0010_000A,
                0,
                0x0010_000A,
                1,
                0x0010_003A,
                0,
                // itof o0.xyzw, r0.xyzw
                0x0500_002B,
                0x0010_20F2,
                0,
                0x0010_0E46,
                0,
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse imul VS");
        let spv = lower_dxbc_to_spirv(&container, "vs_imul_test", WaveTarget::Wave32, None)
            .expect("lower imul VS");
        assert_eq!(spv.stage, ShaderStage::Vertex);
        assert!(spv.lowered_ir_ops >= 6);
    }

    fn spv_instructions(words: &[u32]) -> Vec<(u16, &[u32])> {
        let mut instructions = Vec::new();
        let mut rest = &words[5..];
        while let Some(&head) = rest.first() {
            let count = (head >> 16) as usize;
            instructions.push((head as u16, &rest[1..count]));
            rest = &rest[count..];
        }
        instructions
    }

    fn lower_shex_body(stage_ver: u32, instructions: &[u32]) -> Result<Vec<u32>, AlError> {
        let mut body = instructions.to_vec();
        body.push(0x0100_003E); // ret
        let shex = pack_shex(stage_ver, &body);
        let dxbc = build_dxbc_container(&[(b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc)?;
        Ok(
            lower_dxbc_to_spirv(&container, "decls", WaveTarget::Wave32, None)?
                .spirv
                .words,
        )
    }

    #[test]
    fn sm5_gs_instance_count_uses_its_own_opcode() {
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/main/include/directx/D3D12TokenizedProgramFormat.hpp#L300-L368
        let shex = pack_shex(0x0002_0050, &[0x0200_0090, 2, 0x0200_00CE, 2]);
        let prog = crate::dxbc::parse_sm5_program(&shex).unwrap();
        // DCL_FUNCTION_BODY must never change the invocation count.
        assert_ne!(prog.instructions[0].opcode, Sm5Opcode::DclGsInstanceCount);
        assert_eq!(prog.instructions[1].opcode, Sm5Opcode::DclGsInstanceCount);
        assert_eq!(prog.instructions[1].scalar_args, [2]);
    }

    #[test]
    fn sm5_gs_instance_count_defaults_to_one_and_accepts_both_limits() {
        for (decls, count) in [
            (&[][..], 1),
            (&[0x0200_00CE, 1], 1),
            (&[0x0200_00CE, 32, 0x0200_005E, 32], 32),
        ] {
            let words = lower_shex_body(0x0002_0050, decls).unwrap();
            let insts = spv_instructions(&words);
            assert!(insts.iter().any(
                |&(op, a)| op == OP_EXECUTION_MODE && a[1..] == [EXEC_MODE_INVOCATIONS, count]
            ));
            assert!(!insts
                .iter()
                .any(|&(op, a)| op == OP_DECORATE && a[1..] == [DEC_BUILTIN, 8]));
        }
    }

    #[test]
    fn sm5_gs_instance_count_makes_the_scalar_id_available() {
        let words = lower_shex_body(
            0x0002_0050,
            &[
                0x0200_00CE,
                2, // dcl_gs_instance_count 2
                0x0300_0065,
                0x0010_2012,
                0, // dcl_output o0.x
                0x0200_0068,
                1, // dcl_temps 1
                0x0400_0036,
                0x0010_0012,
                0,
                0x0002_5001, // mov r0.x, vGSInstanceID
                0x0500_0036,
                0x0010_2012,
                0,
                0x0010_000A,
                0,           // mov o0.x, r0.x
                0x0100_0013, // emit
                0x0100_003E, // ret
            ],
        )
        .unwrap();
        let insts = spv_instructions(&words);
        let id = insts
            .iter()
            .find_map(|&(op, a)| (op == OP_DECORATE && a[1..] == [DEC_BUILTIN, 8]).then_some(a))
            .expect("InvocationId")[0];
        assert!(insts.iter().any(|&(op, a)| op == OP_LOAD && a[2] == id));
    }

    #[test]
    fn sm5_gs_rejects_relative_vertex_selection_instead_of_loading_vertex_zero() {
        // dcl_inputprimitive line, dcl_outputtopology pointlist, dcl_maxout 1
        let mut body = vec![
            0x0100_105D,
            0x0100_085C,
            0x0200_005E,
            1,
            0x0200_00CE,
            2, // dcl_gs_instance_count 2
            0x0200_005F,
            0x0002_5001, // dcl_input vGSInstanceID
            0x0500_0061,
            0x0020_10F2,
            2,
            0,
            1, // dcl_input_siv v[2][0], position
            0x0400_0067,
            0x0010_20F2,
            0,
            1, // dcl_output_siv o0, position
            0x0200_0068,
            1, // dcl_temps 1
            0x0400_0036,
            0x0010_0012,
            0,
            0x0002_5001, // mov r0.x, vGSInstanceID
        ];
        let prefix = body.len();
        for src in [
            &[0x00A0_1E46, 0x0010_000A, 0, 0][..], // v[r0.x][0]
            &[0x00E0_1E46, 0, 0x0010_000A, 0, 0],  // v[0 + r0.x][0]
        ] {
            body.truncate(prefix);
            body.extend([((3 + src.len() as u32) << 24) | 0x36, 0x0010_20F2, 0]); // mov o0, ...
            body.extend_from_slice(src);
            body.extend([0x0100_0014, 0x0100_003E]); // emitThenCut, ret
            let shex = pack_shex(0x0002_0050, &body);
            let bytes = build_dxbc_container(&[(b"SHEX", &shex)]);
            let error = crate::dxbc::compile_dxbc_to_spirv(
                &bytes,
                "gs_relative",
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            )
            .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported);
            assert!(error.message().contains("relative GS input"));
        }
    }

    #[test]
    fn sm5_gs_instance_id_declaration_requires_one_scalar() {
        for decl in [
            &[0x0300_005F, 0x0002_5001, 77][..], // trailing data
            &[0x0200_005F, 0x0002_50F2],         // vector
            &[0x0200_005F, 0x0002_5000],         // zero components
        ] {
            let mut body = vec![0x0200_00CE, 2];
            body.extend_from_slice(decl);
            let error = lower_shex_body(0x0002_0050, &body).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ParseError, "{decl:x?}");
        }
    }

    #[test]
    fn sm5_gs_rejects_malformed_instancing() {
        // Spec: https://learn.microsoft.com/windows/win32/direct3dhlsl/dcl-input-vgsinstanceid--sm5---asm-
        const GS: u32 = 0x0002_0050;
        const VS: u32 = 0x0001_0050;
        const GS_41: u32 = 0x0002_0041;
        for (version, decls) in [
            (GS, &[0x0100_00CE][..]),   // missing count
            (GS, &[0x0300_00CE, 2, 3]), // extra argument
            (GS, &[0x8300_00CE, 0, 2]), // unexpected extended opcode
            (GS, &[0x0200_00CE, 0]),
            (GS, &[0x0200_00CE, 33]),
            (GS, &[0x0200_00CE, 1, 0x0200_00CE, 2]), // duplicate
            (GS, &[0x0200_005E, 33, 0x0200_00CE, 32]), // >1024 vertices
            (GS, &[0x0200_00CE, 2, 0x0200_005E, u32::MAX]),
            (VS, &[0x0200_00CE, 2]),
            (GS_41, &[0x0200_00CE, 2]),
            (VS, &[0x0200_005F, 0x0002_5001]), // dcl_input vGSInstanceID
            (GS_41, &[0x0200_005F, 0x0002_5001]),
            (GS, &[0x0300_005F, 0x0012_5001, 1]), // indexed
            (GS, &[0x0400_0036, 0x0010_0012, 0, 0x0002_5001]), // undeclared source
            (GS, &[0x0200_005F, 0x0002_5001, 0x0200_005F, 0x0002_5001]),
        ] {
            let error = lower_shex_body(version, decls).unwrap_err();
            assert_eq!(
                error.kind(),
                ErrorKind::ParseError,
                "{version:x} {decls:x?}"
            );
        }
    }

    #[test]
    fn lowers_sm5_gs50_point_to_triangle_strip_with_emit_cut() {
        let isgn = encode_dxbc_signature_chunk(&[
            ("POSITION", 0, 0, 3, 0, 0xF),
            ("COLOR", 0, 0, 3, 1, 0xF),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[
            ("COLOR", 0, 0, 3, 0, 0xF),
            ("SV_POSITION", 0, 1, 3, 1, 0xF),
        ]);
        // gs_5_0 (type = 2, sm = 5.0 -> 0x0002_0050)
        // Stream operand `m0`: reg_raw = 14 (0xE << 12 = 0xE000), index_dim = 1 (1 << 20), rep = 0 -> 0x0010_E000, idx 0
        let shex = pack_shex(
            0x0002_0050,
            &[
                // dcl_input v[1][0].xyzw (dim=2: [1, 0])
                0x0400_005F,
                0x0020_10F2,
                1,
                0,
                // dcl_input v[1][1].xyzw (dim=2: [1, 1])
                0x0400_005F,
                0x0020_10F2,
                1,
                1,
                // dcl_inputprimitive point (prim=1 -> 1 << 11 = 0x800)
                0x0100_085D,
                // dcl_stream m0
                0x0300_008F,
                0x0010_E000,
                0,
                // dcl_outputtopology trianglestrip (topo=5 -> 5 << 11 = 0x2800)
                0x0100_285C,
                // dcl_output o0.xyzw
                0x0300_0065,
                0x0010_20F2,
                0,
                // dcl_output_siv o1.xyzw, position (sv=1)
                0x0400_0067,
                0x0010_20F2,
                1,
                1,
                // dcl_maxout 4
                0x0200_005E,
                4,
                // mov o0.xyzw, v[0][1].xyzw
                0x0600_0036,
                0x0010_20F2,
                0,
                0x0020_1E46,
                0,
                1,
                // mov o1.xyzw, v[0][0].xyzw
                0x0600_0036,
                0x0010_20F2,
                1,
                0x0020_1E46,
                0,
                0,
                // emit_stream m0
                0x0300_0075,
                0x0010_E000,
                0,
                // cut_stream m0
                0x0300_0076,
                0x0010_E000,
                0,
                // ret
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse gs_5_0 DXBC");
        let spv = lower_dxbc_to_spirv(&container, "gs_50_test", WaveTarget::Wave32, None)
            .expect("lower gs_5_0 to SPIR-V");
        assert_eq!(spv.stage, ShaderStage::Geometry);
        let _report = crate::spirv::validate_spirv(&spv.spirv.words).expect("valid GS SPIR-V");
        let insts = spv_instructions(&spv.spirv.words);
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_GEOMETRY]));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_GEOMETRY)));
        assert!(insts.iter().any(|(op, ops)| {
            *op == OP_EXECUTION_MODE
                && ops.get(1) == Some(&EXEC_MODE_OUTPUT_VERTICES)
                && ops.get(2) == Some(&4)
        }));
        assert!(insts.iter().any(|(op, _)| *op == OP_EMIT_VERTEX));
        assert!(insts.iter().any(|(op, _)| *op == OP_END_PRIMITIVE));
    }

    #[test]
    fn sm5_gs_sv_position_uses_block_struct_and_supports_invocations_and_emit_then_cut() {
        let isgn = encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
        let shex = pack_shex(
            0x0002_0050,
            &[
                // dcl_inputprimitive line, dcl_outputtopology pointlist, dcl_maxout 1
                0x0100_105D,
                0x0100_085C,
                0x0200_005E,
                1,
                // dcl_gs_instance_count 2, dcl_input vGSInstanceID
                0x0200_00CE,
                2,
                0x0200_005F,
                0x0002_5001,
                // dcl_input_siv v[2][0].xyzw, position
                0x0500_0061,
                0x0020_10F2,
                2,
                0,
                1,
                // dcl_output_siv o0.xyzw, position (1)
                0x0400_0067,
                0x0010_20F2,
                0,
                1,
                // mov o0.xyzw, v[1][0].xyzw (vertex 1 distinguishes it from member 0)
                0x0600_0036,
                0x0010_20F2,
                0,
                0x0020_1E46,
                1,
                0,
                // utof o0.x, vGSInstanceID
                0x0400_0056,
                0x0010_2012,
                0,
                0x0002_5001,
                // emitThenCut (0x14)
                0x0100_0014,
                // ret
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse instanced gs_5_0 DXBC");
        let spv = lower_dxbc_to_spirv(&container, "gs_inst_test", WaveTarget::Wave32, None)
            .expect("lower instanced GS");
        crate::spirv::validate_spirv(&spv.spirv.words).expect("valid instanced GS SPIR-V");
        let insts = spv_instructions(&spv.spirv.words);
        let find = |opcode, predicate: &dyn Fn(&[u32]) -> bool| {
            insts
                .iter()
                .find_map(|&(op, a)| (op == opcode && predicate(a)).then_some(a))
                .unwrap_or_else(|| panic!("missing expected SPIR-V instruction {opcode}"))
        };
        let entry = find(OP_ENTRY_POINT, &|a| a[0] == EXEC_MODEL_GEOMETRY);
        assert!(insts.contains(&(OP_EXECUTION_MODE, &[entry[1], EXEC_MODE_INVOCATIONS, 2][..])));

        // InvocationId must be a scalar uint input, included in the entry point
        // and actually used by the conversion. InstanceIndex is a VS built-in.
        // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#InvocationId
        let invocation = find(OP_DECORATE, &|a| a[1..] == [DEC_BUILTIN, 8])[0];
        assert!(entry[4..].contains(&invocation)); // "main" occupies two words
        let uint = find(OP_TYPE_INT, &|a| a[1..] == [32, 0])[0];
        let ptr = find(OP_TYPE_POINTER, &|a| a[1..] == [SC_INPUT, uint])[0];
        assert!(insts.contains(&(OP_VARIABLE, &[ptr, invocation, SC_INPUT][..])));
        let id = find(OP_LOAD, &|a| a[0] == uint && a[2] == invocation)[1];
        find(OP_CONVERT_U_TO_F, &|a| a[2] == id);

        // Follow the position Block all the way to its [vertex, member] load.
        let block = find(OP_MEMBER_DECORATE, &|a| {
            a[1..] == [0, DEC_BUILTIN, BUILTIN_POSITION]
        })[0];
        assert!(insts.contains(&(OP_DECORATE, &[block, DEC_BLOCK][..])));
        let constant = |value| find(OP_CONSTANT, &|a| a[0] == uint && a[2] == value)[1];
        let array = find(OP_TYPE_ARRAY, &|a| a[1..] == [block, constant(2)])[0];
        let ptr = find(OP_TYPE_POINTER, &|a| a[1..] == [SC_INPUT, array])[0];
        let position = find(OP_VARIABLE, &|a| a[0] == ptr && a[2] == SC_INPUT)[1];
        let elem = find(OP_ACCESS_CHAIN, &|a| {
            a[2..] == [position, constant(1), constant(0)]
        })[1];
        find(OP_LOAD, &|a| a[2] == elem);
        assert!(insts
            .windows(2)
            .any(|pair| pair[0].0 == OP_EMIT_VERTEX && pair[1].0 == OP_END_PRIMITIVE));
    }

    #[test]
    fn texture2d_load_reaches_pixel_and_compute_outputs() {
        use crate::hlsl::{compile_hlsl_to_dxbc, HlslCompileOptions};

        for (target, body) in [
            (
                "ps_5_0",
                "float4 main() : SV_Target { return tex.Load(int3(2, 0, 1)); }",
            ),
            (
                "ps_5_0",
                "float4 main() : SV_Target { return tex.Load(uint3(2u, 0u, 1u)); }",
            ),
            (
                "cs_5_0",
                "RWStructuredBuffer<uint> dst : register(u0);
                [numthreads(1,1,1)] void main() { dst[0] = asuint(tex.Load(int3(2, 0, 1)).z); }",
            ),
        ] {
            let source = format!("Texture2D<float4> tex : register(t5); {body}");
            let dxbc = compile_hlsl_to_dxbc(
                &source,
                &HlslCompileOptions {
                    source_name: "load.hlsl",
                    entry_point: "main",
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
            .unwrap();
            let container = parse_dxbc_container(&dxbc).unwrap();
            let shader = lower_dxbc_to_spirv(&container, "main", WaveTarget::Wave32, None).unwrap();
            validate_spirv(&shader.spirv.words).unwrap();
            let insts = spv_instructions(&shader.spirv.words);
            let find = |opcode, predicate: &dyn Fn(&[u32]) -> bool| {
                insts
                    .iter()
                    .find_map(|&(op, a)| (op == opcode && predicate(a)).then_some(a))
                    .unwrap_or_else(|| panic!("{target}: missing SPIR-V instruction {opcode}"))
            };
            let binding = |slot| find(OP_DECORATE, &|a| a[1..] == [DEC_BINDING, slot])[0];
            let constant = |ty, value| find(OP_CONSTANT, &|a| a[0] == ty && a[2] == value)[1];
            let int = find(OP_TYPE_INT, &|a| a[1..] == [32, 1])[0];
            let coords = insts
                .iter()
                .find_map(|&(op, a)| {
                    (matches!(op, OP_CONSTANT_COMPOSITE | OP_COMPOSITE_CONSTRUCT)
                        && a.len() == 4
                        && a[2..] == [constant(int, 2), constant(int, 0)])
                    .then(|| a[1])
                })
                .unwrap_or_else(|| panic!("{target}: missing folded/constructed coord (2, 0)"));
            // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpImageFetch
            let image = find(OP_LOAD, &|a| a[2] == binding(16 + 5))[1];
            let texel = find(OP_IMAGE_FETCH, &|a| {
                a[2..] == [image, coords, IMAGE_OPERAND_LOD, constant(int, 1)]
            })[1];
            let channel = |i| find(OP_COMPOSITE_EXTRACT, &|a| a[2..] == [texel, i])[1];
            let (ptr, value) = if target == "ps_5_0" {
                let output = find(OP_DECORATE, &|a| a[1..] == [DEC_LOCATION, 0])[0];
                // spv_opt folds identity vec4(texel.0, texel.1, texel.2, texel.3) straight to texel.
                (output, texel)
            } else {
                let uint = find(OP_TYPE_INT, &|a| a[1..] == [32, 0])[0];
                let zero = constant(uint, 0);
                let ptr = find(OP_ACCESS_CHAIN, &|a| a[2..] == [binding(64), zero, zero])[1];
                let bits = find(OP_BITCAST, &|a| a[0] == uint && a[2] == channel(2))[1];
                (ptr, bits)
            };
            assert!(insts.contains(&(OP_STORE, &[ptr, value][..])));
        }
    }

    #[test]
    fn sm5_non2d_resources_sample_d_ld_and_typed_uav_validate() {
        let isgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x0F),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        // ps_5_0 (type = 0, sm = 5.0 -> 0x0000_0050)
        let ddx = 0.0625f32.to_bits();
        let ddy = 0.125f32.to_bits();
        let shex = pack_shex(
            0x0000_0050,
            &[
                // dcl_sampler s0
                0x0300_005A,
                0x0010_6000,
                0,
                // dcl_resource_buffer (float4) t0 (dim = 1 << 11 = 0x0800)
                0x0400_0858,
                0x0010_7000,
                0,
                0x5555,
                // dcl_resource_texture3d (float4) t1 (dim = 5 << 11 = 0x2800)
                0x0400_2858,
                0x0010_7000,
                1,
                0x5555,
                // dcl_resource_texturecube (float4) t2 (dim = 6 << 11 = 0x3000)
                0x0400_3058,
                0x0010_7000,
                2,
                0x5555,
                // dcl_resource_texture2darray (float4) t3 (dim = 8 << 11 = 0x4000)
                0x0400_4058,
                0x0010_7000,
                3,
                0x5555,
                // dcl_uav_typed_texture2d (float4) u0 (dim = 3 << 11 = 0x1800)
                0x0400_189C,
                0x0011_E000,
                0,
                0x5555,
                // dcl_input_ps linear v1.xyzw
                0x0300_1062,
                0x0010_10F2,
                1,
                // dcl_output o0.xyzw
                0x0300_0065,
                0x0010_20F2,
                0,
                // dcl_temps 5
                0x0200_0068,
                5,
                // ld r0.xyzw, l(0,0,0,0), t0.xyzw (Buffer)
                0x0A00_002D,
                0x0010_00F2,
                0,
                0x0000_4002,
                0,
                0,
                0,
                0,
                0x0010_7E46,
                0,
                // ld r1.xyzw, l(0,0,0,0), t1.xyzw (Texture3D)
                0x0A00_002D,
                0x0010_00F2,
                1,
                0x0000_4002,
                0,
                0,
                0,
                0,
                0x0010_7E46,
                1,
                // sample r2.xyzw, v1.xyzw, t2.xyzw, s0 (TextureCube)
                0x0900_0045,
                0x0010_00F2,
                2,
                0x0010_1E46,
                1,
                0x0010_7E46,
                2,
                0x0010_6000,
                0,
                // sample_d r3.xyzw, v1.xyzw, t3.xyzw, s0, l(ddx,0,0,0), l(0,ddy,0,0) (Texture2DArray)
                0x1300_0049,
                0x0010_00F2,
                3,
                0x0010_1E46,
                1,
                0x0010_7E46,
                3,
                0x0010_6000,
                0,
                0x0000_4002,
                ddx,
                0,
                0,
                0,
                0x0000_4002,
                0,
                ddy,
                0,
                0,
                // ld_uav_typed r4.xyzw, l(1,2,0,0), u0.xyzw
                0x0A00_00A3,
                0x0010_00F2,
                4,
                0x0000_4002,
                1,
                2,
                0,
                0,
                0x0011_EE46,
                0,
                // add r0.xyzw, r0.xyzw, r1.xyzw
                0x0700_0000,
                0x0010_00F2,
                0,
                0x0010_0E46,
                0,
                0x0010_0E46,
                1,
                // add r2.xyzw, r2.xyzw, r3.xyzw
                0x0700_0000,
                0x0010_00F2,
                2,
                0x0010_0E46,
                2,
                0x0010_0E46,
                3,
                // add r0.xyzw, r0.xyzw, r2.xyzw
                0x0700_0000,
                0x0010_00F2,
                0,
                0x0010_0E46,
                0,
                0x0010_0E46,
                2,
                // add r0.xyzw, r0.xyzw, r4.xyzw
                0x0700_0000,
                0x0010_00F2,
                0,
                0x0010_0E46,
                0,
                0x0010_0E46,
                4,
                // store_uav_typed u0.xyzw, l(1,2,0,0), r0.xyzw
                0x0A00_00A4,
                0x0011_E0F2,
                0,
                0x0000_4002,
                1,
                2,
                0,
                0,
                0x0010_0E46,
                0,
                // mov o0.xyzw, r0.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                0,
                // ret
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse non2d + typed uav DXBC");
        let spv = lower_dxbc_to_spirv(&container, "ps_50_res_test", WaveTarget::Wave32, None)
            .expect("lower non2d + typed uav to SPIR-V");
        crate::spirv::validate_spirv(&spv.spirv.words).expect("valid SM5 SPIR-V");

        let insts = spv_instructions(&spv.spirv.words);
        for req_op in [
            OP_IMAGE_FETCH,
            OP_IMAGE_SAMPLE_IMPLICIT_LOD,
            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
            OP_IMAGE_READ,
            OP_IMAGE_WRITE,
        ] {
            assert!(
                insts.iter().any(|(op, _)| *op == req_op),
                "missing SPIR-V opcode {req_op}"
            );
        }
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_SAMPLED_BUFFER]),
            "expected SampledBuffer capability for Buffer t0"
        );
    }

    #[test]
    fn sm5_derivatives_nmin_nmax_and_log_zero_validate() {
        let isgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x0F),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        let shex = pack_shex(
            0x0000_0050,
            &[
                // dcl_input_ps linear v1.xyzw
                0x0300_1062,
                0x0010_10F2,
                1,
                // dcl_output o0.xyzw
                0x0300_0065,
                0x0010_20F2,
                0,
                // dcl_temps 2
                0x0200_0068,
                2,
                // deriv_rtx_coarse r0.xy, v1.xyxx
                0x0500_007A,
                0x0010_0032,
                0,
                0x0010_1046,
                1,
                // deriv_rty_fine r0.zw, v1.zwxx
                0x0500_007D,
                0x0010_00C2,
                0,
                0x0010_10EE,
                1,
                // min r1.xyzw, r0.xyzw, v1.xyzw
                0x0700_0033,
                0x0010_00F2,
                1,
                0x0010_0E46,
                0,
                0x0010_1E46,
                1,
                // max r1.xyzw, r1.xyzw, v1.xyzw
                0x0700_0034,
                0x0010_00F2,
                1,
                0x0010_0E46,
                1,
                0x0010_1E46,
                1,
                // log r1.xyzw, r1.xyzw
                0x0500_002F,
                0x0010_00F2,
                1,
                0x0010_0E46,
                1,
                // mov o0.xyzw, r1.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                1,
                // ret
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse deriv/min/max/log DXBC");
        let spv = lower_dxbc_to_spirv(&container, "ps_50_math_test", WaveTarget::Wave32, None)
            .expect("lower deriv/min/max/log to SPIR-V");
        crate::spirv::validate_spirv(&spv.spirv.words).expect("valid SM5 math SPIR-V");

        let insts = spv_instructions(&spv.spirv.words);
        for req_op in [OP_DPDX_COARSE, OP_DPDY_FINE, OP_F_ORD_EQUAL, OP_SELECT] {
            assert!(
                insts.iter().any(|(op, _)| *op == req_op),
                "missing SPIR-V opcode {req_op}"
            );
        }
        for glsl_op in [GLSL_N_MIN, GLSL_N_MAX] {
            assert!(
                insts
                    .iter()
                    .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3) == Some(&glsl_op)),
                "missing GLSL.std.450 op {glsl_op}"
            );
        }
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CONSTANT && ops.get(2) == Some(&0xFF80_0000)),
            "expected -Infinity float constant 0xFF800000 for SM5 log(0)"
        );
    }

    #[test]
    fn sm5_depth_sample_and_sample_c_lz_share_depth2_image_and_validate() {
        let isgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x0F),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        let dref_bits = 0.5f32.to_bits();
        let shex = pack_shex(
            0x0000_0050,
            &[
                // dcl_sampler s0, mode_comparison
                0x0300_085A,
                0x0010_6000,
                0,
                // dcl_sampler s1, mode_default
                0x0300_005A,
                0x0010_6000,
                1,
                // dcl_resource_texture2d (float4) t0 (dim = 3 << 11 = 0x1800)
                0x0400_1858,
                0x0010_7000,
                0,
                0x5555,
                // dcl_input_ps linear v1.xyzw
                0x0300_1062,
                0x0010_10F2,
                1,
                // dcl_output o0.xyzw
                0x0300_0065,
                0x0010_20F2,
                0,
                // dcl_temps 2
                0x0200_0068,
                2,
                // sample_c_lz r0.xyzw, v1.xyzw, t0.xyzw, s0, l(0.5)
                0x0B00_0047,
                0x0010_00F2,
                0,
                0x0010_1E46,
                1,
                0x0010_7E46,
                0,
                0x0010_6000,
                0,
                0x0000_4001,
                dref_bits,
                // sample r1.xyzw, v1.xyzw, t0.xyzw, s1
                0x0900_0045,
                0x0010_00F2,
                1,
                0x0010_1E46,
                1,
                0x0010_7E46,
                0,
                0x0010_6000,
                1,
                // mov r0.y, r1.x
                0x0500_0036,
                0x0010_0022,
                0,
                0x0010_0006,
                1,
                // mov o0.xyzw, r0.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                0,
                // ret
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse sample_c_lz DXBC");
        let spv = lower_dxbc_to_spirv(&container, "ps_50_shadow_cmp", WaveTarget::Wave32, None)
            .expect("lower sample_c_lz + sample on shared depth SRV");
        crate::spirv::validate_spirv(&spv.spirv.words).expect("valid SPIR-V");

        let insts = spv_instructions(&spv.spirv.words);
        // OpTypeImage operands: [ResultId, SampledType, Dim, Depth, Arrayed, MS, Sampled, Format]
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(3) == Some(&2)),
            "expected sampled OpTypeImage with Depth=2 ('no indication') for depth+color compatibility"
        );
        assert!(
            insts
                .iter()
                .any(|(op, _)| *op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "expected OpImageSampleDrefExplicitLod for SM5 sample_c_lz"
        );
        assert!(
            insts
                .iter()
                .any(|(op, _)| *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "expected OpImageSampleImplicitLod on same Texture2D t0"
        );
    }

    #[test]
    fn sm5_basic_block_reg_cache_reduces_loads_stores_and_bitcasts() {
        let isgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x0F),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        let f05 = 0.5f32.to_bits();
        let f1 = 1.0f32.to_bits();
        let f2 = 2.0f32.to_bits();
        let f3 = 3.0f32.to_bits();
        let shex = pack_shex(
            0x0000_0050,
            &[
                // dcl_input_ps linear v1.xyzw
                0x0300_1062,
                0x0010_10F2,
                1,
                // dcl_output o0.xyzw
                0x0300_0065,
                0x0010_20F2,
                0,
                // dcl_temps 2
                0x0200_0068,
                2,
                // add r0.xyz, v1.xyzw, l(1.0, 2.0, 3.0, 0.0)
                0x0A00_0000,
                0x0010_0072,
                0,
                0x0010_1E46,
                1,
                0x0000_4002,
                f1,
                f2,
                f3,
                0,
                // mul r0.xyz, r0.xyzw, -r0.xxxx (negate on splatted scalar .xxxx)
                0x0800_0038,
                0x0010_0072,
                0,
                0x0010_0E46,
                0,
                0x8010_0006,
                0x0000_0041,
                0,
                // mad r1.xy, r0.xyzw, l(0.5, 0.5, 0.0, 0.0), v1.xyzw (reuses cached v1 & r0)
                0x0C00_0032,
                0x0010_0032,
                1,
                0x0010_0E46,
                0,
                0x0000_4002,
                f05,
                f05,
                0,
                0,
                0x0010_1E46,
                1,
                // mov r1.zw, r0.zzzz (partial write coalesces with r1.xy)
                0x0500_0036,
                0x0010_00C2,
                1,
                0x0010_0AA6,
                0,
                // mov_sat o0.xyzw, r1.xyzw
                0x0500_2036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                1,
                // ret
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse basic-block cache test DXBC");
        let spv = lower_dxbc_to_spirv(&container, "ps_bb_cache", WaveTarget::Wave32, None)
            .expect("lower basic-block cache test");
        crate::spirv::validate_spirv(&spv.spirv.words).expect("valid SPIR-V");

        let insts = spv_instructions(&spv.spirv.words);
        let op_count = |opcode| insts.iter().filter(|&&(op, _)| op == opcode).count();
        // Only v1 is loaded once; r0/r1/o0 shadow variables are promoted to SSA (0 OpLoads).
        assert_eq!(op_count(OP_LOAD), 1, "expected single OpLoad for v1");
        // All Function OpVariables promoted & dead entry zero-inits eliminated -> only 1 epilogue OpStore to out_loc_0.
        assert_eq!(
            op_count(OP_STORE),
            1,
            "expected only final epilogue OpStore in straight-line block after mem2reg + DCE"
        );
        // Native f32 input + f32 OpConstants + cached f32 temps + direct v4f32 output => 0 bitcasts.
        assert_eq!(op_count(OP_BITCAST), 0, "expected zero OpBitcasts");
        // Splatted `-r0.xxxx` deduplicates to 1 OpFNegate instead of 3.
        assert_eq!(op_count(OP_F_NEGATE), 1, "expected deduplicated OpFNegate");
    }

    #[test]
    fn sm5_control_flow_boundaries_flush_and_invalidate_reg_cache() {
        let isgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x0F),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        let f1 = 1.0f32.to_bits();
        let f2 = 2.0f32.to_bits();
        let f3 = 3.0f32.to_bits();
        let f4 = 4.0f32.to_bits();
        let shex = pack_shex(
            0x0000_0050,
            &[
                // dcl_input_ps linear v1.xyzw
                0x0300_1062,
                0x0010_10F2,
                1,
                // dcl_output o0.xyzw
                0x0300_0065,
                0x0010_20F2,
                0,
                // dcl_temps 2
                0x0200_0068,
                2,
                // mov r0.xyzw, l(1.0, 1.0, 1.0, 1.0)
                0x0800_0036,
                0x0010_00F2,
                0,
                0x0000_4002,
                f1,
                f1,
                f1,
                f1,
                // if_nz v1.x
                0x0304_001F,
                0x0010_100A,
                1,
                //   mov r0.x, l(2.0)
                0x0500_0036,
                0x0010_0012,
                0,
                0x0000_4001,
                f2,
                // else
                0x0100_0012,
                //   mov r0.x, l(3.0)
                0x0500_0036,
                0x0010_0012,
                0,
                0x0000_4001,
                f3,
                // endif
                0x0100_0015,
                // add r0.x, r0.x, l(4.0)  (must reload r0 from memory, not stale cache)
                0x0700_0000,
                0x0010_0012,
                0,
                0x0010_000A,
                0,
                0x0000_4001,
                f4,
                // mov r1.x, l(0)
                0x0500_0036,
                0x0010_0012,
                1,
                0x0000_4001,
                0,
                // loop
                0x0100_0030,
                //   uge r1.y, r1.x, l(2)
                0x0700_0050,
                0x0010_0022,
                1,
                0x0010_100A,
                1,
                0x0000_4001,
                2,
                //   breakc_nz r1.y
                0x0304_0003,
                0x0010_001A,
                1,
                //   add r0.y, r0.y, l(1.0)
                0x0700_0000,
                0x0010_0022,
                0,
                0x0010_001A,
                0,
                0x0000_4001,
                f1,
                //   iadd r1.x, r1.x, l(1)
                0x0700_001E,
                0x0010_0012,
                1,
                0x0010_000A,
                1,
                0x0000_4001,
                1,
                //   if_nz r1.x
                0x0304_001F,
                0x0010_000A,
                1,
                //     continue (D3D10_SB_OPCODE_CONTINUE = 0x07)
                0x0100_0007,
                //   endif
                0x0100_0015,
                //   break
                0x0100_0002,
                // endloop
                0x0100_0016,
                // mov o0.xyzw, r0.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                0,
                // ret
                0x0100_003E,
            ],
        );
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse CF cache invalidation DXBC");
        let spv = lower_dxbc_to_spirv(&container, "ps_cf_invalidate", WaveTarget::Wave32, None)
            .expect("lower CF cache invalidation test");
        crate::spirv::validate_spirv(&spv.spirv.words).expect("valid SPIR-V");

        let insts = spv_instructions(&spv.spirv.words);
        assert!(spv.spirv.validation.selection_merge_count >= 3);
        assert!(spv.spirv.validation.loop_merge_count >= 1);
        // After SSA promotion (mem2reg), all Function OpVariables and intermediate spills/reloads
        // are replaced by OpPhi nodes across if/else/endif and loop headers.
        let fn_vars = insts
            .iter()
            .filter(|&&(op, a)| op == OP_VARIABLE && a.get(2) == Some(&SC_FUNCTION))
            .count();
        assert_eq!(
            fn_vars, 0,
            "expected all Function OpVariables promoted to SSA"
        );
        let phi_count = insts.iter().filter(|&&(op, _)| op == 245).count();
        assert!(
            phi_count >= 3,
            "expected OpPhi nodes across if/else merge and loop header (got {phi_count})"
        );
        let store_count = insts.iter().filter(|&&(op, _)| op == OP_STORE).count();
        assert_eq!(
            store_count, 1,
            "expected only final epilogue output OpStore (got {store_count})"
        );
    }

    #[test]
    fn sm5_resinfo_bufinfo_gather_lod_raw_and_atomics_trace_operands() {
        let cs_hlsl = r#"
            Texture2D<float4> t2d : register(t0);
            Texture2DMS<float4, 4> tms : register(t1);
            StructuredBuffer<uint> sbuf : register(t2);
            ByteAddressBuffer rbuf : register(t3);
            RWStructuredBuffer<uint> outBuf : register(u0);

            [numthreads(1, 1, 1)]
            void main() {
                uint w = 0u;
                uint h = 0u;
                uint lv = 0u;
                uint w2 = 0u;
                uint h2 = 0u;
                uint samples = 0u;
                uint n = 0u;
                uint stride = 0u;
                uint rawBytes = 0u;
                t2d.GetDimensions(0u, w, h, lv);
                tms.GetDimensions(w2, h2, samples);
                sbuf.GetDimensions(n, stride);
                rbuf.GetDimensions(rawBytes);
                uint rawVal = rbuf.Load(0u);
                uint prev = 0u;
                InterlockedAdd(outBuf[0], w + h + lv + w2 + h2 + samples + n + rawBytes + rawVal, prev);
                outBuf[1] = prev;
            }
        "#;
        let dxbc = crate::hlsl::compile_hlsl_to_dxbc(
            cs_hlsl,
            &crate::hlsl::HlslCompileOptions {
                source_name: "trace_cs.hlsl",
                entry_point: "main",
                target: "cs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile trace compute shader");
        let container = parse_dxbc_container(&dxbc).expect("parse trace DXBC");
        let spv = lower_dxbc_to_spirv(&container, "trace_cs", WaveTarget::Wave32, None)
            .expect("lower trace CS to SPIR-V");
        crate::spirv::validate_spirv(&spv.spirv.words).expect("valid trace CS SPIR-V");
        let insts = spv_instructions(&spv.spirv.words);

        // Build reverse dependency map from result ID -> defining (opcode, operand slice).
        let mut defs = BTreeMap::new();
        for &(op, args) in &insts {
            let res_id = match op {
                OP_LOAD
                | OP_ACCESS_CHAIN
                | OP_ARRAY_LENGTH
                | OP_IMAGE_QUERY_SIZE_LOD
                | OP_IMAGE_QUERY_SIZE
                | OP_IMAGE_QUERY_LEVELS
                | OP_IMAGE_QUERY_SAMPLES
                | OP_COMPOSITE_EXTRACT
                | OP_BITCAST
                | OP_I_ADD
                | OP_SHIFT_LEFT_LOGICAL
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_U_DIV
                | OP_ATOMIC_I_ADD => args.get(1).copied(),
                _ => None,
            };
            if let Some(id) = res_id {
                defs.insert(id, (op, (*args).to_vec()));
            }
        }
        // Collect all ancestor opcodes feeding into OpAtomicIAdd value operand and OpStore value operand.
        let collect_ancestors = |root: u32| -> BTreeSet<u16> {
            let mut seen = BTreeSet::new();
            let mut ops = BTreeSet::new();
            let mut stack = vec![root];
            while let Some(id) = stack.pop() {
                if !seen.insert(id) {
                    continue;
                }
                if let Some((op, args)) = defs.get(&id) {
                    ops.insert(*op);
                    for &arg in args.iter().skip(2) {
                        stack.push(arg);
                    }
                }
            }
            ops
        };

        let atomic_val_id = insts
            .iter()
            .find(|&&(op, _)| op == OP_ATOMIC_I_ADD)
            .and_then(|(_, a)| a.get(5).copied())
            .expect("expected OpAtomicIAdd feeding outBuf[0]");
        let atomic_ancestors = collect_ancestors(atomic_val_id);
        for &(label, op) in &[
            ("OpImageQuerySizeLod", OP_IMAGE_QUERY_SIZE_LOD),
            ("OpImageQuerySize", OP_IMAGE_QUERY_SIZE),
            ("OpImageQueryLevels", OP_IMAGE_QUERY_LEVELS),
            ("OpImageQuerySamples", OP_IMAGE_QUERY_SAMPLES),
            ("OpArrayLength", OP_ARRAY_LENGTH),
            ("OpLoad", OP_LOAD),
        ] {
            assert!(
                atomic_ancestors.contains(&op),
                "expected {label} ({op}) to flow into OpAtomicIAdd operand (got {atomic_ancestors:?})"
            );
        }

        // Verify OpImageQuerySizeLod / Levels / Samples also declare Capability ImageQuery.
        assert!(
            insts
                .iter()
                .any(|&(op, a)| op == OP_CAPABILITY && a.first() == Some(&CAP_IMAGE_QUERY)),
            "expected OpCapability ImageQuery"
        );

        // Verify pixel shader Gather + GatherCmp + Lod trace into final output OpStore.
        let ps_hlsl = r#"
            Texture2D<float4> tex : register(t0);
            SamplerState s0 : register(s0);
            SamplerComparisonState sc : register(s1);
            float4 main(float4 pos : SV_Position) : SV_Target {
                float2 uv = pos.xy * 0.01;
                float4 g = tex.GatherGreen(s0, uv, int2(1, -1));
                float4 gc = tex.GatherCmp(sc, uv, 0.5);
                float lod = tex.CalculateLevelOfDetail(s0, uv);
                return g + gc + float4(lod, 0.0, 0.0, 1.0);
            }
        "#;
        let ps_dxbc = crate::hlsl::compile_hlsl_to_dxbc(
            ps_hlsl,
            &crate::hlsl::HlslCompileOptions {
                source_name: "trace_ps.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile trace PS");
        let ps_container = parse_dxbc_container(&ps_dxbc).expect("parse trace PS DXBC");
        let ps_spv = lower_dxbc_to_spirv(&ps_container, "trace_ps", WaveTarget::Wave32, None)
            .expect("lower trace PS to SPIR-V");
        crate::spirv::validate_spirv(&ps_spv.spirv.words).expect("valid trace PS SPIR-V");
        let ps_insts = spv_instructions(&ps_spv.spirv.words);
        let mut ps_defs = BTreeMap::new();
        for &(op, args) in &ps_insts {
            let res_id = match op {
                OP_LOAD
                | OP_SAMPLED_IMAGE
                | OP_IMAGE_GATHER
                | OP_IMAGE_DREF_GATHER
                | OP_IMAGE_QUERY_LOD
                | OP_COMPOSITE_EXTRACT
                | OP_COMPOSITE_CONSTRUCT
                | OP_F_ADD
                | OP_F_MUL
                | OP_BITCAST => args.get(1).copied(),
                _ => None,
            };
            if let Some(id) = res_id {
                ps_defs.insert(id, (op, (*args).to_vec()));
            }
        }
        let store_val = ps_insts
            .iter()
            .rev()
            .find(|&&(op, _)| op == OP_STORE)
            .and_then(|(_, a)| a.get(1).copied())
            .expect("expected final PS OpStore");
        let mut seen = BTreeSet::new();
        let mut ps_ops = BTreeSet::new();
        let mut stack = vec![store_val];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some((op, args)) = ps_defs.get(&id) {
                ps_ops.insert(*op);
                for &arg in args.iter().skip(2) {
                    stack.push(arg);
                }
            }
        }
        for &(label, op) in &[
            ("OpImageGather", OP_IMAGE_GATHER),
            ("OpImageDrefGather", OP_IMAGE_DREF_GATHER),
            ("OpImageQueryLod", OP_IMAGE_QUERY_LOD),
        ] {
            assert!(
                ps_ops.contains(&op),
                "expected {label} ({op}) to flow into PS OpStore (got {ps_ops:?})"
            );
        }
    }

    fn build_ps_with_body(body: &[u32], num_temps: u32) -> Vec<u8> {
        let isgn = encode_dxbc_signature_chunk(&[("COLOR", 0, 0, 3, 0, 0x0F)]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_TARGET", 0, 0, 3, 0, 0x0F)]);
        let mut shex_body = vec![
            0x0100_086A, // dcl_globalFlags refactoringAllowed
            0x0300_1062, // dcl_input_ps linear v0.xyzw
            0x0010_10F2,
            0,
            0x0300_0065, // dcl_output o0.xyzw
            0x0010_20F2,
            0,
            0x0200_0068, // dcl_temps
            num_temps,
        ];
        shex_body.extend_from_slice(body);
        let shex = pack_shex(0x0000_0050, &shex_body);
        build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
    }

    #[test]
    fn sm5_switch_case_default_endswitch_empty_and_nonempty_fallthrough_and_breakc() {
        // ps_5_0:
        //   ftoi r0.x, v0.x
        //   mov r1.xyzw, l(0, 1, 0, 1)
        //   switch r0.x
        //     case l(0)
        //     case l(1)               // empty fallthrough 0 -> 1
        //       add r1.x, r1.x, l(10.0)
        //       breakc_nz r1.y      // breakc exits switch merge
        //     case l(2)
        //       add r1.x, r1.x, l(2.0)
        //     case l(-1)              // non-empty fallthrough 2 -> -1 (0xFFFF_FFFF)
        //       add r1.x, r1.x, l(3.0)
        //       break
        //     default
        //       add r1.x, r1.x, l(99.0)
        //       break
        //   endswitch
        //   mov o0.xyzw, r1.xyzw
        //   ret
        let f0 = 0.0f32.to_bits();
        let f1 = 1.0f32.to_bits();
        let f2 = 2.0f32.to_bits();
        let f3 = 3.0f32.to_bits();
        let f10 = 10.0f32.to_bits();
        let f99 = 99.0f32.to_bits();
        let dxbc = build_ps_with_body(
            &[
                // ftoi r0.x, v0.x
                0x0500_001B,
                0x0010_0012,
                0,
                0x0010_100A,
                0,
                // mov r1.xyzw, l(0, 1, 0, 1)
                0x0800_0036,
                0x0010_00F2,
                1,
                0x0000_4002,
                f0,
                f1,
                f0,
                f1,
                // switch r0.x (0x4C)
                0x0300_004C,
                0x0010_000A,
                0,
                // case l(0) (0x06)
                0x0300_0006,
                0x0000_4001,
                0,
                // case l(1)
                0x0300_0006,
                0x0000_4001,
                1,
                // add r1.x, r1.x, l(10.0)
                0x0700_0000,
                0x0010_0012,
                1,
                0x0010_000A,
                1,
                0x0000_4001,
                f10,
                // breakc_nz r1.y
                0x0304_0003,
                0x0010_015A,
                1,
                // case l(2)
                0x0300_0006,
                0x0000_4001,
                2,
                // add r1.x, r1.x, l(2.0)
                0x0700_0000,
                0x0010_0012,
                1,
                0x0010_000A,
                1,
                0x0000_4001,
                f2,
                // case l(-1) = 0xFFFF_FFFF
                0x0300_0006,
                0x0000_4001,
                0xFFFF_FFFF,
                // add r1.x, r1.x, l(3.0)
                0x0700_0000,
                0x0010_0012,
                1,
                0x0010_000A,
                1,
                0x0000_4001,
                f3,
                // break
                0x0100_0002,
                // default (0x0A)
                0x0100_000A,
                // add r1.x, r1.x, l(99.0)
                0x0700_0000,
                0x0010_0012,
                1,
                0x0010_000A,
                1,
                0x0000_4001,
                f99,
                // break
                0x0100_0002,
                // endswitch (0x17)
                0x0100_0017,
                // mov o0.xyzw, r1.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                1,
                // ret
                0x0100_003E,
            ],
            2,
        );
        let container = parse_dxbc_container(&dxbc).expect("parse SM5 switch DXBC");
        let compiled = lower_dxbc_to_spirv(&container, "ps_sm5_switch", WaveTarget::Wave32, None)
            .expect("lower SM5 switch to SPIR-V 1.5");
        crate::spirv::validate_spirv(&compiled.spirv.words).expect("valid SPIR-V for switch");

        let insts = spv_instructions(&compiled.spirv.words);
        let sw_pos = insts
            .iter()
            .position(|&(op, _)| op == OP_SWITCH)
            .expect("must emit OpSwitch");
        assert!(sw_pos > 0);
        assert_eq!(
            insts[sw_pos - 1].0,
            OP_SELECTION_MERGE,
            "OpSelectionMerge must immediately precede OpSwitch"
        );
        let sw_ops = &insts[sw_pos].1;
        // [selector, default_lbl, 0, lbl0, 1, lbl1, 2, lbl2, -1, lbl3]
        assert_eq!(sw_ops.len(), 2 + 4 * 2);
        let def_lbl = sw_ops[1];
        let mut lit_to_lbl = BTreeMap::new();
        let mut k = 2;
        while k + 1 < sw_ops.len() {
            lit_to_lbl.insert(sw_ops[k], sw_ops[k + 1]);
            k += 2;
        }
        assert_eq!(
            lit_to_lbl[&0], lit_to_lbl[&1],
            "empty fallthrough shares label"
        );
        assert_ne!(lit_to_lbl[&1], lit_to_lbl[&2]);
        assert_ne!(lit_to_lbl[&2], lit_to_lbl[&0xFFFF_FFFF]);
        assert_ne!(def_lbl, lit_to_lbl[&0]);
        assert_ne!(def_lbl, sw_ops[0]);
    }

    #[test]
    fn sm5_switch_missing_default_nested_in_loop_and_if_with_continue_and_nested_switch() {
        let f1 = 1.0f32.to_bits();
        let f5 = 5.0f32.to_bits();
        let dxbc = build_ps_with_body(
            &[
                // mov r0.xyzw, v0.xyzw
                0x0500_0036,
                0x0010_00F2,
                0,
                0x0010_1E46,
                0,
                // ftoi r1.x, v0.x
                0x0500_001B,
                0x0010_0012,
                1,
                0x0010_100A,
                0,
                // loop
                0x0100_0030,
                //   if_nz r1.x
                0x0304_001F,
                0x0010_000A,
                1,
                //     switch r1.x (no default!)
                0x0300_004C,
                0x0010_000A,
                1,
                //       case l(0)
                0x0300_0006,
                0x0000_4001,
                0,
                //         continue (0x07) -> enclosing loop continue label
                0x0100_0007,
                //       case l(1)
                0x0300_0006,
                0x0000_4001,
                1,
                //         switch r1.x (nested switch inside case!)
                0x0300_004C,
                0x0010_000A,
                1,
                //           case l(1)
                0x0300_0006,
                0x0000_4001,
                1,
                //             add r0.x, r0.x, l(5.0)
                0x0700_0000,
                0x0010_0012,
                0,
                0x0010_000A,
                0,
                0x0000_4001,
                f5,
                //             break
                0x0100_0002,
                //           case l(2) (trailing empty case)
                0x0300_0006,
                0x0000_4001,
                2,
                //         endswitch
                0x0100_0017,
                //         break (exits outer switch!)
                0x0100_0002,
                //         // Dead nested switch after break must be skipped cleanly!
                //         switch r1.x
                0x0300_004C,
                0x0010_000A,
                1,
                //           case l(9)
                0x0300_0006,
                0x0000_4001,
                9,
                //         endswitch
                0x0100_0017,
                //       case l(3)
                0x0300_0006,
                0x0000_4001,
                3,
                //         add r0.y, r0.y, l(1.0)
                0x0700_0000,
                0x0010_0022,
                0,
                0x0010_001A,
                0,
                0x0000_4001,
                f1,
                //     endswitch
                0x0100_0017,
                //   endif
                0x0100_0015,
                //   break (exits loop)
                0x0100_0002,
                // endloop
                0x0100_0016,
                // mov o0.xyzw, r0.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                0,
                // ret
                0x0100_003E,
            ],
            2,
        );
        let container = parse_dxbc_container(&dxbc).expect("parse nested switch DXBC");
        let compiled =
            lower_dxbc_to_spirv(&container, "ps_nested_switch", WaveTarget::Wave32, None)
                .expect("lower nested switch DXBC");
        crate::spirv::validate_spirv(&compiled.spirv.words).expect("valid SPIR-V nested switch");
        let insts = spv_instructions(&compiled.spirv.words);
        let switch_count = insts.iter().filter(|&&(op, _)| op == OP_SWITCH).count();
        assert_eq!(switch_count, 2, "expected 2 live OpSwitch instructions");
        assert!(compiled.spirv.validation.loop_merge_count >= 1);
    }

    #[test]
    fn sm5_switch_default_first_and_empty_switch_and_malformed_errors() {
        let f7 = 7.0f32.to_bits();
        let dxbc = build_ps_with_body(
            &[
                // mov r0.xyzw, v0.xyzw
                0x0500_0036,
                0x0010_00F2,
                0,
                0x0010_1E46,
                0,
                // ftoi r1.x, v0.x
                0x0500_001B,
                0x0010_0012,
                1,
                0x0010_100A,
                0,
                // switch r1.x (default before case, falling through into case 2)
                0x0300_004C,
                0x0010_000A,
                1,
                0x0100_000A, // default
                0x0700_0000, // add r0.x, r0.x, l(7.0)
                0x0010_0012,
                0,
                0x0010_000A,
                0,
                0x0000_4001,
                f7,
                0x0300_0006, // case l(2)
                0x0000_4001,
                2,
                0x0700_0000, // add r0.y, r0.y, l(7.0)
                0x0010_0022,
                0,
                0x0010_001A,
                0,
                0x0000_4001,
                f7,
                0x0100_0017, // endswitch
                // Empty switch r1.x; endswitch
                0x0300_004C,
                0x0010_000A,
                1,
                0x0100_0017,
                // mov o0.xyzw, r0.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                0,
                0x0100_003E,
            ],
            2,
        );
        let container = parse_dxbc_container(&dxbc).expect("parse default-first & empty switch");
        let compiled =
            lower_dxbc_to_spirv(&container, "ps_default_first", WaveTarget::Wave32, None)
                .expect("lower default-first & empty switch");
        crate::spirv::validate_spirv(&compiled.spirv.words).expect("valid SPIR-V");

        // Malformed: unterminated switch
        let bad_unterm = build_ps_with_body(&[0x0300_004C, 0x0010_000A, 0, 0x0100_003E], 1);
        let c1 = parse_dxbc_container(&bad_unterm).unwrap();
        assert!(lower_dxbc_to_spirv(&c1, "bad1", WaveTarget::Wave32, None).is_err());

        // Malformed: case outside switch
        let bad_case = build_ps_with_body(&[0x0300_0006, 0x0000_4001, 0, 0x0100_003E], 1);
        let c2 = parse_dxbc_container(&bad_case).unwrap();
        assert!(lower_dxbc_to_spirv(&c2, "bad2", WaveTarget::Wave32, None).is_err());

        // Malformed: endswitch outside switch
        let bad_end = build_ps_with_body(&[0x0100_0017, 0x0100_003E], 1);
        let c3 = parse_dxbc_container(&bad_end).unwrap();
        assert!(lower_dxbc_to_spirv(&c3, "bad3", WaveTarget::Wave32, None).is_err());
    }

    #[test]
    fn hlsl_switch_emits_native_sm5_switch_case_default_endswitch() {
        let src = r#"
            cbuffer Params : register(b0) { int mode; int count; };
            float4 main(float4 pos : SV_Position) : SV_Target0 {
                float4 out_c = float4(0.0, 0.0, 0.0, 1.0);
                for (int i = 0; i < count; i++) {
                    switch (mode + i) {
                        case 0:
                        case 1:
                            out_c.x += 0.25;
                            break;
                        case -1:
                            out_c.y += 0.5;
                            continue;
                        case 2:
                            out_c.z += 0.2;
                        default:
                            out_c.w = 1.0;
                            break;
                    }
                }
                return out_c;
            }
        "#;
        let opts = crate::hlsl::HlslCompileOptions {
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
            source_name: "switch_test.hlsl",
        };
        let dxbc = crate::hlsl::compile_hlsl_to_dxbc(src, &opts).expect("compile HLSL switch");
        let container = parse_dxbc_container(&dxbc).expect("parse HLSL switch DXBC");
        let prog = container.sm5_program.as_ref().expect("SM5 program");
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == Sm5Opcode::Switch));
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == Sm5Opcode::Case));
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == Sm5Opcode::Default));
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == Sm5Opcode::Endswitch));

        let compiled = lower_dxbc_to_spirv(&container, "hlsl_ps_switch", WaveTarget::Wave32, None)
            .expect("lower HLSL switch DXBC to SPIR-V");
        crate::spirv::validate_spirv(&compiled.spirv.words).expect("valid HLSL switch SPIR-V");
        let insts = spv_instructions(&compiled.spirv.words);
        assert!(insts.iter().any(|&(op, _)| op == OP_SWITCH));
    }

    #[test]
    fn sm5_extended_opcodes_indexable_temp_icb_half_firstbit_shi_uaddc_usubb_retc_deriv_nop() {
        let isgn = encode_dxbc_signature_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0x0F)]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_TARGET", 0, 0, 3, 0, 0x0F)]);
        let f1 = 1.0f32.to_bits();
        let f2 = 2.0f32.to_bits();
        let f3 = 3.0f32.to_bits();
        let f4 = 4.0f32.to_bits();
        let shex_body = vec![
            0x0100_086A, // dcl_globalFlags
            // D3D10_SB_OPCODE_CUSTOMDATA (0x35), class=3 (ICB), total 10 dwords (2 header + 2 vec4s)
            0x35 | (3 << 11),
            10,
            f1,
            f2,
            f3,
            f4,
            f4,
            f3,
            f2,
            f1,
            // dcl_indexableTemp x0[4], 4 (opcode 0x69)
            0x0400_0069,
            0,
            4,
            4,
            // dcl_indexRange v0.xyzw, 1 (opcode 0x5B)
            0x0400_005B,
            0x0010_10F2,
            0,
            1,
            // dcl_input_ps linear v0.xyzw
            0x0300_1062,
            0x0010_10F2,
            0,
            // dcl_output o0.xyzw
            0x0300_0065,
            0x0010_20F2,
            0,
            // dcl_temps 4
            0x0200_0068,
            4,
            // nop (0x3A)
            0x0100_003A,
            // ftoi r0.x, v0.x
            0x0500_001B,
            0x0010_0012,
            0,
            0x0010_100A,
            0,
            // mov x0[r0.x + 0].xyzw, v0.xyzw
            //   dst x0: 4-comp mask=F, type=3 (IndexableTemp), 2D (dim0=imm32(0), dim1=imm32+rel(3))
            0x0800_0036,
            2 | (0xF << 4) | (3 << 12) | (2 << 20) | (3 << 25),
            0,
            0,
            2 | (2 << 2) | (1 << 20),
            0,
            0x0010_1E46,
            0,
            // mov r1.xyzw, x0[r0.x + 0].xyzw
            0x0800_0036,
            0x0010_00F2,
            1,
            2 | (1 << 2) | (0xE4 << 4) | (3 << 12) | (2 << 20) | (3 << 25),
            0,
            0,
            2 | (2 << 2) | (1 << 20),
            0,
            // add r1.xyzw, r1.xyzw, icb[r0.x + 0].xyzw (type=9 ImmediateConstantBuffer, 1D imm32+rel)
            0x0900_0000,
            0x0010_00F2,
            1,
            0x0010_0E46,
            1,
            2 | (1 << 2) | (0xE4 << 4) | (9 << 12) | (1 << 20) | (3 << 22),
            0,
            2 | (2 << 2) | (1 << 20),
            0,
            // f32tof16 r2.x, r1.x (0x82)
            0x0500_0082,
            0x0010_0012,
            2,
            0x0010_000A,
            1,
            // f16tof32 r2.y, r2.x (0x83)
            0x0500_0083,
            0x0010_0022,
            2,
            0x0010_000A,
            2,
            // firstbit_shi r2.z, r0.x (0x89)
            0x0500_0089,
            0x0010_0042,
            2,
            0x0010_000A,
            0,
            // uaddc r3.x, r3.y, r0.x, l(7) (0x84)
            0x0900_0084,
            0x0010_0012,
            3,
            0x0010_0022,
            3,
            0x0010_000A,
            0,
            0x0000_4001,
            7,
            // usubb r3.z, r3.w, r3.x, l(3) (0x85)
            0x0900_0085,
            0x0010_0042,
            3,
            0x0010_0082,
            3,
            0x0010_000A,
            3,
            0x0000_4001,
            3,
            // deriv_rtx r1.x, r2.y (0x0B)
            0x0500_000B,
            0x0010_0012,
            1,
            0x0010_015A,
            2,
            // deriv_rty r1.y, r2.y (0x0C)
            0x0500_000C,
            0x0010_0022,
            1,
            0x0010_015A,
            2,
            // retc_nz r3.w (0x3F)
            0x0304_003F,
            0x0010_03FA,
            3,
            // mov o0.xyzw, r1.xyzw
            0x0500_0036,
            0x0010_20F2,
            0,
            0x0010_0E46,
            1,
            // ret
            0x0100_003E,
        ];
        let shex = pack_shex(0x0000_0050, &shex_body);
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse extended SM5 opcodes DXBC");
        let compiled = lower_dxbc_to_spirv(&container, "ps_ext_opcodes", WaveTarget::Wave32, None)
            .expect("lower extended SM5 opcodes to SPIR-V 1.5");
        crate::spirv::validate_spirv(&compiled.spirv.words).expect("valid SPIR-V extended ops");

        let insts = spv_instructions(&compiled.spirv.words);
        let has_op = |target: u16| insts.iter().any(|&(op, _)| op == target);
        let has_glsl = |ext: u32| {
            insts
                .iter()
                .any(|&(op, a)| op == OP_EXT_INST && a.get(3) == Some(&ext))
        };
        assert!(has_op(OP_I_ADD_CARRY), "expected OpIAddCarry for uaddc");
        assert!(has_op(OP_I_SUB_BORROW), "expected OpISubBorrow for usubb");
        assert!(has_op(OP_DPDX), "expected OpDPdx for deriv_rtx");
        assert!(has_op(OP_DPDY), "expected OpDPdy for deriv_rty");
        assert!(
            has_glsl(GLSL_PACK_HALF_2X16),
            "expected PackHalf2x16 for f32tof16"
        );
        assert!(
            has_glsl(GLSL_UNPACK_HALF_2X16),
            "expected UnpackHalf2x16 for f16tof32"
        );
        assert!(
            has_glsl(GLSL_FIND_S_MSB),
            "expected FindSMsb for firstbit_shi"
        );
    }

    #[test]
    fn sm5_hull_and_domain_triangle_and_quad_patches_lower_to_valid_tessellation_spirv() {
        use crate::tessellation::{
            build_sm5_domain_dxbc, build_sm5_hull_dxbc, validate_tessellation_spirv, Sm5DomainSpec,
            Sm5HullSpec, TessellatorDomain, TessellatorOutputPrimitive, TessellatorPartitioning,
        };

        // 1. Triangle patch HS & DS built via tessellation helpers pass full compile_dxbc_to_spirv.
        let compile_dxbc = |bytes: &[u8], name: &str| {
            crate::dxbc::compile_dxbc_to_spirv(
                bytes,
                name,
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            )
        };
        let tri_hs = build_sm5_hull_dxbc(&Sm5HullSpec {
            input_control_point_count: 3,
            output_control_point_count: 3,
            domain: TessellatorDomain::Tri,
            partitioning: TessellatorPartitioning::FractionalEven,
            output_primitive: TessellatorOutputPrimitive::TriangleCcw,
            max_tessfactor: Some(16.0),
            include_control_point_phase: true,
            fork_phase_instance_counts: vec![Some(1)],
            join_phase_instance_counts: vec![],
        });
        let (hs_compiled, _) =
            compile_dxbc(&tri_hs, "hs_tri").expect("compile tri hs_5_0 to SPIR-V");
        assert_eq!(hs_compiled.stage, ShaderStage::Hull);
        let hs_rep =
            validate_tessellation_spirv(&hs_compiled.spirv.words).expect("validate tri HS SPIR-V");
        assert_eq!(hs_rep.output_vertices, Some(3));
        assert_eq!(
            hs_compiled.spirv.validation.execution_model,
            EXEC_MODEL_TESSELLATION_CONTROL
        );
        assert!(
            spv_instructions(&hs_compiled.spirv.words)
                .iter()
                .any(|&(op, _)| op == OP_CONTROL_BARRIER),
            "expected OpControlBarrier between HS CP and fork phase"
        );

        let tri_ds = build_sm5_domain_dxbc(&Sm5DomainSpec {
            domain: TessellatorDomain::Tri,
            input_control_point_count: Some(3),
            emit_tess_factor_siv_input: true,
        });
        let (ds_compiled, _) =
            compile_dxbc(&tri_ds, "ds_tri").expect("compile tri ds_5_0 to SPIR-V");
        assert_eq!(ds_compiled.stage, ShaderStage::Domain);
        let ds_rep =
            validate_tessellation_spirv(&ds_compiled.spirv.words).expect("validate tri DS SPIR-V");
        assert_eq!(
            ds_compiled.spirv.validation.execution_model,
            EXEC_MODEL_TESSELLATION_EVALUATION
        );
        assert!(ds_rep
            .execution_modes
            .contains(&crate::tessellation::SpirvTessExecutionMode::Triangles));

        // 2. Quad pass-through HS (omitted CP phase + instanced fork phase) + Quad DS.
        let quad_hs = build_sm5_hull_dxbc(&Sm5HullSpec {
            input_control_point_count: 4,
            output_control_point_count: 4,
            domain: TessellatorDomain::Quad,
            partitioning: TessellatorPartitioning::FractionalOdd,
            output_primitive: TessellatorOutputPrimitive::TriangleCw,
            max_tessfactor: Some(64.0),
            include_control_point_phase: false,
            fork_phase_instance_counts: vec![Some(4)],
            join_phase_instance_counts: vec![Some(1)],
        });
        let (qhs_compiled, _) =
            compile_dxbc(&quad_hs, "hs_quad").expect("compile quad pass-through hs_5_0");
        let qhs_rep = validate_tessellation_spirv(&qhs_compiled.spirv.words)
            .expect("validate quad HS SPIR-V");
        assert_eq!(qhs_rep.output_vertices, Some(4));

        let quad_ds = build_sm5_domain_dxbc(&Sm5DomainSpec {
            domain: TessellatorDomain::Quad,
            input_control_point_count: Some(4),
            emit_tess_factor_siv_input: true,
        });
        let (qds_compiled, _) = compile_dxbc(&quad_ds, "ds_quad").expect("compile quad ds_5_0");
        let qds_rep = validate_tessellation_spirv(&qds_compiled.spirv.words)
            .expect("validate quad DS SPIR-V");
        assert!(qds_rep
            .execution_modes
            .contains(&crate::tessellation::SpirvTessExecutionMode::Quads));

        // 3. Isoline HS + DS with Line output primitive.
        let iso_hs = build_sm5_hull_dxbc(&Sm5HullSpec {
            input_control_point_count: 2,
            output_control_point_count: 2,
            domain: TessellatorDomain::Isoline,
            partitioning: TessellatorPartitioning::Integer,
            output_primitive: TessellatorOutputPrimitive::Line,
            max_tessfactor: Some(8.0),
            include_control_point_phase: true,
            fork_phase_instance_counts: vec![Some(1)],
            join_phase_instance_counts: vec![],
        });
        let (ihs_compiled, _) = compile_dxbc(&iso_hs, "hs_iso").expect("compile isoline hs_5_0");
        assert_eq!(
            validate_tessellation_spirv(&ihs_compiled.spirv.words)
                .expect("validate isoline HS SPIR-V")
                .output_vertices,
            Some(2)
        );
        let iso_ds = build_sm5_domain_dxbc(&Sm5DomainSpec {
            domain: TessellatorDomain::Isoline,
            input_control_point_count: Some(2),
            emit_tess_factor_siv_input: false,
        });
        let (ids_compiled, _) = compile_dxbc(&iso_ds, "ds_iso").expect("compile isoline ds_5_0");
        assert!(validate_tessellation_spirv(&ids_compiled.spirv.words)
            .expect("validate isoline DS SPIR-V")
            .execution_modes
            .contains(&crate::tessellation::SpirvTessExecutionMode::Isolines));

        // 4. Realistic triangle DS with barycentric math: o0 = vicp[0]*vDomain.x + vicp[1]*vDomain.y + vicp[2]*vDomain.z
        let isgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 0, 3, 0xF)]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 0, 3, 0xF)]);
        let vdom_x = (28u32 << 12) | 0x0000_0006; // vDomain.xxxx (dim=0, sel=swizzle, x)
        let vdom_y = (28u32 << 12) | 0x0000_0556; // vDomain.yyyy
        let vdom_z = (28u32 << 12) | 0x0000_0AA6; // vDomain.zzzz
        let mut realistic_body = vec![
            0x0100_0095 | (2 << 11), // dcl_tessellator_domain tri
            0x0100_0096 | (4 << 11), // dcl_tessellator_partitioning fractional_even
            0x0100_0097 | (4 << 11), // dcl_tessellator_output_primitive triangle_ccw
            0x0100_0093 | (3 << 11), // dcl_input_control_point_count 3
            0x0200_0068,
            2, // dcl_temps 2
            0x0400_005F,
            0x0021_90F2,
            3,
            0, // dcl_input vicp[3][0].xyzw
            0x0200_005F,
            0x0001_C072, // dcl_input vDomain.xyz
            0x0400_0067,
            0x0010_20F2,
            0,
            1, // dcl_output_siv o0.xyzw, position
        ];
        // mul r0.xyzw, vicp[0][0].xyzw, vDomain.xxxx
        realistic_body.extend_from_slice(&[0x0700_0038, 0x0010_00F2, 0, 0x0021_9E46, 0, 0, vdom_x]);
        // mad r0.xyzw, vicp[1][0].xyzw, vDomain.yyyy, r0.xyzw
        realistic_body.extend_from_slice(&[
            0x0A00_0032,
            0x0010_00F2,
            0,
            0x0021_9E46,
            1,
            0,
            vdom_y,
            0x0010_0E46,
            0,
        ]);
        // Fix mad length = 9 dwords (1 op + 2 dst + 3 vicp + 1 vdom + 2 r0)
        let mad1_pos = realistic_body.len() - 9;
        realistic_body[mad1_pos] = 0x0900_0032;
        // mad o0.xyzw, vicp[2][0].xyzw, vDomain.zzzz, r0.xyzw
        realistic_body.extend_from_slice(&[
            0x0900_0032,
            0x0010_20F2,
            0,
            0x0021_9E46,
            2,
            0,
            vdom_z,
            0x0010_0E46,
            0,
        ]);
        realistic_body.push(0x0100_003E); // ret
        let shex = pack_shex(0x0004_0050, &realistic_body);
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse realistic tri DS");
        let lowered = lower_dxbc_to_spirv(&container, "ds_bary_tri", WaveTarget::Wave32, None)
            .expect("lower realistic tri DS");
        validate_tessellation_spirv(&lowered.spirv.words)
            .expect("validate realistic tri DS SPIR-V");
        let insts = spv_instructions(&lowered.spirv.words);
        assert!(
            insts.iter().any(|&(op, _)| op == OP_F_MUL),
            "expected OpFMul for barycentric interpolation"
        );
        assert!(
            insts.iter().any(
                |&(op, a)| op == OP_F_ADD || (op == OP_EXT_INST && a.get(3) == Some(&GLSL_FMA))
            ),
            "expected OpFAdd or GLSL.std.450 Fma for barycentric interpolation"
        );
        assert!(insts.iter().any(|&(op, a)| op == OP_DECORATE
            && a.get(1) == Some(&DEC_BUILTIN)
            && a.get(2) == Some(&BUILTIN_TESS_COORD)));
    }

    #[test]
    fn entry293_sm5_tgsm_atomics_and_sync_flag_modes_validate() {
        // cs_5_0 testing TGSM structured + raw, imm_atomic_iadd & imm_atomic_cmp_exch on g#,
        // and sync_g (0x2 -> OpMemoryBarrier), sync_g_t (0x3 -> OpControlBarrier),
        // and sync_uglobal_t (0x9 -> OpControlBarrier with Device memory scope + UniformMemory).
        let body = [
            // dcl_temps 2
            0x0200_0068,
            2,
            // dcl_tgsm_structured g0, 4, 8
            0x0500_00A0,
            0x0011_F000,
            0,
            4,
            8,
            // dcl_thread_group 8, 1, 1
            0x0400_009B,
            8,
            1,
            1,
            // imm_atomic_iadd r0.x, g0, l(0, 0, 0, 0), l(1)
            0x0C00_00B4,
            0x0010_0012,
            0,
            0x0011_F000,
            0,
            0x0000_4002,
            0,
            0,
            0,
            0,
            0x0000_4001,
            1,
            // imm_atomic_cmp_exch r0.y, g0, l(0, 0, 0, 0), r0.x, l(7)
            0x0C00_00B9,
            0x0010_0022,
            0,
            0x0011_F000,
            0,
            0x0000_4002,
            0,
            0,
            0,
            0,
            0x0010_000A,
            0,
            0x0000_4001,
            7,
            // sync_g (flags=0x2 -> OpMemoryBarrier(Workgroup, AcquireRelease|WorkgroupMemory))
            0x0100_10BE,
            // sync_g_t (flags=0x3 -> OpControlBarrier(Workgroup, Workgroup, AcquireRelease|WorkgroupMemory))
            0x0100_18BE,
            // sync_uglobal_t (flags=0x9 -> OpControlBarrier(Workgroup, Device, AcquireRelease|UniformMemory))
            0x0100_48BE,
            // ret
            0x0100_003E,
        ];
        // Fix imm_atomic_cmp_exch length = 14 dwords (1 op + 2 r0.y + 2 g0 + 5 l(0,0,0,0) + 2 r0.x + 2 l(7))
        let mut body = body.to_vec();
        body[23] = 0x0E00_00B9;
        let shex = pack_shex(0x0005_0050, &body);
        let dxbc = build_dxbc_container(&[(b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse cs_5_0 TGSM atomics/sync");
        let lowered = lower_dxbc_to_spirv(&container, "cs_main", WaveTarget::Wave32, None)
            .expect("lower cs_5_0 TGSM atomics/sync");
        crate::spirv::validate_spirv(&lowered.spirv.words)
            .expect("cs_5_0 TGSM atomics/sync SPIR-V must validate");
        let insts = spv_instructions(&lowered.spirv.words);
        let const_u32_map: BTreeMap<u32, u32> = insts
            .iter()
            .filter(|&&(op, a)| op == OP_CONSTANT && a.len() >= 3)
            .map(|(_, a)| (a[1], a[2]))
            .collect();
        let iadd = insts
            .iter()
            .find(|&&(op, _)| op == OP_ATOMIC_I_ADD)
            .expect("expected OpAtomicIAdd on TGSM");
        assert_eq!(const_u32_map.get(&iadd.1[3]), Some(&SCOPE_WORKGROUP));
        let cas = insts
            .iter()
            .find(|&&(op, _)| op == OP_ATOMIC_COMPARE_EXCHANGE)
            .expect("expected OpAtomicCompareExchange on TGSM");
        assert_eq!(const_u32_map.get(&cas.1[3]), Some(&SCOPE_WORKGROUP));
        let mem_barriers: Vec<(Option<u32>, Option<u32>)> = insts
            .iter()
            .filter(|&&(op, _)| op == OP_MEMORY_BARRIER)
            .map(|(_, a)| {
                (
                    const_u32_map.get(&a[0]).copied(),
                    const_u32_map.get(&a[1]).copied(),
                )
            })
            .collect();
        assert!(mem_barriers.contains(&(
            Some(SCOPE_WORKGROUP),
            Some(SEMANTICS_ACQUIRE_RELEASE | SEMANTICS_WORKGROUP_MEMORY),
        )));
        let ctrl_barriers: Vec<(Option<u32>, Option<u32>, Option<u32>)> = insts
            .iter()
            .filter(|&&(op, _)| op == OP_CONTROL_BARRIER)
            .map(|(_, a)| {
                (
                    const_u32_map.get(&a[0]).copied(),
                    const_u32_map.get(&a[1]).copied(),
                    const_u32_map.get(&a[2]).copied(),
                )
            })
            .collect();
        assert!(ctrl_barriers.contains(&(
            Some(SCOPE_WORKGROUP),
            Some(SCOPE_WORKGROUP),
            Some(SEMANTICS_ACQUIRE_RELEASE | SEMANTICS_WORKGROUP_MEMORY),
        )));
        assert!(ctrl_barriers.contains(&(
            Some(SCOPE_WORKGROUP),
            Some(SCOPE_DEVICE),
            Some(SEMANTICS_ACQUIRE_RELEASE | SEMANTICS_UNIFORM_MEMORY | SEMANTICS_IMAGE_MEMORY),
        )));
    }

    #[test]
    fn entry296_sm5_dual_source_blending_structured_bufinfo_and_dyn_cb1() {
        let isgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x0F),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[
            ("SV_Target", 0, 0, 3, 0, 0x0F),
            ("SV_Target", 1, 0, 3, 1, 0x0F),
        ]);
        // Helper tokens for SM5.0 ps_5_0:
        // - cb1[4] with dynamic relative index cb1[r0.x + 1].xyzw
        // - t1 structured SRV with stride 16 (and swizzled multi-comp offset l(0, 12, 0, 0).yyyy to test fallback)
        // - bufinfo r1.x, t1.x
        // - ld_structured r2.xy, r1.x, l(0, 12, 0, 0).yyyy, t1.xyzw
        // - writes o0 and o1
        let body: &[u32] = &[
            // dcl_constantbuffer cb1[4], immediateIndexed (0x59)
            0x0400_0059,
            0x0020_8E46, // cb1[4]
            1,
            4,
            // dcl_resource_structured t1, 16 (0xA2)
            0x0400_00A2,
            0x0010_7000, // t1
            1,
            16,
            // dcl_input_ps linear v1.xyzw (0x62, interp=2 linear)
            0x0300_1062,
            0x0010_10F2, // v1.xyzw
            1,
            // dcl_output o0.xyzw (0x65)
            0x0300_0065,
            0x0010_20F2,
            0,
            // dcl_output o1.xyzw (0x65)
            0x0300_0065,
            0x0010_20F2,
            1,
            // dcl_temps 3 (0x68)
            0x0200_0068,
            3,
            // ftou r0.x, v1.x (0x1C)
            0x0500_001C,
            0x0010_0012,
            0,
            0x0010_100A,
            1,
            // bufinfo r1.x, t1.x (0x79)
            0x0500_0079,
            0x0010_0012,
            1,
            0x0010_700A,
            1,
            // ld_structured r2.xy, r1.x, l(0, 12, 0, 0).yyyy, t1.xyzw (0xA7)
            0x0D00_00A7,
            0x0010_0032, // r2.xy
            2,
            0x0010_000A, // r1.x
            1,
            0x0000_4556, // l(0, 12, 0, 0).yyyy (num_comp=2 (4-comp), sel=swizzle(0x55), imm32)
            0,
            12,
            0,
            0,
            0x0010_7E46, // t1.xyzw
            1,
            // add o0.xyzw, cb1[r0.x + 1].xyzw, r2.xyxy (0x00)
            0x0A00_0000,
            0x0020_20F2, // o0.xyzw
            0,
            0x00E0_8E46, // cb1[r0.x + 1].xyzw: 2D (dim0=imm32(1), dim1=imm32+rel(3))
            1,
            1,
            0x0010_000A, // r0.x
            0,
            0x0010_0446, // r2.xyxy
            2,
            // mov o1.xyzw, v1.xyzw (0x36)
            0x0500_0036,
            0x0010_20F2,
            1,
            0x0010_1E46,
            1,
            // ret
            0x0100_003E,
        ];
        // Fix exact instruction word counts:
        // dcl_constantbuffer: 4 words (0x0400_0059)
        // dcl_resource_structured: 4 words (0x0400_00A2)
        // dcl_input_ps: 3 words (0x0300_1062)
        // dcl_output o0: 3 words (0x0300_0065)
        // dcl_output o1: 3 words (0x0300_0065)
        // dcl_temps: 2 words (0x0200_0068)
        // ftou r0.x, v1.x: 5 words (0x0500_001C)
        // bufinfo r1.x, t1.x: 5 words (0x0500_0079)
        // ld_structured: 1op + 2(r2) + 2(r1) + 5(imm4) + 2(t1) = 12 words (0x0C00_00A7)
        // add o0, cb1[r0.x+1], r2.xyxy: 1op + 2(o0) + 5(cb1[r0.x+1]) + 2(r2) = 10 words (0x0A00_0000)
        // mov o1, v1: 5 words (0x0500_0036)
        // ret: 1 word
        // Fix operand tokens:
        // cb1[4]: 2D imm32,imm32 = 0x0020_8E46 (reg_type=8 CB, dim=2, rep0=0, rep1=0)
        // o0.xyzw: 1D imm32 = 0x0010_20F2
        // cb1[r0.x+1].xyzw: 2D rep0=imm32(0) rep1=imm32+rel(3) -> (3<<25) = 0x0620_8E46
        // l(0,12,0,0).yyyy: imm32 4-comp swizzle=0x55 -> 0x0000_4556 (check: bits 0..1=2 (4-comp), bits 2..3=1 (swizzle), bits 4..11=0x55, bits 12..19=4 (imm32))
        let mut body = body.to_vec();
        body[29] = 0x0C00_00A7; // ld_structured 12 words
        body[34] = 0x0000_4552; // l(0, 12, 0, 0).yyyy: num_comp=2 (4-comp), sel=swizzle(0), swz=0x55 (<<4=0x550), type=4 (<<12=0x4000)
        body[42] = 0x0010_20F2; // o0.xyzw (1D, not 2D)
        body[44] = 0x0620_8E46; // cb1[r0.x+1].xyzw (2D, dim0=0 imm32, dim1=3 imm32+rel)
        let shex = pack_shex(0x0000_0050, &body); // ps_5_0
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse ps_5_0 dual-src + struct + cb1");
        assert!(detect_dxbc_dual_source_outputs(&container));

        // 1. Default lowering: Location 0 and Location 1, no DEC_INDEX.
        let standard = lower_sm5_dxbc_to_spirv(&container, "ps_std", WaveTarget::Wave32, None)
            .expect("lower standard ps_5_0");
        let std_insts = spv_instructions(&standard.spirv.words);
        assert!(std_insts
            .iter()
            .all(|&(op, a)| !(op == OP_DECORATE && a.get(1) == Some(&DEC_INDEX))));
        let std_locs: BTreeSet<u32> = std_insts
            .iter()
            .filter(|&&(op, a)| op == OP_DECORATE && a.len() == 3 && a[1] == DEC_LOCATION)
            .map(|(_, a)| a[2])
            .collect();
        assert!(std_locs.contains(&0) && std_locs.contains(&1));

        // Verify t1 binding is distinct from t0 (spirv_binding_for_srv(1)) and cb1 uses spirv_binding_for_cbv(1).
        assert!(standard
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::StructuredSrv
                && b.register == 1
                && b.spirv_binding == spirv_binding_for_srv(1)));
        assert!(standard
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::ConstantBuffer
                && b.register == 1
                && b.spirv_binding == spirv_binding_for_cbv(1)));

        // 2. Dual-source blending mode: BOTH Fragment outputs have Location 0, with Index 0 and Index 1.
        let dual = lower_sm5_dxbc_to_spirv_with_options(
            &container,
            "ps_dual",
            WaveTarget::Wave32,
            Sm5LowerOptions {
                dual_source_blending: true,
            },
            None,
        )
        .expect("lower dual-source ps_5_0");
        crate::spirv::validate_spirv(&dual.spirv.words)
            .expect("dual-source ps_5_0 SPIR-V must validate");
        let dual_insts = spv_instructions(&dual.spirv.words);
        let mut loc_by_var = BTreeMap::new();
        let mut idx_by_var = BTreeMap::new();
        for &(op, a) in &dual_insts {
            if op == OP_DECORATE && a.len() == 3 {
                if a[1] == DEC_LOCATION {
                    loc_by_var.insert(a[0], a[2]);
                } else if a[1] == DEC_INDEX {
                    idx_by_var.insert(a[0], a[2]);
                }
            }
        }
        assert_eq!(
            idx_by_var.len(),
            2,
            "expected 2 dual-source outputs with Index"
        );
        let mut seen_indices = BTreeSet::new();
        for (&var, &idx) in &idx_by_var {
            assert_eq!(loc_by_var.get(&var).copied(), Some(0));
            seen_indices.insert(idx);
        }
        assert_eq!(seen_indices, BTreeSet::from([0, 1]));

        // Verify dynamic cb1 indexing emitted a UMin clamp + runtime array length query for bufinfo.
        assert!(dual_insts.iter().any(|&(op, _)| op == OP_ARRAY_LENGTH));
        assert!(dual_insts
            .iter()
            .any(|&(op, a)| op == OP_EXT_INST && a.len() >= 4 && a[3] == GLSL_U_MIN));
    }

    #[test]
    fn entry306_sm5_cb_rel_index_cache_and_cond_modifiers() {
        let isgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x0F),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        // ps_5_0 covering:
        // - dcl_immediateConstantBuffer (2 vec4s)
        // - dcl_constantbuffer cb0[4], immediateIndexed
        // - dcl_resource_structured t0, 32
        // - dynamic CB load cb0[r0.x + 1].x followed by static cb0[1].x (must NOT reuse dynamic cache)
        // - ld_structured r2.x, r0.x, l(16), t0.xxxx
        // - lt/ge/eq/ne + and/or/not on float comparison masks
        // - round_ni/round_pi/round_ne/round_z
        // - movc_sat with |r0.x| abs modifier on condition operand
        // - discard_z -v0.y with negate modifier on condition operand
        let body: &[u32] = &[
            // customdata dcl_immediateConstantBuffer (class=3, 2 vec4s = 8 dwords, total 10 dwords)
            0x0000_1835,
            10,
            0x3F80_0000,
            0x0000_0000,
            0x0000_0000,
            0x3F80_0000,
            0x0000_0000,
            0x3F80_0000,
            0x3F80_0000,
            0x0000_0000,
            // dcl_constantbuffer cb0[4], immediateIndexed
            0x0400_0059,
            0x0020_8E46,
            0,
            4,
            // dcl_resource_structured t0, 32
            0x0400_00A2,
            0x0010_7000,
            0,
            32,
            // dcl_input_ps linear v0.xyzw
            0x0300_1062,
            0x0010_10F2,
            0,
            // dcl_output o0.xyzw
            0x0300_0065,
            0x0010_20F2,
            0,
            // dcl_temps 6
            0x0200_0068,
            6,
            // ftou r0.x, v0.x
            0x0500_001C,
            0x0010_0012,
            0,
            0x0010_100A,
            0,
            // mov r1.x, cb0[r0.x + 1].x (relative indexed load at base slot 1)
            0x0800_0036,
            0x0010_0012,
            1,
            0x0620_800A,
            0,
            1,
            0x0010_000A,
            0,
            // mov r1.y, cb0[1].x (static load at slot 1: must NOT be poisoned by r1.x dynamic load)
            0x0600_0036,
            0x0010_0022,
            1,
            0x0020_800A,
            0,
            1,
            // ld_structured r2.x, r0.x, l(16), t0.xxxx
            0x0900_00A7,
            0x0010_0012,
            2,
            0x0010_000A,
            0,
            0x0000_4001,
            16,
            0x0010_700A,
            0,
            // mov r2.y, icb[0].x
            0x0500_0036,
            0x0010_0022,
            2,
            0x0010_900A,
            0,
            // lt r3.x, r1.x, r1.y
            0x0700_0031,
            0x0010_0012,
            3,
            0x0010_000A,
            1,
            0x0010_001A,
            1,
            // ge r3.y, r1.x, r2.y
            0x0700_001D,
            0x0010_0022,
            3,
            0x0010_000A,
            1,
            0x0010_001A,
            2,
            // eq r3.z, r2.x, r2.y
            0x0700_0018,
            0x0010_0042,
            3,
            0x0010_000A,
            2,
            0x0010_001A,
            2,
            // ne r3.w, r1.x, r2.x
            0x0700_0039,
            0x0010_0082,
            3,
            0x0010_000A,
            1,
            0x0010_000A,
            2,
            // and r4.x, r3.x, r3.y
            0x0700_0001,
            0x0010_0012,
            4,
            0x0010_000A,
            3,
            0x0010_001A,
            3,
            // or r4.y, r3.z, r3.w
            0x0700_003C,
            0x0010_0022,
            4,
            0x0010_002A,
            3,
            0x0010_003A,
            3,
            // not r4.z, r4.y
            0x0500_003B,
            0x0010_0042,
            4,
            0x0010_001A,
            4,
            // round_ni r5.x, v0.x
            0x0500_0041,
            0x0010_0012,
            5,
            0x0010_100A,
            0,
            // round_pi r5.y, v0.y
            0x0500_0042,
            0x0010_0022,
            5,
            0x0010_101A,
            0,
            // round_ne r5.z, v0.z
            0x0500_0040,
            0x0010_0042,
            5,
            0x0010_102A,
            0,
            // round_z r5.w, v0.w
            0x0500_0043,
            0x0010_0082,
            5,
            0x0010_103A,
            0,
            // movc_sat r4.w, |r5.x|, l(2.0), l(-1.0) (bit 13 = sat, ext_type=1 abs=2 on cond)
            0x0A00_2037,
            0x0010_0082,
            4,
            0x8010_000A,
            0x0000_0081,
            5,
            0x0000_4001,
            0x4000_0000,
            0x0000_4001,
            0xBF80_0000,
            // discard_z -v0.y (bit 18 = 0 for _z, ext_type=1 neg=1 on cond)
            0x0400_000D,
            0x8010_101A,
            0x0000_0041,
            0,
            // add r4.xyzw, r4.xyzw, r5.xyzw (keep round_ni/pi/ne/z results live through spv_opt)
            0x0700_0000,
            0x0010_00F2,
            4,
            0x0010_0E46,
            4,
            0x0010_0E46,
            5,
            // mov o0.xyzw, r4.xyzw
            0x0500_0036,
            0x0010_20F2,
            0,
            0x0010_0E46,
            4,
            // ret
            0x0100_003E,
        ];
        let shex = pack_shex(0x0000_0050, body);
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let container = parse_dxbc_container(&dxbc).expect("parse entry306 SM5 PS");
        let lowered = lower_sm5_dxbc_to_spirv(&container, "entry306_ps", WaveTarget::Wave32, None)
            .expect("lower entry306 SM5 PS");
        crate::spirv::validate_spirv(&lowered.spirv.words)
            .expect("entry306 SM5 PS SPIR-V must validate");
        let insts = spv_instructions(&lowered.spirv.words);

        // Must emit two distinct OpAccessChain loads on cb0 (one dynamic, one static index 1).
        let cb0_var = insts
            .iter()
            .find_map(|&(op, a)| {
                (op == OP_DECORATE && a.len() == 3 && a[1] == DEC_BINDING && a[2] == 0)
                    .then_some(a[0])
            })
            .expect("cb0 variable decorated at binding 0");
        let cb0_chains = insts
            .iter()
            .filter(|&&(op, a)| op == OP_ACCESS_CHAIN && a.len() >= 5 && a[2] == cb0_var)
            .count();
        assert_eq!(
            cb0_chains, 2,
            "dynamic cb0[r0.x+1] must not poison static cb0[1] cache"
        );

        // Condition modifiers on movc_sat |r5.x| and discard_z -v0.y must emit FAbs, FNegate, NClamp.
        assert!(insts
            .iter()
            .any(|&(op, a)| op == OP_EXT_INST && a.len() >= 4 && a[3] == GLSL_F_ABS));
        assert!(insts.iter().any(|&(op, _)| op == OP_F_NEGATE));
        assert!(insts
            .iter()
            .any(|&(op, a)| op == OP_EXT_INST && a.len() >= 4 && a[3] == GLSL_N_CLAMP));
        // Rounding modes, ICB composite, comparisons, logical ops, kill.
        for gop in [GLSL_FLOOR, GLSL_CEIL, GLSL_ROUND_EVEN, GLSL_TRUNC] {
            assert!(
                insts
                    .iter()
                    .any(|&(op, a)| op == OP_EXT_INST && a.len() >= 4 && a[3] == gop),
                "missing GLSL rounding ext inst {gop}"
            );
        }
        assert!(insts.iter().any(|&(op, _)| op == OP_CONSTANT_COMPOSITE));
        for req in [
            OP_F_ORD_LESS_THAN,
            OP_F_ORD_GREATER_THAN_EQUAL,
            OP_F_ORD_EQUAL,
            OP_F_UNORD_NOT_EQUAL,
            OP_LOGICAL_AND,
            OP_LOGICAL_OR,
            OP_SELECT,
            OP_KILL,
        ] {
            assert!(
                insts.iter().any(|&(op, _)| op == req),
                "missing SPIR-V opcode {req}"
            );
        }
        // `not r4.z, r4.y` emits OpLogicalNot which spv_opt folds into swapped OpSelect arms.
        let select_count = insts.iter().filter(|&&(op, _)| op == OP_SELECT).count();
        assert!(
            insts.iter().any(|&(op, _)| op == OP_LOGICAL_NOT) || select_count >= 3,
            "expected OpLogicalNot or folded swapped OpSelect arms (select_count={select_count})"
        );
    }
}

#[cfg(test)]
mod spv16_spec_audit_tests {
    use super::*;

    /// Locks down all SPIR-V 1.6 opcodes, enums, and GLSL.std.450 IDs against
    /// official Khronos SPIRV-Headers unified1 grammar JSONs.
    #[test]
    fn sm5_spirv_constants_match_khronos_spv16_spec() {
        assert_eq!(OP_EXTENSION, 10, "Opcode::OpExtension");
        assert_eq!(OP_EXT_INST_IMPORT, 11, "Opcode::OpExtInstImport");
        assert_eq!(OP_EXT_INST, 12, "Opcode::OpExtInst");
        assert_eq!(OP_MEMORY_MODEL, 14, "Opcode::OpMemoryModel");
        assert_eq!(OP_ENTRY_POINT, 15, "Opcode::OpEntryPoint");
        assert_eq!(OP_EXECUTION_MODE, 16, "Opcode::OpExecutionMode");
        assert_eq!(OP_CAPABILITY, 17, "Opcode::OpCapability");
        assert_eq!(OP_TYPE_VOID, 19, "Opcode::OpTypeVoid");
        assert_eq!(OP_TYPE_BOOL, 20, "Opcode::OpTypeBool");
        assert_eq!(OP_TYPE_INT, 21, "Opcode::OpTypeInt");
        assert_eq!(OP_TYPE_FLOAT, 22, "Opcode::OpTypeFloat");
        assert_eq!(OP_TYPE_VECTOR, 23, "Opcode::OpTypeVector");
        assert_eq!(OP_TYPE_IMAGE, 25, "Opcode::OpTypeImage");
        assert_eq!(OP_TYPE_SAMPLER, 26, "Opcode::OpTypeSampler");
        assert_eq!(OP_TYPE_SAMPLED_IMAGE, 27, "Opcode::OpTypeSampledImage");
        assert_eq!(OP_TYPE_ARRAY, 28, "Opcode::OpTypeArray");
        assert_eq!(OP_TYPE_RUNTIME_ARRAY, 29, "Opcode::OpTypeRuntimeArray");
        assert_eq!(OP_TYPE_STRUCT, 30, "Opcode::OpTypeStruct");
        assert_eq!(OP_TYPE_POINTER, 32, "Opcode::OpTypePointer");
        assert_eq!(OP_TYPE_FUNCTION, 33, "Opcode::OpTypeFunction");
        assert_eq!(OP_CONSTANT_TRUE, 41, "Opcode::OpConstantTrue");
        assert_eq!(OP_CONSTANT_FALSE, 42, "Opcode::OpConstantFalse");
        assert_eq!(OP_CONSTANT, 43, "Opcode::OpConstant");
        assert_eq!(OP_CONSTANT_COMPOSITE, 44, "Opcode::OpConstantComposite");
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
        assert_eq!(OP_CONVERT_F_TO_U, 109, "Opcode::OpConvertFToU");
        assert_eq!(OP_CONVERT_F_TO_S, 110, "Opcode::OpConvertFToS");
        assert_eq!(OP_CONVERT_S_TO_F, 111, "Opcode::OpConvertSToF");
        assert_eq!(OP_CONVERT_U_TO_F, 112, "Opcode::OpConvertUToF");
        assert_eq!(OP_BITCAST, 124, "Opcode::OpBitcast");
        assert_eq!(OP_S_NEGATE, 126, "Opcode::OpSNegate");
        assert_eq!(OP_F_NEGATE, 127, "Opcode::OpFNegate");
        assert_eq!(OP_I_ADD, 128, "Opcode::OpIAdd");
        assert_eq!(OP_F_ADD, 129, "Opcode::OpFAdd");
        assert_eq!(OP_I_SUB, 130, "Opcode::OpISub");
        assert_eq!(OP_F_SUB, 131, "Opcode::OpFSub");
        assert_eq!(OP_I_MUL, 132, "Opcode::OpIMul");
        assert_eq!(OP_F_MUL, 133, "Opcode::OpFMul");
        assert_eq!(OP_U_DIV, 134, "Opcode::OpUDiv");
        assert_eq!(OP_F_DIV, 136, "Opcode::OpFDiv");
        assert_eq!(OP_U_MOD, 137, "Opcode::OpUMod");
        assert_eq!(OP_I_ADD_CARRY, 149, "Opcode::OpIAddCarry");
        assert_eq!(OP_I_SUB_BORROW, 150, "Opcode::OpISubBorrow");
        assert_eq!(OP_U_MUL_EXTENDED, 151, "Opcode::OpUMulExtended");
        assert_eq!(OP_S_MUL_EXTENDED, 152, "Opcode::OpSMulExtended");
        assert_eq!(OP_LOGICAL_NOT_EQUAL, 165, "Opcode::OpLogicalNotEqual");
        assert_eq!(OP_LOGICAL_OR, 166, "Opcode::OpLogicalOr");
        assert_eq!(OP_LOGICAL_AND, 167, "Opcode::OpLogicalAnd");
        assert_eq!(OP_LOGICAL_NOT, 168, "Opcode::OpLogicalNot");
        assert_eq!(OP_SELECT, 169, "Opcode::OpSelect");
        assert_eq!(OP_I_EQUAL, 170, "Opcode::OpIEqual");
        assert_eq!(OP_I_NOT_EQUAL, 171, "Opcode::OpINotEqual");
        assert_eq!(OP_U_GREATER_THAN_EQUAL, 174, "Opcode::OpUGreaterThanEqual");
        assert_eq!(OP_S_GREATER_THAN_EQUAL, 175, "Opcode::OpSGreaterThanEqual");
        assert_eq!(OP_U_LESS_THAN, 176, "Opcode::OpULessThan");
        assert_eq!(OP_S_LESS_THAN, 177, "Opcode::OpSLessThan");
        assert_eq!(OP_F_ORD_EQUAL, 180, "Opcode::OpFOrdEqual");
        assert_eq!(OP_F_UNORD_NOT_EQUAL, 183, "Opcode::OpFUnordNotEqual");
        assert_eq!(OP_F_ORD_LESS_THAN, 184, "Opcode::OpFOrdLessThan");
        assert_eq!(OP_F_ORD_GREATER_THAN, 186, "Opcode::OpFOrdGreaterThan");
        assert_eq!(OP_F_ORD_LESS_THAN_EQUAL, 188, "Opcode::OpFOrdLessThanEqual");
        assert_eq!(
            OP_F_ORD_GREATER_THAN_EQUAL, 190,
            "Opcode::OpFOrdGreaterThanEqual"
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
        assert_eq!(OP_NOT, 200, "Opcode::OpNot");
        assert_eq!(OP_BIT_FIELD_INSERT, 201, "Opcode::OpBitFieldInsert");
        assert_eq!(OP_BIT_FIELD_S_EXTRACT, 202, "Opcode::OpBitFieldSExtract");
        assert_eq!(OP_BIT_FIELD_U_EXTRACT, 203, "Opcode::OpBitFieldUExtract");
        assert_eq!(OP_BIT_REVERSE, 204, "Opcode::OpBitReverse");
        assert_eq!(OP_BIT_COUNT, 205, "Opcode::OpBitCount");
        assert_eq!(OP_DPDX, 207, "Opcode::OpDPdx");
        assert_eq!(OP_DPDY, 208, "Opcode::OpDPdy");
        assert_eq!(OP_DPDX_FINE, 210, "Opcode::OpDPdxFine");
        assert_eq!(OP_DPDY_FINE, 211, "Opcode::OpDPdyFine");
        assert_eq!(OP_DPDX_COARSE, 213, "Opcode::OpDPdxCoarse");
        assert_eq!(OP_DPDY_COARSE, 214, "Opcode::OpDPdyCoarse");
        assert_eq!(CAP_DERIVATIVE_CONTROL, 51, "Capability::DerivativeControl");
        assert_eq!(DEC_COHERENT, 23, "Decoration::Coherent");
        assert_eq!(
            EXEC_MODE_EARLY_FRAGMENT_TESTS, 9,
            "ExecutionMode::EarlyFragmentTests"
        );
        assert_eq!(OP_CONTROL_BARRIER, 224, "Opcode::OpControlBarrier");
        assert_eq!(OP_MEMORY_BARRIER, 225, "Opcode::OpMemoryBarrier");
        assert_eq!(OP_ATOMIC_EXCHANGE, 229, "Opcode::OpAtomicExchange");
        assert_eq!(
            OP_ATOMIC_COMPARE_EXCHANGE, 230,
            "Opcode::OpAtomicCompareExchange"
        );
        assert_eq!(OP_ATOMIC_I_ADD, 234, "Opcode::OpAtomicIAdd");
        assert_eq!(OP_ATOMIC_S_MIN, 236, "Opcode::OpAtomicSMin");
        assert_eq!(OP_ATOMIC_U_MIN, 237, "Opcode::OpAtomicUMin");
        assert_eq!(OP_ATOMIC_S_MAX, 238, "Opcode::OpAtomicSMax");
        assert_eq!(OP_ATOMIC_U_MAX, 239, "Opcode::OpAtomicUMax");
        assert_eq!(OP_ATOMIC_AND, 240, "Opcode::OpAtomicAnd");
        assert_eq!(OP_ATOMIC_OR, 241, "Opcode::OpAtomicOr");
        assert_eq!(OP_ATOMIC_XOR, 242, "Opcode::OpAtomicXor");
        assert_eq!(OP_EMIT_VERTEX, 218, "Opcode::OpEmitVertex");
        assert_eq!(OP_END_PRIMITIVE, 219, "Opcode::OpEndPrimitive");
        assert_eq!(OP_LOOP_MERGE, 246, "Opcode::OpLoopMerge");
        assert_eq!(OP_SELECTION_MERGE, 247, "Opcode::OpSelectionMerge");
        assert_eq!(OP_LABEL, 248, "Opcode::OpLabel");
        assert_eq!(OP_BRANCH, 249, "Opcode::OpBranch");
        assert_eq!(OP_BRANCH_CONDITIONAL, 250, "Opcode::OpBranchConditional");
        assert_eq!(OP_SWITCH, 251, "Opcode::OpSwitch");
        assert_eq!(OP_KILL, 252, "Opcode::OpKill");
        assert_eq!(OP_RETURN, 253, "Opcode::OpReturn");
        assert_eq!(GLSL_ROUND_EVEN, 2, "GLSL.std.450::RoundEven");
        assert_eq!(GLSL_TRUNC, 3, "GLSL.std.450::Trunc");
        assert_eq!(GLSL_F_ABS, 4, "GLSL.std.450::FAbs");
        assert_eq!(GLSL_FLOOR, 8, "GLSL.std.450::Floor");
        assert_eq!(GLSL_CEIL, 9, "GLSL.std.450::Ceil");
        assert_eq!(GLSL_FRACT, 10, "GLSL.std.450::Fract");
        assert_eq!(GLSL_SIN, 13, "GLSL.std.450::Sin");
        assert_eq!(GLSL_COS, 14, "GLSL.std.450::Cos");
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
        assert_eq!(
            CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING, 29,
            "Capability::SampledImageArrayDynamicIndexing"
        );
        assert_eq!(CAP_MIN_LOD, 42, "Capability::MinLod");
        assert_eq!(IMAGE_OPERAND_MIN_LOD, 0x80, "ImageOperands::MinLod");
        assert_eq!(OP_SPEC_CONSTANT, 50, "Opcode::OpSpecConstant");
        assert_eq!(DEC_SPEC_ID, 1, "Decoration::SpecId");
        assert_eq!(CAP_SAMPLED_1D, 43, "Capability::Sampled1D");
        assert_eq!(CAP_IMAGE_1D, 44, "Capability::Image1D");
        assert_eq!(CAP_IMAGE_CUBE_ARRAY, 34, "Capability::ImageCubeArray");
        assert_eq!(CAP_SAMPLED_CUBE_ARRAY, 45, "Capability::SampledCubeArray");
        assert_eq!(CAP_SAMPLED_BUFFER, 46, "Capability::SampledBuffer");
        assert_eq!(CAP_IMAGE_BUFFER, 47, "Capability::ImageBuffer");
        assert_eq!(CAP_IMAGE_MS_ARRAY, 48, "Capability::ImageMSArray");
        assert_eq!(CAP_IMAGE_QUERY, 50, "Capability::ImageQuery");
        assert_eq!(
            CAP_IMAGE_GATHER_EXTENDED, 25,
            "Capability::ImageGatherExtended"
        );
        assert_eq!(
            CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT, 55,
            "Capability::StorageImageReadWithoutFormat"
        );
        assert_eq!(
            CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT, 56,
            "Capability::StorageImageWriteWithoutFormat"
        );
        assert_eq!(CAP_SHADER_NON_UNIFORM, 5301, "Capability::ShaderNonUniform");
        assert_eq!(
            CAP_RUNTIME_DESCRIPTOR_ARRAY, 5302,
            "Capability::RuntimeDescriptorArray"
        );
        assert_eq!(
            CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING, 5307,
            "Capability::SampledImageArrayNonUniformIndexing"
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
        assert_eq!(SC_UNIFORM_CONSTANT, 0, "StorageClass::UniformConstant");
        assert_eq!(SC_INPUT, 1, "StorageClass::Input");
        assert_eq!(SC_UNIFORM, 2, "StorageClass::Uniform");
        assert_eq!(SC_OUTPUT, 3, "StorageClass::Output");
        assert_eq!(SC_WORKGROUP, 4, "StorageClass::Workgroup");
        assert_eq!(SC_FUNCTION, 7, "StorageClass::Function");
        assert_eq!(SC_STORAGE_BUFFER, 12, "StorageClass::StorageBuffer");
        assert_eq!(DEC_BLOCK, 2, "Decoration::Block");
        assert_eq!(DEC_ARRAY_STRIDE, 6, "Decoration::ArrayStride");
        assert_eq!(DEC_BUILTIN, 11, "Decoration::BuiltIn");
        assert_eq!(DEC_FLAT, 14, "Decoration::Flat");
        assert_eq!(DEC_LOCATION, 30, "Decoration::Location");
        assert_eq!(DEC_INDEX, 32, "Decoration::Index");
        assert_eq!(DEC_PATCH, 15, "Decoration::Patch");
        assert_eq!(DEC_BINDING, 33, "Decoration::Binding");
        assert_eq!(DEC_DESCRIPTOR_SET, 34, "Decoration::DescriptorSet");
        assert_eq!(DEC_OFFSET, 35, "Decoration::Offset");
        assert_eq!(DEC_NON_UNIFORM, 5300, "Decoration::NonUniform");
        assert_eq!(BUILTIN_POSITION, 0, "BuiltIn::Position");
        assert_eq!(BUILTIN_PRIMITIVE_ID, 7, "BuiltIn::PrimitiveId");
        assert_eq!(BUILTIN_INVOCATION_ID, 8, "BuiltIn::InvocationId");
        assert_eq!(BUILTIN_TESS_LEVEL_OUTER, 11, "BuiltIn::TessLevelOuter");
        assert_eq!(BUILTIN_TESS_LEVEL_INNER, 12, "BuiltIn::TessLevelInner");
        assert_eq!(BUILTIN_TESS_COORD, 13, "BuiltIn::TessCoord");
        assert_eq!(BUILTIN_FRAG_COORD, 15, "BuiltIn::FragCoord");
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
        assert_eq!(BUILTIN_VERTEX_INDEX, 42, "BuiltIn::VertexIndex");
        assert_eq!(BUILTIN_INSTANCE_INDEX, 43, "BuiltIn::InstanceIndex");
        assert_eq!(SCOPE_DEVICE, 1, "Scope::Device");
        assert_eq!(SCOPE_WORKGROUP, 2, "Scope::Workgroup");
        assert_eq!(SEMANTICS_RELAXED, 0x0000, "MemorySemantics::MaskNone");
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
    }
}
