//! Spec-compliant SPIR-V 1.5 binary emitter, structural validator, and end-to-end
//! RDNA2 -> IR -> SPIR-V compiler for M4 compute ALU and inline RayQuery workloads.
//!
//! Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
//! Spec: https://github.com/KhronosGroup/SPIRV-Registry/blob/main/extensions/KHR/SPV_KHR_ray_query.asciidoc

use crate::ir::{
    lift_rdna2_to_ir_with_inputs_and_vs_stride, lift_rdna2_to_ir_with_vs_stride, BindingDesc,
    BindingKind, BlockId, IrOp, IrTerminator, IrType, ShaderModule, ShaderStage, StageInputAttr,
    SubgroupOpKind, SubgroupScanMode, ValueId,
};
use crate::passes::{
    demerge_stages, lower_bvh_to_ray_query, lower_wave64_to_wave32, structurize_cfg, WaveTarget,
};
use crate::rdna2::{Rdna2Decoder, Rdna2Encoder, Rdna2Operand};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// SPIR-V magic number (`0x07230203`).
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5 version word (`0x00010500`), required for `SPV_KHR_ray_query` & core Vulkan 1.2+.
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

// SPIR-V opcodes
const OP_UNDEF: u16 = 1;
const OP_SOURCE_CONTINUED: u16 = 2;
const OP_SOURCE: u16 = 3;
const OP_SOURCE_EXTENSION: u16 = 4;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_STRING: u16 = 7;
const OP_LINE: u16 = 8;
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_EXECUTION_MODE_ID: u16 = 331;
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
const OP_TYPE_OPAQUE: u16 = 31;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_TYPE_EVENT: u16 = 34;
const OP_TYPE_DEVICE_EVENT: u16 = 35;
const OP_TYPE_RESERVE_ID: u16 = 36;
const OP_TYPE_QUEUE: u16 = 37;
const OP_TYPE_PIPE: u16 = 38;
const OP_TYPE_FORWARD_POINTER: u16 = 39;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_CONSTANT_SAMPLER: u16 = 45;
const OP_CONSTANT_NULL: u16 = 46;
const OP_SPEC_CONSTANT_TRUE: u16 = 48;
const OP_SPEC_CONSTANT_FALSE: u16 = 49;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u16 = 51;
const OP_SPEC_CONSTANT_OP: u16 = 52;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COPY_MEMORY: u16 = 63;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VECTOR_EXTRACT_DYNAMIC: u16 = 77;
const OP_VECTOR_INSERT_DYNAMIC: u16 = 78;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_COPY_OBJECT: u16 = 83;
const OP_TRANSPOSE: u16 = 84;
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_DECORATION_GROUP: u16 = 73;
const OP_GROUP_DECORATE: u16 = 74;
const OP_GROUP_MEMBER_DECORATE: u16 = 75;
const OP_MODULE_PROCESSED: u16 = 330;
const OP_DECORATE_ID: u16 = 332;
const OP_DECORATE_STRING: u16 = 5632;
const OP_MEMBER_DECORATE_STRING: u16 = 5633;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 91;
const OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 92;
const OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 93;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE: u16 = 100;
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
const OP_S_REM: u16 = 138;
const OP_S_MOD: u16 = 139;
const OP_F_REM: u16 = 140;
const OP_F_MOD: u16 = 141;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_MATRIX_TIMES_SCALAR: u16 = 143;
const OP_VECTOR_TIMES_MATRIX: u16 = 144;
const OP_MATRIX_TIMES_VECTOR: u16 = 145;
const OP_MATRIX_TIMES_MATRIX: u16 = 146;
const OP_OUTER_PRODUCT: u16 = 147;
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
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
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
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_STORE: u16 = 228;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_INCREMENT: u16 = 232;
const OP_ATOMIC_I_DECREMENT: u16 = 233;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpAtomicIAdd
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_I_SUB: u16 = 235;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_ATOMIC_F_ADD_EXT: u16 = 6035;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;
const OP_UNREACHABLE: u16 = 255;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpImageSparseSampleImplicitLod
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_NO_LINE: u16 = 317;
const OP_IMAGE_SPARSE_READ: u16 = 320;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_BEGIN_INVOCATION_INTERLOCK_EXT: u16 = 5364;
const OP_END_INVOCATION_INTERLOCK_EXT: u16 = 5365;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpDemoteToHelperInvocation
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformElect (opcode 333)
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformAll (opcode 334)
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformAny (opcode 335)
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformAllEqual (opcode 336)
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBroadcast (opcode 337)
const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBroadcastFirst (opcode 338)
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBallot (opcode 339)
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformInverseBallot (opcode 340)
const OP_GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBallotBitExtract (opcode 341)
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBallotBitCount (opcode 342)
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBallotFindLSB (opcode 343)
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBallotFindMSB (opcode 344)
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformShuffle (opcode 345)
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformShuffleXor (opcode 346)
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformShuffleUp (opcode 347)
const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformShuffleDown (opcode 348)
const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformIAdd (opcode 349)
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformFAdd (opcode 350)
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformIMul (opcode 351)
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformFMul (opcode 352)
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformSMin (opcode 353)
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformUMin (opcode 354)
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformFMin (opcode 355)
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformSMax (opcode 356)
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformUMax (opcode 357)
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformFMax (opcode 358)
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBitwiseAnd (opcode 359)
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBitwiseOr (opcode 360)
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBitwiseXor (opcode 361)
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformLogicalAnd (opcode 362)
const OP_GROUP_NON_UNIFORM_LOGICAL_AND: u16 = 362;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformLogicalOr (opcode 363)
const OP_GROUP_NON_UNIFORM_LOGICAL_OR: u16 = 363;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformLogicalXor (opcode 364)
const OP_GROUP_NON_UNIFORM_LOGICAL_XOR: u16 = 364;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformQuadBroadcast (opcode 365)
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformQuadSwap (opcode 366)
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_FWIDTH_FINE: u16 = 212;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_FWIDTH_COARSE: u16 = 215;

// SPV_KHR_ray_tracing / SPV_KHR_ray_query opcodes
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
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

// Capabilities & Storage Classes & Execution Models
const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_GEOMETRY_STREAMS: u32 = 54;
const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
const CAP_TESSELLATION: u32 = 3;
const CAP_VECTOR16: u32 = 7;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
const CAP_INT8: u32 = 39;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 28;
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_MIN_LOD: u32 = 42;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_INT64_IMAGE_EXT: u32 = 5016;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4434;
const CAP_STORAGE_PUSH_CONSTANT_16: u32 = 4435;
const CAP_STORAGE_INPUT_OUTPUT_16: u32 = 4436;
const CAP_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4448;
const CAP_UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4449;
const CAP_STORAGE_PUSH_CONSTANT_8: u32 = 4450;
const CAP_MULTI_VIEW: u32 = 4439;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;
const CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR: u32 = 5350;
const CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT: u32 = 5378;
const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5306;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_CROSS_WORKGROUP: u32 = 5;
const SC_FUNCTION: u32 = 7;
const SC_GENERIC: u32 = 8;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_IMAGE: u32 = 11;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

pub const EXEC_MODEL_VERTEX: u32 = 0;
pub const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
pub const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
pub const EXEC_MODEL_GEOMETRY: u32 = 3;
pub const EXEC_MODEL_FRAGMENT: u32 = 4;
pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub const EXEC_MODEL_KERNEL: u32 = 6;
pub const EXEC_MODEL_TASK_NV: u32 = 5267;
pub const EXEC_MODEL_MESH_NV: u32 = 5268;
pub const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
pub const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
pub const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
pub const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
pub const EXEC_MODEL_MISS_KHR: u32 = 5317;
pub const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
pub const EXEC_MODEL_TASK_EXT: u32 = 5364;
pub const EXEC_MODEL_MESH_EXT: u32 = 5365;

const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_SPACING_FRACTIONAL_EVEN: u32 = 2;
const EXEC_MODE_SPACING_FRACTIONAL_ODD: u32 = 3;
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_VERTEX_ORDER_CCW: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_ORIGIN_LOWER_LEFT: u32 = 8;
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const EXEC_MODE_POINT_MODE: u32 = 10;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_DEPTH_UNCHANGED: u32 = 16;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_ISOLINES: u32 = 25;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;
const EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR: u32 = 5290;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT: u32 = 5366;

const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const DEC_NON_UNIFORM: u32 = 5300;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_PATCH_VERTICES: u32 = 14;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_HELPER_INVOCATION: u32 = 23;
const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_SIZE: u32 = 25;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_VIEW_INDEX: u32 = 4440;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/GLSL.std.450.html
const GLSL_STD_450_ROUND: u32 = 1;
const GLSL_STD_450_ROUND_EVEN: u32 = 2;
const GLSL_STD_450_TRUNC: u32 = 3;
const GLSL_STD_450_FABS: u32 = 4;
const GLSL_STD_450_SABS: u32 = 5;
const GLSL_STD_450_FSIGN: u32 = 6;
const GLSL_STD_450_SSIGN: u32 = 7;
const GLSL_STD_450_FLOOR: u32 = 8;
const GLSL_STD_450_CEIL: u32 = 9;
const GLSL_STD_450_FRACT: u32 = 10;
const GLSL_STD_450_RADIANS: u32 = 11;
const GLSL_STD_450_DEGREES: u32 = 12;
const GLSL_STD_450_SIN: u32 = 13;
const GLSL_STD_450_COS: u32 = 14;
const GLSL_STD_450_TAN: u32 = 15;
const GLSL_STD_450_ASIN: u32 = 16;
const GLSL_STD_450_ACOS: u32 = 17;
const GLSL_STD_450_ATAN: u32 = 18;
const GLSL_STD_450_SINH: u32 = 19;
const GLSL_STD_450_COSH: u32 = 20;
const GLSL_STD_450_TANH: u32 = 21;
const GLSL_STD_450_POW: u32 = 26;
const GLSL_STD_450_EXP: u32 = 27;
const GLSL_STD_450_LOG: u32 = 28;
const GLSL_STD_450_EXP2: u32 = 29;
const GLSL_STD_450_LOG2: u32 = 30;
const GLSL_STD_450_SQRT: u32 = 31;
const GLSL_STD_450_INVERSE_SQRT: u32 = 32;
const GLSL_STD_450_DETERMINANT: u32 = 33;
const GLSL_STD_450_MATRIX_INVERSE: u32 = 34;
const GLSL_STD_450_MODF_STRUCT: u32 = 36;
const GLSL_STD_450_FMIN: u32 = 37;
const GLSL_STD_450_UMIN: u32 = 38;
const GLSL_STD_450_SMIN: u32 = 39;
const GLSL_STD_450_FMAX: u32 = 40;
const GLSL_STD_450_UMAX: u32 = 41;
const GLSL_STD_450_SMAX: u32 = 42;
const GLSL_STD_450_FCLAMP: u32 = 43;
const GLSL_STD_450_UCLAMP: u32 = 44;
const GLSL_STD_450_SCLAMP: u32 = 45;
const GLSL_STD_450_FMIX: u32 = 46;
const GLSL_STD_450_STEP: u32 = 48;
const GLSL_STD_450_SMOOTH_STEP: u32 = 49;
const GLSL_STD_450_FMA: u32 = 50;
const GLSL_STD_450_FREXP_STRUCT: u32 = 52;
const GLSL_STD_450_LDEXP: u32 = 53;
const GLSL_STD_450_PACK_HALF_2X16: u32 = 58;
const GLSL_STD_450_PACK_DOUBLE_2X32: u32 = 59;
const GLSL_STD_450_UNPACK_HALF_2X16: u32 = 62;
const GLSL_STD_450_UNPACK_DOUBLE_2X32: u32 = 65;
const GLSL_STD_450_LENGTH: u32 = 66;
const GLSL_STD_450_DISTANCE: u32 = 67;
const GLSL_STD_450_CROSS: u32 = 68;
const GLSL_STD_450_NORMALIZE: u32 = 69;
const GLSL_STD_450_REFLECT: u32 = 71;
const GLSL_STD_450_REFRACT: u32 = 72;
const GLSL_STD_450_FIND_I_LSB: u32 = 73;
const GLSL_STD_450_FIND_S_MSB: u32 = 74;
const GLSL_STD_450_FIND_U_MSB: u32 = 75;
const GLSL_STD_450_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_STD_450_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_STD_450_INTERPOLATE_AT_OFFSET: u32 = 78;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_SUBGROUP: u32 = 3;
const GROUP_OP_REDUCE: u32 = 0;
const GROUP_OP_INCLUSIVE_SCAN: u32 = 1;
const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;
const SEMANTICS_NONE: u32 = 0;

/// Structural validation report for emitted SPIR-V binaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpirvValidationReport {
    pub version: u32,
    pub bound: u32,
    pub instruction_count: usize,
    pub execution_model: u32,
    pub uses_ray_query: bool,
    pub uses_subgroup_ops: bool,
    pub uses_image_sampling: bool,
    pub uses_uniform_buffers: bool,
    pub uses_bindless_descriptors: bool,
    pub selection_merge_count: usize,
    pub loop_merge_count: usize,
}

/// Output of SPIR-V 1.5 codegen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvCompileResult {
    pub words: Vec<u32>,
    pub validation: SpirvValidationReport,
}

/// End-to-end RDNA2 -> IR -> SPIR-V 1.5 compilation artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledRdna2Shader {
    pub name: String,
    pub rdna2_instruction_count: usize,
    pub ir_module: ShaderModule,
    pub spirv: SpirvCompileResult,
}

fn encode_spirv_string(s: &str) -> Vec<u32> {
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

struct SpirvWriter {
    words: Vec<u32>,
    next_id: u32,
}

impl SpirvWriter {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn finish_with_header(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(5 + self.words.len());
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_5);
        out.push(0x5258_5331);
        out.push(self.next_id);
        out.push(0);
        out.extend_from_slice(&self.words);
        out
    }
}

/// Emits a spec-compliant SPIR-V 1.5 module (`Compute`, `Vertex`, or `Fragment`)
/// from a structurized `ShaderModule`.
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
pub fn emit_spirv(module: &ShaderModule) -> Result<SpirvCompileResult, AlError> {
    let exec_model = match module.stage {
        ShaderStage::Compute => EXEC_MODEL_GL_COMPUTE,
        ShaderStage::Vertex => EXEC_MODEL_VERTEX,
        ShaderStage::Fragment => EXEC_MODEL_FRAGMENT,
        other => {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "shader::spirv",
                format!(
                    "emit_spirv expects Compute, Vertex, or Fragment stage, got {other:?} (run demerge_stages first)"
                ),
            ));
        }
    };
    if !module.cfg_structurized {
        return Err(AlError::invalid_input(
            "shader::spirv",
            "module must pass structurize_cfg before SPIR-V emission",
        ));
    }

    let mut uses_ray_query = false;
    let mut uses_image_sampling = false;
    let mut uses_depth_image_sampling = false;
    let mut uses_storage_image_2d = false;
    let mut uses_storage_image_read = false;
    let mut uses_storage_image_write = false;
    let mut ubo_required_vec4s: BTreeMap<u32, u32> = BTreeMap::new();
    let mut uses_frexp_struct = false;
    let mut uses_bindless_descriptors = false;
    let mut uses_bindless_sampled_image = false;
    let mut uses_bindless_storage_buf = false;
    let mut uses_bindless_non_uniform_image = false;
    let mut uses_bindless_non_uniform_buf = false;
    let mut uses_subgroup = false;
    let mut uses_subgroup_vote = false;
    let mut uses_subgroup_ballot = false;
    let mut uses_subgroup_arithmetic = false;
    let mut uses_subgroup_shuffle = false;
    let mut uses_quad = false;
    let mut uses_u64 = false;
    let mut uses_gid = false;
    let mut uses_vertex_index = false;
    let mut uses_instance_index = false;
    let mut uses_sub_id = false;
    let mut uses_sub_size = false;
    let mut uses_builtin_pos = false;
    let mut input_locs: BTreeMap<u32, IrType> = BTreeMap::new();
    let mut output_locs: BTreeMap<u32, IrType> = BTreeMap::new();
    let mut val_types: BTreeMap<ValueId, IrType> = BTreeMap::new();
    let mut const_bools = BTreeSet::new();
    let mut const_u32s = BTreeSet::new();
    let mut const_f32s = BTreeSet::new();
    let mut const_u64s = BTreeSet::new();

    const_u32s.insert(0);
    const_u32s.insert(1);
    const_u32s.insert(SCOPE_SUBGROUP);

    for blk in &module.blocks {
        for inst in &blk.ops {
            if let Some(res) = inst.result {
                val_types.insert(res, inst.ty);
            }
            match &inst.op {
                IrOp::LoadInput { location } => {
                    input_locs.insert(*location, inst.ty);
                }
                IrOp::StoreBuiltInPosition(_) => {
                    uses_builtin_pos = true;
                }
                IrOp::StoreOutput { location, value } => {
                    let ty = val_types.get(value).copied().unwrap_or(IrType::Vec4F32);
                    output_locs.insert(*location, ty);
                }
                IrOp::RayQueryInit { .. }
                | IrOp::RayQueryProceed { .. }
                | IrOp::RayQueryCommittedHit { .. }
                | IrOp::RayQueryCommittedT { .. }
                | IrOp::RayQueryCommittedBarycentrics { .. }
                | IrOp::RayQueryCommittedFrontFace { .. } => uses_ray_query = true,
                IrOp::SampleTexture2d { lod, .. } => {
                    uses_image_sampling = true;
                    if lod.is_none() && module.stage != ShaderStage::Fragment {
                        const_f32s.insert(0.0f32.to_bits());
                    }
                }
                IrOp::SampleTexture2dArray { lod, .. } => {
                    uses_image_sampling = true;
                    uses_bindless_descriptors = true;
                    uses_bindless_sampled_image = true;
                    uses_bindless_non_uniform_image = true;
                    if lod.is_none() && module.stage != ShaderStage::Fragment {
                        const_f32s.insert(0.0f32.to_bits());
                    }
                }
                IrOp::SampleBindlessTexture2d {
                    image_non_uniform,
                    sampler_non_uniform,
                    lod,
                    ..
                } => {
                    uses_image_sampling = true;
                    uses_bindless_descriptors = true;
                    uses_bindless_sampled_image = true;
                    if *image_non_uniform || *sampler_non_uniform {
                        uses_bindless_non_uniform_image = true;
                    }
                    if lod.is_none() && module.stage != ShaderStage::Fragment {
                        const_f32s.insert(0.0f32.to_bits());
                    }
                }
                IrOp::LoadBindlessStorageU32 { non_uniform, .. }
                | IrOp::StoreBindlessStorageU32 { non_uniform, .. } => {
                    uses_bindless_descriptors = true;
                    uses_bindless_storage_buf = true;
                    if *non_uniform {
                        uses_bindless_non_uniform_buf = true;
                    }
                }
                IrOp::SampleTexture2dDref { .. } => {
                    uses_image_sampling = true;
                    uses_depth_image_sampling = true;
                    const_f32s.insert(0.0f32.to_bits());
                }
                IrOp::GatherTexture2d { component, .. } => {
                    uses_image_sampling = true;
                    const_u32s.insert((*component).min(3));
                }
                IrOp::FetchTexture2d { .. } => {
                    uses_image_sampling = true;
                }
                IrOp::LoadStorageImage2d { .. } => {
                    uses_storage_image_2d = true;
                    uses_storage_image_read = true;
                }
                IrOp::StoreStorageImage2d { .. } => {
                    uses_storage_image_2d = true;
                    uses_storage_image_write = true;
                }
                IrOp::BfeU32 { .. } | IrOp::BfeI32 { .. } => {
                    const_u32s.insert(0x1F);
                }
                IrOp::FrexpMantF32(_) => {
                    uses_frexp_struct = true;
                }
                IrOp::UniformLoadScalar {
                    binding,
                    dword_index,
                } => {
                    const_u32s.insert(*dword_index);
                    let v4 = dword_index / 4;
                    const_u32s.insert(v4);
                    let req = v4.saturating_add(1);
                    ubo_required_vec4s
                        .entry(*binding)
                        .and_modify(|n| *n = (*n).max(req))
                        .or_insert(req);
                }
                IrOp::UniformLoadVec4 {
                    binding,
                    vec4_index,
                } => {
                    const_u32s.insert(*vec4_index);
                    let req = vec4_index.saturating_add(1);
                    ubo_required_vec4s
                        .entry(*binding)
                        .and_modify(|n| *n = (*n).max(req))
                        .or_insert(req);
                    if module.bindings.iter().any(|b| {
                        b.binding == *binding
                            && matches!(
                                b.kind,
                                BindingKind::StorageBufferF32 { .. }
                                    | BindingKind::StorageBufferU32 { .. }
                            )
                    }) {
                        let base = vec4_index.saturating_mul(4);
                        for lane in 0..4u32 {
                            const_u32s.insert(base.saturating_add(lane));
                        }
                    }
                }
                IrOp::AtomicAddStorageU32 { .. } => {
                    const_u32s.insert(SCOPE_DEVICE);
                    const_u32s.insert(SEMANTICS_NONE);
                }
                IrOp::SubgroupBallot { .. }
                | IrOp::SubgroupBallotLo { .. }
                | IrOp::SubgroupBallotHi { .. }
                | IrOp::SubgroupBallotBitCount { .. }
                | IrOp::SubgroupBroadcastFirst { .. } => {
                    uses_subgroup = true;
                    uses_subgroup_ballot = true;
                }
                IrOp::WaveSplitMaskLo { .. }
                | IrOp::WaveSplitMaskHi { .. }
                | IrOp::SubgroupWqmNative(_)
                | IrOp::SubgroupElect => {
                    uses_subgroup = true;
                }
                IrOp::SubgroupAll { .. } | IrOp::SubgroupAny { .. } => {
                    uses_subgroup = true;
                    uses_subgroup_vote = true;
                }
                IrOp::SubgroupShuffle { .. } => {
                    uses_subgroup = true;
                    uses_subgroup_shuffle = true;
                }
                IrOp::SubgroupFAddReduce { .. } => {
                    uses_subgroup = true;
                    uses_subgroup_arithmetic = true;
                }
                IrOp::SubgroupGroupOp { mode, .. } => {
                    uses_subgroup = true;
                    uses_subgroup_arithmetic = true;
                    let group_op = match mode {
                        SubgroupScanMode::Reduce => GROUP_OP_REDUCE,
                        SubgroupScanMode::InclusiveScan => GROUP_OP_INCLUSIVE_SCAN,
                        SubgroupScanMode::ExclusiveScan => GROUP_OP_EXCLUSIVE_SCAN,
                    };
                    const_u32s.insert(group_op);
                }
                IrOp::SubgroupQuadBroadcast { .. }
                | IrOp::SubgroupQuadSwapHorizontal(_)
                | IrOp::SubgroupQuadSwapVertical(_)
                | IrOp::SubgroupQuadSwapDiagonal(_) => {
                    uses_subgroup = true;
                    uses_quad = true;
                }
                IrOp::GlobalInvocationIdX | IrOp::GlobalInvocationIdY => uses_gid = true,
                IrOp::VertexIndex => uses_vertex_index = true,
                IrOp::InstanceIndex => uses_instance_index = true,
                IrOp::SubgroupLocalInvocationId => {
                    uses_subgroup = true;
                    uses_sub_id = true;
                }
                IrOp::SubgroupSize => {
                    uses_subgroup = true;
                    uses_sub_size = true;
                }
                IrOp::ConstBool(b) => {
                    const_bools.insert(*b);
                }
                IrOp::ConstU32(u) => {
                    const_u32s.insert(*u);
                }
                IrOp::ConstF32(f) => {
                    const_f32s.insert(f.to_bits());
                }
                IrOp::ConstU64(u) => {
                    uses_u64 = true;
                    const_u64s.insert(*u);
                }
                _ => {}
            }
            if inst.ty == IrType::U64 {
                uses_u64 = true;
            }
        }
    }

    for b in &module.bindings {
        match b.kind {
            BindingKind::SampledImage2d | BindingKind::Sampler => {
                uses_image_sampling = true;
            }
            BindingKind::StorageImage2d => {
                uses_storage_image_2d = true;
            }
            BindingKind::SampledDepthImage2d => {
                uses_image_sampling = true;
                uses_depth_image_sampling = true;
            }
            BindingKind::SampledImage2dArray => {
                uses_image_sampling = true;
                uses_bindless_descriptors = true;
                uses_bindless_sampled_image = true;
            }
            BindingKind::BindlessSamplerArray => {
                uses_image_sampling = true;
                uses_bindless_descriptors = true;
                uses_bindless_sampled_image = true;
            }
            BindingKind::BindlessStorageBufferArray { .. } => {
                uses_bindless_descriptors = true;
                uses_bindless_storage_buf = true;
            }
            BindingKind::UniformBuffer { vec4_count } => {
                let effective = vec4_count
                    .max(1)
                    .max(ubo_required_vec4s.get(&b.binding).copied().unwrap_or(0));
                const_u32s.insert(effective);
            }
            _ => {}
        }
    }

    if uses_ray_query {
        const_u32s.insert(1); // CommittedIntersectionKHR = 1
    }
    if uses_quad {
        const_u32s.insert(0); // quad lane 0
        const_u32s.insert(1); // quad dir V
        const_u32s.insert(2); // quad dir D
    }
    if uses_u64 {
        const_u32s.insert(32);
    }

    let mut w = SpirvWriter::new();

    // Allocate well-known IDs
    let glsl_ext = w.alloc_id();
    let main_id = w.alloc_id();
    let t_void = w.alloc_id();
    let t_fn = w.alloc_id();
    let t_bool = w.alloc_id();
    let t_u32 = w.alloc_id();
    let t_i32 = w.alloc_id();
    let t_f32 = w.alloc_id();
    let t_u64 = if uses_u64 { Some(w.alloc_id()) } else { None };
    let t_v2f32 = w.alloc_id();
    let t_v2i32 = w.alloc_id();
    let t_v3f32 = w.alloc_id();
    let t_v4f32 = w.alloc_id();
    let t_v3u32 = w.alloc_id();
    let t_v4u32 = w.alloc_id();
    let t_ptr_in_v3u32 = w.alloc_id();
    let t_ptr_in_u32 = if uses_sub_id || uses_sub_size || uses_vertex_index || uses_instance_index {
        Some(w.alloc_id())
    } else {
        None
    };

    // Graphics stage PerVertex / Location I/O types & variables
    let t_pv_struct = if uses_builtin_pos {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_out_pv = if uses_builtin_pos {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_out_v4f32 = if uses_builtin_pos {
        Some(w.alloc_id())
    } else {
        None
    };
    let gl_pv_var = if uses_builtin_pos {
        Some(w.alloc_id())
    } else {
        None
    };
    let mut stage_ptr_types: BTreeMap<(u32, IrType), u32> = BTreeMap::new();
    let mut stage_in_vars: BTreeMap<u32, (IrType, u32, u32)> = BTreeMap::new();
    let mut stage_out_vars: BTreeMap<u32, (IrType, u32, u32)> = BTreeMap::new();
    for (&loc, &ty) in &input_locs {
        let ptr_ty = *stage_ptr_types
            .entry((SC_INPUT, ty))
            .or_insert_with(|| w.alloc_id());
        stage_in_vars.insert(loc, (ty, ptr_ty, w.alloc_id()));
    }
    for (&loc, &ty) in &output_locs {
        let ptr_ty = *stage_ptr_types
            .entry((SC_OUTPUT, ty))
            .or_insert_with(|| w.alloc_id());
        stage_out_vars.insert(loc, (ty, ptr_ty, w.alloc_id()));
    }

    let gl_gid_var = if uses_gid { Some(w.alloc_id()) } else { None };
    let gl_vid_var = if uses_vertex_index {
        Some(w.alloc_id())
    } else {
        None
    };
    let gl_iid_var = if uses_instance_index {
        Some(w.alloc_id())
    } else {
        None
    };
    let gl_sub_id_var = if uses_sub_id {
        Some(w.alloc_id())
    } else {
        None
    };
    let gl_sub_size_var = if uses_sub_size {
        Some(w.alloc_id())
    } else {
        None
    };

    // RayQuery types & variable
    let t_accel = if uses_ray_query {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_accel = if uses_ray_query {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_rq = if uses_ray_query {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_fn_rq = if uses_ray_query {
        Some(w.alloc_id())
    } else {
        None
    };

    // Sampled 2D image + sampler types
    let t_img_2d = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_img_2d = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_sampler = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_sampler = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_sampled_img_2d = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_img_2d_depth = if uses_depth_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_img_2d_depth = if uses_depth_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_sampled_img_2d_depth = if uses_depth_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_storage_img_2d = if uses_storage_image_2d {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_storage_img_2d = if uses_storage_image_2d {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_frexp_struct = if uses_frexp_struct {
        Some(w.alloc_id())
    } else {
        None
    };

    struct BindingTypes {
        binding: u32,
        kind: BindingKind,
        inner_arr_ty: u32,
        arr_ty: u32,
        struct_ty: u32,
        ptr_struct_ty: u32,
        ptr_elem_ty: u32,
        var_id: u32,
    }
    let mut binding_infos = Vec::new();
    for b in &module.bindings {
        match b.kind {
            BindingKind::StorageBufferF32 { .. } | BindingKind::StorageBufferU32 { .. } => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    inner_arr_ty: 0,
                    arr_ty: w.alloc_id(),
                    struct_ty: w.alloc_id(),
                    ptr_struct_ty: w.alloc_id(),
                    ptr_elem_ty: w.alloc_id(),
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::UniformBuffer { vec4_count } => {
                let effective = vec4_count
                    .max(1)
                    .max(ubo_required_vec4s.get(&b.binding).copied().unwrap_or(0));
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: BindingKind::UniformBuffer {
                        vec4_count: effective,
                    },
                    inner_arr_ty: 0,
                    arr_ty: w.alloc_id(),
                    struct_ty: w.alloc_id(),
                    ptr_struct_ty: w.alloc_id(),
                    ptr_elem_ty: w.alloc_id(),
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::BindlessStorageBufferArray { .. } => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    inner_arr_ty: w.alloc_id(),
                    arr_ty: w.alloc_id(),
                    struct_ty: w.alloc_id(),
                    ptr_struct_ty: w.alloc_id(),
                    ptr_elem_ty: w.alloc_id(),
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::AccelerationStructure => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    inner_arr_ty: 0,
                    arr_ty: 0,
                    struct_ty: 0,
                    ptr_struct_ty: t_ptr_accel.unwrap_or_else(|| w.alloc_id()),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::SampledImage2d => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    inner_arr_ty: 0,
                    arr_ty: 0,
                    struct_ty: 0,
                    ptr_struct_ty: t_ptr_img_2d.unwrap_or_else(|| w.alloc_id()),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::StorageImage2d => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    inner_arr_ty: 0,
                    arr_ty: 0,
                    struct_ty: 0,
                    ptr_struct_ty: t_ptr_storage_img_2d.unwrap_or_else(|| w.alloc_id()),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::SampledDepthImage2d => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    inner_arr_ty: 0,
                    arr_ty: 0,
                    struct_ty: 0,
                    ptr_struct_ty: t_ptr_img_2d_depth.unwrap_or_else(|| w.alloc_id()),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::SampledImage2dArray | BindingKind::BindlessSamplerArray => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    inner_arr_ty: 0,
                    arr_ty: w.alloc_id(),
                    struct_ty: 0,
                    ptr_struct_ty: w.alloc_id(),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::Sampler => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    inner_arr_ty: 0,
                    arr_ty: 0,
                    struct_ty: 0,
                    ptr_struct_ty: t_ptr_sampler.unwrap_or_else(|| w.alloc_id()),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
        }
    }

    // Pre-allocate NonUniform result IDs for bindless descriptor array accesses so
    // `OpDecorate %id NonUniform` can be emitted in Section 7 (Decorations).
    struct BindlessSampleIds {
        img_ptr: u32,
        img_val: u32,
        smp_ptr: u32,
        smp_val: u32,
        si_val: u32,
    }
    let mut bindless_ids: BTreeMap<(BlockId, usize), (u32, u32, u32)> = BTreeMap::new();
    let mut bindless_sample_ids: BTreeMap<(BlockId, usize), BindlessSampleIds> = BTreeMap::new();
    let mut bindless_buf_ptr_ids: BTreeMap<(BlockId, usize), (u32, bool)> = BTreeMap::new();
    if uses_bindless_descriptors {
        for blk in &module.blocks {
            for (inst_idx, inst) in blk.ops.iter().enumerate() {
                match &inst.op {
                    IrOp::SampleTexture2dArray { .. } => {
                        bindless_ids.insert(
                            (blk.id, inst_idx),
                            (w.alloc_id(), w.alloc_id(), w.alloc_id()),
                        );
                    }
                    IrOp::SampleBindlessTexture2d { .. } => {
                        bindless_sample_ids.insert(
                            (blk.id, inst_idx),
                            BindlessSampleIds {
                                img_ptr: w.alloc_id(),
                                img_val: w.alloc_id(),
                                smp_ptr: w.alloc_id(),
                                smp_val: w.alloc_id(),
                                si_val: w.alloc_id(),
                            },
                        );
                    }
                    IrOp::LoadBindlessStorageU32 { non_uniform, .. }
                    | IrOp::StoreBindlessStorageU32 { non_uniform, .. } => {
                        bindless_buf_ptr_ids
                            .insert((blk.id, inst_idx), (w.alloc_id(), *non_uniform));
                    }
                    _ => {}
                }
            }
        }
    }
    let uses_non_uniform = uses_bindless_non_uniform_image || uses_bindless_non_uniform_buf;

    // 1. Capabilities
    w.emit(OP_CAPABILITY, &[CAP_SHADER]);
    if uses_u64 {
        w.emit(OP_CAPABILITY, &[CAP_INT64]);
    }
    if uses_subgroup {
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
    }
    if uses_subgroup_vote {
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_VOTE]);
    }
    if uses_subgroup_arithmetic {
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_ARITHMETIC]);
    }
    if uses_subgroup_ballot {
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
    }
    if uses_subgroup_shuffle {
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_SHUFFLE]);
    }
    if uses_quad {
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_QUAD]);
    }
    if uses_ray_query {
        w.emit(OP_CAPABILITY, &[CAP_RAY_QUERY_KHR]);
    }
    if uses_storage_image_read {
        w.emit(OP_CAPABILITY, &[CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT]);
    }
    if uses_storage_image_write {
        w.emit(OP_CAPABILITY, &[CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT]);
    }
    if uses_bindless_descriptors {
        if uses_non_uniform {
            w.emit(OP_CAPABILITY, &[CAP_SHADER_NON_UNIFORM]);
        }
        w.emit(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
        if uses_bindless_sampled_image {
            w.emit(OP_CAPABILITY, &[CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING]);
            if uses_bindless_non_uniform_image {
                w.emit(
                    OP_CAPABILITY,
                    &[CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING],
                );
            }
        }
        if uses_bindless_storage_buf {
            w.emit(OP_CAPABILITY, &[CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING]);
            if uses_bindless_non_uniform_buf {
                w.emit(
                    OP_CAPABILITY,
                    &[CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING],
                );
            }
        }
    }

    // 2. Extensions
    if uses_ray_query {
        let ext_words = encode_spirv_string("SPV_KHR_ray_query");
        w.emit(OP_EXTENSION, &ext_words);
    }
    if uses_bindless_descriptors {
        let ext_words = encode_spirv_string("SPV_EXT_descriptor_indexing");
        w.emit(OP_EXTENSION, &ext_words);
    }

    // 3. ExtInstImport
    let mut ext_import_ops = vec![glsl_ext];
    ext_import_ops.extend_from_slice(&encode_spirv_string("GLSL.std.450"));
    w.emit(OP_EXT_INST_IMPORT, &ext_import_ops);

    // 4. MemoryModel
    w.emit(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

    // 5. EntryPoint (SPIR-V 1.4+ requires ALL referenced global variables in interface)
    let mut ep_ops = vec![exec_model, main_id];
    ep_ops.extend_from_slice(&encode_spirv_string("main"));
    if let Some(gid) = gl_gid_var {
        ep_ops.push(gid);
    }
    if let Some(vid) = gl_vid_var {
        ep_ops.push(vid);
    }
    if let Some(iid) = gl_iid_var {
        ep_ops.push(iid);
    }
    if let Some(sid) = gl_sub_id_var {
        ep_ops.push(sid);
    }
    if let Some(ssz) = gl_sub_size_var {
        ep_ops.push(ssz);
    }
    if let Some(pv) = gl_pv_var {
        ep_ops.push(pv);
    }
    for &(_, _, var_id) in stage_in_vars.values() {
        ep_ops.push(var_id);
    }
    for &(_, _, var_id) in stage_out_vars.values() {
        ep_ops.push(var_id);
    }
    for bi in &binding_infos {
        ep_ops.push(bi.var_id);
    }
    w.emit(OP_ENTRY_POINT, &ep_ops);

    // 6. ExecutionMode
    match module.stage {
        ShaderStage::Compute => {
            w.emit(
                OP_EXECUTION_MODE,
                &[
                    main_id,
                    EXEC_MODE_LOCAL_SIZE,
                    module.workgroup_size[0].max(1),
                    module.workgroup_size[1].max(1),
                    module.workgroup_size[2].max(1),
                ],
            );
        }
        ShaderStage::Fragment => {
            w.emit(OP_EXECUTION_MODE, &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
        }
        _ => {}
    }

    // 7. Decorations
    if let Some(gid) = gl_gid_var {
        w.emit(
            OP_DECORATE,
            &[gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
        );
    }
    if let Some(vid) = gl_vid_var {
        w.emit(OP_DECORATE, &[vid, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    }
    if let Some(iid) = gl_iid_var {
        w.emit(OP_DECORATE, &[iid, DEC_BUILTIN, BUILTIN_INSTANCE_INDEX]);
    }
    if let Some(sid) = gl_sub_id_var {
        w.emit(
            OP_DECORATE,
            &[sid, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
        );
    }
    if let Some(ssz) = gl_sub_size_var {
        w.emit(OP_DECORATE, &[ssz, DEC_BUILTIN, BUILTIN_SUBGROUP_SIZE]);
    }
    if let Some(pv_struct) = t_pv_struct {
        w.emit(OP_DECORATE, &[pv_struct, DEC_BLOCK]);
        w.emit(
            OP_MEMBER_DECORATE,
            &[pv_struct, 0, DEC_BUILTIN, BUILTIN_POSITION],
        );
    }
    for (&loc, &(_, _, var_id)) in &stage_in_vars {
        w.emit(OP_DECORATE, &[var_id, DEC_LOCATION, loc]);
    }
    for (&loc, &(_, _, var_id)) in &stage_out_vars {
        w.emit(OP_DECORATE, &[var_id, DEC_LOCATION, loc]);
    }
    for bi in &binding_infos {
        match bi.kind {
            BindingKind::StorageBufferF32 { readonly }
            | BindingKind::StorageBufferU32 { readonly } => {
                w.emit(OP_DECORATE, &[bi.arr_ty, DEC_ARRAY_STRIDE, 4]);
                w.emit(OP_DECORATE, &[bi.struct_ty, DEC_BLOCK]);
                w.emit(OP_MEMBER_DECORATE, &[bi.struct_ty, 0, DEC_OFFSET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_DESCRIPTOR_SET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_BINDING, bi.binding]);
                if readonly {
                    w.emit(OP_DECORATE, &[bi.var_id, DEC_NON_WRITABLE]);
                }
            }
            BindingKind::UniformBuffer { .. } => {
                w.emit(OP_DECORATE, &[bi.arr_ty, DEC_ARRAY_STRIDE, 16]);
                w.emit(OP_DECORATE, &[bi.struct_ty, DEC_BLOCK]);
                w.emit(OP_MEMBER_DECORATE, &[bi.struct_ty, 0, DEC_OFFSET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_DESCRIPTOR_SET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_BINDING, bi.binding]);
            }
            BindingKind::BindlessStorageBufferArray { readonly } => {
                w.emit(OP_DECORATE, &[bi.inner_arr_ty, DEC_ARRAY_STRIDE, 4]);
                w.emit(OP_DECORATE, &[bi.struct_ty, DEC_BLOCK]);
                w.emit(OP_MEMBER_DECORATE, &[bi.struct_ty, 0, DEC_OFFSET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_DESCRIPTOR_SET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_BINDING, bi.binding]);
                if readonly {
                    w.emit(OP_DECORATE, &[bi.var_id, DEC_NON_WRITABLE]);
                }
            }
            BindingKind::AccelerationStructure
            | BindingKind::SampledImage2d
            | BindingKind::SampledDepthImage2d
            | BindingKind::SampledImage2dArray
            | BindingKind::StorageImage2d
            | BindingKind::BindlessSamplerArray
            | BindingKind::Sampler => {
                w.emit(OP_DECORATE, &[bi.var_id, DEC_DESCRIPTOR_SET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_BINDING, bi.binding]);
            }
        }
    }
    for &(ptr_id, img_val, si_val) in bindless_ids.values() {
        w.emit(OP_DECORATE, &[ptr_id, DEC_NON_UNIFORM]);
        w.emit(OP_DECORATE, &[img_val, DEC_NON_UNIFORM]);
        w.emit(OP_DECORATE, &[si_val, DEC_NON_UNIFORM]);
    }
    for (
        &(blk_id, inst_idx),
        &BindlessSampleIds {
            img_ptr,
            img_val,
            smp_ptr,
            smp_val,
            si_val,
        },
    ) in &bindless_sample_ids
    {
        if let Some(blk) = module.blocks.iter().find(|b| b.id == blk_id) {
            if let Some(inst) = blk.ops.get(inst_idx) {
                if let IrOp::SampleBindlessTexture2d {
                    image_non_uniform,
                    sampler_non_uniform,
                    ..
                } = inst.op
                {
                    if image_non_uniform {
                        w.emit(OP_DECORATE, &[img_ptr, DEC_NON_UNIFORM]);
                        w.emit(OP_DECORATE, &[img_val, DEC_NON_UNIFORM]);
                    }
                    if sampler_non_uniform {
                        w.emit(OP_DECORATE, &[smp_ptr, DEC_NON_UNIFORM]);
                        w.emit(OP_DECORATE, &[smp_val, DEC_NON_UNIFORM]);
                    }
                    if image_non_uniform || sampler_non_uniform {
                        w.emit(OP_DECORATE, &[si_val, DEC_NON_UNIFORM]);
                    }
                }
            }
        }
    }
    for &(ptr_id, non_uniform) in bindless_buf_ptr_ids.values() {
        if non_uniform {
            w.emit(OP_DECORATE, &[ptr_id, DEC_NON_UNIFORM]);
        }
    }

    // 8. Types
    w.emit(OP_TYPE_VOID, &[t_void]);
    w.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    w.emit(OP_TYPE_BOOL, &[t_bool]);
    w.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    w.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    w.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    if let Some(u64_id) = t_u64 {
        w.emit(OP_TYPE_INT, &[u64_id, 64, 0]);
    }
    w.emit(OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
    w.emit(OP_TYPE_VECTOR, &[t_v2i32, t_i32, 2]);
    w.emit(OP_TYPE_VECTOR, &[t_v3f32, t_f32, 3]);
    w.emit(OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
    w.emit(OP_TYPE_VECTOR, &[t_v3u32, t_u32, 3]);
    w.emit(OP_TYPE_VECTOR, &[t_v4u32, t_u32, 4]);
    w.emit(OP_TYPE_POINTER, &[t_ptr_in_v3u32, SC_INPUT, t_v3u32]);
    if let Some(ptr_u32) = t_ptr_in_u32 {
        w.emit(OP_TYPE_POINTER, &[ptr_u32, SC_INPUT, t_u32]);
    }
    if let (Some(pv_struct), Some(ptr_pv), Some(ptr_out_v4)) =
        (t_pv_struct, t_ptr_out_pv, t_ptr_out_v4f32)
    {
        w.emit(OP_TYPE_STRUCT, &[pv_struct, t_v4f32]);
        w.emit(OP_TYPE_POINTER, &[ptr_pv, SC_OUTPUT, pv_struct]);
        w.emit(OP_TYPE_POINTER, &[ptr_out_v4, SC_OUTPUT, t_v4f32]);
    }
    for (&(sc, ty), &ptr_ty) in &stage_ptr_types {
        let base_ty = match ty {
            IrType::F32 => t_f32,
            IrType::Vec2F32 => t_v2f32,
            IrType::Vec3F32 => t_v3f32,
            IrType::Vec4F32 => t_v4f32,
            IrType::U32 => t_u32,
            IrType::I32 => t_i32,
            _ => t_v4f32,
        };
        w.emit(OP_TYPE_POINTER, &[ptr_ty, sc, base_ty]);
    }

    if let (Some(accel), Some(ptr_accel), Some(rq), Some(ptr_rq)) =
        (t_accel, t_ptr_accel, t_rq, t_ptr_fn_rq)
    {
        w.emit(OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[accel]);
        w.emit(OP_TYPE_POINTER, &[ptr_accel, SC_UNIFORM_CONSTANT, accel]);
        w.emit(OP_TYPE_RAY_QUERY_KHR, &[rq]);
        w.emit(OP_TYPE_POINTER, &[ptr_rq, SC_FUNCTION, rq]);
    }
    if let (Some(img), Some(ptr_img), Some(samp), Some(ptr_samp), Some(simg)) = (
        t_img_2d,
        t_ptr_img_2d,
        t_sampler,
        t_ptr_sampler,
        t_sampled_img_2d,
    ) {
        // OpTypeImage %f32 2D(1) Depth=0 Arrayed=0 MS=0 Sampled=1 Unknown(0)
        w.emit(OP_TYPE_IMAGE, &[img, t_f32, 1, 0, 0, 0, 1, 0]);
        w.emit(OP_TYPE_POINTER, &[ptr_img, SC_UNIFORM_CONSTANT, img]);
        w.emit(OP_TYPE_SAMPLER, &[samp]);
        w.emit(OP_TYPE_POINTER, &[ptr_samp, SC_UNIFORM_CONSTANT, samp]);
        w.emit(OP_TYPE_SAMPLED_IMAGE, &[simg, img]);
    }
    if let (Some(dimg), Some(ptr_dimg), Some(sdimg)) =
        (t_img_2d_depth, t_ptr_img_2d_depth, t_sampled_img_2d_depth)
    {
        // OpTypeImage %f32 2D(1) Depth=1 Arrayed=0 MS=0 Sampled=1 Unknown(0)
        w.emit(OP_TYPE_IMAGE, &[dimg, t_f32, 1, 1, 0, 0, 1, 0]);
        w.emit(OP_TYPE_POINTER, &[ptr_dimg, SC_UNIFORM_CONSTANT, dimg]);
        w.emit(OP_TYPE_SAMPLED_IMAGE, &[sdimg, dimg]);
    }
    if let (Some(simg), Some(ptr_simg)) = (t_storage_img_2d, t_ptr_storage_img_2d) {
        // OpTypeImage %f32 2D(1) Depth=0 Arrayed=0 MS=0 Sampled=2(storage) Unknown(0)
        w.emit(OP_TYPE_IMAGE, &[simg, t_f32, 1, 0, 0, 0, 2, 0]);
        w.emit(OP_TYPE_POINTER, &[ptr_simg, SC_UNIFORM_CONSTANT, simg]);
    }
    if let Some(frexp_st) = t_frexp_struct {
        w.emit(OP_TYPE_STRUCT, &[frexp_st, t_f32, t_i32]);
    }

    // 8. Scalar/Vector/Base Types & Constants (constants must precede OpTypeArray)
    let c_i32_0 = w.alloc_id();
    w.emit(OP_CONSTANT, &[t_i32, c_i32_0, 0]);

    let mut bool_map = BTreeMap::new();
    for b in const_bools {
        let id = w.alloc_id();
        w.emit(
            if b {
                OP_CONSTANT_TRUE
            } else {
                OP_CONSTANT_FALSE
            },
            &[t_bool, id],
        );
        bool_map.insert(b, id);
    }
    let mut u32_map = BTreeMap::new();
    for u in const_u32s {
        let id = w.alloc_id();
        w.emit(OP_CONSTANT, &[t_u32, id, u]);
        u32_map.insert(u, id);
    }
    let mut f32_map = BTreeMap::new();
    for bits in const_f32s {
        let id = w.alloc_id();
        w.emit(OP_CONSTANT, &[t_f32, id, bits]);
        f32_map.insert(bits, id);
    }
    let mut u64_map = BTreeMap::new();
    if let Some(u64_ty) = t_u64 {
        for u in const_u64s {
            let id = w.alloc_id();
            w.emit(OP_CONSTANT, &[u64_ty, id, u as u32, (u >> 32) as u32]);
            u64_map.insert(u, id);
        }
    }

    // 9. Descriptor Binding Compound Types
    for bi in &binding_infos {
        match bi.kind {
            BindingKind::StorageBufferF32 { .. } => {
                w.emit(OP_TYPE_RUNTIME_ARRAY, &[bi.arr_ty, t_f32]);
                w.emit(OP_TYPE_STRUCT, &[bi.struct_ty, bi.arr_ty]);
                w.emit(
                    OP_TYPE_POINTER,
                    &[bi.ptr_struct_ty, SC_STORAGE_BUFFER, bi.struct_ty],
                );
                w.emit(OP_TYPE_POINTER, &[bi.ptr_elem_ty, SC_STORAGE_BUFFER, t_f32]);
            }
            BindingKind::StorageBufferU32 { .. } => {
                w.emit(OP_TYPE_RUNTIME_ARRAY, &[bi.arr_ty, t_u32]);
                w.emit(OP_TYPE_STRUCT, &[bi.struct_ty, bi.arr_ty]);
                w.emit(
                    OP_TYPE_POINTER,
                    &[bi.ptr_struct_ty, SC_STORAGE_BUFFER, bi.struct_ty],
                );
                w.emit(OP_TYPE_POINTER, &[bi.ptr_elem_ty, SC_STORAGE_BUFFER, t_u32]);
            }
            BindingKind::UniformBuffer { vec4_count } => {
                let len_const = u32_map[&vec4_count.max(1)];
                w.emit(OP_TYPE_ARRAY, &[bi.arr_ty, t_v4f32, len_const]);
                w.emit(OP_TYPE_STRUCT, &[bi.struct_ty, bi.arr_ty]);
                w.emit(
                    OP_TYPE_POINTER,
                    &[bi.ptr_struct_ty, SC_UNIFORM, bi.struct_ty],
                );
                w.emit(OP_TYPE_POINTER, &[bi.ptr_elem_ty, SC_UNIFORM, t_v4f32]);
            }
            BindingKind::SampledImage2dArray => {
                let img = t_img_2d.unwrap();
                w.emit(OP_TYPE_RUNTIME_ARRAY, &[bi.arr_ty, img]);
                w.emit(
                    OP_TYPE_POINTER,
                    &[bi.ptr_struct_ty, SC_UNIFORM_CONSTANT, bi.arr_ty],
                );
            }
            BindingKind::BindlessSamplerArray => {
                let samp = t_sampler.unwrap();
                w.emit(OP_TYPE_RUNTIME_ARRAY, &[bi.arr_ty, samp]);
                w.emit(
                    OP_TYPE_POINTER,
                    &[bi.ptr_struct_ty, SC_UNIFORM_CONSTANT, bi.arr_ty],
                );
            }
            BindingKind::BindlessStorageBufferArray { .. } => {
                w.emit(OP_TYPE_RUNTIME_ARRAY, &[bi.inner_arr_ty, t_u32]);
                w.emit(OP_TYPE_STRUCT, &[bi.struct_ty, bi.inner_arr_ty]);
                w.emit(OP_TYPE_RUNTIME_ARRAY, &[bi.arr_ty, bi.struct_ty]);
                w.emit(
                    OP_TYPE_POINTER,
                    &[bi.ptr_struct_ty, SC_STORAGE_BUFFER, bi.arr_ty],
                );
                w.emit(OP_TYPE_POINTER, &[bi.ptr_elem_ty, SC_STORAGE_BUFFER, t_u32]);
            }
            BindingKind::AccelerationStructure
            | BindingKind::SampledImage2d
            | BindingKind::SampledDepthImage2d
            | BindingKind::StorageImage2d
            | BindingKind::Sampler => {}
        }
    }

    // 10. Global Variables
    if let Some(gid) = gl_gid_var {
        w.emit(OP_VARIABLE, &[t_ptr_in_v3u32, gid, SC_INPUT]);
    }
    if let (Some(vid), Some(ptr_u32)) = (gl_vid_var, t_ptr_in_u32) {
        w.emit(OP_VARIABLE, &[ptr_u32, vid, SC_INPUT]);
    }
    if let (Some(iid), Some(ptr_u32)) = (gl_iid_var, t_ptr_in_u32) {
        w.emit(OP_VARIABLE, &[ptr_u32, iid, SC_INPUT]);
    }
    if let (Some(sid), Some(ptr_u32)) = (gl_sub_id_var, t_ptr_in_u32) {
        w.emit(OP_VARIABLE, &[ptr_u32, sid, SC_INPUT]);
    }
    if let (Some(ssz), Some(ptr_u32)) = (gl_sub_size_var, t_ptr_in_u32) {
        w.emit(OP_VARIABLE, &[ptr_u32, ssz, SC_INPUT]);
    }
    if let (Some(pv_var), Some(ptr_pv)) = (gl_pv_var, t_ptr_out_pv) {
        w.emit(OP_VARIABLE, &[ptr_pv, pv_var, SC_OUTPUT]);
    }
    for &(_, ptr_ty, var_id) in stage_in_vars.values() {
        w.emit(OP_VARIABLE, &[ptr_ty, var_id, SC_INPUT]);
    }
    for &(_, ptr_ty, var_id) in stage_out_vars.values() {
        w.emit(OP_VARIABLE, &[ptr_ty, var_id, SC_OUTPUT]);
    }
    for bi in &binding_infos {
        let sc = match bi.kind {
            BindingKind::AccelerationStructure
            | BindingKind::SampledImage2d
            | BindingKind::SampledDepthImage2d
            | BindingKind::SampledImage2dArray
            | BindingKind::StorageImage2d
            | BindingKind::BindlessSamplerArray
            | BindingKind::Sampler => SC_UNIFORM_CONSTANT,
            BindingKind::UniformBuffer { .. } => SC_UNIFORM,
            _ => SC_STORAGE_BUFFER,
        };
        w.emit(OP_VARIABLE, &[bi.ptr_struct_ty, bi.var_id, sc]);
    }

    // 11. Function body
    w.emit(OP_FUNCTION, &[t_void, main_id, 0, t_fn]);

    let mut block_labels: BTreeMap<BlockId, u32> = BTreeMap::new();
    for blk in &module.blocks {
        block_labels.insert(blk.id, w.alloc_id());
    }

    let mut val_map: BTreeMap<ValueId, u32> = BTreeMap::new();
    let mut rq_vars: BTreeMap<ValueId, u32> = BTreeMap::new();
    let mut phi_patches: Vec<(usize, ValueId)> = Vec::new();

    // Allocate Function-scope RayQuery OpVariable(s) in entry block before any non-OpVariable.
    let mut entry_rq_allocs = Vec::new();
    if let Some(ptr_rq) = t_ptr_fn_rq {
        for blk in &module.blocks {
            for inst in &blk.ops {
                if matches!(inst.op, IrOp::RayQueryInit { .. }) {
                    if let Some(res) = inst.result {
                        let var_id = w.alloc_id();
                        rq_vars.insert(res, var_id);
                        entry_rq_allocs.push((ptr_rq, var_id));
                    }
                }
            }
        }
    }

    let spv_type = |ty: IrType| -> Result<u32, AlError> {
        match ty {
            IrType::Void => Ok(t_void),
            IrType::Bool => Ok(t_bool),
            IrType::U32 => Ok(t_u32),
            IrType::I32 => Ok(t_i32),
            IrType::F32 => Ok(t_f32),
            IrType::U64 => t_u64.ok_or_else(|| {
                AlError::new(
                    ErrorKind::BackendFailure,
                    "shader::spirv",
                    "missing u64 type",
                )
            }),
            IrType::Vec2F32 => Ok(t_v2f32),
            IrType::Vec3F32 => Ok(t_v3f32),
            IrType::Vec4F32 => Ok(t_v4f32),
            IrType::Vec4U32 => Ok(t_v4u32),
            IrType::RayQuery => t_rq.ok_or_else(|| {
                AlError::new(
                    ErrorKind::BackendFailure,
                    "shader::spirv",
                    "missing RayQueryKHR type",
                )
            }),
        }
    };

    for (blk_idx, blk) in module.blocks.iter().enumerate() {
        let lbl = block_labels[&blk.id];
        w.emit(OP_LABEL, &[lbl]);
        if blk_idx == 0 {
            for (ptr_rq, var_id) in &entry_rq_allocs {
                w.emit(OP_VARIABLE, &[*ptr_rq, *var_id, SC_FUNCTION]);
            }
        }

        for (inst_idx, inst) in blk.ops.iter().enumerate() {
            let res_ty = if inst.ty == IrType::Void {
                0
            } else {
                spv_type(inst.ty)?
            };
            let lookup = |v: ValueId| -> Result<u32, AlError> {
                val_map.get(&v).copied().ok_or_else(|| {
                    AlError::invalid_input(
                        "shader::spirv",
                        format!("SSA value {:?} used before definition", v),
                    )
                })
            };

            match &inst.op {
                IrOp::ConstBool(b) => {
                    if let Some(r) = inst.result {
                        val_map.insert(r, bool_map[b]);
                    }
                }
                IrOp::ConstU32(u) => {
                    if let Some(r) = inst.result {
                        val_map.insert(r, u32_map[u]);
                    }
                }
                IrOp::ConstF32(f) => {
                    if let Some(r) = inst.result {
                        val_map.insert(r, f32_map[&f.to_bits()]);
                    }
                }
                IrOp::ConstU64(u) => {
                    if let Some(r) = inst.result {
                        val_map.insert(r, u64_map[u]);
                    }
                }
                IrOp::GlobalInvocationIdX | IrOp::GlobalInvocationIdY => {
                    let gid_var = gl_gid_var.expect("gid variable present");
                    let loaded = w.alloc_id();
                    let comp = w.alloc_id();
                    let idx = if matches!(inst.op, IrOp::GlobalInvocationIdX) {
                        0
                    } else {
                        1
                    };
                    w.emit(OP_LOAD, &[t_v3u32, loaded, gid_var]);
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_u32, comp, loaded, idx]);
                    if let Some(r) = inst.result {
                        val_map.insert(r, comp);
                    }
                }
                IrOp::SubgroupLocalInvocationId => {
                    let sid_var = gl_sub_id_var.expect("sub id variable present");
                    let loaded = w.alloc_id();
                    w.emit(OP_LOAD, &[t_u32, loaded, sid_var]);
                    if let Some(r) = inst.result {
                        val_map.insert(r, loaded);
                    }
                }
                IrOp::SubgroupSize => {
                    let ssz_var = gl_sub_size_var.expect("sub size variable present");
                    let loaded = w.alloc_id();
                    w.emit(OP_LOAD, &[t_u32, loaded, ssz_var]);
                    if let Some(r) = inst.result {
                        val_map.insert(r, loaded);
                    }
                }
                IrOp::VertexIndex => {
                    let vid_var = gl_vid_var.expect("vertex index variable present");
                    let loaded = w.alloc_id();
                    w.emit(OP_LOAD, &[t_u32, loaded, vid_var]);
                    if let Some(r) = inst.result {
                        val_map.insert(r, loaded);
                    }
                }
                IrOp::InstanceIndex => {
                    let iid_var = gl_iid_var.expect("instance index variable present");
                    let loaded = w.alloc_id();
                    w.emit(OP_LOAD, &[t_u32, loaded, iid_var]);
                    if let Some(r) = inst.result {
                        val_map.insert(r, loaded);
                    }
                }
                IrOp::AddF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_ADD, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_SUB, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MulF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_MUL, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::FmaF32(a, b, c) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            res_ty,
                            id,
                            glsl_ext,
                            GLSL_STD_450_FMA,
                            lookup(*a)?,
                            lookup(*b)?,
                            lookup(*c)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::NegF32(a) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_NEGATE, &[res_ty, id, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::AbsF32(a)
                | IrOp::Exp2F32(a)
                | IrOp::Log2F32(a)
                | IrOp::SinF32(a)
                | IrOp::CosF32(a)
                | IrOp::FloorF32(a)
                | IrOp::CeilF32(a)
                | IrOp::TruncF32(a)
                | IrOp::FractF32(a)
                | IrOp::RoundEvenF32(a) => {
                    let inst_no = match &inst.op {
                        IrOp::AbsF32(_) => GLSL_STD_450_FABS,
                        IrOp::Exp2F32(_) => GLSL_STD_450_EXP2,
                        IrOp::Log2F32(_) => GLSL_STD_450_LOG2,
                        IrOp::SinF32(_) => GLSL_STD_450_SIN,
                        IrOp::CosF32(_) => GLSL_STD_450_COS,
                        IrOp::FloorF32(_) => GLSL_STD_450_FLOOR,
                        IrOp::CeilF32(_) => GLSL_STD_450_CEIL,
                        IrOp::TruncF32(_) => GLSL_STD_450_TRUNC,
                        IrOp::FractF32(_) => GLSL_STD_450_FRACT,
                        IrOp::RoundEvenF32(_) => GLSL_STD_450_ROUND_EVEN,
                        _ => unreachable!(),
                    };
                    let id = w.alloc_id();
                    w.emit(OP_EXT_INST, &[res_ty, id, glsl_ext, inst_no, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RcpF32(a) => {
                    let one = *f32_map
                        .get(&1.0f32.to_bits())
                        .unwrap_or_else(|| f32_map.values().next().unwrap());
                    let id = w.alloc_id();
                    w.emit(OP_F_DIV, &[res_ty, id, one, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RsqF32(a) | IrOp::SqrtF32(a) => {
                    let inst_no = if matches!(&inst.op, IrOp::RsqF32(_)) {
                        GLSL_STD_450_INVERSE_SQRT
                    } else {
                        GLSL_STD_450_SQRT
                    };
                    let id = w.alloc_id();
                    w.emit(OP_EXT_INST, &[res_ty, id, glsl_ext, inst_no, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MinF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            res_ty,
                            id,
                            glsl_ext,
                            GLSL_STD_450_FMIN,
                            lookup(*a)?,
                            lookup(*b)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MaxF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            res_ty,
                            id,
                            glsl_ext,
                            GLSL_STD_450_FMAX,
                            lookup(*a)?,
                            lookup(*b)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::Med3F32(a, b, c) => {
                    let va = lookup(*a)?;
                    let vb = lookup(*b)?;
                    let vc = lookup(*c)?;
                    let min_ab = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[res_ty, min_ab, glsl_ext, GLSL_STD_450_FMIN, va, vb],
                    );
                    let max_ab = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[res_ty, max_ab, glsl_ext, GLSL_STD_450_FMAX, va, vb],
                    );
                    let min_hi = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[res_ty, min_hi, glsl_ext, GLSL_STD_450_FMIN, max_ab, vc],
                    );
                    let med = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[res_ty, med, glsl_ext, GLSL_STD_450_FMAX, min_ab, min_hi],
                    );
                    val_map.insert(inst.result.unwrap(), med);
                }
                IrOp::AddU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_ADD, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_SUB, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MulU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_MUL, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::AndU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_BITWISE_AND, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::OrU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_BITWISE_OR, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::XorU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_BITWISE_XOR, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::ShlU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_SHIFT_LEFT_LOGICAL,
                        &[res_ty, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::ShrU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[res_ty, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::AshrI32(a, b) => {
                    let sa = w.alloc_id();
                    w.emit(OP_BITCAST, &[t_i32, sa, lookup(*a)?]);
                    let sh = w.alloc_id();
                    w.emit(OP_SHIFT_RIGHT_ARITHMETIC, &[t_i32, sh, sa, lookup(*b)?]);
                    let id = w.alloc_id();
                    w.emit(OP_BITCAST, &[t_u32, id, sh]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::PackHalf2x16(v) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            t_u32,
                            id,
                            glsl_ext,
                            GLSL_STD_450_PACK_HALF_2X16,
                            lookup(*v)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::UnpackHalf2x16(u) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            t_v2f32,
                            id,
                            glsl_ext,
                            GLSL_STD_450_UNPACK_HALF_2X16,
                            lookup(*u)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::BfeU32 {
                    base,
                    offset,
                    width,
                } => {
                    let mask_5 = u32_map[&0x1F];
                    let off5 = w.alloc_id();
                    w.emit(OP_BITWISE_AND, &[t_u32, off5, lookup(*offset)?, mask_5]);
                    let wid5 = w.alloc_id();
                    w.emit(OP_BITWISE_AND, &[t_u32, wid5, lookup(*width)?, mask_5]);
                    let id = w.alloc_id();
                    w.emit(
                        OP_BIT_FIELD_U_EXTRACT,
                        &[t_u32, id, lookup(*base)?, off5, wid5],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::BfeI32 {
                    base,
                    offset,
                    width,
                } => {
                    let mask_5 = u32_map[&0x1F];
                    let off5 = w.alloc_id();
                    w.emit(OP_BITWISE_AND, &[t_u32, off5, lookup(*offset)?, mask_5]);
                    let wid5 = w.alloc_id();
                    w.emit(OP_BITWISE_AND, &[t_u32, wid5, lookup(*width)?, mask_5]);
                    let base_i = w.alloc_id();
                    w.emit(OP_BITCAST, &[t_i32, base_i, lookup(*base)?]);
                    let ext_i = w.alloc_id();
                    w.emit(OP_BIT_FIELD_S_EXTRACT, &[t_i32, ext_i, base_i, off5, wid5]);
                    let id = w.alloc_id();
                    w.emit(OP_BITCAST, &[t_u32, id, ext_i]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::BfiB32 { mask, insert, base } => {
                    let vm = lookup(*mask)?;
                    let vi = lookup(*insert)?;
                    let vb = lookup(*base)?;
                    let a = w.alloc_id();
                    w.emit(OP_BITWISE_AND, &[t_u32, a, vm, vi]);
                    let not_m = w.alloc_id();
                    w.emit(OP_NOT, &[t_u32, not_m, vm]);
                    let b = w.alloc_id();
                    w.emit(OP_BITWISE_AND, &[t_u32, b, not_m, vb]);
                    let id = w.alloc_id();
                    w.emit(OP_BITWISE_OR, &[t_u32, id, a, b]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::FrexpMantF32(x) => {
                    let st_ty = t_frexp_struct.unwrap();
                    let st_id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            st_ty,
                            st_id,
                            glsl_ext,
                            GLSL_STD_450_FREXP_STRUCT,
                            lookup(*x)?,
                        ],
                    );
                    let id = w.alloc_id();
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_f32, id, st_id, 0]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::LdexpF32 { mant, exp_bits } => {
                    let exp_i = w.alloc_id();
                    w.emit(OP_BITCAST, &[t_i32, exp_i, lookup(*exp_bits)?]);
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            t_f32,
                            id,
                            glsl_ext,
                            GLSL_STD_450_LDEXP,
                            lookup(*mant)?,
                            exp_i,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CvtU32ToF32(a) => {
                    let id = w.alloc_id();
                    w.emit(OP_CONVERT_U_TO_F, &[res_ty, id, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CvtF32ToU32(a) => {
                    let id = w.alloc_id();
                    w.emit(OP_CONVERT_F_TO_U, &[res_ty, id, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CvtI32ToF32(a) => {
                    let sa = w.alloc_id();
                    w.emit(OP_BITCAST, &[t_i32, sa, lookup(*a)?]);
                    let id = w.alloc_id();
                    w.emit(OP_CONVERT_S_TO_F, &[res_ty, id, sa]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CvtF32ToI32(a) => {
                    let si = w.alloc_id();
                    w.emit(OP_CONVERT_F_TO_S, &[t_i32, si, lookup(*a)?]);
                    let id = w.alloc_id();
                    w.emit(OP_BITCAST, &[t_u32, id, si]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::BitcastU32ToF32(a) | IrOp::BitcastF32ToU32(a) => {
                    let id = w.alloc_id();
                    w.emit(OP_BITCAST, &[res_ty, id, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpLtF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_ORD_LESS_THAN, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpLeF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_F_ORD_LESS_THAN_EQUAL,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpGtF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_F_ORD_GREATER_THAN,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpGeF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_F_ORD_GREATER_THAN_EQUAL,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpEqF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_ORD_EQUAL, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpNeF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_F_UNORD_NOT_EQUAL,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpLtU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_U_LESS_THAN, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpLeU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_U_LESS_THAN_EQUAL,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpGtU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_U_GREATER_THAN, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpGeU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_U_GREATER_THAN_EQUAL,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpEqU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_EQUAL, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpNeU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_NOT_EQUAL, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpLtI32(a, b)
                | IrOp::CmpLeI32(a, b)
                | IrOp::CmpGtI32(a, b)
                | IrOp::CmpGeI32(a, b) => {
                    let sa = w.alloc_id();
                    let sb = w.alloc_id();
                    w.emit(OP_BITCAST, &[t_i32, sa, lookup(*a)?]);
                    w.emit(OP_BITCAST, &[t_i32, sb, lookup(*b)?]);
                    let cmp_opcode = match &inst.op {
                        IrOp::CmpLtI32(_, _) => OP_S_LESS_THAN,
                        IrOp::CmpLeI32(_, _) => OP_S_LESS_THAN_EQUAL,
                        IrOp::CmpGtI32(_, _) => OP_S_GREATER_THAN,
                        IrOp::CmpGeI32(_, _) => OP_S_GREATER_THAN_EQUAL,
                        _ => unreachable!(),
                    };
                    let id = w.alloc_id();
                    w.emit(cmp_opcode, &[t_bool, id, sa, sb]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::Select {
                    cond,
                    if_true,
                    if_false,
                } => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_SELECT,
                        &[
                            res_ty,
                            id,
                            lookup(*cond)?,
                            lookup(*if_true)?,
                            lookup(*if_false)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::LoadInput { location } => {
                    let &(_, _, var_id) = stage_in_vars.get(location).ok_or_else(|| {
                        AlError::invalid_input(
                            "shader::spirv",
                            format!("missing stage input location {location}"),
                        )
                    })?;
                    let loaded = w.alloc_id();
                    w.emit(OP_LOAD, &[res_ty, loaded, var_id]);
                    val_map.insert(inst.result.unwrap(), loaded);
                }
                IrOp::StoreBuiltInPosition(val) => {
                    let pv_var = gl_pv_var.ok_or_else(|| {
                        AlError::invalid_input("shader::spirv", "missing PerVertex BuiltIn var")
                    })?;
                    let ptr_out_v4 = t_ptr_out_v4f32.ok_or_else(|| {
                        AlError::invalid_input("shader::spirv", "missing PerVertex ptr type")
                    })?;
                    let ptr_id = w.alloc_id();
                    w.emit(OP_ACCESS_CHAIN, &[ptr_out_v4, ptr_id, pv_var, c_i32_0]);
                    w.emit(OP_STORE, &[ptr_id, lookup(*val)?]);
                }
                IrOp::StoreOutput { location, value } => {
                    let &(_, _, var_id) = stage_out_vars.get(location).ok_or_else(|| {
                        AlError::invalid_input(
                            "shader::spirv",
                            format!("missing stage output location {location}"),
                        )
                    })?;
                    w.emit(OP_STORE, &[var_id, lookup(*value)?]);
                }
                IrOp::Phi { incoming } => {
                    let id = w.alloc_id();
                    let mut ops = Vec::with_capacity(2 + incoming.len() * 2);
                    ops.push(res_ty);
                    ops.push(id);
                    let base_word = w.words.len() + 1;
                    for (idx, (pred_blk, val)) in incoming.iter().enumerate() {
                        if let Some(&spv_val) = val_map.get(val) {
                            ops.push(spv_val);
                        } else {
                            // Back-edge value from a block emitted later; patch after block loop.
                            phi_patches.push((base_word + 2 + idx * 2, *val));
                            ops.push(0);
                        }
                        ops.push(block_labels[pred_blk]);
                    }
                    w.emit(OP_PHI, &ops);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MakeVec2F32(x, y) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_COMPOSITE_CONSTRUCT,
                        &[t_v2f32, id, lookup(*x)?, lookup(*y)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MakeVec3F32(x, y, z) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_COMPOSITE_CONSTRUCT,
                        &[t_v3f32, id, lookup(*x)?, lookup(*y)?, lookup(*z)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MakeVec4F32(x, y, z, w_c) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_COMPOSITE_CONSTRUCT,
                        &[
                            t_v4f32,
                            id,
                            lookup(*x)?,
                            lookup(*y)?,
                            lookup(*z)?,
                            lookup(*w_c)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::ExtractVecF32 { vec, index } => {
                    let id = w.alloc_id();
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_f32, id, lookup(*vec)?, *index]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::LoadStorageF32 { binding, index }
                | IrOp::LoadStorageU32 { binding, index } => {
                    let expects_u32 = matches!(inst.op, IrOp::LoadStorageU32 { .. });
                    let bi = binding_infos
                        .iter()
                        .find(|b| b.binding == *binding)
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("unknown storage binding {binding}"),
                            )
                        })?;
                    let kind_ok = if expects_u32 {
                        matches!(bi.kind, BindingKind::StorageBufferU32 { .. })
                    } else {
                        matches!(bi.kind, BindingKind::StorageBufferF32 { .. })
                    };
                    if !kind_ok {
                        return Err(AlError::invalid_input(
                            "shader::spirv",
                            format!(
                                "binding {binding} is not a {}",
                                if expects_u32 {
                                    "StorageBufferU32"
                                } else {
                                    "StorageBufferF32"
                                }
                            ),
                        ));
                    }
                    let ptr_id = w.alloc_id();
                    let loaded_id = w.alloc_id();
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, lookup(*index)?],
                    );
                    w.emit(OP_LOAD, &[res_ty, loaded_id, ptr_id]);
                    val_map.insert(inst.result.unwrap(), loaded_id);
                }
                IrOp::StoreStorageF32 {
                    binding,
                    index,
                    value,
                }
                | IrOp::StoreStorageU32 {
                    binding,
                    index,
                    value,
                } => {
                    let expects_u32 = matches!(inst.op, IrOp::StoreStorageU32 { .. });
                    let bi = binding_infos
                        .iter()
                        .find(|b| b.binding == *binding)
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("unknown storage binding {binding}"),
                            )
                        })?;
                    let kind_ok = if expects_u32 {
                        matches!(bi.kind, BindingKind::StorageBufferU32 { .. })
                    } else {
                        matches!(bi.kind, BindingKind::StorageBufferF32 { .. })
                    };
                    if !kind_ok {
                        return Err(AlError::invalid_input(
                            "shader::spirv",
                            format!(
                                "binding {binding} is not a {}",
                                if expects_u32 {
                                    "StorageBufferU32"
                                } else {
                                    "StorageBufferF32"
                                }
                            ),
                        ));
                    }
                    let ptr_id = w.alloc_id();
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, lookup(*index)?],
                    );
                    w.emit(OP_STORE, &[ptr_id, lookup(*value)?]);
                }
                IrOp::AtomicAddStorageU32 {
                    binding,
                    index,
                    value,
                } => {
                    let bi = binding_infos
                        .iter()
                        .find(|b| b.binding == *binding)
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("unknown storage binding {binding}"),
                            )
                        })?;
                    if !matches!(bi.kind, BindingKind::StorageBufferU32 { .. }) {
                        return Err(AlError::invalid_input(
                            "shader::spirv",
                            format!("binding {binding} is not a StorageBufferU32"),
                        ));
                    }
                    let ptr_id = w.alloc_id();
                    let old_id = w.alloc_id();
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, lookup(*index)?],
                    );
                    w.emit(
                        OP_ATOMIC_I_ADD,
                        &[
                            t_u32,
                            old_id,
                            ptr_id,
                            u32_map[&SCOPE_DEVICE],
                            u32_map[&SEMANTICS_NONE],
                            lookup(*value)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), old_id);
                }
                IrOp::SampleTexture2d {
                    image_binding,
                    sampler_binding,
                    uv,
                    lod,
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_binding
                                && matches!(b.kind, BindingKind::SampledImage2d)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing SampledImage2d binding {image_binding}"),
                            )
                        })?;
                    let samp_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *sampler_binding && matches!(b.kind, BindingKind::Sampler)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing Sampler binding {sampler_binding}"),
                            )
                        })?;
                    let img_ty = t_img_2d.unwrap();
                    let samp_ty = t_sampler.unwrap();
                    let si_ty = t_sampled_img_2d.unwrap();
                    let img_val = w.alloc_id();
                    let samp_val = w.alloc_id();
                    let si_val = w.alloc_id();
                    let texel_id = w.alloc_id();
                    w.emit(OP_LOAD, &[img_ty, img_val, img_bi.var_id]);
                    w.emit(OP_LOAD, &[samp_ty, samp_val, samp_bi.var_id]);
                    w.emit(OP_SAMPLED_IMAGE, &[si_ty, si_val, img_val, samp_val]);
                    match lod {
                        Some(lod_val) => {
                            // ImageOperands: Lod = 0x2
                            w.emit(
                                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                &[
                                    t_v4f32,
                                    texel_id,
                                    si_val,
                                    lookup(*uv)?,
                                    0x2,
                                    lookup(*lod_val)?,
                                ],
                            );
                        }
                        None if module.stage == ShaderStage::Fragment => {
                            w.emit(
                                OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                                &[t_v4f32, texel_id, si_val, lookup(*uv)?],
                            );
                        }
                        None => {
                            let lod_zero = f32_map[&0.0f32.to_bits()];
                            w.emit(
                                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                &[t_v4f32, texel_id, si_val, lookup(*uv)?, 0x2, lod_zero],
                            );
                        }
                    }
                    val_map.insert(inst.result.unwrap(), texel_id);
                }
                IrOp::SampleTexture2dDref {
                    image_binding,
                    sampler_binding,
                    uv,
                    dref,
                    explicit_lod_zero,
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_binding
                                && matches!(
                                    b.kind,
                                    BindingKind::SampledDepthImage2d | BindingKind::SampledImage2d
                                )
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing SampledDepthImage2d binding {image_binding}"),
                            )
                        })?;
                    let samp_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *sampler_binding && matches!(b.kind, BindingKind::Sampler)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing Sampler binding {sampler_binding}"),
                            )
                        })?;
                    let is_depth = matches!(img_bi.kind, BindingKind::SampledDepthImage2d);
                    let img_ty = if is_depth {
                        t_img_2d_depth.unwrap()
                    } else {
                        t_img_2d.unwrap()
                    };
                    let si_ty = if is_depth {
                        t_sampled_img_2d_depth.unwrap()
                    } else {
                        t_sampled_img_2d.unwrap()
                    };
                    let samp_ty = t_sampler.unwrap();
                    let img_val = w.alloc_id();
                    let samp_val = w.alloc_id();
                    let si_val = w.alloc_id();
                    let dref_out = w.alloc_id();
                    w.emit(OP_LOAD, &[img_ty, img_val, img_bi.var_id]);
                    w.emit(OP_LOAD, &[samp_ty, samp_val, samp_bi.var_id]);
                    w.emit(OP_SAMPLED_IMAGE, &[si_ty, si_val, img_val, samp_val]);
                    if !*explicit_lod_zero && module.stage == ShaderStage::Fragment {
                        w.emit(
                            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                            &[t_f32, dref_out, si_val, lookup(*uv)?, lookup(*dref)?],
                        );
                    } else {
                        let lod_zero = f32_map[&0.0f32.to_bits()];
                        w.emit(
                            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                            &[
                                t_f32,
                                dref_out,
                                si_val,
                                lookup(*uv)?,
                                lookup(*dref)?,
                                0x2,
                                lod_zero,
                            ],
                        );
                    }
                    val_map.insert(inst.result.unwrap(), dref_out);
                }
                IrOp::GatherTexture2d {
                    image_binding,
                    sampler_binding,
                    uv,
                    component,
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_binding
                                && matches!(b.kind, BindingKind::SampledImage2d)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing SampledImage2d binding {image_binding}"),
                            )
                        })?;
                    let samp_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *sampler_binding && matches!(b.kind, BindingKind::Sampler)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing Sampler binding {sampler_binding}"),
                            )
                        })?;
                    let img_ty = t_img_2d.unwrap();
                    let samp_ty = t_sampler.unwrap();
                    let si_ty = t_sampled_img_2d.unwrap();
                    let img_val = w.alloc_id();
                    let samp_val = w.alloc_id();
                    let si_val = w.alloc_id();
                    let gather_id = w.alloc_id();
                    let comp_id = u32_map[&(*component).min(3)];
                    w.emit(OP_LOAD, &[img_ty, img_val, img_bi.var_id]);
                    w.emit(OP_LOAD, &[samp_ty, samp_val, samp_bi.var_id]);
                    w.emit(OP_SAMPLED_IMAGE, &[si_ty, si_val, img_val, samp_val]);
                    w.emit(
                        OP_IMAGE_GATHER,
                        &[t_v4f32, gather_id, si_val, lookup(*uv)?, comp_id],
                    );
                    val_map.insert(inst.result.unwrap(), gather_id);
                }
                IrOp::FetchTexture2d {
                    image_binding,
                    x,
                    y,
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_binding
                                && matches!(b.kind, BindingKind::SampledImage2d)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing SampledImage2d binding {image_binding}"),
                            )
                        })?;
                    let img_ty = t_img_2d.unwrap();
                    let img_val = w.alloc_id();
                    let xi = w.alloc_id();
                    let yi = w.alloc_id();
                    let coord = w.alloc_id();
                    let texel_id = w.alloc_id();
                    w.emit(OP_LOAD, &[img_ty, img_val, img_bi.var_id]);
                    w.emit(OP_BITCAST, &[t_i32, xi, lookup(*x)?]);
                    w.emit(OP_BITCAST, &[t_i32, yi, lookup(*y)?]);
                    w.emit(OP_COMPOSITE_CONSTRUCT, &[t_v2i32, coord, xi, yi]);
                    w.emit(
                        OP_IMAGE_FETCH,
                        &[t_v4f32, texel_id, img_val, coord, 0x2, c_i32_0],
                    );
                    val_map.insert(inst.result.unwrap(), texel_id);
                }
                IrOp::LoadStorageImage2d {
                    image_binding,
                    x,
                    y,
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_binding
                                && matches!(b.kind, BindingKind::StorageImage2d)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing StorageImage2d binding {image_binding}"),
                            )
                        })?;
                    let img_ty = t_storage_img_2d.unwrap();
                    let img_val = w.alloc_id();
                    let xi = w.alloc_id();
                    let yi = w.alloc_id();
                    let coord = w.alloc_id();
                    let texel_id = w.alloc_id();
                    w.emit(OP_LOAD, &[img_ty, img_val, img_bi.var_id]);
                    w.emit(OP_BITCAST, &[t_i32, xi, lookup(*x)?]);
                    w.emit(OP_BITCAST, &[t_i32, yi, lookup(*y)?]);
                    w.emit(OP_COMPOSITE_CONSTRUCT, &[t_v2i32, coord, xi, yi]);
                    w.emit(OP_IMAGE_READ, &[t_v4f32, texel_id, img_val, coord]);
                    val_map.insert(inst.result.unwrap(), texel_id);
                }
                IrOp::StoreStorageImage2d {
                    image_binding,
                    x,
                    y,
                    value,
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_binding
                                && matches!(b.kind, BindingKind::StorageImage2d)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing StorageImage2d binding {image_binding}"),
                            )
                        })?;
                    let img_ty = t_storage_img_2d.unwrap();
                    let img_val = w.alloc_id();
                    let xi = w.alloc_id();
                    let yi = w.alloc_id();
                    let coord = w.alloc_id();
                    w.emit(OP_LOAD, &[img_ty, img_val, img_bi.var_id]);
                    w.emit(OP_BITCAST, &[t_i32, xi, lookup(*x)?]);
                    w.emit(OP_BITCAST, &[t_i32, yi, lookup(*y)?]);
                    w.emit(OP_COMPOSITE_CONSTRUCT, &[t_v2i32, coord, xi, yi]);
                    w.emit(OP_IMAGE_WRITE, &[img_val, coord, lookup(*value)?]);
                }
                IrOp::SampleTexture2dArray {
                    image_array_binding,
                    image_index,
                    sampler_binding,
                    uv,
                    lod,
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_array_binding
                                && matches!(b.kind, BindingKind::SampledImage2dArray)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!(
                                    "missing SampledImage2dArray binding {image_array_binding}"
                                ),
                            )
                        })?;
                    let samp_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *sampler_binding && matches!(b.kind, BindingKind::Sampler)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing Sampler binding {sampler_binding}"),
                            )
                        })?;
                    let img_ty = t_img_2d.unwrap();
                    let ptr_img_ty = t_ptr_img_2d.unwrap();
                    let samp_ty = t_sampler.unwrap();
                    let si_ty = t_sampled_img_2d.unwrap();
                    let (ptr_id, img_val, si_val) = bindless_ids[&(blk.id, inst_idx)];
                    let samp_val = w.alloc_id();
                    let texel_id = w.alloc_id();
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[ptr_img_ty, ptr_id, img_bi.var_id, lookup(*image_index)?],
                    );
                    w.emit(OP_LOAD, &[img_ty, img_val, ptr_id]);
                    w.emit(OP_LOAD, &[samp_ty, samp_val, samp_bi.var_id]);
                    w.emit(OP_SAMPLED_IMAGE, &[si_ty, si_val, img_val, samp_val]);
                    match lod {
                        Some(lod_val) => {
                            w.emit(
                                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                &[
                                    t_v4f32,
                                    texel_id,
                                    si_val,
                                    lookup(*uv)?,
                                    0x2,
                                    lookup(*lod_val)?,
                                ],
                            );
                        }
                        None if module.stage == ShaderStage::Fragment => {
                            w.emit(
                                OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                                &[t_v4f32, texel_id, si_val, lookup(*uv)?],
                            );
                        }
                        None => {
                            let lod_zero = f32_map[&0.0f32.to_bits()];
                            w.emit(
                                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                &[t_v4f32, texel_id, si_val, lookup(*uv)?, 0x2, lod_zero],
                            );
                        }
                    }
                    val_map.insert(inst.result.unwrap(), texel_id);
                }
                IrOp::SampleBindlessTexture2d {
                    image_array_binding,
                    image_index,
                    sampler_array_binding,
                    sampler_index,
                    uv,
                    lod,
                    ..
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_array_binding
                                && matches!(b.kind, BindingKind::SampledImage2dArray)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!(
                                    "missing SampledImage2dArray binding {image_array_binding}"
                                ),
                            )
                        })?;
                    let samp_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *sampler_array_binding
                                && matches!(
                                    b.kind,
                                    BindingKind::BindlessSamplerArray | BindingKind::Sampler
                                )
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!(
                                    "missing BindlessSamplerArray or Sampler binding {sampler_array_binding}"
                                ),
                            )
                        })?;
                    let img_ty = t_img_2d.unwrap();
                    let ptr_img_ty = t_ptr_img_2d.unwrap();
                    let samp_ty = t_sampler.unwrap();
                    let ptr_samp_ty = t_ptr_sampler.unwrap();
                    let si_ty = t_sampled_img_2d.unwrap();
                    let BindlessSampleIds {
                        img_ptr,
                        img_val,
                        smp_ptr,
                        smp_val,
                        si_val,
                    } = bindless_sample_ids[&(blk.id, inst_idx)];
                    let texel_id = w.alloc_id();
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[ptr_img_ty, img_ptr, img_bi.var_id, lookup(*image_index)?],
                    );
                    w.emit(OP_LOAD, &[img_ty, img_val, img_ptr]);
                    if matches!(samp_bi.kind, BindingKind::BindlessSamplerArray) {
                        w.emit(
                            OP_ACCESS_CHAIN,
                            &[
                                ptr_samp_ty,
                                smp_ptr,
                                samp_bi.var_id,
                                lookup(*sampler_index)?,
                            ],
                        );
                        w.emit(OP_LOAD, &[samp_ty, smp_val, smp_ptr]);
                    } else {
                        w.emit(OP_LOAD, &[samp_ty, smp_val, samp_bi.var_id]);
                    }
                    w.emit(OP_SAMPLED_IMAGE, &[si_ty, si_val, img_val, smp_val]);
                    match lod {
                        Some(lod_val) => {
                            w.emit(
                                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                &[
                                    t_v4f32,
                                    texel_id,
                                    si_val,
                                    lookup(*uv)?,
                                    0x2,
                                    lookup(*lod_val)?,
                                ],
                            );
                        }
                        None if module.stage == ShaderStage::Fragment => {
                            w.emit(
                                OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                                &[t_v4f32, texel_id, si_val, lookup(*uv)?],
                            );
                        }
                        None => {
                            let lod_zero = f32_map[&0.0f32.to_bits()];
                            w.emit(
                                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                &[t_v4f32, texel_id, si_val, lookup(*uv)?, 0x2, lod_zero],
                            );
                        }
                    }
                    val_map.insert(inst.result.unwrap(), texel_id);
                }
                IrOp::LoadBindlessStorageU32 {
                    buffer_array_binding,
                    buffer_index,
                    element_index,
                    ..
                } => {
                    let bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *buffer_array_binding
                                && matches!(b.kind, BindingKind::BindlessStorageBufferArray { .. })
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!(
                                    "missing BindlessStorageBufferArray binding {buffer_array_binding}"
                                ),
                            )
                        })?;
                    let (ptr_id, _) = bindless_buf_ptr_ids[&(blk.id, inst_idx)];
                    let loaded_id = w.alloc_id();
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[
                            bi.ptr_elem_ty,
                            ptr_id,
                            bi.var_id,
                            lookup(*buffer_index)?,
                            c_i32_0,
                            lookup(*element_index)?,
                        ],
                    );
                    w.emit(OP_LOAD, &[t_u32, loaded_id, ptr_id]);
                    val_map.insert(inst.result.unwrap(), loaded_id);
                }
                IrOp::StoreBindlessStorageU32 {
                    buffer_array_binding,
                    buffer_index,
                    element_index,
                    value,
                    ..
                } => {
                    let bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *buffer_array_binding
                                && matches!(b.kind, BindingKind::BindlessStorageBufferArray { .. })
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!(
                                    "missing BindlessStorageBufferArray binding {buffer_array_binding}"
                                ),
                            )
                        })?;
                    let (ptr_id, _) = bindless_buf_ptr_ids[&(blk.id, inst_idx)];
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[
                            bi.ptr_elem_ty,
                            ptr_id,
                            bi.var_id,
                            lookup(*buffer_index)?,
                            c_i32_0,
                            lookup(*element_index)?,
                        ],
                    );
                    w.emit(OP_STORE, &[ptr_id, lookup(*value)?]);
                }
                IrOp::UniformLoadScalar {
                    binding,
                    dword_index,
                } => {
                    let bi = binding_infos
                        .iter()
                        .find(|b| b.binding == *binding)
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("unknown uniform binding {binding}"),
                            )
                        })?;
                    match bi.kind {
                        BindingKind::UniformBuffer { .. } => {
                            let vec4_idx = u32_map[&(dword_index / 4)];
                            let comp = dword_index % 4;
                            let ptr_id = w.alloc_id();
                            let vec_val = w.alloc_id();
                            let scalar_id = w.alloc_id();
                            w.emit(
                                OP_ACCESS_CHAIN,
                                &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, vec4_idx],
                            );
                            w.emit(OP_LOAD, &[t_v4f32, vec_val, ptr_id]);
                            w.emit(OP_COMPOSITE_EXTRACT, &[t_f32, scalar_id, vec_val, comp]);
                            val_map.insert(inst.result.unwrap(), scalar_id);
                        }
                        BindingKind::StorageBufferF32 { .. } => {
                            let idx_id = u32_map[dword_index];
                            let ptr_id = w.alloc_id();
                            let scalar_id = w.alloc_id();
                            w.emit(
                                OP_ACCESS_CHAIN,
                                &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, idx_id],
                            );
                            w.emit(OP_LOAD, &[t_f32, scalar_id, ptr_id]);
                            val_map.insert(inst.result.unwrap(), scalar_id);
                        }
                        BindingKind::StorageBufferU32 { .. } => {
                            let idx_id = u32_map[dword_index];
                            let ptr_id = w.alloc_id();
                            let raw_u32 = w.alloc_id();
                            let scalar_id = w.alloc_id();
                            w.emit(
                                OP_ACCESS_CHAIN,
                                &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, idx_id],
                            );
                            w.emit(OP_LOAD, &[t_u32, raw_u32, ptr_id]);
                            w.emit(OP_BITCAST, &[t_f32, scalar_id, raw_u32]);
                            val_map.insert(inst.result.unwrap(), scalar_id);
                        }
                        _ => {
                            return Err(AlError::invalid_input(
                                "shader::spirv",
                                format!(
                                    "binding {binding} is not a UniformBuffer or StorageBuffer"
                                ),
                            ));
                        }
                    }
                }
                IrOp::UniformLoadVec4 {
                    binding,
                    vec4_index,
                } => {
                    let bi = binding_infos
                        .iter()
                        .find(|b| b.binding == *binding)
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("unknown uniform binding {binding}"),
                            )
                        })?;
                    match bi.kind {
                        BindingKind::UniformBuffer { .. } => {
                            let idx_id = u32_map[vec4_index];
                            let ptr_id = w.alloc_id();
                            let vec_val = w.alloc_id();
                            w.emit(
                                OP_ACCESS_CHAIN,
                                &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, idx_id],
                            );
                            w.emit(OP_LOAD, &[t_v4f32, vec_val, ptr_id]);
                            val_map.insert(inst.result.unwrap(), vec_val);
                        }
                        BindingKind::StorageBufferF32 { .. } => {
                            let base = vec4_index.saturating_mul(4);
                            let mut comps = [0u32; 4];
                            for (lane, comp) in comps.iter_mut().enumerate() {
                                let idx_id = u32_map[&base.saturating_add(lane as u32)];
                                let ptr_id = w.alloc_id();
                                let scalar_id = w.alloc_id();
                                w.emit(
                                    OP_ACCESS_CHAIN,
                                    &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, idx_id],
                                );
                                w.emit(OP_LOAD, &[t_f32, scalar_id, ptr_id]);
                                *comp = scalar_id;
                            }
                            let vec_val = w.alloc_id();
                            w.emit(
                                OP_COMPOSITE_CONSTRUCT,
                                &[t_v4f32, vec_val, comps[0], comps[1], comps[2], comps[3]],
                            );
                            val_map.insert(inst.result.unwrap(), vec_val);
                        }
                        BindingKind::StorageBufferU32 { .. } => {
                            let base = vec4_index.saturating_mul(4);
                            let mut comps = [0u32; 4];
                            for (lane, comp) in comps.iter_mut().enumerate() {
                                let idx_id = u32_map[&base.saturating_add(lane as u32)];
                                let ptr_id = w.alloc_id();
                                let raw_u32 = w.alloc_id();
                                let scalar_id = w.alloc_id();
                                w.emit(
                                    OP_ACCESS_CHAIN,
                                    &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, idx_id],
                                );
                                w.emit(OP_LOAD, &[t_u32, raw_u32, ptr_id]);
                                w.emit(OP_BITCAST, &[t_f32, scalar_id, raw_u32]);
                                *comp = scalar_id;
                            }
                            let vec_val = w.alloc_id();
                            w.emit(
                                OP_COMPOSITE_CONSTRUCT,
                                &[t_v4f32, vec_val, comps[0], comps[1], comps[2], comps[3]],
                            );
                            val_map.insert(inst.result.unwrap(), vec_val);
                        }
                        _ => {
                            return Err(AlError::invalid_input(
                                "shader::spirv",
                                format!(
                                    "binding {binding} is not a UniformBuffer or StorageBuffer"
                                ),
                            ));
                        }
                    }
                }
                IrOp::SubgroupBallot { pred } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let ballot = w.alloc_id();
                    let lo = w.alloc_id();
                    let hi = w.alloc_id();
                    let lo64 = w.alloc_id();
                    let hi64 = w.alloc_id();
                    let hi_shifted = w.alloc_id();
                    let combined = w.alloc_id();
                    let shift32 = u32_map[&32];
                    let u64_ty = t_u64.unwrap();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_v4u32, ballot, scope, lookup(*pred)?],
                    );
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_u32, lo, ballot, 0]);
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_u32, hi, ballot, 1]);
                    w.emit(OP_U_CONVERT, &[u64_ty, lo64, lo]);
                    w.emit(OP_U_CONVERT, &[u64_ty, hi64, hi]);
                    w.emit(OP_SHIFT_LEFT_LOGICAL, &[u64_ty, hi_shifted, hi64, shift32]);
                    w.emit(OP_BITWISE_OR, &[u64_ty, combined, lo64, hi_shifted]);
                    val_map.insert(inst.result.unwrap(), combined);
                }
                IrOp::SubgroupWqmNative(mask) => {
                    // Preserve native 64-lane WQM mask pass-through on Wave64 targets.
                    val_map.insert(inst.result.unwrap(), lookup(*mask)?);
                }
                IrOp::SubgroupBallotLo { pred } | IrOp::SubgroupBallotHi { pred } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let ballot = w.alloc_id();
                    let lane_word = w.alloc_id();
                    let comp = if matches!(inst.op, IrOp::SubgroupBallotLo { .. }) {
                        0
                    } else {
                        1
                    };
                    w.emit(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_v4u32, ballot, scope, lookup(*pred)?],
                    );
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_u32, lane_word, ballot, comp]);
                    val_map.insert(inst.result.unwrap(), lane_word);
                }
                IrOp::SubgroupBallotBitCount { pred } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let ballot = w.alloc_id();
                    let bit_count = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_v4u32, ballot, scope, lookup(*pred)?],
                    );
                    w.emit(
                        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                        &[t_u32, bit_count, scope, GROUP_OP_REDUCE, ballot],
                    );
                    val_map.insert(inst.result.unwrap(), bit_count);
                }
                IrOp::SubgroupFAddReduce { val } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let sum_id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_F_ADD,
                        &[t_f32, sum_id, scope, GROUP_OP_REDUCE, lookup(*val)?],
                    );
                    val_map.insert(inst.result.unwrap(), sum_id);
                }
                IrOp::SubgroupElect => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let id = w.alloc_id();
                    w.emit(OP_GROUP_NON_UNIFORM_ELECT, &[t_bool, id, scope]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupAll { pred } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_ALL,
                        &[t_bool, id, scope, lookup(*pred)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupAny { pred } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_ANY,
                        &[t_bool, id, scope, lookup(*pred)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupBroadcastFirst { val } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                        &[res_ty, id, scope, lookup(*val)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupShuffle { val, lane } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_SHUFFLE,
                        &[res_ty, id, scope, lookup(*val)?, lookup(*lane)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupGroupOp { kind, mode, val } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let group_op = match mode {
                        SubgroupScanMode::Reduce => GROUP_OP_REDUCE,
                        SubgroupScanMode::InclusiveScan => GROUP_OP_INCLUSIVE_SCAN,
                        SubgroupScanMode::ExclusiveScan => GROUP_OP_EXCLUSIVE_SCAN,
                    };
                    let spv_op = match kind {
                        SubgroupOpKind::AddF32 => OP_GROUP_NON_UNIFORM_F_ADD,
                        SubgroupOpKind::AddI32 | SubgroupOpKind::AddU32 => {
                            OP_GROUP_NON_UNIFORM_I_ADD
                        }
                        SubgroupOpKind::MulF32 => OP_GROUP_NON_UNIFORM_F_MUL,
                        SubgroupOpKind::MulI32 => OP_GROUP_NON_UNIFORM_I_MUL,
                        SubgroupOpKind::MinF32 => OP_GROUP_NON_UNIFORM_F_MIN,
                        SubgroupOpKind::MinI32 => OP_GROUP_NON_UNIFORM_S_MIN,
                        SubgroupOpKind::MinU32 => OP_GROUP_NON_UNIFORM_U_MIN,
                        SubgroupOpKind::MaxF32 => OP_GROUP_NON_UNIFORM_F_MAX,
                        SubgroupOpKind::MaxI32 => OP_GROUP_NON_UNIFORM_S_MAX,
                        SubgroupOpKind::MaxU32 => OP_GROUP_NON_UNIFORM_U_MAX,
                        SubgroupOpKind::BitwiseAnd => OP_GROUP_NON_UNIFORM_BITWISE_AND,
                        SubgroupOpKind::BitwiseOr => OP_GROUP_NON_UNIFORM_BITWISE_OR,
                        SubgroupOpKind::BitwiseXor => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                    };
                    let id = w.alloc_id();
                    w.emit(spv_op, &[res_ty, id, scope, group_op, lookup(*val)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::WaveSplitMaskLo { mask64 } | IrOp::WaveSplitMaskHi { mask64 } => {
                    val_map.insert(inst.result.unwrap(), lookup(*mask64)?);
                }
                IrOp::SubgroupQuadBroadcast { val, lane } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let lane_c = u32_map[lane];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        &[res_ty, id, scope, lookup(*val)?, lane_c],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupQuadSwapHorizontal(val) => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let dir = u32_map[&0];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[res_ty, id, scope, lookup(*val)?, dir],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupQuadSwapVertical(val) => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let dir = u32_map[&1];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[res_ty, id, scope, lookup(*val)?, dir],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupQuadSwapDiagonal(val) => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let dir = u32_map[&2];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[res_ty, id, scope, lookup(*val)?, dir],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RayQueryInit {
                    accel_binding,
                    ray_flags,
                    cull_mask,
                    origin,
                    tmin,
                    dir,
                    tmax,
                } => {
                    let res = inst.result.unwrap();
                    let rq_var = rq_vars[&res];
                    let bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *accel_binding
                                && matches!(b.kind, BindingKind::AccelerationStructure)
                        })
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "shader::spirv",
                                format!("missing AccelerationStructure binding {accel_binding}"),
                            )
                        })?;
                    let accel_ty = t_accel.unwrap();
                    let accel_val = w.alloc_id();
                    w.emit(OP_LOAD, &[accel_ty, accel_val, bi.var_id]);
                    w.emit(
                        OP_RAY_QUERY_INITIALIZE_KHR,
                        &[
                            rq_var,
                            accel_val,
                            lookup(*ray_flags)?,
                            lookup(*cull_mask)?,
                            lookup(*origin)?,
                            lookup(*tmin)?,
                            lookup(*dir)?,
                            lookup(*tmax)?,
                        ],
                    );
                    val_map.insert(res, rq_var);
                }
                IrOp::RayQueryProceed { rq } => {
                    let rq_var = rq_vars[rq];
                    let loop_hdr = w.alloc_id();
                    let loop_body = w.alloc_id();
                    let loop_cont = w.alloc_id();
                    let loop_merge = w.alloc_id();
                    let proceed_id = w.alloc_id();

                    w.emit(OP_BRANCH, &[loop_hdr]);
                    w.emit(OP_LABEL, &[loop_hdr]);
                    w.emit(OP_RAY_QUERY_PROCEED_KHR, &[t_bool, proceed_id, rq_var]);
                    w.emit(OP_LOOP_MERGE, &[loop_merge, loop_cont, 0]);
                    w.emit(OP_BRANCH_CONDITIONAL, &[proceed_id, loop_body, loop_merge]);
                    w.emit(OP_LABEL, &[loop_body]);
                    w.emit(OP_BRANCH, &[loop_cont]);
                    w.emit(OP_LABEL, &[loop_cont]);
                    w.emit(OP_BRANCH, &[loop_hdr]);
                    w.emit(OP_LABEL, &[loop_merge]);

                    val_map.insert(inst.result.unwrap(), proceed_id);
                }
                IrOp::RayQueryCommittedHit { rq } => {
                    let rq_var = rq_vars[rq];
                    let c_committed = u32_map[&1];
                    let hit_type = w.alloc_id();
                    let is_hit = w.alloc_id();
                    w.emit(
                        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                        &[t_u32, hit_type, rq_var, c_committed],
                    );
                    w.emit(OP_I_EQUAL, &[t_bool, is_hit, hit_type, c_committed]);
                    val_map.insert(inst.result.unwrap(), is_hit);
                }
                IrOp::RayQueryCommittedT { rq } => {
                    let rq_var = rq_vars[rq];
                    let c_committed = u32_map[&1];
                    let id = w.alloc_id();
                    w.emit(
                        OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                        &[t_f32, id, rq_var, c_committed],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RayQueryCommittedBarycentrics { rq } => {
                    let rq_var = rq_vars[rq];
                    let c_committed = u32_map[&1];
                    let id = w.alloc_id();
                    w.emit(
                        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                        &[t_v2f32, id, rq_var, c_committed],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RayQueryCommittedFrontFace { rq } => {
                    let rq_var = rq_vars[rq];
                    let c_committed = u32_map[&1];
                    let id = w.alloc_id();
                    w.emit(
                        OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
                        &[t_bool, id, rq_var, c_committed],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                other => {
                    return Err(AlError::new(
                        ErrorKind::Unsupported,
                        "shader::spirv",
                        format!("unlowered or unsupported IR op in SPIR-V emitter: {other:?}"),
                    ));
                }
            }
        }

        match &blk.terminator {
            IrTerminator::Branch(target) => {
                w.emit(OP_BRANCH, &[block_labels[target]]);
            }
            IrTerminator::CondBranch {
                cond,
                true_target,
                false_target,
                merge_block,
            } => {
                let cond_id = val_map.get(cond).copied().ok_or_else(|| {
                    AlError::invalid_input("shader::spirv", "missing branch condition")
                })?;
                if let Some(m) = merge_block {
                    w.emit(OP_SELECTION_MERGE, &[block_labels[m], 0]);
                }
                w.emit(
                    OP_BRANCH_CONDITIONAL,
                    &[
                        cond_id,
                        block_labels[true_target],
                        block_labels[false_target],
                    ],
                );
            }
            IrTerminator::LoopBranch {
                cond,
                true_target,
                false_target,
                merge_block,
                continue_target,
            } => {
                let cond_id = val_map.get(cond).copied().ok_or_else(|| {
                    AlError::invalid_input("shader::spirv", "missing loop condition")
                })?;
                w.emit(
                    OP_LOOP_MERGE,
                    &[block_labels[merge_block], block_labels[continue_target], 0],
                );
                w.emit(
                    OP_BRANCH_CONDITIONAL,
                    &[
                        cond_id,
                        block_labels[true_target],
                        block_labels[false_target],
                    ],
                );
            }
            IrTerminator::LoopHeaderBranch {
                target,
                merge_block,
                continue_target,
            } => {
                w.emit(
                    OP_LOOP_MERGE,
                    &[block_labels[merge_block], block_labels[continue_target], 0],
                );
                w.emit(OP_BRANCH, &[block_labels[target]]);
            }
            IrTerminator::Return => {
                w.emit(OP_RETURN, &[]);
            }
        }
    }

    for (word_idx, val_id) in phi_patches {
        let spv_id = val_map.get(&val_id).copied().ok_or_else(|| {
            AlError::invalid_input(
                "shader::spirv",
                format!("OpPhi incoming SSA value {:?} never defined", val_id),
            )
        })?;
        w.words[word_idx] = spv_id;
    }

    w.emit(OP_FUNCTION_END, &[]);
    let words = w.finish_with_header();
    let validation = validate_spirv(&words)?;
    Ok(SpirvCompileResult { words, validation })
}

/// Validates SPIR-V 1.5 header invariants, instruction word bounds, SSA ID uniqueness,
/// function/block nesting, and `SPV_KHR_ray_query` capability/extension consistency.
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
pub fn validate_spirv(words: &[u32]) -> Result<SpirvValidationReport, AlError> {
    if words.len() < 6 {
        return Err(AlError::parse(
            "shader::spirv",
            "SPIR-V binary shorter than 5-word header + 1 instruction",
        ));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(AlError::parse(
            "shader::spirv",
            format!("invalid SPIR-V magic 0x{:08x}", words[0]),
        ));
    }
    let version = words[1];
    if version < 0x0001_0000 {
        return Err(AlError::parse(
            "shader::spirv",
            format!("invalid SPIR-V version 0x{version:08x}"),
        ));
    }
    let bound = words[3];
    if bound <= 1 {
        return Err(AlError::parse(
            "shader::spirv",
            format!("invalid SPIR-V ID bound {bound}"),
        ));
    }
    if words[4] != 0 {
        return Err(AlError::parse(
            "shader::spirv",
            "SPIR-V reserved schema header word must be 0",
        ));
    }

    let mut idx = 5usize;
    let mut instruction_count = 0usize;
    let mut defined_ids = BTreeSet::new();
    let mut has_shader_cap = false;
    let mut has_geometry_cap = false;
    let mut has_geometry_streams_cap = false;
    let mut has_tessellation_cap = false;
    let mut has_vector16_cap = false;
    let mut has_float16_cap = false;
    let mut has_float64_cap = false;
    let mut has_int16_cap = false;
    let mut has_int64_cap = false;
    let mut has_int64_atomics_cap = false;
    let mut has_int64_image_ext_cap = false;
    let mut has_min_lod_cap = false;
    let mut has_sparse_residency_cap = false;
    let mut has_demote_cap = false;
    let mut has_demote_ext = false;
    let mut has_sample_rate_shading_cap = false;
    let mut has_interpolation_fn_cap = false;
    let mut has_stencil_export_cap = false;
    let mut has_stencil_export_ext = false;
    let mut has_frag_bary_cap = false;
    let mut has_frag_bary_ext = false;
    let mut has_depth_replacing = false;
    let mut has_depth_greater = false;
    let mut has_depth_less = false;
    let mut has_stencil_ref_replacing = false;
    let mut uses_sample_dec = false;
    let mut uses_interp_fn_ops = false;
    let mut front_facing_vars: BTreeSet<u32> = BTreeSet::new();
    let mut sample_id_vars: BTreeSet<u32> = BTreeSet::new();
    let mut sample_mask_vars: BTreeSet<u32> = BTreeSet::new();
    let mut frag_depth_vars: BTreeSet<u32> = BTreeSet::new();
    let mut frag_stencil_ref_vars: BTreeSet<u32> = BTreeSet::new();
    let mut bary_coord_vars: BTreeSet<u32> = BTreeSet::new();
    let mut layer_vars: BTreeSet<u32> = BTreeSet::new();
    let mut viewport_index_vars: BTreeSet<u32> = BTreeSet::new();
    let mut var_ptr_types: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut pending_var_ptr_checks: Vec<(u32, u32, u32)> = Vec::new();
    let mut pending_var_init_checks: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut image_types: BTreeMap<u32, (u32, u32, u32, u32, u32)> = BTreeMap::new();
    let mut sampler_types: BTreeSet<u32> = BTreeSet::new();
    let mut sampled_image_types: BTreeMap<u32, u32> = BTreeMap::new();
    let mut pending_sampled_image_checks: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut pending_op_image_checks: Vec<(u32, u32, u32)> = Vec::new();
    let mut pending_image_query_checks: Vec<(u16, u32, u32, u32, Option<u32>)> = Vec::new();
    struct ImageCoordCheck {
        op: u16,
        res_ty: Option<u32>,
        img_id: u32,
        coord_id: u32,
        dref_id: Option<u32>,
        comp_id: Option<u32>,
        is_sample: bool,
        is_proj: bool,
    }
    let mut pending_image_coord_checks: Vec<ImageCoordCheck> = Vec::new();
    let mut pending_exec_mode_checks: Vec<(bool, Vec<u32>)> = Vec::new();
    let mut descriptor_vars: Vec<(u32, u32)> = Vec::new();
    let mut descriptor_set_vars: BTreeSet<u32> = BTreeSet::new();
    let mut binding_vars: BTreeSet<u32> = BTreeSet::new();
    let mut block_structs: BTreeSet<u32> = BTreeSet::new();
    let mut decoration_groups: BTreeSet<u32> = BTreeSet::new();
    let mut member_decorate_targets: Vec<(u32, u32)> = Vec::new();
    let mut array_stride_targets: BTreeSet<u32> = BTreeSet::new();
    let mut location_deco_targets: BTreeSet<u32> = BTreeSet::new();
    let mut builtin_structs: BTreeSet<u32> = BTreeSet::new();
    let mut struct_member_offsets: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut struct_builtin_members: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut group_decorates: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut ext_inst_import_ids: BTreeSet<u32> = BTreeSet::new();
    let mut glsl_ext_ids: BTreeSet<u32> = BTreeSet::new();
    let mut uses_sparse_image_ops = false;
    let mut uses_demote_ops = false;
    let mut uses_invocation_interlock = false;
    let mut has_pixel_interlock_cap = false;
    let mut has_fragment_interlock_ext = false;
    let mut has_pixel_interlock_exec_mode = false;
    let mut uses_is_helper_invocation_ext = false;
    let mut uses_helper_invocation_builtin = false;
    let mut bool_types: BTreeSet<u32> = BTreeSet::new();
    let mut void_types: BTreeSet<u32> = BTreeSet::new();
    let mut pending_sparse_struct_checks: Vec<(u16, u32)> = Vec::new();
    let mut pending_sparse_resident_checks: Vec<(u32, u32)> = Vec::new();
    let mut pending_is_helper_checks: Vec<u32> = Vec::new();
    let mut has_derivative_control_cap = false;
    let mut has_compute_deriv_quads_cap = false;
    let mut has_compute_deriv_linear_cap = false;
    let mut has_compute_deriv_ext = false;
    let mut has_deriv_group_quads_mode = false;
    let mut has_deriv_group_linear_mode = false;
    let mut deriv_group_quads_fns: BTreeSet<u32> = BTreeSet::new();
    let mut deriv_group_linear_fns: BTreeSet<u32> = BTreeSet::new();
    let mut uses_deriv_ops = false;
    let mut uses_deriv_control_ops = false;
    let mut deriv_or_implicit_lod_sites: Vec<(u16, Option<u32>)> = Vec::new();
    let mut kill_or_term_sites: Vec<(u16, Option<u32>)> = Vec::new();
    let mut fn_callees: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut has_int8_cap = false;
    let mut has_ssbo_16bit_cap = false;
    let mut has_ubo_ssbo_16bit_cap = false;
    let mut has_push_const_16bit_cap = false;
    let mut has_io_16bit_cap = false;
    let mut has_ssbo_8bit_cap = false;
    let mut has_ubo_ssbo_8bit_cap = false;
    let mut has_push_const_8bit_cap = false;
    let mut has_16bit_storage_ext = false;
    let mut has_image_cube_array_cap = false;
    let mut has_sampled_cube_array_cap = false;
    let mut has_sampled_buffer_cap = false;
    let mut has_image_buffer_cap = false;
    let mut has_f16_type = false;
    let mut f16_non_storage_use_types: Vec<u32> = Vec::new();
    let mut has_f64_type = false;
    let mut has_i8_type = false;
    let mut has_i16_type = false;
    let mut has_i64_type = false;
    let mut has_ray_query_cap = false;
    let mut has_ray_query_ext = false;
    let mut has_clip_distance_cap = false;
    let mut has_cull_distance_cap = false;
    let mut has_image_query_cap = false;
    let mut has_multi_viewport_cap = false;
    let mut has_shader_vp_layer_ext_cap = false;
    let mut has_shader_layer_cap = false;
    let mut has_shader_viewport_index_cap = false;
    let mut has_multi_view_cap = false;
    let mut has_ray_query_type = false;
    let mut uses_ray_query_init = false;
    let mut uses_ray_query_runtime_op = false;
    let mut uses_any_hit_terminator = false;
    let mut has_group_non_uniform_cap = false;
    let mut has_group_non_uniform_vote_cap = false;
    let mut has_group_non_uniform_arithmetic_cap = false;
    let mut has_group_non_uniform_ballot_cap = false;
    let mut has_group_non_uniform_shuffle_cap = false;
    let mut has_group_non_uniform_shuffle_relative_cap = false;
    let mut has_group_non_uniform_clustered_cap = false;
    let mut has_group_non_uniform_quad_cap = false;
    let mut uses_sg_elect = false;
    let mut uses_sg_vote = false;
    let mut uses_sg_arithmetic = false;
    let mut uses_sg_ballot = false;
    let mut uses_sg_shuffle = false;
    let mut uses_sg_shuffle_relative = false;
    let mut uses_sg_clustered = false;
    let mut uses_sg_quad = false;
    let mut has_ray_tracing_cap = false;
    let mut has_ray_tracing_ext = false;
    let mut has_vulkan_memory_model_cap = false;
    let mut volatile_targets: BTreeSet<u32> = BTreeSet::new();
    let mut has_mesh_shading_cap = false;
    let mut has_mesh_shader_ext = false;
    let mut has_non_uniform_cap = false;
    let mut has_runtime_desc_array_cap = false;
    let mut has_desc_indexing_ext = false;
    let mut execution_model = EXEC_MODEL_GL_COMPUTE;
    let mut has_entry_point = false;
    let mut has_origin_upper_left = false;
    let mut has_workgroup_size_builtin = false;
    let mut local_size_fns: BTreeSet<u32> = BTreeSet::new();
    let mut entry_points: Vec<(u32, u32)> = Vec::new();
    let mut has_output_vertices = false;
    let mut output_vertices_count: Option<u32> = None;
    let mut has_tess_domain_mode = false;
    let mut uses_tess_exec_mode = false;
    let mut uses_tess_builtin = false;
    let mut uses_clip_distance_builtin = false;
    let mut uses_cull_distance_builtin = false;
    let mut uses_layer_builtin = false;
    let mut uses_viewport_index_builtin = false;
    let mut uses_view_index_builtin = false;
    let mut uses_image_query_lod = false;
    let mut has_output_primitives_ext = false;
    let mut has_mesh_output_topology = false;
    let mut uses_geometry_ops = false;
    let mut uses_geometry_stream_ops = false;
    let mut uses_mesh_shader_ops = false;
    let mut uses_emit_mesh_tasks = false;
    let mut uses_set_mesh_outputs = false;
    let mut uses_ray_query = false;
    let mut uses_ray_tracing = false;
    let mut uses_accel_type = false;
    let mut uses_subgroup_ops = false;
    let mut uses_image_sampling = false;
    let mut uses_min_lod = false;
    let mut uses_uniform_buffers = false;
    let mut uses_bindless_descriptors = false;
    let mut uses_non_uniform_descriptors = false;
    let mut runtime_array_elem_types: Vec<(u32, u32)> = Vec::new();
    let mut runtime_array_types: BTreeSet<u32> = BTreeSet::new();
    let mut image_or_sampler_types: BTreeSet<u32> = BTreeSet::new();
    let mut desc_var_pointees: Vec<u32> = Vec::new();
    #[derive(Clone, Copy)]
    enum PendingMerge {
        Selection,
        Loop,
    }
    let mut selection_merge_count = 0usize;
    let mut loop_merge_count = 0usize;
    let mut pending_merge: Option<PendingMerge> = None;
    let mut in_function = false;
    let mut in_block = false;
    let mut saw_block_in_fn = false;
    let mut fn_block_index = 0usize;
    let mut fn_entry_saw_non_var = false;
    let mut block_saw_non_phi = false;
    let mut cur_block_defs: BTreeMap<u32, usize> = BTreeMap::new();
    let mut cur_block_uses: Vec<(u16, usize, u32)> = Vec::new();
    let mut cur_fn_ret_ty: Option<u32> = None;
    let mut cur_fn_id: Option<u32> = None;
    let mut cur_fn_ty_id: Option<u32> = None;
    let mut cur_fn_params: Vec<(u32, u32)> = Vec::new();
    let mut cur_fn_params_checked = false;
    let mut pending_fn_sig_checks: Vec<(u32, u32, u32)> = Vec::new();
    struct FnParamCheck {
        fn_id: u32,
        fn_ty_id: u32,
        params: Vec<(u32, u32)>,
    }
    let mut pending_fn_param_checks: Vec<FnParamCheck> = Vec::new();
    let mut cur_block_label: Option<u32> = None;
    let mut fn_labels = BTreeSet::new();
    let mut fn_merge_targets = BTreeSet::new();
    let mut fn_label_refs: Vec<(&'static str, u32)> = Vec::new();
    let mut fn_switch_tails: Vec<(Option<u32>, u32, Vec<u32>)> = Vec::new();
    let mut fn_cfg_preds: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut fn_phi_preds: Vec<(u32, u32, u32)> = Vec::new();
    let mut id_owner_fn: BTreeMap<u32, u32> = BTreeMap::new();
    let mut pending_fn_operand_uses: Vec<(u32, u16, u32)> = Vec::new();
    let mut pending_defined_id_refs: Vec<(&'static str, u32)> = Vec::new();
    let mut pending_branch_cond_checks: Vec<u32> = Vec::new();
    let mut pending_switch_checks: Vec<u32> = Vec::new();
    let mut pending_return_checks: Vec<(Option<u32>, Option<u32>)> = Vec::new();
    let mut pointer_types: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut float_types: BTreeMap<u32, u32> = BTreeMap::new();
    let mut int_types: BTreeMap<u32, u32> = BTreeMap::new();
    let mut int_signedness: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vec_types: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut matrix_types: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut array_elem_types: BTreeMap<u32, u32> = BTreeMap::new();
    let mut array_length_ids: BTreeMap<u32, u32> = BTreeMap::new();
    let mut struct_member_types: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut buffer_var_types: Vec<(u32, u32)> = Vec::new();
    let mut id_types: BTreeMap<u32, u32> = BTreeMap::new();
    let mut fn_types: BTreeMap<u32, (u32, Vec<u32>)> = BTreeMap::new();
    let mut declared_functions: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut pending_store_checks: Vec<(u32, u32)> = Vec::new();
    let mut pending_load_checks: Vec<(u32, u32, u32)> = Vec::new();
    let mut pending_copy_memory_checks: Vec<(u32, u32)> = Vec::new();
    let mut pending_array_length_checks: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut pending_vec_extract_dyn_checks: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut pending_vec_insert_dyn_checks: Vec<(u32, u32, u32, u32, u32)> = Vec::new();
    let mut pending_transpose_checks: Vec<(u32, u32, u32)> = Vec::new();
    struct PhiCheck {
        res_ty: u32,
        res_id: u32,
        pairs: Vec<(u32, u32)>,
    }
    let mut pending_phi_checks: Vec<PhiCheck> = Vec::new();
    let mut pending_fn_call_checks: Vec<(u32, u32, u32, Vec<u32>)> = Vec::new();
    let mut pending_convert_checks: Vec<(u16, u32, u32)> = Vec::new();
    let mut pending_bitcast_checks: Vec<(u32, u32)> = Vec::new();
    let mut pending_binop_checks: Vec<(u16, u32, u32, u32, u32)> = Vec::new();
    let mut pending_cmp_checks: Vec<(u16, u32, u32, u32, u32)> = Vec::new();
    let mut pending_select_checks: Vec<(u32, u32, u32, u32, u32)> = Vec::new();
    let mut const_ids: BTreeSet<u32> = BTreeSet::new();
    let mut raw_int_consts: Vec<(u32, u32, u64)> = Vec::new();
    let mut pending_access_chain_checks: Vec<(u16, u32, u32, u32, Vec<u32>)> = Vec::new();
    struct CompositeCheck {
        op: u16,
        res_ty: u32,
        res_id: u32,
        comp_id: u32,
        insert_obj_id: Option<u32>,
        indices: Vec<u32>,
    }
    let mut pending_composite_checks: Vec<CompositeCheck> = Vec::new();
    let mut pending_entry_point_checks: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut pending_vector_shuffle_checks: Vec<(u32, u32, u32, u32, Vec<u32>)> = Vec::new();
    let mut pending_copy_object_checks: Vec<(u32, u32, u32)> = Vec::new();
    let mut declared_type_ids: BTreeSet<u32> = BTreeSet::new();
    let mut pending_type_pointer_checks: Vec<(u32, u32)> = Vec::new();
    let mut pending_type_function_checks: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    let mut pending_type_struct_checks: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut pending_type_image_checks: Vec<(u32, u32, u32, u32, u32)> = Vec::new();
    let mut pending_type_sampled_image_checks: Vec<(u32, u32)> = Vec::new();
    let mut pending_composite_construct_checks: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    let mut pending_constant_composite_checks: Vec<(u16, u32, u32, Vec<u32>)> = Vec::new();
    let mut pending_scalar_const_checks: Vec<(u16, u32, u32, usize, u32)> = Vec::new();
    let mut pending_bool_const_checks: Vec<(u16, u32, u32)> = Vec::new();
    let mut pending_const_null_checks: Vec<(u32, u32)> = Vec::new();
    let mut pending_type_array_checks: Vec<(u32, u32)> = Vec::new();
    let mut spec_const_ids: BTreeSet<u32> = BTreeSet::new();
    let mut pending_vec_type_checks: Vec<(u32, u32, u32)> = Vec::new();
    let mut pending_mat_type_checks: Vec<(u32, u32, u32)> = Vec::new();
    let mut pending_matrix_mul_checks: Vec<(u16, u32, u32, u32, u32)> = Vec::new();
    let mut pending_const_offset_checks: Vec<(u16, u32)> = Vec::new();
    let mut pending_min_lod_checks: Vec<(u16, u32)> = Vec::new();
    let mut pending_img_op_checks: Vec<(u16, u32, u32, Option<u32>)> = Vec::new();
    struct AtomicCheck {
        op: u16,
        res_ty: Option<u32>,
        ptr_id: u32,
        scope_id: u32,
        sem_id: u32,
        unequal_sem_id: Option<u32>,
        val_id: Option<u32>,
        comp_id: Option<u32>,
    }
    struct BarrierCheck {
        op: u16,
        exec_scope_id: Option<u32>,
        mem_scope_id: u32,
        sem_id: u32,
    }
    struct GroupNonUniformCheck {
        op: u16,
        res_ty: u32,
        res_id: u32,
        exec_scope_id: u32,
        val_id: Option<u32>,
        extra_int_id: Option<u32>,
        group_op: Option<u32>,
    }
    let mut ray_query_types: BTreeSet<u32> = BTreeSet::new();
    let mut accel_types: BTreeSet<u32> = BTreeSet::new();
    struct TraceRayCheck {
        ops: [u32; 11],
    }
    struct RayQueryCheck {
        op: u16,
        res_ty: Option<u32>,
        res_id: Option<u32>,
        rq_id: u32,
        args: Vec<u32>,
    }
    struct MeshOpCheck {
        op: u16,
        counts: Vec<u32>,
        payload: Option<u32>,
    }
    struct ExtInstCheck {
        res_ty: u32,
        res_id: u32,
        set_id: u32,
        inst: u32,
        args: Vec<u32>,
    }
    let mut pending_trace_ray_checks: Vec<TraceRayCheck> = Vec::new();
    let mut pending_ray_query_checks: Vec<RayQueryCheck> = Vec::new();
    let mut pending_mesh_op_checks: Vec<MeshOpCheck> = Vec::new();
    let mut pending_ext_inst_checks: Vec<ExtInstCheck> = Vec::new();
    let mut pending_atomic_checks: Vec<AtomicCheck> = Vec::new();
    let mut pending_barrier_checks: Vec<BarrierCheck> = Vec::new();
    let mut pending_gnu_checks: Vec<GroupNonUniformCheck> = Vec::new();
    struct BitfieldCheck {
        op: u16,
        res_ty: u32,
        res_id: u32,
        base_id: u32,
        insert_id: Option<u32>,
        off_id: u32,
        cnt_id: u32,
    }
    let mut pending_bitfield_checks: Vec<BitfieldCheck> = Vec::new();
    let mut pending_unary_type_checks: Vec<(u16, u32, u32, u32)> = Vec::new();
    let mut pending_logical_binop_checks: Vec<(u16, u32, u32, u32, u32)> = Vec::new();
    let mut builtin_var_decos: Vec<(u32, u32)> = Vec::new();
    let mut cull_prim_vars: BTreeSet<u32> = BTreeSet::new();
    let mut per_prim_vars: BTreeSet<u32> = BTreeSet::new();
    let mut max_section: u8 = 0;
    let mut memory_model_count: usize = 0;

    let section_of = |op: u16, in_fn: bool| -> Option<(u8, &'static str)> {
        match op {
            OP_CAPABILITY => Some((1, "OpCapability")),
            OP_EXTENSION => Some((2, "OpExtension")),
            OP_EXT_INST_IMPORT => Some((3, "OpExtInstImport")),
            OP_MEMORY_MODEL => Some((4, "OpMemoryModel")),
            OP_ENTRY_POINT => Some((5, "OpEntryPoint")),
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => Some((6, "OpExecutionMode/Id")),
            OP_STRING | OP_SOURCE_EXTENSION | OP_SOURCE | OP_SOURCE_CONTINUED | OP_NAME
            | OP_MEMBER_NAME | OP_MODULE_PROCESSED => Some((7, "Debug")),
            OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATION_GROUP
            | OP_GROUP_DECORATE
            | OP_GROUP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING => Some((8, "Annotation")),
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
            | OP_TYPE_OPAQUE
            | OP_TYPE_POINTER
            | OP_TYPE_FUNCTION
            | OP_TYPE_EVENT
            | OP_TYPE_DEVICE_EVENT
            | OP_TYPE_RESERVE_ID
            | OP_TYPE_QUEUE
            | OP_TYPE_PIPE
            | OP_TYPE_FORWARD_POINTER
            | OP_TYPE_RAY_QUERY_KHR
            | OP_TYPE_ACCELERATION_STRUCTURE_KHR
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_SAMPLER
            | OP_CONSTANT_NULL
            | OP_SPEC_CONSTANT_TRUE
            | OP_SPEC_CONSTANT_FALSE
            | OP_SPEC_CONSTANT
            | OP_SPEC_CONSTANT_COMPOSITE
            | OP_SPEC_CONSTANT_OP => Some((9, "Type/Constant")),
            OP_UNDEF | OP_VARIABLE if !in_fn => Some((9, "Global Variable/Undef")),
            OP_FUNCTION => Some((10, "OpFunction")),
            _ => None,
        }
    };

    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || idx.checked_add(wc).map_or(true, |end| end > words.len()) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("invalid instruction word count {wc} at word {idx}"),
            ));
        }
        let ops = &words[idx + 1..idx + wc];
        instruction_count += 1;

        if let Some((sec, sec_name)) = section_of(op, in_function) {
            if in_function && sec < 10 {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "SPIR-V section ordering violation: {sec_name} (opcode {op}, section {sec}) cannot appear inside OpFunction"
                    ),
                ));
            }
            if sec < max_section {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "SPIR-V section ordering violation: {sec_name} (opcode {op}, section {sec}) appears after section {max_section}"
                    ),
                ));
            }
            max_section = sec;
        }

        if in_function && !in_block {
            if !saw_block_in_fn {
                if !matches!(
                    op,
                    OP_FUNCTION_PARAMETER | OP_LABEL | OP_FUNCTION_END | OP_LINE | OP_NO_LINE
                ) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "instruction (opcode {op}) appears inside OpFunction before first OpLabel"
                        ),
                    ));
                }
            } else if !matches!(op, OP_LABEL | OP_FUNCTION_END) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "non-label instruction (opcode {op}) appears after block terminator before next OpLabel or OpFunctionEnd"
                    ),
                ));
            }
        }

        if let Some(merge_kind) = pending_merge.take() {
            match merge_kind {
                PendingMerge::Selection => {
                    if !matches!(op, OP_BRANCH_CONDITIONAL | OP_SWITCH) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpSelectionMerge must be immediately followed by OpBranchConditional or OpSwitch (got opcode {op})"
                            ),
                        ));
                    }
                }
                PendingMerge::Loop => {
                    if !matches!(op, OP_BRANCH | OP_BRANCH_CONDITIONAL) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpLoopMerge must be immediately followed by OpBranch or OpBranchConditional (got opcode {op})"
                            ),
                        ));
                    }
                }
            }
        }

        if in_function
            && in_block
            && fn_block_index == 1
            && !matches!(op, OP_LABEL | OP_VARIABLE | OP_LINE | OP_NO_LINE)
        {
            fn_entry_saw_non_var = true;
        }
        if in_function
            && in_block
            && !matches!(op, OP_LABEL | OP_PHI | OP_LINE | OP_NO_LINE)
            && !(fn_block_index == 1 && op == OP_VARIABLE)
        {
            block_saw_non_phi = true;
        }

        if op == OP_EXT_INST_IMPORT {
            if ops.len() < 2 {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpExtInstImport requires result id and name string (got {} operands)",
                        ops.len()
                    ),
                ));
            }
            ext_inst_import_ids.insert(ops[0]);
            if &ops[1..] == encode_spirv_string("GLSL.std.450").as_slice() {
                glsl_ext_ids.insert(ops[0]);
            }
        } else if op == OP_EXT_INST {
            if ops.len() < 4 {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("OpExtInst requires at least 4 operands (got {})", ops.len()),
                ));
            }
            if glsl_ext_ids.contains(&ops[2])
                && matches!(
                    ops[3],
                    GLSL_STD_450_INTERPOLATE_AT_CENTROID
                        | GLSL_STD_450_INTERPOLATE_AT_SAMPLE
                        | GLSL_STD_450_INTERPOLATE_AT_OFFSET
                )
            {
                uses_interp_fn_ops = true;
            }
            pending_ext_inst_checks.push(ExtInstCheck {
                res_ty: ops[0],
                res_id: ops[1],
                set_id: ops[2],
                inst: ops[3],
                args: ops[4..].to_vec(),
            });
        }

        match op {
            OP_CAPABILITY => {
                if let Some(&cap) = ops.first() {
                    if cap == CAP_SHADER {
                        has_shader_cap = true;
                    } else if cap == CAP_GEOMETRY {
                        has_geometry_cap = true;
                    } else if cap == CAP_GEOMETRY_STREAMS {
                        has_geometry_streams_cap = true;
                    } else if cap == CAP_TESSELLATION {
                        has_tessellation_cap = true;
                    } else if cap == CAP_VECTOR16 {
                        has_vector16_cap = true;
                    } else if cap == CAP_FLOAT16 {
                        has_float16_cap = true;
                    } else if cap == CAP_FLOAT64 {
                        has_float64_cap = true;
                    } else if cap == CAP_INT8 {
                        has_int8_cap = true;
                    } else if cap == CAP_INT16 {
                        has_int16_cap = true;
                    } else if cap == CAP_INT64 {
                        has_int64_cap = true;
                    } else if cap == CAP_IMAGE_CUBE_ARRAY {
                        has_image_cube_array_cap = true;
                    } else if cap == CAP_SAMPLED_CUBE_ARRAY {
                        has_sampled_cube_array_cap = true;
                    } else if cap == CAP_SAMPLED_BUFFER {
                        has_sampled_buffer_cap = true;
                    } else if cap == CAP_IMAGE_BUFFER {
                        has_image_buffer_cap = true;
                    } else if cap == CAP_INT64_ATOMICS {
                        has_int64_atomics_cap = true;
                    } else if cap == CAP_INT64_IMAGE_EXT {
                        has_int64_image_ext_cap = true;
                    } else if cap == CAP_SPARSE_RESIDENCY {
                        has_sparse_residency_cap = true;
                    } else if cap == CAP_DEMOTE_TO_HELPER_INVOCATION {
                        has_demote_cap = true;
                    } else if cap == CAP_MIN_LOD {
                        has_min_lod_cap = true;
                    } else if cap == CAP_SAMPLE_RATE_SHADING {
                        has_sample_rate_shading_cap = true;
                    } else if cap == CAP_INTERPOLATION_FUNCTION {
                        has_interpolation_fn_cap = true;
                    } else if cap == CAP_STENCIL_EXPORT_EXT {
                        has_stencil_export_cap = true;
                    } else if cap == CAP_FRAGMENT_BARYCENTRIC_KHR {
                        has_frag_bary_cap = true;
                    } else if cap == CAP_DERIVATIVE_CONTROL {
                        has_derivative_control_cap = true;
                    } else if cap == CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR {
                        has_compute_deriv_quads_cap = true;
                    } else if cap == CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR {
                        has_compute_deriv_linear_cap = true;
                    } else if cap == CAP_STORAGE_BUFFER_16BIT_ACCESS {
                        has_ssbo_16bit_cap = true;
                    } else if cap == CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS {
                        has_ubo_ssbo_16bit_cap = true;
                    } else if cap == CAP_STORAGE_PUSH_CONSTANT_16 {
                        has_push_const_16bit_cap = true;
                    } else if cap == CAP_STORAGE_INPUT_OUTPUT_16 {
                        has_io_16bit_cap = true;
                    } else if cap == CAP_STORAGE_BUFFER_8BIT_ACCESS {
                        has_ssbo_8bit_cap = true;
                    } else if cap == CAP_UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS {
                        has_ubo_ssbo_8bit_cap = true;
                    } else if cap == CAP_STORAGE_PUSH_CONSTANT_8 {
                        has_push_const_8bit_cap = true;
                    } else if cap == CAP_RAY_QUERY_KHR {
                        has_ray_query_cap = true;
                    } else if cap == 32 {
                        has_clip_distance_cap = true;
                    } else if cap == 33 {
                        has_cull_distance_cap = true;
                    } else if cap == 50 {
                        has_image_query_cap = true;
                    } else if cap == CAP_MULTI_VIEWPORT {
                        has_multi_viewport_cap = true;
                    } else if cap == CAP_SHADER_LAYER {
                        has_shader_layer_cap = true;
                    } else if cap == CAP_SHADER_VIEWPORT_INDEX {
                        has_shader_viewport_index_cap = true;
                    } else if cap == CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT {
                        has_shader_vp_layer_ext_cap = true;
                    } else if cap == CAP_MULTI_VIEW {
                        has_multi_view_cap = true;
                    } else if cap == CAP_RAY_TRACING_KHR {
                        has_ray_tracing_cap = true;
                    } else if cap == 5345 {
                        // Capability::VulkanMemoryModel
                        has_vulkan_memory_model_cap = true;
                    } else if cap == CAP_MESH_SHADING_EXT {
                        has_mesh_shading_cap = true;
                    } else if cap == CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT {
                        has_pixel_interlock_cap = true;
                    } else if cap == CAP_GROUP_NON_UNIFORM
                        || cap == CAP_GROUP_NON_UNIFORM_VOTE
                        || cap == CAP_GROUP_NON_UNIFORM_ARITHMETIC
                        || cap == CAP_GROUP_NON_UNIFORM_BALLOT
                        || cap == CAP_GROUP_NON_UNIFORM_SHUFFLE
                        || cap == CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE
                        || cap == CAP_GROUP_NON_UNIFORM_CLUSTERED
                        || cap == CAP_GROUP_NON_UNIFORM_QUAD
                    {
                        uses_subgroup_ops = true;
                        match cap {
                            CAP_GROUP_NON_UNIFORM => has_group_non_uniform_cap = true,
                            CAP_GROUP_NON_UNIFORM_VOTE => has_group_non_uniform_vote_cap = true,
                            CAP_GROUP_NON_UNIFORM_ARITHMETIC => {
                                has_group_non_uniform_arithmetic_cap = true
                            }
                            CAP_GROUP_NON_UNIFORM_BALLOT => has_group_non_uniform_ballot_cap = true,
                            CAP_GROUP_NON_UNIFORM_SHUFFLE => {
                                has_group_non_uniform_shuffle_cap = true
                            }
                            CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE => {
                                has_group_non_uniform_shuffle_relative_cap = true
                            }
                            CAP_GROUP_NON_UNIFORM_CLUSTERED => {
                                has_group_non_uniform_clustered_cap = true
                            }
                            CAP_GROUP_NON_UNIFORM_QUAD => has_group_non_uniform_quad_cap = true,
                            _ => {}
                        }
                    } else if cap == CAP_SHADER_NON_UNIFORM
                        || cap == CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING
                        || cap == CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING
                        || cap == CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
                        || cap == CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING
                    {
                        if cap == CAP_SHADER_NON_UNIFORM {
                            has_non_uniform_cap = true;
                        }
                        uses_non_uniform_descriptors = true;
                        uses_bindless_descriptors = true;
                    } else if cap == CAP_RUNTIME_DESCRIPTOR_ARRAY
                        || cap == CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING
                        || cap == CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING
                        || cap == CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING
                        || cap == CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING
                    {
                        if cap == CAP_RUNTIME_DESCRIPTOR_ARRAY {
                            has_runtime_desc_array_cap = true;
                        }
                        uses_bindless_descriptors = true;
                    }
                }
            }
            OP_EXTENSION => {
                if ops == encode_spirv_string("SPV_KHR_ray_query").as_slice() {
                    has_ray_query_ext = true;
                } else if ops == encode_spirv_string("SPV_KHR_ray_tracing").as_slice() {
                    has_ray_tracing_ext = true;
                } else if ops == encode_spirv_string("SPV_EXT_mesh_shader").as_slice() {
                    has_mesh_shader_ext = true;
                } else if ops == encode_spirv_string("SPV_EXT_descriptor_indexing").as_slice() {
                    has_desc_indexing_ext = true;
                } else if ops == encode_spirv_string("SPV_KHR_16bit_storage").as_slice() {
                    has_16bit_storage_ext = true;
                } else if ops == encode_spirv_string("SPV_KHR_compute_shader_derivatives").as_slice()
                {
                    has_compute_deriv_ext = true;
                } else if ops == encode_spirv_string("SPV_EXT_demote_to_helper_invocation").as_slice()
                {
                    has_demote_ext = true;
                } else if ops == encode_spirv_string("SPV_EXT_shader_stencil_export").as_slice() {
                    has_stencil_export_ext = true;
                } else if ops == encode_spirv_string("SPV_KHR_fragment_shader_barycentric").as_slice()
                {
                    has_frag_bary_ext = true;
                } else if ops
                    == encode_spirv_string("SPV_EXT_fragment_shader_interlock").as_slice()
                {
                    has_fragment_interlock_ext = true;
                }
            }
            OP_MEMORY_MODEL => {
                if ops.len() != 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMemoryModel requires exactly 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                memory_model_count += 1;
                if memory_model_count > 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "SPIR-V module must contain exactly one OpMemoryModel instruction",
                    ));
                }
            }
            OP_DECORATE => {
                if ops.get(1).copied() == Some(21) {
                    // Decoration::Volatile
                    if let Some(&target_id) = ops.first() {
                        volatile_targets.insert(target_id);
                    }
                }
                if ops.get(1).copied() == Some(DEC_BUILTIN) {
                    if let Some(&target_id) = ops.first() {
                        builtin_structs.insert(target_id);
                        if let Some(&bi) = ops.get(2) {
                            builtin_var_decos.push((target_id, bi));
                        }
                    }
                }
                if ops.get(1).copied() == Some(DEC_INDEX) && ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDecorate Index requires 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                } else if ops.get(1).copied() == Some(DEC_ARRAY_STRIDE) {
                    if ops.len() != 3 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpDecorate ArrayStride requires 3 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    if ops[2] == 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpDecorate ArrayStride on %{} must be positive (got 0)",
                                ops[0]
                            ),
                        ));
                    }
                    array_stride_targets.insert(ops[0]);
                } else if ops.get(1).copied() == Some(DEC_LOCATION) {
                    if ops.len() != 3 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpDecorate Location requires 3 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    location_deco_targets.insert(ops[0]);
                } else if ops.get(1).copied() == Some(DEC_DESCRIPTOR_SET) {
                    if ops.len() != 3 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpDecorate DescriptorSet requires 3 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    if !descriptor_set_vars.insert(ops[0]) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!("duplicate OpDecorate DescriptorSet on target %{}", ops[0]),
                        ));
                    }
                } else if ops.get(1).copied() == Some(DEC_BINDING) {
                    if ops.len() != 3 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpDecorate Binding requires 3 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    if !binding_vars.insert(ops[0]) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!("duplicate OpDecorate Binding on target %{}", ops[0]),
                        ));
                    }
                } else if matches!(ops.get(1).copied(), Some(DEC_BLOCK | DEC_BUFFER_BLOCK)) {
                    if let Some(&target_id) = ops.first() {
                        block_structs.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_NON_UNIFORM) {
                    if ops.len() != 2 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpDecorate NonUniform takes no extra operands (got {} operands)",
                                ops.len()
                            ),
                        ));
                    }
                    uses_non_uniform_descriptors = true;
                    uses_bindless_descriptors = true;
                } else if ops.get(1).copied() == Some(DEC_PER_PRIMITIVE_EXT) {
                    if let Some(&target_id) = ops.first() {
                        per_prim_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_CULL_PRIMITIVE_EXT)
                {
                    if let Some(&target_id) = ops.first() {
                        cull_prim_vars.insert(target_id);
                    }
                } else if matches!(
                    ops.get(1).copied(),
                    Some(DEC_NO_PERSPECTIVE | DEC_FLAT | DEC_CENTROID | DEC_SAMPLE)
                ) {
                    if ops.len() != 2 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "Interpolation decoration takes no extra operands (got {} operands)",
                                ops.len()
                            ),
                        ));
                    }
                    if ops[1] == DEC_SAMPLE {
                        uses_sample_dec = true;
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_FRONT_FACING)
                {
                    if let Some(&target_id) = ops.first() {
                        front_facing_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_SAMPLE_ID)
                {
                    if let Some(&target_id) = ops.first() {
                        sample_id_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_SAMPLE_MASK)
                {
                    if let Some(&target_id) = ops.first() {
                        sample_mask_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_FRAG_DEPTH)
                {
                    if let Some(&target_id) = ops.first() {
                        frag_depth_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_FRAG_STENCIL_REF_EXT)
                {
                    if let Some(&target_id) = ops.first() {
                        frag_stencil_ref_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_BARY_COORD_KHR)
                {
                    if let Some(&target_id) = ops.first() {
                        bary_coord_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_HELPER_INVOCATION)
                {
                    uses_helper_invocation_builtin = true;
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_WORKGROUP_SIZE)
                {
                    has_workgroup_size_builtin = true;
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(3)
                {
                    uses_clip_distance_builtin = true;
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(4)
                {
                    uses_cull_distance_builtin = true;
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_LAYER)
                {
                    uses_layer_builtin = true;
                    if let Some(&target_id) = ops.first() {
                        layer_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_VIEWPORT_INDEX)
                {
                    uses_viewport_index_builtin = true;
                    if let Some(&target_id) = ops.first() {
                        viewport_index_vars.insert(target_id);
                    }
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && ops.get(2).copied() == Some(BUILTIN_VIEW_INDEX)
                {
                    uses_view_index_builtin = true;
                } else if ops.get(1).copied() == Some(DEC_BUILTIN)
                    && matches!(
                        ops.get(2).copied(),
                        Some(
                            BUILTIN_TESS_LEVEL_OUTER
                                | BUILTIN_TESS_LEVEL_INNER
                                | BUILTIN_TESS_COORD
                                | BUILTIN_PATCH_VERTICES
                        )
                    )
                {
                    uses_tess_builtin = true;
                }
            }
            OP_MEMBER_DECORATE => {
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMemberDecorate requires at least 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                member_decorate_targets.push((ops[0], ops[1]));
                if ops.get(2).copied() == Some(DEC_OFFSET) {
                    if ops.len() != 4 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpMemberDecorate Offset requires 4 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    struct_member_offsets
                        .entry(ops[0])
                        .or_default()
                        .insert(ops[1]);
                } else if ops.get(2).copied() == Some(DEC_BUILTIN) {
                    if let (Some(&struct_id), Some(&member_idx)) = (ops.first(), ops.get(1)) {
                        struct_builtin_members
                            .entry(struct_id)
                            .or_default()
                            .insert(member_idx);
                    }
                }
                if ops.get(2).copied() == Some(DEC_BUILTIN)
                    && ops.get(3).copied() == Some(BUILTIN_LAYER)
                {
                    uses_layer_builtin = true;
                } else if ops.get(2).copied() == Some(DEC_BUILTIN)
                    && ops.get(3).copied() == Some(BUILTIN_VIEWPORT_INDEX)
                {
                    uses_viewport_index_builtin = true;
                } else if ops.get(2).copied() == Some(DEC_BUILTIN)
                    && ops.get(3).copied() == Some(BUILTIN_VIEW_INDEX)
                {
                    uses_view_index_builtin = true;
                } else if ops.get(2).copied() == Some(DEC_BUILTIN)
                    && matches!(
                        ops.get(3).copied(),
                        Some(
                            BUILTIN_TESS_LEVEL_OUTER
                                | BUILTIN_TESS_LEVEL_INNER
                                | BUILTIN_TESS_COORD
                                | BUILTIN_PATCH_VERTICES
                        )
                    )
                {
                    uses_tess_builtin = true;
                }
            }
            OP_DECORATION_GROUP => {
                if ops.len() != 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDecorationGroup requires exactly 1 operand (got {})",
                            ops.len()
                        ),
                    ));
                }
                decoration_groups.insert(ops[0]);
            }
            OP_GROUP_DECORATE => {
                if ops.len() >= 2 {
                    group_decorates.push((ops[0], ops[1..].to_vec()));
                }
            }
            OP_TYPE_VOID => {
                if let Some(&tid) = ops.first() {
                    void_types.insert(tid);
                }
            }
            OP_TYPE_BOOL => {
                if let Some(&tid) = ops.first() {
                    bool_types.insert(tid);
                }
            }
            OP_TYPE_INT => {
                if ops.len() >= 2 {
                    int_types.insert(ops[0], ops[1]);
                    if ops.len() >= 3 {
                        int_signedness.insert(ops[0], ops[2]);
                    }
                    if ops[1] == 8 {
                        has_i8_type = true;
                    } else if ops[1] == 16 {
                        has_i16_type = true;
                    } else if ops[1] == 64 {
                        has_i64_type = true;
                    }
                }
            }
            OP_TYPE_FLOAT => {
                if ops.len() >= 2 {
                    float_types.insert(ops[0], ops[1]);
                    if ops[1] == 16 {
                        has_f16_type = true;
                    } else if ops[1] == 64 {
                        has_f64_type = true;
                    }
                }
            }
            OP_TYPE_VECTOR => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpTypeVector requires exactly 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                vec_types.insert(ops[0], (ops[1], ops[2]));
                pending_vec_type_checks.push((ops[0], ops[1], ops[2]));
            }
            OP_TYPE_MATRIX => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpTypeMatrix requires exactly 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                matrix_types.insert(ops[0], (ops[1], ops[2]));
                pending_mat_type_checks.push((ops[0], ops[1], ops[2]));
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY => {
                if op == OP_TYPE_ARRAY {
                    if ops.len() != 3 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpTypeArray requires exactly 3 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    array_elem_types.insert(ops[0], ops[1]);
                    array_length_ids.insert(ops[0], ops[2]);
                    pending_type_array_checks.push((ops[0], ops[2]));
                } else if ops.len() >= 2 {
                    array_elem_types.insert(ops[0], ops[1]);
                    runtime_array_types.insert(ops[0]);
                    runtime_array_elem_types.push((ops[0], ops[1]));
                }
            }
            OP_TYPE_STRUCT => {
                if !ops.is_empty() {
                    let members = ops[1..].to_vec();
                    pending_type_struct_checks.push((ops[0], members.clone()));
                    struct_member_types.insert(ops[0], members);
                }
            }
            OP_TYPE_POINTER => {
                if ops.len() >= 3 {
                    pointer_types.insert(ops[0], (ops[1], ops[2]));
                    pending_type_pointer_checks.push((ops[0], ops[2]));
                }
            }
            OP_TYPE_FUNCTION => {
                if ops.len() >= 2 {
                    let params = ops[2..].to_vec();
                    pending_type_function_checks.push((ops[0], ops[1], params.clone()));
                    fn_types.insert(ops[0], (ops[1], params));
                }
            }
            OP_FUNCTION_CALL => {
                if !in_function || !in_block {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "OpFunctionCall outside block",
                    ));
                }
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpFunctionCall requires at least 3 operands (got {})", ops.len()),
                    ));
                }
                if let Some(caller_id) = cur_fn_id {
                    fn_callees.entry(caller_id).or_default().push(ops[2]);
                }
                pending_fn_call_checks.push((ops[0], ops[1], ops[2], ops[3..].to_vec()));
            }
            OP_PHI => {
                if !in_function || !in_block {
                    return Err(AlError::parse("shader::spirv", "OpPhi outside block"));
                }
                if block_saw_non_phi {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "OpPhi must appear immediately after OpLabel (and entry-block OpVariable instructions) before any non-OpPhi instruction",
                    ));
                }
                if ops.len() < 2 || (ops.len() - 2) % 2 != 0 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpPhi requires ResultType, ResultId, and (value, block) pairs (got {} operands)",
                            ops.len()
                        ),
                    ));
                }
                let mut pairs = Vec::with_capacity((ops.len() - 2) / 2);
                let mut seen_parents = BTreeSet::new();
                let mut pi = 2usize;
                while pi + 1 < ops.len() {
                    let val_id = ops[pi];
                    let blk_id = ops[pi + 1];
                    if !seen_parents.insert(blk_id) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpPhi %{} contains duplicate incoming parent label %{blk_id}",
                                ops[1]
                            ),
                        ));
                    }
                    fn_label_refs.push(("OpPhi incoming block", blk_id));
                    if let Some(phi_blk) = cur_block_label {
                        fn_phi_preds.push((phi_blk, ops[1], blk_id));
                    }
                    pairs.push((val_id, blk_id));
                    pi += 2;
                }
                pending_phi_checks.push(PhiCheck {
                    res_ty: ops[0],
                    res_id: ops[1],
                    pairs,
                });
            }
            OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_U_TO_F
            | OP_F_CONVERT
            | OP_S_CONVERT
            | OP_U_CONVERT => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("convert opcode {op} requires 3 operands (got {})", ops.len()),
                    ));
                }
                pending_convert_checks.push((op, ops[0], ops[2]));
            }
            OP_I_ADD
            | OP_I_SUB
            | OP_I_MUL
            | OP_U_DIV
            | OP_S_DIV
            | OP_U_MOD
            | OP_S_REM
            | OP_S_MOD
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SHIFT_LEFT_LOGICAL
            | OP_F_ADD
            | OP_F_SUB
            | OP_F_MUL
            | OP_F_DIV
            | OP_F_REM
            | OP_F_MOD => {
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "binary arithmetic/bitwise opcode {op} requires 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_binop_checks.push((op, ops[0], ops[1], ops[2], ops[3]));
            }
            OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_GREATER_THAN
            | OP_S_GREATER_THAN
            | OP_U_GREATER_THAN_EQUAL
            | OP_S_GREATER_THAN_EQUAL
            | OP_U_LESS_THAN
            | OP_S_LESS_THAN
            | OP_U_LESS_THAN_EQUAL
            | OP_S_LESS_THAN_EQUAL
            | OP_F_ORD_EQUAL
            | OP_F_UNORD_EQUAL
            | OP_F_ORD_NOT_EQUAL
            | OP_F_UNORD_NOT_EQUAL
            | OP_F_ORD_LESS_THAN
            | OP_F_UNORD_LESS_THAN
            | OP_F_ORD_GREATER_THAN
            | OP_F_UNORD_GREATER_THAN
            | OP_F_ORD_LESS_THAN_EQUAL
            | OP_F_UNORD_LESS_THAN_EQUAL
            | OP_F_ORD_GREATER_THAN_EQUAL
            | OP_F_UNORD_GREATER_THAN_EQUAL => {
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "comparison opcode {op} requires 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_cmp_checks.push((op, ops[0], ops[1], ops[2], ops[3]));
            }
            OP_SELECT => {
                if ops.len() != 5 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpSelect requires 5 operands (got {})", ops.len()),
                    ));
                }
                pending_select_checks.push((ops[0], ops[1], ops[2], ops[3], ops[4]));
            }
            OP_BITCAST => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpBitcast requires 3 operands (got {})", ops.len()),
                    ));
                }
                pending_bitcast_checks.push((ops[0], ops[2]));
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpAccessChain/OpInBoundsAccessChain requires at least 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_access_chain_checks.push((op, ops[0], ops[1], ops[2], ops[3..].to_vec()));
            }
            OP_COMPOSITE_EXTRACT => {
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeExtract requires at least 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_composite_checks.push(CompositeCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    comp_id: ops[2],
                    insert_obj_id: None,
                    indices: ops[3..].to_vec(),
                });
            }
            OP_COMPOSITE_INSERT => {
                if ops.len() < 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeInsert requires at least 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_composite_checks.push(CompositeCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    comp_id: ops[3],
                    insert_obj_id: Some(ops[2]),
                    indices: ops[4..].to_vec(),
                });
            }
            OP_VECTOR_SHUFFLE => {
                if ops.len() < 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorShuffle requires at least 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_vector_shuffle_checks.push((
                    ops[0],
                    ops[1],
                    ops[2],
                    ops[3],
                    ops[4..].to_vec(),
                ));
            }
            OP_COPY_OBJECT => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCopyObject requires exactly 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_copy_object_checks.push((ops[0], ops[1], ops[2]));
            }
            OP_COMPOSITE_CONSTRUCT => {
                if ops.len() < 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct requires at least 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_composite_construct_checks.push((ops[0], ops[1], ops[2..].to_vec()));
            }
            OP_LOAD => {
                if !in_block {
                    return Err(AlError::parse("shader::spirv", "OpLoad outside block"));
                }
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpLoad requires at least 3 operands (got {})", ops.len()),
                    ));
                }
                pending_load_checks.push((ops[0], ops[1], ops[2]));
            }
            OP_STORE => {
                if !in_block {
                    return Err(AlError::parse("shader::spirv", "OpStore outside block"));
                }
                if ops.len() < 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpStore requires at least 2 operands (got {})", ops.len()),
                    ));
                }
                pending_store_checks.push((ops[0], ops[1]));
            }
            OP_COPY_MEMORY => {
                if ops.len() < 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCopyMemory requires at least 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_copy_memory_checks.push((ops[0], ops[1]));
            }
            OP_ARRAY_LENGTH => {
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpArrayLength requires 4 operands (got {})", ops.len()),
                    ));
                }
                pending_array_length_checks.push((ops[0], ops[1], ops[2], ops[3]));
            }
            OP_VECTOR_EXTRACT_DYNAMIC => {
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorExtractDynamic requires 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_vec_extract_dyn_checks.push((ops[0], ops[1], ops[2], ops[3]));
            }
            OP_VECTOR_INSERT_DYNAMIC => {
                if ops.len() != 5 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorInsertDynamic requires 5 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_vec_insert_dyn_checks.push((ops[0], ops[1], ops[2], ops[3], ops[4]));
            }
            OP_TRANSPOSE => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpTranspose requires 3 operands (got {})", ops.len()),
                    ));
                }
                pending_transpose_checks.push((ops[0], ops[1], ops[2]));
            }
            OP_CONTROL_BARRIER => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpControlBarrier requires 3 operands (got {})", ops.len()),
                    ));
                }
                pending_barrier_checks.push(BarrierCheck {
                    op,
                    exec_scope_id: Some(ops[0]),
                    mem_scope_id: ops[1],
                    sem_id: ops[2],
                });
            }
            OP_MEMORY_BARRIER => {
                if ops.len() != 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpMemoryBarrier requires 2 operands (got {})", ops.len()),
                    ));
                }
                pending_barrier_checks.push(BarrierCheck {
                    op,
                    exec_scope_id: None,
                    mem_scope_id: ops[0],
                    sem_id: ops[1],
                });
            }
            OP_VARIABLE => {
                if ops.len() < 3 || ops.len() > 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVariable requires at least 3 operands and at most 4 (got {})",
                            ops.len()
                        ),
                    ));
                }
                let ptr_ty = ops[0];
                let var_id = ops[1];
                let sc = ops[2];
                var_ptr_types.insert(var_id, (ptr_ty, sc));
                pending_var_ptr_checks.push((var_id, ptr_ty, sc));
                if let Some(&init_id) = ops.get(3) {
                    pending_var_init_checks.push((var_id, ptr_ty, sc, init_id));
                }
                if sc == SC_FUNCTION {
                    if !in_function {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpVariable %{var_id} with StorageClass Function must appear inside an OpFunction"
                            ),
                        ));
                    }
                    if !in_block {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpVariable %{var_id} with StorageClass Function must appear inside the entry block"
                            ),
                        ));
                    }
                    if fn_block_index != 1 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpVariable %{var_id} with StorageClass Function must appear in the function entry block (found in block #{fn_block_index})"
                            ),
                        ));
                    }
                    if fn_entry_saw_non_var {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpVariable %{var_id} with StorageClass Function must appear before any non-OpVariable instruction in the entry block (ignoring OpLine/OpNoLine)"
                            ),
                        ));
                    }
                } else if in_function {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVariable %{var_id} inside a function must use StorageClass Function (got {sc})"
                        ),
                    ));
                }
                if !in_function
                    && matches!(sc, SC_UNIFORM_CONSTANT | SC_UNIFORM | SC_STORAGE_BUFFER)
                {
                    descriptor_vars.push((var_id, sc));
                }
                if sc == SC_UNIFORM {
                    uses_uniform_buffers = true;
                }
                if matches!(sc, SC_UNIFORM | SC_STORAGE_BUFFER) {
                    buffer_var_types.push((ptr_ty, sc));
                }
                if matches!(sc, SC_UNIFORM_CONSTANT | SC_STORAGE_BUFFER | SC_UNIFORM) {
                    if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                        desc_var_pointees.push(pointee);
                    }
                }
            }
            OP_ENTRY_POINT => {
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpEntryPoint requires at least 3 operands (got {})", ops.len()),
                    ));
                }
                execution_model = ops[0];
                has_entry_point = true;
                let fn_id = ops[1];
                let mut name_end = None;
                for (wi, &word) in ops.iter().enumerate().skip(2) {
                    if word.to_le_bytes().contains(&0) {
                        name_end = Some(wi + 1);
                        break;
                    }
                }
                let Some(iface_start) = name_end else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "OpEntryPoint name literal is not null-terminated",
                    ));
                };
                entry_points.push((ops[0], fn_id));
                pending_entry_point_checks.push((fn_id, ops[iface_start..].to_vec()));
            }
            OP_EXECUTION_MODE => {
                if ops.len() < 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpExecutionMode requires at least 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_exec_mode_checks.push((false, ops.to_vec()));
                if ops[1] == EXEC_MODE_ORIGIN_UPPER_LEFT {
                    has_origin_upper_left = true;
                } else if ops[1] == EXEC_MODE_INVOCATIONS {
                    if ops.len() < 3 || ops[2] == 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            "OpExecutionMode Invocations requires a positive invocation count operand",
                        ));
                    }
                } else if ops[1] == EXEC_MODE_DEPTH_REPLACING {
                    has_depth_replacing = true;
                } else if ops.get(1).copied() == Some(EXEC_MODE_DEPTH_GREATER) {
                    has_depth_greater = true;
                } else if ops.get(1).copied() == Some(EXEC_MODE_DEPTH_LESS) {
                    has_depth_less = true;
                } else if ops.get(1).copied() == Some(EXEC_MODE_STENCIL_REF_REPLACING_EXT) {
                    has_stencil_ref_replacing = true;
                } else if ops.get(1).copied() == Some(EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT) {
                    has_pixel_interlock_exec_mode = true;
                } else if ops.get(1).copied() == Some(EXEC_MODE_LOCAL_SIZE) {
                    if ops.len() != 5 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpExecutionMode LocalSize requires 5 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    if ops[2] == 0 || ops[3] == 0 || ops[4] == 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpExecutionMode LocalSize dimensions must be non-zero (got {}, {}, {})",
                                ops[2], ops[3], ops[4]
                            ),
                        ));
                    }
                    local_size_fns.insert(ops[0]);
                } else if ops.get(1).copied() == Some(EXEC_MODE_OUTPUT_VERTICES) {
                    if ops.len() < 3 || ops[2] == 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            "OpExecutionMode OutputVertices requires a positive vertex count operand",
                        ));
                    }
                    has_output_vertices = true;
                    output_vertices_count = Some(ops[2]);
                } else if ops.get(1).copied() == Some(EXEC_MODE_TRIANGLES) {
                    has_tess_domain_mode = true;
                } else if matches!(
                    ops.get(1).copied(),
                    Some(EXEC_MODE_QUADS | EXEC_MODE_ISOLINES)
                ) {
                    has_tess_domain_mode = true;
                    uses_tess_exec_mode = true;
                } else if matches!(
                    ops.get(1).copied(),
                    Some(
                        EXEC_MODE_SPACING_EQUAL
                            | EXEC_MODE_SPACING_FRACTIONAL_EVEN
                            | EXEC_MODE_SPACING_FRACTIONAL_ODD
                            | EXEC_MODE_VERTEX_ORDER_CW
                            | EXEC_MODE_VERTEX_ORDER_CCW
                            | EXEC_MODE_POINT_MODE
                    )
                ) {
                    uses_tess_exec_mode = true;
                } else if ops.get(1).copied() == Some(EXEC_MODE_OUTPUT_PRIMITIVES_EXT) {
                    if ops.len() < 3 || ops[2] == 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            "OpExecutionMode OutputPrimitivesEXT requires a positive primitive count operand",
                        ));
                    }
                    has_output_primitives_ext = true;
                } else if matches!(
                    ops.get(1).copied(),
                    Some(
                        EXEC_MODE_OUTPUT_POINTS
                            | EXEC_MODE_OUTPUT_LINES_EXT
                            | EXEC_MODE_OUTPUT_TRIANGLES_EXT
                    )
                ) {
                    has_mesh_output_topology = true;
                } else if ops.get(1).copied() == Some(EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR) {
                    has_deriv_group_quads_mode = true;
                    deriv_group_quads_fns.insert(ops[0]);
                } else if ops.get(1).copied() == Some(EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR) {
                    has_deriv_group_linear_mode = true;
                    deriv_group_linear_fns.insert(ops[0]);
                }
            }
            OP_EXECUTION_MODE_ID => {
                if ops.len() < 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpExecutionModeId requires at least 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_exec_mode_checks.push((true, ops.to_vec()));
                if ops[1] == EXEC_MODE_LOCAL_SIZE_ID {
                    if ops.len() != 5 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpExecutionModeId LocalSizeId requires 5 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    for &dim_id in &ops[2..5] {
                        pending_defined_id_refs.push(("LocalSizeId dimension", dim_id));
                    }
                    local_size_fns.insert(ops[0]);
                }
            }
            OP_DPDX | OP_DPDY | OP_FWIDTH => {
                uses_deriv_ops = true;
                deriv_or_implicit_lod_sites.push((op, cur_fn_id));
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "derivative opcode {op} requires exactly 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_unary_type_checks.push((op, ops[0], ops[1], ops[2]));
            }
            OP_DPDX_FINE | OP_DPDY_FINE | OP_FWIDTH_FINE | OP_DPDX_COARSE | OP_DPDY_COARSE
            | OP_FWIDTH_COARSE => {
                uses_deriv_ops = true;
                uses_deriv_control_ops = true;
                deriv_or_implicit_lod_sites.push((op, cur_fn_id));
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "derivative opcode {op} requires exactly 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_unary_type_checks.push((op, ops[0], ops[1], ops[2]));
            }
            OP_EMIT_VERTEX | OP_END_PRIMITIVE => {
                uses_geometry_ops = true;
                if !ops.is_empty() {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpEmitVertex/OpEndPrimitive take 0 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
            }
            OP_EMIT_STREAM_VERTEX | OP_END_STREAM_PRIMITIVE => {
                uses_geometry_ops = true;
                uses_geometry_stream_ops = true;
                if ops.len() != 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpEmitStreamVertex/OpEndStreamPrimitive require 1 stream operand (got {})",
                            ops.len()
                        ),
                    ));
                }
            }
            OP_EMIT_MESH_TASKS_EXT => {
                uses_mesh_shader_ops = true;
                uses_emit_mesh_tasks = true;
                if ops.len() != 3 && ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpEmitMeshTasksEXT requires 3 or 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                if let Some(&payload_id) = ops.get(3) {
                    if payload_id == 0 || payload_id >= bound {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpEmitMeshTasksEXT payload id {payload_id} out of bounds (bound {bound})"
                            ),
                        ));
                    }
                }
                pending_mesh_op_checks.push(MeshOpCheck {
                    op,
                    counts: vec![ops[0], ops[1], ops[2]],
                    payload: ops.get(3).copied(),
                });
            }
            OP_SET_MESH_OUTPUTS_EXT => {
                uses_mesh_shader_ops = true;
                uses_set_mesh_outputs = true;
                if ops.len() != 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpSetMeshOutputsEXT requires 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_mesh_op_checks.push(MeshOpCheck {
                    op,
                    counts: vec![ops[0], ops[1]],
                    payload: None,
                });
            }
            OP_TYPE_RAY_QUERY_KHR => {
                uses_ray_query = true;
                has_ray_query_type = true;
                if let Some(&tid) = ops.first() {
                    ray_query_types.insert(tid);
                }
            }
            OP_RAY_QUERY_INITIALIZE_KHR => {
                uses_ray_query = true;
                uses_ray_query_init = true;
                uses_ray_query_runtime_op = true;
                if ops.len() != 8 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpRayQueryInitializeKHR requires 8 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_ray_query_checks.push(RayQueryCheck {
                    op,
                    res_ty: None,
                    res_id: None,
                    rq_id: ops[0],
                    args: ops[1..].to_vec(),
                });
            }
            OP_RAY_QUERY_PROCEED_KHR => {
                uses_ray_query = true;
                uses_ray_query_runtime_op = true;
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpRayQueryProceedKHR requires 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_ray_query_checks.push(RayQueryCheck {
                    op,
                    res_ty: Some(ops[0]),
                    res_id: Some(ops[1]),
                    rq_id: ops[2],
                    args: Vec::new(),
                });
            }
            OP_RAY_QUERY_TERMINATE_KHR | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR => {
                uses_ray_query = true;
                uses_ray_query_runtime_op = true;
                if ops.len() != 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "RayQuery terminate/confirm requires 1 operand (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_ray_query_checks.push(RayQueryCheck {
                    op,
                    res_ty: None,
                    res_id: None,
                    rq_id: ops[0],
                    args: Vec::new(),
                });
            }
            OP_RAY_QUERY_GENERATE_INTERSECTION_KHR => {
                uses_ray_query = true;
                uses_ray_query_runtime_op = true;
                if ops.len() < 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpRayQueryGenerateIntersectionKHR requires 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
            }
            OP_RAY_QUERY_GET_RAY_TMIN_KHR
            | OP_RAY_QUERY_GET_RAY_FLAGS_KHR
            | OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR
            | OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR => {
                uses_ray_query = true;
                uses_ray_query_runtime_op = true;
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("RayQuery state query requires 3 operands (got {})", ops.len()),
                    ));
                }
            }
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_T_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR => {
                uses_ray_query = true;
                uses_ray_query_runtime_op = true;
                let exact_four = matches!(
                    op,
                    OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
                        | OP_RAY_QUERY_GET_INTERSECTION_T_KHR
                        | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
                );
                if (exact_four && ops.len() != 4) || ops.len() < 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "RayQuery intersection query requires 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                if exact_four {
                    pending_ray_query_checks.push(RayQueryCheck {
                        op,
                        res_ty: Some(ops[0]),
                        res_id: Some(ops[1]),
                        rq_id: ops[2],
                        args: vec![ops[3]],
                    });
                }
            }
            OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR => {
                uses_ray_query = true;
                uses_ray_query_runtime_op = true;
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpRayQueryGetIntersectionCandidateAABBOpaqueKHR requires 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
            }
            OP_TYPE_ACCELERATION_STRUCTURE_KHR => {
                uses_accel_type = true;
                if let Some(&tid) = ops.first() {
                    accel_types.insert(tid);
                }
            }
            OP_TRACE_RAY_KHR => {
                uses_ray_tracing = true;
                if ops.len() != 11 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpTraceRayKHR requires 11 operands (got {})", ops.len()),
                    ));
                }
                let trace_ops: [u32; 11] = ops.try_into().expect("checked 11 operands");
                pending_trace_ray_checks.push(TraceRayCheck { ops: trace_ops });
            }
            OP_REPORT_INTERSECTION_KHR => {
                uses_ray_tracing = true;
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpReportIntersectionKHR requires 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
            }
            OP_EXECUTE_CALLABLE_KHR => {
                uses_ray_tracing = true;
                if ops.len() != 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpExecuteCallableKHR requires 2 operands (got {})", ops.len()),
                    ));
                }
            }
            OP_IGNORE_INTERSECTION_KHR | OP_TERMINATE_RAY_KHR => {
                uses_ray_tracing = true;
                uses_any_hit_terminator = true;
                if !ops.is_empty() {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpIgnoreIntersectionKHR/OpTerminateRayKHR take 0 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_ELECT => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformElect requires 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_subgroup_ops = true;
                uses_sg_elect = true;
                pending_gnu_checks.push(GroupNonUniformCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    exec_scope_id: ops[2],
                    val_id: None,
                    extra_int_id: None,
                    group_op: None,
                });
            }
            OP_VECTOR_TIMES_SCALAR
            | OP_MATRIX_TIMES_SCALAR
            | OP_VECTOR_TIMES_MATRIX
            | OP_MATRIX_TIMES_VECTOR
            | OP_MATRIX_TIMES_MATRIX
            | OP_OUTER_PRODUCT
            | OP_DOT => {
                if ops.len() != 4 {
                    let name = match op {
                        OP_VECTOR_TIMES_SCALAR => "OpVectorTimesScalar",
                        OP_MATRIX_TIMES_SCALAR => "OpMatrixTimesScalar",
                        OP_VECTOR_TIMES_MATRIX => "OpVectorTimesMatrix",
                        OP_MATRIX_TIMES_VECTOR => "OpMatrixTimesVector",
                        OP_MATRIX_TIMES_MATRIX => "OpMatrixTimesMatrix",
                        OP_OUTER_PRODUCT => "OpOuterProduct",
                        _ => "OpDot",
                    };
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("{name} requires exactly 4 operands (got {})", ops.len()),
                    ));
                }
                pending_matrix_mul_checks.push((op, ops[0], ops[1], ops[2], ops[3]));
            }
            OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_SPEC_CONSTANT_TRUE
            | OP_SPEC_CONSTANT_FALSE => {
                let op_name = match op {
                    OP_CONSTANT_TRUE => "OpConstantTrue",
                    OP_CONSTANT_FALSE => "OpConstantFalse",
                    OP_SPEC_CONSTANT_TRUE => "OpSpecConstantTrue",
                    _ => "OpSpecConstantFalse",
                };
                if ops.len() != 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("{op_name} requires exactly 2 operands (got {})", ops.len()),
                    ));
                }
                const_ids.insert(ops[1]);
                if matches!(op, OP_SPEC_CONSTANT_TRUE | OP_SPEC_CONSTANT_FALSE) {
                    spec_const_ids.insert(ops[1]);
                }
                pending_bool_const_checks.push((op, ops[0], ops[1]));
            }
            OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_NULL
            | OP_SPEC_CONSTANT
            | OP_SPEC_CONSTANT_COMPOSITE
            | OP_SPEC_CONSTANT_OP => match op {
                OP_CONSTANT | OP_SPEC_CONSTANT => {
                    let op_name = if op == OP_SPEC_CONSTANT {
                        "OpSpecConstant"
                    } else {
                        "OpConstant"
                    };
                    if ops.len() < 3 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!("{op_name} requires at least 3 operands (got {})", ops.len()),
                        ));
                    }
                    const_ids.insert(ops[1]);
                    f16_non_storage_use_types.push(ops[0]);
                    pending_scalar_const_checks.push((op, ops[0], ops[1], ops.len() - 2, ops[2]));
                    if op == OP_CONSTANT {
                        let raw = if ops.len() >= 4 {
                            u64::from(ops[2]) | (u64::from(ops[3]) << 32)
                        } else {
                            u64::from(ops[2])
                        };
                        raw_int_consts.push((ops[0], ops[1], raw));
                    } else {
                        spec_const_ids.insert(ops[1]);
                    }
                }
                OP_CONSTANT_NULL => {
                    if ops.len() != 2 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpConstantNull requires exactly 2 operands (got {})",
                                ops.len()
                            ),
                        ));
                    }
                    const_ids.insert(ops[1]);
                    raw_int_consts.push((ops[0], ops[1], 0));
                    pending_const_null_checks.push((ops[0], ops[1]));
                }
                OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE => {
                    let op_name = if op == OP_SPEC_CONSTANT_COMPOSITE {
                        "OpSpecConstantComposite"
                    } else {
                        "OpConstantComposite"
                    };
                    if ops.len() < 2 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!("{op_name} requires at least 2 operands (got {})", ops.len()),
                        ));
                    }
                    const_ids.insert(ops[1]);
                    if op == OP_SPEC_CONSTANT_COMPOSITE {
                        spec_const_ids.insert(ops[1]);
                    }
                    pending_constant_composite_checks.push((op, ops[0], ops[1], ops[2..].to_vec()));
                }
                _ => {
                    if ops.len() >= 3 {
                        const_ids.insert(ops[1]);
                        spec_const_ids.insert(ops[1]);
                    }
                }
            },
            OP_GROUP_NON_UNIFORM_ALL
            | OP_GROUP_NON_UNIFORM_ANY
            | OP_GROUP_NON_UNIFORM_ALL_EQUAL => {
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform vote opcode {op} requires 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_subgroup_ops = true;
                uses_sg_vote = true;
                pending_gnu_checks.push(GroupNonUniformCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    exec_scope_id: ops[2],
                    val_id: Some(ops[3]),
                    extra_int_id: None,
                    group_op: None,
                });
            }
            OP_GROUP_NON_UNIFORM_BROADCAST
            | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT
            | OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
            | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
            | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
            | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB => {
                let req_ops = match op {
                    OP_GROUP_NON_UNIFORM_BROADCAST
                    | OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
                    | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => 5,
                    _ => 4,
                };
                if ops.len() != req_ops {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform ballot opcode {op} requires {req_ops} operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_subgroup_ops = true;
                uses_sg_ballot = true;
                let (val_id, extra_int_id, group_op) = match op {
                    OP_GROUP_NON_UNIFORM_BROADCAST
                    | OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT => {
                        (Some(ops[3]), Some(ops[4]), None)
                    }
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
                        (Some(ops[4]), None, Some(ops[3]))
                    }
                    _ => (Some(ops[3]), None, None),
                };
                pending_gnu_checks.push(GroupNonUniformCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    exec_scope_id: ops[2],
                    val_id,
                    extra_int_id,
                    group_op,
                });
            }
            OP_S_NEGATE | OP_F_NEGATE | OP_NOT | OP_LOGICAL_NOT | OP_ANY | OP_ALL | OP_IS_NAN
            | OP_IS_INF | OP_BIT_REVERSE | OP_BIT_COUNT => {
                // Unary numeric/logical/bit/predication opcodes: (ResultType, ResultId, Operand)
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "unary opcode {op} requires exactly 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_unary_type_checks.push((op, ops[0], ops[1], ops[2]));
            }
            OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL | OP_LOGICAL_OR | OP_LOGICAL_AND => {
                // Binary logical opcodes: (ResultType, ResultId, Operand1, Operand2)
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "logical binary opcode {op} requires exactly 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_logical_binop_checks.push((op, ops[0], ops[1], ops[2], ops[3]));
            }
            OP_BIT_FIELD_S_EXTRACT | OP_BIT_FIELD_U_EXTRACT => {
                // OpBitField{S,U}Extract: (ResultType, ResultId, Base, Offset, Count)
                if ops.len() != 5 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "bitfield extract opcode {op} requires exactly 5 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_bitfield_checks.push(BitfieldCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    base_id: ops[2],
                    insert_id: None,
                    off_id: ops[3],
                    cnt_id: ops[4],
                });
            }
            OP_BIT_FIELD_INSERT => {
                // OpBitFieldInsert: (ResultType, ResultId, Base, Insert, Offset, Count)
                if ops.len() != 6 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpBitFieldInsert requires exactly 6 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_bitfield_checks.push(BitfieldCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    base_id: ops[2],
                    insert_id: Some(ops[3]),
                    off_id: ops[4],
                    cnt_id: ops[5],
                });
            }
            OP_GROUP_NON_UNIFORM_SHUFFLE
            | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
            | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
            | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
                if ops.len() != 5 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform shuffle opcode {op} requires 5 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_subgroup_ops = true;
                if matches!(
                    op,
                    OP_GROUP_NON_UNIFORM_SHUFFLE_UP | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                ) {
                    uses_sg_shuffle_relative = true;
                } else {
                    uses_sg_shuffle = true;
                }
                pending_gnu_checks.push(GroupNonUniformCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    exec_scope_id: ops[2],
                    val_id: Some(ops[3]),
                    extra_int_id: Some(ops[4]),
                    group_op: None,
                });
            }
            OP_GROUP_NON_UNIFORM_I_ADD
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
            | OP_GROUP_NON_UNIFORM_LOGICAL_AND
            | OP_GROUP_NON_UNIFORM_LOGICAL_OR
            | OP_GROUP_NON_UNIFORM_LOGICAL_XOR => {
                if ops.len() != 5 && ops.len() != 6 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform arithmetic opcode {op} requires 5 or 6 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_subgroup_ops = true;
                uses_sg_arithmetic = true;
                if ops.len() == 6 || ops[3] == 3 {
                    uses_sg_clustered = true;
                }
                pending_gnu_checks.push(GroupNonUniformCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    exec_scope_id: ops[2],
                    val_id: Some(ops[4]),
                    extra_int_id: ops.get(5).copied(),
                    group_op: Some(ops[3]),
                });
            }
            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST | OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                if ops.len() != 5 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform quad opcode {op} requires 5 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_subgroup_ops = true;
                uses_sg_quad = true;
                pending_gnu_checks.push(GroupNonUniformCheck {
                    op,
                    res_ty: ops[0],
                    res_id: ops[1],
                    exec_scope_id: ops[2],
                    val_id: Some(ops[3]),
                    extra_int_id: Some(ops[4]),
                    group_op: None,
                });
            }
            OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_FETCH
            | OP_IMAGE_SPARSE_GATHER
            | OP_IMAGE_SPARSE_DREF_GATHER
            | OP_IMAGE_SPARSE_READ => {
                if ops.len() < 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "sparse image opcode {op} requires at least 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_sparse_image_ops = true;
                if matches!(
                    op,
                    OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
                        | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
                        | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
                        | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
                        | OP_IMAGE_SPARSE_GATHER
                        | OP_IMAGE_SPARSE_DREF_GATHER
                ) {
                    uses_image_sampling = true;
                }
                pending_sparse_struct_checks.push((op, ops[0]));
            }
            OP_IMAGE_SPARSE_TEXELS_RESIDENT => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageSparseTexelsResident requires 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_sparse_image_ops = true;
                pending_sparse_resident_checks.push((ops[0], ops[2]));
            }
            OP_BEGIN_INVOCATION_INTERLOCK_EXT | OP_END_INVOCATION_INTERLOCK_EXT => {
                if !in_block {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "OpBegin/EndInvocationInterlockEXT outside block",
                    ));
                }
                if !ops.is_empty() {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpBegin/EndInvocationInterlockEXT takes no operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_invocation_interlock = true;
            }
            OP_DEMOTE_TO_HELPER_INVOCATION => {
                if !in_block {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "OpDemoteToHelperInvocation outside block",
                    ));
                }
                if !ops.is_empty() {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDemoteToHelperInvocation takes no operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_demote_ops = true;
            }
            OP_IS_HELPER_INVOCATION_EXT => {
                if ops.len() != 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpIsHelperInvocationEXT requires 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                uses_is_helper_invocation_ext = true;
                pending_is_helper_checks.push(ops[0]);
            }
            OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_SAMPLED_IMAGE
            | OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER
            | 105 // OpImageQueryLod
            | 106 // OpImageQueryLevels
            | 107 // OpImageQuerySamples
            => {
                uses_image_sampling = true;
                if op == 105 {
                    uses_image_query_lod = true;
                }
                if matches!(op, OP_TYPE_IMAGE | OP_TYPE_SAMPLER | OP_TYPE_SAMPLED_IMAGE) {
                    if let Some(&ty_id) = ops.first() {
                        image_or_sampler_types.insert(ty_id);
                    }
                    if op == OP_TYPE_IMAGE {
                        if ops.len() < 8 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpTypeImage requires at least 8 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        image_types.insert(ops[0], (ops[2], ops[4], ops[5], ops[6], ops[1]));
                        pending_type_image_checks.push((ops[0], ops[1], ops[2], ops[4], ops[6]));
                    } else if op == OP_TYPE_SAMPLER {
                        if let Some(&ty_id) = ops.first() {
                            sampler_types.insert(ty_id);
                        }
                    } else if op == OP_TYPE_SAMPLED_IMAGE {
                        if ops.len() != 2 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpTypeSampledImage requires exactly 2 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        sampled_image_types.insert(ops[0], ops[1]);
                        pending_type_sampled_image_checks.push((ops[0], ops[1]));
                    }
                }
                match op {
                    OP_SAMPLED_IMAGE => {
                        if ops.len() != 4 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpSampledImage requires exactly 4 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        pending_sampled_image_checks.push((ops[0], ops[1], ops[2], ops[3]));
                    }
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD | OP_IMAGE_SAMPLE_EXPLICIT_LOD => {
                        if ops.len() < 4 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image sample opcode {op} requires at least 4 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        pending_image_coord_checks.push(ImageCoordCheck {
                            op,
                            res_ty: Some(ops[0]),
                            img_id: ops[2],
                            coord_id: ops[3],
                            dref_id: None,
                            comp_id: None,
                            is_sample: true,
                            is_proj: false,
                        });
                    }
                    OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD => {
                        if ops.len() < 5 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image sample dref opcode {op} requires at least 5 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        pending_image_coord_checks.push(ImageCoordCheck {
                            op,
                            res_ty: Some(ops[0]),
                            img_id: ops[2],
                            coord_id: ops[3],
                            dref_id: Some(ops[4]),
                            comp_id: None,
                            is_sample: true,
                            is_proj: false,
                        });
                    }
                    OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD => {
                        if ops.len() < 4 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image sample proj opcode {op} requires at least 4 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        pending_image_coord_checks.push(ImageCoordCheck {
                            op,
                            res_ty: Some(ops[0]),
                            img_id: ops[2],
                            coord_id: ops[3],
                            dref_id: None,
                            comp_id: None,
                            is_sample: true,
                            is_proj: true,
                        });
                    }
                    OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD => {
                        if ops.len() < 5 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpImageSampleProjDrefImplicitLod requires at least 5 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        deriv_or_implicit_lod_sites.push((op, cur_fn_id));
                        pending_image_coord_checks.push(ImageCoordCheck {
                            op,
                            res_ty: Some(ops[0]),
                            img_id: ops[2],
                            coord_id: ops[3],
                            dref_id: Some(ops[4]),
                            comp_id: None,
                            is_sample: true,
                            is_proj: true,
                        });
                    }
                    OP_IMAGE_GATHER => {
                        if ops.len() < 5 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpImageGather requires at least 5 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        pending_image_coord_checks.push(ImageCoordCheck {
                            op,
                            res_ty: Some(ops[0]),
                            img_id: ops[2],
                            coord_id: ops[3],
                            dref_id: None,
                            comp_id: Some(ops[4]),
                            is_sample: true,
                            is_proj: false,
                        });
                    }
                    OP_IMAGE_DREF_GATHER => {
                        if ops.len() < 5 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpImageDrefGather requires at least 5 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        pending_image_coord_checks.push(ImageCoordCheck {
                            op,
                            res_ty: Some(ops[0]),
                            img_id: ops[2],
                            coord_id: ops[3],
                            dref_id: Some(ops[4]),
                            comp_id: None,
                            is_sample: true,
                            is_proj: false,
                        });
                    }
                    _ => {}
                }
                if matches!(
                    op,
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD
                        | OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                        | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
                ) {
                    deriv_or_implicit_lod_sites.push((op, cur_fn_id));
                }
                let mask_idx = match op {
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD
                    | OP_IMAGE_SAMPLE_EXPLICIT_LOD
                    | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
                    | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD => Some(4),
                    OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                    | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                    | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
                    | OP_IMAGE_GATHER
                    | OP_IMAGE_DREF_GATHER => Some(5),
                    _ => None,
                };
                if let Some(mi) = mask_idx {
                    if let Some(&mask) = ops.get(mi) {
                        if (mask & 0x01) != 0 && (mask & 0x02) != 0 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image opcode {op} cannot combine Bias (0x01) with Lod (0x02)"
                                ),
                            ));
                        }
                        if (mask & 0x01) != 0 && (mask & 0x04) != 0 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image opcode {op} cannot combine Bias (0x01) with Grad (0x04)"
                                ),
                            ));
                        }
                        if (mask & 0x04) != 0 && (mask & 0x02) != 0 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image opcode {op} cannot combine Grad (0x04) with Lod (0x02)"
                                ),
                            ));
                        }
                        if (mask & 0x08) != 0 && (mask & 0x10) != 0 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image opcode {op} cannot combine ConstOffset (0x08) with Offset (0x10)"
                                ),
                            ));
                        }
                        if (mask & 0x80) != 0 && (mask & 0x02) != 0 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image opcode {op} cannot combine MinLod (0x80) with Lod (0x02)"
                                ),
                            ));
                        }
                        let mut cur = mi + 1;
                        if (mask & 0x01) != 0 {
                            let Some(&bias_id) = ops.get(cur) else {
                                return Err(AlError::parse(
                                    "shader::spirv",
                                    format!(
                                        "image opcode {op} truncated image operands for mask 0x{mask:x} (missing Bias)"
                                    ),
                                ));
                            };
                            pending_img_op_checks.push((op, 0x01, bias_id, None));
                            cur += 1;
                        }
                        if (mask & 0x02) != 0 {
                            let Some(&lod_id) = ops.get(cur) else {
                                return Err(AlError::parse(
                                    "shader::spirv",
                                    format!(
                                        "image opcode {op} truncated image operands for mask 0x{mask:x} (missing Lod)"
                                    ),
                                ));
                            };
                            pending_img_op_checks.push((op, 0x02, lod_id, None));
                            cur += 1;
                        }
                        if (mask & 0x04) != 0 {
                            let (Some(&dx_id), Some(&dy_id)) = (ops.get(cur), ops.get(cur + 1))
                            else {
                                return Err(AlError::parse(
                                    "shader::spirv",
                                    format!(
                                        "image opcode {op} truncated image operands for mask 0x{mask:x} (Grad requires 2 operands)"
                                    ),
                                ));
                            };
                            pending_img_op_checks.push((op, 0x04, dx_id, Some(dy_id)));
                            cur += 2;
                        }
                        if (mask & 0x08) != 0 {
                            let Some(&co_id) = ops.get(cur) else {
                                return Err(AlError::parse(
                                    "shader::spirv",
                                    format!("image opcode {op} missing ConstOffset operand"),
                                ));
                            };
                            pending_const_offset_checks.push((op, co_id));
                            cur += 1;
                        }
                        if (mask & 0x10) != 0 {
                            let Some(&off_id) = ops.get(cur) else {
                                return Err(AlError::parse(
                                    "shader::spirv",
                                    format!("image opcode {op} missing Offset operand"),
                                ));
                            };
                            pending_img_op_checks.push((op, 0x10, off_id, None));
                            cur += 1;
                        }
                        if (mask & 0x20) != 0 {
                            let Some(&cos_id) = ops.get(cur) else {
                                return Err(AlError::parse(
                                    "shader::spirv",
                                    format!("image opcode {op} missing ConstOffsets operand"),
                                ));
                            };
                            pending_img_op_checks.push((op, 0x20, cos_id, None));
                            cur += 1;
                        }
                        if (mask & 0x40) != 0 {
                            let Some(&samp_id) = ops.get(cur) else {
                                return Err(AlError::parse(
                                    "shader::spirv",
                                    format!("image opcode {op} missing Sample operand"),
                                ));
                            };
                            pending_img_op_checks.push((op, 0x40, samp_id, None));
                            cur += 1;
                        }
                        if (mask & 0x80) != 0 {
                            uses_min_lod = true;
                            let Some(&min_lod_id) = ops.get(cur) else {
                                return Err(AlError::parse(
                                    "shader::spirv",
                                    format!("image opcode {op} missing MinLod operand"),
                                ));
                            };
                            pending_min_lod_checks.push((op, min_lod_id));
                        }
                    }
                }
            }
            OP_IMAGE_FETCH | OP_IMAGE_READ => {
                if ops.len() < 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "image fetch/read opcode {op} requires at least 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_image_coord_checks.push(ImageCoordCheck {
                    op,
                    res_ty: Some(ops[0]),
                    img_id: ops[2],
                    coord_id: ops[3],
                    dref_id: None,
                    comp_id: None,
                    is_sample: false,
                    is_proj: false,
                });
                if let Some(&mask) = ops.get(4) {
                    if (mask & 0x01) != 0 && (mask & 0x02) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!("image opcode {op} cannot combine Bias (0x01) with Lod (0x02)"),
                        ));
                    }
                    if (mask & 0x01) != 0 && (mask & 0x04) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "image opcode {op} cannot combine Bias (0x01) with Grad (0x04)"
                            ),
                        ));
                    }
                    if (mask & 0x04) != 0 && (mask & 0x02) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!("image opcode {op} cannot combine Grad (0x04) with Lod (0x02)"),
                        ));
                    }
                    if (mask & 0x08) != 0 && (mask & 0x10) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "image opcode {op} cannot combine ConstOffset (0x08) with Offset (0x10)"
                            ),
                        ));
                    }
                    if (mask & 0x80) != 0 && (mask & 0x02) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "image opcode {op} cannot combine MinLod (0x80) with Lod (0x02)"
                            ),
                        ));
                    }
                    let mut cur = 5usize;
                    if (mask & 0x01) != 0 {
                        let Some(&id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image opcode {op} truncated image operands for mask 0x{mask:x} (missing Bias)"
                                ),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x01, id, None));
                        cur += 1;
                    }
                    if (mask & 0x02) != 0 {
                        let Some(&id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image opcode {op} truncated image operands for mask 0x{mask:x} (missing Lod)"
                                ),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x02, id, None));
                        cur += 1;
                    }
                    if (mask & 0x04) != 0 {
                        let (Some(&dx), Some(&dy)) = (ops.get(cur), ops.get(cur + 1)) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "image opcode {op} truncated image operands for mask 0x{mask:x} (Grad requires 2 operands)"
                                ),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x04, dx, Some(dy)));
                        cur += 2;
                    }
                    if (mask & 0x08) != 0 {
                        let Some(&co_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!("image opcode {op} missing ConstOffset operand"),
                            ));
                        };
                        pending_const_offset_checks.push((op, co_id));
                        cur += 1;
                    }
                    if (mask & 0x10) != 0 {
                        let Some(&off_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!("image opcode {op} missing Offset operand"),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x10, off_id, None));
                        cur += 1;
                    }
                    if (mask & 0x20) != 0 {
                        let Some(&cos_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!("image opcode {op} missing ConstOffsets operand"),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x20, cos_id, None));
                        cur += 1;
                    }
                    if (mask & 0x40) != 0 {
                        let Some(&samp_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!("image opcode {op} missing Sample operand"),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x40, samp_id, None));
                        cur += 1;
                    }
                    if (mask & 0x80) != 0 {
                        uses_min_lod = true;
                        let Some(&min_lod_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!("image opcode {op} missing MinLod operand"),
                            ));
                        };
                        pending_min_lod_checks.push((op, min_lod_id));
                    }
                }
            }
            OP_IMAGE_WRITE => {
                if ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageWrite requires at least 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_image_coord_checks.push(ImageCoordCheck {
                    op,
                    res_ty: None,
                    img_id: ops[0],
                    coord_id: ops[1],
                    dref_id: None,
                    comp_id: None,
                    is_sample: false,
                    is_proj: false,
                });
                if let Some(&mask) = ops.get(3) {
                    if (mask & 0x01) != 0 && (mask & 0x02) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            "OpImageWrite cannot combine Bias (0x01) with Lod (0x02)",
                        ));
                    }
                    if (mask & 0x01) != 0 && (mask & 0x04) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            "OpImageWrite cannot combine Bias (0x01) with Grad (0x04)",
                        ));
                    }
                    if (mask & 0x04) != 0 && (mask & 0x02) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            "OpImageWrite cannot combine Grad (0x04) with Lod (0x02)",
                        ));
                    }
                    if (mask & 0x08) != 0 && (mask & 0x10) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            "OpImageWrite cannot combine ConstOffset (0x08) with Offset (0x10)",
                        ));
                    }
                    if (mask & 0x80) != 0 && (mask & 0x02) != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            "OpImageWrite cannot combine MinLod (0x80) with Lod (0x02)",
                        ));
                    }
                    let mut cur = 4usize;
                    if (mask & 0x01) != 0 {
                        let Some(&id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpImageWrite truncated image operands for mask 0x{mask:x} (missing Bias)"
                                ),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x01, id, None));
                        cur += 1;
                    }
                    if (mask & 0x02) != 0 {
                        let Some(&id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpImageWrite truncated image operands for mask 0x{mask:x} (missing Lod)"
                                ),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x02, id, None));
                        cur += 1;
                    }
                    if (mask & 0x04) != 0 {
                        let (Some(&dx), Some(&dy)) = (ops.get(cur), ops.get(cur + 1)) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpImageWrite truncated image operands for mask 0x{mask:x} (Grad requires 2 operands)"
                                ),
                            ));
                        };
                        pending_img_op_checks.push((op, 0x04, dx, Some(dy)));
                        cur += 2;
                    }
                    if (mask & 0x08) != 0 {
                        let Some(&co_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                "OpImageWrite missing ConstOffset operand",
                            ));
                        };
                        pending_const_offset_checks.push((op, co_id));
                        cur += 1;
                    }
                    if (mask & 0x10) != 0 {
                        let Some(&off_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                "OpImageWrite missing Offset operand",
                            ));
                        };
                        pending_img_op_checks.push((op, 0x10, off_id, None));
                        cur += 1;
                    }
                    if (mask & 0x20) != 0 {
                        let Some(&cos_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                "OpImageWrite missing ConstOffsets operand",
                            ));
                        };
                        pending_img_op_checks.push((op, 0x20, cos_id, None));
                        cur += 1;
                    }
                    if (mask & 0x40) != 0 {
                        let Some(&samp_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                "OpImageWrite missing Sample operand",
                            ));
                        };
                        pending_img_op_checks.push((op, 0x40, samp_id, None));
                        cur += 1;
                    }
                    if (mask & 0x80) != 0 {
                        uses_min_lod = true;
                        let Some(&min_lod_id) = ops.get(cur) else {
                            return Err(AlError::parse(
                                "shader::spirv",
                                "OpImageWrite missing MinLod operand",
                            ));
                        };
                        pending_min_lod_checks.push((op, min_lod_id));
                    }
                }
            }
            OP_ATOMIC_LOAD | OP_ATOMIC_I_INCREMENT | OP_ATOMIC_I_DECREMENT => {
                if ops.len() != 5 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("atomic opcode {op} requires 5 operands (got {})", ops.len()),
                    ));
                }
                pending_atomic_checks.push(AtomicCheck {
                    op,
                    res_ty: Some(ops[0]),
                    ptr_id: ops[2],
                    scope_id: ops[3],
                    sem_id: ops[4],
                    unequal_sem_id: None,
                    val_id: None,
                    comp_id: None,
                });
            }
            OP_ATOMIC_STORE => {
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpAtomicStore requires 4 operands (got {})", ops.len()),
                    ));
                }
                pending_atomic_checks.push(AtomicCheck {
                    op,
                    res_ty: None,
                    ptr_id: ops[0],
                    scope_id: ops[1],
                    sem_id: ops[2],
                    unequal_sem_id: None,
                    val_id: Some(ops[3]),
                    comp_id: None,
                });
            }
            OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_I_ADD
            | OP_ATOMIC_I_SUB
            | OP_ATOMIC_S_MIN
            | OP_ATOMIC_U_MIN
            | OP_ATOMIC_S_MAX
            | OP_ATOMIC_U_MAX
            | OP_ATOMIC_AND
            | OP_ATOMIC_OR
            | OP_ATOMIC_XOR
            | OP_ATOMIC_F_ADD_EXT => {
                if ops.len() != 6 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("atomic opcode {op} requires 6 operands (got {})", ops.len()),
                    ));
                }
                pending_atomic_checks.push(AtomicCheck {
                    op,
                    res_ty: Some(ops[0]),
                    ptr_id: ops[2],
                    scope_id: ops[3],
                    sem_id: ops[4],
                    unequal_sem_id: None,
                    val_id: Some(ops[5]),
                    comp_id: None,
                });
            }
            OP_ATOMIC_COMPARE_EXCHANGE => {
                if ops.len() != 8 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpAtomicCompareExchange requires 8 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_atomic_checks.push(AtomicCheck {
                    op,
                    res_ty: Some(ops[0]),
                    ptr_id: ops[2],
                    scope_id: ops[3],
                    sem_id: ops[4],
                    unequal_sem_id: Some(ops[5]),
                    val_id: Some(ops[6]),
                    comp_id: Some(ops[7]),
                });
            }
            OP_SELECTION_MERGE => {
                if !in_block || ops.len() != 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "malformed OpSelectionMerge outside block or wrong operand count (expected 2)",
                    ));
                }
                if cur_block_label == Some(ops[0]) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpSelectionMerge merge target %{0} must be distinct from header block %{0}",
                            ops[0]
                        ),
                    ));
                }
                if !fn_merge_targets.insert(ops[0]) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpSelectionMerge merge target %{} is already targeted by another merge header in the same function",
                            ops[0]
                        ),
                    ));
                }
                fn_label_refs.push(("OpSelectionMerge", ops[0]));
                selection_merge_count += 1;
                pending_merge = Some(PendingMerge::Selection);
            }
            OP_LOOP_MERGE => {
                if !in_block || ops.len() < 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "malformed OpLoopMerge outside block or missing merge/continue targets",
                    ));
                }
                if ops[0] == ops[1] {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpLoopMerge merge target %{0} and continue target %{1} must be distinct OpLabel IDs",
                            ops[0], ops[1]
                        ),
                    ));
                }
                if cur_block_label == Some(ops[0]) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpLoopMerge merge target %{0} must be distinct from header block %{0}",
                            ops[0]
                        ),
                    ));
                }
                if !fn_merge_targets.insert(ops[0]) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpLoopMerge merge target %{} is already targeted by another merge header in the same function",
                            ops[0]
                        ),
                    ));
                }
                fn_label_refs.push(("OpLoopMerge", ops[0]));
                fn_label_refs.push(("OpLoopMerge continue", ops[1]));
                loop_merge_count += 1;
                pending_merge = Some(PendingMerge::Loop);
            }
            _ => {}
        }

        // Track all declared type IDs (excluding OpTypeForwardPointer, which
        // only forward-declares a pointer ID defined later by OpTypePointer).
        if matches!(
            op,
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
                | OP_TYPE_OPAQUE
                | OP_TYPE_POINTER
                | OP_TYPE_FUNCTION
                | OP_TYPE_EVENT
                | OP_TYPE_DEVICE_EVENT
                | OP_TYPE_RESERVE_ID
                | OP_TYPE_QUEUE
                | OP_TYPE_PIPE
                | OP_TYPE_RAY_QUERY_KHR
                | OP_TYPE_ACCELERATION_STRUCTURE_KHR
        ) {
            if let Some(&tid) = ops.first() {
                declared_type_ids.insert(tid);
            }
        }

        // Check result ID uniqueness & bound for ops with result IDs.
        let result_id = match op {
            OP_EXT_INST_IMPORT
            | OP_TYPE_VOID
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
            | OP_DECORATION_GROUP
            | OP_LABEL => ops.first().copied(),
            OP_UNDEF
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_NULL
            | OP_SPEC_CONSTANT
            | 48 // OpSpecConstantTrue
            | 49 // OpSpecConstantFalse
            | 51 // OpSpecConstantComposite
            | 52 // OpSpecConstantOp
            | OP_FUNCTION
            | OP_VARIABLE
            | 60 // OpImageTexelPointer
            | OP_ARRAY_LENGTH
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_FUNCTION_PARAMETER
            | OP_FUNCTION_CALL
            | OP_VECTOR_EXTRACT_DYNAMIC
            | OP_VECTOR_INSERT_DYNAMIC
            | OP_VECTOR_SHUFFLE
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_COPY_OBJECT
            | OP_TRANSPOSE
            | OP_SAMPLED_IMAGE
            | OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_FETCH
            | OP_IMAGE_SPARSE_GATHER
            | OP_IMAGE_SPARSE_DREF_GATHER
            | OP_IMAGE_SPARSE_TEXELS_RESIDENT
            | OP_IMAGE_SPARSE_READ
            | OP_IS_HELPER_INVOCATION_EXT
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER
            | OP_IMAGE_FETCH
            | OP_IMAGE_READ
            | OP_IMAGE
            | 103 // OpImageQuerySizeLod
            | 104 // OpImageQuerySize
            | 105 // OpImageQueryLod
            | 106 // OpImageQueryLevels
            | 107 // OpImageQuerySamples
            | OP_CONVERT_F_TO_U
            | 110 // OpConvertFToS
            | 111 // OpConvertSToF
            | OP_CONVERT_U_TO_F
            | OP_U_CONVERT
            | OP_S_CONVERT
            | OP_F_CONVERT
            | 67 // OpPtrAccessChain
            | 70 // OpInBoundsPtrAccessChain
            | 117 // OpConvertPtrToU
            | 120 // OpConvertUToPtr
            | OP_BITCAST
            | 126 // OpSNegate
            | 127 // OpFNegate
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | 134 // OpUDiv
            | 135 // OpSDiv
            | OP_F_DIV
            | 137 // OpUMod
            | 138 // OpSRem
            | 139 // OpSMod
            | 140 // OpFRem
            | 141 // OpFMod
            | OP_VECTOR_TIMES_SCALAR
            | OP_MATRIX_TIMES_SCALAR
            | OP_VECTOR_TIMES_MATRIX
            | OP_MATRIX_TIMES_VECTOR
            | OP_MATRIX_TIMES_MATRIX
            | OP_OUTER_PRODUCT
            | OP_DOT
            | 149 // OpIAddCarry
            | 150 // OpISubBorrow
            | 151 // OpUMulExtended
            | 152 // OpSMulExtended
            | 154 // OpAny
            | 155 // OpAll
            | 156 // OpIsNan
            | 157 // OpIsInf
            | 164 // OpLogicalEqual
            | 165 // OpLogicalNotEqual
            | 166 // OpLogicalOr
            | 167 // OpLogicalAnd
            | 168 // OpLogicalNot
            | OP_SELECT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_GREATER_THAN
            | OP_S_GREATER_THAN
            | OP_U_GREATER_THAN_EQUAL
            | OP_S_GREATER_THAN_EQUAL
            | OP_U_LESS_THAN
            | OP_S_LESS_THAN
            | OP_U_LESS_THAN_EQUAL
            | OP_S_LESS_THAN_EQUAL
            | OP_F_ORD_EQUAL
            | 181 // OpFUnordEqual
            | 182 // OpFOrdNotEqual
            | 183 // OpFUnordNotEqual
            | OP_F_ORD_LESS_THAN
            | 185 // OpFUnordLessThan
            | OP_F_ORD_GREATER_THAN
            | 187 // OpFUnordGreaterThan
            | OP_F_ORD_LESS_THAN_EQUAL
            | 189 // OpFUnordLessThanEqual
            | OP_F_ORD_GREATER_THAN_EQUAL
            | 191 // OpFUnordGreaterThanEqual
            | OP_SHIFT_LEFT_LOGICAL
            | OP_SHIFT_RIGHT_LOGICAL
            | 195 // OpShiftRightArithmetic
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_NOT
            | OP_BIT_FIELD_INSERT
            | OP_BIT_FIELD_S_EXTRACT
            | OP_BIT_FIELD_U_EXTRACT
            | 204 // OpBitReverse
            | 205 // OpBitCount
            | 207 // OpDPdx
            | 208 // OpDPdy
            | 209 // OpFwidth
            | 210 // OpDPdxFine
            | 211 // OpDPdyFine
            | 212 // OpFwidthFine
            | 213 // OpDPdxCoarse
            | 214 // OpDPdyCoarse
            | 215 // OpFwidthCoarse
            | OP_ATOMIC_LOAD
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE
            | OP_ATOMIC_I_INCREMENT
            | OP_ATOMIC_I_DECREMENT
            | OP_ATOMIC_I_ADD
            | OP_ATOMIC_I_SUB
            | OP_ATOMIC_S_MIN
            | OP_ATOMIC_U_MIN
            | OP_ATOMIC_S_MAX
            | OP_ATOMIC_U_MAX
            | OP_ATOMIC_AND
            | OP_ATOMIC_OR
            | OP_ATOMIC_XOR
            | OP_ATOMIC_F_ADD_EXT
            | OP_PHI
            | OP_EXT_INST
            | OP_GROUP_NON_UNIFORM_ELECT
            | OP_GROUP_NON_UNIFORM_ALL
            | OP_GROUP_NON_UNIFORM_ANY
            | OP_GROUP_NON_UNIFORM_ALL_EQUAL
            | OP_GROUP_NON_UNIFORM_BROADCAST
            | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT
            | OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
            | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
            | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
            | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB
            | OP_GROUP_NON_UNIFORM_SHUFFLE
            | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
            | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
            | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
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
            | OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR
            | OP_REPORT_INTERSECTION_KHR => ops.get(1).copied(),
            _ => None,
        };
        if let Some(id) = result_id {
            if id == 0 || id >= bound {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("SPIR-V result ID {id} out of [1, {bound})"),
                ));
            }
            if !defined_ids.insert(id) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("duplicate SPIR-V result ID {id}"),
                ));
            }
            if ops.len() >= 2 && ops[1] == id {
                id_types.insert(id, ops[0]);
            }
            if in_function && op != OP_FUNCTION {
                if let Some(fid) = cur_fn_id {
                    id_owner_fn.insert(id, fid);
                }
            }
            if in_block && op != OP_LABEL {
                cur_block_defs.insert(id, instruction_count);
            }
        }

        if in_function {
            let fn_id_opt = cur_fn_id;
            let mut record_fn_use = |use_op: u16, oid: u32| {
                if let Some(fid) = fn_id_opt {
                    pending_fn_operand_uses.push((fid, use_op, oid));
                }
            };
            match op {
                OP_VARIABLE => {
                    if let Some(&init_id) = ops.get(3) {
                        record_fn_use(op, init_id);
                    }
                }
                // Result-type + value operands for common value instructions inside functions.
                60 // OpImageTexelPointer
                | OP_VECTOR_INSERT_DYNAMIC
                | OP_BIT_FIELD_S_EXTRACT
                | OP_BIT_FIELD_U_EXTRACT
                | OP_BIT_FIELD_INSERT
                | OP_SELECT
                | OP_GROUP_NON_UNIFORM_SHUFFLE
                | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                | OP_GROUP_NON_UNIFORM_QUAD_SWAP
                | OP_ATOMIC_LOAD
                | OP_ATOMIC_EXCHANGE
                | OP_ATOMIC_COMPARE_EXCHANGE
                | OP_ATOMIC_I_INCREMENT
                | OP_ATOMIC_I_DECREMENT
                | OP_ATOMIC_I_ADD
                | OP_ATOMIC_I_SUB
                | OP_ATOMIC_S_MIN
                | OP_ATOMIC_U_MIN
                | OP_ATOMIC_S_MAX
                | OP_ATOMIC_U_MAX
                | OP_ATOMIC_AND
                | OP_ATOMIC_OR
                | OP_ATOMIC_XOR
                | OP_ATOMIC_F_ADD_EXT
                => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    for &oid in ops.iter().skip(2) {
                        pending_defined_id_refs.push(("operand", oid));
                        record_fn_use(op, oid);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, oid));
                        }
                    }
                }
                OP_ACCESS_CHAIN
                | OP_IN_BOUNDS_ACCESS_CHAIN
                | OP_COMPOSITE_CONSTRUCT
                | OP_COPY_OBJECT
                | OP_VECTOR_EXTRACT_DYNAMIC
                | OP_TRANSPOSE
                | OP_CONVERT_F_TO_U
                | 110 // OpConvertFToS
                | 111 // OpConvertSToF
                | OP_CONVERT_U_TO_F
                | OP_U_CONVERT
                | OP_S_CONVERT
                | OP_F_CONVERT
                | 67 // OpPtrAccessChain
                | 70 // OpInBoundsPtrAccessChain
                | 117 // OpConvertPtrToU
                | 120 // OpConvertUToPtr
                | OP_BITCAST
                | 126 // OpSNegate
                | 127 // OpFNegate
                | OP_I_ADD
                | OP_F_ADD
                | OP_I_SUB
                | OP_F_SUB
                | OP_I_MUL
                | OP_F_MUL
                | 134 // OpUDiv
                | 135 // OpSDiv
                | OP_F_DIV
                | 137 // OpUMod
                | 138 // OpSRem
                | 139 // OpSMod
                | 140 // OpFRem
                | 141 // OpFMod
                | OP_VECTOR_TIMES_SCALAR
                | OP_MATRIX_TIMES_SCALAR
                | OP_VECTOR_TIMES_MATRIX
                | OP_MATRIX_TIMES_VECTOR
                | OP_MATRIX_TIMES_MATRIX
                | OP_OUTER_PRODUCT
                | OP_DOT
                | 149 // OpIAddCarry
                | 150 // OpISubBorrow
                | 151 // OpUMulExtended
                | 152 // OpSMulExtended
                | 154 // OpAny
                | 155 // OpAll
                | 156 // OpIsNan
                | 157 // OpIsInf
                | 164 // OpLogicalEqual
                | 165 // OpLogicalNotEqual
                | 166 // OpLogicalOr
                | 167 // OpLogicalAnd
                | 168 // OpLogicalNot
                | OP_I_EQUAL
                | OP_I_NOT_EQUAL
                | OP_U_GREATER_THAN
                | OP_S_GREATER_THAN
                | OP_U_GREATER_THAN_EQUAL
                | OP_S_GREATER_THAN_EQUAL
                | OP_U_LESS_THAN
                | OP_S_LESS_THAN
                | OP_U_LESS_THAN_EQUAL
                | OP_S_LESS_THAN_EQUAL
                | OP_F_ORD_EQUAL
                | 181 // OpFUnordEqual
                | 182 // OpFOrdNotEqual
                | 183 // OpFUnordNotEqual
                | OP_F_ORD_LESS_THAN
                | 185 // OpFUnordLessThan
                | OP_F_ORD_GREATER_THAN
                | 187 // OpFUnordGreaterThan
                | OP_F_ORD_LESS_THAN_EQUAL
                | 189 // OpFUnordLessThanEqual
                | OP_F_ORD_GREATER_THAN_EQUAL
                | 191 // OpFUnordGreaterThanEqual
                | OP_SHIFT_LEFT_LOGICAL
                | OP_SHIFT_RIGHT_LOGICAL
                | 195 // OpShiftRightArithmetic
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_BITWISE_AND
                | OP_NOT
                | 204 // OpBitReverse
                | 205 // OpBitCount
                | OP_DPDX
                | OP_DPDY
                | OP_FWIDTH
                | OP_DPDX_FINE
                | OP_DPDY_FINE
                | OP_FWIDTH_FINE
                | OP_DPDX_COARSE
                | OP_DPDY_COARSE
                | OP_FWIDTH_COARSE
                | OP_GROUP_NON_UNIFORM_ELECT
                | OP_GROUP_NON_UNIFORM_ALL
                | OP_GROUP_NON_UNIFORM_ANY
                | OP_GROUP_NON_UNIFORM_ALL_EQUAL
                | OP_GROUP_NON_UNIFORM_BROADCAST
                | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                | OP_GROUP_NON_UNIFORM_BALLOT
                | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT
                | OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
                | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
                | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
                | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB
                => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    for (i, &oid) in ops.iter().enumerate().skip(2) {
                        if op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT && i == 3 {
                            // GroupOperation literal operand at index 3.
                            continue;
                        }
                        pending_defined_id_refs.push(("operand", oid));
                        record_fn_use(op, oid);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, oid));
                        }
                    }
                }
                OP_COMPOSITE_EXTRACT | OP_ARRAY_LENGTH => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    if let Some(&base_id) = ops.get(2) {
                        pending_defined_id_refs.push(("operand", base_id));
                        record_fn_use(op, base_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, base_id));
                        }
                    }
                }
                OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    if let Some(&id0) = ops.get(2) {
                        pending_defined_id_refs.push(("operand", id0));
                        record_fn_use(op, id0);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, id0));
                        }
                    }
                    if let Some(&id1) = ops.get(3) {
                        pending_defined_id_refs.push(("operand", id1));
                        record_fn_use(op, id1);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, id1));
                        }
                    }
                }
                OP_GROUP_NON_UNIFORM_I_ADD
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
                | OP_GROUP_NON_UNIFORM_BITWISE_XOR => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    if let Some(&scope_id) = ops.get(2) {
                        pending_defined_id_refs.push(("operand", scope_id));
                        record_fn_use(op, scope_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, scope_id));
                        }
                    }
                    // ops[3] is GroupOperation literal.
                    if let Some(&val_id) = ops.get(4) {
                        pending_defined_id_refs.push(("operand", val_id));
                        record_fn_use(op, val_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, val_id));
                        }
                    }
                    if let Some(&cluster_id) = ops.get(5) {
                        pending_defined_id_refs.push(("operand", cluster_id));
                        record_fn_use(op, cluster_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, cluster_id));
                        }
                    }
                }
                OP_EXT_INST => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    if let Some(&set_id) = ops.get(2) {
                        pending_defined_id_refs.push(("operand", set_id));
                        if glsl_ext_ids.contains(&set_id) {
                            for &arg_id in ops.iter().skip(4) {
                                pending_defined_id_refs.push(("operand", arg_id));
                                record_fn_use(op, arg_id);
                                if in_block {
                                    cur_block_uses.push((op, instruction_count, arg_id));
                                }
                            }
                        }
                    }
                }
                OP_LOAD => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    if let Some(&ptr_id) = ops.get(2) {
                        pending_defined_id_refs.push(("operand", ptr_id));
                        record_fn_use(op, ptr_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, ptr_id));
                        }
                    }
                }
                OP_STORE | OP_COPY_MEMORY => {
                    if let Some(&ptr_id) = ops.first() {
                        pending_defined_id_refs.push(("operand", ptr_id));
                        record_fn_use(op, ptr_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, ptr_id));
                        }
                    }
                    if let Some(&val_id) = ops.get(1) {
                        pending_defined_id_refs.push(("operand", val_id));
                        record_fn_use(op, val_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, val_id));
                        }
                    }
                }
                OP_ATOMIC_STORE
                | OP_CONTROL_BARRIER
                | OP_MEMORY_BARRIER
                | OP_TRACE_RAY_KHR
                | OP_RAY_QUERY_INITIALIZE_KHR
                | OP_RAY_QUERY_TERMINATE_KHR
                | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR
                | OP_EMIT_MESH_TASKS_EXT
                | OP_SET_MESH_OUTPUTS_EXT => {
                    for &oid in ops {
                        pending_defined_id_refs.push(("operand", oid));
                        record_fn_use(op, oid);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, oid));
                        }
                    }
                }
                OP_RAY_QUERY_PROCEED_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_T_KHR
                | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    for &oid in ops.iter().skip(2) {
                        pending_defined_id_refs.push(("operand", oid));
                        record_fn_use(op, oid);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, oid));
                        }
                    }
                }
                OP_PHI => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    let mut i = 2;
                    while i + 1 < ops.len() {
                        pending_defined_id_refs.push(("operand", ops[i]));
                        record_fn_use(op, ops[i]);
                        record_fn_use(op, ops[i + 1]);
                        i += 2;
                    }
                }
                OP_FUNCTION_CALL => {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    for &oid in ops.iter().skip(2) {
                        pending_defined_id_refs.push(("operand", oid));
                        record_fn_use(op, oid);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, oid));
                        }
                    }
                }
                OP_BRANCH_CONDITIONAL => {
                    if let Some(&cond_id) = ops.first() {
                        pending_defined_id_refs.push(("operand", cond_id));
                        record_fn_use(op, cond_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, cond_id));
                        }
                    }
                }
                OP_SWITCH => {
                    if let Some(&sel_id) = ops.first() {
                        pending_defined_id_refs.push(("operand", sel_id));
                        record_fn_use(op, sel_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, sel_id));
                        }
                    }
                }
                OP_RETURN_VALUE => {
                    if let Some(&val_id) = ops.first() {
                        pending_defined_id_refs.push(("operand", val_id));
                        record_fn_use(op, val_id);
                        if in_block {
                            cur_block_uses.push((op, instruction_count, val_id));
                        }
                    }
                }
                OP_SAMPLED_IMAGE
                | OP_IMAGE
                | OP_IMAGE_QUERY_SIZE_LOD
                | OP_IMAGE_QUERY_SIZE
                | OP_IMAGE_QUERY_LOD
                | OP_IMAGE_QUERY_LEVELS
                | OP_IMAGE_QUERY_SAMPLES
                    if in_block =>
                {
                    if let Some(&ty_id) = ops.first() {
                        pending_defined_id_refs.push(("result type", ty_id));
                    }
                    for &oid in ops.iter().skip(2) {
                        pending_defined_id_refs.push(("operand", oid));
                        record_fn_use(op, oid);
                        cur_block_uses.push((op, instruction_count, oid));
                    }
                }
                OP_IMAGE_SAMPLE_IMPLICIT_LOD
                | OP_IMAGE_SAMPLE_EXPLICIT_LOD
                | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
                | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
                | OP_IMAGE_FETCH
                | OP_IMAGE_READ
                | OP_IMAGE_GATHER
                | OP_IMAGE_DREF_GATHER
                    if in_block =>
                {
                    if let Some(&img_id) = ops.get(2) {
                        record_fn_use(op, img_id);
                        cur_block_uses.push((op, instruction_count, img_id));
                    }
                    if let Some(&coord_id) = ops.get(3) {
                        record_fn_use(op, coord_id);
                        cur_block_uses.push((op, instruction_count, coord_id));
                    }
                    if matches!(op, OP_IMAGE_GATHER | OP_IMAGE_DREF_GATHER) {
                        if let Some(&comp_or_dref) = ops.get(4) {
                            record_fn_use(op, comp_or_dref);
                            cur_block_uses.push((op, instruction_count, comp_or_dref));
                        }
                    }
                }
                OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
                    if in_block =>
                {
                    for &oid in ops.iter().skip(2).take(3) {
                        record_fn_use(op, oid);
                        cur_block_uses.push((op, instruction_count, oid));
                    }
                }
                OP_IMAGE_WRITE if in_block => {
                    for &oid in ops.iter().take(3) {
                        record_fn_use(op, oid);
                        cur_block_uses.push((op, instruction_count, oid));
                    }
                }
                _ => {}
            }
        }

        match op {
            OP_IMAGE => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpImage requires exactly 3 operands (got {})", ops.len()),
                    ));
                }
                pending_op_image_checks.push((ops[0], ops[1], ops[2]));
            }
            OP_IMAGE_QUERY_SIZE_LOD => {
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageQuerySizeLod requires exactly 4 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_image_query_checks.push((op, ops[0], ops[1], ops[2], Some(ops[3])));
            }
            OP_IMAGE_QUERY_SIZE | OP_IMAGE_QUERY_LEVELS | OP_IMAGE_QUERY_SAMPLES => {
                if ops.len() != 3 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "image query opcode {op} requires exactly 3 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                pending_image_query_checks.push((op, ops[0], ops[1], ops[2], None));
            }
            OP_FUNCTION => {
                if in_function {
                    return Err(AlError::parse("shader::spirv", "nested OpFunction"));
                }
                if ops.len() != 4 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpFunction requires exactly 4 operands (got {})", ops.len()),
                    ));
                }
                cur_fn_ret_ty = Some(ops[0]);
                cur_fn_id = Some(ops[1]);
                cur_fn_ty_id = Some(ops[3]);
                cur_fn_params.clear();
                cur_fn_params_checked = false;
                pending_fn_sig_checks.push((ops[1], ops[0], ops[3]));
                declared_functions.insert(ops[1], (ops[0], ops[3]));
                in_function = true;
                saw_block_in_fn = false;
                fn_block_index = 0;
                fn_entry_saw_non_var = false;
                block_saw_non_phi = false;
                cur_block_defs.clear();
                cur_block_uses.clear();
                cur_block_label = None;
                fn_labels.clear();
                fn_merge_targets.clear();
                fn_label_refs.clear();
                fn_switch_tails.clear();
                fn_cfg_preds.clear();
                fn_phi_preds.clear();
            }
            OP_FUNCTION_PARAMETER => {
                if !in_function || saw_block_in_fn {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "OpFunctionParameter must appear inside OpFunction before any OpLabel",
                    ));
                }
                if ops.len() != 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpFunctionParameter requires exactly 2 operands (got {})",
                            ops.len()
                        ),
                    ));
                }
                cur_fn_params.push((ops[0], ops[1]));
            }
            OP_LABEL => {
                if !in_function {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "OpLabel outside OpFunction",
                    ));
                }
                if in_block {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "unterminated block before OpLabel",
                    ));
                }
                if !cur_fn_params_checked {
                    if let (Some(fid), Some(ftid)) = (cur_fn_id, cur_fn_ty_id) {
                        pending_fn_param_checks.push(FnParamCheck {
                            fn_id: fid,
                            fn_ty_id: ftid,
                            params: std::mem::take(&mut cur_fn_params),
                        });
                    }
                    cur_fn_params_checked = true;
                }
                if ops.len() != 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpLabel requires exactly 1 operand (got {})", ops.len()),
                    ));
                }
                let lbl = ops[0];
                if lbl == 0 || lbl >= bound {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpLabel result ID {lbl} out of bounds (bound={bound})"),
                    ));
                }
                fn_labels.insert(lbl);
                cur_block_label = Some(lbl);
                in_block = true;
                saw_block_in_fn = true;
                fn_block_index += 1;
                block_saw_non_phi = false;
                cur_block_defs.clear();
                cur_block_uses.clear();
                if fn_block_index == 1 {
                    fn_entry_saw_non_var = false;
                }
            }
            OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_TERMINATE_INVOCATION
            | OP_UNREACHABLE
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_IGNORE_INTERSECTION_KHR
            | OP_TERMINATE_RAY_KHR
            | OP_EMIT_MESH_TASKS_EXT => {
                if !in_block {
                    return Err(AlError::parse("shader::spirv", "terminator outside block"));
                }
                match op {
                    OP_KILL => {
                        if !ops.is_empty() {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!("OpKill takes 0 operands (got {})", ops.len()),
                            ));
                        }
                        kill_or_term_sites.push((op, cur_fn_id));
                    }
                    OP_TERMINATE_INVOCATION => {
                        if !ops.is_empty() {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpTerminateInvocation/OpUnreachable take 0 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        kill_or_term_sites.push((op, cur_fn_id));
                    }
                    OP_UNREACHABLE => {
                        if !ops.is_empty() {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpTerminateInvocation/OpUnreachable take 0 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                    }
                    OP_BRANCH => {
                        if ops.len() != 1 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpBranch requires 1 target label operand (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        fn_label_refs.push(("OpBranch", ops[0]));
                        if let Some(src_blk) = cur_block_label {
                            fn_cfg_preds.entry(ops[0]).or_default().insert(src_blk);
                        }
                    }
                    OP_BRANCH_CONDITIONAL => {
                        if ops.len() != 3 && ops.len() != 5 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpBranchConditional requires 3 or 5 operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        pending_branch_cond_checks.push(ops[0]);
                        fn_label_refs.push(("OpBranchConditional true", ops[1]));
                        fn_label_refs.push(("OpBranchConditional false", ops[2]));
                        if let Some(src_blk) = cur_block_label {
                            fn_cfg_preds.entry(ops[1]).or_default().insert(src_blk);
                            fn_cfg_preds.entry(ops[2]).or_default().insert(src_blk);
                        }
                    }
                    OP_SWITCH => {
                        if ops.len() < 2 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpSwitch requires selector and default label operands (got {})",
                                    ops.len()
                                ),
                            ));
                        }
                        pending_switch_checks.push(ops[0]);
                        fn_label_refs.push(("OpSwitch default", ops[1]));
                        if let Some(src_blk) = cur_block_label {
                            fn_cfg_preds.entry(ops[1]).or_default().insert(src_blk);
                        }
                        if ops.len() > 2 {
                            fn_switch_tails.push((cur_block_label, ops[0], ops[2..].to_vec()));
                        }
                    }
                    OP_RETURN => {
                        if !ops.is_empty() {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!("OpReturn takes 0 operands (got {})", ops.len()),
                            ));
                        }
                        pending_return_checks.push((cur_fn_ret_ty, None));
                    }
                    OP_RETURN_VALUE => {
                        if ops.len() != 1 {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!("OpReturnValue requires 1 operand (got {})", ops.len()),
                            ));
                        }
                        pending_return_checks.push((cur_fn_ret_ty, Some(ops[0])));
                    }
                    _ => {}
                }
                for (use_op, use_idx, op_id) in cur_block_uses.drain(..) {
                    if let Some(&def_idx) = cur_block_defs.get(&op_id) {
                        if def_idx >= use_idx {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "same-block SSA use-before-def: opcode {use_op} at instruction {use_idx} uses %{op_id} defined later in the same block at instruction {def_idx}"
                                ),
                            ));
                        }
                    }
                }
                cur_block_defs.clear();
                cur_block_label = None;
                in_block = false;
            }
            OP_FUNCTION_END => {
                if !in_function || in_block {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "unterminated block at OpFunctionEnd",
                    ));
                }
                if !cur_fn_params_checked {
                    if let (Some(fid), Some(ftid)) = (cur_fn_id, cur_fn_ty_id) {
                        pending_fn_param_checks.push(FnParamCheck {
                            fn_id: fid,
                            fn_ty_id: ftid,
                            params: std::mem::take(&mut cur_fn_params),
                        });
                    }
                }
                for (src_blk_opt, sel_id, tail) in fn_switch_tails.drain(..) {
                    let Some(&sel_ty) = id_types.get(&sel_id) else {
                        continue;
                    };
                    let Some(&width) = int_types.get(&sel_ty) else {
                        continue;
                    };
                    let lit_words = if width > 32 { 2usize } else { 1usize };
                    let pair_words = lit_words + 1;
                    if tail.len() % pair_words != 0 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpSwitch selector %{sel_id} ({width}-bit) has malformed literal/label tail length {} (expected multiple of {pair_words})",
                                tail.len()
                            ),
                        ));
                    }
                    let width_mask: u64 = if width >= 64 {
                        u64::MAX
                    } else if width == 0 {
                        0
                    } else {
                        (1u64 << width) - 1
                    };
                    let mut seen_literals: BTreeSet<u64> = BTreeSet::new();
                    let mut i = 0usize;
                    while i + pair_words <= tail.len() {
                        let raw_lit = if lit_words == 2 {
                            u64::from(tail[i]) | (u64::from(tail[i + 1]) << 32)
                        } else {
                            u64::from(tail[i])
                        };
                        let lit = raw_lit & width_mask;
                        if !seen_literals.insert(lit) {
                            return Err(AlError::parse(
                                "shader::spirv",
                                format!(
                                    "OpSwitch selector %{sel_id} ({width}-bit) has duplicate case literal {lit}"
                                ),
                            ));
                        }
                        let case_lbl = tail[i + lit_words];
                        fn_label_refs.push(("OpSwitch case", case_lbl));
                        if let Some(src_blk) = src_blk_opt {
                            fn_cfg_preds.entry(case_lbl).or_default().insert(src_blk);
                        }
                        i += pair_words;
                    }
                }
                for (kind, target) in fn_label_refs.drain(..) {
                    if target == 0 || target >= bound || !fn_labels.contains(&target) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "{kind} references undefined label ID {target} (bound={bound})"
                            ),
                        ));
                    }
                }
                for (phi_blk, res_id, incoming_blk) in fn_phi_preds.drain(..) {
                    let is_pred = fn_cfg_preds
                        .get(&phi_blk)
                        .is_some_and(|preds| preds.contains(&incoming_blk));
                    if !is_pred {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpPhi %{res_id} in block %{phi_blk} references non-predecessor label %{incoming_blk}"
                            ),
                        ));
                    }
                }
                fn_cfg_preds.clear();
                cur_fn_ret_ty = None;
                cur_fn_id = None;
                cur_fn_ty_id = None;
                cur_fn_params.clear();
                cur_fn_params_checked = false;
                cur_block_label = None;
                in_function = false;
                saw_block_in_fn = false;
                fn_block_index = 0;
                fn_entry_saw_non_var = false;
                block_saw_non_phi = false;
                cur_block_defs.clear();
                cur_block_uses.clear();
                fn_merge_targets.clear();
            }
            _ => {}
        }

        idx += wc;
    }

    if in_function || in_block {
        return Err(AlError::parse(
            "shader::spirv",
            "unclosed OpFunction/OpLabel",
        ));
    }
    if memory_model_count == 0 {
        return Err(AlError::parse(
            "shader::spirv",
            "SPIR-V module is missing required OpMemoryModel instruction",
        ));
    }
    if !has_entry_point {
        return Err(AlError::parse(
            "shader::spirv",
            "SPIR-V module must contain at least one OpEntryPoint instruction",
        ));
    }
    if !has_shader_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "missing OpCapability Shader",
        ));
    }
    let has_16bit_storage_cap = has_ssbo_16bit_cap
        || has_ubo_ssbo_16bit_cap
        || has_push_const_16bit_cap
        || has_io_16bit_cap;
    let has_8bit_storage_cap =
        has_ssbo_8bit_cap || has_ubo_ssbo_8bit_cap || has_push_const_8bit_cap;
    if has_f16_type && !(has_float16_cap || has_16bit_storage_cap) {
        return Err(AlError::parse(
            "shader::spirv",
            "OpTypeFloat 16 requires OpCapability Float16, StorageBuffer16BitAccess, UniformAndStorageBuffer16BitAccess, StoragePushConstant16, or StorageInputOutput16",
        ));
    }
    if has_f16_type
        && !has_float16_cap
        && f16_non_storage_use_types
            .iter()
            .any(|ty| float_types.get(ty).copied() == Some(16))
    {
        return Err(AlError::parse(
            "shader::spirv",
            "16-bit float constants require OpCapability Float16",
        ));
    }
    if has_f64_type && !has_float64_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "OpTypeFloat 64 requires OpCapability Float64",
        ));
    }
    if has_i16_type && !(has_int16_cap || has_16bit_storage_cap) {
        return Err(AlError::parse(
            "shader::spirv",
            "OpTypeInt 16 requires OpCapability Int16, StorageBuffer16BitAccess, UniformAndStorageBuffer16BitAccess, StoragePushConstant16, or StorageInputOutput16",
        ));
    }
    if has_i16_type
        && !has_int16_cap
        && f16_non_storage_use_types
            .iter()
            .any(|ty| int_types.get(ty).copied() == Some(16))
    {
        return Err(AlError::parse(
            "shader::spirv",
            "16-bit integer constants require OpCapability Int16",
        ));
    }
    if has_i8_type && !(has_int8_cap || has_8bit_storage_cap) {
        return Err(AlError::parse(
            "shader::spirv",
            "OpTypeInt 8 requires OpCapability Int8, StorageBuffer8BitAccess, UniformAndStorageBuffer8BitAccess, or StoragePushConstant8",
        ));
    }
    if has_i8_type
        && !has_int8_cap
        && f16_non_storage_use_types
            .iter()
            .any(|ty| int_types.get(ty).copied() == Some(8))
    {
        return Err(AlError::parse(
            "shader::spirv",
            "8-bit integer constants require OpCapability Int8",
        ));
    }
    if has_i64_type && !has_int64_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "OpTypeInt 64 requires OpCapability Int64",
        ));
    }
    if (has_ssbo_16bit_cap || has_ubo_ssbo_16bit_cap)
        && version < 0x0001_0300
        && !has_16bit_storage_ext
    {
        return Err(AlError::parse(
            "shader::spirv",
            "16-bit storage capabilities require SPV_KHR_16bit_storage in SPIR-V < 1.3",
        ));
    }
    // Check 16-bit storage access requirements on Uniform and StorageBuffer variables.
    fn type_contains_16bit(
        ty: u32,
        float_types: &BTreeMap<u32, u32>,
        int_types: &BTreeMap<u32, u32>,
        vec_types: &BTreeMap<u32, (u32, u32)>,
        array_elem_types: &BTreeMap<u32, u32>,
        struct_member_types: &BTreeMap<u32, Vec<u32>>,
        depth: u32,
    ) -> bool {
        if depth > 16 {
            return false;
        }
        if float_types.get(&ty).copied() == Some(16) || int_types.get(&ty).copied() == Some(16) {
            return true;
        }
        if let Some(&(elem, _)) = vec_types.get(&ty) {
            return type_contains_16bit(
                elem,
                float_types,
                int_types,
                vec_types,
                array_elem_types,
                struct_member_types,
                depth + 1,
            );
        }
        if let Some(&elem) = array_elem_types.get(&ty) {
            return type_contains_16bit(
                elem,
                float_types,
                int_types,
                vec_types,
                array_elem_types,
                struct_member_types,
                depth + 1,
            );
        }
        if let Some(members) = struct_member_types.get(&ty) {
            return members.iter().any(|&m| {
                type_contains_16bit(
                    m,
                    float_types,
                    int_types,
                    vec_types,
                    array_elem_types,
                    struct_member_types,
                    depth + 1,
                )
            });
        }
        false
    }
    for (ptr_ty, sc) in buffer_var_types {
        if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
            if type_contains_16bit(
                pointee,
                &float_types,
                &int_types,
                &vec_types,
                &array_elem_types,
                &struct_member_types,
                0,
            ) {
                if sc == SC_UNIFORM && !has_ubo_ssbo_16bit_cap {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "16-bit Uniform buffer access requires OpCapability UniformAndStorageBuffer16BitAccess",
                    ));
                }
                if sc == SC_STORAGE_BUFFER && !(has_ssbo_16bit_cap || has_ubo_ssbo_16bit_cap) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        "16-bit StorageBuffer access requires OpCapability StorageBuffer16BitAccess or UniformAndStorageBuffer16BitAccess",
                    ));
                }
            }
        }
    }
    let numeric_shape = |ty: u32| -> Option<(bool, u32, u32)> {
        if let Some(&w) = float_types.get(&ty) {
            return Some((true, w, 1));
        }
        if let Some(&w) = int_types.get(&ty) {
            return Some((false, w, 1));
        }
        if let Some(&(elem, count)) = vec_types.get(&ty) {
            if let Some(&w) = float_types.get(&elem) {
                return Some((true, w, count));
            }
            if let Some(&w) = int_types.get(&elem) {
                return Some((false, w, count));
            }
        }
        None
    };
    let require_defined_id = |kind: &str, oid: u32| -> Result<(), AlError> {
        if oid == 0 || oid >= bound || !defined_ids.contains(&oid) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("function body references undefined {kind} ID %{oid} (bound={bound})"),
            ));
        }
        Ok(())
    };
    let require_id_type = |ctx: &str, oid: u32| -> Result<u32, AlError> {
        if let Some(&ty) = id_types.get(&oid) {
            return Ok(ty);
        }
        require_defined_id("operand", oid)?;
        Err(AlError::parse(
            "shader::spirv",
            format!("{ctx} %{oid} has unknown type"),
        ))
    };
    for (conv_op, dst_ty, src_id) in pending_convert_checks {
        require_defined_id("result type", dst_ty)?;
        let src_ty = require_id_type(&format!("convert opcode {conv_op} source operand"), src_id)?;
        let (Some((dst_is_f, dst_w, dst_c)), Some((src_is_f, src_w, src_c))) =
            (numeric_shape(dst_ty), numeric_shape(src_ty))
        else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "convert opcode {conv_op} requires scalar/vector int or float types (got %{src_ty} -> %{dst_ty})"
                ),
            ));
        };
        if dst_c != src_c {
            return Err(AlError::parse(
                "shader::spirv",
                format!("convert opcode {conv_op} component count mismatch ({src_c} -> {dst_c})"),
            ));
        }
        match conv_op {
            OP_CONVERT_F_TO_U | OP_CONVERT_F_TO_S => {
                if !src_is_f || dst_is_f {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "convert opcode {conv_op} requires float source and integer destination (got is_float={src_is_f} -> {dst_is_f})"
                        ),
                    ));
                }
            }
            OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F => {
                if src_is_f || !dst_is_f {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "convert opcode {conv_op} requires integer source and float destination (got is_float={src_is_f} -> {dst_is_f})"
                        ),
                    ));
                }
            }
            OP_F_CONVERT => {
                if !dst_is_f || !src_is_f || dst_w == src_w {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpFConvert requires distinct float widths (got is_float={src_is_f}/{dst_is_f}, widths {src_w} -> {dst_w})"
                        ),
                    ));
                }
            }
            OP_S_CONVERT | OP_U_CONVERT if dst_is_f || src_is_f || dst_w == src_w => {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpSConvert/OpUConvert require distinct integer widths (got is_float={src_is_f}/{dst_is_f}, widths {src_w} -> {dst_w})"
                    ),
                ));
            }
            _ => {}
        }
    }
    for (dst_ty, src_id) in pending_bitcast_checks {
        require_defined_id("result type", dst_ty)?;
        let src_ty = require_id_type("OpBitcast source operand", src_id)?;
        if pointer_types.contains_key(&dst_ty) && pointer_types.contains_key(&src_ty) {
            continue;
        }
        let (Some((_, dst_w, dst_c)), Some((_, src_w, src_c))) =
            (numeric_shape(dst_ty), numeric_shape(src_ty))
        else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpBitcast requires matching bit-width numeric types or pointer-to-pointer (got %{src_ty} -> %{dst_ty})"
                ),
            ));
        };
        if dst_w.saturating_mul(dst_c) != src_w.saturating_mul(src_c) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpBitcast bit-width mismatch ({src_c}x{src_w} -> {dst_c}x{dst_w} bits)"),
            ));
        }
    }
    let bool_shape = |ty: u32| -> Option<u32> {
        if bool_types.contains(&ty) {
            return Some(1);
        }
        if let Some(&(elem, count)) = vec_types.get(&ty) {
            if bool_types.contains(&elem) {
                return Some(count);
            }
        }
        None
    };
    for (op, res_ty, res_id, lhs_id, rhs_id) in pending_binop_checks {
        require_defined_id("result type", res_ty)?;
        let lhs_ty = require_id_type(&format!("binary opcode {op} %{res_id} lhs"), lhs_id)?;
        let rhs_ty = require_id_type(&format!("binary opcode {op} %{res_id} rhs"), rhs_id)?;
        match op {
            OP_F_ADD | OP_F_SUB | OP_F_MUL | OP_F_DIV | OP_F_REM | OP_F_MOD => {
                if !matches!(numeric_shape(res_ty), Some((true, _, _)))
                    || lhs_ty != res_ty
                    || rhs_ty != res_ty
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "float binary opcode {op} %{res_id} requires exact matching scalar/vector float types (lhs %{lhs_ty}, rhs %{rhs_ty}, res %{res_ty})"
                        ),
                    ));
                }
            }
            OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC | OP_SHIFT_LEFT_LOGICAL => {
                let (
                    Some((false, res_w, res_c)),
                    Some((false, lhs_w, lhs_c)),
                    Some((false, _, rhs_c)),
                ) = (
                    numeric_shape(res_ty),
                    numeric_shape(lhs_ty),
                    numeric_shape(rhs_ty),
                )
                else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "shift opcode {op} %{res_id} requires scalar/vector integer operands and result (lhs %{lhs_ty}, rhs %{rhs_ty}, res %{res_ty})"
                        ),
                    ));
                };
                if res_c != lhs_c || res_c != rhs_c || res_w != lhs_w {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "shift opcode {op} %{res_id} shape mismatch (base {lhs_c}x{lhs_w}, shift {rhs_c} comps, res {res_c}x{res_w})"
                        ),
                    ));
                }
            }
            _ => {
                let (
                    Some((false, res_w, res_c)),
                    Some((false, lhs_w, lhs_c)),
                    Some((false, rhs_w, rhs_c)),
                ) = (
                    numeric_shape(res_ty),
                    numeric_shape(lhs_ty),
                    numeric_shape(rhs_ty),
                )
                else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "integer binary opcode {op} %{res_id} requires scalar/vector integer operands and result (lhs %{lhs_ty}, rhs %{rhs_ty}, res %{res_ty})"
                        ),
                    ));
                };
                if res_c != lhs_c || res_c != rhs_c || res_w != lhs_w || res_w != rhs_w {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "integer binary opcode {op} %{res_id} shape mismatch (lhs {lhs_c}x{lhs_w}, rhs {rhs_c}x{rhs_w}, res {res_c}x{res_w})"
                        ),
                    ));
                }
            }
        }
    }
    for (op, res_ty, res_id, lhs_id, rhs_id) in pending_cmp_checks {
        require_defined_id("result type", res_ty)?;
        let lhs_ty = require_id_type(&format!("comparison opcode {op} %{res_id} lhs"), lhs_id)?;
        let rhs_ty = require_id_type(&format!("comparison opcode {op} %{res_id} rhs"), rhs_id)?;
        let Some(res_c) = bool_shape(res_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "comparison opcode {op} %{res_id} result type %{res_ty} must be scalar or vector bool"
                ),
            ));
        };
        let is_float_cmp = matches!(
            op,
            OP_F_ORD_EQUAL
                | OP_F_UNORD_EQUAL
                | OP_F_ORD_NOT_EQUAL
                | OP_F_UNORD_NOT_EQUAL
                | OP_F_ORD_LESS_THAN
                | OP_F_UNORD_LESS_THAN
                | OP_F_ORD_GREATER_THAN
                | OP_F_UNORD_GREATER_THAN
                | OP_F_ORD_LESS_THAN_EQUAL
                | OP_F_UNORD_LESS_THAN_EQUAL
                | OP_F_ORD_GREATER_THAN_EQUAL
                | OP_F_UNORD_GREATER_THAN_EQUAL
        );
        let (Some((lhs_is_f, lhs_w, lhs_c)), Some((rhs_is_f, rhs_w, rhs_c))) =
            (numeric_shape(lhs_ty), numeric_shape(rhs_ty))
        else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "comparison opcode {op} %{res_id} operands must be scalar/vector numeric types (lhs %{lhs_ty}, rhs %{rhs_ty})"
                ),
            ));
        };
        if is_float_cmp {
            if !lhs_is_f || !rhs_is_f || lhs_ty != rhs_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "float comparison opcode {op} %{res_id} requires matching float operand types (lhs %{lhs_ty}, rhs %{rhs_ty})"
                    ),
                ));
            }
        } else if lhs_is_f || rhs_is_f || lhs_c != rhs_c || lhs_w != rhs_w {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "integer comparison opcode {op} %{res_id} requires matching integer operand width/component count (lhs %{lhs_ty}, rhs %{rhs_ty})"
                ),
            ));
        }
        if res_c != lhs_c {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "comparison opcode {op} %{res_id} result bool component count {res_c} does not match operand component count {lhs_c}"
                ),
            ));
        }
    }
    for (res_ty, res_id, cond_id, obj1_id, obj2_id) in pending_select_checks {
        require_defined_id("result type", res_ty)?;
        let cond_ty = require_id_type(&format!("OpSelect %{res_id} condition"), cond_id)?;
        let obj1_ty = require_id_type(&format!("OpSelect %{res_id} Object1"), obj1_id)?;
        let obj2_ty = require_id_type(&format!("OpSelect %{res_id} Object2"), obj2_id)?;
        if obj1_ty != res_ty || obj2_ty != res_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpSelect %{res_id} operand types must match result type (obj1 %{obj1_ty}, obj2 %{obj2_ty}, res %{res_ty})"
                ),
            ));
        }
        let Some(cond_c) = bool_shape(cond_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpSelect %{res_id} condition %{cond_id} type %{cond_ty} must be scalar or vector bool"
                ),
            ));
        };
        if cond_c != 1 {
            let Some((_, res_len)) = vec_types.get(&res_ty) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpSelect %{res_id} vector bool condition (width {cond_c}) requires vector result type (got %{res_ty})"
                    ),
                ));
            };
            if cond_c != *res_len {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpSelect %{res_id} vector bool condition width {cond_c} does not match result vector width {res_len}"
                    ),
                ));
            }
        }
    }
    for (img_op, co_id) in pending_const_offset_checks {
        if !const_ids.contains(&co_id) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("image opcode {img_op} ConstOffset id %{co_id} must be a constant"),
            ));
        }
        if let Some(&co_ty) = id_types.get(&co_id) {
            match numeric_shape(co_ty) {
                Some((false, _, c)) if (1..=3).contains(&c) => {}
                other => {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "image opcode {img_op} ConstOffset must be integer scalar or ivec2/ivec3 (got {other:?})"
                        ),
                    ));
                }
            }
        }
    }
    for (img_op, min_lod_id) in pending_min_lod_checks {
        if let Some(&ml_ty) = id_types.get(&min_lod_id) {
            if !float_types.contains_key(&ml_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("image opcode {img_op} MinLod id %{min_lod_id} must be a scalar float"),
                ));
            }
        }
    }
    for (img_op, bit, id, id2) in pending_img_op_checks {
        require_defined_id("image operand", id)?;
        match bit {
            0x01 => {
                let ty = require_id_type(&format!("image opcode {img_op} Bias"), id)?;
                if !float_types.contains_key(&ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "image opcode {img_op} Bias operand %{id} must be a scalar float (got type %{ty})"
                        ),
                    ));
                }
            }
            0x02 => {
                let ty = require_id_type(&format!("image opcode {img_op} Lod"), id)?;
                let ok = if img_op == OP_IMAGE_FETCH {
                    int_types.contains_key(&ty)
                } else {
                    float_types.contains_key(&ty)
                };
                if !ok {
                    let want = if img_op == OP_IMAGE_FETCH {
                        "scalar int"
                    } else {
                        "scalar float"
                    };
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "image opcode {img_op} Lod operand %{id} must be a {want} (got type %{ty})"
                        ),
                    ));
                }
            }
            0x04 => {
                let dy_id = id2.expect("Grad second operand");
                require_defined_id("image operand", dy_id)?;
                let dx_ty = require_id_type(&format!("image opcode {img_op} Grad dx"), id)?;
                let dy_ty = require_id_type(&format!("image opcode {img_op} Grad dy"), dy_id)?;
                if !matches!(numeric_shape(dx_ty), Some((true, _, _))) || dx_ty != dy_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "image opcode {img_op} Grad operands (%{id}: type %{dx_ty}, %{dy_id}: type %{dy_ty}) must be matching scalar or vector float"
                        ),
                    ));
                }
            }
            0x10 => {
                let ty = require_id_type(&format!("image opcode {img_op} Offset"), id)?;
                match numeric_shape(ty) {
                    Some((false, _, c)) if (1..=3).contains(&c) => {}
                    other => {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "image opcode {img_op} Offset operand %{id} must be integer scalar or ivec2/ivec3 (got {other:?})"
                            ),
                        ));
                    }
                }
            }
            0x20 => {
                if !const_ids.contains(&id) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "image opcode {img_op} ConstOffsets operand %{id} must be a constant"
                        ),
                    ));
                }
            }
            0x40 => {
                let ty = require_id_type(&format!("image opcode {img_op} Sample"), id)?;
                if !int_types.contains_key(&ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "image opcode {img_op} Sample operand %{id} must be a scalar int (got type %{ty})"
                        ),
                    ));
                }
            }
            _ => {}
        }
    }
    if uses_min_lod && !has_min_lod_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "Image operand MinLod (0x80) requires OpCapability MinLod",
        ));
    }
    if uses_sparse_image_ops && !has_sparse_residency_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "Sparse image instructions require OpCapability SparseResidency",
        ));
    }
    for (sp_op, res_ty) in pending_sparse_struct_checks {
        let Some(members) = struct_member_types.get(&res_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("sparse image opcode {sp_op} result type %{res_ty} must be OpTypeStruct"),
            ));
        };
        if members.len() != 2 || int_types.get(&members[0]).copied() != Some(32) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "sparse image opcode {sp_op} result type %{res_ty} must be OpTypeStruct {{ i32/u32, texel }}"
                ),
            ));
        }
    }
    for (res_ty, code_id) in pending_sparse_resident_checks {
        if !bool_types.contains(&res_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpImageSparseTexelsResident result type %{res_ty} must be OpTypeBool"),
            ));
        }
        let Some(&code_ty) = id_types.get(&code_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpImageSparseTexelsResident resident code %{code_id} is undefined"),
            ));
        };
        if int_types.get(&code_ty).copied() != Some(32) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpImageSparseTexelsResident resident code %{code_id} must be a 32-bit integer"
                ),
            ));
        }
    }
    if uses_demote_ops {
        if !has_demote_cap {
            return Err(AlError::parse(
                "shader::spirv",
                "OpDemoteToHelperInvocation requires OpCapability DemoteToHelperInvocation",
            ));
        }
        if version < 0x0001_0600 && !has_demote_ext {
            return Err(AlError::parse(
                "shader::spirv",
                "OpDemoteToHelperInvocation in SPIR-V < 1.6 requires OpExtension \"SPV_EXT_demote_to_helper_invocation\"",
            ));
        }
        if has_entry_point && execution_model != EXEC_MODEL_FRAGMENT {
            return Err(AlError::parse(
                "shader::spirv",
                "OpDemoteToHelperInvocation is only valid in Fragment execution model",
            ));
        }
    }
    if uses_is_helper_invocation_ext {
        if !has_demote_cap || !has_demote_ext {
            return Err(AlError::parse(
                "shader::spirv",
                "OpIsHelperInvocationEXT requires OpCapability DemoteToHelperInvocation and OpExtension \"SPV_EXT_demote_to_helper_invocation\"",
            ));
        }
        if has_entry_point && execution_model != EXEC_MODEL_FRAGMENT {
            return Err(AlError::parse(
                "shader::spirv",
                "OpIsHelperInvocationEXT is only valid in Fragment execution model",
            ));
        }
        for res_ty in pending_is_helper_checks {
            if !bool_types.contains(&res_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("OpIsHelperInvocationEXT result type %{res_ty} must be OpTypeBool"),
                ));
            }
        }
    }
    if uses_helper_invocation_builtin && has_entry_point && execution_model != EXEC_MODEL_FRAGMENT {
        return Err(AlError::parse(
            "shader::spirv",
            "BuiltIn HelperInvocation is only valid in Fragment execution model",
        ));
    }
    if (has_compute_deriv_quads_cap || has_compute_deriv_linear_cap) && !has_compute_deriv_ext {
        return Err(AlError::parse(
            "shader::spirv",
            "ComputeDerivativeGroupQuadsKHR/LinearKHR requires OpExtension \"SPV_KHR_compute_shader_derivatives\"",
        ));
    }
    if has_deriv_group_quads_mode && has_deriv_group_linear_mode {
        return Err(AlError::parse(
            "shader::spirv",
            "Entry point cannot declare both DerivativeGroupQuadsKHR and DerivativeGroupLinearKHR",
        ));
    }
    if has_deriv_group_quads_mode {
        if !has_compute_deriv_ext || !has_compute_deriv_quads_cap {
            return Err(AlError::parse(
                "shader::spirv",
                "OpExecutionMode DerivativeGroupQuadsKHR requires SPV_KHR_compute_shader_derivatives and OpCapability ComputeDerivativeGroupQuadsKHR",
            ));
        }
        if has_entry_point
            && !matches!(
                execution_model,
                EXEC_MODEL_GL_COMPUTE | EXEC_MODEL_MESH_EXT | EXEC_MODEL_TASK_EXT
            )
        {
            return Err(AlError::parse(
                "shader::spirv",
                "OpExecutionMode DerivativeGroupQuadsKHR is only valid for GLCompute, MeshEXT, or TaskEXT",
            ));
        }
    }
    if has_deriv_group_linear_mode {
        if !has_compute_deriv_ext || !has_compute_deriv_linear_cap {
            return Err(AlError::parse(
                "shader::spirv",
                "OpExecutionMode DerivativeGroupLinearKHR requires SPV_KHR_compute_shader_derivatives and OpCapability ComputeDerivativeGroupLinearKHR",
            ));
        }
        if has_entry_point
            && !matches!(
                execution_model,
                EXEC_MODEL_GL_COMPUTE | EXEC_MODEL_MESH_EXT | EXEC_MODEL_TASK_EXT
            )
        {
            return Err(AlError::parse(
                "shader::spirv",
                "OpExecutionMode DerivativeGroupLinearKHR is only valid for GLCompute, MeshEXT, or TaskEXT",
            ));
        }
    }
    if uses_deriv_control_ops && !has_derivative_control_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "Fine/Coarse derivative opcodes require OpCapability DerivativeControl",
        ));
    }
    // Entry #551 Rule A & Rule B: call-graph reachability from entry points for
    // OpKill / OpTerminateInvocation and derivative / implicit-LOD stage hygiene.
    if !entry_points.is_empty()
        && (!kill_or_term_sites.is_empty() || !deriv_or_implicit_lod_sites.is_empty())
    {
        let mut fn_enclosing_eps: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        for &(ep_model, ep_fn_id) in &entry_points {
            let mut visited: BTreeSet<u32> = BTreeSet::new();
            let mut stack = vec![ep_fn_id];
            while let Some(fid) = stack.pop() {
                if !visited.insert(fid) {
                    continue;
                }
                fn_enclosing_eps
                    .entry(fid)
                    .or_default()
                    .push((ep_model, ep_fn_id));
                if let Some(callees) = fn_callees.get(&fid) {
                    for &callee in callees {
                        if !visited.contains(&callee) {
                            stack.push(callee);
                        }
                    }
                }
            }
        }
        let ep_allows_deriv = |ep_model: u32, ep_fn_id: u32| -> bool {
            if ep_model == EXEC_MODEL_FRAGMENT {
                return true;
            }
            if matches!(
                ep_model,
                EXEC_MODEL_GL_COMPUTE | EXEC_MODEL_MESH_EXT | EXEC_MODEL_TASK_EXT
            ) {
                let valid_quads = has_compute_deriv_ext
                    && has_compute_deriv_quads_cap
                    && deriv_group_quads_fns.contains(&ep_fn_id);
                let valid_linear = has_compute_deriv_ext
                    && has_compute_deriv_linear_cap
                    && deriv_group_linear_fns.contains(&ep_fn_id);
                return valid_quads || valid_linear;
            }
            false
        };
        let has_fragment_ep = entry_points.iter().any(|&(m, _)| m == EXEC_MODEL_FRAGMENT);
        for (site_op, fn_id_opt) in &kill_or_term_sites {
            let op_name = if *site_op == OP_KILL {
                "OpKill"
            } else {
                "OpTerminateInvocation"
            };
            if !has_fragment_ep {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("{op_name} requires a Fragment OpEntryPoint"),
                ));
            }
            if let Some(fid) = fn_id_opt {
                if let Some(eps) = fn_enclosing_eps.get(fid) {
                    if let Some(&(bad_model, bad_ep)) =
                        eps.iter().find(|&&(m, _)| m != EXEC_MODEL_FRAGMENT)
                    {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "{op_name} in function %{fid} is reachable from non-Fragment entry point %{bad_ep} (ExecutionModel {bad_model})"
                            ),
                        ));
                    }
                }
            }
        }
        let any_ep_allows_deriv = entry_points.iter().any(|&(m, f)| ep_allows_deriv(m, f));
        for (site_op, fn_id_opt) in &deriv_or_implicit_lod_sites {
            let op_name = match *site_op {
                OP_DPDX => "OpDPdx",
                OP_DPDY => "OpDPdy",
                OP_FWIDTH => "OpFwidth",
                OP_DPDX_FINE => "OpDPdxFine",
                OP_DPDY_FINE => "OpDPdyFine",
                OP_FWIDTH_FINE => "OpFwidthFine",
                OP_DPDX_COARSE => "OpDPdxCoarse",
                OP_DPDY_COARSE => "OpDPdyCoarse",
                OP_FWIDTH_COARSE => "OpFwidthCoarse",
                OP_IMAGE_SAMPLE_IMPLICIT_LOD => "OpImageSampleImplicitLod",
                OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD => "OpImageSampleDrefImplicitLod",
                OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD => "OpImageSampleProjImplicitLod",
                OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD => "OpImageSampleProjDrefImplicitLod",
                _ => "derivative/implicit-LOD op",
            };
            if let Some(fid) = fn_id_opt {
                if let Some(eps) = fn_enclosing_eps.get(fid) {
                    if let Some(&(bad_model, bad_ep)) =
                        eps.iter().find(|&&(m, f)| !ep_allows_deriv(m, f))
                    {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "{op_name} in function %{fid} is reachable from entry point %{bad_ep} (ExecutionModel {bad_model}), which does not allow derivatives or implicit LOD"
                            ),
                        ));
                    }
                    continue;
                }
            }
            if !any_ep_allows_deriv {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} requires a Fragment entry point (or GLCompute/MeshEXT/TaskEXT with DerivativeGroupQuadsKHR/LinearKHR)"
                    ),
                ));
            }
        }
    }
    if uses_deriv_ops && has_entry_point {
        if execution_model == EXEC_MODEL_FRAGMENT {
            // Fragment shaders support derivatives natively.
        } else if matches!(
            execution_model,
            EXEC_MODEL_GL_COMPUTE | EXEC_MODEL_MESH_EXT | EXEC_MODEL_TASK_EXT
        ) {
            let valid_quads =
                has_compute_deriv_ext && has_compute_deriv_quads_cap && has_deriv_group_quads_mode;
            let valid_linear = has_compute_deriv_ext
                && has_compute_deriv_linear_cap
                && has_deriv_group_linear_mode;
            if !valid_quads && !valid_linear {
                return Err(AlError::parse(
                    "shader::spirv",
                    "Derivative instructions in GLCompute/MeshEXT/TaskEXT require SPV_KHR_compute_shader_derivatives, ComputeDerivativeGroupQuadsKHR (or LinearKHR), and matching DerivativeGroup execution mode",
                ));
            }
        } else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("Derivative instructions are invalid in execution model {execution_model}"),
            ));
        }
    }
    if has_int64_atomics_cap && !has_int64_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "OpCapability Int64Atomics requires OpCapability Int64",
        ));
    }
    for (op, res_ty, res_id, src_id) in pending_unary_type_checks {
        require_defined_id("result type", res_ty)?;
        let src_ty = require_id_type(&format!("unary opcode {op} %{res_id} operand"), src_id)?;
        match op {
            OP_S_NEGATE | OP_NOT | OP_BIT_REVERSE | OP_BIT_COUNT => {
                let op_name = match op {
                    OP_S_NEGATE => "OpSNegate",
                    OP_NOT => "OpNot",
                    OP_BIT_REVERSE => "OpBitReverse",
                    OP_BIT_COUNT => "OpBitCount",
                    _ => "int unary",
                };
                let (Some((false, res_w, res_c)), Some((false, src_w, src_c))) =
                    (numeric_shape(res_ty), numeric_shape(src_ty))
                else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} requires scalar/vector integer operand and result (operand %{src_ty}, result %{res_ty})"
                        ),
                    ));
                };
                if res_w != src_w || res_c != src_c {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} shape mismatch (operand {src_c}x{src_w}, result {res_c}x{res_w})"
                        ),
                    ));
                }
            }
            OP_F_NEGATE => {
                if !matches!(numeric_shape(res_ty), Some((true, _, _))) || src_ty != res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpFNegate %{res_id} requires exact matching scalar/vector float type (operand %{src_ty}, result %{res_ty})"
                        ),
                    ));
                }
            }
            OP_LOGICAL_NOT => {
                let (Some(_), Some(_)) = (bool_shape(res_ty), bool_shape(src_ty)) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpLogicalNot %{res_id} requires scalar/vector bool operand and result (operand %{src_ty}, result %{res_ty})"
                        ),
                    ));
                };
                if res_ty != src_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpLogicalNot %{res_id} type mismatch (operand %{src_ty}, result %{res_ty})"
                        ),
                    ));
                }
            }
            OP_ANY | OP_ALL => {
                let op_name = if op == OP_ANY { "OpAny" } else { "OpAll" };
                let is_bool_vec = vec_types
                    .get(&src_ty)
                    .is_some_and(|&(elem, _)| bool_types.contains(&elem));
                if !is_bool_vec || !bool_types.contains(&res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} requires bool vector operand and scalar bool result (operand %{src_ty}, result %{res_ty})"
                        ),
                    ));
                }
            }
            OP_IS_NAN | OP_IS_INF => {
                let op_name = if op == OP_IS_NAN {
                    "OpIsNan"
                } else {
                    "OpIsInf"
                };
                let (Some((true, _, src_c)), Some(res_c)) =
                    (numeric_shape(src_ty), bool_shape(res_ty))
                else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} requires scalar/vector float operand and scalar/vector bool result (operand %{src_ty}, result %{res_ty})"
                        ),
                    ));
                };
                if res_c != src_c {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} component count mismatch (operand {src_c}, result {res_c})"
                        ),
                    ));
                }
            }
            OP_DPDX | OP_DPDY | OP_FWIDTH | OP_DPDX_FINE | OP_DPDY_FINE | OP_FWIDTH_FINE
            | OP_DPDX_COARSE | OP_DPDY_COARSE | OP_FWIDTH_COARSE => {
                let op_name = match op {
                    OP_DPDX => "OpDPdx",
                    OP_DPDY => "OpDPdy",
                    OP_FWIDTH => "OpFwidth",
                    OP_DPDX_FINE => "OpDPdxFine",
                    OP_DPDY_FINE => "OpDPdyFine",
                    OP_FWIDTH_FINE => "OpFwidthFine",
                    OP_DPDX_COARSE => "OpDPdxCoarse",
                    OP_DPDY_COARSE => "OpDPdyCoarse",
                    OP_FWIDTH_COARSE => "OpFwidthCoarse",
                    _ => "derivative",
                };
                if !matches!(numeric_shape(res_ty), Some((true, 32, _))) || src_ty != res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} requires exact matching scalar/vector 32-bit float type (operand %{src_ty}, result %{res_ty})"
                        ),
                    ));
                }
            }
            _ => {}
        }
    }
    for (op, res_ty, res_id, lhs_id, rhs_id) in pending_logical_binop_checks {
        require_defined_id("result type", res_ty)?;
        let lhs_ty = require_id_type(&format!("logical opcode {op} %{res_id} lhs"), lhs_id)?;
        let rhs_ty = require_id_type(&format!("logical opcode {op} %{res_id} rhs"), rhs_id)?;
        let op_name = match op {
            OP_LOGICAL_EQUAL => "OpLogicalEqual",
            OP_LOGICAL_NOT_EQUAL => "OpLogicalNotEqual",
            OP_LOGICAL_OR => "OpLogicalOr",
            OP_LOGICAL_AND => "OpLogicalAnd",
            _ => "logical",
        };
        if bool_shape(res_ty).is_none() || lhs_ty != res_ty || rhs_ty != res_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} requires exact matching scalar/vector bool types (lhs %{lhs_ty}, rhs %{rhs_ty}, result %{res_ty})"
                ),
            ));
        }
    }
    for BitfieldCheck {
        op: bf_op,
        res_ty,
        res_id,
        base_id,
        insert_id,
        off_id,
        cnt_id,
    } in pending_bitfield_checks
    {
        let op_name = match bf_op {
            OP_BIT_FIELD_INSERT => "OpBitFieldInsert",
            OP_BIT_FIELD_S_EXTRACT => "OpBitFieldSExtract",
            OP_BIT_FIELD_U_EXTRACT => "OpBitFieldUExtract",
            _ => "bitfield",
        };
        require_defined_id("result type", res_ty)?;
        let base_ty = require_id_type(&format!("{op_name} %{res_id} Base"), base_id)?;
        let (Some((false, res_w, res_c)), Some((false, base_w, base_c))) =
            (numeric_shape(res_ty), numeric_shape(base_ty))
        else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} requires scalar/vector integer Base and result (Base %{base_ty}, result %{res_ty})"
                ),
            ));
        };
        if res_w != base_w || res_c != base_c {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} Base shape mismatch (Base {base_c}x{base_w}, result {res_c}x{res_w})"
                ),
            ));
        }
        if let Some(ins_id) = insert_id {
            let ins_ty = require_id_type(&format!("{op_name} %{res_id} Insert"), ins_id)?;
            let Some((false, ins_w, ins_c)) = numeric_shape(ins_ty) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} Insert must be scalar/vector integer (got %{ins_ty})"
                    ),
                ));
            };
            if res_w != ins_w || res_c != ins_c {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} Insert shape mismatch (Insert {ins_c}x{ins_w}, result {res_c}x{res_w})"
                    ),
                ));
            }
        }
        for (label, op_id) in [("Offset", off_id), ("Count", cnt_id)] {
            match id_types.get(&op_id) {
                Some(&ty) if int_types.contains_key(&ty) => {}
                Some(&ty) => {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} {label} operand %{op_id} must have scalar integer type (got type %{ty})"
                        ),
                    ));
                }
                None => {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} {label} operand %{op_id} has unknown type (expected scalar integer)"
                        ),
                    ));
                }
            }
        }
    }
    if uses_ray_query && (!has_ray_query_cap || !has_ray_query_ext) {
        return Err(AlError::parse(
            "shader::spirv",
            "RayQuery instructions require OpCapability RayQueryKHR and SPV_KHR_ray_query",
        ));
    }
    if uses_invocation_interlock
        && (!has_pixel_interlock_cap
            || !has_fragment_interlock_ext
            || !has_pixel_interlock_exec_mode)
    {
        return Err(AlError::parse(
            "shader::spirv",
            "OpBegin/EndInvocationInterlockEXT requires FragmentShaderPixelInterlockEXT, SPV_EXT_fragment_shader_interlock, and PixelInterlockOrderedEXT",
        ));
    }
    if has_pixel_interlock_cap != has_fragment_interlock_ext {
        return Err(AlError::parse(
            "shader::spirv",
            "OpCapability FragmentShaderPixelInterlockEXT and OpExtension \"SPV_EXT_fragment_shader_interlock\" must be declared together",
        ));
    }
    if has_ray_query_cap != has_ray_query_ext {
        return Err(AlError::parse(
            "shader::spirv",
            "OpCapability RayQueryKHR and OpExtension \"SPV_KHR_ray_query\" must be declared together",
        ));
    }
    if uses_ray_query && version < 0x0001_0400 {
        return Err(AlError::parse(
            "shader::spirv",
            format!("RayQueryKHR requires SPIR-V >= 1.4 (got 0x{version:08x})"),
        ));
    }
    if uses_ray_query_runtime_op && !has_ray_query_type {
        return Err(AlError::parse(
            "shader::spirv",
            "RayQueryKHR runtime instructions require OpTypeRayQueryKHR",
        ));
    }
    if uses_ray_query_init && !uses_accel_type {
        return Err(AlError::parse(
            "shader::spirv",
            "OpRayQueryInitializeKHR requires OpTypeAccelerationStructureKHR",
        ));
    }
    let uses_any_sg_instr = uses_sg_elect
        || uses_sg_vote
        || uses_sg_arithmetic
        || uses_sg_ballot
        || uses_sg_shuffle
        || uses_sg_shuffle_relative
        || uses_sg_clustered
        || uses_sg_quad;
    if uses_any_sg_instr && version < 0x0001_0300 {
        return Err(AlError::parse(
            "shader::spirv",
            format!(
                "GroupNonUniform subgroup instructions require SPIR-V >= 1.3 (got 0x{version:08x})"
            ),
        ));
    }
    if uses_any_sg_instr && !has_group_non_uniform_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "GroupNonUniform subgroup instructions require OpCapability GroupNonUniform",
        ));
    }
    if uses_sg_vote && !has_group_non_uniform_vote_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "OpGroupNonUniformAll/Any/AllEqual require OpCapability GroupNonUniformVote",
        ));
    }
    if uses_sg_arithmetic && !has_group_non_uniform_arithmetic_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "GroupNonUniform arithmetic/bitwise instructions require OpCapability GroupNonUniformArithmetic",
        ));
    }
    if uses_sg_ballot && !has_group_non_uniform_ballot_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "GroupNonUniform ballot/broadcast-first instructions require OpCapability GroupNonUniformBallot",
        ));
    }
    if uses_sg_shuffle && !has_group_non_uniform_shuffle_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "GroupNonUniform shuffle instructions require OpCapability GroupNonUniformShuffle",
        ));
    }
    if uses_sg_shuffle_relative && !has_group_non_uniform_shuffle_relative_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "GroupNonUniform relative shuffle instructions (ShuffleUp/ShuffleDown) require OpCapability GroupNonUniformShuffleRelative",
        ));
    }
    if uses_sg_clustered && !has_group_non_uniform_clustered_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "GroupNonUniform clustered instructions (ClusterSize / ClusteredReduce) require OpCapability GroupNonUniformClustered",
        ));
    }
    if uses_sg_quad && !has_group_non_uniform_quad_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "GroupNonUniform quad instructions require OpCapability GroupNonUniformQuad",
        ));
    }
    if uses_accel_type
        && !((has_ray_query_cap && has_ray_query_ext)
            || (has_ray_tracing_cap && has_ray_tracing_ext))
    {
        return Err(AlError::parse(
            "shader::spirv",
            "OpTypeAccelerationStructureKHR requires RayQueryKHR or RayTracingKHR",
        ));
    }
    let is_rt_model = matches!(
        execution_model,
        EXEC_MODEL_RAY_GENERATION_KHR
            | EXEC_MODEL_INTERSECTION_KHR
            | EXEC_MODEL_ANY_HIT_KHR
            | EXEC_MODEL_CLOSEST_HIT_KHR
            | EXEC_MODEL_MISS_KHR
            | EXEC_MODEL_CALLABLE_KHR
    );
    if (uses_ray_tracing || (has_entry_point && is_rt_model))
        && (!has_ray_tracing_cap || !has_ray_tracing_ext)
    {
        return Err(AlError::parse(
            "shader::spirv",
            "RayTracingKHR pipeline shaders require OpCapability RayTracingKHR and SPV_KHR_ray_tracing",
        ));
    }
    if has_entry_point && uses_any_hit_terminator && execution_model != EXEC_MODEL_ANY_HIT_KHR {
        return Err(AlError::parse(
            "shader::spirv",
            "OpIgnoreIntersectionKHR/OpTerminateRayKHR are only valid in AnyHitKHR execution model",
        ));
    }
    if has_entry_point
        && execution_model == EXEC_MODEL_INTERSECTION_KHR
        && !has_vulkan_memory_model_cap
    {
        for &(var_id, bi) in &builtin_var_decos {
            // BuiltIn::RayTmaxKHR (5326) in IntersectionKHR requires Volatile without VulkanMemoryModel.
            if bi == 5326 && !volatile_targets.contains(&var_id) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "BuiltIn RayTmaxKHR variable %{var_id} in IntersectionKHR requires OpDecorate Volatile without VulkanMemoryModel"
                    ),
                ));
            }
        }
    }
    let uses_runtime_desc_array = runtime_array_elem_types.iter().any(|(arr_ty, elem_ty)| {
        image_or_sampler_types.contains(elem_ty)
            || (desc_var_pointees.contains(arr_ty) && struct_member_types.contains_key(elem_ty))
    });
    if uses_non_uniform_descriptors && (!has_non_uniform_cap || !has_desc_indexing_ext) {
        return Err(AlError::parse(
            "shader::spirv",
            "Non-uniform descriptor indexing requires OpCapability ShaderNonUniform and SPV_EXT_descriptor_indexing",
        ));
    }
    if uses_runtime_desc_array && (!has_runtime_desc_array_cap || !has_desc_indexing_ext) {
        return Err(AlError::parse(
            "shader::spirv",
            "Runtime descriptor array requires OpCapability RuntimeDescriptorArray and SPV_EXT_descriptor_indexing",
        ));
    }
    if uses_bindless_descriptors && !has_desc_indexing_ext {
        return Err(AlError::parse(
            "shader::spirv",
            "Descriptor indexing requires SPV_EXT_descriptor_indexing",
        ));
    }
    if has_entry_point && execution_model == EXEC_MODEL_FRAGMENT && !has_origin_upper_left {
        return Err(AlError::parse(
            "shader::spirv",
            "Fragment OpEntryPoint requires OpExecutionMode OriginUpperLeft",
        ));
    }
    if (uses_geometry_ops || (has_entry_point && execution_model == EXEC_MODEL_GEOMETRY))
        && (!has_geometry_cap || (execution_model == EXEC_MODEL_GEOMETRY && !has_output_vertices))
    {
        return Err(AlError::parse(
            "shader::spirv",
            "Geometry OpEntryPoint requires OpCapability Geometry and OpExecutionMode OutputVertices",
        ));
    }
    if uses_geometry_stream_ops && !has_geometry_streams_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "OpEmitStreamVertex/OpEndStreamPrimitive require OpCapability GeometryStreams",
        ));
    }
    let mut int_const_vals: BTreeMap<u32, (u64, bool)> = BTreeMap::new();
    for (ty_id, cid, raw) in raw_int_consts {
        let Some(&width) = int_types.get(&ty_id) else {
            continue;
        };
        let signed = int_signedness.get(&ty_id).copied().unwrap_or(0) != 0;
        let is_neg = match (signed, width) {
            (true, 16) => (raw as u16 as i16) < 0,
            (true, 32) => (raw as u32 as i32) < 0,
            (true, 64) => (raw as i64) < 0,
            _ => false,
        };
        let val = match width {
            16 => u64::from(raw as u16),
            32 => u64::from(raw as u32),
            64 => raw,
            _ => raw,
        };
        int_const_vals.insert(cid, (val, is_neg));
    }
    // Entry #515 / #563 Rule A: OpAtomic* pointer storage class, type, scope, semantics, value, and capability hygiene.
    let is_atomic_storage_class = |sc: u32| -> bool {
        matches!(
            sc,
            SC_UNIFORM
                | SC_WORKGROUP
                | SC_CROSS_WORKGROUP
                | SC_GENERIC
                | SC_IMAGE
                | SC_STORAGE_BUFFER
                | SC_PHYSICAL_STORAGE_BUFFER
        )
    };
    let check_atomic_semantics = |op: u16,
                                  label: &str,
                                  sem_id: u32,
                                  allow_release: bool,
                                  allow_acquire: bool|
     -> Result<(), AlError> {
        require_defined_id("operand", sem_id)?;
        let Some(&(sem_val, sem_neg)) = int_const_vals.get(&sem_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {op} {label} operand %{sem_id} must be a 32-bit scalar integer OpConstant"
                ),
            ));
        };
        let sem_ty = id_types.get(&sem_id).copied().unwrap_or(0);
        if int_types.get(&sem_ty).copied() != Some(32) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {op} {label} operand %{sem_id} must have 32-bit integer type (got type %{sem_ty})"
                ),
            ));
        }
        const KNOWN_MEM_SEMANTICS: u64 = 0x0002
            | 0x0004
            | 0x0008
            | 0x0010
            | 0x0040
            | 0x0080
            | 0x0100
            | 0x0200
            | 0x0400
            | 0x0800
            | 0x1000
            | 0x2000
            | 0x4000
            | 0x8000;
        if sem_neg || (sem_val & !KNOWN_MEM_SEMANTICS) != 0 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {op} {label} operand %{sem_id} has invalid memory semantics mask 0x{sem_val:x}"
                ),
            ));
        }
        let ordering_bits = sem_val & 0x001e;
        if ordering_bits.count_ones() > 1 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {op} {label} operand %{sem_id} sets conflicting ordering bits 0x{ordering_bits:x}"
                ),
            ));
        }
        if !allow_release && (sem_val & (0x0004 | 0x0008)) != 0 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {op} {label} operand %{sem_id} cannot set Release (0x4) or AcquireRelease (0x8)"
                ),
            ));
        }
        if !allow_acquire && (sem_val & (0x0002 | 0x0008)) != 0 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {op} {label} operand %{sem_id} cannot set Acquire (0x2) or AcquireRelease (0x8)"
                ),
            ));
        }
        Ok(())
    };
    for ac in pending_atomic_checks {
        if let Some(res_ty) = ac.res_ty {
            require_defined_id("result type", res_ty)?;
        }
        let ptr_ty = require_id_type(&format!("atomic opcode {} pointer", ac.op), ac.ptr_id)?;
        let Some(&(ptr_sc, pointee_ty)) = pointer_types.get(&ptr_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {} pointer operand %{} has non-pointer type %{ptr_ty} (expected OpTypePointer)",
                    ac.op, ac.ptr_id
                ),
            ));
        };
        if !is_atomic_storage_class(ptr_sc) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {} pointer operand %{} uses ineligible storage class {ptr_sc}",
                    ac.op, ac.ptr_id
                ),
            ));
        }
        let is_scalar_int = int_types.contains_key(&pointee_ty);
        let is_scalar_float = float_types.contains_key(&pointee_ty);
        match ac.op {
            OP_ATOMIC_F_ADD_EXT => {
                if !is_scalar_float {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpAtomicFAddEXT pointer pointee type %{pointee_ty} must be scalar OpTypeFloat"
                        ),
                    ));
                }
            }
            OP_ATOMIC_LOAD | OP_ATOMIC_STORE | OP_ATOMIC_EXCHANGE => {
                if !is_scalar_int && !is_scalar_float {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "atomic opcode {} pointer pointee type %{pointee_ty} must be scalar OpTypeInt or OpTypeFloat",
                            ac.op
                        ),
                    ));
                }
            }
            _ => {
                if !is_scalar_int {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "atomic opcode {} pointer pointee type %{pointee_ty} must be scalar OpTypeInt",
                            ac.op
                        ),
                    ));
                }
            }
        }
        if let Some(res_ty) = ac.res_ty {
            if pointee_ty != res_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "atomic opcode {} result type %{res_ty} does not match pointer pointee type %{pointee_ty}",
                        ac.op
                    ),
                ));
            }
        }
        require_defined_id("operand", ac.scope_id)?;
        let Some(&(scope_val, scope_neg)) = int_const_vals.get(&ac.scope_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {} Scope operand %{} must be a 32-bit scalar integer OpConstant",
                    ac.op, ac.scope_id
                ),
            ));
        };
        let scope_ty = id_types.get(&ac.scope_id).copied().unwrap_or(0);
        if int_types.get(&scope_ty).copied() != Some(32) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {} Scope operand %{} must have 32-bit integer type (got type %{scope_ty})",
                    ac.op, ac.scope_id
                ),
            ));
        }
        if scope_neg || scope_val > 6 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "atomic opcode {} Scope operand %{} value {scope_val} (negative={scope_neg}) must be in 0..=6",
                    ac.op, ac.scope_id
                ),
            ));
        }
        let allow_release = ac.op != OP_ATOMIC_LOAD;
        let allow_acquire = ac.op != OP_ATOMIC_STORE;
        check_atomic_semantics(ac.op, "Semantics", ac.sem_id, allow_release, allow_acquire)?;
        if let Some(unequal_id) = ac.unequal_sem_id {
            check_atomic_semantics(ac.op, "Unequal semantics", unequal_id, false, true)?;
        }
        if let Some(val_id) = ac.val_id {
            let val_ty = require_id_type(&format!("atomic opcode {} value", ac.op), val_id)?;
            if val_ty != pointee_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "atomic opcode {} Value operand %{val_id} type %{val_ty} does not match pointer pointee type %{pointee_ty}",
                        ac.op
                    ),
                ));
            }
        }
        if let Some(comp_id) = ac.comp_id {
            let comp_ty = require_id_type("OpAtomicCompareExchange Comparator", comp_id)?;
            if comp_ty != pointee_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpAtomicCompareExchange Comparator operand %{comp_id} type %{comp_ty} does not match pointer pointee type %{pointee_ty}"
                    ),
                ));
            }
        }
        if int_types.get(&pointee_ty) == Some(&64) {
            if !(has_int64_cap && has_int64_atomics_cap) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "64-bit integer atomic opcode {} requires OpCapability Int64 and OpCapability Int64Atomics",
                        ac.op
                    ),
                ));
            }
            if ptr_sc == SC_IMAGE && !has_int64_image_ext_cap {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "64-bit integer Image atomic opcode {} requires OpCapability Int64ImageEXT",
                        ac.op
                    ),
                ));
            }
        }
    }
    // Entry #515 Rule B / Entry #571 Rule A: barrier scope/semantics and GroupNonUniform hygiene.
    let require_barrier_scope = |op_name: &str,
                                 label: &str,
                                 scope_id: u32|
     -> Result<(), AlError> {
        require_defined_id("operand", scope_id)?;
        let Some(&(val, is_neg)) = int_const_vals.get(&scope_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} {label} operand %{scope_id} must be a 32-bit scalar integer OpConstant"
                ),
            ));
        };
        let scope_ty = id_types.get(&scope_id).copied().unwrap_or(0);
        if int_types.get(&scope_ty).copied() != Some(32) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} {label} operand %{scope_id} must have 32-bit integer type (got type %{scope_ty})"
                ),
            ));
        }
        if is_neg || !(1..=4).contains(&val) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} {label} operand %{scope_id} value {val} (negative={is_neg}) must be in 1..=4"
                ),
            ));
        }
        Ok(())
    };
    const BARRIER_KNOWN_MEM_SEMANTICS: u64 = 0x0002
        | 0x0004
        | 0x0008
        | 0x0010
        | 0x0040
        | 0x0080
        | 0x0100
        | 0x0200
        | 0x0400
        | 0x0800
        | 0x1000
        | 0x2000
        | 0x4000
        | 0x8000;
    for bc in pending_barrier_checks {
        let op_name = if bc.op == OP_CONTROL_BARRIER {
            "OpControlBarrier"
        } else {
            "OpMemoryBarrier"
        };
        if let Some(exec_id) = bc.exec_scope_id {
            require_barrier_scope(op_name, "Execution scope", exec_id)?;
        }
        require_barrier_scope(op_name, "Memory scope", bc.mem_scope_id)?;
        require_defined_id("operand", bc.sem_id)?;
        let Some(&(sem_val, sem_neg)) = int_const_vals.get(&bc.sem_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} Semantics operand %{} must be a 32-bit scalar integer OpConstant",
                    bc.sem_id
                ),
            ));
        };
        let sem_ty = id_types.get(&bc.sem_id).copied().unwrap_or(0);
        if int_types.get(&sem_ty).copied() != Some(32) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} Semantics operand %{} must have 32-bit integer type (got type %{sem_ty})",
                    bc.sem_id
                ),
            ));
        }
        if sem_neg || (sem_val & !BARRIER_KNOWN_MEM_SEMANTICS) != 0 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} Semantics operand %{} has invalid memory semantics mask 0x{sem_val:x}",
                    bc.sem_id
                ),
            ));
        }
        let ordering_bits = sem_val & 0x001e;
        if ordering_bits.count_ones() > 1 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} Semantics operand %{} sets conflicting ordering bits 0x{ordering_bits:x}",
                    bc.sem_id
                ),
            ));
        }
    }
    let is_uvec4 = |ty_id: u32| -> bool {
        vec_types.get(&ty_id).is_some_and(|&(elem_ty, len)| {
            len == 4
                && int_types.get(&elem_ty).copied() == Some(32)
                && int_signedness.get(&elem_ty).copied() == Some(0)
        })
    };
    let is_scalar_u32 = |ty_id: u32| -> bool {
        int_types.get(&ty_id).copied() == Some(32) && int_signedness.get(&ty_id).copied() == Some(0)
    };
    for gnu in pending_gnu_checks {
        require_defined_id("result type", gnu.res_ty)?;
        require_defined_id("operand", gnu.exec_scope_id)?;
        let Some(&(scope_val, scope_neg)) = int_const_vals.get(&gnu.exec_scope_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "GroupNonUniform opcode {} %{} Execution scope %{} must be a scalar integer OpConstant equal to Subgroup (3)",
                    gnu.op, gnu.res_id, gnu.exec_scope_id
                ),
            ));
        };
        if scope_neg || scope_val != u64::from(SCOPE_SUBGROUP) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "GroupNonUniform opcode {} %{} Execution scope %{} must be Subgroup (3), got {scope_val} (negative={scope_neg})",
                    gnu.op, gnu.res_id, gnu.exec_scope_id
                ),
            ));
        }
        match gnu.op {
            OP_GROUP_NON_UNIFORM_ELECT => {
                if !bool_types.contains(&gnu.res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformElect %{} result type %{} must be scalar OpTypeBool",
                            gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_ALL | OP_GROUP_NON_UNIFORM_ANY => {
                if !bool_types.contains(&gnu.res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform vote opcode {} %{} result type %{} must be scalar OpTypeBool",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("vote predicate");
                let val_ty = require_id_type("GroupNonUniform predicate", val_id)?;
                if !bool_types.contains(&val_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform vote opcode {} %{} predicate %{val_id} must be scalar OpTypeBool (got type %{val_ty})",
                            gnu.op, gnu.res_id
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_ALL_EQUAL => {
                if !bool_types.contains(&gnu.res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformAllEqual %{} result type %{} must be scalar OpTypeBool",
                            gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("AllEqual value");
                let val_ty = require_id_type("OpGroupNonUniformAllEqual value", val_id)?;
                if bool_shape(val_ty).is_none() && numeric_shape(val_ty).is_none() {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformAllEqual %{} value %{val_id} type %{val_ty} must be scalar/vector bool, int, or float",
                            gnu.res_id
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_BALLOT => {
                if !is_uvec4(gnu.res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBallot %{} result type %{} must be uvec4 (OpTypeVector of 4 unsigned 32-bit ints)",
                            gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("Ballot predicate");
                let val_ty = require_id_type("OpGroupNonUniformBallot predicate", val_id)?;
                if !bool_types.contains(&val_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBallot %{} predicate %{val_id} must be scalar OpTypeBool (got type %{val_ty})",
                            gnu.res_id
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_INVERSE_BALLOT => {
                if !bool_types.contains(&gnu.res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformInverseBallot %{} result type %{} must be scalar OpTypeBool",
                            gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("InverseBallot value");
                let val_ty = require_id_type("OpGroupNonUniformInverseBallot value", val_id)?;
                if !is_uvec4(val_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformInverseBallot %{} value %{val_id} must be uvec4 (got type %{val_ty})",
                            gnu.res_id
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT => {
                if !bool_types.contains(&gnu.res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBallotBitExtract %{} result type %{} must be scalar OpTypeBool",
                            gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("BallotBitExtract value");
                let val_ty = require_id_type("OpGroupNonUniformBallotBitExtract value", val_id)?;
                if !is_uvec4(val_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBallotBitExtract %{} value %{val_id} must be uvec4 (got type %{val_ty})",
                            gnu.res_id
                        ),
                    ));
                }
                let idx_id = gnu.extra_int_id.expect("BallotBitExtract index");
                let idx_ty = require_id_type("OpGroupNonUniformBallotBitExtract index", idx_id)?;
                if !int_types.contains_key(&idx_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBallotBitExtract %{} index %{idx_id} must be scalar OpTypeInt (got type %{idx_ty})",
                            gnu.res_id
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
                if !is_scalar_u32(gnu.res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBallotBitCount %{} result type %{} must be scalar 32-bit unsigned int",
                            gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let group_op = gnu.group_op.expect("BallotBitCount GroupOperation");
                if group_op > 2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBallotBitCount %{} GroupOperation {group_op} must be 0 (Reduce), 1 (InclusiveScan), or 2 (ExclusiveScan)",
                            gnu.res_id
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("BallotBitCount value");
                let val_ty = require_id_type("OpGroupNonUniformBallotBitCount value", val_id)?;
                if !is_uvec4(val_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBallotBitCount %{} value %{val_id} must be uvec4 (got type %{val_ty})",
                            gnu.res_id
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB => {
                if !is_scalar_u32(gnu.res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform ballot find opcode {} %{} result type %{} must be scalar 32-bit unsigned int",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("BallotFind value");
                let val_ty = require_id_type("GroupNonUniform ballot find value", val_id)?;
                if !is_uvec4(val_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform ballot find opcode {} %{} value %{val_id} must be uvec4 (got type %{val_ty})",
                            gnu.op, gnu.res_id
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST => {
                let val_id = gnu.val_id.expect("BroadcastFirst value");
                let val_ty = require_id_type("OpGroupNonUniformBroadcastFirst value", val_id)?;
                if val_ty != gnu.res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpGroupNonUniformBroadcastFirst %{} value %{val_id} type %{val_ty} does not match result type %{}",
                            gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_BROADCAST
            | OP_GROUP_NON_UNIFORM_SHUFFLE
            | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
            | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
            | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            | OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                let val_id = gnu.val_id.expect("GroupNonUniform value");
                let val_ty =
                    require_id_type(&format!("GroupNonUniform opcode {} value", gnu.op), val_id)?;
                if val_ty != gnu.res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform opcode {} %{} value %{val_id} type %{val_ty} does not match result type %{}",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let lane_id = gnu.extra_int_id.expect("GroupNonUniform int arg");
                let lane_ty = require_id_type(
                    &format!("GroupNonUniform opcode {} int operand", gnu.op),
                    lane_id,
                )?;
                if !int_types.contains_key(&lane_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform opcode {} %{} integer operand %{lane_id} must be scalar OpTypeInt (got type %{lane_ty})",
                            gnu.op, gnu.res_id
                        ),
                    ));
                }
            }
            OP_GROUP_NON_UNIFORM_F_ADD
            | OP_GROUP_NON_UNIFORM_F_MUL
            | OP_GROUP_NON_UNIFORM_F_MIN
            | OP_GROUP_NON_UNIFORM_F_MAX => {
                if !matches!(numeric_shape(gnu.res_ty), Some((true, _, _))) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform float arithmetic opcode {} %{} result type %{} must be scalar or vector float",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("GroupNonUniform float value");
                let val_ty =
                    require_id_type(&format!("GroupNonUniform opcode {} value", gnu.op), val_id)?;
                if val_ty != gnu.res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform opcode {} %{} value %{val_id} type %{val_ty} does not match result type %{}",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                if let Some(cluster_id) = gnu.extra_int_id {
                    let cluster_ty = require_id_type("GroupNonUniform ClusterSize", cluster_id)?;
                    if !int_types.contains_key(&cluster_ty) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "GroupNonUniform opcode {} %{} ClusterSize %{cluster_id} must be scalar OpTypeInt",
                                gnu.op, gnu.res_id
                            ),
                        ));
                    }
                }
            }
            OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_I_MUL
            | OP_GROUP_NON_UNIFORM_S_MIN
            | OP_GROUP_NON_UNIFORM_U_MIN
            | OP_GROUP_NON_UNIFORM_S_MAX
            | OP_GROUP_NON_UNIFORM_U_MAX
            | OP_GROUP_NON_UNIFORM_BITWISE_AND
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR => {
                if !matches!(numeric_shape(gnu.res_ty), Some((false, _, _))) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform integer arithmetic/bitwise opcode {} %{} result type %{} must be scalar or vector int",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("GroupNonUniform int value");
                let val_ty =
                    require_id_type(&format!("GroupNonUniform opcode {} value", gnu.op), val_id)?;
                if val_ty != gnu.res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform opcode {} %{} value %{val_id} type %{val_ty} does not match result type %{}",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                if let Some(cluster_id) = gnu.extra_int_id {
                    let cluster_ty = require_id_type("GroupNonUniform ClusterSize", cluster_id)?;
                    if !int_types.contains_key(&cluster_ty) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "GroupNonUniform opcode {} %{} ClusterSize %{cluster_id} must be scalar OpTypeInt",
                                gnu.op, gnu.res_id
                            ),
                        ));
                    }
                }
            }
            OP_GROUP_NON_UNIFORM_LOGICAL_AND
            | OP_GROUP_NON_UNIFORM_LOGICAL_OR
            | OP_GROUP_NON_UNIFORM_LOGICAL_XOR => {
                if bool_shape(gnu.res_ty).is_none() {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform logical opcode {} %{} result type %{} must be scalar or vector bool",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                let val_id = gnu.val_id.expect("GroupNonUniform logical value");
                let val_ty =
                    require_id_type(&format!("GroupNonUniform opcode {} value", gnu.op), val_id)?;
                if val_ty != gnu.res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GroupNonUniform opcode {} %{} value %{val_id} type %{val_ty} does not match result type %{}",
                            gnu.op, gnu.res_id, gnu.res_ty
                        ),
                    ));
                }
                if let Some(cluster_id) = gnu.extra_int_id {
                    let cluster_ty = require_id_type("GroupNonUniform ClusterSize", cluster_id)?;
                    if !int_types.contains_key(&cluster_ty) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "GroupNonUniform opcode {} %{} ClusterSize %{cluster_id} must be scalar OpTypeInt",
                                gnu.op, gnu.res_id
                            ),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    // Entry #518 Rule A: Ray-tracing, RayQuery, and Mesh/Task instruction type hygiene.
    let is_scalar_i32_any = |ty_id: u32| -> bool { int_types.get(&ty_id).copied() == Some(32) };
    let is_scalar_f32 = |ty_id: u32| -> bool { float_types.get(&ty_id).copied() == Some(32) };
    let is_vec_f32 = |ty_id: u32, want_len: u32| -> bool {
        vec_types
            .get(&ty_id)
            .is_some_and(|&(elem_ty, len)| len == want_len && is_scalar_f32(elem_ty))
    };
    let require_rq_ptr = |op_name: &str, rq_id: u32| -> Result<(), AlError> {
        let rq_ty = require_id_type(&format!("{op_name} RayQuery"), rq_id)?;
        let Some(&(_, pointee_ty)) = pointer_types.get(&rq_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} RayQuery operand %{rq_id} has non-pointer type %{rq_ty} (expected OpTypePointer to OpTypeRayQueryKHR)"
                ),
            ));
        };
        if !ray_query_types.contains(&pointee_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} RayQuery operand %{rq_id} pointee type %{pointee_ty} must be OpTypeRayQueryKHR"
                ),
            ));
        }
        Ok(())
    };
    for tr in pending_trace_ray_checks {
        let [accel_id, flags_id, cull_id, sbt_off_id, sbt_stride_id, miss_id, origin_id, tmin_id, dir_id, tmax_id, payload_id] =
            tr.ops;
        let accel_ty = require_id_type("OpTraceRayKHR Accel", accel_id)?;
        if !accel_types.contains(&accel_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTraceRayKHR Accel operand %{accel_id} type %{accel_ty} must be OpTypeAccelerationStructureKHR"
                ),
            ));
        }
        for (label, id) in [
            ("RayFlags", flags_id),
            ("CullMask", cull_id),
            ("SBTOffset", sbt_off_id),
            ("SBTStride", sbt_stride_id),
            ("MissIndex", miss_id),
        ] {
            let ty = require_id_type(&format!("OpTraceRayKHR {label}"), id)?;
            if !is_scalar_i32_any(ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpTraceRayKHR {label} operand %{id} type %{ty} must be scalar 32-bit integer"
                    ),
                ));
            }
        }
        for (label, id) in [("RayOrigin", origin_id), ("RayDirection", dir_id)] {
            let ty = require_id_type(&format!("OpTraceRayKHR {label}"), id)?;
            if !is_vec_f32(ty, 3) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("OpTraceRayKHR {label} operand %{id} type %{ty} must be vec3 of f32"),
                ));
            }
        }
        for (label, id) in [("Tmin", tmin_id), ("Tmax", tmax_id)] {
            let ty = require_id_type(&format!("OpTraceRayKHR {label}"), id)?;
            if !is_scalar_f32(ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("OpTraceRayKHR {label} operand %{id} type %{ty} must be scalar f32"),
                ));
            }
        }
        let payload_ty = require_id_type("OpTraceRayKHR Payload", payload_id)?;
        let Some(&(payload_sc, _)) = pointer_types.get(&payload_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTraceRayKHR Payload operand %{payload_id} type %{payload_ty} must be OpTypePointer"
                ),
            ));
        };
        if !matches!(payload_sc, SC_RAY_PAYLOAD_KHR | SC_INCOMING_RAY_PAYLOAD_KHR) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTraceRayKHR Payload operand %{payload_id} must use RayPayloadKHR (5338) or IncomingRayPayloadKHR (5342) storage class (got {payload_sc})"
                ),
            ));
        }
    }
    for rq in pending_ray_query_checks {
        let op_name = match rq.op {
            OP_RAY_QUERY_INITIALIZE_KHR => "OpRayQueryInitializeKHR",
            OP_RAY_QUERY_TERMINATE_KHR => "OpRayQueryTerminateKHR",
            OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR => "OpRayQueryConfirmIntersectionKHR",
            OP_RAY_QUERY_PROCEED_KHR => "OpRayQueryProceedKHR",
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR => "OpRayQueryGetIntersectionTypeKHR",
            OP_RAY_QUERY_GET_INTERSECTION_T_KHR => "OpRayQueryGetIntersectionTKHR",
            OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR => {
                "OpRayQueryGetIntersectionBarycentricsKHR"
            }
            _ => "OpRayQueryKHR",
        };
        if let Some(res_ty) = rq.res_ty {
            require_defined_id("result type", res_ty)?;
        }
        require_rq_ptr(op_name, rq.rq_id)?;
        match rq.op {
            OP_RAY_QUERY_INITIALIZE_KHR => {
                let accel_id = rq.args[0];
                let flags_id = rq.args[1];
                let cull_id = rq.args[2];
                let origin_id = rq.args[3];
                let tmin_id = rq.args[4];
                let dir_id = rq.args[5];
                let tmax_id = rq.args[6];
                let accel_ty = require_id_type("OpRayQueryInitializeKHR Accel", accel_id)?;
                if !accel_types.contains(&accel_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpRayQueryInitializeKHR Accel operand %{accel_id} type %{accel_ty} must be OpTypeAccelerationStructureKHR"
                        ),
                    ));
                }
                for (label, id) in [("RayFlags", flags_id), ("CullMask", cull_id)] {
                    let ty = require_id_type(&format!("OpRayQueryInitializeKHR {label}"), id)?;
                    if !is_scalar_i32_any(ty) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpRayQueryInitializeKHR {label} operand %{id} type %{ty} must be scalar 32-bit integer"
                            ),
                        ));
                    }
                }
                for (label, id) in [("RayOrigin", origin_id), ("RayDirection", dir_id)] {
                    let ty = require_id_type(&format!("OpRayQueryInitializeKHR {label}"), id)?;
                    if !is_vec_f32(ty, 3) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpRayQueryInitializeKHR {label} operand %{id} type %{ty} must be vec3 of f32"
                            ),
                        ));
                    }
                }
                for (label, id) in [("TMin", tmin_id), ("TMax", tmax_id)] {
                    let ty = require_id_type(&format!("OpRayQueryInitializeKHR {label}"), id)?;
                    if !is_scalar_f32(ty) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpRayQueryInitializeKHR {label} operand %{id} type %{ty} must be scalar f32"
                            ),
                        ));
                    }
                }
            }
            OP_RAY_QUERY_PROCEED_KHR => {
                let res_ty = rq.res_ty.expect("proceed result type");
                let res_id = rq.res_id.expect("proceed result id");
                if !bool_types.contains(&res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpRayQueryProceedKHR %{res_id} result type %{res_ty} must be scalar OpTypeBool"
                        ),
                    ));
                }
            }
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_T_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR => {
                let res_ty = rq.res_ty.expect("intersection result type");
                let res_id = rq.res_id.expect("intersection result id");
                let inter_id = rq.args[0];
                let inter_ty = require_id_type(&format!("{op_name} Intersection"), inter_id)?;
                if !is_scalar_i32_any(inter_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} Intersection operand %{inter_id} type %{inter_ty} must be scalar 32-bit integer"
                        ),
                    ));
                }
                let ok_res = match rq.op {
                    OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR => is_scalar_i32_any(res_ty),
                    OP_RAY_QUERY_GET_INTERSECTION_T_KHR => is_scalar_f32(res_ty),
                    OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR => is_vec_f32(res_ty, 2),
                    _ => true,
                };
                if !ok_res {
                    let expected = match rq.op {
                        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR => "scalar 32-bit integer",
                        OP_RAY_QUERY_GET_INTERSECTION_T_KHR => "scalar f32",
                        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR => "vec2 of f32",
                        _ => "valid type",
                    };
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("{op_name} %{res_id} result type %{res_ty} must be {expected}"),
                    ));
                }
            }
            _ => {}
        }
    }
    for mc in pending_mesh_op_checks {
        let op_name = if mc.op == OP_EMIT_MESH_TASKS_EXT {
            "OpEmitMeshTasksEXT"
        } else {
            "OpSetMeshOutputsEXT"
        };
        for (i, &cnt_id) in mc.counts.iter().enumerate() {
            let cnt_ty = require_id_type(&format!("{op_name} count[{i}]"), cnt_id)?;
            if !is_scalar_i32_any(cnt_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} count operand[{i}] %{cnt_id} type %{cnt_ty} must be scalar 32-bit integer"
                    ),
                ));
            }
        }
        if let Some(payload_id) = mc.payload {
            let payload_ty = require_id_type("OpEmitMeshTasksEXT Payload", payload_id)?;
            let Some(&(payload_sc, _)) = pointer_types.get(&payload_ty) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpEmitMeshTasksEXT Payload operand %{payload_id} type %{payload_ty} must be OpTypePointer"
                    ),
                ));
            };
            if payload_sc != SC_TASK_PAYLOAD_WORKGROUP_EXT {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpEmitMeshTasksEXT Payload operand %{payload_id} must use TaskPayloadWorkgroupEXT (5402) storage class (got {payload_sc})"
                    ),
                ));
            }
        }
    }
    // Entry #518 Rule B: OpExtInst Set declaration and GLSL.std.450 opcode/arity/type hygiene.
    for ec in pending_ext_inst_checks {
        require_defined_id("result type", ec.res_ty)?;
        if !ext_inst_import_ids.contains(&ec.set_id) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpExtInst %{} Set operand %{} does not refer to a declared OpExtInstImport",
                    ec.res_id, ec.set_id
                ),
            ));
        }
        if !glsl_ext_ids.contains(&ec.set_id) {
            continue;
        }
        let check_arity = |want: usize| -> Result<(), AlError> {
            if ec.args.len() != want {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "GLSL.std.450 opcode {} %{} requires {} operand(s) (got {})",
                        ec.inst,
                        ec.res_id,
                        want,
                        ec.args.len()
                    ),
                ));
            }
            Ok(())
        };
        let is_square_float_matrix = |ty_id: u32| -> Option<u32> {
            let &(col_ty, cols) = matrix_types.get(&ty_id)?;
            let &(elem_ty, rows) = vec_types.get(&col_ty)?;
            (rows == cols && float_types.contains_key(&elem_ty)).then_some(elem_ty)
        };
        match ec.inst {
            GLSL_STD_450_ROUND
            | GLSL_STD_450_ROUND_EVEN
            | GLSL_STD_450_TRUNC
            | GLSL_STD_450_FABS
            | GLSL_STD_450_FSIGN
            | GLSL_STD_450_FLOOR
            | GLSL_STD_450_CEIL
            | GLSL_STD_450_FRACT
            | GLSL_STD_450_RADIANS
            | GLSL_STD_450_DEGREES
            | GLSL_STD_450_SIN
            | GLSL_STD_450_COS
            | GLSL_STD_450_TAN
            | GLSL_STD_450_ASIN
            | GLSL_STD_450_ACOS
            | GLSL_STD_450_ATAN
            | GLSL_STD_450_SINH
            | GLSL_STD_450_COSH
            | GLSL_STD_450_TANH
            | GLSL_STD_450_EXP
            | GLSL_STD_450_LOG
            | GLSL_STD_450_EXP2
            | GLSL_STD_450_LOG2
            | GLSL_STD_450_SQRT
            | GLSL_STD_450_INVERSE_SQRT
            | GLSL_STD_450_NORMALIZE => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 unary float arg0", ec.args[0])?;
                if !matches!(numeric_shape(ec.res_ty), Some((true, _, _))) || a0_ty != ec.res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} requires matching scalar/vector float result and operand (res %{}, arg0 %{a0_ty})",
                            ec.inst, ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_SABS | GLSL_STD_450_SSIGN => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 unary int arg0", ec.args[0])?;
                let (Some((false, rw, rc)), Some((false, aw, ac))) =
                    (numeric_shape(ec.res_ty), numeric_shape(a0_ty))
                else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} requires scalar/vector integer result and operand (res %{}, arg0 %{a0_ty})",
                            ec.inst, ec.res_id, ec.res_ty
                        ),
                    ));
                };
                if rw != aw || rc != ac {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} integer shape mismatch (res {rc}x{rw}, arg0 {ac}x{aw})",
                            ec.inst, ec.res_id
                        ),
                    ));
                }
            }
            GLSL_STD_450_FIND_I_LSB | GLSL_STD_450_FIND_S_MSB | GLSL_STD_450_FIND_U_MSB => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 Find* arg0", ec.args[0])?;
                let (Some((false, 32, rc)), Some((false, 32, ac))) =
                    (numeric_shape(ec.res_ty), numeric_shape(a0_ty))
                else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} requires scalar/vector 32-bit integer result and operand (res %{}, arg0 %{a0_ty})",
                            ec.inst, ec.res_id, ec.res_ty
                        ),
                    ));
                };
                if rc != ac {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} component count mismatch (res {rc}, arg0 {ac})",
                            ec.inst, ec.res_id
                        ),
                    ));
                }
            }
            GLSL_STD_450_POW | GLSL_STD_450_FMIN | GLSL_STD_450_FMAX | GLSL_STD_450_STEP
            | GLSL_STD_450_REFLECT => {
                check_arity(2)?;
                let a0_ty = require_id_type("GLSL.std.450 binary float arg0", ec.args[0])?;
                let a1_ty = require_id_type("GLSL.std.450 binary float arg1", ec.args[1])?;
                if !matches!(numeric_shape(ec.res_ty), Some((true, _, _)))
                    || a0_ty != ec.res_ty
                    || a1_ty != ec.res_ty
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} requires matching scalar/vector float result and operands (res %{}, arg0 %{a0_ty}, arg1 %{a1_ty})",
                            ec.inst, ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_UMIN | GLSL_STD_450_SMIN | GLSL_STD_450_UMAX | GLSL_STD_450_SMAX => {
                check_arity(2)?;
                let a0_ty = require_id_type("GLSL.std.450 binary int arg0", ec.args[0])?;
                let a1_ty = require_id_type("GLSL.std.450 binary int arg1", ec.args[1])?;
                let (Some((false, rw, rc)), Some((false, w0, c0)), Some((false, w1, c1))) = (
                    numeric_shape(ec.res_ty),
                    numeric_shape(a0_ty),
                    numeric_shape(a1_ty),
                ) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} requires scalar/vector integer result and operands (res %{}, arg0 %{a0_ty}, arg1 %{a1_ty})",
                            ec.inst, ec.res_id, ec.res_ty
                        ),
                    ));
                };
                if rw != w0 || rw != w1 || rc != c0 || rc != c1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} integer shape mismatch (res {rc}x{rw}, arg0 {c0}x{w0}, arg1 {c1}x{w1})",
                            ec.inst, ec.res_id
                        ),
                    ));
                }
            }
            GLSL_STD_450_FCLAMP
            | GLSL_STD_450_FMIX
            | GLSL_STD_450_SMOOTH_STEP
            | GLSL_STD_450_FMA => {
                check_arity(3)?;
                let a0_ty = require_id_type("GLSL.std.450 ternary float arg0", ec.args[0])?;
                let a1_ty = require_id_type("GLSL.std.450 ternary float arg1", ec.args[1])?;
                let a2_ty = require_id_type("GLSL.std.450 ternary float arg2", ec.args[2])?;
                if !matches!(numeric_shape(ec.res_ty), Some((true, _, _)))
                    || a0_ty != ec.res_ty
                    || a1_ty != ec.res_ty
                    || a2_ty != ec.res_ty
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} requires matching scalar/vector float result and operands (res %{}, arg0 %{a0_ty}, arg1 %{a1_ty}, arg2 %{a2_ty})",
                            ec.inst, ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_UCLAMP | GLSL_STD_450_SCLAMP => {
                check_arity(3)?;
                let a0_ty = require_id_type("GLSL.std.450 ternary int arg0", ec.args[0])?;
                let a1_ty = require_id_type("GLSL.std.450 ternary int arg1", ec.args[1])?;
                let a2_ty = require_id_type("GLSL.std.450 ternary int arg2", ec.args[2])?;
                let (
                    Some((false, rw, rc)),
                    Some((false, w0, c0)),
                    Some((false, w1, c1)),
                    Some((false, w2, c2)),
                ) = (
                    numeric_shape(ec.res_ty),
                    numeric_shape(a0_ty),
                    numeric_shape(a1_ty),
                    numeric_shape(a2_ty),
                )
                else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} requires scalar/vector integer result and operands (res %{}, arg0 %{a0_ty}, arg1 %{a1_ty}, arg2 %{a2_ty})",
                            ec.inst, ec.res_id, ec.res_ty
                        ),
                    ));
                };
                if rw != w0 || rw != w1 || rw != w2 || rc != c0 || rc != c1 || rc != c2 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 opcode {} %{} integer shape mismatch",
                            ec.inst, ec.res_id
                        ),
                    ));
                }
            }
            GLSL_STD_450_DETERMINANT => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 Determinant arg0", ec.args[0])?;
                let Some(elem_ty) = is_square_float_matrix(a0_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Determinant %{} operand type %{a0_ty} must be a square float matrix",
                            ec.res_id
                        ),
                    ));
                };
                if ec.res_ty != elem_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Determinant %{} result type %{} must match matrix scalar float element type %{elem_ty}",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_MATRIX_INVERSE => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 MatrixInverse arg0", ec.args[0])?;
                if is_square_float_matrix(a0_ty).is_none() {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 MatrixInverse %{} operand type %{a0_ty} must be a square float matrix",
                            ec.res_id
                        ),
                    ));
                }
                if ec.res_ty != a0_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 MatrixInverse %{} result type %{} must match operand matrix type %{a0_ty}",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_LENGTH => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 Length arg0", ec.args[0])?;
                let Some((true, w, _)) = numeric_shape(a0_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Length %{} operand type %{a0_ty} must be scalar/vector float",
                            ec.res_id
                        ),
                    ));
                };
                if float_types.get(&ec.res_ty).copied() != Some(w) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Length %{} result type %{} must be scalar {w}-bit float",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_DISTANCE => {
                check_arity(2)?;
                let a0_ty = require_id_type("GLSL.std.450 Distance arg0", ec.args[0])?;
                let a1_ty = require_id_type("GLSL.std.450 Distance arg1", ec.args[1])?;
                let Some((true, w, _)) = numeric_shape(a0_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Distance %{} operand types %{a0_ty}, %{a1_ty} must be matching scalar/vector float",
                            ec.res_id
                        ),
                    ));
                };
                if a0_ty != a1_ty || float_types.get(&ec.res_ty).copied() != Some(w) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Distance %{} requires matching float operands and scalar {w}-bit float result (res %{}, arg0 %{a0_ty}, arg1 %{a1_ty})",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_CROSS => {
                check_arity(2)?;
                let a0_ty = require_id_type("GLSL.std.450 Cross arg0", ec.args[0])?;
                let a1_ty = require_id_type("GLSL.std.450 Cross arg1", ec.args[1])?;
                if !matches!(numeric_shape(ec.res_ty), Some((true, _, 3)))
                    || a0_ty != ec.res_ty
                    || a1_ty != ec.res_ty
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Cross %{} requires matching 3-component float vectors (res %{}, arg0 %{a0_ty}, arg1 %{a1_ty})",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_REFRACT => {
                check_arity(3)?;
                let a0_ty = require_id_type("GLSL.std.450 Refract I", ec.args[0])?;
                let a1_ty = require_id_type("GLSL.std.450 Refract N", ec.args[1])?;
                let a2_ty = require_id_type("GLSL.std.450 Refract eta", ec.args[2])?;
                let Some((true, w, _)) = numeric_shape(ec.res_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Refract %{} result type %{} must be scalar/vector float",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                };
                if a0_ty != ec.res_ty || a1_ty != ec.res_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Refract %{} I/N operand types (%{a0_ty}, %{a1_ty}) must match result type %{}",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
                if float_types.get(&a2_ty).copied() != Some(w) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Refract %{} eta operand type %{a2_ty} must be scalar {w}-bit float",
                            ec.res_id
                        ),
                    ));
                }
            }
            GLSL_STD_450_LDEXP => {
                check_arity(2)?;
                let x_ty = require_id_type("GLSL.std.450 Ldexp x", ec.args[0])?;
                let exp_ty = require_id_type("GLSL.std.450 Ldexp exp", ec.args[1])?;
                let Some((true, _, xc)) = numeric_shape(x_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Ldexp %{} x operand type %{x_ty} must be scalar/vector float",
                            ec.res_id
                        ),
                    ));
                };
                if ec.res_ty != x_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Ldexp %{} result type %{} must match x operand type %{x_ty}",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
                if !matches!(numeric_shape(exp_ty), Some((false, _, ec_c)) if ec_c == xc) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 Ldexp %{} exp operand type %{exp_ty} must be scalar/vector int with {xc} component(s)",
                            ec.res_id
                        ),
                    ));
                }
            }
            GLSL_STD_450_PACK_HALF_2X16 => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 PackHalf2x16 arg0", ec.args[0])?;
                if !is_scalar_i32_any(ec.res_ty) || !is_vec_f32(a0_ty, 2) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 PackHalf2x16 %{} requires vec2<f32> operand and scalar 32-bit int result (res %{}, arg0 %{a0_ty})",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_UNPACK_HALF_2X16 => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 UnpackHalf2x16 arg0", ec.args[0])?;
                if !is_vec_f32(ec.res_ty, 2) || !is_scalar_i32_any(a0_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 UnpackHalf2x16 %{} requires scalar 32-bit int operand and vec2<f32> result (res %{}, arg0 %{a0_ty})",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_PACK_DOUBLE_2X32 => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 PackDouble2x32 arg0", ec.args[0])?;
                if float_types.get(&ec.res_ty).copied() != Some(64)
                    || !matches!(numeric_shape(a0_ty), Some((false, 32, 2)))
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 PackDouble2x32 %{} requires vec2<u32> operand and f64 result (res %{}, arg0 %{a0_ty})",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_UNPACK_DOUBLE_2X32 => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 UnpackDouble2x32 arg0", ec.args[0])?;
                if !matches!(numeric_shape(ec.res_ty), Some((false, 32, 2)))
                    || float_types.get(&a0_ty).copied() != Some(64)
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 UnpackDouble2x32 %{} requires f64 operand and vec2<u32> result (res %{}, arg0 %{a0_ty})",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                }
            }
            GLSL_STD_450_MODF_STRUCT => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 ModfStruct arg0", ec.args[0])?;
                if !matches!(numeric_shape(a0_ty), Some((true, _, _))) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 ModfStruct %{} operand type %{a0_ty} must be scalar/vector float",
                            ec.res_id
                        ),
                    ));
                }
                let Some(members) = struct_member_types.get(&ec.res_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 ModfStruct %{} result type %{} must be OpTypeStruct",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                };
                if members.len() != 2 || members[0] != a0_ty || members[1] != a0_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 ModfStruct %{} result struct must have 2 members matching operand type %{a0_ty}",
                            ec.res_id
                        ),
                    ));
                }
            }
            GLSL_STD_450_FREXP_STRUCT => {
                check_arity(1)?;
                let a0_ty = require_id_type("GLSL.std.450 FrexpStruct arg0", ec.args[0])?;
                let Some((true, _, xc)) = numeric_shape(a0_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 FrexpStruct %{} operand type %{a0_ty} must be scalar/vector float",
                            ec.res_id
                        ),
                    ));
                };
                let Some(members) = struct_member_types.get(&ec.res_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 FrexpStruct %{} result type %{} must be OpTypeStruct",
                            ec.res_id, ec.res_ty
                        ),
                    ));
                };
                if members.len() != 2
                    || members[0] != a0_ty
                    || !matches!(numeric_shape(members[1]), Some((false, 32, ec_c)) if ec_c == xc)
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "GLSL.std.450 FrexpStruct %{} result struct must be {{ %{a0_ty}, i32x{xc} }}",
                            ec.res_id
                        ),
                    ));
                }
            }
            _ => {}
        }
    }
    for (ac_op, res_ty, res_id, base_id, indices) in pending_access_chain_checks {
        let op_name = if ac_op == OP_IN_BOUNDS_ACCESS_CHAIN {
            "OpInBoundsAccessChain"
        } else {
            "OpAccessChain"
        };
        let Some(&base_ptr_ty) = id_types.get(&base_id) else {
            if base_id == 0 || base_id >= bound || !defined_ids.contains(&base_id) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "function body references undefined operand ID %{base_id} (bound={bound})"
                    ),
                ));
            }
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} %{res_id} Base operand %{base_id} has unknown type"),
            ));
        };
        let Some(&(base_sc, mut cur_ty)) = pointer_types.get(&base_ptr_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} Base operand %{base_id} type %{base_ptr_ty} must be OpTypePointer"
                ),
            ));
        };
        let Some(&(res_sc, res_pointee)) = pointer_types.get(&res_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} %{res_id} Result Type %{res_ty} must be OpTypePointer"),
            ));
        };
        if res_sc != base_sc {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} storage class mismatch: Base %{base_id} has storage class {base_sc}, Result Type %{res_ty} has storage class {res_sc}"
                ),
            ));
        }
        for (idx_pos, &idx_id) in indices.iter().enumerate() {
            if let Some(members) = struct_member_types.get(&cur_ty) {
                let Some(&(val, is_neg)) = int_const_vals.get(&idx_id) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeStruct %{cur_ty} must be a scalar integer OpConstant (32-bit)"
                        ),
                    ));
                };
                let idx_ty = id_types.get(&idx_id).copied().unwrap_or(0);
                if int_types.get(&idx_ty).copied() != Some(32) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeStruct %{cur_ty} must have 32-bit integer type (got %{idx_ty})"
                        ),
                    ));
                }
                if is_neg || val >= members.len() as u64 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] constant id %{idx_id} (value {val}, negative={is_neg}) out of bounds for OpTypeStruct %{cur_ty} ({} member(s))",
                            members.len()
                        ),
                    ));
                }
                cur_ty = members[val as usize];
            } else if let Some(&(elem_ty, comp_count)) = vec_types.get(&cur_ty) {
                let Some(&idx_ty) = id_types.get(&idx_id) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeVector %{cur_ty} has unknown type"
                        ),
                    ));
                };
                if !int_types.contains_key(&idx_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeVector %{cur_ty} must have scalar OpTypeInt type (got %{idx_ty})"
                        ),
                    ));
                }
                if let Some(&(val, is_neg)) = int_const_vals.get(&idx_id) {
                    if is_neg || val >= u64::from(comp_count) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "{op_name} %{res_id} index[{idx_pos}] constant id %{idx_id} (value {val}, negative={is_neg}) out of bounds for OpTypeVector %{cur_ty} ({comp_count} component(s))"
                            ),
                        ));
                    }
                }
                cur_ty = elem_ty;
            } else if let Some(&(col_ty, col_count)) = matrix_types.get(&cur_ty) {
                let Some(&idx_ty) = id_types.get(&idx_id) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeMatrix %{cur_ty} has unknown type"
                        ),
                    ));
                };
                if !int_types.contains_key(&idx_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeMatrix %{cur_ty} must have scalar OpTypeInt type (got %{idx_ty})"
                        ),
                    ));
                }
                if let Some(&(val, is_neg)) = int_const_vals.get(&idx_id) {
                    if is_neg || val >= u64::from(col_count) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "{op_name} %{res_id} index[{idx_pos}] constant id %{idx_id} (value {val}, negative={is_neg}) out of bounds for OpTypeMatrix %{cur_ty} ({col_count} column(s))"
                            ),
                        ));
                    }
                }
                cur_ty = col_ty;
            } else if let Some(&len_const_id) = array_length_ids.get(&cur_ty) {
                let Some(&idx_ty) = id_types.get(&idx_id) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeArray %{cur_ty} has unknown type"
                        ),
                    ));
                };
                if !int_types.contains_key(&idx_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeArray %{cur_ty} must have scalar OpTypeInt type (got %{idx_ty})"
                        ),
                    ));
                }
                if let (Some(&(val, is_neg)), Some(&(arr_len, len_neg))) = (
                    int_const_vals.get(&idx_id),
                    int_const_vals.get(&len_const_id),
                ) {
                    if !len_neg && (is_neg || val >= arr_len) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "{op_name} %{res_id} index[{idx_pos}] constant id %{idx_id} (value {val}, negative={is_neg}) out of bounds for OpTypeArray %{cur_ty} ({arr_len} element(s))"
                            ),
                        ));
                    }
                }
                let Some(&elem_ty) = array_elem_types.get(&cur_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} OpTypeArray %{cur_ty} has unknown element type"
                        ),
                    ));
                };
                cur_ty = elem_ty;
            } else if let Some(&elem_ty) = array_elem_types.get(&cur_ty) {
                let Some(&idx_ty) = id_types.get(&idx_id) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeRuntimeArray %{cur_ty} has unknown type"
                        ),
                    ));
                };
                if !int_types.contains_key(&idx_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] id %{idx_id} into OpTypeRuntimeArray %{cur_ty} must have scalar OpTypeInt type (got %{idx_ty})"
                        ),
                    ));
                }
                cur_ty = elem_ty;
            } else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} index[{idx_pos}] out of bounds: cannot index non-composite type %{cur_ty}"
                    ),
                ));
            }
        }
        if cur_ty != res_pointee {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} result pointee type mismatch: walked type is %{cur_ty}, Result Type %{res_ty} points to %{res_pointee}"
                ),
            ));
        }
    }
    for CompositeCheck {
        op: comp_op,
        res_ty,
        res_id,
        comp_id,
        insert_obj_id,
        indices,
    } in pending_composite_checks
    {
        let op_name = if comp_op == OP_COMPOSITE_INSERT {
            "OpCompositeInsert"
        } else {
            "OpCompositeExtract"
        };
        let Some(&comp_ty) = id_types.get(&comp_id) else {
            if comp_id == 0 || comp_id >= bound || !defined_ids.contains(&comp_id) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "function body references undefined operand ID %{comp_id} (bound={bound})"
                    ),
                ));
            }
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} %{res_id} Composite operand %{comp_id} has unknown type"),
            ));
        };
        let mut cur_ty = comp_ty;
        for (idx_pos, &lit_idx) in indices.iter().enumerate() {
            if let Some(members) = struct_member_types.get(&cur_ty) {
                if lit_idx as usize >= members.len() {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] literal {lit_idx} out of bounds for OpTypeStruct %{cur_ty} ({} member(s))",
                            members.len()
                        ),
                    ));
                }
                cur_ty = members[lit_idx as usize];
            } else if let Some(&(elem_ty, comp_count)) = vec_types.get(&cur_ty) {
                if lit_idx >= comp_count {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] literal {lit_idx} out of bounds for OpTypeVector %{cur_ty} ({comp_count} component(s))"
                        ),
                    ));
                }
                cur_ty = elem_ty;
            } else if let Some(&(col_ty, col_count)) = matrix_types.get(&cur_ty) {
                if lit_idx >= col_count {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} index[{idx_pos}] literal {lit_idx} out of bounds for OpTypeMatrix %{cur_ty} ({col_count} column(s))"
                        ),
                    ));
                }
                cur_ty = col_ty;
            } else if let Some(&len_const_id) = array_length_ids.get(&cur_ty) {
                if let Some(&(arr_len, len_neg)) = int_const_vals.get(&len_const_id) {
                    if !len_neg && u64::from(lit_idx) >= arr_len {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "{op_name} %{res_id} index[{idx_pos}] literal {lit_idx} out of bounds for OpTypeArray %{cur_ty} ({arr_len} element(s))"
                            ),
                        ));
                    }
                }
                let Some(&elem_ty) = array_elem_types.get(&cur_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} OpTypeArray %{cur_ty} has unknown element type"
                        ),
                    ));
                };
                cur_ty = elem_ty;
            } else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} index[{idx_pos}] out of bounds: cannot index non-composite type %{cur_ty}"
                    ),
                ));
            }
        }
        if comp_op == OP_COMPOSITE_EXTRACT {
            if cur_ty != res_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} result type mismatch: extracted type is %{cur_ty}, declared result type is %{res_ty}"
                    ),
                ));
            }
        } else {
            if comp_ty != res_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} result type mismatch: composite type is %{comp_ty}, declared result type is %{res_ty}"
                    ),
                ));
            }
            if let Some(obj_id) = insert_obj_id {
                let Some(&obj_ty) = id_types.get(&obj_id) else {
                    if obj_id == 0 || obj_id >= bound || !defined_ids.contains(&obj_id) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "function body references undefined operand ID %{obj_id} (bound={bound})"
                            ),
                        ));
                    }
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("{op_name} %{res_id} Object operand %{obj_id} has unknown type"),
                    ));
                };
                if obj_ty != cur_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} object type mismatch: element type at index path is %{cur_ty}, inserted object %{obj_id} has type %{obj_ty}"
                        ),
                    ));
                }
            }
        }
    }
    for (fn_id, iface_ids) in pending_entry_point_checks {
        if !declared_functions.contains_key(&fn_id) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpEntryPoint function ID %{fn_id} is not a declared OpFunction"),
            ));
        }
        let mut seen_iface: BTreeSet<u32> = BTreeSet::new();
        for iface_id in iface_ids {
            if !seen_iface.insert(iface_id) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpEntryPoint for function %{fn_id} lists duplicate interface ID %{iface_id}"
                    ),
                ));
            }
            let Some(&(_, sc)) = var_ptr_types.get(&iface_id) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("OpEntryPoint interface ID %{iface_id} is not a declared OpVariable"),
                ));
            };
            if sc == SC_FUNCTION {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpEntryPoint interface ID %{iface_id} cannot use Function storage class"
                    ),
                ));
            }
        }
    }
    let mut entry_point_models: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &(ep_model, ep_fn_id) in &entry_points {
        entry_point_models
            .entry(ep_fn_id)
            .or_default()
            .push(ep_model);
    }
    for (is_id, em_ops) in pending_exec_mode_checks {
        let op_name = if is_id {
            "OpExecutionModeId"
        } else {
            "OpExecutionMode"
        };
        let target_fn = em_ops[0];
        let mode = em_ops[1];
        let Some(models) = entry_point_models.get(&target_fn) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} target %{target_fn} is not a declared OpEntryPoint function ID"),
            ));
        };
        for &model in models {
            match mode {
                EXEC_MODE_LOCAL_SIZE | EXEC_MODE_LOCAL_SIZE_ID
                    if !matches!(
                        model,
                        EXEC_MODEL_GL_COMPUTE
                            | EXEC_MODEL_KERNEL
                            | EXEC_MODEL_TASK_EXT
                            | EXEC_MODEL_MESH_EXT
                            | EXEC_MODEL_TASK_NV
                            | EXEC_MODEL_MESH_NV
                    ) =>
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} LocalSize/LocalSizeId is not valid for ExecutionModel {model} on entry point %{target_fn}"
                        ),
                    ));
                }
                EXEC_MODE_ORIGIN_UPPER_LEFT
                | EXEC_MODE_ORIGIN_LOWER_LEFT
                | EXEC_MODE_EARLY_FRAGMENT_TESTS
                | EXEC_MODE_DEPTH_REPLACING
                | EXEC_MODE_DEPTH_GREATER
                | EXEC_MODE_DEPTH_LESS
                | EXEC_MODE_DEPTH_UNCHANGED
                | EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT
                    if model != EXEC_MODEL_FRAGMENT =>
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} mode {mode} is only valid in Fragment execution model (got ExecutionModel {model} on entry point %{target_fn})"
                        ),
                    ));
                }
                EXEC_MODE_INVOCATIONS if model != EXEC_MODEL_GEOMETRY => {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} Invocations is only valid in Geometry execution model (got ExecutionModel {model} on entry point %{target_fn})"
                        ),
                    ));
                }
                EXEC_MODE_OUTPUT_VERTICES
                    if !matches!(
                        model,
                        EXEC_MODEL_GEOMETRY
                            | EXEC_MODEL_TESSELLATION_CONTROL
                            | EXEC_MODEL_MESH_EXT
                            | EXEC_MODEL_MESH_NV
                    ) =>
                {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} OutputVertices is not valid for ExecutionModel {model} on entry point %{target_fn}"
                        ),
                    ));
                }
                _ => {}
            }
        }
    }
    for (ptr_ty, pointee_ty) in pending_type_pointer_checks {
        if !declared_type_ids.contains(&pointee_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypePointer %{ptr_ty} pointee type %{pointee_ty} is not a declared type"
                ),
            ));
        }
        if fn_types.contains_key(&pointee_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypePointer %{ptr_ty} pointee type %{pointee_ty} cannot be OpTypeFunction"
                ),
            ));
        }
    }
    for (fn_ty, ret_ty, param_tys) in pending_type_function_checks {
        if !declared_type_ids.contains(&ret_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTypeFunction %{fn_ty} return type %{ret_ty} is not a declared type"),
            ));
        }
        if fn_types.contains_key(&ret_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTypeFunction %{fn_ty} return type %{ret_ty} cannot be OpTypeFunction"),
            ));
        }
        for (pi, &param_ty) in param_tys.iter().enumerate() {
            if !declared_type_ids.contains(&param_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpTypeFunction %{fn_ty} parameter[{pi}] type %{param_ty} is not a declared type"
                    ),
                ));
            }
            if fn_types.contains_key(&param_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpTypeFunction %{fn_ty} parameter[{pi}] type %{param_ty} cannot be OpTypeFunction"
                    ),
                ));
            }
        }
    }
    for (struct_ty, member_tys) in pending_type_struct_checks {
        let member_count = member_tys.len();
        for (mi, &member_ty) in member_tys.iter().enumerate() {
            if !declared_type_ids.contains(&member_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpTypeStruct %{struct_ty} member[{mi}] type %{member_ty} is not a declared type"
                    ),
                ));
            }
            if void_types.contains(&member_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpTypeStruct %{struct_ty} member[{mi}] type %{member_ty} cannot be OpTypeVoid"
                    ),
                ));
            }
            if fn_types.contains_key(&member_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpTypeStruct %{struct_ty} member[{mi}] type %{member_ty} cannot be OpTypeFunction"
                    ),
                ));
            }
            if runtime_array_types.contains(&member_ty) && mi + 1 != member_count {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpTypeStruct %{struct_ty} member[{mi}] OpTypeRuntimeArray %{member_ty} must be the last member"
                    ),
                ));
            }
        }
    }
    for (img_ty, sampled_ty, dim, arrayed, sampled) in pending_type_image_checks {
        let valid_sampled_ty = float_types.contains_key(&sampled_ty)
            || int_types.contains_key(&sampled_ty)
            || void_types.contains(&sampled_ty);
        if !valid_sampled_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeImage %{img_ty} SampledType %{sampled_ty} must be OpTypeFloat, OpTypeInt, or OpTypeVoid"
                ),
            ));
        }
        if dim > 6 {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTypeImage %{img_ty} has invalid Dim {dim} (expected 0..=6)"),
            ));
        }
        if sampled > 2 {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTypeImage %{img_ty} has invalid Sampled value {sampled} (expected 0, 1, or 2)"),
            ));
        }
        if dim == 3 && arrayed == 1 && !(has_sampled_cube_array_cap || has_image_cube_array_cap) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeImage %{img_ty} with Dim Cube and Arrayed=1 requires OpCapability SampledCubeArray (45) or ImageCubeArray (34)"
                ),
            ));
        }
        if dim == 5 && !(has_sampled_buffer_cap || has_image_buffer_cap) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeImage %{img_ty} with Dim Buffer requires OpCapability SampledBuffer (46) or ImageBuffer (47)"
                ),
            ));
        }
    }
    for (si_ty, img_ty) in pending_type_sampled_image_checks {
        if !image_types.contains_key(&img_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTypeSampledImage %{si_ty} wrapped type %{img_ty} must be OpTypeImage"),
            ));
        }
    }
    for (res_ty, res_id, operand_id) in pending_copy_object_checks {
        let Some(&op_ty) = id_types.get(&operand_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpCopyObject %{res_id} operand %{operand_id} has unknown type"),
            ));
        };
        if op_ty != res_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpCopyObject %{res_id} result type %{res_ty} does not match operand %{operand_id} type %{op_ty}"
                ),
            ));
        }
    }
    for (res_ty, res_id, vec1_id, vec2_id, selectors) in pending_vector_shuffle_checks {
        let Some(&(res_elem_ty, res_len)) = vec_types.get(&res_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpVectorShuffle %{res_id} result type %{res_ty} must be OpTypeVector"),
            ));
        };
        let Some(&v1_ty) = id_types.get(&vec1_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpVectorShuffle %{res_id} Vector1 operand %{vec1_id} has unknown type"),
            ));
        };
        let Some(&(v1_elem_ty, v1_len)) = vec_types.get(&v1_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorShuffle %{res_id} Vector1 operand %{vec1_id} type %{v1_ty} must be OpTypeVector"
                ),
            ));
        };
        let Some(&v2_ty) = id_types.get(&vec2_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpVectorShuffle %{res_id} Vector2 operand %{vec2_id} has unknown type"),
            ));
        };
        let Some(&(v2_elem_ty, v2_len)) = vec_types.get(&v2_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorShuffle %{res_id} Vector2 operand %{vec2_id} type %{v2_ty} must be OpTypeVector"
                ),
            ));
        };
        if v1_elem_ty != res_elem_ty || v2_elem_ty != res_elem_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorShuffle %{res_id} component type mismatch: result elem %{res_elem_ty}, Vector1 elem %{v1_elem_ty}, Vector2 elem %{v2_elem_ty}"
                ),
            ));
        }
        if selectors.len() as u32 != res_len {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorShuffle %{res_id} selector count {} does not match result vector width {res_len}",
                    selectors.len()
                ),
            ));
        }
        let max_lanes = v1_len.saturating_add(v2_len);
        for (si, &sel) in selectors.iter().enumerate() {
            if sel != 0xFFFF_FFFF && sel >= max_lanes {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpVectorShuffle %{res_id} selector[{si}] = {sel} out of bounds for combined width {max_lanes}"
                    ),
                ));
            }
        }
    }
    for (res_ty, res_id, constituents) in pending_composite_construct_checks {
        if let Some(&(elem_ty, vec_len)) = vec_types.get(&res_ty) {
            let mut total_lanes = 0u32;
            for (ci, &cid) in constituents.iter().enumerate() {
                let Some(&cty) = id_types.get(&cid) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} has unknown type"
                        ),
                    ));
                };
                if cty == elem_ty {
                    total_lanes = total_lanes.saturating_add(1);
                } else if let Some(&(sub_elem_ty, sub_len)) = vec_types.get(&cty) {
                    if sub_elem_ty != elem_ty {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} vector element type %{sub_elem_ty} does not match result element type %{elem_ty}"
                            ),
                        ));
                    }
                    total_lanes = total_lanes.saturating_add(sub_len);
                } else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} type %{cty} does not match result vector element type %{elem_ty}"
                        ),
                    ));
                }
            }
            if total_lanes != vec_len {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpCompositeConstruct %{res_id} lane count {total_lanes} does not match OpTypeVector %{res_ty} width {vec_len}"
                    ),
                ));
            }
        } else if let Some(&(col_ty, col_count)) = matrix_types.get(&res_ty) {
            if constituents.len() as u32 != col_count {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpCompositeConstruct %{res_id} constituent count {} does not match OpTypeMatrix %{res_ty} column count {col_count}",
                        constituents.len()
                    ),
                ));
            }
            for (ci, &cid) in constituents.iter().enumerate() {
                let Some(&cty) = id_types.get(&cid) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} has unknown type"
                        ),
                    ));
                };
                if cty != col_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} type %{cty} does not match OpTypeMatrix column type %{col_ty}"
                        ),
                    ));
                }
            }
        } else if let Some(members) = struct_member_types.get(&res_ty) {
            if constituents.len() != members.len() {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpCompositeConstruct %{res_id} constituent count {} does not match OpTypeStruct %{res_ty} member count {}",
                        constituents.len(),
                        members.len()
                    ),
                ));
            }
            for (ci, (&cid, &expected_ty)) in constituents.iter().zip(members.iter()).enumerate() {
                let Some(&cty) = id_types.get(&cid) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} has unknown type"
                        ),
                    ));
                };
                if cty != expected_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} type %{cty} does not match OpTypeStruct member[{ci}] type %{expected_ty}"
                        ),
                    ));
                }
            }
        } else if let Some(&len_const_id) = array_length_ids.get(&res_ty) {
            let Some(&elem_ty) = array_elem_types.get(&res_ty) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpCompositeConstruct %{res_id} OpTypeArray %{res_ty} has unknown element type"
                    ),
                ));
            };
            if let Some(&(arr_len, len_neg)) = int_const_vals.get(&len_const_id) {
                if !len_neg && constituents.len() as u64 != arr_len {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent count {} does not match OpTypeArray %{res_ty} length {arr_len}",
                            constituents.len()
                        ),
                    ));
                }
            }
            for (ci, &cid) in constituents.iter().enumerate() {
                let Some(&cty) = id_types.get(&cid) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} has unknown type"
                        ),
                    ));
                };
                if cty != elem_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpCompositeConstruct %{res_id} constituent[{ci}] %{cid} type %{cty} does not match OpTypeArray element type %{elem_ty}"
                        ),
                    ));
                }
            }
        } else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpCompositeConstruct %{res_id} result type %{res_ty} must be a composite type (vector, matrix, struct, or array)"
                ),
            ));
        }
    }
    for (vec_ty, comp_ty, comp_count) in pending_vec_type_checks {
        let is_scalar = bool_types.contains(&comp_ty)
            || int_types.contains_key(&comp_ty)
            || float_types.contains_key(&comp_ty);
        if !is_scalar {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeVector %{vec_ty} component type %{comp_ty} must be a scalar type (OpTypeBool, OpTypeInt, or OpTypeFloat)"
                ),
            ));
        }
        let valid_width =
            (2..=4).contains(&comp_count) || (has_vector16_cap && matches!(comp_count, 8 | 16));
        if !valid_width {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeVector %{vec_ty} component count {comp_count} must be 2..=4 (or 8/16 with Vector16 capability)"
                ),
            ));
        }
    }
    for (mat_ty, col_ty, col_count) in pending_mat_type_checks {
        let Some(&(elem_ty, _)) = vec_types.get(&col_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeMatrix %{mat_ty} column type %{col_ty} must be an OpTypeVector of OpTypeFloat"
                ),
            ));
        };
        if !float_types.contains_key(&elem_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeMatrix %{mat_ty} column vector %{col_ty} component type %{elem_ty} must be OpTypeFloat"
                ),
            ));
        }
        if !(2..=4).contains(&col_count) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTypeMatrix %{mat_ty} column count {col_count} must be 2..=4"),
            ));
        }
    }
    for (op, res_ty, res_id, lit_words, lit_word0) in pending_scalar_const_checks {
        let op_name = if op == OP_SPEC_CONSTANT {
            "OpSpecConstant"
        } else {
            "OpConstant"
        };
        let (bit_width, is_signed_int) = if let Some(&w) = int_types.get(&res_ty) {
            (w, int_signedness.get(&res_ty).copied() == Some(1))
        } else if let Some(&w) = float_types.get(&res_ty) {
            (w, false)
        } else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} result type %{res_ty} must be scalar OpTypeInt or OpTypeFloat"
                ),
            ));
        };
        let expected_words = if bit_width <= 32 {
            1usize
        } else {
            bit_width.div_ceil(32) as usize
        };
        if lit_words != expected_words {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} ({bit_width}-bit type %{res_ty}) requires {expected_words} literal word(s), got {lit_words}"
                ),
            ));
        }
        if bit_width > 0 && bit_width < 32 {
            let low_mask = (1u32 << bit_width) - 1;
            let high_bits = lit_word0 & !low_mask;
            let expected_high = if is_signed_int && ((lit_word0 >> (bit_width - 1)) & 1) != 0 {
                !low_mask
            } else {
                0
            };
            if high_bits != expected_high {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} ({bit_width}-bit type %{res_ty}) has invalid high-order literal bits 0x{lit_word0:08x}"
                    ),
                ));
            }
        }
    }
    for (op, res_ty, res_id) in pending_bool_const_checks {
        if !bool_types.contains(&res_ty) {
            let op_name = match op {
                OP_CONSTANT_TRUE => "OpConstantTrue",
                OP_CONSTANT_FALSE => "OpConstantFalse",
                OP_SPEC_CONSTANT_TRUE => "OpSpecConstantTrue",
                _ => "OpSpecConstantFalse",
            };
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} %{res_id} result type %{res_ty} must be OpTypeBool"),
            ));
        }
    }
    for (res_ty, res_id) in pending_const_null_checks {
        let is_non_nullable = void_types.contains(&res_ty)
            || fn_types.contains_key(&res_ty)
            || image_or_sampler_types.contains(&res_ty)
            || runtime_array_types.contains(&res_ty)
            || ray_query_types.contains(&res_ty)
            || accel_types.contains(&res_ty);
        let is_nullable = !is_non_nullable
            && (bool_types.contains(&res_ty)
                || int_types.contains_key(&res_ty)
                || float_types.contains_key(&res_ty)
                || vec_types.contains_key(&res_ty)
                || matrix_types.contains_key(&res_ty)
                || array_elem_types.contains_key(&res_ty)
                || struct_member_types.contains_key(&res_ty)
                || pointer_types.contains_key(&res_ty));
        if !is_nullable {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpConstantNull %{res_id} result type %{res_ty} is not a nullable type"),
            ));
        }
    }
    for (arr_ty, len_id) in pending_type_array_checks {
        if !const_ids.contains(&len_id) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeArray %{arr_ty} length %{len_id} must reference a declared integer constant or spec constant"
                ),
            ));
        }
        let Some(&len_ty) = id_types.get(&len_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTypeArray %{arr_ty} length %{len_id} has unknown type"),
            ));
        };
        if !int_types.contains_key(&len_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTypeArray %{arr_ty} length %{len_id} type %{len_ty} must be scalar OpTypeInt"
                ),
            ));
        }
        if !spec_const_ids.contains(&len_id) {
            if let Some(&(arr_len, is_neg)) = int_const_vals.get(&len_id) {
                if is_neg || arr_len == 0 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpTypeArray %{arr_ty} constant length %{len_id} must be strictly > 0 (got {})",
                            if is_neg {
                                "negative".to_string()
                            } else {
                                arr_len.to_string()
                            }
                        ),
                    ));
                }
            }
        }
    }
    for (op, res_ty, res_id, constituents) in pending_constant_composite_checks {
        let op_name = if op == OP_SPEC_CONSTANT_COMPOSITE {
            "OpSpecConstantComposite"
        } else {
            "OpConstantComposite"
        };
        if let Some(&(elem_ty, vec_len)) = vec_types.get(&res_ty) {
            if constituents.len() as u32 != vec_len {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} constituent count {} does not match OpTypeVector %{res_ty} width {vec_len}",
                        constituents.len()
                    ),
                ));
            }
            for (ci, &cid) in constituents.iter().enumerate() {
                let Some(&cty) = id_types.get(&cid) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("{op_name} %{res_id} constituent[{ci}] %{cid} has unknown type"),
                    ));
                };
                if cty != elem_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} constituent[{ci}] %{cid} type %{cty} does not match OpTypeVector element type %{elem_ty}"
                        ),
                    ));
                }
            }
        } else if let Some(&(col_ty, col_count)) = matrix_types.get(&res_ty) {
            if constituents.len() as u32 != col_count {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} constituent count {} does not match OpTypeMatrix %{res_ty} column count {col_count}",
                        constituents.len()
                    ),
                ));
            }
            for (ci, &cid) in constituents.iter().enumerate() {
                let Some(&cty) = id_types.get(&cid) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("{op_name} %{res_id} constituent[{ci}] %{cid} has unknown type"),
                    ));
                };
                if cty != col_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} constituent[{ci}] %{cid} type %{cty} does not match OpTypeMatrix column type %{col_ty}"
                        ),
                    ));
                }
            }
        } else if let Some(members) = struct_member_types.get(&res_ty) {
            if constituents.len() != members.len() {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} %{res_id} constituent count {} does not match OpTypeStruct %{res_ty} member count {}",
                        constituents.len(),
                        members.len()
                    ),
                ));
            }
            for (ci, (&cid, &expected_ty)) in constituents.iter().zip(members.iter()).enumerate() {
                let Some(&cty) = id_types.get(&cid) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("{op_name} %{res_id} constituent[{ci}] %{cid} has unknown type"),
                    ));
                };
                if cty != expected_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} constituent[{ci}] %{cid} type %{cty} does not match OpTypeStruct member[{ci}] type %{expected_ty}"
                        ),
                    ));
                }
            }
        } else if let Some(&elem_ty) = array_elem_types.get(&res_ty) {
            if let Some(&len_const_id) = array_length_ids.get(&res_ty) {
                if let Some(&(arr_len, len_neg)) = int_const_vals.get(&len_const_id) {
                    if !len_neg && constituents.len() as u64 != arr_len {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "{op_name} %{res_id} constituent count {} does not match OpTypeArray %{res_ty} length {arr_len}",
                                constituents.len()
                            ),
                        ));
                    }
                }
            }
            for (ci, &cid) in constituents.iter().enumerate() {
                let Some(&cty) = id_types.get(&cid) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("{op_name} %{res_id} constituent[{ci}] %{cid} has unknown type"),
                    ));
                };
                if cty != elem_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "{op_name} %{res_id} constituent[{ci}] %{cid} type %{cty} does not match OpTypeArray element type %{elem_ty}"
                        ),
                    ));
                }
            }
        } else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} result type %{res_ty} must be a composite type (vector, matrix, struct, or array)"
                ),
            ));
        }
    }
    let float_vec_dims = |ty_id: u32| -> Option<(u32, u32)> {
        let &(elem_ty, len) = vec_types.get(&ty_id)?;
        if float_types.contains_key(&elem_ty) {
            Some((elem_ty, len))
        } else {
            None
        }
    };
    let float_mat_dims = |ty_id: u32| -> Option<(u32, u32, u32)> {
        let &(col_ty, cols) = matrix_types.get(&ty_id)?;
        let (elem_ty, rows) = float_vec_dims(col_ty)?;
        Some((elem_ty, rows, cols))
    };
    for (op, res_ty, res_id, lhs_id, rhs_id) in pending_matrix_mul_checks {
        let Some(&lhs_ty) = id_types.get(&lhs_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("matrix multiply opcode {op} %{res_id} lhs %{lhs_id} has unknown type"),
            ));
        };
        let Some(&rhs_ty) = id_types.get(&rhs_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("matrix multiply opcode {op} %{res_id} rhs %{rhs_id} has unknown type"),
            ));
        };
        match op {
            OP_VECTOR_TIMES_SCALAR => {
                let Some((v_elem, _v_len)) = float_vec_dims(lhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorTimesScalar %{res_id} vector operand %{lhs_id} type %{lhs_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                if !float_types.contains_key(&rhs_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorTimesScalar %{res_id} scalar operand %{rhs_id} type %{rhs_ty} must be a scalar OpTypeFloat"
                        ),
                    ));
                }
                if res_ty != lhs_ty || rhs_ty != v_elem {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorTimesScalar %{res_id} type mismatch: vec %{lhs_ty} (elem %{v_elem}) * scalar %{rhs_ty} -> res %{res_ty}"
                        ),
                    ));
                }
            }
            OP_MATRIX_TIMES_SCALAR => {
                let Some((m_elem, _rows, _cols)) = float_mat_dims(lhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesScalar %{res_id} matrix operand %{lhs_id} type %{lhs_ty} must be a float OpTypeMatrix"
                        ),
                    ));
                };
                if !float_types.contains_key(&rhs_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesScalar %{res_id} scalar operand %{rhs_id} type %{rhs_ty} must be a scalar OpTypeFloat"
                        ),
                    ));
                }
                if res_ty != lhs_ty || rhs_ty != m_elem {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesScalar %{res_id} type mismatch: mat %{lhs_ty} (elem %{m_elem}) * scalar %{rhs_ty} -> res %{res_ty}"
                        ),
                    ));
                }
            }
            OP_OUTER_PRODUCT => {
                let Some((v1_elem, v1_len)) = float_vec_dims(lhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpOuterProduct %{res_id} first vector operand %{lhs_id} type %{lhs_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                let Some((v2_elem, v2_len)) = float_vec_dims(rhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpOuterProduct %{res_id} second vector operand %{rhs_id} type %{rhs_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                let Some((r_elem, r_rows, r_cols)) = float_mat_dims(res_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpOuterProduct %{res_id} result type %{res_ty} must be a float OpTypeMatrix"
                        ),
                    ));
                };
                if v1_elem != v2_elem || v1_elem != r_elem {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpOuterProduct %{res_id} float component type mismatch (v1 %{v1_elem}, v2 %{v2_elem}, res %{r_elem})"
                        ),
                    ));
                }
                if r_rows != v1_len || r_cols != v2_len {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpOuterProduct %{res_id} dimension mismatch: outer(vec{v1_len}, vec{v2_len}) -> ({r_rows}x{r_cols})"
                        ),
                    ));
                }
            }
            OP_DOT => {
                let Some((v1_elem, v1_len)) = float_vec_dims(lhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDot %{res_id} first vector operand %{lhs_id} type %{lhs_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                let Some((v2_elem, v2_len)) = float_vec_dims(rhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDot %{res_id} second vector operand %{rhs_id} type %{rhs_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                if !float_types.contains_key(&res_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDot %{res_id} result type %{res_ty} must be a scalar OpTypeFloat"
                        ),
                    ));
                }
                if lhs_ty != rhs_ty || v1_elem != v2_elem || v1_len != v2_len || res_ty != v1_elem {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDot %{res_id} type mismatch: dot(vec{v1_len} elem %{v1_elem}, vec{v2_len} elem %{v2_elem}) -> %{res_ty}"
                        ),
                    ));
                }
            }
            OP_MATRIX_TIMES_VECTOR => {
                let Some((m_elem, rows, cols)) = float_mat_dims(lhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesVector %{res_id} matrix operand %{lhs_id} type %{lhs_ty} must be a float OpTypeMatrix"
                        ),
                    ));
                };
                let Some((v_elem, v_len)) = float_vec_dims(rhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesVector %{res_id} vector operand %{rhs_id} type %{rhs_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                let Some((r_elem, r_len)) = float_vec_dims(res_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesVector %{res_id} result type %{res_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                if m_elem != v_elem || m_elem != r_elem {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesVector %{res_id} float component type mismatch (mat %{m_elem}, vec %{v_elem}, res %{r_elem})"
                        ),
                    ));
                }
                if v_len != cols || r_len != rows {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesVector %{res_id} dimension mismatch: ({rows}x{cols}) * vec{v_len} -> vec{r_len}"
                        ),
                    ));
                }
            }
            OP_VECTOR_TIMES_MATRIX => {
                let Some((v_elem, v_len)) = float_vec_dims(lhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorTimesMatrix %{res_id} vector operand %{lhs_id} type %{lhs_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                let Some((m_elem, rows, cols)) = float_mat_dims(rhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorTimesMatrix %{res_id} matrix operand %{rhs_id} type %{rhs_ty} must be a float OpTypeMatrix"
                        ),
                    ));
                };
                let Some((r_elem, r_len)) = float_vec_dims(res_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorTimesMatrix %{res_id} result type %{res_ty} must be a float OpTypeVector"
                        ),
                    ));
                };
                if v_elem != m_elem || v_elem != r_elem {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorTimesMatrix %{res_id} float component type mismatch (vec %{v_elem}, mat %{m_elem}, res %{r_elem})"
                        ),
                    ));
                }
                if v_len != rows || r_len != cols {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpVectorTimesMatrix %{res_id} dimension mismatch: vec{v_len} * ({rows}x{cols}) -> vec{r_len}"
                        ),
                    ));
                }
            }
            OP_MATRIX_TIMES_MATRIX => {
                let Some((l_elem, l_rows, l_cols)) = float_mat_dims(lhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesMatrix %{res_id} left operand %{lhs_id} type %{lhs_ty} must be a float OpTypeMatrix"
                        ),
                    ));
                };
                let Some((r_elem, r_rows, r_cols)) = float_mat_dims(rhs_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesMatrix %{res_id} right operand %{rhs_id} type %{rhs_ty} must be a float OpTypeMatrix"
                        ),
                    ));
                };
                let Some((res_elem, res_rows, res_cols)) = float_mat_dims(res_ty) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesMatrix %{res_id} result type %{res_ty} must be a float OpTypeMatrix"
                        ),
                    ));
                };
                if l_elem != r_elem || l_elem != res_elem {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesMatrix %{res_id} float component type mismatch (lhs %{l_elem}, rhs %{r_elem}, res %{res_elem})"
                        ),
                    ));
                }
                if l_cols != r_rows || res_rows != l_rows || res_cols != r_cols {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpMatrixTimesMatrix %{res_id} dimension mismatch: ({l_rows}x{l_cols}) * ({r_rows}x{r_cols}) -> ({res_rows}x{res_cols})"
                        ),
                    ));
                }
            }
            _ => {}
        }
    }
    for (res_ty, res_id, mat_id) in pending_transpose_checks {
        let Some(&mat_ty) = id_types.get(&mat_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTranspose %{res_id} matrix operand %{mat_id} has unknown type"),
            ));
        };
        let Some((m_elem, m_rows, m_cols)) = float_mat_dims(mat_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTranspose %{res_id} matrix operand %{mat_id} type %{mat_ty} must be a float OpTypeMatrix"
                ),
            ));
        };
        let Some((r_elem, r_rows, r_cols)) = float_mat_dims(res_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpTranspose %{res_id} result type %{res_ty} must be a float OpTypeMatrix"),
            ));
        };
        if r_elem != m_elem || r_rows != m_cols || r_cols != m_rows {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpTranspose %{res_id} mismatch: transpose({m_rows}x{m_cols} elem %{m_elem}) -> ({r_rows}x{r_cols} elem %{r_elem})"
                ),
            ));
        }
    }
    for (target_id, src_id) in pending_copy_memory_checks {
        let Some(&target_ty) = id_types.get(&target_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpCopyMemory target operand %{target_id} has unknown type (expected OpTypePointer)"
                ),
            ));
        };
        let Some(&(_, target_pointee)) = pointer_types.get(&target_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpCopyMemory target operand %{target_id} has non-pointer type %{target_ty} (expected OpTypePointer)"
                ),
            ));
        };
        let Some(&src_ty) = id_types.get(&src_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpCopyMemory source operand %{src_id} has unknown type (expected OpTypePointer)"
                ),
            ));
        };
        let Some(&(_, src_pointee)) = pointer_types.get(&src_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpCopyMemory source operand %{src_id} has non-pointer type %{src_ty} (expected OpTypePointer)"
                ),
            ));
        };
        if target_pointee != src_pointee {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpCopyMemory pointee type mismatch: target %{target_id} points to %{target_pointee}, source %{src_id} points to %{src_pointee}"
                ),
            ));
        }
    }
    for (res_ty, res_id, struct_ptr_id, member_idx) in pending_array_length_checks {
        if int_types.get(&res_ty) != Some(&32) || int_signedness.get(&res_ty) != Some(&0) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpArrayLength %{res_id} result type %{res_ty} must be scalar 32-bit unsigned OpTypeInt"
                ),
            ));
        }
        let Some(&ptr_ty) = id_types.get(&struct_ptr_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpArrayLength %{res_id} structure operand %{struct_ptr_id} has unknown type (expected OpTypePointer to OpTypeStruct)"
                ),
            ));
        };
        let Some(&(_, struct_ty)) = pointer_types.get(&ptr_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpArrayLength %{res_id} structure operand %{struct_ptr_id} has non-pointer type %{ptr_ty} (expected OpTypePointer)"
                ),
            ));
        };
        let Some(members) = struct_member_types.get(&struct_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpArrayLength %{res_id} structure operand %{struct_ptr_id} points to non-struct type %{struct_ty}"
                ),
            ));
        };
        if members.is_empty() || member_idx as usize != members.len() - 1 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpArrayLength %{res_id} member index {member_idx} must be the last member of struct %{struct_ty} (member count {})",
                    members.len()
                ),
            ));
        }
        let last_member_ty = members[member_idx as usize];
        if !runtime_array_types.contains(&last_member_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpArrayLength %{res_id} struct %{struct_ty} member {member_idx} type %{last_member_ty} must be OpTypeRuntimeArray"
                ),
            ));
        }
    }
    for (res_ty, res_id, vec_id, idx_id) in pending_vec_extract_dyn_checks {
        let Some(&vec_ty) = id_types.get(&vec_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorExtractDynamic %{res_id} vector operand %{vec_id} has unknown type"
                ),
            ));
        };
        let Some(&(comp_ty, _)) = vec_types.get(&vec_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorExtractDynamic %{res_id} vector operand %{vec_id} type %{vec_ty} must be OpTypeVector"
                ),
            ));
        };
        let Some(&idx_ty) = id_types.get(&idx_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorExtractDynamic %{res_id} index operand %{idx_id} has unknown type"
                ),
            ));
        };
        if !int_types.contains_key(&idx_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorExtractDynamic %{res_id} index operand %{idx_id} type %{idx_ty} must be scalar OpTypeInt"
                ),
            ));
        }
        if res_ty != comp_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorExtractDynamic %{res_id} result type %{res_ty} must match vector %{vec_id} component type %{comp_ty}"
                ),
            ));
        }
    }
    for (res_ty, res_id, vec_id, comp_id, idx_id) in pending_vec_insert_dyn_checks {
        let Some(&vec_ty) = id_types.get(&vec_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorInsertDynamic %{res_id} vector operand %{vec_id} has unknown type"
                ),
            ));
        };
        let Some(&(comp_ty, _)) = vec_types.get(&vec_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorInsertDynamic %{res_id} vector operand %{vec_id} type %{vec_ty} must be OpTypeVector"
                ),
            ));
        };
        let Some(&comp_val_ty) = id_types.get(&comp_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorInsertDynamic %{res_id} component operand %{comp_id} has unknown type"
                ),
            ));
        };
        if comp_val_ty != comp_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorInsertDynamic %{res_id} component operand %{comp_id} type %{comp_val_ty} must match vector component type %{comp_ty}"
                ),
            ));
        }
        let Some(&idx_ty) = id_types.get(&idx_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpVectorInsertDynamic %{res_id} index operand %{idx_id} has unknown type"),
            ));
        };
        if !int_types.contains_key(&idx_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorInsertDynamic %{res_id} index operand %{idx_id} type %{idx_ty} must be scalar OpTypeInt"
                ),
            ));
        }
        if res_ty != vec_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVectorInsertDynamic %{res_id} result type %{res_ty} must match vector type %{vec_ty}"
                ),
            ));
        }
    }
    for (var_id, ptr_ty, sc) in pending_var_ptr_checks {
        let Some(&(ptr_sc, _pointee_ty)) = pointer_types.get(&ptr_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpVariable %{var_id} result type %{ptr_ty} must be OpTypePointer"),
            ));
        };
        if ptr_sc != sc {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVariable %{var_id} storage class {sc} does not match result OpTypePointer %{ptr_ty} storage class {ptr_sc}"
                ),
            ));
        }
    }
    for (var_id, ptr_ty, sc, init_id) in pending_var_init_checks {
        if sc == SC_INPUT {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVariable %{var_id} with StorageClass Input cannot have an Initializer (%{init_id})"
                ),
            ));
        }
        if !const_ids.contains(&init_id) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpVariable %{var_id} Initializer %{init_id} must reference a declared constant"
                ),
            ));
        }
        if let Some(&(_, pointee_ty)) = pointer_types.get(&ptr_ty) {
            let Some(&init_ty) = id_types.get(&init_id) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("OpVariable %{var_id} Initializer %{init_id} has unknown type"),
                ));
            };
            if init_ty != pointee_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpVariable %{var_id} Initializer %{init_id} type %{init_ty} does not match pointee type %{pointee_ty}"
                    ),
                ));
            }
        }
    }
    for ImageCoordCheck {
        op,
        res_ty,
        img_id,
        coord_id,
        dref_id,
        comp_id,
        is_sample,
        is_proj,
    } in pending_image_coord_checks
    {
        let op_name = match op {
            OP_IMAGE_SAMPLE_IMPLICIT_LOD => "OpImageSampleImplicitLod",
            OP_IMAGE_SAMPLE_EXPLICIT_LOD => "OpImageSampleExplicitLod",
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD => "OpImageSampleDrefImplicitLod",
            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD => "OpImageSampleDrefExplicitLod",
            OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD => "OpImageSampleProjImplicitLod",
            OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD => "OpImageSampleProjExplicitLod",
            OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD => "OpImageSampleProjDrefImplicitLod",
            OP_IMAGE_FETCH => "OpImageFetch",
            OP_IMAGE_GATHER => "OpImageGather",
            OP_IMAGE_DREF_GATHER => "OpImageDrefGather",
            OP_IMAGE_READ => "OpImageRead",
            OP_IMAGE_WRITE => "OpImageWrite",
            _ => "image op",
        };
        let Some(&operand_ty) = id_types.get(&img_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} image operand %{img_id} has unknown type"),
            ));
        };
        let img_ty = if is_sample {
            let Some(&underlying) = sampled_image_types.get(&operand_ty) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} sampled image operand %{img_id} has type %{operand_ty} (expected OpTypeSampledImage)"
                    ),
                ));
            };
            underlying
        } else {
            if sampled_image_types.contains_key(&operand_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} image operand %{img_id} has type OpTypeSampledImage (expected OpTypeImage)"
                    ),
                ));
            }
            operand_ty
        };
        let Some(&(dim, arrayed, _ms, sampled, sampled_ty)) = image_types.get(&img_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} image operand %{img_id} does not resolve to OpTypeImage (got type %{img_ty})"
                ),
            ));
        };
        if op == OP_IMAGE_FETCH && sampled == 2 {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpImageFetch image operand %{img_id} cannot be a storage image (Sampled=2)"
                ),
            ));
        }
        let is_gather = matches!(op, OP_IMAGE_GATHER | OP_IMAGE_DREF_GATHER);
        if is_gather && !matches!(dim, 1 | 3 | 4) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} requires OpTypeImage Dim to be 2D, Cube, or Rect (got Dim={dim})"
                ),
            ));
        }
        let base_dim = match dim {
            0 | 5 => 1u32,     // 1D, Buffer
            1 | 4 | 6 => 2u32, // 2D, Rect, SubpassData
            2 | 3 => 3u32,     // 3D, Cube
            _ => {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("{op_name} OpTypeImage %{img_ty} has invalid Dim {dim}"),
                ));
            }
        };
        if arrayed > 1 {
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} OpTypeImage %{img_ty} has invalid Arrayed flag {arrayed}"),
            ));
        }
        let expected_comps = base_dim + u32::from(arrayed == 1) + u32::from(is_proj);
        let Some(&coord_ty) = id_types.get(&coord_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} coordinate operand %{coord_id} has unknown type"),
            ));
        };
        let (comp_ty, comp_count) = if let Some(&(ct, len)) = vec_types.get(&coord_ty) {
            (ct, len)
        } else {
            if is_gather {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} coordinate operand %{coord_id} must be a floating-point vector"
                    ),
                ));
            }
            (coord_ty, 1u32)
        };
        if is_sample {
            if !float_types.contains_key(&comp_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} coordinate %{coord_id} component type %{comp_ty} must be OpTypeFloat"
                    ),
                ));
            }
        } else if !int_types.contains_key(&comp_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} coordinate %{coord_id} component type %{comp_ty} must be OpTypeInt"
                ),
            ));
        }
        if comp_count != expected_comps {
            let dim_name = match dim {
                0 => "1D",
                1 => "2D",
                2 => "3D",
                3 => "Cube",
                4 => "Rect",
                5 => "Buffer",
                6 => "SubpassData",
                _ => "Unknown",
            };
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} coordinate %{coord_id} has {comp_count} component(s), expected {expected_comps} for Dim={dim_name} Arrayed={arrayed} Proj={}",
                    u8::from(is_proj)
                ),
            ));
        }
        if let Some(dref) = dref_id {
            let Some(&dref_ty) = id_types.get(&dref) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("{op_name} Dref operand %{dref} has unknown type"),
                ));
            };
            if !float_types.contains_key(&dref_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} Dref operand %{dref} type %{dref_ty} must be scalar OpTypeFloat"
                    ),
                ));
            }
        }
        if let Some(comp) = comp_id {
            let Some(&gather_comp_ty) = id_types.get(&comp) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("{op_name} Component operand %{comp} has unknown type"),
                ));
            };
            if !int_types.contains_key(&gather_comp_ty) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} Component operand %{comp} type %{gather_comp_ty} must be scalar OpTypeInt"
                    ),
                ));
            }
        }
        if is_gather {
            let Some(rt) = res_ty else {
                continue;
            };
            if vec_types.get(&rt).copied() != Some((sampled_ty, 4)) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "{op_name} result type %{rt} must be a 4-component vector of image SampledType %{sampled_ty}"
                    ),
                ));
            }
        }
    }
    for (res_ty, res_id, ptr_id) in pending_load_checks {
        let Some(&ptr_ty) = id_types.get(&ptr_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpLoad %{res_id} pointer operand %{ptr_id} has unknown type (expected OpTypePointer)"
                ),
            ));
        };
        let Some(&(_, pointee_ty)) = pointer_types.get(&ptr_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpLoad %{res_id} pointer operand %{ptr_id} has non-pointer type %{ptr_ty} (expected OpTypePointer)"
                ),
            ));
        };
        if pointee_ty != res_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpLoad %{res_id} type mismatch on pointer %{ptr_id}: pointer pointee type is %{pointee_ty}, result type is %{res_ty}"
                ),
            ));
        }
    }
    for (ptr_id, val_id) in pending_store_checks {
        let Some(&ptr_ty) = id_types.get(&ptr_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpStore pointer operand %{ptr_id} has unknown type (expected OpTypePointer)"
                ),
            ));
        };
        let Some(&(sc, pointee_ty)) = pointer_types.get(&ptr_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpStore pointer operand %{ptr_id} has non-pointer type %{ptr_ty} (expected OpTypePointer)"
                ),
            ));
        };
        if matches!(sc, SC_INPUT | SC_UNIFORM_CONSTANT | SC_PUSH_CONSTANT) {
            let sc_name = match sc {
                SC_INPUT => "Input",
                SC_UNIFORM_CONSTANT => "UniformConstant",
                _ => "PushConstant",
            };
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpStore cannot write to read-only {sc_name} storage class pointer %{ptr_id}"
                ),
            ));
        }
        let Some(&val_ty) = id_types.get(&val_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpStore value operand %{val_id} on pointer %{ptr_id} has unknown type"),
            ));
        };
        if pointee_ty != val_ty {
            let ctx = if sc == SC_OUTPUT {
                "Output variable"
            } else {
                "pointer"
            };
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpStore type mismatch on {ctx} %{ptr_id}: pointer expects type %{pointee_ty}, value has type %{val_ty}"
                ),
            ));
        }
    }
    for PhiCheck {
        res_ty,
        res_id,
        pairs,
    } in pending_phi_checks
    {
        for (val_id, blk_id) in pairs {
            let Some(&val_ty) = id_types.get(&val_id) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpPhi %{res_id} incoming value %{val_id} from block %{blk_id} has unknown type"
                    ),
                ));
            };
            if val_ty != res_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpPhi %{res_id} type mismatch: result type is %{res_ty}, incoming value %{val_id} from block %{blk_id} has type %{val_ty}"
                    ),
                ));
            }
        }
    }
    for (fn_id, decl_ret_ty, fn_ty_id) in pending_fn_sig_checks {
        let Some((fn_ret_ty, _)) = fn_types.get(&fn_ty_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpFunction %{fn_id} references unknown or non-OpTypeFunction type %{fn_ty_id}"
                ),
            ));
        };
        if decl_ret_ty != *fn_ret_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpFunction %{fn_id} return type mismatch: OpFunction declares %{decl_ret_ty}, OpTypeFunction %{fn_ty_id} returns %{fn_ret_ty}"
                ),
            ));
        }
    }
    for FnParamCheck {
        fn_id,
        fn_ty_id,
        params,
    } in pending_fn_param_checks
    {
        let Some((_, expected_params)) = fn_types.get(&fn_ty_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpFunction %{fn_id} parameters reference unknown or non-OpTypeFunction type %{fn_ty_id}"
                ),
            ));
        };
        if params.len() != expected_params.len() {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpFunction %{fn_id} parameter count mismatch: OpTypeFunction %{fn_ty_id} declares {}, got {} OpFunctionParameter instruction(s)",
                    expected_params.len(),
                    params.len()
                ),
            ));
        }
        for (param_idx, (&(actual_ty, param_id), &expected_ty)) in
            params.iter().zip(expected_params.iter()).enumerate()
        {
            if actual_ty != expected_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpFunction %{fn_id} parameter[{param_idx}] %{param_id} type mismatch: OpTypeFunction %{fn_ty_id} expects %{expected_ty}, got %{actual_ty}"
                    ),
                ));
            }
        }
    }
    for (res_ty, res_id, callee_id, args) in pending_fn_call_checks {
        let Some(&(decl_ret_ty, fn_ty_id)) = declared_functions.get(&callee_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpFunctionCall %{res_id} callee %{callee_id} is not a declared OpFunction"
                ),
            ));
        };
        let Some((fn_ret_ty, param_types)) = fn_types.get(&fn_ty_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpFunctionCall %{res_id} callee %{callee_id} references unknown OpTypeFunction %{fn_ty_id}"
                ),
            ));
        };
        if res_ty != decl_ret_ty || res_ty != *fn_ret_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpFunctionCall %{res_id} return type mismatch for callee %{callee_id}: call expects %{res_ty}, function returns %{decl_ret_ty} (type says %{fn_ret_ty})"
                ),
            ));
        }
        if args.len() != param_types.len() {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpFunctionCall %{res_id} argument count mismatch for callee %{callee_id}: expected {}, got {}",
                    param_types.len(),
                    args.len()
                ),
            ));
        }
        for (arg_idx, (&arg_id, &param_ty)) in args.iter().zip(param_types.iter()).enumerate() {
            let Some(&arg_ty) = id_types.get(&arg_id) else {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpFunctionCall %{res_id} arg[{arg_idx}] %{arg_id} for callee %{callee_id} has unknown type"
                    ),
                ));
            };
            if arg_ty != param_ty {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpFunctionCall %{res_id} arg[{arg_idx}] type mismatch for callee %{callee_id}: expected %{param_ty}, got %{arg_ty}"
                    ),
                ));
            }
        }
    }
    for cond_id in pending_branch_cond_checks {
        let Some(&cond_ty) = id_types.get(&cond_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpBranchConditional condition %{cond_id} has unknown type (expected OpTypeBool)"
                ),
            ));
        };
        if !bool_types.contains(&cond_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpBranchConditional condition %{cond_id} must have OpTypeBool (got type %{cond_ty})"
                ),
            ));
        }
    }
    for sel_id in pending_switch_checks {
        let Some(&sel_ty) = id_types.get(&sel_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpSwitch selector %{sel_id} has unknown type (expected OpTypeInt)"),
            ));
        };
        if !int_types.contains_key(&sel_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpSwitch selector %{sel_id} must have OpTypeInt (got type %{sel_ty})"),
            ));
        }
    }
    for (fn_ret_ty_opt, val_opt) in pending_return_checks {
        let Some(fn_ret_ty) = fn_ret_ty_opt else {
            return Err(AlError::parse(
                "shader::spirv",
                "OpReturn/OpReturnValue missing enclosing function return type",
            ));
        };
        match val_opt {
            None => {
                if !void_types.contains(&fn_ret_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpReturn is only valid in OpTypeVoid functions (enclosing function returns type %{fn_ret_ty})"
                        ),
                    ));
                }
            }
            Some(val_id) => {
                if void_types.contains(&fn_ret_ty) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpReturnValue %{val_id} is invalid in OpTypeVoid function"),
                    ));
                }
                let Some(&val_ty) = id_types.get(&val_id) else {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("OpReturnValue operand %{val_id} has unknown type"),
                    ));
                };
                if val_ty != fn_ret_ty {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpReturnValue type mismatch: enclosing function returns %{fn_ret_ty}, value %{val_id} has type %{val_ty}"
                        ),
                    ));
                }
            }
        }
    }
    for (res_ty, res_id, img_id, samp_id) in pending_sampled_image_checks {
        let Some(&img_ty) = id_types.get(&img_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpSampledImage %{res_id} Image operand %{img_id} has unknown type"),
            ));
        };
        if !image_types.contains_key(&img_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpSampledImage %{res_id} Image operand %{img_id} type %{img_ty} must be OpTypeImage"
                ),
            ));
        }
        let Some(&samp_ty) = id_types.get(&samp_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpSampledImage %{res_id} Sampler operand %{samp_id} has unknown type"),
            ));
        };
        if !sampler_types.contains(&samp_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpSampledImage %{res_id} Sampler operand %{samp_id} type %{samp_ty} must be OpTypeSampler"
                ),
            ));
        }
        let Some(&wrapped_img_ty) = sampled_image_types.get(&res_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpSampledImage %{res_id} result type %{res_ty} must be OpTypeSampledImage"
                ),
            ));
        };
        if wrapped_img_ty != img_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpSampledImage %{res_id} result type %{res_ty} wraps image type %{wrapped_img_ty}, expected %{img_ty}"
                ),
            ));
        }
    }
    for (res_ty, res_id, si_id) in pending_op_image_checks {
        let Some(&si_ty) = id_types.get(&si_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpImage %{res_id} operand %{si_id} has unknown type"),
            ));
        };
        let Some(&underlying_img_ty) = sampled_image_types.get(&si_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpImage %{res_id} operand %{si_id} type %{si_ty} must be OpTypeSampledImage"
                ),
            ));
        };
        if res_ty != underlying_img_ty {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpImage %{res_id} result type %{res_ty} does not match underlying OpTypeImage %{underlying_img_ty}"
                ),
            ));
        }
    }
    for (q_op, res_ty, res_id, img_id, lod_opt) in pending_image_query_checks {
        let op_name = match q_op {
            OP_IMAGE_QUERY_SIZE_LOD => "OpImageQuerySizeLod",
            OP_IMAGE_QUERY_SIZE => "OpImageQuerySize",
            OP_IMAGE_QUERY_LEVELS => "OpImageQueryLevels",
            OP_IMAGE_QUERY_SAMPLES => "OpImageQuerySamples",
            _ => "OpImageQuery",
        };
        let Some(&img_ty) = id_types.get(&img_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("{op_name} %{res_id} Image operand %{img_id} has unknown type"),
            ));
        };
        let Some(&(dim, arrayed, ms, _sampled, _sampled_ty)) = image_types.get(&img_ty) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} Image operand %{img_id} type %{img_ty} must be OpTypeImage"
                ),
            ));
        };
        let (res_elem_ty, res_comps) = if let Some(&(ct, len)) = vec_types.get(&res_ty) {
            (ct, len)
        } else {
            (res_ty, 1u32)
        };
        if !int_types.contains_key(&res_elem_ty) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{op_name} %{res_id} result type %{res_ty} must be scalar or vector OpTypeInt"
                ),
            ));
        }
        match q_op {
            OP_IMAGE_QUERY_SIZE_LOD => {
                if ms == 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageQuerySizeLod %{res_id} does not support multisampled images (MS=1)"
                        ),
                    ));
                }
                let base_dim = match dim {
                    0 => 1u32,     // 1D
                    1 | 3 => 2u32, // 2D, Cube
                    2 => 3u32,     // 3D
                    _ => {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpImageQuerySizeLod %{res_id} does not support OpTypeImage Dim={dim}"
                            ),
                        ));
                    }
                };
                let expected = base_dim + u32::from(arrayed == 1);
                if res_comps != expected {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageQuerySizeLod %{res_id} result has {res_comps} component(s), expected {expected} for Dim={dim} Arrayed={arrayed}"
                        ),
                    ));
                }
                if let Some(lod_id) = lod_opt {
                    let Some(&lod_ty) = id_types.get(&lod_id) else {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpImageQuerySizeLod %{res_id} Lod operand %{lod_id} has unknown type"
                            ),
                        ));
                    };
                    if !int_types.contains_key(&lod_ty) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpImageQuerySizeLod %{res_id} Lod operand %{lod_id} type %{lod_ty} must be scalar OpTypeInt"
                            ),
                        ));
                    }
                }
            }
            OP_IMAGE_QUERY_SIZE => {
                let base_dim = match dim {
                    0 | 5 => 1u32,     // 1D, Buffer
                    1 | 3 | 4 => 2u32, // 2D, Cube, Rect
                    2 => 3u32,         // 3D
                    _ => {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "OpImageQuerySize %{res_id} does not support OpTypeImage Dim={dim}"
                            ),
                        ));
                    }
                };
                let expected = base_dim + u32::from(arrayed == 1);
                if res_comps != expected {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageQuerySize %{res_id} result has {res_comps} component(s), expected {expected} for Dim={dim} Arrayed={arrayed}"
                        ),
                    ));
                }
            }
            OP_IMAGE_QUERY_LEVELS => {
                if matches!(dim, 5 | 6) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageQueryLevels %{res_id} does not support Dim={dim} (Buffer/SubpassData)"
                        ),
                    ));
                }
                if res_comps != 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageQueryLevels %{res_id} result type %{res_ty} must be scalar OpTypeInt (got {res_comps} components)"
                        ),
                    ));
                }
            }
            OP_IMAGE_QUERY_SAMPLES => {
                if ms != 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageQuerySamples %{res_id} requires multisampled OpTypeImage (MS=1, got MS={ms})"
                        ),
                    ));
                }
                if res_comps != 1 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpImageQuerySamples %{res_id} result type %{res_ty} must be scalar OpTypeInt (got {res_comps} components)"
                        ),
                    ));
                }
            }
            _ => {}
        }
    }
    for (use_fn_id, use_op, oid) in pending_fn_operand_uses {
        if let Some(&owner_fn_id) = id_owner_fn.get(&oid) {
            if owner_fn_id != use_fn_id {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "cross-function SSA reference: opcode {use_op} inside function %{use_fn_id} references %{oid} defined in function %{owner_fn_id}"
                    ),
                ));
            }
        }
    }
    for (kind, ref_id) in pending_defined_id_refs {
        if ref_id == 0 || ref_id >= bound || !defined_ids.contains(&ref_id) {
            return Err(AlError::parse(
                "shader::spirv",
                format!("function body references undefined {kind} ID %{ref_id} (bound={bound})"),
            ));
        }
    }
    let is_tess_model = matches!(
        execution_model,
        EXEC_MODEL_TESSELLATION_CONTROL | EXEC_MODEL_TESSELLATION_EVALUATION
    );
    if (uses_tess_exec_mode || uses_tess_builtin || (has_entry_point && is_tess_model))
        && !has_tessellation_cap
    {
        return Err(AlError::parse(
            "shader::spirv",
            "Tessellation shaders, execution modes, and built-ins require OpCapability Tessellation",
        ));
    }
    if uses_clip_distance_builtin && !has_clip_distance_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "BuiltIn ClipDistance requires OpCapability ClipDistance",
        ));
    }
    if uses_cull_distance_builtin && !has_cull_distance_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "BuiltIn CullDistance requires OpCapability CullDistance",
        ));
    }
    if uses_layer_builtin
        && !has_geometry_cap
        && !has_shader_vp_layer_ext_cap
        && !has_shader_layer_cap
    {
        return Err(AlError::parse(
            "shader::spirv",
            "BuiltIn Layer requires Geometry, ShaderViewportIndexLayerEXT, or ShaderLayer capability",
        ));
    }
    for &vid in &layer_vars {
        if let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) {
            if !matches!(sc, SC_INPUT | SC_OUTPUT) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("BuiltIn Layer variable %{vid} must use Input or Output storage class"),
                ));
            }
            if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                let scalar_ty = if execution_model == EXEC_MODEL_MESH_EXT {
                    array_elem_types.get(&pointee).copied().unwrap_or(pointee)
                } else {
                    pointee
                };
                if int_types.get(&scalar_ty).copied() != Some(32) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn Layer variable %{vid} must be a 32-bit integer"),
                    ));
                }
            }
        }
    }
    if uses_viewport_index_builtin
        && !has_multi_viewport_cap
        && !has_shader_vp_layer_ext_cap
        && !has_shader_viewport_index_cap
    {
        return Err(AlError::parse(
            "shader::spirv",
            "BuiltIn ViewportIndex requires MultiViewport, ShaderViewportIndexLayerEXT, or ShaderViewportIndex capability",
        ));
    }
    for &vid in &viewport_index_vars {
        if let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) {
            if !matches!(sc, SC_INPUT | SC_OUTPUT) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "BuiltIn ViewportIndex variable %{vid} must use Input or Output storage class"
                    ),
                ));
            }
            if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                let scalar_ty = if execution_model == EXEC_MODEL_MESH_EXT {
                    array_elem_types.get(&pointee).copied().unwrap_or(pointee)
                } else {
                    pointee
                };
                if int_types.get(&scalar_ty).copied() != Some(32) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn ViewportIndex variable %{vid} must be a 32-bit integer"),
                    ));
                }
            }
        }
    }
    if uses_view_index_builtin && !has_multi_view_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "BuiltIn ViewIndex requires OpCapability MultiView",
        ));
    }
    if !per_prim_vars.is_empty() && (!has_mesh_shading_cap || !has_mesh_shader_ext) {
        return Err(AlError::parse(
            "shader::spirv",
            "PerPrimitiveEXT requires OpCapability MeshShadingEXT and SPV_EXT_mesh_shader",
        ));
    }
    if uses_image_query_lod && !has_image_query_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "OpImageQueryLod requires OpCapability ImageQuery",
        ));
    }
    if has_entry_point && execution_model == EXEC_MODEL_TESSELLATION_CONTROL {
        match output_vertices_count {
            Some(c) if (1..=32).contains(&c) => {}
            Some(c) => {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "TessellationControl OutputVertices count {c} out of valid range 1..=32"
                    ),
                ));
            }
            None => {
                return Err(AlError::parse(
                    "shader::spirv",
                    "TessellationControl OpEntryPoint requires OpExecutionMode OutputVertices",
                ));
            }
        }
    }
    if has_entry_point
        && execution_model == EXEC_MODEL_TESSELLATION_EVALUATION
        && !has_tess_domain_mode
    {
        return Err(AlError::parse(
            "shader::spirv",
            "TessellationEvaluation OpEntryPoint requires OpExecutionMode Triangles, Quads, or Isolines",
        ));
    }
    let is_mesh_model = matches!(execution_model, EXEC_MODEL_TASK_EXT | EXEC_MODEL_MESH_EXT);
    if (uses_mesh_shader_ops || (has_entry_point && is_mesh_model)) && version < 0x0001_0400 {
        return Err(AlError::parse(
            "shader::spirv",
            format!("SPV_EXT_mesh_shader requires SPIR-V 1.4 or newer (got 0x{version:08x})"),
        ));
    }
    if (uses_mesh_shader_ops || (has_entry_point && is_mesh_model))
        && (!has_mesh_shading_cap || !has_mesh_shader_ext)
    {
        return Err(AlError::parse(
            "shader::spirv",
            "MeshShadingEXT shaders require OpCapability MeshShadingEXT and SPV_EXT_mesh_shader",
        ));
    }
    if has_entry_point && uses_emit_mesh_tasks && execution_model != EXEC_MODEL_TASK_EXT {
        return Err(AlError::parse(
            "shader::spirv",
            "OpEmitMeshTasksEXT is only valid in TaskEXT execution model",
        ));
    }
    if has_entry_point && uses_set_mesh_outputs && execution_model != EXEC_MODEL_MESH_EXT {
        return Err(AlError::parse(
            "shader::spirv",
            "OpSetMeshOutputsEXT is only valid in MeshEXT execution model",
        ));
    }
    for &(ep_model, ep_fn_id) in &entry_points {
        if matches!(
            ep_model,
            EXEC_MODEL_GL_COMPUTE | EXEC_MODEL_MESH_EXT | EXEC_MODEL_TASK_EXT
        ) && !local_size_fns.contains(&ep_fn_id)
            && !has_workgroup_size_builtin
        {
            let model_name = match ep_model {
                EXEC_MODEL_GL_COMPUTE => "GLCompute",
                EXEC_MODEL_MESH_EXT => "MeshEXT",
                EXEC_MODEL_TASK_EXT => "TaskEXT",
                _ => "compute/mesh",
            };
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "{model_name} OpEntryPoint %{ep_fn_id} requires OpExecutionMode LocalSize, OpExecutionModeId LocalSizeId, or BuiltIn WorkgroupSize"
                ),
            ));
        }
    }
    if has_entry_point
        && execution_model == EXEC_MODEL_MESH_EXT
        && (!has_output_vertices || !has_output_primitives_ext)
    {
        return Err(AlError::parse(
            "shader::spirv",
            "MeshEXT OpEntryPoint requires OpExecutionMode OutputVertices and OutputPrimitivesEXT",
        ));
    }
    if has_entry_point && execution_model == EXEC_MODEL_MESH_EXT && !has_mesh_output_topology {
        return Err(AlError::parse(
            "shader::spirv",
            "MeshEXT OpEntryPoint requires OpExecutionMode OutputTrianglesEXT, OutputLinesEXT, or OutputPoints",
        ));
    }
    if has_entry_point && execution_model == EXEC_MODEL_MESH_EXT {
        for vid in &cull_prim_vars {
            if !per_prim_vars.contains(vid) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "CullPrimitiveEXT variable %{vid} in MeshEXT must also be decorated with PerPrimitiveEXT (VUID-CullPrimitiveEXT-CullPrimitiveEXT-07038)"
                    ),
                ));
            }
        }
    }
    if (uses_sample_dec || !sample_id_vars.is_empty()) && !has_sample_rate_shading_cap {
        return Err(AlError::parse(
            "shader::spirv",
            "Sample interpolation qualifier or BuiltIn SampleId requires OpCapability SampleRateShading",
        ));
    }
    if uses_interp_fn_ops && (!has_interpolation_fn_cap || !has_sample_rate_shading_cap) {
        return Err(AlError::parse(
            "shader::spirv",
            "GLSL.std.450 InterpolateAt* requires OpCapability InterpolationFunction and SampleRateShading",
        ));
    }
    if has_depth_greater && has_depth_less {
        return Err(AlError::parse(
            "shader::spirv",
            "OpExecutionMode DepthGreater and DepthLess cannot both be specified on an entry point",
        ));
    }
    for &vid in &front_facing_vars {
        if let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) {
            if sc != SC_INPUT {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("BuiltIn FrontFacing variable %{vid} must use Input storage class"),
                ));
            }
            if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                if !bool_types.contains(&pointee) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn FrontFacing variable %{vid} must be bool"),
                    ));
                }
            }
        }
    }
    for &vid in &sample_id_vars {
        if let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) {
            if sc != SC_INPUT {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("BuiltIn SampleId variable %{vid} must use Input storage class"),
                ));
            }
            if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                if int_types.get(&pointee).copied() != Some(32) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn SampleId variable %{vid} must be a 32-bit integer scalar"),
                    ));
                }
            }
        }
    }
    for &vid in &sample_mask_vars {
        if let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) {
            if !matches!(sc, SC_INPUT | SC_OUTPUT) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "BuiltIn SampleMask variable %{vid} must use Input or Output storage class"
                    ),
                ));
            }
            if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                let elem_ty = array_elem_types.get(&pointee).copied();
                let is_u32_arr = elem_ty.is_some_and(|e| int_types.get(&e).copied() == Some(32));
                if !is_u32_arr {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "BuiltIn SampleMask variable %{vid} must be an OpTypeArray of 32-bit integers (not a scalar)"
                        ),
                    ));
                }
            }
        }
    }
    if !frag_depth_vars.is_empty() && has_entry_point && !has_depth_replacing {
        return Err(AlError::parse(
            "shader::spirv",
            "BuiltIn FragDepth requires OpExecutionMode DepthReplacing",
        ));
    }
    for &vid in &frag_depth_vars {
        if let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) {
            if sc != SC_OUTPUT {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!("BuiltIn FragDepth variable %{vid} must use Output storage class"),
                ));
            }
            if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                if float_types.get(&pointee).copied() != Some(32) {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn FragDepth variable %{vid} must be f32"),
                    ));
                }
            }
        }
    }
    if !frag_stencil_ref_vars.is_empty() {
        if !has_stencil_export_cap || !has_stencil_export_ext {
            return Err(AlError::parse(
                "shader::spirv",
                "BuiltIn FragStencilRefEXT requires OpCapability StencilExportEXT and SPV_EXT_shader_stencil_export",
            ));
        }
        if has_entry_point && !has_stencil_ref_replacing {
            return Err(AlError::parse(
                "shader::spirv",
                "BuiltIn FragStencilRefEXT requires OpExecutionMode StencilRefReplacingEXT",
            ));
        }
        for &vid in &frag_stencil_ref_vars {
            if let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) {
                if sc != SC_OUTPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "BuiltIn FragStencilRefEXT variable %{vid} must use Output storage class"
                        ),
                    ));
                }
                if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                    if int_types.get(&pointee).copied() != Some(32) {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!(
                                "BuiltIn FragStencilRefEXT variable %{vid} must be a 32-bit integer scalar"
                            ),
                        ));
                    }
                }
            }
        }
    }
    if !bary_coord_vars.is_empty() {
        if !has_frag_bary_cap || !has_frag_bary_ext {
            return Err(AlError::parse(
                "shader::spirv",
                "BuiltIn BaryCoordKHR requires OpCapability FragmentBarycentricKHR and SPV_KHR_fragment_shader_barycentric",
            ));
        }
        for &vid in &bary_coord_vars {
            if let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) {
                if sc != SC_INPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "BuiltIn BaryCoordKHR variable %{vid} must use Input storage class"
                        ),
                    ));
                }
                if let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) {
                    let is_v3f32 = vec_types.get(&pointee).is_some_and(|&(comp, len)| {
                        len == 3 && float_types.get(&comp).copied() == Some(32)
                    });
                    if !is_v3f32 {
                        return Err(AlError::parse(
                            "shader::spirv",
                            format!("BuiltIn BaryCoordKHR variable %{vid} must be vec3<f32>"),
                        ));
                    }
                }
            }
        }
    }
    for (vid, bi) in builtin_var_decos {
        let Some(&(ptr_ty, sc)) = var_ptr_types.get(&vid) else {
            continue;
        };
        let Some(&(_, pointee)) = pointer_types.get(&ptr_ty) else {
            continue;
        };
        let is_scalar_i32 = int_types.get(&pointee).copied() == Some(32);
        let is_scalar_f32 = float_types.get(&pointee).copied() == Some(32);
        let is_scalar_bool = bool_types.contains(&pointee);
        let is_v3_i32 = vec_types
            .get(&pointee)
            .is_some_and(|&(comp, len)| len == 3 && int_types.get(&comp).copied() == Some(32));
        let is_v3_f32 = vec_types
            .get(&pointee)
            .is_some_and(|&(comp, len)| len == 3 && float_types.get(&comp).copied() == Some(32));
        let is_v4_f32 = vec_types
            .get(&pointee)
            .is_some_and(|&(comp, len)| len == 4 && float_types.get(&comp).copied() == Some(32));
        match bi {
            BUILTIN_POSITION => {
                if !is_v4_f32 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn Position variable %{vid} must be vec4<f32>"),
                    ));
                }
            }
            BUILTIN_FRAG_COORD => {
                if sc != SC_INPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn FragCoord variable %{vid} must use Input storage class"),
                    ));
                }
                if !is_v4_f32 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn FragCoord variable %{vid} must be vec4<f32>"),
                    ));
                }
            }
            BUILTIN_FRONT_FACING => {
                if sc != SC_INPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn FrontFacing variable %{vid} must use Input storage class"),
                    ));
                }
                if !is_scalar_bool {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn FrontFacing variable %{vid} must be bool"),
                    ));
                }
            }
            BUILTIN_SAMPLE_ID => {
                if sc != SC_INPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn SampleId variable %{vid} must use Input storage class"),
                    ));
                }
                if !is_scalar_i32 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn SampleId variable %{vid} must be a 32-bit integer scalar"),
                    ));
                }
            }
            BUILTIN_FRAG_DEPTH => {
                if sc != SC_OUTPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn FragDepth variable %{vid} must use Output storage class"),
                    ));
                }
                if !is_scalar_f32 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn FragDepth variable %{vid} must be f32"),
                    ));
                }
            }
            BUILTIN_NUM_WORKGROUPS
            | BUILTIN_WORKGROUP_ID
            | BUILTIN_LOCAL_INVOCATION_ID
            | BUILTIN_GLOBAL_INVOCATION_ID => {
                let bi_name = match bi {
                    BUILTIN_NUM_WORKGROUPS => "NumWorkgroups",
                    BUILTIN_WORKGROUP_ID => "WorkgroupId",
                    BUILTIN_LOCAL_INVOCATION_ID => "LocalInvocationId",
                    BUILTIN_GLOBAL_INVOCATION_ID => "GlobalInvocationId",
                    _ => "invocation",
                };
                if sc != SC_INPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn {bi_name} variable %{vid} must use Input storage class"),
                    ));
                }
                if !is_v3_i32 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "BuiltIn {bi_name} variable %{vid} must be a 3-component 32-bit integer vector"
                        ),
                    ));
                }
            }
            BUILTIN_LOCAL_INVOCATION_INDEX
            | BUILTIN_SUBGROUP_SIZE
            | BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID
            | BUILTIN_VERTEX_INDEX
            | BUILTIN_INSTANCE_INDEX => {
                let bi_name = match bi {
                    BUILTIN_LOCAL_INVOCATION_INDEX => "LocalInvocationIndex",
                    BUILTIN_SUBGROUP_SIZE => "SubgroupSize",
                    BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID => "SubgroupLocalInvocationId",
                    BUILTIN_VERTEX_INDEX => "VertexIndex",
                    BUILTIN_INSTANCE_INDEX => "InstanceIndex",
                    _ => "index",
                };
                if sc != SC_INPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn {bi_name} variable %{vid} must use Input storage class"),
                    ));
                }
                if !is_scalar_i32 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "BuiltIn {bi_name} variable %{vid} must be a 32-bit integer scalar"
                        ),
                    ));
                }
            }
            BUILTIN_BARY_COORD_KHR => {
                if sc != SC_INPUT {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "BuiltIn BaryCoordKHR variable %{vid} must use Input storage class"
                        ),
                    ));
                }
                if !is_v3_f32 {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!("BuiltIn BaryCoordKHR variable %{vid} must be vec3<f32>"),
                    ));
                }
            }
            _ => {}
        }
    }

    for (grp_id, targets) in group_decorates {
        let has_set = descriptor_set_vars.contains(&grp_id);
        let has_bind = binding_vars.contains(&grp_id);
        let is_block = block_structs.contains(&grp_id);
        let is_builtin = builtin_structs.contains(&grp_id);
        let has_array_stride = array_stride_targets.contains(&grp_id);
        let has_location = location_deco_targets.contains(&grp_id);
        for target in targets {
            if has_set {
                descriptor_set_vars.insert(target);
            }
            if has_bind {
                binding_vars.insert(target);
            }
            if is_block {
                block_structs.insert(target);
            }
            if is_builtin {
                builtin_structs.insert(target);
            }
            if has_array_stride {
                array_stride_targets.insert(target);
            }
            if has_location {
                location_deco_targets.insert(target);
            }
        }
    }
    for (struct_id, member_idx) in member_decorate_targets {
        let Some(members) = struct_member_types.get(&struct_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!("OpMemberDecorate target %{struct_id} is not a declared OpTypeStruct"),
            ));
        };
        if (member_idx as usize) >= members.len() {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpMemberDecorate member index {member_idx} out of bounds for OpTypeStruct %{struct_id} ({} members)",
                    members.len()
                ),
            ));
        }
    }
    for target_id in array_stride_targets {
        if decoration_groups.contains(&target_id) {
            continue;
        }
        if !(array_elem_types.contains_key(&target_id)
            || runtime_array_types.contains(&target_id)
            || pointer_types.contains_key(&target_id))
        {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpDecorate ArrayStride target %{target_id} must be OpTypeArray, OpTypeRuntimeArray, or OpTypePointer"
                ),
            ));
        }
    }
    for (deco_name, targets) in [
        ("DescriptorSet", &descriptor_set_vars),
        ("Binding", &binding_vars),
    ] {
        for &target_id in targets {
            if decoration_groups.contains(&target_id) {
                continue;
            }
            match var_ptr_types.get(&target_id) {
                Some(&(_, sc)) if sc != SC_FUNCTION => {}
                Some(_) => {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDecorate {deco_name} target %{target_id} cannot be a StorageClass Function OpVariable"
                        ),
                    ));
                }
                None => {
                    return Err(AlError::parse(
                        "shader::spirv",
                        format!(
                            "OpDecorate {deco_name} target %{target_id} must be a module-scope OpVariable"
                        ),
                    ));
                }
            }
        }
    }
    for target_id in location_deco_targets {
        if decoration_groups.contains(&target_id) {
            continue;
        }
        match var_ptr_types.get(&target_id) {
            Some(&(
                _,
                SC_INPUT
                | SC_OUTPUT
                | SC_RAY_PAYLOAD_KHR
                | SC_INCOMING_RAY_PAYLOAD_KHR
                | SC_CALLABLE_DATA_KHR
                | SC_INCOMING_CALLABLE_DATA_KHR
                | SC_HIT_ATTRIBUTE_KHR,
            )) => {}
            Some(&(_, sc)) => {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpDecorate Location target %{target_id} has invalid storage class {sc} (expected Input, Output, RayPayloadKHR, IncomingRayPayloadKHR, CallableDataKHR, IncomingCallableDataKHR, or HitAttributeKHR)"
                    ),
                ));
            }
            None => {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "OpDecorate Location target %{target_id} must be a module-scope OpVariable"
                    ),
                ));
            }
        }
    }
    for (var_id, sc) in descriptor_vars {
        let sc_name = match sc {
            SC_UNIFORM_CONSTANT => "UniformConstant",
            SC_UNIFORM => "Uniform",
            SC_STORAGE_BUFFER => "StorageBuffer",
            _ => "descriptor",
        };
        if !descriptor_set_vars.contains(&var_id) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "module-scope {sc_name} OpVariable %{var_id} is missing OpDecorate DescriptorSet"
                ),
            ));
        }
        if !binding_vars.contains(&var_id) {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "module-scope {sc_name} OpVariable %{var_id} is missing OpDecorate Binding"
                ),
            ));
        }
    }
    for struct_id in block_structs {
        if decoration_groups.contains(&struct_id) {
            continue;
        }
        let Some(members) = struct_member_types.get(&struct_id) else {
            return Err(AlError::parse(
                "shader::spirv",
                format!(
                    "OpDecorate Block/BufferBlock target %{struct_id} is not a declared OpTypeStruct"
                ),
            ));
        };
        if builtin_structs.contains(&struct_id) {
            continue;
        }
        let offsets = struct_member_offsets.get(&struct_id);
        let builtin_members = struct_builtin_members.get(&struct_id);
        // Skip BuiltIn-decorated interface blocks (such as gl_PerVertex).
        if builtin_members.is_some_and(|bm| !bm.is_empty())
            && (0..members.len() as u32).all(|m| builtin_members.is_some_and(|bm| bm.contains(&m)))
        {
            continue;
        }
        for member_idx in 0..members.len() as u32 {
            if builtin_members.is_some_and(|bm| bm.contains(&member_idx)) {
                continue;
            }
            if !offsets.is_some_and(|o| o.contains(&member_idx)) {
                return Err(AlError::parse(
                    "shader::spirv",
                    format!(
                        "Block/BufferBlock OpTypeStruct %{struct_id} member {member_idx} is missing OpMemberDecorate Offset"
                    ),
                ));
            }
        }
    }

    Ok(SpirvValidationReport {
        version,
        bound,
        instruction_count,
        execution_model,
        uses_ray_query,
        uses_subgroup_ops,
        uses_image_sampling,
        uses_uniform_buffers,
        uses_bindless_descriptors,
        selection_merge_count,
        loop_merge_count,
    })
}

/// Rewrites every Set 0 `OpDecorate <id> Binding <n>` instruction in `spirv` using `map_binding`.
pub fn transform_spirv_bindings(spirv: &mut [u32], mut map_binding: impl FnMut(u32) -> u32) {
    if spirv.len() < 5 || spirv[0] != SPIRV_MAGIC {
        return;
    }
    let mut idx = 5usize;
    while idx < spirv.len() {
        let word0 = spirv[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || idx.checked_add(wc).map_or(true, |end| end > spirv.len()) {
            break;
        }
        if op == OP_DECORATE && wc >= 4 && spirv[idx + 2] == DEC_BINDING {
            spirv[idx + 3] = map_binding(spirv[idx + 3]);
        }
        idx += wc;
    }
}

/// Shifts every Set 0 `OpDecorate <id> Binding <n>` instruction in `spirv` by `delta`.
pub fn shift_spirv_bindings(spirv: &mut [u32], delta: u32) {
    if delta != 0 {
        transform_spirv_bindings(spirv, |b| b.saturating_add(delta));
    }
}

/// Builds a genuine AMD RDNA2 machine-word compute ALU kernel:
/// `out[gid.x] = in[gid.x] * 1.5 + 0.25 + 2.0`.
#[must_use]
pub fn build_rdna2_compute_alu_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = input storage buffer, s[4..7] = output storage buffer, v0 = gid.x
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.v_mov_b32(2, Rdna2Operand::Literal32(1.5f32.to_bits()));
    enc.v_mov_b32(3, Rdna2Operand::Literal32(0.25f32.to_bits()));
    enc.v_fma_f32(
        4,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::Vgpr(3),
    );
    enc.v_mov_b32(5, Rdna2Operand::InlineFloatBits(2.0f32.to_bits()));
    enc.v_add_f32(6, Rdna2Operand::Vgpr(4), 5);
    enc.buffer_store_dword(6, 0, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Builds an RDNA2 compute kernel exercising `v_rsq_f32`, `v_sqrt_f32`, `v_min_f32`,
/// `v_max_f32` and `v_fma_f32`:
/// `out[i] = min(rsq(x), sqrt(x)) * 2.0 + max(rsq(x), sqrt(x))` with `x = in[i]`.
#[must_use]
pub fn build_rdna2_valu_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = input storage buffer, s[4..7] = output storage buffer
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.v_rsq_f32(2, Rdna2Operand::Vgpr(1));
    enc.v_sqrt_f32(3, Rdna2Operand::Vgpr(1));
    enc.v_min_f32(4, Rdna2Operand::Vgpr(2), Rdna2Operand::Vgpr(3));
    enc.v_max_f32(5, Rdna2Operand::Vgpr(2), Rdna2Operand::Vgpr(3));
    enc.v_fma_f32(
        6,
        Rdna2Operand::Vgpr(4),
        Rdna2Operand::InlineFloatBits(2.0f32.to_bits()),
        Rdna2Operand::Vgpr(5),
    );
    enc.buffer_store_dword(6, 0, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Builds an RDNA2 compute kernel exercising `v_cvt_pkrtz_f16_f32`:
/// `out[i] = pack_f16x2_rtz(x, -x)` with `x = in[i]` (low half = `x`, high half = `-x`).
/// The `u32` result is written to the output buffer as raw bits.
#[must_use]
pub fn build_rdna2_pkrtz_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = input storage buffer, s[4..7] = output storage buffer
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.v_mul_f32(2, Rdna2Operand::InlineFloatBits((-1.0f32).to_bits()), 1);
    enc.v_cvt_pkrtz_f16_f32(3, Rdna2Operand::Vgpr(1), 2);
    enc.buffer_store_dword(3, 0, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Builds a genuine AMD RDNA2 machine-word inline ray-tracing (`IMAGE_BVH64_INTERSECT_RAY` `0xE7`)
/// shader that traces 64x64 primary camera rays, blends triangle barycentrics vs a vertical sky
/// gradient, packs RGBA8, and stores into an output `u32` storage buffer.
#[must_use]
pub fn build_rdna2_rayquery_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = TLAS (binding 0), s[4..7] = RGBA8 u32 output buffer (binding 1)
    // v0 = gid.x (0..63), v1 = gid.y (0..63)
    // Execute Whole-Wave Mode s_wqm_b64 on exec mask so pre-CFG WWM lowering is exercised on real RDNA2 bytecode.
    enc.s_wqm_b64(Rdna2Operand::Sgpr(12), Rdna2Operand::ExecLo);

    // Pixel coordinates:
    // u = (f32(gid.x) + 0.5) * (1/64)
    // v = (f32(gid.y) + 0.5) * (1/64)
    // px = u * 2.0 - 1.0, py = 1.0 - v * 2.0
    enc.v_cvt_f32_u32(2, Rdna2Operand::Vgpr(0));
    enc.v_cvt_f32_u32(3, Rdna2Operand::Vgpr(1));
    enc.v_add_f32(2, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 2);
    enc.v_add_f32(3, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 3);
    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 64.0f32).to_bits()));
    enc.v_mul_f32(2, Rdna2Operand::Vgpr(4), 2); // v2 = u
    enc.v_mul_f32(3, Rdna2Operand::Vgpr(4), 3); // v3 = v

    enc.v_mov_b32(5, Rdna2Operand::InlineFloatBits((-1.0f32).to_bits()));
    enc.v_fma_f32(
        6,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::InlineFloatBits(2.0f32.to_bits()),
        Rdna2Operand::Vgpr(5),
    ); // v6 = px = u*2 - 1

    enc.v_mov_b32(7, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_fma_f32(
        7,
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    ); // v7 = py = 1 - v*2

    // Pack IMAGE_BVH64_INTERSECT_RAY vaddr block starting at v8 (v8..v19):
    // v8..v9 = node_ptr (0, 0), v10 = tmax (100.0)
    // v11..v13 = ray_origin (0.0, 0.0, 2.0)
    // v14..v16 = ray_dir (px, py, -2.0)
    // v17..v19 = ray_inv_dir (1/px, 1/py, -0.5)
    enc.v_mov_b32(8, Rdna2Operand::InlineInt(0));
    enc.v_mov_b32(9, Rdna2Operand::InlineInt(0));
    enc.v_mov_b32(10, Rdna2Operand::Literal32(100.0f32.to_bits()));
    enc.v_mov_b32(11, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(12, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(13, Rdna2Operand::InlineFloatBits(2.0f32.to_bits()));
    enc.v_mov_b32(14, Rdna2Operand::Vgpr(6));
    enc.v_mov_b32(15, Rdna2Operand::Vgpr(7));
    enc.v_mov_b32(16, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_rcp_f32(17, Rdna2Operand::Vgpr(14));
    enc.v_rcp_f32(18, Rdna2Operand::Vgpr(15));
    enc.v_rcp_f32(19, Rdna2Operand::Vgpr(16));

    // Hardware BVH64 intersection: writes v20=t, v21=bary_u, v22=bary_v, v23=hit_flag (1.0 or 0.0)
    enc.image_bvh64_intersect_ray(20, 8, 0);

    // Hit barycentric RGB:
    // b0 = 1.0 - bary_u - bary_v (v24)
    enc.v_mov_b32(24, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(24), 21);
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(24), 22);

    // Sky miss gradient RGB based on (1.0 - v):
    // v25 = one_minus_v = 1.0 - v
    enc.v_mov_b32(25, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(25, Rdna2Operand::Vgpr(25), 3);
    // sky_r (v26) = 0.08
    enc.v_mov_b32(26, Rdna2Operand::Literal32(0.08f32.to_bits()));
    // sky_g (v27) = one_minus_v * 0.25 + 0.14
    enc.v_mov_b32(27, Rdna2Operand::Literal32(0.25f32.to_bits()));
    enc.v_mov_b32(28, Rdna2Operand::Literal32(0.14f32.to_bits()));
    enc.v_fma_f32(
        27,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(27),
        Rdna2Operand::Vgpr(28),
    );
    // sky_b (v28) = one_minus_v * 0.45 + 0.28
    enc.v_mov_b32(28, Rdna2Operand::Literal32(0.45f32.to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.28f32.to_bits()));
    enc.v_fma_f32(
        28,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    );

    // VCC = (0.5 < hit_flag)  => true when ray hit triangle
    enc.v_mov_b32(30, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
    enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(30), 23);

    // Select final RGB: v31=R, v32=G, v33=B
    enc.v_cndmask_b32(31, Rdna2Operand::Vgpr(26), 24);
    enc.v_cndmask_b32(32, Rdna2Operand::Vgpr(27), 21);
    enc.v_cndmask_b32(33, Rdna2Operand::Vgpr(28), 22);

    // Clamp to [0.0, 1.0] before unsigned float->u32 conversion.
    enc.v_max_f32(
        31,
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
    );
    enc.v_min_f32(
        31,
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );
    enc.v_max_f32(
        32,
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
    );
    enc.v_min_f32(
        32,
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );
    enc.v_max_f32(
        33,
        Rdna2Operand::Vgpr(33),
        Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
    );
    enc.v_min_f32(
        33,
        Rdna2Operand::Vgpr(33),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );

    // Convert [0..1] RGB to u8 [0..255] via floor(c * 255.0 + 0.5) -> v_cvt_u32_f32
    enc.v_mov_b32(34, Rdna2Operand::Literal32(255.0f32.to_bits()));
    enc.v_fma_f32(
        31,
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::Vgpr(34),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_fma_f32(
        32,
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::Vgpr(34),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_fma_f32(
        33,
        Rdna2Operand::Vgpr(33),
        Rdna2Operand::Vgpr(34),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_cvt_u32_f32(35, Rdna2Operand::Vgpr(31));
    enc.v_cvt_u32_f32(36, Rdna2Operand::Vgpr(32));
    enc.v_cvt_u32_f32(37, Rdna2Operand::Vgpr(33));

    // Pack RGBA8: r | (g << 8) | (b << 16) | (255 << 24)
    enc.v_mov_b32(38, Rdna2Operand::InlineInt(8));
    enc.v_mov_b32(39, Rdna2Operand::InlineInt(16));
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0xFF00_0000));
    enc.v_lshlrev_b32(36, Rdna2Operand::Vgpr(38), 36);
    enc.v_lshlrev_b32(37, Rdna2Operand::Vgpr(39), 37);
    enc.v_or_b32(35, Rdna2Operand::Vgpr(35), 36);
    enc.v_or_b32(35, Rdna2Operand::Vgpr(35), 37);
    enc.v_or_b32(35, Rdna2Operand::Vgpr(35), 40);

    // Output index: idx = (gid.y << 6) + gid.x
    enc.v_mov_b32(41, Rdna2Operand::InlineInt(6));
    enc.v_lshlrev_b32(42, Rdna2Operand::Vgpr(41), 1);
    enc.v_add_nc_u32(42, Rdna2Operand::Vgpr(42), 0);

    // Store packed RGBA8 u32 into binding 1 (s[4..7])
    enc.buffer_store_dword(35, 42, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles a raw RDNA2 machine-word stream through the full AnotherLayer compiler pipeline:
/// `Decode -> Lift -> Stage De-Merge -> Wave64->Wave32/WWM -> RayQuery Lower -> CFG Structurize -> SPIR-V 1.5`.
pub fn compile_rdna2_to_spirv(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    rdna2_words: &[u32],
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    compile_rdna2_to_spirv_inner(
        name,
        stage,
        workgroup_size,
        bindings,
        None,
        None,
        rdna2_words,
        wave_target,
        recorder,
    )
}

/// Compiles a raw RDNA2 machine-word stream with an optional explicit runtime
/// vertex-buffer-0 byte stride override for vertex-fetch shaders.
#[allow(clippy::too_many_arguments)]
pub fn compile_rdna2_to_spirv_with_vs_stride(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    vs_vertex_stride_bytes: Option<u32>,
    rdna2_words: &[u32],
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    compile_rdna2_to_spirv_inner(
        name,
        stage,
        workgroup_size,
        bindings,
        None,
        vs_vertex_stride_bytes,
        rdna2_words,
        wave_target,
        recorder,
    )
}

/// Compiles a raw RDNA2 machine-word stream with explicit graphics stage input attribute
/// / interpolant VGPR mappings (`StageInputAttr`).
#[allow(clippy::too_many_arguments)]
pub fn compile_rdna2_to_spirv_with_inputs(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    stage_inputs: &[StageInputAttr],
    rdna2_words: &[u32],
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    compile_rdna2_to_spirv_inner(
        name,
        stage,
        workgroup_size,
        bindings,
        Some(stage_inputs),
        None,
        rdna2_words,
        wave_target,
        recorder,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_rdna2_to_spirv_inner(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    stage_inputs: Option<&[StageInputAttr]>,
    vs_vertex_stride_bytes: Option<u32>,
    rdna2_words: &[u32],
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let start = Instant::now();
    let name = name.into();
    let decoded = Rdna2Decoder::decode(rdna2_words)?;
    let insn_count = decoded.len();

    let lifted = match stage_inputs {
        Some(inputs) => lift_rdna2_to_ir_with_inputs_and_vs_stride(
            name.clone(),
            stage,
            workgroup_size,
            bindings,
            inputs,
            vs_vertex_stride_bytes,
            &decoded,
        )?,
        None => lift_rdna2_to_ir_with_vs_stride(
            name.clone(),
            stage,
            workgroup_size,
            bindings,
            vs_vertex_stride_bytes,
            &decoded,
        )?,
    };
    let mut demerged = demerge_stages(&lifted)?;
    let mut module = demerged.remove(0);

    let wave_rep = lower_wave64_to_wave32(&mut module, wave_target)?;
    let rq_rep = lower_bvh_to_ray_query(&mut module, recorder)?;
    structurize_cfg(&mut module)?;

    let spirv = emit_spirv(&module)?;

    if let Some(rec) = recorder {
        let wall_us = start.elapsed().as_micros().max(1) as u64;
        rec.record_pso_activity(1, 0, 1);
        let mut fields = BTreeMap::new();
        fields.insert("shader".to_owned(), TelemetryValue::Str(name.clone()));
        fields.insert(
            "rdna2_insns".to_owned(),
            TelemetryValue::U64(insn_count as u64),
        );
        fields.insert(
            "spirv_words".to_owned(),
            TelemetryValue::U64(spirv.words.len() as u64),
        );
        fields.insert(
            "wave64_ops_lowered".to_owned(),
            TelemetryValue::U64(wave_rep.wave64_ops_lowered),
        );
        fields.insert(
            "wqm_ops_lowered".to_owned(),
            TelemetryValue::U64(wave_rep.wqm_ops_lowered),
        );
        fields.insert(
            "bvh64_ops_lowered".to_owned(),
            TelemetryValue::U64(rq_rep.bvh64_ops_lowered),
        );
        fields.insert(
            "uses_ray_query".to_owned(),
            TelemetryValue::Bool(spirv.validation.uses_ray_query),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "shader.rdna2_to_spirv",
            Some(wall_us),
            format!(
                "Compiled RDNA2 shader `{name}` ({insn_count} insns -> {} SPIR-V 1.5 words, ray_query={}, wqm_lowered={})",
                spirv.words.len(),
                spirv.validation.uses_ray_query,
                wave_rep.wqm_ops_lowered
            ),
            fields,
        );
    }

    Ok(CompiledRdna2Shader {
        name,
        rdna2_instruction_count: insn_count,
        ir_module: module,
        spirv,
    })
}

/// Compiles the M4 RDNA2 compute ALU program (`v_fma_f32` + `v_add_f32`) to SPIR-V 1.5.
pub fn compile_m4_compute_alu_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_compute_alu_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_compute_alu",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Compiles the RDNA2 VALU parity program (`v_rsq_f32` / `v_sqrt_f32` / `v_min_f32` /
/// `v_max_f32` / `v_fma_f32`) to SPIR-V 1.5.
pub fn compile_m4_valu_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_valu_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_valu",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Compiles the RDNA2 `v_cvt_pkrtz_f16_f32` parity program to SPIR-V 1.5.
pub fn compile_m4_pkrtz_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_pkrtz_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_pkrtz",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Compiles the M4 RDNA2 hardware `IMAGE_BVH64_INTERSECT_RAY` (`0xE7`) program into a
/// SPIR-V 1.5 `SPV_KHR_ray_query` compute module.
pub fn compile_m4_rayquery_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_rayquery_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::AccelerationStructure,
            name: "tlas".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_rgba8".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_rayquery_triangle",
        ShaderStage::Compute,
        [8, 8, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Canonical 3D triangle vertices used by both GPU BLAS and pure-Rust Möller–Trumbore reference.
pub const M4_TRIANGLE_VERTICES: [[f32; 3]; 3] =
    [[0.0, 0.75, 0.0], [-0.75, -0.65, 0.0], [0.75, -0.65, 0.0]];

/// Canonical 3D tilted triangle vertices used by the M4 4K RT ON (`3840x2160`) RayQuery gate.
pub const M4_4K_RT_TRIANGLE_VERTICES: [[f32; 3]; 3] = [
    [0.0, 0.78, 0.35],
    [-0.78, -0.62, -0.25],
    [0.78, -0.62, 0.15],
];

fn encode_4k_pixel_index(enc: &mut Rdna2Encoder, v_dst: u8, v_tmp: u8) {
    // 3840 = 2048 + 1024 + 512 + 256
    enc.v_lshlrev_b32(v_dst, Rdna2Operand::InlineInt(11), 1);
    enc.v_lshlrev_b32(v_tmp, Rdna2Operand::InlineInt(10), 1);
    enc.v_add_nc_u32(v_dst, Rdna2Operand::Vgpr(v_dst), v_tmp);
    enc.v_lshlrev_b32(v_tmp, Rdna2Operand::InlineInt(9), 1);
    enc.v_add_nc_u32(v_dst, Rdna2Operand::Vgpr(v_dst), v_tmp);
    enc.v_lshlrev_b32(v_tmp, Rdna2Operand::InlineInt(8), 1);
    enc.v_add_nc_u32(v_dst, Rdna2Operand::Vgpr(v_dst), v_tmp);
    enc.v_add_nc_u32(v_dst, Rdna2Operand::Vgpr(v_dst), 0);
}

fn encode_clamp_pack_store_4k(
    enc: &mut Rdna2Encoder,
    v_r: u8,
    v_g: u8,
    v_b: u8,
    v_scratch: u8,
    srsrc_sgpr: u8,
) {
    for vc in [v_r, v_g, v_b] {
        enc.v_max_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
        );
        enc.v_min_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
        );
    }
    let v_255 = v_scratch;
    enc.v_mov_b32(v_255, Rdna2Operand::Literal32(255.0f32.to_bits()));
    for vc in [v_r, v_g, v_b] {
        enc.v_fma_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::Vgpr(v_255),
            Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        );
    }
    let v_ur = v_scratch + 1;
    let v_ug = v_scratch + 2;
    let v_ub = v_scratch + 3;
    enc.v_cvt_u32_f32(v_ur, Rdna2Operand::Vgpr(v_r));
    enc.v_cvt_u32_f32(v_ug, Rdna2Operand::Vgpr(v_g));
    enc.v_cvt_u32_f32(v_ub, Rdna2Operand::Vgpr(v_b));

    let v_alpha = v_scratch + 4;
    let v_idx = v_scratch + 5;
    let v_idx_tmp = v_scratch + 6;
    enc.v_mov_b32(v_alpha, Rdna2Operand::Literal32(0xFF00_0000));
    enc.v_lshlrev_b32(v_ug, Rdna2Operand::InlineInt(8), v_ug);
    enc.v_lshlrev_b32(v_ub, Rdna2Operand::InlineInt(16), v_ub);
    enc.v_or_b32(v_ur, Rdna2Operand::Vgpr(v_ur), v_ug);
    enc.v_or_b32(v_ur, Rdna2Operand::Vgpr(v_ur), v_ub);
    enc.v_or_b32(v_ur, Rdna2Operand::Vgpr(v_ur), v_alpha);

    encode_4k_pixel_index(enc, v_idx, v_idx_tmp);
    enc.buffer_store_dword(v_ur, v_idx, srsrc_sgpr, 0);
}

/// Builds a genuine AMD RDNA2 4K (`3840x2160`) RT OFF shader (no RayQuery ops) that
/// evaluates analytical barycentric triangle shading over a deep slate sky gradient.
#[must_use]
pub fn build_rdna2_4k_rtoff_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = RGBA8 u32 output buffer (binding 0), v0 = gid.x, v1 = gid.y
    enc.s_wqm_b64(Rdna2Operand::Sgpr(12), Rdna2Operand::ExecLo);

    enc.v_cvt_f32_u32(2, Rdna2Operand::Vgpr(0));
    enc.v_cvt_f32_u32(3, Rdna2Operand::Vgpr(1));
    enc.v_add_f32(2, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 2);
    enc.v_add_f32(3, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 3);

    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 3840.0f32).to_bits()));
    enc.v_mul_f32(2, Rdna2Operand::Vgpr(4), 2); // v2 = u
    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 2160.0f32).to_bits()));
    enc.v_mul_f32(3, Rdna2Operand::Vgpr(4), 3); // v3 = v

    enc.v_mov_b32(5, Rdna2Operand::InlineFloatBits((-1.0f32).to_bits()));
    enc.v_fma_f32(
        6,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::InlineFloatBits(2.0f32.to_bits()),
        Rdna2Operand::Vgpr(5),
    ); // v6 = px = u*2 - 1

    enc.v_mov_b32(7, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_fma_f32(
        7,
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    ); // v7 = py = 1 - v*2

    // Analytical barycentrics for V0=(0, 0.75), V1=(-0.75, -0.65), V2=(0.75, -0.65):
    enc.v_mov_b32(8, Rdna2Operand::Literal32((1.0f32 / 2.1f32).to_bits()));
    enc.v_mov_b32(28, Rdna2Operand::Literal32(1.5f32.to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.975f32.to_bits()));
    enc.v_fma_f32(
        9,
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    );
    enc.v_mul_f32(9, Rdna2Operand::Vgpr(8), 9); // v9 = b0

    enc.v_mov_b32(28, Rdna2Operand::Literal32((-0.75f32).to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.5625f32.to_bits()));
    enc.v_fma_f32(
        10,
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    );
    enc.v_mov_b32(30, Rdna2Operand::Literal32((-1.40f32).to_bits()));
    enc.v_mul_f32(11, Rdna2Operand::Vgpr(30), 6);
    enc.v_add_f32(10, Rdna2Operand::Vgpr(11), 10);
    enc.v_mul_f32(10, Rdna2Operand::Vgpr(8), 10); // v10 = b1

    enc.v_fma_f32(
        12,
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    );
    enc.v_mov_b32(30, Rdna2Operand::Literal32(1.40f32.to_bits()));
    enc.v_mul_f32(13, Rdna2Operand::Vgpr(30), 6);
    enc.v_add_f32(12, Rdna2Operand::Vgpr(13), 12);
    enc.v_mul_f32(12, Rdna2Operand::Vgpr(8), 12); // v12 = b2

    enc.v_min_f32(14, Rdna2Operand::Vgpr(9), Rdna2Operand::Vgpr(10));
    enc.v_min_f32(14, Rdna2Operand::Vgpr(14), Rdna2Operand::Vgpr(12)); // v14 = min_b

    // Cool slate-blue sky gradient for RT OFF
    enc.v_mov_b32(15, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(15, Rdna2Operand::Vgpr(15), 3); // one_minus_v
    enc.v_mov_b32(16, Rdna2Operand::Literal32(0.07f32.to_bits())); // sky_r
    enc.v_mov_b32(28, Rdna2Operand::Literal32(0.24f32.to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.14f32.to_bits()));
    enc.v_fma_f32(
        17,
        Rdna2Operand::Vgpr(15),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    ); // sky_g
    enc.v_mov_b32(28, Rdna2Operand::Literal32(0.42f32.to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.26f32.to_bits()));
    enc.v_fma_f32(
        18,
        Rdna2Operand::Vgpr(15),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    ); // sky_b

    // VCC = (0.0 < min_b)
    enc.v_mov_b32(19, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(19), 14);

    enc.v_cndmask_b32(20, Rdna2Operand::Vgpr(16), 9);
    enc.v_cndmask_b32(21, Rdna2Operand::Vgpr(17), 10);
    enc.v_cndmask_b32(22, Rdna2Operand::Vgpr(18), 12);

    encode_clamp_pack_store_4k(&mut enc, 20, 21, 22, 32, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Builds a genuine AMD RDNA2 4K (`3840x2160`) RT ON shader (`IMAGE_BVH64_INTERSECT_RAY 0xE7`)
/// shooting 8,294,400 primary camera rays and shading hits with barycentrics + 3D ray-depth lighting.
#[must_use]
pub fn build_rdna2_4k_rton_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = TLAS (binding 0), s[4..7] = RGBA8 u32 output buffer (binding 1)
    enc.s_wqm_b64(Rdna2Operand::Sgpr(12), Rdna2Operand::ExecLo);

    enc.v_cvt_f32_u32(2, Rdna2Operand::Vgpr(0));
    enc.v_cvt_f32_u32(3, Rdna2Operand::Vgpr(1));
    enc.v_add_f32(2, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 2);
    enc.v_add_f32(3, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 3);

    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 3840.0f32).to_bits()));
    enc.v_mul_f32(2, Rdna2Operand::Vgpr(4), 2);
    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 2160.0f32).to_bits()));
    enc.v_mul_f32(3, Rdna2Operand::Vgpr(4), 3);

    enc.v_mov_b32(5, Rdna2Operand::InlineFloatBits((-1.0f32).to_bits()));
    enc.v_fma_f32(
        6,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::InlineFloatBits(2.0f32.to_bits()),
        Rdna2Operand::Vgpr(5),
    );
    enc.v_mov_b32(7, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_fma_f32(
        7,
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );

    // Ray packet v8..v19
    enc.v_mov_b32(8, Rdna2Operand::InlineInt(0));
    enc.v_mov_b32(9, Rdna2Operand::InlineInt(0));
    enc.v_mov_b32(10, Rdna2Operand::Literal32(100.0f32.to_bits()));
    enc.v_mov_b32(11, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(12, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(13, Rdna2Operand::InlineFloatBits(2.0f32.to_bits()));
    enc.v_mov_b32(14, Rdna2Operand::Vgpr(6));
    enc.v_mov_b32(15, Rdna2Operand::Vgpr(7));
    enc.v_mov_b32(16, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_rcp_f32(17, Rdna2Operand::Vgpr(14));
    enc.v_rcp_f32(18, Rdna2Operand::Vgpr(15));
    enc.v_rcp_f32(19, Rdna2Operand::Vgpr(16));

    // Hardware ray query -> v20=t_hit, v21=bary_u, v22=bary_v, v23=hit_flag
    enc.image_bvh64_intersect_ray(20, 8, 0);

    // b0 = 1.0 - bary_u - bary_v
    enc.v_mov_b32(24, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(24), 21);
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(24), 22);

    // depth_shade = clamp(2.45 - t_hit, 0.35, 1.0)
    enc.v_mov_b32(25, Rdna2Operand::Literal32(2.45f32.to_bits()));
    enc.v_sub_f32(25, Rdna2Operand::Vgpr(25), 20);
    enc.v_max_f32(
        25,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Literal32(0.35f32.to_bits()),
    );
    enc.v_min_f32(
        25,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );

    // Hit shaded RGB with warm specular depth rim
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.12f32.to_bits()));
    enc.v_fma_f32(
        26,
        Rdna2Operand::Vgpr(24),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(40),
    );
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.08f32.to_bits()));
    enc.v_fma_f32(
        27,
        Rdna2Operand::Vgpr(21),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(40),
    );
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.04f32.to_bits()));
    enc.v_fma_f32(
        28,
        Rdna2Operand::Vgpr(22),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(40),
    );

    // Sky miss gradient (rich sunlit twilight gradient for RT ON)
    enc.v_mov_b32(29, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(29, Rdna2Operand::Vgpr(29), 3); // one_minus_v
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.18f32.to_bits()));
    enc.v_mov_b32(41, Rdna2Operand::Literal32(0.05f32.to_bits()));
    enc.v_fma_f32(
        30,
        Rdna2Operand::Vgpr(29),
        Rdna2Operand::Vgpr(40),
        Rdna2Operand::Vgpr(41),
    );
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.28f32.to_bits()));
    enc.v_mov_b32(41, Rdna2Operand::Literal32(0.10f32.to_bits()));
    enc.v_fma_f32(
        31,
        Rdna2Operand::Vgpr(29),
        Rdna2Operand::Vgpr(40),
        Rdna2Operand::Vgpr(41),
    );
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.52f32.to_bits()));
    enc.v_mov_b32(41, Rdna2Operand::Literal32(0.22f32.to_bits()));
    enc.v_fma_f32(
        32,
        Rdna2Operand::Vgpr(29),
        Rdna2Operand::Vgpr(40),
        Rdna2Operand::Vgpr(41),
    );

    enc.v_mov_b32(42, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
    enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(42), 23);

    enc.v_cndmask_b32(33, Rdna2Operand::Vgpr(30), 26);
    enc.v_cndmask_b32(34, Rdna2Operand::Vgpr(31), 27);
    enc.v_cndmask_b32(35, Rdna2Operand::Vgpr(32), 28);

    encode_clamp_pack_store_4k(&mut enc, 33, 34, 35, 43, 4);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M4 4K (`3840x2160`) RT OFF RDNA2 program to SPIR-V 1.5 (no RayQuery ops).
pub fn compile_m4_4k_rtoff_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_4k_rtoff_program();
    let bindings = vec![BindingDesc {
        set: 0,
        binding: 0,
        kind: BindingKind::StorageBufferU32 { readonly: false },
        name: "out_rgba8".to_owned(),
    }];
    compile_rdna2_to_spirv(
        "m4_rdna2_4k_rtoff",
        ShaderStage::Compute,
        [8, 8, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Compiles the M4 4K (`3840x2160`) RT ON RDNA2 program (`IMAGE_BVH64_INTERSECT_RAY`) to
/// SPIR-V 1.5 `SPV_KHR_ray_query`.
pub fn compile_m4_4k_rton_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_4k_rton_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::AccelerationStructure,
            name: "tlas".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_rgba8".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_4k_rton",
        ShaderStage::Compute,
        [8, 8, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Pure-Rust CPU reference evaluator for the 4K RT OFF scene (`width * height * 4` RGBA8 + foreground hits).
#[must_use]
pub fn reference_4k_rtoff_rgba8(width: u32, height: u32) -> (Vec<u8>, usize) {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let mut hits = 0usize;
    let inv_w = 1.0f32 / width as f32;
    let inv_h = 1.0f32 / height as f32;
    let inv_area = 1.0f32 / 2.1f32;

    for y in 0..height {
        let v = (y as f32 + 0.5) * inv_h;
        let py = 1.0f32 - v * 2.0f32;
        let one_minus_v = 1.0f32 - v;
        let sky_g = one_minus_v.mul_add(0.24, 0.14);
        let sky_b = one_minus_v.mul_add(0.42, 0.26);
        for x in 0..width {
            let u = (x as f32 + 0.5) * inv_w;
            let px = u * 2.0f32 - 1.0f32;

            let b0 = py.mul_add(1.5, 0.975) * inv_area;
            let b1 = (py.mul_add(-0.75, 0.5625) + (-1.40f32) * px) * inv_area;
            let b2 = (py.mul_add(-0.75, 0.5625) + 1.40f32 * px) * inv_area;
            let min_b = b0.min(b1).min(b2);

            let rgb = if 0.0f32 < min_b {
                hits += 1;
                [b0, b1, b2]
            } else {
                [0.07f32, sky_g, sky_b]
            };

            let r = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (out, hits)
}

/// Pure-Rust CPU Möller–Trumbore ray-triangle reference for the 4K RT ON scene
/// (`M4_4K_RT_TRIANGLE_VERTICES`, `width * height * 4` RGBA8 + ray-hit count).
#[must_use]
pub fn reference_4k_rton_rgba8(width: u32, height: u32) -> (Vec<u8>, usize) {
    let v0 = M4_4K_RT_TRIANGLE_VERTICES[0];
    let v1 = M4_4K_RT_TRIANGLE_VERTICES[1];
    let v2 = M4_4K_RT_TRIANGLE_VERTICES[2];
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let mut hits = 0usize;
    let origin = [0.0f32, 0.0f32, 2.0f32];
    let inv_w = 1.0f32 / width as f32;
    let inv_h = 1.0f32 / height as f32;

    for y in 0..height {
        let v = (y as f32 + 0.5) * inv_h;
        let py = 1.0f32 - v * 2.0f32;
        let one_minus_v = 1.0f32 - v;
        let sky_r = one_minus_v.mul_add(0.18, 0.05);
        let sky_g = one_minus_v.mul_add(0.28, 0.10);
        let sky_b = one_minus_v.mul_add(0.52, 0.22);
        for x in 0..width {
            let u = (x as f32 + 0.5) * inv_w;
            let px = u * 2.0f32 - 1.0f32;
            let dir = [px, py, -2.0f32];

            let rgb = match moller_trumbore(origin, dir, v0, e1, e2) {
                Some((t_hit, b1, b2)) => {
                    hits += 1;
                    let b0 = 1.0f32 - b1 - b2;
                    let depth_shade = (2.45f32 - t_hit).clamp(0.35, 1.0);
                    [
                        b0.mul_add(depth_shade, 0.12),
                        b1.mul_add(depth_shade, 0.08),
                        b2.mul_add(depth_shade, 0.04),
                    ]
                }
                None => [sky_r, sky_g, sky_b],
            };

            let r = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (out, hits)
}

/// Pure-Rust CPU reference evaluator for `m4_rdna2_compute_alu`.
#[must_use]
pub fn reference_compute_alu_f32(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| x.mul_add(1.5, 0.25) + 2.0).collect()
}

/// Pure-Rust CPU reference evaluator for `m4_rdna2_valu`. `rsq`/`sqrt` are inexact on GPUs
/// (the Vulkan spec allows a few ULP), so compare with a ULP tolerance rather than bit-for-bit.
#[must_use]
pub fn reference_valu_f32(input: &[f32]) -> Vec<f32> {
    input
        .iter()
        .map(|&x| {
            let r = 1.0f32 / x.sqrt();
            let s = x.sqrt();
            r.min(s).mul_add(2.0, r.max(s))
        })
        .collect()
}

/// Exact value of a finite binary16 bit pattern (sign ignored), as `f64`.
// Spec: IEEE 754-2019 binary16: 1 sign, 5 exponent (bias 15), 10 mantissa bits.
fn half_magnitude_f64(h: u16) -> f64 {
    let exp = i32::from((h >> 10) & 0x1F);
    let mant = f64::from(h & 0x3FF);
    if exp == 0 {
        mant * 2f64.powi(-24)
    } else {
        (1.0 + mant / 1024.0) * 2f64.powi(exp - 15)
    }
}

/// Independent reference for `f32 -> f16` round toward zero: the largest finite half whose
/// magnitude does not exceed `|x|` (searched, not computed with the shader's bit tricks).
/// NaN returns a quiet NaN pattern; Inf stays Inf; finite overflow saturates to `0x7BFF`.
#[must_use]
pub fn reference_f32_to_f16_rtz(x: f32) -> u16 {
    let sign: u16 = if x.is_sign_negative() { 0x8000 } else { 0 };
    if x.is_nan() {
        return sign | 0x7E00;
    }
    if x.is_infinite() {
        return sign | 0x7C00;
    }
    let mag = f64::from(x.abs());
    let mut best: u16 = 0;
    for h in 0..=0x7BFFu16 {
        if half_magnitude_f64(h) <= mag {
            best = h;
        } else {
            break;
        }
    }
    sign | best
}

/// Reference for `m4_rdna2_pkrtz`: `pack(x, -x)` as `(hi << 16) | lo` per input.
#[must_use]
pub fn reference_pkrtz_f16x2(input: &[f32]) -> Vec<u32> {
    input
        .iter()
        .map(|&x| {
            let lo = u32::from(reference_f32_to_f16_rtz(x));
            let hi = u32::from(reference_f32_to_f16_rtz(-x));
            (hi << 16) | lo
        })
        .collect()
}

/// Compares two packed `f16x2` words half by half; any NaN must match as NaN (payload and
/// sign of NaNs are not architecturally defined), everything else bit-exact.
#[must_use]
pub fn pkrtz_words_match(gpu: u32, reference: u32) -> bool {
    let is_nan = |h: u32| (h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0;
    [
        (gpu & 0xFFFF, reference & 0xFFFF),
        (gpu >> 16, reference >> 16),
    ]
    .iter()
    .all(|&(g, r)| if is_nan(r) { is_nan(g) } else { g == r })
}

/// Pure-Rust CPU Möller–Trumbore ray-triangle intersection reference for the 64x64
/// `m4_rdna2_rayquery_triangle` scene (`width * height * 4` RGBA8 bytes + hit pixel count).
#[must_use]
pub fn reference_rayquery_triangle_rgba8(width: u32, height: u32) -> (Vec<u8>, usize) {
    let v0 = M4_TRIANGLE_VERTICES[0];
    let v1 = M4_TRIANGLE_VERTICES[1];
    let v2 = M4_TRIANGLE_VERTICES[2];
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

    let mut out = Vec::with_capacity((width * height * 4) as usize);
    let mut hits = 0usize;
    let origin = [0.0f32, 0.0f32, 2.0f32];

    for y in 0..height {
        let v = (y as f32 + 0.5) / height as f32;
        let py = 1.0 - v * 2.0;
        let one_minus_v = 1.0 - v;
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let px = u * 2.0 - 1.0;
            let dir = [px, py, -2.0f32];

            let (rgb, hit) = match moller_trumbore(origin, dir, v0, e1, e2) {
                Some((_t, b1, b2)) => {
                    hits += 1;
                    let b0 = 1.0 - b1 - b2;
                    ([b0, b1, b2], true)
                }
                None => (
                    [
                        0.08,
                        one_minus_v.mul_add(0.25, 0.14),
                        one_minus_v.mul_add(0.45, 0.28),
                    ],
                    false,
                ),
            };
            let _ = hit;
            let r = (rgb[0] * 255.0 + 0.5) as u8;
            let g = (rgb[1] * 255.0 + 0.5) as u8;
            let b = (rgb[2] * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (out, hits)
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn moller_trumbore(
    origin: [f32; 3],
    dir: [f32; 3],
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
) -> Option<(f32, f32, f32)> {
    let pvec = cross(dir, e2);
    let det = dot(e1, pvec);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = [origin[0] - v0[0], origin[1] - v0[1], origin[2] - v0[2]];
    let u = dot(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross(tvec, e1);
    let v = dot(dir, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, qvec) * inv_det;
    if (0.001..=100.0).contains(&t) {
        Some((t, u, v))
    } else {
        None
    }
}

/// Generates a deterministic 32x32 RGBA8 test texture (`4,096` bytes, fits the 4 KiB pool)
/// with smooth color gradients, a crisp border, and a diagonal accent stripe.
#[must_use]
pub fn build_expanded_test_texture_rgba8(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let border = x == 0 || y == 0 || x + 1 == width || y + 1 == height;
            let diag = x == y || x + y + 1 == width;
            let (r, g, b) = if border {
                (245u8, 185u8, 45u8)
            } else if diag {
                (40u8, 225u8, 240u8)
            } else {
                let ru = ((x * 255) / width.max(1)) as u8;
                let gu = ((y * 255) / height.max(1)) as u8;
                let bu = (((x ^ y) * 8) & 0xFF) as u8;
                (ru, gu, bu)
            };
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

/// Builds a genuine AMD RDNA2 machine-word compute shader combining:
/// 1. Whole-Wave Mode (`s_wqm_b64`)
/// 2. Live 2D texture sampling (`MIMG` `IMAGE_SAMPLE_LZ` -> `OpImageSampleExplicitLod`)
/// 3. Structured `if/else` control flow (`v_cmp_eq_u32` + `s_cbranch_vccz` + `s_branch` -> `OpSelectionMerge` + `OpPhi`)
///
/// Operates over a 64x64 quadrant+checkerboard split.
#[must_use]
pub fn build_rdna2_expanded_tex_branch_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = Texture2D (binding 0), s[4..7] = Sampler (binding 1), s[8..11] = out_rgba8 (binding 2)
    // v0 = gid.x (0..63), v1 = gid.y (0..63)
    enc.s_wqm_b64(Rdna2Operand::Sgpr(12), Rdna2Operand::ExecLo);

    // Tile 32x32 texture 2x2 across 64x64 output with exact texel-center UVs:
    // u = (f32(gid.x & 31) + 0.5) * (1/32), v = (f32(gid.y & 31) + 0.5) * (1/32)
    enc.v_and_b32(2, Rdna2Operand::InlineInt(31), 0);
    enc.v_and_b32(3, Rdna2Operand::InlineInt(31), 1);
    enc.v_cvt_f32_u32(4, Rdna2Operand::Vgpr(2));
    enc.v_cvt_f32_u32(5, Rdna2Operand::Vgpr(3));
    enc.v_add_f32(4, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 4);
    enc.v_add_f32(5, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 5);
    enc.v_mov_b32(6, Rdna2Operand::Literal32((1.0f32 / 32.0f32).to_bits()));
    enc.v_mul_f32(4, Rdna2Operand::Vgpr(6), 4);
    enc.v_mul_f32(5, Rdna2Operand::Vgpr(6), 5);

    // Sample Texture2D (s[0..3]) with Sampler (s[4..7]) at UV=(v4, v5) -> v20..v23
    enc.image_sample_lz(20, 4, 0, 4, 0xF);

    // Quadrant + 8x8 checkerboard condition:
    // parity = (((gid.x >> 3) ^ (gid.y >> 3)) ^ ((gid.x >> 5) ^ (gid.y >> 5))) & 1
    enc.v_lshrrev_b32(8, Rdna2Operand::InlineInt(3), 0);
    enc.v_lshrrev_b32(9, Rdna2Operand::InlineInt(3), 1);
    enc.v_xor_b32(10, Rdna2Operand::Vgpr(8), 9);
    enc.v_lshrrev_b32(11, Rdna2Operand::InlineInt(5), 0);
    enc.v_lshrrev_b32(12, Rdna2Operand::InlineInt(5), 1);
    enc.v_xor_b32(13, Rdna2Operand::Vgpr(11), 12);
    enc.v_xor_b32(10, Rdna2Operand::Vgpr(10), 13);
    enc.v_and_b32(10, Rdna2Operand::InlineInt(1), 10);
    enc.v_cmp_eq_u32(Rdna2Operand::InlineInt(1), 10);

    // Structured if (VCC != 0) { then } else { else }
    let br_else = enc.s_cbranch_vccz(0);

    // Then branch: direct sampled RGB -> v24, v25, v26
    enc.v_mov_b32(24, Rdna2Operand::Vgpr(20));
    enc.v_mov_b32(25, Rdna2Operand::Vgpr(21));
    enc.v_mov_b32(26, Rdna2Operand::Vgpr(22));
    let br_merge = enc.s_branch(0);

    // Else branch: inverted red + swizzled G/B -> v24, v25, v26
    let else_target = enc.current_word_offset();
    enc.patch_sopp_branch(br_else, else_target);
    enc.v_mov_b32(27, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(27), 20);
    enc.v_mov_b32(25, Rdna2Operand::Vgpr(22));
    enc.v_mov_b32(26, Rdna2Operand::Vgpr(21));

    // Merge block: clamp [0..1], convert to RGBA8, store to binding 2 (s[8..11])
    let merge_target = enc.current_word_offset();
    enc.patch_sopp_branch(br_merge, merge_target);
    for vc in [24u8, 25, 26] {
        enc.v_max_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
        );
        enc.v_min_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
        );
    }
    enc.v_mov_b32(28, Rdna2Operand::Literal32(255.0f32.to_bits()));
    for vc in [24u8, 25, 26] {
        enc.v_fma_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::Vgpr(28),
            Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        );
    }
    enc.v_cvt_u32_f32(29, Rdna2Operand::Vgpr(24));
    enc.v_cvt_u32_f32(30, Rdna2Operand::Vgpr(25));
    enc.v_cvt_u32_f32(31, Rdna2Operand::Vgpr(26));

    enc.v_mov_b32(32, Rdna2Operand::Literal32(0xFF00_0000));
    enc.v_lshlrev_b32(30, Rdna2Operand::InlineInt(8), 30);
    enc.v_lshlrev_b32(31, Rdna2Operand::InlineInt(16), 31);
    enc.v_or_b32(29, Rdna2Operand::Vgpr(29), 30);
    enc.v_or_b32(29, Rdna2Operand::Vgpr(29), 31);
    enc.v_or_b32(29, Rdna2Operand::Vgpr(29), 32);

    enc.v_lshlrev_b32(33, Rdna2Operand::InlineInt(6), 1);
    enc.v_add_nc_u32(33, Rdna2Operand::Vgpr(33), 0);
    enc.buffer_store_dword(29, 33, 8, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the expanded M4 RDNA2 shader (structured `if/else` branching + `IMAGE_SAMPLE_LZ`
/// 2D texture sampling) to SPIR-V 1.5.
pub fn compile_m4_expanded_tex_branch_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_expanded_tex_branch_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "pooled_tex2d".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "nearest_sampler".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_rgba8".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_tex_sample_branch",
        ShaderStage::Compute,
        [8, 8, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Pure-Rust CPU reference evaluator for `m4_rdna2_tex_sample_branch`, returning
/// `(rgba8_bytes, then_branch_pixels, else_branch_pixels)`.
#[must_use]
pub fn reference_expanded_tex_branch_rgba8(
    width: u32,
    height: u32,
    tex_w: u32,
    tex_h: u32,
    tex_rgba: &[u8],
) -> (Vec<u8>, usize, usize) {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let mut then_pixels = 0usize;
    let mut else_pixels = 0usize;

    for y in 0..height {
        for x in 0..width {
            let tx = (x & 31).min(tex_w.saturating_sub(1));
            let ty = (y & 31).min(tex_h.saturating_sub(1));
            let off = ((ty * tex_w + tx) as usize) * 4;
            let tex_r = f32::from(tex_rgba[off]) / 255.0;
            let tex_g = f32::from(tex_rgba[off + 1]) / 255.0;
            let tex_b = f32::from(tex_rgba[off + 2]) / 255.0;

            let parity = (((x >> 3) ^ (y >> 3)) ^ ((x >> 5) ^ (y >> 5))) & 1;
            let rgb = if parity == 1 {
                then_pixels += 1;
                [tex_r, tex_g, tex_b]
            } else {
                else_pixels += 1;
                [1.0 - tex_r, tex_b, tex_g]
            };

            let r = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (out, then_pixels, else_pixels)
}

/// Number of FMA loop iterations executed by `build_rdna2_compute_loop_program`.
pub const M4_LOOP_ITERATIONS: u32 = 8;

/// Builds a genuine AMD RDNA2 machine-word compute shader containing an 8-iteration
/// counted FMA accumulation loop (`OpLoopMerge` + `OpPhi`):
/// ```text
/// acc = 0.0f32;
/// for i in 0..8 { acc = fma(acc, 1.125f32, in[gid.x]); }
/// out[gid.x] = acc;
/// ```
#[must_use]
pub fn build_rdna2_compute_loop_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = in_buf (binding 0), s[4..7] = out_buf (binding 1), v0 = gid.x
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(3, Rdna2Operand::Literal32(1.125f32.to_bits()));
    enc.s_mov_b32(16, Rdna2Operand::InlineInt(0));

    let loop_hdr_off = enc.current_word_offset();
    enc.s_cmp_lt_u32(
        Rdna2Operand::Sgpr(16),
        Rdna2Operand::InlineInt(M4_LOOP_ITERATIONS as i32),
    );
    let br_exit = enc.s_cbranch_scc0(0);

    // Loop body: acc = acc * 1.125 + x; i = i + 1; branch loop_hdr
    enc.v_fma_f32(
        2,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Vgpr(1),
    );
    enc.s_add_u32(16, Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(1));
    let br_back = enc.s_branch(0);
    enc.patch_sopp_branch(br_back, loop_hdr_off);

    let loop_exit_off = enc.current_word_offset();
    enc.patch_sopp_branch(br_exit, loop_exit_off);
    enc.buffer_store_dword(2, 0, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M4 RDNA2 8-iteration loop shader (`OpLoopMerge` + `OpPhi`) to SPIR-V 1.5.
pub fn compile_m4_compute_loop_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_compute_loop_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_compute_loop",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Pure-Rust CPU bit-exact FMA reference evaluator for `m4_rdna2_compute_loop`.
#[must_use]
pub fn reference_compute_loop_f32(input: &[f32], iterations: u32) -> Vec<f32> {
    input
        .iter()
        .map(|&x| {
            let mut acc = 0.0f32;
            for _ in 0..iterations {
                acc = acc.mul_add(1.125f32, x);
            }
            acc
        })
        .collect()
}

/// Builds and compiles an original RDNA2 Vertex shader (`OpExecutionModel Vertex` with
/// `BuiltIn Position` + `Location 0` RGBA color output) to SPIR-V 1.5.
pub fn compile_m4_vertex_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    // Input location 0 -> v0 (x), v1 (y); location 1 -> v4..v7 (color RGBA)
    // Set v2 = 0.0, v3 = 1.0, export POS0 (target=12) from v[0..3], PARAM0 (target=32) from v[4..7].
    let mut enc = Rdna2Encoder::new();
    enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(3, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.exp(12, 0xF, false, false, [0, 1, 2, 3]);
    enc.exp(32, 0xF, false, true, [4, 5, 6, 7]);
    enc.s_endpgm();
    let words = enc.finish();
    compile_rdna2_to_spirv(
        "m4_rdna2_vertex",
        ShaderStage::Vertex,
        [1, 1, 1],
        Vec::new(),
        &words,
        wave_target,
        recorder,
    )
}

/// Builds and compiles an original RDNA2 Fragment shader (`OpExecutionModel Fragment` with
/// `OriginUpperLeft`, `Location 0` RGBA input -> `Location 0` RGBA output) to SPIR-V 1.5.
pub fn compile_m4_fragment_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    // Input location 0 -> v0..v3; scale RGB by 0.5 + 0.25 tint, preserve alpha, export MRT0 (target=0).
    let mut enc = Rdna2Encoder::new();
    enc.v_mov_b32(4, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
    enc.v_mov_b32(5, Rdna2Operand::Literal32(0.25f32.to_bits()));
    enc.v_fma_f32(
        0,
        Rdna2Operand::Vgpr(0),
        Rdna2Operand::Vgpr(4),
        Rdna2Operand::Vgpr(5),
    );
    enc.exp(0, 0xF, false, true, [0, 1, 2, 3]);
    enc.s_endpgm();
    let words = enc.finish();
    compile_rdna2_to_spirv(
        "m4_rdna2_fragment",
        ShaderStage::Fragment,
        [1, 1, 1],
        Vec::new(),
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the RDNA2 machine-word stream for the 3D Vertex shader:
/// - `v[0..3]`: `Location 0` clip-space `vec4` position
/// - `v[4..5]`: `Location 1` `vec2` UV
/// - `v[8..11]`: `Location 2` `vec4` vertex lighting/color
///
/// Emits `POS0` (`BuiltIn Position`), `PARAM0` (`Location 0` `vec2` UV), and `PARAM1` (`Location 1` `vec4` color).
#[must_use]
pub fn build_rdna2_3d_vertex_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.exp(12, 0xF, false, false, [0, 1, 2, 3]);
    enc.exp(32, 0x3, false, false, [4, 5, 0, 0]);
    enc.exp(33, 0xF, false, true, [8, 9, 10, 11]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the paired 3D RDNA2 Vertex shader (`OpExecutionModel Vertex`) to SPIR-V 1.5.
pub fn compile_m4_3d_vertex_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_3d_vertex_program();
    let stage_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec4F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec2F32,
            base_vgpr: 4,
        },
        StageInputAttr {
            location: 2,
            ty: IrType::Vec4F32,
            base_vgpr: 8,
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m4_rdna2_3d_vertex",
        ShaderStage::Vertex,
        [1, 1, 1],
        Vec::new(),
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the RDNA2 machine-word stream for the 3D Fragment shader:
/// - `v[0..1]`: `Location 0` interpolated `vec2` UV
/// - `v[4..7]`: `Location 1` interpolated `vec4` vertex lighting/color
/// - `s[0..3]` (`binding 0`): `SampledImage2d`, `s[4..7]` (`binding 1`): `Sampler`
///
/// Samples the 2D texture via `IMAGE_SAMPLE_LZ` (`OpImageSampleExplicitLod`), modulates RGBA by
/// interpolated lighting color, and exports `MRT0` (`Location 0` `vec4`).
#[must_use]
pub fn build_rdna2_3d_fragment_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.image_sample_lz(12, 0, 0, 4, 0xF);
    enc.v_mul_f32(16, Rdna2Operand::Vgpr(12), 4);
    enc.v_mul_f32(17, Rdna2Operand::Vgpr(13), 5);
    enc.v_mul_f32(18, Rdna2Operand::Vgpr(14), 6);
    enc.v_mul_f32(19, Rdna2Operand::Vgpr(15), 7);
    enc.exp(0, 0xF, false, true, [16, 17, 18, 19]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the paired 3D RDNA2 Fragment shader (`OpExecutionModel Fragment` with
/// `OpImageSampleExplicitLod` + lighting modulation) to SPIR-V 1.5.
pub fn compile_m4_3d_fragment_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_3d_fragment_program();
    let stage_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec2F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec4F32,
            base_vgpr: 4,
        },
    ];
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "pooled_tex2d".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "linear_sampler".to_owned(),
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m4_rdna2_3d_fragment",
        ShaderStage::Fragment,
        [1, 1, 1],
        bindings,
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds an AMD RDNA2 machine-word compute kernel exercising SMEM uniform buffer loads
/// (`s_buffer_load_dwordx4` + `s_buffer_load_dword`) against dynamic camera/material constants:
/// `out[gid.x] = (in[gid.x] * ubo[0].x + ubo[0].y) * ubo[0].z + ubo[1].x`.
#[must_use]
pub fn build_rdna2_ubo_compute_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = UBO params (binding 0), s[4..7] = in_buf (binding 1), s[8..11] = out_buf (binding 2)
    enc.s_buffer_load_dwordx4(12, 0, 0);
    enc.s_buffer_load_dword(16, 0, 16);
    enc.buffer_load_dword(1, 0, 4, 0);
    enc.v_fma_f32(
        2,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::Sgpr(12),
        Rdna2Operand::Sgpr(13),
    );
    enc.v_fma_f32(
        3,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::Sgpr(14),
        Rdna2Operand::Sgpr(16),
    );
    enc.buffer_store_dword(3, 0, 8, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Returns the descriptor bindings used by `m4_rdna2_ubo_compute`.
#[must_use]
pub fn m4_ubo_compute_bindings() -> Vec<BindingDesc> {
    vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::UniformBuffer { vec4_count: 4 },
            name: "ubo_params".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ]
}

/// Compiles the M4 RDNA2 uniform-buffer (`s_buffer_load_dwordx4` + `s_buffer_load_dword`)
/// compute shader to SPIR-V 1.5.
pub fn compile_m4_ubo_compute_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_ubo_compute_program();
    compile_rdna2_to_spirv(
        "m4_rdna2_ubo_compute",
        ShaderStage::Compute,
        [64, 1, 1],
        m4_ubo_compute_bindings(),
        &words,
        wave_target,
        recorder,
    )
}

/// Pure-Rust CPU bit-exact FMA reference evaluator for `m4_rdna2_ubo_compute`.
#[must_use]
pub fn reference_ubo_compute_f32(input: &[f32], ubo_vec4s: &[[f32; 4]]) -> Vec<f32> {
    let p0 = ubo_vec4s.first().copied().unwrap_or([1.0, 0.0, 1.0, 0.0]);
    let p1 = ubo_vec4s.get(1).copied().unwrap_or([0.0; 4]);
    input
        .iter()
        .map(|&x| {
            let t = x.mul_add(p0[0], p0[1]);
            t.mul_add(p0[2], p1[0])
        })
        .collect()
}

/// Compiles a bindless descriptor-indexed 2D texture array compute shader
/// (`OpCapability RuntimeDescriptorArray`, `ShaderNonUniform`, `SPV_EXT_descriptor_indexing`)
/// to SPIR-V 1.5.
pub fn compile_m4_bindless_tex_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let mut enc = Rdna2Encoder::new();
    // s0 is dynamically overwritten with texture slot index 2 via s_mov_b32, while
    // binding 0 (`s[0..3]`) is declared as SampledImage2dArray and binding 1 (`s[4..7]`) as Sampler.
    enc.s_mov_b32(0, Rdna2Operand::InlineInt(2));
    enc.v_mov_b32(0, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
    enc.v_mov_b32(1, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
    enc.image_sample_lz(4, 0, 0, 4, 0xF);
    enc.v_mov_b32(10, Rdna2Operand::InlineInt(0));
    enc.buffer_store_dword(4, 10, 8, 0);
    enc.s_endpgm();
    let words = enc.finish();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2dArray,
            name: "bindless_textures".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "linear_sampler".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_bindless_tex",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds an RDNA2 compute kernel that computes `VkDrawIndexedIndirectCommand` entries
/// (`out_indirect[gid.x] = in_params[gid.x] + 1` via `v_add_nc_u32`) for `M5` Pass 0.
#[must_use]
pub fn build_rdna2_indirect_args_compute_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = in_params (u32 readonly, binding 0), s[4..7] = out_indirect (u32 rw, binding 1)
    // v0 = gid.x
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.v_add_nc_u32(2, Rdna2Operand::InlineInt(1), 1);
    enc.buffer_store_dword(2, 0, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the `M5` Pass 0 RDNA2 indirect-draw-args generator compute shader to SPIR-V 1.5.
pub fn compile_m5_indirect_args_compute_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_indirect_args_compute_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferU32 { readonly: true },
            name: "indirect_params_in".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "indirect_args_out".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m5_rdna2_indirect_gen_compute",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the `M5` Pass 1 RDNA2 depth-only shadow-map vertex shader (`Location 0` `vec4` -> `POS0`).
#[must_use]
pub fn build_rdna2_shadow_depth_vertex_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.exp(12, 0xF, false, true, [0, 1, 2, 3]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the `M5` Pass 1 RDNA2 depth-only shadow-map vertex shader to SPIR-V 1.5.
pub fn compile_m5_shadow_depth_vertex_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_shadow_depth_vertex_program();
    let stage_inputs = [StageInputAttr {
        location: 0,
        ty: IrType::Vec4F32,
        base_vgpr: 0,
    }];
    compile_rdna2_to_spirv_with_inputs(
        "m5_rdna2_shadow_depth_vertex",
        ShaderStage::Vertex,
        [1, 1, 1],
        Vec::new(),
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the `M5` Pass 2 RDNA2 shadow-sampling lit fragment shader:
/// - `v[0..1]` (`Location 0`): interpolated `vec2` shadow-map `(u, v)`
/// - `v[4..7]` (`Location 1`): interpolated `vec4(base_r, base_g, base_b, receiver_light_depth_biased)`
/// - `s[0..3]` (`binding 0`): `SampledImage2d` (`512x512 D32_SFLOAT` shadow map)
/// - `s[4..7]` (`binding 1`): `Sampler` (nearest clamp-to-edge)
///
/// Samples the real Pass 1 shadow depth into `v12`, compares `shadow_depth < receiver_depth`,
/// selects shadow factor (`0.22` in shadow, `1.0` lit), modulates RGB, and exports `MRT0`.
#[must_use]
pub fn build_rdna2_shadow_lit_fragment_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.image_sample_lz(12, 0, 0, 4, 0xF);
    enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(12), 7);
    enc.v_mov_b32(16, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_mov_b32(17, Rdna2Operand::Literal32(0.22f32.to_bits()));
    enc.v_cndmask_b32(18, Rdna2Operand::Vgpr(16), 17);
    enc.v_mul_f32(20, Rdna2Operand::Vgpr(4), 18);
    enc.v_mul_f32(21, Rdna2Operand::Vgpr(5), 18);
    enc.v_mul_f32(22, Rdna2Operand::Vgpr(6), 18);
    enc.v_mov_b32(23, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.exp(0, 0xF, false, true, [20, 21, 22, 23]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the `M5` Pass 2 RDNA2 shadow-sampling lit fragment shader to SPIR-V 1.5.
pub fn compile_m5_shadow_lit_fragment_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_shadow_lit_fragment_program();
    let stage_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec2F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec4F32,
            base_vgpr: 4,
        },
    ];
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "shadow_map_d32".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "shadow_sampler".to_owned(),
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m5_rdna2_shadow_lit_fragment",
        ShaderStage::Fragment,
        [1, 1, 1],
        bindings,
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the M6 RDNA2 compute visibility & extended-op verification shader:
/// - `s_load_dwordx8` (`0x03`): loads 8 dwords (`[clamp_lo, clamp_hi, scale, bias, w0..w3]`) from binding 0
/// - `v_med3_f32` (`0x157`): median-of-three clamp `med3(gid.x * scale + bias, clamp_lo, clamp_hi)`
/// - `buffer_atomic_add` (`0x32`): increments atomic counter `counter[0]` (binding 2) and writes unique
///   pre-atomic tickets to `out_tickets[gid.x]` (binding 3) and `med3` output to `out_med3[gid.x]` (binding 1).
#[must_use]
pub fn build_rdna2_m6_visibility_compute_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // Load 8 dwords from binding 0 (s[0..3]) into s[16..23]:
    // s16=clamp_lo, s17=clamp_hi, s18=scale, s19=bias, s20=w0, s21=w1, s22=w2, s23=w3
    enc.s_load_dwordx8(16, 0, 0);
    enc.v_cvt_f32_u32(1, Rdna2Operand::Vgpr(0));
    enc.v_fma_f32(
        2,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::Sgpr(18),
        Rdna2Operand::Sgpr(19),
    );
    enc.v_med3_f32(
        3,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::Sgpr(16),
        Rdna2Operand::Sgpr(17),
    );
    enc.v_fma_f32(
        4,
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Sgpr(20),
        Rdna2Operand::Sgpr(21),
    );
    enc.v_fma_f32(
        5,
        Rdna2Operand::Vgpr(4),
        Rdna2Operand::Sgpr(22),
        Rdna2Operand::Sgpr(23),
    );
    enc.buffer_store_dword(5, 0, 4, 0);
    // Atomic increment counter[0] by 1 (binding 2, srsrc=8) and store returned old value to binding 3 (srsrc=12).
    enc.v_mov_b32(6, Rdna2Operand::InlineInt(1));
    enc.v_mov_b32(7, Rdna2Operand::InlineInt(0));
    enc.buffer_atomic_add(6, 7, 8, 0, true);
    enc.buffer_store_dword(6, 0, 12, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Pure-Rust CPU reference for `m6_rdna2_visibility_compute` (`s_load_dwordx8` + `v_med3_f32`).
#[must_use]
pub fn reference_m6_visibility_med3(count: usize, ubo: &[f32; 8]) -> Vec<f32> {
    let [clamp_lo, clamp_hi, scale, bias, w0, w1, w2, w3] = *ubo;
    (0..count)
        .map(|i| {
            let x = (i as f32).mul_add(scale, bias);
            let mut vals = [x, clamp_lo, clamp_hi];
            vals.sort_by(f32::total_cmp);
            let med = vals[1];
            let step1 = med.mul_add(w0, w1);
            step1.mul_add(w2, w3)
        })
        .collect()
}

/// Compiles the M6 RDNA2 compute visibility shader (`64` threads/workgroup, `s_load_dwordx8` +
/// `v_med3_f32` + `buffer_atomic_add`) to SPIR-V 1.5.
pub fn compile_m6_visibility_compute_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m6_visibility_compute_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::UniformBuffer { vec4_count: 2 },
            name: "m6_vis_ubo".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_med3".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "atomic_counter".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 3,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_tickets".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m6_rdna2_visibility_compute",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds a compute shader that samples a 2-mip 2D texture at `(0.25, 0.25)` using `IMAGE_SAMPLE_L`
/// (`0x24`) at explicit `lod = 0.0` (thread 0) and `lod = 1.0` (thread 1), storing packed RGBA8
/// words into `out_samples[0..2]` to prove hardware explicit mip-LOD selection (`mip0 != mip1`).
#[must_use]
pub fn build_rdna2_m6_lod_probe_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.v_mov_b32(4, Rdna2Operand::Literal32(0.25f32.to_bits()));
    enc.v_mov_b32(5, Rdna2Operand::Literal32(0.25f32.to_bits()));
    enc.v_cvt_f32_u32(6, Rdna2Operand::Vgpr(0));
    enc.image_sample_l(12, 4, 0, 4, 0xF);
    enc.v_mov_b32(20, Rdna2Operand::Literal32(255.0f32.to_bits()));
    for c in 0..4u8 {
        enc.v_fma_f32(
            12 + c,
            Rdna2Operand::Vgpr(12 + c),
            Rdna2Operand::Vgpr(20),
            Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        );
        enc.v_cvt_u32_f32(16 + c, Rdna2Operand::Vgpr(12 + c));
    }
    enc.v_lshlrev_b32(17, Rdna2Operand::InlineInt(8), 17);
    enc.v_lshlrev_b32(18, Rdna2Operand::InlineInt(16), 18);
    enc.v_lshlrev_b32(19, Rdna2Operand::InlineInt(24), 19);
    enc.v_or_b32(16, Rdna2Operand::Vgpr(16), 17);
    enc.v_or_b32(16, Rdna2Operand::Vgpr(16), 18);
    enc.v_or_b32(16, Rdna2Operand::Vgpr(16), 19);
    enc.buffer_store_dword(16, 0, 8, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M6 explicit-LOD (`image_sample_l`) hardware verification compute shader.
pub fn compile_m6_lod_probe_compute_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m6_lod_probe_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "mipmapped_albedo".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "mip_sampler".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_lod_rgba8".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m6_rdna2_lod_probe",
        ShaderStage::Compute,
        [2, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the M6 G-Buffer Vertex Shader (`Location 0`: clip pos `vec4`, `Location 1`: world normal+lod `vec4`,
/// `Location 2`: UV `vec2`). Exports `gl_Position`, `Param0` (UV `vec2`), `Param1` (`normal.xyz + lod`).
#[must_use]
pub fn build_rdna2_m6_gbuffer_vertex_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.exp(12, 0xF, false, false, [0, 1, 2, 3]);
    enc.exp(32, 0x3, false, false, [8, 9, 8, 9]);
    enc.exp(33, 0xF, false, true, [4, 5, 6, 7]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M6 G-Buffer Vertex Shader (`OpExecutionModel Vertex`) to SPIR-V 1.5.
pub fn compile_m6_gbuffer_vertex_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m6_gbuffer_vertex_program();
    let stage_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec4F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec4F32,
            base_vgpr: 4,
        },
        StageInputAttr {
            location: 2,
            ty: IrType::Vec2F32,
            base_vgpr: 8,
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m6_rdna2_gbuffer_vertex",
        ShaderStage::Vertex,
        [1, 1, 1],
        Vec::new(),
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the M6 MRT G-Buffer Fragment Shader:
/// - Samples albedo+roughness via `IMAGE_SAMPLE_L` (`0x24`) using explicit LOD in `v7`
/// - Exports `MRT0` (`Location 0`): `(albedo.rgb, roughness)`
/// - Exports `MRT1` (`Location 1`): `(normal.xyz * 0.5 + 0.5, 1.0)`
#[must_use]
pub fn build_rdna2_m6_gbuffer_fragment_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // Place explicit LOD from normal_lod.w (v7) into v2 so v[0..2] = (u, v, lod)
    enc.v_mov_b32(2, Rdna2Operand::Vgpr(7));
    enc.image_sample_l(12, 0, 0, 4, 0xF);
    // Encode world-space normal [-1, 1] -> [0, 1] for RT1 (RGBA16F)
    enc.v_fma_f32(
        16,
        Rdna2Operand::Vgpr(4),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_fma_f32(
        17,
        Rdna2Operand::Vgpr(5),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_fma_f32(
        18,
        Rdna2Operand::Vgpr(6),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_mov_b32(19, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.exp(0, 0xF, false, false, [12, 13, 14, 15]);
    enc.exp(1, 0xF, false, true, [16, 17, 18, 19]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M6 MRT G-Buffer Fragment Shader (`2` simultaneous MRT outputs) to SPIR-V 1.5.
pub fn compile_m6_gbuffer_fragment_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m6_gbuffer_fragment_program();
    let stage_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec2F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec4F32,
            base_vgpr: 4,
        },
    ];
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "gbuf_albedo_tex".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "gbuf_sampler".to_owned(),
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m6_rdna2_gbuffer_fragment",
        ShaderStage::Fragment,
        [1, 1, 1],
        bindings,
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the M6 Fullscreen Deferred Lighting Vertex Shader (`Location 0`: `clip_pos`, `Location 1`: `uv`).
#[must_use]
pub fn build_rdna2_m6_lighting_vertex_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.exp(12, 0xF, false, false, [0, 1, 2, 3]);
    enc.exp(32, 0x3, false, true, [4, 5, 4, 5]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M6 Fullscreen Deferred Lighting Vertex Shader to SPIR-V 1.5.
pub fn compile_m6_deferred_lighting_vertex_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m6_lighting_vertex_program();
    let stage_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec4F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec2F32,
            base_vgpr: 4,
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m6_rdna2_lighting_vertex",
        ShaderStage::Vertex,
        [1, 1, 1],
        Vec::new(),
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the M6 Deferred PBR-Style Lighting Fragment Shader:
/// - Samples `RT0` (`binding 0`, Albedo+Roughness), `RT1` (`binding 1`, Normals), `Depth` (`binding 2`, `D32_SFLOAT`)
/// - Loads 2-light PBR rig via `s_load_dwordx8` (`binding 4`, `sbase = 16`)
/// - Shades with warm key light + specular highlight + cool rim/fill light, clamping output via `v_med3_f32`
#[must_use]
pub fn build_rdna2_m6_lighting_fragment_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // Sample RT0 (binding 0, srsrc=0), RT1 (binding 1, srsrc=4), Depth (binding 2, srsrc=8) with sampler (binding 3, ssamp=12)
    enc.image_sample_lz(12, 0, 0, 12, 0xF);
    enc.image_sample_lz(16, 0, 4, 12, 0xF);
    enc.image_sample_lz(20, 0, 8, 12, 0xF);
    // Load 4x vec4 light parameters from binding 4 (sbase=16) using two s_load_dwordx8 instructions
    enc.s_load_dwordx8(24, 16, 0);
    enc.s_load_dwordx8(32, 16, 32);

    // Geometry vs sky branch: depth < 0.9999
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.9999f32.to_bits()));
    enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(20), 40);
    let br_sky = enc.s_cbranch_vccz(0);

    // --- Geometry lighting branch ---
    // N = normalize(rt1.xyz * 2.0 - 1.0) -> v[24..26]
    let neg_one = (-1.0f32).to_bits();
    for c in 0..3u8 {
        enc.v_fma_f32(
            24 + c,
            Rdna2Operand::Vgpr(16 + c),
            Rdna2Operand::InlineFloatBits(2.0f32.to_bits()),
            Rdna2Operand::Literal32(neg_one),
        );
    }
    enc.v_mul_f32(27, Rdna2Operand::Vgpr(24), 24);
    enc.v_fma_f32(
        27,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(27),
    );
    enc.v_fma_f32(
        27,
        Rdna2Operand::Vgpr(26),
        Rdna2Operand::Vgpr(26),
        Rdna2Operand::Vgpr(27),
    );
    enc.v_max_f32(
        27,
        Rdna2Operand::Vgpr(27),
        Rdna2Operand::Literal32(1e-6f32.to_bits()),
    );
    enc.v_rsq_f32(27, Rdna2Operand::Vgpr(27));
    for c in 0..3u8 {
        enc.v_mul_f32(24 + c, Rdna2Operand::Vgpr(24 + c), 27);
    }

    // NdotL1 = max(dot(N, L1), 0) -> v28
    enc.v_mul_f32(28, Rdna2Operand::Sgpr(24), 24);
    enc.v_fma_f32(
        28,
        Rdna2Operand::Sgpr(25),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(28),
    );
    enc.v_fma_f32(
        28,
        Rdna2Operand::Sgpr(26),
        Rdna2Operand::Vgpr(26),
        Rdna2Operand::Vgpr(28),
    );
    enc.v_max_f32(28, Rdna2Operand::Vgpr(28), Rdna2Operand::InlineFloatBits(0));

    // NdotL2 = max(dot(N, L2), 0) -> v29
    enc.v_mul_f32(29, Rdna2Operand::Sgpr(32), 24);
    enc.v_fma_f32(
        29,
        Rdna2Operand::Sgpr(33),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(29),
    );
    enc.v_fma_f32(
        29,
        Rdna2Operand::Sgpr(34),
        Rdna2Operand::Vgpr(26),
        Rdna2Operand::Vgpr(29),
    );
    enc.v_max_f32(29, Rdna2Operand::Vgpr(29), Rdna2Operand::InlineFloatBits(0));

    // H1 = normalize(L1 + (0, 0, 1)) -> v[30..32]
    enc.v_mov_b32(30, Rdna2Operand::Sgpr(24));
    enc.v_mov_b32(31, Rdna2Operand::Sgpr(25));
    enc.v_mov_b32(32, Rdna2Operand::Sgpr(26));
    enc.v_add_f32(32, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()), 32);
    enc.v_mul_f32(33, Rdna2Operand::Vgpr(30), 30);
    enc.v_fma_f32(
        33,
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::Vgpr(33),
    );
    enc.v_fma_f32(
        33,
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::Vgpr(33),
    );
    enc.v_max_f32(
        33,
        Rdna2Operand::Vgpr(33),
        Rdna2Operand::Literal32(1e-6f32.to_bits()),
    );
    enc.v_rsq_f32(33, Rdna2Operand::Vgpr(33));
    for c in 0..3u8 {
        enc.v_mul_f32(30 + c, Rdna2Operand::Vgpr(30 + c), 33);
    }

    // spec = pow(max(dot(N, H1), 0), 16) * (1.0 - roughness) * spec_strength -> v35
    enc.v_mul_f32(34, Rdna2Operand::Vgpr(24), 30);
    enc.v_fma_f32(
        34,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::Vgpr(34),
    );
    enc.v_fma_f32(
        34,
        Rdna2Operand::Vgpr(26),
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::Vgpr(34),
    );
    enc.v_max_f32(34, Rdna2Operand::Vgpr(34), Rdna2Operand::InlineFloatBits(0));
    enc.v_mul_f32(35, Rdna2Operand::Vgpr(34), 34);
    enc.v_mul_f32(35, Rdna2Operand::Vgpr(35), 35);
    enc.v_mul_f32(35, Rdna2Operand::Vgpr(35), 35);
    enc.v_mul_f32(35, Rdna2Operand::Vgpr(35), 35);
    enc.v_mov_b32(36, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(36, Rdna2Operand::Vgpr(36), 15);
    enc.v_mul_f32(35, Rdna2Operand::Vgpr(35), 36);
    enc.v_mul_f32(35, Rdna2Operand::Sgpr(27), 35);

    // rim = (1.0 - max(N.z, 0))^2 * rim_strength -> v37; l2_tot = NdotL2 + rim -> v38
    enc.v_max_f32(37, Rdna2Operand::Vgpr(26), Rdna2Operand::InlineFloatBits(0));
    enc.v_mov_b32(38, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(37, Rdna2Operand::Vgpr(38), 37);
    enc.v_mul_f32(37, Rdna2Operand::Vgpr(37), 37);
    enc.v_mul_f32(37, Rdna2Operand::Sgpr(35), 37);
    enc.v_add_f32(38, Rdna2Operand::Vgpr(29), 37);

    // Final lit RGB into v[48..50], clamped to [0, 1] with v_med3_f32
    for c in 0..3u8 {
        enc.v_fma_f32(
            39,
            Rdna2Operand::Sgpr(28 + c),
            Rdna2Operand::Vgpr(28),
            Rdna2Operand::Sgpr(31),
        );
        enc.v_fma_f32(
            39,
            Rdna2Operand::Sgpr(36 + c),
            Rdna2Operand::Vgpr(38),
            Rdna2Operand::Vgpr(39),
        );
        enc.v_mul_f32(48 + c, Rdna2Operand::Vgpr(12 + c), 39);
        enc.v_fma_f32(
            48 + c,
            Rdna2Operand::Sgpr(28 + c),
            Rdna2Operand::Vgpr(35),
            Rdna2Operand::Vgpr(48 + c),
        );
        enc.v_med3_f32(
            48 + c,
            Rdna2Operand::Vgpr(48 + c),
            Rdna2Operand::InlineFloatBits(0),
            Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
        );
    }
    let br_merge = enc.s_branch(0);

    // --- Sky backdrop gradient branch ---
    let sky_target = enc.current_word_offset();
    enc.patch_sopp_branch(br_sky, sky_target);
    enc.v_mov_b32(41, Rdna2Operand::Literal32(0.071f32.to_bits()));
    enc.v_fma_f32(
        48,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::Literal32(0.062f32.to_bits()),
        Rdna2Operand::Vgpr(41),
    );
    enc.v_mov_b32(42, Rdna2Operand::Literal32(0.098f32.to_bits()));
    enc.v_fma_f32(
        49,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::Literal32(0.094f32.to_bits()),
        Rdna2Operand::Vgpr(42),
    );
    enc.v_mov_b32(43, Rdna2Operand::Literal32(0.157f32.to_bits()));
    enc.v_fma_f32(
        50,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::Literal32(0.133f32.to_bits()),
        Rdna2Operand::Vgpr(43),
    );

    // --- Merge ---
    let merge_target = enc.current_word_offset();
    enc.patch_sopp_branch(br_merge, merge_target);
    enc.v_mov_b32(63, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.exp(0, 0xF, false, true, [48, 49, 50, 63]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M6 Deferred PBR-Style Lighting Fragment Shader to SPIR-V 1.5.
pub fn compile_m6_deferred_lighting_fragment_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m6_lighting_fragment_program();
    let stage_inputs = [StageInputAttr {
        location: 0,
        ty: IrType::Vec2F32,
        base_vgpr: 0,
    }];
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "gbuf_rt0_albedo_roughness".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::SampledImage2d,
            name: "gbuf_rt1_world_normal".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::SampledImage2d,
            name: "gbuf_depth_d32".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 3,
            kind: BindingKind::Sampler,
            name: "gbuf_point_sampler".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 4,
            kind: BindingKind::UniformBuffer { vec4_count: 4 },
            name: "deferred_light_ubo".to_owned(),
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m6_rdna2_lighting_fragment",
        ShaderStage::Fragment,
        [1, 1, 1],
        bindings,
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Default predicate threshold used by the M6 subgroup ballot & wave reduction shader.
pub const M6_WAVE_BALLOT_THRESHOLD: f32 = 1.0;

/// CPU reference output per lane for [`reference_m6_wave_ballot`].
#[derive(Debug, Clone, PartialEq)]
pub struct M6WaveBallotReference {
    pub subgroup_size: u32,
    pub ballot_lo: Vec<u32>,
    pub ballot_hi: Vec<u32>,
    pub bit_count: Vec<u32>,
    pub wave_sum: Vec<f32>,
}

/// Pure-Rust reference simulating SPIR-V `OpGroupNonUniformBallot` +
/// `OpGroupNonUniformBallotBitCount` + `OpGroupNonUniformFAdd` over `inputs` for `subgroup_size`.
#[must_use]
pub fn reference_m6_wave_ballot(
    inputs: &[f32],
    threshold: f32,
    subgroup_size: u32,
) -> M6WaveBallotReference {
    let sg = subgroup_size.clamp(1, 64) as usize;
    let n = inputs.len();
    let mut ballot_lo = vec![0u32; n];
    let mut ballot_hi = vec![0u32; n];
    let mut bit_count = vec![0u32; n];
    let mut wave_sum = vec![0.0f32; n];

    for sg_start in (0..n).step_by(sg) {
        let sg_end = (sg_start + sg).min(n);
        let mut mask64 = 0u64;
        let mut sum = 0.0f32;
        for (local_lane, &val) in inputs[sg_start..sg_end].iter().enumerate() {
            if val > threshold {
                mask64 |= 1u64 << local_lane;
            }
            sum += val;
        }
        let lo = (mask64 & 0xFFFF_FFFF) as u32;
        let hi = ((mask64 >> 32) & 0xFFFF_FFFF) as u32;
        let cnt = mask64.count_ones();
        for idx in sg_start..sg_end {
            ballot_lo[idx] = lo;
            ballot_hi[idx] = hi;
            bit_count[idx] = cnt;
            wave_sum[idx] = sum;
        }
    }

    M6WaveBallotReference {
        subgroup_size: sg as u32,
        ballot_lo,
        ballot_hi,
        bit_count,
        wave_sum,
    }
}

/// Builds an AMD RDNA2 compute kernel that tests:
/// - `v_cmp_gt_f32` + `s_mov_b64 s[24:25], vcc` (`OpGroupNonUniformBallot`),
/// - `s_bcnt1_i32_b64 s26, s[24:25]` (`OpGroupNonUniformBallotBitCount`), and
/// - `v_add_f32_dpp` butterfly reduction (`OpGroupNonUniformFAdd`).
// Spec: https://gpuopen.com/documentation/amd-isa-documentation/
#[must_use]
pub fn build_rdna2_m6_wave_ballot_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // Load input[gid] from binding 0 (s[0:3]) into v1.
    enc.buffer_load_dword(1, 0, 0, 0);
    // Compare v1 > 1.0f32 -> VCC predicate mask.
    enc.v_mov_b32(
        6,
        Rdna2Operand::InlineFloatBits(M6_WAVE_BALLOT_THRESHOLD.to_bits()),
    );
    enc.v_cmp_gt_f32(Rdna2Operand::Vgpr(1), 6);
    // Capture 64-lane ballot into s[24:25] and count active lanes into s26.
    enc.s_mov_b64(24, Rdna2Operand::VccLo);
    enc.s_bcnt1_i32_b64(26, Rdna2Operand::Sgpr(24));
    enc.v_mov_b32(3, Rdna2Operand::Sgpr(24));
    enc.v_mov_b32(4, Rdna2Operand::Sgpr(25));
    enc.v_mov_b32(5, Rdna2Operand::Sgpr(26));
    // Cross-lane RDNA2 DPP16 butterfly sum reduction into v2.
    enc.v_mov_b32(2, Rdna2Operand::Vgpr(1));
    for dpp_ctrl in [0x111u16, 0x112, 0x114, 0x118, 0x142, 0x143] {
        enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, 0xF, true);
    }
    // Store per-lane outputs to bindings 1..=4 (s[4:7], s[8:11], s[12:15], s[16:19]).
    enc.buffer_store_dword(3, 0, 4, 0);
    enc.buffer_store_dword(4, 0, 8, 0);
    enc.buffer_store_dword(5, 0, 12, 0);
    enc.buffer_store_dword(2, 0, 16, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M6 RDNA2 Subgroup Ballot & Wave Reduction compute shader to SPIR-V 1.5.
pub fn compile_m6_wave_ballot_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m6_wave_ballot_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_vals".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_ballot_lo".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_ballot_hi".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 3,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_bit_count".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 4,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_wave_sum".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m6_rdna2_wave_ballot_reduce",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// CPU reference output for [`compile_m7_bitfield_frexp_ldexp_shader`].
#[derive(Debug, Clone, PartialEq)]
pub struct M7BitfieldFrexpLdexpReference {
    pub bfe_u32: Vec<u32>,
    pub bfe_i32: Vec<u32>,
    pub bfi_b32: Vec<u32>,
    pub frexp_mant: Vec<f32>,
    pub ldexp_out: Vec<f32>,
}

/// Computes the exact IEEE-754 / RDNA2 reference outputs for `v_bfe_u32`, `v_bfe_i32`,
/// `v_bfi_b32`, `v_frexp_mant_f32`, and `v_ldexp_f32`.
#[must_use]
pub fn reference_m7_bitfield_frexp_ldexp(
    in_u32: &[u32],
    in_f32: &[f32],
) -> M7BitfieldFrexpLdexpReference {
    let n = in_u32.len().min(in_f32.len());
    let mut bfe_u32 = Vec::with_capacity(n);
    let mut bfe_i32 = Vec::with_capacity(n);
    let mut bfi_b32 = Vec::with_capacity(n);
    let mut frexp_mant = Vec::with_capacity(n);
    let mut ldexp_out = Vec::with_capacity(n);

    for i in 0..n {
        let val = in_u32[i];
        let u_ext = (val >> 4) & 0xFF;
        let raw_8 = ((val >> 12) & 0xFF) as i32;
        let s_ext = ((raw_8 << 24) >> 24) as u32;
        let ins = (0x00FF_00FF & val) | (!0x00FF_00FF & 0xAAAA_5555);

        let f = in_f32[i];
        let mant = if f == 0.0 || !f.is_finite() {
            f
        } else {
            let bits = f.to_bits();
            // Normalized IEEE-754 significand in (-1.0, -0.5] U [0.5, 1.0): exponent = -1 -> biased 126 (0x3F00_0000).
            f32::from_bits((bits & 0x807F_FFFF) | 0x3F00_0000)
        };
        let scaled = mant * 8.0; // ldexp(mant, 3)

        bfe_u32.push(u_ext);
        bfe_i32.push(s_ext);
        bfi_b32.push(ins);
        frexp_mant.push(mant);
        ldexp_out.push(scaled);
    }

    M7BitfieldFrexpLdexpReference {
        bfe_u32,
        bfe_i32,
        bfi_b32,
        frexp_mant,
        ldexp_out,
    }
}

/// Builds an AMD RDNA2 compute kernel exercising `v_bfe_u32`, `v_bfe_i32`, `v_bfi_b32`,
/// `v_frexp_mant_f32`, and `v_ldexp_f32`.
#[must_use]
pub fn build_rdna2_m7_bitfield_frexp_ldexp_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // Load u32 input from binding 0 (s[0:3]) into v1, f32 input from binding 1 (s[4:7]) into v2.
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.buffer_load_dword(2, 0, 4, 0);
    // v_bfe_u32 v3, v1, 4, 8
    enc.v_bfe_u32(
        3,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::InlineInt(4),
        Rdna2Operand::InlineInt(8),
    );
    // v_bfe_i32 v4, v1, 12, 8
    enc.v_bfe_i32(
        4,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::InlineInt(12),
        Rdna2Operand::InlineInt(8),
    );
    // v_bfi_b32 v5, 0x00FF00FF, v1, v6 (v6 = 0xAAAA5555)
    enc.v_mov_b32(6, Rdna2Operand::Literal32(0xAAAA_5555));
    enc.v_bfi_b32(
        5,
        Rdna2Operand::Literal32(0x00FF_00FF),
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::Vgpr(6),
    );
    // v_frexp_mant_f32 v7, v2
    enc.v_frexp_mant_f32(7, Rdna2Operand::Vgpr(2));
    // v_ldexp_f32 v8, v7, 3
    enc.v_ldexp_f32(8, Rdna2Operand::Vgpr(7), Rdna2Operand::InlineInt(3));
    // Store outputs to bindings 2..=6 (s[8:11]..s[24:27]).
    enc.buffer_store_dword(3, 0, 8, 0);
    enc.buffer_store_dword(4, 0, 12, 0);
    enc.buffer_store_dword(5, 0, 16, 0);
    enc.buffer_store_dword(7, 0, 20, 0);
    enc.buffer_store_dword(8, 0, 24, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M7 RDNA2 bitfield + frexp/ldexp compute shader to SPIR-V 1.5.
pub fn compile_m7_bitfield_frexp_ldexp_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m7_bitfield_frexp_ldexp_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferU32 { readonly: true },
            name: "in_u32".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_f32".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_bfe_u32".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 3,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_bfe_i32".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 4,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_bfi_b32".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 5,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_frexp_mant".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 6,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_ldexp".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m7_rdna2_bitfield_frexp_ldexp",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds an AMD RDNA2 compute kernel exercising `image_sample_c_lz` (`0x2F`) and
/// `image_gather4` (`0x40`) across 64 lanes.
#[must_use]
pub fn build_rdna2_m7_depth_gather_compute_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // binding 0: dref -> v16, binding 1: u -> v17, binding 2: v -> v18
    enc.buffer_load_dword(16, 0, 0, 0);
    enc.buffer_load_dword(17, 0, 4, 0);
    enc.buffer_load_dword(18, 0, 8, 0);
    // image_sample_c_lz v20, v[16:18], s[12:15] (binding 3), s[16:19] (binding 4), dmask=0x1
    enc.image_sample_c_lz(20, 16, 12, 16, 0x1);
    // Copy (u, v) to v24..v25 for image_gather4
    enc.v_mov_b32(24, Rdna2Operand::Vgpr(17));
    enc.v_mov_b32(25, Rdna2Operand::Vgpr(18));
    // image_gather4 v[28:31], v[24:25], s[20:23] (binding 5), s[24:27] (binding 6), dmask=0x2 (Green)
    enc.image_gather4(28, 24, 20, 24, 0x2);
    // Store results to bindings 7..=11 (s[28:31]..s[44:47])
    enc.buffer_store_dword(20, 0, 28, 0);
    enc.buffer_store_dword(28, 0, 32, 0);
    enc.buffer_store_dword(29, 0, 36, 0);
    enc.buffer_store_dword(30, 0, 40, 0);
    enc.buffer_store_dword(31, 0, 44, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M7 RDNA2 `image_sample_c_lz` + `image_gather4` compute shader to SPIR-V 1.5.
pub fn compile_m7_depth_gather_compute_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m7_depth_gather_compute_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_dref".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_u".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_v".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 3,
            kind: BindingKind::SampledDepthImage2d,
            name: "shadow_depth".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 4,
            kind: BindingKind::Sampler,
            name: "shadow_cmp_sampler".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 5,
            kind: BindingKind::SampledImage2d,
            name: "gather_tex".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 6,
            kind: BindingKind::Sampler,
            name: "gather_sampler".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 7,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_dref".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 8,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_gather_x".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 9,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_gather_y".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 10,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_gather_z".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 11,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_gather_w".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m7_rdna2_depth_gather_compute",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds an AMD RDNA2 Fragment shader exercising `image_sample_c` (`0x28`, implicit LOD
/// `OpImageSampleDrefImplicitLod`) and `image_gather4` (`0x40`, `OpImageGather`).
#[must_use]
pub fn build_rdna2_m7_depth_gather_fragment_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // Inputs: v0=u, v1=v, v2=dref
    // Arrange v16=dref, v17=u, v18=v for image_sample_c
    enc.v_mov_b32(16, Rdna2Operand::Vgpr(2));
    enc.v_mov_b32(17, Rdna2Operand::Vgpr(0));
    enc.v_mov_b32(18, Rdna2Operand::Vgpr(1));
    // binding 0: SampledDepthImage2d (s[0:3]), binding 1: Sampler (s[4:7])
    enc.image_sample_c(20, 16, 0, 4, 0x1);
    // binding 2: SampledImage2d (s[8:11]), binding 3: Sampler (s[12:15])
    enc.v_mov_b32(22, Rdna2Operand::Vgpr(0));
    enc.v_mov_b32(23, Rdna2Operand::Vgpr(1));
    enc.image_gather4(24, 22, 8, 12, 0x1);
    // Multiply gathered components by shadow factor v20 and export MRT0
    enc.v_mul_f32(24, Rdna2Operand::Vgpr(24), 20);
    enc.v_mul_f32(25, Rdna2Operand::Vgpr(25), 20);
    enc.v_mul_f32(26, Rdna2Operand::Vgpr(26), 20);
    enc.v_mov_b32(27, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.exp(0, 0xF, false, true, [24, 25, 26, 27]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M7 RDNA2 `image_sample_c` + `image_gather4` Fragment shader to SPIR-V 1.5.
pub fn compile_m7_depth_gather_fragment_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, AlError> {
    let words = build_rdna2_m7_depth_gather_fragment_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledDepthImage2d,
            name: "shadow_depth".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "shadow_cmp_sampler".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::SampledImage2d,
            name: "gather_tex".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 3,
            kind: BindingKind::Sampler,
            name: "gather_sampler".to_owned(),
        },
    ];
    let inputs = vec![
        StageInputAttr {
            location: 0,
            ty: IrType::Vec2F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::F32,
            base_vgpr: 2,
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m7_rdna2_depth_gather_fragment",
        ShaderStage::Fragment,
        [1, 1, 1],
        bindings,
        &inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// CPU reference output for [`compile_m7_depth_gather_compute_shader`].
#[derive(Debug, Clone, PartialEq)]
pub struct M7DepthGatherReference {
    pub dref_compare: Vec<f32>,
    pub gather_x: Vec<f32>,
    pub gather_y: Vec<f32>,
    pub gather_z: Vec<f32>,
    pub gather_w: Vec<f32>,
}

/// Computes exact Vulkan `OpImageSampleDrefExplicitLod` (`LESS_OR_EQUAL`) + `OpImageGather`
/// (bilinear 4-texel footprint `(i0,j1), (i1,j1), (i1,j0), (i0,j0)`) reference outputs.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn reference_m7_depth_gather(
    dref: &[f32],
    u_coords: &[f32],
    v_coords: &[f32],
    depth_tex: &[f32],
    color_rgba8: &[u8],
    tex_w: u32,
    tex_h: u32,
    component: usize,
) -> M7DepthGatherReference {
    let n = dref.len().min(u_coords.len()).min(v_coords.len());
    let mut dref_compare = Vec::with_capacity(n);
    let mut gather_x = Vec::with_capacity(n);
    let mut gather_y = Vec::with_capacity(n);
    let mut gather_z = Vec::with_capacity(n);
    let mut gather_w = Vec::with_capacity(n);

    let clamp_coord = |c: i32, max: u32| -> usize { c.clamp(0, (max as i32) - 1) as usize };
    let sample_rgba = |x: usize, y: usize| -> f32 {
        let idx = (y * (tex_w as usize) + x) * 4 + component;
        f32::from(color_rgba8[idx]) / 255.0
    };

    for idx in 0..n {
        let u = u_coords[idx].clamp(0.0, 1.0);
        let v = v_coords[idx].clamp(0.0, 1.0);
        // Nearest depth compare (`VK_COMPARE_OP_LESS_OR_EQUAL`: dref <= depth_texel -> 1.0 else 0.0)
        let dx = clamp_coord((u * (tex_w as f32)).floor() as i32, tex_w);
        let dy = clamp_coord((v * (tex_h as f32)).floor() as i32, tex_h);
        let tex_d = depth_tex[dy * (tex_w as usize) + dx];
        dref_compare.push(if dref[idx] <= tex_d { 1.0 } else { 0.0 });

        // Vulkan OpImageGather footprint: (i0, j1), (i1, j1), (i1, j0), (i0, j0)
        let fx = u * (tex_w as f32) - 0.5;
        let fy = v * (tex_h as f32) - 0.5;
        let i0 = clamp_coord(fx.floor() as i32, tex_w);
        let j0 = clamp_coord(fy.floor() as i32, tex_h);
        let i1 = clamp_coord(fx.floor() as i32 + 1, tex_w);
        let j1 = clamp_coord(fy.floor() as i32 + 1, tex_h);
        gather_x.push(sample_rgba(i0, j1));
        gather_y.push(sample_rgba(i1, j1));
        gather_z.push(sample_rgba(i1, j0));
        gather_w.push(sample_rgba(i0, j0));
    }

    M7DepthGatherReference {
        dref_compare,
        gather_x,
        gather_y,
        gather_z,
        gather_w,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Audits every SPIR-V opcode, capability, storage class, decoration, and execution
    /// model constant in `spirv.rs` against the official Khronos SPIR-V Unified Spec.
    // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
    #[test]
    fn audit_all_spirv_opcodes_against_khronos_unified_spec() {
        let opcodes: &[(&str, u16, u16)] = &[
            ("OpExtension", OP_EXTENSION, 10),
            ("OpExtInstImport", OP_EXT_INST_IMPORT, 11),
            ("OpExtInst", OP_EXT_INST, 12),
            ("OpMemoryModel", OP_MEMORY_MODEL, 14),
            ("OpEntryPoint", OP_ENTRY_POINT, 15),
            ("OpExecutionMode", OP_EXECUTION_MODE, 16),
            ("OpCapability", OP_CAPABILITY, 17),
            ("OpTypeVoid", OP_TYPE_VOID, 19),
            ("OpTypeBool", OP_TYPE_BOOL, 20),
            ("OpTypeInt", OP_TYPE_INT, 21),
            ("OpTypeFloat", OP_TYPE_FLOAT, 22),
            ("OpTypeVector", OP_TYPE_VECTOR, 23),
            ("OpTypeImage", OP_TYPE_IMAGE, 25),
            ("OpTypeSampler", OP_TYPE_SAMPLER, 26),
            ("OpTypeSampledImage", OP_TYPE_SAMPLED_IMAGE, 27),
            ("OpTypeArray", OP_TYPE_ARRAY, 28),
            ("OpTypeRuntimeArray", OP_TYPE_RUNTIME_ARRAY, 29),
            ("OpTypeStruct", OP_TYPE_STRUCT, 30),
            ("OpTypePointer", OP_TYPE_POINTER, 32),
            ("OpTypeFunction", OP_TYPE_FUNCTION, 33),
            ("OpConstantTrue", OP_CONSTANT_TRUE, 41),
            ("OpConstantFalse", OP_CONSTANT_FALSE, 42),
            ("OpConstant", OP_CONSTANT, 43),
            ("OpFunction", OP_FUNCTION, 54),
            ("OpFunctionEnd", OP_FUNCTION_END, 56),
            ("OpVariable", OP_VARIABLE, 59),
            ("OpLoad", OP_LOAD, 61),
            ("OpStore", OP_STORE, 62),
            ("OpAccessChain", OP_ACCESS_CHAIN, 65),
            ("OpDecorate", OP_DECORATE, 71),
            ("OpMemberDecorate", OP_MEMBER_DECORATE, 72),
            ("OpCompositeConstruct", OP_COMPOSITE_CONSTRUCT, 80),
            ("OpCompositeExtract", OP_COMPOSITE_EXTRACT, 81),
            ("OpSampledImage", OP_SAMPLED_IMAGE, 86),
            ("OpImageSampleImplicitLod", OP_IMAGE_SAMPLE_IMPLICIT_LOD, 87),
            ("OpImageSampleExplicitLod", OP_IMAGE_SAMPLE_EXPLICIT_LOD, 88),
            (
                "OpImageSampleDrefImplicitLod",
                OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                89,
            ),
            (
                "OpImageSampleDrefExplicitLod",
                OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                90,
            ),
            ("OpImageGather", OP_IMAGE_GATHER, 96),
            ("OpConvertFToU", OP_CONVERT_F_TO_U, 109),
            ("OpConvertUToF", OP_CONVERT_U_TO_F, 112),
            ("OpUConvert", OP_U_CONVERT, 113),
            ("OpBitcast", OP_BITCAST, 124),
            ("OpIAdd", OP_I_ADD, 128),
            ("OpFAdd", OP_F_ADD, 129),
            ("OpISub", OP_I_SUB, 130),
            ("OpFSub", OP_F_SUB, 131),
            ("OpIMul", OP_I_MUL, 132),
            ("OpFMul", OP_F_MUL, 133),
            ("OpFDiv", OP_F_DIV, 136),
            ("OpSelect", OP_SELECT, 169),
            ("OpIEqual", OP_I_EQUAL, 170),
            ("OpINotEqual", OP_I_NOT_EQUAL, 171),
            ("OpUGreaterThan", OP_U_GREATER_THAN, 172),
            ("OpSGreaterThan", OP_S_GREATER_THAN, 173),
            ("OpUGreaterThanEqual", OP_U_GREATER_THAN_EQUAL, 174),
            ("OpSGreaterThanEqual", OP_S_GREATER_THAN_EQUAL, 175),
            ("OpULessThan", OP_U_LESS_THAN, 176),
            ("OpSLessThan", OP_S_LESS_THAN, 177),
            ("OpULessThanEqual", OP_U_LESS_THAN_EQUAL, 178),
            ("OpSLessThanEqual", OP_S_LESS_THAN_EQUAL, 179),
            ("OpFOrdEqual", OP_F_ORD_EQUAL, 180),
            ("OpFOrdLessThan", OP_F_ORD_LESS_THAN, 184),
            ("OpFOrdGreaterThan", OP_F_ORD_GREATER_THAN, 186),
            ("OpFOrdLessThanEqual", OP_F_ORD_LESS_THAN_EQUAL, 188),
            ("OpFOrdGreaterThanEqual", OP_F_ORD_GREATER_THAN_EQUAL, 190),
            ("OpShiftRightLogical", OP_SHIFT_RIGHT_LOGICAL, 194),
            ("OpShiftLeftLogical", OP_SHIFT_LEFT_LOGICAL, 196),
            ("OpBitwiseOr", OP_BITWISE_OR, 197),
            ("OpBitwiseXor", OP_BITWISE_XOR, 198),
            ("OpBitwiseAnd", OP_BITWISE_AND, 199),
            ("OpNot", OP_NOT, 200),
            ("OpBitFieldSExtract", OP_BIT_FIELD_S_EXTRACT, 202),
            ("OpBitFieldUExtract", OP_BIT_FIELD_U_EXTRACT, 203),
            ("OpAtomicIAdd", OP_ATOMIC_I_ADD, 234),
            ("OpPhi", OP_PHI, 245),
            ("OpLoopMerge", OP_LOOP_MERGE, 246),
            ("OpSelectionMerge", OP_SELECTION_MERGE, 247),
            ("OpLabel", OP_LABEL, 248),
            ("OpBranch", OP_BRANCH, 249),
            ("OpBranchConditional", OP_BRANCH_CONDITIONAL, 250),
            ("OpReturn", OP_RETURN, 253),
            ("OpGroupNonUniformBallot", OP_GROUP_NON_UNIFORM_BALLOT, 339),
            (
                "OpGroupNonUniformBallotBitCount",
                OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                342,
            ),
            (
                "OpGroupNonUniformShuffle",
                OP_GROUP_NON_UNIFORM_SHUFFLE,
                345,
            ),
            ("OpGroupNonUniformIAdd", OP_GROUP_NON_UNIFORM_I_ADD, 349),
            ("OpGroupNonUniformFAdd", OP_GROUP_NON_UNIFORM_F_ADD, 350),
            ("OpGroupNonUniformIMul", OP_GROUP_NON_UNIFORM_I_MUL, 351),
            ("OpGroupNonUniformFMul", OP_GROUP_NON_UNIFORM_F_MUL, 352),
            (
                "OpGroupNonUniformQuadBroadcast",
                OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                365,
            ),
            (
                "OpGroupNonUniformQuadSwap",
                OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                366,
            ),
            ("OpTypeRayQueryKHR", OP_TYPE_RAY_QUERY_KHR, 4472),
            ("OpRayQueryInitializeKHR", OP_RAY_QUERY_INITIALIZE_KHR, 4473),
            ("OpRayQueryProceedKHR", OP_RAY_QUERY_PROCEED_KHR, 4477),
            (
                "OpRayQueryGetIntersectionTypeKHR",
                OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                4479,
            ),
            (
                "OpTypeAccelerationStructureKHR",
                OP_TYPE_ACCELERATION_STRUCTURE_KHR,
                5341,
            ),
            (
                "OpRayQueryGetIntersectionTKHR",
                OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                6018,
            ),
            (
                "OpRayQueryGetIntersectionBarycentricsKHR",
                OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                6024,
            ),
            (
                "OpRayQueryGetIntersectionFrontFaceKHR",
                OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
                6025,
            ),
        ];

        let mut seen = BTreeSet::new();
        for &(name, actual, expected) in opcodes {
            assert_eq!(actual, expected, "SPIR-V opcode mismatch for {name}");
            assert!(
                seen.insert(actual),
                "duplicate SPIR-V opcode {actual} for {name}"
            );
        }

        // Capabilities
        assert_eq!(CAP_SHADER, 1);
        assert_eq!(CAP_INT64, 11);
        assert_eq!(CAP_GROUP_NON_UNIFORM, 61);
        assert_eq!(CAP_GROUP_NON_UNIFORM_ARITHMETIC, 63);
        assert_eq!(CAP_GROUP_NON_UNIFORM_BALLOT, 64);
        assert_eq!(CAP_GROUP_NON_UNIFORM_SHUFFLE, 65);
        assert_eq!(CAP_GROUP_NON_UNIFORM_QUAD, 68);
        assert_eq!(CAP_RAY_QUERY_KHR, 4472);
        assert_eq!(CAP_SHADER_NON_UNIFORM, 5301);
        assert_eq!(CAP_RUNTIME_DESCRIPTOR_ARRAY, 5302);
        assert_eq!(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING, 5307);
        assert_eq!(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING, 5308);

        // Storage classes & Decorations & Execution models/modes
        assert_eq!(SC_UNIFORM_CONSTANT, 0);
        assert_eq!(SC_INPUT, 1);
        assert_eq!(SC_UNIFORM, 2);
        assert_eq!(SC_OUTPUT, 3);
        assert_eq!(SC_FUNCTION, 7);
        assert_eq!(SC_STORAGE_BUFFER, 12);

        assert_eq!(DEC_BLOCK, 2);
        assert_eq!(DEC_ARRAY_STRIDE, 6);
        assert_eq!(DEC_BUILTIN, 11);
        assert_eq!(DEC_NON_WRITABLE, 24);
        assert_eq!(DEC_LOCATION, 30);
        assert_eq!(DEC_BINDING, 33);
        assert_eq!(DEC_DESCRIPTOR_SET, 34);
        assert_eq!(DEC_OFFSET, 35);
        assert_eq!(DEC_NON_UNIFORM, 5300);

        assert_eq!(EXEC_MODEL_VERTEX, 0);
        assert_eq!(EXEC_MODEL_FRAGMENT, 4);
        assert_eq!(EXEC_MODEL_GL_COMPUTE, 5);
        assert_eq!(EXEC_MODE_ORIGIN_UPPER_LEFT, 7);
        assert_eq!(EXEC_MODE_LOCAL_SIZE, 17);
    }

    #[test]
    fn compiles_rdna2_ubo_s_buffer_load_to_valid_spirv_1_5() {
        let compiled = compile_m4_ubo_compute_shader(WaveTarget::Wave32, None)
            .expect("RDNA2 SMEM UBO shader compiles cleanly");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(compiled.spirv.validation.uses_uniform_buffers);
        assert_eq!(compiled.ir_module.telemetry.uniform_loads, 2);
        let ref_vals =
            reference_ubo_compute_f32(&[2.0, -1.5], &[[2.0, 0.5, 3.0, 0.0], [1.25, 0.0, 0.0, 0.0]]);
        assert_eq!(ref_vals, vec![14.75, -6.25]);
    }

    #[test]
    fn compiles_bindless_descriptor_array_to_valid_spirv_1_5() {
        let compiled = compile_m4_bindless_tex_shader(WaveTarget::Wave32, None)
            .expect("RDNA2 bindless SampledImage2dArray shader compiles cleanly");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(compiled.spirv.validation.uses_bindless_descriptors);
        assert!(compiled.spirv.validation.uses_image_sampling);
        assert_eq!(compiled.ir_module.telemetry.bindless_image_samples, 1);
    }

    #[test]
    fn compiles_m5_render_graph_shaders_to_valid_spirv_1_5() {
        let cmp = compile_m5_indirect_args_compute_shader(WaveTarget::Wave32, None)
            .expect("M5 indirect args compute shader compiles cleanly");
        assert_eq!(cmp.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(cmp.spirv.words[1], SPIRV_VERSION_1_5);

        let shadow_vs = compile_m5_shadow_depth_vertex_shader(WaveTarget::Wave32, None)
            .expect("M5 shadow depth vertex shader compiles cleanly");
        assert_eq!(shadow_vs.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(shadow_vs.spirv.words[1], SPIRV_VERSION_1_5);

        let shadow_fs = compile_m5_shadow_lit_fragment_shader(WaveTarget::Wave32, None)
            .expect("M5 shadow lit fragment shader compiles cleanly");
        assert_eq!(shadow_fs.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(shadow_fs.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(shadow_fs.spirv.validation.uses_image_sampling);
    }

    #[test]
    fn compiles_m6_deferred_and_extended_rdna2_shaders_to_valid_spirv_1_5() {
        let vis = compile_m6_visibility_compute_shader(WaveTarget::Wave32, None)
            .expect("M6 visibility compute shader compiles cleanly");
        assert_eq!(vis.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(vis.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(vis.spirv.validation.uses_uniform_buffers);
        assert!(vis
            .spirv
            .words
            .iter()
            .any(|&w| (w & 0xFFFF) as u16 == OP_ATOMIC_I_ADD));

        let lod_probe = compile_m6_lod_probe_compute_shader(WaveTarget::Wave32, None)
            .expect("M6 LOD probe compute shader compiles cleanly");
        assert!(lod_probe.spirv.validation.uses_image_sampling);

        let gbuf_vs = compile_m6_gbuffer_vertex_shader(WaveTarget::Wave32, None)
            .expect("M6 G-Buffer VS compiles cleanly");
        assert_eq!(gbuf_vs.spirv.validation.execution_model, EXEC_MODEL_VERTEX);

        let gbuf_fs = compile_m6_gbuffer_fragment_shader(WaveTarget::Wave32, None)
            .expect("M6 G-Buffer MRT FS compiles cleanly");
        assert_eq!(
            gbuf_fs.spirv.validation.execution_model,
            EXEC_MODEL_FRAGMENT
        );
        assert!(gbuf_fs.spirv.validation.uses_image_sampling);

        let lit_vs = compile_m6_deferred_lighting_vertex_shader(WaveTarget::Wave32, None)
            .expect("M6 deferred lighting VS compiles cleanly");
        assert_eq!(lit_vs.spirv.validation.execution_model, EXEC_MODEL_VERTEX);

        let lit_fs = compile_m6_deferred_lighting_fragment_shader(WaveTarget::Wave32, None)
            .expect("M6 deferred lighting FS compiles cleanly");
        assert_eq!(lit_fs.spirv.validation.execution_model, EXEC_MODEL_FRAGMENT);
        assert!(lit_fs.spirv.validation.uses_uniform_buffers);
        assert!(lit_fs.spirv.validation.uses_image_sampling);
        assert!(lit_fs.spirv.validation.selection_merge_count >= 1);

        let ref_vals =
            reference_m6_visibility_med3(4, &[1.0, 10.0, 2.5, -1.0, 2.0, 0.5, 1.0, 0.25]);
        // i=0: x=-1 -> med3=1.0 -> (1*2+0.5)*1+0.25 = 2.75
        // i=1: x=1.5 -> med3=1.5 -> 3.75
        assert_eq!(ref_vals[0], 2.75);
        assert_eq!(ref_vals[1], 3.75);
    }

    #[test]
    fn compiles_m6_wave_ballot_and_reduction_for_wave32_and_wave64() {
        for wt in [WaveTarget::Wave32, WaveTarget::Wave64] {
            let compiled = compile_m6_wave_ballot_shader(wt, None)
                .expect("M6 wave ballot + reduction compiles cleanly");
            assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
            assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
            assert!(compiled.spirv.validation.uses_subgroup_ops);
            assert_eq!(compiled.ir_module.telemetry.wave64_ops_lowered, 4);
            assert!(compiled
                .spirv
                .words
                .iter()
                .any(|&w| (w & 0xFFFF) as u16 == OP_GROUP_NON_UNIFORM_BALLOT));
            assert!(compiled
                .spirv
                .words
                .iter()
                .any(|&w| (w & 0xFFFF) as u16 == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
            assert!(compiled
                .spirv
                .words
                .iter()
                .any(|&w| (w & 0xFFFF) as u16 == OP_GROUP_NON_UNIFORM_F_ADD));
        }

        let inputs: Vec<f32> = (0..64).map(|i| ((i % 7) as f32) * 0.4).collect();
        let ref32 = reference_m6_wave_ballot(&inputs, M6_WAVE_BALLOT_THRESHOLD, 32);
        let ref64 = reference_m6_wave_ballot(&inputs, M6_WAVE_BALLOT_THRESHOLD, 64);
        assert_eq!(ref32.ballot_hi[0], 0);
        assert_ne!(ref64.ballot_hi[0], 0);
        assert_eq!(ref32.bit_count[0] + ref32.bit_count[32], ref64.bit_count[0]);
    }

    #[test]
    fn compiles_m7_bitfield_frexp_ldexp_and_depth_gather_shaders_to_valid_spirv_1_5() {
        let bf = compile_m7_bitfield_frexp_ldexp_shader(WaveTarget::Wave32, None)
            .expect("M7 bitfield+frexp+ldexp shader compiles cleanly");
        assert_eq!(bf.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(bf.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(bf
            .spirv
            .words
            .iter()
            .any(|&w| (w & 0xFFFF) as u16 == OP_BIT_FIELD_U_EXTRACT));
        assert!(bf
            .spirv
            .words
            .iter()
            .any(|&w| (w & 0xFFFF) as u16 == OP_BIT_FIELD_S_EXTRACT));
        assert!(bf
            .spirv
            .words
            .iter()
            .any(|&w| (w & 0xFFFF) as u16 == OP_NOT));

        let dg_comp = compile_m7_depth_gather_compute_shader(WaveTarget::Wave32, None)
            .expect("M7 depth+gather compute shader compiles cleanly");
        assert!(dg_comp.spirv.validation.uses_image_sampling);
        assert!(dg_comp
            .spirv
            .words
            .iter()
            .any(|&w| (w & 0xFFFF) as u16 == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
        assert!(dg_comp
            .spirv
            .words
            .iter()
            .any(|&w| (w & 0xFFFF) as u16 == OP_IMAGE_GATHER));

        let dg_frag = compile_m7_depth_gather_fragment_shader(WaveTarget::Wave32, None)
            .expect("M7 depth+gather fragment shader compiles cleanly");
        assert_eq!(
            dg_frag.spirv.validation.execution_model,
            EXEC_MODEL_FRAGMENT
        );
        assert!(dg_frag.spirv.validation.uses_image_sampling);
        assert!(dg_frag
            .spirv
            .words
            .iter()
            .any(|&w| (w & 0xFFFF) as u16 == OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD));
        assert!(dg_frag
            .spirv
            .words
            .iter()
            .any(|&w| (w & 0xFFFF) as u16 == OP_IMAGE_GATHER));

        let ref_bf = reference_m7_bitfield_frexp_ldexp(&[0x1238_9AB0], &[6.5]);
        assert_eq!(ref_bf.bfe_u32[0], 0xAB);
        // bits [19:12] = 0x89 -> sign-extended i32 = -119
        assert_eq!(ref_bf.bfe_i32[0] as i32, -119);
        assert_eq!(ref_bf.bfi_b32[0], 0xAA38_55B0);
        assert!((ref_bf.frexp_mant[0] - 0.8125).abs() < 1e-6);
        assert!((ref_bf.ldexp_out[0] - 6.5).abs() < 1e-6);
    }

    fn walk_spirv_opcodes(words: &[u32]) -> Vec<(u16, u16)> {
        let mut ops = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            assert!(
                wc >= 1 && i + wc <= words.len(),
                "malformed SPIR-V word count"
            );
            ops.push((op, wc as u16));
            i += wc;
        }
        ops
    }

    #[test]
    fn cross_wave32_vs_wave64_subgroup_ballot_reduction_and_cull_kernel_parity() {
        // 1. Subgroup ballot + wave float reduction parity (Wave32 vs Wave64)
        let w32_ballot = compile_m6_wave_ballot_shader(WaveTarget::Wave32, None)
            .expect("Wave32 ballot shader compiles");
        let w64_ballot = compile_m6_wave_ballot_shader(WaveTarget::Wave64, None)
            .expect("Wave64 ballot shader compiles");

        let ops32 = walk_spirv_opcodes(&w32_ballot.spirv.words);
        let ops64 = walk_spirv_opcodes(&w64_ballot.spirv.words);
        assert_eq!(
            ops32, ops64,
            "Wave32 and Wave64 subgroup ballot/reduction SPIR-V opcodes must match structurally"
        );
        for compiled in [&w32_ballot, &w64_ballot] {
            assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
            assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
            assert!(compiled.spirv.validation.uses_subgroup_ops);
            assert_eq!(compiled.ir_module.workgroup_size, [64, 1, 1]);
            assert_eq!(compiled.ir_module.bindings.len(), 5);
        }

        // Verify 2x32-lane vs 1x64-lane ballot + reduction equivalence across multiple patterns
        for seed in 0..8u32 {
            let inputs: Vec<f32> = (0..64)
                .map(|lane| (((lane as u32).wrapping_mul(37 + seed) % 19) as f32) * 0.25)
                .collect();
            let r32 = reference_m6_wave_ballot(&inputs, M6_WAVE_BALLOT_THRESHOLD, 32);
            let r64 = reference_m6_wave_ballot(&inputs, M6_WAVE_BALLOT_THRESHOLD, 64);

            // Wave64 lane 0..31 matches Wave32 wave 0, and Wave64 hi32 matches Wave32 wave 1.
            assert_eq!(r64.ballot_lo[0], r32.ballot_lo[0]);
            assert_eq!(r64.ballot_hi[0], r32.ballot_lo[32]);
            assert_eq!(r64.bit_count[0], r32.bit_count[0] + r32.bit_count[32]);
            assert!((r64.wave_sum[0] - (r32.wave_sum[0] + r32.wave_sum[32])).abs() < 1e-4);
        }

        // 2. Compute culling & indirect-args kernel structural parity (Wave32 vs Wave64)
        let vis32 = compile_m6_visibility_compute_shader(WaveTarget::Wave32, None)
            .expect("Wave32 visibility compute compiles");
        let vis64 = compile_m6_visibility_compute_shader(WaveTarget::Wave64, None)
            .expect("Wave64 visibility compute compiles");
        assert_eq!(
            walk_spirv_opcodes(&vis32.spirv.words),
            walk_spirv_opcodes(&vis64.spirv.words)
        );
        assert_eq!(vis32.ir_module.bindings, vis64.ir_module.bindings);
        assert_eq!(vis32.ir_module.workgroup_size, [64, 1, 1]);

        let ind32 = compile_m5_indirect_args_compute_shader(WaveTarget::Wave32, None)
            .expect("Wave32 indirect args compute compiles");
        let ind64 = compile_m5_indirect_args_compute_shader(WaveTarget::Wave64, None)
            .expect("Wave64 indirect args compute compiles");
        assert_eq!(
            walk_spirv_opcodes(&ind32.spirv.words),
            walk_spirv_opcodes(&ind64.spirv.words)
        );
        assert_eq!(ind32.ir_module.bindings, ind64.ir_module.bindings);

        let lod32 = compile_m6_lod_probe_compute_shader(WaveTarget::Wave32, None)
            .expect("Wave32 lod probe compiles");
        let lod64 = compile_m6_lod_probe_compute_shader(WaveTarget::Wave64, None)
            .expect("Wave64 lod probe compiles");
        assert_eq!(
            walk_spirv_opcodes(&lod32.spirv.words),
            walk_spirv_opcodes(&lod64.spirv.words)
        );
        assert_eq!(lod32.ir_module.bindings, lod64.ir_module.bindings);
    }

    fn iter_spirv_instructions(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
        let mut out = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            assert!(wc >= 1 && i + wc <= words.len());
            out.push((op, words[i + 1..i + wc].to_vec()));
            i += wc;
        }
        out
    }

    #[test]
    fn compiles_signed_scalar_and_vector_i32_comparisons_to_signed_spirv_ops() {
        type BuildCmpCase = fn(&mut Rdna2Encoder);
        let cases: &[(&str, u16, BuildCmpCase)] = &[
            ("s_cmp_lt_i32", OP_S_LESS_THAN, |enc| {
                enc.s_cmp_lt_i32(Rdna2Operand::InlineInt(-1), Rdna2Operand::InlineInt(1));
                let br = enc.s_cbranch_scc0(0);
                enc.v_mov_b32(1, Rdna2Operand::InlineInt(1));
                let skip = enc.s_branch(0);
                let false_lbl = enc.current_word_offset();
                enc.patch_sopp_branch(br, false_lbl);
                enc.v_mov_b32(1, Rdna2Operand::InlineInt(0));
                let end_lbl = enc.current_word_offset();
                enc.patch_sopp_branch(skip, end_lbl);
            }),
            ("s_cmp_le_i32", OP_S_LESS_THAN_EQUAL, |enc| {
                enc.s_cmp_le_i32(Rdna2Operand::InlineInt(-5), Rdna2Operand::InlineInt(-2));
                let br = enc.s_cbranch_scc0(0);
                enc.v_mov_b32(1, Rdna2Operand::InlineInt(1));
                let skip = enc.s_branch(0);
                let false_lbl = enc.current_word_offset();
                enc.patch_sopp_branch(br, false_lbl);
                enc.v_mov_b32(1, Rdna2Operand::InlineInt(0));
                let end_lbl = enc.current_word_offset();
                enc.patch_sopp_branch(skip, end_lbl);
            }),
            ("s_cmp_gt_i32", OP_S_GREATER_THAN, |enc| {
                enc.s_cmp_gt_i32(Rdna2Operand::InlineInt(-2), Rdna2Operand::InlineInt(-5));
                let br = enc.s_cbranch_scc0(0);
                enc.v_mov_b32(1, Rdna2Operand::InlineInt(1));
                let skip = enc.s_branch(0);
                let false_lbl = enc.current_word_offset();
                enc.patch_sopp_branch(br, false_lbl);
                enc.v_mov_b32(1, Rdna2Operand::InlineInt(0));
                let end_lbl = enc.current_word_offset();
                enc.patch_sopp_branch(skip, end_lbl);
            }),
            ("s_cmp_ge_i32", OP_S_GREATER_THAN_EQUAL, |enc| {
                enc.s_cmp_ge_i32(Rdna2Operand::InlineInt(-1), Rdna2Operand::InlineInt(-1));
                let br = enc.s_cbranch_scc0(0);
                enc.v_mov_b32(1, Rdna2Operand::InlineInt(1));
                let skip = enc.s_branch(0);
                let false_lbl = enc.current_word_offset();
                enc.patch_sopp_branch(br, false_lbl);
                enc.v_mov_b32(1, Rdna2Operand::InlineInt(0));
                let end_lbl = enc.current_word_offset();
                enc.patch_sopp_branch(skip, end_lbl);
            }),
            ("v_cmp_lt_i32", OP_S_LESS_THAN, |enc| {
                enc.v_mov_b32(2, Rdna2Operand::InlineInt(1));
                enc.v_cmp_lt_i32(Rdna2Operand::InlineInt(-1), 2);
                enc.v_cndmask_b32(1, Rdna2Operand::InlineInt(0), 2);
            }),
            ("v_cmp_le_i32", OP_S_LESS_THAN_EQUAL, |enc| {
                enc.v_mov_b32(2, Rdna2Operand::InlineInt(-2));
                enc.v_cmp_le_i32(Rdna2Operand::InlineInt(-5), 2);
                enc.v_cndmask_b32(1, Rdna2Operand::InlineInt(0), 2);
            }),
            ("v_cmp_gt_i32", OP_S_GREATER_THAN, |enc| {
                enc.v_mov_b32(2, Rdna2Operand::InlineInt(-5));
                enc.v_cmp_gt_i32(Rdna2Operand::InlineInt(-2), 2);
                enc.v_cndmask_b32(1, Rdna2Operand::InlineInt(0), 2);
            }),
            ("v_cmp_ge_i32", OP_S_GREATER_THAN_EQUAL, |enc| {
                enc.v_mov_b32(2, Rdna2Operand::InlineInt(-1));
                enc.v_cmp_ge_i32(Rdna2Operand::InlineInt(-1), 2);
                enc.v_cndmask_b32(1, Rdna2Operand::InlineInt(0), 2);
            }),
        ];

        let bindings = vec![BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_buf".to_owned(),
        }];

        for &(label, expected_op, build) in cases {
            let mut enc = Rdna2Encoder::new();
            build(&mut enc);
            enc.v_mov_b32(3, Rdna2Operand::InlineInt(0));
            enc.buffer_store_dword(1, 3, 0, 0);
            enc.s_endpgm();
            let words = enc.finish();

            let compiled = compile_rdna2_to_spirv(
                label,
                ShaderStage::Compute,
                [64, 1, 1],
                bindings.clone(),
                &words,
                WaveTarget::Wave32,
                None,
            )
            .unwrap_or_else(|e| panic!("{label} compilation failed: {e}"));

            validate_spirv(&compiled.spirv.words)
                .unwrap_or_else(|e| panic!("{label} validation failed: {e}"));

            let insts = iter_spirv_instructions(&compiled.spirv.words);
            let t_i32_id = insts
                .iter()
                .find_map(|(op, ops)| {
                    if *op == OP_TYPE_INT && ops.as_slice() == [ops[0], 32, 1] {
                        Some(ops[0])
                    } else {
                        None
                    }
                })
                .expect("OpTypeInt 32 1 must be declared");

            let bitcast_types: BTreeMap<u32, u32> = insts
                .iter()
                .filter(|(op, _)| *op == OP_BITCAST)
                .map(|(_, ops)| (ops[1], ops[0]))
                .collect();

            let cmp_inst = insts
                .iter()
                .find(|(op, _)| *op == expected_op)
                .unwrap_or_else(|| {
                    panic!("{label}: expected SPIR-V opcode {expected_op} in output")
                });
            assert_eq!(bitcast_types.get(&cmp_inst.1[2]), Some(&t_i32_id));
            assert_eq!(bitcast_types.get(&cmp_inst.1[3]), Some(&t_i32_id));

            for forbidden in [
                OP_U_LESS_THAN,
                OP_U_LESS_THAN_EQUAL,
                OP_U_GREATER_THAN,
                OP_U_GREATER_THAN_EQUAL,
                OP_F_ORD_LESS_THAN,
                OP_F_ORD_LESS_THAN_EQUAL,
                OP_F_ORD_GREATER_THAN,
                OP_F_ORD_GREATER_THAN_EQUAL,
            ] {
                assert!(
                    !insts.iter().any(|(op, _)| *op == forbidden),
                    "{label}: unexpected fallback comparison opcode {forbidden}"
                );
            }
        }
    }

    #[test]
    fn compiles_fragment_implicit_and_explicit_lod_and_compute_fallback_correctly() {
        let frag_inputs = [StageInputAttr {
            location: 0,
            ty: IrType::Vec2F32,
            base_vgpr: 0,
        }];
        let bindings_2d = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::SampledImage2d,
                name: "tex".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::Sampler,
                name: "samp".to_owned(),
            },
        ];

        // 1. Fragment IMAGE_SAMPLE (0x20, explicit_lod=false) -> OpImageSampleImplicitLod (87)
        let mut enc_frag_implicit = Rdna2Encoder::new();
        enc_frag_implicit.image_sample(12, 0, 0, 4, 0xF);
        enc_frag_implicit.exp(0, 0xF, false, true, [12, 13, 14, 15]);
        enc_frag_implicit.s_endpgm();
        let frag_implicit = compile_rdna2_to_spirv_with_inputs(
            "frag_implicit_sample",
            ShaderStage::Fragment,
            [1, 1, 1],
            bindings_2d.clone(),
            &frag_inputs,
            &enc_frag_implicit.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("fragment IMAGE_SAMPLE compiles cleanly");
        validate_spirv(&frag_implicit.spirv.words).expect("fragment IMAGE_SAMPLE validates");
        let insts_imp = iter_spirv_instructions(&frag_implicit.spirv.words);
        let implicit_samples: Vec<_> = insts_imp
            .iter()
            .filter(|(op, _)| *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD)
            .collect();
        assert_eq!(implicit_samples.len(), 1);
        assert_eq!(implicit_samples[0].1.len(), 4);
        assert!(!insts_imp
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD));

        // 2. Fragment bindless IMAGE_SAMPLE (0x20, explicit_lod=false) -> OpImageSampleImplicitLod (87)
        let bindings_arr = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::SampledImage2dArray,
                name: "tex_arr".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::Sampler,
                name: "samp".to_owned(),
            },
        ];
        let mut enc_frag_bindless = Rdna2Encoder::new();
        enc_frag_bindless.s_mov_b32(0, Rdna2Operand::InlineInt(1));
        enc_frag_bindless.image_sample(12, 0, 0, 4, 0xF);
        enc_frag_bindless.exp(0, 0xF, false, true, [12, 13, 14, 15]);
        enc_frag_bindless.s_endpgm();
        let frag_bindless = compile_rdna2_to_spirv_with_inputs(
            "frag_bindless_implicit",
            ShaderStage::Fragment,
            [1, 1, 1],
            bindings_arr,
            &frag_inputs,
            &enc_frag_bindless.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("fragment bindless IMAGE_SAMPLE compiles cleanly");
        validate_spirv(&frag_bindless.spirv.words)
            .expect("fragment bindless IMAGE_SAMPLE validates");
        let insts_bindless = iter_spirv_instructions(&frag_bindless.spirv.words);
        assert!(insts_bindless
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD));
        assert!(!insts_bindless
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD));

        // 3. Fragment IMAGE_SAMPLE_L (0x24, explicit_lod=true) -> OpImageSampleExplicitLod (88)
        let mut enc_frag_explicit = Rdna2Encoder::new();
        enc_frag_explicit.v_mov_b32(2, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
        enc_frag_explicit.image_sample_l(12, 0, 0, 4, 0xF);
        enc_frag_explicit.exp(0, 0xF, false, true, [12, 13, 14, 15]);
        enc_frag_explicit.s_endpgm();
        let frag_explicit = compile_rdna2_to_spirv_with_inputs(
            "frag_explicit_sample_l",
            ShaderStage::Fragment,
            [1, 1, 1],
            bindings_2d.clone(),
            &frag_inputs,
            &enc_frag_explicit.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("fragment IMAGE_SAMPLE_L compiles cleanly");
        validate_spirv(&frag_explicit.spirv.words).expect("fragment IMAGE_SAMPLE_L validates");
        let insts_exp = iter_spirv_instructions(&frag_explicit.spirv.words);
        let explicit_samples: Vec<_> = insts_exp
            .iter()
            .filter(|(op, _)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD)
            .collect();
        assert_eq!(explicit_samples.len(), 1);
        assert_eq!(explicit_samples[0].1.len(), 6);
        assert_eq!(explicit_samples[0].1[4], 0x2);
        assert!(!insts_exp
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD));

        // 4. Fragment IMAGE_SAMPLE_LZ (0x27, lod_zero=true) -> OpImageSampleExplicitLod (88)
        let mut enc_frag_lz = Rdna2Encoder::new();
        enc_frag_lz.image_sample_lz(12, 0, 0, 4, 0xF);
        enc_frag_lz.exp(0, 0xF, false, true, [12, 13, 14, 15]);
        enc_frag_lz.s_endpgm();
        let frag_lz = compile_rdna2_to_spirv_with_inputs(
            "frag_explicit_sample_lz",
            ShaderStage::Fragment,
            [1, 1, 1],
            bindings_2d.clone(),
            &frag_inputs,
            &enc_frag_lz.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("fragment IMAGE_SAMPLE_LZ compiles cleanly");
        validate_spirv(&frag_lz.spirv.words).expect("fragment IMAGE_SAMPLE_LZ validates");
        let insts_lz = iter_spirv_instructions(&frag_lz.spirv.words);
        assert!(insts_lz
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD));
        assert!(!insts_lz
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD));

        // 5. Compute IMAGE_SAMPLE (0x20, explicit_lod=false) -> OpImageSampleExplicitLod (88) w/ 0.0
        let mut comp_bindings = bindings_2d;
        comp_bindings.push(BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        });
        let mut enc_comp = Rdna2Encoder::new();
        enc_comp.v_mov_b32(0, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
        enc_comp.v_mov_b32(1, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
        enc_comp.image_sample(12, 0, 0, 4, 0xF);
        enc_comp.v_mov_b32(16, Rdna2Operand::InlineInt(0));
        enc_comp.buffer_store_dword(12, 16, 8, 0);
        enc_comp.s_endpgm();
        let comp_implicit = compile_rdna2_to_spirv(
            "comp_implicit_fallback",
            ShaderStage::Compute,
            [64, 1, 1],
            comp_bindings,
            &enc_comp.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("compute IMAGE_SAMPLE compiles cleanly");
        validate_spirv(&comp_implicit.spirv.words).expect("compute IMAGE_SAMPLE validates");
        let insts_comp = iter_spirv_instructions(&comp_implicit.spirv.words);
        let comp_samples: Vec<_> = insts_comp
            .iter()
            .filter(|(op, _)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD)
            .collect();
        assert_eq!(comp_samples.len(), 1);
        assert_eq!(comp_samples[0].1[4], 0x2);
        let lod_id = comp_samples[0].1[5];
        let zero_f32_const = insts_comp.iter().any(|(op, ops)| {
            *op == OP_CONSTANT && ops.len() == 3 && ops[1] == lod_id && ops[2] == 0.0f32.to_bits()
        });
        assert!(zero_f32_const, "compute fallback LOD must be 0.0f32");
        assert!(!insts_comp
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    }

    #[test]
    fn ir_sm66_bindless_uniform_vs_non_uniform_and_wave_intrinsics_emit_valid_spirv() {
        use crate::ir::{BlockId, ShaderModule, StageTag};
        use crate::passes::structurize_cfg;

        // 1. Uniform dynamic bindless heap access: must NOT emit ShaderNonUniform / DEC_NON_UNIFORM
        let mut uniform_mod = ShaderModule::new(
            "bindless_uniform_cs",
            ShaderStage::Compute,
            [64, 1, 1],
            vec![
                BindingDesc {
                    set: 0,
                    binding: 80,
                    kind: BindingKind::SampledImage2dArray,
                    name: "tex_heap".to_owned(),
                },
                BindingDesc {
                    set: 0,
                    binding: 81,
                    kind: BindingKind::BindlessStorageBufferArray { readonly: false },
                    name: "buf_heap".to_owned(),
                },
                BindingDesc {
                    set: 0,
                    binding: 82,
                    kind: BindingKind::BindlessSamplerArray,
                    name: "smp_heap".to_owned(),
                },
            ],
        );
        let b0 = BlockId(0);
        let c0 = uniform_mod.push_op(b0, IrType::U32, IrOp::ConstU32(0), StageTag::Shared);
        let c1 = uniform_mod.push_op(b0, IrType::U32, IrOp::ConstU32(1), StageTag::Shared);
        let half = uniform_mod.push_op(b0, IrType::F32, IrOp::ConstF32(0.5), StageTag::Shared);
        let uv = uniform_mod.push_op(
            b0,
            IrType::Vec2F32,
            IrOp::MakeVec2F32(half, half),
            StageTag::Shared,
        );
        let texel = uniform_mod.push_op(
            b0,
            IrType::Vec4F32,
            IrOp::SampleBindlessTexture2d {
                image_array_binding: 80,
                image_index: c0,
                image_non_uniform: false,
                sampler_array_binding: 82,
                sampler_index: c1,
                sampler_non_uniform: false,
                uv,
                lod: Some(half),
            },
            StageTag::Shared,
        );
        let r_f = uniform_mod.push_op(
            b0,
            IrType::F32,
            IrOp::ExtractVecF32 {
                vec: texel,
                index: 0,
            },
            StageTag::Shared,
        );
        let r_u = uniform_mod.push_op(b0, IrType::U32, IrOp::CvtF32ToU32(r_f), StageTag::Shared);
        let prev = uniform_mod.push_op(
            b0,
            IrType::U32,
            IrOp::LoadBindlessStorageU32 {
                buffer_array_binding: 81,
                buffer_index: c0,
                non_uniform: false,
                element_index: c0,
            },
            StageTag::Shared,
        );
        let sum = uniform_mod.push_op(b0, IrType::U32, IrOp::AddU32(prev, r_u), StageTag::Shared);
        uniform_mod.push_void_op(
            b0,
            IrOp::StoreBindlessStorageU32 {
                buffer_array_binding: 81,
                buffer_index: c1,
                non_uniform: false,
                element_index: c0,
                value: sum,
            },
            StageTag::Shared,
        );
        structurize_cfg(&mut uniform_mod).expect("structurize");
        let uniform_spv = emit_spirv(&uniform_mod).expect("emit uniform bindless SPIR-V");
        let uniform_rep = validate_spirv(&uniform_spv.words).expect("validate uniform bindless");
        assert!(uniform_rep.uses_bindless_descriptors);
        assert!(!uniform_rep.uses_subgroup_ops);
        let insts_u = iter_spirv_instructions(&uniform_spv.words);
        let caps_u: Vec<u32> = insts_u
            .iter()
            .filter(|(op, _)| *op == OP_CAPABILITY)
            .map(|(_, ops)| ops[0])
            .collect();
        assert!(caps_u.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(caps_u.contains(&CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
        assert!(caps_u.contains(&CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING));
        assert!(!caps_u.contains(&CAP_SHADER_NON_UNIFORM));
        assert!(!caps_u.contains(&CAP_GROUP_NON_UNIFORM));
        assert!(!insts_u
            .iter()
            .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM)));

        // 2. Non-uniform bindless + full SM6.0-6.6 wave ops
        let mut wave_mod = ShaderModule::new(
            "wave_and_nonuniform_cs",
            ShaderStage::Compute,
            [64, 1, 1],
            vec![BindingDesc {
                set: 0,
                binding: 81,
                kind: BindingKind::BindlessStorageBufferArray { readonly: false },
                name: "buf_heap".to_owned(),
            }],
        );
        let gid_x = wave_mod.push_op(b0, IrType::U32, IrOp::GlobalInvocationIdX, StageTag::Shared);
        let c1_w = wave_mod.push_op(b0, IrType::U32, IrOp::ConstU32(1), StageTag::Shared);
        let c_true = wave_mod.push_op(b0, IrType::Bool, IrOp::ConstBool(true), StageTag::Shared);
        let lane_sz = wave_mod.push_op(b0, IrType::U32, IrOp::SubgroupSize, StageTag::Shared);
        let elect = wave_mod.push_op(b0, IrType::Bool, IrOp::SubgroupElect, StageTag::Shared);
        let all_t = wave_mod.push_op(
            b0,
            IrType::Bool,
            IrOp::SubgroupAll { pred: c_true },
            StageTag::Shared,
        );
        let any_t = wave_mod.push_op(
            b0,
            IrType::Bool,
            IrOp::SubgroupAny { pred: elect },
            StageTag::Shared,
        );
        let bcast = wave_mod.push_op(
            b0,
            IrType::U32,
            IrOp::SubgroupBroadcastFirst { val: lane_sz },
            StageTag::Shared,
        );
        let shuf = wave_mod.push_op(
            b0,
            IrType::U32,
            IrOp::SubgroupShuffle {
                val: bcast,
                lane: c1_w,
            },
            StageTag::Shared,
        );
        let red_xor = wave_mod.push_op(
            b0,
            IrType::U32,
            IrOp::SubgroupGroupOp {
                kind: SubgroupOpKind::BitwiseXor,
                mode: SubgroupScanMode::Reduce,
                val: shuf,
            },
            StageTag::Shared,
        );
        let scan_add = wave_mod.push_op(
            b0,
            IrType::U32,
            IrOp::SubgroupGroupOp {
                kind: SubgroupOpKind::AddU32,
                mode: SubgroupScanMode::ExclusiveScan,
                val: red_xor,
            },
            StageTag::Shared,
        );
        let sel = wave_mod.push_op(
            b0,
            IrType::U32,
            IrOp::Select {
                cond: any_t,
                if_true: scan_add,
                if_false: gid_x,
            },
            StageTag::Shared,
        );
        let final_v = wave_mod.push_op(
            b0,
            IrType::U32,
            IrOp::Select {
                cond: all_t,
                if_true: sel,
                if_false: gid_x,
            },
            StageTag::Shared,
        );
        wave_mod.push_void_op(
            b0,
            IrOp::StoreBindlessStorageU32 {
                buffer_array_binding: 81,
                buffer_index: gid_x,
                non_uniform: true,
                element_index: gid_x,
                value: final_v,
            },
            StageTag::Shared,
        );
        structurize_cfg(&mut wave_mod).expect("structurize");
        let wave_spv = emit_spirv(&wave_mod).expect("emit wave + nonuniform SPIR-V");
        let wave_rep = validate_spirv(&wave_spv.words).expect("validate wave + nonuniform");
        assert!(wave_rep.uses_subgroup_ops);
        assert!(wave_rep.uses_bindless_descriptors);
        let insts_w = iter_spirv_instructions(&wave_spv.words);
        let caps_w: Vec<u32> = insts_w
            .iter()
            .filter(|(op, _)| *op == OP_CAPABILITY)
            .map(|(_, ops)| ops[0])
            .collect();
        for req_cap in [
            CAP_GROUP_NON_UNIFORM,
            CAP_GROUP_NON_UNIFORM_VOTE,
            CAP_GROUP_NON_UNIFORM_ARITHMETIC,
            CAP_GROUP_NON_UNIFORM_BALLOT,
            CAP_GROUP_NON_UNIFORM_SHUFFLE,
            CAP_SHADER_NON_UNIFORM,
            CAP_RUNTIME_DESCRIPTOR_ARRAY,
            CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ] {
            assert!(caps_w.contains(&req_cap), "missing capability {req_cap}");
        }
        let ops_w: Vec<u16> = insts_w.iter().map(|(op, _)| *op).collect();
        assert!(ops_w.contains(&OP_GROUP_NON_UNIFORM_ELECT));
        assert!(ops_w.contains(&OP_GROUP_NON_UNIFORM_ALL));
        assert!(ops_w.contains(&OP_GROUP_NON_UNIFORM_ANY));
        assert!(ops_w.contains(&OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
        assert!(ops_w.contains(&OP_GROUP_NON_UNIFORM_SHUFFLE));
        assert!(ops_w.contains(&OP_GROUP_NON_UNIFORM_BITWISE_XOR));
        assert!(ops_w.contains(&OP_GROUP_NON_UNIFORM_I_ADD));
        assert!(insts_w.iter().any(|(op, ops)| {
            *op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_SUBGROUP_SIZE)
        }));

        // Entry #50: shift_spirv_bindings shifts OpDecorate Binding values cleanly and preserves validation.
        let orig_bindings: Vec<u32> = iter_spirv_instructions(&wave_spv.words)
            .into_iter()
            .filter_map(|(op, ops)| {
                if op == OP_DECORATE && ops.get(1) == Some(&DEC_BINDING) {
                    ops.get(2).copied()
                } else {
                    None
                }
            })
            .collect();
        assert!(!orig_bindings.is_empty());
        let mut shifted_words = wave_spv.words.clone();
        shift_spirv_bindings(&mut shifted_words, 100);
        validate_spirv(&shifted_words).expect("shifted SPIR-V stays valid");
        let shifted_bindings: Vec<u32> = iter_spirv_instructions(&shifted_words)
            .into_iter()
            .filter_map(|(op, ops)| {
                if op == OP_DECORATE && ops.get(1) == Some(&DEC_BINDING) {
                    ops.get(2).copied()
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            shifted_bindings,
            orig_bindings.iter().map(|b| b + 100).collect::<Vec<_>>()
        );
    }

    #[test]
    fn validate_spirv_accepts_selection_merge_followed_by_op_switch() {
        let mut sw = SpirvWriter::new();
        sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
        sw.emit(OP_MEMORY_MODEL, &[0, 1]);
        let fn_id = sw.alloc_id();
        sw.emit(OP_ENTRY_POINT, &{
            let mut ops = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
            ops.extend(encode_spirv_string("main"));
            ops
        });
        sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
        let void_t = sw.alloc_id();
        let u32_t = sw.alloc_id();
        let fn_t = sw.alloc_id();
        let sel_c = sw.alloc_id();
        let entry_lbl = sw.alloc_id();
        let def_lbl = sw.alloc_id();
        let case_lbl = sw.alloc_id();
        let merge_lbl = sw.alloc_id();
        sw.emit(OP_TYPE_VOID, &[void_t]);
        sw.emit(OP_TYPE_INT, &[u32_t, 32, 0]);
        sw.emit(OP_TYPE_FUNCTION, &[fn_t, void_t]);
        sw.emit(OP_CONSTANT, &[u32_t, sel_c, 0]);
        sw.emit(OP_FUNCTION, &[void_t, fn_id, 0, fn_t]);
        sw.emit(OP_LABEL, &[entry_lbl]);
        sw.emit(OP_SELECTION_MERGE, &[merge_lbl, 0]);
        sw.emit(OP_SWITCH, &[sel_c, def_lbl, 0, case_lbl]);
        sw.emit(OP_LABEL, &[case_lbl]);
        sw.emit(OP_BRANCH, &[merge_lbl]);
        sw.emit(OP_LABEL, &[def_lbl]);
        sw.emit(OP_BRANCH, &[merge_lbl]);
        sw.emit(OP_LABEL, &[merge_lbl]);
        sw.emit(OP_RETURN, &[]);
        sw.emit(OP_FUNCTION_END, &[]);
        let sw_words = sw.finish_with_header();
        let sw_rep =
            validate_spirv(&sw_words).expect("OP_SWITCH after OpSelectionMerge must validate");
        assert!(sw_rep.selection_merge_count >= 1);
    }

    #[test]
    fn transform_spirv_bindings_rewrites_sparse_bindings() {
        let mut sw = SpirvWriter::new();
        sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
        sw.emit(OP_MEMORY_MODEL, &[0, 1]);
        let fn_id = sw.alloc_id();
        sw.emit(OP_ENTRY_POINT, &{
            let mut ops = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
            ops.extend(encode_spirv_string("main"));
            ops
        });
        sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
        let void_t = sw.alloc_id();
        let u32_t = sw.alloc_id();
        let ptr_t = sw.alloc_id();
        let var_a = sw.alloc_id();
        let var_b = sw.alloc_id();
        let fn_t = sw.alloc_id();
        let lbl = sw.alloc_id();
        sw.emit(OP_DECORATE, &[var_a, DEC_DESCRIPTOR_SET, 0]);
        sw.emit(OP_DECORATE, &[var_a, DEC_BINDING, 300_016]);
        sw.emit(OP_DECORATE, &[var_b, DEC_DESCRIPTOR_SET, 0]);
        sw.emit(OP_DECORATE, &[var_b, DEC_BINDING, 1_700_000_000]);
        sw.emit(OP_TYPE_VOID, &[void_t]);
        sw.emit(OP_TYPE_INT, &[u32_t, 32, 0]);
        sw.emit(OP_TYPE_POINTER, &[ptr_t, 12, u32_t]);
        sw.emit(OP_TYPE_FUNCTION, &[fn_t, void_t]);
        sw.emit(OP_VARIABLE, &[ptr_t, var_a, 12]);
        sw.emit(OP_VARIABLE, &[ptr_t, var_b, 12]);
        sw.emit(OP_FUNCTION, &[void_t, fn_id, 0, fn_t]);
        sw.emit(OP_LABEL, &[lbl]);
        sw.emit(OP_RETURN, &[]);
        sw.emit(OP_FUNCTION_END, &[]);
        let mut words = sw.finish_with_header();
        transform_spirv_bindings(&mut words, |b| match b {
            300_016 => 0,
            1_700_000_000 => 1,
            other => other,
        });
        let rewritten: Vec<u32> = iter_spirv_instructions(&words)
            .into_iter()
            .filter_map(|(op, ops)| {
                if op == OP_DECORATE && ops.get(1) == Some(&DEC_BINDING) {
                    ops.get(2).copied()
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(rewritten, vec![0, 1]);
    }

    #[test]
    fn validate_spirv_rejects_undefined_branch_and_merge_labels() {
        let build_with_bad_target = |emit_body: &dyn Fn(&mut SpirvWriter, u32)| {
            let mut sw = SpirvWriter::new();
            sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let fn_id = sw.alloc_id();
            sw.emit(OP_ENTRY_POINT, &{
                let mut ops = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
                ops.extend(encode_spirv_string("main"));
                ops
            });
            sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
            let void_t = sw.alloc_id();
            let fn_t = sw.alloc_id();
            let entry_lbl = sw.alloc_id();
            let ghost_lbl = sw.alloc_id();
            sw.emit(OP_TYPE_VOID, &[void_t]);
            sw.emit(OP_TYPE_FUNCTION, &[fn_t, void_t]);
            sw.emit(OP_FUNCTION, &[void_t, fn_id, 0, fn_t]);
            sw.emit(OP_LABEL, &[entry_lbl]);
            emit_body(&mut sw, ghost_lbl);
            sw.emit(OP_FUNCTION_END, &[]);
            sw.finish_with_header()
        };

        let bad_br = build_with_bad_target(&|sw, ghost| {
            sw.emit(OP_BRANCH, &[ghost]);
        });
        assert!(validate_spirv(&bad_br).is_err());

        let bad_loop = build_with_bad_target(&|sw, ghost| {
            sw.emit(OP_LOOP_MERGE, &[ghost, ghost, 0]);
            sw.emit(OP_BRANCH, &[ghost]);
        });
        assert!(validate_spirv(&bad_loop).is_err());

        let bad_sel = build_with_bad_target(&|sw, ghost| {
            sw.emit(OP_SELECTION_MERGE, &[ghost, 0]);
            sw.emit(OP_BRANCH, &[ghost]);
        });
        assert!(validate_spirv(&bad_sel).is_err());
    }

    fn build_minimal_compute_spv(
        caps: &[u32],
        exts: &[&str],
        declare_rq_type: bool,
        declare_as_type: bool,
        emit_body: impl FnOnce(&mut SpirvWriter, u32, u32, u32, u32),
    ) -> Vec<u32> {
        let mut sw = SpirvWriter::new();
        sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
        for &c in caps {
            sw.emit(OP_CAPABILITY, &[c]);
        }
        for ext in exts {
            sw.emit(OP_EXTENSION, &encode_spirv_string(ext));
        }
        sw.emit(OP_MEMORY_MODEL, &[0, 1]);
        let fn_id = sw.alloc_id();
        sw.emit(OP_ENTRY_POINT, &{
            let mut ops = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
            ops.extend(encode_spirv_string("main"));
            ops
        });
        sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 32, 1, 1]);
        let void_t = sw.alloc_id();
        let bool_t = sw.alloc_id();
        let u32_t = sw.alloc_id();
        let u32x4_t = sw.alloc_id();
        let fn_t = sw.alloc_id();
        let entry_lbl = sw.alloc_id();
        let scope_subgroup = sw.alloc_id();
        sw.emit(OP_TYPE_VOID, &[void_t]);
        sw.emit(OP_TYPE_BOOL, &[bool_t]);
        sw.emit(OP_TYPE_INT, &[u32_t, 32, 0]);
        sw.emit(OP_TYPE_VECTOR, &[u32x4_t, u32_t, 4]);
        sw.emit(OP_CONSTANT, &[u32_t, scope_subgroup, 3]);
        if declare_rq_type {
            let rq_t = sw.alloc_id();
            sw.emit(OP_TYPE_RAY_QUERY_KHR, &[rq_t]);
        }
        if declare_as_type {
            let as_t = sw.alloc_id();
            sw.emit(OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[as_t]);
        }
        sw.emit(OP_TYPE_FUNCTION, &[fn_t, void_t]);
        sw.emit(OP_FUNCTION, &[void_t, fn_id, 0, fn_t]);
        sw.emit(OP_LABEL, &[entry_lbl]);
        emit_body(&mut sw, bool_t, u32_t, u32x4_t, scope_subgroup);
        sw.emit(OP_RETURN, &[]);
        sw.emit(OP_FUNCTION_END, &[]);
        sw.finish_with_header()
    }

    #[test]
    fn validate_spirv_enforces_ray_query_capability_extension_and_structure() {
        let valid_rq = {
            let mut sw = SpirvWriter::new();
            sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
            sw.emit(OP_CAPABILITY, &[CAP_RAY_QUERY_KHR]);
            sw.emit(OP_EXTENSION, &encode_spirv_string("SPV_KHR_ray_query"));
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let fn_id = sw.alloc_id();
            let as_var = sw.alloc_id();
            sw.emit(OP_ENTRY_POINT, &{
                let mut ops = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
                ops.extend(encode_spirv_string("main"));
                ops.push(as_var);
                ops
            });
            sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 32, 1, 1]);
            sw.emit(OP_DECORATE, &[as_var, DEC_DESCRIPTOR_SET, 0]);
            sw.emit(OP_DECORATE, &[as_var, DEC_BINDING, 0]);
            let void_t = sw.alloc_id();
            let bool_t = sw.alloc_id();
            let u32_t = sw.alloc_id();
            let f32_t = sw.alloc_id();
            let vec3_t = sw.alloc_id();
            let rq_t = sw.alloc_id();
            let as_t = sw.alloc_id();
            let ptr_fn_rq_t = sw.alloc_id();
            let ptr_uc_as_t = sw.alloc_id();
            let fn_t = sw.alloc_id();
            let c0_u32 = sw.alloc_id();
            let c_mask = sw.alloc_id();
            let c0_f32 = sw.alloc_id();
            let c1_f32 = sw.alloc_id();
            let c_orig = sw.alloc_id();
            let c_dir = sw.alloc_id();
            let entry_lbl = sw.alloc_id();
            let rq_var = sw.alloc_id();
            let accel = sw.alloc_id();
            let proceeded = sw.alloc_id();
            sw.emit(OP_TYPE_VOID, &[void_t]);
            sw.emit(OP_TYPE_BOOL, &[bool_t]);
            sw.emit(OP_TYPE_INT, &[u32_t, 32, 0]);
            sw.emit(OP_TYPE_FLOAT, &[f32_t, 32]);
            sw.emit(OP_TYPE_VECTOR, &[vec3_t, f32_t, 3]);
            sw.emit(OP_TYPE_RAY_QUERY_KHR, &[rq_t]);
            sw.emit(OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[as_t]);
            sw.emit(OP_TYPE_POINTER, &[ptr_fn_rq_t, SC_FUNCTION, rq_t]);
            sw.emit(OP_TYPE_POINTER, &[ptr_uc_as_t, SC_UNIFORM_CONSTANT, as_t]);
            sw.emit(OP_TYPE_FUNCTION, &[fn_t, void_t]);
            sw.emit(OP_CONSTANT, &[u32_t, c0_u32, 0]);
            sw.emit(OP_CONSTANT, &[u32_t, c_mask, 0xFF]);
            sw.emit(OP_CONSTANT, &[f32_t, c0_f32, 0.0f32.to_bits()]);
            sw.emit(OP_CONSTANT, &[f32_t, c1_f32, 1.0f32.to_bits()]);
            sw.emit(
                OP_CONSTANT_COMPOSITE,
                &[vec3_t, c_orig, c0_f32, c0_f32, c0_f32],
            );
            sw.emit(
                OP_CONSTANT_COMPOSITE,
                &[vec3_t, c_dir, c0_f32, c0_f32, c1_f32],
            );
            sw.emit(OP_VARIABLE, &[ptr_uc_as_t, as_var, SC_UNIFORM_CONSTANT]);
            sw.emit(OP_FUNCTION, &[void_t, fn_id, 0, fn_t]);
            sw.emit(OP_LABEL, &[entry_lbl]);
            sw.emit(OP_VARIABLE, &[ptr_fn_rq_t, rq_var, SC_FUNCTION]);
            sw.emit(OP_LOAD, &[as_t, accel, as_var]);
            sw.emit(
                OP_RAY_QUERY_INITIALIZE_KHR,
                &[rq_var, accel, c0_u32, c_mask, c_orig, c0_f32, c_dir, c1_f32],
            );
            sw.emit(OP_RAY_QUERY_PROCEED_KHR, &[bool_t, proceeded, rq_var]);
            sw.emit(OP_RETURN, &[]);
            sw.emit(OP_FUNCTION_END, &[]);
            sw.finish_with_header()
        };
        let report = validate_spirv(&valid_rq).expect("valid ray-query SPIR-V passes");
        assert!(report.uses_ray_query);

        // Missing OpCapability RayQueryKHR.
        let missing_cap = build_minimal_compute_spv(
            &[],
            &["SPV_KHR_ray_query"],
            true,
            true,
            |sw, bool_t, _, _, _| {
                let proceeded = sw.alloc_id();
                let rq_var = sw.alloc_id();
                sw.emit(OP_RAY_QUERY_PROCEED_KHR, &[bool_t, proceeded, rq_var]);
            },
        );
        assert!(validate_spirv(&missing_cap).is_err());

        // Missing SPV_KHR_ray_query extension.
        let missing_ext = build_minimal_compute_spv(
            &[CAP_RAY_QUERY_KHR],
            &[],
            true,
            true,
            |sw, bool_t, _, _, _| {
                let proceeded = sw.alloc_id();
                let rq_var = sw.alloc_id();
                sw.emit(OP_RAY_QUERY_PROCEED_KHR, &[bool_t, proceeded, rq_var]);
            },
        );
        assert!(validate_spirv(&missing_ext).is_err());

        // OpCapability RayQueryKHR declared without extension (even with no ops).
        let cap_without_ext =
            build_minimal_compute_spv(&[CAP_RAY_QUERY_KHR], &[], false, false, |_, _, _, _, _| {});
        assert!(validate_spirv(&cap_without_ext).is_err());

        // OpExtension SPV_KHR_ray_query declared without capability.
        let ext_without_cap = build_minimal_compute_spv(
            &[],
            &["SPV_KHR_ray_query"],
            false,
            false,
            |_, _, _, _, _| {},
        );
        assert!(validate_spirv(&ext_without_cap).is_err());

        // Missing OpTypeRayQueryKHR for runtime RayQuery op.
        let missing_rq_type = build_minimal_compute_spv(
            &[CAP_RAY_QUERY_KHR],
            &["SPV_KHR_ray_query"],
            false,
            true,
            |sw, bool_t, _, _, _| {
                let proceeded = sw.alloc_id();
                let rq_var = sw.alloc_id();
                sw.emit(OP_RAY_QUERY_PROCEED_KHR, &[bool_t, proceeded, rq_var]);
            },
        );
        assert!(validate_spirv(&missing_rq_type)
            .unwrap_err()
            .message()
            .contains("OpTypeRayQueryKHR"));

        // Missing OpTypeAccelerationStructureKHR for OpRayQueryInitializeKHR.
        let missing_as_type = build_minimal_compute_spv(
            &[CAP_RAY_QUERY_KHR],
            &["SPV_KHR_ray_query"],
            true,
            false,
            |sw, _, u32_t, _, _| {
                sw.emit(
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[u32_t, u32_t, u32_t, u32_t, u32_t, u32_t, u32_t, u32_t],
                );
            },
        );
        assert!(validate_spirv(&missing_as_type)
            .unwrap_err()
            .message()
            .contains("OpTypeAccelerationStructureKHR"));

        // Truncated OpRayQueryInitializeKHR operand count.
        let bad_init_arity = build_minimal_compute_spv(
            &[CAP_RAY_QUERY_KHR],
            &["SPV_KHR_ray_query"],
            true,
            true,
            |sw, _, u32_t, _, _| {
                sw.emit(OP_RAY_QUERY_INITIALIZE_KHR, &[u32_t, u32_t, u32_t]);
            },
        );
        assert!(validate_spirv(&bad_init_arity).is_err());

        // SPIR-V 1.3 module using RayQueryKHR is rejected cleanly (requires >= 1.4).
        let mut old_ver = valid_rq.clone();
        old_ver[1] = 0x0001_0300;
        assert!(validate_spirv(&old_ver).is_err());
    }

    #[test]
    fn validate_spirv_enforces_subgroup_capability_consistency() {
        let build_sg = |caps: &[u32],
                        emit_body: fn(&mut SpirvWriter, u32, u32, u32, u32, u32, u32)|
         -> Vec<u32> {
            let mut sw = SpirvWriter::new();
            sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
            for &c in caps {
                sw.emit(OP_CAPABILITY, &[c]);
            }
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let fn_id = sw.alloc_id();
            sw.emit(OP_ENTRY_POINT, &{
                let mut ops = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
                ops.extend(encode_spirv_string("main"));
                ops
            });
            sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 32, 1, 1]);
            let void_t = sw.alloc_id();
            let bool_t = sw.alloc_id();
            let u32_t = sw.alloc_id();
            let u32x4_t = sw.alloc_id();
            let fn_t = sw.alloc_id();
            let entry_lbl = sw.alloc_id();
            let scope = sw.alloc_id();
            let b_val = sw.alloc_id();
            let u_val = sw.alloc_id();
            sw.emit(OP_TYPE_VOID, &[void_t]);
            sw.emit(OP_TYPE_BOOL, &[bool_t]);
            sw.emit(OP_TYPE_INT, &[u32_t, 32, 0]);
            sw.emit(OP_TYPE_VECTOR, &[u32x4_t, u32_t, 4]);
            sw.emit(OP_CONSTANT, &[u32_t, scope, 3]);
            sw.emit(OP_CONSTANT_TRUE, &[bool_t, b_val]);
            sw.emit(OP_CONSTANT, &[u32_t, u_val, 1]);
            sw.emit(OP_TYPE_FUNCTION, &[fn_t, void_t]);
            sw.emit(OP_FUNCTION, &[void_t, fn_id, 0, fn_t]);
            sw.emit(OP_LABEL, &[entry_lbl]);
            emit_body(&mut sw, bool_t, u32_t, u32x4_t, scope, b_val, u_val);
            sw.emit(OP_RETURN, &[]);
            sw.emit(OP_FUNCTION_END, &[]);
            sw.finish_with_header()
        };

        // Valid subgroup module containing Ballot + Arithmetic + Quad + Vote + Shuffle.
        let valid_sg = build_sg(
            &[
                CAP_GROUP_NON_UNIFORM,
                CAP_GROUP_NON_UNIFORM_VOTE,
                CAP_GROUP_NON_UNIFORM_ARITHMETIC,
                CAP_GROUP_NON_UNIFORM_BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
                CAP_GROUP_NON_UNIFORM_QUAD,
            ],
            |sw, bool_t, u32_t, u32x4_t, scope, b_val, u_val| {
                let ballot_res = sw.alloc_id();
                let add_res = sw.alloc_id();
                let quad_res = sw.alloc_id();
                let all_res = sw.alloc_id();
                let shuf_res = sw.alloc_id();
                sw.emit(
                    OP_GROUP_NON_UNIFORM_BALLOT,
                    &[u32x4_t, ballot_res, scope, b_val],
                );
                sw.emit(
                    OP_GROUP_NON_UNIFORM_I_ADD,
                    &[u32_t, add_res, scope, 0, u_val],
                );
                sw.emit(
                    OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                    &[u32_t, quad_res, scope, u_val, u_val],
                );
                sw.emit(OP_GROUP_NON_UNIFORM_ALL, &[bool_t, all_res, scope, b_val]);
                sw.emit(
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[u32_t, shuf_res, scope, u_val, u_val],
                );
            },
        );
        let report = validate_spirv(&valid_sg).expect("valid subgroup SPIR-V passes");
        assert!(report.uses_subgroup_ops);

        // Missing base GroupNonUniform capability.
        let missing_base = build_sg(
            &[CAP_GROUP_NON_UNIFORM_BALLOT],
            |sw, _, _, u32x4_t, scope, b_val, _| {
                let res = sw.alloc_id();
                sw.emit(OP_GROUP_NON_UNIFORM_BALLOT, &[u32x4_t, res, scope, b_val]);
            },
        );
        assert!(validate_spirv(&missing_base)
            .unwrap_err()
            .message()
            .contains("GroupNonUniform"));

        // Missing GroupNonUniformBallot.
        let missing_ballot = build_sg(
            &[CAP_GROUP_NON_UNIFORM],
            |sw, _, _, u32x4_t, scope, b_val, _| {
                let res = sw.alloc_id();
                sw.emit(OP_GROUP_NON_UNIFORM_BALLOT, &[u32x4_t, res, scope, b_val]);
            },
        );
        assert!(validate_spirv(&missing_ballot)
            .unwrap_err()
            .message()
            .contains("GroupNonUniformBallot"));

        // Missing GroupNonUniformArithmetic.
        let missing_arith = build_sg(
            &[CAP_GROUP_NON_UNIFORM],
            |sw, _, u32_t, _, scope, _, u_val| {
                let res = sw.alloc_id();
                sw.emit(OP_GROUP_NON_UNIFORM_I_ADD, &[u32_t, res, scope, 0, u_val]);
            },
        );
        assert!(validate_spirv(&missing_arith)
            .unwrap_err()
            .message()
            .contains("GroupNonUniformArithmetic"));

        // Missing GroupNonUniformQuad.
        let missing_quad = build_sg(
            &[CAP_GROUP_NON_UNIFORM],
            |sw, _, u32_t, _, scope, _, u_val| {
                let res = sw.alloc_id();
                sw.emit(
                    OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                    &[u32_t, res, scope, u_val, u_val],
                );
            },
        );
        assert!(validate_spirv(&missing_quad)
            .unwrap_err()
            .message()
            .contains("GroupNonUniformQuad"));

        // Missing GroupNonUniformVote.
        let missing_vote = build_sg(
            &[CAP_GROUP_NON_UNIFORM],
            |sw, bool_t, _, _, scope, b_val, _| {
                let res = sw.alloc_id();
                sw.emit(OP_GROUP_NON_UNIFORM_ALL, &[bool_t, res, scope, b_val]);
            },
        );
        assert!(validate_spirv(&missing_vote)
            .unwrap_err()
            .message()
            .contains("GroupNonUniformVote"));

        // Missing GroupNonUniformShuffle.
        let missing_shuffle = build_sg(
            &[CAP_GROUP_NON_UNIFORM],
            |sw, _, u32_t, _, scope, _, u_val| {
                let res = sw.alloc_id();
                sw.emit(
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[u32_t, res, scope, u_val, u_val],
                );
            },
        );
        assert!(validate_spirv(&missing_shuffle)
            .unwrap_err()
            .message()
            .contains("GroupNonUniformShuffle"));

        // SPIR-V 1.2 module using GroupNonUniform ops is rejected cleanly (requires >= 1.3).
        let mut old_sg_ver = valid_sg.clone();
        old_sg_ver[1] = 0x0001_0200;
        assert!(validate_spirv(&old_sg_ver).is_err());
    }

    #[test]
    fn entry271_validate_spirv_all_equal_and_ray_query_extended_ops() {
        let missing_vote_eq = {
            let mut sw = SpirvWriter::new();
            sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
            sw.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let fn_id = sw.alloc_id();
            sw.emit(OP_ENTRY_POINT, &{
                let mut ops = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
                ops.extend(encode_spirv_string("main"));
                ops
            });
            sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 32, 1, 1]);
            let void_t = sw.alloc_id();
            let bool_t = sw.alloc_id();
            let u32_t = sw.alloc_id();
            let fn_t = sw.alloc_id();
            let entry_lbl = sw.alloc_id();
            let scope = sw.alloc_id();
            let b_val = sw.alloc_id();
            let res = sw.alloc_id();
            sw.emit(OP_TYPE_VOID, &[void_t]);
            sw.emit(OP_TYPE_BOOL, &[bool_t]);
            sw.emit(OP_TYPE_INT, &[u32_t, 32, 0]);
            sw.emit(OP_CONSTANT, &[u32_t, scope, 3]);
            sw.emit(OP_CONSTANT_TRUE, &[bool_t, b_val]);
            sw.emit(OP_TYPE_FUNCTION, &[fn_t, void_t]);
            sw.emit(OP_FUNCTION, &[void_t, fn_id, 0, fn_t]);
            sw.emit(OP_LABEL, &[entry_lbl]);
            sw.emit(OP_GROUP_NON_UNIFORM_ALL_EQUAL, &[bool_t, res, scope, b_val]);
            sw.emit(OP_RETURN, &[]);
            sw.emit(OP_FUNCTION_END, &[]);
            sw.finish_with_header()
        };
        assert!(validate_spirv(&missing_vote_eq)
            .unwrap_err()
            .message()
            .contains("GroupNonUniformVote"));

        let trunc_rq_mat = build_minimal_compute_spv(
            &[CAP_RAY_QUERY_KHR],
            &["SPV_KHR_ray_query"],
            true,
            false,
            |sw, _, u32_t, rq_var, _| {
                let res = sw.alloc_id();
                sw.emit(
                    OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
                    &[u32_t, res, rq_var],
                );
            },
        );
        assert!(validate_spirv(&trunc_rq_mat)
            .unwrap_err()
            .message()
            .contains("4 operands"));
    }

    #[test]
    fn entry272_validate_spirv_mesh_shader_ext_checks() {
        let build_mesh_spv = |version: u32,
                              caps: &[u32],
                              exts: &[&str],
                              exec_model: u32,
                              exec_modes: &[(u32, &[u32])],
                              body_fn: &dyn Fn(&mut SpirvWriter, u32, u32)|
         -> Vec<u32> {
            let mut sw = SpirvWriter::new();
            for &c in caps {
                sw.emit(OP_CAPABILITY, &[c]);
            }
            for &e in exts {
                let ops = encode_spirv_string(e);
                sw.emit(OP_EXTENSION, &ops);
            }
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let main_id = sw.alloc_id();
            let mut ep_ops = vec![exec_model, main_id];
            ep_ops.extend_from_slice(&encode_spirv_string("main"));
            sw.emit(OP_ENTRY_POINT, &ep_ops);
            for &(mode, extra) in exec_modes {
                let mut mops = vec![main_id, mode];
                mops.extend_from_slice(extra);
                sw.emit(OP_EXECUTION_MODE, &mops);
            }
            let t_void = sw.alloc_id();
            let t_fn = sw.alloc_id();
            let t_u32 = sw.alloc_id();
            let c1 = sw.alloc_id();
            let lbl = sw.alloc_id();
            sw.emit(OP_TYPE_VOID, &[t_void]);
            sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            sw.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
            sw.emit(OP_CONSTANT, &[t_u32, c1, 1]);
            sw.emit(OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
            sw.emit(OP_LABEL, &[lbl]);
            body_fn(&mut sw, t_u32, c1);
            sw.emit(OP_FUNCTION_END, &[]);
            let mut words = sw.finish_with_header();
            words[1] = version;
            words
        };

        // Valid TaskEXT module with OpEmitMeshTasksEXT (3 args).
        let valid_task = build_mesh_spv(
            0x0001_0500,
            &[CAP_SHADER, CAP_MESH_SHADING_EXT],
            &["SPV_EXT_mesh_shader"],
            EXEC_MODEL_TASK_EXT,
            &[(EXEC_MODE_LOCAL_SIZE, &[32, 1, 1])],
            &|sw, _, c1| {
                sw.emit(OP_EMIT_MESH_TASKS_EXT, &[c1, c1, c1]);
            },
        );
        let rep_task = validate_spirv(&valid_task).expect("valid TaskEXT validates");
        assert_eq!(rep_task.execution_model, EXEC_MODEL_TASK_EXT);

        // Valid MeshEXT modules for triangles, lines, and points.
        for topo in [
            EXEC_MODE_OUTPUT_TRIANGLES_EXT,
            EXEC_MODE_OUTPUT_LINES_EXT,
            EXEC_MODE_OUTPUT_POINTS,
        ] {
            let valid_mesh = build_mesh_spv(
                0x0001_0500,
                &[CAP_SHADER, CAP_MESH_SHADING_EXT],
                &["SPV_EXT_mesh_shader"],
                EXEC_MODEL_MESH_EXT,
                &[
                    (EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]),
                    (EXEC_MODE_OUTPUT_VERTICES, &[64]),
                    (EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[32]),
                    (topo, &[]),
                ],
                &|sw, _, c1| {
                    sw.emit(OP_SET_MESH_OUTPUTS_EXT, &[c1, c1]);
                    sw.emit(OP_RETURN, &[]);
                },
            );
            let rep = validate_spirv(&valid_mesh).expect("valid MeshEXT validates");
            assert_eq!(rep.execution_model, EXEC_MODEL_MESH_EXT);
        }

        // Reject MeshEXT missing output topology mode.
        let missing_topo = build_mesh_spv(
            0x0001_0500,
            &[CAP_SHADER, CAP_MESH_SHADING_EXT],
            &["SPV_EXT_mesh_shader"],
            EXEC_MODEL_MESH_EXT,
            &[
                (EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]),
                (EXEC_MODE_OUTPUT_VERTICES, &[64]),
                (EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[32]),
            ],
            &|sw, _, c1| {
                sw.emit(OP_SET_MESH_OUTPUTS_EXT, &[c1, c1]);
                sw.emit(OP_RETURN, &[]);
            },
        );
        assert!(validate_spirv(&missing_topo)
            .unwrap_err()
            .message()
            .contains("OutputTrianglesEXT"));

        // Reject OpEmitMeshTasksEXT inside MeshEXT.
        let emit_in_mesh = build_mesh_spv(
            0x0001_0500,
            &[CAP_SHADER, CAP_MESH_SHADING_EXT],
            &["SPV_EXT_mesh_shader"],
            EXEC_MODEL_MESH_EXT,
            &[
                (EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]),
                (EXEC_MODE_OUTPUT_VERTICES, &[64]),
                (EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[32]),
                (EXEC_MODE_OUTPUT_TRIANGLES_EXT, &[]),
            ],
            &|sw, _, c1| {
                sw.emit(OP_EMIT_MESH_TASKS_EXT, &[c1, c1, c1]);
            },
        );
        assert!(validate_spirv(&emit_in_mesh)
            .unwrap_err()
            .message()
            .contains("OpEmitMeshTasksEXT"));

        // Reject OpSetMeshOutputsEXT inside TaskEXT.
        let set_in_task = build_mesh_spv(
            0x0001_0500,
            &[CAP_SHADER, CAP_MESH_SHADING_EXT],
            &["SPV_EXT_mesh_shader"],
            EXEC_MODEL_TASK_EXT,
            &[(EXEC_MODE_LOCAL_SIZE, &[32, 1, 1])],
            &|sw, _, c1| {
                sw.emit(OP_SET_MESH_OUTPUTS_EXT, &[c1, c1]);
                sw.emit(OP_EMIT_MESH_TASKS_EXT, &[c1, c1, c1]);
            },
        );
        assert!(validate_spirv(&set_in_task)
            .unwrap_err()
            .message()
            .contains("OpSetMeshOutputsEXT"));

        // Reject wrong arity on OpSetMeshOutputsEXT and OpEmitMeshTasksEXT.
        let bad_set_arity = build_mesh_spv(
            0x0001_0500,
            &[CAP_SHADER, CAP_MESH_SHADING_EXT],
            &["SPV_EXT_mesh_shader"],
            EXEC_MODEL_MESH_EXT,
            &[
                (EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]),
                (EXEC_MODE_OUTPUT_VERTICES, &[64]),
                (EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[32]),
                (EXEC_MODE_OUTPUT_TRIANGLES_EXT, &[]),
            ],
            &|sw, _, c1| {
                sw.emit(OP_SET_MESH_OUTPUTS_EXT, &[c1]);
                sw.emit(OP_RETURN, &[]);
            },
        );
        assert!(validate_spirv(&bad_set_arity)
            .unwrap_err()
            .message()
            .contains("2 operands"));

        let bad_emit_arity = build_mesh_spv(
            0x0001_0500,
            &[CAP_SHADER, CAP_MESH_SHADING_EXT],
            &["SPV_EXT_mesh_shader"],
            EXEC_MODEL_TASK_EXT,
            &[(EXEC_MODE_LOCAL_SIZE, &[32, 1, 1])],
            &|sw, _, c1| {
                sw.emit(OP_EMIT_MESH_TASKS_EXT, &[c1, c1]);
            },
        );
        assert!(validate_spirv(&bad_emit_arity)
            .unwrap_err()
            .message()
            .contains("3 or 4 operands"));

        // Reject zero OutputVertices or OutputPrimitivesEXT count.
        let zero_verts = build_mesh_spv(
            0x0001_0500,
            &[CAP_SHADER, CAP_MESH_SHADING_EXT],
            &["SPV_EXT_mesh_shader"],
            EXEC_MODEL_MESH_EXT,
            &[
                (EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]),
                (EXEC_MODE_OUTPUT_VERTICES, &[0]),
                (EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[32]),
                (EXEC_MODE_OUTPUT_TRIANGLES_EXT, &[]),
            ],
            &|sw, _, c1| {
                sw.emit(OP_SET_MESH_OUTPUTS_EXT, &[c1, c1]);
                sw.emit(OP_RETURN, &[]);
            },
        );
        assert!(validate_spirv(&zero_verts)
            .unwrap_err()
            .message()
            .contains("OutputVertices"));

        // Reject SPIR-V 1.3 for SPV_EXT_mesh_shader (requires >= 1.4).
        let old_ver = build_mesh_spv(
            0x0001_0300,
            &[CAP_SHADER, CAP_MESH_SHADING_EXT],
            &["SPV_EXT_mesh_shader"],
            EXEC_MODEL_TASK_EXT,
            &[(EXEC_MODE_LOCAL_SIZE, &[32, 1, 1])],
            &|sw, _, c1| {
                sw.emit(OP_EMIT_MESH_TASKS_EXT, &[c1, c1, c1]);
            },
        );
        assert!(validate_spirv(&old_ver)
            .unwrap_err()
            .message()
            .contains("SPIR-V 1.4"));
    }

    #[test]
    fn validate_spirv_enforces_tessellation_capability_and_execution_modes() {
        let build_tess = |caps: &[u32],
                          exec_model: u32,
                          exec_modes: &[(u32, &[u32])],
                          decorate_tess_coord: bool| {
            let mut sw = SpirvWriter::new();
            for &c in caps {
                sw.emit(OP_CAPABILITY, &[c]);
            }
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let fn_id = sw.alloc_id();
            let t_void = sw.alloc_id();
            let t_fn = sw.alloc_id();
            let t_f32 = sw.alloc_id();
            let t_v3 = sw.alloc_id();
            let ptr_in_v3 = sw.alloc_id();
            let var_tc = sw.alloc_id();
            let entry_lbl = sw.alloc_id();
            let mut ep = vec![exec_model, fn_id];
            ep.extend_from_slice(&encode_spirv_string("main"));
            if decorate_tess_coord {
                ep.push(var_tc);
            }
            sw.emit(OP_ENTRY_POINT, &ep);
            for &(mode, args) in exec_modes {
                let mut mops = vec![fn_id, mode];
                mops.extend_from_slice(args);
                sw.emit(OP_EXECUTION_MODE, &mops);
            }
            if decorate_tess_coord {
                sw.emit(OP_DECORATE, &[var_tc, DEC_BUILTIN, BUILTIN_TESS_COORD]);
            }
            sw.emit(OP_TYPE_VOID, &[t_void]);
            sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            sw.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
            sw.emit(OP_TYPE_VECTOR, &[t_v3, t_f32, 3]);
            sw.emit(OP_TYPE_POINTER, &[ptr_in_v3, SC_INPUT, t_v3]);
            if decorate_tess_coord {
                sw.emit(OP_VARIABLE, &[ptr_in_v3, var_tc, SC_INPUT]);
            }
            sw.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
            sw.emit(OP_LABEL, &[entry_lbl]);
            sw.emit(OP_RETURN, &[]);
            sw.emit(OP_FUNCTION_END, &[]);
            let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, sw.next_id, 0];
            out.extend_from_slice(&sw.words);
            out
        };

        // Valid TCS & TES pass.
        let tcs_ok = build_tess(
            &[CAP_SHADER, CAP_TESSELLATION],
            EXEC_MODEL_TESSELLATION_CONTROL,
            &[(EXEC_MODE_OUTPUT_VERTICES, &[3])],
            false,
        );
        assert_eq!(
            validate_spirv(&tcs_ok).expect("valid TCS").execution_model,
            EXEC_MODEL_TESSELLATION_CONTROL
        );
        let tes_ok = build_tess(
            &[CAP_SHADER, CAP_TESSELLATION],
            EXEC_MODEL_TESSELLATION_EVALUATION,
            &[
                (EXEC_MODE_QUADS, &[]),
                (EXEC_MODE_SPACING_FRACTIONAL_EVEN, &[]),
                (EXEC_MODE_VERTEX_ORDER_CCW, &[]),
            ],
            true,
        );
        assert_eq!(
            validate_spirv(&tes_ok).expect("valid TES").execution_model,
            EXEC_MODEL_TESSELLATION_EVALUATION
        );

        // Missing OpCapability Tessellation fails.
        let tcs_no_cap = build_tess(
            &[CAP_SHADER],
            EXEC_MODEL_TESSELLATION_CONTROL,
            &[(EXEC_MODE_OUTPUT_VERTICES, &[3])],
            false,
        );
        assert!(validate_spirv(&tcs_no_cap)
            .unwrap_err()
            .message()
            .contains("Tessellation"));

        // TCS missing OutputVertices or > 32 fails.
        let tcs_no_ov = build_tess(
            &[CAP_SHADER, CAP_TESSELLATION],
            EXEC_MODEL_TESSELLATION_CONTROL,
            &[],
            false,
        );
        assert!(validate_spirv(&tcs_no_ov)
            .unwrap_err()
            .message()
            .contains("OutputVertices"));
        let tcs_ov_33 = build_tess(
            &[CAP_SHADER, CAP_TESSELLATION],
            EXEC_MODEL_TESSELLATION_CONTROL,
            &[(EXEC_MODE_OUTPUT_VERTICES, &[33])],
            false,
        );
        assert!(validate_spirv(&tcs_ov_33)
            .unwrap_err()
            .message()
            .contains("1..=32"));

        // TES missing domain mode fails.
        let tes_no_dom = build_tess(
            &[CAP_SHADER, CAP_TESSELLATION],
            EXEC_MODEL_TESSELLATION_EVALUATION,
            &[(EXEC_MODE_SPACING_EQUAL, &[])],
            false,
        );
        assert!(validate_spirv(&tes_no_dom)
            .unwrap_err()
            .message()
            .contains("Triangles, Quads, or Isolines"));

        // TessCoord built-in on non-tessellation stage without capability fails.
        let vs_tc_no_cap = build_tess(&[CAP_SHADER], EXEC_MODEL_VERTEX, &[], true);
        assert!(validate_spirv(&vs_tc_no_cap)
            .unwrap_err()
            .message()
            .contains("Tessellation"));
    }

    #[test]
    fn validate_spirv_rejects_mismatched_output_opstore_and_missing_geometry_streams_cap() {
        // 1. Whole-array Output variable receiving a vec4 OpStore must be rejected (Entry #292 bug class).
        let mut sw = SpirvWriter::new();
        sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
        sw.emit(OP_CAPABILITY, &[CAP_TESSELLATION]);
        sw.emit(OP_MEMORY_MODEL, &[0, 1]);
        let fn_id = sw.alloc_id();
        let t_void = sw.alloc_id();
        let t_fn = sw.alloc_id();
        let t_u32 = sw.alloc_id();
        let t_f32 = sw.alloc_id();
        let t_v4 = sw.alloc_id();
        let c4 = sw.alloc_id();
        let t_arr4 = sw.alloc_id();
        let ptr_out_arr4 = sw.alloc_id();
        let ptr_out_v4 = sw.alloc_id();
        let var_out = sw.alloc_id();
        let val_v4 = sw.alloc_id();
        let c0 = sw.alloc_id();
        let entry_lbl = sw.alloc_id();
        let mut ep = vec![EXEC_MODEL_TESSELLATION_CONTROL, fn_id];
        ep.extend_from_slice(&encode_spirv_string("main"));
        ep.push(var_out);
        sw.emit(OP_ENTRY_POINT, &ep);
        sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_OUTPUT_VERTICES, 4]);
        sw.emit(OP_DECORATE, &[var_out, DEC_LOCATION, 0]);
        sw.emit(OP_TYPE_VOID, &[t_void]);
        sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        sw.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
        sw.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
        sw.emit(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
        sw.emit(OP_CONSTANT, &[t_u32, c4, 4]);
        sw.emit(OP_CONSTANT, &[t_u32, c0, 0]);
        sw.emit(OP_TYPE_ARRAY, &[t_arr4, t_v4, c4]);
        sw.emit(OP_TYPE_POINTER, &[ptr_out_arr4, SC_OUTPUT, t_arr4]);
        sw.emit(OP_TYPE_POINTER, &[ptr_out_v4, SC_OUTPUT, t_v4]);
        sw.emit(OP_VARIABLE, &[ptr_out_arr4, var_out, SC_OUTPUT]);
        sw.emit(OP_CONSTANT_NULL, &[t_v4, val_v4]);
        sw.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        sw.emit(OP_LABEL, &[entry_lbl]);
        sw.emit(OP_STORE, &[var_out, val_v4]);
        sw.emit(OP_RETURN, &[]);
        sw.emit(OP_FUNCTION_END, &[]);
        let finish = |sw: SpirvWriter| {
            let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, sw.next_id, 0];
            out.extend_from_slice(&sw.words);
            out
        };
        let err = validate_spirv(&finish(sw))
            .unwrap_err()
            .message()
            .to_string();
        assert!(
            err.contains("OpStore type mismatch") && err.contains("Output variable"),
            "unexpected error: {err}"
        );

        // 2. Indexed OpAccessChain store into the same arrayed Output must pass.
        let mut sw_ok = SpirvWriter::new();
        sw_ok.emit(OP_CAPABILITY, &[CAP_SHADER]);
        sw_ok.emit(OP_CAPABILITY, &[CAP_TESSELLATION]);
        sw_ok.emit(OP_MEMORY_MODEL, &[0, 1]);
        let fn_id = sw_ok.alloc_id();
        let t_void = sw_ok.alloc_id();
        let t_fn = sw_ok.alloc_id();
        let t_u32 = sw_ok.alloc_id();
        let t_f32 = sw_ok.alloc_id();
        let t_v4 = sw_ok.alloc_id();
        let c4 = sw_ok.alloc_id();
        let c0 = sw_ok.alloc_id();
        let t_arr4 = sw_ok.alloc_id();
        let ptr_out_arr4 = sw_ok.alloc_id();
        let ptr_out_v4 = sw_ok.alloc_id();
        let var_out = sw_ok.alloc_id();
        let val_v4 = sw_ok.alloc_id();
        let elem_ptr = sw_ok.alloc_id();
        let entry_lbl = sw_ok.alloc_id();
        let mut ep = vec![EXEC_MODEL_TESSELLATION_CONTROL, fn_id];
        ep.extend_from_slice(&encode_spirv_string("main"));
        ep.push(var_out);
        sw_ok.emit(OP_ENTRY_POINT, &ep);
        sw_ok.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_OUTPUT_VERTICES, 4]);
        sw_ok.emit(OP_DECORATE, &[var_out, DEC_LOCATION, 0]);
        sw_ok.emit(OP_TYPE_VOID, &[t_void]);
        sw_ok.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        sw_ok.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
        sw_ok.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
        sw_ok.emit(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
        sw_ok.emit(OP_CONSTANT, &[t_u32, c4, 4]);
        sw_ok.emit(OP_CONSTANT, &[t_u32, c0, 0]);
        sw_ok.emit(OP_TYPE_ARRAY, &[t_arr4, t_v4, c4]);
        sw_ok.emit(OP_TYPE_POINTER, &[ptr_out_arr4, SC_OUTPUT, t_arr4]);
        sw_ok.emit(OP_TYPE_POINTER, &[ptr_out_v4, SC_OUTPUT, t_v4]);
        sw_ok.emit(OP_VARIABLE, &[ptr_out_arr4, var_out, SC_OUTPUT]);
        sw_ok.emit(OP_CONSTANT_NULL, &[t_v4, val_v4]);
        sw_ok.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        sw_ok.emit(OP_LABEL, &[entry_lbl]);
        sw_ok.emit(OP_ACCESS_CHAIN, &[ptr_out_v4, elem_ptr, var_out, c0]);
        sw_ok.emit(OP_STORE, &[elem_ptr, val_v4]);
        sw_ok.emit(OP_RETURN, &[]);
        sw_ok.emit(OP_FUNCTION_END, &[]);
        validate_spirv(&finish(sw_ok)).expect("indexed Output OpStore must pass");

        // 3. OpEmitStreamVertex without OpCapability GeometryStreams must be rejected.
        let mut sw_gs = SpirvWriter::new();
        sw_gs.emit(OP_CAPABILITY, &[CAP_SHADER]);
        sw_gs.emit(OP_CAPABILITY, &[CAP_GEOMETRY]);
        sw_gs.emit(OP_MEMORY_MODEL, &[0, 1]);
        let fn_id = sw_gs.alloc_id();
        let t_void = sw_gs.alloc_id();
        let t_fn = sw_gs.alloc_id();
        let t_u32 = sw_gs.alloc_id();
        let c0 = sw_gs.alloc_id();
        let entry_lbl = sw_gs.alloc_id();
        let mut ep = vec![EXEC_MODEL_GEOMETRY, fn_id];
        ep.extend_from_slice(&encode_spirv_string("main"));
        sw_gs.emit(OP_ENTRY_POINT, &ep);
        sw_gs.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_OUTPUT_VERTICES, 4]);
        sw_gs.emit(OP_TYPE_VOID, &[t_void]);
        sw_gs.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        sw_gs.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
        sw_gs.emit(OP_CONSTANT, &[t_u32, c0, 0]);
        sw_gs.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        sw_gs.emit(OP_LABEL, &[entry_lbl]);
        sw_gs.emit(OP_EMIT_STREAM_VERTEX, &[c0]);
        sw_gs.emit(OP_RETURN, &[]);
        sw_gs.emit(OP_FUNCTION_END, &[]);
        let gs_err = validate_spirv(&finish(sw_gs))
            .unwrap_err()
            .message()
            .to_string();
        assert!(
            gs_err.contains("GeometryStreams"),
            "unexpected error: {gs_err}"
        );
    }

    #[test]
    fn entry296_validate_spirv_enforces_16bit_caps_converts_and_bitcast_widths() {
        let build_16bit = |emit_f16_cap: bool,
                           emit_i16_cap: bool,
                           emit_ssbo_cap: bool,
                           emit_ubo_cap: bool,
                           use_ubo: bool,
                           bad_op: &str|
         -> Vec<u32> {
            let mut sw = SpirvWriter::new();
            sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
            if emit_f16_cap {
                sw.emit(OP_CAPABILITY, &[CAP_FLOAT16]);
            }
            if emit_i16_cap {
                sw.emit(OP_CAPABILITY, &[CAP_INT16]);
            }
            if emit_ssbo_cap {
                sw.emit(OP_CAPABILITY, &[CAP_STORAGE_BUFFER_16BIT_ACCESS]);
            }
            if emit_ubo_cap {
                sw.emit(
                    OP_CAPABILITY,
                    &[CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS],
                );
            }
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let t_void = sw.alloc_id();
            let t_fn = sw.alloc_id();
            let t_f16 = sw.alloc_id();
            let t_f32 = sw.alloc_id();
            let t_i16 = sw.alloc_id();
            let t_u16 = sw.alloc_id();
            let t_i32 = sw.alloc_id();
            let t_arr = sw.alloc_id();
            let t_struct = sw.alloc_id();
            let sc = if use_ubo {
                SC_UNIFORM
            } else {
                SC_STORAGE_BUFFER
            };
            let t_ptr_buf = sw.alloc_id();
            let v_buf = sw.alloc_id();
            let fn_id = sw.alloc_id();
            let entry_lbl = sw.alloc_id();
            let c_f16 = sw.alloc_id();
            let c_f32 = sw.alloc_id();
            let c_i16 = sw.alloc_id();
            let r_f32 = sw.alloc_id();
            let r_i32 = sw.alloc_id();
            let r_u16 = sw.alloc_id();
            let r_bad = sw.alloc_id();

            let mut ep = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
            ep.extend_from_slice(&encode_spirv_string("main"));
            ep.push(v_buf);
            sw.emit(OP_ENTRY_POINT, &ep);
            sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
            sw.emit(OP_DECORATE, &[t_arr, DEC_ARRAY_STRIDE, 2]);
            sw.emit(OP_DECORATE, &[t_struct, DEC_BLOCK]);
            sw.emit(OP_MEMBER_DECORATE, &[t_struct, 0, DEC_OFFSET, 0]);
            sw.emit(OP_DECORATE, &[v_buf, DEC_DESCRIPTOR_SET, 0]);
            sw.emit(OP_DECORATE, &[v_buf, DEC_BINDING, 0]);

            sw.emit(OP_TYPE_VOID, &[t_void]);
            sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            sw.emit(OP_TYPE_FLOAT, &[t_f16, 16]);
            sw.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
            sw.emit(OP_TYPE_INT, &[t_i16, 16, 1]);
            sw.emit(OP_TYPE_INT, &[t_u16, 16, 0]);
            sw.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
            sw.emit(OP_TYPE_RUNTIME_ARRAY, &[t_arr, t_f16]);
            sw.emit(OP_TYPE_STRUCT, &[t_struct, t_arr]);
            sw.emit(OP_TYPE_POINTER, &[t_ptr_buf, sc, t_struct]);
            sw.emit(OP_VARIABLE, &[t_ptr_buf, v_buf, sc]);
            sw.emit(OP_CONSTANT, &[t_f16, c_f16, 0x3C00]);
            sw.emit(OP_CONSTANT, &[t_f32, c_f32, 1.0f32.to_bits()]);
            sw.emit(OP_CONSTANT, &[t_i16, c_i16, 7]);

            sw.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
            sw.emit(OP_LABEL, &[entry_lbl]);
            sw.emit(OP_F_CONVERT, &[t_f32, r_f32, c_f16]);
            sw.emit(OP_S_CONVERT, &[t_i32, r_i32, c_i16]);
            sw.emit(OP_BITCAST, &[t_u16, r_u16, c_f16]);
            match bad_op {
                "bad_bitcast_width" => sw.emit(OP_BITCAST, &[t_f32, r_bad, c_f16]),
                "bad_fconvert_same_width" => sw.emit(OP_F_CONVERT, &[t_f32, r_bad, c_f32]),
                "bad_sconvert_float" => sw.emit(OP_S_CONVERT, &[t_i16, r_bad, c_f32]),
                _ => {}
            }
            sw.emit(OP_RETURN, &[]);
            sw.emit(OP_FUNCTION_END, &[]);
            let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, sw.next_id, 0];
            out.extend_from_slice(&sw.words);
            out
        };

        validate_spirv(&build_16bit(true, true, true, false, false, ""))
            .expect("valid f16/i16 SSBO shader must pass validator");
        validate_spirv(&build_16bit(true, true, false, true, true, ""))
            .expect("valid f16/i16 UBO shader must pass validator");
        assert!(
            validate_spirv(&build_16bit(false, true, true, false, false, ""))
                .unwrap_err()
                .message()
                .contains("Float16")
        );
        assert!(
            validate_spirv(&build_16bit(true, false, true, false, false, ""))
                .unwrap_err()
                .message()
                .contains("Int16")
        );
        assert!(
            validate_spirv(&build_16bit(true, true, false, false, false, ""))
                .unwrap_err()
                .message()
                .contains("StorageBuffer16BitAccess")
        );
        assert!(
            validate_spirv(&build_16bit(true, true, true, false, true, ""))
                .unwrap_err()
                .message()
                .contains("UniformAndStorageBuffer16BitAccess")
        );
        assert!(validate_spirv(&build_16bit(
            true,
            true,
            true,
            false,
            false,
            "bad_bitcast_width"
        ))
        .unwrap_err()
        .message()
        .contains("bit-width mismatch"));
        assert!(validate_spirv(&build_16bit(
            true,
            true,
            true,
            false,
            false,
            "bad_fconvert_same_width"
        ))
        .unwrap_err()
        .message()
        .contains("distinct float widths"));
        assert!(validate_spirv(&build_16bit(
            true,
            true,
            true,
            false,
            false,
            "bad_sconvert_float"
        ))
        .unwrap_err()
        .message()
        .contains("distinct integer widths"));
    }

    #[test]
    fn entry300_validate_spirv_checks_const_offset_and_subgroup_arity() {
        let build_gather = |mode: &str| -> Vec<u32> {
            let mut sw = SpirvWriter::new();
            sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let t_void = sw.alloc_id();
            let t_fn = sw.alloc_id();
            let t_f32 = sw.alloc_id();
            let t_i32 = sw.alloc_id();
            let t_v2f32 = sw.alloc_id();
            let t_v2i32 = sw.alloc_id();
            let t_v4f32 = sw.alloc_id();
            let t_img = sw.alloc_id();
            let t_smp = sw.alloc_id();
            let t_si = sw.alloc_id();
            let t_ptr_img = sw.alloc_id();
            let t_ptr_smp = sw.alloc_id();
            let v_img = sw.alloc_id();
            let v_smp = sw.alloc_id();
            let c_neg1 = sw.alloc_id();
            let c_2 = sw.alloc_id();
            let c_f = sw.alloc_id();
            let c_off_i = sw.alloc_id();
            let c_off_f = sw.alloc_id();
            let c_uv = sw.alloc_id();
            let fn_id = sw.alloc_id();
            let lbl = sw.alloc_id();
            let img_val = sw.alloc_id();
            let smp_val = sw.alloc_id();
            let si_val = sw.alloc_id();
            let dyn_off = sw.alloc_id();
            let res_val = sw.alloc_id();

            let mut ep = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
            ep.extend_from_slice(&encode_spirv_string("main"));
            sw.emit(OP_ENTRY_POINT, &ep);
            sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
            sw.emit(OP_DECORATE, &[v_img, DEC_DESCRIPTOR_SET, 0]);
            sw.emit(OP_DECORATE, &[v_img, DEC_BINDING, 0]);
            sw.emit(OP_DECORATE, &[v_smp, DEC_DESCRIPTOR_SET, 0]);
            sw.emit(OP_DECORATE, &[v_smp, DEC_BINDING, 1]);

            sw.emit(OP_TYPE_VOID, &[t_void]);
            sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            sw.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
            sw.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
            sw.emit(OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
            sw.emit(OP_TYPE_VECTOR, &[t_v2i32, t_i32, 2]);
            sw.emit(OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
            sw.emit(OP_TYPE_IMAGE, &[t_img, t_f32, 1, 1, 0, 0, 1, 0]);
            sw.emit(OP_TYPE_SAMPLER, &[t_smp]);
            sw.emit(OP_TYPE_SAMPLED_IMAGE, &[t_si, t_img]);
            sw.emit(OP_TYPE_POINTER, &[t_ptr_img, 0, t_img]);
            sw.emit(OP_TYPE_POINTER, &[t_ptr_smp, 0, t_smp]);
            sw.emit(OP_CONSTANT, &[t_i32, c_neg1, (-1i32) as u32]);
            sw.emit(OP_CONSTANT, &[t_i32, c_2, 2]);
            sw.emit(OP_CONSTANT, &[t_f32, c_f, 0.5f32.to_bits()]);
            sw.emit(OP_CONSTANT_COMPOSITE, &[t_v2i32, c_off_i, c_neg1, c_2]);
            sw.emit(OP_CONSTANT_COMPOSITE, &[t_v2f32, c_off_f, c_f, c_f]);
            sw.emit(OP_CONSTANT_COMPOSITE, &[t_v2f32, c_uv, c_f, c_f]);
            sw.emit(OP_VARIABLE, &[t_ptr_img, v_img, 0]);
            sw.emit(OP_VARIABLE, &[t_ptr_smp, v_smp, 0]);
            sw.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
            sw.emit(OP_LABEL, &[lbl]);
            sw.emit(OP_LOAD, &[t_img, img_val, v_img]);
            sw.emit(OP_LOAD, &[t_smp, smp_val, v_smp]);
            sw.emit(OP_SAMPLED_IMAGE, &[t_si, si_val, img_val, smp_val]);
            match mode {
                "ok" => {
                    sw.emit(97, &[t_v4f32, res_val, si_val, c_uv, c_f, 0x8, c_off_i]);
                }
                "non_const" => {
                    sw.emit(OP_COMPOSITE_CONSTRUCT, &[t_v2i32, dyn_off, c_neg1, c_2]);
                    sw.emit(97, &[t_v4f32, res_val, si_val, c_uv, c_f, 0x8, dyn_off]);
                }
                "float_off" => {
                    sw.emit(97, &[t_v4f32, res_val, si_val, c_uv, c_f, 0x8, c_off_f]);
                }
                "truncated" => {
                    sw.emit(97, &[t_v4f32, res_val, si_val, c_uv, c_f, 0x8]);
                }
                _ => unreachable!(),
            }
            sw.emit(OP_RETURN, &[]);
            sw.emit(OP_FUNCTION_END, &[]);
            let mut out = vec![SPIRV_MAGIC, 0x0001_0600, 0, sw.next_id, 0];
            out.extend_from_slice(&sw.words);
            out
        };

        validate_spirv(&build_gather("ok"))
            .expect("valid OpImageDrefGather with ivec2 ConstOffset");
        assert!(validate_spirv(&build_gather("non_const"))
            .unwrap_err()
            .message()
            .contains("must be a constant"));
        assert!(validate_spirv(&build_gather("float_off"))
            .unwrap_err()
            .message()
            .contains("integer scalar or ivec2/ivec3"));
        assert!(validate_spirv(&build_gather("truncated"))
            .unwrap_err()
            .message()
            .contains("missing ConstOffset"));

        // Truncated GroupNonUniformQuadSwap must fail cleanly.
        let mut sw = SpirvWriter::new();
        sw.emit(OP_CAPABILITY, &[CAP_SHADER]);
        sw.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
        sw.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_QUAD]);
        sw.emit(OP_MEMORY_MODEL, &[0, 1]);
        let t_void = sw.alloc_id();
        let t_fn = sw.alloc_id();
        let t_u32 = sw.alloc_id();
        let c_scope = sw.alloc_id();
        let c_v = sw.alloc_id();
        let fn_id = sw.alloc_id();
        let lbl = sw.alloc_id();
        let res = sw.alloc_id();
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
        ep.extend_from_slice(&encode_spirv_string("main"));
        sw.emit(OP_ENTRY_POINT, &ep);
        sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
        sw.emit(OP_TYPE_VOID, &[t_void]);
        sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        sw.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
        sw.emit(OP_CONSTANT, &[t_u32, c_scope, 3]);
        sw.emit(OP_CONSTANT, &[t_u32, c_v, 1]);
        sw.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        sw.emit(OP_LABEL, &[lbl]);
        sw.emit(OP_GROUP_NON_UNIFORM_QUAD_SWAP, &[t_u32, res, c_scope, c_v]);
        sw.emit(OP_RETURN, &[]);
        sw.emit(OP_FUNCTION_END, &[]);
        let mut out = vec![SPIRV_MAGIC, 0x0001_0600, 0, sw.next_id, 0];
        out.extend_from_slice(&sw.words);
        assert!(validate_spirv(&out)
            .unwrap_err()
            .message()
            .contains("requires 5 operands"));
    }

    #[test]
    fn entry304_validate_spirv_checks_min_lod_and_int64_atomics() {
        let build_sample = |caps: &[u32], mask: u32, extra: &str| -> Vec<u32> {
            let mut sw = SpirvWriter::new();
            for &c in caps {
                sw.emit(OP_CAPABILITY, &[c]);
            }
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let t_void = sw.alloc_id();
            let t_fn = sw.alloc_id();
            let t_f32 = sw.alloc_id();
            let t_i32 = sw.alloc_id();
            let t_v2f32 = sw.alloc_id();
            let t_v4f32 = sw.alloc_id();
            let t_v2i32 = sw.alloc_id();
            let t_img = sw.alloc_id();
            let t_samp = sw.alloc_id();
            let t_si = sw.alloc_id();
            let t_ptr_si = sw.alloc_id();
            let var_si = sw.alloc_id();
            let c_f0 = sw.alloc_id();
            let c_f1 = sw.alloc_id();
            let c_i1 = sw.alloc_id();
            let c_uv = sw.alloc_id();
            let c_off = sw.alloc_id();
            let fn_id = sw.alloc_id();
            let lbl = sw.alloc_id();
            let si = sw.alloc_id();
            let res = sw.alloc_id();
            let mut ep = vec![EXEC_MODEL_FRAGMENT, fn_id];
            ep.extend_from_slice(&encode_spirv_string("main"));
            sw.emit(OP_ENTRY_POINT, &ep);
            sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
            sw.emit(OP_DECORATE, &[var_si, DEC_DESCRIPTOR_SET, 0]);
            sw.emit(OP_DECORATE, &[var_si, DEC_BINDING, 0]);
            sw.emit(OP_TYPE_VOID, &[t_void]);
            sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            sw.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
            sw.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
            sw.emit(OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
            sw.emit(OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
            sw.emit(OP_TYPE_VECTOR, &[t_v2i32, t_i32, 2]);
            sw.emit(OP_TYPE_IMAGE, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]);
            sw.emit(OP_TYPE_SAMPLER, &[t_samp]);
            sw.emit(OP_TYPE_SAMPLED_IMAGE, &[t_si, t_img]);
            sw.emit(OP_TYPE_POINTER, &[t_ptr_si, SC_UNIFORM_CONSTANT, t_si]);
            sw.emit(OP_VARIABLE, &[t_ptr_si, var_si, SC_UNIFORM_CONSTANT]);
            sw.emit(OP_CONSTANT, &[t_f32, c_f0, 0.0f32.to_bits()]);
            sw.emit(OP_CONSTANT, &[t_f32, c_f1, 1.5f32.to_bits()]);
            sw.emit(OP_CONSTANT, &[t_i32, c_i1, 1]);
            sw.emit(OP_CONSTANT_COMPOSITE, &[t_v2f32, c_uv, c_f0, c_f0]);
            sw.emit(OP_CONSTANT_COMPOSITE, &[t_v2i32, c_off, c_i1, c_i1]);
            sw.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
            sw.emit(OP_LABEL, &[lbl]);
            sw.emit(OP_LOAD, &[t_si, si, var_si]);
            match extra {
                "bias_co_minlod" => sw.emit(
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    &[t_v4f32, res, si, c_uv, mask, c_f0, c_off, c_f1],
                ),
                "co_off_minlod" => sw.emit(
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    &[t_v4f32, res, si, c_uv, mask, c_off, c_off, c_f1],
                ),
                "off_minlod" => sw.emit(
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    &[t_v4f32, res, si, c_uv, mask, c_off, c_f1],
                ),
                "minlod_int" => sw.emit(
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    &[t_v4f32, res, si, c_uv, mask, c_i1],
                ),
                "missing_minlod" => sw.emit(
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    &[t_v4f32, res, si, c_uv, mask, c_off],
                ),
                "lod_with_minlod" => sw.emit(
                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                    &[t_v4f32, res, si, c_uv, mask, c_f0, c_f1],
                ),
                _ => sw.emit(
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    &[t_v4f32, res, si, c_uv, mask, c_f1],
                ),
            }
            sw.emit(OP_RETURN, &[]);
            sw.emit(OP_FUNCTION_END, &[]);
            let mut out = vec![SPIRV_MAGIC, 0x0001_0500, 0, sw.next_id, 0];
            out.extend_from_slice(&sw.words);
            out
        };

        assert_eq!(CAP_INT64_ATOMICS, 12);
        assert_eq!(CAP_MIN_LOD, 42);
        validate_spirv(&build_sample(
            &[CAP_SHADER, CAP_MIN_LOD],
            0x01 | 0x08 | 0x80,
            "bias_co_minlod",
        ))
        .expect("valid Bias + ConstOffset + MinLod");
        validate_spirv(&build_sample(
            &[CAP_SHADER, CAP_MIN_LOD],
            0x10 | 0x80,
            "off_minlod",
        ))
        .expect("valid Offset + MinLod");
        assert!(validate_spirv(&build_sample(
            &[CAP_SHADER, CAP_MIN_LOD],
            0x08 | 0x10 | 0x80,
            "co_off_minlod",
        ))
        .unwrap_err()
        .message()
        .contains("cannot combine ConstOffset"));
        assert!(validate_spirv(&build_sample(&[CAP_SHADER], 0x80, "ok"))
            .unwrap_err()
            .message()
            .contains("OpCapability MinLod"));
        assert!(validate_spirv(&build_sample(
            &[CAP_SHADER, CAP_MIN_LOD],
            0x08 | 0x80,
            "missing_minlod"
        ))
        .unwrap_err()
        .message()
        .contains("missing MinLod"));
        assert!(validate_spirv(&build_sample(
            &[CAP_SHADER, CAP_MIN_LOD],
            0x80,
            "minlod_int"
        ))
        .unwrap_err()
        .message()
        .contains("scalar float"));
        assert!(validate_spirv(&build_sample(
            &[CAP_SHADER, CAP_MIN_LOD],
            0x02 | 0x80,
            "lod_with_minlod"
        ))
        .unwrap_err()
        .message()
        .contains("cannot combine MinLod"));

        let build_atomic64 = |caps: &[u32], mismatch: bool, short_ops: bool| -> Vec<u32> {
            let mut sw = SpirvWriter::new();
            for &c in caps {
                sw.emit(OP_CAPABILITY, &[c]);
            }
            sw.emit(OP_MEMORY_MODEL, &[0, 1]);
            let t_void = sw.alloc_id();
            let t_fn = sw.alloc_id();
            let t_u32 = sw.alloc_id();
            let t_u64 = sw.alloc_id();
            let t_ptr_u64 = sw.alloc_id();
            let var_u64 = sw.alloc_id();
            let c_scope = sw.alloc_id();
            let c_sem = sw.alloc_id();
            let c_v64 = sw.alloc_id();
            let fn_id = sw.alloc_id();
            let lbl = sw.alloc_id();
            let res = sw.alloc_id();
            let mut ep = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
            ep.extend_from_slice(&encode_spirv_string("main"));
            sw.emit(OP_ENTRY_POINT, &ep);
            sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
            sw.emit(OP_TYPE_VOID, &[t_void]);
            sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            sw.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
            sw.emit(OP_TYPE_INT, &[t_u64, 64, 0]);
            sw.emit(OP_TYPE_POINTER, &[t_ptr_u64, 4, t_u64]);
            sw.emit(OP_VARIABLE, &[t_ptr_u64, var_u64, 4]);
            sw.emit(OP_CONSTANT, &[t_u32, c_scope, 2]);
            sw.emit(OP_CONSTANT, &[t_u32, c_sem, 0]);
            sw.emit(OP_CONSTANT, &[t_u64, c_v64, 5, 1]);
            sw.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
            sw.emit(OP_LABEL, &[lbl]);
            let rty = if mismatch { t_u32 } else { t_u64 };
            if short_ops {
                sw.emit(OP_ATOMIC_I_ADD, &[rty, res, var_u64, c_scope, c_sem]);
            } else {
                sw.emit(OP_ATOMIC_I_ADD, &[rty, res, var_u64, c_scope, c_sem, c_v64]);
            }
            sw.emit(OP_RETURN, &[]);
            sw.emit(OP_FUNCTION_END, &[]);
            let mut out = vec![SPIRV_MAGIC, 0x0001_0500, 0, sw.next_id, 0];
            out.extend_from_slice(&sw.words);
            out
        };

        validate_spirv(&build_atomic64(
            &[CAP_SHADER, CAP_INT64, CAP_INT64_ATOMICS],
            false,
            false,
        ))
        .expect("valid 64-bit OpAtomicIAdd");
        assert!(
            validate_spirv(&build_atomic64(&[CAP_SHADER, CAP_INT64], false, false))
                .unwrap_err()
                .message()
                .contains("Int64Atomics")
        );
        assert!(validate_spirv(&build_atomic64(
            &[CAP_SHADER, CAP_INT64_ATOMICS],
            false,
            false
        ))
        .unwrap_err()
        .message()
        .contains("requires OpCapability Int64"));
        assert!(validate_spirv(&build_atomic64(
            &[CAP_SHADER, CAP_INT64, CAP_INT64_ATOMICS],
            true,
            false
        ))
        .unwrap_err()
        .message()
        .contains("pointee type"));
        assert!(validate_spirv(&build_atomic64(
            &[CAP_SHADER, CAP_INT64, CAP_INT64_ATOMICS],
            false,
            true
        ))
        .unwrap_err()
        .message()
        .contains("requires 6 operands"));
    }

    #[test]
    fn entry306_validate_spirv_compute_shader_derivatives() {
        let build =
            |exts: &[&str], caps: &[u32], exec_model: u32, exec_modes: &[u32], deriv_op: u16| {
                let mut sw = SpirvWriter::new();
                for &cap in caps {
                    sw.emit(OP_CAPABILITY, &[cap]);
                }
                for &ext in exts {
                    sw.emit(OP_EXTENSION, &encode_spirv_string(ext));
                }
                sw.emit(OP_MEMORY_MODEL, &[0, 1]);
                let t_void = sw.alloc_id();
                let t_fn = sw.alloc_id();
                let t_f32 = sw.alloc_id();
                let c_zero = sw.alloc_id();
                let fn_id = sw.alloc_id();
                let lbl = sw.alloc_id();
                let res = sw.alloc_id();
                let mut ep = vec![exec_model, fn_id];
                ep.extend_from_slice(&encode_spirv_string("main"));
                sw.emit(OP_ENTRY_POINT, &ep);
                if matches!(
                    exec_model,
                    EXEC_MODEL_GL_COMPUTE | EXEC_MODEL_MESH_EXT | EXEC_MODEL_TASK_EXT
                ) {
                    sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_LOCAL_SIZE, 8, 8, 1]);
                } else if exec_model == EXEC_MODEL_FRAGMENT {
                    sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
                }
                if exec_model == EXEC_MODEL_MESH_EXT {
                    sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_OUTPUT_VERTICES, 3]);
                    sw.emit(
                        OP_EXECUTION_MODE,
                        &[fn_id, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 1],
                    );
                    sw.emit(OP_EXECUTION_MODE, &[fn_id, EXEC_MODE_OUTPUT_TRIANGLES_EXT]);
                }
                for &mode in exec_modes {
                    sw.emit(OP_EXECUTION_MODE, &[fn_id, mode]);
                }
                sw.emit(OP_TYPE_VOID, &[t_void]);
                sw.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
                sw.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
                sw.emit(OP_CONSTANT, &[t_f32, c_zero, 0]);
                sw.emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
                sw.emit(OP_LABEL, &[lbl]);
                sw.emit(deriv_op, &[t_f32, res, c_zero]);
                sw.emit(OP_RETURN, &[]);
                sw.emit(OP_FUNCTION_END, &[]);
                let mut out = vec![SPIRV_MAGIC, 0x0001_0500, 0, sw.next_id, 0];
                out.extend_from_slice(&sw.words);
                out
            };

        // Valid compute, mesh, and task shaders with SPV_KHR_compute_shader_derivatives.
        assert!(validate_spirv(&build(
            &["SPV_KHR_compute_shader_derivatives"],
            &[CAP_SHADER, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR],
            EXEC_MODEL_GL_COMPUTE,
            &[EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
            OP_DPDX,
        ))
        .is_ok());
        assert!(validate_spirv(&build(
            &["SPV_KHR_compute_shader_derivatives", "SPV_EXT_mesh_shader"],
            &[
                CAP_SHADER,
                CAP_MESH_SHADING_EXT,
                CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR,
            ],
            EXEC_MODEL_MESH_EXT,
            &[EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
            OP_DPDY,
        ))
        .is_ok());
        assert!(validate_spirv(&build(
            &["SPV_KHR_compute_shader_derivatives", "SPV_EXT_mesh_shader"],
            &[
                CAP_SHADER,
                CAP_MESH_SHADING_EXT,
                CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR,
            ],
            EXEC_MODEL_TASK_EXT,
            &[EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
            OP_DPDX,
        ))
        .is_ok());

        // Reject missing extension.
        assert!(validate_spirv(&build(
            &[],
            &[CAP_SHADER, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR],
            EXEC_MODEL_GL_COMPUTE,
            &[EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
            OP_DPDX,
        ))
        .is_err());

        // Reject bare OpDPdx in compute without extension/capability/execution mode.
        assert!(validate_spirv(&build(
            &[],
            &[CAP_SHADER],
            EXEC_MODEL_GL_COMPUTE,
            &[],
            OP_DPDX,
        ))
        .is_err());

        // Reject OpDPdx in Vertex shader.
        assert!(
            validate_spirv(&build(&[], &[CAP_SHADER], EXEC_MODEL_VERTEX, &[], OP_DPDX,)).is_err()
        );

        // Reject Fine/Coarse without DerivativeControl.
        assert!(validate_spirv(&build(
            &["SPV_KHR_compute_shader_derivatives"],
            &[CAP_SHADER, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR],
            EXEC_MODEL_GL_COMPUTE,
            &[EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
            OP_DPDX_FINE,
        ))
        .is_err());

        // Reject conflicting Quads + Linear execution modes.
        assert!(validate_spirv(&build(
            &["SPV_KHR_compute_shader_derivatives"],
            &[
                CAP_SHADER,
                CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR,
                CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR,
            ],
            EXEC_MODEL_GL_COMPUTE,
            &[
                EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR,
                EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR,
            ],
            OP_DPDX,
        ))
        .is_err());

        // Reject DerivativeGroupQuadsKHR on Fragment shader.
        assert!(validate_spirv(&build(
            &["SPV_KHR_compute_shader_derivatives"],
            &[CAP_SHADER, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR],
            EXEC_MODEL_FRAGMENT,
            &[EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR],
            OP_DPDX,
        ))
        .is_err());
    }
}

#[cfg(test)]
mod spv16_spec_audit_tests {
    use super::*;

    /// Locks down all SPIR-V 1.6 opcodes, enums, and GLSL.std.450 IDs against
    /// official Khronos SPIRV-Headers unified1 grammar JSONs.
    #[test]
    fn spirv_constants_match_khronos_spv16_spec() {
        assert_eq!(OP_UNDEF, 1, "Opcode::OpUndef");
        assert_eq!(OP_LINE, 8, "Opcode::OpLine");
        assert_eq!(OP_NO_LINE, 317, "Opcode::OpNoLine");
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
        assert_eq!(OP_TYPE_MATRIX, 24, "Opcode::OpTypeMatrix");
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
        assert_eq!(OP_CONSTANT_NULL, 46, "Opcode::OpConstantNull");
        assert_eq!(OP_SPEC_CONSTANT, 50, "Opcode::OpSpecConstant");
        assert_eq!(OP_FUNCTION, 54, "Opcode::OpFunction");
        assert_eq!(OP_FUNCTION_END, 56, "Opcode::OpFunctionEnd");
        assert_eq!(OP_VARIABLE, 59, "Opcode::OpVariable");
        assert_eq!(OP_LOAD, 61, "Opcode::OpLoad");
        assert_eq!(OP_STORE, 62, "Opcode::OpStore");
        assert_eq!(OP_ACCESS_CHAIN, 65, "Opcode::OpAccessChain");
        assert_eq!(
            OP_IN_BOUNDS_ACCESS_CHAIN, 66,
            "Opcode::OpInBoundsAccessChain"
        );
        assert_eq!(OP_FUNCTION_PARAMETER, 55, "Opcode::OpFunctionParameter");
        assert_eq!(OP_FUNCTION_CALL, 57, "Opcode::OpFunctionCall");
        assert_eq!(
            OP_VECTOR_EXTRACT_DYNAMIC, 77,
            "Opcode::OpVectorExtractDynamic"
        );
        assert_eq!(
            OP_VECTOR_INSERT_DYNAMIC, 78,
            "Opcode::OpVectorInsertDynamic"
        );
        assert_eq!(OP_VECTOR_SHUFFLE, 79, "Opcode::OpVectorShuffle");
        assert_eq!(OP_COMPOSITE_INSERT, 82, "Opcode::OpCompositeInsert");
        assert_eq!(OP_COPY_OBJECT, 83, "Opcode::OpCopyObject");
        assert_eq!(OP_S_CONVERT, 114, "Opcode::OpSConvert");
        assert_eq!(OP_F_CONVERT, 115, "Opcode::OpFConvert");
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
        assert_eq!(
            OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD, 91,
            "Opcode::OpImageSampleProjImplicitLod"
        );
        assert_eq!(
            OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD, 92,
            "Opcode::OpImageSampleProjExplicitLod"
        );
        assert_eq!(OP_IMAGE_FETCH, 95, "Opcode::OpImageFetch");
        assert_eq!(OP_IMAGE_GATHER, 96, "Opcode::OpImageGather");
        assert_eq!(OP_IMAGE_DREF_GATHER, 97, "Opcode::OpImageDrefGather");
        assert_eq!(OP_IMAGE_READ, 98, "Opcode::OpImageRead");
        assert_eq!(OP_IMAGE_WRITE, 99, "Opcode::OpImageWrite");
        assert_eq!(OP_IMAGE, 100, "Opcode::OpImage");
        assert_eq!(OP_CONVERT_F_TO_U, 109, "Opcode::OpConvertFToU");
        assert_eq!(OP_CONVERT_U_TO_F, 112, "Opcode::OpConvertUToF");
        assert_eq!(OP_U_CONVERT, 113, "Opcode::OpUConvert");
        assert_eq!(OP_BITCAST, 124, "Opcode::OpBitcast");
        assert_eq!(OP_I_ADD, 128, "Opcode::OpIAdd");
        assert_eq!(OP_F_ADD, 129, "Opcode::OpFAdd");
        assert_eq!(OP_I_SUB, 130, "Opcode::OpISub");
        assert_eq!(OP_F_SUB, 131, "Opcode::OpFSub");
        assert_eq!(OP_I_MUL, 132, "Opcode::OpIMul");
        assert_eq!(OP_F_MUL, 133, "Opcode::OpFMul");
        assert_eq!(OP_F_DIV, 136, "Opcode::OpFDiv");
        assert_eq!(OP_VECTOR_TIMES_MATRIX, 144, "Opcode::OpVectorTimesMatrix");
        assert_eq!(OP_MATRIX_TIMES_VECTOR, 145, "Opcode::OpMatrixTimesVector");
        assert_eq!(OP_MATRIX_TIMES_MATRIX, 146, "Opcode::OpMatrixTimesMatrix");
        assert_eq!(CAP_VECTOR16, 7, "Capability::Vector16");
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
        assert_eq!(OP_F_ORD_LESS_THAN, 184, "Opcode::OpFOrdLessThan");
        assert_eq!(OP_F_ORD_GREATER_THAN, 186, "Opcode::OpFOrdGreaterThan");
        assert_eq!(OP_F_ORD_LESS_THAN_EQUAL, 188, "Opcode::OpFOrdLessThanEqual");
        assert_eq!(
            OP_F_ORD_GREATER_THAN_EQUAL, 190,
            "Opcode::OpFOrdGreaterThanEqual"
        );
        assert_eq!(OP_SHIFT_LEFT_LOGICAL, 196, "Opcode::OpShiftLeftLogical");
        assert_eq!(OP_SHIFT_RIGHT_LOGICAL, 194, "Opcode::OpShiftRightLogical");
        assert_eq!(OP_BITWISE_OR, 197, "Opcode::OpBitwiseOr");
        assert_eq!(OP_BITWISE_XOR, 198, "Opcode::OpBitwiseXor");
        assert_eq!(OP_BITWISE_AND, 199, "Opcode::OpBitwiseAnd");
        assert_eq!(OP_NOT, 200, "Opcode::OpNot");
        assert_eq!(OP_BIT_FIELD_S_EXTRACT, 202, "Opcode::OpBitFieldSExtract");
        assert_eq!(OP_BIT_FIELD_U_EXTRACT, 203, "Opcode::OpBitFieldUExtract");
        assert_eq!(OP_EMIT_VERTEX, 218, "Opcode::OpEmitVertex");
        assert_eq!(OP_END_PRIMITIVE, 219, "Opcode::OpEndPrimitive");
        assert_eq!(OP_EMIT_STREAM_VERTEX, 220, "Opcode::OpEmitStreamVertex");
        assert_eq!(OP_END_STREAM_PRIMITIVE, 221, "Opcode::OpEndStreamPrimitive");
        assert_eq!(OP_CONTROL_BARRIER, 224, "Opcode::OpControlBarrier");
        assert_eq!(OP_MEMORY_BARRIER, 225, "Opcode::OpMemoryBarrier");
        assert_eq!(OP_ATOMIC_I_ADD, 234, "Opcode::OpAtomicIAdd");
        assert_eq!(OP_PHI, 245, "Opcode::OpPhi");
        assert_eq!(OP_LOOP_MERGE, 246, "Opcode::OpLoopMerge");
        assert_eq!(OP_SELECTION_MERGE, 247, "Opcode::OpSelectionMerge");
        assert_eq!(OP_LABEL, 248, "Opcode::OpLabel");
        assert_eq!(OP_BRANCH, 249, "Opcode::OpBranch");
        assert_eq!(OP_BRANCH_CONDITIONAL, 250, "Opcode::OpBranchConditional");
        assert_eq!(OP_SWITCH, 251, "Opcode::OpSwitch");
        assert_eq!(OP_KILL, 252, "Opcode::OpKill");
        assert_eq!(OP_RETURN, 253, "Opcode::OpReturn");
        assert_eq!(OP_UNREACHABLE, 255, "Opcode::OpUnreachable");
        assert_eq!(OP_EXECUTION_MODE_ID, 331, "Opcode::OpExecutionModeId");
        assert_eq!(
            OP_TERMINATE_INVOCATION, 4416,
            "Opcode::OpTerminateInvocation"
        );
        assert_eq!(EXEC_MODE_LOCAL_SIZE_ID, 38, "ExecutionMode::LocalSizeId");
        assert_eq!(BUILTIN_WORKGROUP_SIZE, 25, "BuiltIn::WorkgroupSize");
        assert_eq!(OP_EMIT_MESH_TASKS_EXT, 5294, "Opcode::OpEmitMeshTasksEXT");
        assert_eq!(OP_SET_MESH_OUTPUTS_EXT, 5295, "Opcode::OpSetMeshOutputsEXT");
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
        assert_eq!(OP_DPDX, 207, "Opcode::OpDPdx");
        assert_eq!(OP_DPDY, 208, "Opcode::OpDPdy");
        assert_eq!(OP_FWIDTH, 209, "Opcode::OpFwidth");
        assert_eq!(OP_DPDX_FINE, 210, "Opcode::OpDPdxFine");
        assert_eq!(OP_DPDY_FINE, 211, "Opcode::OpDPdyFine");
        assert_eq!(OP_FWIDTH_FINE, 212, "Opcode::OpFwidthFine");
        assert_eq!(OP_DPDX_COARSE, 213, "Opcode::OpDPdxCoarse");
        assert_eq!(OP_DPDY_COARSE, 214, "Opcode::OpDPdyCoarse");
        assert_eq!(OP_FWIDTH_COARSE, 215, "Opcode::OpFwidthCoarse");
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
        assert_eq!(CAP_SHADER, 1, "Capability::Shader");
        assert_eq!(CAP_GEOMETRY, 2, "Capability::Geometry");
        assert_eq!(CAP_GEOMETRY_STREAMS, 54, "Capability::GeometryStreams");
        assert_eq!(CAP_TESSELLATION, 3, "Capability::Tessellation");
        assert_eq!(CAP_FLOAT16, 9, "Capability::Float16");
        assert_eq!(CAP_INT64, 11, "Capability::Int64");
        assert_eq!(CAP_INT64_ATOMICS, 12, "Capability::Int64Atomics");
        assert_eq!(CAP_INT16, 22, "Capability::Int16");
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
        assert_eq!(CAP_MIN_LOD, 42, "Capability::MinLod");
        assert_eq!(CAP_DERIVATIVE_CONTROL, 51, "Capability::DerivativeControl");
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
        assert_eq!(
            CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR, 5350,
            "Capability::ComputeDerivativeGroupLinearKHR"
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
        assert_eq!(SC_UNIFORM_CONSTANT, 0, "StorageClass::UniformConstant");
        assert_eq!(SC_INPUT, 1, "StorageClass::Input");
        assert_eq!(SC_UNIFORM, 2, "StorageClass::Uniform");
        assert_eq!(SC_OUTPUT, 3, "StorageClass::Output");
        assert_eq!(SC_FUNCTION, 7, "StorageClass::Function");
        assert_eq!(SC_STORAGE_BUFFER, 12, "StorageClass::StorageBuffer");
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
        assert_eq!(EXEC_MODE_LOCAL_SIZE, 17, "ExecutionMode::LocalSize");
        assert_eq!(EXEC_MODE_TRIANGLES, 22, "ExecutionMode::Triangles");
        assert_eq!(EXEC_MODE_QUADS, 24, "ExecutionMode::Quads");
        assert_eq!(EXEC_MODE_ISOLINES, 25, "ExecutionMode::Isolines");
        assert_eq!(
            EXEC_MODE_OUTPUT_VERTICES, 26,
            "ExecutionMode::OutputVertices"
        );
        assert_eq!(EXEC_MODE_OUTPUT_POINTS, 27, "ExecutionMode::OutputPoints");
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
            EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR, 5290,
            "ExecutionMode::DerivativeGroupLinearKHR"
        );
        assert_eq!(
            EXEC_MODE_OUTPUT_TRIANGLES_EXT, 5298,
            "ExecutionMode::OutputTrianglesEXT"
        );
        assert_eq!(DEC_BLOCK, 2, "Decoration::Block");
        assert_eq!(DEC_ARRAY_STRIDE, 6, "Decoration::ArrayStride");
        assert_eq!(DEC_BUILTIN, 11, "Decoration::BuiltIn");
        assert_eq!(DEC_NON_WRITABLE, 24, "Decoration::NonWritable");
        assert_eq!(DEC_LOCATION, 30, "Decoration::Location");
        assert_eq!(DEC_INDEX, 32, "Decoration::Index");
        assert_eq!(DEC_BINDING, 33, "Decoration::Binding");
        assert_eq!(DEC_DESCRIPTOR_SET, 34, "Decoration::DescriptorSet");
        assert_eq!(DEC_OFFSET, 35, "Decoration::Offset");
        assert_eq!(DEC_NON_UNIFORM, 5300, "Decoration::NonUniform");
        assert_eq!(BUILTIN_POSITION, 0, "BuiltIn::Position");
        assert_eq!(BUILTIN_TESS_LEVEL_OUTER, 11, "BuiltIn::TessLevelOuter");
        assert_eq!(BUILTIN_TESS_LEVEL_INNER, 12, "BuiltIn::TessLevelInner");
        assert_eq!(BUILTIN_TESS_COORD, 13, "BuiltIn::TessCoord");
        assert_eq!(BUILTIN_PATCH_VERTICES, 14, "BuiltIn::PatchVertices");
        assert_eq!(
            BUILTIN_GLOBAL_INVOCATION_ID, 28,
            "BuiltIn::GlobalInvocationId"
        );
        assert_eq!(BUILTIN_SUBGROUP_SIZE, 36, "BuiltIn::SubgroupSize");
        assert_eq!(
            BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, 41,
            "BuiltIn::SubgroupLocalInvocationId"
        );
        assert_eq!(GLSL_STD_450_SQRT, 31, "GLSL.std.450::Sqrt");
        assert_eq!(GLSL_STD_450_INVERSE_SQRT, 32, "GLSL.std.450::InverseSqrt");
        assert_eq!(GLSL_STD_450_FMIN, 37, "GLSL.std.450::FMin");
        assert_eq!(GLSL_STD_450_FMAX, 40, "GLSL.std.450::FMax");
        assert_eq!(GLSL_STD_450_FMA, 50, "GLSL.std.450::Fma");
        assert_eq!(GLSL_STD_450_FREXP_STRUCT, 52, "GLSL.std.450::FrexpStruct");
        assert_eq!(GLSL_STD_450_LDEXP, 53, "GLSL.std.450::Ldexp");
        assert_eq!(SCOPE_DEVICE, 1, "Scope::Device");
        assert_eq!(SCOPE_SUBGROUP, 3, "Scope::Subgroup");
        assert_eq!(GROUP_OP_REDUCE, 0, "GroupOperation::Reduce");
        assert_eq!(GROUP_OP_INCLUSIVE_SCAN, 1, "GroupOperation::InclusiveScan");
        assert_eq!(GROUP_OP_EXCLUSIVE_SCAN, 2, "GroupOperation::ExclusiveScan");
        assert_eq!(SEMANTICS_NONE, 0x0000, "MemorySemantics::MaskNone");
    }
}
