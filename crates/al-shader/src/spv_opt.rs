//! General SPIR-V 1.5 SSA promotion (`mem2reg`), typed-`OpPhi` bitcast elimination,
//! constant/peephole folding, dominator-tree GVN, and dead-code elimination pass.

use al_core::AlError;
use std::collections::{BTreeMap, BTreeSet, HashMap};

const SPIRV_MAGIC: u32 = 0x0723_0203;

const OP_UNDEF: u16 = 1;
const OP_SOURCE_CONTINUED: u16 = 2;
const OP_SOURCE: u16 = 3;
const OP_SOURCE_EXTENSION: u16 = 4;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_MODULE_PROCESSED: u16 = 330;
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
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_PTR_ACCESS_CHAIN: u16 = 67;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_DECORATION_GROUP: u16 = 73;
const OP_GROUP_DECORATE: u16 = 74;
const OP_GROUP_MEMBER_DECORATE: u16 = 75;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_COPY_OBJECT: u16 = 83;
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
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
const OP_CONVERT_PTR_TO_U: u16 = 117;
const OP_CONVERT_U_TO_PTR: u16 = 120;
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
const OP_F_REM: u16 = 140;
const OP_F_MOD: u16 = 141;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_MATRIX_TIMES_SCALAR: u16 = 143;
const OP_VECTOR_TIMES_MATRIX: u16 = 144;
const OP_MATRIX_TIMES_VECTOR: u16 = 145;
const OP_MATRIX_TIMES_MATRIX: u16 = 146;
const OP_DOT: u16 = 148;
const OP_U_MUL_EXTENDED: u16 = 151;
const OP_S_MUL_EXTENDED: u16 = 152;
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
const OP_FWIDTH_FINE: u16 = 212;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_FWIDTH_COARSE: u16 = 215;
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
const OP_ATOMIC_COMPARE_EXCHANGE_WEAK: u16 = 231;
const OP_ATOMIC_I_INCREMENT: u16 = 232;
const OP_ATOMIC_I_DECREMENT: u16 = 233;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_I_SUB: u16 = 235;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_UNREACHABLE: u16 = 255;
const OP_ATOMIC_FLAG_TEST_AND_SET: u16 = 318;
const OP_ATOMIC_FLAG_CLEAR: u16 = 319;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_IMAGE_SPARSE_READ: u16 = 320;
const OP_DECORATE_ID: u16 = 332;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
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
const OP_GROUP_NON_UNIFORM_LOGICAL_AND: u16 = 362;
const OP_GROUP_NON_UNIFORM_LOGICAL_OR: u16 = 363;
const OP_GROUP_NON_UNIFORM_LOGICAL_XOR: u16 = 364;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_TERMINATE_INVOCATION: u16 = 4416;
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
const OP_BEGIN_INVOCATION_INTERLOCK_EXT: u16 = 5364;
const OP_END_INVOCATION_INTERLOCK_EXT: u16 = 5365;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;
const OP_DECORATE_STRING: u16 = 5632;
const OP_MEMBER_DECORATE_STRING: u16 = 5633;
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
const OP_ATOMIC_F_ADD_EXT: u16 = 6035;

// Synthetic internal opcodes used only during mem2reg lowering (never serialized).
const OP_INTERNAL_SLOT_LOAD: u16 = 0xFF01;
const OP_INTERNAL_SLOT_STORE: u16 = 0xFF02;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const DEC_COHERENT: u32 = 23;
const DEC_VOLATILE: u32 = 21;
const DEC_NON_UNIFORM: u32 = 5300;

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
const GLSL_F_MIN: u32 = 37;
const GLSL_U_MIN: u32 = 38;
const GLSL_S_MIN: u32 = 39;
const GLSL_F_MAX: u32 = 40;
const GLSL_U_MAX: u32 = 41;
const GLSL_S_MAX: u32 = 42;
const GLSL_F_CLAMP: u32 = 43;
const GLSL_F_MIX: u32 = 46;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;
const GLSL_N_MIN: u32 = 79;
const GLSL_N_MAX: u32 = 80;
const GLSL_N_CLAMP: u32 = 81;

#[derive(Debug, Clone)]
struct SpvInst {
    op: u16,
    ops: Vec<u32>,
}

impl SpvInst {
    fn new(op: u16, ops: Vec<u32>) -> Self {
        Self { op, ops }
    }

    fn result_id(&self) -> Option<u32> {
        match self.op {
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
            | OP_LABEL => self.ops.first().copied(),
            OP_UNDEF
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_NULL
            | OP_FUNCTION
            | OP_FUNCTION_PARAMETER
            | OP_FUNCTION_CALL
            | OP_VARIABLE
            | OP_IMAGE_TEXEL_POINTER
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_ARRAY_LENGTH
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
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
            | OP_IMAGE_FETCH
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER
            | OP_IMAGE_READ
            | OP_IMAGE
            | OP_IMAGE_QUERY_SIZE_LOD
            | OP_IMAGE_QUERY_SIZE
            | OP_IMAGE_QUERY_LOD
            | OP_IMAGE_QUERY_LEVELS
            | OP_IMAGE_QUERY_SAMPLES
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_U_TO_F
            | OP_U_CONVERT
            | OP_S_CONVERT
            | OP_F_CONVERT
            | OP_CONVERT_PTR_TO_U
            | OP_CONVERT_U_TO_PTR
            | OP_BITCAST
            | OP_S_NEGATE
            | OP_F_NEGATE
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | OP_U_DIV
            | OP_S_DIV
            | OP_F_DIV
            | OP_U_MOD
            | OP_S_REM
            | OP_F_REM
            | OP_F_MOD
            | OP_VECTOR_TIMES_SCALAR
            | OP_MATRIX_TIMES_SCALAR
            | OP_VECTOR_TIMES_MATRIX
            | OP_MATRIX_TIMES_VECTOR
            | OP_MATRIX_TIMES_MATRIX
            | OP_DOT
            | OP_U_MUL_EXTENDED
            | OP_S_MUL_EXTENDED
            | OP_ANY
            | OP_ALL
            | OP_IS_NAN
            | OP_IS_INF
            | OP_LOGICAL_EQUAL
            | OP_LOGICAL_NOT_EQUAL
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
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
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_NOT
            | OP_BIT_FIELD_INSERT
            | OP_BIT_FIELD_S_EXTRACT
            | OP_BIT_FIELD_U_EXTRACT
            | OP_BIT_REVERSE
            | OP_BIT_COUNT
            | OP_DPDX
            | OP_DPDY
            | OP_FWIDTH
            | OP_DPDX_FINE
            | OP_DPDY_FINE
            | OP_DPDX_COARSE
            | OP_DPDY_COARSE
            | OP_FWIDTH_FINE
            | OP_FWIDTH_COARSE
            | OP_ATOMIC_LOAD
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE_WEAK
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
            | OP_ATOMIC_FLAG_TEST_AND_SET
            | OP_ATOMIC_F_ADD_EXT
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
            | OP_GROUP_NON_UNIFORM_LOGICAL_AND
            | OP_GROUP_NON_UNIFORM_LOGICAL_OR
            | OP_GROUP_NON_UNIFORM_LOGICAL_XOR
            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            | OP_GROUP_NON_UNIFORM_QUAD_SWAP
            | OP_RAY_QUERY_PROCEED_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_REPORT_INTERSECTION_KHR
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
            | OP_PHI
            | OP_EXT_INST
            | OP_INTERNAL_SLOT_LOAD => self.ops.get(1).copied(),
            _ => None,
        }
    }

    fn type_id(&self) -> Option<u32> {
        match self.op {
            OP_UNDEF
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_NULL
            | OP_FUNCTION
            | OP_FUNCTION_PARAMETER
            | OP_FUNCTION_CALL
            | OP_VARIABLE
            | OP_IMAGE_TEXEL_POINTER
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_ARRAY_LENGTH
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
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
            | OP_IMAGE_FETCH
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER
            | OP_IMAGE_READ
            | OP_IMAGE
            | OP_IMAGE_QUERY_SIZE_LOD
            | OP_IMAGE_QUERY_SIZE
            | OP_IMAGE_QUERY_LOD
            | OP_IMAGE_QUERY_LEVELS
            | OP_IMAGE_QUERY_SAMPLES
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_U_TO_F
            | OP_U_CONVERT
            | OP_S_CONVERT
            | OP_F_CONVERT
            | OP_CONVERT_PTR_TO_U
            | OP_CONVERT_U_TO_PTR
            | OP_BITCAST
            | OP_S_NEGATE
            | OP_F_NEGATE
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | OP_U_DIV
            | OP_S_DIV
            | OP_F_DIV
            | OP_U_MOD
            | OP_S_REM
            | OP_F_REM
            | OP_F_MOD
            | OP_VECTOR_TIMES_SCALAR
            | OP_MATRIX_TIMES_SCALAR
            | OP_VECTOR_TIMES_MATRIX
            | OP_MATRIX_TIMES_VECTOR
            | OP_MATRIX_TIMES_MATRIX
            | OP_DOT
            | OP_U_MUL_EXTENDED
            | OP_S_MUL_EXTENDED
            | OP_ANY
            | OP_ALL
            | OP_IS_NAN
            | OP_IS_INF
            | OP_LOGICAL_EQUAL
            | OP_LOGICAL_NOT_EQUAL
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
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
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_NOT
            | OP_BIT_FIELD_INSERT
            | OP_BIT_FIELD_S_EXTRACT
            | OP_BIT_FIELD_U_EXTRACT
            | OP_BIT_REVERSE
            | OP_BIT_COUNT
            | OP_DPDX
            | OP_DPDY
            | OP_FWIDTH
            | OP_DPDX_FINE
            | OP_DPDY_FINE
            | OP_DPDX_COARSE
            | OP_DPDY_COARSE
            | OP_FWIDTH_FINE
            | OP_FWIDTH_COARSE
            | OP_ATOMIC_LOAD
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE_WEAK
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
            | OP_ATOMIC_FLAG_TEST_AND_SET
            | OP_ATOMIC_F_ADD_EXT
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
            | OP_GROUP_NON_UNIFORM_LOGICAL_AND
            | OP_GROUP_NON_UNIFORM_LOGICAL_OR
            | OP_GROUP_NON_UNIFORM_LOGICAL_XOR
            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            | OP_GROUP_NON_UNIFORM_QUAD_SWAP
            | OP_RAY_QUERY_PROCEED_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_REPORT_INTERSECTION_KHR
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
            | OP_PHI
            | OP_EXT_INST
            | OP_INTERNAL_SLOT_LOAD => self.ops.first().copied(),
            _ => None,
        }
    }

    /// Visits every `<id>` operand *used* (not defined) by this instruction.
    /// Returns `false` if the instruction has an unrecognized layout so callers can bail safely.
    fn visit_used_ids_mut<F: FnMut(&mut u32)>(&mut self, mut f: F) -> bool {
        match self.op {
            OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_SAMPLER
            | OP_TYPE_RAY_QUERY_KHR
            | OP_TYPE_ACCELERATION_STRUCTURE_KHR
            | OP_LABEL => !self.ops.is_empty(),
            OP_TYPE_INT => self.ops.len() >= 3,
            OP_TYPE_FLOAT => self.ops.len() >= 2,
            OP_CAPABILITY
            | OP_EXTENSION
            | OP_EXT_INST_IMPORT
            | OP_MEMORY_MODEL
            | OP_EXECUTION_MODE
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_NULL
            | OP_UNDEF
            | OP_RETURN
            | OP_KILL
            | OP_IGNORE_INTERSECTION_KHR
            | OP_TERMINATE_RAY_KHR
            | OP_UNREACHABLE
            | OP_TERMINATE_INVOCATION
            | OP_DEMOTE_TO_HELPER_INVOCATION
            | OP_BEGIN_INVOCATION_INTERLOCK_EXT
            | OP_END_INVOCATION_INTERLOCK_EXT
            | OP_EMIT_VERTEX
            | OP_END_PRIMITIVE
            | OP_FUNCTION_END => {
                if self.op == OP_CONSTANT && self.ops.len() < 3 {
                    return false;
                }
                if matches!(
                    self.op,
                    OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_CONSTANT_NULL | OP_UNDEF
                ) && self.ops.len() < 2
                {
                    return false;
                }
                if matches!(
                    self.op,
                    OP_CONSTANT_TRUE
                        | OP_CONSTANT_FALSE
                        | OP_CONSTANT
                        | OP_CONSTANT_NULL
                        | OP_UNDEF
                        | OP_EXECUTION_MODE
                ) {
                    if let Some(id0) = self.ops.get_mut(0) {
                        f(id0);
                    }
                }
                true
            }
            OP_NAME
            | OP_MEMBER_NAME
            | OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING => {
                if let Some(target) = self.ops.get_mut(0) {
                    f(target);
                }
                true
            }
            OP_DECORATE_ID => {
                if let Some(target) = self.ops.get_mut(0) {
                    f(target);
                }
                for id in self.ops.iter_mut().skip(2) {
                    f(id);
                }
                true
            }
            OP_DECORATION_GROUP | OP_SOURCE_CONTINUED | OP_SOURCE | OP_SOURCE_EXTENSION
            | OP_MODULE_PROCESSED => true,
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => {
                for id in &mut self.ops {
                    f(id);
                }
                true
            }
            OP_ENTRY_POINT => {
                if let Some(fn_id) = self.ops.get_mut(1) {
                    f(fn_id);
                }
                let mut i = 2usize;
                while i < self.ops.len() {
                    let w = self.ops[i];
                    i += 1;
                    if (w & 0xFF) == 0
                        || (w & 0xFF00) == 0
                        || (w & 0xFF_0000) == 0
                        || (w & 0xFF00_0000) == 0
                    {
                        break;
                    }
                }
                while i < self.ops.len() {
                    f(&mut self.ops[i]);
                    i += 1;
                }
                true
            }
            OP_TYPE_VECTOR | OP_TYPE_MATRIX => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[1]);
                true
            }
            OP_TYPE_IMAGE => {
                if self.ops.len() < 2 {
                    return false;
                }
                f(&mut self.ops[1]);
                true
            }
            OP_TYPE_SAMPLED_IMAGE | OP_TYPE_RUNTIME_ARRAY => {
                if self.ops.len() < 2 {
                    return false;
                }
                f(&mut self.ops[1]);
                true
            }
            OP_TYPE_ARRAY => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[1]);
                f(&mut self.ops[2]);
                true
            }
            OP_TYPE_STRUCT | OP_TYPE_FUNCTION => {
                if self.ops.is_empty() {
                    return false;
                }
                for a in self.ops.iter_mut().skip(1) {
                    f(a);
                }
                true
            }
            OP_TYPE_POINTER => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[2]);
                true
            }
            OP_CONSTANT_COMPOSITE => {
                if self.ops.len() < 2 {
                    return false;
                }
                f(&mut self.ops[0]);
                for a in self.ops.iter_mut().skip(2) {
                    f(a);
                }
                true
            }
            OP_FUNCTION => {
                if self.ops.len() < 4 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[3]);
                true
            }
            OP_FUNCTION_PARAMETER => {
                if self.ops.len() < 2 {
                    return false;
                }
                f(&mut self.ops[0]);
                true
            }
            OP_VARIABLE => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[0]);
                if let Some(init) = self.ops.get_mut(3) {
                    f(init);
                }
                true
            }
            OP_LOAD => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                // Memory operands start at ops[3]; if Aligned (0x02) is set, ops[4] is a literal alignment, not an ID.
                let skip_start = if self.ops.get(3).is_some_and(|&mask| (mask & 0x02) != 0) {
                    5
                } else {
                    4
                };
                for a in self.ops.iter_mut().skip(skip_start) {
                    f(a);
                }
                true
            }
            OP_STORE => {
                if self.ops.len() < 2 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[1]);
                // Memory operands start at ops[2]; if Aligned (0x02) is set, ops[3] is a literal alignment, not an ID.
                let skip_start = if self.ops.get(2).is_some_and(|&mask| (mask & 0x02) != 0) {
                    4
                } else {
                    3
                };
                for a in self.ops.iter_mut().skip(skip_start) {
                    f(a);
                }
                true
            }
            OP_INTERNAL_SLOT_LOAD => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[0]);
                true
            }
            OP_INTERNAL_SLOT_STORE => {
                if self.ops.len() < 2 {
                    return false;
                }
                f(&mut self.ops[1]);
                true
            }
            OP_EXT_INST => {
                if self.ops.len() < 4 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                for a in self.ops.iter_mut().skip(4) {
                    f(a);
                }
                true
            }
            OP_COMPOSITE_EXTRACT => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                true
            }
            OP_COMPOSITE_INSERT => {
                if self.ops.len() < 4 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                f(&mut self.ops[3]);
                true
            }
            OP_VECTOR_SHUFFLE => {
                if self.ops.len() < 4 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                f(&mut self.ops[3]);
                true
            }
            OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_FETCH
            | OP_IMAGE_SPARSE_READ
            | OP_IMAGE_FETCH
            | OP_IMAGE_READ => {
                if self.ops.len() < 4 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                f(&mut self.ops[3]);
                for a in self.ops.iter_mut().skip(5) {
                    f(a);
                }
                true
            }
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_GATHER
            | OP_IMAGE_SPARSE_DREF_GATHER
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER => {
                if self.ops.len() < 5 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                f(&mut self.ops[3]);
                f(&mut self.ops[4]);
                for a in self.ops.iter_mut().skip(6) {
                    f(a);
                }
                true
            }
            OP_IMAGE_WRITE => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[1]);
                f(&mut self.ops[2]);
                for a in self.ops.iter_mut().skip(4) {
                    f(a);
                }
                true
            }
            OP_SELECTION_MERGE => {
                if let Some(m) = self.ops.get_mut(0) {
                    f(m);
                }
                true
            }
            OP_LOOP_MERGE => {
                if self.ops.len() >= 2 {
                    f(&mut self.ops[0]);
                    f(&mut self.ops[1]);
                }
                true
            }
            OP_BRANCH => {
                if self.ops.is_empty() {
                    return false;
                }
                f(&mut self.ops[0]);
                true
            }
            OP_BRANCH_CONDITIONAL => {
                if self.ops.len() < 3 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[1]);
                f(&mut self.ops[2]);
                true
            }
            OP_SWITCH => {
                if self.ops.len() < 2 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[1]);
                let mut i = 3usize;
                while i < self.ops.len() {
                    f(&mut self.ops[i]);
                    i += 2;
                }
                true
            }
            OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_ATOMIC_STORE
            | OP_ATOMIC_FLAG_CLEAR
            | OP_TRACE_RAY_KHR
            | OP_EXECUTE_CALLABLE_KHR
            | OP_RAY_QUERY_INITIALIZE_KHR
            | OP_RAY_QUERY_TERMINATE_KHR
            | OP_RAY_QUERY_GENERATE_INTERSECTION_KHR
            | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR
            | OP_EMIT_MESH_TASKS_EXT
            | OP_SET_MESH_OUTPUTS_EXT => {
                for a in &mut self.ops {
                    f(a);
                }
                true
            }
            OP_ARRAY_LENGTH => {
                if self.ops.len() < 4 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                true
            }
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
            | OP_GROUP_NON_UNIFORM_I_ADD..=OP_GROUP_NON_UNIFORM_LOGICAL_XOR => {
                // Layout: [ResultType, Result, ExecutionScope, GroupOperation(literal), Value, (ClusterSize)]
                if self.ops.len() < 5 {
                    return false;
                }
                f(&mut self.ops[0]);
                f(&mut self.ops[2]);
                for a in self.ops.iter_mut().skip(4) {
                    f(a);
                }
                true
            }
            OP_PHI => {
                if self.ops.len() < 2 || (self.ops.len() % 2) != 0 {
                    return false;
                }
                f(&mut self.ops[0]);
                for a in self.ops.iter_mut().skip(2) {
                    f(a);
                }
                true
            }
            OP_EMIT_STREAM_VERTEX | OP_END_STREAM_PRIMITIVE => {
                if let Some(stream) = self.ops.get_mut(0) {
                    f(stream);
                }
                true
            }
            OP_IS_HELPER_INVOCATION_EXT => {
                if let Some(ty) = self.ops.get_mut(0) {
                    f(ty);
                }
                true
            }
            OP_IMAGE_SPARSE_TEXELS_RESIDENT
            | OP_FUNCTION_CALL
            | OP_IMAGE_TEXEL_POINTER
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            | OP_COMPOSITE_CONSTRUCT
            | OP_COPY_OBJECT
            | OP_TRANSPOSE
            | OP_SAMPLED_IMAGE
            | OP_IMAGE
            | OP_IMAGE_QUERY_SIZE_LOD
            | OP_IMAGE_QUERY_SIZE
            | OP_IMAGE_QUERY_LOD
            | OP_IMAGE_QUERY_LEVELS
            | OP_IMAGE_QUERY_SAMPLES
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_U_TO_F
            | OP_U_CONVERT
            | OP_S_CONVERT
            | OP_F_CONVERT
            | OP_CONVERT_PTR_TO_U
            | OP_CONVERT_U_TO_PTR
            | OP_BITCAST
            | OP_S_NEGATE
            | OP_F_NEGATE
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | OP_U_DIV
            | OP_S_DIV
            | OP_F_DIV
            | OP_U_MOD
            | OP_S_REM
            | OP_F_REM
            | OP_F_MOD
            | OP_VECTOR_TIMES_SCALAR
            | OP_MATRIX_TIMES_SCALAR
            | OP_VECTOR_TIMES_MATRIX
            | OP_MATRIX_TIMES_VECTOR
            | OP_MATRIX_TIMES_MATRIX
            | OP_DOT
            | OP_U_MUL_EXTENDED
            | OP_S_MUL_EXTENDED
            | OP_ANY
            | OP_ALL
            | OP_IS_NAN
            | OP_IS_INF
            | OP_LOGICAL_EQUAL
            | OP_LOGICAL_NOT_EQUAL
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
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
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_NOT
            | OP_BIT_FIELD_INSERT
            | OP_BIT_FIELD_S_EXTRACT
            | OP_BIT_FIELD_U_EXTRACT
            | OP_BIT_REVERSE
            | OP_BIT_COUNT
            | OP_DPDX
            | OP_DPDY
            | OP_FWIDTH
            | OP_DPDX_FINE
            | OP_DPDY_FINE
            | OP_DPDX_COARSE
            | OP_DPDY_COARSE
            | OP_FWIDTH_FINE
            | OP_FWIDTH_COARSE
            | OP_ATOMIC_LOAD
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE_WEAK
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
            | OP_ATOMIC_FLAG_TEST_AND_SET
            | OP_ATOMIC_F_ADD_EXT
            | OP_GROUP_NON_UNIFORM_ELECT
            | OP_GROUP_NON_UNIFORM_ALL
            | OP_GROUP_NON_UNIFORM_ANY
            | OP_GROUP_NON_UNIFORM_ALL_EQUAL
            | OP_GROUP_NON_UNIFORM_BROADCAST
            | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT
            | OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
            | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
            | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB
            | OP_GROUP_NON_UNIFORM_SHUFFLE
            | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
            | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
            | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            | OP_GROUP_NON_UNIFORM_QUAD_SWAP
            | OP_RAY_QUERY_PROCEED_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_REPORT_INTERSECTION_KHR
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
            | OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR => {
                if self.ops.len() < 2 {
                    return false;
                }
                f(&mut self.ops[0]);
                for a in self.ops.iter_mut().skip(2) {
                    f(a);
                }
                true
            }
            _ => false,
        }
    }

    fn visit_used_ids<F: FnMut(u32)>(&self, mut f: F) -> bool {
        let mut clone = self.clone();
        clone.visit_used_ids_mut(|id| f(*id))
    }

    fn is_pure_for_dce(&self) -> bool {
        matches!(
            self.op,
            OP_LOAD
                | OP_IMAGE_TEXEL_POINTER
                | OP_ACCESS_CHAIN
                | OP_IN_BOUNDS_ACCESS_CHAIN
                | OP_PTR_ACCESS_CHAIN
                | OP_ARRAY_LENGTH
                | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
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
                | OP_IMAGE_FETCH
                | OP_IMAGE_GATHER
                | OP_IMAGE_DREF_GATHER
                | OP_IMAGE
                | OP_IMAGE_QUERY_SIZE_LOD
                | OP_IMAGE_QUERY_SIZE
                | OP_IMAGE_QUERY_LOD
                | OP_IMAGE_QUERY_LEVELS
                | OP_IMAGE_QUERY_SAMPLES
                | OP_IMAGE_SPARSE_TEXELS_RESIDENT
                | OP_CONVERT_F_TO_U
                | OP_CONVERT_F_TO_S
                | OP_CONVERT_S_TO_F
                | OP_CONVERT_U_TO_F
                | OP_U_CONVERT
                | OP_S_CONVERT
                | OP_F_CONVERT
                | OP_CONVERT_PTR_TO_U
                | OP_CONVERT_U_TO_PTR
                | OP_BITCAST
                | OP_S_NEGATE
                | OP_F_NEGATE
                | OP_I_ADD
                | OP_F_ADD
                | OP_I_SUB
                | OP_F_SUB
                | OP_I_MUL
                | OP_F_MUL
                | OP_U_DIV
                | OP_S_DIV
                | OP_F_DIV
                | OP_U_MOD
                | OP_S_REM
                | OP_F_REM
                | OP_F_MOD
                | OP_VECTOR_TIMES_SCALAR
                | OP_MATRIX_TIMES_SCALAR
                | OP_VECTOR_TIMES_MATRIX
                | OP_MATRIX_TIMES_VECTOR
                | OP_MATRIX_TIMES_MATRIX
                | OP_DOT
                | OP_U_MUL_EXTENDED
                | OP_S_MUL_EXTENDED
                | OP_ANY
                | OP_ALL
                | OP_IS_NAN
                | OP_IS_INF
                | OP_LOGICAL_EQUAL
                | OP_LOGICAL_NOT_EQUAL
                | OP_LOGICAL_OR
                | OP_LOGICAL_AND
                | OP_LOGICAL_NOT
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
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_SHIFT_RIGHT_ARITHMETIC
                | OP_SHIFT_LEFT_LOGICAL
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_BITWISE_AND
                | OP_NOT
                | OP_BIT_FIELD_INSERT
                | OP_BIT_FIELD_S_EXTRACT
                | OP_BIT_FIELD_U_EXTRACT
                | OP_BIT_REVERSE
                | OP_BIT_COUNT
                | OP_DPDX
                | OP_DPDY
                | OP_FWIDTH
                | OP_DPDX_FINE
                | OP_DPDY_FINE
                | OP_DPDX_COARSE
                | OP_DPDY_COARSE
                | OP_FWIDTH_FINE
                | OP_FWIDTH_COARSE
                | OP_PHI
                | OP_EXT_INST
        )
    }

    fn is_pure_for_gvn(&self) -> bool {
        matches!(
            self.op,
            OP_ACCESS_CHAIN
                | OP_IN_BOUNDS_ACCESS_CHAIN
                | OP_PTR_ACCESS_CHAIN
                | OP_ARRAY_LENGTH
                | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                | OP_VECTOR_SHUFFLE
                | OP_COMPOSITE_CONSTRUCT
                | OP_COMPOSITE_EXTRACT
                | OP_COMPOSITE_INSERT
                | OP_COPY_OBJECT
                | OP_TRANSPOSE
                // Note: OP_SAMPLED_IMAGE is intentionally excluded from cross-block GVN/CSE:
                // SPIR-V requires every OpSampledImage to reside in the exact same basic block
                // as all of its consumers (VUID-StandaloneSpirv-OpSampledImage-06671).
                | OP_IMAGE
                | OP_IMAGE_QUERY_SAMPLES
                | OP_IMAGE_SPARSE_TEXELS_RESIDENT
                | OP_CONVERT_F_TO_U
                | OP_CONVERT_F_TO_S
                | OP_CONVERT_S_TO_F
                | OP_CONVERT_U_TO_F
                | OP_U_CONVERT
                | OP_S_CONVERT
                | OP_F_CONVERT
                | OP_CONVERT_PTR_TO_U
                | OP_CONVERT_U_TO_PTR
                | OP_BITCAST
                | OP_S_NEGATE
                | OP_F_NEGATE
                | OP_I_ADD
                | OP_F_ADD
                | OP_I_SUB
                | OP_F_SUB
                | OP_I_MUL
                | OP_F_MUL
                | OP_U_DIV
                | OP_S_DIV
                | OP_F_DIV
                | OP_U_MOD
                | OP_S_REM
                | OP_F_REM
                | OP_F_MOD
                | OP_VECTOR_TIMES_SCALAR
                | OP_MATRIX_TIMES_SCALAR
                | OP_VECTOR_TIMES_MATRIX
                | OP_MATRIX_TIMES_VECTOR
                | OP_MATRIX_TIMES_MATRIX
                | OP_DOT
                | OP_U_MUL_EXTENDED
                | OP_S_MUL_EXTENDED
                | OP_ANY
                | OP_ALL
                | OP_IS_NAN
                | OP_IS_INF
                | OP_LOGICAL_EQUAL
                | OP_LOGICAL_NOT_EQUAL
                | OP_LOGICAL_OR
                | OP_LOGICAL_AND
                | OP_LOGICAL_NOT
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
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_SHIFT_RIGHT_ARITHMETIC
                | OP_SHIFT_LEFT_LOGICAL
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_BITWISE_AND
                | OP_NOT
                | OP_BIT_FIELD_INSERT
                | OP_BIT_FIELD_S_EXTRACT
                | OP_BIT_FIELD_U_EXTRACT
                | OP_BIT_REVERSE
                | OP_BIT_COUNT
                | OP_EXT_INST
        )
    }

    fn is_terminator(&self) -> bool {
        matches!(
            self.op,
            OP_BRANCH
                | OP_BRANCH_CONDITIONAL
                | OP_SWITCH
                | OP_KILL
                | OP_RETURN
                | OP_IGNORE_INTERSECTION_KHR
                | OP_TERMINATE_RAY_KHR
                | OP_UNREACHABLE
                | OP_TERMINATE_INVOCATION
                | OP_EMIT_MESH_TASKS_EXT
        )
    }
}

#[derive(Debug, Clone)]
struct SpvBlock {
    label_id: u32,
    phis: Vec<SpvInst>,
    vars: Vec<SpvInst>,
    insts: Vec<SpvInst>,
    merge: Option<SpvInst>,
    term: SpvInst,
}

impl SpvBlock {
    fn successors(&self) -> Vec<u32> {
        match self.term.op {
            OP_BRANCH => self.term.ops.first().copied().into_iter().collect(),
            OP_BRANCH_CONDITIONAL => {
                if self.term.ops.len() >= 3 {
                    vec![self.term.ops[1], self.term.ops[2]]
                } else {
                    Vec::new()
                }
            }
            OP_SWITCH => {
                let Some(&default_lbl) = self.term.ops.get(1) else {
                    return Vec::new();
                };
                let mut out = vec![default_lbl];
                let mut i = 3usize;
                while i < self.term.ops.len() {
                    out.push(self.term.ops[i]);
                    i += 2;
                }
                out
            }
            _ => Vec::new(),
        }
    }
}

struct SpvFunction {
    header: SpvInst,
    params: Vec<SpvInst>,
    blocks: Vec<SpvBlock>,
}

struct SpvModule {
    version: u32,
    generator: u32,
    next_id: u32,
    caps: Vec<SpvInst>,
    exts: Vec<SpvInst>,
    ext_imports: Vec<SpvInst>,
    memory_model: Vec<SpvInst>,
    entry_points: Vec<SpvInst>,
    exec_modes: Vec<SpvInst>,
    debug: Vec<SpvInst>,
    decorations: Vec<SpvInst>,
    types_globals: Vec<SpvInst>,
    functions: Vec<SpvFunction>,
}

impl SpvModule {
    fn parse(words: &[u32]) -> Option<Self> {
        if words.len() < 5 || words[0] != SPIRV_MAGIC {
            return None;
        }
        let version = words[1];
        let generator = words[2];
        let mut next_id = words[3];
        if words[4] != 0 || next_id == 0 || next_id >= 0xFFFF_0000 {
            return None;
        }

        let mut insts = Vec::new();
        let mut idx = 5usize;
        let mut max_seen_id = 0u32;
        while idx < words.len() {
            let head = words[idx];
            let wc = (head >> 16) as usize;
            let op = (head & 0xFFFF) as u16;
            if wc == 0
                || idx.checked_add(wc).map_or(true, |end| end > words.len())
                || matches!(op, OP_INTERNAL_SLOT_LOAD | OP_INTERNAL_SLOT_STORE)
            {
                return None;
            }
            let ops = words[idx + 1..idx + wc].to_vec();
            let inst = SpvInst::new(op, ops);
            if !inst.visit_used_ids(|id| {
                max_seen_id = max_seen_id.max(id);
            }) {
                return None;
            }
            if let Some(rid) = inst.result_id() {
                max_seen_id = max_seen_id.max(rid);
            }
            insts.push(inst);
            idx += wc;
        }
        if max_seen_id >= 0xFFFF_0000 {
            return None;
        }
        next_id = next_id.max(max_seen_id.saturating_add(1));

        let mut caps = Vec::new();
        let mut exts = Vec::new();
        let mut ext_imports = Vec::new();
        let mut memory_model = Vec::new();
        let mut entry_points = Vec::new();
        let mut exec_modes = Vec::new();
        let mut debug = Vec::new();
        let mut decorations = Vec::new();
        let mut types_globals = Vec::new();
        let mut functions = Vec::new();

        let mut cur = 0usize;
        while cur < insts.len() && insts[cur].op != OP_FUNCTION {
            let inst = insts[cur].clone();
            match inst.op {
                OP_CAPABILITY => caps.push(inst),
                OP_EXTENSION => exts.push(inst),
                OP_EXT_INST_IMPORT => ext_imports.push(inst),
                OP_MEMORY_MODEL => memory_model.push(inst),
                OP_ENTRY_POINT => entry_points.push(inst),
                OP_EXECUTION_MODE => exec_modes.push(inst),
                OP_SOURCE_CONTINUED | OP_SOURCE | OP_SOURCE_EXTENSION | OP_MODULE_PROCESSED
                | OP_NAME | OP_MEMBER_NAME => debug.push(inst),
                OP_DECORATE
                | OP_MEMBER_DECORATE
                | OP_DECORATION_GROUP
                | OP_GROUP_DECORATE
                | OP_GROUP_MEMBER_DECORATE
                | OP_DECORATE_ID
                | OP_DECORATE_STRING
                | OP_MEMBER_DECORATE_STRING => decorations.push(inst),
                _ => types_globals.push(inst),
            }
            cur += 1;
        }

        while cur < insts.len() {
            if insts[cur].op != OP_FUNCTION {
                return None;
            }
            let header = insts[cur].clone();
            cur += 1;
            let mut params = Vec::new();
            while cur < insts.len() && insts[cur].op == OP_FUNCTION_PARAMETER {
                params.push(insts[cur].clone());
                cur += 1;
            }
            let mut blocks = Vec::new();
            let mut seen_labels = BTreeSet::new();
            while cur < insts.len() && insts[cur].op != OP_FUNCTION_END {
                if insts[cur].op != OP_LABEL || insts[cur].ops.is_empty() {
                    return None;
                }
                let label_id = insts[cur].ops[0];
                if !seen_labels.insert(label_id) {
                    return None;
                }
                cur += 1;
                let mut phis = Vec::new();
                while cur < insts.len() && insts[cur].op == OP_PHI {
                    phis.push(insts[cur].clone());
                    cur += 1;
                }
                let mut vars = Vec::new();
                while cur < insts.len() && insts[cur].op == OP_VARIABLE {
                    vars.push(insts[cur].clone());
                    cur += 1;
                }
                let mut body = Vec::new();
                let mut merge = None;
                while cur < insts.len() && !insts[cur].is_terminator() {
                    if matches!(insts[cur].op, OP_LABEL | OP_FUNCTION | OP_FUNCTION_END) {
                        return None;
                    }
                    if insts[cur].op == OP_SELECTION_MERGE || insts[cur].op == OP_LOOP_MERGE {
                        merge = Some(insts[cur].clone());
                    } else {
                        body.push(insts[cur].clone());
                    }
                    cur += 1;
                }
                if cur >= insts.len() || !insts[cur].is_terminator() {
                    return None;
                }
                let term = insts[cur].clone();
                cur += 1;
                blocks.push(SpvBlock {
                    label_id,
                    phis,
                    vars,
                    insts: body,
                    merge,
                    term,
                });
            }
            if cur >= insts.len() || insts[cur].op != OP_FUNCTION_END {
                return None;
            }
            cur += 1;
            functions.push(SpvFunction {
                header,
                params,
                blocks,
            });
        }

        Some(Self {
            version,
            generator,
            next_id,
            caps,
            exts,
            ext_imports,
            memory_model,
            entry_points,
            exec_modes,
            debug,
            decorations,
            types_globals,
            functions,
        })
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn encode(self) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, self.version, self.generator, self.next_id, 0];

        let push = |out: &mut Vec<u32>, inst: &SpvInst| {
            let wc = (inst.ops.len() + 1) as u32;
            out.push((wc << 16) | u32::from(inst.op));
            out.extend_from_slice(&inst.ops);
        };

        for inst in &self.caps {
            push(&mut out, inst);
        }
        for inst in &self.exts {
            push(&mut out, inst);
        }
        for inst in &self.ext_imports {
            push(&mut out, inst);
        }
        for inst in &self.memory_model {
            push(&mut out, inst);
        }
        for inst in &self.entry_points {
            push(&mut out, inst);
        }
        for inst in &self.exec_modes {
            push(&mut out, inst);
        }
        for inst in &self.debug {
            push(&mut out, inst);
        }
        for inst in &self.decorations {
            push(&mut out, inst);
        }
        for inst in &self.types_globals {
            push(&mut out, inst);
        }
        for f in &self.functions {
            push(&mut out, &f.header);
            for p in &f.params {
                push(&mut out, p);
            }
            for b in &f.blocks {
                push(&mut out, &SpvInst::new(OP_LABEL, vec![b.label_id]));
                for phi in &b.phis {
                    push(&mut out, phi);
                }
                for v in &b.vars {
                    push(&mut out, v);
                }
                for inst in &b.insts {
                    push(&mut out, inst);
                }
                if let Some(m) = &b.merge {
                    push(&mut out, m);
                }
                push(&mut out, &b.term);
            }
            push(&mut out, &SpvInst::new(OP_FUNCTION_END, Vec::new()));
        }
        out
    }
}

#[derive(Debug, Clone)]
struct TypeInfo {
    op: u16,
    scalar_or_elem: u32,
    width_or_count: u32,
    signed: u32,
}

#[derive(Debug, Clone, Copy)]
enum ConstVal {
    Bool(bool),
    Scalar32 { ty: u32, bits: u32 },
}

struct ModuleTables {
    types: HashMap<u32, TypeInfo>,
    id_types: HashMap<u32, u32>,
    consts: HashMap<u32, ConstVal>,
    const_lookup: HashMap<(u32, u32), u32>, // (ty, bits) -> const_id
    const_composites: HashMap<u32, Vec<u32>>,
    const_composite_lookup: HashMap<(u32, Vec<u32>), u32>,
    const_nulls: BTreeSet<u32>,
    bool_consts: (Option<u32>, Option<u32>),
    undef_lookup: HashMap<u32, u32>, // ty -> undef_id
    global_var_sc: HashMap<u32, u32>,
    decorated_ids: HashSetWrapper,
    protected_ids: BTreeSet<u32>,
    has_ssbo_write: bool,
    has_coherent_or_volatile: bool,
    glsl_ext_id: Option<u32>,
    t_bool: Option<u32>,
}

#[derive(Default)]
struct HashSetWrapper {
    non_uniform: BTreeSet<u32>,
    any_dec: BTreeSet<u32>,
}

impl ModuleTables {
    fn build(m: &SpvModule) -> Self {
        let mut types = HashMap::new();
        let mut id_types = HashMap::new();
        let mut consts = HashMap::new();
        let mut const_lookup = HashMap::new();
        let mut const_composites = HashMap::new();
        let mut const_composite_lookup = HashMap::new();
        let mut const_nulls = BTreeSet::new();
        let mut bool_consts = (None, None);
        let mut undef_lookup = HashMap::new();
        let mut global_var_sc = HashMap::new();
        let mut decorated_ids = HashSetWrapper::default();
        let mut protected_ids = BTreeSet::new();
        let mut has_coherent_or_volatile = false;
        let mut has_bda = false;
        let mut t_bool = None;

        for d in &m.decorations {
            if matches!(
                d.op,
                OP_DECORATE
                    | OP_MEMBER_DECORATE
                    | OP_DECORATE_ID
                    | OP_DECORATE_STRING
                    | OP_MEMBER_DECORATE_STRING
            ) && !d.ops.is_empty()
            {
                protected_ids.insert(d.ops[0]);
            }
            if d.op == OP_DECORATE && !d.ops.is_empty() {
                decorated_ids.any_dec.insert(d.ops[0]);
                match d.ops.get(1).copied() {
                    Some(DEC_NON_UNIFORM) => {
                        decorated_ids.non_uniform.insert(d.ops[0]);
                    }
                    Some(DEC_COHERENT | DEC_VOLATILE) => {
                        has_coherent_or_volatile = true;
                    }
                    _ => {}
                }
            } else if d.op == OP_MEMBER_DECORATE
                && matches!(d.ops.get(2).copied(), Some(DEC_COHERENT | DEC_VOLATILE))
            {
                has_coherent_or_volatile = true;
            } else if matches!(d.op, OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE) {
                for &target in d.ops.iter().skip(1) {
                    protected_ids.insert(target);
                }
            }
        }
        for dbg in &m.debug {
            if matches!(dbg.op, OP_NAME | OP_MEMBER_NAME) {
                if let Some(&target) = dbg.ops.first() {
                    protected_ids.insert(target);
                }
            }
        }
        for ep in &m.entry_points {
            let mut i = 2usize;
            while i < ep.ops.len() {
                let w = ep.ops[i];
                i += 1;
                if (w & 0xFF) == 0
                    || (w & 0xFF00) == 0
                    || (w & 0xFF_0000) == 0
                    || (w & 0xFF00_0000) == 0
                {
                    break;
                }
            }
            for &iface_id in ep.ops.iter().skip(i) {
                protected_ids.insert(iface_id);
            }
        }

        let glsl_ext_id = m.ext_imports.iter().find_map(|inst| {
            if inst.ops.len() >= 4 && inst.ops[1] == 0x4C53_4C47
            // "GLSL"
            {
                Some(inst.ops[0])
            } else {
                None
            }
        });

        for inst in &m.types_globals {
            match inst.op {
                OP_TYPE_BOOL if !inst.ops.is_empty() => {
                    let id = inst.ops[0];
                    t_bool.get_or_insert(id);
                    types.insert(
                        id,
                        TypeInfo {
                            op: OP_TYPE_BOOL,
                            scalar_or_elem: 0,
                            width_or_count: 1,
                            signed: 0,
                        },
                    );
                }
                OP_TYPE_INT if inst.ops.len() >= 3 => {
                    let id = inst.ops[0];
                    let width = inst.ops[1];
                    let signed = inst.ops[2];
                    types.insert(
                        id,
                        TypeInfo {
                            op: OP_TYPE_INT,
                            scalar_or_elem: 0,
                            width_or_count: width,
                            signed,
                        },
                    );
                }
                OP_TYPE_FLOAT if inst.ops.len() >= 2 => {
                    let id = inst.ops[0];
                    let width = inst.ops[1];
                    types.insert(
                        id,
                        TypeInfo {
                            op: OP_TYPE_FLOAT,
                            scalar_or_elem: 0,
                            width_or_count: width,
                            signed: 0,
                        },
                    );
                }
                OP_TYPE_VECTOR if inst.ops.len() >= 3 && (2..=16).contains(&inst.ops[2]) => {
                    let id = inst.ops[0];
                    types.insert(
                        id,
                        TypeInfo {
                            op: OP_TYPE_VECTOR,
                            scalar_or_elem: inst.ops[1],
                            width_or_count: inst.ops[2],
                            signed: 0,
                        },
                    );
                }
                OP_TYPE_POINTER if inst.ops.len() >= 3 => {
                    let id = inst.ops[0];
                    if inst.ops[1] == SC_PHYSICAL_STORAGE_BUFFER {
                        has_bda = true;
                    }
                    types.insert(
                        id,
                        TypeInfo {
                            op: OP_TYPE_POINTER,
                            scalar_or_elem: inst.ops[2],
                            width_or_count: 0,
                            signed: 0,
                        },
                    );
                }
                OP_CONSTANT_TRUE if inst.ops.len() >= 2 => {
                    let ty = inst.ops[0];
                    let id = inst.ops[1];
                    id_types.insert(id, ty);
                    consts.insert(id, ConstVal::Bool(true));
                    bool_consts.1.get_or_insert(id);
                }
                OP_CONSTANT_FALSE if inst.ops.len() >= 2 => {
                    let ty = inst.ops[0];
                    let id = inst.ops[1];
                    id_types.insert(id, ty);
                    consts.insert(id, ConstVal::Bool(false));
                    bool_consts.0.get_or_insert(id);
                }
                OP_CONSTANT if inst.ops.len() >= 3 => {
                    let ty = inst.ops[0];
                    let id = inst.ops[1];
                    id_types.insert(id, ty);
                    if inst.ops.len() == 3 {
                        let bits = inst.ops[2];
                        if types.get(&ty).is_some_and(|t| {
                            matches!(t.op, OP_TYPE_INT | OP_TYPE_FLOAT) && t.width_or_count == 32
                        }) {
                            consts.insert(id, ConstVal::Scalar32 { ty, bits });
                            const_lookup.entry((ty, bits)).or_insert(id);
                        }
                    }
                }
                OP_CONSTANT_COMPOSITE if inst.ops.len() >= 3 => {
                    let ty = inst.ops[0];
                    let id = inst.ops[1];
                    let elems = inst.ops[2..].to_vec();
                    id_types.insert(id, ty);
                    const_composite_lookup
                        .entry((ty, elems.clone()))
                        .or_insert(id);
                    const_composites.insert(id, elems);
                }
                OP_CONSTANT_NULL if inst.ops.len() == 2 => {
                    let ty = inst.ops[0];
                    let id = inst.ops[1];
                    id_types.insert(id, ty);
                    const_nulls.insert(id);
                }
                OP_UNDEF if inst.ops.len() >= 2 => {
                    let ty = inst.ops[0];
                    let id = inst.ops[1];
                    id_types.insert(id, ty);
                    undef_lookup.entry(ty).or_insert(id);
                }
                OP_VARIABLE if inst.ops.len() >= 3 => {
                    let ty = inst.ops[0];
                    let id = inst.ops[1];
                    let sc = inst.ops[2];
                    id_types.insert(id, ty);
                    global_var_sc.insert(id, sc);
                }
                _ => {
                    if let (Some(ty), Some(id)) = (inst.type_id(), inst.result_id()) {
                        id_types.insert(id, ty);
                    }
                }
            }
        }

        let mut has_ssbo_write = has_bda;
        for f in &m.functions {
            for p in &f.params {
                if let (Some(ty), Some(id)) = (p.type_id(), p.result_id()) {
                    id_types.insert(id, ty);
                }
            }
            for b in &f.blocks {
                for v in &b.vars {
                    if let (Some(ty), Some(id)) = (v.type_id(), v.result_id()) {
                        id_types.insert(id, ty);
                    }
                }
                for phi in &b.phis {
                    if let (Some(ty), Some(id)) = (phi.type_id(), phi.result_id()) {
                        id_types.insert(id, ty);
                    }
                }
                for inst in &b.insts {
                    if let (Some(ty), Some(id)) = (inst.type_id(), inst.result_id()) {
                        id_types.insert(id, ty);
                    }
                    if matches!(
                        inst.op,
                        OP_STORE
                            | OP_CONTROL_BARRIER
                            | OP_MEMORY_BARRIER
                            | OP_BEGIN_INVOCATION_INTERLOCK_EXT
                            | OP_END_INVOCATION_INTERLOCK_EXT
                            | OP_FUNCTION_CALL
                            | OP_ATOMIC_FLAG_TEST_AND_SET
                            | OP_ATOMIC_FLAG_CLEAR
                            | OP_ATOMIC_F_ADD_EXT
                            | OP_TRACE_RAY_KHR
                            | OP_EXECUTE_CALLABLE_KHR
                            | OP_IGNORE_INTERSECTION_KHR
                            | OP_TERMINATE_RAY_KHR
                            | OP_REPORT_INTERSECTION_KHR
                            | OP_RAY_QUERY_INITIALIZE_KHR
                            | OP_RAY_QUERY_TERMINATE_KHR
                            | OP_RAY_QUERY_GENERATE_INTERSECTION_KHR
                            | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR
                            | OP_RAY_QUERY_PROCEED_KHR
                            | OP_SET_MESH_OUTPUTS_EXT
                    ) || (OP_ATOMIC_LOAD..=OP_ATOMIC_XOR).contains(&inst.op)
                    {
                        if inst.op == OP_STORE {
                            if let Some(&ptr) = inst.ops.first() {
                                // Only Function-scope stores can't alias SSBOs; anything else might.
                                let is_fn_var = f.blocks.first().is_some_and(|eb| {
                                    eb.vars.iter().any(|v| v.result_id() == Some(ptr))
                                });
                                if !is_fn_var {
                                    has_ssbo_write = true;
                                }
                            } else {
                                has_ssbo_write = true;
                            }
                        } else {
                            has_ssbo_write = true;
                        }
                    }
                }
            }
        }

        Self {
            types,
            id_types,
            consts,
            const_lookup,
            const_composites,
            const_composite_lookup,
            const_nulls,
            bool_consts,
            undef_lookup,
            global_var_sc,
            decorated_ids,
            protected_ids,
            has_ssbo_write,
            has_coherent_or_volatile,
            glsl_ext_id,
            t_bool,
        }
    }

    fn is_32bit_scalar(&self, ty: u32) -> bool {
        self.types
            .get(&ty)
            .is_some_and(|t| matches!(t.op, OP_TYPE_INT | OP_TYPE_FLOAT) && t.width_or_count == 32)
    }

    fn is_32bit_int_scalar(&self, ty: u32) -> bool {
        self.types
            .get(&ty)
            .is_some_and(|t| t.op == OP_TYPE_INT && t.width_or_count == 32)
    }

    fn is_32bit_float_scalar(&self, ty: u32) -> bool {
        self.types
            .get(&ty)
            .is_some_and(|t| t.op == OP_TYPE_FLOAT && t.width_or_count == 32)
    }

    fn vec_elem_ty(&self, ty: u32) -> Option<u32> {
        let info = self.types.get(&ty)?;
        (info.op == OP_TYPE_VECTOR).then_some(info.scalar_or_elem)
    }

    fn vec_len_of_id(&self, id: u32) -> Option<usize> {
        let ty = self.id_types.get(&id).copied()?;
        let info = self.types.get(&ty)?;
        (info.op == OP_TYPE_VECTOR).then_some(info.width_or_count as usize)
    }

    fn is_constant_id(&self, id: u32) -> bool {
        self.consts.contains_key(&id)
            || self.const_composites.contains_key(&id)
            || self.const_nulls.contains(&id)
    }

    fn get_or_create_scalar_zero(&mut self, m: &mut SpvModule, ty: u32) -> Option<u32> {
        let info = self.types.get(&ty)?;
        match info.op {
            OP_TYPE_BOOL => self.get_or_create_bool_const(m, false),
            OP_TYPE_INT | OP_TYPE_FLOAT if info.width_or_count == 32 => {
                Some(self.get_or_create_const_32(m, ty, 0))
            }
            _ => None,
        }
    }

    fn get_or_create_const_composite(
        &mut self,
        m: &mut SpvModule,
        ty: u32,
        elems: &[u32],
    ) -> Option<u32> {
        if elems.is_empty() || !elems.iter().all(|e| self.is_constant_id(*e)) {
            return None;
        }
        let key = (ty, elems.to_vec());
        if let Some(&id) = self.const_composite_lookup.get(&key) {
            return Some(id);
        }
        let id = m.alloc();
        let mut ops = Vec::with_capacity(2 + elems.len());
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(elems);
        m.types_globals
            .push(SpvInst::new(OP_CONSTANT_COMPOSITE, ops));
        self.const_composite_lookup.insert(key, id);
        self.const_composites.insert(id, elems.to_vec());
        self.id_types.insert(id, ty);
        Some(id)
    }

    fn get_or_create_const_32(&mut self, m: &mut SpvModule, ty: u32, bits: u32) -> u32 {
        if let Some(&id) = self.const_lookup.get(&(ty, bits)) {
            return id;
        }
        let id = m.alloc();
        m.types_globals
            .push(SpvInst::new(OP_CONSTANT, vec![ty, id, bits]));
        self.const_lookup.insert((ty, bits), id);
        self.consts.insert(id, ConstVal::Scalar32 { ty, bits });
        self.id_types.insert(id, ty);
        id
    }

    fn get_or_create_bool_const(&mut self, m: &mut SpvModule, val: bool) -> Option<u32> {
        let existing = if val {
            self.bool_consts.1
        } else {
            self.bool_consts.0
        };
        if let Some(id) = existing {
            return Some(id);
        }
        let t_bool = self.t_bool?;
        let id = m.alloc();
        let op = if val {
            OP_CONSTANT_TRUE
        } else {
            OP_CONSTANT_FALSE
        };
        m.types_globals.push(SpvInst::new(op, vec![t_bool, id]));
        self.consts.insert(id, ConstVal::Bool(val));
        self.id_types.insert(id, t_bool);
        if val {
            self.bool_consts.1 = Some(id);
        } else {
            self.bool_consts.0 = Some(id);
        }
        Some(id)
    }

    fn get_or_create_undef(&mut self, m: &mut SpvModule, ty: u32) -> u32 {
        if let Some(&id) = self.undef_lookup.get(&ty) {
            return id;
        }
        let id = m.alloc();
        m.types_globals.push(SpvInst::new(OP_UNDEF, vec![ty, id]));
        self.undef_lookup.insert(ty, id);
        self.id_types.insert(id, ty);
        id
    }
}

struct CfgInfo {
    succs: Vec<Vec<usize>>,
    rpo_order: Vec<usize>,
    rpo_num: Vec<usize>,
    idom: Vec<usize>,
    dom_children: Vec<Vec<usize>>,
    dom_frontier: Vec<Vec<usize>>,
}

impl CfgInfo {
    fn compute(blocks: &[SpvBlock]) -> Self {
        let n = blocks.len();
        if n == 0 {
            return Self {
                succs: Vec::new(),
                rpo_order: Vec::new(),
                rpo_num: Vec::new(),
                idom: Vec::new(),
                dom_children: Vec::new(),
                dom_frontier: Vec::new(),
            };
        }
        let label_to_idx: HashMap<u32, usize> = blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label_id, i))
            .collect();

        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];
        for (i, b) in blocks.iter().enumerate() {
            for s_lbl in b.successors() {
                if let Some(&si) = label_to_idx.get(&s_lbl) {
                    if !succs[i].contains(&si) {
                        succs[i].push(si);
                        preds[si].push(i);
                    }
                }
            }
        }

        // Compute RPO via iterative DFS from block 0.
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((u, next_s)) = stack.last_mut() {
            let u_val = *u;
            if *next_s < succs[u_val].len() {
                let v = succs[u_val][*next_s];
                *next_s += 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                post.push(u_val);
                stack.pop();
            }
        }
        post.reverse();
        let rpo_order = post;
        let mut rpo_num = vec![usize::MAX; n];
        for (pos, &b) in rpo_order.iter().enumerate() {
            rpo_num[b] = pos;
        }

        // Cooper-Harvey-Kennedy iterative dominators.
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let intersect = |mut b1: usize, mut b2: usize, idom: &[usize]| -> usize {
            let mut steps = 0usize;
            while b1 != b2 {
                if b1 == usize::MAX || b2 == usize::MAX || steps > n {
                    return 0;
                }
                while rpo_num[b1] > rpo_num[b2] {
                    b1 = idom[b1];
                    steps += 1;
                    if b1 == usize::MAX || steps > n {
                        return 0;
                    }
                }
                while rpo_num[b2] > rpo_num[b1] {
                    b2 = idom[b2];
                    steps += 1;
                    if b2 == usize::MAX || steps > n {
                        return 0;
                    }
                }
            }
            b1
        };

        let max_dom_iters = n.saturating_mul(2).max(16);
        for _ in 0..max_dom_iters {
            let mut changed = false;
            for &b in rpo_order.iter().skip(1) {
                let mut new_idom = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] != usize::MAX {
                        new_idom = if new_idom == usize::MAX {
                            p
                        } else {
                            intersect(p, new_idom, &idom)
                        };
                    }
                }
                if new_idom != usize::MAX && idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut dom_children = vec![Vec::new(); n];
        for &b in rpo_order.iter().skip(1) {
            if idom[b] != usize::MAX && idom[b] != b {
                dom_children[idom[b]].push(b);
            }
        }

        let mut dom_frontier = vec![Vec::new(); n];
        for &b in &rpo_order {
            if preds[b].len() >= 2 {
                for &p in &preds[b] {
                    let mut runner = p;
                    let mut steps = 0usize;
                    while runner != usize::MAX && runner != idom[b] && steps < n {
                        if !dom_frontier[runner].contains(&b) {
                            dom_frontier[runner].push(b);
                        }
                        if runner == 0 {
                            break;
                        }
                        runner = idom[runner];
                        steps += 1;
                    }
                }
            }
        }

        Self {
            succs,
            rpo_order,
            rpo_num,
            idom,
            dom_children,
            dom_frontier,
        }
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a >= self.idom.len() || b >= self.idom.len() {
            return false;
        }
        if self.rpo_num[a] == usize::MAX || self.rpo_num[b] == usize::MAX {
            return false;
        }
        let mut steps = 0usize;
        while b != a {
            let next = self.idom[b];
            if next == usize::MAX || next == b || steps >= self.idom.len() {
                return false;
            }
            b = next;
            steps += 1;
        }
        true
    }

    fn dom_lca(&self, mut a: usize, mut b: usize) -> Option<usize> {
        if a >= self.idom.len() || b >= self.idom.len() {
            return None;
        }
        if self.rpo_num[a] == usize::MAX || self.rpo_num[b] == usize::MAX {
            return None;
        }
        let max_steps = self.idom.len();
        let mut steps = 0usize;
        while a != b {
            while self.rpo_num[a] > self.rpo_num[b] {
                let next = self.idom[a];
                if next == usize::MAX || next == a || steps >= max_steps {
                    return None;
                }
                a = next;
                steps += 1;
            }
            while self.rpo_num[b] > self.rpo_num[a] {
                let next = self.idom[b];
                if next == usize::MAX || next == b || steps >= max_steps {
                    return None;
                }
                b = next;
                steps += 1;
            }
        }
        Some(a)
    }
}

fn prune_unreachable_blocks(f: &mut SpvFunction) {
    if f.blocks.is_empty() {
        return;
    }
    let label_to_idx: HashMap<u32, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label_id, i))
        .collect();

    let mut reachable = vec![false; f.blocks.len()];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for s_lbl in f.blocks[u].successors() {
            if let Some(&v) = label_to_idx.get(&s_lbl) {
                if !reachable[v] {
                    reachable[v] = true;
                    stack.push(v);
                }
            }
        }
    }

    // Any merge/continue target referenced by a reachable block's OpSelectionMerge/OpLoopMerge
    // must remain in the function (with an empty OpReturn block if it had no reachable preds,
    // or preserving OpBranch header for unreachable OpLoopMerge continue targets).
    let mut merge_required = vec![false; f.blocks.len()];
    let mut loop_continue_header: HashMap<usize, u32> = HashMap::new();
    for (i, b) in f.blocks.iter().enumerate() {
        if !reachable[i] {
            continue;
        }
        if let Some(m) = &b.merge {
            if let Some(&idx) = m.ops.first().and_then(|lbl| label_to_idx.get(lbl)) {
                merge_required[idx] = true;
            }
            if m.op == OP_LOOP_MERGE {
                if let Some(&c_idx) = m.ops.get(1).and_then(|lbl| label_to_idx.get(lbl)) {
                    merge_required[c_idx] = true;
                    loop_continue_header.insert(c_idx, b.label_id);
                }
            }
        }
    }

    // Build exact incoming predecessor sets from reachable blocks so stale OpPhi edges
    // left behind by folded OpBranchConditional terminators are removed even when the
    // untaken target remains reachable through another path.
    let mut actual_preds: HashMap<u32, BTreeSet<u32>> = HashMap::new();
    for (i, b) in f.blocks.iter().enumerate() {
        if !reachable[i] {
            continue;
        }
        for s_lbl in b.successors() {
            actual_preds.entry(s_lbl).or_default().insert(b.label_id);
        }
    }

    let mut kept = Vec::with_capacity(f.blocks.len());
    for (i, mut b) in f.blocks.drain(..).enumerate() {
        if reachable[i] {
            // Filter OpPhi incoming edges to actual reachable CFG predecessors only.
            let preds = actual_preds.get(&b.label_id);
            for phi in &mut b.phis {
                let mut new_ops = vec![phi.ops[0], phi.ops[1]];
                let mut k = 2usize;
                while k + 1 < phi.ops.len() {
                    if preds.is_some_and(|p| p.contains(&phi.ops[k + 1])) {
                        new_ops.push(phi.ops[k]);
                        new_ops.push(phi.ops[k + 1]);
                    }
                    k += 2;
                }
                phi.ops = new_ops;
            }
            kept.push(b);
        } else if merge_required[i] {
            let term = if let Some(&hdr_lbl) = loop_continue_header.get(&i) {
                SpvInst::new(OP_BRANCH, vec![hdr_lbl])
            } else {
                SpvInst::new(OP_RETURN, Vec::new())
            };
            kept.push(SpvBlock {
                label_id: b.label_id,
                phis: Vec::new(),
                vars: Vec::new(),
                insts: Vec::new(),
                merge: None,
                term,
            });
        }
    }
    f.blocks = kept;
}

fn replace_ids_in_function(f: &mut SpvFunction, map: &HashMap<u32, u32>) {
    if map.is_empty() {
        return;
    }
    let resolve = |id: &mut u32| {
        *id = resolve_id_chain(map, *id);
    };
    for b in &mut f.blocks {
        for phi in &mut b.phis {
            phi.visit_used_ids_mut(resolve);
        }
        for inst in &mut b.insts {
            inst.visit_used_ids_mut(resolve);
        }
        if let Some(m) = &mut b.merge {
            m.visit_used_ids_mut(resolve);
        }
        b.term.visit_used_ids_mut(resolve);
    }
}

fn promote_function_vars_mem2reg(m: &mut SpvModule, tbl: &mut ModuleTables, f_idx: usize) {
    let f = &mut m.functions[f_idx];
    if f.blocks.is_empty() || f.blocks[0].vars.is_empty() {
        return;
    }

    // Identify promotable Function-scope OpVariables in block 0.
    // Candidate: non-decorated, pointee is 32-bit scalar/bool OR 2..4-element vector of scalar/bool,
    // and every use in the function is whole-variable OpLoad(pointee_ty) or OpStore(ptr, val).
    let mut candidate_vars: BTreeMap<u32, (u32, u32, usize)> = BTreeMap::new(); // var_id -> (pointee_ty, elem_ty, lanes)
    for v in &f.blocks[0].vars {
        if v.op != OP_VARIABLE || v.ops.len() != 3 || v.ops[2] != SC_FUNCTION {
            continue;
        }
        let ptr_ty = v.ops[0];
        let var_id = v.ops[1];
        if tbl.decorated_ids.any_dec.contains(&var_id) {
            continue;
        }
        let Some(ptr_info) = tbl.types.get(&ptr_ty) else {
            continue;
        };
        if ptr_info.op != OP_TYPE_POINTER {
            continue;
        }
        let pointee_ty = ptr_info.scalar_or_elem;
        let Some(pt_info) = tbl.types.get(&pointee_ty) else {
            continue;
        };
        match pt_info.op {
            OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_BOOL => {
                candidate_vars.insert(var_id, (pointee_ty, pointee_ty, 1));
            }
            OP_TYPE_VECTOR if (2..=4).contains(&pt_info.width_or_count) => {
                let elem_ty = pt_info.scalar_or_elem;
                if tbl
                    .types
                    .get(&elem_ty)
                    .is_some_and(|e| matches!(e.op, OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_BOOL))
                {
                    candidate_vars.insert(
                        var_id,
                        (pointee_ty, elem_ty, pt_info.width_or_count as usize),
                    );
                }
            }
            _ => {}
        }
    }

    if candidate_vars.is_empty() {
        return;
    }

    // Disqualify any variable that has non-Load/Store uses or mismatched Load/Store.
    let mut bad_vars = BTreeSet::new();
    for b in &f.blocks {
        for v in &b.vars {
            if let Some(init) = v.ops.get(3) {
                if candidate_vars.contains_key(init) {
                    bad_vars.insert(*init);
                }
            }
        }
        for phi in &b.phis {
            let _ = phi.visit_used_ids(|id| {
                if candidate_vars.contains_key(&id) {
                    bad_vars.insert(id);
                }
            });
        }
        for inst in &b.insts {
            if inst.op == OP_LOAD && inst.ops.len() == 3 {
                let load_id = inst.ops[1];
                let var_id = inst.ops[2];
                if let Some(&(pointee_ty, _, _)) = candidate_vars.get(&var_id) {
                    if inst.ops[0] != pointee_ty || tbl.decorated_ids.any_dec.contains(&load_id) {
                        bad_vars.insert(var_id);
                    }
                    continue;
                }
            } else if inst.op == OP_STORE && inst.ops.len() == 2 {
                let var_id = inst.ops[0];
                let val_id = inst.ops[1];
                if candidate_vars.contains_key(&val_id) {
                    bad_vars.insert(val_id);
                }
                if candidate_vars.contains_key(&var_id) {
                    continue;
                }
            }
            let _ = inst.visit_used_ids(|id| {
                if candidate_vars.contains_key(&id) {
                    bad_vars.insert(id);
                }
            });
        }
        if let Some(m) = &b.merge {
            let _ = m.visit_used_ids(|id| {
                if candidate_vars.contains_key(&id) {
                    bad_vars.insert(id);
                }
            });
        }
        let _ = b.term.visit_used_ids(|id| {
            if candidate_vars.contains_key(&id) {
                bad_vars.insert(id);
            }
        });
    }

    for bad in bad_vars {
        candidate_vars.remove(&bad);
    }
    if candidate_vars.is_empty() {
        return;
    }

    // Assign scalar slot indices: (var_id, lane) -> slot_idx.
    let mut slot_types: Vec<u32> = Vec::new();
    let mut var_slot_base: HashMap<u32, (usize, usize, u32)> = HashMap::new(); // var_id -> (base_slot, lanes, vec_ty)
    for (&var_id, &(pointee_ty, elem_ty, lanes)) in &candidate_vars {
        let base = slot_types.len();
        for _ in 0..lanes {
            slot_types.push(elem_ty);
        }
        var_slot_base.insert(var_id, (base, lanes, pointee_ty));
    }

    // Track OpCompositeConstruct components and OpLoad uses for scalarization.
    let mut construct_args: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut load_extracts: HashMap<u32, Vec<(u32, usize)>> = HashMap::new(); // load_id -> [(ext_id, lane)]
    let mut load_has_other_use: BTreeSet<u32> = BTreeSet::new();
    let mut promoted_vec_loads: HashMap<u32, (u32, usize, usize, u32)> = HashMap::new(); // load_id -> (var_id, base_slot, lanes, vec_ty)

    for b in &f.blocks {
        for inst in &b.insts {
            if inst.op == OP_COMPOSITE_CONSTRUCT && inst.ops.len() >= 4 {
                construct_args.insert(inst.ops[1], inst.ops[2..].to_vec());
            } else if inst.op == OP_LOAD && inst.ops.len() == 3 {
                if let Some(&(base, lanes, vec_ty)) = var_slot_base.get(&inst.ops[2]) {
                    if lanes > 1 {
                        promoted_vec_loads.insert(inst.ops[1], (inst.ops[2], base, lanes, vec_ty));
                    }
                }
            }
        }
    }

    for b in &f.blocks {
        for phi in &b.phis {
            let _ = phi.visit_used_ids(|id| {
                if promoted_vec_loads.contains_key(&id) {
                    load_has_other_use.insert(id);
                }
            });
        }
        for inst in &b.insts {
            if inst.op == OP_COMPOSITE_EXTRACT && inst.ops.len() == 4 {
                let comp = inst.ops[2];
                if let Some(&(_, _, lanes, _)) = promoted_vec_loads.get(&comp) {
                    let lane = inst.ops[3] as usize;
                    if lane < lanes {
                        load_extracts
                            .entry(comp)
                            .or_default()
                            .push((inst.ops[1], lane));
                        continue;
                    }
                }
            }
            let _ = inst.visit_used_ids(|id| {
                if promoted_vec_loads.contains_key(&id) {
                    load_has_other_use.insert(id);
                }
            });
        }
        let _ = b.term.visit_used_ids(|id| {
            if promoted_vec_loads.contains_key(&id) {
                load_has_other_use.insert(id);
            }
        });
    }

    // Rewrite vector Loads/Stores into scalar OP_INTERNAL_SLOT_LOAD / OP_INTERNAL_SLOT_STORE.
    let mut id_remap: HashMap<u32, u32> = HashMap::new();
    let mut alloc_id = || {
        let id = m.next_id;
        m.next_id += 1;
        id
    };

    for b in &mut f.blocks {
        let old_insts = std::mem::take(&mut b.insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for inst in old_insts {
            if inst.op == OP_STORE && inst.ops.len() == 2 {
                if let Some(&(base, lanes, _)) = var_slot_base.get(&inst.ops[0]) {
                    let val_id = inst.ops[1];
                    if lanes == 1 {
                        new_insts.push(SpvInst::new(
                            OP_INTERNAL_SLOT_STORE,
                            vec![base as u32, val_id],
                        ));
                    } else if let Some(elems) = construct_args.get(&val_id) {
                        if elems.len() == lanes {
                            for (k, &el) in elems.iter().enumerate() {
                                new_insts.push(SpvInst::new(
                                    OP_INTERNAL_SLOT_STORE,
                                    vec![(base + k) as u32, el],
                                ));
                            }
                            continue;
                        }
                        for k in 0..lanes {
                            let ext_id = alloc_id();
                            let elem_ty = slot_types[base + k];
                            tbl.id_types.insert(ext_id, elem_ty);
                            new_insts.push(SpvInst::new(
                                OP_COMPOSITE_EXTRACT,
                                vec![elem_ty, ext_id, val_id, k as u32],
                            ));
                            new_insts.push(SpvInst::new(
                                OP_INTERNAL_SLOT_STORE,
                                vec![(base + k) as u32, ext_id],
                            ));
                        }
                    } else {
                        for k in 0..lanes {
                            let ext_id = alloc_id();
                            let elem_ty = slot_types[base + k];
                            tbl.id_types.insert(ext_id, elem_ty);
                            new_insts.push(SpvInst::new(
                                OP_COMPOSITE_EXTRACT,
                                vec![elem_ty, ext_id, val_id, k as u32],
                            ));
                            new_insts.push(SpvInst::new(
                                OP_INTERNAL_SLOT_STORE,
                                vec![(base + k) as u32, ext_id],
                            ));
                        }
                    }
                    continue;
                }
            } else if inst.op == OP_LOAD && inst.ops.len() == 3 {
                if let Some(&(base, lanes, vec_ty)) = var_slot_base.get(&inst.ops[2]) {
                    let load_id = inst.ops[1];
                    if lanes == 1 {
                        new_insts.push(SpvInst::new(
                            OP_INTERNAL_SLOT_LOAD,
                            vec![slot_types[base], load_id, base as u32],
                        ));
                    } else {
                        let mut lane_loads = vec![None; lanes];
                        if let Some(exts) = load_extracts.get(&load_id) {
                            for &(ext_id, lane) in exts {
                                let lid = match lane_loads[lane] {
                                    Some(id) => id,
                                    None => {
                                        let id = alloc_id();
                                        let ety = slot_types[base + lane];
                                        tbl.id_types.insert(id, ety);
                                        new_insts.push(SpvInst::new(
                                            OP_INTERNAL_SLOT_LOAD,
                                            vec![ety, id, (base + lane) as u32],
                                        ));
                                        lane_loads[lane] = Some(id);
                                        id
                                    }
                                };
                                id_remap.insert(ext_id, lid);
                            }
                        }
                        if load_has_other_use.contains(&load_id) {
                            let mut c_args = Vec::with_capacity(2 + lanes);
                            c_args.push(vec_ty);
                            c_args.push(load_id);
                            for k in 0..lanes {
                                let lid = match lane_loads[k] {
                                    Some(id) => id,
                                    None => {
                                        let id = alloc_id();
                                        let ety = slot_types[base + k];
                                        tbl.id_types.insert(id, ety);
                                        new_insts.push(SpvInst::new(
                                            OP_INTERNAL_SLOT_LOAD,
                                            vec![ety, id, (base + k) as u32],
                                        ));
                                        lane_loads[k] = Some(id);
                                        id
                                    }
                                };
                                c_args.push(lid);
                            }
                            new_insts.push(SpvInst::new(OP_COMPOSITE_CONSTRUCT, c_args));
                        }
                    }
                    continue;
                }
            } else if inst.op == OP_COMPOSITE_EXTRACT
                && inst.ops.len() == 4
                && id_remap.contains_key(&inst.ops[1])
            {
                continue;
            }
            new_insts.push(inst);
        }
        b.insts = new_insts;
    }

    // Remove promoted OpVariables from entry block.
    f.blocks[0].vars.retain(|v| {
        !v.result_id()
            .is_some_and(|id| var_slot_base.contains_key(&id))
    });
    replace_ids_in_function(f, &id_remap);

    // Compute CFG, Dominators, Dominance Frontiers, and Backward Liveness over scalar slots.
    let num_slots = slot_types.len();
    let cfg = CfgInfo::compute(&f.blocks);
    let nb = f.blocks.len();
    let words_per_set = num_slots.div_ceil(64);

    let mut ue_use = vec![vec![0u64; words_per_set]; nb];
    let mut var_kill = vec![vec![0u64; words_per_set]; nb];
    let mut def_blocks = vec![Vec::<usize>::new(); num_slots];

    for (bi, b) in f.blocks.iter().enumerate() {
        for inst in &b.insts {
            if inst.op == OP_INTERNAL_SLOT_LOAD {
                let slot = inst.ops[2] as usize;
                let w = slot / 64;
                let bit = 1u64 << (slot % 64);
                if (var_kill[bi][w] & bit) == 0 {
                    ue_use[bi][w] |= bit;
                }
            } else if inst.op == OP_INTERNAL_SLOT_STORE {
                let slot = inst.ops[0] as usize;
                let w = slot / 64;
                let bit = 1u64 << (slot % 64);
                if (var_kill[bi][w] & bit) == 0 {
                    def_blocks[slot].push(bi);
                    var_kill[bi][w] |= bit;
                }
            }
        }
    }

    let mut live_in = vec![vec![0u64; words_per_set]; nb];
    let mut live_out = vec![vec![0u64; words_per_set]; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for &bi in cfg.rpo_order.iter().rev() {
            for w in 0..words_per_set {
                let mut out_w = 0u64;
                for &si in &cfg.succs[bi] {
                    out_w |= live_in[si][w];
                }
                live_out[bi][w] = out_w;
                let in_w = ue_use[bi][w] | (out_w & !var_kill[bi][w]);
                if in_w != live_in[bi][w] {
                    live_in[bi][w] = in_w;
                    changed = true;
                }
            }
        }
    }

    // Pruned Phi Insertion: IDF(def_blocks[slot]) intersected with live_in.
    let mut phi_slots: Vec<Vec<(usize, u32)>> = vec![Vec::new(); nb]; // block -> [(slot, phi_id)]
    let mut has_phi = vec![vec![0u64; words_per_set]; nb];
    let mut queued = vec![false; nb];
    let mut worklist = Vec::new();
    for slot in 0..num_slots {
        let w = slot / 64;
        let bit = 1u64 << (slot % 64);
        worklist.clear();
        queued.fill(false);
        for &db in &def_blocks[slot] {
            if !queued[db] {
                queued[db] = true;
                worklist.push(db);
            }
        }
        let mut wi = 0usize;
        while wi < worklist.len() {
            let x = worklist[wi];
            wi += 1;
            for &y in &cfg.dom_frontier[x] {
                if (live_in[y][w] & bit) != 0 && (has_phi[y][w] & bit) == 0 {
                    has_phi[y][w] |= bit;
                    let phi_id = alloc_id();
                    let ty = slot_types[slot];
                    tbl.id_types.insert(phi_id, ty);
                    phi_slots[y].push((slot, phi_id));
                    if !queued[y] {
                        queued[y] = true;
                        worklist.push(y);
                    }
                }
            }
        }
    }

    // Dominator-Tree DFS renaming pass.
    let stacks: Vec<Vec<u32>> = vec![Vec::new(); num_slots];
    let rename_remap: HashMap<u32, u32> = HashMap::new();
    let phi_incoming: Vec<Vec<Vec<(u32, u32)>>> = phi_slots
        .iter()
        .map(|ps| vec![Vec::new(); ps.len()])
        .collect();

    struct RenameCtx<'a> {
        cfg: &'a CfgInfo,
        slot_types: &'a [u32],
        phi_slots: &'a [Vec<(usize, u32)>],
        phi_incoming: Vec<Vec<Vec<(u32, u32)>>>,
        stacks: Vec<Vec<u32>>,
        rename_remap: HashMap<u32, u32>,
    }

    let mut rctx = RenameCtx {
        cfg: &cfg,
        slot_types: &slot_types,
        phi_slots: &phi_slots,
        phi_incoming,
        stacks,
        rename_remap,
    };

    fn rename_block(
        bi: usize,
        m: &mut SpvModule,
        tbl: &mut ModuleTables,
        f_idx: usize,
        rctx: &mut RenameCtx<'_>,
    ) -> Vec<usize> {
        let mut pushed_slots = Vec::new();
        for &(slot, phi_id) in &rctx.phi_slots[bi] {
            rctx.stacks[slot].push(phi_id);
            pushed_slots.push(slot);
        }

        let b = &mut m.functions[f_idx].blocks[bi];
        let old_insts = std::mem::take(&mut b.insts);
        let mut kept_insts = Vec::with_capacity(old_insts.len());
        for inst in old_insts {
            if inst.op == OP_INTERNAL_SLOT_LOAD {
                let load_id = inst.ops[1];
                let slot = inst.ops[2] as usize;
                let cur_val = match rctx.stacks[slot].last().copied() {
                    Some(v) => v,
                    None => tbl.get_or_create_undef(m, rctx.slot_types[slot]),
                };
                rctx.rename_remap.insert(load_id, cur_val);
            } else if inst.op == OP_INTERNAL_SLOT_STORE {
                let slot = inst.ops[0] as usize;
                let val = inst.ops[1];
                // Resolve chained load-store values immediately if val was a slot load.
                let resolved = resolve_id_chain(&rctx.rename_remap, val);
                rctx.stacks[slot].push(resolved);
                pushed_slots.push(slot);
            } else {
                kept_insts.push(inst);
            }
        }
        m.functions[f_idx].blocks[bi].insts = kept_insts;
        let pred_label = m.functions[f_idx].blocks[bi].label_id;

        for &si in &rctx.cfg.succs[bi] {
            for (pi, &(slot, _)) in rctx.phi_slots[si].iter().enumerate() {
                let val = match rctx.stacks[slot].last().copied() {
                    Some(v) => v,
                    None => tbl.get_or_create_undef(m, rctx.slot_types[slot]),
                };
                rctx.phi_incoming[si][pi].push((val, pred_label));
            }
        }

        pushed_slots
    }

    enum RenameStep {
        Enter(usize),
        Exit(Vec<usize>),
    }

    let mut worklist = vec![RenameStep::Enter(0)];
    while let Some(step) = worklist.pop() {
        match step {
            RenameStep::Enter(bi) => {
                let pushed_slots = rename_block(bi, m, tbl, f_idx, &mut rctx);
                worklist.push(RenameStep::Exit(pushed_slots));
                for &child in rctx.cfg.dom_children[bi].iter().rev() {
                    worklist.push(RenameStep::Enter(child));
                }
            }
            RenameStep::Exit(pushed_slots) => {
                for slot in pushed_slots.into_iter().rev() {
                    rctx.stacks[slot].pop();
                }
            }
        }
    }
    let phi_incoming = rctx.phi_incoming;
    let rename_remap = rctx.rename_remap;

    // Materialize OpPhi instructions into each block.
    let f = &mut m.functions[f_idx];
    for (bi, b) in f.blocks.iter_mut().enumerate() {
        for (pi, &(slot, phi_id)) in phi_slots[bi].iter().enumerate() {
            let mut ops = Vec::with_capacity(2 + phi_incoming[bi][pi].len() * 2);
            ops.push(slot_types[slot]);
            ops.push(phi_id);
            for &(val, pred_lbl) in &phi_incoming[bi][pi] {
                ops.push(val);
                ops.push(pred_lbl);
            }
            b.phis.push(SpvInst::new(OP_PHI, ops));
        }
    }
    replace_ids_in_function(f, &rename_remap);
}

fn count_uses_in_function(f: &SpvFunction) -> HashMap<u32, usize> {
    let mut uses = HashMap::new();
    for b in &f.blocks {
        for v in &b.vars {
            if let Some(init) = v.ops.get(3) {
                *uses.entry(*init).or_default() += 1;
            }
        }
        for phi in &b.phis {
            let phi_id = phi.ops[1];
            let mut k = 2usize;
            while k + 1 < phi.ops.len() {
                if phi.ops[k] != phi_id {
                    *uses.entry(phi.ops[k]).or_default() += 1;
                }
                k += 2;
            }
        }
        for inst in &b.insts {
            let _ = inst.visit_used_ids(|id| {
                *uses.entry(id).or_default() += 1;
            });
        }
        if let Some(m) = &b.merge {
            let _ = m.visit_used_ids(|id| {
                *uses.entry(id).or_default() += 1;
            });
        }
        let _ = b.term.visit_used_ids(|id| {
            *uses.entry(id).or_default() += 1;
        });
    }
    uses
}

fn simplify_phis_and_typed_bitcasts(
    m: &mut SpvModule,
    tbl: &mut ModuleTables,
    f_idx: usize,
) -> bool {
    let mut changed = false;

    // 1. Trivial OpPhi elimination.
    let max_phi_rounds = m.functions[f_idx]
        .blocks
        .iter()
        .map(|b| b.phis.len())
        .sum::<usize>()
        .saturating_add(1);
    for _ in 0..max_phi_rounds {
        let f = &mut m.functions[f_idx];
        let mut remap = HashMap::new();
        for b in &mut f.blocks {
            b.phis.retain(|phi| {
                let phi_id = phi.ops[1];
                let mut unique: Option<u32> = None;
                let mut trivial = true;
                let mut k = 2usize;
                while k + 1 < phi.ops.len() {
                    let v = phi.ops[k];
                    if v != phi_id {
                        match unique {
                            None => unique = Some(v),
                            Some(u) if u == v => {}
                            Some(_) => {
                                trivial = false;
                                break;
                            }
                        }
                    }
                    k += 2;
                }
                if trivial {
                    if let Some(u) = unique {
                        if resolve_id_chain(&remap, u) != phi_id {
                            remap.insert(phi_id, u);
                            return false;
                        }
                    }
                }
                true
            });
        }
        if remap.is_empty() {
            break;
        }
        changed = true;
        replace_ids_in_function(&mut m.functions[f_idx], &remap);
    }

    // 2. Typed-Phi Bitcast Elimination (handles both standalone OpPhi and cyclic loop OpPhi groups):
    // If an OpPhi of 32-bit scalar type T_from (typically u32) only has external incoming values
    // that are OpBitcast(T_from, x: T_to) or OpConstant(T_from, bits), and all non-phi uses of
    // those OpPhis are OpBitcast(T_to, phi), rewrite the OpPhis directly to type T_to.
    let f = &m.functions[f_idx];
    let mut phi_map: HashMap<u32, (usize, usize)> = HashMap::new(); // phi_id -> (bi, pi)
    let mut bitcast_def: HashMap<u32, (u32, u32)> = HashMap::new(); // id -> (to_ty, src_id)
    for (bi, b) in f.blocks.iter().enumerate() {
        for (pi, phi) in b.phis.iter().enumerate() {
            phi_map.insert(phi.ops[1], (bi, pi));
        }
        for inst in &b.insts {
            if inst.op == OP_BITCAST && inst.ops.len() == 3 {
                bitcast_def.insert(inst.ops[1], (inst.ops[0], inst.ops[2]));
            }
        }
    }

    if phi_map.is_empty() {
        return changed;
    }

    // Collect uses of each phi_id.
    let mut phi_non_phi_uses: HashMap<u32, Vec<u32>> = HashMap::new(); // phi_id -> list of target_types of OpBitcast uses (0 = non-bitcast use)
    let mut phi_edges: HashMap<u32, Vec<u32>> = HashMap::new(); // undirected/dependency links between phis
    for b in &f.blocks {
        for phi in &b.phis {
            let pid = phi.ops[1];
            let mut k = 2usize;
            while k + 1 < phi.ops.len() {
                let v = phi.ops[k];
                if phi_map.contains_key(&v) && v != pid {
                    phi_edges.entry(pid).or_default().push(v);
                    phi_edges.entry(v).or_default().push(pid);
                }
                k += 2;
            }
        }
        for inst in &b.insts {
            let bc_to = if inst.op == OP_BITCAST && inst.ops.len() == 3 {
                Some(inst.ops[0])
            } else {
                None
            };
            let _ = inst.visit_used_ids(|id| {
                if phi_map.contains_key(&id) {
                    phi_non_phi_uses
                        .entry(id)
                        .or_default()
                        .push(bc_to.unwrap_or(0));
                }
            });
        }
        if let Some(m_inst) = &b.merge {
            let _ = m_inst.visit_used_ids(|id| {
                if phi_map.contains_key(&id) {
                    phi_non_phi_uses.entry(id).or_default().push(0);
                }
            });
        }
        let _ = b.term.visit_used_ids(|id| {
            if phi_map.contains_key(&id) {
                phi_non_phi_uses.entry(id).or_default().push(0);
            }
        });
    }

    // Group connected phis and check if each component cleanly promotes to a single target_ty.
    let mut visited = BTreeSet::new();
    let all_pids: Vec<u32> = phi_map.keys().copied().collect();
    let mut rewrite_group: Vec<(u32, u32)> = Vec::new(); // (phi_id, target_ty)
    for start_pid in all_pids {
        if !visited.insert(start_pid) {
            continue;
        }
        let mut comp = vec![start_pid];
        let mut ci = 0usize;
        while ci < comp.len() {
            let u = comp[ci];
            ci += 1;
            if let Some(neighbors) = phi_edges.get(&u) {
                for &v in neighbors {
                    if visited.insert(v) {
                        comp.push(v);
                    }
                }
            }
        }
        let comp_set: BTreeSet<u32> = comp.iter().copied().collect();
        let first_ty = f.blocks[phi_map[&start_pid].0].phis[phi_map[&start_pid].1].ops[0];
        if !tbl.is_32bit_scalar(first_ty) {
            continue;
        }
        let mut target_ty: Option<u32> = None;
        let mut valid = true;
        let mut saw_bitcast_in = false;
        let mut saw_bitcast_out = false;

        for &pid in &comp {
            let (bi, pi) = phi_map[&pid];
            let phi = &f.blocks[bi].phis[pi];
            if phi.ops[0] != first_ty {
                valid = false;
                break;
            }
            if let Some(uses) = phi_non_phi_uses.get(&pid) {
                for &ut in uses {
                    if ut == 0 || !tbl.is_32bit_scalar(ut) || ut == first_ty {
                        valid = false;
                        break;
                    }
                    match target_ty {
                        None => target_ty = Some(ut),
                        Some(tt) if tt == ut => {}
                        Some(_) => {
                            valid = false;
                            break;
                        }
                    }
                    saw_bitcast_out = true;
                }
            }
            if !valid {
                break;
            }
            let mut k = 2usize;
            while k + 1 < phi.ops.len() {
                let v = phi.ops[k];
                if !comp_set.contains(&v) {
                    if let Some(&(to_ty, src)) = bitcast_def.get(&v) {
                        let src_ty = tbl.id_types.get(&src).copied().unwrap_or(0);
                        if to_ty == first_ty && tbl.is_32bit_scalar(src_ty) && src_ty != first_ty {
                            match target_ty {
                                None => target_ty = Some(src_ty),
                                Some(tt) if tt == src_ty => {}
                                Some(_) => {
                                    valid = false;
                                    break;
                                }
                            }
                            saw_bitcast_in = true;
                        } else {
                            valid = false;
                            break;
                        }
                    } else if let Some(ConstVal::Scalar32 { ty, .. }) = tbl.consts.get(&v) {
                        if *ty != first_ty {
                            valid = false;
                            break;
                        }
                    } else {
                        valid = false;
                        break;
                    }
                }
                k += 2;
            }
            if !valid {
                break;
            }
        }

        if valid && saw_bitcast_in && saw_bitcast_out {
            if let Some(tt) = target_ty {
                for pid in comp {
                    rewrite_group.push((pid, tt));
                }
            }
        }
    }

    if !rewrite_group.is_empty() {
        changed = true;
        let promoted: HashMap<u32, u32> = rewrite_group.into_iter().collect();
        // Rewrite incoming edges and type of promoted phis.
        let mut const_conversions = Vec::new();
        for b in &m.functions[f_idx].blocks {
            for phi in &b.phis {
                if let Some(&tt) = promoted.get(&phi.ops[1]) {
                    let mut k = 2usize;
                    while k + 1 < phi.ops.len() {
                        let v = phi.ops[k];
                        if !promoted.contains_key(&v) {
                            if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&v) {
                                const_conversions.push((v, tt, *bits));
                            }
                        }
                        k += 2;
                    }
                }
            }
        }
        let mut const_map = HashMap::new();
        for (old_c, tt, bits) in const_conversions {
            let new_c = tbl.get_or_create_const_32(m, tt, bits);
            const_map.insert((old_c, tt), new_c);
        }

        let mut bc_out_remap = HashMap::new();
        for b in &mut m.functions[f_idx].blocks {
            for phi in &mut b.phis {
                let pid = phi.ops[1];
                if let Some(&tt) = promoted.get(&pid) {
                    phi.ops[0] = tt;
                    tbl.id_types.insert(pid, tt);
                    let mut k = 2usize;
                    while k + 1 < phi.ops.len() {
                        let v = phi.ops[k];
                        if !promoted.contains_key(&v) {
                            if let Some(&(_, src)) = bitcast_def.get(&v) {
                                phi.ops[k] = src;
                            } else if let Some(&new_c) = const_map.get(&(v, tt)) {
                                phi.ops[k] = new_c;
                            }
                        }
                        k += 2;
                    }
                }
            }
            for inst in &b.insts {
                if inst.op == OP_BITCAST && inst.ops.len() == 3 {
                    let src = inst.ops[2];
                    if promoted.get(&src).copied() == Some(inst.ops[0]) {
                        bc_out_remap.insert(inst.ops[1], src);
                    }
                }
            }
        }
        replace_ids_in_function(&mut m.functions[f_idx], &bc_out_remap);
    }

    changed
}

fn eval_const_int_binop(op: u16, a: u32, b: u32, signed: bool) -> Option<u32> {
    match op {
        OP_I_ADD => Some(a.wrapping_add(b)),
        OP_I_SUB => Some(a.wrapping_sub(b)),
        OP_I_MUL => Some(a.wrapping_mul(b)),
        OP_SHIFT_RIGHT_LOGICAL if b < 32 => Some(a >> b),
        OP_SHIFT_RIGHT_ARITHMETIC if b < 32 => Some(((a as i32) >> b) as u32),
        OP_SHIFT_LEFT_LOGICAL if b < 32 => Some(a << b),
        OP_BITWISE_AND => Some(a & b),
        OP_BITWISE_OR => Some(a | b),
        OP_BITWISE_XOR => Some(a ^ b),
        OP_U_DIV if !signed && b != 0 => Some(a / b),
        OP_U_MOD if !signed && b != 0 => Some(a % b),
        OP_S_DIV if b != 0 && !(a == 0x8000_0000 && b == 0xFFFF_FFFF) => {
            Some(((a as i32) / (b as i32)) as u32)
        }
        OP_S_REM if b != 0 && !(a == 0x8000_0000 && b == 0xFFFF_FFFF) => {
            Some(((a as i32) % (b as i32)) as u32)
        }
        _ => None,
    }
}

fn eval_const_cmp(op: u16, a: u32, b: u32) -> Option<bool> {
    match op {
        OP_I_EQUAL => Some(a == b),
        OP_I_NOT_EQUAL => Some(a != b),
        OP_U_GREATER_THAN => Some(a > b),
        OP_U_GREATER_THAN_EQUAL => Some(a >= b),
        OP_U_LESS_THAN => Some(a < b),
        OP_U_LESS_THAN_EQUAL => Some(a <= b),
        OP_S_GREATER_THAN => Some((a as i32) > (b as i32)),
        OP_S_GREATER_THAN_EQUAL => Some((a as i32) >= (b as i32)),
        OP_S_LESS_THAN => Some((a as i32) < (b as i32)),
        OP_S_LESS_THAN_EQUAL => Some((a as i32) <= (b as i32)),
        OP_F_ORD_EQUAL => Some(f32::from_bits(a) == f32::from_bits(b)),
        OP_F_ORD_NOT_EQUAL => {
            let fa = f32::from_bits(a);
            let fb = f32::from_bits(b);
            Some(!fa.is_nan() && !fb.is_nan() && fa != fb)
        }
        OP_F_UNORD_NOT_EQUAL => Some(!(f32::from_bits(a) == f32::from_bits(b))),
        OP_F_ORD_LESS_THAN => Some(f32::from_bits(a) < f32::from_bits(b)),
        OP_F_ORD_GREATER_THAN => Some(f32::from_bits(a) > f32::from_bits(b)),
        OP_F_ORD_LESS_THAN_EQUAL => Some(f32::from_bits(a) <= f32::from_bits(b)),
        OP_F_ORD_GREATER_THAN_EQUAL => Some(f32::from_bits(a) >= f32::from_bits(b)),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GvnKey {
    op: u16,
    ty: u32,
    args: Vec<u32>,
}

fn canonicalize_gvn_key(op: u16, ty: u32, ops: &[u32], glsl_ext_id: Option<u32>) -> Option<GvnKey> {
    match op {
        OP_F_ADD | OP_F_MUL | OP_I_ADD | OP_I_MUL | OP_BITWISE_AND | OP_BITWISE_OR
        | OP_BITWISE_XOR | OP_DOT | OP_F_ORD_EQUAL | OP_F_UNORD_EQUAL | OP_F_ORD_NOT_EQUAL
        | OP_F_UNORD_NOT_EQUAL | OP_I_EQUAL | OP_I_NOT_EQUAL | OP_LOGICAL_EQUAL
        | OP_LOGICAL_NOT_EQUAL | OP_LOGICAL_AND | OP_LOGICAL_OR => {
            if ops.len() == 4 {
                let (a, b) = if ops[2] <= ops[3] {
                    (ops[2], ops[3])
                } else {
                    (ops[3], ops[2])
                };
                Some(GvnKey {
                    op,
                    ty,
                    args: vec![a, b],
                })
            } else {
                None
            }
        }
        OP_EXT_INST if ops.len() >= 5 && Some(ops[2]) == glsl_ext_id => {
            let gop = ops[3];
            if matches!(
                gop,
                GLSL_ROUND_EVEN
                    | GLSL_TRUNC
                    | GLSL_F_ABS
                    | GLSL_FLOOR
                    | GLSL_CEIL
                    | GLSL_FRACT
                    | GLSL_SIN
                    | GLSL_COS
                    | GLSL_TAN
                    | GLSL_ASIN
                    | GLSL_ACOS
                    | GLSL_ATAN
                    | GLSL_EXP2
                    | GLSL_LOG2
                    | GLSL_SQRT
                    | GLSL_INVERSE_SQRT
                    | GLSL_F_MIN
                    | GLSL_U_MIN
                    | GLSL_S_MIN
                    | GLSL_F_MAX
                    | GLSL_U_MAX
                    | GLSL_S_MAX
                    | GLSL_F_CLAMP
                    | GLSL_F_MIX
                    | GLSL_FMA
                    | GLSL_PACK_HALF_2X16
                    | GLSL_UNPACK_HALF_2X16
                    | GLSL_FIND_I_LSB
                    | GLSL_FIND_S_MSB
                    | GLSL_FIND_U_MSB
                    | GLSL_N_MIN
                    | GLSL_N_MAX
                    | GLSL_N_CLAMP
            ) {
                let mut args = Vec::with_capacity(ops.len() - 2);
                args.push(ops[2]);
                args.push(gop);
                if ops.len() == 6
                    && matches!(
                        gop,
                        GLSL_F_MIN
                            | GLSL_U_MIN
                            | GLSL_S_MIN
                            | GLSL_F_MAX
                            | GLSL_U_MAX
                            | GLSL_S_MAX
                            | GLSL_N_MIN
                            | GLSL_N_MAX
                    )
                {
                    let (a, b) = if ops[4] <= ops[5] {
                        (ops[4], ops[5])
                    } else {
                        (ops[5], ops[4])
                    };
                    args.push(a);
                    args.push(b);
                } else if ops.len() == 7 && gop == GLSL_FMA {
                    // Canonicalize commutative multiply operands (a, b) in fma(a, b, c).
                    let (a, b) = if ops[4] <= ops[5] {
                        (ops[4], ops[5])
                    } else {
                        (ops[5], ops[4])
                    };
                    args.push(a);
                    args.push(b);
                    args.push(ops[6]);
                } else {
                    args.extend_from_slice(&ops[4..]);
                }
                Some(GvnKey { op, ty, args })
            } else {
                None
            }
        }
        OP_ACCESS_CHAIN
        | OP_IN_BOUNDS_ACCESS_CHAIN
        | OP_PTR_ACCESS_CHAIN
        | OP_ARRAY_LENGTH
        | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
        | OP_VECTOR_SHUFFLE
        | OP_COMPOSITE_CONSTRUCT
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_INSERT
        | OP_COPY_OBJECT
        | OP_TRANSPOSE
        | OP_IMAGE
        | OP_IMAGE_QUERY_SAMPLES
        | OP_CONVERT_F_TO_U
        | OP_CONVERT_F_TO_S
        | OP_CONVERT_S_TO_F
        | OP_CONVERT_U_TO_F
        | OP_U_CONVERT
        | OP_S_CONVERT
        | OP_F_CONVERT
        | OP_CONVERT_PTR_TO_U
        | OP_CONVERT_U_TO_PTR
        | OP_BITCAST
        | OP_S_NEGATE
        | OP_F_NEGATE
        | OP_I_SUB
        | OP_F_SUB
        | OP_U_DIV
        | OP_S_DIV
        | OP_F_DIV
        | OP_U_MOD
        | OP_S_REM
        | OP_F_REM
        | OP_F_MOD
        | OP_VECTOR_TIMES_SCALAR
        | OP_MATRIX_TIMES_SCALAR
        | OP_VECTOR_TIMES_MATRIX
        | OP_MATRIX_TIMES_VECTOR
        | OP_MATRIX_TIMES_MATRIX
        | OP_U_MUL_EXTENDED
        | OP_S_MUL_EXTENDED
        | OP_ANY
        | OP_ALL
        | OP_IS_NAN
        | OP_IS_INF
        | OP_LOGICAL_NOT
        | OP_SELECT
        | OP_U_GREATER_THAN
        | OP_S_GREATER_THAN
        | OP_U_GREATER_THAN_EQUAL
        | OP_S_GREATER_THAN_EQUAL
        | OP_U_LESS_THAN
        | OP_S_LESS_THAN
        | OP_U_LESS_THAN_EQUAL
        | OP_S_LESS_THAN_EQUAL
        | OP_F_ORD_LESS_THAN
        | OP_F_UNORD_LESS_THAN
        | OP_F_ORD_GREATER_THAN
        | OP_F_UNORD_GREATER_THAN
        | OP_F_ORD_LESS_THAN_EQUAL
        | OP_F_UNORD_LESS_THAN_EQUAL
        | OP_F_ORD_GREATER_THAN_EQUAL
        | OP_F_UNORD_GREATER_THAN_EQUAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_SHIFT_LEFT_LOGICAL
        | OP_NOT
        | OP_BIT_FIELD_INSERT
        | OP_BIT_FIELD_S_EXTRACT
        | OP_BIT_FIELD_U_EXTRACT
        | OP_BIT_REVERSE
        | OP_BIT_COUNT => Some(GvnKey {
            op,
            ty,
            args: ops[2..].to_vec(),
        }),
        _ => None,
    }
}

/// Summary statistics collected during a single `optimize_spirv_with_stats` run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpvOptStats {
    pub insts_before: usize,
    pub insts_after: usize,
    pub peephole_folds: usize,
    pub strength_reductions: usize,
    pub gvn_cse_eliminated: usize,
    pub local_loads_forwarded: usize,
    pub dce_eliminated: usize,
    pub dead_types_consts_removed: usize,
}

fn count_function_insts(module: &SpvModule) -> usize {
    module
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .map(|b| b.phis.len() + b.insts.len())
        .sum()
}

fn is_f32_zero_bits(bits: u32) -> (bool, bool) {
    // Returns (is_pos_zero, is_neg_zero).
    (bits == 0x0000_0000, bits == 0x8000_0000)
}

fn is_finite_non_nan_f32(bits: u32) -> Option<f32> {
    let f = f32::from_bits(bits);
    f.is_finite().then_some(f)
}

fn peephole_and_gvn_pass(
    m: &mut SpvModule,
    tbl: &mut ModuleTables,
    f_idx: usize,
    stats: &mut SpvOptStats,
) -> bool {
    let mut changed = false;
    let cfg = CfgInfo::compute(&m.functions[f_idx].blocks);
    let uses = count_uses_in_function(&m.functions[f_idx]);

    // Pre-collect defining instructions for pattern matching.
    #[derive(Clone)]
    enum DefPattern {
        Bitcast(u32),                   // src
        FNegate(u32),                   // src
        SNegate(u32),                   // src
        BitNot(u32),                    // src
        BitReverse(u32),                // src
        FAbs,                           // marker
        LogicalNot(u32),                // src
        Construct(Vec<u32>),            // elems
        Extract(u32, u32),              // (composite, idx)
        CompositeInsert(u32, u32, u32), // (object, composite, idx)
        Shuffle(u32, u32, Vec<u32>),    // (vec1, vec2, selectors)
        Select(u32, u32, u32, u32),     // (ty, cond, t, f)
    }

    let mut defs: HashMap<u32, DefPattern> = HashMap::new();
    let mut ptr_sc: HashMap<u32, u32> = tbl.global_var_sc.clone();
    for &bi in &cfg.rpo_order {
        let b = &m.functions[f_idx].blocks[bi];
        for inst in &b.insts {
            if matches!(
                inst.op,
                OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            ) && inst.ops.len() >= 3
            {
                if let Some(&sc) = ptr_sc.get(&inst.ops[2]) {
                    ptr_sc.insert(inst.ops[1], sc);
                }
            }
            match inst.op {
                OP_BITCAST if inst.ops.len() == 3 => {
                    defs.insert(inst.ops[1], DefPattern::Bitcast(inst.ops[2]));
                }
                OP_F_NEGATE if inst.ops.len() == 3 => {
                    defs.insert(inst.ops[1], DefPattern::FNegate(inst.ops[2]));
                }
                OP_S_NEGATE if inst.ops.len() == 3 => {
                    defs.insert(inst.ops[1], DefPattern::SNegate(inst.ops[2]));
                }
                OP_NOT if inst.ops.len() == 3 => {
                    defs.insert(inst.ops[1], DefPattern::BitNot(inst.ops[2]));
                }
                OP_BIT_REVERSE
                    if inst.ops.len() == 3
                        && !tbl.decorated_ids.any_dec.contains(&inst.ops[1])
                        && !tbl.protected_ids.contains(&inst.ops[1]) =>
                {
                    defs.insert(inst.ops[1], DefPattern::BitReverse(inst.ops[2]));
                }
                OP_EXT_INST
                    if inst.ops.len() == 5
                        && Some(inst.ops[2]) == tbl.glsl_ext_id
                        && inst.ops[3] == GLSL_F_ABS =>
                {
                    defs.insert(inst.ops[1], DefPattern::FAbs);
                }
                OP_LOGICAL_NOT if inst.ops.len() == 3 => {
                    defs.insert(inst.ops[1], DefPattern::LogicalNot(inst.ops[2]));
                }
                OP_COMPOSITE_CONSTRUCT if inst.ops.len() >= 3 => {
                    defs.insert(inst.ops[1], DefPattern::Construct(inst.ops[2..].to_vec()));
                }
                OP_COMPOSITE_EXTRACT if inst.ops.len() == 4 => {
                    defs.insert(inst.ops[1], DefPattern::Extract(inst.ops[2], inst.ops[3]));
                }
                OP_COMPOSITE_INSERT if inst.ops.len() == 5 => {
                    defs.insert(
                        inst.ops[1],
                        DefPattern::CompositeInsert(inst.ops[2], inst.ops[3], inst.ops[4]),
                    );
                }
                OP_VECTOR_SHUFFLE if inst.ops.len() >= 6 => {
                    defs.insert(
                        inst.ops[1],
                        DefPattern::Shuffle(inst.ops[2], inst.ops[3], inst.ops[4..].to_vec()),
                    );
                }
                OP_SELECT if inst.ops.len() == 5 => {
                    defs.insert(
                        inst.ops[1],
                        DefPattern::Select(inst.ops[0], inst.ops[2], inst.ops[3], inst.ops[4]),
                    );
                }
                _ => {}
            }
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut gvn_map: HashMap<GvnKey, u32> = HashMap::new();

    #[allow(clippy::too_many_arguments)]
    fn visit_dom_block(
        bi: usize,
        m: &mut SpvModule,
        tbl: &mut ModuleTables,
        f_idx: usize,
        uses: &HashMap<u32, usize>,
        defs: &mut HashMap<u32, DefPattern>,
        ptr_sc: &HashMap<u32, u32>,
        remap: &mut HashMap<u32, u32>,
        gvn_map: &mut HashMap<GvnKey, u32>,
        changed: &mut bool,
        stats: &mut SpvOptStats,
    ) -> Vec<GvnKey> {
        let mut gvn_undo: Vec<GvnKey> = Vec::new();
        let resolve = |id: u32, remap: &HashMap<u32, u32>| -> u32 { resolve_id_chain(remap, id) };

        // Deduplicate identical OpPhis in the same block.
        {
            let phis = &mut m.functions[f_idx].blocks[bi].phis;
            let mut seen_phis: HashMap<(u32, Vec<(u32, u32)>), u32> = HashMap::new();
            let mut kept_phis = Vec::with_capacity(phis.len());
            for mut phi in phis.drain(..) {
                let ty = phi.ops[0];
                let pid = phi.ops[1];
                let mut pairs = Vec::new();
                let mut k = 2usize;
                while k + 1 < phi.ops.len() {
                    let v = resolve(phi.ops[k], remap);
                    phi.ops[k] = v;
                    pairs.push((phi.ops[k + 1], v));
                    k += 2;
                }
                pairs.sort_unstable();
                if let Some(&prev) = seen_phis.get(&(ty, pairs.clone())) {
                    remap.insert(pid, prev);
                    *changed = true;
                } else {
                    seen_phis.insert((ty, pairs), pid);
                    kept_phis.push(phi);
                }
            }
            *phis = kept_phis;
        }

        let old_insts = std::mem::take(&mut m.functions[f_idx].blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());

        for mut inst in old_insts {
            inst.visit_used_ids_mut(|id| *id = resolve(*id, remap));

            let Some(res_id) = inst.result_id() else {
                new_insts.push(inst);
                continue;
            };
            if tbl.decorated_ids.non_uniform.contains(&res_id)
                || tbl.decorated_ids.any_dec.contains(&res_id)
                || tbl.protected_ids.contains(&res_id)
            {
                new_insts.push(inst);
                continue;
            }
            let res_ty = inst.type_id().unwrap_or(0);

            // Attempt algebraic / constant folding.
            let mut replaced_with: Option<u32> = None;
            match inst.op {
                OP_COPY_OBJECT if inst.ops.len() == 3 => {
                    let src = inst.ops[2];
                    if tbl.id_types.get(&src).copied() == Some(res_ty) {
                        replaced_with = Some(src);
                    }
                }
                OP_BITCAST if inst.ops.len() == 3 => {
                    let src = inst.ops[2];
                    if tbl.id_types.get(&src).copied() == Some(res_ty) {
                        replaced_with = Some(src);
                    } else if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                        if tbl.is_32bit_scalar(res_ty) {
                            replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, *bits));
                        }
                    } else if let Some(DefPattern::Bitcast(inner)) = defs.get(&src) {
                        let inner = resolve(*inner, remap);
                        if tbl.id_types.get(&inner).copied() == Some(res_ty) {
                            replaced_with = Some(inner);
                        }
                    } else if let Some(DefPattern::Select(sel_ty, cond, ct, cf)) = defs.get(&src) {
                        if *sel_ty != res_ty
                            && tbl.is_32bit_scalar(res_ty)
                            && uses.get(&src).copied().unwrap_or(0) == 1
                        {
                            let map_arm = |arm_id: u32,
                                           m: &mut SpvModule,
                                           tbl: &mut ModuleTables|
                             -> Option<u32> {
                                let r_arm = resolve(arm_id, remap);
                                if let Some(ConstVal::Scalar32 { bits, .. }) =
                                    tbl.consts.get(&r_arm).copied()
                                {
                                    Some(tbl.get_or_create_const_32(m, res_ty, bits))
                                } else if let Some(DefPattern::Bitcast(inner)) = defs.get(&r_arm) {
                                    let r_inner = resolve(*inner, remap);
                                    (tbl.id_types.get(&r_inner).copied() == Some(res_ty))
                                        .then_some(r_inner)
                                } else {
                                    None
                                }
                            };
                            if let (Some(nt), Some(nf)) =
                                (map_arm(*ct, m, tbl), map_arm(*cf, m, tbl))
                            {
                                let nc = resolve(*cond, remap);
                                inst = SpvInst::new(OP_SELECT, vec![res_ty, res_id, nc, nt, nf]);
                                defs.insert(res_id, DefPattern::Select(res_ty, nc, nt, nf));
                            }
                        }
                    }
                }
                OP_F_NEGATE if inst.ops.len() == 3 => {
                    let src = inst.ops[2];
                    if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                        replaced_with =
                            Some(tbl.get_or_create_const_32(m, res_ty, *bits ^ 0x8000_0000));
                    } else if let Some(DefPattern::FNegate(inner)) = defs.get(&src) {
                        replaced_with = Some(resolve(*inner, remap));
                    }
                }
                OP_EXT_INST
                    if inst.ops.len() == 5
                        && Some(inst.ops[2]) == tbl.glsl_ext_id
                        && inst.ops[3] == GLSL_F_ABS =>
                {
                    let src = inst.ops[4];
                    if let Some(DefPattern::FNegate(inner)) = defs.get(&src) {
                        inst.ops[4] = resolve(*inner, remap);
                        defs.insert(res_id, DefPattern::FAbs);
                        *changed = true;
                    } else if let Some(DefPattern::FAbs) = defs.get(&src) {
                        replaced_with = Some(src);
                    } else if tbl.is_32bit_float_scalar(res_ty) {
                        if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                            if !f32::from_bits(*bits).is_nan() {
                                replaced_with = Some(tbl.get_or_create_const_32(
                                    m,
                                    res_ty,
                                    *bits & 0x7FFF_FFFF,
                                ));
                            }
                        }
                    }
                }
                OP_EXT_INST
                    if inst.ops.len() == 6
                        && Some(inst.ops[2]) == tbl.glsl_ext_id
                        && matches!(
                            inst.ops[3],
                            GLSL_F_MIN
                                | GLSL_F_MAX
                                | GLSL_N_MIN
                                | GLSL_N_MAX
                                | GLSL_U_MIN
                                | GLSL_U_MAX
                                | GLSL_S_MIN
                                | GLSL_S_MAX
                        ) =>
                {
                    let gop = inst.ops[3];
                    let a = inst.ops[4];
                    let b = inst.ops[5];
                    if a == b {
                        // Idempotent for all values (including +-0, +-inf, NaN per GLSL.std.450).
                        replaced_with = Some(a);
                    } else if let (
                        Some(ConstVal::Scalar32 { bits: ba, .. }),
                        Some(ConstVal::Scalar32 { bits: bb, .. }),
                    ) = (tbl.consts.get(&a).copied(), tbl.consts.get(&b).copied())
                    {
                        match gop {
                            GLSL_F_MIN | GLSL_N_MIN if tbl.is_32bit_float_scalar(res_ty) => {
                                let fa = f32::from_bits(ba);
                                let fb = f32::from_bits(bb);
                                if !fa.is_nan() && !fb.is_nan() {
                                    if fa < fb {
                                        replaced_with = Some(a);
                                    } else if fb < fa {
                                        replaced_with = Some(b);
                                    } else if ba == bb {
                                        replaced_with = Some(a);
                                    }
                                }
                            }
                            GLSL_F_MAX | GLSL_N_MAX if tbl.is_32bit_float_scalar(res_ty) => {
                                let fa = f32::from_bits(ba);
                                let fb = f32::from_bits(bb);
                                if !fa.is_nan() && !fb.is_nan() {
                                    if fa > fb {
                                        replaced_with = Some(a);
                                    } else if fb > fa {
                                        replaced_with = Some(b);
                                    } else if ba == bb {
                                        replaced_with = Some(a);
                                    }
                                }
                            }
                            GLSL_U_MIN if tbl.is_32bit_int_scalar(res_ty) => {
                                replaced_with =
                                    Some(tbl.get_or_create_const_32(m, res_ty, ba.min(bb)));
                            }
                            GLSL_U_MAX if tbl.is_32bit_int_scalar(res_ty) => {
                                replaced_with =
                                    Some(tbl.get_or_create_const_32(m, res_ty, ba.max(bb)));
                            }
                            GLSL_S_MIN if tbl.is_32bit_int_scalar(res_ty) => {
                                let r = (ba as i32).min(bb as i32) as u32;
                                replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, r));
                            }
                            GLSL_S_MAX if tbl.is_32bit_int_scalar(res_ty) => {
                                let r = (ba as i32).max(bb as i32) as u32;
                                replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, r));
                            }
                            _ => {}
                        }
                    }
                }
                OP_EXT_INST
                    if inst.ops.len() == 7
                        && Some(inst.ops[2]) == tbl.glsl_ext_id
                        && matches!(inst.ops[3], GLSL_F_CLAMP | GLSL_N_CLAMP) =>
                {
                    let x = inst.ops[4];
                    let lo = inst.ops[5];
                    let hi = inst.ops[6];
                    if x == lo && x == hi {
                        replaced_with = Some(x);
                    } else if tbl.is_32bit_float_scalar(res_ty) {
                        if let (
                            Some(ConstVal::Scalar32 { bits: bx, .. }),
                            Some(ConstVal::Scalar32 { bits: blo, .. }),
                            Some(ConstVal::Scalar32 { bits: bhi, .. }),
                        ) = (
                            tbl.consts.get(&x).copied(),
                            tbl.consts.get(&lo).copied(),
                            tbl.consts.get(&hi).copied(),
                        ) {
                            let fx = f32::from_bits(bx);
                            let flo = f32::from_bits(blo);
                            let fhi = f32::from_bits(bhi);
                            let zero_ambig = (flo == 0.0 && fhi == 0.0 && blo != bhi)
                                || (fx == 0.0 && flo == 0.0 && bx != blo)
                                || (fx == 0.0 && fhi == 0.0 && bx != bhi);
                            if !fx.is_nan()
                                && !flo.is_nan()
                                && !fhi.is_nan()
                                && flo <= fhi
                                && !zero_ambig
                            {
                                let out_bits = if fx < flo {
                                    blo
                                } else if fx > fhi {
                                    bhi
                                } else {
                                    bx
                                };
                                replaced_with =
                                    Some(tbl.get_or_create_const_32(m, res_ty, out_bits));
                            }
                        }
                    }
                }
                OP_EXT_INST
                    if inst.ops.len() == 7
                        && Some(inst.ops[2]) == tbl.glsl_ext_id
                        && inst.ops[3] == GLSL_F_MIX
                        && tbl.is_32bit_float_scalar(res_ty) =>
                {
                    let x = inst.ops[4];
                    let y = inst.ops[5];
                    let a = inst.ops[6];
                    let non_neg_zero =
                        |id: u32, tbl: &ModuleTables, defs: &HashMap<u32, DefPattern>| -> bool {
                            matches!(
                                tbl.consts.get(&id),
                                Some(ConstVal::Scalar32 { bits, .. }) if *bits != 0x8000_0000
                            ) || matches!(defs.get(&id), Some(DefPattern::FAbs))
                        };
                    if let Some(ConstVal::Scalar32 { bits: ba, .. }) = tbl.consts.get(&a).copied() {
                        let (a_pos_z, a_neg_z) = is_f32_zero_bits(ba);
                        if a_pos_z || a_neg_z {
                            if let Some(ConstVal::Scalar32 { bits: by, .. }) =
                                tbl.consts.get(&y).copied()
                            {
                                if let Some(fy) = is_finite_non_nan_f32(by) {
                                    let prod_is_neg_z = ((by ^ ba) & 0x8000_0000) != 0;
                                    if let Some(ConstVal::Scalar32 { bits: bx, .. }) =
                                        tbl.consts.get(&x).copied()
                                    {
                                        if let Some(fx) = is_finite_non_nan_f32(bx) {
                                            let r = fx * (1.0_f32 - f32::from_bits(ba))
                                                + fy * f32::from_bits(ba);
                                            if r.is_finite() {
                                                replaced_with = Some(tbl.get_or_create_const_32(
                                                    m,
                                                    res_ty,
                                                    r.to_bits(),
                                                ));
                                            }
                                        }
                                    } else if prod_is_neg_z || non_neg_zero(x, tbl, defs) {
                                        // x * 1.0 + (-0.0) == x bit-for-bit for all IEEE-754 x.
                                        replaced_with = Some(x);
                                    }
                                }
                            }
                        } else if ba == 0x3F80_0000 {
                            if let Some(ConstVal::Scalar32 { bits: bx, .. }) =
                                tbl.consts.get(&x).copied()
                            {
                                if let Some(fx) = is_finite_non_nan_f32(bx) {
                                    let prod_is_neg_z = (bx & 0x8000_0000) != 0;
                                    if let Some(ConstVal::Scalar32 { bits: by, .. }) =
                                        tbl.consts.get(&y).copied()
                                    {
                                        if let Some(fy) = is_finite_non_nan_f32(by) {
                                            let r = fx * 0.0_f32 + fy * 1.0_f32;
                                            if r.is_finite() {
                                                replaced_with = Some(tbl.get_or_create_const_32(
                                                    m,
                                                    res_ty,
                                                    r.to_bits(),
                                                ));
                                            }
                                        }
                                    } else if prod_is_neg_z || non_neg_zero(y, tbl, defs) {
                                        // (-0.0) + y * 1.0 == y bit-for-bit for all IEEE-754 y.
                                        replaced_with = Some(y);
                                    }
                                }
                            }
                        }
                    }
                }
                OP_EXT_INST
                    if inst.ops.len() == 7
                        && Some(inst.ops[2]) == tbl.glsl_ext_id
                        && inst.ops[3] == GLSL_FMA
                        && tbl.is_32bit_float_scalar(res_ty) =>
                {
                    let a = inst.ops[4];
                    let b = inst.ops[5];
                    let c = inst.ops[6];
                    let ca = tbl.consts.get(&a).copied();
                    let cb = tbl.consts.get(&b).copied();
                    let cc = tbl.consts.get(&c).copied();
                    let non_neg_zero =
                        |id: u32, tbl: &ModuleTables, defs: &HashMap<u32, DefPattern>| -> bool {
                            matches!(
                                tbl.consts.get(&id),
                                Some(ConstVal::Scalar32 { bits, .. }) if *bits != 0x8000_0000
                            ) || matches!(defs.get(&id), Some(DefPattern::FAbs))
                        };
                    if let (
                        Some(ConstVal::Scalar32 { bits: ba, .. }),
                        Some(ConstVal::Scalar32 { bits: bb, .. }),
                        Some(ConstVal::Scalar32 { bits: bc, .. }),
                    ) = (ca, cb, cc)
                    {
                        if let (Some(fa), Some(fb), Some(fc)) = (
                            is_finite_non_nan_f32(ba),
                            is_finite_non_nan_f32(bb),
                            is_finite_non_nan_f32(bc),
                        ) {
                            let r = fa.mul_add(fb, fc);
                            if r.is_finite() {
                                replaced_with =
                                    Some(tbl.get_or_create_const_32(m, res_ty, r.to_bits()));
                            }
                        }
                    } else if let (
                        Some(ConstVal::Scalar32 { bits: ba, .. }),
                        Some(ConstVal::Scalar32 { bits: bb, .. }),
                    ) = (ca, cb)
                    {
                        let (az_p, az_n) = is_f32_zero_bits(ba);
                        let (bz_p, bz_n) = is_f32_zero_bits(bb);
                        if (az_p || az_n || bz_p || bz_n)
                            && is_finite_non_nan_f32(ba).is_some()
                            && is_finite_non_nan_f32(bb).is_some()
                        {
                            let prod_is_neg_z = ((ba ^ bb) & 0x8000_0000) != 0;
                            if prod_is_neg_z || non_neg_zero(c, tbl, defs) {
                                replaced_with = Some(c);
                            }
                        }
                    } else if matches!(
                        cb,
                        Some(ConstVal::Scalar32 {
                            bits: 0x3F80_0000,
                            ..
                        })
                    ) {
                        // fma(x, 1.0, z) is bit-exact with x + z for all IEEE-754 inputs.
                        inst = SpvInst::new(OP_F_ADD, vec![res_ty, res_id, a, c]);
                        *changed = true;
                        stats.strength_reductions += 1;
                    } else if matches!(
                        ca,
                        Some(ConstVal::Scalar32 {
                            bits: 0x3F80_0000,
                            ..
                        })
                    ) {
                        // fma(1.0, y, z) is bit-exact with y + z for all IEEE-754 inputs.
                        inst = SpvInst::new(OP_F_ADD, vec![res_ty, res_id, b, c]);
                        *changed = true;
                        stats.strength_reductions += 1;
                    }
                }
                OP_COMPOSITE_EXTRACT if inst.ops.len() == 4 => {
                    let comp = inst.ops[2];
                    let lane = inst.ops[3] as usize;
                    let try_direct_elem = |comp_id: u32,
                                           lane_idx: usize,
                                           m: &mut SpvModule,
                                           tbl: &mut ModuleTables,
                                           defs: &HashMap<u32, DefPattern>,
                                           remap: &HashMap<u32, u32>|
                     -> Option<u32> {
                        if let Some(elems) = tbl.const_composites.get(&comp_id) {
                            if let Some(&el) = elems.get(lane_idx) {
                                if tbl.id_types.get(&el).copied() == Some(res_ty) {
                                    return Some(el);
                                }
                            }
                        }
                        if tbl.const_nulls.contains(&comp_id) {
                            if let Some(comp_ty) = tbl.id_types.get(&comp_id).copied() {
                                if tbl.vec_elem_ty(comp_ty) == Some(res_ty) {
                                    return tbl.get_or_create_scalar_zero(m, res_ty);
                                }
                            }
                        }
                        if let Some(DefPattern::Construct(elems)) = defs.get(&comp_id) {
                            if let Some(&el) = elems.get(lane_idx) {
                                let el = resolve(el, remap);
                                if tbl.id_types.get(&el).copied() == Some(res_ty) {
                                    return Some(el);
                                }
                            }
                        }
                        None
                    };

                    if let Some(direct) = try_direct_elem(comp, lane, m, tbl, defs, remap) {
                        replaced_with = Some(direct);
                    } else if let Some(DefPattern::CompositeInsert(obj, base, ins_idx)) =
                        defs.get(&comp).cloned()
                    {
                        if ins_idx as usize == lane {
                            let obj_r = resolve(obj, remap);
                            if tbl.id_types.get(&obj_r).copied() == Some(res_ty) {
                                replaced_with = Some(obj_r);
                            }
                        } else {
                            let base_r = resolve(base, remap);
                            if let Some(direct) = try_direct_elem(base_r, lane, m, tbl, defs, remap)
                            {
                                replaced_with = Some(direct);
                            } else {
                                inst = SpvInst::new(
                                    OP_COMPOSITE_EXTRACT,
                                    vec![res_ty, res_id, base_r, lane as u32],
                                );
                                defs.insert(res_id, DefPattern::Extract(base_r, lane as u32));
                                *changed = true;
                                stats.peephole_folds += 1;
                            }
                        }
                    } else if let Some(DefPattern::Shuffle(v1, v2, sels)) = defs.get(&comp).cloned()
                    {
                        if let Some(&sel) = sels.get(lane) {
                            if sel != 0xFFFF_FFFF {
                                let v1_r = resolve(v1, remap);
                                let v2_r = resolve(v2, remap);
                                if let Some(n1) = tbl.vec_len_of_id(v1_r) {
                                    let sel_idx = sel as usize;
                                    if sel_idx < n1 {
                                        if let Some(direct) =
                                            try_direct_elem(v1_r, sel_idx, m, tbl, defs, remap)
                                        {
                                            replaced_with = Some(direct);
                                        } else {
                                            inst = SpvInst::new(
                                                OP_COMPOSITE_EXTRACT,
                                                vec![res_ty, res_id, v1_r, sel],
                                            );
                                            defs.insert(res_id, DefPattern::Extract(v1_r, sel));
                                            *changed = true;
                                            stats.peephole_folds += 1;
                                        }
                                    } else if let Some(n2) = tbl.vec_len_of_id(v2_r) {
                                        let lane2 = sel_idx - n1;
                                        if lane2 < n2 {
                                            if let Some(direct) =
                                                try_direct_elem(v2_r, lane2, m, tbl, defs, remap)
                                            {
                                                replaced_with = Some(direct);
                                            } else {
                                                inst = SpvInst::new(
                                                    OP_COMPOSITE_EXTRACT,
                                                    vec![res_ty, res_id, v2_r, lane2 as u32],
                                                );
                                                defs.insert(
                                                    res_id,
                                                    DefPattern::Extract(v2_r, lane2 as u32),
                                                );
                                                *changed = true;
                                                stats.peephole_folds += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OP_COMPOSITE_INSERT if inst.ops.len() == 5 => {
                    let obj = inst.ops[2];
                    let comp = inst.ops[3];
                    let ins_idx = inst.ops[4];
                    if let Some(DefPattern::Extract(ex_base, ex_idx)) = defs.get(&obj) {
                        if resolve(*ex_base, remap) == comp && *ex_idx == ins_idx {
                            replaced_with = Some(comp);
                        }
                    }
                    if replaced_with.is_none() {
                        if let Some(elems) = tbl.const_composites.get(&comp).cloned() {
                            if tbl.is_constant_id(obj)
                                && (ins_idx as usize) < elems.len()
                                && tbl.id_types.get(&obj).copied()
                                    == tbl.id_types.get(&elems[ins_idx as usize]).copied()
                            {
                                let mut new_elems = elems;
                                new_elems[ins_idx as usize] = obj;
                                if let Some(nc) =
                                    tbl.get_or_create_const_composite(m, res_ty, &new_elems)
                                {
                                    replaced_with = Some(nc);
                                }
                            }
                        } else if let Some(DefPattern::CompositeInsert(_, base, prev_idx)) =
                            defs.get(&comp).cloned()
                        {
                            if prev_idx == ins_idx {
                                let base_r = resolve(base, remap);
                                inst = SpvInst::new(
                                    OP_COMPOSITE_INSERT,
                                    vec![res_ty, res_id, obj, base_r, ins_idx],
                                );
                                defs.insert(
                                    res_id,
                                    DefPattern::CompositeInsert(obj, base_r, ins_idx),
                                );
                                *changed = true;
                                stats.peephole_folds += 1;
                            }
                        }
                    }
                }
                OP_VECTOR_SHUFFLE if inst.ops.len() >= 6 => {
                    let v1 = inst.ops[2];
                    let v2 = inst.ops[3];
                    let n1_opt = tbl.vec_len_of_id(v1);
                    let n2_opt = tbl.vec_len_of_id(v2);
                    // Canonicalize duplicate source vector selectors >= n1 down to 0..n1.
                    if v1 == v2 {
                        if let Some(n1) = n1_opt {
                            let mut canon_changed = false;
                            for sel in &mut inst.ops[4..] {
                                if *sel != 0xFFFF_FFFF
                                    && (*sel as usize) >= n1
                                    && (*sel as usize) - n1 < n1
                                {
                                    *sel -= n1 as u32;
                                    canon_changed = true;
                                }
                            }
                            if canon_changed {
                                defs.insert(
                                    res_id,
                                    DefPattern::Shuffle(v1, v2, inst.ops[4..].to_vec()),
                                );
                                *changed = true;
                                stats.peephole_folds += 1;
                            }
                        }
                    }
                    let sels = &inst.ops[4..];
                    let res_len = sels.len();
                    if n1_opt == Some(res_len)
                        && tbl.id_types.get(&v1).copied() == Some(res_ty)
                        && sels.iter().enumerate().all(|(i, &s)| s == i as u32)
                    {
                        replaced_with = Some(v1);
                    } else if let (Some(n1), Some(n2)) = (n1_opt, n2_opt) {
                        if n2 == res_len
                            && tbl.id_types.get(&v2).copied() == Some(res_ty)
                            && sels.iter().enumerate().all(|(i, &s)| s == (n1 + i) as u32)
                        {
                            replaced_with = Some(v2);
                        } else if let Some(elem_ty) = tbl.vec_elem_ty(res_ty) {
                            let resolve_vec_elem = |src: u32,
                                                    idx: usize,
                                                    m: &mut SpvModule,
                                                    tbl: &mut ModuleTables,
                                                    defs: &HashMap<u32, DefPattern>,
                                                    remap: &HashMap<u32, u32>|
                             -> Option<u32> {
                                if let Some(elems) = tbl.const_composites.get(&src) {
                                    let el = *elems.get(idx)?;
                                    return (tbl.id_types.get(&el).copied() == Some(elem_ty))
                                        .then_some(el);
                                }
                                if tbl.const_nulls.contains(&src) {
                                    let src_ty = tbl.id_types.get(&src).copied()?;
                                    if tbl.vec_elem_ty(src_ty) == Some(elem_ty) {
                                        return tbl.get_or_create_scalar_zero(m, elem_ty);
                                    }
                                }
                                if let Some(DefPattern::Construct(elems)) = defs.get(&src) {
                                    let el = resolve(*elems.get(idx)?, remap);
                                    return (tbl.id_types.get(&el).copied() == Some(elem_ty))
                                        .then_some(el);
                                }
                                None
                            };
                            let mut gathered = Vec::with_capacity(res_len);
                            let mut ok = true;
                            for &s in sels {
                                if s == 0xFFFF_FFFF {
                                    ok = false;
                                    break;
                                }
                                let si = s as usize;
                                let picked = if si < n1 {
                                    resolve_vec_elem(v1, si, m, tbl, defs, remap)
                                } else if si - n1 < n2 {
                                    resolve_vec_elem(v2, si - n1, m, tbl, defs, remap)
                                } else {
                                    None
                                };
                                if let Some(el) = picked {
                                    gathered.push(el);
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok && gathered.len() == res_len {
                                if gathered.iter().all(|&el| tbl.is_constant_id(el)) {
                                    if let Some(nc) =
                                        tbl.get_or_create_const_composite(m, res_ty, &gathered)
                                    {
                                        replaced_with = Some(nc);
                                    }
                                } else {
                                    let mut ops = Vec::with_capacity(2 + gathered.len());
                                    ops.push(res_ty);
                                    ops.push(res_id);
                                    ops.extend_from_slice(&gathered);
                                    inst = SpvInst::new(OP_COMPOSITE_CONSTRUCT, ops);
                                    defs.insert(res_id, DefPattern::Construct(gathered));
                                    *changed = true;
                                    stats.peephole_folds += 1;
                                }
                            }
                        }
                    }
                }
                OP_COMPOSITE_CONSTRUCT if inst.ops.len() >= 4 => {
                    if let (Some(elem_ty), Some(tinfo)) =
                        (tbl.vec_elem_ty(res_ty), tbl.types.get(&res_ty).cloned())
                    {
                        let elems = &inst.ops[2..];
                        if elems.len() == tinfo.width_or_count as usize
                            && elems
                                .iter()
                                .all(|el| tbl.id_types.get(el).copied() == Some(elem_ty))
                        {
                            if elems.iter().all(|el| tbl.is_constant_id(*el)) {
                                if let Some(nc) =
                                    tbl.get_or_create_const_composite(m, res_ty, elems)
                                {
                                    replaced_with = Some(nc);
                                }
                            } else {
                                let mut same_src: Option<u32> = None;
                                let mut is_identity = true;
                                for (i, &el) in elems.iter().enumerate() {
                                    match defs.get(&el) {
                                        Some(DefPattern::Extract(src, idx))
                                            if *idx as usize == i =>
                                        {
                                            let src_r = resolve(*src, remap);
                                            if tbl.id_types.get(&src_r).copied() != Some(res_ty) {
                                                is_identity = false;
                                                break;
                                            }
                                            if let Some(prev) = same_src {
                                                if prev != src_r {
                                                    is_identity = false;
                                                    break;
                                                }
                                            } else {
                                                same_src = Some(src_r);
                                            }
                                        }
                                        _ => {
                                            is_identity = false;
                                            break;
                                        }
                                    }
                                }
                                if is_identity {
                                    if let Some(src_v) = same_src {
                                        replaced_with = Some(src_v);
                                    }
                                }
                            }
                        }
                    }
                }
                OP_NOT if inst.ops.len() == 3 && tbl.is_32bit_int_scalar(res_ty) => {
                    let src = inst.ops[2];
                    if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                        replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, !*bits));
                    } else if let Some(DefPattern::BitNot(inner)) = defs.get(&src) {
                        replaced_with = Some(resolve(*inner, remap));
                    }
                }
                OP_S_NEGATE if inst.ops.len() == 3 && tbl.is_32bit_int_scalar(res_ty) => {
                    let src = inst.ops[2];
                    if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                        replaced_with =
                            Some(tbl.get_or_create_const_32(m, res_ty, 0u32.wrapping_sub(*bits)));
                    } else if let Some(DefPattern::SNegate(inner)) = defs.get(&src) {
                        replaced_with = Some(resolve(*inner, remap));
                    }
                }
                OP_BIT_REVERSE if inst.ops.len() == 3 && tbl.is_32bit_int_scalar(res_ty) => {
                    let src = inst.ops[2];
                    if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                        replaced_with =
                            Some(tbl.get_or_create_const_32(m, res_ty, bits.reverse_bits()));
                    } else if let Some(DefPattern::BitReverse(inner)) = defs.get(&src) {
                        let inner = resolve(*inner, remap);
                        if tbl.id_types.get(&inner).copied() == Some(res_ty) {
                            replaced_with = Some(inner);
                        }
                    }
                }
                OP_IS_NAN if inst.ops.len() == 3 => {
                    let src = inst.ops[2];
                    if tbl
                        .id_types
                        .get(&src)
                        .is_some_and(|&t| tbl.is_32bit_float_scalar(t))
                    {
                        if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                            if let Some(nc) =
                                tbl.get_or_create_bool_const(m, f32::from_bits(*bits).is_nan())
                            {
                                replaced_with = Some(nc);
                            }
                        }
                    }
                }
                OP_IS_INF if inst.ops.len() == 3 => {
                    let src = inst.ops[2];
                    if tbl
                        .id_types
                        .get(&src)
                        .is_some_and(|&t| tbl.is_32bit_float_scalar(t))
                    {
                        if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                            if let Some(nc) =
                                tbl.get_or_create_bool_const(m, f32::from_bits(*bits).is_infinite())
                            {
                                replaced_with = Some(nc);
                            }
                        }
                    }
                }
                OP_BIT_COUNT if inst.ops.len() == 3 && tbl.is_32bit_int_scalar(res_ty) => {
                    let src = inst.ops[2];
                    if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&src) {
                        replaced_with =
                            Some(tbl.get_or_create_const_32(m, res_ty, bits.count_ones()));
                    }
                }
                OP_BIT_FIELD_U_EXTRACT
                    if inst.ops.len() == 5 && tbl.is_32bit_int_scalar(res_ty) =>
                {
                    let c_base = tbl.consts.get(&inst.ops[2]).copied();
                    let c_off = tbl.consts.get(&inst.ops[3]).copied();
                    let c_cnt = tbl.consts.get(&inst.ops[4]).copied();
                    if let (
                        Some(ConstVal::Scalar32 { bits: base, .. }),
                        Some(ConstVal::Scalar32 { bits: offset, .. }),
                        Some(ConstVal::Scalar32 { bits: count, .. }),
                    ) = (c_base, c_off, c_cnt)
                    {
                        if offset <= 32 && count <= 32 && offset.saturating_add(count) <= 32 {
                            let out = if count == 0 {
                                0
                            } else if count == 32 {
                                base
                            } else {
                                (base >> offset) & ((1u32 << count) - 1)
                            };
                            replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, out));
                        }
                    } else if matches!(
                        c_off,
                        Some(ConstVal::Scalar32 { bits, .. }) if bits <= 32
                    ) && matches!(c_cnt, Some(ConstVal::Scalar32 { bits: 0, .. }))
                    {
                        replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, 0));
                    } else if matches!(c_off, Some(ConstVal::Scalar32 { bits: 0, .. }))
                        && matches!(c_cnt, Some(ConstVal::Scalar32 { bits: 32, .. }))
                    {
                        replaced_with = Some(inst.ops[2]);
                    }
                }
                OP_BIT_FIELD_S_EXTRACT
                    if inst.ops.len() == 5 && tbl.is_32bit_int_scalar(res_ty) =>
                {
                    let c_base = tbl.consts.get(&inst.ops[2]).copied();
                    let c_off = tbl.consts.get(&inst.ops[3]).copied();
                    let c_cnt = tbl.consts.get(&inst.ops[4]).copied();
                    if let (
                        Some(ConstVal::Scalar32 { bits: base, .. }),
                        Some(ConstVal::Scalar32 { bits: offset, .. }),
                        Some(ConstVal::Scalar32 { bits: count, .. }),
                    ) = (c_base, c_off, c_cnt)
                    {
                        if offset <= 32 && count <= 32 && offset.saturating_add(count) <= 32 {
                            let out = if count == 0 {
                                0
                            } else {
                                (((base << (32 - offset - count)) as i32) >> (32 - count)) as u32
                            };
                            replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, out));
                        }
                    } else if matches!(
                        c_off,
                        Some(ConstVal::Scalar32 { bits, .. }) if bits <= 32
                    ) && matches!(c_cnt, Some(ConstVal::Scalar32 { bits: 0, .. }))
                    {
                        replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, 0));
                    } else if matches!(c_off, Some(ConstVal::Scalar32 { bits: 0, .. }))
                        && matches!(c_cnt, Some(ConstVal::Scalar32 { bits: 32, .. }))
                    {
                        replaced_with = Some(inst.ops[2]);
                    }
                }
                OP_BIT_FIELD_INSERT if inst.ops.len() == 6 && tbl.is_32bit_int_scalar(res_ty) => {
                    let c_base = tbl.consts.get(&inst.ops[2]).copied();
                    let c_ins = tbl.consts.get(&inst.ops[3]).copied();
                    let c_off = tbl.consts.get(&inst.ops[4]).copied();
                    let c_cnt = tbl.consts.get(&inst.ops[5]).copied();
                    if let (
                        Some(ConstVal::Scalar32 { bits: base, .. }),
                        Some(ConstVal::Scalar32 { bits: insert, .. }),
                        Some(ConstVal::Scalar32 { bits: offset, .. }),
                        Some(ConstVal::Scalar32 { bits: count, .. }),
                    ) = (c_base, c_ins, c_off, c_cnt)
                    {
                        if offset <= 32 && count <= 32 && offset.saturating_add(count) <= 32 {
                            let out = if count == 0 {
                                base
                            } else if count == 32 {
                                insert
                            } else {
                                let mask = ((1u32 << count) - 1) << offset;
                                (base & !mask) | ((insert << offset) & mask)
                            };
                            replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, out));
                        }
                    } else if matches!(
                        c_off,
                        Some(ConstVal::Scalar32 { bits, .. }) if bits <= 32
                    ) && matches!(c_cnt, Some(ConstVal::Scalar32 { bits: 0, .. }))
                    {
                        replaced_with = Some(inst.ops[2]);
                    } else if matches!(c_off, Some(ConstVal::Scalar32 { bits: 0, .. }))
                        && matches!(c_cnt, Some(ConstVal::Scalar32 { bits: 32, .. }))
                    {
                        replaced_with = Some(inst.ops[3]);
                    }
                }
                OP_LOGICAL_NOT if inst.ops.len() == 3 => {
                    let src = inst.ops[2];
                    if let Some(ConstVal::Bool(b)) = tbl.consts.get(&src) {
                        if let Some(nc) = tbl.get_or_create_bool_const(m, !*b) {
                            replaced_with = Some(nc);
                        }
                    } else if let Some(DefPattern::LogicalNot(inner)) = defs.get(&src) {
                        replaced_with = Some(resolve(*inner, remap));
                    }
                }
                OP_SELECT if inst.ops.len() == 5 => {
                    let cond = inst.ops[2];
                    let t_val = inst.ops[3];
                    let f_val = inst.ops[4];
                    if t_val == f_val {
                        replaced_with = Some(t_val);
                    } else if let Some(ConstVal::Bool(b)) = tbl.consts.get(&cond) {
                        replaced_with = Some(if *b { t_val } else { f_val });
                    } else if let Some(DefPattern::LogicalNot(inner)) = defs.get(&cond) {
                        inst.ops[2] = resolve(*inner, remap);
                        inst.ops[3] = f_val;
                        inst.ops[4] = t_val;
                        defs.insert(
                            res_id,
                            DefPattern::Select(res_ty, inst.ops[2], inst.ops[3], inst.ops[4]),
                        );
                        *changed = true;
                    }
                }
                OP_I_NOT_EQUAL | OP_I_EQUAL if inst.ops.len() == 4 => {
                    let a = inst.ops[2];
                    let b = inst.ops[3];
                    let is_bool_scalar =
                        tbl.types.get(&res_ty).is_some_and(|t| t.op == OP_TYPE_BOOL);
                    if a == b && is_bool_scalar {
                        if let Some(nc) = tbl.get_or_create_bool_const(m, inst.op == OP_I_EQUAL) {
                            replaced_with = Some(nc);
                        }
                    } else if is_bool_scalar {
                        if let (
                            Some(ConstVal::Scalar32 { bits: ba, .. }),
                            Some(ConstVal::Scalar32 { bits: bb, .. }),
                        ) = (tbl.consts.get(&a), tbl.consts.get(&b))
                        {
                            if let Some(res) = eval_const_cmp(inst.op, *ba, *bb) {
                                if let Some(nc) = tbl.get_or_create_bool_const(m, res) {
                                    replaced_with = Some(nc);
                                }
                            }
                        } else {
                            let (sel_id, cmp_zero) = if matches!(
                                tbl.consts.get(&b),
                                Some(ConstVal::Scalar32 { bits: 0, .. })
                            ) {
                                (a, true)
                            } else if matches!(
                                tbl.consts.get(&a),
                                Some(ConstVal::Scalar32 { bits: 0, .. })
                            ) {
                                (b, true)
                            } else {
                                (0, false)
                            };
                            if cmp_zero {
                                if let Some(DefPattern::Select(_, cond, ct, cf)) = defs.get(&sel_id)
                                {
                                    if let (
                                        Some(ConstVal::Scalar32 { bits: bt, .. }),
                                        Some(ConstVal::Scalar32 { bits: bf, .. }),
                                    ) = (
                                        tbl.consts.get(&resolve(*ct, remap)),
                                        tbl.consts.get(&resolve(*cf, remap)),
                                    ) {
                                        let nc = resolve(*cond, remap);
                                        if *bt != 0 && *bf == 0 {
                                            if inst.op == OP_I_NOT_EQUAL {
                                                replaced_with = Some(nc);
                                            } else {
                                                inst = SpvInst::new(
                                                    OP_LOGICAL_NOT,
                                                    vec![res_ty, res_id, nc],
                                                );
                                                defs.insert(res_id, DefPattern::LogicalNot(nc));
                                                *changed = true;
                                            }
                                        } else if *bt == 0 && *bf != 0 {
                                            if inst.op == OP_I_EQUAL {
                                                replaced_with = Some(nc);
                                            } else {
                                                inst = SpvInst::new(
                                                    OP_LOGICAL_NOT,
                                                    vec![res_ty, res_id, nc],
                                                );
                                                defs.insert(res_id, DefPattern::LogicalNot(nc));
                                                *changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL if inst.ops.len() == 4 => {
                    let a = inst.ops[2];
                    let b = inst.ops[3];
                    let is_bool_scalar =
                        tbl.types.get(&res_ty).is_some_and(|t| t.op == OP_TYPE_BOOL);
                    if is_bool_scalar {
                        let ca = match tbl.consts.get(&a) {
                            Some(ConstVal::Bool(v)) => Some(*v),
                            _ => None,
                        };
                        let cb = match tbl.consts.get(&b) {
                            Some(ConstVal::Bool(v)) => Some(*v),
                            _ => None,
                        };
                        if a == b {
                            if let Some(nc) =
                                tbl.get_or_create_bool_const(m, inst.op == OP_LOGICAL_EQUAL)
                            {
                                replaced_with = Some(nc);
                            }
                        } else if let (Some(va), Some(vb)) = (ca, cb) {
                            let res = if inst.op == OP_LOGICAL_EQUAL {
                                va == vb
                            } else {
                                va != vb
                            };
                            if let Some(nc) = tbl.get_or_create_bool_const(m, res) {
                                replaced_with = Some(nc);
                            }
                        } else if (inst.op == OP_LOGICAL_EQUAL && cb == Some(true))
                            || (inst.op == OP_LOGICAL_NOT_EQUAL && cb == Some(false))
                        {
                            replaced_with = Some(a);
                        } else if (inst.op == OP_LOGICAL_EQUAL && ca == Some(true))
                            || (inst.op == OP_LOGICAL_NOT_EQUAL && ca == Some(false))
                        {
                            replaced_with = Some(b);
                        } else if (inst.op == OP_LOGICAL_EQUAL && cb == Some(false))
                            || (inst.op == OP_LOGICAL_NOT_EQUAL && cb == Some(true))
                        {
                            inst = SpvInst::new(OP_LOGICAL_NOT, vec![res_ty, res_id, a]);
                            defs.insert(res_id, DefPattern::LogicalNot(a));
                            *changed = true;
                        } else if (inst.op == OP_LOGICAL_EQUAL && ca == Some(false))
                            || (inst.op == OP_LOGICAL_NOT_EQUAL && ca == Some(true))
                        {
                            inst = SpvInst::new(OP_LOGICAL_NOT, vec![res_ty, res_id, b]);
                            defs.insert(res_id, DefPattern::LogicalNot(b));
                            *changed = true;
                        }
                    }
                }
                OP_LOGICAL_AND | OP_LOGICAL_OR if inst.ops.len() == 4 => {
                    let a = inst.ops[2];
                    let b = inst.ops[3];
                    if a == b {
                        replaced_with = Some(a);
                    } else {
                        let ca = match tbl.consts.get(&a) {
                            Some(ConstVal::Bool(v)) => Some(*v),
                            _ => None,
                        };
                        let cb = match tbl.consts.get(&b) {
                            Some(ConstVal::Bool(v)) => Some(*v),
                            _ => None,
                        };
                        if inst.op == OP_LOGICAL_AND {
                            match (ca, cb) {
                                (Some(true), _) => replaced_with = Some(b),
                                (_, Some(true)) => replaced_with = Some(a),
                                (Some(false), _) => replaced_with = Some(a),
                                (_, Some(false)) => replaced_with = Some(b),
                                _ => {}
                            }
                        } else {
                            match (ca, cb) {
                                (Some(false), _) => replaced_with = Some(b),
                                (_, Some(false)) => replaced_with = Some(a),
                                (Some(true), _) => replaced_with = Some(a),
                                (_, Some(true)) => replaced_with = Some(b),
                                _ => {}
                            }
                        }
                    }
                }
                OP_F_MUL if inst.ops.len() == 4 && tbl.is_32bit_float_scalar(res_ty) => {
                    let a = inst.ops[2];
                    let b = inst.ops[3];
                    let one_bits = 1.0f32.to_bits();
                    let neg_one_bits = (-1.0f32).to_bits();
                    let two_bits = 2.0f32.to_bits();
                    let ba = match tbl.consts.get(&a) {
                        Some(ConstVal::Scalar32 { bits, .. }) => Some(*bits),
                        _ => None,
                    };
                    let bb = match tbl.consts.get(&b) {
                        Some(ConstVal::Scalar32 { bits, .. }) => Some(*bits),
                        _ => None,
                    };
                    // Strict IEEE-754 safety: do NOT fold x * 0.0 -> 0.0 (breaks NaN, inf, and -0.0).
                    if let (Some(bits_a), Some(bits_b)) = (ba, bb) {
                        if let (Some(fa), Some(fb)) =
                            (is_finite_non_nan_f32(bits_a), is_finite_non_nan_f32(bits_b))
                        {
                            let out = fa * fb;
                            if !out.is_nan() {
                                replaced_with =
                                    Some(tbl.get_or_create_const_32(m, res_ty, out.to_bits()));
                            }
                        }
                    } else if bb == Some(one_bits) {
                        replaced_with = Some(a);
                    } else if ba == Some(one_bits) {
                        replaced_with = Some(b);
                    } else if bb == Some(neg_one_bits) {
                        inst = SpvInst::new(OP_F_NEGATE, vec![res_ty, res_id, a]);
                        defs.insert(res_id, DefPattern::FNegate(a));
                        *changed = true;
                        stats.peephole_folds += 1;
                        stats.strength_reductions += 1;
                    } else if ba == Some(neg_one_bits) {
                        inst = SpvInst::new(OP_F_NEGATE, vec![res_ty, res_id, b]);
                        defs.insert(res_id, DefPattern::FNegate(b));
                        *changed = true;
                        stats.peephole_folds += 1;
                        stats.strength_reductions += 1;
                    } else if bb == Some(two_bits) {
                        // IEEE-754 exact under round-to-nearest-even for all values including +/-0, Inf, NaN.
                        inst = SpvInst::new(OP_F_ADD, vec![res_ty, res_id, a, a]);
                        *changed = true;
                        stats.peephole_folds += 1;
                        stats.strength_reductions += 1;
                    } else if ba == Some(two_bits) {
                        inst = SpvInst::new(OP_F_ADD, vec![res_ty, res_id, b, b]);
                        *changed = true;
                        stats.peephole_folds += 1;
                        stats.strength_reductions += 1;
                    }
                }
                OP_F_ADD if inst.ops.len() == 4 && tbl.is_32bit_float_scalar(res_ty) => {
                    let a = inst.ops[2];
                    let b = inst.ops[3];
                    let known_not_neg_zero =
                        |id: u32, defs: &HashMap<u32, DefPattern>, tbl: &ModuleTables| -> bool {
                            match tbl.consts.get(&id) {
                                Some(ConstVal::Scalar32 { bits, .. }) => *bits != 0x8000_0000,
                                _ => matches!(defs.get(&id), Some(DefPattern::FAbs)),
                            }
                        };
                    let ba = match tbl.consts.get(&a) {
                        Some(ConstVal::Scalar32 { bits, .. }) => Some(*bits),
                        _ => None,
                    };
                    let bb = match tbl.consts.get(&b) {
                        Some(ConstVal::Scalar32 { bits, .. }) => Some(*bits),
                        _ => None,
                    };
                    if let (Some(bits_a), Some(bits_b)) = (ba, bb) {
                        if let (Some(fa), Some(fb)) =
                            (is_finite_non_nan_f32(bits_a), is_finite_non_nan_f32(bits_b))
                        {
                            let out = fa + fb;
                            if !out.is_nan() {
                                replaced_with =
                                    Some(tbl.get_or_create_const_32(m, res_ty, out.to_bits()));
                            }
                        }
                    } else if bb.is_some_and(|bits| is_f32_zero_bits(bits).1)
                        || (bb.is_some_and(|bits| is_f32_zero_bits(bits).0)
                            && known_not_neg_zero(a, defs, tbl))
                    {
                        // x + (-0.0) == x unconditionally; x + (+0.0) == x when x cannot be -0.0.
                        replaced_with = Some(a);
                    } else if ba.is_some_and(|bits| is_f32_zero_bits(bits).1)
                        || (ba.is_some_and(|bits| is_f32_zero_bits(bits).0)
                            && known_not_neg_zero(b, defs, tbl))
                    {
                        replaced_with = Some(b);
                    } else if let Some(DefPattern::FNegate(nb)) = defs.get(&b) {
                        let nb = resolve(*nb, remap);
                        inst = SpvInst::new(OP_F_SUB, vec![res_ty, res_id, a, nb]);
                        *changed = true;
                        stats.peephole_folds += 1;
                    } else if let Some(DefPattern::FNegate(na)) = defs.get(&a) {
                        let na = resolve(*na, remap);
                        inst = SpvInst::new(OP_F_SUB, vec![res_ty, res_id, b, na]);
                        *changed = true;
                        stats.peephole_folds += 1;
                    }
                }
                OP_F_SUB if inst.ops.len() == 4 && tbl.is_32bit_float_scalar(res_ty) => {
                    let a = inst.ops[2];
                    let b = inst.ops[3];
                    let known_not_neg_zero =
                        |id: u32, defs: &HashMap<u32, DefPattern>, tbl: &ModuleTables| -> bool {
                            match tbl.consts.get(&id) {
                                Some(ConstVal::Scalar32 { bits, .. }) => *bits != 0x8000_0000,
                                _ => matches!(defs.get(&id), Some(DefPattern::FAbs)),
                            }
                        };
                    let ba = match tbl.consts.get(&a) {
                        Some(ConstVal::Scalar32 { bits, .. }) => Some(*bits),
                        _ => None,
                    };
                    let bb = match tbl.consts.get(&b) {
                        Some(ConstVal::Scalar32 { bits, .. }) => Some(*bits),
                        _ => None,
                    };
                    // Strict IEEE-754 safety: do NOT fold x - x -> 0.0 (breaks NaN and inf).
                    if let (Some(bits_a), Some(bits_b)) = (ba, bb) {
                        if let (Some(fa), Some(fb)) =
                            (is_finite_non_nan_f32(bits_a), is_finite_non_nan_f32(bits_b))
                        {
                            let out = fa - fb;
                            if !out.is_nan() {
                                replaced_with =
                                    Some(tbl.get_or_create_const_32(m, res_ty, out.to_bits()));
                            }
                        }
                    } else if bb.is_some_and(|bits| is_f32_zero_bits(bits).0)
                        || (bb.is_some_and(|bits| is_f32_zero_bits(bits).1)
                            && known_not_neg_zero(a, defs, tbl))
                    {
                        // x - (+0.0) == x unconditionally; x - (-0.0) == x when x cannot be -0.0.
                        replaced_with = Some(a);
                    } else if let Some(DefPattern::FNegate(nb)) = defs.get(&b) {
                        let nb = resolve(*nb, remap);
                        inst = SpvInst::new(OP_F_ADD, vec![res_ty, res_id, a, nb]);
                        *changed = true;
                        stats.peephole_folds += 1;
                    }
                }
                OP_F_DIV if inst.ops.len() == 4 => {
                    let a = inst.ops[2];
                    let b = inst.ops[3];
                    // Bit-exact fold for finite normal power-of-two f32 constant divisors.
                    if tbl.is_32bit_float_scalar(res_ty) {
                        if let Some(ConstVal::Scalar32 { bits, .. }) = tbl.consts.get(&b) {
                            if *bits == 1.0f32.to_bits() {
                                replaced_with = Some(a);
                            } else if *bits == (-1.0f32).to_bits() {
                                inst = SpvInst::new(OP_F_NEGATE, vec![res_ty, res_id, a]);
                                defs.insert(res_id, DefPattern::FNegate(a));
                                *changed = true;
                                stats.peephole_folds += 1;
                            } else {
                                let exp = (bits >> 23) & 0xFF;
                                let mant = bits & 0x007F_FFFF;
                                if mant == 0 && (2..=253).contains(&exp) {
                                    let sign = bits & 0x8000_0000;
                                    let inv_exp = 254 - exp;
                                    let inv_bits = sign | (inv_exp << 23);
                                    let inv_c = tbl.get_or_create_const_32(m, res_ty, inv_bits);
                                    inst = SpvInst::new(OP_F_MUL, vec![res_ty, res_id, a, inv_c]);
                                    *changed = true;
                                    stats.peephole_folds += 1;
                                }
                            }
                        }
                    }
                }
                OP_I_ADD
                | OP_I_SUB
                | OP_I_MUL
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_SHIFT_RIGHT_ARITHMETIC
                | OP_SHIFT_LEFT_LOGICAL
                | OP_BITWISE_AND
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_U_DIV
                | OP_U_MOD
                | OP_S_DIV
                | OP_S_REM
                    if inst.ops.len() == 4 && tbl.is_32bit_int_scalar(res_ty) =>
                {
                    let a = inst.ops[2];
                    let b = inst.ops[3];
                    let signed = tbl.types.get(&res_ty).is_some_and(|t| t.signed == 1);
                    if let (
                        Some(ConstVal::Scalar32 { bits: ba, .. }),
                        Some(ConstVal::Scalar32 { bits: bb, .. }),
                    ) = (tbl.consts.get(&a), tbl.consts.get(&b))
                    {
                        if let Some(res) = eval_const_int_binop(inst.op, *ba, *bb, signed) {
                            replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, res));
                        }
                    } else {
                        match inst.op {
                            OP_I_ADD | OP_BITWISE_OR | OP_BITWISE_XOR => {
                                if inst.op == OP_BITWISE_OR && a == b {
                                    replaced_with = Some(a);
                                } else if inst.op == OP_BITWISE_XOR && a == b {
                                    replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, 0));
                                } else if inst.op == OP_BITWISE_OR
                                    && tbl.is_32bit_int_scalar(res_ty)
                                    && matches!(
                                        tbl.consts.get(&a),
                                        Some(ConstVal::Scalar32 {
                                            bits: 0xFFFF_FFFF,
                                            ..
                                        })
                                    )
                                {
                                    replaced_with = Some(a);
                                } else if inst.op == OP_BITWISE_OR
                                    && tbl.is_32bit_int_scalar(res_ty)
                                    && matches!(
                                        tbl.consts.get(&b),
                                        Some(ConstVal::Scalar32 {
                                            bits: 0xFFFF_FFFF,
                                            ..
                                        })
                                    )
                                {
                                    replaced_with = Some(b);
                                } else if matches!(
                                    tbl.consts.get(&b),
                                    Some(ConstVal::Scalar32 { bits: 0, .. })
                                ) {
                                    replaced_with = Some(a);
                                } else if matches!(
                                    tbl.consts.get(&a),
                                    Some(ConstVal::Scalar32 { bits: 0, .. })
                                ) {
                                    replaced_with = Some(b);
                                }
                            }
                            OP_I_SUB
                            | OP_SHIFT_RIGHT_LOGICAL
                            | OP_SHIFT_RIGHT_ARITHMETIC
                            | OP_SHIFT_LEFT_LOGICAL => {
                                if inst.op == OP_I_SUB && a == b {
                                    replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, 0));
                                } else if matches!(
                                    tbl.consts.get(&b),
                                    Some(ConstVal::Scalar32 { bits: 0, .. })
                                ) {
                                    replaced_with = Some(a);
                                }
                            }
                            OP_I_MUL => {
                                let is_i32_scalar = tbl.is_32bit_scalar(res_ty)
                                    && tbl.types.get(&res_ty).is_some_and(|t| t.op == OP_TYPE_INT);
                                let ca = match tbl.consts.get(&a) {
                                    Some(ConstVal::Scalar32 { bits, .. }) => Some(*bits),
                                    _ => None,
                                };
                                let cb = match tbl.consts.get(&b) {
                                    Some(ConstVal::Scalar32 { bits, .. }) => Some(*bits),
                                    _ => None,
                                };
                                if cb == Some(1) || ca == Some(0) {
                                    replaced_with = Some(a);
                                } else if ca == Some(1) || cb == Some(0) {
                                    replaced_with = Some(b);
                                } else if is_i32_scalar {
                                    if let Some(k) = cb.filter(|&k| k >= 2 && k.is_power_of_two()) {
                                        let sh_c = tbl.get_or_create_const_32(
                                            m,
                                            res_ty,
                                            k.trailing_zeros(),
                                        );
                                        inst = SpvInst::new(
                                            OP_SHIFT_LEFT_LOGICAL,
                                            vec![res_ty, res_id, a, sh_c],
                                        );
                                        *changed = true;
                                        stats.peephole_folds += 1;
                                        stats.strength_reductions += 1;
                                    } else if let Some(k) =
                                        ca.filter(|&k| k >= 2 && k.is_power_of_two())
                                    {
                                        let sh_c = tbl.get_or_create_const_32(
                                            m,
                                            res_ty,
                                            k.trailing_zeros(),
                                        );
                                        inst = SpvInst::new(
                                            OP_SHIFT_LEFT_LOGICAL,
                                            vec![res_ty, res_id, b, sh_c],
                                        );
                                        *changed = true;
                                        stats.peephole_folds += 1;
                                        stats.strength_reductions += 1;
                                    }
                                }
                            }
                            OP_U_DIV => {
                                let is_i32_scalar = tbl.is_32bit_scalar(res_ty)
                                    && tbl.types.get(&res_ty).is_some_and(|t| t.op == OP_TYPE_INT);
                                if is_i32_scalar {
                                    if let Some(ConstVal::Scalar32 { bits: k, .. }) =
                                        tbl.consts.get(&b).copied()
                                    {
                                        if k == 1 {
                                            replaced_with = Some(a);
                                            stats.strength_reductions += 1;
                                        } else if k >= 2 && k.is_power_of_two() {
                                            let sh_c = tbl.get_or_create_const_32(
                                                m,
                                                res_ty,
                                                k.trailing_zeros(),
                                            );
                                            inst = SpvInst::new(
                                                OP_SHIFT_RIGHT_LOGICAL,
                                                vec![res_ty, res_id, a, sh_c],
                                            );
                                            *changed = true;
                                            stats.peephole_folds += 1;
                                            stats.strength_reductions += 1;
                                        }
                                    }
                                }
                            }
                            OP_U_MOD => {
                                let is_i32_scalar = tbl.is_32bit_scalar(res_ty)
                                    && tbl.types.get(&res_ty).is_some_and(|t| t.op == OP_TYPE_INT);
                                if is_i32_scalar {
                                    if let Some(ConstVal::Scalar32 { bits: k, .. }) =
                                        tbl.consts.get(&b).copied()
                                    {
                                        if k == 1 {
                                            replaced_with =
                                                Some(tbl.get_or_create_const_32(m, res_ty, 0));
                                            stats.strength_reductions += 1;
                                        } else if k >= 2 && k.is_power_of_two() {
                                            let mask_c =
                                                tbl.get_or_create_const_32(m, res_ty, k - 1);
                                            inst = SpvInst::new(
                                                OP_BITWISE_AND,
                                                vec![res_ty, res_id, a, mask_c],
                                            );
                                            *changed = true;
                                            stats.peephole_folds += 1;
                                            stats.strength_reductions += 1;
                                        }
                                    }
                                }
                            }
                            OP_S_DIV => {
                                // Safe for all i32 values including i32::MIN. Never fold / 0 or / -1.
                                if matches!(
                                    tbl.consts.get(&b),
                                    Some(ConstVal::Scalar32 { bits: 1, .. })
                                ) {
                                    replaced_with = Some(a);
                                    stats.strength_reductions += 1;
                                }
                            }
                            OP_S_REM => {
                                // Safe for all i32 values including i32::MIN. Never fold % 0 or % -1.
                                if matches!(
                                    tbl.consts.get(&b),
                                    Some(ConstVal::Scalar32 { bits: 1, .. })
                                ) {
                                    replaced_with = Some(tbl.get_or_create_const_32(m, res_ty, 0));
                                    stats.strength_reductions += 1;
                                }
                            }
                            OP_BITWISE_AND => {
                                if a == b
                                    || matches!(
                                        tbl.consts.get(&a),
                                        Some(ConstVal::Scalar32 { bits: 0, .. })
                                    )
                                    || matches!(
                                        tbl.consts.get(&b),
                                        Some(ConstVal::Scalar32 {
                                            bits: 0xFFFF_FFFF,
                                            ..
                                        })
                                    )
                                {
                                    replaced_with = Some(a);
                                } else if matches!(
                                    tbl.consts.get(&b),
                                    Some(ConstVal::Scalar32 { bits: 0, .. })
                                ) || matches!(
                                    tbl.consts.get(&a),
                                    Some(ConstVal::Scalar32 {
                                        bits: 0xFFFF_FFFF,
                                        ..
                                    })
                                ) {
                                    replaced_with = Some(b);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                OP_U_GREATER_THAN
                | OP_U_GREATER_THAN_EQUAL
                | OP_U_LESS_THAN
                | OP_U_LESS_THAN_EQUAL
                | OP_S_GREATER_THAN
                | OP_S_GREATER_THAN_EQUAL
                | OP_S_LESS_THAN
                | OP_S_LESS_THAN_EQUAL
                | OP_F_ORD_EQUAL
                | OP_F_ORD_NOT_EQUAL
                | OP_F_UNORD_NOT_EQUAL
                | OP_F_ORD_LESS_THAN
                | OP_F_ORD_GREATER_THAN
                | OP_F_ORD_LESS_THAN_EQUAL
                | OP_F_ORD_GREATER_THAN_EQUAL
                    if inst.ops.len() == 4 =>
                {
                    if let (
                        Some(ConstVal::Scalar32 { bits: ba, .. }),
                        Some(ConstVal::Scalar32 { bits: bb, .. }),
                    ) = (tbl.consts.get(&inst.ops[2]), tbl.consts.get(&inst.ops[3]))
                    {
                        if let Some(res) = eval_const_cmp(inst.op, *ba, *bb) {
                            if let Some(nc) = tbl.get_or_create_bool_const(m, res) {
                                replaced_with = Some(nc);
                            }
                        }
                    }
                }
                _ => {}
            }

            if let Some(rep) = replaced_with {
                if !tbl.protected_ids.contains(&res_id) {
                    remap.insert(res_id, rep);
                    *changed = true;
                    stats.peephole_folds += 1;
                    continue;
                }
            }

            // Dominator-Tree GVN on pure ops & immutable loads.
            // Never merge or drop IDs carrying NonUniform or other decorations/names.
            let gvn_key = if tbl.decorated_ids.non_uniform.contains(&res_id)
                || tbl.protected_ids.contains(&res_id)
            {
                None
            } else if inst.op == OP_LOAD && inst.ops.len() == 3 && !tbl.has_coherent_or_volatile {
                let ptr = inst.ops[2];
                let is_immutable = !tbl.decorated_ids.non_uniform.contains(&ptr)
                    && match ptr_sc.get(&ptr).copied() {
                        Some(SC_UNIFORM_CONSTANT | SC_INPUT | SC_UNIFORM) => true,
                        Some(SC_STORAGE_BUFFER) if !tbl.has_ssbo_write => true,
                        _ => false,
                    };
                if is_immutable {
                    Some(GvnKey {
                        op: OP_LOAD,
                        ty: res_ty,
                        args: vec![ptr],
                    })
                } else {
                    None
                }
            } else if inst.is_pure_for_gvn() {
                canonicalize_gvn_key(inst.op, res_ty, &inst.ops, tbl.glsl_ext_id)
            } else {
                None
            };

            if let Some(key) = gvn_key {
                if let Some(&existing) = gvn_map.get(&key) {
                    remap.insert(res_id, existing);
                    *changed = true;
                    stats.gvn_cse_eliminated += 1;
                    continue;
                }
                gvn_map.insert(key.clone(), res_id);
                gvn_undo.push(key);
            }

            new_insts.push(inst);
        }

        let b = &mut m.functions[f_idx].blocks[bi];
        b.insts = new_insts;
        if let Some(m_inst) = &mut b.merge {
            m_inst.visit_used_ids_mut(|id| *id = resolve(*id, remap));
        }
        b.term.visit_used_ids_mut(|id| *id = resolve(*id, remap));

        // Fold constant-condition or identical-target OpBranchConditional.
        if b.term.op == OP_BRANCH_CONDITIONAL && b.term.ops.len() >= 3 {
            let t_lbl = b.term.ops[1];
            let f_lbl = b.term.ops[2];
            let folded_target = if t_lbl == f_lbl {
                Some(t_lbl)
            } else if let Some(ConstVal::Bool(cond_val)) = tbl.consts.get(&b.term.ops[0]) {
                Some(if *cond_val { t_lbl } else { f_lbl })
            } else {
                None
            };
            if let Some(target) = folded_target {
                let drop_merge = match &b.merge {
                    Some(m_inst) if m_inst.op == OP_SELECTION_MERGE => true,
                    Some(m_inst) if m_inst.op == OP_LOOP_MERGE => {
                        m_inst.ops.first().copied() == Some(target)
                    }
                    _ => false,
                };
                if drop_merge {
                    b.merge = None;
                }
                b.term = SpvInst::new(OP_BRANCH, vec![target]);
                *changed = true;
            }
        }

        gvn_undo
    }

    enum DomStep {
        Enter(usize),
        Exit(Vec<GvnKey>),
    }

    let mut worklist = vec![DomStep::Enter(0)];
    while let Some(step) = worklist.pop() {
        match step {
            DomStep::Enter(bi) => {
                let gvn_undo = visit_dom_block(
                    bi,
                    m,
                    tbl,
                    f_idx,
                    &uses,
                    &mut defs,
                    &ptr_sc,
                    &mut remap,
                    &mut gvn_map,
                    &mut changed,
                    stats,
                );
                worklist.push(DomStep::Exit(gvn_undo));
                for &child in cfg.dom_children[bi].iter().rev() {
                    worklist.push(DomStep::Enter(child));
                }
            }
            DomStep::Exit(gvn_undo) => {
                for k in gvn_undo {
                    gvn_map.remove(&k);
                }
            }
        }
    }
    replace_ids_in_function(&mut m.functions[f_idx], &remap);
    changed
}

/// Shares `1.0 / d` across repeated scalar f32 `OpFDiv(x, d)` instructions within the same
/// basic block (matching Direct3D SM5 2-ULP div precision while avoiding duplicate IEEE divides).
fn is_plain_or_aligned_load(inst: &SpvInst) -> bool {
    inst.op == OP_LOAD
        && (inst.ops.len() == 3
            || (inst.ops.len() == 4 && inst.ops[3] == 0)
            || (inst.ops.len() == 5 && inst.ops[3] == 0x02))
}

fn is_plain_or_aligned_store(inst: &SpvInst) -> bool {
    inst.op == OP_STORE
        && (inst.ops.len() == 2
            || (inst.ops.len() == 3 && inst.ops[2] == 0)
            || (inst.ops.len() == 4 && inst.ops[2] == 0x02))
}

fn is_local_memory_barrier_or_call(op: u16) -> bool {
    matches!(
        op,
        OP_FUNCTION_CALL
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_BEGIN_INVOCATION_INTERLOCK_EXT
            | OP_END_INVOCATION_INTERLOCK_EXT
            | OP_ATOMIC_LOAD
            | OP_ATOMIC_STORE
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE_WEAK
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
            | OP_ATOMIC_FLAG_TEST_AND_SET
            | OP_ATOMIC_FLAG_CLEAR
            | OP_ATOMIC_F_ADD_EXT
            | OP_TRACE_RAY_KHR
            | OP_EXECUTE_CALLABLE_KHR
            | OP_REPORT_INTERSECTION_KHR
            | OP_RAY_QUERY_INITIALIZE_KHR
            | OP_RAY_QUERY_TERMINATE_KHR
            | OP_RAY_QUERY_GENERATE_INTERSECTION_KHR
            | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR
            | OP_RAY_QUERY_PROCEED_KHR
            | OP_SET_MESH_OUTPUTS_EXT
    )
}

fn resolve_id_chain(map: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let max_steps = map.len();
    let mut steps = 0usize;
    while let Some(&next) = map.get(&id) {
        if next == id || steps >= max_steps {
            break;
        }
        id = next;
        steps += 1;
    }
    id
}

/// Safe intra-block store-to-load forwarding and redundant `OpLoad` elimination
/// for non-escaping, non-aliased scalar/vector `Function`-storage-class variables.
///
/// Disqualifies any variable whose pointer escapes (e.g., via `OpFunctionCall`,
/// `OpAccessChain`, `OpCopyObject`, `OpPhi`, `OpSelect`, `OpStore` value, or
/// volatile/atomic memory access masks). Invalidates tracked values on any
/// intervening store to the variable or any barrier, call, or atomic instruction.
fn local_store_to_load_forward(
    m: &mut SpvModule,
    tbl: &ModuleTables,
    f_idx: usize,
    stats: &mut SpvOptStats,
) -> bool {
    let f = &mut m.functions[f_idx];
    if f.blocks.is_empty() {
        return false;
    }

    // var_id -> (pointee_ty, optional_initializer_id)
    let mut candidates: BTreeMap<u32, (u32, Option<u32>)> = BTreeMap::new();
    for b in &f.blocks {
        for v in &b.vars {
            if v.op != OP_VARIABLE
                || (v.ops.len() != 3 && v.ops.len() != 4)
                || v.ops[2] != SC_FUNCTION
            {
                continue;
            }
            let ptr_ty = v.ops[0];
            let var_id = v.ops[1];
            if tbl.decorated_ids.any_dec.contains(&var_id) {
                continue;
            }
            let Some(ptr_info) = tbl.types.get(&ptr_ty) else {
                continue;
            };
            if ptr_info.op != OP_TYPE_POINTER {
                continue;
            }
            let pointee_ty = ptr_info.scalar_or_elem;
            let Some(pt_info) = tbl.types.get(&pointee_ty) else {
                continue;
            };
            let is_scalar_or_vec = match pt_info.op {
                OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_BOOL => true,
                OP_TYPE_VECTOR if (2..=4).contains(&pt_info.width_or_count) => {
                    let elem_ty = pt_info.scalar_or_elem;
                    tbl.types
                        .get(&elem_ty)
                        .is_some_and(|e| matches!(e.op, OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_BOOL))
                }
                _ => false,
            };
            if is_scalar_or_vec {
                candidates.insert(var_id, (pointee_ty, v.ops.get(3).copied()));
            }
        }
    }
    if candidates.is_empty() {
        return false;
    }

    // Disqualify any candidate whose pointer escapes or aliases via non-load/store uses.
    let mut bad_vars: BTreeSet<u32> = BTreeSet::new();
    let entry_label = f.blocks[0].label_id;
    let mut entry_has_pred = false;
    for b in &f.blocks {
        if b.successors().contains(&entry_label) {
            entry_has_pred = true;
        }
        for v in &b.vars {
            if let Some(&init) = v.ops.get(3) {
                if candidates.contains_key(&init) {
                    bad_vars.insert(init);
                }
            }
        }
        for phi in &b.phis {
            let _ = phi.visit_used_ids(|id| {
                if candidates.contains_key(&id) {
                    bad_vars.insert(id);
                }
            });
        }
        for inst in &b.insts {
            if is_plain_or_aligned_load(inst) {
                let load_ty = inst.ops[0];
                let load_res = inst.ops[1];
                let ptr_id = inst.ops[2];
                if let Some(&(pointee_ty, _)) = candidates.get(&ptr_id) {
                    if load_ty != pointee_ty || tbl.decorated_ids.any_dec.contains(&load_res) {
                        bad_vars.insert(ptr_id);
                    }
                    continue;
                }
            } else if is_plain_or_aligned_store(inst) {
                let ptr_id = inst.ops[0];
                let val_id = inst.ops[1];
                if candidates.contains_key(&val_id) {
                    bad_vars.insert(val_id);
                }
                if candidates.contains_key(&ptr_id) {
                    continue;
                }
            }
            let _ = inst.visit_used_ids(|id| {
                if candidates.contains_key(&id) {
                    bad_vars.insert(id);
                }
            });
        }
        if let Some(m_inst) = &b.merge {
            let _ = m_inst.visit_used_ids(|id| {
                if candidates.contains_key(&id) {
                    bad_vars.insert(id);
                }
            });
        }
        let _ = b.term.visit_used_ids(|id| {
            if candidates.contains_key(&id) {
                bad_vars.insert(id);
            }
        });
    }
    for bad in bad_vars {
        candidates.remove(&bad);
    }
    if candidates.is_empty() {
        return false;
    }

    let mut replacements: HashMap<u32, u32> = HashMap::new();
    let mut forwarded = 0usize;

    for (bi, b) in f.blocks.iter_mut().enumerate() {
        let mut known_val: HashMap<u32, u32> = HashMap::new();
        if bi == 0 && !entry_has_pred {
            for v in &b.vars {
                if v.op == OP_VARIABLE && v.ops.len() == 4 {
                    let var_id = v.ops[1];
                    if candidates.contains_key(&var_id) {
                        known_val.insert(var_id, v.ops[3]);
                    }
                }
            }
        }
        let old_insts = std::mem::take(&mut b.insts);
        b.insts.reserve(old_insts.len());
        for inst in old_insts {
            if is_plain_or_aligned_store(&inst) && candidates.contains_key(&inst.ops[0]) {
                let var_id = inst.ops[0];
                let val_id = resolve_id_chain(&replacements, inst.ops[1]);
                known_val.insert(var_id, val_id);
                b.insts.push(inst);
            } else if is_plain_or_aligned_load(&inst) && candidates.contains_key(&inst.ops[2]) {
                let var_id = inst.ops[2];
                let res_id = inst.ops[1];
                if let Some(&fwd_id) = known_val.get(&var_id) {
                    let resolved = resolve_id_chain(&replacements, fwd_id);
                    replacements.insert(res_id, resolved);
                    forwarded += 1;
                } else {
                    known_val.insert(var_id, res_id);
                    b.insts.push(inst);
                }
            } else {
                if is_local_memory_barrier_or_call(inst.op) {
                    known_val.clear();
                }
                b.insts.push(inst);
            }
        }
    }

    if replacements.is_empty() {
        return false;
    }
    replace_ids_in_function(f, &replacements);
    stats.local_loads_forwarded += forwarded;
    true
}

fn share_block_fdiv_reciprocals(m: &mut SpvModule, tbl: &mut ModuleTables, f_idx: usize) -> bool {
    let mut changed = false;
    let one_bits = 1.0f32.to_bits();

    for bi in 0..m.functions[f_idx].blocks.len() {
        let mut denom_counts: HashMap<(u32, u32), usize> = HashMap::new();
        let mut has_existing_rcp: std::collections::HashSet<(u32, u32)> =
            std::collections::HashSet::new();
        for inst in &m.functions[f_idx].blocks[bi].insts {
            if inst.op == OP_F_DIV && inst.ops.len() == 4 {
                let res_ty = inst.ops[0];
                let res_id = inst.ops[1];
                let num = inst.ops[2];
                let denom = inst.ops[3];
                if tbl.is_32bit_float_scalar(res_ty)
                    && !tbl.consts.contains_key(&denom)
                    && !tbl.decorated_ids.any_dec.contains(&res_id)
                {
                    let is_one = matches!(
                        tbl.consts.get(&num),
                        Some(ConstVal::Scalar32 { bits, .. }) if *bits == one_bits
                    );
                    if is_one {
                        has_existing_rcp.insert((res_ty, denom));
                    } else {
                        *denom_counts.entry((res_ty, denom)).or_default() += 1;
                    }
                }
            }
        }
        denom_counts.retain(|k, c| *c >= 2 || has_existing_rcp.contains(k));
        if denom_counts.is_empty() {
            continue;
        }

        let old_insts = std::mem::take(&mut m.functions[f_idx].blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + denom_counts.len());
        // Track reciprocals strictly in program order so every OpFMul only uses an
        // `OpFDiv 1.0, denom` that already dominates it in this basic block.
        let mut rcp_ids: HashMap<(u32, u32), u32> = HashMap::new();
        for inst in old_insts {
            if inst.op == OP_F_DIV && inst.ops.len() == 4 {
                let res_ty = inst.ops[0];
                let res_id = inst.ops[1];
                let num = inst.ops[2];
                let denom = inst.ops[3];
                let key = (res_ty, denom);
                let is_one = matches!(
                    tbl.consts.get(&num),
                    Some(ConstVal::Scalar32 { bits, .. }) if *bits == one_bits
                );
                if denom_counts.contains_key(&key) && !tbl.decorated_ids.any_dec.contains(&res_id) {
                    if is_one {
                        if let Some(&existing) = rcp_ids.get(&key) {
                            new_insts
                                .push(SpvInst::new(OP_COPY_OBJECT, vec![res_ty, res_id, existing]));
                            changed = true;
                            continue;
                        }
                        rcp_ids.insert(key, res_id);
                    } else {
                        let rcp_id = if let Some(&existing) = rcp_ids.get(&key) {
                            existing
                        } else {
                            let one_c = tbl.get_or_create_const_32(m, res_ty, one_bits);
                            let rid = m.alloc();
                            tbl.id_types.insert(rid, res_ty);
                            new_insts.push(SpvInst::new(OP_F_DIV, vec![res_ty, rid, one_c, denom]));
                            rcp_ids.insert(key, rid);
                            rid
                        };
                        new_insts.push(SpvInst::new(OP_F_MUL, vec![res_ty, res_id, num, rcp_id]));
                        changed = true;
                        continue;
                    }
                }
            }
            new_insts.push(inst);
        }
        m.functions[f_idx].blocks[bi].insts = new_insts;
    }

    changed
}

/// Hoists identical immutable `OpLoad`s, `OpCompositeConstruct`s, and `OpAccessChain`s
/// that occur across multiple sibling blocks to their lowest common dominator (LCD).
fn hoist_invariant_ops_to_lcd(m: &mut SpvModule, tbl: &ModuleTables, f_idx: usize) -> bool {
    let cfg = CfgInfo::compute(&m.functions[f_idx].blocks);
    let mut ptr_sc: HashMap<u32, u32> = tbl.global_var_sc.clone();
    let mut def_block: HashMap<u32, usize> = HashMap::new();
    for &bi in &cfg.rpo_order {
        let b = &m.functions[f_idx].blocks[bi];
        for phi in &b.phis {
            if let Some(rid) = phi.result_id() {
                def_block.insert(rid, bi);
            }
        }
        for v in &b.vars {
            if let Some(rid) = v.result_id() {
                def_block.insert(rid, bi);
            }
        }
        for inst in &b.insts {
            if matches!(
                inst.op,
                OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            ) && inst.ops.len() >= 3
            {
                if let Some(&sc) = ptr_sc.get(&inst.ops[2]) {
                    ptr_sc.insert(inst.ops[1], sc);
                }
            }
            if let Some(rid) = inst.result_id() {
                def_block.insert(rid, bi);
            }
        }
    }

    type HoistKey = (u16, u32, Vec<u32>);
    let mut groups: BTreeMap<HoistKey, Vec<(usize, usize, u32)>> = BTreeMap::new();

    for &bi in &cfg.rpo_order {
        for (ii, inst) in m.functions[f_idx].blocks[bi].insts.iter().enumerate() {
            let Some(res_id) = inst.result_id() else {
                continue;
            };
            if tbl.decorated_ids.non_uniform.contains(&res_id)
                || tbl.decorated_ids.any_dec.contains(&res_id)
            {
                continue;
            }
            let eligible = match inst.op {
                OP_LOAD if inst.ops.len() == 3 && !tbl.has_coherent_or_volatile => {
                    let ptr = inst.ops[2];
                    !tbl.decorated_ids.non_uniform.contains(&ptr)
                        && match ptr_sc.get(&ptr).copied() {
                            Some(SC_UNIFORM_CONSTANT | SC_INPUT | SC_UNIFORM) => true,
                            Some(SC_STORAGE_BUFFER) if !tbl.has_ssbo_write => true,
                            _ => false,
                        }
                }
                OP_COMPOSITE_CONSTRUCT if inst.ops.len() >= 3 => true,
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if inst.ops.len() >= 3 => true,
                _ => false,
            };
            if eligible {
                let key = (inst.op, inst.ops[0], inst.ops[2..].to_vec());
                groups.entry(key).or_default().push((bi, ii, res_id));
            }
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut move_to_block: Vec<(usize, SpvInst)> = Vec::new();
    let mut remove_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut moved_ids: BTreeSet<u32> = BTreeSet::new();
    let mut changed = false;

    let mut sorted_groups: Vec<_> = groups.into_iter().collect();
    sorted_groups.sort_by(
        |((op_a, ty_a, args_a), occs_a), ((op_b, ty_b, args_b), occs_b)| {
            let rank = |op: u16| match op {
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => 0u8,
                OP_LOAD => 1u8,
                OP_COMPOSITE_CONSTRUCT => 2u8,
                _ => 3u8,
            };
            let first_a = occs_a.first().map(|&(bi, ii, _)| (bi, ii));
            let first_b = occs_b.first().map(|&(bi, ii, _)| (bi, ii));
            rank(*op_a)
                .cmp(&rank(*op_b))
                .then_with(|| first_a.cmp(&first_b))
                .then_with(|| op_a.cmp(op_b))
                .then_with(|| ty_a.cmp(ty_b))
                .then_with(|| args_a.cmp(args_b))
        },
    );

    for ((_op, _ty, args), occs) in sorted_groups {
        if occs.len() < 2 {
            continue;
        }
        let first_b = occs[0].0;
        if occs.iter().all(|&(bi, _, _)| bi == first_b) {
            continue;
        }
        // Wait for next iteration if an operand itself is being moved/deduped in this pass.
        if args.iter().any(|aid| moved_ids.contains(aid)) {
            continue;
        }
        let mut lca_opt = Some(first_b);
        for &(bi, _, _) in &occs[1..] {
            lca_opt = lca_opt.and_then(|acc| cfg.dom_lca(acc, bi));
        }
        let Some(lca) = lca_opt else {
            continue;
        };
        let args_dom = args.iter().all(|aid| match def_block.get(aid) {
            None => true,
            Some(&db) => cfg.dominates(db, lca),
        });
        if !args_dom {
            continue;
        }
        if let Some(rep_idx) = occs.iter().position(|&(bi, _, _)| bi == lca) {
            let (_rbi, _rii, rep_id) = occs[rep_idx];
            for (k, &(bi, ii, rid)) in occs.iter().enumerate() {
                if k == rep_idx || bi == lca {
                    continue;
                }
                remap.insert(rid, rep_id);
                remove_set.insert((bi, ii));
                moved_ids.insert(rid);
                changed = true;
            }
        } else {
            let (s_bi, s_ii, rep_id) = occs[0];
            let hoisted_inst = m.functions[f_idx].blocks[s_bi].insts[s_ii].clone();
            move_to_block.push((lca, hoisted_inst));
            remove_set.insert((s_bi, s_ii));
            moved_ids.insert(rep_id);
            def_block.insert(rep_id, lca);
            for &(bi, ii, rid) in &occs[1..] {
                remap.insert(rid, rep_id);
                remove_set.insert((bi, ii));
                moved_ids.insert(rid);
            }
            changed = true;
        }
    }

    if !changed {
        return false;
    }

    for (bi, b) in m.functions[f_idx].blocks.iter_mut().enumerate() {
        let mut new_insts = Vec::with_capacity(b.insts.len());
        for (ii, inst) in b.insts.drain(..).enumerate() {
            if !remove_set.contains(&(bi, ii)) {
                new_insts.push(inst);
            }
        }
        b.insts = new_insts;
    }

    for (lca, inst) in move_to_block {
        m.functions[f_idx].blocks[lca].insts.push(inst);
    }

    replace_ids_in_function(&mut m.functions[f_idx], &remap);
    true
}

fn dce_function(m: &mut SpvModule, tbl: &ModuleTables, f_idx: usize) -> bool {
    let f = &mut m.functions[f_idx];
    let cfg = CfgInfo::compute(&f.blocks);
    let mut ptr_sc: HashMap<u32, u32> = tbl.global_var_sc.clone();
    for &bi in &cfg.rpo_order {
        let b = &f.blocks[bi];
        for inst in &b.insts {
            if matches!(
                inst.op,
                OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            ) && inst.ops.len() >= 3
            {
                if let Some(&sc) = ptr_sc.get(&inst.ops[2]) {
                    ptr_sc.insert(inst.ops[1], sc);
                }
            }
        }
    }

    // Mark-and-sweep live-value DCE eliminates both unused values and dead OpPhi cycles.
    let mut def_loc: HashMap<u32, (bool, usize, usize)> = HashMap::new();
    let mut live: BTreeSet<u32> = BTreeSet::new();
    let mut worklist: Vec<u32> = Vec::new();

    let enqueue_uses = |inst: &SpvInst, live: &mut BTreeSet<u32>, worklist: &mut Vec<u32>| {
        let _ = inst.visit_used_ids(|id| {
            if live.insert(id) {
                worklist.push(id);
            }
        });
    };

    for (bi, b) in f.blocks.iter().enumerate() {
        for (pi, phi) in b.phis.iter().enumerate() {
            def_loc.insert(phi.ops[1], (true, bi, pi));
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(rid) = inst.result_id() {
                def_loc.insert(rid, (false, bi, ii));
            }
            let is_removable = match inst.result_id() {
                None => false,
                Some(rid) if tbl.protected_ids.contains(&rid) => false,
                Some(_) if inst.op == OP_LOAD => {
                    if inst.ops.len() != 3 || tbl.has_coherent_or_volatile {
                        false
                    } else {
                        let sc = ptr_sc.get(&inst.ops[2]).copied();
                        matches!(
                            sc,
                            Some(SC_UNIFORM_CONSTANT | SC_INPUT | SC_UNIFORM | SC_FUNCTION)
                        ) || (sc == Some(SC_STORAGE_BUFFER) && !tbl.has_ssbo_write)
                    }
                }
                Some(_) => inst.is_pure_for_dce(),
            };
            if !is_removable {
                if let Some(rid) = inst.result_id() {
                    live.insert(rid);
                }
                enqueue_uses(inst, &mut live, &mut worklist);
            }
        }
        if let Some(m_inst) = &b.merge {
            enqueue_uses(m_inst, &mut live, &mut worklist);
        }
        enqueue_uses(&b.term, &mut live, &mut worklist);
    }

    while let Some(id) = worklist.pop() {
        let Some(&(is_phi, bi, idx)) = def_loc.get(&id) else {
            continue;
        };
        let inst = if is_phi {
            &f.blocks[bi].phis[idx]
        } else {
            &f.blocks[bi].insts[idx]
        };
        enqueue_uses(inst, &mut live, &mut worklist);
    }

    let mut changed = false;
    for b in &mut f.blocks {
        let before_p = b.phis.len();
        b.phis.retain(|phi| live.contains(&phi.ops[1]));
        if b.phis.len() != before_p {
            changed = true;
        }
        let before_i = b.insts.len();
        b.insts.retain(|inst| {
            let Some(rid) = inst.result_id() else {
                return true;
            };
            live.contains(&rid)
        });
        if b.insts.len() != before_i {
            changed = true;
        }
    }
    changed
}

fn is_droppable_type_or_const(op: u16) -> bool {
    matches!(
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
            | OP_TYPE_POINTER
            | OP_TYPE_FUNCTION
            | OP_TYPE_RAY_QUERY_KHR
            | OP_TYPE_ACCELERATION_STRUCTURE_KHR
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_NULL
            | OP_UNDEF
    )
}

fn compact_module(m: &mut SpvModule) -> usize {
    // Drop unused OpTypes / OpConstants / OpUndefs / OpDecorates / OpNames, and compact all IDs 1..bound.
    let mut used_ids = BTreeSet::new();
    for inst in m
        .caps
        .iter()
        .chain(&m.exts)
        .chain(&m.ext_imports)
        .chain(&m.memory_model)
        .chain(&m.entry_points)
        .chain(&m.exec_modes)
    {
        if let Some(r) = inst.result_id() {
            used_ids.insert(r);
        }
        let _ = inst.visit_used_ids(|id| {
            used_ids.insert(id);
        });
    }
    for inst in &m.types_globals {
        if !is_droppable_type_or_const(inst.op) {
            if let Some(r) = inst.result_id() {
                used_ids.insert(r);
            }
            let _ = inst.visit_used_ids(|id| {
                used_ids.insert(id);
            });
        }
    }
    for f in &m.functions {
        if let Some(r) = f.header.result_id() {
            used_ids.insert(r);
        }
        let _ = f.header.visit_used_ids(|id| {
            used_ids.insert(id);
        });
        for p in &f.params {
            if let Some(r) = p.result_id() {
                used_ids.insert(r);
            }
            let _ = p.visit_used_ids(|id| {
                used_ids.insert(id);
            });
        }
        for b in &f.blocks {
            used_ids.insert(b.label_id);
            for phi in &b.phis {
                if let Some(r) = phi.result_id() {
                    used_ids.insert(r);
                }
                let _ = phi.visit_used_ids(|id| {
                    used_ids.insert(id);
                });
            }
            for v in &b.vars {
                if let Some(r) = v.result_id() {
                    used_ids.insert(r);
                }
                let _ = v.visit_used_ids(|id| {
                    used_ids.insert(id);
                });
            }
            for inst in &b.insts {
                if let Some(r) = inst.result_id() {
                    used_ids.insert(r);
                }
                let _ = inst.visit_used_ids(|id| {
                    used_ids.insert(id);
                });
            }
            if let Some(merge) = &b.merge {
                let _ = merge.visit_used_ids(|id| {
                    used_ids.insert(id);
                });
            }
            let _ = b.term.visit_used_ids(|id| {
                used_ids.insert(id);
            });
        }
    }

    // Propagate used_ids backwards through droppable OpType* / OpConstant* / OpUndef declarations
    // and OpDecorateId secondary target IDs (e.g. CounterBuffer).
    let mut tc_changed = true;
    while tc_changed {
        tc_changed = false;
        for d in &m.decorations {
            if d.op == OP_DECORATE_ID && d.ops.first().is_some_and(|id| used_ids.contains(id)) {
                for &ref_id in d.ops.iter().skip(2) {
                    if used_ids.insert(ref_id) {
                        tc_changed = true;
                    }
                }
            }
        }
        for inst in &m.types_globals {
            if is_droppable_type_or_const(inst.op) {
                if let Some(r) = inst.result_id() {
                    if used_ids.contains(&r) {
                        let _ = inst.visit_used_ids(|id| {
                            if used_ids.insert(id) {
                                tc_changed = true;
                            }
                        });
                    }
                }
            }
        }
    }

    let before_tg = m.types_globals.len();
    m.types_globals.retain(|inst| {
        if is_droppable_type_or_const(inst.op) {
            inst.result_id().is_some_and(|id| used_ids.contains(&id))
        } else {
            true
        }
    });
    let removed_tc = before_tg.saturating_sub(m.types_globals.len());
    let mut live_dec_groups: BTreeSet<u32> = BTreeSet::new();
    for d in &m.decorations {
        if matches!(d.op, OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE)
            && d.ops.iter().skip(1).any(|id| used_ids.contains(id))
        {
            if let Some(&grp) = d.ops.first() {
                live_dec_groups.insert(grp);
            }
        }
    }
    m.decorations.retain(|d| {
        if d.op == OP_DECORATION_GROUP {
            return true;
        }
        if matches!(d.op, OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE) {
            return d.ops.iter().skip(1).any(|id| used_ids.contains(id));
        }
        d.ops
            .first()
            .is_some_and(|id| used_ids.contains(id) || live_dec_groups.contains(id))
    });
    m.debug.retain(|d| {
        if matches!(d.op, OP_NAME | OP_MEMBER_NAME) {
            d.ops.first().is_some_and(|id| used_ids.contains(id))
        } else {
            true
        }
    });

    // Compact IDs sequentially in definition order.
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut next_id = 1u32;
    let mut assign = |id: u32| {
        remap.entry(id).or_insert_with(|| {
            let n = next_id;
            next_id += 1;
            n
        });
    };
    for inst in &m.ext_imports {
        if let Some(r) = inst.result_id() {
            assign(r);
        }
    }
    for inst in &m.decorations {
        if inst.op == OP_DECORATION_GROUP {
            if let Some(&g) = inst.ops.first() {
                assign(g);
            }
        }
    }
    for inst in &m.types_globals {
        if let Some(r) = inst.result_id() {
            assign(r);
        }
    }
    for f in &m.functions {
        if let Some(r) = f.header.result_id() {
            assign(r);
        }
        for p in &f.params {
            if let Some(r) = p.result_id() {
                assign(r);
            }
        }
        for b in &f.blocks {
            assign(b.label_id);
            for phi in &b.phis {
                if let Some(r) = phi.result_id() {
                    assign(r);
                }
            }
            for v in &b.vars {
                if let Some(r) = v.result_id() {
                    assign(r);
                }
            }
            for inst in &b.insts {
                if let Some(r) = inst.result_id() {
                    assign(r);
                }
            }
        }
    }

    // If the input module references any undefined ID (malformed SPIR-V), skip ID renumbering
    // so newly compacted IDs never collide with unmapped undefined IDs.
    if used_ids.iter().any(|id| !remap.contains_key(id)) {
        return removed_tc;
    }

    let rw = |id: &mut u32| {
        if let Some(&n) = remap.get(id) {
            *id = n;
        }
    };
    let rw_res = |inst: &mut SpvInst| {
        match inst.op {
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
            | OP_LABEL => {
                if let Some(r) = inst.ops.get_mut(0) {
                    rw(r);
                }
            }
            _ if inst.result_id().is_some() => {
                if let Some(r) = inst.ops.get_mut(1) {
                    rw(r);
                }
            }
            _ => {}
        }
        inst.visit_used_ids_mut(rw);
    };

    for inst in &mut m.ext_imports {
        rw_res(inst);
    }
    for inst in &mut m.entry_points {
        rw_res(inst);
    }
    for inst in &mut m.exec_modes {
        rw_res(inst);
    }
    for inst in &mut m.debug {
        rw_res(inst);
    }
    for inst in &mut m.decorations {
        rw_res(inst);
    }
    for inst in &mut m.types_globals {
        rw_res(inst);
    }
    for f in &mut m.functions {
        rw_res(&mut f.header);
        for p in &mut f.params {
            rw_res(p);
        }
        for b in &mut f.blocks {
            rw(&mut b.label_id);
            for phi in &mut b.phis {
                rw_res(phi);
            }
            for v in &mut b.vars {
                rw_res(v);
            }
            for inst in &mut b.insts {
                rw_res(inst);
            }
            if let Some(merge) = &mut b.merge {
                rw_res(merge);
            }
            rw_res(&mut b.term);
        }
    }
    m.next_id = next_id;
    removed_tc
}

/// Runs general SSA promotion (`mem2reg`), typed-`OpPhi` bitcast elimination,
/// constant/peephole folding, dominator-tree GVN, and DCE over a valid SPIR-V 1.5 binary.
///
/// Falls back cleanly to the original binary if any unrecognized instruction layout is present.
pub fn optimize_spirv(words: Vec<u32>) -> Result<Vec<u32>, AlError> {
    let (out, _) = optimize_spirv_with_stats(words)?;
    Ok(out)
}

/// Runs the full SPIR-V optimizer pipeline and returns both optimized words and metrics.
pub fn optimize_spirv_with_stats(words: Vec<u32>) -> Result<(Vec<u32>, SpvOptStats), AlError> {
    let mut stats = SpvOptStats::default();
    let Some(mut module) = SpvModule::parse(&words) else {
        return Ok((words, stats));
    };
    stats.insts_before = count_function_insts(&module);
    let mut tbl = ModuleTables::build(&module);

    for f_idx in 0..module.functions.len() {
        prune_unreachable_blocks(&mut module.functions[f_idx]);
        if module.functions[f_idx].blocks.is_empty() {
            continue;
        }
        promote_function_vars_mem2reg(&mut module, &mut tbl, f_idx);
        for _ in 0..6 {
            let mut changed = false;
            let b0 = count_function_insts(&module);
            changed |= dce_function(&mut module, &tbl, f_idx);
            let b1 = count_function_insts(&module);
            stats.dce_eliminated += b0.saturating_sub(b1);
            changed |= simplify_phis_and_typed_bitcasts(&mut module, &mut tbl, f_idx);
            changed |= local_store_to_load_forward(&mut module, &tbl, f_idx, &mut stats);
            changed |= peephole_and_gvn_pass(&mut module, &mut tbl, f_idx, &mut stats);
            changed |= hoist_invariant_ops_to_lcd(&mut module, &tbl, f_idx);
            changed |= share_block_fdiv_reciprocals(&mut module, &mut tbl, f_idx);
            let b2 = count_function_insts(&module);
            changed |= dce_function(&mut module, &tbl, f_idx);
            let b3 = count_function_insts(&module);
            stats.dce_eliminated += b2.saturating_sub(b3);
            prune_unreachable_blocks(&mut module.functions[f_idx]);
            if !changed {
                break;
            }
        }
    }

    stats.insts_after = count_function_insts(&module);
    stats.dead_types_consts_removed = compact_module(&mut module);
    Ok((module.encode(), stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::validate_spirv;

    struct TestSpv {
        next_id: u32,
        words: Vec<u32>,
    }

    impl TestSpv {
        fn new() -> Self {
            Self {
                next_id: 1,
                words: vec![SPIRV_MAGIC, 0x0001_0500, 0, 0, 0],
            }
        }

        fn alloc(&mut self) -> u32 {
            let id = self.next_id;
            self.next_id += 1;
            id
        }

        fn push(&mut self, op: u16, ops: &[u32]) {
            let wc = (ops.len() + 1) as u32;
            self.words.push((wc << 16) | u32::from(op));
            self.words.extend_from_slice(ops);
        }

        fn finish(mut self) -> Vec<u32> {
            self.words[3] = self.next_id;
            self.words
        }
    }

    fn count_opcode(words: &[u32], opcode: u16) -> usize {
        let mut count = 0usize;
        let mut idx = 5usize;
        while idx < words.len() {
            let hdr = words[idx];
            let wc = ((hdr >> 16) & 0xFFFF) as usize;
            let op = (hdr & 0xFFFF) as u16;
            if wc == 0 || idx + wc > words.len() {
                break;
            }
            if op == opcode {
                count += 1;
            }
            idx += wc;
        }
        count
    }

    #[test]
    fn mem2reg_promotes_branch_local_var_to_phi_and_passes_validator() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        let ext = spv.alloc();
        spv.push(
            OP_EXT_INST_IMPORT,
            &[
                ext,
                u32::from_le_bytes(*b"GLSL"),
                u32::from_le_bytes(*b".std"),
                u32::from_le_bytes(*b".450"),
                0,
            ],
        );
        spv.push(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

        let f_main = spv.alloc();
        let v_in = spv.alloc();
        let v_out = spv.alloc();
        spv.push(
            OP_ENTRY_POINT,
            &[4, f_main, u32::from_le_bytes(*b"main"), 0, v_in, v_out],
        );
        spv.push(OP_EXECUTION_MODE, &[f_main, 7]); // OriginUpperLeft
        spv.push(OP_DECORATE, &[v_in, 30, 0]); // Location 0
        spv.push(OP_DECORATE, &[v_in, 14]); // Flat
        spv.push(OP_DECORATE, &[v_out, 30, 0]); // Location 0

        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_u32 = spv.alloc();
        let t_f32 = spv.alloc();
        let t_fn_u32_ptr = spv.alloc();
        let t_in_u32_ptr = spv.alloc();
        let t_out_f32_ptr = spv.alloc();
        let t_fn = spv.alloc();

        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_BOOL, &[t_bool]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_POINTER, &[t_fn_u32_ptr, SC_FUNCTION, t_u32]);
        spv.push(OP_TYPE_POINTER, &[t_in_u32_ptr, SC_INPUT, t_u32]);
        spv.push(OP_TYPE_POINTER, &[t_out_f32_ptr, 3, t_f32]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);

        let c_u0 = spv.alloc();
        let c_f1 = spv.alloc();
        let c_f2 = spv.alloc();
        spv.push(OP_CONSTANT, &[t_u32, c_u0, 0]);
        spv.push(OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_f2, 2.0f32.to_bits()]);

        spv.push(OP_VARIABLE, &[t_in_u32_ptr, v_in, SC_INPUT]);
        spv.push(OP_VARIABLE, &[t_out_f32_ptr, v_out, 3]);

        let l_entry = spv.alloc();
        let l_then = spv.alloc();
        let l_else = spv.alloc();
        let l_merge = spv.alloc();

        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l_entry]);
        let var_x = spv.alloc();
        spv.push(OP_VARIABLE, &[t_fn_u32_ptr, var_x, SC_FUNCTION]);
        let in_val = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, in_val, v_in]);
        let cond = spv.alloc();
        spv.push(OP_I_NOT_EQUAL, &[t_bool, cond, in_val, c_u0]);
        spv.push(OP_SELECTION_MERGE, &[l_merge, 0]);
        spv.push(OP_BRANCH_CONDITIONAL, &[cond, l_then, l_else]);

        spv.push(OP_LABEL, &[l_then]);
        let b1 = spv.alloc();
        spv.push(OP_BITCAST, &[t_u32, b1, c_f1]);
        spv.push(OP_STORE, &[var_x, b1]);
        spv.push(OP_BRANCH, &[l_merge]);

        spv.push(OP_LABEL, &[l_else]);
        let b2 = spv.alloc();
        spv.push(OP_BITCAST, &[t_u32, b2, c_f2]);
        spv.push(OP_STORE, &[var_x, b2]);
        spv.push(OP_BRANCH, &[l_merge]);

        spv.push(OP_LABEL, &[l_merge]);
        let ld = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, ld, var_x]);
        let out_f = spv.alloc();
        spv.push(OP_BITCAST, &[t_f32, out_f, ld]);
        spv.push(OP_STORE, &[v_out, out_f]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must be valid");

        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        validate_spirv(&opt).expect("post-opt spirv must pass validator");

        assert_eq!(count_opcode(&opt, OP_LOAD), 1);
        assert_eq!(count_opcode(&opt, OP_STORE), 1);
        assert_eq!(count_opcode(&opt, OP_PHI), 1);
        assert_eq!(count_opcode(&opt, OP_BITCAST), 0);
    }

    #[test]
    fn gvn_and_algebraic_folding_dedup_commutative_ops_and_inputs() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        let ext = spv.alloc();
        spv.push(
            OP_EXT_INST_IMPORT,
            &[
                ext,
                u32::from_le_bytes(*b"GLSL"),
                u32::from_le_bytes(*b".std"),
                u32::from_le_bytes(*b".450"),
                0,
            ],
        );
        spv.push(OP_MEMORY_MODEL, &[0, 1]);

        let f_main = spv.alloc();
        let v_in_a = spv.alloc();
        let v_in_b = spv.alloc();
        let v_out = spv.alloc();
        spv.push(
            OP_ENTRY_POINT,
            &[
                4,
                f_main,
                u32::from_le_bytes(*b"main"),
                0,
                v_in_a,
                v_in_b,
                v_out,
            ],
        );
        spv.push(OP_EXECUTION_MODE, &[f_main, 7]);
        spv.push(OP_DECORATE, &[v_in_a, 30, 0]);
        spv.push(OP_DECORATE, &[v_in_b, 30, 1]);
        spv.push(OP_DECORATE, &[v_out, 30, 0]);

        let t_void = spv.alloc();
        let t_f32 = spv.alloc();
        let t_in_ptr = spv.alloc();
        let t_out_ptr = spv.alloc();
        let t_fn = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_POINTER, &[t_in_ptr, SC_INPUT, t_f32]);
        spv.push(OP_TYPE_POINTER, &[t_out_ptr, 3, t_f32]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);

        let c_one = spv.alloc();
        spv.push(OP_CONSTANT, &[t_f32, c_one, 1.0f32.to_bits()]);
        spv.push(OP_VARIABLE, &[t_in_ptr, v_in_a, SC_INPUT]);
        spv.push(OP_VARIABLE, &[t_in_ptr, v_in_b, SC_INPUT]);
        spv.push(OP_VARIABLE, &[t_out_ptr, v_out, 3]);

        let l0 = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l0]);
        let a1 = spv.alloc();
        let a2 = spv.alloc();
        let b1 = spv.alloc();
        spv.push(OP_LOAD, &[t_f32, a1, v_in_a]);
        spv.push(OP_LOAD, &[t_f32, a2, v_in_a]);
        spv.push(OP_LOAD, &[t_f32, b1, v_in_b]);
        let a1_mul_one = spv.alloc();
        spv.push(OP_F_MUL, &[t_f32, a1_mul_one, a1, c_one]);
        let s1 = spv.alloc();
        let s2 = spv.alloc();
        spv.push(OP_F_ADD, &[t_f32, s1, a1_mul_one, b1]);
        spv.push(OP_F_ADD, &[t_f32, s2, b1, a2]);
        let prod = spv.alloc();
        spv.push(OP_F_MUL, &[t_f32, prod, s1, s2]);
        let dead = spv.alloc();
        spv.push(OP_F_NEGATE, &[t_f32, dead, prod]);
        spv.push(OP_STORE, &[v_out, prod]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must be valid");
        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        validate_spirv(&opt).expect("post-opt spirv must pass validator");

        assert_eq!(count_opcode(&opt, OP_LOAD), 2);
        assert_eq!(count_opcode(&opt, OP_F_ADD), 1);
        assert_eq!(count_opcode(&opt, OP_F_MUL), 1);
        assert_eq!(count_opcode(&opt, OP_F_NEGATE), 0);
    }

    #[test]
    fn wave_subgroup_and_atomic_barrier_ops_are_never_csed_reordered_or_dced() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_CAPABILITY, &[61]); // GroupNonUniform
        spv.push(OP_CAPABILITY, &[63]); // GroupNonUniformArithmetic
        spv.push(OP_CAPABILITY, &[64]); // GroupNonUniformBallot
        let ext = spv.alloc();
        spv.push(
            OP_EXT_INST_IMPORT,
            &[
                ext,
                u32::from_le_bytes(*b"GLSL"),
                u32::from_le_bytes(*b".std"),
                u32::from_le_bytes(*b".450"),
                0,
            ],
        );
        spv.push(OP_MEMORY_MODEL, &[0, 1]);

        let f_main = spv.alloc();
        let v_ssbo = spv.alloc();
        spv.push(
            OP_ENTRY_POINT,
            &[5, f_main, u32::from_le_bytes(*b"main"), 0],
        );
        spv.push(OP_EXECUTION_MODE, &[f_main, 17, 32, 1, 1]); // LocalSize 32,1,1
        spv.push(OP_DECORATE, &[v_ssbo, 34, 0]); // DescriptorSet 0
        spv.push(OP_DECORATE, &[v_ssbo, 33, 0]); // Binding 0

        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_u32 = spv.alloc();
        let t_v4u32 = spv.alloc();
        let t_rta = spv.alloc();
        let t_struct = spv.alloc();
        let t_ssbo_ptr = spv.alloc();
        let t_elem_ptr = spv.alloc();
        let t_fn_ptr = spv.alloc();
        let t_fn = spv.alloc();

        spv.push(OP_DECORATE, &[t_rta, 6, 4]); // ArrayStride 4
        spv.push(OP_DECORATE, &[t_struct, 2]); // Block
        spv.push(OP_MEMBER_DECORATE, &[t_struct, 0, 35, 0]); // Offset 0

        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_BOOL, &[t_bool]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_VECTOR, &[t_v4u32, t_u32, 4]);
        spv.push(OP_TYPE_RUNTIME_ARRAY, &[t_rta, t_u32]);
        spv.push(OP_TYPE_STRUCT, &[t_struct, t_rta]);
        spv.push(OP_TYPE_POINTER, &[t_ssbo_ptr, SC_STORAGE_BUFFER, t_struct]);
        spv.push(OP_TYPE_POINTER, &[t_elem_ptr, SC_STORAGE_BUFFER, t_u32]);
        spv.push(OP_TYPE_POINTER, &[t_fn_ptr, SC_FUNCTION, t_u32]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);

        let c_0 = spv.alloc();
        let c_1 = spv.alloc();
        let c_scope = spv.alloc();
        let c_sem = spv.alloc();
        let c_true = spv.alloc();
        spv.push(OP_CONSTANT, &[t_u32, c_0, 0]);
        spv.push(OP_CONSTANT, &[t_u32, c_1, 1]);
        spv.push(OP_CONSTANT, &[t_u32, c_scope, 3]); // Subgroup
        spv.push(OP_CONSTANT, &[t_u32, c_sem, 0]); // None
        spv.push(OP_CONSTANT_TRUE, &[t_bool, c_true]);

        spv.push(OP_VARIABLE, &[t_ssbo_ptr, v_ssbo, SC_STORAGE_BUFFER]);

        let l0 = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l0]);
        let dead_fn_var = spv.alloc();
        spv.push(OP_VARIABLE, &[t_fn_ptr, dead_fn_var, SC_FUNCTION]);

        // Duplicate SSBO loads separated by an atomic add and barrier must NOT be CSE'd.
        let p0 = spv.alloc();
        spv.push(OP_ACCESS_CHAIN, &[t_elem_ptr, p0, v_ssbo, c_0, c_0]);
        let ld_before = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, ld_before, p0]);
        spv.push(OP_STORE, &[dead_fn_var, ld_before]);
        let loaded_fn = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, loaded_fn, dead_fn_var]);

        let atm_prev = spv.alloc();
        spv.push(OP_ATOMIC_I_ADD, &[t_u32, atm_prev, p0, c_scope, c_sem, c_1]);
        spv.push(OP_CONTROL_BARRIER, &[c_scope, c_scope, c_sem]);
        let ld_after = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, ld_after, p0]);

        // Two identical wave ops (GroupOperation=0 literal Reduce must NOT be treated as an ID!).
        let w1 = spv.alloc();
        let w2 = spv.alloc();
        spv.push(
            OP_GROUP_NON_UNIFORM_I_ADD,
            &[t_u32, w1, c_scope, 0, loaded_fn],
        );
        spv.push(
            OP_GROUP_NON_UNIFORM_I_ADD,
            &[t_u32, w2, c_scope, 0, loaded_fn],
        );
        // Unused ballot must still be preserved (not DCE'd).
        let bal = spv.alloc();
        spv.push(
            OP_GROUP_NON_UNIFORM_BALLOT,
            &[t_v4u32, bal, c_scope, c_true],
        );

        let sum1 = spv.alloc();
        let sum2 = spv.alloc();
        spv.push(OP_I_ADD, &[t_u32, sum1, w1, w2]);
        spv.push(OP_I_ADD, &[t_u32, sum2, sum1, ld_after]);
        spv.push(OP_STORE, &[p0, sum2]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt wave/atomic spirv must be valid");
        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        validate_spirv(&opt).expect("post-opt wave/atomic spirv must pass validator");

        // Function-scope temp variable promoted away, while SSBO loads, atomic, barrier, and
        // both wave ops (plus ballot) remain intact with GroupOperation literal == 0.
        assert_eq!(count_opcode(&opt, OP_VARIABLE), 1);
        assert_eq!(count_opcode(&opt, OP_LOAD), 2);
        assert_eq!(count_opcode(&opt, OP_ATOMIC_I_ADD), 1);
        assert_eq!(count_opcode(&opt, OP_CONTROL_BARRIER), 1);
        assert_eq!(count_opcode(&opt, OP_GROUP_NON_UNIFORM_I_ADD), 2);
        assert_eq!(count_opcode(&opt, OP_GROUP_NON_UNIFORM_BALLOT), 1);

        // Verify GroupOperation literal in OpGroupNonUniformIAdd stayed 0 (not remapped as ID).
        let mut idx = 5usize;
        while idx < opt.len() {
            let hdr = opt[idx];
            let wc = ((hdr >> 16) & 0xFFFF) as usize;
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_GROUP_NON_UNIFORM_I_ADD {
                assert_eq!(opt[idx + 4], 0, "GroupOperation literal must remain 0");
            }
            idx += wc;
        }
    }

    #[test]
    fn f16_constants_are_not_misfolded_as_32bit() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_CAPABILITY, &[9]); // Float16
        spv.push(OP_MEMORY_MODEL, &[0, 1]);

        let f_main = spv.alloc();
        let v_out = spv.alloc();
        spv.push(
            OP_ENTRY_POINT,
            &[4, f_main, u32::from_le_bytes(*b"main"), 0, v_out],
        );
        spv.push(OP_EXECUTION_MODE, &[f_main, 7]);
        spv.push(OP_DECORATE, &[v_out, 30, 0]);

        let t_void = spv.alloc();
        let t_f16 = spv.alloc();
        let t_f32 = spv.alloc();
        let t_out_ptr = spv.alloc();
        let t_fn = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_FLOAT, &[t_f16, 16]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_POINTER, &[t_out_ptr, 3, t_f32]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);

        let c_h1 = spv.alloc();
        spv.push(OP_CONSTANT, &[t_f16, c_h1, 0x3C00]); // 1.0f16
        spv.push(OP_VARIABLE, &[t_out_ptr, v_out, 3]);

        let l0 = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l0]);
        let neg = spv.alloc();
        spv.push(OP_F_NEGATE, &[t_f16, neg, c_h1]);
        let cvt = spv.alloc();
        spv.push(OP_F_CONVERT, &[t_f32, cvt, neg]);
        spv.push(OP_STORE, &[v_out, cvt]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt f16 spirv must be valid");
        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        validate_spirv(&opt).expect("post-opt f16 spirv must pass validator");
        assert_eq!(count_opcode(&opt, OP_F_NEGATE), 1);
    }

    #[test]
    fn optimize_spirv_preserves_live_loop_and_output_store() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]);

        let f_main = spv.alloc();
        let v_out = spv.alloc();
        spv.push(
            OP_ENTRY_POINT,
            &[4, f_main, u32::from_le_bytes(*b"main"), 0, v_out],
        );
        spv.push(OP_EXECUTION_MODE, &[f_main, 7]);
        spv.push(OP_DECORATE, &[v_out, 30, 0]);

        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_u32 = spv.alloc();
        let t_out_ptr = spv.alloc();
        let t_fn_ptr = spv.alloc();
        let t_fn = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_BOOL, &[t_bool]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_POINTER, &[t_out_ptr, 3, t_u32]);
        spv.push(OP_TYPE_POINTER, &[t_fn_ptr, 7, t_u32]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);

        let c0 = spv.alloc();
        let c1 = spv.alloc();
        let c4 = spv.alloc();
        spv.push(OP_CONSTANT, &[t_u32, c0, 0]);
        spv.push(OP_CONSTANT, &[t_u32, c1, 1]);
        spv.push(OP_CONSTANT, &[t_u32, c4, 4]);
        spv.push(OP_VARIABLE, &[t_out_ptr, v_out, 3]);

        let l_entry = spv.alloc();
        let l_hdr = spv.alloc();
        let l_body = spv.alloc();
        let l_cont = spv.alloc();
        let l_merge = spv.alloc();
        let v_acc = spv.alloc();

        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l_entry]);
        spv.push(OP_VARIABLE, &[t_fn_ptr, v_acc, 7]);
        spv.push(OP_STORE, &[v_acc, c0]);
        spv.push(OP_BRANCH, &[l_hdr]);

        spv.push(OP_LABEL, &[l_hdr]);
        let cur = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, cur, v_acc]);
        let cond = spv.alloc();
        spv.push(OP_U_LESS_THAN, &[t_bool, cond, cur, c4]);
        spv.push(OP_LOOP_MERGE, &[l_merge, l_cont, 0]);
        spv.push(OP_BRANCH_CONDITIONAL, &[cond, l_body, l_merge]);

        spv.push(OP_LABEL, &[l_body]);
        let next = spv.alloc();
        spv.push(OP_I_ADD, &[t_u32, next, cur, c1]);
        spv.push(OP_STORE, &[v_acc, next]);
        spv.push(OP_BRANCH, &[l_cont]);

        spv.push(OP_LABEL, &[l_cont]);
        spv.push(OP_BRANCH, &[l_hdr]);

        spv.push(OP_LABEL, &[l_merge]);
        let final_val = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, final_val, v_acc]);
        spv.push(OP_STORE, &[v_out, final_val]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt loop spirv must be valid");
        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        let rep = validate_spirv(&opt).expect("post-opt loop spirv must pass validator");
        assert_eq!(rep.loop_merge_count, 1);
        assert_eq!(count_opcode(&opt, OP_STORE), 1);
        assert_eq!(count_opcode(&opt, OP_I_ADD), 1);
    }

    #[test]
    fn fadd_fsub_fnegate_and_pow2_fdiv_fold_cleanly() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        let f_main = spv.alloc();
        let v_in = spv.alloc();
        let v_out = spv.alloc();
        spv.push(OP_ENTRY_POINT, &[5, f_main, 0x6E69_616D, v_in, v_out]);
        spv.push(OP_EXECUTION_MODE, &[f_main, 17, 1, 1, 1]); // LocalSize 1,1,1

        let t_void = spv.alloc();
        let t_f32 = spv.alloc();
        let t_v3f = spv.alloc();
        let t_fn = spv.alloc();
        let t_in_ptr = spv.alloc();
        let t_out_ptr = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_VECTOR, &[t_v3f, t_f32, 3]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[t_in_ptr, SC_INPUT, t_v3f]);
        spv.push(OP_TYPE_POINTER, &[t_out_ptr, 3, t_f32]);

        let c_f4 = spv.alloc();
        spv.push(OP_CONSTANT, &[t_f32, c_f4, 4.0f32.to_bits()]);
        spv.push(OP_VARIABLE, &[t_in_ptr, v_in, SC_INPUT]);
        spv.push(OP_VARIABLE, &[t_out_ptr, v_out, 3]);

        let l_entry = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l_entry]);
        let ld = spv.alloc();
        spv.push(OP_LOAD, &[t_v3f, ld, v_in]);
        let a = spv.alloc();
        let b = spv.alloc();
        let c = spv.alloc();
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, a, ld, 0]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, b, ld, 1]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, c, ld, 2]);
        let neg_b = spv.alloc();
        let neg_c = spv.alloc();
        spv.push(OP_F_NEGATE, &[t_f32, neg_b, b]);
        spv.push(OP_F_NEGATE, &[t_f32, neg_c, c]);
        let r0 = spv.alloc();
        let r1 = spv.alloc();
        let r2 = spv.alloc();
        spv.push(OP_F_ADD, &[t_f32, r0, a, neg_b]); // -> FSub(a, b)
        spv.push(OP_F_SUB, &[t_f32, r1, r0, neg_c]); // -> FAdd(r0, c)
        spv.push(OP_F_DIV, &[t_f32, r2, r1, c_f4]); // -> FMul(r1, 0.25)
        spv.push(OP_STORE, &[v_out, r2]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must be valid");
        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        validate_spirv(&opt).expect("post-opt spirv must pass validator");
        assert_eq!(count_opcode(&opt, OP_F_NEGATE), 0);
        assert_eq!(count_opcode(&opt, OP_F_DIV), 0);
        assert_eq!(count_opcode(&opt, OP_F_SUB), 1);
        assert_eq!(count_opcode(&opt, OP_F_ADD), 1);
        assert_eq!(count_opcode(&opt, OP_F_MUL), 1);
    }

    #[test]
    fn shared_block_fdiv_reciprocals_reuses_single_rcp() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        let f_main = spv.alloc();
        let v_in = spv.alloc();
        let v_out = spv.alloc();
        spv.push(OP_ENTRY_POINT, &[5, f_main, 0x6E69_616D, v_in, v_out]);
        spv.push(OP_EXECUTION_MODE, &[f_main, 17, 1, 1, 1]); // LocalSize 1,1,1

        let t_void = spv.alloc();
        let t_f32 = spv.alloc();
        let t_v4f = spv.alloc();
        let t_fn = spv.alloc();
        let t_in_ptr = spv.alloc();
        let t_out_ptr = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_VECTOR, &[t_v4f, t_f32, 4]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[t_in_ptr, SC_INPUT, t_v4f]);
        spv.push(OP_TYPE_POINTER, &[t_out_ptr, 3, t_v4f]);

        spv.push(OP_VARIABLE, &[t_in_ptr, v_in, SC_INPUT]);
        spv.push(OP_VARIABLE, &[t_out_ptr, v_out, 3]);

        let l_entry = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l_entry]);
        let ld = spv.alloc();
        spv.push(OP_LOAD, &[t_v4f, ld, v_in]);
        let x = spv.alloc();
        let y = spv.alloc();
        let z = spv.alloc();
        let w = spv.alloc();
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, x, ld, 0]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, y, ld, 1]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, z, ld, 2]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, w, ld, 3]);
        let dx = spv.alloc();
        let dy = spv.alloc();
        let dz = spv.alloc();
        spv.push(OP_F_DIV, &[t_f32, dx, x, w]);
        spv.push(OP_F_DIV, &[t_f32, dy, y, w]);
        spv.push(OP_F_DIV, &[t_f32, dz, z, w]);
        let res = spv.alloc();
        spv.push(OP_COMPOSITE_CONSTRUCT, &[t_v4f, res, dx, dy, dz, w]);
        spv.push(OP_STORE, &[v_out, res]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must be valid");
        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        validate_spirv(&opt).expect("post-opt spirv must pass validator");
        assert_eq!(count_opcode(&opt, OP_F_DIV), 1);
        assert_eq!(count_opcode(&opt, OP_F_MUL), 3);
    }

    #[test]
    fn hoist_invariant_ops_to_lcd_deduplicates_sibling_loads_and_constructs() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        let f_main = spv.alloc();
        let v_in = spv.alloc();
        let v_u = spv.alloc();
        let v_out = spv.alloc();
        spv.push(OP_ENTRY_POINT, &[5, f_main, 0x6E69_616D, v_in, v_out]);
        spv.push(OP_EXECUTION_MODE, &[f_main, 17, 1, 1, 1]); // LocalSize 1,1,1
        spv.push(OP_DECORATE, &[v_u, 34, 0]); // DescriptorSet 0
        spv.push(OP_DECORATE, &[v_u, 33, 0]); // Binding 0

        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_f32 = spv.alloc();
        let t_v2f = spv.alloc();
        let t_fn = spv.alloc();
        let t_in_ptr = spv.alloc();
        let t_u_ptr = spv.alloc();
        let t_out_ptr = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_BOOL, &[t_bool]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_VECTOR, &[t_v2f, t_f32, 2]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[t_in_ptr, SC_INPUT, t_f32]);
        spv.push(OP_TYPE_POINTER, &[t_u_ptr, SC_UNIFORM_CONSTANT, t_f32]);
        spv.push(OP_TYPE_POINTER, &[t_out_ptr, 3, t_v2f]);

        let c_0 = spv.alloc();
        spv.push(OP_CONSTANT, &[t_f32, c_0, 0.0f32.to_bits()]);
        spv.push(OP_VARIABLE, &[t_in_ptr, v_in, SC_INPUT]);
        spv.push(OP_VARIABLE, &[t_u_ptr, v_u, SC_UNIFORM_CONSTANT]);
        spv.push(OP_VARIABLE, &[t_out_ptr, v_out, 3]);

        let l_entry = spv.alloc();
        let l_then = spv.alloc();
        let l_else = spv.alloc();
        let l_merge = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l_entry]);
        let x = spv.alloc();
        spv.push(OP_LOAD, &[t_f32, x, v_in]);
        let cond = spv.alloc();
        spv.push(OP_F_ORD_GREATER_THAN, &[t_bool, cond, x, c_0]);
        spv.push(OP_SELECTION_MERGE, &[l_merge, 0]);
        spv.push(OP_BRANCH_CONDITIONAL, &[cond, l_then, l_else]);

        spv.push(OP_LABEL, &[l_then]);
        let u1 = spv.alloc();
        spv.push(OP_LOAD, &[t_f32, u1, v_u]);
        let vec1 = spv.alloc();
        spv.push(OP_COMPOSITE_CONSTRUCT, &[t_v2f, vec1, x, u1]);
        spv.push(OP_STORE, &[v_out, vec1]);
        spv.push(OP_BRANCH, &[l_merge]);

        spv.push(OP_LABEL, &[l_else]);
        let u2 = spv.alloc();
        spv.push(OP_LOAD, &[t_f32, u2, v_u]);
        let vec2 = spv.alloc();
        spv.push(OP_COMPOSITE_CONSTRUCT, &[t_v2f, vec2, x, u2]);
        spv.push(OP_STORE, &[v_out, vec2]);
        spv.push(OP_BRANCH, &[l_merge]);

        spv.push(OP_LABEL, &[l_merge]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must be valid");
        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        validate_spirv(&opt).expect("post-opt spirv must pass validator");
        // 1 input load + 1 hoisted uniform load; 1 hoisted composite construct.
        assert_eq!(count_opcode(&opt, OP_LOAD), 2);
        assert_eq!(count_opcode(&opt, OP_COMPOSITE_CONSTRUCT), 1);
    }

    #[test]
    fn mark_and_sweep_dce_eliminates_dead_phi_cycle() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        let f_main = spv.alloc();
        let v_out = spv.alloc();
        spv.push(OP_ENTRY_POINT, &[5, f_main, 0x6E69_616D, v_out]);
        spv.push(OP_EXECUTION_MODE, &[f_main, 17, 1, 1, 1]); // LocalSize 1,1,1

        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_u32 = spv.alloc();
        let t_fn = spv.alloc();
        let t_out_ptr = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_BOOL, &[t_bool]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[t_out_ptr, 3, t_u32]);

        let c0 = spv.alloc();
        let c1 = spv.alloc();
        let c4 = spv.alloc();
        spv.push(OP_CONSTANT, &[t_u32, c0, 0]);
        spv.push(OP_CONSTANT, &[t_u32, c1, 1]);
        spv.push(OP_CONSTANT, &[t_u32, c4, 4]);
        spv.push(OP_VARIABLE, &[t_out_ptr, v_out, 3]);

        let l_entry = spv.alloc();
        let l_hdr = spv.alloc();
        let l_body = spv.alloc();
        let l_cont = spv.alloc();
        let l_merge = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l_entry]);
        spv.push(OP_BRANCH, &[l_hdr]);

        spv.push(OP_LABEL, &[l_hdr]);
        let i_phi = spv.alloc();
        let i_next = spv.alloc();
        let dead_phi = spv.alloc();
        let dead_next = spv.alloc();
        spv.push(OP_PHI, &[t_u32, i_phi, c0, l_entry, i_next, l_cont]);
        spv.push(OP_PHI, &[t_u32, dead_phi, c0, l_entry, dead_next, l_cont]);
        let cond = spv.alloc();
        spv.push(OP_U_LESS_THAN, &[t_bool, cond, i_phi, c4]);
        spv.push(OP_LOOP_MERGE, &[l_merge, l_cont, 0]);
        spv.push(OP_BRANCH_CONDITIONAL, &[cond, l_body, l_merge]);

        spv.push(OP_LABEL, &[l_body]);
        spv.push(OP_I_ADD, &[t_u32, i_next, i_phi, c1]);
        spv.push(OP_I_ADD, &[t_u32, dead_next, dead_phi, c1]);
        spv.push(OP_BRANCH, &[l_cont]);

        spv.push(OP_LABEL, &[l_cont]);
        spv.push(OP_BRANCH, &[l_hdr]);

        spv.push(OP_LABEL, &[l_merge]);
        spv.push(OP_STORE, &[v_out, i_phi]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must be valid");
        let opt = optimize_spirv(words).expect("optimize_spirv should succeed");
        validate_spirv(&opt).expect("post-opt spirv must pass validator");
        assert_eq!(count_opcode(&opt, OP_PHI), 1);
        assert_eq!(count_opcode(&opt, OP_I_ADD), 1);
    }

    #[test]
    fn entry296_peephole_ieee754_safe_identities_and_local_cse_metrics() {
        let mut spv = TestSpv::new();
        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_u32 = spv.alloc();
        let t_f32 = spv.alloc();
        let t_fn = spv.alloc();
        let t_ptr_in_f = spv.alloc();
        let t_ptr_in_u = spv.alloc();
        let t_ptr_out_f = spv.alloc();
        let t_ptr_out_u = spv.alloc();
        let t_ptr_out_b = spv.alloc();
        let v_x = spv.alloc();
        let v_y = spv.alloc();
        let v_u = spv.alloc();
        let v_out_f1 = spv.alloc();
        let v_out_f2 = spv.alloc();
        let v_out_f3 = spv.alloc();
        let v_out_f4 = spv.alloc();
        let v_out_f5 = spv.alloc();
        let v_out_f6 = spv.alloc();
        let v_out_f7 = spv.alloc();
        let v_out_u = spv.alloc();
        let v_out_b1 = spv.alloc();
        let v_out_b2 = spv.alloc();
        let glsl = spv.alloc();
        let fn_id = spv.alloc();
        let lbl = spv.alloc();

        let c_f_pos0 = spv.alloc();
        let c_f_neg0 = spv.alloc();
        let c_f_1 = spv.alloc();
        let c_f_neg1 = spv.alloc();
        let c_b_true = spv.alloc();

        let x = spv.alloc();
        let y = spv.alloc();
        let u = spv.alloc();
        let abs_x = spv.alloc();
        let mul1 = spv.alloc();
        let mul_n1 = spv.alloc();
        let div1 = spv.alloc();
        let add_n0 = spv.alloc();
        let add_p0_abs = spv.alloc();
        let sub_p0 = spv.alloc();
        let add_p0_unknown = spv.alloc();
        let mul_0_unknown = spv.alloc();
        let sub_self_f = spv.alloc();
        let sel_same = spv.alloc();
        let cse_a = spv.alloc();
        let cse_b = spv.alloc();
        let cse_sum = spv.alloc();
        let isub_self = spv.alloc();
        let bxor_self = spv.alloc();
        let i_keep = spv.alloc();
        let f_eq_self = spv.alloc();
        let i_eq_self = spv.alloc();
        let out_f1_v = spv.alloc();
        let out_f2_v = spv.alloc();
        let out_f3_v = spv.alloc();
        let out_f4_v = spv.alloc();

        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(
            OP_EXT_INST_IMPORT,
            &[glsl, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0],
        );
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        spv.push(
            OP_ENTRY_POINT,
            &[
                5,
                fn_id,
                0x6E69_616D,
                0,
                v_x,
                v_y,
                v_u,
                v_out_f1,
                v_out_f2,
                v_out_f3,
                v_out_f4,
                v_out_f5,
                v_out_f6,
                v_out_f7,
                v_out_u,
                v_out_b1,
                v_out_b2,
            ],
        );
        spv.push(OP_EXECUTION_MODE, &[fn_id, 17, 1, 1, 1]);
        spv.push(OP_DECORATE, &[v_x, 30, 0]);
        spv.push(OP_DECORATE, &[v_y, 30, 1]);
        spv.push(OP_DECORATE, &[v_u, 30, 2]);
        spv.push(OP_DECORATE, &[v_out_f1, 30, 3]);
        spv.push(OP_DECORATE, &[v_out_f2, 30, 4]);
        spv.push(OP_DECORATE, &[v_out_f3, 30, 5]);
        spv.push(OP_DECORATE, &[v_out_f4, 30, 6]);
        spv.push(OP_DECORATE, &[v_out_f5, 30, 7]);
        spv.push(OP_DECORATE, &[v_out_f6, 30, 8]);
        spv.push(OP_DECORATE, &[v_out_f7, 30, 9]);
        spv.push(OP_DECORATE, &[v_out_u, 30, 10]);
        spv.push(OP_DECORATE, &[v_out_b1, 30, 11]);
        spv.push(OP_DECORATE, &[v_out_b2, 30, 12]);

        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_BOOL, &[t_bool]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[t_ptr_in_f, 1, t_f32]);
        spv.push(OP_TYPE_POINTER, &[t_ptr_in_u, 1, t_u32]);
        spv.push(OP_TYPE_POINTER, &[t_ptr_out_f, 3, t_f32]);
        spv.push(OP_TYPE_POINTER, &[t_ptr_out_u, 3, t_u32]);
        spv.push(OP_TYPE_POINTER, &[t_ptr_out_b, 3, t_bool]);
        spv.push(OP_VARIABLE, &[t_ptr_in_f, v_x, 1]);
        spv.push(OP_VARIABLE, &[t_ptr_in_f, v_y, 1]);
        spv.push(OP_VARIABLE, &[t_ptr_in_u, v_u, 1]);
        spv.push(OP_VARIABLE, &[t_ptr_out_f, v_out_f1, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_f, v_out_f2, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_f, v_out_f3, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_f, v_out_f4, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_f, v_out_f5, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_f, v_out_f6, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_f, v_out_f7, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_u, v_out_u, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_b, v_out_b1, 3]);
        spv.push(OP_VARIABLE, &[t_ptr_out_b, v_out_b2, 3]);
        spv.push(OP_CONSTANT, &[t_f32, c_f_pos0, 0x0000_0000]);
        spv.push(OP_CONSTANT, &[t_f32, c_f_neg0, 0x8000_0000]);
        spv.push(OP_CONSTANT, &[t_f32, c_f_1, 1.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_f_neg1, (-1.0f32).to_bits()]);
        spv.push(OP_CONSTANT_TRUE, &[t_bool, c_b_true]);

        spv.push(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        spv.push(OP_LABEL, &[lbl]);
        spv.push(OP_LOAD, &[t_f32, x, v_x]);
        spv.push(OP_LOAD, &[t_f32, y, v_y]);
        spv.push(OP_LOAD, &[t_u32, u, v_u]);
        spv.push(OP_EXT_INST, &[t_f32, abs_x, glsl, GLSL_F_ABS, x]);
        // Foldable IEEE-754-safe identities:
        spv.push(OP_F_MUL, &[t_f32, mul1, x, c_f_1]);
        spv.push(OP_F_MUL, &[t_f32, mul_n1, x, c_f_neg1]);
        spv.push(OP_F_DIV, &[t_f32, div1, mul1, c_f_1]);
        spv.push(OP_F_ADD, &[t_f32, add_n0, div1, c_f_neg0]);
        spv.push(OP_F_ADD, &[t_f32, add_p0_abs, abs_x, c_f_pos0]);
        spv.push(OP_F_SUB, &[t_f32, sub_p0, add_n0, c_f_pos0]);
        spv.push(OP_SELECT, &[t_f32, sel_same, c_b_true, sub_p0, sub_p0]);
        // Duplicate pure ALU in the same basic block (local CSE):
        spv.push(OP_F_ADD, &[t_f32, cse_a, x, y]);
        spv.push(OP_F_ADD, &[t_f32, cse_b, y, x]);
        spv.push(OP_F_ADD, &[t_f32, cse_sum, cse_a, cse_b]);
        // Unsafe float folds MUST remain intact:
        spv.push(OP_F_ADD, &[t_f32, add_p0_unknown, x, c_f_pos0]);
        spv.push(OP_F_MUL, &[t_f32, mul_0_unknown, x, c_f_pos0]);
        spv.push(OP_F_SUB, &[t_f32, sub_self_f, x, x]);
        spv.push(OP_F_ORD_EQUAL, &[t_bool, f_eq_self, x, x]);
        // Safe integer identities:
        spv.push(OP_I_SUB, &[t_u32, isub_self, u, u]);
        spv.push(OP_BITWISE_XOR, &[t_u32, bxor_self, u, u]);
        spv.push(OP_I_ADD, &[t_u32, i_keep, isub_self, bxor_self]);
        spv.push(OP_I_EQUAL, &[t_bool, i_eq_self, u, u]);

        spv.push(OP_F_ADD, &[t_f32, out_f1_v, sel_same, add_p0_abs]);
        spv.push(OP_F_ADD, &[t_f32, out_f2_v, mul_n1, cse_sum]);
        spv.push(OP_F_ADD, &[t_f32, out_f3_v, add_p0_unknown, mul_0_unknown]);
        spv.push(OP_F_ADD, &[t_f32, out_f4_v, out_f3_v, sub_self_f]);
        spv.push(OP_STORE, &[v_out_f1, out_f1_v]);
        spv.push(OP_STORE, &[v_out_f2, out_f2_v]);
        spv.push(OP_STORE, &[v_out_f3, add_p0_unknown]);
        spv.push(OP_STORE, &[v_out_f4, mul_0_unknown]);
        spv.push(OP_STORE, &[v_out_f5, sub_self_f]);
        spv.push(OP_STORE, &[v_out_f6, out_f4_v]);
        spv.push(OP_STORE, &[v_out_f7, mul_n1]);
        spv.push(OP_STORE, &[v_out_u, i_keep]);
        spv.push(OP_STORE, &[v_out_b1, f_eq_self]);
        spv.push(OP_STORE, &[v_out_b2, i_eq_self]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must be valid");
        let (opt, stats) = optimize_spirv_with_stats(words).expect("optimize_spirv_with_stats ok");
        validate_spirv(&opt).expect("post-opt spirv must be valid");

        assert!(stats.insts_after < stats.insts_before, "stats={stats:?}");
        assert!(stats.peephole_folds >= 8, "stats={stats:?}");
        assert!(stats.gvn_cse_eliminated >= 1, "stats={stats:?}");
        // Folded away:
        assert_eq!(count_opcode(&opt, OP_F_DIV), 0);
        assert_eq!(count_opcode(&opt, OP_SELECT), 0);
        assert_eq!(count_opcode(&opt, OP_I_SUB), 0);
        assert_eq!(count_opcode(&opt, OP_BITWISE_XOR), 0);
        assert_eq!(count_opcode(&opt, OP_I_EQUAL), 0);
        // Replaced x * -1.0 with OpFNegate(x):
        assert_eq!(count_opcode(&opt, OP_F_NEGATE), 1);
        // Preserved for strict IEEE-754 safety (x * 0.0, x - x, x == x).
        // Note: OpFAdd(OpFNegate(x), cse_sum) also simplifies to a second OpFSub(cse_sum, x).
        assert_eq!(count_opcode(&opt, OP_F_MUL), 1);
        assert_eq!(count_opcode(&opt, OP_F_SUB), 2);
        assert_eq!(count_opcode(&opt, OP_F_ORD_EQUAL), 1);
        // x + (+0.0) on unknown x MUST remain!
        assert!(count_opcode(&opt, OP_F_ADD) >= 5);
    }

    #[test]
    fn entry304_local_store_to_load_forward_and_redundant_load_elim_safety() {
        let mut spv = TestSpv::new();
        let glsl = spv.alloc();
        let t_void = spv.alloc();
        let t_fn = spv.alloc();
        let t_u32 = spv.alloc();
        let t_f32 = spv.alloc();
        let t_v4f32 = spv.alloc();
        let t_in_f32 = spv.alloc();
        let t_out_f32 = spv.alloc();
        let t_out_v4f32 = spv.alloc();
        let t_fn_f32 = spv.alloc();
        let t_fn_v4f32 = spv.alloc();
        let t_helper_fn = spv.alloc();
        let v_in = spv.alloc();
        let v_out1 = spv.alloc();
        let v_out2 = spv.alloc();
        let v_out3 = spv.alloc();
        let v_out4 = spv.alloc();
        let c_f1 = spv.alloc();
        let c_f2 = spv.alloc();
        let c_u_scope = spv.alloc();
        let c_u_sem = spv.alloc();
        let c_u0 = spv.alloc();
        let c_vec = spv.alloc();
        let helper_id = spv.alloc();
        let helper_param = spv.alloc();
        let helper_lbl = spv.alloc();
        let fn_id = spv.alloc();
        let lbl = spv.alloc();
        // Local vars:
        let var_init = spv.alloc(); // initialized scalar (skipped by mem2reg)
        let var_aligned = spv.alloc(); // Aligned mem-access scalar (skipped by mem2reg)
        let var_vec = spv.alloc(); // initialized vec4 (skipped by mem2reg)
        let var_esc = spv.alloc(); // escapes to OpFunctionCall (MUST NOT forward)
        let var_ac = spv.alloc(); // accessed via OpAccessChain (MUST NOT forward)
        let var_bar = spv.alloc(); // initialized, read before & after barrier

        let in_val = spv.alloc();
        let l_init0 = spv.alloc();
        let l_init1 = spv.alloc();
        let l_init2 = spv.alloc();
        let l_al1 = spv.alloc();
        let l_al2 = spv.alloc();
        let l_al3 = spv.alloc();
        let l_v1 = spv.alloc();
        let l_v2 = spv.alloc();
        let v_x = spv.alloc();
        let l_esc = spv.alloc();
        let ac_ptr = spv.alloc();
        let l_ac = spv.alloc();
        let l_bar1 = spv.alloc();
        let l_bar2 = spv.alloc();
        let s1 = spv.alloc();
        let s2 = spv.alloc();
        let s3 = spv.alloc();

        spv.push(OP_CAPABILITY, &[1]);
        spv.push(
            OP_EXT_INST_IMPORT,
            &[glsl, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0],
        );
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        spv.push(
            OP_ENTRY_POINT,
            &[
                4,
                fn_id,
                0x6E69_616D,
                0,
                v_in,
                v_out1,
                v_out2,
                v_out3,
                v_out4,
            ],
        );
        spv.push(OP_EXECUTION_MODE, &[fn_id, 7]); // OriginUpperLeft
        spv.push(OP_DECORATE, &[v_in, 30, 0]);
        spv.push(OP_DECORATE, &[v_out1, 30, 0]);
        spv.push(OP_DECORATE, &[v_out2, 30, 1]);
        spv.push(OP_DECORATE, &[v_out3, 30, 2]);
        spv.push(OP_DECORATE, &[v_out4, 30, 3]);

        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
        spv.push(OP_TYPE_POINTER, &[t_in_f32, 1, t_f32]);
        spv.push(OP_TYPE_POINTER, &[t_out_f32, 3, t_f32]);
        spv.push(OP_TYPE_POINTER, &[t_out_v4f32, 3, t_v4f32]);
        spv.push(OP_TYPE_POINTER, &[t_fn_f32, SC_FUNCTION, t_f32]);
        spv.push(OP_TYPE_POINTER, &[t_fn_v4f32, SC_FUNCTION, t_v4f32]);
        spv.push(OP_TYPE_FUNCTION, &[t_helper_fn, t_void, t_fn_f32]);

        spv.push(OP_VARIABLE, &[t_in_f32, v_in, 1]);
        spv.push(OP_VARIABLE, &[t_out_f32, v_out1, 3]);
        spv.push(OP_VARIABLE, &[t_out_f32, v_out2, 3]);
        spv.push(OP_VARIABLE, &[t_out_v4f32, v_out3, 3]);
        spv.push(OP_VARIABLE, &[t_out_f32, v_out4, 3]);

        spv.push(OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_f2, 2.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_u32, c_u_scope, 2]);
        spv.push(OP_CONSTANT, &[t_u32, c_u_sem, 0]);
        spv.push(OP_CONSTANT, &[t_u32, c_u0, 0]);
        spv.push(
            OP_CONSTANT_COMPOSITE,
            &[t_v4f32, c_vec, c_f1, c_f2, c_f1, c_f2],
        );

        // Helper mutating its pointer argument.
        spv.push(OP_FUNCTION, &[t_void, helper_id, 0, t_helper_fn]);
        spv.push(OP_FUNCTION_PARAMETER, &[t_fn_f32, helper_param]);
        spv.push(OP_LABEL, &[helper_lbl]);
        spv.push(OP_STORE, &[helper_param, c_f2]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        spv.push(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        spv.push(OP_LABEL, &[lbl]);
        spv.push(OP_VARIABLE, &[t_fn_f32, var_init, SC_FUNCTION, c_f1]);
        spv.push(OP_VARIABLE, &[t_fn_f32, var_aligned, SC_FUNCTION]);
        spv.push(OP_VARIABLE, &[t_fn_v4f32, var_vec, SC_FUNCTION, c_vec]);
        spv.push(OP_VARIABLE, &[t_fn_f32, var_esc, SC_FUNCTION, c_f1]);
        spv.push(OP_VARIABLE, &[t_fn_v4f32, var_ac, SC_FUNCTION, c_vec]);
        spv.push(OP_VARIABLE, &[t_fn_f32, var_bar, SC_FUNCTION, c_f2]);

        spv.push(OP_LOAD, &[t_f32, in_val, v_in]);

        // 1. Initialized scalar: load before store -> c_f1, store in_val, two loads -> in_val
        spv.push(OP_LOAD, &[t_f32, l_init0, var_init]);
        spv.push(OP_STORE, &[var_init, in_val]);
        spv.push(OP_LOAD, &[t_f32, l_init1, var_init]);
        spv.push(OP_LOAD, &[t_f32, l_init2, var_init]);

        // 2. Aligned store/load (mem_access = 0x02, align = 4): first load forwarded,
        //    overwritten by intervening store of c_f2, next two loads forwarded to c_f2.
        spv.push(OP_STORE, &[var_aligned, in_val, 0x02, 4]);
        spv.push(OP_LOAD, &[t_f32, l_al1, var_aligned, 0x02, 4]);
        spv.push(OP_STORE, &[var_aligned, c_f2, 0x02, 4]);
        spv.push(OP_LOAD, &[t_f32, l_al2, var_aligned, 0x02, 4]);
        spv.push(OP_LOAD, &[t_f32, l_al3, var_aligned, 0x02, 4]);

        // 3. Initialized vec4: two loads forwarded to c_vec.
        spv.push(OP_LOAD, &[t_v4f32, l_v1, var_vec]);
        spv.push(OP_LOAD, &[t_v4f32, l_v2, var_vec]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, v_x, l_v2, 0]);

        // 4. Escaping pointer passed to helper_id: load after call MUST remain!
        spv.push(OP_STORE, &[var_esc, c_f1]);
        let l_bar_pre = spv.alloc();
        spv.push(OP_LOAD, &[t_f32, l_bar_pre, var_bar]); // forwards to c_f2 before call
        let call_res = spv.alloc();
        spv.push(OP_FUNCTION_CALL, &[t_void, call_res, helper_id, var_esc]);
        spv.push(OP_LOAD, &[t_f32, l_esc, var_esc]);

        // 5. Aliased via OpAccessChain: load after access-chain store MUST remain!
        spv.push(OP_ACCESS_CHAIN, &[t_fn_f32, ac_ptr, var_ac, c_u0]);
        spv.push(OP_STORE, &[ac_ptr, in_val]);
        spv.push(OP_LOAD, &[t_f32, l_ac, ac_ptr]);

        // 6. Call & barrier invalidation: load after call is NOT forwarded (l_bar_after_call),
        //    store + load before barrier IS forwarded (l_bar1), load after barrier MUST remain (l_bar2)!
        let l_bar_after_call = spv.alloc();
        spv.push(OP_LOAD, &[t_f32, l_bar_after_call, var_bar]);
        spv.push(OP_STORE, &[var_bar, c_f2]);
        spv.push(OP_LOAD, &[t_f32, l_bar1, var_bar]);
        spv.push(OP_CONTROL_BARRIER, &[c_u_scope, c_u_scope, c_u_sem]);
        spv.push(OP_LOAD, &[t_f32, l_bar2, var_bar]);

        spv.push(OP_F_ADD, &[t_f32, s1, l_init0, l_init1]);
        spv.push(OP_F_ADD, &[t_f32, s2, l_init2, l_al1]);
        spv.push(OP_F_ADD, &[t_f32, s3, l_al2, l_al3]);
        spv.push(OP_STORE, &[v_out1, s1]);
        let s4 = spv.alloc();
        let s5 = spv.alloc();
        let s6 = spv.alloc();
        let s_bar = spv.alloc();
        spv.push(OP_F_ADD, &[t_f32, s4, s2, s3]);
        spv.push(OP_F_ADD, &[t_f32, s5, l_esc, l_ac]);
        spv.push(OP_F_ADD, &[t_f32, s_bar, l_bar_pre, l_bar_after_call]);
        spv.push(OP_F_ADD, &[t_f32, s6, l_bar1, l_bar2]);
        spv.push(OP_STORE, &[v_out2, s4]);
        spv.push(OP_STORE, &[v_out3, l_v1]);
        let s7 = spv.alloc();
        let s8 = spv.alloc();
        spv.push(OP_F_ADD, &[t_f32, s7, s5, s6]);
        spv.push(OP_F_ADD, &[t_f32, s8, s7, v_x]);
        let s9 = spv.alloc();
        spv.push(OP_F_ADD, &[t_f32, s9, s8, s_bar]);
        spv.push(OP_STORE, &[v_out4, s9]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must be valid");
        let (opt, stats) = optimize_spirv_with_stats(words).expect("optimize ok");
        validate_spirv(&opt).expect("post-opt spirv must be valid");

        // Forwarded: l_init0, l_init1, l_init2, l_al1, l_al2, l_al3, l_v1, l_v2, l_bar_pre, l_bar1 = 10.
        assert_eq!(stats.local_loads_forwarded, 10, "stats={stats:?}");
        assert!(stats.insts_after < stats.insts_before, "stats={stats:?}");
        // Must still contain: in_val, l_esc, l_ac, l_bar_after_call, l_bar2 = 5 loads!
        assert_eq!(count_opcode(&opt, OP_LOAD), 5, "stats={stats:?}");
        assert_eq!(count_opcode(&opt, OP_CONTROL_BARRIER), 1);
        assert_eq!(count_opcode(&opt, OP_FUNCTION_CALL), 1);
    }

    #[test]
    fn entry306_strength_reductions_and_dead_type_const_cleanup() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

        let t_void = spv.alloc();
        let t_fn = spv.alloc();
        let t_u32 = spv.alloc();
        let t_f32 = spv.alloc();
        let t_ptr_ssbo_u32 = spv.alloc();
        let t_rt_u32 = spv.alloc();
        let t_ssbo = spv.alloc();
        let t_ptr_ssbo = spv.alloc();
        let t_ptr_ssbo_f32 = spv.alloc();
        let t_unused_len = spv.alloc();
        let t_unused_arr = spv.alloc();
        let t_unused_vec = spv.alloc();
        let t_unused_struct = spv.alloc();
        let c0 = spv.alloc();
        let c1 = spv.alloc();
        let c4 = spv.alloc();
        let c8 = spv.alloc();
        let c16 = spv.alloc();
        let c32 = spv.alloc();
        let c_f2 = spv.alloc();
        let c_fn1 = spv.alloc();
        let c_dead_const = spv.alloc();
        let v_buf = spv.alloc();
        let fn_id = spv.alloc();
        let lbl = spv.alloc();

        spv.push(
            OP_ENTRY_POINT,
            &[5, fn_id, u32::from_le_bytes(*b"main"), 0, v_buf],
        );
        spv.push(OP_EXECUTION_MODE, &[fn_id, 17, 1, 1, 1]);
        spv.push(OP_DECORATE, &[t_rt_u32, 6, 4]);
        spv.push(OP_DECORATE, &[t_ssbo, 2]);
        spv.push(OP_MEMBER_DECORATE, &[t_ssbo, 0, 35, 0]);
        spv.push(OP_DECORATE, &[v_buf, 34, 0]);
        spv.push(OP_DECORATE, &[v_buf, 33, 0]);
        // Decoration referencing dead struct must also be dropped cleanly.
        spv.push(OP_MEMBER_DECORATE, &[t_unused_struct, 0, 35, 0]);

        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_RUNTIME_ARRAY, &[t_rt_u32, t_u32]);
        spv.push(OP_TYPE_STRUCT, &[t_ssbo, t_rt_u32]);
        spv.push(OP_TYPE_POINTER, &[t_ptr_ssbo, 12, t_ssbo]);
        spv.push(OP_TYPE_POINTER, &[t_ptr_ssbo_u32, 12, t_u32]);
        spv.push(OP_TYPE_POINTER, &[t_ptr_ssbo_f32, 12, t_f32]);
        // Dead types & dead length constant that must be pruned by compact_module.
        spv.push(OP_CONSTANT, &[t_u32, t_unused_len, 7]);
        spv.push(OP_TYPE_ARRAY, &[t_unused_arr, t_u32, t_unused_len]);
        spv.push(OP_TYPE_VECTOR, &[t_unused_vec, t_f32, 3]);
        spv.push(
            OP_TYPE_STRUCT,
            &[t_unused_struct, t_unused_arr, t_unused_vec],
        );
        spv.push(OP_CONSTANT, &[t_u32, c0, 0]);
        spv.push(OP_CONSTANT, &[t_u32, c1, 1]);
        spv.push(OP_CONSTANT, &[t_u32, c4, 4]);
        spv.push(OP_CONSTANT, &[t_u32, c8, 8]);
        spv.push(OP_CONSTANT, &[t_u32, c16, 16]);
        spv.push(OP_CONSTANT, &[t_u32, c32, 32]);
        spv.push(OP_CONSTANT, &[t_f32, c_f2, 2.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_fn1, (-1.0f32).to_bits()]);
        spv.push(OP_CONSTANT, &[t_u32, c_dead_const, 0xDEAD_BEEF]);
        spv.push(OP_VARIABLE, &[t_ptr_ssbo, v_buf, 12]);

        spv.push(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        spv.push(OP_LABEL, &[lbl]);
        let p0 = spv.alloc();
        let p1 = spv.alloc();
        let x = spv.alloc();
        let m1 = spv.alloc();
        let m2 = spv.alloc();
        let d1 = spv.alloc();
        let r1 = spv.alloc();
        let s1 = spv.alloc();
        let s2 = spv.alloc();
        let s3 = spv.alloc();
        let f0 = spv.alloc();
        let f_same = spv.alloc();
        let f_x2 = spv.alloc();
        let f_neg = spv.alloc();
        let f_sum = spv.alloc();
        let f_out = spv.alloc();
        spv.push(OP_ACCESS_CHAIN, &[t_ptr_ssbo_u32, p0, v_buf, c0, c0]);
        spv.push(OP_ACCESS_CHAIN, &[t_ptr_ssbo_u32, p1, v_buf, c0, c1]);
        spv.push(OP_LOAD, &[t_u32, x, p0]);
        spv.push(OP_I_MUL, &[t_u32, m1, x, c8]); // -> shl 3
        spv.push(OP_I_MUL, &[t_u32, m2, c16, m1]); // -> shl 4
        spv.push(OP_U_DIV, &[t_u32, d1, x, c4]); // -> shr 2
        spv.push(OP_U_MOD, &[t_u32, r1, x, c32]); // -> and 31
        spv.push(OP_I_ADD, &[t_u32, s1, m2, d1]);
        spv.push(OP_I_ADD, &[t_u32, s2, s1, r1]);
        spv.push(OP_BITCAST, &[t_f32, f0, s2]);
        spv.push(OP_BITCAST, &[t_f32, f_same, f0]); // redundant identity bitcast
        spv.push(OP_F_MUL, &[t_f32, f_x2, f_same, c_f2]); // -> fadd f, f
        spv.push(OP_F_MUL, &[t_f32, f_neg, f_same, c_fn1]); // -> fnegate f
        spv.push(OP_F_ADD, &[t_f32, f_sum, f_x2, f_neg]);
        spv.push(OP_BITCAST, &[t_u32, s3, f_sum]);
        spv.push(OP_STORE, &[p1, s3]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);
        let _ = (t_ptr_ssbo_f32, f_out);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt spirv must validate");
        let (opt, stats) = optimize_spirv_with_stats(words).expect("optimize ok");
        validate_spirv(&opt).expect("post-opt spirv must validate");

        assert_eq!(count_opcode(&opt, OP_I_MUL), 0, "stats={stats:?}");
        assert_eq!(count_opcode(&opt, OP_U_DIV), 0, "stats={stats:?}");
        assert_eq!(count_opcode(&opt, OP_U_MOD), 0, "stats={stats:?}");
        assert_eq!(count_opcode(&opt, OP_F_MUL), 0, "stats={stats:?}");
        assert_eq!(
            count_opcode(&opt, OP_SHIFT_LEFT_LOGICAL),
            2,
            "stats={stats:?}"
        );
        assert_eq!(
            count_opcode(&opt, OP_SHIFT_RIGHT_LOGICAL),
            1,
            "stats={stats:?}"
        );
        assert_eq!(count_opcode(&opt, OP_BITWISE_AND), 1, "stats={stats:?}");
        // OpFMul(-1.0) -> OpFNegate then OpFAdd(f_x2, OpFNegate(f)) -> OpFSub(f_x2, f).
        assert_eq!(count_opcode(&opt, OP_F_SUB), 1, "stats={stats:?}");
        assert_eq!(
            count_opcode(&opt, OP_TYPE_ARRAY),
            0,
            "dead OpTypeArray must be removed"
        );
        assert_eq!(
            count_opcode(&opt, OP_TYPE_VECTOR),
            0,
            "dead OpTypeVector must be removed"
        );
        assert_eq!(
            count_opcode(&opt, OP_TYPE_STRUCT),
            1,
            "dead OpTypeStruct must be removed"
        );
        assert!(stats.strength_reductions >= 6, "stats={stats:?}");
        assert!(stats.dead_types_consts_removed >= 5, "stats={stats:?}");
    }

    #[test]
    fn folds_composite_extract_insert_shuffle_and_const_vectors_ieee_safe() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
        let f_main = spv.alloc();
        let t_void = spv.alloc();
        let t_f32 = spv.alloc();
        let t_v2f = spv.alloc();
        let t_v4f = spv.alloc();
        let t_fn = spv.alloc();
        let ptr_in_v4 = spv.alloc();
        let ptr_out_f = spv.alloc();
        let ptr_out_v4 = spv.alloc();
        let v_in_a = spv.alloc();
        let v_in_b = spv.alloc();
        let v_out_f0 = spv.alloc();
        let v_out_f1 = spv.alloc();
        let v_out_f2 = spv.alloc();
        let v_out_f3 = spv.alloc();
        let v_out_f4 = spv.alloc();
        let v_out_v0 = spv.alloc();
        let v_out_v1 = spv.alloc();
        let v_out_v2 = spv.alloc();
        let v_out_v3 = spv.alloc();
        let v_out_v4 = spv.alloc();

        spv.push(
            OP_ENTRY_POINT,
            &[
                0,
                f_main,
                0x6E69_616D,
                0,
                v_in_a,
                v_in_b,
                v_out_f0,
                v_out_f1,
                v_out_f2,
                v_out_f3,
                v_out_f4,
                v_out_v0,
                v_out_v1,
                v_out_v2,
                v_out_v3,
                v_out_v4,
            ],
        );
        spv.push(OP_DECORATE, &[v_in_a, 30, 0]);
        spv.push(OP_DECORATE, &[v_in_b, 30, 1]);
        for (i, &out) in [
            &v_out_f0, &v_out_f1, &v_out_f2, &v_out_f3, &v_out_f4, &v_out_v0, &v_out_v1, &v_out_v2,
            &v_out_v3, &v_out_v4,
        ]
        .iter()
        .enumerate()
        {
            spv.push(OP_DECORATE, &[*out, 30, i as u32]);
        }

        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_VECTOR, &[t_v2f, t_f32, 2]);
        spv.push(OP_TYPE_VECTOR, &[t_v4f, t_f32, 4]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[ptr_in_v4, SC_INPUT, t_v4f]);
        spv.push(OP_TYPE_POINTER, &[ptr_out_f, 3, t_f32]);
        spv.push(OP_TYPE_POINTER, &[ptr_out_v4, 3, t_v4f]);

        let c_neg0 = spv.alloc();
        let c_qnan = spv.alloc();
        let c_pos1 = spv.alloc();
        let c_pos2 = spv.alloc();
        let c_v4_a = spv.alloc();
        let c_v4_b = spv.alloc();
        let c_null = spv.alloc();
        spv.push(OP_CONSTANT, &[t_f32, c_neg0, 0x8000_0000]); // -0.0f32
        spv.push(OP_CONSTANT, &[t_f32, c_qnan, 0x7FC0_0000]); // quiet NaN
        spv.push(OP_CONSTANT, &[t_f32, c_pos1, 1.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_pos2, 2.0f32.to_bits()]);
        spv.push(
            OP_CONSTANT_COMPOSITE,
            &[t_v4f, c_v4_a, c_neg0, c_qnan, c_pos1, c_pos2],
        );
        spv.push(
            OP_CONSTANT_COMPOSITE,
            &[t_v4f, c_v4_b, c_pos2, c_pos1, c_qnan, c_neg0],
        );
        spv.push(OP_CONSTANT_NULL, &[t_v4f, c_null]);

        spv.push(OP_VARIABLE, &[ptr_in_v4, v_in_a, SC_INPUT]);
        spv.push(OP_VARIABLE, &[ptr_in_v4, v_in_b, SC_INPUT]);
        for out in [v_out_f0, v_out_f1, v_out_f2, v_out_f3, v_out_f4] {
            spv.push(OP_VARIABLE, &[ptr_out_f, out, 3]);
        }
        for out in [v_out_v0, v_out_v1, v_out_v2, v_out_v3, v_out_v4] {
            spv.push(OP_VARIABLE, &[ptr_out_v4, out, 3]);
        }

        let l_entry = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l_entry]);

        let va = spv.alloc();
        let vb = spv.alloc();
        spv.push(OP_LOAD, &[t_v4f, va, v_in_a]);
        spv.push(OP_LOAD, &[t_v4f, vb, v_in_b]);

        // 1. Extract from OpConstantComposite (must preserve -0.0 and qNaN bit-exact)
        let ex_neg0 = spv.alloc();
        let ex_qnan = spv.alloc();
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, ex_neg0, c_v4_a, 0]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, ex_qnan, c_v4_a, 1]);
        spv.push(OP_STORE, &[v_out_f0, ex_neg0]);
        spv.push(OP_STORE, &[v_out_f1, ex_qnan]);

        // 2. Extract from OpConstantNull vector -> +0.0
        let ex_null = spv.alloc();
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, ex_null, c_null, 2]);
        spv.push(OP_STORE, &[v_out_f2, ex_null]);

        // 3. Extract from OpVectorShuffle(va, vb, 3, 5, 0, 7) -> direct extract of vb.1
        let sh_mix = spv.alloc();
        let ex_sh = spv.alloc();
        spv.push(OP_VECTOR_SHUFFLE, &[t_v4f, sh_mix, va, vb, 3, 5, 0, 7]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, ex_sh, sh_mix, 1]);
        spv.push(OP_STORE, &[v_out_f3, ex_sh]);

        // 4. Extract from OpCompositeInsert(c_pos2, va, 1) at lane 1 -> c_pos2
        //    and at lane 0 -> va.0
        let ins1 = spv.alloc();
        let ex_ins_hit = spv.alloc();
        spv.push(OP_COMPOSITE_INSERT, &[t_v4f, ins1, c_pos2, va, 1]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, ex_ins_hit, ins1, 1]);
        spv.push(OP_STORE, &[v_out_f4, ex_ins_hit]);

        // 5. Identity shuffles: (va, vb, 0,1,2,3)->va, (va, vb, 4,5,6,7)->vb, (va, va, 4,5,6,7)->va
        let sh_id1 = spv.alloc();
        let sh_id2 = spv.alloc();
        let sh_dup = spv.alloc();
        spv.push(OP_VECTOR_SHUFFLE, &[t_v4f, sh_id1, va, vb, 0, 1, 2, 3]);
        spv.push(OP_VECTOR_SHUFFLE, &[t_v4f, sh_id2, va, vb, 4, 5, 6, 7]);
        spv.push(OP_VECTOR_SHUFFLE, &[t_v4f, sh_dup, va, va, 4, 5, 6, 7]);
        spv.push(OP_STORE, &[v_out_v0, sh_id1]);
        spv.push(OP_STORE, &[v_out_v1, sh_id2]);
        spv.push(OP_STORE, &[v_out_v2, sh_dup]);

        // 6. Constant shuffle -> OpConstantComposite (no runtime OpVectorShuffle!)
        let sh_const = spv.alloc();
        spv.push(
            OP_VECTOR_SHUFFLE,
            &[t_v4f, sh_const, c_v4_a, c_v4_b, 0, 1, 4, 6],
        );
        spv.push(OP_STORE, &[v_out_v3, sh_const]);

        // 7. Identity reconstruction vec4(va.0, va.1, va.2, va.3) -> va
        //    wrapped in OpCompositeInsert(va.2, va, 2) -> va
        let e0 = spv.alloc();
        let e1 = spv.alloc();
        let e2 = spv.alloc();
        let e3 = spv.alloc();
        let recon = spv.alloc();
        let ins_id = spv.alloc();
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, e0, va, 0]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, e1, va, 1]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, e2, va, 2]);
        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, e3, va, 3]);
        spv.push(OP_COMPOSITE_CONSTRUCT, &[t_v4f, recon, e0, e1, e2, e3]);
        spv.push(OP_COMPOSITE_INSERT, &[t_v4f, ins_id, e2, recon, 2]);
        spv.push(OP_STORE, &[v_out_v4, ins_id]);

        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt composite/shuffle spirv must be valid");
        let (opt, stats) =
            optimize_spirv_with_stats(words).expect("optimize_spirv_with_stats should succeed");
        validate_spirv(&opt).expect("post-opt composite/shuffle spirv must be valid");

        // All shuffles, constructs, and inserts vanish; only the direct vb.1 extract remains!
        assert_eq!(count_opcode(&opt, OP_VECTOR_SHUFFLE), 0, "stats={stats:?}");
        assert_eq!(
            count_opcode(&opt, OP_COMPOSITE_CONSTRUCT),
            0,
            "stats={stats:?}"
        );
        assert_eq!(
            count_opcode(&opt, OP_COMPOSITE_INSERT),
            0,
            "stats={stats:?}"
        );
        assert_eq!(
            count_opcode(&opt, OP_COMPOSITE_EXTRACT),
            1,
            "stats={stats:?}"
        );
        assert!(
            stats.insts_after < stats.insts_before,
            "expected reduction: {stats:?}"
        );
        // Verify -0.0 and quiet NaN bit patterns survive untouched.
        assert!(
            opt.contains(&0x8000_0000),
            "must preserve -0.0f32 bit pattern"
        );
        assert!(
            opt.contains(&0x7FC0_0000),
            "must preserve quiet NaN bit pattern"
        );
    }

    #[test]
    fn folds_scalar_pure_integer_and_bitwise_ops_safely() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        let f_main = spv.alloc();
        let t_void = spv.alloc();
        let t_u32 = spv.alloc();
        let t_i32 = spv.alloc();
        let t_fn = spv.alloc();
        let ptr_in_u = spv.alloc();
        let ptr_out_u = spv.alloc();
        let ptr_out_i = spv.alloc();
        let v_in = spv.alloc();
        let outs_u: Vec<u32> = (0..7).map(|_| spv.alloc()).collect();
        let outs_i: Vec<u32> = (0..4).map(|_| spv.alloc()).collect();

        let mut ep = vec![0, f_main, 0x6E69_616D, 0, v_in];
        ep.extend_from_slice(&outs_u);
        ep.extend_from_slice(&outs_i);
        spv.push(OP_ENTRY_POINT, &ep);
        spv.push(OP_DECORATE, &[v_in, 30, 0]);
        for (idx, &o) in outs_u.iter().chain(outs_i.iter()).enumerate() {
            spv.push(OP_DECORATE, &[o, 30, idx as u32]);
        }

        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_INT, &[t_i32, 32, 1]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[ptr_in_u, SC_INPUT, t_u32]);
        spv.push(OP_TYPE_POINTER, &[ptr_out_u, 3, t_u32]);
        spv.push(OP_TYPE_POINTER, &[ptr_out_i, 3, t_i32]);

        let cu_val = spv.alloc();
        let cu_all = spv.alloc();
        let cu_off = spv.alloc();
        let cu_cnt = spv.alloc();
        let cu_ins = spv.alloc();
        let ci_a = spv.alloc();
        let ci_b = spv.alloc();
        let ci_min = spv.alloc();
        let ci_neg1 = spv.alloc();
        spv.push(OP_CONSTANT, &[t_u32, cu_val, 0x1234_ABCD]);
        spv.push(OP_CONSTANT, &[t_u32, cu_all, 0xFFFF_FFFF]);
        spv.push(OP_CONSTANT, &[t_u32, cu_off, 8]);
        spv.push(OP_CONSTANT, &[t_u32, cu_cnt, 8]);
        spv.push(OP_CONSTANT, &[t_u32, cu_ins, 0x0000_00EF]);
        spv.push(OP_CONSTANT, &[t_i32, ci_a, (-25i32) as u32]);
        spv.push(OP_CONSTANT, &[t_i32, ci_b, 4]);
        spv.push(OP_CONSTANT, &[t_i32, ci_min, 0x8000_0000]);
        spv.push(OP_CONSTANT, &[t_i32, ci_neg1, 0xFFFF_FFFF]);

        spv.push(OP_VARIABLE, &[ptr_in_u, v_in, SC_INPUT]);
        for &o in &outs_u {
            spv.push(OP_VARIABLE, &[ptr_out_u, o, 3]);
        }
        for &o in &outs_i {
            spv.push(OP_VARIABLE, &[ptr_out_i, o, 3]);
        }

        let l_entry = spv.alloc();
        spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        spv.push(OP_LABEL, &[l_entry]);
        let x = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, x, v_in]);

        // Fold constant pure integer/bitwise ops
        let r_not = spv.alloc();
        let r_rev = spv.alloc();
        let r_cnt = spv.alloc();
        let r_bfu = spv.alloc();
        let r_bfi = spv.alloc();
        let r_dnot_a = spv.alloc();
        let r_dnot_b = spv.alloc();
        let r_or_all = spv.alloc();
        spv.push(OP_NOT, &[t_u32, r_not, cu_val]);
        spv.push(OP_BIT_REVERSE, &[t_u32, r_rev, cu_val]);
        spv.push(OP_BIT_COUNT, &[t_u32, r_cnt, cu_val]);
        spv.push(
            OP_BIT_FIELD_U_EXTRACT,
            &[t_u32, r_bfu, cu_val, cu_off, cu_cnt],
        );
        spv.push(
            OP_BIT_FIELD_INSERT,
            &[t_u32, r_bfi, cu_val, cu_ins, cu_off, cu_cnt],
        );
        spv.push(OP_NOT, &[t_u32, r_dnot_a, x]);
        spv.push(OP_NOT, &[t_u32, r_dnot_b, r_dnot_a]);
        spv.push(OP_BITWISE_OR, &[t_u32, r_or_all, x, cu_all]);
        for (&dst, val) in outs_u
            .iter()
            .zip([r_not, r_rev, r_cnt, r_bfu, r_bfi, r_dnot_b, r_or_all])
        {
            spv.push(OP_STORE, &[dst, val]);
        }

        // Signed ops + safe skip of i32::MIN / -1
        let r_sneg = spv.alloc();
        let r_sdiv = spv.alloc();
        let r_srem = spv.alloc();
        let r_ovf = spv.alloc();
        spv.push(OP_S_NEGATE, &[t_i32, r_sneg, ci_a]);
        spv.push(OP_S_DIV, &[t_i32, r_sdiv, ci_a, ci_b]);
        spv.push(OP_S_REM, &[t_i32, r_srem, ci_a, ci_b]);
        spv.push(OP_S_DIV, &[t_i32, r_ovf, ci_min, ci_neg1]);
        for (&dst, val) in outs_i.iter().zip([r_sneg, r_sdiv, r_srem, r_ovf]) {
            spv.push(OP_STORE, &[dst, val]);
        }

        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let words = spv.finish();
        validate_spirv(&words).expect("pre-opt integer/bitwise spirv must be valid");
        let (opt, stats) =
            optimize_spirv_with_stats(words).expect("optimize_spirv_with_stats should succeed");
        validate_spirv(&opt).expect("post-opt integer/bitwise spirv must be valid");

        assert_eq!(count_opcode(&opt, OP_NOT), 0, "stats={stats:?}");
        assert_eq!(count_opcode(&opt, OP_BIT_REVERSE), 0, "stats={stats:?}");
        assert_eq!(count_opcode(&opt, OP_BIT_COUNT), 0, "stats={stats:?}");
        assert_eq!(
            count_opcode(&opt, OP_BIT_FIELD_U_EXTRACT),
            0,
            "stats={stats:?}"
        );
        assert_eq!(
            count_opcode(&opt, OP_BIT_FIELD_INSERT),
            0,
            "stats={stats:?}"
        );
        assert_eq!(count_opcode(&opt, OP_BITWISE_OR), 0, "stats={stats:?}");
        assert_eq!(count_opcode(&opt, OP_S_NEGATE), 0, "stats={stats:?}");
        assert_eq!(count_opcode(&opt, OP_S_REM), 0, "stats={stats:?}");
        // Only the overflowing i32::MIN / -1 OpSDiv must remain unfolded.
        assert_eq!(count_opcode(&opt, OP_S_DIV), 1, "stats={stats:?}");
        // Check exact folded constant values are present in the module.
        assert!(opt.contains(&(!0x1234_ABCDu32)));
        assert!(opt.contains(&0x1234_ABCDu32.reverse_bits()));
        assert!(opt.contains(&0x1234_ABCDu32.count_ones()));
        assert!(opt.contains(&0xABu32));
        assert!(opt.contains(&0x1234_EFCDu32));
        assert!(opt.contains(&25u32));
        assert!(opt.contains(&((-6i32) as u32)));
        assert!(opt.contains(&((-1i32) as u32)));
    }

    #[test]
    fn non_writable_dec_no_longer_masquerades_as_coherent_volatile() {
        let build = |storage_class: u32, dec_val: u32| -> Vec<u32> {
            let mut spv = TestSpv::new();
            spv.push(OP_CAPABILITY, &[1]);
            spv.push(OP_MEMORY_MODEL, &[0, 1]);
            let f_main = spv.alloc();
            let t_void = spv.alloc();
            let t_u32 = spv.alloc();
            let t_rta = spv.alloc();
            let t_struct = spv.alloc();
            let t_ptr_buf = spv.alloc();
            let t_ptr_u32_buf = spv.alloc();
            let t_ptr_out = spv.alloc();
            let t_fn = spv.alloc();
            let v_buf = spv.alloc();
            let v_out = spv.alloc();
            spv.push(OP_ENTRY_POINT, &[0, f_main, 0x6E69_616D, 0, v_buf, v_out]);
            spv.push(OP_DECORATE, &[t_rta, 6, 4]); // ArrayStride 4
            spv.push(OP_DECORATE, &[t_struct, 2]); // Block
            spv.push(OP_MEMBER_DECORATE, &[t_struct, 0, 35, 0]); // Offset 0
            spv.push(OP_DECORATE, &[v_buf, 34, 0]);
            spv.push(OP_DECORATE, &[v_buf, 33, 0]);
            spv.push(OP_DECORATE, &[v_buf, dec_val]);
            spv.push(OP_DECORATE, &[v_out, 30, 0]);
            spv.push(OP_TYPE_VOID, &[t_void]);
            spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
            spv.push(OP_TYPE_RUNTIME_ARRAY, &[t_rta, t_u32]);
            spv.push(OP_TYPE_STRUCT, &[t_struct, t_rta]);
            spv.push(OP_TYPE_POINTER, &[t_ptr_buf, storage_class, t_struct]);
            spv.push(OP_TYPE_POINTER, &[t_ptr_u32_buf, storage_class, t_u32]);
            spv.push(OP_TYPE_POINTER, &[t_ptr_out, 3, t_u32]);
            spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            let c0 = spv.alloc();
            spv.push(OP_CONSTANT, &[t_u32, c0, 0]);
            spv.push(OP_VARIABLE, &[t_ptr_buf, v_buf, storage_class]);
            spv.push(OP_VARIABLE, &[t_ptr_out, v_out, 3]);
            let l_entry = spv.alloc();
            let ptr = spv.alloc();
            let ld1 = spv.alloc();
            let ld2 = spv.alloc();
            let sum = spv.alloc();
            spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
            spv.push(OP_LABEL, &[l_entry]);
            spv.push(OP_ACCESS_CHAIN, &[t_ptr_u32_buf, ptr, v_buf, c0, c0]);
            spv.push(OP_LOAD, &[t_u32, ld1, ptr]);
            spv.push(OP_LOAD, &[t_u32, ld2, ptr]);
            spv.push(OP_I_ADD, &[t_u32, sum, ld1, ld2]);
            spv.push(OP_STORE, &[v_out, sum]);
            spv.push(OP_RETURN, &[]);
            spv.push(OP_FUNCTION_END, &[]);
            spv.finish()
        };

        // ModuleTables must NOT classify NonWritable (24) or NonReadable (25) as coherent/volatile.
        for dec in [24, 25] {
            let words = build(SC_STORAGE_BUFFER, dec);
            let tbl = ModuleTables::build(&SpvModule::parse(&words).unwrap());
            assert!(!tbl.has_coherent_or_volatile, "dec={dec}");
        }
        // Real Coherent (23) and Volatile (21) MUST set has_coherent_or_volatile.
        for dec in [DEC_COHERENT, DEC_VOLATILE] {
            let words = build(SC_STORAGE_BUFFER, dec);
            let tbl = ModuleTables::build(&SpvModule::parse(&words).unwrap());
            assert!(tbl.has_coherent_or_volatile, "dec={dec}");
        }

        // End-to-end GVN check on a Uniform buffer: NonWritable (24) and NonReadable (25)
        // allow duplicate load elimination, while Coherent (23) and Volatile (21) preserve both.
        for dec in [24, 25] {
            let opt = optimize_spirv(build(SC_UNIFORM, dec)).unwrap();
            validate_spirv(&opt).unwrap();
            assert_eq!(count_opcode(&opt, OP_LOAD), 1, "dec={dec}");
        }
        for dec in [DEC_COHERENT, DEC_VOLATILE] {
            let opt = optimize_spirv(build(SC_UNIFORM, dec)).unwrap();
            validate_spirv(&opt).unwrap();
            assert_eq!(count_opcode(&opt, OP_LOAD), 2, "dec={dec}");
        }
    }

    #[test]
    fn fuzz_composite_shuffle_extract_insert_dags_remain_valid() {
        let mut seed: u64 = 0x5EED_0317_CAFE_BABEu64;
        let mut next = || -> u32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        let mut total_before = 0usize;
        let mut total_after = 0usize;
        for _case in 0..40 {
            let mut spv = TestSpv::new();
            spv.push(OP_CAPABILITY, &[1]);
            spv.push(OP_MEMORY_MODEL, &[0, 1]);
            let f_main = spv.alloc();
            let t_void = spv.alloc();
            let t_f32 = spv.alloc();
            let t_v4f = spv.alloc();
            let t_fn = spv.alloc();
            let ptr_in = spv.alloc();
            let ptr_out = spv.alloc();
            let v_in = spv.alloc();
            let v_out = spv.alloc();
            spv.push(OP_ENTRY_POINT, &[0, f_main, 0x6E69_616D, 0, v_in, v_out]);
            spv.push(OP_DECORATE, &[v_in, 30, 0]);
            spv.push(OP_DECORATE, &[v_out, 30, 0]);
            spv.push(OP_TYPE_VOID, &[t_void]);
            spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
            spv.push(OP_TYPE_VECTOR, &[t_v4f, t_f32, 4]);
            spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            spv.push(OP_TYPE_POINTER, &[ptr_in, SC_INPUT, t_v4f]);
            spv.push(OP_TYPE_POINTER, &[ptr_out, 3, t_v4f]);
            let c0 = spv.alloc();
            let c1 = spv.alloc();
            let c_vec = spv.alloc();
            spv.push(OP_CONSTANT, &[t_f32, c0, 0x8000_0000]); // -0.0
            spv.push(OP_CONSTANT, &[t_f32, c1, 1.5f32.to_bits()]);
            spv.push(OP_CONSTANT_COMPOSITE, &[t_v4f, c_vec, c0, c1, c0, c1]);
            spv.push(OP_VARIABLE, &[ptr_in, v_in, SC_INPUT]);
            spv.push(OP_VARIABLE, &[ptr_out, v_out, 3]);

            let l_entry = spv.alloc();
            spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
            spv.push(OP_LABEL, &[l_entry]);
            let base = spv.alloc();
            spv.push(OP_LOAD, &[t_v4f, base, v_in]);
            let mut vecs = vec![base, c_vec];
            let mut scalars = vec![c0, c1];
            for _step in 0..16 {
                match next() % 4 {
                    0 => {
                        let v1 = vecs[(next() as usize) % vecs.len()];
                        let v2 = vecs[(next() as usize) % vecs.len()];
                        let dst = spv.alloc();
                        spv.push(
                            OP_VECTOR_SHUFFLE,
                            &[
                                t_v4f,
                                dst,
                                v1,
                                v2,
                                next() % 8,
                                next() % 8,
                                next() % 8,
                                next() % 8,
                            ],
                        );
                        vecs.push(dst);
                    }
                    1 => {
                        let v = vecs[(next() as usize) % vecs.len()];
                        let dst = spv.alloc();
                        spv.push(OP_COMPOSITE_EXTRACT, &[t_f32, dst, v, next() % 4]);
                        scalars.push(dst);
                    }
                    2 => {
                        let v = vecs[(next() as usize) % vecs.len()];
                        let s = scalars[(next() as usize) % scalars.len()];
                        let dst = spv.alloc();
                        spv.push(OP_COMPOSITE_INSERT, &[t_v4f, dst, s, v, next() % 4]);
                        vecs.push(dst);
                    }
                    _ => {
                        let dst = spv.alloc();
                        let s0 = scalars[(next() as usize) % scalars.len()];
                        let s1 = scalars[(next() as usize) % scalars.len()];
                        let s2 = scalars[(next() as usize) % scalars.len()];
                        let s3 = scalars[(next() as usize) % scalars.len()];
                        spv.push(OP_COMPOSITE_CONSTRUCT, &[t_v4f, dst, s0, s1, s2, s3]);
                        vecs.push(dst);
                    }
                }
            }
            let final_v = *vecs.last().unwrap();
            spv.push(OP_STORE, &[v_out, final_v]);
            spv.push(OP_RETURN, &[]);
            spv.push(OP_FUNCTION_END, &[]);

            let words = spv.finish();
            validate_spirv(&words).expect("fuzz pre-opt spirv must be valid");
            let (opt, stats) =
                optimize_spirv_with_stats(words).expect("fuzz optimize_spirv must succeed");
            validate_spirv(&opt).expect("fuzz post-opt spirv must be valid");
            assert!(
                stats.insts_after <= stats.insts_before,
                "optimizer must not grow instruction count: {stats:?}"
            );
            total_before += stats.insts_before;
            total_after += stats.insts_after;
        }
        assert!(
            total_after < total_before,
            "expected net reduction across 40 fuzz DAGs: {total_before} -> {total_after}"
        );
    }

    #[test]
    fn entry327_glsl_idempotent_const_fmix_fma_ieee754_safe() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        let glsl = spv.alloc();
        spv.push(
            OP_EXT_INST_IMPORT,
            &[glsl, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0],
        );
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        let main_fn = spv.alloc();
        let in_f = spv.alloc();
        let in_i = spv.alloc();
        let in_u = spv.alloc();
        let in_f2 = spv.alloc();
        let out_f = spv.alloc();
        let out_i = spv.alloc();
        let out_u = spv.alloc();
        let out_dyn = spv.alloc();
        spv.push(
            OP_ENTRY_POINT,
            &[
                4,
                main_fn,
                0x6E69_616D,
                0,
                in_f,
                in_i,
                in_u,
                in_f2,
                out_f,
                out_i,
                out_u,
                out_dyn,
            ],
        );
        spv.push(OP_EXECUTION_MODE, &[main_fn, 7]);
        spv.push(OP_DECORATE, &[in_f, 30, 0]);
        spv.push(OP_DECORATE, &[in_i, 30, 1]);
        spv.push(OP_DECORATE, &[in_u, 30, 2]);
        spv.push(OP_DECORATE, &[in_f2, 30, 3]);
        spv.push(OP_DECORATE, &[out_f, 30, 0]);
        spv.push(OP_DECORATE, &[out_i, 30, 1]);
        spv.push(OP_DECORATE, &[out_u, 30, 2]);
        spv.push(OP_DECORATE, &[out_dyn, 30, 3]);

        let t_void = spv.alloc();
        let t_f32 = spv.alloc();
        let t_i32 = spv.alloc();
        let t_u32 = spv.alloc();
        let t_fn = spv.alloc();
        let p_in_f = spv.alloc();
        let p_in_i = spv.alloc();
        let p_in_u = spv.alloc();
        let p_out_f = spv.alloc();
        let p_out_i = spv.alloc();
        let p_out_u = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_INT, &[t_i32, 32, 1]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[p_in_f, 1, t_f32]);
        spv.push(OP_TYPE_POINTER, &[p_in_i, 1, t_i32]);
        spv.push(OP_TYPE_POINTER, &[p_in_u, 1, t_u32]);
        spv.push(OP_TYPE_POINTER, &[p_out_f, 3, t_f32]);
        spv.push(OP_TYPE_POINTER, &[p_out_i, 3, t_i32]);
        spv.push(OP_TYPE_POINTER, &[p_out_u, 3, t_u32]);

        let c_p0 = spv.alloc();
        let c_p1 = spv.alloc();
        let c_m1 = spv.alloc();
        let c_m2 = spv.alloc();
        let c_2 = spv.alloc();
        let c_3 = spv.alloc();
        let c_4 = spv.alloc();
        let c_m35 = spv.alloc();
        let c_nan = spv.alloc();
        spv.push(OP_CONSTANT, &[t_f32, c_p0, 0.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_p1, 1.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_m1, (-1.0f32).to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_m2, (-2.0f32).to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_2, 2.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_3, 3.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_4, 4.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_m35, (-3.5f32).to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_nan, 0x7FC0_0000]);

        spv.push(OP_VARIABLE, &[p_in_f, in_f, 1]);
        spv.push(OP_VARIABLE, &[p_in_i, in_i, 1]);
        spv.push(OP_VARIABLE, &[p_in_u, in_u, 1]);
        spv.push(OP_VARIABLE, &[p_in_f, in_f2, 1]);
        spv.push(OP_VARIABLE, &[p_out_f, out_f, 3]);
        spv.push(OP_VARIABLE, &[p_out_i, out_i, 3]);
        spv.push(OP_VARIABLE, &[p_out_u, out_u, 3]);
        spv.push(OP_VARIABLE, &[p_out_f, out_dyn, 3]);

        spv.push(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
        let l0 = spv.alloc();
        spv.push(OP_LABEL, &[l0]);
        let x = spv.alloc();
        let y = spv.alloc();
        let si = spv.alloc();
        let ui = spv.alloc();
        spv.push(OP_LOAD, &[t_f32, x, in_f]);
        spv.push(OP_LOAD, &[t_f32, y, in_f2]);
        spv.push(OP_LOAD, &[t_i32, si, in_i]);
        spv.push(OP_LOAD, &[t_u32, ui, in_u]);

        // Idempotent GLSL folds: all must vanish completely.
        let r_fmin = spv.alloc();
        let r_fmax = spv.alloc();
        let r_abs1 = spv.alloc();
        let r_abs2 = spv.alloc();
        let r_cl = spv.alloc();
        let r_smin = spv.alloc();
        let r_smax = spv.alloc();
        let r_umin = spv.alloc();
        let r_umax = spv.alloc();
        spv.push(OP_EXT_INST, &[t_f32, r_fmin, glsl, GLSL_F_MIN, x, x]);
        spv.push(
            OP_EXT_INST,
            &[t_f32, r_fmax, glsl, GLSL_F_MAX, r_fmin, r_fmin],
        );
        spv.push(OP_EXT_INST, &[t_f32, r_abs1, glsl, GLSL_F_ABS, r_fmax]);
        spv.push(OP_EXT_INST, &[t_f32, r_abs2, glsl, GLSL_F_ABS, r_abs1]);
        spv.push(
            OP_EXT_INST,
            &[t_f32, r_cl, glsl, GLSL_F_CLAMP, r_abs2, r_abs2, r_abs2],
        );
        spv.push(OP_EXT_INST, &[t_i32, r_smin, glsl, GLSL_S_MIN, si, si]);
        spv.push(
            OP_EXT_INST,
            &[t_i32, r_smax, glsl, GLSL_S_MAX, r_smin, r_smin],
        );
        spv.push(OP_EXT_INST, &[t_u32, r_umin, glsl, GLSL_U_MIN, ui, ui]);
        spv.push(
            OP_EXT_INST,
            &[t_u32, r_umax, glsl, GLSL_U_MAX, r_umin, r_umin],
        );

        // Constant folds: FAbs(-3.5), FClamp(4.0, 1.0, 3.0), Fma(2.0, 3.0, 4.0)
        let c_abs = spv.alloc();
        let c_cl = spv.alloc();
        let c_fma = spv.alloc();
        spv.push(OP_EXT_INST, &[t_f32, c_abs, glsl, GLSL_F_ABS, c_m35]);
        spv.push(
            OP_EXT_INST,
            &[t_f32, c_cl, glsl, GLSL_F_CLAMP, c_4, c_p1, c_3],
        );
        spv.push(OP_EXT_INST, &[t_f32, c_fma, glsl, GLSL_FMA, c_2, c_3, c_4]);

        // Safe FMix folds (MUST fold):
        //   FMix(x, -1.0, +0.0) -> x
        //   FMix(FAbs(x), +1.0, +0.0) -> FAbs(x)
        //   FMix(-1.0, y, 1.0) -> y
        let m_safe1 = spv.alloc();
        let m_safe2 = spv.alloc();
        let m_safe3 = spv.alloc();
        spv.push(
            OP_EXT_INST,
            &[t_f32, m_safe1, glsl, GLSL_F_MIX, x, c_m1, c_p0],
        );
        spv.push(
            OP_EXT_INST,
            &[t_f32, m_safe2, glsl, GLSL_F_MIX, r_abs2, c_p1, c_p0],
        );
        spv.push(
            OP_EXT_INST,
            &[t_f32, m_safe3, glsl, GLSL_F_MIX, c_m1, y, c_p1],
        );

        // Safe Fma folds (MUST fold / lower to OpFAdd):
        //   Fma(0.0, -2.0, x) -> x
        //   Fma(x, 1.0, y) -> OpFAdd(x, y)
        let f_safe0 = spv.alloc();
        let f_safe1 = spv.alloc();
        spv.push(
            OP_EXT_INST,
            &[t_f32, f_safe0, glsl, GLSL_FMA, c_p0, c_m2, x],
        );
        spv.push(OP_EXT_INST, &[t_f32, f_safe1, glsl, GLSL_FMA, x, c_p1, y]);

        // Unsafe FMix & Fma cases (MUST NOT fold!):
        //   FMix(x, +1.0, +0.0) - could flip -0.0 to +0.0
        //   FMix(x, NaN, +0.0) - NaN * 0.0 is NaN
        //   Fma(0.0, y_dyn, x) - y_dyn could be Inf/NaN
        let m_unsafe1 = spv.alloc();
        let m_unsafe2 = spv.alloc();
        let f_unsafe = spv.alloc();
        spv.push(
            OP_EXT_INST,
            &[t_f32, m_unsafe1, glsl, GLSL_F_MIX, x, c_p1, c_p0],
        );
        spv.push(
            OP_EXT_INST,
            &[t_f32, m_unsafe2, glsl, GLSL_F_MIX, x, c_nan, c_p0],
        );
        spv.push(OP_EXT_INST, &[t_f32, f_unsafe, glsl, GLSL_FMA, c_p0, y, x]);

        let s1 = spv.alloc();
        let s2 = spv.alloc();
        let s3 = spv.alloc();
        let s4 = spv.alloc();
        let s5 = spv.alloc();
        let s6 = spv.alloc();
        let s7 = spv.alloc();
        let s8 = spv.alloc();
        spv.push(OP_F_ADD, &[t_f32, s1, r_cl, c_abs]);
        spv.push(OP_F_ADD, &[t_f32, s2, s1, c_cl]);
        spv.push(OP_F_ADD, &[t_f32, s3, s2, c_fma]);
        spv.push(OP_F_ADD, &[t_f32, s4, s3, m_safe1]);
        spv.push(OP_F_ADD, &[t_f32, s5, s4, m_safe2]);
        spv.push(OP_F_ADD, &[t_f32, s6, s5, m_safe3]);
        spv.push(OP_F_ADD, &[t_f32, s7, s6, f_safe0]);
        spv.push(OP_F_ADD, &[t_f32, s8, s7, f_safe1]);
        spv.push(OP_STORE, &[out_f, s8]);
        spv.push(OP_STORE, &[out_i, r_smax]);
        spv.push(OP_STORE, &[out_u, r_umax]);

        let u1 = spv.alloc();
        let u2 = spv.alloc();
        spv.push(OP_F_ADD, &[t_f32, u1, m_unsafe1, m_unsafe2]);
        spv.push(OP_F_ADD, &[t_f32, u2, u1, f_unsafe]);
        spv.push(OP_STORE, &[out_dyn, u2]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let raw = spv.finish();
        let (opt, stats) = optimize_spirv_with_stats(raw).expect("optimize entry327 GLSL");
        validate_spirv(&opt).expect("validate entry327 GLSL SPIR-V");
        let parsed = SpvModule::parse(&opt).expect("parse optimized module");
        let glsl_id = parsed.ext_imports[0].ops[0];
        let mut ext_counts: HashMap<u32, usize> = HashMap::new();
        for inst in &parsed.functions[0].blocks[0].insts {
            if inst.op == OP_EXT_INST && inst.ops[2] == glsl_id {
                *ext_counts.entry(inst.ops[3]).or_default() += 1;
            }
        }
        assert_eq!(
            ext_counts.get(&GLSL_F_ABS).copied().unwrap_or(0),
            1,
            "only single FAbs(x) must remain"
        );
        assert_eq!(ext_counts.get(&GLSL_F_MIN).copied().unwrap_or(0), 0);
        assert_eq!(ext_counts.get(&GLSL_F_MAX).copied().unwrap_or(0), 0);
        assert_eq!(ext_counts.get(&GLSL_S_MIN).copied().unwrap_or(0), 0);
        assert_eq!(ext_counts.get(&GLSL_S_MAX).copied().unwrap_or(0), 0);
        assert_eq!(ext_counts.get(&GLSL_U_MIN).copied().unwrap_or(0), 0);
        assert_eq!(ext_counts.get(&GLSL_U_MAX).copied().unwrap_or(0), 0);
        assert_eq!(ext_counts.get(&GLSL_F_CLAMP).copied().unwrap_or(0), 0);
        assert_eq!(
            ext_counts.get(&GLSL_F_MIX).copied().unwrap_or(0),
            2,
            "only the 2 IEEE-unsafe FMix ops remain"
        );
        assert_eq!(
            ext_counts.get(&GLSL_FMA).copied().unwrap_or(0),
            1,
            "only the 1 IEEE-unsafe Fma remains"
        );
        assert!(stats.peephole_folds >= 15);
        assert!(stats.strength_reductions >= 1);
    }

    #[test]
    fn entry327_cfg_const_branch_phi_cleanup_and_loop_header_safety() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        let main_fn = spv.alloc();
        let in_b = spv.alloc();
        let out_f = spv.alloc();
        spv.push(OP_ENTRY_POINT, &[4, main_fn, 0x6E69_616D, 0, in_b, out_f]);
        spv.push(OP_EXECUTION_MODE, &[main_fn, 7]);
        spv.push(OP_DECORATE, &[in_b, 30, 0]);
        spv.push(OP_DECORATE, &[out_f, 30, 0]);

        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_u32 = spv.alloc();
        let t_f32 = spv.alloc();
        let t_fn = spv.alloc();
        let p_in_u = spv.alloc();
        let p_out_f = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_BOOL, &[t_bool]);
        spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[p_in_u, 1, t_u32]);
        spv.push(OP_TYPE_POINTER, &[p_out_f, 3, t_f32]);

        let c_true = spv.alloc();
        let c_false = spv.alloc();
        let c_0u = spv.alloc();
        let c_1f = spv.alloc();
        let c_2f = spv.alloc();
        let c_3f = spv.alloc();
        spv.push(OP_CONSTANT_TRUE, &[t_bool, c_true]);
        spv.push(OP_CONSTANT_FALSE, &[t_bool, c_false]);
        spv.push(OP_CONSTANT, &[t_u32, c_0u, 0]);
        spv.push(OP_CONSTANT, &[t_f32, c_1f, 1.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_2f, 2.0f32.to_bits()]);
        spv.push(OP_CONSTANT, &[t_f32, c_3f, 3.0f32.to_bits()]);
        spv.push(OP_VARIABLE, &[p_in_u, in_b, 1]);
        spv.push(OP_VARIABLE, &[p_out_f, out_f, 3]);

        spv.push(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
        let l_entry = spv.alloc();
        let l_const = spv.alloc();
        let l_taken = spv.alloc();
        let l_shared = spv.alloc();
        let l_merge = spv.alloc();
        let l_dead = spv.alloc();

        spv.push(OP_LABEL, &[l_entry]);
        let iv = spv.alloc();
        let cond = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, iv, in_b]);
        spv.push(OP_I_NOT_EQUAL, &[t_bool, cond, iv, c_0u]);
        spv.push(OP_SELECTION_MERGE, &[l_merge, 0]);
        spv.push(OP_BRANCH_CONDITIONAL, &[cond, l_const, l_shared]);

        spv.push(OP_LABEL, &[l_const]);
        spv.push(OP_BRANCH_CONDITIONAL, &[c_true, l_taken, l_shared]);

        spv.push(OP_LABEL, &[l_taken]);
        spv.push(OP_BRANCH_CONDITIONAL, &[cond, l_merge, l_merge]);

        spv.push(OP_LABEL, &[l_shared]);
        let phi_shared = spv.alloc();
        spv.push(OP_PHI, &[t_f32, phi_shared, c_1f, l_entry, c_2f, l_const]);
        spv.push(OP_BRANCH, &[l_merge]);

        spv.push(OP_LABEL, &[l_merge]);
        let phi_m = spv.alloc();
        spv.push(OP_PHI, &[t_f32, phi_m, c_3f, l_taken, phi_shared, l_shared]);
        spv.push(OP_STORE, &[out_f, phi_m]);
        spv.push(OP_RETURN, &[]);

        spv.push(OP_LABEL, &[l_dead]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let raw = spv.finish();
        let (opt, _) = optimize_spirv_with_stats(raw).expect("optimize CFG shared target");
        validate_spirv(&opt).expect("validate CFG shared target SPIR-V");
        let parsed = SpvModule::parse(&opt).expect("parse CFG module");
        let f = &parsed.functions[0];
        assert_eq!(
            f.blocks.len(),
            5,
            "dead block must be pruned (entry, const, taken, shared, merge)"
        );
        let b_const = &f.blocks[1];
        let b_taken = &f.blocks[2];
        let b_shared = &f.blocks[3];
        let b_merge = &f.blocks[4];
        assert_eq!(
            b_const.term.op, OP_BRANCH,
            "const branch must fold to OpBranch"
        );
        assert_eq!(
            b_const.term.ops[0], b_taken.label_id,
            "const true must target b_taken"
        );
        assert_eq!(
            b_taken.term.op, OP_BRANCH,
            "identical-target branch must fold to OpBranch"
        );
        assert_eq!(
            b_taken.term.ops[0], b_merge.label_id,
            "identical-target must target b_merge"
        );
        assert!(
            b_shared.phis.is_empty(),
            "stale OpPhi edge from b_const must be stripped and single-edge phi simplified"
        );
        assert_eq!(
            b_merge.phis.len(),
            1,
            "merge phi from b_taken and b_shared must stay valid"
        );
    }

    #[test]
    fn entry327_cfg_constant_false_loop_header_drops_merge_and_prunes_body() {
        let mut spv = TestSpv::new();
        spv.push(OP_CAPABILITY, &[1]); // Shader
        spv.push(OP_MEMORY_MODEL, &[0, 1]);
        let main_fn = spv.alloc();
        let out_f = spv.alloc();
        spv.push(OP_ENTRY_POINT, &[4, main_fn, 0x6E69_616D, 0, out_f]);
        spv.push(OP_EXECUTION_MODE, &[main_fn, 7]);
        spv.push(OP_DECORATE, &[out_f, 30, 0]);

        let t_void = spv.alloc();
        let t_bool = spv.alloc();
        let t_f32 = spv.alloc();
        let t_fn = spv.alloc();
        let p_out_f = spv.alloc();
        spv.push(OP_TYPE_VOID, &[t_void]);
        spv.push(OP_TYPE_BOOL, &[t_bool]);
        spv.push(OP_TYPE_FLOAT, &[t_f32, 32]);
        spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        spv.push(OP_TYPE_POINTER, &[p_out_f, 3, t_f32]);

        let c_false = spv.alloc();
        let c_1f = spv.alloc();
        spv.push(OP_CONSTANT_FALSE, &[t_bool, c_false]);
        spv.push(OP_CONSTANT, &[t_f32, c_1f, 1.0f32.to_bits()]);
        spv.push(OP_VARIABLE, &[p_out_f, out_f, 3]);

        spv.push(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
        let l_entry = spv.alloc();
        let l_hdr = spv.alloc();
        let l_body = spv.alloc();
        let l_cont = spv.alloc();
        let l_merge = spv.alloc();

        spv.push(OP_LABEL, &[l_entry]);
        spv.push(OP_BRANCH, &[l_hdr]);

        spv.push(OP_LABEL, &[l_hdr]);
        spv.push(OP_LOOP_MERGE, &[l_merge, l_cont, 0]);
        spv.push(OP_BRANCH_CONDITIONAL, &[c_false, l_body, l_merge]);

        spv.push(OP_LABEL, &[l_body]);
        spv.push(OP_BRANCH, &[l_cont]);

        spv.push(OP_LABEL, &[l_cont]);
        spv.push(OP_BRANCH, &[l_hdr]);

        spv.push(OP_LABEL, &[l_merge]);
        spv.push(OP_STORE, &[out_f, c_1f]);
        spv.push(OP_RETURN, &[]);
        spv.push(OP_FUNCTION_END, &[]);

        let raw = spv.finish();
        let (opt, _) = optimize_spirv_with_stats(raw).expect("optimize dead loop");
        validate_spirv(&opt).expect("validate dead loop SPIR-V");
        let parsed = SpvModule::parse(&opt).expect("parse dead loop module");
        let f = &parsed.functions[0];
        assert_eq!(
            f.blocks.len(),
            3,
            "dead loop body and continue block must be pruned"
        );
        assert!(
            f.blocks.iter().all(|b| b.merge.is_none()),
            "dead OpLoopMerge must be dropped"
        );
    }
}

#[cfg(test)]
mod spv16_spec_audit_tests {
    use super::*;

    /// Locks down all SPIR-V 1.6 opcodes, enums, and GLSL.std.450 IDs against
    /// official Khronos SPIRV-Headers unified1 grammar JSONs.
    #[test]
    fn spv_opt_constants_match_khronos_spv16_spec() {
        assert_eq!(OP_UNDEF, 1, "Opcode::OpUndef");
        assert_eq!(OP_NAME, 5, "Opcode::OpName");
        assert_eq!(OP_MEMBER_NAME, 6, "Opcode::OpMemberName");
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
        assert_eq!(OP_FUNCTION, 54, "Opcode::OpFunction");
        assert_eq!(OP_FUNCTION_PARAMETER, 55, "Opcode::OpFunctionParameter");
        assert_eq!(OP_FUNCTION_END, 56, "Opcode::OpFunctionEnd");
        assert_eq!(OP_FUNCTION_CALL, 57, "Opcode::OpFunctionCall");
        assert_eq!(OP_VARIABLE, 59, "Opcode::OpVariable");
        assert_eq!(OP_IMAGE_TEXEL_POINTER, 60, "Opcode::OpImageTexelPointer");
        assert_eq!(OP_LOAD, 61, "Opcode::OpLoad");
        assert_eq!(OP_STORE, 62, "Opcode::OpStore");
        assert_eq!(OP_ACCESS_CHAIN, 65, "Opcode::OpAccessChain");
        assert_eq!(
            OP_IN_BOUNDS_ACCESS_CHAIN, 66,
            "Opcode::OpInBoundsAccessChain"
        );
        assert_eq!(OP_PTR_ACCESS_CHAIN, 67, "Opcode::OpPtrAccessChain");
        assert_eq!(OP_ARRAY_LENGTH, 68, "Opcode::OpArrayLength");
        assert_eq!(
            OP_IN_BOUNDS_PTR_ACCESS_CHAIN, 70,
            "Opcode::OpInBoundsPtrAccessChain"
        );
        assert_eq!(OP_DECORATE, 71, "Opcode::OpDecorate");
        assert_eq!(OP_MEMBER_DECORATE, 72, "Opcode::OpMemberDecorate");
        assert_eq!(OP_VECTOR_SHUFFLE, 79, "Opcode::OpVectorShuffle");
        assert_eq!(OP_COMPOSITE_CONSTRUCT, 80, "Opcode::OpCompositeConstruct");
        assert_eq!(OP_COMPOSITE_EXTRACT, 81, "Opcode::OpCompositeExtract");
        assert_eq!(OP_COMPOSITE_INSERT, 82, "Opcode::OpCompositeInsert");
        assert_eq!(OP_COPY_OBJECT, 83, "Opcode::OpCopyObject");
        assert_eq!(OP_TRANSPOSE, 84, "Opcode::OpTranspose");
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
        assert_eq!(OP_IMAGE, 100, "Opcode::OpImage");
        assert_eq!(OP_IMAGE_QUERY_SIZE_LOD, 103, "Opcode::OpImageQuerySizeLod");
        assert_eq!(OP_IMAGE_QUERY_SIZE, 104, "Opcode::OpImageQuerySize");
        assert_eq!(OP_IMAGE_QUERY_LOD, 105, "Opcode::OpImageQueryLod");
        assert_eq!(OP_IMAGE_QUERY_LEVELS, 106, "Opcode::OpImageQueryLevels");
        assert_eq!(OP_IMAGE_QUERY_SAMPLES, 107, "Opcode::OpImageQuerySamples");
        assert_eq!(OP_CONVERT_F_TO_U, 109, "Opcode::OpConvertFToU");
        assert_eq!(OP_CONVERT_F_TO_S, 110, "Opcode::OpConvertFToS");
        assert_eq!(OP_CONVERT_S_TO_F, 111, "Opcode::OpConvertSToF");
        assert_eq!(OP_CONVERT_U_TO_F, 112, "Opcode::OpConvertUToF");
        assert_eq!(OP_U_CONVERT, 113, "Opcode::OpUConvert");
        assert_eq!(OP_S_CONVERT, 114, "Opcode::OpSConvert");
        assert_eq!(OP_F_CONVERT, 115, "Opcode::OpFConvert");
        assert_eq!(OP_CONVERT_PTR_TO_U, 117, "Opcode::OpConvertPtrToU");
        assert_eq!(OP_CONVERT_U_TO_PTR, 120, "Opcode::OpConvertUToPtr");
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
        assert_eq!(OP_S_DIV, 135, "Opcode::OpSDiv");
        assert_eq!(OP_F_DIV, 136, "Opcode::OpFDiv");
        assert_eq!(OP_U_MOD, 137, "Opcode::OpUMod");
        assert_eq!(OP_S_REM, 138, "Opcode::OpSRem");
        assert_eq!(OP_F_REM, 140, "Opcode::OpFRem");
        assert_eq!(OP_F_MOD, 141, "Opcode::OpFMod");
        assert_eq!(OP_VECTOR_TIMES_SCALAR, 142, "Opcode::OpVectorTimesScalar");
        assert_eq!(OP_MATRIX_TIMES_SCALAR, 143, "Opcode::OpMatrixTimesScalar");
        assert_eq!(OP_VECTOR_TIMES_MATRIX, 144, "Opcode::OpVectorTimesMatrix");
        assert_eq!(OP_MATRIX_TIMES_VECTOR, 145, "Opcode::OpMatrixTimesVector");
        assert_eq!(OP_MATRIX_TIMES_MATRIX, 146, "Opcode::OpMatrixTimesMatrix");
        assert_eq!(OP_DOT, 148, "Opcode::OpDot");
        assert_eq!(OP_U_MUL_EXTENDED, 151, "Opcode::OpUMulExtended");
        assert_eq!(OP_S_MUL_EXTENDED, 152, "Opcode::OpSMulExtended");
        assert_eq!(OP_ANY, 154, "Opcode::OpAny");
        assert_eq!(OP_ALL, 155, "Opcode::OpAll");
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
        assert_eq!(OP_NOT, 200, "Opcode::OpNot");
        assert_eq!(OP_BIT_FIELD_INSERT, 201, "Opcode::OpBitFieldInsert");
        assert_eq!(OP_BIT_FIELD_S_EXTRACT, 202, "Opcode::OpBitFieldSExtract");
        assert_eq!(OP_BIT_FIELD_U_EXTRACT, 203, "Opcode::OpBitFieldUExtract");
        assert_eq!(OP_BIT_REVERSE, 204, "Opcode::OpBitReverse");
        assert_eq!(OP_BIT_COUNT, 205, "Opcode::OpBitCount");
        assert_eq!(OP_DPDX, 207, "Opcode::OpDPdx");
        assert_eq!(OP_DPDY, 208, "Opcode::OpDPdy");
        assert_eq!(OP_FWIDTH, 209, "Opcode::OpFwidth");
        assert_eq!(OP_DPDX_FINE, 210, "Opcode::OpDPdxFine");
        assert_eq!(OP_DPDY_FINE, 211, "Opcode::OpDPdyFine");
        assert_eq!(OP_FWIDTH_FINE, 212, "Opcode::OpFwidthFine");
        assert_eq!(OP_DPDX_COARSE, 213, "Opcode::OpDPdxCoarse");
        assert_eq!(OP_DPDY_COARSE, 214, "Opcode::OpDPdyCoarse");
        assert_eq!(OP_FWIDTH_COARSE, 215, "Opcode::OpFwidthCoarse");
        assert_eq!(OP_EMIT_VERTEX, 218, "Opcode::OpEmitVertex");
        assert_eq!(OP_END_PRIMITIVE, 219, "Opcode::OpEndPrimitive");
        assert_eq!(OP_CONTROL_BARRIER, 224, "Opcode::OpControlBarrier");
        assert_eq!(OP_MEMORY_BARRIER, 225, "Opcode::OpMemoryBarrier");
        assert_eq!(OP_ATOMIC_LOAD, 227, "Opcode::OpAtomicLoad");
        assert_eq!(OP_ATOMIC_STORE, 228, "Opcode::OpAtomicStore");
        assert_eq!(OP_ATOMIC_EXCHANGE, 229, "Opcode::OpAtomicExchange");
        assert_eq!(
            OP_ATOMIC_COMPARE_EXCHANGE, 230,
            "Opcode::OpAtomicCompareExchange"
        );
        assert_eq!(
            OP_ATOMIC_COMPARE_EXCHANGE_WEAK, 231,
            "Opcode::OpAtomicCompareExchangeWeak"
        );
        assert_eq!(OP_ATOMIC_I_INCREMENT, 232, "Opcode::OpAtomicIIncrement");
        assert_eq!(OP_ATOMIC_I_DECREMENT, 233, "Opcode::OpAtomicIDecrement");
        assert_eq!(OP_ATOMIC_I_ADD, 234, "Opcode::OpAtomicIAdd");
        assert_eq!(OP_ATOMIC_I_SUB, 235, "Opcode::OpAtomicISub");
        assert_eq!(OP_ATOMIC_S_MIN, 236, "Opcode::OpAtomicSMin");
        assert_eq!(OP_ATOMIC_U_MIN, 237, "Opcode::OpAtomicUMin");
        assert_eq!(OP_ATOMIC_S_MAX, 238, "Opcode::OpAtomicSMax");
        assert_eq!(OP_ATOMIC_U_MAX, 239, "Opcode::OpAtomicUMax");
        assert_eq!(OP_ATOMIC_AND, 240, "Opcode::OpAtomicAnd");
        assert_eq!(OP_ATOMIC_OR, 241, "Opcode::OpAtomicOr");
        assert_eq!(OP_ATOMIC_XOR, 242, "Opcode::OpAtomicXor");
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
        assert_eq!(
            OP_ATOMIC_FLAG_TEST_AND_SET, 318,
            "Opcode::OpAtomicFlagTestAndSet"
        );
        assert_eq!(OP_ATOMIC_FLAG_CLEAR, 319, "Opcode::OpAtomicFlagClear");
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
            OP_GROUP_NON_UNIFORM_BROADCAST, 337,
            "Opcode::OpGroupNonUniformBroadcast"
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
            OP_GROUP_NON_UNIFORM_INVERSE_BALLOT, 340,
            "Opcode::OpGroupNonUniformInverseBallot"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT, 341,
            "Opcode::OpGroupNonUniformBallotBitExtract"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, 342,
            "Opcode::OpGroupNonUniformBallotBitCount"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB, 343,
            "Opcode::OpGroupNonUniformBallotFindLSB"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB, 344,
            "Opcode::OpGroupNonUniformBallotFindMSB"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_SHUFFLE, 345,
            "Opcode::OpGroupNonUniformShuffle"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, 346,
            "Opcode::OpGroupNonUniformShuffleXor"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_SHUFFLE_UP, 347,
            "Opcode::OpGroupNonUniformShuffleUp"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN, 348,
            "Opcode::OpGroupNonUniformShuffleDown"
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
            OP_GROUP_NON_UNIFORM_LOGICAL_AND, 362,
            "Opcode::OpGroupNonUniformLogicalAnd"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_LOGICAL_OR, 363,
            "Opcode::OpGroupNonUniformLogicalOr"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_LOGICAL_XOR, 364,
            "Opcode::OpGroupNonUniformLogicalXor"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, 365,
            "Opcode::OpGroupNonUniformQuadBroadcast"
        );
        assert_eq!(
            OP_GROUP_NON_UNIFORM_QUAD_SWAP, 366,
            "Opcode::OpGroupNonUniformQuadSwap"
        );
        assert_eq!(
            OP_TERMINATE_INVOCATION, 4416,
            "Opcode::OpTerminateInvocation"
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
            OP_DEMOTE_TO_HELPER_INVOCATION, 5380,
            "Opcode::OpDemoteToHelperInvocation"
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
            "Opcode::OpRayQueryGetIntersectionInstanceSBTRecordOffsetKHR"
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
        assert_eq!(OP_ATOMIC_F_ADD_EXT, 6035, "Opcode::OpAtomicFAddEXT");
        assert_eq!(SC_UNIFORM_CONSTANT, 0, "StorageClass::UniformConstant");
        assert_eq!(SC_INPUT, 1, "StorageClass::Input");
        assert_eq!(SC_UNIFORM, 2, "StorageClass::Uniform");
        assert_eq!(SC_FUNCTION, 7, "StorageClass::Function");
        assert_eq!(SC_STORAGE_BUFFER, 12, "StorageClass::StorageBuffer");
        assert_eq!(
            SC_PHYSICAL_STORAGE_BUFFER, 5349,
            "StorageClass::PhysicalStorageBuffer"
        );
        assert_eq!(DEC_COHERENT, 23, "Decoration::Coherent");
        assert_eq!(DEC_VOLATILE, 21, "Decoration::Volatile");
        assert_eq!(DEC_NON_UNIFORM, 5300, "Decoration::NonUniform");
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
        assert_eq!(GLSL_F_MIX, 46, "GLSL.std.450::FMix");
        assert_eq!(GLSL_FMA, 50, "GLSL.std.450::Fma");
        assert_eq!(GLSL_PACK_HALF_2X16, 58, "GLSL.std.450::PackHalf2x16");
        assert_eq!(GLSL_UNPACK_HALF_2X16, 62, "GLSL.std.450::UnpackHalf2x16");
        assert_eq!(GLSL_FIND_I_LSB, 73, "GLSL.std.450::FindILsb");
        assert_eq!(GLSL_FIND_S_MSB, 74, "GLSL.std.450::FindSMsb");
        assert_eq!(GLSL_FIND_U_MSB, 75, "GLSL.std.450::FindUMsb");
        assert_eq!(GLSL_N_MIN, 79, "GLSL.std.450::NMin");
        assert_eq!(GLSL_N_MAX, 80, "GLSL.std.450::NMax");
        assert_eq!(GLSL_N_CLAMP, 81, "GLSL.std.450::NClamp");
    }
}
