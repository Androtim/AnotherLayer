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
