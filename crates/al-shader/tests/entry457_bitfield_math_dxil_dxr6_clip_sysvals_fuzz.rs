//! Entry #457 integration tests:
//! 1. HLSL bitfield and math intrinsics full parity across `sm5_spirv.rs` and `dx12u_spirv.rs`:
//!    `firstbithigh`, `firstbitlow`, `countbits`, `reversebits`, `bfi`, `ibfe`, `ubfe`, `mad`,
//!    `fma`, `rcp`, `sincos`, `modf`, `frexp`, `ldexp`, `f16tof32`, `f32tof16`, `asfloat`,
//!    `asint`, and `asuint` across scalar and 2/3/4 vector types in `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`.
//! 2. Binary DXIL `lib_6_5` DXR hardening (`dxil.rs`): `traceRay`, `reportHit`, `callShader`,
//!    `acceptHitAndEndSearch`, `ignoreHit`, `objectToWorld`, `worldToObject`, `rayTMin`,
//!    `rayTCurrent`, `hitKind`, pointer `bitcast` forwarding, root `OpVariable` enforcement, and
//!    multi-field payload/attribute/callable structs across all 6 DXR stages plus negative checks.
//! 3. SM5 and DX12U `clip(x)` / `discard` + `[earlydepthstencil]` + `SV_IsFrontFace` +
//!    `SV_SampleIndex` + `SV_PrimitiveID` (PS, GS, MS) parity audit and negative stage guards.
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`
//!    (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::{BTreeMap, BTreeSet};

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter,
};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;

// SPIR-V 1.5 opcodes
const OP_CAPABILITY: u16 = 17;
const OP_EXECUTION_MODE: u16 = 16;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_I_MUL: u16 = 132;
const OP_F_DIV: u16 = 136;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_KILL: u16 = 252;
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;

// GLSL.std.450 extended instruction numbers
const GLSL_TRUNC: u32 = 3;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_FMA: u32 = 50;
const GLSL_FREXP_STRUCT: u32 = 52;
const GLSL_LDEXP: u32 = 53;
const GLSL_PACK_HALF2X16: u32 = 58;
const GLSL_UNPACK_HALF2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;

// SPIR-V capabilities, execution models/modes, decorations, storage classes, builtins
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const DEC_FLAT: u32 = 14;
const DEC_BUILTIN: u32 = 11;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;

// LLVM 3.7 bitcode constants
const BLOCKINFO_BLOCK_ID: u32 = 0;
const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;
const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_NULL: u32 = 2;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const FUNC_CODE_INST_CALL: u32 = 34;

// Exact DXIL opcode numbers matching crates/al-shader/src/dxil.rs
const DXIL_OP_CREATE_HANDLE: i64 = 57;
const DXIL_OP_HIT_KIND: i64 = 143;
const DXIL_OP_OBJECT_TO_WORLD: i64 = 151;
const DXIL_OP_WORLD_TO_OBJECT: i64 = 152;
const DXIL_OP_RAY_TMIN: i64 = 153;
const DXIL_OP_RAY_TCURRENT: i64 = 154;
const DXIL_OP_IGNORE_HIT: i64 = 155;
const DXIL_OP_ACCEPT_HIT_AND_END_SEARCH: i64 = 156;
const DXIL_OP_TRACE_RAY: i64 = 157;
const DXIL_OP_REPORT_HIT: i64 = 158;
const DXIL_OP_CALL_SHADER: i64 = 159;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let hdr = words[i];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn compile_validate_opt(src: &str, entry: &str, target: &str) -> (CompiledHlslSpirv, Vec<u32>) {
    let opts = HlslCompileOptions {
        source_name: "entry457.hlsl",
        entry_point: entry,
        target,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("compile failed for {target}::{entry}: {e}\n{src}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("pre-opt validate failed for {target}::{entry}: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("opt1 failed for {target}::{entry}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate failed for {target}::{entry}: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("opt2 failed for {target}::{entry}: {e:?}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("double-opt validate failed for {target}::{entry}: {e}"));
    assert_eq!(opt1, opt2, "spv_opt not idempotent for {target}::{entry}");
    (compiled, opt1)
}

fn has_glsl_op(insts: &[(u16, Vec<u32>)], glsl_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(glsl_op))
}

fn has_op(insts: &[(u16, Vec<u32>)], target_op: u16) -> bool {
    insts.iter().any(|(op, _)| *op == target_op)
}

fn build_stage_body(stage: &str, expr_lines: &str) -> (&'static str, String) {
    match stage {
        "cs_6_6" => (
            "main",
            format!(
                r#"
RWStructuredBuffer<uint4> OutU : register(u0);
RWStructuredBuffer<float4> OutF : register(u1);
cbuffer Params : register(b0) {{
    uint4 uA;
    uint4 uB;
    int4 iA;
    int4 iB;
    float4 fA;
    float4 fB;
    float4 fC;
}};
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint accU = tid.x;
    int accI = (int)tid.x;
    float accF = (float)tid.x * 0.25 + 0.5;
{expr_lines}
    OutU[tid.x] = uint4(accU, (uint)accI, uA.x, uB.x);
    OutF[tid.x] = float4(accF, fA.x, fB.x, fC.x);
}}
"#
            ),
        ),
        "ps_6_6" => (
            "main",
            format!(
                r#"
cbuffer Params : register(b0) {{
    uint4 uA;
    uint4 uB;
    int4 iA;
    int4 iB;
    float4 fA;
    float4 fB;
    float4 fC;
}};
struct PSOut {{
    float4 color : SV_Target0;
}};
PSOut main(float4 pos : SV_Position, uint primId : SV_PrimitiveID) {{
    uint accU = primId;
    int accI = (int)primId;
    float accF = pos.x * 0.01 + 0.5;
{expr_lines}
    PSOut o;
    o.color = float4(accF, asfloat(accU), asfloat(accI), 1.0);
    return o;
}}
"#
            ),
        ),
        "ms_6_5" => (
            "main",
            format!(
                r#"
cbuffer Params : register(b0) {{
    uint4 uA;
    uint4 uB;
    int4 iA;
    int4 iB;
    float4 fA;
    float4 fB;
    float4 fC;
}};
struct VertOut {{
    float4 pos : SV_Position;
    float4 data : TEXCOORD0;
}};
struct PrimOut {{
    uint pid : SV_PrimitiveID;
    uint bits : TEXCOORD1;
}};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    uint3 gtid : SV_GroupThreadID,
    out vertices VertOut verts[3],
    out indices uint3 tris[1],
    out primitives PrimOut prims[1])
{{
    SetMeshOutputCounts(3, 1);
    uint accU = gtid.x;
    int accI = (int)gtid.x;
    float accF = 0.5;
{expr_lines}
    verts[0].pos = float4(0.0, 0.0, 0.0, 1.0);
    verts[0].data = float4(accF, asfloat(accU), asfloat(accI), 1.0);
    verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
    verts[1].data = float4(accF, 0.0, 0.0, 1.0);
    verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
    verts[2].data = float4(0.0, accF, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
    prims[0].pid = accU;
    prims[0].bits = (uint)accI ^ accU;
}}
"#
            ),
        ),
        "as_6_5" => (
            "main",
            format!(
                r#"
struct Payload {{
    uint u;
    int i;
    float f;
}};
groupshared Payload sPayload;
cbuffer Params : register(b0) {{
    uint4 uA;
    uint4 uB;
    int4 iA;
    int4 iB;
    float4 fA;
    float4 fB;
    float4 fC;
}};
[numthreads(1, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    uint accU = gtid.x;
    int accI = (int)gtid.x;
    float accF = 0.5;
{expr_lines}
    sPayload.u = accU;
    sPayload.i = accI;
    sPayload.f = accF;
    DispatchMesh(1, 1, 1, sPayload);
}}
"#
            ),
        ),
        "lib_6_5" => (
            "main",
            format!(
                r#"
struct RayPayload {{
    float4 color;
    uint bits;
}};
cbuffer Params : register(b0) {{
    uint4 uA;
    uint4 uB;
    int4 iA;
    int4 iB;
    float4 fA;
    float4 fB;
    float4 fC;
}};
[shader("miss")]
void main(inout RayPayload payload) {{
    uint accU = payload.bits;
    int accI = (int)payload.bits;
    float accF = payload.color.x + 0.5;
{expr_lines}
    payload.color = float4(accF, asfloat(accU), asfloat(accI), 1.0);
    payload.bits = accU;
}}
"#
            ),
        ),
        other => panic!("unexpected stage {other}"),
    }
}

#[test]
fn entry457_hlsl_bitfield_and_math_parity_all_5_stages() {
    let body = r#"
    // Scalar bitfield & math
    uint fbh_u1 = firstbithigh(uA.x);
    uint fbh_i1 = firstbithigh(iA.x);
    uint fbl_1 = firstbitlow(uA.x);
    uint cb_1 = countbits(uA.x);
    uint rb_1 = reversebits(uA.x);
    uint bfi_1 = bfi(8u, 4u, uA.x, uB.x);
    int ibfe_1 = ibfe(8u, 4u, iA.x);
    uint ubfe_1 = ubfe(8u, 4u, uA.x);
    float mad_f1 = mad(fA.x, fB.x, fC.x);
    int mad_i1 = mad(iA.x, iB.x, 3);
    uint mad_u1 = mad(uA.x, uB.x, 5u);
    float fma_1 = fma(fA.x, fB.x, fC.x);
    float rcp_1 = rcp(fA.x + 1.0);
    float sin1 = 0.0;
    float cos1 = 0.0;
    sincos(fA.x, sin1, cos1);
    float ip1 = 0.0;
    float fr1 = modf(fA.x, ip1);
    float ex1 = 0.0;
    float mt1 = frexp(fA.x + 1.0, ex1);
    float ld1 = ldexp(mt1, ex1);
    uint h16_1 = f32tof16(fA.x);
    float f16_1 = f16tof32(h16_1);
    float af1 = asfloat(uA.x);
    int ai1 = asint(fA.x);
    uint au1 = asuint(fB.x);

    // vec2
    uint2 fbh_u2 = firstbithigh(uA.xy);
    uint2 fbh_i2 = firstbithigh(iA.xy);
    uint2 fbl_2 = firstbitlow(uA.xy);
    uint2 cb_2 = countbits(uA.xy);
    uint2 rb_2 = reversebits(uA.xy);
    uint2 bfi_2 = bfi(uint2(4u, 8u), uint2(2u, 6u), uA.xy, uB.xy);
    int2 ibfe_2 = ibfe(uint2(5u, 7u), uint2(1u, 3u), iA.xy);
    uint2 ubfe_2 = ubfe(uint2(5u, 7u), uint2(1u, 3u), uA.xy);
    float2 mad_f2 = mad(fA.xy, fB.xy, fC.xy);
    int2 mad_i2 = mad(iA.xy, iB.xy, int2(1, 2));
    uint2 mad_u2 = mad(uA.xy, uB.xy, uint2(3u, 4u));
    float2 fma_2 = fma(fA.xy, fB.xy, fC.xy);
    float2 rcp_2 = rcp(fA.xy + float2(1.0, 2.0));
    float2 sin2 = float2(0.0, 0.0);
    float2 cos2 = float2(0.0, 0.0);
    sincos(fA.xy, sin2, cos2);
    float2 ip2 = float2(0.0, 0.0);
    float2 fr2 = modf(fA.xy, ip2);
    float2 ex2 = float2(0.0, 0.0);
    float2 mt2 = frexp(fA.xy + float2(1.0, 1.0), ex2);
    float2 ld2 = ldexp(mt2, ex2);
    uint2 h16_2 = f32tof16(fA.xy);
    float2 f16_2 = f16tof32(h16_2);
    float2 af2 = asfloat(uA.xy);
    int2 ai2 = asint(fA.xy);
    uint2 au2 = asuint(fB.xy);

    // vec3
    uint3 fbh_u3 = firstbithigh(uA.xyz);
    uint3 fbh_i3 = firstbithigh(iA.xyz);
    uint3 fbl_3 = firstbitlow(uA.xyz);
    uint3 cb_3 = countbits(uA.xyz);
    uint3 rb_3 = reversebits(uA.xyz);
    uint3 bfi_3 = bfi(uint3(4u, 6u, 8u), uint3(1u, 2u, 3u), uA.xyz, uB.xyz);
    int3 ibfe_3 = ibfe(uint3(4u, 6u, 8u), uint3(1u, 2u, 3u), iA.xyz);
    uint3 ubfe_3 = ubfe(uint3(4u, 6u, 8u), uint3(1u, 2u, 3u), uA.xyz);
    float3 mad_f3 = mad(fA.xyz, fB.xyz, fC.xyz);
    int3 mad_i3 = mad(iA.xyz, iB.xyz, int3(1, 2, 3));
    uint3 mad_u3 = mad(uA.xyz, uB.xyz, uint3(1u, 2u, 3u));
    float3 fma_3 = fma(fA.xyz, fB.xyz, fC.xyz);
    float3 rcp_3 = rcp(fA.xyz + float3(1.0, 2.0, 3.0));
    float3 sin3 = float3(0.0, 0.0, 0.0);
    float3 cos3 = float3(0.0, 0.0, 0.0);
    sincos(fA.xyz, sin3, cos3);
    float3 ip3 = float3(0.0, 0.0, 0.0);
    float3 fr3 = modf(fA.xyz, ip3);
    float3 ex3 = float3(0.0, 0.0, 0.0);
    float3 mt3 = frexp(fA.xyz + float3(1.0, 1.0, 1.0), ex3);
    float3 ld3 = ldexp(mt3, ex3);
    uint3 h16_3 = f32tof16(fA.xyz);
    float3 f16_3 = f16tof32(h16_3);
    float3 af3 = asfloat(uA.xyz);
    int3 ai3 = asint(fA.xyz);
    uint3 au3 = asuint(fB.xyz);

    // vec4
    uint4 fbh_u4 = firstbithigh(uA);
    uint4 fbh_i4 = firstbithigh(iA);
    uint4 fbl_4 = firstbitlow(uA);
    uint4 cb_4 = countbits(uA);
    uint4 rb_4 = reversebits(uA);
    uint4 bfi_4 = bfi(uint4(4u, 6u, 8u, 10u), uint4(1u, 2u, 3u, 4u), uA, uB);
    int4 ibfe_4 = ibfe(uint4(4u, 6u, 8u, 10u), uint4(1u, 2u, 3u, 4u), iA);
    uint4 ubfe_4 = ubfe(uint4(4u, 6u, 8u, 10u), uint4(1u, 2u, 3u, 4u), uA);
    float4 mad_f4 = mad(fA, fB, fC);
    int4 mad_i4 = mad(iA, iB, int4(1, 2, 3, 4));
    uint4 mad_u4 = mad(uA, uB, uint4(1u, 2u, 3u, 4u));
    float4 fma_4 = fma(fA, fB, fC);
    float4 rcp_4 = rcp(fA + float4(1.0, 2.0, 3.0, 4.0));
    float4 sin4 = float4(0.0, 0.0, 0.0, 0.0);
    float4 cos4 = float4(0.0, 0.0, 0.0, 0.0);
    sincos(fA, sin4, cos4);
    float4 ip4 = float4(0.0, 0.0, 0.0, 0.0);
    float4 fr4 = modf(fA, ip4);
    float4 ex4 = float4(0.0, 0.0, 0.0, 0.0);
    float4 mt4 = frexp(fA + float4(1.0, 1.0, 1.0, 1.0), ex4);
    float4 ld4 = ldexp(mt4, ex4);
    uint4 h16_4 = f32tof16(fA);
    float4 f16_4 = f16tof32(h16_4);
    float4 af4 = asfloat(uA);
    int4 ai4 = asint(fA);
    uint4 au4 = asuint(fB);

    accU ^= fbh_u1 ^ fbh_i1 ^ fbl_1 ^ cb_1 ^ rb_1 ^ bfi_1 ^ ubfe_1 ^ mad_u1 ^ h16_1 ^ au1;
    accU ^= fbh_u2.x ^ fbh_i2.y ^ fbl_2.x ^ cb_2.y ^ rb_2.x ^ bfi_2.y ^ ubfe_2.x ^ mad_u2.y ^ h16_2.x ^ au2.y;
    accU ^= fbh_u3.z ^ fbh_i3.y ^ fbl_3.x ^ cb_3.z ^ rb_3.y ^ bfi_3.x ^ ubfe_3.z ^ mad_u3.y ^ h16_3.x ^ au3.z;
    accU ^= fbh_u4.w ^ fbh_i4.z ^ fbl_4.y ^ cb_4.x ^ rb_4.w ^ bfi_4.z ^ ubfe_4.y ^ mad_u4.x ^ h16_4.w ^ au4.z;
    accI += ibfe_1 + mad_i1 + ai1 + ibfe_2.y + mad_i2.x + ai2.y + ibfe_3.z + mad_i3.y + ai3.x + ibfe_4.w + mad_i4.z + ai4.y;
    accF += mad_f1 + fma_1 + rcp_1 + sin1 + cos1 + ip1 + fr1 + ld1 + f16_1 + af1;
    accF += mad_f2.x + fma_2.y + rcp_2.x + sin2.y + cos2.x + ip2.y + fr2.x + ld2.y + f16_2.x + af2.y;
    accF += mad_f3.z + fma_3.y + rcp_3.x + sin3.z + cos3.y + ip3.x + fr3.z + ld3.y + f16_3.x + af3.z;
    accF += mad_f4.w + fma_4.z + rcp_4.y + sin4.x + cos4.w + ip4.z + fr4.y + ld4.x + f16_4.w + af4.z;
"#;
    for stage in ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = build_stage_body(stage, body);
        let (compiled, _opt) = compile_validate_opt(&src, entry, stage);
        let insts = decode_spv_insts(&compiled.spirv.words);
        for (op, label) in [
            (OP_BIT_COUNT, "OpBitCount"),
            (OP_BIT_REVERSE, "OpBitReverse"),
            (OP_BIT_FIELD_INSERT, "OpBitFieldInsert"),
            (OP_BIT_FIELD_S_EXTRACT, "OpBitFieldSExtract"),
            (OP_BIT_FIELD_U_EXTRACT, "OpBitFieldUExtract"),
            (OP_BITCAST, "OpBitcast"),
            (OP_I_MUL, "OpIMul"),
            (OP_I_ADD, "OpIAdd"),
            (OP_F_DIV, "OpFDiv"),
        ] {
            assert!(has_op(&insts, op), "{stage} missing expected {label}");
        }
        for (gop, label) in [
            (GLSL_FIND_I_LSB, "FindILsb"),
            (GLSL_FIND_U_MSB, "FindUMsb"),
            (GLSL_FIND_S_MSB, "FindSMsb"),
            (GLSL_FMA, "Fma"),
            (GLSL_SIN, "Sin"),
            (GLSL_COS, "Cos"),
            (GLSL_PACK_HALF2X16, "PackHalf2x16"),
            (GLSL_UNPACK_HALF2X16, "UnpackHalf2x16"),
        ] {
            assert!(
                has_glsl_op(&insts, gop),
                "{stage} missing expected GLSL::{label}"
            );
        }
        if matches!(stage, "ms_6_5" | "as_6_5" | "lib_6_5") {
            assert!(
                has_glsl_op(&insts, GLSL_TRUNC),
                "{stage} missing GLSL::Trunc for modf"
            );
            assert!(
                has_glsl_op(&insts, GLSL_FREXP_STRUCT),
                "{stage} missing GLSL::FrexpStruct for frexp"
            );
            assert!(
                has_glsl_op(&insts, GLSL_LDEXP),
                "{stage} missing GLSL::Ldexp for ldexp"
            );
        }
    }
}

/// Builds a binary DXIL `lib_6_5` container exercising all 6 DXR stages with multi-field
/// `Payload { f32, f32, f32, i32, f32 }`, `Attr { f32, f32, i32 }`, and
/// `CallData { f32, f32, f32, f32, i32 }` structs, including pointer `bitcast` (`op = 11`).
fn build_dxr6_multi_field_lib_6_5() -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    //  0: void, 1: f32, 2: i32, 3: i1, 4: i8, 5: i8*
    //  6: dx.types.Handle { i8* }, 7: dx.types.ResProperties { i32, i32 }
    //  8: struct.Payload { f32, f32, f32, i32, f32 }, 9: Payload*
    // 10: struct.Attr { f32, f32, i32 }, 11: Attr*
    // 12: struct.CallData { f32, f32, f32, f32, i32 }, 13: CallData*
    // 14: f32*, 15: i32*, 16..=27: fn types
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[28]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResProperties");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 2, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 9
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Attr");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 2]); // 10
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[10, 0]); // 11
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.CallData");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[12, 0]); // 13
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 0]); // 14
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 15
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 16
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 9, 11]); // 17
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 9]); // 18
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 13]); // 19
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 20
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 6, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 9],
    ); // 21
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 1, 2, 11]); // 22
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 13]); // 23
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2]); // 24
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2]); // 25
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2]); // 26
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 27
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 0, 0]); // 0: RG
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 0, 0]); // 1: IS
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 0, 0]); // 2: AH
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 0, 0]); // 3: CH
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 0, 0]); // 4: MS
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 0, 0]); // 5: CB
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 1, 0]); // 6: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 7: traceRay
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[22, 0, 1, 0]); // 8: reportHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[23, 0, 1, 0]); // 9: callShader
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[24, 0, 1, 0]); // 10: ignoreHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[24, 0, 1, 0]); // 11: acceptHitAndEndSearch
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[25, 0, 1, 0]); // 12: objectToWorld
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[25, 0, 1, 0]); // 13: worldToObject
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[26, 0, 1, 0]); // 14: rayTMin
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[26, 0, 1, 0]); // 15: rayTCurrent
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[27, 0, 1, 0]); // 16: hitKind

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "E457RayGen"),
        (1, "E457Intersection"),
        (2, "E457AnyHit"),
        (3, "E457ClosestHit"),
        (4, "E457Miss"),
        (5, "E457Callable"),
        (6, "dx.op.createHandle"),
        (7, "dx.op.traceRay.struct.Payload"),
        (8, "dx.op.reportHit.struct.Attr"),
        (9, "dx.op.callShader.struct.CallData"),
        (10, "dx.op.ignoreHit"),
        (11, "dx.op.acceptHitAndEndSearch"),
        (12, "dx.op.objectToWorld"),
        (13, "dx.op.worldToObject"),
        (14, "dx.op.rayTMin"),
        (15, "dx.op.rayTCurrent"),
        (16, "dx.op.hitKind"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 17
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 18
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 19
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 20
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 21
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 22
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 23
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 24
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 25
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 26
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 27
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 28
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(12)]); // 29
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 30: AS shape 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(255)]); // 31
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXIL_OP_CREATE_HANDLE)],
    ); // 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXIL_OP_TRACE_RAY)]); // 33
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXIL_OP_REPORT_HIT)],
    ); // 34
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXIL_OP_CALL_SHADER)],
    ); // 35
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXIL_OP_IGNORE_HIT)],
    ); // 36
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXIL_OP_ACCEPT_HIT_AND_END_SEARCH)],
    ); // 37
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXIL_OP_OBJECT_TO_WORLD)],
    ); // 38
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXIL_OP_WORLD_TO_OBJECT)],
    ); // 39
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXIL_OP_RAY_TMIN)]); // 40
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXIL_OP_RAY_TCURRENT)],
    ); // 41
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXIL_OP_HIT_KIND)]); // 42
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 43
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 44
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3F80_0000]); // 45: 1.0f
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x42C8_0000]); // 46: 100.0f
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[9]); // Payload*
    w.write_unabbrev(4, CST_CODE_NULL, &[]); // 47
    w.end_subblock(4, mcb);

    let (c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c16, c255) = (
        17usize, 18usize, 19usize, 20usize, 21usize, 22usize, 23usize, 24usize, 25usize, 26usize,
        27usize, 28usize, 29usize, 30usize, 31usize,
    );
    let _ = (c4, c5, c6);
    let (ch_op, tr_op, rh_op, cs_op, ih_op, ah_op, o2w_op, w2o_op, tmin_op, tcur_op, hk_op) = (
        32usize, 33usize, 34usize, 35usize, 36usize, 37usize, 38usize, 39usize, 40usize, 41usize,
        42usize,
    );
    let (ci8_0, cfalse, cf1, cf100, cnull_p) = (43usize, 44usize, 45usize, 46usize, 47usize);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c6 as u64]); // md 1: 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, c5 as u64]); // md 2: 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: ("lib", 6, 5)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c8 as u64]); // md 4: kDxilShaderKindTag

    // SRV t0 resource (AS: shape = 16)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c0 as u64]); // md 5: 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c1 as u64]); // md 6: 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, c16 as u64]); // md 7: 16 (TLAS)
    write_str_rec(&mut w, 4, METADATA_STRING, "SceneAS"); // md 8
    w.write_unabbrev(4, METADATA_NODE, &[6, 0, 9, 6, 6, 7, 8, 6, 6]); // md 9: SRV record
    w.write_unabbrev(4, METADATA_NODE, &[10]); // md 10: SRV list
    w.write_unabbrev(4, METADATA_NODE, &[11, 0, 0, 0]); // md 11: dx.resources tuple

    // Entry metadata
    let mut entry_mds = Vec::new();
    let entries = [
        (0u64, "E457RayGen", c7 as u64),
        (1, "E457Intersection", c8 as u64),
        (2, "E457AnyHit", c9 as u64),
        (3, "E457ClosestHit", c10 as u64),
        (4, "E457Miss", c11 as u64),
        (5, "E457Callable", c12 as u64),
    ];
    let mut next_md = 12u64;
    for (fn_id, ename, kind_val) in entries {
        let fn_md = next_md;
        w.write_unabbrev(
            4,
            METADATA_VALUE,
            &[
                if fn_id <= 1 {
                    16
                } else if fn_id <= 3 {
                    17
                } else if fn_id == 4 {
                    18
                } else {
                    19
                },
                fn_id,
            ],
        );
        next_md += 1;
        let name_md = next_md;
        write_str_rec(&mut w, 4, METADATA_STRING, ename);
        next_md += 1;
        let kind_md = next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, kind_val]);
        next_md += 1;
        let props_md = next_md;
        w.write_unabbrev(4, METADATA_NODE, &[5, kind_md + 1]); // (md 4, kind_md) -> 1-based!
        next_md += 1;
        let tup_md = next_md;
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[fn_md + 1, name_md + 1, 0, 0, props_md + 1],
        );
        next_md += 1;
        entry_mds.push(tup_md);
    }
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &entry_mds);
    w.end_subblock(4, mdb);

    // Helper: bitcode module base value id for each function body
    // 0: RG (no args, base = 48)
    let base = 48usize;
    {
        // E457RayGen: allocas Payload + CallData, pointer bitcast (op=11), traceRay, callShader
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        // 48: alloca Payload
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[9, 2, c1 as u64, 0]);
        // 49: alloca CallData
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[13, 2, c1 as u64, 0]);
        // 50: bitcast Payload* -> i8* (op 11)
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(50, 48), 5, 11]);
        // 51: bitcast i8* -> Payload* (op 11)
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(51, 50), 9, 11]);
        // 52: gep Payload*, 0, 3 -> i32*
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 8, rel(52, 48), rel(52, c0), rel(52, c3)],
        );
        // store 1 into payload.field3 (void)
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(53, 52), rel(53, c1), 0, 0]);
        // 53: createHandle(57, SRV=0, rangeId=0, index=0, nonUniform=false)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(53, 6),
                rel(53, ch_op),
                rel(53, ci8_0),
                rel(53, c0),
                rel(53, c0),
                rel(53, cfalse),
            ],
        );
        // traceRay through bitcasted payload ptr 51 (void)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(54, 7),
                rel(54, tr_op),
                rel(54, 53),
                rel(54, c0),
                rel(54, c255),
                rel(54, c0),
                rel(54, c1),
                rel(54, c0),
                rel(54, cf1),
                rel(54, cf1),
                rel(54, cf1),
                rel(54, cf1),
                rel(54, cf1),
                rel(54, cf1),
                rel(54, cf1),
                rel(54, cf100),
                rel(54, 51),
            ],
        );
        // callShader(159, 0, callData) (void)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(54, 9), rel(54, cs_op), rel(54, c0), rel(54, 49)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }
    {
        // E457Intersection: multi-field Attr alloca, write fields, rayTMin, rayTCurrent, objectToWorld, reportHit
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        // 48: alloca Attr
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[11, 2, c1 as u64, 0]);
        // 49: gep Attr*, 0, 2 -> i32*
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 10, rel(49, 48), rel(49, c0), rel(49, c2)],
        );
        // store 1 into attr.field2 (void)
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(50, 49), rel(50, c1), 0, 0]);
        // 50: rayTMin
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(50, 14), rel(50, tmin_op)],
        );
        // 51: rayTCurrent
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(51, 15), rel(51, tcur_op)],
        );
        // 52: objectToWorld(151, row=1, col=2)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(52, 12), rel(52, o2w_op), rel(52, c1), rel(52, c2)],
        );
        // 53: worldToObject(152, row=2, col=3)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(53, 13), rel(53, w2o_op), rel(53, c2), rel(53, c3)],
        );
        // 54: bitcast Attr* -> i8* (op 11)
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(54, 48), 5, 11]);
        // 55: bitcast i8* -> Attr* (op 11)
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(55, 54), 11, 11]);
        // 56: reportHit(158, 1.0, 0, attrPtr=55)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(56, 8),
                rel(56, rh_op),
                rel(56, cf1),
                rel(56, c0),
                rel(56, 55),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }
    {
        // E457AnyHit(payload=48, attr=49): 3 blocks with ignoreHit and acceptHitAndEndSearch
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);
        // bb0: hitKind, store payload.field3, dynamic branch on (hitKind == 0)
        // 50: hitKind
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(50, 16), rel(50, hk_op)]);
        // 51: gep payload, 0, 3
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 8, rel(51, 48), rel(51, c0), rel(51, c3)],
        );
        // store hitKind into payload.field3 (void)
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(52, 51), rel(52, 50), 0, 0]);
        // 52: cmp2 icmp eq (pred=32) hitKind, 0 -> i1
        w.write_unabbrev(4, 28, &[rel(52, 50), rel(52, c0), 32]);
        // br i1 %52, label %bb1, label %bb2 (FUNC_CODE_INST_BR = 11)
        w.write_unabbrev(4, 11, &[1, 2, rel(53, 52)]);
        // bb1: ignoreHit (void) + ret
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(53, 10), rel(53, ih_op)]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        // bb2: acceptHitAndEndSearch (void) + ret
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(53, 11), rel(53, ah_op)]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }
    {
        // E457ClosestHit(payload=48, attr=49): read attr field 2 + hitKind + rayTCurrent + o2w + w2o + store payload
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        // 50: hitKind
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(50, 16), rel(50, hk_op)]);
        // 51: rayTCurrent
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(51, 15), rel(51, tcur_op)],
        );
        // 52: objectToWorld(0, 3)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(52, 12), rel(52, o2w_op), rel(52, c0), rel(52, c3)],
        );
        // 53: worldToObject(1, 0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(53, 13), rel(53, w2o_op), rel(53, c1), rel(53, c0)],
        );
        // 54: gep attr, 0, 2 -> i32*
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 10, rel(54, 49), rel(54, c0), rel(54, c2)],
        );
        // 55: load i32 from attr.field2
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(55, 54), 2, 0, 0]);
        // 56: gep payload, 0, 3 -> i32*
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 8, rel(56, 48), rel(56, c0), rel(56, c3)],
        );
        // store attr.field2 into payload.field3 (void)
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(57, 56), rel(57, 55), 0, 0]);
        // 57: gep payload, 0, 4 -> f32*
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 8, rel(57, 48), rel(57, c0), rel(57, c4)],
        );
        // store rayTCurrent into payload.field4 (void)
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(58, 57), rel(58, 51), 0, 0]);
        let _ = (cnull_p, base);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }
    {
        // E457Miss(payload=48): rayTMin, rayTCurrent, store payload.field4
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        // 49: rayTMin
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(49, 14), rel(49, tmin_op)],
        );
        // 50: gep payload, 0, 4 -> f32*
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 8, rel(50, 48), rel(50, c0), rel(50, c4)],
        );
        // store rayTMin into payload.field4 (void)
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(51, 50), rel(51, 49), 0, 0]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }
    {
        // E457Callable(data=48): store data.field4 = 1
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        // 49: gep data, 0, 4 -> i32*
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 12, rel(49, 48), rel(49, c0), rel(49, c4)],
        );
        // store 1 into data.field4 (void)
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(50, 49), rel(50, c1), 0, 0]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }
    w.end_subblock(2, mb);
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 5, &w.finish());
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[derive(Clone, Copy)]
enum DxilBadCase {
    O2wWrongStage,
    O2wBadRow,
    W2oBadCol,
    TraceRayShortArgs,
    TraceRayBadHandle,
    ReportHitShortArgs,
    CallShaderShortArgs,
    CallShaderUnresolvedPtr,
}

fn build_dxil_dxr_negative_case(case: DxilBadCase) -> (&'static str, Vec<u8>) {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: f32, 2: i32, 3: i1, 4: i8, 5: dx.types.Handle { i8 }
    // 6: struct.Attr { f32, f32 }, 7: Attr*, 8: void ()
    // 9: f32 (i32, i32, i32) -- o2w / w2o
    // 10: void (i32, Handle, ...) -- traceRay
    // 11: void (i32, Handle) -- short traceRay
    // 12: i1 (i32, f32) -- short reportHit
    // 13: void (i32, i32) -- short callShader
    // 14: void (i32, i32, Attr*) -- callShader
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Attr");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 6
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2]); // 9
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 5, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 7],
    ); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 1]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 7]); // 14
    w.end_subblock(4, tb);

    let (entry_kind, callee_ty, callee_name, op_val) = match case {
        DxilBadCase::O2wWrongStage => (7i64, 9u64, "dx.op.objectToWorld", DXIL_OP_OBJECT_TO_WORLD),
        DxilBadCase::O2wBadRow => (10, 9, "dx.op.objectToWorld", DXIL_OP_OBJECT_TO_WORLD),
        DxilBadCase::W2oBadCol => (10, 9, "dx.op.worldToObject", DXIL_OP_WORLD_TO_OBJECT),
        DxilBadCase::TraceRayShortArgs => (7, 11, "dx.op.traceRay.struct.Attr", DXIL_OP_TRACE_RAY),
        DxilBadCase::TraceRayBadHandle => (7, 10, "dx.op.traceRay.struct.Attr", DXIL_OP_TRACE_RAY),
        DxilBadCase::ReportHitShortArgs => {
            (8, 12, "dx.op.reportHit.struct.Attr", DXIL_OP_REPORT_HIT)
        }
        DxilBadCase::CallShaderShortArgs => {
            (7, 13, "dx.op.callShader.struct.Attr", DXIL_OP_CALL_SHADER)
        }
        DxilBadCase::CallShaderUnresolvedPtr => {
            (7, 14, "dx.op.callShader.struct.Attr", DXIL_OP_CALL_SHADER)
        }
    };
    let entry_name = "BadEntry";
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]); // 0
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[callee_ty, 0, 1, 0]); // 1

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [(0u64, entry_name), (1, callee_name)] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(op_val)]); // 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(entry_kind)]); // 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 9
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3F80_0000]); // 10
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // Handle
    w.write_unabbrev(4, CST_CODE_NULL, &[]); // 11
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]); // Attr*
    w.write_unabbrev(4, CST_CODE_NULL, &[]); // 12
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 1: 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 2: 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: ("lib", 6, 5)
    w.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 4: fn entry
    write_str_rec(&mut w, 4, METADATA_STRING, entry_name); // md 5
    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // md 6: tag 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, 6]); // md 7: entry_kind
    w.write_unabbrev(4, METADATA_NODE, &[7, 8]); // md 8
    w.write_unabbrev(4, METADATA_NODE, &[5, 6, 0, 0, 9]); // md 9
    w.write_unabbrev(4, METADATA_NODE, &[10]); // md 10
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[9]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let cur = 13usize;
    match case {
        DxilBadCase::O2wWrongStage => {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 3), rel(cur, 3)],
            );
        }
        DxilBadCase::O2wBadRow => {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 4), rel(cur, 3)],
            );
        }
        DxilBadCase::W2oBadCol => {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 3), rel(cur, 5)],
            );
        }
        DxilBadCase::TraceRayShortArgs => {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 11)],
            );
        }
        DxilBadCase::TraceRayBadHandle => {
            w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[7, 2, 1, 0]); // 13
            let c2 = 14usize;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(c2, 1),
                    rel(c2, 2),
                    rel(c2, 11),
                    rel(c2, 3),
                    rel(c2, 3),
                    rel(c2, 3),
                    rel(c2, 3),
                    rel(c2, 3),
                    rel(c2, 10),
                    rel(c2, 10),
                    rel(c2, 10),
                    rel(c2, 10),
                    rel(c2, 10),
                    rel(c2, 10),
                    rel(c2, 10),
                    rel(c2, 10),
                    rel(c2, 13),
                ],
            );
        }
        DxilBadCase::ReportHitShortArgs => {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 10)],
            );
        }
        DxilBadCase::CallShaderShortArgs => {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 3)],
            );
        }
        DxilBadCase::CallShaderUnresolvedPtr => {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 3), rel(cur, 12)],
            );
        }
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 5, &w.finish());
    (entry_name, build_dxbc_container(&[(b"DXIL", &dxil_chunk)]))
}

#[test]
fn entry457_binary_dxil_lib_6_5_dxr6_multi_field_and_hardening() {
    let dxbc = build_dxr6_multi_field_lib_6_5();
    let no_local = BTreeMap::new();
    let stages = [
        ("E457RayGen", EXEC_MODEL_RAY_GENERATION_KHR),
        ("E457Intersection", EXEC_MODEL_INTERSECTION_KHR),
        ("E457AnyHit", EXEC_MODEL_ANY_HIT_KHR),
        ("E457ClosestHit", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("E457Miss", EXEC_MODEL_MISS_KHR),
        ("E457Callable", EXEC_MODEL_CALLABLE_KHR),
    ];
    for (name, exec_model) in stages {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("entry457 DXIL {name} compile failed: {e}"));
        validate_spirv(&compiled.spirv.words)
            .unwrap_or_else(|e| panic!("entry457 DXIL {name} pre-opt validate failed: {e}"));
        let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
            .unwrap_or_else(|e| panic!("entry457 DXIL {name} opt1 failed: {e:?}"));
        validate_spirv(&opt1)
            .unwrap_or_else(|e| panic!("entry457 DXIL {name} post-opt validate failed: {e}"));
        let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
            .unwrap_or_else(|e| panic!("entry457 DXIL {name} opt2 failed: {e:?}"));
        validate_spirv(&opt2)
            .unwrap_or_else(|e| panic!("entry457 DXIL {name} double-opt validate failed: {e}"));
        assert_eq!(opt1, opt2, "entry457 DXIL {name} spv_opt not idempotent");

        let insts = decode_spv_insts(&compiled.spirv.words);
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&exec_model)),
            "{name} missing execution model {exec_model}"
        );
        // Verify every OpTraceRayKHR payload operand and OpExecuteCallableKHR data operand is an OpVariable!
        let var_scs: BTreeMap<u32, u32> = insts
            .iter()
            .filter_map(|(op, ops)| {
                if *op == OP_VARIABLE && ops.len() >= 3 {
                    Some((ops[1], ops[2]))
                } else {
                    None
                }
            })
            .collect();
        match name {
            "E457RayGen" => {
                let tr = insts
                    .iter()
                    .find(|(op, _)| *op == OP_TRACE_RAY_KHR)
                    .expect("E457RayGen missing OpTraceRayKHR");
                let payload_id = tr.1[10];
                assert_eq!(
                    var_scs.get(&payload_id).copied(),
                    Some(SC_RAY_PAYLOAD_KHR),
                    "OpTraceRayKHR payload must be root RayPayloadKHR OpVariable"
                );
                let ec = insts
                    .iter()
                    .find(|(op, _)| *op == OP_EXECUTE_CALLABLE_KHR)
                    .expect("E457RayGen missing OpExecuteCallableKHR");
                let cb_id = ec.1[1];
                assert_eq!(
                    var_scs.get(&cb_id).copied(),
                    Some(SC_CALLABLE_DATA_KHR),
                    "OpExecuteCallableKHR data must be root CallableDataKHR OpVariable"
                );
            }
            "E457Intersection" => {
                assert!(
                    has_op(&insts, OP_REPORT_INTERSECTION_KHR),
                    "E457Intersection missing OpReportIntersectionKHR"
                );
                assert!(
                    var_scs.values().any(|&sc| sc == SC_HIT_ATTRIBUTE_KHR),
                    "E457Intersection missing HitAttributeKHR output variable"
                );
            }
            "E457AnyHit" => {
                assert!(
                    has_op(&insts, OP_IGNORE_INTERSECTION_KHR),
                    "E457AnyHit missing OpIgnoreIntersectionKHR"
                );
                assert!(
                    has_op(&insts, OP_TERMINATE_RAY_KHR),
                    "E457AnyHit missing OpTerminateRayKHR"
                );
                assert!(
                    var_scs
                        .values()
                        .any(|&sc| sc == SC_INCOMING_RAY_PAYLOAD_KHR),
                    "E457AnyHit missing IncomingRayPayloadKHR"
                );
            }
            "E457ClosestHit" => {
                assert!(
                    var_scs
                        .values()
                        .any(|&sc| sc == SC_INCOMING_RAY_PAYLOAD_KHR),
                    "E457ClosestHit missing IncomingRayPayloadKHR"
                );
                assert!(
                    var_scs.values().any(|&sc| sc == SC_HIT_ATTRIBUTE_KHR),
                    "E457ClosestHit missing HitAttributeKHR"
                );
            }
            "E457Miss" => {
                assert!(
                    var_scs
                        .values()
                        .any(|&sc| sc == SC_INCOMING_RAY_PAYLOAD_KHR),
                    "E457Miss missing IncomingRayPayloadKHR"
                );
            }
            _ => {}
        }
    }

    // Negative hardening tests
    for (case, expected) in [
        (
            DxilBadCase::O2wWrongStage,
            "objectToWorld is invalid in stage",
        ),
        (DxilBadCase::O2wBadRow, "out of range"),
        (DxilBadCase::W2oBadCol, "out of range"),
        (DxilBadCase::TraceRayShortArgs, "traceRay requires 16 args"),
        (
            DxilBadCase::TraceRayBadHandle,
            "unresolved acceleration structure handle",
        ),
        (DxilBadCase::ReportHitShortArgs, "reportHit requires 4 args"),
        (
            DxilBadCase::CallShaderShortArgs,
            "callShader requires 3 args",
        ),
        (
            DxilBadCase::CallShaderUnresolvedPtr,
            "unresolved callable data pointer",
        ),
    ] {
        let (entry_name, bad_dxbc) = build_dxil_dxr_negative_case(case);
        let err = compile_dxil_library_entry_to_spirv(
            &bad_dxbc,
            entry_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect_err(&format!("expected error containing `{expected}`"));
        assert!(
            err.to_string().contains(expected),
            "unexpected error for case: {err} (expected `{expected}`)"
        );
    }
}

#[test]
fn entry457_clip_discard_earlydepthstencil_sysvals_parity_and_guards() {
    // 1. PS 6.6 with [earlydepthstencil], clip(x), clip(vec4), discard, SV_IsFrontFace, SV_SampleIndex, SV_PrimitiveID
    let ps_src = r#"
[earlydepthstencil]
float4 main(
    float4 pos : SV_Position,
    float4 uv : TEXCOORD0,
    bool isFront : SV_IsFrontFace,
    uint sampleIdx : SV_SampleIndex,
    uint primId : SV_PrimitiveID) : SV_Target0
{
    clip(uv.x - 0.1);
    clip(uv - float4(0.0, 0.0, 0.0, 0.0));
    if (sampleIdx > 8u && !isFront) {
        discard;
    }
    float side = isFront ? 1.0 : 0.25;
    return float4(side, (float)sampleIdx * 0.125, (float)primId * 0.01, 1.0);
}
"#;
    let (ps_spv, _ps_opt) = compile_validate_opt(ps_src, "main", "ps_6_6");
    let ps_insts = decode_spv_insts(&ps_spv.spirv.words);
    assert!(
        ps_insts.iter().any(|(op, ops)| *op == OP_EXECUTION_MODE
            && ops.get(1) == Some(&EXEC_MODE_EARLY_FRAGMENT_TESTS)),
        "ps_6_6 missing EarlyFragmentTests execution mode"
    );
    assert!(
        has_op(&ps_insts, OP_KILL),
        "ps_6_6 missing OpKill for clip/discard"
    );
    assert!(
        ps_insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_SAMPLE_RATE_SHADING)),
        "ps_6_6 with SV_SampleIndex missing SampleRateShading capability"
    );
    let has_builtin = |insts: &[(u16, Vec<u32>)], bi: u32| -> bool {
        insts.iter().any(|(op, ops)| {
            *op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) && ops.get(2) == Some(&bi)
        })
    };
    assert!(
        has_builtin(&ps_insts, BUILTIN_FRONT_FACING),
        "ps_6_6 missing FrontFacing"
    );
    assert!(
        has_builtin(&ps_insts, BUILTIN_SAMPLE_ID),
        "ps_6_6 missing SampleId"
    );
    assert!(
        has_builtin(&ps_insts, BUILTIN_PRIMITIVE_ID),
        "ps_6_6 missing PrimitiveId"
    );
    let prim_var = ps_insts
        .iter()
        .find_map(|(op, ops)| {
            if *op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_PRIMITIVE_ID)
            {
                Some(ops[0])
            } else {
                None
            }
        })
        .expect("ps_6_6 PrimitiveId var");
    assert!(
        ps_insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.first() == Some(&prim_var)
            && ops.get(1) == Some(&DEC_FLAT)),
        "ps_6_6 SV_PrimitiveID must be Flat decorated"
    );

    // 2. GS 5.0 with SV_PrimitiveID input and output
    let gs_src = r#"
struct GSIn {
    float4 pos : SV_Position;
};
struct GSOut {
    float4 pos : SV_Position;
    uint primId : SV_PrimitiveID;
};
[maxvertexcount(3)]
void main(triangle GSIn input[3], uint inPid : SV_PrimitiveID, inout TriangleStream<GSOut> stream) {
    for (int i = 0; i < 3; i++) {
        GSOut o;
        o.pos = input[i].pos;
        o.primId = inPid + (uint)i;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;
    let (gs_spv, _gs_opt) = compile_validate_opt(gs_src, "main", "gs_5_0");
    let gs_insts = decode_spv_insts(&gs_spv.spirv.words);
    let gs_var_sc: BTreeMap<u32, u32> = gs_insts
        .iter()
        .filter_map(|(op, ops)| {
            if *op == OP_VARIABLE && ops.len() >= 3 {
                Some((ops[1], ops[2]))
            } else {
                None
            }
        })
        .collect();
    let gs_pid_scs: BTreeSet<u32> = gs_insts
        .iter()
        .filter_map(|(op, ops)| {
            if *op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_PRIMITIVE_ID)
            {
                gs_var_sc.get(&ops[0]).copied()
            } else {
                None
            }
        })
        .collect();
    assert!(
        gs_pid_scs.contains(&SC_INPUT),
        "gs_5_0 missing Input BuiltIn PrimitiveId"
    );
    assert!(
        gs_pid_scs.contains(&SC_OUTPUT),
        "gs_5_0 missing Output BuiltIn PrimitiveId"
    );

    // 3. MS 6.5 with per-primitive SV_PrimitiveID output
    let ms_src = r#"
struct VertOut {
    float4 pos : SV_Position;
};
struct PrimOut {
    uint primId : SV_PrimitiveID;
    bool cull : SV_CullPrimitive;
};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    uint3 gtid : SV_GroupThreadID,
    out vertices VertOut verts[3],
    out indices uint3 tris[1],
    out primitives PrimOut prims[1])
{
    SetMeshOutputCounts(3, 1);
    verts[0].pos = float4(0.0, 0.0, 0.0, 1.0);
    verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
    verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
    prims[0].primId = gtid.x + 7u;
    prims[0].cull = false;
}
"#;
    let (ms_spv, _ms_opt) = compile_validate_opt(ms_src, "main", "ms_6_5");
    let ms_insts = decode_spv_insts(&ms_spv.spirv.words);
    let ms_pid_var = ms_insts
        .iter()
        .find_map(|(op, ops)| {
            if *op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_PRIMITIVE_ID)
            {
                Some(ops[0])
            } else {
                None
            }
        })
        .expect("ms_6_5 missing Output BuiltIn PrimitiveId");
    assert!(
        ms_insts.iter().any(|(op, ops)| {
            *op == OP_DECORATE
                && ops.first() == Some(&ms_pid_var)
                && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)
        }),
        "ms_6_5 SV_PrimitiveID must carry PerPrimitiveEXT decoration"
    );

    // 4. Negative stage guards
    let neg_cases = [
        (
            "cs_6_6",
            r#"
RWStructuredBuffer<uint> Out : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    discard;
    Out[tid.x] = 1u;
}
"#,
            "X3020",
        ),
        (
            "cs_6_6",
            r#"
RWStructuredBuffer<uint> Out : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    clip((float)tid.x - 1.0);
    Out[tid.x] = 1u;
}
"#,
            "X3020",
        ),
        (
            "ms_6_5",
            r#"
struct V { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices V verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    discard;
    verts[0].pos = float4(0,0,0,1);
    verts[1].pos = float4(1,0,0,1);
    verts[2].pos = float4(0,1,0,1);
    tris[0] = uint3(0,1,2);
}
"#,
            "X3020",
        ),
        (
            "ms_6_5",
            r#"
struct V { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices V verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    clip(-1.0);
    verts[0].pos = float4(0,0,0,1);
    verts[1].pos = float4(1,0,0,1);
    verts[2].pos = float4(0,1,0,1);
    tris[0] = uint3(0,1,2);
}
"#,
            "X3020",
        ),
        (
            "ps_6_6",
            r#"
struct PSOut { float4 c : SV_Target0; float d : SV_Depth; };
[earlydepthstencil]
PSOut main(float4 pos : SV_Position) {
    PSOut o; o.c = float4(1,1,1,1); o.d = 0.5; return o;
}
"#,
            "X3692",
        ),
    ];
    for (target, src, code) in neg_cases {
        let opts = HlslCompileOptions {
            source_name: "neg457.hlsl",
            entry_point: "main",
            target,
            defines: &[],
            flags: 0,
        };
        let err =
            compile_hlsl_to_spirv(src, &opts).expect_err(&format!("expected {code} for {target}"));
        assert!(
            err.to_string().contains(code),
            "unexpected error for {target}: {err} (expected {code})"
        );
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn fuzz_snippet(rng: &mut Rng, stage: &str) -> String {
    let lanes = [1u8, 2, 3, 4][rng.pick(4)];
    let (ft, ut, it, uexpr, iexpr, fexpr_a, fexpr_b, fexpr_c, z_f, z_u) = match lanes {
        1 => (
            "float", "uint", "int", "uA.x", "iA.x", "fA.x", "fB.x", "fC.x", "0.0", "0u",
        ),
        2 => (
            "float2",
            "uint2",
            "int2",
            "uA.xy",
            "iA.xy",
            "fA.xy",
            "fB.xy",
            "fC.xy",
            "float2(0.0, 0.0)",
            "uint2(0u, 0u)",
        ),
        3 => (
            "float3",
            "uint3",
            "int3",
            "uA.xyz",
            "iA.xyz",
            "fA.xyz",
            "fB.xyz",
            "fC.xyz",
            "float3(0.0, 0.0, 0.0)",
            "uint3(0u, 0u, 0u)",
        ),
        _ => (
            "float4",
            "uint4",
            "int4",
            "uA",
            "iA",
            "fA",
            "fB",
            "fC",
            "float4(0.0, 0.0, 0.0, 0.0)",
            "uint4(0u, 0u, 0u, 0u)",
        ),
    };
    let lane_acc_u = match lanes {
        1 => "ru",
        2 => "ru.x ^ ru.y",
        3 => "ru.x ^ ru.y ^ ru.z",
        _ => "ru.x ^ ru.y ^ ru.z ^ ru.w",
    };
    let lane_acc_i = match lanes {
        1 => "ri",
        2 => "ri.x + ri.y",
        3 => "ri.x + ri.y + ri.z",
        _ => "ri.x + ri.y + ri.z + ri.w",
    };
    let lane_acc_f = match lanes {
        1 => "rf",
        2 => "rf.x + rf.y",
        3 => "rf.x + rf.y + rf.z",
        _ => "rf.x + rf.y + rf.z + rf.w",
    };
    let mut lines = String::new();
    let num_ops = 2 + rng.pick(3);
    for _ in 0..num_ops {
        let kind = rng.pick(19);
        match kind {
            0 => lines.push_str(&format!("    {{ {ut} ru = firstbithigh({uexpr}); accU ^= {lane_acc_u}; }}\n")),
            1 => lines.push_str(&format!("    {{ {ut} ru = firstbithigh({iexpr}); accU ^= {lane_acc_u}; }}\n")),
            2 => lines.push_str(&format!("    {{ {ut} ru = firstbitlow({uexpr}); accU ^= {lane_acc_u}; }}\n")),
            3 => lines.push_str(&format!("    {{ {ut} ru = countbits({uexpr}); accU ^= {lane_acc_u}; }}\n")),
            4 => lines.push_str(&format!("    {{ {ut} ru = reversebits({uexpr}); accU ^= {lane_acc_u}; }}\n")),
            5 => {
                let w = 1 + rng.pick(16);
                let o = rng.pick(24);
                lines.push_str(&format!(
                    "    {{ {ut} ru = bfi({w}u, {o}u, {uexpr}, {uexpr} ^ {z_u}); accU ^= {lane_acc_u}; }}\n"
                ));
            }
            6 => {
                let w = 1 + rng.pick(16);
                let o = rng.pick(24);
                lines.push_str(&format!(
                    "    {{ {it} ri = ibfe({w}u, {o}u, {iexpr}); accI += {lane_acc_i}; }}\n"
                ));
            }
            7 => {
                let w = 1 + rng.pick(16);
                let o = rng.pick(24);
                lines.push_str(&format!(
                    "    {{ {ut} ru = ubfe({w}u, {o}u, {uexpr}); accU ^= {lane_acc_u}; }}\n"
                ));
            }
            8 => lines.push_str(&format!(
                "    {{ {ft} rf = mad({fexpr_a}, {fexpr_b}, {fexpr_c}); accF += {lane_acc_f}; }}\n"
            )),
            9 => lines.push_str(&format!(
                "    {{ {it} ri = mad({iexpr}, {iexpr}, 3); accI += {lane_acc_i}; }}\n"
            )),
            10 => lines.push_str(&format!(
                "    {{ {ft} rf = fma({fexpr_a}, {fexpr_b}, {fexpr_c}); accF += {lane_acc_f}; }}\n"
            )),
            11 => lines.push_str(&format!(
                "    {{ {ft} rf = rcp({fexpr_a} + 1.0); accF += {lane_acc_f}; }}\n"
            )),
            12 => lines.push_str(&format!(
                "    {{ {ft} rs = {z_f}; {ft} rc = {z_f}; sincos({fexpr_a}, rs, rc); {ft} rf = rs + rc; accF += {lane_acc_f}; }}\n"
            )),
            13 => lines.push_str(&format!(
                "    {{ {ft} ip = {z_f}; {ft} rf = modf({fexpr_a}, ip) + ip; accF += {lane_acc_f}; }}\n"
            )),
            14 => lines.push_str(&format!(
                "    {{ {ft} ex = {z_f}; {ft} rf = frexp({fexpr_a} + 1.0, ex) + ex; accF += {lane_acc_f}; }}\n"
            )),
            15 => lines.push_str(&format!(
                "    {{ {ft} rf = ldexp({fexpr_a} + 0.5, {fexpr_b}); accF += {lane_acc_f}; }}\n"
            )),
            16 => lines.push_str(&format!(
                "    {{ {ut} ru = f32tof16({fexpr_a}); {ft} rf = f16tof32(ru); accF += {lane_acc_f}; accU ^= {lane_acc_u}; }}\n"
            )),
            17 => lines.push_str(&format!(
                "    {{ {ft} rf = asfloat({uexpr}); {ut} ru = asuint(rf); accF += {lane_acc_f}; accU ^= {lane_acc_u}; }}\n"
            )),
            _ => lines.push_str(&format!(
                "    {{ {it} ri = asint({fexpr_a}); accI += {lane_acc_i}; }}\n"
            )),
        }
    }
    if stage == "ps_6_6" && (rng.next() & 3) == 0 {
        if (rng.next() & 1) == 0 {
            lines.push_str(&format!("    clip({fexpr_a});\n"));
        } else {
            lines.push_str("    if (accU > 100000u) { discard; }\n");
        }
    }
    if (rng.next() & 1) == 0 {
        format!("    if (uA.x > uB.x) {{\n{lines}    }}\n")
    } else {
        lines
    }
}

#[test]
fn entry457_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut rng = Rng(0x0457_2640_F022_CAFE);
    let mut total = 0usize;
    for stage in stages {
        for case_idx in 0..528usize {
            let expr_lines = fuzz_snippet(&mut rng, stage);
            let (entry, src) = build_stage_body(stage, &expr_lines);
            let opts = HlslCompileOptions {
                source_name: "fuzz457.hlsl",
                entry_point: entry,
                target: stage,
                defines: &[],
                flags: 0,
            };
            let compiled = compile_hlsl_to_spirv(&src, &opts).unwrap_or_else(|e| {
                panic!("fuzz457 {stage} case {case_idx} compile failed: {e}\n{src}")
            });
            validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
                panic!("fuzz457 {stage} case {case_idx} pre-opt invalid: {e}\n{src}")
            });
            let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
                .unwrap_or_else(|e| panic!("fuzz457 {stage} case {case_idx} opt1 failed: {e:?}"));
            validate_spirv(&opt1).unwrap_or_else(|e| {
                panic!("fuzz457 {stage} case {case_idx} post-opt invalid: {e}\n{src}")
            });
            let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
                .unwrap_or_else(|e| panic!("fuzz457 {stage} case {case_idx} opt2 failed: {e:?}"));
            validate_spirv(&opt2).unwrap_or_else(|e| {
                panic!("fuzz457 {stage} case {case_idx} double-opt invalid: {e}\n{src}")
            });
            assert_eq!(
                opt1, opt2,
                "fuzz457 {stage} case {case_idx} spv_opt not idempotent"
            );
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
