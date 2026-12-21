//! Entry #461 integration tests:
//! 1. `NonUniformResourceIndex(...)`, `ResourceDescriptorHeap[...]`, `SamplerDescriptorHeap[...]`,
//!    and declared descriptor arrays in pure HLSL `ms_6_5`, `as_6_5`, and `lib_6_5` (`dx12u_spirv.rs`),
//!    closing Entry #458's finding with `OpDecorate NonUniform` and required
//!    `SPV_EXT_descriptor_indexing` / `ShaderNonUniform` / `*ArrayNonUniformIndexing` capabilities.
//! 2. HLSL `GetDimensions` and typed `Load`/`Store` parity across `sm5_spirv.rs` and `dx12u_spirv.rs`:
//!    `StructuredBuffer` / `RWStructuredBuffer` / `ByteAddressBuffer` / `RWByteAddressBuffer`
//!    `GetDimensions`, plus `RWTexture1D` / `RWTexture2D` / `RWTexture3D` / `RWTexture2DArray`
//!    `GetDimensions` and typed `Load`/`Store` across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and
//!    `lib_6_5`.
//! 3. Binary DXIL `ms_6_5` / `as_6_5` mesh pipeline + `spv_opt` soundness audit:
//!    `setMeshOutputCounts`, `dispatchMesh` (derived payload pointer unwrapping to root
//!    `OpVariable`), `storeVertexOutput` / `storePrimitiveOutput` (multi-row `rows = 2`),
//!    `emitIndices`, `PerPrimitiveEXT`, and `SV_CullPrimitive` via DXIL semantic kind `30`
//!    (`sys_val_kind = 25`), asserting `spv_opt` preserves all mesh outputs and decorations.
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`
//!    (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::BTreeSet;

use al_shader::dxbc::{build_dxbc_container, parse_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{lower_dxil_container_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;

// SPIR-V 1.5 opcodes
const OP_EXTENSION: u16 = 10;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_DECORATE: u16 = 71;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// SPIR-V capabilities, decorations, storage classes, builtins
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5311;
const CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5312;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const DEC_NON_UNIFORM: u32 = 5300;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

// DXIL opcodes
const DXOP_SET_MESH_OUTPUT_COUNTS: u32 = 168;
const DXOP_EMIT_INDICES: u32 = 169;
const DXOP_STORE_VERTEX_OUTPUT: u32 = 171;
const DXOP_STORE_PRIMITIVE_OUTPUT: u32 = 172;
const DXOP_DISPATCH_MESH: u32 = 173;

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
const MODULE_CODE_GLOBALVAR: u32 = 7;
const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const VST_CODE_ENTRY: u32 = 1;

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).into_iter().any(|(op, _)| op == target)
}

fn count_op(words: &[u32], target: u16) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|(op, _)| *op == target)
        .count()
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_ext(words: &[u32], name: &str) -> bool {
    let mut expected = Vec::new();
    let bytes = name.as_bytes();
    let mut i = 0;
    while i <= bytes.len() {
        let mut w = 0u32;
        for b in 0..4 {
            if i + b < bytes.len() {
                w |= u32::from(bytes[i + b]) << (b * 8);
            }
        }
        expected.push(w);
        i += 4;
    }
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_EXTENSION && ops == expected.as_slice())
}

fn count_non_uniform_decs(words: &[u32]) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|(op, ops)| *op == OP_DECORATE && ops.len() >= 2 && ops[1] == DEC_NON_UNIFORM)
        .count()
}

fn compile_and_check_opt(
    source: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (CompiledHlslSpirv, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("[{label}] compile failed ({target}/{entry}): {e}\n{source}"));

    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed: {e:?}\n{source}"));

    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e:?}\n{source}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("[{label}] post-opt1 validate_spirv failed: {e:?}\n{source}"));

    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e:?}\n{source}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent\n{source}");

    (compiled, opt1)
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn check_dxil_opt_roundtrip(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt invalid: {e:?}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt1 invalid: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e:?}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    opt1
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, lo: usize, hi_excl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }
}

#[test]
fn entry461_dx12u_nonuniform_descriptor_heaps_and_arrays_ms_as_lib() {
    // 1. Mesh shader (`ms_6_5`): ResourceDescriptorHeap + SamplerDescriptorHeap + local handle
    //    + inline cast + declared descriptor arrays with NonUniformResourceIndex.
    let ms_src = r#"
Texture2D<float4> gTexArr[8] : register(t0);
SamplerState gSmpArr[4] : register(s0);
RWTexture2D<float4> gRwArr[4] : register(u0);
StructuredBuffer<float4> gSbArr[4] : register(t16);
RWStructuredBuffer<float4> gRwsbArr[4] : register(u8);
ByteAddressBuffer gBabArr[4] : register(t24);
Buffer<float4> gTbufArr[4] : register(t32);
RWBuffer<float4> gRwtbufArr[4] : register(u16);

struct Vert {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

struct Prim {
    uint pid : SV_PrimitiveID;
    bool cull : SV_CullPrimitive;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(uint tid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1], out primitives Prim prims[1]) {
    SetMeshOutputCounts(3, 1);
    uint idx = tid + 1u;
    uint sidx = tid & 3u;
    uint nu = NonUniformResourceIndex(idx);

    Texture2D<float4> hTex = ResourceDescriptorHeap[NonUniformResourceIndex(idx)];
    SamplerState hSmp = SamplerDescriptorHeap[NonUniformResourceIndex(sidx)];
    float4 c0 = hTex.SampleLevel(hSmp, float2(0.25, 0.5), 0.0);
    float4 c1 = ((Texture2D<float4>)ResourceDescriptorHeap[NonUniformResourceIndex(idx + 2u)]).SampleLevel(
        SamplerDescriptorHeap[NonUniformResourceIndex(sidx + 1u)], float2(0.5, 0.25), 0.0);
    float4 c2 = gTexArr[NonUniformResourceIndex(idx & 7u)].GatherRed(gSmpArr[NonUniformResourceIndex(sidx)], float2(0.5, 0.5));
    float4 c3 = gTexArr[nu].Load(int3(0, 0, 0));

    uint rwW, rwH;
    gRwArr[NonUniformResourceIndex(sidx)].GetDimensions(rwW, rwH);
    gRwArr[NonUniformResourceIndex(sidx)][int2(0, 0)] = c0 + c1;
    float4 rwv = gRwArr[NonUniformResourceIndex(sidx)].Load(int2(0, 0));

    uint sbN, sbS;
    gSbArr[NonUniformResourceIndex(sidx)].GetDimensions(sbN, sbS);
    float4 sbv = gSbArr[NonUniformResourceIndex(sidx)][0];
    gRwsbArr[NonUniformResourceIndex(sidx)][0] = sbv + c2;

    uint babBytes;
    gBabArr[NonUniformResourceIndex(sidx)].GetDimensions(babBytes);
    uint bword = gBabArr[NonUniformResourceIndex(sidx)].Load(0u);

    float4 tbv = gTbufArr[NonUniformResourceIndex(sidx)].Load(0);
    gRwtbufArr[NonUniformResourceIndex(sidx)][0] = tbv;

    RWStructuredBuffer<float4> hRwsb = ResourceDescriptorHeap[NonUniformResourceIndex(idx)];
    hRwsb[0] = rwv + c3 + float4((float)rwW, (float)sbN, (float)babBytes, (float)bword);

    verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
    verts[0].col = c0 + c1;
    verts[1].pos = float4(3.0, -1.0, 0.0, 1.0);
    verts[1].col = c2 + c3;
    verts[2].pos = float4(-1.0, 3.0, 0.0, 1.0);
    verts[2].col = tbv;
    tris[0] = uint3(0, 1, 2);
    prims[0].pid = tid;
    prims[0].cull = false;
}
"#;
    let (ms, ms_opt) = compile_and_check_opt(ms_src, "main", "ms_6_5", "e461_ms_nonuniform");
    for words in [&ms.spirv.words, &ms_opt] {
        assert!(has_ext(words, "SPV_EXT_descriptor_indexing"));
        assert!(has_cap(words, CAP_SHADER_NON_UNIFORM));
        assert!(has_cap(words, CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(has_cap(words, CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
        assert!(has_cap(words, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
        assert!(has_cap(words, CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING));
        assert!(has_cap(words, CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
        assert!(has_cap(words, CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING));
        assert!(has_cap(
            words,
            CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        ));
        assert!(has_cap(
            words,
            CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        ));
        assert!(has_cap(
            words,
            CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        ));
        assert!(
            count_non_uniform_decs(words) >= 12,
            "expected >= 12 NonUniform decorations in ms_6_5, got {}",
            count_non_uniform_decs(words)
        );
        assert!(has_op(words, OP_SAMPLED_IMAGE));
        assert!(has_op(words, OP_IMAGE_GATHER));
        assert!(has_op(words, OP_SET_MESH_OUTPUTS_EXT));
    }

    // 2. Amplification shader (`as_6_5`): bindless ResourceDescriptorHeap + SamplerDescriptorHeap
    //    with NonUniformResourceIndex before DispatchMesh.
    let as_src = r#"
struct Payload {
    float4 data;
};
groupshared Payload sPayload;

[numthreads(4, 1, 1)]
void main(uint tid : SV_GroupIndex) {
    Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(tid)];
    SamplerState smp = SamplerDescriptorHeap[NonUniformResourceIndex(tid & 1u)];
    float4 c = tex.SampleLevel(smp, float2(0.5, 0.5), 0.0);
    RWByteAddressBuffer rw = ResourceDescriptorHeap[NonUniformResourceIndex(tid + 16u)];
    uint bytes;
    rw.GetDimensions(bytes);
    sPayload.data = c + float4((float)bytes, 0.0, 0.0, 1.0);
    DispatchMesh(1, 1, 1, sPayload);
}
"#;
    let (as_res, as_opt) = compile_and_check_opt(as_src, "main", "as_6_5", "e461_as_nonuniform");
    for words in [&as_res.spirv.words, &as_opt] {
        assert!(has_ext(words, "SPV_EXT_descriptor_indexing"));
        assert!(has_cap(words, CAP_SHADER_NON_UNIFORM));
        assert!(has_cap(words, CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(has_cap(words, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
        assert!(has_cap(
            words,
            CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        ));
        assert!(has_op(words, OP_EMIT_MESH_TASKS_EXT));
        assert!(count_non_uniform_decs(words) >= 4);
    }

    // 3. DXR Library (`lib_6_5`): RayGeneration, ClosestHit, and Miss with NonUniformResourceIndex
    let lib_src = r#"
RaytracingAccelerationStructure gTlas : register(t0);
RWTexture2D<float4> gOut : register(u0);

struct Payload {
    float4 color;
};

[shader("raygeneration")]
void RayGen() {
    uint2 d = DispatchRaysIndex().xy;
    uint idx = d.x & 127u;
    uint sidx = d.y & 15u;
    Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(idx)];
    SamplerState smp = SamplerDescriptorHeap[NonUniformResourceIndex(sidx)];
    float4 sampleCol = tex.SampleLevel(smp, float2(0.25, 0.5), 0.0);
    Payload p;
    p.color = sampleCol;
    RayDesc ray;
    ray.Origin = float3(0.0, 0.0, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.001;
    ray.TMax = 100.0;
    TraceRay(gTlas, 0u, 0xFFu, 0u, 1u, 0u, ray, p);
    gOut[d] = p.color;
}

[shader("closesthit")]
void ClosestHit(inout Payload p, in BuiltInTriangleIntersectionAttributes attr) {
    uint id = PrimitiveIndex();
    float4 c = ((Texture2D<float4>)ResourceDescriptorHeap[NonUniformResourceIndex(id)]).SampleLevel(
        SamplerDescriptorHeap[NonUniformResourceIndex(id & 15u)], attr.barycentrics, 0.0);
    p.color = c;
}

[shader("miss")]
void Miss(inout Payload p) {
    StructuredBuffer<float4> buf = ResourceDescriptorHeap[NonUniformResourceIndex(1u)];
    uint n, s;
    buf.GetDimensions(n, s);
    p.color = buf.Load(0u) + float4((float)n, (float)s, 0.0, 1.0);
}
"#;
    for ep in ["RayGen", "ClosestHit", "Miss"] {
        let (lib, lib_opt) =
            compile_and_check_opt(lib_src, ep, "lib_6_5", &format!("e461_lib_{ep}"));
        for words in [&lib.spirv.words, &lib_opt] {
            assert!(has_ext(words, "SPV_EXT_descriptor_indexing"));
            assert!(has_cap(words, CAP_SHADER_NON_UNIFORM));
            assert!(has_cap(words, CAP_RUNTIME_DESCRIPTOR_ARRAY));
            assert!(count_non_uniform_decs(words) >= if ep == "Miss" { 1 } else { 2 });
        }
    }

    // 4. Negative check: storing to read-only StructuredBuffer must fail with X3020.
    let ro_err_src = r#"
StructuredBuffer<float4> gRo : register(t0);
struct Vert { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices Vert verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    gRo[0] = float4(1.0, 2.0, 3.0, 4.0);
    verts[0].pos = float4(0, 0, 0, 1);
    verts[1].pos = float4(1, 0, 0, 1);
    verts[2].pos = float4(0, 1, 0, 1);
    tris[0] = uint3(0, 1, 2);
}
"#;
    let err = compile_hlsl_to_spirv(
        ro_err_src,
        &HlslCompileOptions {
            source_name: "e461_ro_store_err",
            entry_point: "main",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("storing to read-only StructuredBuffer must error");
    assert!(
        err.message.contains("X3020"),
        "expected X3020 for read-only store, got: {}",
        err.message
    );
}

#[test]
fn entry461_getdimensions_and_rwtex_load_store_parity_all_5_stages() {
    let decls = r#"
struct Item {
    float4 a;
    uint4 b;
};
StructuredBuffer<Item> gSb : register(t0);
RWStructuredBuffer<Item> gRwsb : register(u0);
ByteAddressBuffer gBab : register(t1);
RWByteAddressBuffer gRwbab : register(u1);
RWTexture1D<float4> gRw1d : register(u2);
RWTexture2D<float4> gRw2d : register(u3);
RWTexture3D<float4> gRw3d : register(u4);
RWTexture2DArray<float4> gRw2da : register(u5);
RWTexture2D<uint4> gRw2du : register(u6);

float4 run_all(uint i) {
    uint sbN, sbS, rwsbN, rwsbS;
    gSb.GetDimensions(sbN, sbS);
    gRwsb.GetDimensions(rwsbN, rwsbS);
    uint babBytes, rwbabBytes;
    gBab.GetDimensions(babBytes);
    gRwbab.GetDimensions(rwbabBytes);

    uint w1, w2, h2, w3, h3, d3, w2a, h2a, el2a;
    gRw1d.GetDimensions(w1);
    gRw2d.GetDimensions(w2, h2);
    gRw3d.GetDimensions(w3, h3, d3);
    gRw2da.GetDimensions(w2a, h2a, el2a);

    float4 v1 = gRw1d.Load((int)i);
    float4 v2 = gRw2d.Load(int2((int)i, 0));
    float4 v3 = gRw3d.Load(int3((int)i, 0, 0));
    float4 v2a = gRw2da.Load(int3((int)i, 0, 0));
    uint4 vu = gRw2du.Load(int2((int)i, 0));

    float4 sum = v1 + v2 + v3 + v2a + float4(vu);
    gRw1d[(int)i] = sum;
    gRw2d[int2((int)i, 0)] = sum;
    gRw3d[int3((int)i, 0, 0)] = sum;
    gRw2da[int3((int)i, 0, 0)] = sum;
    gRw2du[int2((int)i, 0)] = uint4(w1 + w2 + w3 + w2a, h2 + h3 + h2a, d3 + el2a, sbN + rwsbN + babBytes + rwbabBytes);

    float4 subRead = gRw1d[(int)i] + gRw2d[int2((int)i, 0)] + gRw3d[int3((int)i, 0, 0)] + gRw2da[int3((int)i, 0, 0)];
    gRwbab.Store(0u, sbS + rwsbS + babBytes + rwbabBytes);
    return subRead + float4((float)w1, (float)d3, (float)el2a, (float)babBytes);
}
"#;

    let cases: [(&str, &str, String); 5] = [
        (
            "cs_6_6",
            "main",
            format!("{decls}\n[numthreads(1,1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{ float4 r = run_all(tid.x); gRw2d[int2(0,0)] = r; }}"),
        ),
        (
            "ps_6_6",
            "main",
            format!("{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{ return run_all((uint)pos.x); }}"),
        ),
        (
            "ms_6_5",
            "main",
            format!(
                "{decls}\nstruct Vert {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid main(uint tid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1]) {{ SetMeshOutputCounts(3,1); float4 r = run_all(tid); verts[0].pos=float4(-1,-1,0,1); verts[0].col=r; verts[1].pos=float4(3,-1,0,1); verts[1].col=r; verts[2].pos=float4(-1,3,0,1); verts[2].col=r; tris[0]=uint3(0,1,2); }}"
            ),
        ),
        (
            "as_6_5",
            "main",
            format!(
                "{decls}\nstruct Payload {{ float4 v; }};\ngroupshared Payload sP;\n[numthreads(1,1,1)]\nvoid main(uint tid : SV_GroupIndex) {{ sP.v = run_all(tid); DispatchMesh(1,1,1,sP); }}"
            ),
        ),
        (
            "lib_6_5",
            "RayGen",
            format!(
                "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{ uint2 d = DispatchRaysIndex().xy; gRw2d[d] = run_all(d.x); }}"
            ),
        ),
    ];

    for (target, entry, src) in cases {
        let (res, opt) =
            compile_and_check_opt(&src, entry, target, &format!("e461_getdims_{target}"));
        for words in [&res.spirv.words, &opt] {
            assert!(
                count_op(words, OP_ARRAY_LENGTH) >= 4,
                "[{target}] expected >= 4 OpArrayLength for structured + byte-address GetDimensions"
            );
            assert!(
                has_op(words, OP_SHIFT_LEFT_LOGICAL),
                "[{target}] expected OpShiftLeftLogical (<< 2) for ByteAddressBuffer.GetDimensions byte size"
            );
            assert!(
                count_op(words, OP_IMAGE_QUERY_SIZE) >= 4,
                "[{target}] expected >= 4 OpImageQuerySize for RWTexture 1D/2D/3D/2DArray"
            );
            assert!(
                count_op(words, OP_IMAGE_READ) >= 5,
                "[{target}] expected >= 5 OpImageRead for RWTexture typed Load + subscript read"
            );
            assert!(
                count_op(words, OP_IMAGE_WRITE) >= 5,
                "[{target}] expected >= 5 OpImageWrite for RWTexture typed Store"
            );
        }
    }
}

#[test]
fn entry461_binary_dxil_mesh_as_pipeline_and_spv_opt_soundness() {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };

    // 1. Binary SM 6.5 DXIL Mesh Shader with:
    //    - multi-row vertex output (`rows = 2`, `start_row = 1`)
    //    - multi-row primitive output (`rows = 2`, colliding `start_row = 1` -> relocated + PerPrimitiveEXT)
    //    - SV_PrimitiveID (`semKind = 10` -> `sys_val_kind = 7`)
    //    - CullPrimitive via DXIL semantic kind `30` (`sys_val_kind = 25`) with custom semantic name
    //      (verifies `sys_val_kind == 25` fix!)
    //    - setMeshOutputCounts, emitIndices, storeVertexOutput, storePrimitiveOutput
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types: 0:void, 1:f32, 2:i32, 3:i1, 4:i8, 5:()->void,
    // 6:(i32,i32,i32)->void (setMeshOutputCounts)
    // 7:(i32,i32,i32,i32,i32)->void (emitIndices)
    // 8:(i32,i32,i32,i8,f32,i32)->void (storeVertexOutput/storePrimitiveOutput f32)
    // 9:(i32,i32,i32,i8,i1,i32)->void (storePrimitiveOutput i1)
    // 10:(i32,i32,i32,i8,i32,i32)->void (storePrimitiveOutput i32)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[11]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 1, 2]); // 8: store*Output.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 3, 2]); // 9: storePrimitiveOutput.i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 2, 2]); // 10: storePrimitiveOutput.i32
    w.end_subblock(4, tb);

    // Functions: 0=main, 1=setMeshOutputCounts, 2=emitIndices, 3=storeVertexOutput.f32,
    // 4=storePrimitiveOutput.f32, 5=storePrimitiveOutput.i1, 6=storePrimitiveOutput.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 4
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 5
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 6

    // Module constants (values 7..=24)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 9: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 10: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 11: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 12: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 13: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 14: 9 (F32/MS state tag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 15: 10 (PrimitiveID semKind)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(30)]); // 16: 30 (CullPrimitive semKind)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 17: 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 18: 16
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 19: col 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 20: true
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 21: 1.0f
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 22: 0.5f
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.setMeshOutputCounts"),
        (2, "dx.op.emitIndices"),
        (3, "dx.op.storeVertexOutput.f32"),
        (4, "dx.op.storePrimitiveOutput.f32"),
        (5, "dx.op.storePrimitiveOutput.i1"),
        (6, "dx.op.storePrimitiveOutput.i32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    // Metadata: METADATA_NODE operands are 1-based (0 = null); METADATA_NAMED_NODE operands are 0-based.
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ms"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 2: i32 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{!"ms", 6, 5}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);

    w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // 4: i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 6: i32 2
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 7: i32 3
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 8: i32 4
    w.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // 9: i32 9 (F32 / MS tag)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // 10: i32 10 (PrimitiveID semKind)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 11: i32 30 (CullPrimitive semKind)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 17]); // 12: i32 32
    w.write_unabbrev(4, METADATA_VALUE, &[2, 18]); // 13: i32 16
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 14: i32 5 (U32)
    w.write_unabbrev(4, METADATA_NODE, &[5]); // 15: !{i32 0}
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_Position"); // 16
    write_str_rec(&mut w, 4, METADATA_STRING, "TEXCOORD"); // 17
    write_str_rec(&mut w, 4, METADATA_STRING, "PRIMDATA"); // 18
    write_str_rec(&mut w, 4, METADATA_STRING, "CUSTOMCULL"); // 19 (non-standard name, relies on semKind=30!)
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_PrimitiveID"); // 20

    // Vertex outputs (11 fields, 1-based refs):
    // {id, name, compType, semKind, !{semIdx}, interp, rows, cols, startRow, startCol, kv}
    // sig 0: SV_Position (semKind=3, row=0, 1 row, 4 cols)
    w.write_unabbrev(4, METADATA_NODE, &[5, 17, 10, 8, 16, 6, 6, 9, 5, 5, 0]); // 21
                                                                               // sig 1: TEXCOORD (semKind=0, row=1, 2 rows -> locs 1,2, 4 cols)
    w.write_unabbrev(4, METADATA_NODE, &[6, 18, 10, 5, 16, 6, 7, 9, 6, 5, 0]); // 22
    w.write_unabbrev(4, METADATA_NODE, &[22, 23]); // 23: vert outputs

    // Prim outputs:
    // sig 0: PRIMDATA (semKind=0, row=1, 2 rows -> collides with vert 1,2 -> relocated to 3,4)
    w.write_unabbrev(4, METADATA_NODE, &[5, 19, 10, 5, 16, 6, 7, 9, 6, 5, 0]); // 24
                                                                               // sig 1: CUSTOMCULL (semKind=30 -> D3D_NAME_CULLPRIMITIVE=25!)
    w.write_unabbrev(4, METADATA_NODE, &[6, 20, 6, 12, 16, 6, 6, 6, 8, 5, 0]); // 25
                                                                               // sig 2: SV_PrimitiveID (semKind=10 -> D3D_NAME_PRIMITIVE_ID=7)
    w.write_unabbrev(4, METADATA_NODE, &[7, 21, 15, 11, 16, 6, 6, 6, 9, 5, 0]); // 26
    w.write_unabbrev(4, METADATA_NODE, &[25, 26, 27]); // 27: prim outputs

    w.write_unabbrev(4, METADATA_NODE, &[0, 24, 28]); // 28: sigs {null, outs, primOuts}
    w.write_unabbrev(4, METADATA_NODE, &[13, 6, 6]); // 29: numthreads (32,1,1)
    w.write_unabbrev(4, METADATA_NODE, &[30, 13, 14, 7, 5]); // 30: ms_state (maxV=32, maxP=16, topo=2 tri, payloadSize=0)
    w.write_unabbrev(4, METADATA_NODE, &[10, 31]); // 31: !{9, ms_state}
    w.write_unabbrev(4, METADATA_VALUE, &[5, 0]); // 32: fn main
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 33
    w.write_unabbrev(4, METADATA_NODE, &[33, 34, 29, 0, 32]); // 34: ep
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[34]);
    w.end_subblock(4, mdb);

    // Function body
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_SET_MESH_OUTPUT_COUNTS))],
    ); // 23
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_EMIT_INDICES))],
    ); // 24
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_VERTEX_OUTPUT))],
    ); // 25
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_PRIMITIVE_OUTPUT))],
    ); // 26
    w.end_subblock(4, fcb);

    let nv = 27usize;
    // setMeshOutputCounts(168, 3, 1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(nv, 1), rel(nv, 23), rel(nv, 10), rel(nv, 8)],
    );
    // emitIndices(169, 0, 0, 1, 2)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(nv, 2),
            rel(nv, 24),
            rel(nv, 7),
            rel(nv, 7),
            rel(nv, 8),
            rel(nv, 9),
        ],
    );
    // storeVertexOutput.f32(171, sig=0 (SV_Pos), row=0, col=0, 1.0, vtx=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(nv, 3),
            rel(nv, 25),
            rel(nv, 7),
            rel(nv, 7),
            rel(nv, 19),
            rel(nv, 21),
            rel(nv, 7),
        ],
    );
    // storeVertexOutput.f32(171, sig=1 (TEXCOORD), row=1 (second row!), col=0, 0.5, vtx=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(nv, 3),
            rel(nv, 25),
            rel(nv, 8),
            rel(nv, 8),
            rel(nv, 19),
            rel(nv, 22),
            rel(nv, 7),
        ],
    );
    // storePrimitiveOutput.f32(172, sig=0 (PRIMDATA), row=1 (second row!), col=0, 1.0, prim=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(nv, 4),
            rel(nv, 26),
            rel(nv, 7),
            rel(nv, 8),
            rel(nv, 19),
            rel(nv, 21),
            rel(nv, 7),
        ],
    );
    // storePrimitiveOutput.i1(172, sig=1 (CUSTOMCULL via semKind=30), row=0, col=0, true, prim=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(nv, 5),
            rel(nv, 26),
            rel(nv, 8),
            rel(nv, 7),
            rel(nv, 19),
            rel(nv, 20),
            rel(nv, 7),
        ],
    );
    // storePrimitiveOutput.i32(172, sig=2 (SV_PrimitiveID), row=0, col=0, 3, prim=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(nv, 6),
            rel(nv, 26),
            rel(nv, 9),
            rel(nv, 7),
            rel(nv, 19),
            rel(nv, 10),
            rel(nv, 7),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let ms_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Mesh, 6, 5, &w.finish());
    let ms_dxbc = build_dxbc_container(&[(b"DXIL", ms_chunk.as_slice())]);
    let ms_container = parse_dxbc_container(&ms_dxbc).expect("parse DXIL ms_6_5 container");
    let ms_spv = lower_dxil_container_to_spirv(&ms_container, "main", WaveTarget::Wave32, None)
        .expect("lower binary DXIL ms_6_5");
    let ms_opt = check_dxil_opt_roundtrip(&ms_spv.spirv.words, "e461_dxil_ms_6_5");

    for words in [&ms_spv.spirv.words, &ms_opt] {
        let insts = iter_spv(words);
        assert!(has_op(words, OP_SET_MESH_OUTPUTS_EXT));
        let cull_var = insts
            .iter()
            .find_map(|(op, ops)| {
                (*op == OP_DECORATE
                    && ops.get(1) == Some(&DEC_BUILTIN)
                    && ops.get(2) == Some(&BUILTIN_CULL_PRIMITIVE_EXT))
                .then(|| ops[0])
            })
            .expect("missing CullPrimitiveEXT for DXIL semKind=30");
        assert!(
            insts.iter().any(|(op, ops)| *op == OP_DECORATE
                && ops.first() == Some(&cull_var)
                && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)),
            "CullPrimitiveEXT must carry PerPrimitiveEXT"
        );
        let pid_var = insts
            .iter()
            .find_map(|(op, ops)| {
                (*op == OP_DECORATE
                    && ops.get(1) == Some(&DEC_BUILTIN)
                    && ops.get(2) == Some(&BUILTIN_PRIMITIVE_ID))
                .then(|| ops[0])
            })
            .expect("missing PrimitiveId builtin");
        assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.first() == Some(&pid_var)
            && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)));
        let locs: BTreeSet<u32> = insts
            .iter()
            .filter(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_LOCATION))
            .map(|(_, ops)| ops[2])
            .collect();
        // Vert rows: 1, 2; relocated prim rows: 3, 4
        for expected_loc in [1u32, 2, 3, 4] {
            assert!(
                locs.contains(&expected_loc),
                "missing mesh output location {expected_loc} in {locs:?}"
            );
        }
        // All 6 mesh output stores (pos, vert row 1, prim row 1, cull, primID, indices) must survive spv_opt!
        assert!(
            count_op(words, OP_STORE) >= 6,
            "expected >= 6 preserved mesh output stores, got {}",
            count_op(words, OP_STORE)
        );
    }

    // 2. Binary SM 6.5 DXIL Amplification Shader passing a DERIVED GEP pointer into dispatchMesh.
    //    Verifies OpEmitMeshTasksEXT receives the root TaskPayloadWorkgroupEXT OpVariable ID.
    let mut aw = BitcodeWriter::new();
    let bi = aw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    aw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    aw.end_subblock(2, bi);

    let mb = aw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    aw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types: 0:void, 1:f32, 2:i32, 3:Payload{i32,f32}, 4:Payload addrspace(3)*,
    // 5:()->void, 6:(i32,i32,i32,i32,Payload*)->void, 7:i32 addrspace(3)*
    let tb = aw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    aw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    aw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    aw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    write_str_rec(&mut aw, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    aw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 3
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 3]); // 4
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 4]); // 6
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 7
    aw.end_subblock(4, tb);

    aw.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 0, 0]); // 0: @payload
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 1: main
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: dispatchMesh

    let mcb = aw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 3: 0
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 4: 1
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 5: 2
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6: 5
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7: 6
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 8: 8
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 9: 10
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 10: 32
    aw.end_subblock(4, mcb);

    let st = aw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [(1u64, "main"), (2, "dx.op.dispatchMesh.struct.Payload")] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        aw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    aw.end_subblock(4, st);

    let mdb = aw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut aw, 4, METADATA_STRING, "as"); // 0
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // 1: 6
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 6]); // 2: 5
    aw.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3
    write_str_rec(&mut aw, 4, METADATA_NAME, "dx.shaderModel");
    aw.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 4]); // 4: 1
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // 5: 8
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 6: 10
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 7: 32
    aw.write_unabbrev(4, METADATA_NODE, &[8, 5, 5]); // 8: {32,1,1}
    aw.write_unabbrev(4, METADATA_NODE, &[9, 6]); // 9: as_state
    aw.write_unabbrev(4, METADATA_NODE, &[7, 10]); // 10
    aw.write_unabbrev(4, METADATA_VALUE, &[5, 1]); // 11: main
    write_str_rec(&mut aw, 4, METADATA_STRING, "main"); // 12
    aw.write_unabbrev(4, METADATA_NODE, &[12, 13, 0, 0, 11]); // 13
    write_str_rec(&mut aw, 4, METADATA_NAME, "dx.entryPoints");
    aw.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
    aw.end_subblock(4, mdb);

    let fb = aw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    aw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = aw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    aw.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DISPATCH_MESH))],
    ); // 11
    aw.end_subblock(4, fcb);

    // 12: gep @payload, 0, 0 (derived field pointer; elem_ty=3 is struct.Payload,
    // backward-referenced indices carry no extra type word in LLVM 3.7 bitcode)
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[0, 3, rel(12, 0), rel(12, 3), rel(12, 3)],
    );
    // store i32 2, %12
    aw.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(13, 12), rel(13, 5), 0, 0]);
    // dispatchMesh(173, 2, 1, 1, %12) -> must unwrap %12 to root OpVariable!
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(13, 2),
            rel(13, 11),
            rel(13, 5),
            rel(13, 4),
            rel(13, 4),
            rel(13, 12),
        ],
    );
    aw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    aw.end_subblock(4, fb);
    aw.end_subblock(2, mb);

    let as_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Amplification, 6, 5, &aw.finish());
    let as_dxbc = build_dxbc_container(&[(b"DXIL", as_chunk.as_slice())]);
    let as_container = parse_dxbc_container(&as_dxbc).expect("parse DXIL as_6_5 container");
    let as_spv = lower_dxil_container_to_spirv(&as_container, "main", WaveTarget::Wave32, None)
        .expect("lower binary DXIL as_6_5");
    let as_opt = check_dxil_opt_roundtrip(&as_spv.spirv.words, "e461_dxil_as_6_5");

    for words in [&as_spv.spirv.words, &as_opt] {
        let insts = iter_spv(words);
        let root_vars: BTreeSet<u32> = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_VARIABLE && ops.get(2) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT)
            })
            .map(|(_, ops)| ops[1])
            .collect();
        let emit_payload = insts
            .iter()
            .find_map(|(op, ops)| (*op == OP_EMIT_MESH_TASKS_EXT).then(|| ops.get(3).copied()))
            .flatten()
            .expect("OpEmitMeshTasksEXT must carry TaskPayloadWorkgroupEXT operand");
        assert!(
            root_vars.contains(&emit_payload),
            "OpEmitMeshTasksEXT payload %{emit_payload} must be root OpVariable in {root_vars:?}"
        );
        assert!(
            count_op(words, OP_LOAD) + count_op(words, OP_STORE) >= 1,
            "payload store must survive spv_opt"
        );
    }
}

#[test]
fn entry461_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut total = 0usize;

    for (si, target) in stages.iter().enumerate() {
        let mut rng =
            Rng(0x4610_CAFE_0001_0000u64 ^ (si as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for case in 0..528usize {
            let nu_mode = rng.range(0, 4);
            let rw_dim = rng.range(0, 4);
            let use_bab_gd = (rng.next_u64() & 1) != 0;
            let use_sb_gd = (rng.next_u64() & 1) != 0;
            let use_arr = (rng.next_u64() & 1) != 0;
            let use_tex_elem = match rng.range(0, 3) {
                0 => "float4",
                1 => "uint4",
                _ => "float",
            };
            let stride_extra = match rng.range(0, 3) {
                0 => "",
                1 => "float4 b;",
                _ => "uint4 b; float2 c;",
            };

            let (rw_decl, rw_gd, rw_load, rw_store) = match rw_dim {
                0 => (
                    format!("RWTexture1D<{use_tex_elem}> gRw : register(u2);"),
                    "uint rwW; gRw.GetDimensions(rwW); uint rwSum = rwW;",
                    "gRw.Load((int)idx)",
                    "gRw[(int)idx] = val;",
                ),
                1 => (
                    format!("RWTexture2D<{use_tex_elem}> gRw : register(u2);"),
                    "uint rwW, rwH; gRw.GetDimensions(rwW, rwH); uint rwSum = rwW + rwH;",
                    "gRw.Load(int2((int)idx, 0))",
                    "gRw[int2((int)idx, 0)] = val;",
                ),
                2 => (
                    format!("RWTexture3D<{use_tex_elem}> gRw : register(u2);"),
                    "uint rwW, rwH, rwD; gRw.GetDimensions(rwW, rwH, rwD); uint rwSum = rwW + rwH + rwD;",
                    "gRw.Load(int3((int)idx, 0, 0))",
                    "gRw[int3((int)idx, 0, 0)] = val;",
                ),
                _ => (
                    format!("RWTexture2DArray<{use_tex_elem}> gRw : register(u2);"),
                    "uint rwW, rwH, rwA; gRw.GetDimensions(rwW, rwH, rwA); uint rwSum = rwW + rwH + rwA;",
                    "gRw.Load(int3((int)idx, 0, 0))",
                    "gRw[int3((int)idx, 0, 0)] = val;",
                ),
            };

            let bab_stmt = if use_bab_gd {
                "uint babLen; gBab.GetDimensions(babLen); uint rwbabLen; gRwbab.GetDimensions(rwbabLen); rwSum += babLen + rwbabLen;"
            } else {
                "uint b0 = gBab.Load(0u); gRwbab.Store(0u, b0 + rwSum);"
            };

            let sb_stmt = if use_sb_gd {
                "uint sbN, sbS; gSb.GetDimensions(sbN, sbS); rwSum += sbN + sbS;"
            } else {
                "uint sbN = 1u; rwSum += sbN;"
            };

            let sample_stmt = match (*target, nu_mode, use_arr) {
                ("ms_6_5" | "as_6_5" | "lib_6_5", 0, _) => {
                    "Texture2D<float4> tx = ResourceDescriptorHeap[NonUniformResourceIndex(idx)]; SamplerState sm = SamplerDescriptorHeap[NonUniformResourceIndex(idx & 3u)]; float4 sc = tx.SampleLevel(sm, float2(0.5, 0.5), 0.0);"
                }
                ("ms_6_5" | "as_6_5" | "lib_6_5", 1, true) => {
                    "float4 sc = gTexArr[NonUniformResourceIndex(idx & 3u)].SampleLevel(gSmpArr[NonUniformResourceIndex(idx & 1u)], float2(0.25, 0.75), 0.0);"
                }
                ("ms_6_5" | "as_6_5" | "lib_6_5", 2, _) => {
                    "float4 sc = ((Texture2D<float4>)ResourceDescriptorHeap[NonUniformResourceIndex(idx)]).SampleLevel(SamplerDescriptorHeap[NonUniformResourceIndex(idx & 1u)], float2(0.25, 0.25), 0.0);"
                }
                (_, _, true) => {
                    "float4 sc = gTexArr[NonUniformResourceIndex(idx & 3u)].SampleLevel(gSmpArr[0], float2(0.5, 0.5), 0.0);"
                }
                _ => {
                    "Texture2D<float4> tx = ResourceDescriptorHeap[NonUniformResourceIndex(idx)]; SamplerState sm = SamplerDescriptorHeap[NonUniformResourceIndex(idx & 3u)]; float4 sc = tx.SampleLevel(sm, float2(0.5, 0.5), 0.0);"
                }
            };

            let cast_val = match use_tex_elem {
                "uint4" => "uint4(rwSum, idx, rwSum ^ idx, 1u)",
                "float" => "(float)rwSum + sc.x",
                _ => "sc + float4((float)rwSum, (float)idx, 0.0, 1.0)",
            };

            let hdr = format!(
                r#"
struct S {{ float4 a; {stride_extra} }};
Texture2D<float4> gTexArr[4] : register(t0);
SamplerState gSmpArr[2] : register(s0);
StructuredBuffer<S> gSb : register(t8);
ByteAddressBuffer gBab : register(t9);
RWByteAddressBuffer gRwbab : register(u1);
{rw_decl}
float4 fbody(uint idx) {{
    {rw_gd}
    {bab_stmt}
    {sb_stmt}
    {sample_stmt}
    {use_tex_elem} prev = {rw_load};
    {use_tex_elem} val = ({cast_val}) + prev;
    {rw_store}
    return sc + float4((float)rwSum, 0.0, 0.0, 1.0);
}}
"#
            );

            let (entry, src) = match *target {
                "cs_6_6" => (
                    "main",
                    format!("{hdr}\n[numthreads(1,1,1)]\nvoid main(uint3 t : SV_DispatchThreadID) {{ float4 r = fbody(t.x); gRwbab.Store(0u, (uint)r.x); }}"),
                ),
                "ps_6_6" => (
                    "main",
                    format!("{hdr}\nfloat4 main(float4 p : SV_Position) : SV_Target0 {{ return fbody((uint)p.x); }}"),
                ),
                "ms_6_5" => (
                    "main",
                    format!(
                        "{hdr}\nstruct V {{ float4 p : SV_Position; float4 c : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid main(uint tid : SV_GroupIndex, out vertices V v[3], out indices uint3 tri[1]) {{ SetMeshOutputCounts(3,1); float4 r = fbody(tid); v[0].p=float4(-1,-1,0,1); v[0].c=r; v[1].p=float4(3,-1,0,1); v[1].c=r; v[2].p=float4(-1,3,0,1); v[2].c=r; tri[0]=uint3(0,1,2); }}"
                    ),
                ),
                "as_6_5" => (
                    "main",
                    format!(
                        "{hdr}\nstruct P {{ float4 c; }};\ngroupshared P sp;\n[numthreads(1,1,1)]\nvoid main(uint tid : SV_GroupIndex) {{ sp.c = fbody(tid); DispatchMesh(1,1,1,sp); }}"
                    ),
                ),
                _ => (
                    "RayGen",
                    format!(
                        "{hdr}\n[shader(\"raygeneration\")]\nvoid RayGen() {{ uint2 d = DispatchRaysIndex().xy; float4 r = fbody(d.x); gRwbab.Store(0u, (uint)r.x); }}"
                    ),
                ),
            };

            let label = format!("e461_fuzz_{target}_{case}");
            let _ = compile_and_check_opt(&src, entry, target, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
