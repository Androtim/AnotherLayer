use std::collections::{BTreeMap, BTreeSet};

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::hlsl::{compile_hlsl_to_dxbc, HlslCompileOptions};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const OP_CAPABILITY: u16 = 17;
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_I_ADD: u16 = 128;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;

const CAP_SHADER: u32 = 1;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 28;
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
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

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_NON_UNIFORM: u32 = 5300;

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

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_op(words: &[u32], target_op: u16) -> bool {
    iter_spv(words).into_iter().any(|(op, _)| op == target_op)
}

fn has_non_uniform_decoration(words: &[u32]) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_DECORATE && ops.len() >= 2 && ops[1] == DEC_NON_UNIFORM)
}

fn check_no_binding_collisions(words: &[u32]) {
    let mut sets = BTreeMap::<u32, u32>::new();
    let mut bindings = BTreeMap::<u32, u32>::new();
    for (op, ops) in iter_spv(words) {
        if op == OP_DECORATE && ops.len() >= 3 {
            if ops[1] == DEC_DESCRIPTOR_SET {
                sets.insert(ops[0], ops[2]);
            } else if ops[1] == DEC_BINDING {
                bindings.insert(ops[0], ops[2]);
            }
        }
    }
    let mut seen = BTreeSet::new();
    for (id, b) in bindings {
        let s = sets.get(&id).copied().unwrap_or(0);
        assert!(
            seen.insert((s, b)),
            "duplicate SPIR-V descriptor (set={s}, binding={b}) on %{id}"
        );
    }
}

fn find_coord_vec_len(words: &[u32], target_op: u16) -> Option<u32> {
    let insts = iter_spv(words);
    let mut type_vec_len = BTreeMap::new();
    let mut result_type = BTreeMap::new();
    for &(op, ops) in &insts {
        if op == OP_TYPE_VECTOR && ops.len() >= 3 {
            type_vec_len.insert(ops[0], ops[2]);
        }
        if matches!(
            op,
            OP_CONSTANT_COMPOSITE | OP_COMPOSITE_CONSTRUCT | OP_LOAD | 87
                ..=99
                    | 105
                    | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
                    | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
                    | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
                    | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
                    | OP_IMAGE_SPARSE_FETCH
                    | OP_IMAGE_SPARSE_GATHER
                    | OP_IMAGE_SPARSE_DREF_GATHER
        ) && ops.len() >= 2
        {
            result_type.insert(ops[1], ops[0]);
        }
    }
    insts.iter().find_map(|&(op, ops)| {
        if op == target_op && ops.len() >= 4 {
            let coord_id = ops[3];
            let ty_id = result_type.get(&coord_id).copied()?;
            type_vec_len.get(&ty_id).copied()
        } else {
            None
        }
    })
}

fn compile_pre_post_opt(hlsl: &str, entry: &str, target: &str) -> (Vec<u32>, Vec<u32>) {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: "entry383.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed for {entry} ({target}): {e}\n{hlsl}"));
    let container = parse_dxbc_container(&dxbc).expect("parse_dxbc_container failed");
    let compiled =
        lower_dxbc_to_spirv(&container, entry, WaveTarget::Wave32, None).unwrap_or_else(|e| {
            panic!("lower_dxbc_to_spirv failed for {entry} ({target}): {e}\n{hlsl}")
        });
    let pre = compiled.spirv.words.clone();
    validate_spirv(&pre).unwrap_or_else(|e| panic!("pre-opt validate_spirv failed: {e}\n{hlsl}"));
    check_no_binding_collisions(&pre);
    let (post, _stats) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed: {e}\n{hlsl}"));
    validate_spirv(&post).unwrap_or_else(|e| panic!("post-opt validate_spirv failed: {e}\n{hlsl}"));
    check_no_binding_collisions(&post);
    (pre, post)
}

fn try_compile_hlsl(hlsl: &str, entry: &str, target: &str) -> Result<Vec<u8>, String> {
    compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: "entry383.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .map_err(|e| e.message)
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn entry383_sm66_bindless_all_resource_types_and_sampler_heaps() {
    let hlsl = r#"
        struct Item {
            float4 val;
            uint idx;
        };
        struct Params {
            float4 tint;
            float scale;
        };
        Texture2D<float4> staticTex : register(t0);
        SamplerState staticSamp : register(s0);
        RWStructuredBuffer<float4> outBuf : register(u0);

        [numthreads(8, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint i = dtid.x;
            uint ni = NonUniformResourceIndex(i);

            Texture2D<float4> t2d = ResourceDescriptorHeap[ni];
            Texture2DArray<float4> t2da = ResourceDescriptorHeap[ni + 1u];
            TextureCube<float4> tcube = ResourceDescriptorHeap[ni + 2u];
            Texture3D<float4> t3d = ResourceDescriptorHeap[ni + 3u];
            RWTexture2D<float4> rwt = ResourceDescriptorHeap[ni + 4u];
            StructuredBuffer<Item> sbuf = ResourceDescriptorHeap[ni + 5u];
            RWStructuredBuffer<Item> rwsbuf = ResourceDescriptorHeap[ni + 6u];
            ByteAddressBuffer bab = ResourceDescriptorHeap[ni + 7u];
            RWByteAddressBuffer rwbab = ResourceDescriptorHeap[ni + 8u];
            ConstantBuffer<Params> cb = ResourceDescriptorHeap[ni + 9u];
            Buffer<float4> tbuf = ResourceDescriptorHeap[ni + 10u];
            RWBuffer<float4> rwbuf = ResourceDescriptorHeap[ni + 11u];

            SamplerState samp = SamplerDescriptorHeap[ni];
            SamplerComparisonState cmpSamp = SamplerDescriptorHeap[ni + 1u];

            float4 acc = staticTex.SampleLevel(staticSamp, float2(0.5f, 0.5f), 0.0f);
            acc += t2d.SampleLevel(samp, float2(0.25f, 0.75f), 0.0f);
            acc += t2da.SampleLevel(samp, float3(0.25f, 0.75f, 1.0f), 0.0f);
            acc += tcube.SampleLevel(samp, float3(0.0f, 1.0f, 0.0f), 0.0f);
            acc += t3d.SampleLevel(samp, float3(0.2f, 0.3f, 0.4f), 0.0f);
            acc += t2d.SampleCmpLevelZero(cmpSamp, float2(0.5f, 0.5f), 0.5f);
            acc += sbuf[i].val;
            acc += asfloat(bab.Load4(i * 16u));
            acc += cb.tint * cb.scale;
            acc += tbuf.Load(int(i));

            Item w;
            w.val = acc;
            w.idx = i;
            rwsbuf[i] = w;
            rwbab.Store(i * 4u, i);
            rwt[uint2(i, 0u)] = acc;
            rwbuf[i] = acc;
            outBuf[i] = acc;
        }
    "#;
    let (pre, post) = compile_pre_post_opt(hlsl, "CSMain", "cs_6_6");
    for (label, spv) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_op(spv, OP_TYPE_RUNTIME_ARRAY),
            "{label}: missing OpTypeRuntimeArray"
        );
        assert!(
            has_cap(spv, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{label}: missing RuntimeDescriptorArray"
        );
        assert!(
            has_cap(spv, CAP_SHADER_NON_UNIFORM),
            "{label}: missing ShaderNonUniform"
        );
        assert!(
            has_cap(spv, CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING),
            "{label}: missing UniformBufferArrayDynamicIndexing"
        );
        assert!(
            has_cap(spv, CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
            "{label}: missing UniformBufferArrayNonUniformIndexing"
        );
        assert!(
            has_cap(spv, CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING),
            "{label}: missing SampledImageArrayDynamicIndexing"
        );
        assert!(
            has_cap(spv, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
            "{label}: missing SampledImageArrayNonUniformIndexing"
        );
        assert!(
            has_cap(spv, CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING),
            "{label}: missing StorageBufferArrayDynamicIndexing"
        );
        assert!(
            has_cap(spv, CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
            "{label}: missing StorageBufferArrayNonUniformIndexing"
        );
        assert!(
            has_cap(spv, CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING),
            "{label}: missing StorageImageArrayDynamicIndexing"
        );
        assert!(
            has_cap(spv, CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
            "{label}: missing StorageImageArrayNonUniformIndexing"
        );
        assert!(
            has_cap(spv, CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING),
            "{label}: missing UniformTexelBufferArrayDynamicIndexing"
        );
        assert!(
            has_cap(spv, CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
            "{label}: missing UniformTexelBufferArrayNonUniformIndexing"
        );
        assert!(
            has_cap(spv, CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING),
            "{label}: missing StorageTexelBufferArrayDynamicIndexing"
        );
        assert!(
            has_cap(spv, CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
            "{label}: missing StorageTexelBufferArrayNonUniformIndexing"
        );
        assert!(
            has_non_uniform_decoration(spv),
            "{label}: missing OpDecorate NonUniform"
        );
        assert!(
            !has_cap(spv, CAP_SPARSE_RESIDENCY),
            "{label}: non-sparse bindless shader must not emit SparseResidency"
        );
    }
}

#[test]
fn entry383_sm66_bindless_inline_casts_and_reassignment() {
    let hlsl = r#"
        struct Params { float4 color; };
        float4 PSMain(float4 pos : SV_Position, uint idx : TEXCOORD0) : SV_Target {
            uint ni = NonUniformResourceIndex(idx);
            float4 c0 = ((Texture2D<float4>)ResourceDescriptorHeap[ni]).Sample(
                (SamplerState)SamplerDescriptorHeap[ni],
                float2(0.5f, 0.5f)
            );
            float4 c1 = ((ConstantBuffer<Params>)ResourceDescriptorHeap[ni + 1u]).color;
            Texture2D<float4> t = (Texture2D<float4>)ResourceDescriptorHeap[idx];
            t = (Texture2D<float4>)ResourceDescriptorHeap[idx + 2u];
            float4 c2 = t.Sample(SamplerDescriptorHeap[idx], float2(0.25f, 0.25f));
            return c0 + c1 + c2;
        }
    "#;
    let (_pre, post) = compile_pre_post_opt(hlsl, "PSMain", "ps_6_6");
    assert!(has_cap(&post, CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(has_cap(
        &post,
        CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING
    ));
    assert!(has_cap(&post, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    assert!(has_non_uniform_decoration(&post));
}

#[test]
fn entry383_gather_and_gather_cmp_red_preserve_coord_dims_and_reject_3d() {
    let cases = [
        (
            "Texture2D<float4>",
            "float2(0.25f, 0.75f)",
            "Gather",
            OP_IMAGE_GATHER,
            2u32,
        ),
        (
            "Texture2D<float4>",
            "float2(0.25f, 0.75f)",
            "GatherCmpRed",
            OP_IMAGE_DREF_GATHER,
            2u32,
        ),
        (
            "Texture2DArray<float4>",
            "float3(0.25f, 0.75f, 2.0f)",
            "GatherGreen",
            OP_IMAGE_GATHER,
            3u32,
        ),
        (
            "Texture2DArray<float4>",
            "float3(0.25f, 0.75f, 2.0f)",
            "GatherCmpRed",
            OP_IMAGE_DREF_GATHER,
            3u32,
        ),
        (
            "TextureCube<float4>",
            "float3(0.0f, 1.0f, 0.0f)",
            "GatherBlue",
            OP_IMAGE_GATHER,
            3u32,
        ),
        (
            "TextureCube<float4>",
            "float3(0.0f, 1.0f, 0.0f)",
            "GatherCmpRed",
            OP_IMAGE_DREF_GATHER,
            3u32,
        ),
        (
            "TextureCubeArray<float4>",
            "float4(0.0f, 0.0f, 1.0f, 3.0f)",
            "GatherAlpha",
            OP_IMAGE_GATHER,
            4u32,
        ),
        (
            "TextureCubeArray<float4>",
            "float4(0.0f, 0.0f, 1.0f, 3.0f)",
            "GatherCmpRed",
            OP_IMAGE_DREF_GATHER,
            4u32,
        ),
    ];
    for (decl_ty, coord, method, expect_op, expect_len) in cases {
        let is_cmp = method.starts_with("GatherCmp");
        let call = if is_cmp {
            format!("tex.{method}(sc, {coord}, 0.5f)")
        } else {
            format!("tex.{method}(s0, {coord})")
        };
        let hlsl = format!(
            r#"
            {decl_ty} tex : register(t0);
            SamplerState s0 : register(s0);
            SamplerComparisonState sc : register(s1);
            RWStructuredBuffer<float4> outBuf : register(u0);
            [numthreads(1, 1, 1)]
            void CSMain(uint3 dtid : SV_DispatchThreadID) {{
                outBuf[dtid.x] = {call};
            }}
            "#
        );
        let (_pre, post) = compile_pre_post_opt(&hlsl, "CSMain", "cs_6_0");
        assert_eq!(
            find_coord_vec_len(&post, expect_op),
            Some(expect_len),
            "{decl_ty}.{method} coord length mismatch"
        );
        assert!(!has_cap(&post, CAP_SPARSE_RESIDENCY));
    }

    // Texture3D.Gather* must produce a clear HLSL error rather than invalid SPIR-V OpImageGather(Dim=3D).
    let err_3d = try_compile_hlsl(
        r#"
        Texture3D<float4> vol : register(t0);
        SamplerState s0 : register(s0);
        [numthreads(1, 1, 1)]
        void CSMain() {
            float4 g = vol.GatherRed(s0, float3(0.5f, 0.5f, 0.5f));
        }
        "#,
        "CSMain",
        "cs_6_0",
    )
    .expect_err("Texture3D.GatherRed must be rejected cleanly");
    assert!(
        err_3d.contains("X3020") && err_3d.contains("Texture3D"),
        "unexpected Texture3D.GatherRed error: {err_3d}"
    );
}

#[test]
fn entry383_sparse_residency_feedback_all_ops_and_check_access_fully_mapped() {
    let ps_hlsl = r#"
        Texture2D<float4> t2d : register(t0);
        Texture2DArray<float4> t2da : register(t1);
        TextureCubeArray<float4> tca : register(t2);
        Texture3D<float4> t3d : register(t3);
        SamplerState s0 : register(s0);
        SamplerComparisonState sc : register(s1);

        float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            uint st0 = 0u, st1 = 0u, st2 = 0u, st3 = 0u, st4 = 0u, st5 = 0u, st6 = 0u, st7 = 0u;
            float4 a = t2d.Sample(s0, uv, int2(1, 0), st0);
            float4 b = t2d.SampleLevel(s0, uv, 1.0f, int2(0, 1), st1);
            float4 c = t2d.SampleBias(s0, uv, 0.5f, int2(0, 0), st2);
            float4 d = t2d.SampleGrad(s0, uv, float2(0.01f, 0.0f), float2(0.0f, 0.01f), int2(0, 0), st3);
            float4 e = t2d.Load(int3(1, 2, 0), int2(0, 0), st4);
            float4 f = t2da.GatherRed(s0, float3(uv, 1.0f), int2(0, 0), st5);
            float4 g = tca.GatherCmpRed(sc, float4(0.0f, 0.0f, 1.0f, 2.0f), 0.5f, st6);
            float4 h = t3d.Load(int4(1, 2, 3, 0), int3(0, 0, 0), st7);
            bool ok = CheckAccessFullyMapped(st0)
                && CheckAccessFullyMapped(st1)
                && CheckAccessFullyMapped(st2)
                && CheckAccessFullyMapped(st3)
                && CheckAccessFullyMapped(st4)
                && CheckAccessFullyMapped(st5)
                && CheckAccessFullyMapped(st6)
                && CheckAccessFullyMapped(st7);
            return ok ? (a + b + c + d + e + f + g + h) : float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
    "#;
    let (pre, post) = compile_pre_post_opt(ps_hlsl, "PSMain", "ps_6_6");
    for (label, spv) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_cap(spv, CAP_SPARSE_RESIDENCY),
            "{label}: missing SparseResidency"
        );
        assert!(
            has_op(spv, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD),
            "{label}: missing OpImageSparseSampleImplicitLod"
        );
        assert!(
            has_op(spv, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD),
            "{label}: missing OpImageSparseSampleExplicitLod"
        );
        assert!(
            has_op(spv, OP_IMAGE_SPARSE_FETCH),
            "{label}: missing OpImageSparseFetch"
        );
        assert!(
            has_op(spv, OP_IMAGE_SPARSE_GATHER),
            "{label}: missing OpImageSparseGather"
        );
        assert!(
            has_op(spv, OP_IMAGE_SPARSE_DREF_GATHER),
            "{label}: missing OpImageSparseDrefGather"
        );
        assert!(
            has_op(spv, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{label}: missing OpImageSparseTexelsResident"
        );
        assert_eq!(
            find_coord_vec_len(spv, OP_IMAGE_SPARSE_GATHER),
            Some(3),
            "{label}: Texture2DArray sparse GatherRed must keep 3-component coord"
        );
        assert_eq!(
            find_coord_vec_len(spv, OP_IMAGE_SPARSE_DREF_GATHER),
            Some(4),
            "{label}: TextureCubeArray sparse GatherCmpRed must keep 4-component coord"
        );
    }

    // Combined bindless + sparse residency feedback in compute shader.
    let cs_hlsl = r#"
        RWStructuredBuffer<float4> outBuf : register(u0);
        [numthreads(4, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint ni = NonUniformResourceIndex(dtid.x);
            Texture2DArray<float4> tex = ResourceDescriptorHeap[ni];
            SamplerComparisonState sc = SamplerDescriptorHeap[ni];
            uint st = 0u;
            float s = tex.SampleCmpLevelZero(sc, float3(0.5f, 0.5f, 1.0f), 0.5f, int2(0, 0), st);
            outBuf[dtid.x] = CheckAccessFullyMapped(st) ? float4(s, s, s, 1.0f) : float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    "#;
    let (_pre, post) = compile_pre_post_opt(cs_hlsl, "CSMain", "cs_6_6");
    assert!(has_cap(&post, CAP_SPARSE_RESIDENCY));
    assert!(has_cap(&post, CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(has_cap(&post, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    assert!(has_op(&post, OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_op(&post, OP_IMAGE_SPARSE_TEXELS_RESIDENT));
    assert!(has_non_uniform_decoration(&post));
}

#[test]
fn entry383_spv_opt_preserves_non_uniform_on_peephole_and_gvn_candidates() {
    // Hand-built valid SPIR-V 1.5 compute shader containing:
    // - OpDecorate %nu_add NonUniform on an `x + 0` peephole-foldable instruction
    // - Two identical OpAccessChain instructions where the second is decorated NonUniform
    // spv_opt must NOT drop or leave a dangling NonUniform decoration.
    struct SpvW(Vec<u32>);
    impl SpvW {
        fn emit(&mut self, op: u16, ops: &[u32]) {
            self.0.push(((ops.len() as u32 + 1) << 16) | u32::from(op));
            self.0.extend_from_slice(ops);
        }
    }
    let mut w = SpvW(vec![0x0723_0203, 0x0001_0500, 0, 40, 0]);
    w.emit(OP_CAPABILITY, &[CAP_SHADER]);
    w.emit(OP_CAPABILITY, &[CAP_SHADER_NON_UNIFORM]);
    w.emit(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    w.emit(
        OP_CAPABILITY,
        &[CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING],
    );
    w.emit(
        OP_EXTENSION,
        &[
            0x5F56_5053,
            0x5F54_5845,
            0x6373_6564,
            0x7470_6972,
            0x695F_726F,
            0x7865_646E,
            0x0067_6E69,
        ],
    ); // "SPV_EXT_descriptor_indexing"
    let glsl = 1;
    w.emit(
        OP_EXT_INST_IMPORT,
        &[glsl, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0x0000_0000],
    );
    w.emit(OP_MEMORY_MODEL, &[0, 1]);
    // EntryPoint GLCompute %main "main" %ssbo
    let main_fn = 2;
    let ssbo_var = 10;
    w.emit(OP_ENTRY_POINT, &[5, main_fn, 0x6E69_616D, 0, ssbo_var]);
    w.emit(OP_EXECUTION_MODE, &[main_fn, 17, 1, 1, 1]);

    // Decorations
    let t_rta = 5;
    let t_block = 6;
    let ptr_nu = 23;
    let nu_add = 21;
    w.emit(OP_DECORATE, &[t_rta, DEC_ARRAY_STRIDE, 4]);
    w.emit(OP_DECORATE, &[t_block, DEC_BLOCK]);
    w.emit(OP_MEMBER_DECORATE, &[t_block, 0, DEC_OFFSET, 0]);
    w.emit(OP_DECORATE, &[ssbo_var, DEC_DESCRIPTOR_SET, 0]);
    w.emit(OP_DECORATE, &[ssbo_var, DEC_BINDING, 0]);
    w.emit(OP_DECORATE, &[nu_add, DEC_NON_UNIFORM]);
    w.emit(OP_DECORATE, &[ptr_nu, DEC_NON_UNIFORM]);

    // Types & constants
    let t_void = 3;
    let t_u32 = 4;
    let t_ptr_ssbo = 7;
    let t_ptr_elem = 8;
    let t_fn = 9;
    let c0 = 11;
    let c1 = 12;
    w.emit(OP_TYPE_VOID, &[t_void]);
    w.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    w.emit(OP_TYPE_RUNTIME_ARRAY, &[t_rta, t_u32]);
    w.emit(OP_TYPE_STRUCT, &[t_block, t_rta]);
    w.emit(OP_TYPE_POINTER, &[t_ptr_ssbo, 12, t_block]);
    w.emit(OP_TYPE_POINTER, &[t_ptr_elem, 12, t_u32]);
    w.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    w.emit(OP_VARIABLE, &[t_ptr_ssbo, ssbo_var, 12]);
    w.emit(OP_CONSTANT, &[t_u32, c0, 0]);
    w.emit(OP_CONSTANT, &[t_u32, c1, 1]);

    // Function body
    w.emit(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    w.emit(OP_LABEL, &[20]);
    w.emit(OP_I_ADD, &[t_u32, nu_add, c1, c0]); // peephole candidate decorated NonUniform
    w.emit(OP_ACCESS_CHAIN, &[t_ptr_elem, 22, ssbo_var, c0, c0]);
    w.emit(OP_ACCESS_CHAIN, &[t_ptr_elem, ptr_nu, ssbo_var, c0, c0]); // GVN candidate decorated NonUniform
    w.emit(OP_LOAD, &[t_u32, 24, 22]);
    w.emit(OP_LOAD, &[t_u32, 25, ptr_nu]);
    w.emit(OP_I_ADD, &[t_u32, 26, 24, 25]);
    w.emit(OP_I_ADD, &[t_u32, 27, 26, nu_add]);
    w.emit(OP_STORE, &[ptr_nu, 27]);
    w.emit(OP_RETURN, &[]);
    w.emit(OP_FUNCTION_END, &[]);

    validate_spirv(&w.0).expect("hand-built NonUniform test module must be valid");
    let (opt1, _) = optimize_spirv_with_stats(w.0.clone()).expect("spv_opt pass 1 failed");
    validate_spirv(&opt1).expect("post-opt NonUniform module must remain valid");
    assert!(
        has_non_uniform_decoration(&opt1),
        "NonUniform decorations must be preserved"
    );
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("spv_opt pass 2 failed");
    validate_spirv(&opt2).expect("double-optimized NonUniform module must remain valid");
    assert_eq!(
        opt1, opt2,
        "spv_opt must be idempotent on NonUniform module"
    );
}

#[test]
fn entry383_deterministic_fuzz_2640_bindless_gather_residency_spvopt() {
    let mut rng = SplitMix64(0xE383_5660_B1AD_1E55);

    // Family A: 660 SM 6.6 bindless heap indexing cases across all resource & sampler types.
    for case_idx in 0..660u32 {
        let is_ps = rng.pick(2) == 0;
        let use_nu = rng.pick(2) == 0;
        let use_cast = rng.pick(2) == 0;
        let idx_expr = if use_nu {
            format!("NonUniformResourceIndex(baseIdx + {}u)", rng.pick(8))
        } else {
            format!("baseIdx + {}u", rng.pick(8))
        };
        let samp_idx_expr = if use_nu {
            format!("NonUniformResourceIndex(baseIdx + {}u)", rng.pick(4))
        } else {
            format!("baseIdx + {}u", rng.pick(4))
        };
        let kind = case_idx % 12;
        let body_stmt = match kind {
            0 => {
                if use_cast {
                    format!(
                        "Texture2D<float4> t = (Texture2D<float4>)ResourceDescriptorHeap[{idx_expr}]; acc += t.SampleLevel(SamplerDescriptorHeap[{samp_idx_expr}], float2(0.5f, 0.5f), 0.0f);"
                    )
                } else {
                    format!(
                        "Texture2D<float4> t = ResourceDescriptorHeap[{idx_expr}]; SamplerState s = SamplerDescriptorHeap[{samp_idx_expr}]; acc += t.SampleLevel(s, float2(0.25f, 0.75f), 0.0f);"
                    )
                }
            }
            1 => format!(
                "Texture2DArray<float4> t = ResourceDescriptorHeap[{idx_expr}]; SamplerState s = SamplerDescriptorHeap[{samp_idx_expr}]; acc += t.SampleLevel(s, float3(0.5f, 0.5f, 1.0f), 0.0f);"
            ),
            2 => format!(
                "TextureCube<float4> t = ResourceDescriptorHeap[{idx_expr}]; SamplerState s = SamplerDescriptorHeap[{samp_idx_expr}]; acc += t.SampleLevel(s, float3(0.0f, 1.0f, 0.0f), 0.0f);"
            ),
            3 => format!(
                "TextureCubeArray<float4> t = ResourceDescriptorHeap[{idx_expr}]; SamplerComparisonState sc = SamplerDescriptorHeap[{samp_idx_expr}]; float cv = t.SampleCmpLevelZero(sc, float4(0.0f, 0.0f, 1.0f, 1.0f), 0.5f); acc += float4(cv, cv, cv, 1.0f);"
            ),
            4 => format!(
                "Texture3D<float4> t = ResourceDescriptorHeap[{idx_expr}]; SamplerState s = SamplerDescriptorHeap[{samp_idx_expr}]; acc += t.SampleLevel(s, float3(0.1f, 0.2f, 0.3f), 0.0f);"
            ),
            5 => format!(
                "StructuredBuffer<Item> sb = ResourceDescriptorHeap[{idx_expr}]; acc += sb[baseIdx].v;"
            ),
            6 => format!(
                "RWStructuredBuffer<Item> rwsb = ResourceDescriptorHeap[{idx_expr}]; Item it; it.v = acc; it.k = baseIdx; rwsb[baseIdx] = it;"
            ),
            7 => format!(
                "ByteAddressBuffer bab = ResourceDescriptorHeap[{idx_expr}]; acc += asfloat(bab.Load4(baseIdx * 16u));"
            ),
            8 => format!(
                "RWByteAddressBuffer rwbab = ResourceDescriptorHeap[{idx_expr}]; rwbab.Store(baseIdx * 4u, baseIdx);"
            ),
            9 => {
                if use_cast {
                    format!(
                        "acc += ((ConstantBuffer<Params>)ResourceDescriptorHeap[{idx_expr}]).tint;"
                    )
                } else {
                    format!(
                        "ConstantBuffer<Params> cb = ResourceDescriptorHeap[{idx_expr}]; acc += cb.tint * cb.scale;"
                    )
                }
            }
            10 => format!(
                "Buffer<float4> tb = ResourceDescriptorHeap[{idx_expr}]; acc += tb.Load(int(baseIdx));"
            ),
            _ => format!(
                "RWTexture2D<float4> rwt = ResourceDescriptorHeap[{idx_expr}]; RWBuffer<float4> rwb = ResourceDescriptorHeap[{idx_expr}]; rwt[uint2(baseIdx, 0u)] = acc; rwb[baseIdx] = acc;"
            ),
        };
        let hlsl = if is_ps {
            format!(
                r#"
                struct Item {{ float4 v; uint k; }};
                struct Params {{ float4 tint; float scale; }};
                float4 PSMain(float4 pos : SV_Position, uint baseIdx : TEXCOORD0) : SV_Target {{
                    float4 acc = float4(0.1f, 0.2f, 0.3f, 1.0f);
                    {body_stmt}
                    return acc;
                }}
                "#
            )
        } else {
            format!(
                r#"
                struct Item {{ float4 v; uint k; }};
                struct Params {{ float4 tint; float scale; }};
                RWStructuredBuffer<float4> outBuf : register(u0);
                [numthreads(1, 1, 1)]
                void CSMain(uint3 dtid : SV_DispatchThreadID) {{
                    uint baseIdx = dtid.x;
                    float4 acc = float4(0.1f, 0.2f, 0.3f, 1.0f);
                    {body_stmt}
                    outBuf[baseIdx] = acc;
                }}
                "#
            )
        };
        let (entry, target) = if is_ps {
            ("PSMain", "ps_6_6")
        } else {
            ("CSMain", "cs_6_6")
        };
        let (_pre, post) = compile_pre_post_opt(&hlsl, entry, target);
        assert!(
            has_cap(&post, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "fuzz A#{case_idx}: missing RuntimeDescriptorArray"
        );
        if use_nu {
            assert!(
                has_non_uniform_decoration(&post),
                "fuzz A#{case_idx}: missing NonUniform decoration"
            );
        }
    }

    // Family B: 660 Gather* / GatherCmp* cases across 2D, 2DArray, Cube, CubeArray.
    let gather_dims = [
        ("Texture2D<float4>", "float2(0.25f, 0.75f)", true, 2u32),
        (
            "Texture2DArray<float4>",
            "float3(0.25f, 0.75f, 1.0f)",
            true,
            3u32,
        ),
        (
            "TextureCube<float4>",
            "float3(0.0f, 1.0f, 0.0f)",
            false,
            3u32,
        ),
        (
            "TextureCubeArray<float4>",
            "float4(0.0f, 0.0f, 1.0f, 2.0f)",
            false,
            4u32,
        ),
    ];
    let gather_methods = [
        ("Gather", false),
        ("GatherRed", false),
        ("GatherGreen", false),
        ("GatherBlue", false),
        ("GatherAlpha", false),
        ("GatherCmp", true),
        ("GatherCmpRed", true),
        ("GatherCmpGreen", true),
        ("GatherCmpBlue", true),
        ("GatherCmpAlpha", true),
    ];
    for case_idx in 0..660u32 {
        let (decl_ty, coord, has_off, expect_len) = gather_dims[rng.pick(gather_dims.len())];
        let (method, is_cmp) = gather_methods[rng.pick(gather_methods.len())];
        let use_off = has_off && rng.pick(2) == 0;
        let use_dyn_off = use_off && rng.pick(2) == 0;
        let ox = (rng.pick(15) as i32) - 7;
        let oy = (rng.pick(15) as i32) - 7;
        let off_str = if !use_off {
            String::new()
        } else if use_dyn_off {
            ", int2(int(dtid.x), 0)".to_owned()
        } else {
            format!(", int2({ox}, {oy})")
        };
        let call = if is_cmp {
            format!("tex.{method}(sc, {coord}, 0.5f{off_str})")
        } else {
            format!("tex.{method}(s0, {coord}{off_str})")
        };
        let hlsl = format!(
            r#"
            {decl_ty} tex : register(t0);
            SamplerState s0 : register(s0);
            SamplerComparisonState sc : register(s1);
            RWStructuredBuffer<float4> outBuf : register(u0);
            [numthreads(1, 1, 1)]
            void CSMain(uint3 dtid : SV_DispatchThreadID) {{
                outBuf[dtid.x] = {call};
            }}
            "#
        );
        let (_pre, post) = compile_pre_post_opt(&hlsl, "CSMain", "cs_6_0");
        let expect_op = if is_cmp {
            OP_IMAGE_DREF_GATHER
        } else {
            OP_IMAGE_GATHER
        };
        assert_eq!(
            find_coord_vec_len(&post, expect_op),
            Some(expect_len),
            "fuzz B#{case_idx}: {decl_ty}.{method} wrong coord len"
        );
    }

    // Family C: 660 sparse residency feedback + CheckAccessFullyMapped cases.
    let sparse_dims = [
        (
            "Texture2D<float4>",
            "float2(0.5f, 0.5f)",
            "int3(1, 1, 0)",
            true,
            true,
            2usize,
            2u32,
        ),
        (
            "Texture2DArray<float4>",
            "float3(0.5f, 0.5f, 1.0f)",
            "int4(1, 1, 0, 0)",
            true,
            true,
            2usize,
            3u32,
        ),
        (
            "TextureCube<float4>",
            "float3(0.0f, 1.0f, 0.0f)",
            "",
            true,
            false,
            0usize,
            3u32,
        ),
        (
            "TextureCubeArray<float4>",
            "float4(0.0f, 0.0f, 1.0f, 2.0f)",
            "",
            true,
            false,
            0usize,
            4u32,
        ),
        (
            "Texture3D<float4>",
            "float3(0.5f, 0.5f, 0.5f)",
            "int4(1, 1, 1, 0)",
            false,
            true,
            3usize,
            3u32,
        ),
    ];
    for case_idx in 0..660u32 {
        let is_ps = rng.pick(2) == 0;
        let (decl_ty, coord, ld_coord, can_gather, has_off, off_dims, expect_len) =
            sparse_dims[rng.pick(sparse_dims.len())];
        let op_pick = rng.pick(8);
        let grad_vec = if off_dims == 3
            || decl_ty == "TextureCubeArray<float4>"
            || decl_ty == "TextureCube<float4>"
        {
            "float3(0.01f, 0.0f, 0.0f)"
        } else {
            "float2(0.01f, 0.0f)"
        };
        let off_arg = if off_dims == 3 {
            "int3(0, 0, 0), "
        } else if has_off {
            "int2(0, 0), "
        } else {
            ""
        };
        let (stmt, expect_sparse_op) = match op_pick {
            0 => (
                format!("val = tex.Sample(s0, {coord}, {off_arg}st);"),
                if is_ps {
                    OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
                } else {
                    OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
                },
            ),
            1 => (
                format!("val = tex.SampleLevel(s0, {coord}, 1.0f, {off_arg}st);"),
                OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
            ),
            2 => (
                format!("val = tex.SampleBias(s0, {coord}, 0.5f, {off_arg}st);"),
                if is_ps {
                    OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
                } else {
                    OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
                },
            ),
            3 => (
                format!("val = tex.SampleGrad(s0, {coord}, {grad_vec}, {grad_vec}, {off_arg}st);"),
                OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
            ),
            4 if !ld_coord.is_empty() => (
                format!("val = tex.Load({ld_coord}, {off_arg}st);"),
                OP_IMAGE_SPARSE_FETCH,
            ),
            5 if can_gather => (
                format!("val = tex.GatherRed(s0, {coord}, {off_arg}st);"),
                OP_IMAGE_SPARSE_GATHER,
            ),
            6 if can_gather => (
                format!("val = tex.GatherCmpRed(sc, {coord}, 0.5f, {off_arg}st);"),
                OP_IMAGE_SPARSE_DREF_GATHER,
            ),
            _ if can_gather => (
                format!(
                    "float sv = tex.SampleCmpLevelZero(sc, {coord}, 0.5f, {off_arg}st); val = float4(sv, sv, sv, 1.0f);"
                ),
                OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD,
            ),
            _ => (
                format!("val = tex.SampleLevel(s0, {coord}, 0.0f, {off_arg}st);"),
                OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
            ),
        };
        let hlsl = if is_ps {
            format!(
                r#"
                {decl_ty} tex : register(t0);
                SamplerState s0 : register(s0);
                SamplerComparisonState sc : register(s1);
                float4 PSMain(float4 pos : SV_Position) : SV_Target {{
                    uint st = 0u;
                    float4 val = float4(0.0f, 0.0f, 0.0f, 1.0f);
                    {stmt}
                    return CheckAccessFullyMapped(st) ? val : float4(0.0f, 0.0f, 0.0f, 0.0f);
                }}
                "#
            )
        } else {
            format!(
                r#"
                {decl_ty} tex : register(t0);
                SamplerState s0 : register(s0);
                SamplerComparisonState sc : register(s1);
                RWStructuredBuffer<float4> outBuf : register(u0);
                [numthreads(1, 1, 1)]
                void CSMain(uint3 dtid : SV_DispatchThreadID) {{
                    uint st = 0u;
                    float4 val = float4(0.0f, 0.0f, 0.0f, 1.0f);
                    {stmt}
                    outBuf[dtid.x] = CheckAccessFullyMapped(st) ? val : float4(0.0f, 0.0f, 0.0f, 0.0f);
                }}
                "#
            )
        };
        let (entry, target) = if is_ps {
            ("PSMain", "ps_6_6")
        } else {
            ("CSMain", "cs_6_6")
        };
        let (_pre, post) = compile_pre_post_opt(&hlsl, entry, target);
        assert!(
            has_cap(&post, CAP_SPARSE_RESIDENCY),
            "fuzz C#{case_idx}: missing SparseResidency"
        );
        assert!(
            has_op(&post, expect_sparse_op),
            "fuzz C#{case_idx}: missing sparse op {expect_sparse_op}"
        );
        assert!(
            has_op(&post, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "fuzz C#{case_idx}: missing OpImageSparseTexelsResident"
        );
        if expect_sparse_op != OP_IMAGE_SPARSE_FETCH {
            assert_eq!(
                find_coord_vec_len(&post, expect_sparse_op),
                Some(expect_len),
                "fuzz C#{case_idx}: {decl_ty} sparse op coord length mismatch"
            );
        }
    }

    // Family D: 660 combined bindless + sparse residency + double spv_opt round-trip idempotence.
    for case_idx in 0..660u32 {
        let is_ps = rng.pick(2) == 0;
        let use_nu = rng.pick(2) == 0;
        let idx = if use_nu {
            format!("NonUniformResourceIndex(i + {}u)", rng.pick(5))
        } else {
            format!("i + {}u", rng.pick(5))
        };
        let mode = case_idx % 4;
        let sample_stmt = match mode {
            0 => format!(
                "Texture2D<float4> t = ResourceDescriptorHeap[{idx}]; SamplerState s = SamplerDescriptorHeap[{idx}]; v = t.SampleLevel(s, float2(0.5f, 0.5f), 0.0f, int2(0, 0), st);"
            ),
            1 => format!(
                "Texture2DArray<float4> t = ResourceDescriptorHeap[{idx}]; SamplerState s = SamplerDescriptorHeap[{idx}]; v = t.GatherRed(s, float3(0.5f, 0.5f, 1.0f), int2(0, 0), st);"
            ),
            2 => format!(
                "TextureCubeArray<float4> t = ResourceDescriptorHeap[{idx}]; SamplerComparisonState sc = SamplerDescriptorHeap[{idx}]; v = t.GatherCmpRed(sc, float4(0.0f, 1.0f, 0.0f, 2.0f), 0.5f, st);"
            ),
            _ => format!(
                "Texture3D<float4> t = ResourceDescriptorHeap[{idx}]; v = t.Load(int4(1, 1, 1, 0), int3(0, 0, 0), st);"
            ),
        };
        let hlsl = if is_ps {
            format!(
                r#"
                float4 PSMain(float4 pos : SV_Position, uint i : TEXCOORD0) : SV_Target {{
                    uint st = 0u;
                    float4 v = float4(0.0f, 0.0f, 0.0f, 1.0f);
                    {sample_stmt}
                    float dead = (float)i * 0.0f + 1.0f - 1.0f;
                    return CheckAccessFullyMapped(st) ? (v + dead) : float4(0.0f, 0.0f, 0.0f, 0.0f);
                }}
                "#
            )
        } else {
            format!(
                r#"
                RWStructuredBuffer<float4> outBuf : register(u0);
                [numthreads(1, 1, 1)]
                void CSMain(uint3 dtid : SV_DispatchThreadID) {{
                    uint i = dtid.x;
                    uint st = 0u;
                    float4 v = float4(0.0f, 0.0f, 0.0f, 1.0f);
                    {sample_stmt}
                    float dead = (float)i * 0.0f + 1.0f - 1.0f;
                    outBuf[i] = CheckAccessFullyMapped(st) ? (v + dead) : float4(0.0f, 0.0f, 0.0f, 0.0f);
                }}
                "#
            )
        };
        let (entry, target) = if is_ps {
            ("PSMain", "ps_6_6")
        } else {
            ("CSMain", "cs_6_6")
        };
        let (_pre, post1) = compile_pre_post_opt(&hlsl, entry, target);
        let (post2, _) = optimize_spirv_with_stats(post1.clone())
            .unwrap_or_else(|e| panic!("fuzz D#{case_idx}: double-opt failed: {e}"));
        validate_spirv(&post2)
            .unwrap_or_else(|e| panic!("fuzz D#{case_idx}: double-opt invalid: {e}"));
        assert_eq!(post1, post2, "fuzz D#{case_idx}: spv_opt not idempotent");
        assert!(has_cap(&post2, CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(has_cap(&post2, CAP_SPARSE_RESIDENCY));
        assert!(has_op(&post2, OP_IMAGE_SPARSE_TEXELS_RESIDENT));
        if use_nu {
            assert!(has_non_uniform_decoration(&post2));
        }
    }
}
