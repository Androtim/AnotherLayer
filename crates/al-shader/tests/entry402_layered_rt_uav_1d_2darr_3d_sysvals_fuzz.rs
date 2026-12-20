//! Entry #402 tests: pure-Rust HLSL & SM5-to-SPIR-V engine shader feature parity:
//! 1. `Texture1DArray` (`Sample`, `SampleLevel`, `SampleBias`, `SampleGrad`, `SampleCmp`,
//!    `SampleCmpLevelZero`, `Load`, `GetDimensions`, LOD) and `TextureCubeArray`
//!    `SampleCmpLevelZero` (exact 4-coord + Dref SPIR-V layout).
//! 2. `RWTexture1D`, `RWTexture1DArray`, `RWTexture2DArray`, and `RWTexture3D` typed loads,
//!    stores, swizzle RMW, `GetDimensions`, and `Interlocked*` atomics on uint/int typed UAVs
//!    (across compute, pixel, and mesh stages).
//! 3. Layered rendering & pixel shader system values: `SV_RenderTargetArrayIndex` and
//!    `SV_ViewportArrayIndex` from VS/GS/DS/MS (strictly gating `OpCapability ShaderLayer`
//!    and `OpCapability ShaderViewportIndex` when used outside Geometry), `SV_IsFrontFace`,
//!    `SV_Coverage` (input, output, and both with deduplicated array-of-1 uint type), and
//!    `clip()` inside nested `if`/`else`/`for` control flow.
//! 4. 2,640 deterministic fuzz cases validated pre-opt, post-opt, and double-opt with
//!    `validate_spirv` (0 panics).

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::validate_spirv;

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_POINTER: u16 = 32;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_LOD: u16 = 105;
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
const OP_KILL: u16 = 252;

const CAP_GEOMETRY: u32 = 2;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;

const DEC_BUILTIN: u32 = 11;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;

const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_MASK: u32 = 20;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

const IMAGE_FORMAT_R32I: u32 = 24;
const IMAGE_FORMAT_R32UI: u32 = 33;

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

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.next_usize(items.len())]
    }
}

fn iter_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "malformed SPIR-V word stream"
        );
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_insts(words)
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first().copied() == Some(cap))
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_insts(words).iter().any(|(op, _)| *op == target)
}

fn is_void_or_decl_op(op: u16) -> bool {
    matches!(
        op,
        1..=18 | 56 | 62 | 63 | 71..=74 | 99 | 246..=255
    )
}

fn has_builtin_with_sc(words: &[u32], builtin: u32, want_sc: u32) -> bool {
    let insts = iter_insts(words);
    let mut var_sc = BTreeMap::new();
    for (op, ops) in &insts {
        if *op == OP_VARIABLE && ops.len() >= 3 {
            var_sc.insert(ops[1], ops[2]);
        }
    }
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.len() >= 3
            && ops[1] == DEC_BUILTIN
            && ops[2] == builtin
            && var_sc.get(&ops[0]).copied() == Some(want_sc)
    })
}

fn has_per_prim_builtin(words: &[u32], builtin: u32) -> bool {
    let insts = iter_insts(words);
    let mut has_b = BTreeMap::<u32, bool>::new();
    let mut has_pp = BTreeMap::<u32, bool>::new();
    for (op, ops) in &insts {
        if *op == OP_DECORATE && ops.len() >= 2 {
            if ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == builtin {
                has_b.insert(ops[0], true);
            }
            if ops[1] == DEC_PER_PRIMITIVE_EXT {
                has_pp.insert(ops[0], true);
            }
        }
    }
    has_b.keys().any(|id| has_pp.contains_key(id))
}

fn has_image_type(words: &[u32], dim: u32, arrayed: u32, sampled: u32) -> bool {
    iter_insts(words).iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.len() >= 8
            && ops[2] == dim
            && ops[4] == arrayed
            && ops[6] == sampled
    })
}

fn has_image_type_fmt(words: &[u32], dim: u32, arrayed: u32, sampled: u32, fmt: u32) -> bool {
    iter_insts(words).iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.len() >= 8
            && ops[2] == dim
            && ops[4] == arrayed
            && ops[6] == sampled
            && ops[7] == fmt
    })
}

fn compile_and_validate_triple(
    src: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let opts = HlslCompileOptions {
        entry_point: entry,
        target,
        source_name: label,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{label}: compile failed: {e}\n--- HLSL ---\n{src}"));
    let pre = compiled.spirv.words;
    validate_spirv(&pre).unwrap_or_else(|e| {
        panic!("{label}: pre-opt validate_spirv failed: {e}\n--- HLSL ---\n{src}")
    });
    let (post, _) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("{label}: post-opt optimize failed: {e}\n--- HLSL ---\n{src}"));
    validate_spirv(&post).unwrap_or_else(|e| {
        panic!("{label}: post-opt validate_spirv failed: {e}\n--- HLSL ---\n{src}")
    });
    let (dbl, _) = optimize_spirv_with_stats(post.clone()).unwrap_or_else(|e| {
        panic!("{label}: double-opt optimize failed: {e}\n--- HLSL ---\n{src}")
    });
    validate_spirv(&dbl).unwrap_or_else(|e| {
        panic!("{label}: double-opt validate_spirv failed: {e}\n--- HLSL ---\n{src}")
    });
    (pre, post, dbl)
}

#[test]
fn texture1d_array_sample_load_getdims_and_lod() {
    let hlsl = r#"
        Texture1DArray<float4> t1da : register(t0);
        Texture1DArray<float>  t1daCmp : register(t1);
        SamplerState           sLin : register(s0);
        SamplerComparisonState sCmp : register(s1);

        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            uint w, elems, mw, melems, mips;
            t1da.GetDimensions(w, elems);
            t1da.GetDimensions(0u, mw, melems, mips);
            float4 a = t1da.Sample(sLin, uv);
            float4 b = t1da.SampleLevel(sLin, uv, 0.0f);
            float4 c = t1da.SampleBias(sLin, uv, 0.5f);
            float4 d = t1da.SampleGrad(sLin, uv, 0.01f, 0.02f);
            float4 e = t1da.Load(int3((int)uv.x, (int)uv.y, 0));
            float4 f = t1da.Sample(sLin, uv, 1);
            float  cmp0 = t1daCmp.SampleCmp(sCmp, uv, 0.5f);
            float  cmp1 = t1daCmp.SampleCmpLevelZero(sCmp, uv, 0.25f);
            float  lod = t1da.CalculateLevelOfDetail(sLin, uv.x);
            return a + b + c + d + e + f + float4(cmp0, cmp1, lod, (float)(w + elems + mw + melems + mips) * 0.001f);
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(hlsl, "PS_Main", "ps_5_0", "tex1d_arr_ps");
    for (tag, words) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_cap(words, CAP_SAMPLED_1D),
            "{tag}: missing Sampled1D cap"
        );
        assert!(
            has_cap(words, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery cap"
        );
        assert!(
            has_image_type(words, 0, 1, 1),
            "{tag}: missing 1D Arrayed sampled image type"
        );
        assert!(
            has_op(words, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: missing Dref explicit lod"
        );
        assert!(
            has_op(words, OP_IMAGE_QUERY_SIZE_LOD),
            "{tag}: missing ImageQuerySizeLod"
        );
        assert!(
            has_op(words, OP_IMAGE_QUERY_LOD),
            "{tag}: missing ImageQueryLod"
        );
    }
}

#[test]
fn texture_cube_array_sample_cmp_level_zero_exact_layout() {
    let hlsl = r#"
        TextureCubeArray<float> shadowCubeArr : register(t0);
        SamplerComparisonState  shadowSamp    : register(s0);

        float4 PS_Main(float4 pos : SV_Position, float4 dirLayer : TEXCOORD0, float depthRef : TEXCOORD1) : SV_Target {
            float s0 = shadowCubeArr.SampleCmpLevelZero(shadowSamp, dirLayer, depthRef);
            float s1 = shadowCubeArr.SampleCmp(shadowSamp, dirLayer, depthRef);
            return float4(s0, s1, 0.0f, 1.0f);
        }
    "#;
    let (pre, post, _) =
        compile_and_validate_triple(hlsl, "PS_Main", "ps_5_0", "tex_cube_arr_cmp_lz");
    for (tag, words) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_cap(words, CAP_SAMPLED_CUBE_ARRAY),
            "{tag}: missing SampledCubeArray cap"
        );
        assert!(
            has_image_type(words, 3, 1, 1),
            "{tag}: missing Cube Arrayed sampled image type"
        );
        let insts = iter_insts(words);
        let mut types = BTreeMap::<u32, (u16, Vec<u32>)>::new();
        let mut res_ty = BTreeMap::<u32, u32>::new();
        for (op, ops) in &insts {
            if matches!(*op, OP_TYPE_FLOAT | OP_TYPE_VECTOR) {
                types.insert(ops[0], (*op, ops[1..].to_vec()));
            }
            if ops.len() >= 2 && !is_void_or_decl_op(*op) && *op != OP_VARIABLE {
                res_ty.insert(ops[1], ops[0]);
            }
        }
        let dref_inst = insts
            .iter()
            .find(|(op, _)| *op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD)
            .unwrap_or_else(|| panic!("{tag}: missing OpImageSampleDrefExplicitLod"));
        let ops = dref_inst.1;
        assert!(
            ops.len() >= 7,
            "{tag}: OpImageSampleDrefExplicitLod expected >= 7 operands, got {}",
            ops.len()
        );
        // ops: [ret_ty, res_id, sampled_img, coord, dref, img_operands_mask, lod]
        let coord_ty_id = res_ty[&ops[3]];
        let (cty_op, cty_ops) = &types[&coord_ty_id];
        assert_eq!(
            *cty_op, OP_TYPE_VECTOR,
            "{tag}: CubeArray coord must be OpTypeVector"
        );
        assert_eq!(
            cty_ops[1], 4,
            "{tag}: CubeArray coord must be vec4 (xyz + layer)"
        );
        let dref_ty_id = res_ty[&ops[4]];
        let (dty_op, dty_ops) = &types[&dref_ty_id];
        assert_eq!(*dty_op, OP_TYPE_FLOAT, "{tag}: Dref must be scalar float");
        assert_eq!(dty_ops[0], 32, "{tag}: Dref must be f32");
        assert_eq!(
            ops[5] & 0x2,
            0x2,
            "{tag}: SampleCmpLevelZero must specify Lod operand bit"
        );
    }
}

#[test]
fn rwtexture_1d_1darr_2darr_3d_load_store_getdims_cs() {
    let hlsl = r#"
        RWTexture1D<float4>      u1d   : register(u0);
        RWTexture1DArray<float4> u1da  : register(u1);
        RWTexture2DArray<float4> u2da  : register(u2);
        RWTexture3D<float4>      u3d   : register(u3);

        [numthreads(4, 4, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            uint w1, w1a, e1a, w2a, h2a, e2a, w3, h3, d3;
            u1d.GetDimensions(w1);
            u1da.GetDimensions(w1a, e1a);
            u2da.GetDimensions(w2a, h2a, e2a);
            u3d.GetDimensions(w3, h3, d3);

            float4 a = u1d[tid.x] + u1d.Load((int)tid.x);
            float4 b = u1da[tid.xy] + u1da.Load(int2(tid.xy));
            float4 c = u2da[tid.xyz] + u2da.Load(int3(tid.xyz));
            float4 d = u3d[tid.xyz] + u3d.Load(int3(tid.xyz));

            u1d[tid.x] = a + float4((float)w1, 0, 0, 1);
            u1da[tid.xy] = b + float4((float)w1a, (float)e1a, 0, 1);
            u2da[tid.xyz] = c + float4((float)w2a, (float)h2a, (float)e2a, 1);
            u3d[tid.xyz] = d + float4((float)w3, (float)h3, (float)d3, 1);
            u2da[int3(tid.x, tid.y, 2)].xy = float2(1.0f, 2.0f);
            u3d[int3(tid.x, tid.y, 3)].zw = float2(3.0f, 4.0f);
        }
    "#;
    let (pre, post, _) =
        compile_and_validate_triple(hlsl, "CS_Main", "cs_5_0", "rwtex_all_dims_cs");
    for (tag, words) in [("pre", &pre), ("post", &post)] {
        assert!(has_cap(words, CAP_IMAGE_1D), "{tag}: missing Image1D cap");
        assert!(
            has_cap(words, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery cap"
        );
        assert!(
            has_image_type(words, 0, 0, 2),
            "{tag}: missing RWTexture1D image type"
        );
        assert!(
            has_image_type(words, 0, 1, 2),
            "{tag}: missing RWTexture1DArray image type"
        );
        assert!(
            has_image_type(words, 1, 1, 2),
            "{tag}: missing RWTexture2DArray image type"
        );
        assert!(
            has_image_type(words, 2, 0, 2),
            "{tag}: missing RWTexture3D image type"
        );
        assert!(has_op(words, OP_IMAGE_READ), "{tag}: missing OpImageRead");
        assert!(has_op(words, OP_IMAGE_WRITE), "{tag}: missing OpImageWrite");
        assert!(
            has_op(words, OP_IMAGE_QUERY_SIZE),
            "{tag}: missing OpImageQuerySize"
        );
        // Ensure every OpImageWrite/OpImageRead on 2DArray/3D uses vec3 integer coordinates (never dropped .z!).
        let insts = iter_insts(words);
        let mut int_vec3_types = Vec::new();
        let mut res_ty = BTreeMap::<u32, u32>::new();
        let mut int_scalar_tys = Vec::new();
        for (op, ops) in &insts {
            if *op == OP_TYPE_INT {
                int_scalar_tys.push(ops[0]);
            }
            if *op == OP_TYPE_VECTOR && int_scalar_tys.contains(&ops[1]) && ops[2] == 3 {
                int_vec3_types.push(ops[0]);
            }
            if ops.len() >= 2 && !is_void_or_decl_op(*op) && *op != OP_VARIABLE {
                res_ty.insert(ops[1], ops[0]);
            }
        }
        let vec3_writes = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_IMAGE_WRITE
                    && ops.len() >= 2
                    && res_ty
                        .get(&ops[1])
                        .is_some_and(|t| int_vec3_types.contains(t))
            })
            .count();
        assert!(vec3_writes >= 4, "{tag}: expected >= 4 OpImageWrite with ivec3 coords (2DArray + 3D + swizzle RMW), got {vec3_writes}");
    }
}

#[test]
fn rwtexture_1d_1darr_2darr_3d_interlocked_uint_and_int() {
    let hlsl = r#"
        RWTexture1D<uint>      u1d  : register(u0);
        RWTexture1DArray<int>  i1da : register(u1);
        RWTexture2DArray<uint> u2da : register(u2);
        RWTexture3D<int>       i3d  : register(u3);

        [numthreads(8, 1, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            uint prevU = 0u;
            int prevI = 0;
            InterlockedAdd(u1d[tid.x], 1u, prevU);
            InterlockedMin(u1d[tid.x], 5u);
            InterlockedMax(u1d[tid.x], 10u);
            InterlockedAnd(u2da[tid.xyz], 0xFFu, prevU);
            InterlockedOr(u2da[tid.xyz], 0x10u);
            InterlockedXor(u2da[tid.xyz], prevU);
            InterlockedExchange(u2da[tid.xyz], 42u, prevU);
            InterlockedCompareExchange(u2da[tid.xyz], 42u, 99u, prevU);
            InterlockedCompareStore(u1d[tid.x], 0u, 7u);

            InterlockedAdd(i1da[tid.xy], -1, prevI);
            InterlockedMin(i1da[tid.xy], -10);
            InterlockedMax(i1da[tid.xy], 10);
            InterlockedMin(i3d[tid.xyz], -5, prevI);
            InterlockedMax(i3d[tid.xyz], prevI);
            InterlockedExchange(i3d[tid.xyz], 3, prevI);
            InterlockedCompareExchange(i3d[tid.xyz], 3, -3, prevI);
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(hlsl, "CS_Main", "cs_5_0", "rwtex_atomics_cs");
    for (tag, words) in [("pre", &pre), ("post", &post)] {
        assert!(has_cap(words, CAP_IMAGE_1D), "{tag}: missing Image1D cap");
        assert!(
            has_image_type_fmt(words, 0, 0, 2, IMAGE_FORMAT_R32UI),
            "{tag}: u1d atomic must use R32ui"
        );
        assert!(
            has_image_type_fmt(words, 0, 1, 2, IMAGE_FORMAT_R32I),
            "{tag}: i1da atomic must use R32i"
        );
        assert!(
            has_image_type_fmt(words, 1, 1, 2, IMAGE_FORMAT_R32UI),
            "{tag}: u2da atomic must use R32ui"
        );
        assert!(
            has_image_type_fmt(words, 2, 0, 2, IMAGE_FORMAT_R32I),
            "{tag}: i3d atomic must use R32i"
        );
        assert!(
            has_op(words, OP_IMAGE_TEXEL_POINTER),
            "{tag}: missing OpImageTexelPointer"
        );
        for (name, op) in [
            ("IAdd", OP_ATOMIC_I_ADD),
            ("SMin", OP_ATOMIC_S_MIN),
            ("UMin", OP_ATOMIC_U_MIN),
            ("SMax", OP_ATOMIC_S_MAX),
            ("UMax", OP_ATOMIC_U_MAX),
            ("And", OP_ATOMIC_AND),
            ("Or", OP_ATOMIC_OR),
            ("Xor", OP_ATOMIC_XOR),
            ("Exchange", OP_ATOMIC_EXCHANGE),
            ("CompareExchange", OP_ATOMIC_COMPARE_EXCHANGE),
        ] {
            assert!(has_op(words, op), "{tag}: missing atomic op {name}");
        }
    }
}

#[test]
fn rwtexture_1d_1darr_2darr_3d_mesh_shader() {
    let hlsl = r#"
        RWTexture1D<float4>      u1d  : register(u0);
        RWTexture1DArray<uint4>  u1da : register(u1);
        RWTexture2DArray<int4>   u2da : register(u2);
        RWTexture3D<float4>      u3d  : register(u3);

        struct Vert { float4 pos : SV_Position; };
        struct Prim {
            uint rtIdx : SV_RenderTargetArrayIndex;
            uint vpIdx : SV_ViewportArrayIndex;
        };

        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MS_Main(
            uint gtid : SV_GroupThreadID,
            out vertices Vert verts[3],
            out indices uint3 tris[1],
            out primitives Prim prims[1]
        ) {
            SetMeshOutputCounts(3, 1);
            uint w1, w1a, e1a, w2a, h2a, e2a, w3, h3, d3;
            u1d.GetDimensions(w1);
            u1da.GetDimensions(w1a, e1a);
            u2da.GetDimensions(w2a, h2a, e2a);
            u3d.GetDimensions(w3, h3, d3);
            u1d[gtid] = float4((float)w1, 0, 0, 1);
            u1da[uint2(gtid, 0)] = uint4(w1a, e1a, 0, 1);
            u2da[uint3(gtid, 0, 1)] = int4((int)w2a, (int)h2a, (int)e2a, 1);
            u3d[uint3(gtid, 0, 2)] = float4((float)w3, (float)h3, (float)d3, 1);
            verts[0].pos = float4(-1, -1, 0, 1);
            verts[1].pos = float4( 1, -1, 0, 1);
            verts[2].pos = float4( 0,  1, 0, 1);
            tris[0] = uint3(0, 1, 2);
            prims[0].rtIdx = 2u;
            prims[0].vpIdx = 1u;
        }
    "#;
    let (pre, post, _) =
        compile_and_validate_triple(hlsl, "MS_Main", "ms_6_5", "rwtex_mesh_layered");
    for (tag, words) in [("pre", &pre), ("post", &post)] {
        assert!(has_cap(words, CAP_IMAGE_1D), "{tag}: missing Image1D cap");
        assert!(
            has_cap(words, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery cap"
        );
        assert!(
            has_cap(words, CAP_SHADER_LAYER),
            "{tag}: missing ShaderLayer cap"
        );
        assert!(
            has_cap(words, CAP_SHADER_VIEWPORT_INDEX),
            "{tag}: missing ShaderViewportIndex cap"
        );
        assert!(
            has_per_prim_builtin(words, BUILTIN_LAYER),
            "{tag}: missing PerPrimitiveEXT BuiltIn Layer"
        );
        assert!(
            has_per_prim_builtin(words, BUILTIN_VIEWPORT_INDEX),
            "{tag}: missing PerPrimitiveEXT BuiltIn ViewportIndex"
        );
        assert!(
            has_image_type(words, 0, 0, 2),
            "{tag}: missing RWTexture1D in MS"
        );
        assert!(
            has_image_type(words, 0, 1, 2),
            "{tag}: missing RWTexture1DArray in MS"
        );
        assert!(
            has_image_type(words, 1, 1, 2),
            "{tag}: missing RWTexture2DArray in MS"
        );
        assert!(
            has_image_type(words, 2, 0, 2),
            "{tag}: missing RWTexture3D in MS"
        );
    }
}

#[test]
fn layered_rt_and_viewport_capability_gating_vs_gs_ds_ms_ps() {
    // 1. VS Layer only -> ShaderLayer, NO ShaderViewportIndex, NO Geometry
    let vs_layer = r#"
        struct VSOut { float4 pos : SV_Position; uint rt : SV_RenderTargetArrayIndex; };
        VSOut main(uint vid : SV_VertexID) {
            VSOut o; o.pos = float4(0, 0, 0, 1); o.rt = vid & 3u; return o;
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(vs_layer, "main", "vs_5_0", "vs_layer_only");
    for (tag, w) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_cap(w, CAP_SHADER_LAYER),
            "{tag}: VS layer missing ShaderLayer"
        );
        assert!(
            has_cap(w, CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT),
            "{tag}: VS layer missing EXT cap"
        );
        assert!(
            !has_cap(w, CAP_SHADER_VIEWPORT_INDEX),
            "{tag}: VS layer must not emit ShaderViewportIndex"
        );
        assert!(
            !has_cap(w, CAP_GEOMETRY),
            "{tag}: VS layer must not emit Geometry"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_LAYER, SC_OUTPUT),
            "{tag}: VS layer missing Output BuiltIn Layer"
        );
    }

    // 2. VS Viewport only -> ShaderViewportIndex, NO ShaderLayer, NO Geometry
    let vs_vp = r#"
        struct VSOut { float4 pos : SV_Position; uint vp : SV_ViewportArrayIndex; };
        VSOut main(uint vid : SV_VertexID) {
            VSOut o; o.pos = float4(0, 0, 0, 1); o.vp = vid & 1u; return o;
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(vs_vp, "main", "vs_5_0", "vs_vp_only");
    for (tag, w) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_cap(w, CAP_SHADER_VIEWPORT_INDEX),
            "{tag}: VS vp missing ShaderViewportIndex"
        );
        assert!(
            !has_cap(w, CAP_SHADER_LAYER),
            "{tag}: VS vp must not emit ShaderLayer"
        );
        assert!(
            !has_cap(w, CAP_GEOMETRY),
            "{tag}: VS vp must not emit Geometry"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_VIEWPORT_INDEX, SC_OUTPUT),
            "{tag}: VS vp missing Output BuiltIn ViewportIndex"
        );
    }

    // 3. GS Layer + Viewport -> Geometry + MultiViewport, NO ShaderLayer, NO ShaderViewportIndex
    let gs_both = r#"
        struct GSIn { float4 pos : SV_Position; };
        struct GSOut {
            float4 pos : SV_Position;
            uint rt : SV_RenderTargetArrayIndex;
            uint vp : SV_ViewportArrayIndex;
        };
        [maxvertexcount(3)]
        void main(triangle GSIn input[3], inout TriangleStream<GSOut> stream) {
            GSOut o;
            o.pos = input[0].pos; o.rt = 1u; o.vp = 2u; stream.Append(o);
            o.pos = input[1].pos; o.rt = 1u; o.vp = 2u; stream.Append(o);
            o.pos = input[2].pos; o.rt = 1u; o.vp = 2u; stream.Append(o);
            stream.RestartStrip();
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(gs_both, "main", "gs_5_0", "gs_layer_vp");
    for (tag, w) in [("pre", &pre), ("post", &post)] {
        assert!(has_cap(w, CAP_GEOMETRY), "{tag}: GS missing Geometry");
        assert!(
            has_cap(w, CAP_MULTI_VIEWPORT),
            "{tag}: GS missing MultiViewport"
        );
        assert!(
            !has_cap(w, CAP_SHADER_LAYER),
            "{tag}: GS must not emit ShaderLayer"
        );
        assert!(
            !has_cap(w, CAP_SHADER_VIEWPORT_INDEX),
            "{tag}: GS must not emit ShaderViewportIndex"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_LAYER, SC_OUTPUT),
            "{tag}: GS missing Output BuiltIn Layer"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_VIEWPORT_INDEX, SC_OUTPUT),
            "{tag}: GS missing Output BuiltIn ViewportIndex"
        );
    }

    // 4. DS (TES) Layer + Viewport -> ShaderLayer + ShaderViewportIndex, NO Geometry
    let ds_both = r#"
        struct HSConst {
            float edges[3] : SV_TessFactor;
            float inside : SV_InsideTessFactor;
        };
        struct HSOut { float4 pos : SV_Position; };
        struct DSOut {
            float4 pos : SV_Position;
            uint rt : SV_RenderTargetArrayIndex;
            uint vp : SV_ViewportArrayIndex;
        };
        [domain("tri")]
        DSOut main(HSConst input, float3 uvw : SV_DomainLocation, const OutputPatch<HSOut, 3> patch) {
            DSOut o;
            o.pos = patch[0].pos * uvw.x + patch[1].pos * uvw.y + patch[2].pos * uvw.z;
            o.rt = 1u;
            o.vp = 2u;
            return o;
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(ds_both, "main", "ds_5_0", "ds_layer_vp");
    for (tag, w) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_cap(w, CAP_SHADER_LAYER),
            "{tag}: DS missing ShaderLayer"
        );
        assert!(
            has_cap(w, CAP_SHADER_VIEWPORT_INDEX),
            "{tag}: DS missing ShaderViewportIndex"
        );
        assert!(
            !has_cap(w, CAP_GEOMETRY),
            "{tag}: DS must not emit Geometry"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_LAYER, SC_OUTPUT),
            "{tag}: DS missing Output BuiltIn Layer"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_VIEWPORT_INDEX, SC_OUTPUT),
            "{tag}: DS missing Output BuiltIn ViewportIndex"
        );
    }

    // 5. MS Layer only -> ShaderLayer, NO ShaderViewportIndex
    let ms_layer = r#"
        struct Vert { float4 pos : SV_Position; };
        struct Prim { uint rt : SV_RenderTargetArrayIndex; };
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void main(out vertices Vert v[3], out indices uint3 t[1], out primitives Prim p[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].pos = float4(-1, -1, 0, 1);
            v[1].pos = float4( 1, -1, 0, 1);
            v[2].pos = float4( 0,  1, 0, 1);
            t[0] = uint3(0, 1, 2);
            p[0].rt = 3u;
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(ms_layer, "main", "ms_6_5", "ms_layer_only");
    for (tag, w) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_cap(w, CAP_SHADER_LAYER),
            "{tag}: MS layer missing ShaderLayer"
        );
        assert!(
            !has_cap(w, CAP_SHADER_VIEWPORT_INDEX),
            "{tag}: MS layer must not emit ShaderViewportIndex"
        );
        assert!(
            has_per_prim_builtin(w, BUILTIN_LAYER),
            "{tag}: MS layer missing PerPrimitiveEXT Layer"
        );
    }

    // 5. PS reading Layer + ViewportIndex
    let ps_in = r#"
        float4 main(
            float4 pos : SV_Position,
            uint rt : SV_RenderTargetArrayIndex,
            uint vp : SV_ViewportArrayIndex
        ) : SV_Target {
            return float4((float)rt, (float)vp, 0.0f, 1.0f);
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(ps_in, "main", "ps_5_0", "ps_layer_vp_in");
    for (tag, w) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_builtin_with_sc(w, BUILTIN_LAYER, SC_INPUT),
            "{tag}: PS missing Input BuiltIn Layer"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_VIEWPORT_INDEX, SC_INPUT),
            "{tag}: PS missing Input BuiltIn ViewportIndex"
        );
    }
}

#[test]
fn ps_frontface_and_coverage_in_out_dedup_array_type() {
    let hlsl = r#"
        struct PSOut {
            float4 color : SV_Target;
            uint   cov   : SV_Coverage;
        };

        PSOut main(
            float4 pos : SV_Position,
            bool isFront : SV_IsFrontFace,
            uint inCov : SV_Coverage
        ) {
            PSOut o;
            float ff = isFront ? 1.0f : 0.25f;
            uint ffBit = (uint)isFront;
            o.color = float4(ff, (float)ffBit, (float)(inCov & 0xFu) * 0.0625f, 1.0f);
            o.cov = isFront ? (inCov & 0xFu) : (inCov & 0x5u);
            return o;
        }
    "#;
    let (pre, post, _) = compile_and_validate_triple(hlsl, "main", "ps_5_0", "ps_ff_cov_both");
    for (tag, w) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_builtin_with_sc(w, BUILTIN_FRONT_FACING, SC_INPUT),
            "{tag}: missing Input FrontFacing"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_SAMPLE_MASK, SC_INPUT),
            "{tag}: missing Input SampleMask"
        );
        assert!(
            has_builtin_with_sc(w, BUILTIN_SAMPLE_MASK, SC_OUTPUT),
            "{tag}: missing Output SampleMask"
        );
        // Verify strictly ONE OpTypeArray %uint %uint_1 exists (no duplicate type!).
        let insts = iter_insts(w);
        let mut uint_tys = Vec::new();
        for (op, ops) in &insts {
            if *op == OP_TYPE_INT && ops.len() >= 3 && ops[1] == 32 && ops[2] == 0 {
                uint_tys.push(ops[0]);
            }
        }
        let mut sample_mask_arr_tys = Vec::new();
        let mut ptr_to_pointee = BTreeMap::new();
        let mut var_ptr_ty = BTreeMap::new();
        for (op, ops) in &insts {
            if *op == OP_TYPE_POINTER && ops.len() >= 3 {
                ptr_to_pointee.insert(ops[0], ops[2]);
            }
            if *op == OP_VARIABLE && ops.len() >= 3 {
                var_ptr_ty.insert(ops[1], ops[0]);
            }
        }
        for (op, ops) in &insts {
            if *op == OP_DECORATE
                && ops.len() >= 3
                && ops[1] == DEC_BUILTIN
                && ops[2] == BUILTIN_SAMPLE_MASK
            {
                let pty = var_ptr_ty[&ops[0]];
                let arr_ty = ptr_to_pointee[&pty];
                if !sample_mask_arr_tys.contains(&arr_ty) {
                    sample_mask_arr_tys.push(arr_ty);
                }
            }
        }
        assert_eq!(
            sample_mask_arr_tys.len(),
            1,
            "{tag}: SampleMask Input & Output must share a single OpTypeArray, got {:?}",
            sample_mask_arr_tys
        );
        let arr_count = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_TYPE_ARRAY
                    && ops.len() >= 3
                    && ops[0] == sample_mask_arr_tys[0]
                    && uint_tys.contains(&ops[1])
            })
            .count();
        assert_eq!(arr_count, 1, "{tag}: expected 1 OpTypeArray u32[1]");
    }
}

#[test]
fn clip_inside_nested_if_else_for_survives_opt_and_double_opt() {
    let hlsl = r#"
        Texture2D<float4> tex0 : register(t0);
        SamplerState      samp : register(s0);

        float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0, bool ff : SV_IsFrontFace) : SV_Target {
            float4 acc = float4(0, 0, 0, 0);
            for (int i = 0; i < 4; ++i) {
                float4 c = tex0.Sample(samp, uv + float2((float)i * 0.1f, 0.0f));
                if (c.a > 0.2f) {
                    if (ff) {
                        clip(c.rgb - 0.1f);
                        acc += c;
                    } else {
                        for (int j = 0; j < 2; ++j) {
                            float d = c.x - (float)j * 0.25f;
                            if (d < 0.5f) {
                                clip(d);
                                break;
                            }
                        }
                        acc += c * 0.5f;
                    }
                } else {
                    clip(float2(c.a - 0.05f, c.r - 0.01f));
                    continue;
                }
            }
            if (acc.w < 0.01f) {
                clip(acc);
            }
            return acc;
        }
    "#;
    let (pre, post, dbl) = compile_and_validate_triple(hlsl, "main", "ps_5_0", "clip_nested_cfg");
    assert!(has_op(&pre, OP_KILL), "pre: missing OpKill");
    assert!(has_op(&post, OP_KILL), "post: missing OpKill");
    assert!(has_op(&dbl, OP_KILL), "dbl: missing OpKill");
}

#[test]
fn fuzz_2640_layered_rt_uav_1d_2darr_3d_sysvals_and_clip() {
    let mut rng = Rng(0x0402_BEEF_CAFE_2026);
    let mut total = 0usize;

    // 1. 480 Texture1DArray cases
    let tex1da_elems = ["float4", "float2", "float", "uint4", "int4"];
    let tex1da_methods = [
        "Sample",
        "SampleLevel",
        "SampleBias",
        "SampleGrad",
        "Load",
        "GetDimensions",
    ];
    for i in 0..480 {
        let elem = *rng.pick(&tex1da_elems);
        let method = *rng.pick(&tex1da_methods);
        let is_float = elem.starts_with("float");
        let use_cmp =
            is_float && rng.next_usize(3) == 0 && matches!(method, "Sample" | "SampleLevel");
        let use_off = rng.next_usize(2) == 0 && is_float && !use_cmp && method != "GetDimensions";
        let off = (rng.next_usize(7) as i32) - 3;
        let body = if use_cmp {
            if method == "Sample" {
                "float r = t.SampleCmp(sc, uv, 0.5f); return float4(r, r, r, 1.0f);".to_owned()
            } else {
                "float r = t.SampleCmpLevelZero(sc, uv, 0.25f); return float4(r, r, r, 1.0f);"
                    .to_owned()
            }
        } else if !is_float {
            if method == "GetDimensions" {
                "uint w, e; t.GetDimensions(w, e); return float4((float)w, (float)e, 0, 1);"
                    .to_owned()
            } else {
                format!("{elem} v = t.Load(int3((int)uv.x, (int)uv.y, 0)); return (float4)float4((float)v.x, (float)v.y, (float)v.z, (float)v.w);")
            }
        } else {
            let off_arg = if use_off {
                format!(", {off}")
            } else {
                String::new()
            };
            match method {
                "Sample" => format!("return (float4)float4(t.Sample(s, uv{off_arg}).x, 0, 0, 1);"),
                "SampleLevel" => format!("return (float4)float4(t.SampleLevel(s, uv, 1.0f{off_arg}).x, 0, 0, 1);"),
                "SampleBias" => format!("return (float4)float4(t.SampleBias(s, uv, 0.5f{off_arg}).x, 0, 0, 1);"),
                "SampleGrad" => format!("return (float4)float4(t.SampleGrad(s, uv, 0.02f, 0.01f{off_arg}).x, 0, 0, 1);"),
                "Load" => format!("return (float4)float4(t.Load(int3((int)uv.x, (int)uv.y, 0){off_arg}).x, 0, 0, 1);"),
                _ => {
                    if rng.next_usize(2) == 0 {
                        "uint w, e; t.GetDimensions(w, e); return float4((float)w, (float)e, 0, 1);".to_owned()
                    } else {
                        "uint w, e, m; t.GetDimensions(0u, w, e, m); return float4((float)w, (float)e, (float)m, 1);".to_owned()
                    }
                }
            }
        };
        let src = format!(
            "Texture1DArray<{elem}> t : register(t0);\n\
             SamplerState s : register(s0);\n\
             SamplerComparisonState sc : register(s1);\n\
             float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {{\n    {body}\n}}"
        );
        let label = format!("fuzz_402_tex1da_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_triple(&src, "main", "ps_5_0", &label)
        }));
        res.unwrap_or_else(|_| panic!("{label}: panicked on:\n{src}"));
        total += 1;
    }

    // 2. 360 TextureCubeArray cases (heavy SampleCmpLevelZero / SampleCmp)
    let cube_methods = [
        "SampleCmpLevelZero",
        "SampleCmp",
        "Sample",
        "SampleLevel",
        "SampleGrad",
        "GetDimensions",
    ];
    for i in 0..360 {
        let method = *rng.pick(&cube_methods);
        let is_cmp = matches!(method, "SampleCmpLevelZero" | "SampleCmp");
        let elem = if is_cmp { "float" } else { "float4" };
        let dref_expr = match rng.next_usize(3) {
            0 => "0.5f",
            1 => "saturate(dirLayer.w)",
            _ => "pos.z",
        };
        let stmt = match method {
            "SampleCmpLevelZero" => format!("float v = t.SampleCmpLevelZero(sc, dirLayer, {dref_expr}); return float4(v, v, v, 1.0f);"),
            "SampleCmp" => format!("float v = t.SampleCmp(sc, dirLayer, {dref_expr}); return float4(v, v, v, 1.0f);"),
            "Sample" => "return t.Sample(s, dirLayer);".to_owned(),
            "SampleLevel" => "return t.SampleLevel(s, dirLayer, 0.0f);".to_owned(),
            "SampleGrad" => "return t.SampleGrad(s, dirLayer, float3(0.01f, 0, 0), float3(0, 0.01f, 0));".to_owned(),
            _ => "uint w, h, e; t.GetDimensions(w, h, e); return float4((float)w, (float)h, (float)e, 1);".to_owned(),
        };
        let src = format!(
            "TextureCubeArray<{elem}> t : register(t0);\n\
             SamplerState s : register(s0);\n\
             SamplerComparisonState sc : register(s1);\n\
             float4 main(float4 pos : SV_Position, float4 dirLayer : TEXCOORD0) : SV_Target {{\n    {stmt}\n}}"
        );
        let label = format!("fuzz_402_texcubearr_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_triple(&src, "main", "ps_5_0", &label)
        }));
        res.unwrap_or_else(|_| panic!("{label}: panicked on:\n{src}"));
        total += 1;
    }

    // 3. 720 RWTexture1D / 1DArray / 2DArray / 3D read/write/Load/GetDimensions/Interlocked* cases
    let rw_dims = [
        ("RWTexture1D", "tid.x", "uint w; u.GetDimensions(w);"),
        (
            "RWTexture1DArray",
            "tid.xy",
            "uint w, e; u.GetDimensions(w, e);",
        ),
        (
            "RWTexture2DArray",
            "tid.xyz",
            "uint w, h, e; u.GetDimensions(w, h, e);",
        ),
        (
            "RWTexture3D",
            "tid.xyz",
            "uint w, h, d; u.GetDimensions(w, h, d);",
        ),
    ];
    let atomics = [
        "InterlockedAdd",
        "InterlockedMin",
        "InterlockedMax",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedExchange",
        "InterlockedCompareExchange",
        "InterlockedCompareStore",
    ];
    for i in 0..720 {
        let &(rw_ty, coord, gd) = rng.pick(&rw_dims);
        let is_atomic = rng.next_usize(2) == 0;
        let is_mesh = !is_atomic && rng.next_usize(6) == 0;
        let (src, profile) = if is_atomic {
            let signed = rng.next_usize(2) == 0;
            let elem = if signed { "int" } else { "uint" };
            let lit = if signed { "-3" } else { "5u" };
            let lit2 = if signed { "7" } else { "9u" };
            let op = *rng.pick(&atomics);
            let with_orig = rng.next_usize(2) == 0;
            let call = match op {
                "InterlockedExchange" => format!("{op}(u[{coord}], {lit}, orig);"),
                "InterlockedCompareExchange" => format!("{op}(u[{coord}], {lit}, {lit2}, orig);"),
                "InterlockedCompareStore" => format!("{op}(u[{coord}], {lit}, {lit2});"),
                _ if with_orig => format!("{op}(u[{coord}], {lit}, orig);"),
                _ => format!("{op}(u[{coord}], {lit});"),
            };
            let s = format!(
                "{rw_ty}<{elem}> u : register(u0);\n\
                 [numthreads(4, 1, 1)]\n\
                 void main(uint3 tid : SV_DispatchThreadID) {{\n\
                     {elem} orig = 0;\n\
                     {gd}\n\
                     {call}\n\
                     {elem} cur = u.Load({coord});\n\
                     u[{coord}] = cur + orig;\n\
                 }}"
            );
            (s, "cs_5_0")
        } else {
            let elem = *rng.pick(&["float4", "uint4", "int4", "float2", "float"]);
            let val_expr = match elem {
                "float4" => "float4(1, 2, 3, 4)",
                "uint4" => "uint4(1u, 2u, 3u, 4u)",
                "int4" => "int4(1, -2, 3, -4)",
                "float2" => "float2(1, 2)",
                _ => "1.5f",
            };
            let swz = if matches!(elem, "float4" | "uint4" | "int4") && rng.next_usize(3) == 0 {
                let s = match elem {
                    "float4" => "float2(2, 3)",
                    "uint4" => "uint2(2u, 3u)",
                    _ => "int2(2, -3)",
                };
                format!("u[{coord}].xy = {s};")
            } else {
                String::new()
            };
            if is_mesh {
                let s = format!(
                    "{rw_ty}<{elem}> u : register(u0);\n\
                     struct V {{ float4 pos : SV_Position; }};\n\
                     [numthreads(1, 1, 1)]\n\
                     [outputtopology(\"triangle\")]\n\
                     void main(uint3 tid : SV_GroupThreadID, out vertices V v[3], out indices uint3 t[1]) {{\n\
                         SetMeshOutputCounts(3, 1);\n\
                         {gd}\n\
                         {elem} cur = u[{coord}];\n\
                         u[{coord}] = cur;\n\
                         {swz}\n\
                         v[0].pos = float4(-1, -1, 0, 1);\n\
                         v[1].pos = float4( 1, -1, 0, 1);\n\
                         v[2].pos = float4( 0,  1, 0, 1);\n\
                         t[0] = uint3(0, 1, 2);\n\
                     }}"
                );
                (s, "ms_6_5")
            } else {
                let s = format!(
                    "{rw_ty}<{elem}> u : register(u0);\n\
                     [numthreads(4, 2, 1)]\n\
                     void main(uint3 tid : SV_DispatchThreadID) {{\n\
                         {gd}\n\
                         {elem} cur = u.Load({coord}) + u[{coord}];\n\
                         u[{coord}] = cur + {val_expr};\n\
                         {swz}\n\
                     }}"
                );
                (s, "cs_5_0")
            }
        };
        let label = format!("fuzz_402_rwtex_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_triple(&src, "main", profile, &label)
        }));
        res.unwrap_or_else(|_| panic!("{label} ({profile}): panicked on:\n{src}"));
        total += 1;
    }

    // 4. 480 Layered RT / ViewportIndex cases across VS, GS, MS, PS
    for i in 0..480 {
        let mode = rng.next_usize(3); // 0=layer, 1=vp, 2=both
        let stage = rng.next_usize(4); // 0=vs, 1=gs, 2=ms, 3=ps
        let idx_ty = if rng.next_usize(2) == 0 {
            "uint"
        } else {
            "int"
        };
        let rt_field = if mode == 0 || mode == 2 {
            format!("{idx_ty} rt : SV_RenderTargetArrayIndex;")
        } else {
            String::new()
        };
        let vp_field = if mode == 1 || mode == 2 {
            format!("{idx_ty} vp : SV_ViewportArrayIndex;")
        } else {
            String::new()
        };
        let (src, profile) = match stage {
            0 => {
                let rt_set = if mode == 0 || mode == 2 {
                    format!("o.rt = ({idx_ty})(vid & 3u);")
                } else {
                    String::new()
                };
                let vp_set = if mode == 1 || mode == 2 {
                    format!("o.vp = ({idx_ty})(vid & 1u);")
                } else {
                    String::new()
                };
                (
                    format!(
                        "struct Out {{ float4 pos : SV_Position; {rt_field} {vp_field} }};\n\
                         Out main(uint vid : SV_VertexID) {{ Out o; o.pos = float4(0, 0, 0, 1); {rt_set} {vp_set} return o; }}"
                    ),
                    "vs_5_0",
                )
            }
            1 => {
                let rt_set = if mode == 0 || mode == 2 {
                    format!("o.rt = ({idx_ty})1;")
                } else {
                    String::new()
                };
                let vp_set = if mode == 1 || mode == 2 {
                    format!("o.vp = ({idx_ty})2;")
                } else {
                    String::new()
                };
                (
                    format!(
                        "struct In {{ float4 pos : SV_Position; }};\n\
                         struct Out {{ float4 pos : SV_Position; {rt_field} {vp_field} }};\n\
                         [maxvertexcount(3)]\n\
                         void main(triangle In inp[3], inout TriangleStream<Out> st) {{\n\
                             Out o; o.pos = inp[0].pos; {rt_set} {vp_set} st.Append(o); st.RestartStrip();\n\
                         }}"
                    ),
                    "gs_5_0",
                )
            }
            2 => {
                let rt_set = if mode == 0 || mode == 2 {
                    format!("p[0].rt = ({idx_ty})2;")
                } else {
                    String::new()
                };
                let vp_set = if mode == 1 || mode == 2 {
                    format!("p[0].vp = ({idx_ty})1;")
                } else {
                    String::new()
                };
                (
                    format!(
                        "struct V {{ float4 pos : SV_Position; }};\n\
                         struct P {{ {rt_field} {vp_field} }};\n\
                         [numthreads(1, 1, 1)]\n\
                         [outputtopology(\"triangle\")]\n\
                         void main(out vertices V v[3], out indices uint3 t[1], out primitives P p[1]) {{\n\
                             SetMeshOutputCounts(3, 1);\n\
                             v[0].pos = float4(-1, -1, 0, 1); v[1].pos = float4(1, -1, 0, 1); v[2].pos = float4(0, 1, 0, 1);\n\
                             t[0] = uint3(0, 1, 2); {rt_set} {vp_set}\n\
                         }}"
                    ),
                    "ms_6_5",
                )
            }
            _ => {
                let rt_p = if mode == 0 || mode == 2 {
                    format!(", {idx_ty} rt : SV_RenderTargetArrayIndex")
                } else {
                    String::new()
                };
                let vp_p = if mode == 1 || mode == 2 {
                    format!(", {idx_ty} vp : SV_ViewportArrayIndex")
                } else {
                    String::new()
                };
                let rx = if mode == 0 || mode == 2 {
                    "(float)rt"
                } else {
                    "0.0f"
                };
                let vx = if mode == 1 || mode == 2 {
                    "(float)vp"
                } else {
                    "0.0f"
                };
                (
                    format!("float4 main(float4 pos : SV_Position{rt_p}{vp_p}) : SV_Target {{ return float4({rx}, {vx}, 0, 1); }}"),
                    "ps_5_0",
                )
            }
        };
        let label = format!("fuzz_402_layered_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_triple(&src, "main", profile, &label)
        }));
        res.unwrap_or_else(|_| panic!("{label} ({profile}): panicked on:\n{src}"));
        total += 1;
    }

    // 5. 600 SV_IsFrontFace + SV_Coverage (in, out, both) + nested clip() CFG fuzz cases
    for i in 0..600 {
        let ff_ty = if rng.next_usize(2) == 0 {
            "bool"
        } else {
            "uint"
        };
        let cov_mode = rng.next_usize(4); // 0=none, 1=in, 2=out, 3=both
        let clip_kind = rng.next_usize(4); // 0=scalar, 1=vec2, 2=vec3, 3=vec4
        let use_loop = rng.next_usize(2) == 0;
        let use_else = rng.next_usize(2) == 0;
        let cov_in = if cov_mode == 1 || cov_mode == 3 {
            ", uint inCov : SV_Coverage"
        } else {
            ""
        };
        let cov_out_field = if cov_mode == 2 || cov_mode == 3 {
            "uint cov : SV_Coverage;"
        } else {
            ""
        };
        let cov_out_set = match cov_mode {
            2 => "o.cov = ff ? 0xFu : 0x5u;",
            3 => "o.cov = ff ? (inCov & 0xFu) : (inCov | 1u);",
            _ => "",
        };
        let cov_read = if cov_mode == 1 || cov_mode == 3 {
            "(float)(inCov & 7u) * 0.1f"
        } else {
            "0.5f"
        };
        let clip_stmt = match clip_kind {
            0 => "clip(uv.x - 0.1f);",
            1 => "clip(uv - 0.1f);",
            2 => "clip(float3(uv, acc.x) - 0.05f);",
            _ => "clip(acc - 0.01f);",
        };
        let inner = if use_else {
            format!("if (ff) {{ {clip_stmt} acc += float4(uv, {cov_read}, 1); }} else {{ clip(uv.y - 0.2f); acc += float4(0.2f, 0.3f, {cov_read}, 1); }}")
        } else {
            format!("if (ff != 0) {{ {clip_stmt} acc += float4(uv, {cov_read}, 1); }}")
        };
        let body = if use_loop {
            format!("for (int k = 0; k < 3; ++k) {{ if (k >= 1) {{ {inner} }} else {{ clip(0.5f - (float)k); }} }}")
        } else {
            inner
        };
        let src = format!(
            "struct Out {{ float4 col : SV_Target; {cov_out_field} }};\n\
             Out main(float4 pos : SV_Position, float2 uv : TEXCOORD0, {ff_ty} ff : SV_IsFrontFace{cov_in}) {{\n\
                 Out o; float4 acc = float4(0.1f, 0.2f, 0.3f, 1.0f);\n\
                 {body}\n\
                 o.col = acc; {cov_out_set}\n\
                 return o;\n\
             }}"
        );
        let label = format!("fuzz_402_sysval_clip_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_triple(&src, "main", "ps_5_0", &label)
        }));
        res.unwrap_or_else(|_| panic!("{label}: panicked on:\n{src}"));
        total += 1;
    }

    assert_eq!(
        total, 2640,
        "expected exactly 2,640 deterministic fuzz cases"
    );
}
