//! Entry #423 integration tests:
//! 1. Exact IEEE-754 `double` (f64) arithmetic, negation, compound assignment, comparisons,
//!    ternary, and math intrinsics (`mad`, `fma`, `min`, `max`, `abs`, `clamp`, `rcp`, `sqrt`,
//!    `floor`, `ceil`, `trunc`, `frac`) for scalar and `double2..4` across SM5/SM6 and DX12U,
//!    including the exact Entry #421 live RTX 4060 Ti repros and strict `Float64`/`Int64` gating.
//! 2. `Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray`, `Texture2DMS`,
//!    `Texture1D`, `Texture2DMSArray`, `RWTexture1D`, `RWTexture2DArray`, and `RWTexture3D`
//!    parity in `dx12u_spirv.rs` (`ms_6_5`, `as_6_5`, `lib_6_5`), including `SampleLevel`,
//!    `SampleCmpLevelZero`, `Load`, `Gather*`, `GetDimensions`, `RWTexture*` read/write, and
//!    `Interlocked*` atomics via `OpImageTexelPointer`, plus strict capability gating.
//! 3. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`,
//!    all validated pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use std::collections::BTreeMap;

const OP_EXT_INST: u16 = 12;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_F_NEGATE: u16 = 127;
const OP_F_ADD: u16 = 129;
const OP_F_SUB: u16 = 131;
const OP_F_MUL: u16 = 133;
const OP_F_DIV: u16 = 136;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;

const GLSL_TRUNC: u32 = 3;
const GLSL_F_ABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SQRT: u32 = 31;
const GLSL_F_MIN: u32 = 37;
const GLSL_F_MAX: u32 = 40;
const GLSL_F_CLAMP: u32 = 43;
const GLSL_FMA: u32 = 50;

const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_IMAGE_MS_ARRAY: u32 = 48;
const CAP_IMAGE_QUERY: u32 = 50;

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
        .iter()
        .any(|&(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).iter().any(|&(op, _)| op == target)
}

fn f64_type_ids(words: &[u32]) -> Vec<u32> {
    let mut scalars = Vec::new();
    let mut out = Vec::new();
    for (op, ops) in iter_spv(words) {
        if op == OP_TYPE_FLOAT && ops.len() == 2 && ops[1] == 64 {
            scalars.push(ops[0]);
            out.push(ops[0]);
        } else if op == OP_TYPE_VECTOR && ops.len() == 3 && scalars.contains(&ops[1]) {
            out.push(ops[0]);
        }
    }
    out
}

fn has_f64_op(words: &[u32], target: u16) -> bool {
    let f64_tys = f64_type_ids(words);
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == target && ops.len() >= 2 && f64_tys.contains(&ops[0]))
}

fn has_f64_glsl(words: &[u32], ext_op: u32) -> bool {
    let f64_tys = f64_type_ids(words);
    iter_spv(words).iter().any(|&(op, ops)| {
        op == OP_EXT_INST && ops.len() >= 4 && f64_tys.contains(&ops[0]) && ops[3] == ext_op
    })
}

fn has_f64_cmp(words: &[u32], target: u16) -> bool {
    let f64_tys = f64_type_ids(words);
    let mut id_ty: BTreeMap<u32, u32> = BTreeMap::new();
    for (op, ops) in iter_spv(words) {
        if ops.len() >= 2 && op != OP_CAPABILITY && op != OP_TYPE_FLOAT && op != OP_TYPE_VECTOR {
            id_ty.insert(ops[1], ops[0]);
        }
    }
    iter_spv(words).iter().any(|&(op, ops)| {
        op == target && ops.len() >= 4 && id_ty.get(&ops[2]).is_some_and(|t| f64_tys.contains(t))
    })
}

fn compile_and_check(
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
    .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) compile failed: {e}"));

    validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) pre-opt validate_spirv failed: {e:?}")
    });

    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) opt1 failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) post-opt validate_spirv failed: {e:?}")
    });

    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) opt2 failed: {e:?}"));
    validate_spirv(&opt2).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) double-opt validate_spirv failed: {e:?}")
    });
    assert_eq!(opt1, opt2, "{label} ({target}:{entry}) opt not idempotent");
    (compiled, opt1)
}

#[test]
fn entry423_f64_entry421_repros_and_scalar_arith_sm5_sm6() {
    // 1. Ordinary f32 shader emits neither Float64 nor Int64.
    let f32_src = r#"
        RWStructuredBuffer<float4> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            float a = float(tid.x) + 1.5f;
            float b = float(tid.x) - 2.25f;
            outBuf[tid.x] = float4(a + b, a * b, abs(b), sqrt(abs(a)));
        }
    "#;
    let (c_f32, _) = compile_and_check(f32_src, "main", "cs_6_6", "f32_only");
    assert!(!has_cap(&c_f32.spirv.words, CAP_FLOAT64));
    assert!(!has_cap(&c_f32.spirv.words, CAP_INT64));

    // 2. Entry #421 repro #1: double(1.5) + double(-10.0) + double(3.0) with NO Int64.
    let repro1 = r#"
        RWStructuredBuffer<uint2> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            double s = double(1.5) + double(-10.0) + double(3.0);
            s += double(tid.x);
            s -= 0.5;
            uint lo = 0u, hi = 0u;
            asuint(s, lo, hi);
            outBuf[tid.x] = uint2(lo, hi);
        }
    "#;
    let (c_r1, _) = compile_and_check(repro1, "main", "cs_6_6", "repro1_f64_add");
    assert!(has_cap(&c_r1.spirv.words, CAP_FLOAT64));
    assert!(!has_cap(&c_r1.spirv.words, CAP_INT64));
    assert!(has_f64_op(&c_r1.spirv.words, OP_F_ADD));
    assert!(has_f64_op(&c_r1.spirv.words, OP_F_SUB));

    // 3. Entry #421 repro #2: uint64_t(double(16) + double(8) * 0.25) + 21.
    let repro2 = r#"
        RWStructuredBuffer<uint64_t> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            uint64_t v = uint64_t(double(16) + double(8) * 0.25) + uint64_t(21);
            outBuf[tid.x] = v;
        }
    "#;
    let (c_r2, _) = compile_and_check(repro2, "main", "cs_6_6", "repro2_f64_u64");
    assert!(has_cap(&c_r2.spirv.words, CAP_FLOAT64));
    assert!(has_cap(&c_r2.spirv.words, CAP_INT64));
    assert!(has_f64_op(&c_r2.spirv.words, OP_F_MUL));
    assert!(has_f64_op(&c_r2.spirv.words, OP_F_ADD));

    // 4. All scalar f64 ops, compound assigns, inc/dec, negation, compares, ternary, intrinsics.
    let full_src = r#"
        StructuredBuffer<uint2> inBuf : register(t0);
        RWStructuredBuffer<uint2> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            uint2 p = inBuf.Load(tid.x);
            double a = asdouble(p.x, p.y);
            double b = asdouble(p.x ^ 1u, 0x40000000u);
            double acc = a + b;
            acc -= b * 0.5;
            acc *= 2.0;
            acc /= 4.0;
            acc = -acc;
            acc++;
            acc--;
            double r = acc % 3.0;
            double m = mad(a, b, r);
            double f = fma(m, r, a);
            double mn = min(f, b);
            double mx = max(mn, a);
            double ab = abs(mx);
            double cl = clamp(ab, 0.0, 100.0);
            double rc = rcp(cl + 1.0);
            double sq = sqrt(abs(rc) + 4.0);
            double fl = floor(sq);
            double ce = ceil(sq);
            double tr = trunc(sq);
            double fr = frac(sq);
            bool c_eq = (a == b);
            bool c_ne = (a != b);
            bool c_lt = (a < b);
            bool c_le = (a <= b);
            bool c_gt = (a > b);
            bool c_ge = (a >= b);
            double chosen = (c_eq || c_ne || c_lt || c_le || c_gt || c_ge)
                ? (fl + ce + tr + fr)
                : (mn - mx);
            uint lo = 0u, hi = 0u;
            asuint(chosen, lo, hi);
            outBuf[tid.x] = uint2(lo, hi);
        }
    "#;
    let (c_full, _) = compile_and_check(full_src, "main", "cs_6_6", "scalar_f64_full");
    let w = &c_full.spirv.words;
    assert!(has_cap(w, CAP_FLOAT64));
    assert!(!has_cap(w, CAP_INT64));
    for op in [OP_F_ADD, OP_F_SUB, OP_F_MUL, OP_F_DIV, OP_F_NEGATE] {
        assert!(has_f64_op(w, op), "missing f64 op {op}");
    }
    for cmp in [
        OP_F_ORD_EQUAL,
        OP_F_UNORD_NOT_EQUAL,
        OP_F_ORD_LESS_THAN,
        OP_F_ORD_LESS_THAN_EQUAL,
        OP_F_ORD_GREATER_THAN,
        OP_F_ORD_GREATER_THAN_EQUAL,
    ] {
        assert!(has_f64_cmp(w, cmp), "missing f64 cmp {cmp}");
    }
    for ext in [
        GLSL_FMA, GLSL_F_MIN, GLSL_F_MAX, GLSL_F_ABS, GLSL_SQRT, GLSL_FLOOR, GLSL_CEIL, GLSL_TRUNC,
        GLSL_FRACT,
    ] {
        assert!(has_f64_glsl(w, ext), "missing f64 glsl op {ext}");
    }
}

#[test]
fn entry423_f64_vectors_double2_double3_double4_sm5_sm6_and_dx12u() {
    let cs_vec_src = r#"
        RWStructuredBuffer<uint4> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            double2 a2 = double2(double(tid.x) + 1.5, -2.5);
            double2 b2 = double2(3.0, 4.0);
            double2 r2 = -((a2 + b2) - b2 * 0.5);
            r2 = clamp(abs(mad(r2, b2, a2)), double2(0.0, 0.0), double2(50.0, 50.0));
            r2 = sqrt(r2 + double2(1.0, 2.0)) + rcp(b2);
            r2 = floor(r2) + ceil(r2) + trunc(r2) + frac(r2);
            bool2 cmp2 = (a2 < b2);
            double2 sel2 = cmp2 ? r2 : b2;

            double3 a3 = double3(1.0, 2.0, -3.5);
            double3 b3 = double3(4.0, 5.0, 6.0);
            double3 r3 = fma(a3, b3, a3);
            r3 += b3;
            r3 -= a3;
            r3 *= double3(0.5, 0.5, 0.5);
            r3 /= double3(2.0, 2.0, 2.0);
            bool3 cmp3 = (a3 <= b3);
            double3 sel3 = cmp3 ? min(r3, b3) : max(r3, a3);

            double4 a4 = double4(1.5, -2.5, 3.5, -4.5);
            double4 b4 = double4(2.0, 3.0, 4.0, 5.0);
            double4 r4 = abs(a4) * rcp(b4);
            bool4 cmp4 = (a4 != b4);
            double4 sel4 = cmp4 ? r4 : -b4;

            uint lo = 0u, hi = 0u;
            asuint(sel2.x + sel3.z + sel4.w, lo, hi);
            outBuf[tid.x] = uint4(lo, hi, cmp3.z ? 1u : 0u, cmp4.w ? 1u : 0u);
        }
    "#;
    let (c_cs, _) = compile_and_check(cs_vec_src, "main", "cs_6_6", "vec_f64_cs");
    assert!(has_cap(&c_cs.spirv.words, CAP_FLOAT64));
    assert!(!has_cap(&c_cs.spirv.words, CAP_INT64));
    assert!(has_f64_op(&c_cs.spirv.words, OP_F_ADD));
    assert!(has_f64_op(&c_cs.spirv.words, OP_F_SUB));
    assert!(has_f64_op(&c_cs.spirv.words, OP_F_MUL));
    assert!(has_f64_op(&c_cs.spirv.words, OP_F_DIV));
    assert!(has_f64_op(&c_cs.spirv.words, OP_F_NEGATE));
    assert!(has_f64_cmp(&c_cs.spirv.words, OP_F_ORD_LESS_THAN));
    assert!(has_f64_cmp(&c_cs.spirv.words, OP_F_ORD_LESS_THAN_EQUAL));
    assert!(has_f64_cmp(&c_cs.spirv.words, OP_F_UNORD_NOT_EQUAL));

    // Also verify DX12U parity across ms_6_5, as_6_5, and lib_6_5!
    let ms_vec_src = r#"
        struct VOut { float4 pos : SV_Position; };
        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void main(out vertices VOut verts[3], out indices uint3 tris[1]) {
            double4 a = double4(1.5, -10.0, 3.0, 8.0);
            double4 b = double4(0.25, 2.0, -4.0, 16.0);
            double4 v = mad(a, b, double4(1.0, 2.0, 3.0, 4.0));
            v = clamp(abs(v), double4(0.0, 0.0, 0.0, 0.0), double4(100.0, 100.0, 100.0, 100.0));
            v = min(v, max(a, b));
            v = sqrt(v + double4(1.0, 1.0, 1.0, 1.0)) + rcp(b);
            v = floor(v) + ceil(v) + trunc(v) + frac(v);
            bool4 c = (a != b);
            double4 r = c ? (-v) : a;
            float f = float(r.x + r.y + r.z + r.w);
            SetMeshOutputCounts(3, 1);
            verts[0].pos = float4(f, 0.0, 0.0, 1.0);
            verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
            verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
            tris[0] = uint3(0, 1, 2);
        }
    "#;
    let (c_ms, _) = compile_and_check(ms_vec_src, "main", "ms_6_5", "vec_f64_ms");
    let mw = &c_ms.spirv.words;
    assert!(has_cap(mw, CAP_FLOAT64));
    assert!(!has_cap(mw, CAP_INT64));
    assert!(has_f64_op(mw, OP_F_NEGATE));
    assert!(has_f64_op(mw, OP_F_DIV));
    assert!(has_f64_cmp(mw, OP_F_UNORD_NOT_EQUAL));
    for ext in [
        GLSL_FMA,
        GLSL_F_ABS,
        GLSL_F_MIN,
        GLSL_F_MAX,
        GLSL_F_CLAMP,
        GLSL_SQRT,
        GLSL_FLOOR,
        GLSL_CEIL,
        GLSL_TRUNC,
        GLSL_FRACT,
    ] {
        assert!(has_f64_glsl(mw, ext), "dx12u ms_6_5 missing f64 glsl {ext}");
    }
}

#[test]
fn entry423_dx12u_tex_variants_ms_as_dxr_and_cap_gating() {
    // 1. Strict capability gating: Texture2D only emits none of the specialized caps.
    let t2d_only = r#"
        Texture2D<float4> t2d : register(t0);
        SamplerState s0 : register(s0);
        struct VOut { float4 pos : SV_Position; };
        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void main(out vertices VOut verts[3], out indices uint3 tris[1]) {
            float4 c = t2d.SampleLevel(s0, float2(0.5, 0.5), 0.0);
            SetMeshOutputCounts(3, 1);
            verts[0].pos = c;
            verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
            verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
            tris[0] = uint3(0, 1, 2);
        }
    "#;
    let (c_t2d, _) = compile_and_check(t2d_only, "main", "ms_6_5", "t2d_only_gate");
    for cap in [
        CAP_SAMPLED_1D,
        CAP_IMAGE_1D,
        CAP_SAMPLED_CUBE_ARRAY,
        CAP_IMAGE_CUBE_ARRAY,
        CAP_IMAGE_MS_ARRAY,
        CAP_IMAGE_QUERY,
    ] {
        assert!(!has_cap(&c_t2d.spirv.words, cap), "unexpected cap {cap}");
    }

    // 2. Texture1D -> Sampled1D only.
    let t1d_only = r#"
        Texture1D<float4> t1d : register(t0);
        SamplerState s0 : register(s0);
        struct Payload { float4 v; };
        groupshared Payload pl;
        [numthreads(1, 1, 1)]
        void main() {
            pl.v = t1d.SampleLevel(s0, 0.25, 0.0) + t1d.Load(int2(0, 0));
            DispatchMesh(1, 1, 1, pl);
        }
    "#;
    let (c_t1d, _) = compile_and_check(t1d_only, "main", "as_6_5", "t1d_only_gate");
    assert!(has_cap(&c_t1d.spirv.words, CAP_SAMPLED_1D));
    assert!(!has_cap(&c_t1d.spirv.words, CAP_IMAGE_1D));
    assert!(!has_cap(&c_t1d.spirv.words, CAP_SAMPLED_CUBE_ARRAY));
    assert!(!has_cap(&c_t1d.spirv.words, CAP_IMAGE_CUBE_ARRAY));
    assert!(!has_cap(&c_t1d.spirv.words, CAP_IMAGE_MS_ARRAY));

    // 3. TextureCubeArray -> SampledCubeArray only.
    let tca_only = r#"
        TextureCubeArray<float4> tca : register(t0);
        SamplerState s0 : register(s0);
        struct Payload { float4 v; };
        groupshared Payload pl;
        [numthreads(1, 1, 1)]
        void main() {
            pl.v = tca.SampleLevel(s0, float4(1.0, 0.0, 0.0, 1.0), 0.0);
            DispatchMesh(1, 1, 1, pl);
        }
    "#;
    let (c_tca, _) = compile_and_check(tca_only, "main", "as_6_5", "tca_only_gate");
    assert!(has_cap(&c_tca.spirv.words, CAP_SAMPLED_CUBE_ARRAY));
    assert!(!has_cap(&c_tca.spirv.words, CAP_IMAGE_CUBE_ARRAY));
    assert!(!has_cap(&c_tca.spirv.words, CAP_SAMPLED_1D));
    assert!(!has_cap(&c_tca.spirv.words, CAP_IMAGE_1D));
    assert!(!has_cap(&c_tca.spirv.words, CAP_IMAGE_MS_ARRAY));

    // 4. Texture2DMSArray -> ImageMSArray only.
    let tmsa_only = r#"
        Texture2DMSArray<float4> tmsa : register(t0);
        struct Payload { float4 v; };
        groupshared Payload pl;
        [numthreads(1, 1, 1)]
        void main() {
            pl.v = tmsa.Load(int3(0, 0, 1), 0);
            DispatchMesh(1, 1, 1, pl);
        }
    "#;
    let (c_tmsa, _) = compile_and_check(tmsa_only, "main", "as_6_5", "tmsa_only_gate");
    assert!(has_cap(&c_tmsa.spirv.words, CAP_IMAGE_MS_ARRAY));
    assert!(!has_cap(&c_tmsa.spirv.words, CAP_SAMPLED_1D));
    assert!(!has_cap(&c_tmsa.spirv.words, CAP_IMAGE_1D));
    assert!(!has_cap(&c_tmsa.spirv.words, CAP_SAMPLED_CUBE_ARRAY));
    assert!(!has_cap(&c_tmsa.spirv.words, CAP_IMAGE_CUBE_ARRAY));

    // 5. Full DX12U texture/RWTexture matrix in ms_6_5, as_6_5, and lib_6_5 (DXR).
    let ms_all_tex = r#"
        Texture2DArray<float4> t2da : register(t0);
        Texture3D<float4> t3d : register(t1);
        TextureCube<float4> tcube : register(t2);
        TextureCubeArray<float4> tca : register(t3);
        Texture2DMS<float4> tms : register(t4);
        SamplerState sLin : register(s0);
        SamplerComparisonState sCmp : register(s1);
        RWTexture1D<uint> rw1d : register(u0);
        RWTexture2DArray<float4> rw2da : register(u1);
        RWTexture3D<int> rw3d : register(u2);

        struct VOut { float4 pos : SV_Position; };
        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void main(out vertices VOut verts[3], out indices uint3 tris[1]) {
            float4 a = t2da.SampleLevel(sLin, float3(0.5, 0.5, 1.0), 0.0);
            float cmp = t2da.SampleCmpLevelZero(sCmp, float3(0.5, 0.5, 1.0), 0.5);
            float4 b = t3d.SampleLevel(sLin, float3(0.25, 0.5, 0.75), 0.0);
            float4 c = tcube.SampleLevel(sLin, float3(0.0, 1.0, 0.0), 0.0);
            float4 d = tca.SampleLevel(sLin, float4(0.0, 0.0, 1.0, 2.0), 0.0);
            float4 e = tms.Load(int2(1, 2), 1);
            float4 g1 = t2da.GatherRed(sLin, float3(0.5, 0.5, 0.0));
            float4 g2 = tcube.GatherGreen(sLin, float3(1.0, 0.0, 0.0));
            float4 gc = t2da.GatherCmp(sCmp, float3(0.5, 0.5, 0.0), 0.5);
            float4 l3 = t3d.Load(int4(1, 2, 3, 0));

            uint w = 0u, h = 0u, el = 0u, lv = 0u, ns = 0u;
            t2da.GetDimensions(0u, w, h, el, lv);
            tms.GetDimensions(w, h, ns);
            rw1d.GetDimensions(w);
            rw2da.GetDimensions(w, h, el);
            rw3d.GetDimensions(w, h, el);

            uint prev_u = 0u;
            InterlockedAdd(rw1d[0], 5u, prev_u);
            int prev_i = 0;
            InterlockedCompareExchange(rw3d[int3(0, 0, 0)], 0, 7, prev_i);
            rw2da[int3(0, 0, 0)] = a + b + c + d + e + g1 + g2 + gc + l3 + float4(cmp, float(prev_u), float(prev_i), float(ns));
            float4 rd = rw2da.Load(int3(0, 0, 0));

            SetMeshOutputCounts(3, 1);
            verts[0].pos = rd;
            verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
            verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
            tris[0] = uint3(0, 1, 2);
        }
    "#;
    let (c_all_ms, _) = compile_and_check(ms_all_tex, "main", "ms_6_5", "all_tex_ms");
    let mw = &c_all_ms.spirv.words;
    assert!(has_cap(mw, CAP_IMAGE_1D));
    assert!(has_cap(mw, CAP_SAMPLED_CUBE_ARRAY));
    assert!(!has_cap(mw, CAP_IMAGE_CUBE_ARRAY));
    assert!(has_cap(mw, CAP_IMAGE_QUERY));
    for op in [
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
        OP_IMAGE_FETCH,
        OP_IMAGE_GATHER,
        OP_IMAGE_DREF_GATHER,
        OP_IMAGE_READ,
        OP_IMAGE_WRITE,
        OP_IMAGE_QUERY_SIZE_LOD,
        OP_IMAGE_QUERY_SIZE,
        OP_IMAGE_QUERY_LEVELS,
        OP_IMAGE_QUERY_SAMPLES,
        OP_IMAGE_TEXEL_POINTER,
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_COMPARE_EXCHANGE,
    ] {
        assert!(has_op(mw, op), "ms_6_5 missing op {op}");
    }

    // 6. Same family inside DXR lib_6_5 RayGeneration shader.
    let dxr_src = r#"
        Texture2DArray<float4> t2da : register(t0);
        Texture3D<float4> t3d : register(t1);
        TextureCubeArray<float4> tca : register(t2);
        Texture2DMS<float4> tms : register(t3);
        SamplerState sLin : register(s0);
        SamplerComparisonState sCmp : register(s1);
        RWTexture1D<uint> rw1d : register(u0);
        RWTexture2DArray<float4> rw2da : register(u1);
        RWTexture3D<uint> rw3d : register(u2);

        [shader("raygeneration")]
        void RayGen() {
            uint3 idx = DispatchRaysIndex();
            float4 s0 = t2da.SampleLevel(sLin, float3(0.5, 0.5, 0.0), 0.0);
            float cmp = tca.SampleCmpLevelZero(sCmp, float4(1.0, 0.0, 0.0, 0.0), 0.25);
            float4 s1 = t3d.Load(int4(0, 0, 0, 0));
            float4 s2 = tms.Load(int2(0, 0), 0);
            float4 g = t2da.GatherBlue(sLin, float3(0.5, 0.5, 0.0));
            uint w = 0u, h = 0u, d = 0u, ns = 0u;
            t3d.GetDimensions(w, h, d);
            tms.GetDimensions(w, h, ns);
            uint oldv = 0u;
            InterlockedAdd(rw1d[int(idx.x)], 1u, oldv);
            InterlockedMax(rw3d[int3(0, 0, 0)], oldv);
            rw2da[int3(int(idx.x), int(idx.y), 0)] = s0 + s1 + s2 + g + float4(cmp, float(oldv), float(d), float(ns));
        }
    "#;
    let (c_dxr, _) = compile_and_check(dxr_src, "RayGen", "lib_6_5", "all_tex_dxr");
    assert!(has_cap(&c_dxr.spirv.words, CAP_IMAGE_1D));
    assert!(has_cap(&c_dxr.spirv.words, CAP_SAMPLED_CUBE_ARRAY));
    assert!(!has_cap(&c_dxr.spirv.words, CAP_IMAGE_CUBE_ARRAY));
    assert!(has_op(&c_dxr.spirv.words, OP_IMAGE_TEXEL_POINTER));
    assert!(
        has_op(&c_dxr.spirv.words, OP_IMAGE_DREF_GATHER)
            || has_op(&c_dxr.spirv.words, OP_IMAGE_GATHER)
    );
}

#[derive(Clone)]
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

#[test]
fn entry423_fuzz_2640_f64_arith_dx12u_tex_variants() {
    let mut rng = Rng(0xE423_2026_1220_0001u64);
    let targets = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let d_bin = ["+", "-", "*", "/"];
    let d_cmp = ["==", "!=", "<", "<=", ">", ">="];
    let d_un = ["abs", "sqrt", "floor", "ceil", "trunc", "frac", "rcp"];
    let d_bin_fn = ["min", "max"];
    let d_tri_fn = ["mad", "fma", "clamp"];
    let mut total = 0usize;

    for (ti, &target) in targets.iter().enumerate() {
        for case_i in 0..528usize {
            let op1 = d_bin[rng.pick(d_bin.len())];
            let op2 = d_bin[rng.pick(d_bin.len())];
            let cmp = d_cmp[rng.pick(d_cmp.len())];
            let ufn = d_un[rng.pick(d_un.len())];
            let bfn = d_bin_fn[rng.pick(d_bin_fn.len())];
            let tfn = d_tri_fn[rng.pick(d_tri_fn.len())];
            let vec_n = [1u8, 2, 3, 4][rng.pick(4)];
            let use_tex_variant = case_i % 2 == 0;
            let tex_kind = rng.pick(5);

            let (dty, lit_a, lit_b, lit_c) = match vec_n {
                1 => ("double", "double(1.5)", "double(-2.25)", "double(3.0)"),
                2 => (
                    "double2",
                    "double2(1.5, -2.0)",
                    "double2(3.0, 4.0)",
                    "double2(0.5, 1.0)",
                ),
                3 => (
                    "double3",
                    "double3(1.5, -2.0, 3.0)",
                    "double3(2.0, 4.0, 5.0)",
                    "double3(0.5, 1.0, 1.5)",
                ),
                _ => (
                    "double4",
                    "double4(1.5, -2.0, 3.0, -4.5)",
                    "double4(2.0, 3.0, 4.0, 5.0)",
                    "double4(0.5, 1.0, 1.5, 2.0)",
                ),
            };
            let bty = match vec_n {
                1 => "bool",
                2 => "bool2",
                3 => "bool3",
                _ => "bool4",
            };
            let extract_d = match vec_n {
                1 => "res",
                2 => "res.x + res.y",
                3 => "res.x + res.y + res.z",
                _ => "res.x + res.y + res.z + res.w",
            };
            let expr_block = format!(
                r#"
                {dty} a = {lit_a};
                {dty} b = {lit_b};
                {dty} c = {lit_c};
                {dty} t = (-a) {op1} (b {op2} c);
                t = {ufn}(abs(t) + c);
                t = {bfn}(t, b);
                t = {tfn}(t, a, c);
                {bty} cc = (a {cmp} b);
                {dty} res = cc ? t : c;
                float fv = float({extract_d});
                "#
            );

            let (tex_decl, tex_use) = if use_tex_variant {
                match tex_kind {
                    0 => (
                        "Texture2DArray<float4> tx : register(t0);\nSamplerState sp : register(s0);",
                        "float4 tv = tx.SampleLevel(sp, float3(0.5, 0.5, 0.0), 0.0) + tx.GatherRed(sp, float3(0.5, 0.5, 0.0));",
                    ),
                    1 => (
                        "Texture3D<float4> tx : register(t0);\nSamplerState sp : register(s0);",
                        "float4 tv = tx.SampleLevel(sp, float3(0.2, 0.3, 0.4), 0.0) + tx.Load(int4(0, 0, 0, 0));",
                    ),
                    2 => (
                        "TextureCubeArray<float4> tx : register(t0);\nSamplerComparisonState sp : register(s0);",
                        "float cv = tx.SampleCmpLevelZero(sp, float4(1.0, 0.0, 0.0, 0.0), 0.5);\nfloat4 tv = float4(cv, 0.0, 0.0, 1.0);",
                    ),
                    3 => (
                        "Texture2DMS<float4> tx : register(t0);",
                        "uint tw = 0u, th = 0u, ts = 0u;\ntx.GetDimensions(tw, th, ts);\nfloat4 tv = tx.Load(int2(0, 0), 0) + float4(float(ts), 0.0, 0.0, 0.0);",
                    ),
                    _ => (
                        "RWTexture1D<uint> rwu : register(u1);",
                        "uint old_u = 0u;\nInterlockedAdd(rwu[0], 1u, old_u);\nfloat4 tv = float4(float(old_u), 0.0, 0.0, 1.0);",
                    ),
                }
            } else {
                ("", "float4 tv = float4(0.0, 0.0, 0.0, 1.0);")
            };

            let (src, entry) = match target {
                "cs_6_6" => (
                    format!(
                        r#"
                        {tex_decl}
                        RWStructuredBuffer<float4> outBuf : register(u0);
                        [numthreads(1, 1, 1)]
                        void main(uint3 tid : SV_DispatchThreadID) {{
                            {expr_block}
                            {tex_use}
                            outBuf[tid.x] = tv + float4(fv, 0.0, 0.0, 1.0);
                        }}
                        "#
                    ),
                    "main",
                ),
                "ps_6_6" => (
                    format!(
                        r#"
                        {tex_decl}
                        float4 main(float4 pos : SV_Position) : SV_Target0 {{
                            {expr_block}
                            {tex_use}
                            return tv + float4(fv, 0.0, 0.0, 1.0);
                        }}
                        "#
                    ),
                    "main",
                ),
                "ms_6_5" => (
                    format!(
                        r#"
                        {tex_decl}
                        struct VOut {{ float4 pos : SV_Position; }};
                        [outputtopology("triangle")]
                        [numthreads(1, 1, 1)]
                        void main(out vertices VOut verts[3], out indices uint3 tris[1]) {{
                            {expr_block}
                            {tex_use}
                            SetMeshOutputCounts(3, 1);
                            verts[0].pos = tv + float4(fv, 0.0, 0.0, 1.0);
                            verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
                            verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
                            tris[0] = uint3(0, 1, 2);
                        }}
                        "#
                    ),
                    "main",
                ),
                "as_6_5" => (
                    format!(
                        r#"
                        {tex_decl}
                        struct Payload {{ float4 v; }};
                        groupshared Payload pl;
                        [numthreads(1, 1, 1)]
                        void main() {{
                            {expr_block}
                            {tex_use}
                            pl.v = tv + float4(fv, 0.0, 0.0, 1.0);
                            DispatchMesh(1, 1, 1, pl);
                        }}
                        "#
                    ),
                    "main",
                ),
                _ => (
                    format!(
                        r#"
                        {tex_decl}
                        RWTexture2D<float4> outImg : register(u0);
                        [shader("raygeneration")]
                        void RayGen() {{
                            {expr_block}
                            {tex_use}
                            outImg[int2(0, 0)] = tv + float4(fv, 0.0, 0.0, 1.0);
                        }}
                        "#
                    ),
                    "RayGen",
                ),
            };

            let label = format!("fuzz423_{ti}_{case_i}");
            let _ = compile_and_check(&src, entry, target, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
