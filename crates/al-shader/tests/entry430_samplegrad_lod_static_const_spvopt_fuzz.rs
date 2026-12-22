//! Entry #430 integration tests:
//! 1. Full `SampleBias`, `SampleGrad` (with optional offset and clamp), `CalculateLevelOfDetail`
//!    (`OpImageQueryLod .x`), and `CalculateLevelOfDetailUnclamped` (`OpImageQueryLod .y`) parity
//!    across `Texture1D`, `Texture2D`, `Texture2DArray`, `Texture3D`, `TextureCube`, and
//!    `TextureCubeArray` in both `lower.rs`/`sm5_spirv.rs` and `dx12u_spirv.rs`.
//! 2. `static const` struct and matrix array LUTs (nested, flat, and constructor initializers)
//!    with dynamic indexing, `switch` fallthrough, negative signed cases, nested `break`/`continue`
//!    loops, and `[unroll]`/`[loop]`/`[branch]`/`[flatten]` attributes across both backends.
//! 3. `spv_opt.rs` hardening audit on `f64`, `i64`, `PerPrimitiveEXT`, `ViewIndex` (MultiView),
//!    `OpImageTexelPointer`, `OpAtomicFAddEXT`, `OpDecorateId`, and subgroup/`WaveMultiPrefix` loops.
//! 4. 2,640 deterministic fuzz cases across `vs_6_5`, `ps_6_6`, `cs_6_6`, `ms_6_5`, `as_6_5`, and
//!    `lib_6_5` (440 per stage), validated pre-opt, post-opt, and double-opt idempotent (0 panics).

use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_DECORATE_ID: u16 = 332;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_F_ADD: u16 = 129;
const OP_I_ADD: u16 = 128;
const OP_I_EQUAL: u16 = 170;
const OP_SELECT: u16 = 169;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_F_ADD_EXT: u16 = 6035;
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_LOOP_MERGE: u16 = 246;

const CAP_SHADER: u32 = 1;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_MIN_LOD: u32 = 42;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_ATOMIC_FLOAT32_ADD_EXT: u32 = 6033;

const IMAGE_OPERAND_BIAS: u32 = 0x01;
const IMAGE_OPERAND_GRAD: u32 = 0x04;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x08;
const IMAGE_OPERAND_MIN_LOD: u32 = 0x80;

const DEC_BUILT_IN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESC_SET: u32 = 34;
const DEC_LOCATION: u32 = 30;
const DEC_COUNTER_BUFFER: u32 = 5632;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const BUILT_IN_VIEW_INDEX: u32 = 4440;

const SPIRV_MAGIC: u32 = 0x0723_0203;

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

fn count_op(words: &[u32], target: u16) -> usize {
    iter_spv(words)
        .iter()
        .filter(|&&(op, _)| op == target)
        .count()
}

fn has_dec(words: &[u32], dec: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn compile_and_check_opt(
    src: &str,
    entry: &str,
    target: &str,
    name: &str,
) -> (CompiledHlslSpirv, Vec<u32>) {
    let out = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: name,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("[{name} @ {target}] compile failed: {e}\nsource:\n{src}"));
    validate_spirv(&out.spirv.words)
        .unwrap_or_else(|e| panic!("[{name} @ {target}] pre-opt invalid SPIR-V: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(out.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{name} @ {target}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{name} @ {target}] opt1 invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{name} @ {target}] opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("[{name} @ {target}] opt2 invalid: {e}"));
    assert_eq!(
        opt1, opt2,
        "[{name} @ {target}] double-opt was not idempotent!"
    );
    (out, opt1)
}

fn encode_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let len = bytes.len() + 1;
    let wc = len.div_ceil(4);
    let mut words = vec![0u32; wc];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    words
}

struct SpvAsm {
    next_id: u32,
    words: Vec<u32>,
}

impl SpvAsm {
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

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = x;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

// ============================================================================
// Area 1: SampleBias, SampleGrad (offset/clamp), CalculateLevelOfDetail*
// ============================================================================

#[test]
fn ps_sample_bias_grad_lod_all_six_texture_types() {
    let src = r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
SamplerState s0 : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float4 uv : TEXCOORD0;
};

float4 main(PsIn i) : SV_Target0 {
    float u = i.uv.x;
    float2 uv2 = i.uv.xy;
    float3 uv3 = i.uv.xyz;
    float4 uv4 = i.uv;

    float4 a = t1d.SampleBias(s0, u, 0.5, 1, 1.0)
             + t1d.SampleGrad(s0, u, 0.01, 0.02, -1, 0.5);
    float4 b = t2d.SampleBias(s0, uv2, -0.25, int2(1, -1), 1.5)
             + t2d.SampleGrad(s0, uv2, float2(0.01, 0.0), float2(0.0, 0.01), int2(-1, 2), 0.75);
    float4 c = t2da.SampleBias(s0, uv3, 0.25, int2(0, 1))
             + t2da.SampleGrad(s0, uv3, float2(0.01, 0.02), float2(0.02, -0.01), int2(1, 0), 0.25);
    float4 d = t3d.SampleBias(s0, uv3, 0.1, int3(1, 0, -1), 2.0)
             + t3d.SampleGrad(s0, uv3, float3(0.01, 0, 0), float3(0, 0.01, 0), int3(0, 1, 0), 1.25);
    float4 e = tcube.SampleBias(s0, uv3, 0.5, 1.0)
             + tcube.SampleGrad(s0, uv3, float3(0.01, 0, 0), float3(0, 0.01, 0), 0.5);
    float4 f = tcubea.SampleBias(s0, uv4, 0.25, 0.75)
             + tcubea.SampleGrad(s0, uv4, float3(0.01, 0, 0), float3(0, 0.01, 0), 0.25);

    float lod_sum = t1d.CalculateLevelOfDetail(s0, u)
                  + t1d.CalculateLevelOfDetailUnclamped(s0, u)
                  + t2d.CalculateLevelOfDetail(s0, uv2)
                  + t2d.CalculateLevelOfDetailUnclamped(s0, uv2)
                  + t2da.CalculateLevelOfDetail(s0, uv2)
                  + t2da.CalculateLevelOfDetailUnclamped(s0, uv2)
                  + t3d.CalculateLevelOfDetail(s0, uv3)
                  + t3d.CalculateLevelOfDetailUnclamped(s0, uv3)
                  + tcube.CalculateLevelOfDetail(s0, uv3)
                  + tcube.CalculateLevelOfDetailUnclamped(s0, uv3)
                  + tcubea.CalculateLevelOfDetail(s0, uv3)
                  + tcubea.CalculateLevelOfDetailUnclamped(s0, uv3);

    return a + b + c + d + e + f + lod_sum;
}
"#;

    for target in ["ps_5_0", "ps_6_6"] {
        let (out, opt) = compile_and_check_opt(src, "main", target, "all_six_tex_ps");
        let w = &out.spirv.words;
        assert!(
            has_cap(w, CAP_IMAGE_QUERY),
            "{target} must emit ImageQuery cap"
        );
        assert!(
            count_op(w, OP_IMAGE_QUERY_LOD) >= 12,
            "{target} expected >= 12 OpImageQueryLod ops, got {}",
            count_op(w, OP_IMAGE_QUERY_LOD)
        );
        assert!(
            count_op(w, OP_IMAGE_SAMPLE_IMPLICIT_LOD) >= 6,
            "{target} expected >= 6 implicit lod bias samples"
        );
        let bias_count = iter_spv(w)
            .iter()
            .filter(|&&(op, ops)| {
                op == OP_IMAGE_SAMPLE_IMPLICIT_LOD
                    && ops.get(4).is_some_and(|m| (m & IMAGE_OPERAND_BIAS) != 0)
            })
            .count();
        assert!(
            bias_count >= 6,
            "{target} expected >= 6 implicit lod samples with Bias operand, got {bias_count}"
        );
        assert!(
            count_op(w, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 6,
            "{target} expected >= 6 explicit lod grad samples"
        );
        assert!(has_op(&opt, OP_IMAGE_QUERY_LOD));
    }
}

#[test]
fn sample_grad_all_six_textures_across_dx12u_and_vs_cs_stages() {
    let vs_src = r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
SamplerState s0 : register(s0);

float4 main(float4 p : POSITION) : SV_Position {
    float4 v = t1d.SampleGrad(s0, p.x, 0.01, 0.02, 1, 0.5)
             + t2d.SampleGrad(s0, p.xy, float2(0.01, 0.0), float2(0.0, 0.01), int2(1, -1), 0.25)
             + t2da.SampleGrad(s0, p.xyz, float2(0.01, 0.0), float2(0.0, 0.01), int2(0, 1))
             + t3d.SampleGrad(s0, p.xyz, float3(0.01, 0, 0), float3(0, 0.01, 0), int3(1, 0, 0))
             + tcube.SampleGrad(s0, p.xyz, float3(0.01, 0, 0), float3(0, 0.01, 0), 0.5)
             + tcubea.SampleGrad(s0, p, float3(0.01, 0, 0), float3(0, 0.01, 0), 0.25);
    return v;
}
"#;
    let (vs_out, _) = compile_and_check_opt(vs_src, "main", "vs_6_5", "vs_sample_grad");
    assert!(count_op(&vs_out.spirv.words, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 6);

    let cs_src = r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
SamplerState s0 : register(s0);
RWStructuredBuffer<float4> dst : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float4 p = float4((float)tid.x * 0.1, 0.25, 0.5, 1.0);
    dst[tid.x] = t1d.SampleGrad(s0, p.x, 0.01, 0.02, -1)
               + t2d.SampleGrad(s0, p.xy, float2(0.01, 0.0), float2(0.0, 0.01), int2(1, 1))
               + t2da.SampleGrad(s0, p.xyz, float2(0.01, 0.0), float2(0.0, 0.01))
               + t3d.SampleGrad(s0, p.xyz, float3(0.01, 0, 0), float3(0, 0.01, 0))
               + tcube.SampleGrad(s0, p.xyz, float3(0.01, 0, 0), float3(0, 0.01, 0))
               + tcubea.SampleGrad(s0, p, float3(0.01, 0, 0), float3(0, 0.01, 0));
}
"#;
    let (cs_out, _) = compile_and_check_opt(cs_src, "main", "cs_6_6", "cs_sample_grad");
    assert!(count_op(&cs_out.spirv.words, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 6);

    let ms_src = r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
SamplerState s0 : register(s0);

struct VOut { float4 pos : SV_Position; };

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float4 s = t1d.SampleGrad(s0, 0.5, 0.01, 0.02, 1, 0.5)
             + t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.01, 0.0), float2(0.0, 0.01), int2(1, -1), 1.0)
             + t2da.SampleGrad(s0, float3(0.5, 0.5, 1.0), float2(0.01, 0.0), float2(0.0, 0.01), int2(0, 1), 0.75)
             + t3d.SampleGrad(s0, float3(0.5, 0.5, 0.5), float3(0.01, 0, 0), float3(0, 0.01, 0), int3(1, 0, -1), 0.5)
             + tcube.SampleGrad(s0, float3(0.0, 1.0, 0.0), float3(0.01, 0, 0), float3(0, 0.01, 0), 0.25)
             + tcubea.SampleGrad(s0, float4(0.0, 0.0, 1.0, 0.0), float3(0.01, 0, 0), float3(0, 0.01, 0), 0.5)
             + t2d.SampleBias(s0, float2(0.25, 0.75), 0.5, int2(1, 0), 1.0);
    verts[0].pos = s;
    verts[1].pos = float4(1, 0, 0, 1);
    verts[2].pos = float4(0, 1, 0, 1);
    tris[0] = uint3(0, 1, 2);
}
"#;
    let (ms_out, _) = compile_and_check_opt(ms_src, "main", "ms_6_5", "ms_sample_grad_bias");
    assert!(has_cap(&ms_out.spirv.words, CAP_MIN_LOD));
    assert!(count_op(&ms_out.spirv.words, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 7);
    let grad_with_off_and_minlod = iter_spv(&ms_out.spirv.words).iter().any(|&(op, ops)| {
        op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
            && ops.get(4).copied()
                == Some(IMAGE_OPERAND_GRAD | IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD)
    });
    assert!(
        grad_with_off_and_minlod,
        "ms_6_5 SampleGrad must emit Grad|ConstOffset|MinLod in ascending bit order"
    );

    let lib_src = r#"
Texture2D<float4> t2d : register(t0);
TextureCube<float4> tcube : register(t1);
SamplerState s0 : register(s0);
RWTexture2D<float4> out_tex : register(u0);

[shader("raygeneration")]
void RayGenMain() {
    uint2 idx = DispatchRaysIndex().xy;
    float2 uv = float2((float)idx.x * 0.01, (float)idx.y * 0.01);
    float4 c = t2d.SampleGrad(s0, uv, float2(0.01, 0.0), float2(0.0, 0.01), int2(1, 0), 0.5)
             + tcube.SampleGrad(s0, float3(uv, 1.0), float3(0.01, 0, 0), float3(0, 0.01, 0), 0.25);
    out_tex[idx] = c;
}
"#;
    let (lib_out, _) = compile_and_check_opt(lib_src, "RayGenMain", "lib_6_5", "lib_sample_grad");
    assert!(has_cap(&lib_out.spirv.words, CAP_MIN_LOD));
    assert!(count_op(&lib_out.spirv.words, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 2);
}

#[test]
fn calculate_lod_rejected_in_non_pixel_stages() {
    let cs_src = r#"
Texture2D<float4> t2d : register(t0);
SamplerState s0 : register(s0);
RWStructuredBuffer<float> out_buf : register(u0);
[numthreads(1,1,1)]
void main() { out_buf[0] = t2d.CalculateLevelOfDetail(s0, float2(0.5, 0.5)); }
"#;
    let err = compile_hlsl_to_spirv(
        cs_src,
        &HlslCompileOptions {
            source_name: "lod_cs.hlsl",
            entry_point: "main",
            target: "cs_6_6",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("CalculateLevelOfDetail must fail in cs_6_6");
    assert!(
        err.message.contains("X3020"),
        "expected X3020 error, got: {}",
        err.message
    );

    let ms_src = r#"
Texture2D<float4> t2d : register(t0);
SamplerState s0 : register(s0);
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1,1,1)]
void main(out vertices VOut v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    float l = t2d.CalculateLevelOfDetailUnclamped(s0, float2(0.5, 0.5));
    v[0].pos = float4(l, 0, 0, 1);
    v[1].pos = float4(1, 0, 0, 1);
    v[2].pos = float4(0, 1, 0, 1);
    t[0] = uint3(0, 1, 2);
}
"#;
    let err2 = compile_hlsl_to_spirv(
        ms_src,
        &HlslCompileOptions {
            source_name: "lod_ms.hlsl",
            entry_point: "main",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("CalculateLevelOfDetailUnclamped must fail in ms_6_5");
    assert!(
        err2.message.contains("X3020"),
        "expected X3020 error, got: {}",
        err2.message
    );
}

// ============================================================================
// Area 2: Static Const Struct/Matrix Array LUTs + Switch/Loop Hardening
// ============================================================================

#[test]
fn static_const_struct_matrix_luts_and_switch_loop_hardening_both_backends() {
    let ps_src = r#"
struct PoissonTap {
    float2 offset;
    float weight;
    int ring;
};

static const PoissonTap kTaps[4] = {
    { float2(-0.5, -0.5), 0.25, -1 },
    { float2( 0.5, -0.5), 0.25,  0 },
    { float2(-0.5,  0.5), 0.25,  1 },
    { float2( 0.5,  0.5), 0.25,  2 }
};

static const float3x3 kCubeBasis[3] = {
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    { { 0, 1, 0 }, { -1, 0, 0 }, { 0, 0, 1 } },
    { { 0, 0, 1 }, { 0, 1, 0 }, { -1, 0, 0 } }
};

static const float3 kTint = float3(0.9, 0.8, 0.7);
static const float2x2 kRot = { 1, 0, 0, 1 };

cbuffer Params : register(b0) {
    int mode;
    uint tap_count;
};

float4 main(float4 pos : SV_Position) : SV_Target0 {
    float3 acc = float3(0, 0, 0);
    [unroll(4)]
    for (int i = 0; i < 4; ++i) {
        PoissonTap tap = kTaps[i];
        float2 rot_off = mul(kRot, tap.offset);
        float3 bvec = kCubeBasis[i % 3][i % 3];
        acc += (float3(rot_off, tap.weight) + bvec) * kTint;
    }

    int dyn_idx = (int)(pos.x) & 3;
    PoissonTap dt = kTaps[dyn_idx];
    int m = mode;
    float sel = 0.0;
    [loop]
    for (int j = 0; j < 4; ++j) {
        [branch]
        switch (m - j) {
            case -2:
            case -1:
                sel += 1.0;
                continue;
            default:
                sel += 0.25;
                break;
            case 0:
                sel += dt.weight;
                break;
            case 1:
                sel += 2.0;
                break;
        }
        [flatten]
        if (j > (int)tap_count) {
            break;
        }
    }

    return float4(acc * sel, 1.0);
}
"#;
    compile_and_check_opt(ps_src, "main", "ps_5_0", "static_const_switch_ps50");
    compile_and_check_opt(ps_src, "main", "ps_6_6", "static_const_switch_ps66");

    let ms_src = r#"
struct PoissonTap {
    float2 offset;
    float weight;
    int ring;
};

static const PoissonTap kTapsFlat[2] = {
    -0.5, 0.25, 0.5, -1,
     0.5, -0.25, 0.5, 1
};

static const float3x3 kCubeBasis[3] = {
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    { { 0, 1, 0 }, { -1, 0, 0 }, { 0, 0, 1 } },
    { { 0, 0, 1 }, { 0, 1, 0 }, { -1, 0, 0 } }
};

static const float3 kTint = float3(1.0, 0.5, 0.25);

cbuffer Params : register(b0) {
    int mode;
    uint idx_in;
};

struct VOut { float4 pos : SV_Position; };

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    uint ti = idx_in & 1u;
    uint bi = idx_in % 3u;
    PoissonTap tap = kTapsFlat[ti];
    float3 basis_row = kCubeBasis[bi][ti];
    float acc = 0.0;
    [loop]
    for (int k = 0; k < 4; ++k) {
        [branch]
        switch (mode - k) {
            case -3:
            case -1:
                acc += tap.weight;
                continue;
            default:
                acc += 0.5;
                break;
            case 0:
                acc += basis_row.x;
                break;
        }
        [flatten]
        if (k == 2) {
            break;
        }
    }
    verts[0].pos = float4(kTint * acc + float3(tap.offset, 0.0), 1.0);
    verts[1].pos = float4(1, 0, 0, 1);
    verts[2].pos = float4(0, 1, 0, 1);
    tris[0] = uint3(0, 1, 2);
}
"#;
    compile_and_check_opt(ms_src, "main", "ms_6_5", "static_const_switch_ms65");
}

// ============================================================================
// Area 3: spv_opt.rs Hardening Audit on Modern SPIR-V 1.5 Features
// ============================================================================

#[test]
fn spv_opt_preserves_f64_i64_constants_and_folds_dvec2_extract() {
    let mut a = SpvAsm::new();
    let t_void = a.alloc();
    let t_bool = a.alloc();
    let t_f64 = a.alloc();
    let t_i64 = a.alloc();
    let t_v2f64 = a.alloc();
    let t_fn = a.alloc();
    let t_ptr_out_f64 = a.alloc();
    let t_ptr_out_i64 = a.alloc();
    let v_out_f = a.alloc();
    let v_out_i = a.alloc();
    let fn_id = a.alloc();
    let lbl = a.alloc();
    let c_f1 = a.alloc();
    let c_f2 = a.alloc();
    let c_dvec = a.alloc();
    let c_i1 = a.alloc();
    let c_i2 = a.alloc();
    let c_true = a.alloc();
    let ext_x = a.alloc();
    let fsum = a.alloc();
    let isum = a.alloc();
    let ieq = a.alloc();
    let isel = a.alloc();

    a.push(OP_CAPABILITY, &[CAP_SHADER]);
    a.push(OP_CAPABILITY, &[CAP_FLOAT64]);
    a.push(OP_CAPABILITY, &[CAP_INT64]);
    a.push(OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![4, fn_id]; // Fragment
    ep.extend(encode_str("main"));
    ep.push(v_out_f);
    ep.push(v_out_i);
    a.push(OP_ENTRY_POINT, &ep);
    a.push(OP_EXECUTION_MODE, &[fn_id, 7]); // OriginUpperLeft
    a.push(OP_DECORATE, &[v_out_f, DEC_LOCATION, 0]);
    a.push(OP_DECORATE, &[v_out_i, DEC_LOCATION, 1]);

    a.push(OP_TYPE_VOID, &[t_void]);
    a.push(OP_TYPE_BOOL, &[t_bool]);
    a.push(OP_TYPE_FLOAT, &[t_f64, 64]);
    a.push(OP_TYPE_INT, &[t_i64, 64, 1]);
    a.push(OP_TYPE_VECTOR, &[t_v2f64, t_f64, 2]);
    a.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    a.push(OP_TYPE_POINTER, &[t_ptr_out_f64, 3, t_f64]); // Output
    a.push(OP_TYPE_POINTER, &[t_ptr_out_i64, 3, t_i64]);
    a.push(OP_VARIABLE, &[t_ptr_out_f64, v_out_f, 3]);
    a.push(OP_VARIABLE, &[t_ptr_out_i64, v_out_i, 3]);

    let f1_bits = 1.5_f64.to_bits();
    let f2_bits = 2.25_f64.to_bits();
    a.push(
        OP_CONSTANT,
        &[t_f64, c_f1, f1_bits as u32, (f1_bits >> 32) as u32],
    );
    a.push(
        OP_CONSTANT,
        &[t_f64, c_f2, f2_bits as u32, (f2_bits >> 32) as u32],
    );
    a.push(OP_CONSTANT_COMPOSITE, &[t_v2f64, c_dvec, c_f1, c_f2]);
    let i1_bits = 0x0123_4567_89AB_CDEF_i64 as u64;
    let i2_bits = (-7_i64) as u64;
    a.push(
        OP_CONSTANT,
        &[t_i64, c_i1, i1_bits as u32, (i1_bits >> 32) as u32],
    );
    a.push(
        OP_CONSTANT,
        &[t_i64, c_i2, i2_bits as u32, (i2_bits >> 32) as u32],
    );
    a.push(OP_CONSTANT_TRUE, &[t_bool, c_true]);

    a.push(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
    a.push(OP_LABEL, &[lbl]);
    a.push(OP_COMPOSITE_EXTRACT, &[t_f64, ext_x, c_dvec, 0]);
    a.push(OP_F_ADD, &[t_f64, fsum, ext_x, c_f2]);
    a.push(OP_STORE, &[v_out_f, fsum]);
    a.push(OP_I_ADD, &[t_i64, isum, c_i1, c_i2]);
    a.push(OP_I_EQUAL, &[t_bool, ieq, isum, isum]);
    a.push(OP_SELECT, &[t_i64, isel, ieq, isum, c_i2]);
    a.push(OP_STORE, &[v_out_i, isel]);
    a.push(OP_RETURN, &[]);
    a.push(OP_FUNCTION_END, &[]);

    let words = a.finish();
    validate_spirv(&words).expect("pre-opt valid f64/i64 module");
    let (opt1, stats1) = optimize_spirv_with_stats(words).expect("opt1 f64/i64");
    validate_spirv(&opt1).expect("post-opt valid f64/i64 module");
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("opt2 f64/i64");
    validate_spirv(&opt2).expect("double-opt valid f64/i64 module");
    assert_eq!(opt1, opt2, "f64/i64 double-opt must be idempotent");
    assert!(
        stats1.peephole_folds > 0,
        "expected dvec2 OpCompositeExtract & i64 OpIEqual/OpSelect to fold"
    );
    assert!(
        !has_op(&opt1, OP_COMPOSITE_EXTRACT),
        "64-bit OpConstant id_types tracking must fold OpCompositeExtract(const_dvec2, 0)"
    );
    assert!(
        has_cap(&opt1, CAP_FLOAT64) && has_cap(&opt1, CAP_INT64),
        "Float64 and Int64 capabilities must stay intact"
    );
    assert!(
        has_op(&opt1, OP_F_ADD) && has_op(&opt1, OP_I_ADD),
        "f64/i64 arithmetic must not be truncated or dropped"
    );
    assert!(
        !has_op(&opt1, OP_I_EQUAL) && !has_op(&opt1, OP_SELECT),
        "i64 x == x and select(true, a, b) must fold cleanly"
    );
    // Keep unused constants silenced check
    let _ = (c_true, OP_CONSTANT_FALSE);
}

#[test]
fn spv_opt_preserves_image_texel_pointer_atomic_fadd_and_decorate_id() {
    let mut a = SpvAsm::new();
    let t_void = a.alloc();
    let t_i32 = a.alloc();
    let t_u32 = a.alloc();
    let t_f32 = a.alloc();
    let t_v2i = a.alloc();
    let t_img = a.alloc();
    let t_ptr_img = a.alloc();
    let t_ptr_texel = a.alloc();
    let t_ptr_ssbo_u = a.alloc();
    let t_ptr_fn_f = a.alloc();
    let t_fn = a.alloc();
    let v_img = a.alloc();
    let v_ssbo = a.alloc();
    let v_ctr = a.alloc();
    let fn_id = a.alloc();
    let lbl = a.alloc();
    let v_loc = a.alloc();
    let c_0 = a.alloc();
    let c_1 = a.alloc();
    let c_scope = a.alloc();
    let c_sem = a.alloc();
    let c_f1 = a.alloc();
    let c_coord = a.alloc();
    let p_live = a.alloc();
    let p_dead = a.alloc();
    let ld0 = a.alloc();
    let ld1 = a.alloc();
    let _unused = a.alloc();
    let _atom_i = a.alloc();
    let _atom_f = a.alloc();

    a.push(OP_CAPABILITY, &[CAP_SHADER]);
    a.push(OP_CAPABILITY, &[CAP_ATOMIC_FLOAT32_ADD_EXT]);
    let mut ext = Vec::new();
    ext.extend(encode_str("SPV_EXT_shader_atomic_float_add"));
    a.push(OP_EXTENSION, &ext);
    a.push(OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![5, fn_id]; // GLCompute
    ep.extend(encode_str("main"));
    a.push(OP_ENTRY_POINT, &ep);
    a.push(OP_EXECUTION_MODE, &[fn_id, 17, 1, 1, 1]); // LocalSize

    a.push(OP_DECORATE, &[v_img, DEC_DESC_SET, 0]);
    a.push(OP_DECORATE, &[v_img, DEC_BINDING, 0]);
    a.push(OP_DECORATE, &[v_ssbo, DEC_DESC_SET, 0]);
    a.push(OP_DECORATE, &[v_ssbo, DEC_BINDING, 1]);
    a.push(OP_DECORATE, &[v_ctr, DEC_DESC_SET, 0]);
    a.push(OP_DECORATE, &[v_ctr, DEC_BINDING, 2]);
    a.push(OP_DECORATE_ID, &[v_ssbo, DEC_COUNTER_BUFFER, v_ctr]);

    a.push(OP_TYPE_VOID, &[t_void]);
    a.push(OP_TYPE_INT, &[t_i32, 32, 1]);
    a.push(OP_TYPE_INT, &[t_u32, 32, 0]);
    a.push(OP_TYPE_FLOAT, &[t_f32, 32]);
    a.push(OP_TYPE_VECTOR, &[t_v2i, t_i32, 2]);
    a.push(OP_TYPE_IMAGE, &[t_img, t_u32, 1, 0, 0, 0, 2, 33]); // 2D Storage R32ui
    a.push(OP_TYPE_POINTER, &[t_ptr_img, 0, t_img]); // UniformConstant
    a.push(OP_TYPE_POINTER, &[t_ptr_texel, 11, t_u32]); // Image
    a.push(OP_TYPE_POINTER, &[t_ptr_ssbo_u, 12, t_u32]); // StorageBuffer
    a.push(OP_TYPE_POINTER, &[t_ptr_fn_f, 4, t_f32]); // Workgroup
    a.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);

    a.push(OP_VARIABLE, &[t_ptr_img, v_img, 0]);
    a.push(OP_VARIABLE, &[t_ptr_ssbo_u, v_ssbo, 12]);
    a.push(OP_VARIABLE, &[t_ptr_ssbo_u, v_ctr, 12]);
    a.push(OP_VARIABLE, &[t_ptr_fn_f, v_loc, 4]);

    a.push(OP_CONSTANT, &[t_i32, c_0, 0]);
    a.push(OP_CONSTANT, &[t_u32, c_1, 1]);
    a.push(OP_CONSTANT, &[t_u32, c_scope, 1]); // Device
    a.push(OP_CONSTANT, &[t_u32, c_sem, 0]); // None
    a.push(OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
    a.push(OP_CONSTANT_COMPOSITE, &[t_v2i, c_coord, c_0, c_0]);

    a.push(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
    a.push(OP_LABEL, &[lbl]);
    a.push(OP_STORE, &[v_loc, c_f1]);
    a.push(OP_LOAD, &[t_f32, ld0, v_loc]);
    a.push(
        OP_IMAGE_TEXEL_POINTER,
        &[t_ptr_texel, p_live, v_img, c_coord, c_0],
    );
    a.push(
        OP_IMAGE_TEXEL_POINTER,
        &[t_ptr_texel, p_dead, v_img, c_coord, c_0],
    );
    a.push(
        OP_ATOMIC_I_ADD,
        &[t_u32, _atom_i, p_live, c_scope, c_sem, c_1],
    );
    a.push(
        OP_ATOMIC_F_ADD_EXT,
        &[t_f32, _atom_f, v_loc, c_scope, c_sem, c_f1],
    );
    a.push(OP_LOAD, &[t_f32, ld1, v_loc]);
    let sum = _unused;
    a.push(OP_F_ADD, &[t_f32, sum, ld0, ld1]);
    a.push(OP_RETURN, &[]);
    a.push(OP_FUNCTION_END, &[]);

    let words = a.finish();
    validate_spirv(&words).expect("pre-opt valid texel-ptr module");
    let (opt1, _) = optimize_spirv_with_stats(words).expect("opt1 texel-ptr");
    validate_spirv(&opt1).expect("post-opt valid texel-ptr module");
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("opt2 texel-ptr");
    validate_spirv(&opt2).expect("double-opt valid texel-ptr module");
    assert_eq!(opt1, opt2);
    assert_eq!(
        count_op(&opt1, OP_IMAGE_TEXEL_POINTER),
        1,
        "dead OpImageTexelPointer must be removed while live one is kept"
    );
    assert!(has_op(&opt1, OP_ATOMIC_I_ADD));
    assert!(has_op(&opt1, OP_ATOMIC_F_ADD_EXT));
    assert!(
        has_op(&opt1, OP_DECORATE_ID),
        "OpDecorateId CounterBuffer must survive compact_module"
    );
    // Verify OpDecorateId secondary operand was remapped to a valid compacted var ID.
    let dec_id_ops = iter_spv(&opt1)
        .into_iter()
        .find(|&(op, _)| op == OP_DECORATE_ID)
        .map(|(_, ops)| ops.to_vec())
        .expect("OpDecorateId present");
    assert_eq!(dec_id_ops.len(), 3);
    assert!(dec_id_ops[0] > 0 && dec_id_ops[2] > 0 && dec_id_ops[0] != dec_id_ops[2]);
}

#[test]
fn spv_opt_preserves_per_primitive_multiview_and_wavemultiprefix_loops() {
    let mesh_src = r#"
struct VOut { float4 pos : SV_Position; };
struct POut { uint prim_id : SV_PrimitiveID; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut v[3], out primitives POut p[1], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    v[0].pos = float4(0, 0, 0, 1);
    v[1].pos = float4(1, 0, 0, 1);
    v[2].pos = float4(0, 1, 0, 1);
    p[0].prim_id = 7u;
    t[0] = uint3(0, 1, 2);
}
"#;
    let (_, opt_mesh) = compile_and_check_opt(mesh_src, "main", "ms_6_5", "perprim_opt");
    assert!(has_dec(&opt_mesh, DEC_PER_PRIMITIVE_EXT));

    let mv_src = r#"
struct VsOut { float4 pos : SV_Position; float vidx : TEXCOORD0; };
VsOut main(float4 pos : POSITION, uint view_id : SV_ViewID) {
    VsOut o;
    o.pos = pos;
    o.vidx = (float)view_id;
    return o;
}
"#;
    let (_, opt_mv) = compile_and_check_opt(mv_src, "main", "vs_6_5", "multiview_opt");
    assert!(iter_spv(&opt_mv).iter().any(|&(op, ops)| op == OP_DECORATE
        && ops.get(1).copied() == Some(DEC_BUILT_IN)
        && ops.get(2).copied() == Some(BUILT_IN_VIEW_INDEX)));

    let wmp_src = r#"
RWStructuredBuffer<uint> out_buf : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint4 mask = WaveActiveBallot((tid.x & 1u) != 0u);
    uint acc = 0u;
    [loop]
    for (uint i = 0u; i < 4u; ++i) {
        acc += WaveMultiPrefixSum(tid.x + i, mask);
    }
    out_buf[tid.x] = acc;
}
"#;
    let (_, opt_wmp) = compile_and_check_opt(wmp_src, "main", "cs_6_6", "wmp_loop_opt");
    assert!(
        has_op(&opt_wmp, OP_LOOP_MERGE)
            && has_op(&opt_wmp, OP_GROUP_NON_UNIFORM_ANY)
            && has_op(&opt_wmp, OP_GROUP_NON_UNIFORM_SHUFFLE),
        "WaveMultiPrefixSum loop ops must survive optimization"
    );
}

// ============================================================================
// Area 4: 2,640 Deterministic Fuzz Cases Across 6 Stages
// ============================================================================

#[test]
fn fuzz_2640_samplegrad_lod_static_const_switch_across_six_stages() {
    let stages = ["vs_6_5", "ps_6_6", "cs_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let per_stage = 440usize;
    assert_eq!(stages.len() * per_stage, 2640);

    let mut rng = Rng(0x0430_2026_1220_CAFE);
    let attrs = ["", "[unroll] ", "[unroll(2)] ", "[loop] "];
    let br_attrs = ["", "[branch] ", "[flatten] "];
    let tex_types = [
        ("Texture1D<float4>", "0.5", "0.01", "0.02", "1", true),
        (
            "Texture2D<float4>",
            "float2(0.25, 0.75)",
            "float2(0.01, 0.0)",
            "float2(0.0, 0.01)",
            "int2(1, -1)",
            true,
        ),
        (
            "Texture2DArray<float4>",
            "float3(0.25, 0.75, 1.0)",
            "float2(0.01, 0.02)",
            "float2(0.02, -0.01)",
            "int2(0, 1)",
            true,
        ),
        (
            "Texture3D<float4>",
            "float3(0.2, 0.4, 0.6)",
            "float3(0.01, 0, 0)",
            "float3(0, 0.01, 0)",
            "int3(1, 0, -1)",
            true,
        ),
        (
            "TextureCube<float4>",
            "float3(0.0, 1.0, 0.0)",
            "float3(0.01, 0, 0)",
            "float3(0, 0.01, 0)",
            "",
            false,
        ),
        (
            "TextureCubeArray<float4>",
            "float4(0.0, 0.0, 1.0, 0.0)",
            "float3(0.01, 0, 0)",
            "float3(0, 0.01, 0)",
            "",
            false,
        ),
    ];
    let lod_coords = [
        "0.5",
        "float2(0.25, 0.75)",
        "float2(0.25, 0.75)",
        "float3(0.2, 0.4, 0.6)",
        "float3(0.0, 1.0, 0.0)",
        "float3(0.0, 0.0, 1.0)",
    ];

    let mut total_compiled = 0usize;
    for &stage in &stages {
        for case_i in 0..per_stage {
            let ti = rng.range(tex_types.len());
            let (tex_decl, uv, dx, dy, off, has_off) = tex_types[ti];
            let lod_c = lod_coords[ti];
            let loop_attr = attrs[rng.range(attrs.len())];
            let br_attr = br_attrs[rng.range(br_attrs.len())];
            let use_clamp = rng.range(2) == 1;
            let use_off = has_off && rng.range(2) == 1;
            let use_bias = rng.range(2) == 1;
            let neg_case = -2 - (rng.range(3) as i32);
            let use_flat_init = rng.range(2) == 1;

            let sample_expr = if use_off && use_clamp {
                format!("tex.SampleGrad(samp, {uv}, {dx}, {dy}, {off}, 0.5)")
            } else if use_off {
                format!("tex.SampleGrad(samp, {uv}, {dx}, {dy}, {off})")
            } else if !has_off && use_clamp {
                format!("tex.SampleGrad(samp, {uv}, {dx}, {dy}, 0.5)")
            } else {
                format!("tex.SampleGrad(samp, {uv}, {dx}, {dy})")
            };

            let extra_sample = if use_bias && stage == "ps_6_6" {
                let lod_expr = if rng.range(2) == 0 {
                    format!("tex.CalculateLevelOfDetail(samp, {lod_c})")
                } else {
                    format!("tex.CalculateLevelOfDetailUnclamped(samp, {lod_c})")
                };
                format!("tex.SampleBias(samp, {uv}, 0.25) + {lod_expr}")
            } else if use_bias {
                format!("tex.SampleBias(samp, {uv}, 0.25)")
            } else {
                "float4(0.0, 0.0, 0.0, 0.0)".to_owned()
            };

            let lut_decl = if use_flat_init {
                "struct Tap { float2 o; float w; };\nstatic const Tap kT[2] = { 0.1, 0.2, 0.5, 0.3, 0.4, 0.5 };\n"
            } else {
                "struct Tap { float2 o; float w; };\nstatic const Tap kT[2] = { { float2(0.1, 0.2), 0.5 }, { float2(0.3, 0.4), 0.5 } };\n"
            };

            let mat_lut = "static const float2x2 kM[2] = { { { 1, 0 }, { 0, 1 } }, { { 0, -1 }, { 1, 0 } } };\n";

            let body_common = format!(
                r#"
    float4 sc = {sample_expr} + {extra_sample};
    int sw_acc = 0;
    {loop_attr}for (int k = 0; k < 2; ++k) {{
        {br_attr}switch (k + ({neg_case})) {{
            case {neg_case}:
            case -1:
                sw_acc += 1;
                continue;
            default:
                sw_acc += 2;
                break;
        }}
        if (k == 1) {{ break; }}
    }}
    uint li = (uint)(sw_acc & 1);
    float2 mrow = kM[li][li];
    Tap tp = kT[li];
    float4 res = sc + float4(mrow + tp.o, tp.w, (float)sw_acc);
"#
            );

            let (src, entry) = match stage {
                "vs_6_5" => (
                    format!(
                        "{tex_decl} tex : register(t0);\nSamplerState samp : register(s0);\n{lut_decl}{mat_lut}\nfloat4 main(float4 p : POSITION) : SV_Position {{\n{body_common}    return p + res;\n}}\n"
                    ),
                    "main",
                ),
                "ps_6_6" => (
                    format!(
                        "{tex_decl} tex : register(t0);\nSamplerState samp : register(s0);\n{lut_decl}{mat_lut}\nfloat4 main(float4 p : SV_Position) : SV_Target0 {{\n{body_common}    return res;\n}}\n"
                    ),
                    "main",
                ),
                "cs_6_6" => (
                    format!(
                        "{tex_decl} tex : register(t0);\nSamplerState samp : register(s0);\nRWStructuredBuffer<float4> dst : register(u0);\n{lut_decl}{mat_lut}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n{body_common}    dst[tid.x] = res;\n}}\n"
                    ),
                    "main",
                ),
                "ms_6_5" => (
                    format!(
                        "{tex_decl} tex : register(t0);\nSamplerState samp : register(s0);\n{lut_decl}{mat_lut}\nstruct VOut {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(1, 1, 1)]\nvoid main(out vertices VOut v[3], out indices uint3 t[1]) {{\n    SetMeshOutputCounts(3, 1);\n{body_common}    v[0].pos = res;\n    v[1].pos = float4(1, 0, 0, 1);\n    v[2].pos = float4(0, 1, 0, 1);\n    t[0] = uint3(0, 1, 2);\n}}\n"
                    ),
                    "main",
                ),
                "as_6_5" => (
                    format!(
                        "{tex_decl} tex : register(t0);\nSamplerState samp : register(s0);\n{lut_decl}{mat_lut}\nstruct Payload {{ float4 v; }};\ngroupshared Payload g_p;\n[numthreads(1, 1, 1)]\nvoid main() {{\n{body_common}    g_p.v = res;\n    DispatchMesh(1, 1, 1, g_p);\n}}\n"
                    ),
                    "main",
                ),
                "lib_6_5" => (
                    format!(
                        "{tex_decl} tex : register(t0);\nSamplerState samp : register(s0);\nRWTexture2D<float4> out_tex : register(u0);\n{lut_decl}{mat_lut}\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n{body_common}    out_tex[DispatchRaysIndex().xy] = res;\n}}\n"
                    ),
                    "RayGenMain",
                ),
                _ => unreachable!(),
            };

            let name = format!("fuzz430_{stage}_{case_i}");
            let _ = compile_and_check_opt(&src, entry, stage, &name);
            total_compiled += 1;
        }
    }

    assert_eq!(total_compiled, 2640);
}
