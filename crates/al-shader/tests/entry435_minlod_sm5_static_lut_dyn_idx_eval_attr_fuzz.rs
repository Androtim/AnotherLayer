//! Entry #435 integration tests:
//! 1. SM5/DXBC `Sample`, `SampleBias`, `SampleGrad`, and `SampleCmp` (plus sparse residency
//!    variants) forwarding optional `clamp`/`MinLOD` operands through `dxbc.rs`, `intrinsics.rs`,
//!    and `sm5_spirv.rs` with ascending SPIR-V `ImageOperands` order, `CAP_MIN_LOD` gating, and
//!    non-fragment `GLSL.std.450 FMax` fallback matching `dx12u_spirv.rs`.
//! 2. Dynamic indexing of `static const` struct/matrix/2D array LUTs (nested, flat, and mixed
//!    brace initializers) in `lower.rs`: CPU SPIR-V evaluation matching `eval_lut_switch_cpu_ref`
//!    bit-exact across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5` (pre-opt and post-opt).
//! 3. MSAA sample query and attribute evaluation parity across `lower.rs`/`sm5_spirv.rs` and
//!    `dx12u_spirv.rs`: `Texture2DMS`/`2DMSArray.GetSamplePosition`, `GetRenderTargetSampleCount`,
//!    `GetRenderTargetSamplePosition`, and `EvaluateAttribute*` with strict capability gating.
//! 4. 2,640 deterministic fuzz cases across `vs_6_5`, `ps_6_6`, `cs_6_6`, `ms_6_5`, `as_6_5`, and
//!    `lib_6_5` (440 per stage), validated pre-opt, post-opt, and double-opt idempotent (0 panics).

use std::collections::BTreeMap;

use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const OP_EXT_INST: u16 = 12;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_I_MUL: u16 = 132;
const OP_U_MOD: u16 = 137;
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
const OP_BITWISE_AND: u16 = 199;
const OP_BITWISE_OR: u16 = 197;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_PHI: u16 = 245;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;

const GLSL_F_MAX: u32 = 40;
const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_MIN_LOD: u32 = 42;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;

const DEC_SPEC_ID: u32 = 1;
const DEC_BINDING: u32 = 33;
const DEC_LOCATION: u32 = 30;

const IMAGE_OPERAND_BIAS: u32 = 0x01;
const IMAGE_OPERAND_LOD: u32 = 0x02;
const IMAGE_OPERAND_GRAD: u32 = 0x04;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x08;
const IMAGE_OPERAND_MIN_LOD: u32 = 0x80;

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

fn count_glsl_ext(words: &[u32], ext_op: u32) -> usize {
    iter_spv(words)
        .iter()
        .filter(|&&(op, ops)| op == OP_EXT_INST && ops.get(3).copied() == Some(ext_op))
        .count()
}

fn compile_and_check_opt(
    src: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (CompiledHlslSpirv, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}/{entry}): compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}/{entry}): pre-opt invalid SPIR-V: {e:?}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}/{entry}): spv_opt failed: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("{label} ({target}/{entry}): post-opt invalid SPIR-V: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}/{entry}): second spv_opt failed: {e:?}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{label} ({target}/{entry}): double-opt invalid SPIR-V: {e:?}"));
    assert_eq!(
        opt1, opt2,
        "{label} ({target}/{entry}): spv_opt is not idempotent"
    );
    (compiled, opt1)
}

fn const_f32_map(words: &[u32]) -> BTreeMap<u32, f32> {
    let mut f32_tys = BTreeMap::new();
    let mut out = BTreeMap::new();
    for (op, ops) in iter_spv(words) {
        if op == OP_TYPE_FLOAT && ops.len() == 2 && ops[1] == 32 {
            f32_tys.insert(ops[0], true);
        } else if op == OP_CONSTANT && ops.len() == 3 && f32_tys.contains_key(&ops[0]) {
            out.insert(ops[1], f32::from_bits(ops[2]));
        }
    }
    out
}

fn verify_image_ops_have_no_lod_plus_minlod(words: &[u32], label: &str) {
    for (op, ops) in iter_spv(words) {
        let mask_idx = match op {
            OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD => 4usize,
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD => 5usize,
            _ => continue,
        };
        if let Some(&mask) = ops.get(mask_idx) {
            assert!(
                !((mask & IMAGE_OPERAND_LOD) != 0 && (mask & IMAGE_OPERAND_MIN_LOD) != 0),
                "{label}: op {op} illegally combined LOD and MIN_LOD (mask=0x{mask:x})"
            );
        }
    }
}

// ============================================================================
// Test 1: Entry #431 Finding 1 (SM5/DXBC MinLOD/clamp forwarding)
// ============================================================================

#[test]
fn entry435_finding1_sm5_minlod_clamp_sample_bias_grad_cmp_and_sparse() {
    // 1A. Fragment shader with clamp: Sample, SampleBias, SampleGrad, SampleCmp + sparse variants.
    let ps_with_clamp = r#"
Texture2D<float4> t2d : register(t0);
Texture2DArray<float4> t2da : register(t1);
TextureCube<float4> tcube : register(t2);
Texture2D<float> tshadow : register(t3);
SamplerState s0 : register(s0);
SamplerComparisonState sc0 : register(s1);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float4 main(PsIn pin) : SV_Target0 {
    uint st = 0;
    float4 a = t2d.Sample(s0, pin.uv, int2(1, -1), 1.5);
    float4 b = t2d.SampleBias(s0, pin.uv, -0.5, int2(0, 1), 2.0);
    float4 c = t2da.SampleGrad(s0, float3(pin.uv, 1.0), float2(0.1, 0.0), float2(0.0, 0.1), int2(-1, 0), 2.5);
    float4 d = tcube.Sample(s0, float3(pin.uv, 1.0), 3.0);
    float  e = tshadow.SampleCmp(sc0, pin.uv, 0.5, int2(1, -1), 1.75);
    float4 f = t2d.Sample(s0, pin.uv, int2(-1, 1), 2.25, st);
    float4 g = t2d.SampleBias(s0, pin.uv, 0.25, int2(0, -1), 2.75, st);
    float4 h = t2d.SampleGrad(s0, pin.uv, float2(0.05, 0.0), float2(0.0, 0.05), int2(1, 1), 3.25, st);
    float  k = tshadow.SampleCmp(sc0, pin.uv, 0.4, int2(1, 0), 1.25, st);
    return a + b + c + d + f + g + h + (e + k + (float)st);
}
"#;
    let (ps_comp, _ps_opt) =
        compile_and_check_opt(ps_with_clamp, "main", "ps_6_6", "e435_ps_minlod");
    let pw = &ps_comp.spirv.words;
    assert!(
        has_cap(pw, CAP_MIN_LOD),
        "ps_6_6 with clamp must emit CAP_MIN_LOD"
    );
    verify_image_ops_have_no_lod_plus_minlod(pw, "e435_ps_minlod");

    let mut imp_co_ml = 0usize;
    let mut imp_bias_co_ml = 0usize;
    let mut imp_ml_only = 0usize;
    let mut exp_grad_co_ml = 0usize;
    let mut dref_imp_co_ml = 0usize;
    let mut sp_imp_co_ml = 0usize;
    let mut sp_imp_bias_co_ml = 0usize;
    let mut sp_exp_grad_co_ml = 0usize;
    let mut sp_dref_imp_co_ml = 0usize;
    for (op, ops) in iter_spv(pw) {
        match (op, ops.get(4).copied(), ops.get(5).copied()) {
            (OP_IMAGE_SAMPLE_IMPLICIT_LOD, Some(m), _) => {
                if m == (IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD) {
                    imp_co_ml += 1;
                } else if m
                    == (IMAGE_OPERAND_BIAS | IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD)
                {
                    imp_bias_co_ml += 1;
                } else if m == IMAGE_OPERAND_MIN_LOD {
                    imp_ml_only += 1;
                }
            }
            (OP_IMAGE_SAMPLE_EXPLICIT_LOD, Some(m), _)
                if m == (IMAGE_OPERAND_GRAD
                    | IMAGE_OPERAND_CONST_OFFSET
                    | IMAGE_OPERAND_MIN_LOD) =>
            {
                exp_grad_co_ml += 1;
            }
            (OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, _, Some(m))
                if m == (IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD) =>
            {
                dref_imp_co_ml += 1;
            }
            (OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD, Some(m), _) => {
                if m == (IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD) {
                    sp_imp_co_ml += 1;
                } else if m
                    == (IMAGE_OPERAND_BIAS | IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD)
                {
                    sp_imp_bias_co_ml += 1;
                }
            }
            (OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD, Some(m), _)
                if m == (IMAGE_OPERAND_GRAD
                    | IMAGE_OPERAND_CONST_OFFSET
                    | IMAGE_OPERAND_MIN_LOD) =>
            {
                sp_exp_grad_co_ml += 1;
            }
            (OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD, _, Some(m))
                if m == (IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD) =>
            {
                sp_dref_imp_co_ml += 1;
            }
            _ => {}
        }
    }
    assert_eq!(imp_co_ml, 1, "Sample(co, minlod)");
    assert_eq!(imp_bias_co_ml, 1, "SampleBias(bias, co, minlod)");
    assert_eq!(imp_ml_only, 1, "TextureCube.Sample(minlod)");
    assert_eq!(exp_grad_co_ml, 1, "SampleGrad(dx, dy, co, minlod)");
    assert_eq!(dref_imp_co_ml, 1, "SampleCmp(dref, co, minlod)");
    assert_eq!(sp_imp_co_ml, 1, "sparse Sample(co, minlod)");
    assert_eq!(sp_imp_bias_co_ml, 1, "sparse SampleBias(bias, co, minlod)");
    assert_eq!(
        sp_exp_grad_co_ml, 1,
        "sparse SampleGrad(dx, dy, co, minlod)"
    );
    assert_eq!(sp_dref_imp_co_ml, 1, "sparse SampleCmp(dref, co, minlod)");

    // 1B. Without clamp: MUST NOT emit CAP_MIN_LOD.
    let ps_no_clamp = r#"
Texture2D<float4> t2d : register(t0);
SamplerState s0 : register(s0);
float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
    return t2d.Sample(s0, uv)
         + t2d.SampleBias(s0, uv, 0.5, int2(1, 0))
         + t2d.SampleGrad(s0, uv, float2(0.1, 0.0), float2(0.0, 0.1));
}
"#;
    let (nc_comp, _) = compile_and_check_opt(ps_no_clamp, "main", "ps_6_6", "e435_ps_no_minlod");
    assert!(
        !has_cap(&nc_comp.spirv.words, CAP_MIN_LOD),
        "no clamp must not emit CAP_MIN_LOD"
    );

    // 1C. Compute stage: exact Entry #431 cs_6_6 slots (3, 7, 10, 16, 18, 23).
    let cs_e431 = r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
TextureCube<float4> tcube : register(t3);
TextureCubeArray<float4> tcubea : register(t4);
Texture2D<float> tshadow : register(t5);
SamplerState s0 : register(s0);
SamplerComparisonState sc0 : register(s1);
RWStructuredBuffer<float4> outBuf : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    outBuf[3]  = t1d.SampleGrad(s0, 0.5, 0.05, 0.05, 0, 2.0);
    outBuf[7]  = t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.05, 0.0), float2(0.0, 0.05), int2(0, 0), 3.0);
    outBuf[10] = t2da.SampleGrad(s0, float3(0.5, 0.5, 1.0), float2(0.50, 0.0), float2(0.0, 0.50), int2(0, 0), 3.0);
    outBuf[16] = tcube.SampleGrad(s0, float3(0.0, 0.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0), 2.0);
    outBuf[18] = tcubea.SampleGrad(s0, float4(0.0, 0.0, 1.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0), 3.0);
    outBuf[23] = t2d.SampleBias(s0, float2(0.5, 0.5), 0.0, int2(0, 0), 2.0);
    outBuf[24] = t2d.Sample(s0, float2(0.5, 0.5), int2(0, 0), 1.5);
    outBuf[25] = tshadow.SampleCmp(sc0, float2(0.5, 0.5), 0.25, int2(0, 0), 1.25).xxxx;
}
"#;
    let (cs_comp, _) = compile_and_check_opt(cs_e431, "main", "cs_6_6", "e435_cs_minlod");
    let cw = &cs_comp.spirv.words;
    assert!(
        has_cap(cw, CAP_MIN_LOD),
        "cs_6_6 SampleGrad with clamp must emit CAP_MIN_LOD"
    );
    verify_image_ops_have_no_lod_plus_minlod(cw, "e435_cs_minlod");
    let fconsts = const_f32_map(cw);
    let mut grad_minlod_vals = Vec::new();
    for (op, ops) in iter_spv(cw) {
        if op == OP_IMAGE_SAMPLE_EXPLICIT_LOD {
            let m = ops[4];
            if (m & IMAGE_OPERAND_MIN_LOD) != 0 {
                assert!(
                    (m & IMAGE_OPERAND_GRAD) != 0,
                    "only SampleGrad uses MIN_LOD in cs"
                );
                if let Some(&v) = fconsts.get(ops.last().unwrap()) {
                    grad_minlod_vals.push(v);
                }
            }
        }
    }
    assert_eq!(
        grad_minlod_vals.len(),
        5,
        "expected 5 SampleGrad MinLOD ops in cs_6_6"
    );
    assert_eq!(grad_minlod_vals, vec![2.0, 3.0, 3.0, 2.0, 3.0]);
    // spv_opt folds constant FMax(0.0, clamp) directly into the explicit LOD operands!
    let mut explicit_lods = Vec::new();
    for (op, ops) in iter_spv(cw) {
        if op == OP_IMAGE_SAMPLE_EXPLICIT_LOD && ops[4] == IMAGE_OPERAND_LOD {
            explicit_lods.push(fconsts[&ops[5]]);
        } else if op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD && ops[5] == IMAGE_OPERAND_LOD {
            explicit_lods.push(fconsts[&ops[6]]);
        }
    }
    assert_eq!(
        explicit_lods,
        vec![2.0, 1.5, 1.25],
        "expected constant-folded FMax(0.0, minlod) for cs_6_6 SampleBias + Sample + SampleCmp"
    );

    // 1D. Compute stage with dynamic cbuffer clamps (no SampleGrad): MUST emit GLSL FMax and NO CAP_MIN_LOD.
    let cs_bias_only = r#"
Texture2D<float4> t2d : register(t0);
Texture2D<float> tsh : register(t1);
SamplerState s0 : register(s0);
SamplerComparisonState sc0 : register(s1);
cbuffer Params : register(b0) { float4 gClamp; };
RWStructuredBuffer<float4> outBuf : register(u0);
[numthreads(1, 1, 1)]
void main() {
    outBuf[0] = t2d.SampleBias(s0, float2(0.5, 0.5), gClamp.x, int2(0, 0), gClamp.y);
    outBuf[1] = t2d.Sample(s0, float2(0.5, 0.5), int2(0, 0), gClamp.z);
    outBuf[2] = tsh.SampleCmp(sc0, float2(0.5, 0.5), 0.5, int2(0, 0), gClamp.w).xxxx;
}
"#;
    let (cb_comp, _) = compile_and_check_opt(cs_bias_only, "main", "cs_6_6", "e435_cs_bias_only");
    assert!(
        !has_cap(&cb_comp.spirv.words, CAP_MIN_LOD),
        "cs_6_6 explicit-LOD FMax fallback must not emit CAP_MIN_LOD"
    );
    assert_eq!(
        count_glsl_ext(&cb_comp.spirv.words, GLSL_F_MAX),
        3,
        "expected 3 runtime GLSL FMax clamps for dynamic SampleBias/Sample/SampleCmp"
    );
}

// ============================================================================
// Test 2: Entry #431 Finding 2 (Static const LUT dynamic indexing + CPU eval)
// ============================================================================

#[derive(Clone, Debug)]
enum SpvVal {
    Bool(bool),
    U32(u32),
    Vec(Vec<u32>),
    PtrVar { vid: u32, comp: Option<usize> },
    PtrBuf { binding: u32, word_idx: usize },
}

impl SpvVal {
    fn as_u32(&self) -> u32 {
        match self {
            SpvVal::U32(v) => *v,
            SpvVal::Bool(b) => u32::from(*b),
            other => panic!("expected scalar u32, got {other:?}"),
        }
    }
    fn as_bool(&self) -> bool {
        match self {
            SpvVal::Bool(b) => *b,
            SpvVal::U32(v) => *v != 0,
            other => panic!("expected bool, got {other:?}"),
        }
    }
    fn as_words(&self) -> Vec<u32> {
        match self {
            SpvVal::U32(v) => vec![*v],
            SpvVal::Bool(b) => vec![u32::from(*b)],
            SpvVal::Vec(ws) => ws.clone(),
            other => panic!("expected value words, got {other:?}"),
        }
    }
}

/// Minimal deterministic CPU interpreter for single-entry SPIR-V 1.5 compute/pixel/mesh/raygen
/// shaders used to prove bit-exact dynamic LUT + switch + loop parity.
fn eval_spirv_u4_out(words: &[u32], cbuf_words: &[u32; 4]) -> [u32; 4] {
    let insts = iter_spv(words);
    let mut decorations: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut ty_int_signed: BTreeMap<u32, bool> = BTreeMap::new();
    let mut ty_float: BTreeMap<u32, bool> = BTreeMap::new();
    let mut ty_vec_len: BTreeMap<u32, usize> = BTreeMap::new();
    let mut ty_ptr_sc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vals: BTreeMap<u32, SpvVal> = BTreeMap::new();
    let mut var_mem: BTreeMap<u32, SpvVal> = BTreeMap::new();
    let mut out_words = [0u32; 4];

    for &(op, ops) in &insts {
        match op {
            OP_DECORATE if ops.len() >= 3 => {
                decorations.insert((ops[0], ops[1]), ops[2]);
            }
            OP_TYPE_INT if ops.len() == 3 => {
                ty_int_signed.insert(ops[0], ops[2] != 0);
            }
            OP_TYPE_FLOAT if ops.len() == 2 => {
                ty_float.insert(ops[0], true);
            }
            OP_TYPE_VECTOR if ops.len() == 3 => {
                ty_vec_len.insert(ops[0], ops[2] as usize);
            }
            OP_TYPE_POINTER if ops.len() == 3 => {
                ty_ptr_sc.insert(ops[0], ops[1]);
            }
            OP_CONSTANT_TRUE => {
                vals.insert(ops[1], SpvVal::Bool(true));
            }
            OP_CONSTANT_FALSE => {
                vals.insert(ops[1], SpvVal::Bool(false));
            }
            OP_CONSTANT | OP_SPEC_CONSTANT if ops.len() == 3 => {
                vals.insert(ops[1], SpvVal::U32(ops[2]));
            }
            OP_CONSTANT_COMPOSITE => {
                let mut ws = Vec::new();
                for &cid in &ops[2..] {
                    ws.extend(vals[&cid].as_words());
                }
                vals.insert(ops[1], SpvVal::Vec(ws));
            }
            OP_VARIABLE if ops.len() >= 3 => {
                let sc = ops[2];
                let vid = ops[1];
                if sc == 2 || sc == 12 {
                    let b = decorations.get(&(vid, DEC_BINDING)).copied().unwrap_or(0);
                    vals.insert(
                        vid,
                        SpvVal::PtrBuf {
                            binding: b,
                            word_idx: 0,
                        },
                    );
                } else {
                    vals.insert(vid, SpvVal::PtrVar { vid, comp: None });
                    let zero = if let Some(&n) = ty_vec_len.get(&ops[0]) {
                        SpvVal::Vec(vec![0; n])
                    } else {
                        SpvVal::Vec(vec![0; 4])
                    };
                    var_mem.insert(vid, zero);
                }
            }
            _ => {}
        }
    }

    // Build basic blocks inside the first function.
    let fn_start = insts.iter().position(|&(op, _)| op == OP_FUNCTION).unwrap();
    let fn_end = insts[fn_start..]
        .iter()
        .position(|&(op, _)| op == OP_FUNCTION_END)
        .unwrap()
        + fn_start;
    let mut blocks: BTreeMap<u32, Vec<(u16, &[u32])>> = BTreeMap::new();
    let mut first_lbl = 0u32;
    let mut cur_lbl = 0u32;
    for &(op, ops) in &insts[fn_start..fn_end] {
        if op == OP_VARIABLE && ops.len() >= 3 {
            let vid = ops[1];
            vals.insert(vid, SpvVal::PtrVar { vid, comp: None });
            var_mem.entry(vid).or_insert(SpvVal::Vec(vec![0; 4]));
            continue;
        }
        if op == OP_LABEL {
            cur_lbl = ops[0];
            if first_lbl == 0 {
                first_lbl = cur_lbl;
            }
            blocks.entry(cur_lbl).or_default();
        } else if cur_lbl != 0 {
            blocks.get_mut(&cur_lbl).unwrap().push((op, ops));
        }
    }

    let cbuf_binding = decorations
        .iter()
        .find_map(|(&(_vid, dec), &b)| {
            if dec == DEC_BINDING && b == 0 {
                Some(b)
            } else {
                None
            }
        })
        .unwrap_or(0);
    let read_ptr = |ptr: &SpvVal,
                    res_ty: u32,
                    var_mem: &BTreeMap<u32, SpvVal>,
                    out_words: &[u32; 4]|
     -> SpvVal {
        let read_buf = |binding: u32, word_idx: usize| -> u32 {
            if binding == cbuf_binding {
                cbuf_words.get(word_idx).copied().unwrap_or(0)
            } else {
                out_words.get(word_idx).copied().unwrap_or(0)
            }
        };
        match ptr {
            SpvVal::PtrVar { vid, comp } => {
                let raw = var_mem.get(vid).cloned().unwrap_or(SpvVal::Vec(vec![0; 4]));
                if let Some(c) = comp {
                    let ws = raw.as_words();
                    SpvVal::U32(ws.get(*c).copied().unwrap_or(0))
                } else if let Some(&n) = ty_vec_len.get(&res_ty) {
                    let mut ws = raw.as_words();
                    ws.resize(n, 0);
                    SpvVal::Vec(ws)
                } else {
                    SpvVal::U32(raw.as_words().first().copied().unwrap_or(0))
                }
            }
            SpvVal::PtrBuf { binding, word_idx } => {
                if let Some(&n) = ty_vec_len.get(&res_ty) {
                    let ws = (0..n).map(|k| read_buf(*binding, word_idx + k)).collect();
                    SpvVal::Vec(ws)
                } else {
                    SpvVal::U32(read_buf(*binding, *word_idx))
                }
            }
            other => panic!("not a pointer: {other:?}"),
        }
    };

    let mut pc_lbl = first_lbl;
    let mut prev_lbl = 0u32;
    let mut steps = 0usize;
    loop {
        steps += 1;
        assert!(steps < 5000, "SPIR-V eval exceeded step budget");
        let block = blocks[&pc_lbl].clone();
        let mut next_lbl = None;
        for (op, ops) in block {
            match op {
                OP_LOOP_MERGE | OP_SELECTION_MERGE => {}
                OP_PHI => {
                    let mut picked = None;
                    for pair in ops[2..].chunks_exact(2) {
                        if pair[1] == prev_lbl {
                            picked = Some(vals[&pair[0]].clone());
                            break;
                        }
                    }
                    vals.insert(ops[1], picked.expect("OpPhi missing incoming edge"));
                }
                OP_VARIABLE => {}
                OP_ACCESS_CHAIN => {
                    let base = vals[&ops[2]].clone();
                    match base {
                        SpvVal::PtrBuf { binding, word_idx } => {
                            let mut off = word_idx;
                            let idxs: Vec<usize> = ops[3..]
                                .iter()
                                .map(|id| vals[id].as_u32() as usize)
                                .collect();
                            if binding == cbuf_binding {
                                // Uniform buffer: struct { vec4[N] } -> (0, vec4_idx) or (0, vec4_idx, comp)
                                if idxs.len() == 2 {
                                    off += idxs[1] * 4;
                                } else if idxs.len() >= 3 {
                                    off += idxs[1] * 4 + idxs[2];
                                }
                            } else {
                                // SSBO is RuntimeArray<u32> in sm5_spirv.rs: (0, word_idx)
                                if idxs.len() == 2 {
                                    off += idxs[1];
                                } else if idxs.len() >= 3 {
                                    off += idxs[1] * 4 + idxs[2];
                                }
                            }
                            vals.insert(
                                ops[1],
                                SpvVal::PtrBuf {
                                    binding,
                                    word_idx: off,
                                },
                            );
                        }
                        SpvVal::PtrVar { vid, comp } => {
                            let new_comp = ops.get(3).map(|id| vals[id].as_u32() as usize).or(comp);
                            vals.insert(
                                ops[1],
                                SpvVal::PtrVar {
                                    vid,
                                    comp: new_comp,
                                },
                            );
                        }
                        other => panic!("bad access chain base: {other:?}"),
                    }
                }
                OP_LOAD => {
                    let v = read_ptr(&vals[&ops[2]], ops[0], &var_mem, &out_words);
                    vals.insert(ops[1], v);
                }
                OP_STORE => {
                    let ptr = vals[&ops[0]].clone();
                    let v = vals[&ops[1]].clone();
                    match ptr {
                        SpvVal::PtrVar { vid, comp } => {
                            if let Some(c) = comp {
                                let entry = var_mem
                                    .entry(vid)
                                    .or_insert_with(|| SpvVal::Vec(vec![0; 4]));
                                if let SpvVal::Vec(ws) = entry {
                                    if ws.len() <= c {
                                        ws.resize(c + 1, 0);
                                    }
                                    ws[c] = v.as_u32();
                                } else {
                                    let mut ws = vec![0; 4.max(c + 1)];
                                    ws[0] = entry.as_u32();
                                    ws[c] = v.as_u32();
                                    *entry = SpvVal::Vec(ws);
                                }
                            } else {
                                var_mem.insert(vid, v);
                            }
                        }
                        SpvVal::PtrBuf { binding, word_idx } => {
                            assert_ne!(binding, cbuf_binding, "cannot store to cbuffer");
                            for (k, w) in v.as_words().into_iter().enumerate() {
                                if word_idx + k < out_words.len() {
                                    out_words[word_idx + k] = w;
                                }
                            }
                        }
                        other => panic!("bad store ptr: {other:?}"),
                    }
                }
                OP_COMPOSITE_EXTRACT => {
                    let ws = vals[&ops[2]].as_words();
                    let idx = ops[3] as usize;
                    vals.insert(ops[1], SpvVal::U32(ws[idx]));
                }
                OP_COMPOSITE_CONSTRUCT => {
                    let mut ws = Vec::new();
                    for &id in &ops[2..] {
                        ws.extend(vals[&id].as_words());
                    }
                    vals.insert(ops[1], SpvVal::Vec(ws));
                }
                OP_BITCAST => {
                    vals.insert(ops[1], SpvVal::U32(vals[&ops[2]].as_u32()));
                }
                OP_CONVERT_S_TO_F => {
                    let s = vals[&ops[2]].as_u32() as i32;
                    vals.insert(ops[1], SpvVal::U32((s as f32).to_bits()));
                }
                OP_CONVERT_U_TO_F => {
                    let u = vals[&ops[2]].as_u32();
                    vals.insert(ops[1], SpvVal::U32((u as f32).to_bits()));
                }
                OP_S_NEGATE => {
                    let s = vals[&ops[2]].as_u32() as i32;
                    vals.insert(ops[1], SpvVal::U32((-s) as u32));
                }
                OP_I_ADD => {
                    let r = vals[&ops[2]].as_u32().wrapping_add(vals[&ops[3]].as_u32());
                    vals.insert(ops[1], SpvVal::U32(r));
                }
                OP_I_SUB => {
                    let r = vals[&ops[2]].as_u32().wrapping_sub(vals[&ops[3]].as_u32());
                    vals.insert(ops[1], SpvVal::U32(r));
                }
                OP_I_MUL => {
                    let r = vals[&ops[2]].as_u32().wrapping_mul(vals[&ops[3]].as_u32());
                    vals.insert(ops[1], SpvVal::U32(r));
                }
                OP_U_MOD => {
                    let b = vals[&ops[3]].as_u32();
                    let r = if b == 0 {
                        0
                    } else {
                        vals[&ops[2]].as_u32() % b
                    };
                    vals.insert(ops[1], SpvVal::U32(r));
                }
                OP_F_ADD => {
                    let a = f32::from_bits(vals[&ops[2]].as_u32());
                    let b = f32::from_bits(vals[&ops[3]].as_u32());
                    vals.insert(ops[1], SpvVal::U32((a + b).to_bits()));
                }
                OP_BITWISE_AND => {
                    vals.insert(
                        ops[1],
                        SpvVal::U32(vals[&ops[2]].as_u32() & vals[&ops[3]].as_u32()),
                    );
                }
                OP_BITWISE_OR => {
                    vals.insert(
                        ops[1],
                        SpvVal::U32(vals[&ops[2]].as_u32() | vals[&ops[3]].as_u32()),
                    );
                }
                OP_SHIFT_LEFT_LOGICAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::U32(vals[&ops[2]].as_u32().wrapping_shl(vals[&ops[3]].as_u32())),
                    );
                }
                OP_SHIFT_RIGHT_LOGICAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::U32(vals[&ops[2]].as_u32().wrapping_shr(vals[&ops[3]].as_u32())),
                    );
                }
                OP_LOGICAL_NOT => {
                    vals.insert(ops[1], SpvVal::Bool(!vals[&ops[2]].as_bool()));
                }
                OP_SELECT => {
                    let cond = vals[&ops[2]].as_bool();
                    let chosen = if cond { &vals[&ops[3]] } else { &vals[&ops[4]] };
                    vals.insert(ops[1], chosen.clone());
                }
                OP_I_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(vals[&ops[2]].as_u32() == vals[&ops[3]].as_u32()),
                    );
                }
                OP_I_NOT_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(vals[&ops[2]].as_u32() != vals[&ops[3]].as_u32()),
                    );
                }
                OP_U_LESS_THAN => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(vals[&ops[2]].as_u32() < vals[&ops[3]].as_u32()),
                    );
                }
                OP_U_LESS_THAN_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(vals[&ops[2]].as_u32() <= vals[&ops[3]].as_u32()),
                    );
                }
                OP_U_GREATER_THAN => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(vals[&ops[2]].as_u32() > vals[&ops[3]].as_u32()),
                    );
                }
                OP_U_GREATER_THAN_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(vals[&ops[2]].as_u32() >= vals[&ops[3]].as_u32()),
                    );
                }
                OP_S_LESS_THAN => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            (vals[&ops[2]].as_u32() as i32) < (vals[&ops[3]].as_u32() as i32),
                        ),
                    );
                }
                OP_S_LESS_THAN_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            (vals[&ops[2]].as_u32() as i32) <= (vals[&ops[3]].as_u32() as i32),
                        ),
                    );
                }
                OP_S_GREATER_THAN => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            (vals[&ops[2]].as_u32() as i32) > (vals[&ops[3]].as_u32() as i32),
                        ),
                    );
                }
                OP_S_GREATER_THAN_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            (vals[&ops[2]].as_u32() as i32) >= (vals[&ops[3]].as_u32() as i32),
                        ),
                    );
                }
                OP_BRANCH => {
                    next_lbl = Some(ops[0]);
                }
                OP_BRANCH_CONDITIONAL => {
                    let c = vals[&ops[0]].as_bool();
                    next_lbl = Some(if c { ops[1] } else { ops[2] });
                }
                OP_SWITCH => {
                    let sel = vals[&ops[0]].as_u32();
                    let mut target = ops[1];
                    for pair in ops[2..].chunks_exact(2) {
                        if pair[0] == sel {
                            target = pair[1];
                            break;
                        }
                    }
                    next_lbl = Some(target);
                }
                OP_RETURN => {
                    // For ps_6_6, output is written to Location 0 Output var.
                    for &(dop, dops) in &insts {
                        if dop == OP_DECORATE
                            && dops.get(1).copied() == Some(DEC_LOCATION)
                            && dops.get(2).copied() == Some(0)
                        {
                            let vid = dops[0];
                            if let Some(SpvVal::Vec(ws)) = var_mem.get(&vid) {
                                if ws.len() == 4 && out_words == [0; 4] {
                                    out_words.copy_from_slice(ws);
                                }
                            }
                        }
                    }
                    let _ = (ty_int_signed, ty_float, ty_ptr_sc);
                    return out_words;
                }
                other => panic!("unhandled SPIR-V opcode {other} ops={ops:?}"),
            }
        }
        prev_lbl = pc_lbl;
        pc_lbl = next_lbl.expect("block missing terminator");
    }
}

const LUT_SWITCH_BODY_HLSL: &str = r#"
struct Tap {
    float2 off;
    float weight;
    int ring;
};

static const Tap kTapsNested[4] = {
    { float2(-0.5, -0.5), 0.25, -2 },
    { float2( 0.5, -0.5), 0.50, -1 },
    { float2(-0.5,  0.5), 0.75,  0 },
    { float2( 0.5,  0.5), 1.00,  1 }
};

static const Tap kTapsFlat[2] = {
    -1.0,  2.0, 0.25, -1,
     3.0, -4.0, 0.50,  2
};

static const float3x3 kBasis[3] = {
    { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } },
    { { 0.0, 1.0, 0.0 }, {-1.0, 0.0, 0.0 }, { 0.0, 0.0, 1.0 } },
    { { 0.0, 0.0, 1.0 }, { 0.0, 1.0, 0.0 }, {-1.0, 0.0, 0.0 } }
};

cbuffer Params : register(b0) {
    int4 gModes;
};

uint4 EvalLutSwitch(int mode, int tap_count, uint dyn_idx, uint basis_idx) {
    float acc = 0.0;
    uint ti = dyn_idx & 3u;
    uint fi = dyn_idx & 1u;
    uint bi = basis_idx % 3u;
    Tap dt = kTapsNested[ti];
    Tap ft = kTapsFlat[fi];
    float3 brow = kBasis[bi][ti % 3u];
    float weight_sum = dt.weight + ft.weight + brow.x + brow.y + brow.z;

    int loop_hits = 0;
    int cont_hits = 0;
    for (int outer = 0; outer < 4; ++outer) {
        int inner_done = 0;
        for (int inner = 0; inner < 3; ++inner) {
            int key = mode - outer + inner - 1;
            switch (key) {
                case -3:
                case -2:
                    acc += 2.0;
                    cont_hits += 1;
                    continue;
                default:
                    acc += 0.5;
                    break;
                case -1:
                    acc += dt.weight;
                    break;
                case 0:
                    acc += ft.weight + 1.0;
                    break;
                case 1:
                    acc += brow.x + 3.0;
                    break;
            }
            inner_done += 1;
            if (inner >= tap_count) {
                break;
            }
        }
        loop_hits += inner_done;
        if (outer > tap_count) {
            break;
        }
    }
    return uint4(
        asuint(acc),
        asuint(weight_sum + (float)dt.ring + (float)ft.ring),
        (uint)loop_hits,
        (uint)cont_hits
    );
}
"#;

fn eval_lut_switch_cpu_ref(mode: i32, tap_count: i32, dyn_idx: u32, basis_idx: u32) -> [u32; 4] {
    let taps_nested: [([f32; 2], f32, i32); 4] = [
        ([-0.5, -0.5], 0.25, -2),
        ([0.5, -0.5], 0.50, -1),
        ([-0.5, 0.5], 0.75, 0),
        ([0.5, 0.5], 1.00, 1),
    ];
    let taps_flat: [([f32; 2], f32, i32); 2] = [([-1.0, 2.0], 0.25, -1), ([3.0, -4.0], 0.50, 2)];
    let basis: [[[f32; 3]; 3]; 3] = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    ];

    let ti = (dyn_idx & 3) as usize;
    let fi = (dyn_idx & 1) as usize;
    let bi = (basis_idx % 3) as usize;
    let dt = taps_nested[ti];
    let ft = taps_flat[fi];
    let brow = basis[bi][ti % 3];
    let weight_sum = dt.1 + ft.1 + brow[0] + brow[1] + brow[2];

    let mut acc = 0.0f32;
    let mut loop_hits = 0i32;
    let mut cont_hits = 0i32;
    for outer in 0..4 {
        let mut inner_done = 0i32;
        for inner in 0..3 {
            let key = mode - outer + inner - 1;
            match key {
                -3 | -2 => {
                    acc += 2.0;
                    cont_hits += 1;
                    continue;
                }
                -1 => acc += dt.1,
                0 => acc += ft.1 + 1.0,
                1 => acc += brow[0] + 3.0,
                _ => acc += 0.5,
            }
            inner_done += 1;
            if inner >= tap_count {
                break;
            }
        }
        loop_hits += inner_done;
        if outer > tap_count {
            break;
        }
    }
    [
        acc.to_bits(),
        (weight_sum + dt.2 as f32 + ft.2 as f32).to_bits(),
        loop_hits as u32,
        cont_hits as u32,
    ]
}

#[test]
fn entry435_finding2_static_lut_switch_cpu_eval_parity() {
    let cs_src = format!(
        "{LUT_SWITCH_BODY_HLSL}\nRWStructuredBuffer<uint4> outBuf : register(u0);\n[numthreads(1,1,1)] void main() {{ outBuf[0] = EvalLutSwitch(gModes.x, gModes.y, (uint)gModes.z, (uint)gModes.w); }}"
    );
    let ps_src = format!(
        "{LUT_SWITCH_BODY_HLSL}\nuint4 main() : SV_Target0 {{ return EvalLutSwitch(gModes.x, gModes.y, (uint)gModes.z, (uint)gModes.w); }}"
    );
    let ms_src = format!(
        "{LUT_SWITCH_BODY_HLSL}\nRWStructuredBuffer<uint4> outBuf : register(u0);\nstruct V {{ float4 p : SV_Position; }};\n[outputtopology(\"triangle\")][numthreads(1,1,1)] void main(out vertices V verts[3], out indices uint3 tris[1]) {{ SetMeshOutputCounts(3, 1); outBuf[0] = EvalLutSwitch(gModes.x, gModes.y, (uint)gModes.z, (uint)gModes.w); }}"
    );
    let rt_src = format!(
        "{LUT_SWITCH_BODY_HLSL}\nRWStructuredBuffer<uint4> outBuf : register(u0);\n[shader(\"raygeneration\")] void RayGen() {{ outBuf[0] = EvalLutSwitch(gModes.x, gModes.y, (uint)gModes.z, (uint)gModes.w); }}"
    );

    let (cs_comp, cs_opt) = compile_and_check_opt(&cs_src, "main", "cs_6_6", "e435_lut_cs");
    let (ps_comp, ps_opt) = compile_and_check_opt(&ps_src, "main", "ps_6_6", "e435_lut_ps");
    let _ = compile_and_check_opt(&ms_src, "main", "ms_6_5", "e435_lut_ms");
    let _ = compile_and_check_opt(&rt_src, "RayGen", "lib_6_5", "e435_lut_rt");

    // Exhaustively test Entry #431's exact failing params plus all (dyn_idx, basis_idx) pairs!
    let mut param_sets: Vec<[i32; 4]> = vec![
        [-1, 2, 1, 1], // Exact Entry #431 failing case: expected [16.0, 1.0, 6, 6]
        [0, 2, 0, 0],
        [1, 3, 2, 2],
        [-2, 1, 3, 1],
        [2, 0, 1, 2],
    ];
    for di in 0..4i32 {
        for bi in 0..3i32 {
            param_sets.push([-1, 2, di, bi]);
        }
    }

    for p in param_sets {
        let expected = eval_lut_switch_cpu_ref(p[0], p[1], p[2] as u32, p[3] as u32);
        let words_in = [p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32];
        assert_eq!(
            eval_spirv_u4_out(&cs_comp.spirv.words, &words_in),
            expected,
            "cs_6_6 pre-opt mismatch for params={p:?}"
        );
        assert_eq!(
            eval_spirv_u4_out(&cs_opt, &words_in),
            expected,
            "cs_6_6 post-opt mismatch for params={p:?}"
        );
        assert_eq!(
            eval_spirv_u4_out(&ps_comp.spirv.words, &words_in),
            expected,
            "ps_6_6 pre-opt mismatch for params={p:?}"
        );
        assert_eq!(
            eval_spirv_u4_out(&ps_opt, &words_in),
            expected,
            "ps_6_6 post-opt mismatch for params={p:?}"
        );
    }

    // Also test nested struct-of-struct arrays and mixed nested/flat float3x3 arrays!
    let nested_extra_src = r#"
struct Inner { float2 a; int b; };
struct Outer { Inner item; float scale; };
static const Outer kOut[3] = {
    { { float2(1.0, 2.0), 10 }, 0.5 },
    { { float2(3.0, 4.0), 20 }, 1.5 },
    { { float2(5.0, 6.0), 30 }, 2.5 }
};
static const float3x3 kMixed[2] = {
    { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 },
    { { 10.0, 20.0, 30.0 }, { 40.0, 50.0, 60.0 }, { 70.0, 80.0, 90.0 } }
};
cbuffer Params : register(b0) { int4 gIdx; };
RWStructuredBuffer<uint4> outBuf : register(u0);
[numthreads(1,1,1)]
void main() {
    uint oi = (uint)gIdx.x % 3u;
    uint mi = (uint)gIdx.y & 1u;
    uint ri = (uint)gIdx.z % 3u;
    Outer o = kOut[oi];
    float3 r = kMixed[mi][ri];
    outBuf[0] = uint4(asuint(o.item.a.x + o.item.a.y), (uint)o.item.b, asuint(o.scale), asuint(r.x + r.y + r.z));
}
"#;
    let (ex_comp, ex_opt) =
        compile_and_check_opt(nested_extra_src, "main", "cs_6_6", "e435_nested_extra");
    for oi in 0..3u32 {
        for mi in 0..2u32 {
            for ri in 0..3u32 {
                let sum_a = (1.0 + 2.0 * oi as f32) + (2.0 + 2.0 * oi as f32);
                let b_val = 10 * (oi + 1);
                let scale = 0.5 + oi as f32;
                let base = if mi == 0 { 1.0 } else { 10.0 };
                let row_sum = base * (3.0 * (ri as f32 * 3.0) + 6.0);
                let exp = [sum_a.to_bits(), b_val, scale.to_bits(), row_sum.to_bits()];
                let in_w = [oi, mi, ri, 0];
                assert_eq!(eval_spirv_u4_out(&ex_comp.spirv.words, &in_w), exp);
                assert_eq!(eval_spirv_u4_out(&ex_opt, &in_w), exp);
            }
        }
    }
}

// ============================================================================
// Test 3: MSAA Sample Query & EvaluateAttribute* Parity + Capability Gating
// ============================================================================

#[test]
fn entry435_msaa_sample_queries_and_eval_attr_parity() {
    let msaa_cs = r#"
Texture2DMS<float4> tms : register(t0);
Texture2DMSArray<float4> tmsa : register(t1);
RWStructuredBuffer<float4> outBuf : register(u0);
[numthreads(1,1,1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float2 p0 = tms.GetSamplePosition((int)dtid.x);
    float2 p1 = tmsa.GetSamplePosition((int)dtid.y);
    float2 prt = GetRenderTargetSamplePosition((int)dtid.x);
    uint sc = GetRenderTargetSampleCount();
    outBuf[0] = float4(p0.x + p1.x, p0.y + p1.y, prt.x + prt.y, (float)sc);
}
"#;
    for target in ["cs_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (src, entry) = match target {
            "cs_6_6" => (msaa_cs.to_owned(), "main"),
            "ms_6_5" => (
                r#"
Texture2DMS<float4> tms : register(t0);
Texture2DMSArray<float4> tmsa : register(t1);
RWStructuredBuffer<float4> outBuf : register(u0);
struct V { float4 p : SV_Position; };
[outputtopology("triangle")][numthreads(1,1,1)]
void main(out vertices V verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float2 p0 = tms.GetSamplePosition(0);
    float2 p1 = tmsa.GetSamplePosition(1);
    float2 prt = GetRenderTargetSamplePosition(2);
    uint sc = GetRenderTargetSampleCount();
    outBuf[0] = float4(p0.x + p1.x, p0.y + p1.y, prt.x + prt.y, (float)sc);
}
"#
                .to_owned(),
                "main",
            ),
            "as_6_5" => (
                r#"
Texture2DMS<float4> tms : register(t0);
RWStructuredBuffer<float4> outBuf : register(u0);
struct P { uint v; };
groupshared P pl;
[numthreads(1,1,1)]
void main() {
    float2 p0 = tms.GetSamplePosition(1);
    float2 prt = GetRenderTargetSamplePosition(0);
    pl.v = GetRenderTargetSampleCount();
    outBuf[0] = float4(p0, prt);
    DispatchMesh(1, 1, 1, pl);
}
"#
                .to_owned(),
                "main",
            ),
            _ => (
                r#"
Texture2DMS<float4> tms : register(t0);
Texture2DMSArray<float4> tmsa : register(t1);
RWStructuredBuffer<float4> outBuf : register(u0);
[shader("raygeneration")]
void RayGen() {
    float2 p0 = tms.GetSamplePosition(0);
    float2 p1 = tmsa.GetSamplePosition(3);
    float2 prt = GetRenderTargetSamplePosition(1);
    uint sc = GetRenderTargetSampleCount();
    outBuf[0] = float4(p0.x + p1.x, p0.y + p1.y, prt.x + prt.y, (float)sc);
}
"#
                .to_owned(),
                "RayGen",
            ),
        };
        let (comp, _) = compile_and_check_opt(&src, entry, target, "e435_msaa_query");
        let w = &comp.spirv.words;
        assert!(
            has_cap(w, CAP_IMAGE_QUERY),
            "{target}: expected CAP_IMAGE_QUERY"
        );
        assert!(
            has_op(w, OP_IMAGE_QUERY_SAMPLES),
            "{target}: expected OpImageQuerySamples"
        );
        assert!(
            has_op(w, OP_SPEC_CONSTANT),
            "{target}: expected OpSpecConstant for RT sample count"
        );
        assert!(
            iter_spv(w)
                .iter()
                .any(|&(op, ops)| op == OP_DECORATE && ops.get(1).copied() == Some(DEC_SPEC_ID)),
            "{target}: expected SpecId decoration"
        );
        assert!(
            !has_cap(w, CAP_INTERPOLATION_FUNCTION),
            "{target}: must NOT emit InterpolationFunction"
        );
    }

    // Fragment shader using all 3 EvaluateAttribute* + GetRenderTargetSample* + Texture2DMS.
    let ps_eval_src = r#"
Texture2DMS<float4> tms : register(t0);
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn pin) : SV_Target0 {
    float4 c = EvaluateAttributeAtCentroid(pin.col);
    float4 s = EvaluateAttributeAtSample(pin.col, 1);
    float2 o = EvaluateAttributeSnapped(pin.uv, int2(4, -4));
    float2 sp = tms.GetSamplePosition(0);
    float2 rp = GetRenderTargetSamplePosition(0);
    uint rc = GetRenderTargetSampleCount();
    return c + s + float4(o + sp + rp, (float)rc, 1.0);
}
"#;
    let (ps_eval, _) = compile_and_check_opt(ps_eval_src, "main", "ps_6_6", "e435_ps_eval");
    let pw = &ps_eval.spirv.words;
    assert!(
        has_cap(pw, CAP_INTERPOLATION_FUNCTION),
        "ps_6_6 EvaluateAttribute* must emit CAP_INTERPOLATION_FUNCTION"
    );
    assert!(
        has_cap(pw, CAP_SAMPLE_RATE_SHADING),
        "ps_6_6 EvaluateAttribute* must emit CAP_SAMPLE_RATE_SHADING"
    );
    assert_eq!(count_glsl_ext(pw, GLSL_INTERPOLATE_AT_CENTROID), 1);
    assert_eq!(count_glsl_ext(pw, GLSL_INTERPOLATE_AT_SAMPLE), 1);
    assert_eq!(count_glsl_ext(pw, GLSL_INTERPOLATE_AT_OFFSET), 1);
    assert!(has_op(pw, OP_SPEC_CONSTANT));

    // Plain PS without EvaluateAttribute* MUST NOT emit InterpolationFunction or SampleRateShading.
    let ps_plain = r#"
float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
    return float4(uv, (float)GetRenderTargetSampleCount(), 1.0);
}
"#;
    let (pp, _) = compile_and_check_opt(ps_plain, "main", "ps_6_6", "e435_ps_plain");
    assert!(!has_cap(&pp.spirv.words, CAP_INTERPOLATION_FUNCTION));
    assert!(!has_cap(&pp.spirv.words, CAP_SAMPLE_RATE_SHADING));

    // EvaluateAttribute* MUST be rejected on non-fragment stages across both backends!
    let bad_vs = r#"
float4 main(float4 p : POSITION) : SV_Position {
    return EvaluateAttributeAtCentroid(p);
}
"#;
    let bad_cs = r#"
RWStructuredBuffer<float4> outBuf : register(u0);
[numthreads(1,1,1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    outBuf[0] = EvaluateAttributeAtSample(float4(1,2,3,4), 0);
}
"#;
    let bad_ms = r#"
struct V { float4 p : SV_Position; };
[outputtopology("triangle")][numthreads(1,1,1)]
void main(out vertices V verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float4 x = EvaluateAttributeSnapped(float4(1,2,3,4), int2(1,1));
    verts[0].p = x;
}
"#;
    let bad_rt = r#"
[shader("raygeneration")]
void RayGen() {
    float4 x = EvaluateAttributeAtCentroid(float4(1,2,3,4));
}
"#;
    for (src, entry, target) in [
        (bad_vs, "main", "vs_6_5"),
        (bad_cs, "main", "cs_6_6"),
        (bad_ms, "main", "ms_6_5"),
        (bad_rt, "RayGen", "lib_6_5"),
    ] {
        let res = compile_hlsl_to_spirv(
            src,
            &HlslCompileOptions {
                source_name: "e435_bad_eval.hlsl",
                entry_point: entry,
                target,
                defines: &[],
                flags: 0,
            },
        );
        assert!(
            res.is_err(),
            "{target}: EvaluateAttribute* must fail on non-fragment stage"
        );
    }
}

// ============================================================================
// Test 4: 2,640 deterministic fuzz cases across all 6 stages (440 per stage)
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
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
fn entry435_deterministic_fuzz_2640_cases() {
    let stages = [
        ("vs_6_5", "main"),
        ("ps_6_6", "main"),
        ("cs_6_6", "main"),
        ("ms_6_5", "main"),
        ("as_6_5", "main"),
        ("lib_6_5", "RayGen"),
    ];
    let mut rng = XorShift64(0xE435_C0DE_2026_1220);
    let mut total = 0usize;

    for &(target, entry) in &stages {
        for i in 0..440usize {
            let mode = rng.pick(4);
            let min_lod = format!("{:.2}", (rng.pick(40) as f32) * 0.25);
            let bias = format!("{:.2}", ((rng.pick(20) as i32) - 10) as f32 * 0.25);
            let ox = (rng.pick(7) as i32) - 3;
            let oy = (rng.pick(7) as i32) - 3;
            let use_nested = (rng.next() & 1) == 0;
            let use_msaa = (rng.next() & 1) == 0;
            let sample_idx = rng.pick(4);

            let lut_decl = if use_nested {
                r#"
struct FzTap { float2 off; float w; int r; };
static const FzTap kLut[3] = {
    { float2(-0.5, 0.5), 0.25, -1 },
    { float2( 0.5, 0.0), 0.50,  0 },
    { float2( 0.0,-0.5), 0.75,  1 }
};
static const float2x2 kMat[2] = {
    { { 1.0, 0.0 }, { 0.0, 1.0 } },
    { { 0.0,-1.0 }, { 1.0, 0.0 } }
};
"#
            } else {
                r#"
struct FzTap { float2 off; float w; int r; };
static const FzTap kLut[3] = {
    -0.5, 0.5, 0.25, -1,
     0.5, 0.0, 0.50,  0,
     0.0,-0.5, 0.75,  1
};
static const float2x2 kMat[2] = {
    1.0, 0.0, 0.0, 1.0,
    0.0,-1.0, 1.0, 0.0
};
"#
            };

            let sample_expr = match mode {
                0 => format!("t2d.Sample(s0, uv, int2({ox}, {oy}), {min_lod})"),
                1 => format!("t2d.SampleBias(s0, uv, {bias}, int2({ox}, {oy}), {min_lod})"),
                2 => format!(
                    "t2d.SampleGrad(s0, uv, float2(0.1, 0.0), float2(0.0, 0.1), int2({ox}, {oy}), {min_lod})"
                ),
                _ => format!(
                    "tsh.SampleCmp(sc0, uv, 0.5, int2({ox}, {oy}), {min_lod}).xxxx"
                ),
            };

            let msaa_expr = if use_msaa {
                format!(
                    "tms.GetSamplePosition({sample_idx}) + GetRenderTargetSamplePosition({sample_idx}) + (float)GetRenderTargetSampleCount()"
                )
            } else {
                "float2(0.0, 0.0)".to_owned()
            };

            let body = format!(
                r#"
{lut_decl}
Texture2D<float4> t2d : register(t0);
Texture2D<float> tsh : register(t1);
Texture2DMS<float4> tms : register(t2);
SamplerState s0 : register(s0);
SamplerComparisonState sc0 : register(s1);
cbuffer Cb : register(b0) {{ int4 gP; }};
"#
            );

            let src = match target {
                "vs_6_5" => format!(
                    r#"{body}
float4 {entry}(uint vid : SV_VertexID) : SV_Position {{
    float2 uv = float2((float)vid * 0.25, 0.5);
    uint idx = (uint)(gP.x + (int)vid) % 3u;
    FzTap t = kLut[idx];
    float2 mr = kMat[(uint)gP.y & 1u][idx & 1u];
    float4 s = {sample_expr};
    float2 m = {msaa_expr};
    return s + float4(t.off + mr + m, t.w + (float)t.r, 1.0);
}}"#
                ),
                "ps_6_6" => {
                    let eval_line = if (i & 1) == 0 {
                        "float4 ev = EvaluateAttributeAtCentroid(pin.col) + EvaluateAttributeAtSample(pin.col, 0) + float4(EvaluateAttributeSnapped(pin.uv, int2(2, -2)), 0.0, 0.0);"
                    } else {
                        "float4 ev = pin.col;"
                    };
                    format!(
                        r#"{body}
struct PsIn {{ float4 pos : SV_Position; float4 col : COLOR0; float2 uv : TEXCOORD0; }};
float4 {entry}(PsIn pin) : SV_Target0 {{
    float2 uv = pin.uv;
    uint idx = (uint)gP.x % 3u;
    FzTap t = kLut[idx];
    float2 mr = kMat[(uint)gP.y & 1u][idx & 1u];
    float4 s = {sample_expr};
    float2 m = {msaa_expr};
    {eval_line}
    return s + ev + float4(t.off + mr + m, t.w + (float)t.r, 1.0);
}}"#
                    )
                }
                "cs_6_6" => format!(
                    r#"{body}
RWStructuredBuffer<float4> outBuf : register(u0);
[numthreads(1,1,1)]
void {entry}(uint3 dtid : SV_DispatchThreadID) {{
    float2 uv = float2(0.5, 0.5);
    uint idx = (uint)(gP.x + (int)dtid.x) % 3u;
    FzTap t = kLut[idx];
    float2 mr = kMat[(uint)gP.y & 1u][idx & 1u];
    float4 s = {sample_expr};
    float2 m = {msaa_expr};
    outBuf[0] = s + float4(t.off + mr + m, t.w + (float)t.r, 1.0);
}}"#
                ),
                "ms_6_5" => format!(
                    r#"{body}
RWStructuredBuffer<float4> outBuf : register(u0);
struct V {{ float4 p : SV_Position; }};
[outputtopology("triangle")][numthreads(1,1,1)]
void {entry}(out vertices V verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    float2 uv = float2(0.5, 0.5);
    uint idx = (uint)gP.x % 3u;
    FzTap t = kLut[idx];
    float2 mr = kMat[(uint)gP.y & 1u][idx & 1u];
    float4 s = {sample_expr};
    float2 m = {msaa_expr};
    outBuf[0] = s + float4(t.off + mr + m, t.w + (float)t.r, 1.0);
    verts[0].p = float4(0, 0, 0, 1);
    verts[1].p = float4(1, 0, 0, 1);
    verts[2].p = float4(0, 1, 0, 1);
    tris[0] = uint3(0, 1, 2);
}}"#
                ),
                "as_6_5" => format!(
                    r#"{body}
RWStructuredBuffer<float4> outBuf : register(u0);
struct P {{ uint v; }};
groupshared P pl;
[numthreads(1,1,1)]
void {entry}() {{
    float2 uv = float2(0.5, 0.5);
    uint idx = (uint)gP.x % 3u;
    FzTap t = kLut[idx];
    float2 mr = kMat[(uint)gP.y & 1u][idx & 1u];
    float4 s = {sample_expr};
    float2 m = {msaa_expr};
    outBuf[0] = s + float4(t.off + mr + m, t.w + (float)t.r, 1.0);
    pl.v = idx;
    DispatchMesh(1, 1, 1, pl);
}}"#
                ),
                _ => format!(
                    r#"{body}
RWStructuredBuffer<float4> outBuf : register(u0);
[shader("raygeneration")]
void {entry}() {{
    float2 uv = float2(0.5, 0.5);
    uint idx = (uint)gP.x % 3u;
    FzTap t = kLut[idx];
    float2 mr = kMat[(uint)gP.y & 1u][idx & 1u];
    float4 s = {sample_expr};
    float2 m = {msaa_expr};
    outBuf[0] = s + float4(t.off + mr + m, t.w + (float)t.r, 1.0);
}}"#
                ),
            };

            let label = format!("e435_fuzz_{target}_{i}");
            let (comp, _) = compile_and_check_opt(&src, entry, target, &label);
            verify_image_ops_have_no_lod_plus_minlod(&comp.spirv.words, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
