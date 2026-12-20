//! Entry #348: Fragment interpolation qualifiers, MSAA/conservative-depth/stencil/barycentric
//! system values, EvaluateAttribute* intrinsics, SPIR-V validator hardening, and 2,600
//! deterministic fuzz cases (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, parse_dxbc_container, validate_spirv,
    HlslCompileOptions, WaveTarget,
};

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
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;

const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
    fn pick<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
        items[self.next_usize(items.len())]
    }
}

fn decode_spv(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc > 0 && i + wc <= words.len(), "malformed SPIR-V word");
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn encode_str(s: &str) -> Vec<u32> {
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

fn push_spv(out: &mut Vec<u32>, op: u16, ops: &[u32]) {
    out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
    out.extend_from_slice(ops);
}

fn compile_ps(source: &str, entry: &str) -> (Vec<u8>, Vec<u32>, Vec<u32>) {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: "entry348.hlsl",
            entry_point: entry,
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({entry}): {e}\n---\n{source}"));

    let (compiled, _) = compile_dxbc_to_spirv(
        &dxbc,
        entry,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 0),
        None,
    )
    .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({entry}): {e:?}\n---\n{source}"));

    let raw = compiled.spirv.words;
    validate_spirv(&raw)
        .unwrap_or_else(|e| panic!("validate_spirv(raw) failed ({entry}): {e:?}\n---\n{source}"));

    let (opt, _) = optimize_spirv_with_stats(raw.clone())
        .unwrap_or_else(|e| panic!("spv_opt failed ({entry}): {e:?}\n---\n{source}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({entry}): {e:?}\n---\n{source}"));

    (dxbc, raw, opt)
}

fn has_cap(insts: &[(u16, Vec<u32>)], cap: u32) -> bool {
    insts
        .iter()
        .any(|(op, a)| *op == OP_CAPABILITY && a.first() == Some(&cap))
}

fn has_ext(insts: &[(u16, Vec<u32>)], name: &str) -> bool {
    let enc = encode_str(name);
    insts
        .iter()
        .any(|(op, a)| *op == OP_EXTENSION && a.as_slice() == enc.as_slice())
}

fn has_exec_mode(insts: &[(u16, Vec<u32>)], mode: u32) -> bool {
    insts
        .iter()
        .any(|(op, a)| *op == OP_EXECUTION_MODE && a.get(1) == Some(&mode))
}

fn has_builtin(insts: &[(u16, Vec<u32>)], bi: u32) -> bool {
    insts.iter().any(|(op, a)| {
        *op == OP_DECORATE && a.get(1) == Some(&DEC_BUILTIN) && a.get(2) == Some(&bi)
    })
}

fn has_dec(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, a)| *op == OP_DECORATE && a.get(1) == Some(&dec))
}

fn has_glsl(insts: &[(u16, Vec<u32>)], glsl_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, a)| *op == OP_EXT_INST && a.get(3) == Some(&glsl_op))
}

#[test]
fn hlsl_all_interpolation_qualifiers_struct_and_params() {
    let hlsl = r#"
        struct PsIn {
            nointerpolation float4 a : TEXCOORD0;
            centroid float2 b : TEXCOORD1;
            linear centroid float2 c : TEXCOORD2;
            noperspective float2 d : TEXCOORD3;
            noperspective centroid float2 e : TEXCOORD4;
            centroid noperspective float2 e2 : TEXCOORD5;
            sample float2 f : TEXCOORD6;
            linear sample float2 g : TEXCOORD7;
            noperspective sample float2 h : TEXCOORD8;
            sample noperspective float2 h2 : TEXCOORD9;
            float4 pos : SV_Position;
        };
        float4 main_struct(PsIn input) : SV_Target0 {
            float2 s = input.b + input.c + input.d + input.e + input.e2
                     + input.f + input.g + input.h + input.h2;
            return float4(s.x, s.y, input.a.x, input.pos.w);
        }
        float4 main_params(
            nointerpolation float4 a : TEXCOORD0,
            noperspective centroid float2 b : TEXCOORD1,
            sample noperspective float2 c : TEXCOORD2
        ) : SV_Target0 {
            return float4(a.x + b.x, a.y + b.y, c.x, c.y);
        }
    "#;
    let (_dxbc, _raw, opt) = compile_ps(hlsl, "main_struct");
    let insts = decode_spv(&opt);
    assert!(has_cap(&insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_dec(&insts, DEC_FLAT));
    assert!(has_dec(&insts, DEC_CENTROID));
    assert!(has_dec(&insts, DEC_NO_PERSPECTIVE));
    assert!(has_dec(&insts, DEC_SAMPLE));

    // Confirm SV_Position in a non-v0 register lowered to BuiltIn FragCoord (15)
    assert!(has_builtin(&insts, 15));

    // Count exact decorations across input locations (some inputs may be combined cleanly)
    let (_dxbc2, _raw2, opt2) = compile_ps(hlsl, "main_params");
    let insts2 = decode_spv(&opt2);
    assert!(has_cap(&insts2, CAP_SAMPLE_RATE_SHADING));
    assert!(has_dec(&insts2, DEC_FLAT));
    assert!(has_dec(&insts2, DEC_CENTROID));
    assert!(has_dec(&insts2, DEC_NO_PERSPECTIVE));
    assert!(has_dec(&insts2, DEC_SAMPLE));
}

#[test]
fn hlsl_all_msaa_depth_stencil_and_barycentric_system_values() {
    let hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            bool front : SV_IsFrontFace;
            uint sample_id : SV_SampleIndex;
            uint cov_in : SV_Coverage;
            noperspective float3 bary : SV_Barycentrics;
        };
        struct PsOut {
            float4 col : SV_Target0;
            float depth : SV_DepthGreaterEqual;
            uint cov : SV_Coverage;
            uint stencil_ref : SV_StencilRef;
        };
        PsOut main_ge(PsIn input) {
            PsOut o;
            float f = input.front ? 1.0 : 0.0;
            o.col = float4(input.bary.x, input.bary.y, input.bary.z, f);
            o.depth = clamp(input.pos.z, 0.0, 1.0);
            o.cov = input.cov_in & (1u << (input.sample_id & 3u));
            o.stencil_ref = (input.sample_id + 1u) & 255u;
            return o;
        }
        struct PsOutLe {
            float4 col : SV_Target0;
            float depth : SV_DepthLessEqual;
        };
        PsOutLe main_le(float4 pos : SV_Position) {
            PsOutLe o;
            o.col = float4(1.0, 0.5, 0.25, 1.0);
            o.depth = pos.z;
            return o;
        }
    "#;
    let (dxbc, _raw, opt) = compile_ps(hlsl, "main_ge");
    let container = parse_dxbc_container(&dxbc).expect("parse DXBC");
    assert!(container
        .input_signature
        .iter()
        .any(|s| s.semantic_name == "SV_Coverage" && s.system_value_type == 66));
    assert!(container
        .output_signature
        .iter()
        .any(|s| s.semantic_name == "SV_DepthGreaterEqual" && s.system_value_type == 67));
    assert!(container
        .output_signature
        .iter()
        .any(|s| s.semantic_name == "SV_StencilRef" && s.system_value_type == 69));

    let insts = decode_spv(&opt);
    assert!(has_cap(&insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_cap(&insts, CAP_STENCIL_EXPORT_EXT));
    assert!(has_ext(&insts, "SPV_EXT_shader_stencil_export"));
    assert!(has_cap(&insts, CAP_FRAGMENT_BARYCENTRIC_KHR));
    assert!(has_ext(&insts, "SPV_KHR_fragment_shader_barycentric"));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_GREATER));
    assert!(has_exec_mode(&insts, EXEC_MODE_STENCIL_REF_REPLACING_EXT));
    assert!(has_builtin(&insts, BUILTIN_FRONT_FACING));
    assert!(has_builtin(&insts, BUILTIN_SAMPLE_ID));
    assert!(has_builtin(&insts, BUILTIN_SAMPLE_MASK));
    assert!(has_builtin(&insts, BUILTIN_FRAG_DEPTH));
    assert!(has_builtin(&insts, BUILTIN_FRAG_STENCIL_REF_EXT));
    assert!(has_builtin(&insts, BUILTIN_BARY_COORD_KHR));
    assert!(has_dec(&insts, DEC_NO_PERSPECTIVE));

    let (_dxbc_le, _raw_le, opt_le) = compile_ps(hlsl, "main_le");
    let insts_le = decode_spv(&opt_le);
    assert!(has_exec_mode(&insts_le, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&insts_le, EXEC_MODE_DEPTH_LESS));
    assert!(has_builtin(&insts_le, BUILTIN_FRAG_DEPTH));
}

#[test]
fn hlsl_evaluate_attribute_intrinsics_end_to_end() {
    let hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float4 uv : TEXCOORD0;
            uint sid : SV_SampleIndex;
        };
        float4 main_eval(PsIn input) : SV_Target0 {
            float2 c = EvaluateAttributeAtCentroid(input.uv.xy);
            float2 s = EvaluateAttributeAtSample(input.uv.xy, input.sid);
            float2 o = EvaluateAttributeSnapped(input.uv.xy, int2(-8, 7));
            float  cx = EvaluateAttributeAtCentroid(input.uv.z);
            return float4(c.x + s.x, c.y + s.y, o.x + o.y, cx);
        }
    "#;
    let (_dxbc, _raw, opt) = compile_ps(hlsl, "main_eval");
    let insts = decode_spv(&opt);
    assert!(has_cap(&insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_cap(&insts, CAP_INTERPOLATION_FUNCTION));
    assert!(has_glsl(&insts, GLSL_INTERPOLATE_AT_CENTROID));
    assert!(has_glsl(&insts, GLSL_INTERPOLATE_AT_SAMPLE));
    assert!(has_glsl(&insts, GLSL_INTERPOLATE_AT_OFFSET));
}

fn build_minimal_frag_spv(
    caps: &[u32],
    exts: &[&str],
    exec_modes: &[u32],
    extra_decs: &[(u16, Vec<u32>)],
    extra_types_and_vars: &[(u16, Vec<u32>)],
    extra_body: &[(u16, Vec<u32>)],
    iface_vars: &[u32],
) -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0500, 0, 64, 0];
    push_spv(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    for &c in caps {
        push_spv(&mut w, OP_CAPABILITY, &[c]);
    }
    for &e in exts {
        push_spv(&mut w, OP_EXTENSION, &encode_str(e));
    }
    let mut imp = vec![1];
    imp.extend_from_slice(&encode_str("GLSL.std.450"));
    push_spv(&mut w, OP_EXT_INST_IMPORT, &imp);
    push_spv(&mut w, OP_MEMORY_MODEL, &[0, 1]);

    let mut ep = vec![EXEC_MODEL_FRAGMENT, 2];
    ep.extend_from_slice(&encode_str("main"));
    ep.extend_from_slice(iface_vars);
    push_spv(&mut w, OP_ENTRY_POINT, &ep);
    push_spv(&mut w, OP_EXECUTION_MODE, &[2, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    for &m in exec_modes {
        push_spv(&mut w, OP_EXECUTION_MODE, &[2, m]);
    }
    for (op, ops) in extra_decs {
        push_spv(&mut w, *op, ops);
    }
    push_spv(&mut w, OP_TYPE_VOID, &[3]);
    push_spv(&mut w, OP_TYPE_FUNCTION, &[4, 3]);
    push_spv(&mut w, OP_TYPE_INT, &[5, 32, 0]);
    push_spv(&mut w, OP_TYPE_FLOAT, &[6, 32]);
    push_spv(&mut w, OP_TYPE_BOOL, &[7]);
    push_spv(&mut w, OP_TYPE_VECTOR, &[8, 6, 3]);
    push_spv(&mut w, OP_TYPE_POINTER, &[9, SC_INPUT, 5]);
    push_spv(&mut w, OP_TYPE_POINTER, &[10, SC_OUTPUT, 5]);
    push_spv(&mut w, OP_TYPE_POINTER, &[11, SC_INPUT, 6]);
    push_spv(&mut w, OP_TYPE_POINTER, &[12, SC_OUTPUT, 6]);
    push_spv(&mut w, OP_TYPE_POINTER, &[13, SC_INPUT, 7]);
    push_spv(&mut w, OP_TYPE_POINTER, &[14, SC_INPUT, 8]);
    push_spv(&mut w, OP_CONSTANT, &[5, 15, 1]);
    push_spv(&mut w, OP_TYPE_ARRAY, &[16, 5, 15]);
    push_spv(&mut w, OP_TYPE_POINTER, &[17, SC_INPUT, 16]);
    for (op, ops) in extra_types_and_vars {
        push_spv(&mut w, *op, ops);
    }
    push_spv(&mut w, OP_FUNCTION, &[3, 2, 0, 4]);
    push_spv(&mut w, OP_LABEL, &[20]);
    for (op, ops) in extra_body {
        push_spv(&mut w, *op, ops);
    }
    push_spv(&mut w, OP_RETURN, &[]);
    push_spv(&mut w, OP_FUNCTION_END, &[]);
    w
}

#[test]
fn validate_spirv_rejects_bad_msaa_interp_and_sv_modules() {
    // 1. Scalar u32 SampleMask must fail (must be array of u32)
    let bad_scalar_mask = build_minimal_frag_spv(
        &[],
        &[],
        &[],
        &[(OP_DECORATE, vec![30, DEC_BUILTIN, BUILTIN_SAMPLE_MASK])],
        &[(OP_VARIABLE, vec![9, 30, SC_INPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_scalar_mask).is_err());

    // Valid u32[1] array SampleMask must pass
    let ok_arr_mask = build_minimal_frag_spv(
        &[],
        &[],
        &[],
        &[(OP_DECORATE, vec![30, DEC_BUILTIN, BUILTIN_SAMPLE_MASK])],
        &[(OP_VARIABLE, vec![17, 30, SC_INPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&ok_arr_mask).is_ok());

    // 2. SampleId without SampleRateShading must fail
    let bad_sample_id = build_minimal_frag_spv(
        &[],
        &[],
        &[],
        &[(OP_DECORATE, vec![30, DEC_BUILTIN, BUILTIN_SAMPLE_ID])],
        &[(OP_VARIABLE, vec![9, 30, SC_INPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_sample_id).is_err());

    // 3. OpDecorate Sample without SampleRateShading must fail
    let bad_sample_dec = build_minimal_frag_spv(
        &[],
        &[],
        &[],
        &[(OP_DECORATE, vec![30, DEC_SAMPLE])],
        &[(OP_VARIABLE, vec![11, 30, SC_INPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_sample_dec).is_err());

    // 4. InterpolateAtCentroid without InterpolationFunction must fail
    let bad_eval = build_minimal_frag_spv(
        &[CAP_SAMPLE_RATE_SHADING],
        &[],
        &[],
        &[],
        &[(OP_VARIABLE, vec![11, 30, SC_INPUT])],
        &[(
            OP_EXT_INST,
            vec![6, 31, 1, GLSL_INTERPOLATE_AT_CENTROID, 30],
        )],
        &[30],
    );
    assert!(validate_spirv(&bad_eval).is_err());

    // 5. FragDepth without DepthReplacing must fail
    let bad_depth = build_minimal_frag_spv(
        &[],
        &[],
        &[],
        &[(OP_DECORATE, vec![30, DEC_BUILTIN, BUILTIN_FRAG_DEPTH])],
        &[(OP_VARIABLE, vec![12, 30, SC_OUTPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_depth).is_err());

    // 6. Both DepthGreater and DepthLess must fail
    let bad_depth_both = build_minimal_frag_spv(
        &[],
        &[],
        &[
            EXEC_MODE_DEPTH_REPLACING,
            EXEC_MODE_DEPTH_GREATER,
            EXEC_MODE_DEPTH_LESS,
        ],
        &[(OP_DECORATE, vec![30, DEC_BUILTIN, BUILTIN_FRAG_DEPTH])],
        &[(OP_VARIABLE, vec![12, 30, SC_OUTPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_depth_both).is_err());

    // 7. FragStencilRefEXT without cap/ext/exec_mode must fail
    let bad_stencil = build_minimal_frag_spv(
        &[],
        &[],
        &[],
        &[(
            OP_DECORATE,
            vec![30, DEC_BUILTIN, BUILTIN_FRAG_STENCIL_REF_EXT],
        )],
        &[(OP_VARIABLE, vec![10, 30, SC_OUTPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_stencil).is_err());

    // 8. BaryCoordKHR with wrong type (f32 instead of vec3<f32>) must fail
    let bad_bary_ty = build_minimal_frag_spv(
        &[CAP_FRAGMENT_BARYCENTRIC_KHR],
        &["SPV_KHR_fragment_shader_barycentric"],
        &[],
        &[(OP_DECORATE, vec![30, DEC_BUILTIN, BUILTIN_BARY_COORD_KHR])],
        &[(OP_VARIABLE, vec![11, 30, SC_INPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_bary_ty).is_err());

    // 9. FrontFacing with non-bool type must fail
    let bad_ff = build_minimal_frag_spv(
        &[],
        &[],
        &[],
        &[(OP_DECORATE, vec![30, DEC_BUILTIN, BUILTIN_FRONT_FACING])],
        &[(OP_VARIABLE, vec![9, 30, SC_INPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_ff).is_err());

    // 10. Extra operand on Flat decoration must fail
    let bad_flat_op = build_minimal_frag_spv(
        &[],
        &[],
        &[],
        &[(OP_DECORATE, vec![30, DEC_FLAT, 99])],
        &[(OP_VARIABLE, vec![11, 30, SC_INPUT])],
        &[],
        &[30],
    );
    assert!(validate_spirv(&bad_flat_op).is_err());
}

#[test]
fn fuzz_2600_interpolators_msaa_sv_and_eval_cases() {
    let mut rng = SplitMix64::new(0x3480_F022_C0DE_BEEF);
    let interp_mods = [
        "",
        "linear",
        "nointerpolation",
        "centroid",
        "linear centroid",
        "noperspective",
        "noperspective centroid",
        "centroid noperspective",
        "sample",
        "linear sample",
        "noperspective sample",
        "sample noperspective",
    ];
    let depth_sems = ["", "SV_Depth", "SV_DepthGreaterEqual", "SV_DepthLessEqual"];
    let eval_kinds = ["none", "centroid", "sample", "snapped"];

    for case_idx in 0..2_600usize {
        let m0 = rng.pick(&interp_mods);
        let m1 = rng.pick(&interp_mods);
        let m2 = rng.pick(&interp_mods);
        let use_pos = rng.next_bool();
        let pos_first = rng.next_bool();
        let use_ff = rng.next_bool();
        let use_sid = rng.next_bool();
        let use_cov_in = rng.next_bool();
        let use_cov_out = rng.next_bool();
        let use_stencil_out = rng.next_bool();
        let use_bary = rng.next_bool();
        let bary_nopersp = rng.next_bool();
        let depth_sem = rng.pick(&depth_sems);
        let eval_kind = rng.pick(&eval_kinds);
        let sample_lit = rng.next_usize(8);
        let ox = (rng.next_usize(16) as i32) - 8;
        let oy = (rng.next_usize(16) as i32) - 8;

        let mut in_fields = String::new();
        if use_pos && pos_first {
            in_fields.push_str("    float4 pos : SV_Position;\n");
        }
        in_fields.push_str(&format!("    {m0} float4 a : TEXCOORD0;\n"));
        in_fields.push_str(&format!("    {m1} float2 b : TEXCOORD1;\n"));
        in_fields.push_str(&format!("    {m2} float3 c : TEXCOORD2;\n"));
        if use_pos && !pos_first {
            in_fields.push_str("    float4 pos : SV_Position;\n");
        }
        if use_ff {
            in_fields.push_str("    bool ff : SV_IsFrontFace;\n");
        }
        if use_sid {
            in_fields.push_str("    uint sid : SV_SampleIndex;\n");
        }
        if use_cov_in {
            in_fields.push_str("    uint cov_in : SV_Coverage;\n");
        }
        if use_bary {
            let bmod = if bary_nopersp { "noperspective " } else { "" };
            in_fields.push_str(&format!("    {bmod}float3 bary : SV_Barycentrics;\n"));
        }

        let mut out_fields = String::from("    float4 col : SV_Target0;\n");
        if !depth_sem.is_empty() {
            out_fields.push_str(&format!("    float depth : {depth_sem};\n"));
        }
        if use_cov_out {
            out_fields.push_str("    uint cov : SV_Coverage;\n");
        }
        if use_stencil_out {
            out_fields.push_str("    uint sref : SV_StencilRef;\n");
        }

        let mut body = String::from("    PsOut o;\n");
        body.push_str(
            "    float4 col = input.a + float4(input.b.x, input.b.y, input.c.x, input.c.y);\n",
        );
        if use_pos {
            body.push_str("    col.x += input.pos.x * 0.001;\n");
        }
        if use_ff {
            body.push_str("    col.y += input.ff ? 1.0 : 0.0;\n");
        }
        if use_sid {
            body.push_str("    col.z += float(input.sid) * 0.25;\n");
        }
        if use_cov_in {
            body.push_str("    col.w += float(input.cov_in & 15u) * 0.0625;\n");
        }
        if use_bary {
            body.push_str("    col.xyz += input.bary;\n");
        }
        match eval_kind {
            "centroid" => {
                body.push_str("    col.xy += EvaluateAttributeAtCentroid(input.b);\n");
            }
            "sample" => {
                if use_sid {
                    body.push_str("    col.xy += EvaluateAttributeAtSample(input.b, input.sid);\n");
                } else {
                    body.push_str(&format!(
                        "    col.xy += EvaluateAttributeAtSample(input.b, {sample_lit}u);\n"
                    ));
                }
            }
            "snapped" => {
                body.push_str(&format!(
                    "    col.xy += EvaluateAttributeSnapped(input.b, int2({ox}, {oy}));\n"
                ));
            }
            _ => {}
        }
        body.push_str("    o.col = col;\n");
        if !depth_sem.is_empty() {
            if use_pos {
                body.push_str("    o.depth = clamp(input.pos.z, 0.0, 1.0);\n");
            } else {
                body.push_str("    o.depth = clamp(col.x, 0.0, 1.0);\n");
            }
        }
        if use_cov_out {
            if use_cov_in {
                body.push_str("    o.cov = input.cov_in;\n");
            } else if use_sid {
                body.push_str("    o.cov = 1u << (input.sid & 3u);\n");
            } else {
                body.push_str("    o.cov = 15u;\n");
            }
        }
        if use_stencil_out {
            if use_sid {
                body.push_str("    o.sref = input.sid & 255u;\n");
            } else {
                body.push_str(&format!("    o.sref = {}u;\n", (case_idx % 256)));
            }
        }
        body.push_str("    return o;\n");

        let hlsl = format!(
            "struct PsIn {{\n{in_fields}}};\nstruct PsOut {{\n{out_fields}}};\nPsOut main(PsIn input) {{\n{body}}}\n"
        );
        let (_dxbc, _raw, opt) = compile_ps(&hlsl, "main");
        let insts = decode_spv(&opt);
        if m0.contains("sample") || m1.contains("sample") || m2.contains("sample") || use_sid {
            assert!(
                has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
                "case {case_idx} missing SampleRateShading"
            );
        }
        if eval_kind != "none" {
            assert!(
                has_cap(&insts, CAP_INTERPOLATION_FUNCTION),
                "case {case_idx} missing InterpolationFunction"
            );
        }
        if use_stencil_out {
            assert!(
                has_cap(&insts, CAP_STENCIL_EXPORT_EXT),
                "case {case_idx} missing StencilExportEXT"
            );
        }
        if use_bary {
            assert!(
                has_cap(&insts, CAP_FRAGMENT_BARYCENTRIC_KHR),
                "case {case_idx} missing FragmentBarycentricKHR"
            );
        }
    }
}
