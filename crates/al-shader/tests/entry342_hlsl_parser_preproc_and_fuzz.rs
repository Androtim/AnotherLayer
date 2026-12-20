//! Entry #342: HLSL parser, preprocessor, multi-declarator, comma expression,
//! aggregate/zero initializer, real-world D3D11 backend shader idioms, and
//! 2,600 deterministic HLSL/preprocessor fuzz cases (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, HlslCompileOptions, HlslDefine,
    WaveTarget,
};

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
    fn pick<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
        items[self.next_usize(items.len())]
    }
}

fn compile_full(source: &str, entry: &str, target: &str, defines: &[HlslDefine]) {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: "entry342.hlsl",
            entry_point: entry,
            target,
            defines,
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({entry}, {target}): {e}\n---\n{source}"));

    let (compiled, _) = compile_dxbc_to_spirv(
        &dxbc,
        entry,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 0),
        None,
    )
    .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({entry}, {target}): {e:?}\n---\n{source}"));

    let raw_spv = compiled.spirv.words;
    validate_spirv(&raw_spv)
        .unwrap_or_else(|e| panic!("validate_spirv failed ({entry}): {e:?}\n---\n{source}"));

    let (opt_spv, _stats) = optimize_spirv_with_stats(raw_spv)
        .unwrap_or_else(|e| panic!("spv_opt failed ({entry}): {e:?}\n---\n{source}"));
    validate_spirv(&opt_spv)
        .unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({entry}): {e:?}\n---\n{source}"));
}

fn try_compile_no_panic_check_spirv(
    source: &str,
    entry: &str,
    target: &str,
    defines: &[HlslDefine],
) -> bool {
    let Ok(dxbc) = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: "fuzz342.hlsl",
            entry_point: entry,
            target,
            defines,
            flags: 0,
        },
    ) else {
        return false;
    };
    if let Ok((compiled, _)) = compile_dxbc_to_spirv(
        &dxbc,
        entry,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 0),
        None,
    ) {
        let raw_spv = compiled.spirv.words;
        validate_spirv(&raw_spv).unwrap_or_else(|e| {
            panic!("fuzz validate_spirv failed ({entry}): {e:?}\n---\n{source}")
        });
        let (opt_spv, _stats) = optimize_spirv_with_stats(raw_spv)
            .unwrap_or_else(|e| panic!("fuzz spv_opt failed ({entry}): {e:?}\n---\n{source}"));
        validate_spirv(&opt_spv).unwrap_or_else(|e| {
            panic!("fuzz validate_spirv(opt) failed ({entry}): {e:?}\n---\n{source}")
        });
        return true;
    }
    false
}

#[test]
fn entry342_multi_decls_globals_fields_resources_and_typedefs() {
    let hlsl = r#"
        typedef float4 vec4;
        static const int COUNT_A = 2, COUNT_B = COUNT_A + 2;
        static const float SCALE_X = 0.5f, SCALE_Y = 0.25f, SCALE_Z = 1.0f;
        static const float WEIGHTS[] = { 0.25f, 0.5f, 0.25f };
        static const float2 OFFS[] = { -1.0f, 0.0f, 1.0f, 0.0f };

        struct Pair {
            float x, y;
            float2 a, b;
            int arr[2], tag;
        };

        cbuffer Params : register(b0) {
            float cx, cy, cz, cw;
            float2 scale : packoffset(c1.x), bias : packoffset(c1.z);
            float4 tint : packoffset(c2);
        };

        Texture2D<float4> tex0 : register(t0), tex1 : register(t1);
        SamplerState samp0 : register(s0), samp1 : register(s1);

        struct PSIn {
            float4 pos : SV_Position;
            float2 uv0 : TEXCOORD0, uv1 : TEXCOORD1;
        };

        float4 helper(float4, float);

        float4 PS_Main(PSIn inp) : SV_Target {
            float a = 1.0f, b = 2.0f, c;
            c = a + b + cx + cy + cz + cw;
            static const float ls0 = 0.1f, ls1 = 0.2f;
            float local_w[COUNT_B] = { 1, 2, 3, 4 };
            Pair p = (Pair)0;
            p.x = ls0 + ls1 + WEIGHTS[1] + local_w[0];
            p.y = OFFS[1].x + scale.x + bias.y;
            float4 s0 = tex0.Sample(samp0, inp.uv0);
            float4 s1 = tex1.Sample(samp1, inp.uv1);
            vec4 mixed = vec4(s0.rgb * SCALE_X + s1.rgb * SCALE_Y, SCALE_Z);
            return helper(mixed * tint, c + p.x + p.y);
        }

        float4 helper(float4 v, float k) {
            return v * k;
        }
    "#;
    compile_full(hlsl, "PS_Main", "ps_5_0", &[]);
}

#[test]
fn entry342_groupshared_multi_decl_compute() {
    let cs = r#"
        groupshared float gs0[16], gs1[16];
        RWStructuredBuffer<float4> dst : register(u0);

        [numthreads(16, 1, 1)]
        void CS_Main(uint3 tid : SV_GroupThreadID) {
            float a = (float)tid.x, b = a * 2.0f;
            gs0[tid.x] = a;
            gs1[tid.x] = b;
            GroupMemoryBarrierWithGroupSync();
            float s = gs0[tid.x] + gs1[15u - tid.x];
            dst[tid.x] = float4(s, a, b, 1.0f);
        }
    "#;
    compile_full(cs, "CS_Main", "cs_5_0", &[]);
}

#[test]
fn entry342_comma_expressions_and_for_loops() {
    let hlsl = r#"
        float4 PS_Main(float4 pos : SV_Position) : SV_Target {
            float acc = 0.0f, weight = 1.0f;
            for (int i = 0, j = 10; i < 4; i++, j--) {
                acc += (float)(i + j) * weight;
                weight *= 0.5f;
            }
            int k, m;
            for (k = 0, m = 3; k < m; k += 1, m -= 1) {
                acc += (float)(k * 2 + m);
            }
            [unroll]
            for (int u = 0, v = 4; u < 4; u++, v--) {
                acc += (float)(u + v);
            }
            acc += 1.0f, weight += 2.0f, acc = (acc + weight, acc * 0.25f);
            float t = acc > 1.0f ? (acc *= 0.5f, acc + 1.0f) : 0.0f;
            float arr[4] = { 1, 2, 3, 4 };
            int idx = 0;
            float picked = arr[idx++, 2];
            return float4(acc, weight, t, picked);
        }
    "#;
    compile_full(hlsl, "PS_Main", "ps_5_0", &[]);
}

#[test]
fn entry342_brace_and_cast_zero_initializers() {
    let hlsl = r#"
        struct Inner {
            float2 a;
            float b;
        };
        struct Outer {
            Inner inner;
            float2 tail;
        };

        float4 PS_Main(float4 pos : SV_Position) : SV_Target {
            float4 z4 = (float4)0;
            float4 z4p = (float4)(0);
            float2x2 zm = (float2x2)0;
            float2x2 bm = (float2x2)1.0f;
            Outer zo = (Outer)0;
            int za[4] = (int[4])0;

            float sc = { 2.5f };
            float4 v_flat = { 1, 2, 3, 4 };
            float4 v_mix = { float2(1, 2), 3, 4 };
            float4 v_empty = {};
            float2x2 m_flat = { 1, 0, 0, 1 };
            float2x2 m_nested = { { 1, 0 }, { 0, 1 } };
            float2x2 m_vecs = { float2(1, 0), float2(0, 1) };
            float a_full[4] = { 1, 2, 3, 4 };
            float a_part[4] = { 1, 2 };
            float2 a_flat[2] = { 1, 2, 3, 4 };
            float2 a_nest[2] = { { 1 }, { 2 } };
            float m2d_nest[2][2] = { { 1, 2 }, { 3, 4 } };
            float m2d_flat[2][2] = { 1, 2, 3, 4 };
            Outer o_flat = { 1, 2, 3, 4, 5 };
            Outer o_nest = { { { 1, 2 }, 3 }, { 4, 5 } };
            Outer o_empty = {};

            // Regression: scalar constructor given a vector must not panic.
            float from_vec = float(float2(3.0f, 4.0f));

            float r0 = z4.x + z4p.y + zm[0][0] + bm[1][1] + zo.tail.x + (float)za[2];
            float r1 = sc + v_flat.w + v_mix.z + v_empty.x + m_flat[0][0] + m_nested[1][1] + m_vecs[0][0];
            float r2 = a_full[3] + a_part[2] + a_flat[1].y + a_nest[0].x + m2d_nest[1][0] + m2d_flat[0][1];
            float r3 = o_flat.tail.y + o_nest.inner.a.x + o_empty.inner.b + from_vec;
            return float4(r0, r1, r2, r3);
        }
    "#;
    compile_full(hlsl, "PS_Main", "ps_5_0", &[]);
}

#[test]
fn entry342_preprocessor_conditionals_macros_paste_and_continuations() {
    let hlsl = r#"
        #pragma pack_matrix(row_major)
        #line 100 "virtual.hlsl"
        #warning harmless warning ignored
        #define CAT(a, b) a##b
        #define CAT3(a, b, c) a##b##c
        #define MAKE_VEC(n) float##n
        #define CLAMP01(x) clamp((x), 0.0f, 1.0f)
        #define MIX_AND_ADD(a, b, t, bias) \   
            (lerp((a), (b), (t)) + (bias))
        #define BIG_HEX 0xFFFFFFFFFFFFFFFFu

        #if defined(FOO) && !defined(BAR) && (TIER == 2)
        #define PICK_MODE 1
        #elif defined(BAR)
        #define PICK_MODE 2
        #else
        #define PICK_MODE 0
        #endif

        #if !defined PICK_MODE
        #error PICK_MODE must be defined
        #endif

        #if BIG_HEX != 0
        static const float HEX_OK = 1.0f;
        #else
        static const float HEX_OK = 0.0f;
        #endif

        #define EMPTY_ARG_TEST(x, y) x##y

        float4 PS_Main(float4 pos : SV_Position) : SV_Target {
            MAKE_VEC(4) v = CAT(float, 4)(1.0f, 2.0f, 3.0f, 4.0f);
            float CAT3(my_, val_, 0) = (float)PICK_MODE + HEX_OK;
            float EMPTY_ARG_TEST(solo, ) = 0.5f;
            float m = MIX_AND_ADD(
                CLAMP01(pos.x),
                CLAMP01(pos.y),
                CLAMP01(lerp(0.2f, 0.8f, 0.5f)),
                my_val_0 + solo
            );
            return v * m;
        }
    "#;
    let defs = vec![
        HlslDefine {
            name: "FOO".to_owned(),
            value: String::new(),
        },
        HlslDefine {
            name: "TIER".to_owned(),
            value: "2".to_owned(),
        },
    ];
    compile_full(hlsl, "PS_Main", "ps_5_0", &defs);

    let err = compile_hlsl_to_dxbc(
        "#error forced failure\nfloat4 PS() : SV_Target { return 0; }",
        &HlslCompileOptions {
            source_name: "err.hlsl",
            entry_point: "PS",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("#error must fail compilation");
    assert!(err.message.contains("error X3000"));
    assert!(err.message.contains("forced failure"));
}

#[test]
fn entry342_control_flow_and_math_builtins() {
    let hlsl = r#"
        float4 PS_Main(float4 pos : SV_Position) : SV_Target {
            float x = pos.x + 1.25f;
            float s, c;
            sincos(x, s, c);

            float ip;
            float fp = modf(x, ip);

            uint bits = asuint(x);
            int sbits = asint(bits);
            float roundtrip = asfloat(sbits);

            float checks = (isfinite(roundtrip) ? 1.0f : 0.0f)
                + (isnan(roundtrip) ? 0.0f : 1.0f)
                + (isinf(roundtrip) ? 0.0f : 1.0f);

            float mval = mad(rcp(max(abs(x), 0.1f)), rsqrt(max(abs(x), 0.1f)), checks);
            float sm = smoothstep(0.0f, 1.0f, step(0.25f, fp));
            float3 ff = faceforward(float3(0, 1, 0), float3(0, -1, 0), float3(0, 1, 0));

            float2x2 d2m = { 2, 1, 1, 3 };
            float3x3 d3m = { 1, 2, 0, 0, 3, 1, 2, 0, 1 };
            float4x4 d4m = {
                1, 0, 2, 0,
                0, 3, 0, 1,
                2, 0, 1, 0,
                0, 1, 0, 4
            };
            float det = determinant(d2m) + determinant(d3m) + determinant(d4m);

            int iter = 0;
            float total = 0.0f;
            do {
                iter++;
                if (iter == 2) {
                    continue;
                }
                switch (iter) {
                    case -1:
                    case 0:
                        total += 10.0f;
                        break;
                    case 1:
                        total += 1.0f;
                        // deliberate fallthrough
                    case 3: {
                        float bonus = 2.0f;
                        total += bonus;
                        break;
                    }
                    default:
                        total += 0.5f;
                        break;
                }
                if (iter >= 4) {
                    break;
                }
            } while (iter < 6);

            return float4(s + c + ip, fp + mval + sm, ff.y + det, total);
        }
    "#;
    compile_full(hlsl, "PS_Main", "ps_5_0", &[]);
}

#[test]
fn entry342_real_world_backend_style_shaders() {
    // 1. Ebiten / 2D D3D11 sprite backend style (multi-decls, comma for-loops, struct zero-init).
    let sprite_ps = r#"
        cbuffer SpriteCB : register(b0) {
            float2 u_src_origin, u_src_size;
            float2 u_dst_origin, u_dst_size;
            float4 u_color_scale;
        };
        Texture2D<float4> T0 : register(t0);
        SamplerState S0 : register(s0);

        struct PSIn {
            float4 pos : SV_Position;
            float4 col : COLOR;
            float2 uv : TEXCOORD0;
        };

        float4 PS_Sprite(PSIn v) : SV_Target {
            float2 uv = v.uv, acc_uv = (float2)0;
            float4 sum = (float4)0;
            float total_w = 0.0f, w = 1.0f;
            for (int i = -1, j = 1; i <= 1; i++, j--) {
                acc_uv = clamp(uv + float2((float)i, (float)j) * 0.001f, u_src_origin, u_src_origin + u_src_size);
                sum += T0.Sample(S0, acc_uv) * w;
                total_w += w;
                w *= 0.8f;
            }
            return (sum * rcp(total_w)) * v.col * u_color_scale;
        }
    "#;
    compile_full(sprite_ps, "PS_Sprite", "ps_5_0", &[]);

    // 2. Immediate-mode UI (Dear ImGui style) VS + PS.
    let ui_vs = r#"
        cbuffer vertexBuffer : register(b0) {
            float4x4 ProjectionMatrix;
        };
        struct VS_INPUT {
            float2 pos : POSITION;
            float4 col : COLOR0;
            float2 uv  : TEXCOORD0;
        };
        struct PS_INPUT {
            float4 pos : SV_POSITION;
            float4 col : COLOR0;
            float2 uv  : TEXCOORD0;
        };
        PS_INPUT main(VS_INPUT input) {
            PS_INPUT output = (PS_INPUT)0;
            output.pos = mul(ProjectionMatrix, float4(input.pos.xy, 0.0f, 1.0f));
            output.col = input.col;
            output.uv  = input.uv;
            return output;
        }
    "#;
    let ui_ps = r#"
        struct PS_INPUT {
            float4 pos : SV_POSITION;
            float4 col : COLOR0;
            float2 uv  : TEXCOORD0;
        };
        SamplerState sampler0 : register(s0);
        Texture2D texture0 : register(t0);
        float4 main(PS_INPUT input) : SV_Target {
            float4 out_col = input.col * texture0.Sample(sampler0, input.uv);
            return out_col;
        }
    "#;
    compile_full(ui_vs, "main", "vs_5_0", &[]);
    compile_full(ui_ps, "main", "ps_5_0", &[]);

    // 3. Naga / SPIRV-Cross style HLSL (comma declarations, zero-init structs, switch, modf, do-while).
    let cross_ps = r#"
        cbuffer Uniforms : register(b0) {
            float4 _u0 : packoffset(c0);
            float _u1 : packoffset(c1.x), _u2 : packoffset(c1.y);
        };
        struct State {
            uint mode;
            float val;
            float2 uv;
        };
        static float step_state(inout State st, float dt);
        float4 PS_Cross(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            State st = (State)0;
            st.mode = asuint(_u0.x) & 3u;
            st.val = _u1;
            st.uv = uv;
            float acc = 0.0f;
            do {
                acc += step_state(st, _u2);
            } while (st.mode != 0u && acc < 10.0f);
            return float4(acc, st.val, st.uv);
        }
        static float step_state(inout State st, float dt) {
            float ip, fp = modf(st.val + dt, ip);
            switch (st.mode) {
                case 1u:
                    st.mode = 2u;
                    return fp;
                case 2u:
                case 3u:
                    st.mode = 0u;
                    return ip;
                default:
                    st.mode = 0u;
                    return 0.0f;
            }
        }
    "#;
    compile_full(cross_ps, "PS_Cross", "ps_5_0", &[]);

    // 4. Sokol-style multi-variant shader with token pasting and static const tables.
    let sokol_ps = r#"
        #define DEF_STAGE_OUT(name) struct name { float4 col : SV_Target; }
        #define MAKE_TINT(r, g, b) float4((r), (g), (b), 1.0f)
        #if defined(VARIANT_WARM)
        static const float3 PALETTE[] = { 1.0f, 0.6f, 0.2f, 0.9f, 0.4f, 0.1f };
        #elif defined(VARIANT_COOL)
        static const float3 PALETTE[] = { 0.2f, 0.6f, 1.0f, 0.1f, 0.4f, 0.9f };
        #else
        static const float3 PALETTE[] = { 0.5f, 0.5f, 0.5f, 0.8f, 0.8f, 0.8f };
        #endif
        DEF_STAGE_OUT(FragOut);
        FragOut PS_Sokol(float4 p : SV_Position) {
            FragOut o = (FragOut)0;
            float3 c0 = PALETTE[0], c1 = PALETTE[1];
            float t = smoothstep(0.0f, 1.0f, frac(p.x * 0.01f));
            o.col = MAKE_TINT(lerp(c0.x, c1.x, t), lerp(c0.y, c1.y, t), lerp(c0.z, c1.z, t));
            return o;
        }
    "#;
    for variant in ["VARIANT_WARM", "VARIANT_COOL", "VARIANT_NONE"] {
        let defs = vec![HlslDefine {
            name: variant.to_owned(),
            value: "1".to_owned(),
        }];
        compile_full(sokol_ps, "PS_Sokol", "ps_5_0", &defs);
    }
}

#[test]
fn entry342_fuzz_2600_deterministic_hlsl_and_preproc() {
    let mut rng = SplitMix64::new(0x0342_BEEF_CAFE_2026);
    let mut total_cases = 0usize;
    let mut valid_compiled = 0usize;

    // Group A (700 cases): Valid HLSL generators exercising every Entry #342 feature.
    for i in 0..700usize {
        let use_multi_struct = (i % 2) == 0;
        let use_packoffset = (i % 3) == 0;
        let use_brace = (i % 2) == 1;
        let use_do_while = (i % 3) == 1;
        let use_switch = (i % 3) == 2;
        let n_arr = 2 + rng.next_usize(3);
        let init_a = (rng.next_usize(9) + 1) as f32 * 0.25;
        let init_b = (rng.next_usize(9) + 1) as f32 * 0.5;
        let builtin = rng.pick(&[
            "rcp(max(abs(a), 0.1f))",
            "rsqrt(max(abs(a), 0.1f))",
            "mad(a, b, 0.5f)",
            "smoothstep(0.0f, 1.0f, frac(a))",
            "step(0.5f, frac(b))",
            "asfloat(asuint(a) ^ 1u)",
            "(isfinite(a) ? 1.0f : 0.0f)",
            "(isnan(a) ? 0.0f : 1.0f)",
            "(isinf(b) ? 0.0f : 1.0f)",
            "determinant(float2x2(1.0f, a, b, 2.0f))",
        ]);
        let struct_fields = if use_multi_struct {
            "float fx, fy; float2 fv0, fv1;"
        } else {
            "float fx; float fy; float2 fv0; float2 fv1;"
        };
        let cb_body = if use_packoffset {
            "float cx : packoffset(c0.x), cy : packoffset(c0.y); float2 cp : packoffset(c0.z);"
        } else {
            "float cx, cy; float2 cp;"
        };
        let arr_init = if use_brace {
            match n_arr {
                2 => "{ 1.0f, 2.0f }".to_owned(),
                3 => "{ 1.0f, 2.0f, 3.0f }".to_owned(),
                _ => "{ 1.0f, 2.0f, 3.0f, 4.0f }".to_owned(),
            }
        } else {
            "(float[4])0".to_owned()
        };
        let arr_decl = if use_brace {
            format!("float tbl[] = {arr_init};")
        } else {
            format!("float tbl[4] = {arr_init};")
        };
        let extra_cf = if use_do_while {
            "int di = 0; do { di++; a += 0.1f; if (di == 1) continue; } while (di < 2);"
        } else if use_switch {
            "switch ((int)a & 3) { case 0: case 1: b += 1.0f; break; default: b -= 0.5f; break; }"
        } else {
            "float sc_s, sc_c; sincos(a, sc_s, sc_c); a += sc_s * sc_c;"
        };
        let src = format!(
            r#"
            typedef float4 v4;
            static const int K0 = 1, K1 = K0 + 1;
            static const float G0 = {init_a:.3}f, G1 = {init_b:.3}f;
            cbuffer CB : register(b0) {{ {cb_body} }};
            struct S {{ {struct_fields} }};
            float4 PS_Fuzz(float4 p : SV_Position) : SV_Target {{
                float a = G0 + cx, b = G1 + cy, acc = 0.0f;
                S s = (S)0;
                float4 z = {{ a, b, cp.x, cp.y }};
                float2x2 m = {{ 1, 0, 0, 1 }};
                {arr_decl}
                for (int k = 0, r = 3; k < K1 + 1; k++, r--) {{
                    acc += tbl[k % {n_arr}] + (float)r * 0.1f;
                }}
                {extra_cf}
                float ip, fp = modf(a + b, ip);
                float bi = {builtin};
                a += 0.1f, b += 0.2f;
                s.fx = acc + ip + fp + bi + m[0][0];
                return v4(s.fx, z.y, z.z, 1.0f);
            }}
            "#
        );
        compile_full(&src, "PS_Fuzz", "ps_5_0", &[]);
        total_cases += 1;
        valid_compiled += 1;
    }

    // Group B (650 cases): Preprocessor fuzzing.
    let pp_ops = [
        "&&", "||", "==", "!=", "<", "<=", ">", ">=", "+", "-", "|", "&", "^",
    ];
    let pp_vals = [
        "0",
        "1",
        "2",
        "0xFFu",
        "0xFFFFFFFFFFFFFFFFu",
        "defined(A)",
        "!defined(B)",
    ];
    for i in 0..650usize {
        let op = rng.pick(&pp_ops);
        let lhs = rng.pick(&pp_vals);
        let rhs = rng.pick(&pp_vals);
        let defs = [
            HlslDefine {
                name: "A".to_owned(),
                value: if i % 2 == 0 { "1" } else { "" }.to_owned(),
            },
            HlslDefine {
                name: "B".to_owned(),
                value: (i % 5).to_string(),
            },
        ];
        let src = match i % 5 {
            0 => format!(
                "#if ({lhs}) {op} ({rhs})\n#define VAL 1.0f\n#elif defined(B)\n#define VAL 2.0f\n#else\n#define VAL 0.0f\n#endif\nfloat4 PS() : SV_Target {{ return VAL; }}"
            ),
            1 => format!(
                "#define P(a, b) a##b\n#define F(x) ((x) + 1.0f)\nfloat4 PS() : SV_Target {{ P(float, 4) v = P(float, 4)(F({}), F({}), 0, 1); return v; }}",
                i % 7,
                (i + 3) % 7
            ),
            2 => format!(
                "#define ML(a, b, c) ((a) + (b) + (c))\nfloat4 PS() : SV_Target {{ float x = ML(\n  {}.0f,\n  {}.0f,\n  {}.0f\n); return x; }}",
                i % 4,
                (i + 1) % 4,
                (i + 2) % 4
            ),
            3 => format!(
                "#define CONT(x) \\\n  ((x) * 2.0f)   \\\n  + 1.0f\n#define S(t) #t\n#pragma warning(disable: 3571)\nfloat4 PS() : SV_Target {{ return CONT({}.0f); }}",
                i % 9
            ),
            _ => format!(
                "#define A_LOOP B_LOOP\n#define B_LOOP A_LOOP\n#define NEST(x) ((x) + 1.0f)\n#if {lhs}\nfloat4 PS() : SV_Target {{ return NEST(NEST({}.0f)); }}\n#endif",
                i % 5
            ),
        };
        if try_compile_no_panic_check_spirv(&src, "PS", "ps_5_0", &defs) {
            valid_compiled += 1;
        }
        total_cases += 1;
    }

    // Group C (650 cases): Structural mutation fuzzing (comma/brace/cast/decl/packoffset).
    let frags = [
        "float a = 1, b = 2, c;",
        "static const float x = 1, y = 2;",
        "float w[] = { 1, 2, 3 };",
        "float z[] = {};",
        "float2x2 m = { 1, 0, 0, 1 };",
        "float2x2 m2 = { {1, 2}, {3, 4} };",
        "float4 v = (float4)0;",
        "for (int i = 0, j = 4; i < j; i++, j--) a += i;",
        "for (i = 0, j = 1; i < 2; i++, j++) {}",
        "a = 1, b = 2, c = 3;",
        "float k = (a, b, c);",
        "float q = float(float2(1, 2));",
        "do { a += 1; } while (a < 2);",
        "switch ((int)a) { case 0: case 1: a += 1; break; default: break; }",
        "struct S { float x, y; };",
        "cbuffer C : register(b0) { float p : packoffset(c0.x), q : packoffset(c0.y); };",
        "typedef float4 v4; v4 t = v4(1, 2, 3, 4);",
        ",",
        "{",
        "}",
        "(",
        ")",
        ";",
        ":",
        "[",
        "]",
        "##",
        "#if 1",
        "#endif",
    ];
    for _ in 0..650usize {
        let mut s = String::from("float4 PS(float4 p : SV_Position) : SV_Target {\n");
        let count = 2 + rng.next_usize(6);
        for _ in 0..count {
            s.push_str(rng.pick(&frags));
            s.push('\n');
        }
        s.push_str("return p; }\n");
        if try_compile_no_panic_check_spirv(&s, "PS", "ps_5_0", &[]) {
            valid_compiled += 1;
        }
        total_cases += 1;
    }

    // Group D (600 cases): Raw token/literal/operator fuzzing.
    let toks = [
        "float",
        "float2",
        "float4",
        "float2x2",
        "int",
        "uint",
        "bool",
        "void",
        "static",
        "const",
        "groupshared",
        "extern",
        "struct",
        "cbuffer",
        "typedef",
        "register",
        "packoffset",
        "for",
        "while",
        "do",
        "switch",
        "case",
        "default",
        "break",
        "continue",
        "return",
        "a",
        "b",
        "c",
        "0",
        "0u",
        "0xFFFFFFFF",
        ".5f",
        "1e-5",
        "1.0h",
        "0x",
        ",",
        ";",
        ":",
        "(",
        ")",
        "{",
        "}",
        "[",
        "]",
        "=",
        "+=",
        "++",
        "--",
        "?",
        "&&",
        "||",
        "+",
        "-",
        "*",
        "/",
        "<",
        ">",
        "==",
        "!=",
        "~",
        "!",
        "#",
        "##",
        "\\",
        "\n",
    ];
    for _ in 0..600usize {
        let mut s = String::new();
        let n = 4 + rng.next_usize(32);
        for _ in 0..n {
            s.push_str(rng.pick(&toks));
            s.push(' ');
        }
        if try_compile_no_panic_check_spirv(&s, "PS", "ps_5_0", &[]) {
            valid_compiled += 1;
        }
        total_cases += 1;
    }

    assert_eq!(total_cases, 2600, "expected exactly 2,600 fuzz cases");
    assert!(
        valid_compiled >= 700,
        "all 700 Group A valid shaders must compile cleanly (got {valid_compiled})"
    );
}
