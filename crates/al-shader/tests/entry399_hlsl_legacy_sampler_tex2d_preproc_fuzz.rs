//! Entry #399 tests: native HLSL legacy DX9/DX10/DX11 sampler & `tex*` intrinsics
//! (including unmodified official Dear ImGui v1.91.9 DX11 vertex & pixel shaders),
//! legacy `vs_4_0*` / `ps_4_0*` target profiles, preprocessor hardening, and 2,640
//! deterministic fuzz cases validated pre-opt, post-opt, and double-opt with `validate_spirv`.

use std::panic::{catch_unwind, AssertUnwindSafe};

use al_shader::dxbc::DxbcBindingKind;
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions, HlslDefine};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::validate_spirv;

/// Exact unmodified official Dear ImGui v1.91.9 `backends/imgui_impl_dx11.cpp` vertex shader.
const IMGUI_DX11_VS: &str = r#"
cbuffer vertexBuffer : register(b0)
{
  float4x4 ProjectionMatrix;
};
struct VS_INPUT
{
  float2 pos : POSITION;
  float4 col : COLOR0;
  float2 uv  : TEXCOORD0;
};

struct PS_INPUT
{
  float4 pos : SV_POSITION;
  float4 col : COLOR0;
  float2 uv  : TEXCOORD0;
};

PS_INPUT main(VS_INPUT input)
{
  PS_INPUT output;
  output.pos = mul( ProjectionMatrix, float4(input.pos.xy, 0.f, 1.f));
  output.col = input.col;
  output.uv  = input.uv;
  return output;
}
"#;

/// Exact unmodified official Dear ImGui v1.91.9 `backends/imgui_impl_dx11.cpp` pixel shader.
const IMGUI_DX11_PS: &str = r#"
struct PS_INPUT
{
  float4 pos : SV_POSITION;
  float4 col : COLOR0;
  float2 uv  : TEXCOORD0;
};
sampler sampler0;
Texture2D texture0;

float4 main(PS_INPUT input) : SV_Target
{
  float4 out_col = input.col * texture0.Sample(sampler0, input.uv);
  return out_col;
}
"#;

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

fn assert_valid_pre_post_double_opt(label: &str, words: &[u32]) {
    validate_spirv(words).unwrap_or_else(|e| panic!("{label}: pre-opt SPIR-V invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("{label}: optimize_spirv_with_stats #1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{label}: post-opt SPIR-V invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label}: optimize_spirv_with_stats #2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("{label}: double-opt SPIR-V invalid: {e}"));
    assert_eq!(
        opt1, opt2,
        "{label}: optimize_spirv_with_stats not idempotent"
    );
}

fn compile_checked(
    label: &str,
    src: &str,
    entry: &str,
    target: &str,
    defines: &[HlslDefine],
) -> CompiledHlslSpirv {
    let out = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines,
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label}: compile failed ({target}): {e}"));
    assert_valid_pre_post_double_opt(label, &out.spirv.words);
    out
}

#[test]
fn dear_imgui_dx11_official_shaders_compile_unmodified() {
    let vs = compile_checked("imgui_vs.hlsl", IMGUI_DX11_VS, "main", "vs_4_0", &[]);
    assert!(
        vs.bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::ConstantBuffer && b.register == 0),
        "ImGui VS must bind cbuffer b0"
    );

    let ps = compile_checked("imgui_ps.hlsl", IMGUI_DX11_PS, "main", "ps_4_0", &[]);
    assert!(
        ps.bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::TextureSrv && b.register == 0),
        "ImGui PS must bind Texture2D t0"
    );
    assert!(
        ps.bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::Sampler && b.register == 0),
        "ImGui PS must bind standalone sampler s0"
    );
}

#[test]
fn legacy_target_profiles_compile_cleanly() {
    for vs_target in [
        "vs_4_0",
        "vs_4_0_level_9_1",
        "vs_4_0_level_9_3",
        "vs_5_0",
        "vs_5_1",
    ] {
        compile_checked(vs_target, IMGUI_DX11_VS, "main", vs_target, &[]);
    }
    for ps_target in [
        "ps_4_0",
        "ps_4_0_level_9_1",
        "ps_4_0_level_9_3",
        "ps_5_0",
        "ps_5_1",
    ] {
        compile_checked(ps_target, IMGUI_DX11_PS, "main", ps_target, &[]);
    }
}

#[test]
fn legacy_sampler_types_and_tex_intrinsics_compile_to_valid_spirv() {
    let hlsl = r#"
        sampler1D s1d;
        sampler2D s2d : register(s0);
        sampler3D s3d : register(s1);
        samplerCUBE scube : register(s2);
        samplerCube scube_lower : register(s3);

        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            float3 uvw = float3(uv, pos.z);
            float4 c = tex1D(s1d, uv.x);
            c += tex1Dlod(s1d, float4(uv.x, 0.0f, 0.0f, 1.0f));
            c += tex1Dbias(s1d, float4(uv.x, 0.0f, 0.0f, 0.5f));
            c += tex1Dgrad(s1d, uv.x, 0.01f, 0.02f);
            c += tex2D(s2d, uv);
            c += tex2D(s2d, uv, float2(0.01f, 0.0f), float2(0.0f, 0.01f));
            c += tex2Dlod(s2d, float4(uv, 0.0f, 2.0f));
            c += tex2Dbias(s2d, float4(uv, 0.0f, -0.5f));
            c += tex2Dgrad(s2d, uv, float2(0.02f, 0.0f), float2(0.0f, 0.02f));
            c += tex3D(s3d, uvw);
            c += tex3Dlod(s3d, float4(uvw, 1.0f));
            c += tex3Dbias(s3d, float4(uvw, 0.25f));
            c += tex3Dgrad(s3d, uvw, float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f));
            c += texCUBE(scube, uvw);
            c += texCUBElod(scube, float4(uvw, 0.0f));
            c += texCUBEbias(scube_lower, float4(uvw, 0.5f));
            c += texCUBEgrad(scube_lower, uvw, float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f));
            return c;
        }
    "#;
    let ps = compile_checked("legacy_all.hlsl", hlsl, "PS_Main", "ps_4_0", &[]);
    let tex_count = ps
        .bindings
        .iter()
        .filter(|b| b.kind == DxbcBindingKind::TextureSrv)
        .count();
    let samp_count = ps
        .bindings
        .iter()
        .filter(|b| b.kind == DxbcBindingKind::Sampler)
        .count();
    assert_eq!(tex_count, 5, "expected 5 paired legacy textures");
    assert_eq!(samp_count, 5, "expected 5 paired legacy samplers");

    // Ensure no t# slot collisions and no s# slot collisions.
    let mut t_slots: Vec<u32> = ps
        .bindings
        .iter()
        .filter(|b| b.kind == DxbcBindingKind::TextureSrv)
        .map(|b| b.register)
        .collect();
    t_slots.sort_unstable();
    t_slots.dedup();
    assert_eq!(t_slots.len(), 5, "legacy texture slots must be unique");

    let mut s_slots: Vec<u32> = ps
        .bindings
        .iter()
        .filter(|b| b.kind == DxbcBindingKind::Sampler)
        .map(|b| b.register)
        .collect();
    s_slots.sort_unstable();
    s_slots.dedup();
    assert_eq!(s_slots.len(), 5, "legacy sampler slots must be unique");
}

#[test]
fn legacy_sampler_mixed_with_modern_texture_arrays_helpers_and_disambiguation() {
    let hlsl = r#"
        Texture2D modern_tex : register(t0);
        sampler modern_samp : register(s0);
        SamplerState __al_legacy_samp_leg_tex : register(s4);
        sampler2D leg_tex : register(s1);
        sampler2D leg_treg : register(t2);
        sampler2D leg_arr[3] : register(s5);

        cbuffer Params : register(b0) {
            uint u_idx;
        };

        float4 SampleLegacyHelper(sampler2D s, float2 uv) {
            return tex2D(s, uv);
        }

        float4 PS_Main(float2 uv : TEXCOORD0) : SV_Target {
            float4 a = modern_tex.Sample(modern_samp, uv);
            float4 b = SampleLegacyHelper(leg_tex, uv);
            float4 c = tex2D(leg_treg, uv);
            float4 d = tex2D(leg_arr[1], uv);
            float4 e = tex2D(leg_arr[u_idx % 3u], uv);
            float4 f = modern_tex.Sample(leg_tex, uv);
            float4 g = modern_tex.Sample(__al_legacy_samp_leg_tex, uv);
            return a + b + c + d + e + f + g;
        }
    "#;
    let ps = compile_checked("legacy_mixed.hlsl", hlsl, "PS_Main", "ps_5_0", &[]);
    assert!(ps
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::TextureSrv && b.register == 0));
    assert!(ps
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::TextureSrv && b.register == 2));
    assert!(ps
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::Sampler && b.register == 0));
    assert!(ps
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::Sampler && b.register == 1));
    assert!(ps
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::Sampler && b.register == 4));
}

#[test]
fn legacy_sampler_rejects_mismatched_dim_and_non_legacy_resources() {
    let bad_dim = r#"
        samplerCUBE g_cube;
        float4 PS_Main(float2 uv : TEXCOORD0) : SV_Target {
            return tex2D(g_cube, uv);
        }
    "#;
    assert!(compile_hlsl_to_spirv(
        bad_dim,
        &HlslCompileOptions {
            source_name: "bad_dim.hlsl",
            entry_point: "PS_Main",
            target: "ps_4_0",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    let bad_modern = r#"
        Texture2D g_tex;
        float4 PS_Main(float2 uv : TEXCOORD0) : SV_Target {
            return tex2D(g_tex, uv);
        }
    "#;
    assert!(compile_hlsl_to_spirv(
        bad_modern,
        &HlslCompileOptions {
            source_name: "bad_modern.hlsl",
            entry_point: "PS_Main",
            target: "ps_4_0",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    let oob_arr = r#"
        sampler2D g_arr[2];
        float4 PS_Main(float2 uv : TEXCOORD0) : SV_Target {
            return tex2D(g_arr[3], uv);
        }
    "#;
    let err = compile_hlsl_to_spirv(
        oob_arr,
        &HlslCompileOptions {
            source_name: "oob_arr.hlsl",
            entry_point: "PS_Main",
            target: "ps_4_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("out-of-bounds legacy sampler array index must fail");
    assert!(err.message.contains("X3504"));
}

#[test]
fn preproc_hardening_continuations_paste_expressions_pragma_and_line() {
    let hlsl = r#"
        #pragma pack_matrix(row_major)
        #pragma pack_matrix(column_major)
        #pragma warning(disable : 3571)
        #line 42 "imgui_compat.hlsl"

        // UTF-8 comment: cafe resume naive
        #define MAKE_NAME(a, b) a##_##b
        #define PAIR(a, b) a##b
        #define SELF_REF SELF_REF
        #define MUT_A(x) MUT_B(x)
        #define MUT_B(x) MUT_A(x)
        #define COMPUTE_SCALE(a, b) \
            (((a) + (b)) * \
             0.5f)
        #define VERSION_HEX 0x10
        #define FLAGS_BIN 0b1010

        #if(defined(USE_FAST) && !defined(DISABLE_ALL))
            #if ((VERSION_HEX >> 2) == 4) && ((FLAGS_BIN & 0b0010) != 0) && ((1 << 3) > 7) && ((6 / 2) <= 3) && ((5 % 3) >= 2) && ((3 ^ 1) == 2) && ((1 | 2) == 3)
                #define SCALE_PICK ((1 < 2) ? COMPUTE_SCALE(1.0f, 3.0f) : 0.0f)
            #elif (1 / 0)
                #define SCALE_PICK 99.0f
            #else
                #define SCALE_PICK 0.0f
            #endif
        #else
            #define SCALE_PICK 0.0f
        #endif

        #define DECL_TEX(name) sampler2D MAKE_NAME(tex, name) : register(s0);
        DECL_TEX(albedo)

fl\
oat4 PS_Main(fl\
oat2 uv : TEXCOORD0) : SV_Target {
    fl\
oat s = SCALE_PICK;
    fl\
oat4 PAIR(col, _0) = tex2D(tex_albedo, uv) * s;
    return col_0 + 0x\
00 * 0.0f;
}
    "#;
    let defs = [HlslDefine {
        name: "USE_FAST".to_owned(),
        value: String::new(),
    }];
    compile_checked("preproc_hard.hlsl", hlsl, "PS_Main", "ps_4_0", &defs);

    // `#line` updates diagnostic file and line on preprocessor errors.
    let line_err_src = "#line 123 \"virtual_unit.hlsl\"\n#error boom\n";
    let err = compile_hlsl_to_spirv(
        line_err_src,
        &HlslCompileOptions {
            source_name: "orig.hlsl",
            entry_point: "main",
            target: "ps_4_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("#error must fail");
    assert!(
        err.message.contains("virtual_unit.hlsl(123,1)"),
        "expected updated #line diagnostic, got: {}",
        err.message
    );
}

#[test]
fn entry399_fuzz_2640_legacy_sampler_tex2d_and_preproc() {
    let mut rng = Rng(0x0399_FEED_C0DE_5A5A);
    let mut total_cases = 0usize;

    let targets = [
        "ps_4_0",
        "ps_4_0_level_9_1",
        "ps_4_0_level_9_3",
        "ps_5_0",
        "ps_5_1",
    ];
    let vs_targets = [
        "vs_4_0",
        "vs_4_0_level_9_1",
        "vs_4_0_level_9_3",
        "vs_5_0",
        "vs_5_1",
    ];

    // Family A: 660 valid legacy sampler1D/2D/3D/CUBE + tex* intrinsics.
    let legacy_decls = [
        ("sampler1D", 1u8),
        ("sampler2D", 2u8),
        ("sampler3D", 3u8),
        ("samplerCUBE", 4u8),
        ("samplerCube", 4u8),
    ];
    for i in 0..660usize {
        total_cases += 1;
        let (sty, kind) = *rng.pick(&legacy_decls);
        let target = *rng.pick(&targets);
        let reg_clause = match rng.next_usize(4) {
            0 => String::new(),
            1 => format!(" : register(s{})", rng.next_usize(4)),
            2 => format!(" : register(t{})", rng.next_usize(4)),
            _ => format!(" : register(s{})", rng.next_usize(2)),
        };
        let is_arr = rng.next_usize(4) == 0;
        let arr_len = 2 + rng.next_usize(3);
        let (decl, ref_expr) = if is_arr {
            let idx = if rng.next_usize(2) == 0 {
                format!("{}", rng.next_usize(arr_len))
            } else {
                format!("u_idx % {arr_len}u")
            };
            (
                format!("{sty} g_s[{arr_len}]{reg_clause};"),
                format!("g_s[{idx}]"),
            )
        } else {
            (format!("{sty} g_s{reg_clause};"), "g_s".to_owned())
        };
        let op_choice = rng.next_usize(5);
        let sample_expr = match (kind, op_choice) {
            (1, 0) => format!("tex1D({ref_expr}, uv.x)"),
            (1, 1) => format!("tex1D({ref_expr}, uv.x, 0.01f, 0.02f)"),
            (1, 2) => format!("tex1Dlod({ref_expr}, float4(uv.x, 0.0f, 0.0f, 1.0f))"),
            (1, 3) => format!("tex1Dbias({ref_expr}, float4(uv.x, 0.0f, 0.0f, 0.5f))"),
            (1, _) => format!("tex1Dgrad({ref_expr}, uv.x, 0.02f, 0.03f)"),
            (2, 0) => format!("tex2D({ref_expr}, uv)"),
            (2, 1) => {
                format!("tex2D({ref_expr}, uv, float2(0.01f, 0.0f), float2(0.0f, 0.01f))")
            }
            (2, 2) => format!("tex2Dlod({ref_expr}, float4(uv, 0.0f, 1.5f))"),
            (2, 3) => format!("tex2Dbias({ref_expr}, float4(uv, 0.0f, -0.25f))"),
            (2, _) => {
                format!("tex2Dgrad({ref_expr}, uv, float2(0.02f, 0.0f), float2(0.0f, 0.02f))")
            }
            (3, 0) => format!("tex3D({ref_expr}, float3(uv, 0.5f))"),
            (3, 1) => format!(
                "tex3D({ref_expr}, float3(uv, 0.5f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f))"
            ),
            (3, 2) => format!("tex3Dlod({ref_expr}, float4(uv, 0.5f, 1.0f))"),
            (3, 3) => format!("tex3Dbias({ref_expr}, float4(uv, 0.5f, 0.5f))"),
            (3, _) => format!(
                "tex3Dgrad({ref_expr}, float3(uv, 0.5f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f))"
            ),
            (_, 0) => format!("texCUBE({ref_expr}, float3(uv, 1.0f))"),
            (_, 1) => format!(
                "texCUBE({ref_expr}, float3(uv, 1.0f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f))"
            ),
            (_, 2) => format!("texCUBElod({ref_expr}, float4(uv, 1.0f, 0.5f))"),
            (_, 3) => format!("texCUBEbias({ref_expr}, float4(uv, 1.0f, 0.25f))"),
            (_, _) => format!(
                "texCUBEgrad({ref_expr}, float3(uv, 1.0f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f))"
            ),
        };
        let bias = (rng.next_usize(10) as f32) * 0.1;
        let hlsl = format!(
            "cbuffer CB : register(b0) {{ uint u_idx; float u_mul; }};\n\
             {decl}\n\
             float4 PS_Main(float2 uv : TEXCOORD0) : SV_Target {{\n\
                 float4 c = {sample_expr};\n\
                 return c * (u_mul + {bias:.2}f);\n\
             }}\n"
        );
        compile_checked(&format!("fuzz_a_{i}.hlsl"), &hlsl, "PS_Main", target, &[]);
    }

    // Family B: 660 valid preprocessor-hardened standalone `sampler` + `Texture2D` shaders.
    let pragmas = [
        "#pragma pack_matrix(row_major)",
        "#pragma pack_matrix(column_major)",
        "#pragma warning(disable: 3571)",
        "#pragma warning(push)",
    ];
    for i in 0..660usize {
        total_cases += 1;
        let target = *rng.pick(&targets);
        let pragma = *rng.pick(&pragmas);
        let a = (rng.next_usize(15) + 1) as i64;
        let b = (rng.next_usize(15) + 1) as i64;
        let c = (rng.next_usize(7) + 1) as i64;
        let hex_v = rng.next_usize(0xFF) + 1;
        let bin_v = rng.next_usize(0x1F) + 1;
        let use_cont = rng.next_usize(2) == 0;
        let use_no_space_if = rng.next_usize(2) == 0;
        let line_no = 10 + rng.next_usize(500);
        let if_hdr = if use_no_space_if {
            format!("#if(defined(FEAT_A) && !defined(FEAT_OFF) && (({a} + {b}) > {c}))")
        } else {
            format!("#if defined(FEAT_A) && !defined(FEAT_OFF) && (({a} + {b}) >= {c})")
        };
        let scale_macro = if use_cont {
            "#define MAKE_SCALE(x, y) \\\n    (((x) + (y)) * \\\n     0.25f)".to_owned()
        } else {
            "#define MAKE_SCALE(x, y) (((x) + (y)) * 0.25f)".to_owned()
        };
        let cond_val = if (a + b) > c { 1 } else { 0 };
        let hlsl = format!(
            "{pragma}\n\
             #line {line_no} \"gen_{i}.hlsl\"\n\
             #define FEAT_A 1\n\
             #define HEX_V 0x{hex_v:X}\n\
             #define BIN_V 0b{bin_v:b}\n\
             #define MAKE_NAME(p, q) p##_##q\n\
             #define SELF_GUARD SELF_GUARD\n\
             {scale_macro}\n\
             {if_hdr}\n\
                 #if ((HEX_V & 0xFF) != 0) && ((BIN_V | 1) > 0) && (({a} * {b}) / {c} >= 0) && ((({a} ^ {b}) << 1) >= 0) && ({cond_val} ? 1 : 0)\n\
                     #define GAIN 1.0f\n\
                 #elif (1 / 0)\n\
                     #define GAIN 9.0f\n\
                 #else\n\
                     #define GAIN 0.5f\n\
                 #endif\n\
             #else\n\
                 #define GAIN 0.25f\n\
             #endif\n\
             sampler MAKE_NAME(samp, main);\n\
             Texture2D MAKE_NAME(tex, main);\n\
             fl\\\n\
             oat4 PS_Main(fl\\\n\
             oat2 uv : TEXCOORD0) : SV_Target {{\n\
                 return tex_main.Sample(samp_main, uv) * MAKE_SCALE(GAIN, 1.0f);\n\
             }}\n"
        );
        compile_checked(&format!("fuzz_b_{i}.hlsl"), &hlsl, "PS_Main", target, &[]);
    }

    // Family C: 660 mixed ImGui/DX9 helper & multi-texture shaders across vs_4_0*/ps_4_0*.
    for i in 0..660usize {
        total_cases += 1;
        if i % 3 == 0 {
            let target = *rng.pick(&vs_targets);
            let hlsl = format!(
                "#define MUL_POS(m, p) mul((m), float4((p).xy, 0.f, 1.f))\n\
                 cbuffer CB : register(b0) {{ float4x4 Proj; float4 Bias; }};\n\
                 struct VI {{ float2 pos : POSITION; float4 col : COLOR0; float2 uv : TEXCOORD0; }};\n\
                 struct VO {{ float4 pos : SV_POSITION; float4 col : COLOR0; float2 uv : TEXCOORD0; }};\n\
                 VO main(VI input) {{\n\
                     VO o;\n\
                     o.pos = MUL_POS(Proj, input.pos) + Bias * 0.0f;\n\
                     o.col = input.col * (1.0f + {}f);\n\
                     o.uv = input.uv;\n\
                     return o;\n\
                 }}\n",
                (rng.next_usize(5) as f32) * 0.01
            );
            compile_checked(&format!("fuzz_c_vs_{i}.hlsl"), &hlsl, "main", target, &[]);
        } else {
            let target = *rng.pick(&targets);
            let use_helper = rng.next_usize(2) == 0;
            let helper = if use_helper {
                "float4 SamplePair(sampler2D s, float2 uv) { return tex2D(s, uv); }"
            } else {
                ""
            };
            let leg_call = if use_helper {
                "SamplePair(s_leg, input.uv)"
            } else {
                "tex2D(s_leg, input.uv)"
            };
            let hlsl = format!(
                "struct PS_INPUT {{ float4 pos : SV_POSITION; float4 col : COLOR0; float2 uv : TEXCOORD0; }};\n\
                 sampler sampler0 : register(s{});\n\
                 Texture2D texture0 : register(t{});\n\
                 sampler2D s_leg : register(s{});\n\
                 {helper}\n\
                 float4 main(PS_INPUT input) : SV_Target {{\n\
                     float4 a = texture0.Sample(sampler0, input.uv);\n\
                     float4 b = {leg_call};\n\
                     return input.col * (a + b) * 0.5f;\n\
                 }}\n",
                rng.next_usize(2),
                rng.next_usize(2),
                2 + rng.next_usize(3),
            );
            compile_checked(&format!("fuzz_c_ps_{i}.hlsl"), &hlsl, "main", target, &[]);
        }
    }

    // Family D: 660 malformed / adversarial preprocessor & legacy sampler inputs (0 panics).
    let adversarial = [
        "#if\nfloat4 main() : SV_Target { return 0; }",
        "#endif\nfloat4 main() : SV_Target { return 0; }",
        "#else\nfloat4 main() : SV_Target { return 0; }",
        "#elif 1\nfloat4 main() : SV_Target { return 0; }",
        "#if 1\n#else\n#elif 1\n#endif\n",
        "#if 1\n#else\n#else\n#endif\n",
        "#if defined(\n#endif\n",
        "#if defined()\n#endif\n",
        "#if 1 / 0 + 2 % 0\n#endif\n",
        "#if 0x\n#endif\n",
        "#if 0b\n#endif\n",
        "#if 1 ? 2\n#endif\n",
        "#if 1 ? : 2\n#endif\n",
        "#define A A\nfloat4 main() : SV_Target { return A; }",
        "#define X(n) Y(n)\n#define Y(n) X(n)\nfloat4 main() : SV_Target { return X(1); }",
        "#define DANGLE(a) a##\nfloat4 main() : SV_Target { return DANGLE(1.0); }",
        "#define LEAD(a) ##a\nfloat4 main() : SV_Target { return LEAD(1.0); }",
        "#define BAD(a, b\nfloat4 main() : SV_Target { return 0; }",
        "#define M0 x\n#define M1 M0 M0\n#define M2 M1 M1\n#define M3 M2 M2\n#define M4 M3 M3\n#define M5 M4 M4\n#define M6 M5 M5\n#define M7 M6 M6\n#define M8 M7 M7\n#define M9 M8 M8\n#define M10 M9 M9\n#define M11 M10 M10\n#define M12 M11 M11\n#define M13 M12 M12\n#define M14 M13 M13\n#define M15 M14 M14\n#define M16 M15 M15\n#define M17 M16 M16\n#define M18 M17 M17\n#define M19 M18 M18\n#define M20 M19 M19\nM20",
        "#line 99999999999999999999999999 \"huge.hlsl\"\n#error check",
        "#line -500 \"neg.hlsl\"\nfloat4 main() : SV_Target { return 0; }",
        "/* unterminated comment",
        "// trailing backslash \\\nfloat4 main() : SV_Target { return 0; }",
        "sampler2D s; float4 main(float2 uv : TEXCOORD0) : SV_Target { return texCUBE(s, float3(uv, 0)); }",
        "samplerCUBE s; float4 main(float2 uv : TEXCOORD0) : SV_Target { return tex2D(s, uv); }",
        "sampler1D s; float4 main(float2 uv : TEXCOORD0) : SV_Target { return tex3D(s, float3(uv, 0)); }",
        "sampler3D s; float4 main(float2 uv : TEXCOORD0) : SV_Target { return tex1D(s, uv.x); }",
        "sampler s; float4 main(float2 uv : TEXCOORD0) : SV_Target { return tex2D(s, uv); }",
        "Texture2D t; float4 main(float2 uv : TEXCOORD0) : SV_Target { return tex2D(t, uv); }",
        "sampler2D s; float4 main() : SV_Target { return tex2D(s); }",
        "sampler2D s; float4 main() : SV_Target { return tex2Dlod(s); }",
        "sampler2D s; float4 main() : SV_Target { return tex2Dgrad(s, float2(0,0)); }",
        "sampler2D s; float4 main() : SV_Target { return tex2D(123, float2(0,0)); }",
        "sampler2D s[2]; float4 main() : SV_Target { return tex2D(s[9], float2(0,0)); }",
        "sampler2D s; float4 main() : SV_Target { return tex2D(s, float2(0,0), 1); }",
        "/* UTF-8 \u{00E9}\u{00F1}\u{2603} */ sampler2D s; float4 main(float2 uv : TEXCOORD0) : SV_Target { return tex2D(s, uv); }",
    ];
    for i in 0..660usize {
        total_cases += 1;
        let base = *rng.pick(&adversarial);
        let src = match i % 5 {
            0 => base.to_owned(),
            1 => {
                let parens = 1 + rng.next_usize(120);
                format!(
                    "#if {}1{}\nfloat4 main() : SV_Target {{ return 0; }}\n#endif",
                    "(".repeat(parens),
                    ")".repeat(parens)
                )
            }
            2 => format!("#pragma unknown_{i}({})\n{base}", rng.next_usize(999)),
            3 => format!("#define F_{i}(a, b) a##b\n#define R_{i} F_{i}(R_, {i})\n{base}"),
            _ => format!("{base}\n\\\n"),
        };
        let target = *rng.pick(&targets);
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_hlsl_to_spirv(
                &src,
                &HlslCompileOptions {
                    source_name: "fuzz_d.hlsl",
                    entry_point: "main",
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
        }))
        .unwrap_or_else(|_| panic!("fuzz_d_{i}: panicked on adversarial input:\n{src}"));
        if let Ok(compiled) = res {
            assert_valid_pre_post_double_opt(&format!("fuzz_d_{i}"), &compiled.spirv.words);
        }
    }

    assert_eq!(total_cases, 2640, "expected exactly 2,640 fuzz cases");
}
