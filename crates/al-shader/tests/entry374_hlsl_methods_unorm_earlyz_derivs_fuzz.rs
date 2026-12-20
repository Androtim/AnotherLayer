//! Entry #374 (Milestone M12 / Shader):
//! End-to-end audit and hardening tests for:
//! 1. HLSL struct inheritance (`struct Child : Base`) and struct member methods
//!    (implicit `this`, explicit `this.`, parameter shadowing, `const` methods,
//!    mutating/non-mutating receiver writeback, inherited/sibling calls, reachability).
//! 2. Resource qualifiers & template modifiers: `Texture2D<unorm/snorm float4>`,
//!    `RWTexture2D<unorm/snorm float4>`, `Buffer/RWBuffer<unorm/snorm>`,
//!    `globallycoherent` UAVs (`DEC_COHERENT`), and `[earlydepthstencil]`
//!    (`dcl_globalFlags` bit 13 -> `OpExecutionMode EarlyFragmentTests`).
//! 3. Fragment pixel operations: scalar and vector `clip(x)` (all-lane check),
//!    `ddx`/`ddy`/`ddx_coarse`/`ddx_fine`/`ddy_coarse`/`ddy_fine`/`fwidth`,
//!    and `SampleGrad` (with and without constant texel offsets) parity across
//!    DXBC -> SPIR-V -> `spv_opt`.
//! 4. Pre- and post-`spv_opt` `validate_spirv` checks plus 2,600 deterministic fuzz cases.

use al_shader::dxbc::{parse_dxbc_container, Sm5Opcode};
use al_shader::hlsl::{compile_hlsl_to_dxbc, HlslCompileOptions};
use al_shader::lower_dxbc_to_spirv;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt;
use al_shader::WaveTarget;

const OP_CAPABILITY: u16 = 17;
const OP_EXECUTION_MODE: u16 = 16;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_LOGICAL_OR: u16 = 166;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_KILL: u16 = 252;

const CAP_DERIVATIVE_CONTROL: u32 = 51;
const DEC_COHERENT: u32 = 23;
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_STORAGE_BUFFER: u32 = 12;
const IMAGE_OPERAND_GRAD: u32 = 0x4;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x8;

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "malformed SPIR-V stream");
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn compile_and_check_both(
    src: &str,
    entry: &str,
    target: &str,
    wave: WaveTarget,
) -> (Vec<u8>, Vec<u32>, Vec<u32>) {
    let dxbc = compile_hlsl_to_dxbc(
        src,
        &HlslCompileOptions {
            source_name: "entry374.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed for {entry} ({target}): {e}\n{src}"));
    let container = parse_dxbc_container(&dxbc).expect("parse_dxbc_container");
    assert!(container.sm5_program.is_some(), "expected SM5 SHEX program");
    let lowered = lower_dxbc_to_spirv(&container, entry, wave, None)
        .unwrap_or_else(|e| panic!("lower_dxbc_to_spirv failed for {entry}: {e:?}\n{src}"));
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {entry}: {e:?}\n{src}"));
    let (opt_words, _stats) = spv_opt::optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("spv_opt failed for {entry}: {e:?}\n{src}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {entry}: {e:?}\n{src}"));
    (dxbc, lowered.spirv.words, opt_words)
}

fn compile_expect_err(src: &str, entry: &str, target: &str, code_substr: &str) {
    let err = compile_hlsl_to_dxbc(
        src,
        &HlslCompileOptions {
            source_name: "entry374_err.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .expect_err(&format!(
        "expected compile error containing `{code_substr}`"
    ));
    assert!(
        err.message.contains(code_substr),
        "expected error containing `{code_substr}`, got: {}",
        err.message
    );
}

#[derive(Clone, Copy)]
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

    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn entry374_struct_inheritance_and_methods_semantics() {
    let hlsl = r#"
        cbuffer LightingCB : register(b0) {
            float3 g_tint;
            float g_exposure;
        };
        Texture2D<float4> g_lut : register(t0);
        SamplerState g_samp : register(s0);

        struct BaseSurface {
            float weight;
            float base_weight() const {
                return weight;
            }
            void scale_weight(float s) {
                weight *= s;
            }
        };

        struct MidSurface : BaseSurface {
            float roughness;
            float rough_sq() const {
                return roughness * roughness;
            }
        };

        struct Material : MidSurface {
            float3 albedo;

            float luma() {
                return dot(albedo, float3(0.2126, 0.7152, 0.0722));
            }

            float luma_tinted() const {
                return dot(albedo * g_tint, float3(0.2126, 0.7152, 0.0722)) * base_weight();
            }

            void set_albedo(float3 albedo) {
                this.albedo = albedo;
            }

            void boost(float k) {
                albedo *= k;
                scale_weight(1.0 + k * 0.1);
            }

            void boost_and_clamp(float k) {
                boost(k);
                albedo = saturate(albedo);
            }

            float sample_lut_luma(float2 uv) const {
                float3 t = g_lut.SampleLevel(g_samp, uv, 0.0).rgb;
                return dot(t, albedo) * g_exposure;
            }

            Material scaled(float f) const {
                Material out_m = this;
                out_m.albedo *= f;
                return out_m;
            }

            float combine(float a) const { return luma_tinted() + a; }
            float combine(float a, float b) const { return luma_tinted() + a * b + rough_sq(); }
        };

        struct HitRecord {
            Material mat;
            float t;
        };

        Material make_mat(float3 c) {
            Material m;
            m.weight = 1.0;
            m.roughness = 0.5;
            m.albedo = c;
            return m;
        }

        StructuredBuffer<Material> g_ro_mats : register(t1);
        RWStructuredBuffer<Material> g_rw_mats : register(u0);

        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            Material m = make_mat(float3(0.2, 0.4, 0.8));
            float outer_shadow = m.luma();
            float albedo = 999.0; // must NOT shadow Material::albedo inside methods
            m.set_albedo(float3(0.3, 0.5, 0.7));
            m.boost_and_clamp(1.25);

            Material arr[2];
            arr[0] = m;
            arr[1] = g_ro_mats[0];
            arr[0].boost(0.5);

            HitRecord hit;
            hit.mat = arr[0];
            hit.t = 2.0;
            hit.mat.boost(0.75);

            g_rw_mats[0].boost(1.1);

            float r1 = hit.mat.scaled(2.0).luma();
            float r2 = make_mat(float3(0.5, 0.5, 0.5)).luma();
            float r3 = m.sample_lut_luma(uv);
            float r4 = m.combine(0.1) + m.combine(0.2, 0.3);
            float r5 = g_ro_mats[0].luma_tinted();
            float sum = outer_shadow + r1 + r2 + r3 + r4 + r5 + albedo * 0.001;
            return float4(hit.mat.albedo * sum, hit.mat.base_weight());
        }
    "#;

    let (_dxbc, pre, post) = compile_and_check_both(hlsl, "PS_Main", "ps_5_0", WaveTarget::Wave32);
    assert!(!pre.is_empty() && !post.is_empty());

    // Mutating a member inside a `const` method must fail with X3020.
    let const_mutate = r#"
        struct S {
            float x;
            void bad() const { x = 2.0; }
        };
        float4 PS_Main(float4 p : SV_Position) : SV_Target0 {
            S s; s.x = 1.0; s.bad(); return float4(s.x, 0, 0, 1);
        }
    "#;
    compile_expect_err(const_mutate, "PS_Main", "ps_5_0", "X3020");

    // Mutating through `this.x` inside a `const` method must also fail with X3020.
    let const_mutate_this = r#"
        struct S {
            float x;
            void bad() const { this.x = 2.0; }
        };
        float4 PS_Main(float4 p : SV_Position) : SV_Target0 {
            S s; s.x = 1.0; s.bad(); return float4(s.x, 0, 0, 1);
        }
    "#;
    compile_expect_err(const_mutate_this, "PS_Main", "ps_5_0", "X3020");

    // Calling a mutating method on a temporary rvalue must fail with X3025.
    let rvalue_mutate = r#"
        struct S {
            float x;
            void mutate() { x += 1.0; }
        };
        S make_s() { S s; s.x = 1.0; return s; }
        float4 PS_Main(float4 p : SV_Position) : SV_Target0 {
            make_s().mutate();
            return float4(1, 0, 0, 1);
        }
    "#;
    compile_expect_err(rvalue_mutate, "PS_Main", "ps_5_0", "X3025");

    // Cyclic struct inheritance must fail cleanly with X3000.
    let cyclic = r#"
        struct A;
        struct B : A { float y; };
        struct A : B { float x; };
        float4 PS_Main(float4 p : SV_Position) : SV_Target0 { return p; }
    "#;
    compile_expect_err(cyclic, "PS_Main", "ps_5_0", "X3000");

    // Unknown base struct must fail cleanly with X3000.
    let unknown_base = r#"
        struct Child : MissingBase { float x; };
        float4 PS_Main(float4 p : SV_Position) : SV_Target0 { return p; }
    "#;
    compile_expect_err(unknown_base, "PS_Main", "ps_5_0", "X3000");

    // Method reachability: a texture/cbuffer used ONLY inside a struct method must be emitted.
    let reach_only_in_method = r#"
        Texture2D<float4> g_only_in_method : register(t3);
        SamplerState g_s3 : register(s3);
        struct Reader {
            float2 uv;
            float4 fetch() const { return g_only_in_method.SampleLevel(g_s3, uv, 0.0); }
        };
        float4 PS_Main(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            Reader r; r.uv = uv; return r.fetch();
        }
    "#;
    let (reach_dxbc, _, _) = compile_and_check_both(
        reach_only_in_method,
        "PS_Main",
        "ps_5_0",
        WaveTarget::Wave32,
    );
    let reach_cont = parse_dxbc_container(&reach_dxbc).expect("parse reach DXBC");
    assert!(
        reach_cont
            .resource_bindings
            .iter()
            .any(|rb| rb.name == "g_only_in_method"),
        "expected texture referenced only inside struct method to be present in RDEF"
    );
}

#[test]
fn entry374_resource_unorm_snorm_and_globallycoherent() {
    let hlsl = r#"
        Texture2D<unorm float4> g_tex_unorm : register(t0);
        Texture2D<snorm float4> g_tex_snorm : register(t1);
        Buffer<unorm float4> g_buf_unorm : register(t2);
        SamplerState g_samp : register(s0);

        globallycoherent RWTexture2D<unorm float4> g_coh_tex : register(u0);
        RWTexture2D<snorm float4> g_nc_tex : register(u1);
        globallycoherent RWStructuredBuffer<uint> g_coh_sb : register(u2);
        RWStructuredBuffer<uint> g_nc_sb : register(u3);
        globallycoherent RWByteAddressBuffer g_coh_bab : register(u4);
        globallycoherent RWBuffer<uint> g_coh_buf : register(u5);

        [numthreads(8, 8, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            float4 a = g_tex_unorm.SampleLevel(g_samp, float2(tid.xy) * 0.01, 0.0);
            float4 b = g_tex_snorm.Load(int3(tid.xy, 0));
            float4 c = g_buf_unorm.Load(tid.x);
            g_coh_tex[tid.xy] = saturate(a + c);
            g_nc_tex[tid.xy] = clamp(b, -1.0, 1.0);

            uint v0 = g_coh_sb[tid.x];
            uint v1 = g_coh_sb[tid.x];
            g_coh_sb[tid.x] = v0 + v1 + g_nc_sb[tid.x];

            uint b0 = g_coh_bab.Load(tid.x * 4);
            g_coh_bab.Store(tid.x * 4, b0 + 1);
            g_coh_buf[tid.x] = b0;
        }
    "#;

    let (dxbc, pre, post) = compile_and_check_both(hlsl, "CS_Main", "cs_5_0", WaveTarget::Wave32);
    let cont = parse_dxbc_container(&dxbc).expect("parse DXBC");
    let ret_of = |name: &str| {
        cont.resource_bindings
            .iter()
            .find(|r| r.name == name)
            .unwrap_or_else(|| panic!("missing resource `{name}` in RDEF"))
            .return_type
    };
    assert_eq!(ret_of("g_tex_unorm"), 1, "UNORM must be 1 in RDEF");
    assert_eq!(ret_of("g_tex_snorm"), 2, "SNORM must be 2 in RDEF");
    assert_eq!(ret_of("g_buf_unorm"), 1, "Buffer<unorm> must be 1 in RDEF");
    assert_eq!(
        ret_of("g_coh_tex"),
        1,
        "RWTexture2D<unorm> must be 1 in RDEF"
    );
    assert_eq!(
        ret_of("g_nc_tex"),
        2,
        "RWTexture2D<snorm> must be 2 in RDEF"
    );

    let prog = cont.sm5_program.expect("SM5 program");
    let mut unorm_dcls = 0usize;
    let mut snorm_dcls = 0usize;
    let mut coh_uav_dcls = 0usize;
    let mut non_coh_uav_dcls = 0usize;
    for insn in &prog.instructions {
        let raw_tok = insn.raw_words.first().copied().unwrap_or(0);
        match insn.opcode {
            Sm5Opcode::DclResource => {
                let rw = insn.scalar_args.first().copied().unwrap_or(0);
                if rw == 0x1111 {
                    unorm_dcls += 1;
                } else if rw == 0x2222 {
                    snorm_dcls += 1;
                }
            }
            Sm5Opcode::DclUavTyped => {
                let rw = insn.scalar_args.first().copied().unwrap_or(0);
                if rw == 0x1111 {
                    unorm_dcls += 1;
                } else if rw == 0x2222 {
                    snorm_dcls += 1;
                }
                if (raw_tok & (1 << 16)) != 0 {
                    coh_uav_dcls += 1;
                } else {
                    non_coh_uav_dcls += 1;
                }
            }
            Sm5Opcode::DclUavRaw | Sm5Opcode::DclUavStructured => {
                if (raw_tok & (1 << 16)) != 0 {
                    coh_uav_dcls += 1;
                } else {
                    non_coh_uav_dcls += 1;
                }
            }
            _ => {}
        }
    }
    assert_eq!(unorm_dcls, 3, "expected 3 UNORM resource decls");
    assert_eq!(snorm_dcls, 2, "expected 2 SNORM resource decls");
    assert_eq!(coh_uav_dcls, 4, "expected 4 globallycoherent UAV decls");
    assert_eq!(non_coh_uav_dcls, 2, "expected 2 non-coherent UAV decls");

    for (label, words) in [("pre-opt", &pre), ("post-opt", &post)] {
        let insts = decode_spv_insts(words);
        let coh_ids: Vec<u32> = insts
            .iter()
            .filter_map(|(op, ops)| {
                if *op == OP_DECORATE && ops.get(1) == Some(&DEC_COHERENT) {
                    ops.first().copied()
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            coh_ids.len(),
            4,
            "{label}: expected 4 Coherent SPIR-V decorations, got {coh_ids:?}"
        );
        for id in coh_ids {
            assert!(
                insts.iter().any(|(op, ops)| {
                    *op == OP_VARIABLE
                        && ops.get(1) == Some(&id)
                        && matches!(ops.get(2), Some(&SC_UNIFORM_CONSTANT | &SC_STORAGE_BUFFER))
                }),
                "{label}: Coherent id %{id} must decorate a UAV OpVariable"
            );
        }
    }

    // Also verify SM 5.1 with non-zero register spaces preserves Coherent and UNORM/SNORM.
    let hlsl_51 = r#"
        Texture2D<unorm float4> t_un : register(t0, space1);
        globallycoherent RWStructuredBuffer<uint> u_coh : register(u0, space2);
        [numthreads(4, 1, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            float4 c = t_un.Load(int3(tid.x, 0, 0));
            u_coh[tid.x] = uint(c.x * 255.0);
        }
    "#;
    let (_dxbc51, pre51, post51) =
        compile_and_check_both(hlsl_51, "CS_Main", "cs_5_1", WaveTarget::Wave32);
    for (label, words) in [("sm51 pre-opt", &pre51), ("sm51 post-opt", &post51)] {
        let insts = decode_spv_insts(words);
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_COHERENT)),
            "{label}: expected Coherent decoration on SM 5.1 globallycoherent UAV"
        );
    }
}

#[test]
fn entry374_earlydepthstencil_attribute_dxbc_spirv_and_validation() {
    let hlsl_early = r#"
        globallycoherent RWStructuredBuffer<uint> g_counter : register(u0);
        [earlydepthstencil]
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            InterlockedAdd(g_counter[0], 1);
            return float4(uv, 0.0, 1.0);
        }
    "#;
    let (dxbc_early, pre_early, post_early) =
        compile_and_check_both(hlsl_early, "PS_Main", "ps_5_0", WaveTarget::Wave32);
    let cont_early = parse_dxbc_container(&dxbc_early).expect("parse DXBC");
    let prog_early = cont_early.sm5_program.expect("SM5 program");
    let gflags = prog_early
        .instructions
        .iter()
        .find(|i| i.opcode == Sm5Opcode::DclGlobalFlags)
        .expect("dcl_globalFlags present")
        .raw_words[0];
    assert!(
        (gflags & (1 << 13)) != 0,
        "expected forceEarlyDepthStencil bit (1 << 13) in dcl_globalFlags, got 0x{gflags:08X}"
    );
    for (label, words) in [("pre-opt", &pre_early), ("post-opt", &post_early)] {
        let insts = decode_spv_insts(words);
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_EXECUTION_MODE && ops.get(1) == Some(&EXEC_MODE_EARLY_FRAGMENT_TESTS)
            }),
            "{label}: expected OpExecutionMode EarlyFragmentTests"
        );
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_COHERENT)),
            "{label}: expected Coherent decoration alongside EarlyFragmentTests"
        );
    }

    // Without [earlydepthstencil], neither bit 13 nor EarlyFragmentTests should be emitted.
    let hlsl_plain = r#"
        float4 PS_Main(float4 pos : SV_Position) : SV_Target0 { return pos; }
    "#;
    let (dxbc_plain, pre_plain, _) =
        compile_and_check_both(hlsl_plain, "PS_Main", "ps_5_0", WaveTarget::Wave32);
    let prog_plain = parse_dxbc_container(&dxbc_plain)
        .expect("parse DXBC")
        .sm5_program
        .expect("SM5");
    let gflags_plain = prog_plain
        .instructions
        .iter()
        .find(|i| i.opcode == Sm5Opcode::DclGlobalFlags)
        .expect("dcl_globalFlags")
        .raw_words[0];
    assert_eq!(gflags_plain & (1 << 13), 0);
    assert!(
        !decode_spv_insts(&pre_plain).iter().any(|(op, ops)| {
            *op == OP_EXECUTION_MODE && ops.get(1) == Some(&EXEC_MODE_EARLY_FRAGMENT_TESTS)
        }),
        "plain pixel shader must not emit EarlyFragmentTests"
    );

    // [earlydepthstencil] combined with SV_Depth output must fail with X3692.
    let hlsl_bad = r#"
        struct PSOut {
            float4 color : SV_Target0;
            float depth : SV_Depth;
        };
        [earlydepthstencil]
        PSOut PS_Main(float4 pos : SV_Position) {
            PSOut o;
            o.color = float4(1, 0, 0, 1);
            o.depth = pos.z;
            return o;
        }
    "#;
    compile_expect_err(hlsl_bad, "PS_Main", "ps_5_0", "X3692");

    // validate_spirv must reject EarlyFragmentTests on a non-Fragment stage.
    let bad_spv: Vec<u32> = vec![
        0x0723_0203,
        0x0001_0300,
        0,
        6,
        0,
        (2 << 16) | 17,
        1, // OpCapability Shader
        (3 << 16) | 14,
        0,
        1, // OpMemoryModel Logical GLSL450
        (5 << 16) | 15,
        0,
        2,
        0x6E69_616D,
        0, // OpEntryPoint Vertex %2 "main"
        (3 << 16) | 16,
        2,
        EXEC_MODE_EARLY_FRAGMENT_TESTS, // invalid on Vertex
        (2 << 16) | 19,
        3, // OpTypeVoid
        (3 << 16) | 33,
        4,
        3, // OpTypeFunction %void
        (5 << 16) | 54,
        3,
        2,
        0,
        4, // OpFunction
        (2 << 16) | 248,
        5,               // OpLabel
        (1 << 16) | 253, // OpReturn
        (1 << 16) | 56,  // OpFunctionEnd
    ];
    assert!(
        validate_spirv(&bad_spv).is_err(),
        "validate_spirv must reject EarlyFragmentTests on Vertex stage"
    );
}

#[test]
fn entry374_clip_scalar_and_vector_all_lanes_and_derivatives_parity() {
    // 1. Scalar + vector clip(float2/float3/float4) must check every lane and emit OpKill.
    let hlsl_clip = r#"
        float4 PS_Main(float4 c : COLOR0, float2 uv : TEXCOORD0) : SV_Target0 {
            clip(c.w - 0.5);
            clip(uv - 0.01);
            clip(c.xyz - 0.05);
            clip(c - 0.02);
            return c;
        }
    "#;
    let (dxbc_clip, pre_clip, post_clip) =
        compile_and_check_both(hlsl_clip, "PS_Main", "ps_5_0", WaveTarget::Wave32);
    let prog_clip = parse_dxbc_container(&dxbc_clip)
        .expect("parse clip DXBC")
        .sm5_program
        .expect("SM5 clip");
    let discard_cnt = prog_clip
        .instructions
        .iter()
        .filter(|i| i.opcode == Sm5Opcode::Discard)
        .count();
    assert_eq!(
        discard_cnt, 4,
        "expected 4 SM5 discard ops (1 scalar + 3 vector clip)"
    );
    let or_cnt = prog_clip
        .instructions
        .iter()
        .filter(|i| i.opcode == Sm5Opcode::Or)
        .count();
    // float2: 1 OR, float3: 2 OR, float4: 3 OR => 6 OR instructions total.
    assert_eq!(or_cnt, 6, "expected 6 SM5 OR ops reducing clip(float2/3/4)");

    for (label, words) in [("clip pre-opt", &pre_clip), ("clip post-opt", &post_clip)] {
        let insts = decode_spv_insts(words);
        assert_eq!(
            insts.iter().filter(|(op, _)| *op == OP_KILL).count(),
            4,
            "{label}: expected 4 OpKill instructions"
        );
        assert!(
            insts.iter().any(|(op, _)| *op == OP_F_ORD_LESS_THAN),
            "{label}: expected OpFOrdLessThan"
        );
        assert!(
            insts.iter().filter(|(op, _)| *op == OP_LOGICAL_OR).count() >= 6,
            "{label}: expected >= 6 OpLogicalOr reductions for vector clip()"
        );
        assert!(
            insts.iter().any(|(op, _)| *op == OP_BRANCH_CONDITIONAL),
            "{label}: expected OpBranchConditional guarding OpKill"
        );
    }

    // clip() in a vertex or compute shader must fail cleanly with X3020.
    let vs_clip = r#"
        float4 VS_Main(float4 p : POSITION) : SV_Position {
            clip(p.x);
            return p;
        }
    "#;
    compile_expect_err(vs_clip, "VS_Main", "vs_5_0", "X3020");
    let cs_clip = r#"
        [numthreads(1, 1, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            clip(float(tid.x) - 1.0);
        }
    "#;
    compile_expect_err(cs_clip, "CS_Main", "cs_5_0", "X3020");

    // 2. Full derivative & SampleGrad parity across DXBC -> SPIR-V -> spv_opt.
    let hlsl_derivs = r#"
        Texture2D<float4> g_t2 : register(t0);
        Texture2DArray<float4> g_ta : register(t1);
        Texture3D<float4> g_t3 : register(t2);
        SamplerState g_s : register(s0);

        float4 PS_Main(float4 pos : SV_Position, float3 uvw : TEXCOORD0) : SV_Target0 {
            float2 dx_c = ddx_coarse(uvw.xy);
            float2 dy_c = ddy_coarse(uvw.xy);
            float2 dx_f = ddx_fine(uvw.xy);
            float2 dy_f = ddy_fine(uvw.xy);
            float2 fw = fwidth(uvw.xy);
            float2 dx_d = ddx(uvw.xy);
            float2 dy_d = ddy(uvw.xy);

            float4 s0 = g_t2.SampleGrad(g_s, uvw.xy, dx_d, dy_d);
            float4 s1 = g_t2.SampleGrad(g_s, uvw.xy, dx_f, dy_f, int2(1, -1));
            float4 s2 = g_ta.SampleGrad(g_s, uvw, dx_c, dy_c);
            float4 s3 = g_t3.SampleGrad(g_s, uvw, ddx_fine(uvw), ddy_fine(uvw));
            return s0 + s1 + s2 + s3 + float4(fw, 0.0, 1.0);
        }
    "#;
    let (_dxbc_d, pre_d, post_d) =
        compile_and_check_both(hlsl_derivs, "PS_Main", "ps_5_0", WaveTarget::Wave32);
    for (label, words) in [("deriv pre-opt", &pre_d), ("deriv post-opt", &post_d)] {
        let insts = decode_spv_insts(words);
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CAPABILITY
                    && ops.first() == Some(&CAP_DERIVATIVE_CONTROL)),
            "{label}: expected OpCapability DerivativeControl"
        );
        for (op_code, op_name) in [
            (OP_DPDX_COARSE, "OpDPdxCoarse"),
            (OP_DPDY_COARSE, "OpDPdyCoarse"),
            (OP_DPDX_FINE, "OpDPdxFine"),
            (OP_DPDY_FINE, "OpDPdyFine"),
        ] {
            assert!(
                insts.iter().any(|(op, _)| *op == op_code),
                "{label}: missing {op_name} ({op_code})"
            );
        }
        let grad_samples = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
                    && ops.get(4).is_some_and(|m| (m & IMAGE_OPERAND_GRAD) != 0)
            })
            .count();
        assert_eq!(
            grad_samples, 4,
            "{label}: expected 4 Grad explicit LOD samples"
        );
        let grad_off_samples = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
                    && ops.get(4).is_some_and(|m| {
                        (m & (IMAGE_OPERAND_GRAD | IMAGE_OPERAND_CONST_OFFSET))
                            == (IMAGE_OPERAND_GRAD | IMAGE_OPERAND_CONST_OFFSET)
                    })
            })
            .count();
        assert_eq!(
            grad_off_samples, 1,
            "{label}: expected 1 Grad|ConstOffset sample"
        );
    }

    // 3. Raw SM5 deriv_rtx (0x0B) / deriv_rty (0x0C) emit plain OpDPdx / OpDPdy (207 / 208).
    let isgn = al_shader::dxbc::encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0xF),
    ]);
    let osgn = al_shader::dxbc::encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let mut shex_words: Vec<u32> = vec![
        0x0000_0050,
        0,
        0x0100_086A,
        0x0300_1062,
        0x0010_10F2,
        1, // dcl_input_ps linear v1.xyzw
        0x0300_0065,
        0x0010_20F2,
        0, // dcl_output o0.xyzw
        0x0200_0068,
        1, // dcl_temps 1
        0x0500_000B,
        0x0010_0032,
        0,
        0x0010_1046,
        1, // deriv_rtx r0.xy, v1.xyxx
        0x0500_000C,
        0x0010_00C2,
        0,
        0x0010_10EE,
        1, // deriv_rty r0.zw, v1.zwxx
        0x0500_0036,
        0x0010_20F2,
        0,
        0x0010_0E46,
        0,           // mov o0.xyzw, r0.xyzw
        0x0100_003E, // ret
    ];
    shex_words[1] = shex_words.len() as u32;
    let shex_bytes: Vec<u8> = shex_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let dxbc_raw = al_shader::dxbc::build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"SHEX", &shex_bytes),
    ]);
    let cont_raw = parse_dxbc_container(&dxbc_raw).expect("parse raw deriv DXBC");
    let low_raw =
        lower_dxbc_to_spirv(&cont_raw, "ps_raw_deriv", WaveTarget::Wave32, None).expect("lower");
    validate_spirv(&low_raw.spirv.words).expect("pre-opt raw deriv");
    let (opt_raw, _) =
        spv_opt::optimize_spirv_with_stats(low_raw.spirv.words.clone()).expect("spv_opt raw");
    validate_spirv(&opt_raw).expect("post-opt raw deriv");
    for (label, words) in [
        ("raw pre-opt", &low_raw.spirv.words),
        ("raw post-opt", &opt_raw),
    ] {
        let insts = decode_spv_insts(words);
        assert!(
            insts.iter().any(|(op, _)| *op == OP_DPDX),
            "{label}: expected OpDPdx"
        );
        assert!(
            insts.iter().any(|(op, _)| *op == OP_DPDY),
            "{label}: expected OpDPdy"
        );
    }
}

#[test]
fn entry374_deterministic_fuzz_2600_methods_unorm_earlyz_derivs() {
    let mut rng = XorShift64(0xE374_2600_C0DE_5EED);
    let targets = ["ps_5_0", "ps_5_1"];
    let norm_quals = ["", "unorm ", "snorm "];
    let deriv_fns = [
        "ddx",
        "ddy",
        "ddx_coarse",
        "ddx_fine",
        "ddy_coarse",
        "ddy_fine",
        "fwidth",
    ];
    let clip_exprs = ["c.w - 0.1", "uv - 0.05", "c.xyz - 0.02", "c - 0.01"];

    for case_idx in 0..2600usize {
        let target = targets[rng.range(targets.len())];
        let is_51 = target == "ps_5_1";
        let use_early_z = (rng.next() & 1) == 0;
        let use_coh = (rng.next() & 1) == 0;
        let use_inherit = (rng.next() & 1) == 0;
        let use_mut_method = (rng.next() & 1) == 0;
        let use_const_method = (rng.next() & 1) == 0;
        let use_sample_grad = (rng.next() & 1) == 0;
        let use_sg_offset = use_sample_grad && (rng.next() & 1) == 0;
        let use_clip = (rng.next() & 1) == 0;
        let use_rw_tex = (rng.next() & 1) == 0;
        let tex_norm = norm_quals[rng.range(norm_quals.len())];
        let rw_norm = norm_quals[rng.range(norm_quals.len())];
        let d_fn = deriv_fns[rng.range(deriv_fns.len())];
        let clip_ex = clip_exprs[rng.range(clip_exprs.len())];
        let space_u = if is_51 { rng.range(3) } else { 0 };
        let space_t = if is_51 { rng.range(3) } else { 0 };
        let reg_t = if is_51 {
            format!("register(t0, space{space_t})")
        } else {
            "register(t0)".to_owned()
        };
        let reg_u_sb = if is_51 {
            format!("register(u0, space{space_u})")
        } else {
            "register(u0)".to_owned()
        };
        let reg_u_tex = if is_51 {
            format!("register(u1, space{space_u})")
        } else {
            "register(u1)".to_owned()
        };
        let coh_kw = if use_coh { "globallycoherent " } else { "" };
        let early_attr = if use_early_z {
            "[earlydepthstencil]\n"
        } else {
            ""
        };
        let k_scale = 0.25 + (rng.range(16) as f32) * 0.125;

        let struct_decl = if use_inherit {
            r#"
            struct BaseM {
                float w;
                float get_w() const { return w; }
            };
            struct Mat : BaseM {
                float3 albedo;
                float luma() const { return dot(albedo, float3(0.2126, 0.7152, 0.0722)) * get_w(); }
                void scale(float albedo) { this.albedo *= albedo; this.w *= 1.01; }
            };
            "#
        } else {
            r#"
            struct Mat {
                float w;
                float3 albedo;
                float luma() const { return dot(albedo, float3(0.2126, 0.7152, 0.0722)) * w; }
                void scale(float k) { albedo *= k; }
            };
            "#
        };
        let const_line = if use_const_method {
            "float lum = m.luma();"
        } else {
            "float lum = m.albedo.x;"
        };
        let mut_line = if use_mut_method {
            format!("m.scale({k_scale:.3});")
        } else {
            String::new()
        };
        let clip_line = if use_clip {
            format!("clip({clip_ex});")
        } else {
            String::new()
        };
        let grad_line = if use_sample_grad {
            if use_sg_offset {
                let ox = (rng.range(5) as i32) - 2;
                let oy = (rng.range(5) as i32) - 2;
                format!(
                    "float4 sg = g_tex.SampleGrad(g_samp, uv, ddx_coarse(uv), ddy_fine(uv), int2({ox}, {oy}));"
                )
            } else {
                "float4 sg = g_tex.SampleGrad(g_samp, uv, ddx_fine(uv), ddy_coarse(uv));".to_owned()
            }
        } else {
            "float4 sg = g_tex.Sample(g_samp, uv);".to_owned()
        };
        let rw_tex_decl = if use_rw_tex {
            format!("{coh_kw}RWTexture2D<{rw_norm}float4> g_rw_tex : {reg_u_tex};")
        } else {
            String::new()
        };
        let rw_tex_use = if use_rw_tex {
            "g_rw_tex[int2(pos.xy)] = sg;"
        } else {
            ""
        };
        let coh_sb_decl = if use_coh {
            format!("{coh_kw}RWStructuredBuffer<uint> g_sb : {reg_u_sb};")
        } else {
            format!("RWStructuredBuffer<uint> g_sb : {reg_u_sb};")
        };

        let hlsl = format!(
            r#"
            Texture2D<{tex_norm}float4> g_tex : {reg_t};
            SamplerState g_samp : register(s0);
            {coh_sb_decl}
            {rw_tex_decl}
            {struct_decl}
            {early_attr}float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0, float4 c : COLOR0) : SV_Target0 {{
                {clip_line}
                {grad_line}
                float2 dv = {d_fn}(uv);
                Mat m;
                m.w = 1.0;
                m.albedo = sg.rgb + float3(dv, 0.0);
                {mut_line}
                {const_line}
                g_sb[0] = uint(abs(lum) * 255.0);
                {rw_tex_use}
                return float4(m.albedo, lum);
            }}
            "#
        );

        let wave = if (case_idx & 1) == 0 {
            WaveTarget::Wave32
        } else {
            WaveTarget::Wave64
        };
        let (dxbc, pre, post) = compile_and_check_both(&hlsl, "PS_Main", target, wave);

        let cont = parse_dxbc_container(&dxbc).expect("parse fuzz DXBC");
        let tex_rb = cont
            .resource_bindings
            .iter()
            .find(|r| r.name == "g_tex")
            .expect("g_tex");
        let expected_ret = match tex_norm {
            "unorm " => 1,
            "snorm " => 2,
            _ => 5,
        };
        assert_eq!(
            tex_rb.return_type, expected_ret,
            "case {case_idx}: g_tex RDEF return_type mismatch"
        );
        if use_rw_tex {
            let rw_rb = cont
                .resource_bindings
                .iter()
                .find(|r| r.name == "g_rw_tex")
                .expect("g_rw_tex");
            let expected_rw_ret = match rw_norm {
                "unorm " => 1,
                "snorm " => 2,
                _ => 5,
            };
            assert_eq!(
                rw_rb.return_type, expected_rw_ret,
                "case {case_idx}: g_rw_tex RDEF return_type mismatch"
            );
        }

        let pre_insts = decode_spv_insts(&pre);
        let post_insts = decode_spv_insts(&post);
        for (label, insts) in [("pre", &pre_insts), ("post", &post_insts)] {
            let has_early = insts.iter().any(|(op, ops)| {
                *op == OP_EXECUTION_MODE && ops.get(1) == Some(&EXEC_MODE_EARLY_FRAGMENT_TESTS)
            });
            assert_eq!(
                has_early, use_early_z,
                "case {case_idx} ({label}): EarlyFragmentTests mismatch"
            );
            let coh_cnt = insts
                .iter()
                .filter(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_COHERENT))
                .count();
            let expected_coh = if use_coh {
                1 + usize::from(use_rw_tex)
            } else {
                0
            };
            assert_eq!(
                coh_cnt, expected_coh,
                "case {case_idx} ({label}): Coherent decoration count mismatch"
            );
            if use_clip {
                assert!(
                    insts.iter().any(|(op, _)| *op == OP_KILL),
                    "case {case_idx} ({label}): expected OpKill for clip()"
                );
            }
            if use_sample_grad {
                assert!(
                    insts.iter().any(|(op, ops)| *op == OP_CAPABILITY
                        && ops.first() == Some(&CAP_DERIVATIVE_CONTROL)),
                    "case {case_idx} ({label}): expected DerivativeControl capability"
                );
            }
        }
    }
}
