//! Entry #957: M13/M15 deep hardening & 1 MiB stack fuzzing for `al-shader`
//! HLSL preprocessor/lexer/parser/lowerer/codegen, DXBC/SM5/RDEF/RDAT/RTS0/PSV0
//! container parsers, and RDNA2/RDNA4 instruction decoder + SPIR-V pipeline.
//!
//! Strictly CPU-only, offline, zero external crates, zero panics or stack overflows
//! on 1,200+ deterministic malformed/adversarial inputs executing on explicit
//! 1 MiB worker thread stacks (`RUST_MIN_STACK` unset).

use al_shader::dxbc::{
    build_dxbc_container, build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc,
    build_m8_compute_mad_dxbc, lower_dxbc_to_spirv, parse_dxbc_container,
    parse_dxbc_root_signature, parse_dxil_psv0, parse_dxil_rdat_subobjects, parse_psv0_payload,
    parse_rdat_subobjects_payload, parse_rdef_payload, parse_rts0_payload, parse_sm5_program,
};
use al_shader::hlsl::{
    compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions, HlslDefine,
};
use al_shader::ir::{lift_rdna2_to_ir, ShaderStage};
use al_shader::passes::WaveTarget;
use al_shader::rdna2::Rdna2Decoder;
use al_shader::sm5_spirv::{
    detect_dxbc_dual_source_outputs, extract_dxbc_spirv_bindings, extract_dxbc_workgroup_size,
    lower_sm5_dxbc_to_spirv_with_options, Sm5LowerOptions,
};
use al_shader::spirv::compile_rdna2_to_spirv;

const FUZZ_CASES: usize = 1_200;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive == 0 {
            0
        } else {
            (self.next_u64() as usize) % max_exclusive
        }
    }

    fn fill_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push(self.next_u8());
        }
        buf
    }

    fn mutate_bytes(&mut self, src: &[u8]) -> Vec<u8> {
        let mut out = src.to_vec();
        if out.is_empty() {
            return out;
        }
        let flips = 1 + self.next_usize(8);
        for _ in 0..flips {
            let idx = self.next_usize(out.len());
            match self.next_usize(5) {
                0 => out[idx] ^= 1u8 << (self.next_usize(8) as u8),
                1 => out[idx] = self.next_u8(),
                2 => out[idx] = 0xFF,
                3 => out[idx] = 0x00,
                _ => {
                    let trunc = self.next_usize(out.len() + 1);
                    out.truncate(trunc);
                    if out.is_empty() {
                        break;
                    }
                }
            }
        }
        out
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack worker thread");
    handle.join().expect("1 MiB stack worker thread panicked");
}

fn synth_adversarial_hlsl(rng: &mut SplitMix64, case_idx: usize) -> (String, &'static str) {
    let target = match case_idx % 6 {
        0 => "ps_5_0",
        1 => "vs_5_0",
        2 => "cs_5_0",
        3 => "ps_6_6",
        4 => "cs_6_6",
        _ => "vs_6_6",
    };

    // Structured adversarial patterns in the first 300 cases, then random token soup
    let src = match case_idx % 20 {
        0 => {
            // Direct recursive HLSL function call
            "float rec(float x) { return rec(x + 1.0); }\n\
             float4 main(float4 p : SV_Position) : SV_Target { return float4(rec(p.x), 0, 0, 1); }"
                .to_owned()
        }
        1 => {
            // Mutually recursive HLSL functions
            "float b(float x);\n\
             float a(float x) { return b(x + 1.0); }\n\
             float b(float x) { return a(x - 1.0); }\n\
             float4 main() : SV_Target { return float4(a(1.0), 0, 0, 1); }"
                .to_owned()
        }
        2 => {
            // Recursive struct method
            "struct S { float v; float m(float x) { return this.m(x + v); } };\n\
             float4 main() : SV_Target { S s; s.v = 1.0; return float4(s.m(1.0), 0, 0, 1); }"
                .to_owned()
        }
        3 => {
            // Preprocessor arithmetic edge cases: i64::MIN / -1, % -1, shift overflow, deep #if
            let depth = 1 + (case_idx % 140);
            let mut s = String::new();
            s.push_str("#if (-9223372036854775807 - 1) / -1 + ((-9223372036854775807 - 1) % -1) + (1 << 999)\n#endif\n");
            for _ in 0..depth {
                s.push_str("#if 1\n");
            }
            s.push_str("float4 main() : SV_Target { return float4(1,0,0,1); }\n");
            for _ in 0..depth {
                s.push_str("#endif\n");
            }
            s
        }
        4 => {
            // Deeply nested macro expansion & self-referential macro
            "#define A B(1)\n\
             #define B(x) A + x\n\
             #define F(x) F(F(x))\n\
             float4 main() : SV_Target { float v = A + F(1); return float4(v, 0, 0, 1); }"
                .to_owned()
        }
        5 => {
            // Deeply nested parentheses
            let d = 20 + (case_idx % 80);
            let mut s = String::from("float4 main() : SV_Target { float x = ");
            for _ in 0..d {
                s.push('(');
            }
            s.push_str("1.0");
            for _ in 0..d {
                s.push(')');
            }
            s.push_str("; return float4(x,0,0,1); }");
            s
        }
        6 => {
            // Deeply nested blocks
            let d = 20 + (case_idx % 80);
            let mut s = String::from("float4 main() : SV_Target { float x = 1.0;");
            for _ in 0..d {
                s.push('{');
            }
            s.push_str("x += 1.0;");
            for _ in 0..d {
                s.push('}');
            }
            s.push_str("return float4(x,0,0,1); }");
            s
        }
        7 => {
            // Cyclic struct inheritance & field cycles
            "struct A : B { B b; };\n\
             struct B : A { A a; };\n\
             float4 main() : SV_Target { A x; return float4(1,0,0,1); }"
                .to_owned()
        }
        8 => {
            // Const-eval division/modulo/negation/huge array dimensions
            "static const int K = (-9223372036854775807 - 1) / -1;\n\
             float4 main() : SV_Target { float a[1000000]; return float4(a[0], K, 0, 1); }"
                .to_owned()
        }
        9 => {
            // Long binary/postfix chain
            let n = 64 + (case_idx % 240);
            let mut s = String::from("float4 main() : SV_Target { float x = 1.0");
            for _ in 0..n {
                s.push_str(" + 1.0");
            }
            s.push_str("; return float4(x,0,0,1); }");
            s
        }
        10 => {
            // Deep unary prefix chain
            let n = 32 + (case_idx % 96);
            let mut s = String::from("float4 main() : SV_Target { float x = ");
            for _ in 0..n {
                s.push('-');
            }
            s.push_str("1.0; return float4(x,0,0,1); }");
            s
        }
        11 => {
            // Compute shader with weird numthreads and groupshared
            "[numthreads(0, 999999, -1)]\n\
             groupshared uint g[65536];\n\
             void main(uint3 id : SV_DispatchThreadID) { g[id.x] = id.y; }"
                .to_owned()
        }
        _ => {
            // Random HLSL token soup
            const TOKENS: &[&str] = &[
                "float",
                "float4",
                "uint",
                "int",
                "bool",
                "half",
                "void",
                "struct",
                "cbuffer",
                "Texture2D",
                "RWStructuredBuffer",
                "SamplerState",
                "static",
                "const",
                "return",
                "if",
                "else",
                "for",
                "while",
                "switch",
                "case",
                "break",
                "continue",
                "main",
                "x",
                "y",
                "z",
                "SV_Target",
                "SV_Position",
                "SV_DispatchThreadID",
                "register",
                "b0",
                "t0",
                "u0",
                "s0",
                "(",
                ")",
                "{",
                "}",
                "[",
                "]",
                "<",
                ">",
                ";",
                ",",
                ".",
                ":",
                "+",
                "-",
                "*",
                "/",
                "%",
                "?",
                "=",
                "==",
                "!=",
                "&&",
                "||",
                "<<",
                ">>",
                "0",
                "1",
                "2147483648",
                "0xFFFFFFFF",
                "1.0f",
                "#define",
                "#if",
                "#endif",
                "\n",
            ];
            let count = 8 + rng.next_usize(96);
            let mut s = String::with_capacity(count * 5);
            for _ in 0..count {
                s.push_str(TOKENS[rng.next_usize(TOKENS.len())]);
                s.push(' ');
            }
            s
        }
    };
    (src, target)
}

#[test]
fn entry957_hlsl_dxbc_rdna4_1mib_stack_fuzz() {
    run_on_1mib_stack("entry957-al-shader-1mib-fuzz", || {
        let mut rng = SplitMix64::new(0xE957_5AAD_E124_C0DE);

        // Seed valid DXBC containers for mutation
        let seed_vs = build_m8_3d_vertex_dxbc();
        let seed_ps = build_m8_3d_pixel_dxbc();
        let seed_cs = build_m8_compute_mad_dxbc();
        let seeds: [&[u8]; 3] = [&seed_vs, &seed_ps, &seed_cs];

        for case_idx in 0..FUZZ_CASES {
            // 1. HLSL preprocessor + lexer + parser + lowerer + SM5 / DX12U-SPIRV codegen
            let (hlsl_src, target) = synth_adversarial_hlsl(&mut rng, case_idx);
            let defines = if (case_idx & 3) == 0 {
                vec![HlslDefine {
                    name: "FOO".to_owned(),
                    value: "1".to_owned(),
                }]
            } else {
                Vec::new()
            };
            let source_name = format!("fuzz_{case_idx}.hlsl");
            let opts = HlslCompileOptions {
                entry_point: "main",
                target,
                defines: &defines,
                source_name: &source_name,
                flags: 0,
            };
            if target.ends_with("5_0") {
                let _ = compile_hlsl_to_dxbc(&hlsl_src, &opts);
            }
            let _ = compile_hlsl_to_spirv(&hlsl_src, &opts);

            // 2. DXBC container + sub-chunk parsers + SM5->SPIR-V lowering
            let dxbc_bytes = match case_idx % 4 {
                0 => rng.mutate_bytes(seeds[case_idx % seeds.len()]),
                1 => {
                    // Valid DXBC envelope wrapping random/corrupted chunks
                    let tag = match case_idx % 7 {
                        0 => *b"SHEX",
                        1 => *b"RDEF",
                        2 => *b"RDAT",
                        3 => *b"RTS0",
                        4 => *b"PSV0",
                        5 => *b"ISGN",
                        _ => *b"OSGN",
                    };
                    let body_len = rng.next_usize(256);
                    let body = rng.fill_bytes(body_len);
                    build_dxbc_container(&[(&tag, &body)])
                }
                _ => {
                    let len = rng.next_usize(256);
                    rng.fill_bytes(len)
                }
            };

            if let Ok(container) = parse_dxbc_container(&dxbc_bytes) {
                let _ = lower_dxbc_to_spirv(&container, "fuzz_dxbc", WaveTarget::Wave32, None);
                let _ = lower_sm5_dxbc_to_spirv_with_options(
                    &container,
                    "fuzz_dxbc",
                    WaveTarget::Wave64,
                    Sm5LowerOptions::default(),
                    None,
                );
                let _ = extract_dxbc_spirv_bindings(&container);
                let _ = extract_dxbc_workgroup_size(&container);
                let _ = detect_dxbc_dual_source_outputs(&container);
            }
            let _ = parse_dxil_rdat_subobjects(&dxbc_bytes);
            let _ = parse_dxbc_root_signature(&dxbc_bytes);
            let _ = parse_dxil_psv0(&dxbc_bytes);

            // Direct sub-chunk parsers on raw/mutated payloads
            let sub_len = rng.next_usize(192);
            let sub_payload = rng.fill_bytes(sub_len);
            let _ = parse_rdef_payload(&sub_payload);
            let _ = parse_rdat_subobjects_payload(&sub_payload);
            let _ = parse_rts0_payload(&sub_payload);
            let _ = parse_psv0_payload(&sub_payload);
            let _ = parse_sm5_program(&sub_payload);

            // 3. RDNA2/RDNA4 instruction decoder + IR lifter + SPIR-V compiler
            let word_count = 1 + rng.next_usize(48);
            let mut words = Vec::with_capacity(word_count);
            for _ in 0..word_count {
                words.push(rng.next_u32());
            }
            if let Ok(insns) = Rdna2Decoder::decode(&words) {
                let stage = match case_idx % 3 {
                    0 => ShaderStage::Compute,
                    1 => ShaderStage::Vertex,
                    _ => ShaderStage::Fragment,
                };
                let _ = lift_rdna2_to_ir("fuzz_rdna", stage, [64, 1, 1], Vec::new(), &insns);
                let wave = if (case_idx & 1) == 0 {
                    WaveTarget::Wave32
                } else {
                    WaveTarget::Wave64
                };
                let _ = compile_rdna2_to_spirv(
                    "fuzz_rdna",
                    stage,
                    [64, 1, 1],
                    Vec::new(),
                    &words,
                    wave,
                    None,
                );
            }
        }
    });
}
