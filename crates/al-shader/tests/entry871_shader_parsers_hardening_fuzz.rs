//! Entry #871: Deep hardening regression tests and 2x 1,000-case deterministic fuzz harnesses
//! for `al-shader` HLSL preprocessor/parser/lowerer, DXBC/SM5/RDEF/RTS0/PSV0/RDAT decoders,
//! SPIR-V binary validator/transformers, and ALSC LZ77 decompression.
//!
//! Strictly CPU-only (zero GPU / Vulkan ICD required) and verified on a tight 1 MiB debug thread
//! stack without `RUST_MIN_STACK`.

use al_shader::{
    build_dxbc_container, build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc,
    build_m8_compute_mad_dxbc, compile_hlsl_to_dxbc, compile_hlsl_to_spirv,
    compile_m4_compute_alu_shader, decompress_lz_bytes, dxbc, lower_dxbc_to_spirv,
    parse_dxbc_container, parse_rdat_subobjects_payload, parse_rdef_payload, parse_sm5_program,
    shift_spirv_bindings, transform_spirv_bindings, validate_spirv, HlslCompileOptions, HlslDefine,
    WaveTarget,
};
use std::thread;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, max: usize) -> usize {
        if max == 0 {
            0
        } else {
            (self.next_u64() as usize) % max
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = thread::Builder::new()
        .name(name.to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(f)
        .expect("spawn 1 MiB worker thread");
    handle.join().expect("1 MiB worker thread must not panic");
}

fn opts<'a>(target: &'a str) -> HlslCompileOptions<'a> {
    HlslCompileOptions {
        source_name: "entry871.hlsl",
        entry_point: "main",
        target,
        defines: &[],
        flags: 0,
    }
}

#[test]
fn regression_hlsl_deep_recursion_on_1mib_stack() {
    run_on_1mib_stack("entry871_hlsl_recursion", || {
        // 1. Deeply chained right-recursive assignments (`a = a = ... = 1.0;`).
        let mut assign_src = String::from("float main() : SV_Target { float a = 0.0; ");
        for _ in 0..400 {
            assign_src.push_str("a = ");
        }
        assign_src.push_str("1.0; return a; }");
        assert!(
            compile_hlsl_to_dxbc(&assign_src, &opts("ps_5_0")).is_err(),
            "deeply chained assignments must hit depth guard cleanly"
        );

        // 2. Deeply chained right-recursive ternaries.
        let mut tern_src = String::from("float main(uint c : SV_VertexID) : SV_Target { return ");
        for _ in 0..400 {
            tern_src.push_str("(c > 0) ? 1.0 : ");
        }
        tern_src.push_str("0.0; }");
        assert!(
            compile_hlsl_to_dxbc(&tern_src, &opts("ps_5_0")).is_err(),
            "deeply chained ternaries must hit depth guard cleanly"
        );

        // 3. Deeply chained C-style casts `(float)(float)...(float)1`.
        let mut cast_src = String::from("float main() : SV_Target { return ");
        for _ in 0..400 {
            cast_src.push_str("(float)");
        }
        cast_src.push_str("1; }");
        assert!(
            compile_hlsl_to_dxbc(&cast_src, &opts("ps_5_0")).is_err(),
            "deeply chained casts must hit depth guard cleanly"
        );

        // 4. Deeply nested constructor / function call arguments (`float(float(...))`).
        let mut call_src = String::from("float main() : SV_Target { return ");
        for _ in 0..400 {
            call_src.push_str("float(");
        }
        call_src.push('1');
        for _ in 0..400 {
            call_src.push(')');
        }
        call_src.push_str("; }");
        assert!(
            compile_hlsl_to_dxbc(&call_src, &opts("ps_5_0")).is_err(),
            "deeply nested call arguments must hit depth guard cleanly"
        );

        // 5. Deeply nested generic resource types (`StructuredBuffer<StructuredBuffer<...>>`).
        let mut ty_src = String::new();
        for _ in 0..400 {
            ty_src.push_str("StructuredBuffer<");
        }
        ty_src.push_str("float");
        for _ in 0..400 {
            ty_src.push('>');
        }
        ty_src.push_str(" gBuf : register(t0); float main() : SV_Target { return 0.0; }");
        assert!(
            compile_hlsl_to_dxbc(&ty_src, &opts("ps_5_0")).is_err(),
            "deeply nested generic types must hit depth guard cleanly"
        );

        // 6. Deeply nested RayQuery flag expressions (`RayQuery<(((...)))>` and `RayQuery<~~~...0>`).
        let mut rq_src = String::from("void main() { RayQuery<");
        for _ in 0..400 {
            rq_src.push('(');
        }
        rq_src.push('0');
        for _ in 0..400 {
            rq_src.push(')');
        }
        rq_src.push_str("> q; }");
        assert!(
            compile_hlsl_to_dxbc(&rq_src, &opts("cs_5_0")).is_err(),
            "deeply nested RayQuery flag parens must hit depth guard cleanly"
        );

        // 7. Long iterative binary and postfix chains (`1+1+...+1` and `v.x.x...`).
        let mut add_src = String::from("float main() : SV_Target { return 1.0");
        for _ in 0..1000 {
            add_src.push_str(" + 1.0");
        }
        add_src.push_str("; }");
        assert!(
            compile_hlsl_to_dxbc(&add_src, &opts("ps_5_0")).is_err(),
            "excessively long binary operator chain must hit chain limit cleanly"
        );

        let mut post_src =
            String::from("float main() : SV_Target { float4 v = float4(1,2,3,4); return v");
        for _ in 0..1000 {
            post_src.push_str(".x");
        }
        post_src.push_str("; }");
        assert!(
            compile_hlsl_to_dxbc(&post_src, &opts("ps_5_0")).is_err(),
            "excessively long postfix chain must hit chain limit cleanly"
        );
    });
}

#[test]
fn regression_hlsl_cyclic_structs_and_array_oom_bombs() {
    run_on_1mib_stack("entry871_hlsl_structs_arrays", || {
        let adversarial_cases = [
            // Direct self-cycle.
            "struct A { A self_val; }; float main() : SV_Target { A a; return 0.0; }",
            // Mutual cycle.
            "struct A { B b; }; struct B { A a; }; float main() : SV_Target { A x; return 0.0; }",
            // Inheritance cycle.
            "struct A : B { float x; }; struct B : A { float y; }; float main() : SV_Target { A a; return a.x; }",
            // Cycle through array field.
            "struct A { A arr[2]; }; float main() : SV_Target { A a; return 0.0; }",
            // Massive local array OOM bomb.
            "float main() : SV_Target { float huge[100000000]; return huge[0]; }",
            // Massive cbuffer array DoS bomb.
            "cbuffer C : register(b0) { float huge[2000000000]; }; float main() : SV_Target { return huge[0]; }",
            // Multi-dim array product bomb (1024 * 1024 = 1,048,576 > 65,536).
            "float main() : SV_Target { float m[1024][1024]; return m[0][0]; }",
            // Excessive array nesting dimensions.
            "float main() : SV_Target { float d[1][1][1][1][1][1][1][1][1][1]; return 0.0; }",
        ];

        for (idx, src) in adversarial_cases.iter().enumerate() {
            assert!(
                compile_hlsl_to_dxbc(src, &opts("ps_5_0")).is_err(),
                "SM5 DXBC case {idx} must be rejected cleanly"
            );
            assert!(
                compile_hlsl_to_spirv(src, &opts("ms_6_6")).is_err(),
                "DX12U ms_6_6 case {idx} must be rejected cleanly"
            );
        }
    });
}

#[test]
fn regression_sm5_cumulative_indexable_temp_and_spirv_bounds() {
    run_on_1mib_stack("entry871_sm5_spirv_bounds", || {
        // Craft an SM5 compute SHEX declaring 10 indexable temp banks of 4096 vec4 regs each
        // (40,960 total > 16,384 cumulative safety limit).
        let mut shex_words: Vec<u32> = vec![
            0x0005_0050, // cs_5_0
            0,           // placeholder dword count
            // dcl_thread_group 1, 1, 1 (opcode 0x9B, len 4)
            (4u32 << 24) | 0x9B,
            1,
            1,
            1,
        ];
        // 10x dcl_indexableTemp x{slot}[4096], 4 (opcode 0x69, len 4)
        for slot in 0..10u32 {
            shex_words.push((4u32 << 24) | 0x69);
            shex_words.push(slot);
            shex_words.push(4096);
            shex_words.push(4);
        }
        // ret (opcode 0x3E, len 1)
        shex_words.push((1u32 << 24) | 0x3E);
        shex_words[1] = shex_words.len() as u32;

        let mut shex_bytes = Vec::with_capacity(shex_words.len() * 4);
        for w in &shex_words {
            shex_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let container_bytes = build_dxbc_container(&[(b"SHEX", &shex_bytes)]);
        let parsed = parse_dxbc_container(&container_bytes).expect("DXBC container parses");
        assert!(
            lower_dxbc_to_spirv(&parsed, "main", WaveTarget::Wave32, None).is_err(),
            "cumulative SM5 indexable temp bomb must be rejected cleanly"
        );

        // Crafted SPIR-V edge cases: zero word count, truncated instruction, bound=0/1.
        assert!(validate_spirv(&[0x0723_0203, 0x0001_0500, 0, 10, 0, 0]).is_err());
        assert!(validate_spirv(&[0x0723_0203, 0x0001_0500, 0, 1, 0, (1 << 16) | 17]).is_err());
        let mut corrupt_spv = vec![0x0723_0203, 0x0001_0500, 0, 10, 0, (500 << 16) | 71, 1, 33];
        transform_spirv_bindings(&mut corrupt_spv, |b| b.wrapping_add(10));
        shift_spirv_bindings(&mut corrupt_spv, u32::MAX);
    });
}

#[test]
fn fuzz_1000_hlsl_preproc_parser_lower_1mib_stack() {
    run_on_1mib_stack("entry871_fuzz_hlsl_1000", || {
        let mut rng = XorShift64::new(0x0871_AAAA_1111_2222);
        let tokens = [
            "float",
            "float4",
            "uint",
            "int",
            "bool",
            "struct",
            "cbuffer",
            "StructuredBuffer<",
            "Texture2D<",
            "RayQuery<",
            ">",
            "(",
            ")",
            "{",
            "}",
            "[",
            "]",
            ";",
            ",",
            ":",
            "?",
            "=",
            "+=",
            "+",
            "-",
            "*",
            "/",
            "&&",
            "||",
            "~",
            "!",
            ".x",
            "a",
            "b",
            "S",
            "main",
            "return",
            "if",
            "else",
            "for",
            "while",
            "switch",
            "case",
            "0",
            "1",
            "65537",
            "999999999",
            "SV_Target",
            "register(b0)",
            "\n#define M(x) x##x\n",
            "\n#if 1 ? 1 : 0\n",
            "\n#endif\n",
        ];
        let targets = ["ps_5_0", "vs_5_0", "cs_5_0", "ms_6_6", "lib_6_5"];
        let defines = [HlslDefine {
            name: "FUZZ_DEF".to_owned(),
            value: "1".to_owned(),
        }];

        for case in 0..1_000usize {
            let mut src = String::with_capacity(512);
            match case % 5 {
                0 => {
                    // Deep nesting soup inside a function body.
                    src.push_str("float main() : SV_Target { float a = 1.0; return ");
                    let depth = 1 + rng.next_usize(96);
                    for _ in 0..depth {
                        match rng.next_usize(4) {
                            0 => src.push_str("(float)"),
                            1 => src.push_str("float("),
                            2 => src.push_str("(1 ? "),
                            _ => src.push_str("a = "),
                        }
                    }
                    src.push_str("1.0");
                    for _ in 0..depth {
                        if rng.next_usize(2) == 0 {
                            src.push(')');
                        } else {
                            src.push_str(" : 0.0)");
                        }
                    }
                    src.push_str("; }");
                }
                1 => {
                    // Adversarial struct + array combinations.
                    src.push_str("struct S0 { ");
                    let fields = 1 + rng.next_usize(4);
                    for f in 0..fields {
                        let ty = if rng.next_usize(3) == 0 {
                            "S0"
                        } else {
                            "float4"
                        };
                        let arr_len = match rng.next_usize(4) {
                            0 => 1,
                            1 => 64,
                            2 => 70_000,
                            _ => 1_000_000,
                        };
                        src.push_str(&format!("{ty} f{f}[{arr_len}]; "));
                    }
                    src.push_str("}; float main() : SV_Target { S0 s; return 0.0; }");
                }
                2 => {
                    // Preprocessor macro + #if expression stress.
                    let n = 1 + rng.next_usize(40);
                    src.push_str("#define A(x) (x + 1)\n#if ");
                    for _ in 0..n {
                        src.push('(');
                    }
                    src.push_str("FUZZ_DEF");
                    for _ in 0..n {
                        src.push_str(" + 1)");
                    }
                    src.push_str("\nfloat main() : SV_Target { return A(1.0); }\n#endif\n");
                }
                _ => {
                    // Random token soup.
                    let len = 8 + rng.next_usize(64);
                    for _ in 0..len {
                        let tok = tokens[rng.next_usize(tokens.len())];
                        src.push_str(tok);
                        src.push(' ');
                    }
                }
            }
            let target = targets[case % targets.len()];
            let opt = HlslCompileOptions {
                source_name: "fuzz871.hlsl",
                entry_point: "main",
                target,
                defines: &defines,
                flags: 0,
            };
            if target.starts_with("ms_") || target.starts_with("lib_") {
                let _ = compile_hlsl_to_spirv(&src, &opt);
            } else {
                let _ = compile_hlsl_to_dxbc(&src, &opt);
            }
        }
    });
}

#[test]
fn fuzz_1000_dxbc_sm5_rdef_rts0_rdat_spirv_1mib_stack() {
    run_on_1mib_stack("entry871_fuzz_binary_1000", || {
        let mut rng = XorShift64::new(0x0871_BBBB_3333_4444);
        let seed_dxbc_vs = build_m8_3d_vertex_dxbc();
        let seed_dxbc_ps = build_m8_3d_pixel_dxbc();
        let seed_dxbc_cs = build_m8_compute_mad_dxbc();
        let seed_spv = compile_m4_compute_alu_shader(WaveTarget::Wave32, None)
            .expect("seed SPIR-V compiles")
            .spirv
            .words;

        for case in 0..1_000usize {
            match case % 6 {
                0 => {
                    // Mutate real DXBC containers and run parse + SM5 lowering.
                    let base = match case % 3 {
                        0 => &seed_dxbc_vs,
                        1 => &seed_dxbc_ps,
                        _ => &seed_dxbc_cs,
                    };
                    let mut buf = base.clone();
                    let flips = 1 + rng.next_usize(8);
                    for _ in 0..flips {
                        if !buf.is_empty() {
                            let idx = rng.next_usize(buf.len());
                            buf[idx] ^= (rng.next_u32() & 0xFF) as u8;
                        }
                    }
                    if rng.next_usize(4) == 0 && buf.len() > 16 {
                        let new_len = rng.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                    if let Ok(parsed) = parse_dxbc_container(&buf) {
                        let _ = lower_dxbc_to_spirv(&parsed, "main", WaveTarget::Wave32, None);
                    }
                }
                1 => {
                    // Adversarial raw SM5 program payloads.
                    let n_words = 2 + rng.next_usize(48);
                    let mut bytes = Vec::with_capacity(n_words * 4);
                    let stage_ver = ((rng.next_u32() % 6) << 16) | 0x0050;
                    bytes.extend_from_slice(&stage_ver.to_le_bytes());
                    bytes.extend_from_slice(&(n_words as u32).to_le_bytes());
                    for _ in 2..n_words {
                        bytes.extend_from_slice(&rng.next_u32().to_le_bytes());
                    }
                    let _ = parse_sm5_program(&bytes);
                }
                2 => {
                    // Adversarial RDEF / RTS0 / PSV0 / RDAT / signature payloads.
                    let len = rng.next_usize(256);
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        *b = (rng.next_u32() & 0xFF) as u8;
                    }
                    let _ = parse_rdef_payload(&buf);
                    let _ = dxbc::parse_rts0_payload(&buf);
                    let _ = dxbc::parse_psv0_payload(&buf);
                    let _ = parse_rdat_subobjects_payload(&buf);
                    let _ = dxbc::parse_dxbc_signature_payload(&buf, 24);
                }
                3 => {
                    // Mutate valid SPIR-V words and validate + transform bindings.
                    let mut words = seed_spv.clone();
                    let flips = 1 + rng.next_usize(6);
                    for _ in 0..flips {
                        let idx = rng.next_usize(words.len());
                        words[idx] = match rng.next_usize(4) {
                            0 => 0,
                            1 => u32::MAX,
                            2 => words[idx] ^ (1u32 << (rng.next_usize(32))),
                            _ => rng.next_u32(),
                        };
                    }
                    if rng.next_usize(5) == 0 && words.len() > 6 {
                        let new_len = 5 + rng.next_usize(words.len() - 5);
                        words.truncate(new_len);
                    }
                    let _ = validate_spirv(&words);
                    transform_spirv_bindings(&mut words, |b| b.wrapping_add(1));
                }
                4 => {
                    // Synthetic SPIR-V with crafted headers/word-counts/IDs.
                    let n = rng.next_usize(40);
                    let mut words = Vec::with_capacity(n);
                    if n >= 5 {
                        words.push(0x0723_0203);
                        words.push(0x0001_0500);
                        words.push(0);
                        words.push(rng.next_u32());
                        words.push(0);
                        for _ in 5..n {
                            words.push(rng.next_u32());
                        }
                    }
                    let _ = validate_spirv(&words);
                    shift_spirv_bindings(&mut words, rng.next_u32());
                }
                _ => {
                    // Adversarial ALSC LZ77 compressed stream decompression.
                    let len = rng.next_usize(192);
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        *b = (rng.next_u32() & 0xFF) as u8;
                    }
                    let _ = decompress_lz_bytes(&buf, 4096);
                }
            }
        }
    });
}
