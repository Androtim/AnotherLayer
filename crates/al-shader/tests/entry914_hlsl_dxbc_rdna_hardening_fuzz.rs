//! Entry #914: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-shader` pure-Rust HLSL frontend, DXBC/SM5 container & bytecode decoder,
//! and RDNA2 ISA decoder, IR lifter, and CFG structurizer.

use al_shader::dxbc::{
    build_dxbc_container, parse_dxbc_container, parse_dxbc_signature_payload, parse_psv0_payload,
    parse_rdat_subobjects_payload, parse_rdef_payload, parse_rts0_payload, parse_sm5_program,
};
use al_shader::hlsl::{
    compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions, HlslDefine,
};
use al_shader::ir::{lift_rdna2_to_ir, BindingDesc, BindingKind, ShaderStage};
use al_shader::passes::{
    lower_bvh_to_ray_query, lower_wave64_to_wave32, structurize_cfg, WaveTarget,
};
use al_shader::rdna2::{Rdna2Decoder, Rdna2Encoder, Rdna2Operand, MAX_RDNA2_WORDS};
use al_shader::spirv::emit_spirv;

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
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
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

#[test]
fn hlsl_preproc_utf8_escape_nesting_and_parser_depth_safe() {
    run_on_1mib_stack("entry914-hlsl-hardening", || {
        let opts = HlslCompileOptions {
            source_name: "entry914.hlsl",
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        };

        // 1. Multi-byte UTF-8 character immediately after backslash inside string literal
        //    previously panicked with `byte index is not a char boundary` in preproc.rs.
        let utf8_escape_cases = [
            "\"\\\u{00E9}\"",
            "#define F(x) x\nF(\"\\\u{00E9}\")\n",
            "#define G(a) #a\nG(\"\\\u{2603}\")\n",
            "\"\\\u{1F600}",
        ];
        for src in &utf8_escape_cases {
            let _ = compile_hlsl_to_dxbc(src, &opts);
        }

        // 2. Deep preprocessor #if nesting (> 128) rejected cleanly without stack overflow.
        let deep_if = format!(
            "{}float4 main():SV_Target{{return 0;}}\n{}",
            "#if 1\n".repeat(200),
            "#endif\n".repeat(200)
        );
        assert!(compile_hlsl_to_dxbc(&deep_if, &opts).is_err());

        // 3. Macro exponential expansion bomb rejected cleanly by output budget.
        let bomb = concat!(
            "#define A x+x+x+x+x+x+x+x\n",
            "#define B A+A+A+A+A+A+A+A\n",
            "#define C B+B+B+B+B+B+B+B\n",
            "#define D C+C+C+C+C+C+C+C\n",
            "#define E D+D+D+D+D+D+D+D\n",
            "#define F E+E+E+E+E+E+E+E\n",
            "#define G F+F+F+F+F+F+F+F\n",
            "float4 main() : SV_Target { float x = 1.0; return G; }\n"
        );
        assert!(compile_hlsl_to_dxbc(bomb, &opts).is_err());

        // 4. Deep expression & block nesting rejected cleanly on 1 MiB stack.
        let deep_parens = format!(
            "float4 main() : SV_Target {{ return {}1.0{}; }}",
            "(".repeat(256),
            ")".repeat(256)
        );
        assert!(compile_hlsl_to_dxbc(&deep_parens, &opts).is_err());

        let deep_blocks = format!(
            "float4 main() : SV_Target {{ {} return 0; {} }}",
            "{".repeat(256),
            "}".repeat(256)
        );
        assert!(compile_hlsl_to_dxbc(&deep_blocks, &opts).is_err());

        // 5. Huge array dimension & cyclic struct definitions rejected cleanly.
        let huge_arr = "float4 main() : SV_Target { float a[99999999]; return a[0]; }";
        assert!(compile_hlsl_to_dxbc(huge_arr, &opts).is_err());

        let cyclic_struct =
            "struct A { B b; }; struct B { A a; }; float4 main() : SV_Target { return 0; }";
        assert!(compile_hlsl_to_dxbc(cyclic_struct, &opts).is_err());
    });
}

#[test]
fn dxbc_sm5_rdat_rts0_psv0_bounds_and_malformed_inputs_safe() {
    run_on_1mib_stack("entry914-dxbc-hardening", || {
        // Empty / truncated / invalid magic containers.
        assert!(parse_dxbc_container(&[]).is_err());
        assert!(parse_dxbc_container(b"DXBC\x00\x00\x00\x00").is_err());
        assert!(parse_dxbc_signature_payload(&[0xFF; 16], 24).is_err());
        assert!(parse_rdef_payload(&[0xFF; 32]).is_err());
        assert!(parse_rdat_subobjects_payload(&[0xFF; 32]).is_err());
        assert!(parse_rts0_payload(&[0xFF; 32]).is_err());
        assert!(parse_psv0_payload(&[0xFF; 32]).is_err());

        // Duplicate SHEX chunks rejected cleanly.
        let mut shex = Vec::new();
        shex.extend_from_slice(&0x0000_0050u32.to_le_bytes());
        shex.extend_from_slice(&3u32.to_le_bytes());
        shex.extend_from_slice(&((1u32 << 24) | 0x3Eu32).to_le_bytes()); // ret
        let dup_dxbc = build_dxbc_container(&[(b"SHEX", &shex), (b"SHEX", &shex)]);
        assert!(parse_dxbc_container(&dup_dxbc).is_err());

        // Deeply nested SM5 relative operands (> MAX_OPERAND_NESTING) rejected cleanly.
        let mut nested_shex = Vec::new();
        nested_shex.extend_from_slice(&0x0000_0050u32.to_le_bytes());
        let op_words = 16usize;
        nested_shex.extend_from_slice(&((2 + 1 + op_words) as u32).to_le_bytes());
        // mov with length = 1 + op_words
        nested_shex.extend_from_slice(&((((1 + op_words) as u32) << 24) | 0x36u32).to_le_bytes());
        // Operand token with index_dim=1, rep=2 (relative) repeated 16 times.
        let rel_op_tok: u32 = (2u32) | (1u32 << 20) | (2u32 << 22);
        for _ in 0..op_words {
            nested_shex.extend_from_slice(&rel_op_tok.to_le_bytes());
        }
        assert!(parse_sm5_program(&nested_shex).is_err());

        // Zero-length CUSTOMDATA rejected cleanly.
        let mut bad_cd = Vec::new();
        bad_cd.extend_from_slice(&0x0000_0050u32.to_le_bytes());
        bad_cd.extend_from_slice(&4u32.to_le_bytes());
        bad_cd.extend_from_slice(&0x35u32.to_le_bytes()); // CUSTOMDATA, len=0 in bits [30:24]
        bad_cd.extend_from_slice(&0u32.to_le_bytes()); // invalid len=0 in word[1]
        assert!(parse_sm5_program(&bad_cd).is_err());
    });
}

#[test]
fn rdna2_decoder_lifter_and_cfg_truncated_and_cyclic_safe() {
    run_on_1mib_stack("entry914-rdna2-hardening", || {
        // 1. Empty & oversized RDNA2 word streams rejected cleanly.
        assert!(Rdna2Decoder::decode(&[]).is_err());
        let oversized = vec![0u32; MAX_RDNA2_WORDS + 1];
        assert!(Rdna2Decoder::decode(&oversized).is_err());

        // 2. Truncated multi-word instructions (VOP3, SMEM, MUBUF, GLOBAL, MIMG+NSA, EXP, DPP16).
        let truncated_cases: &[&[u32]] = &[
            &[0b110101 << 26],                 // VOP3 missing w1
            &[0b111101 << 26],                 // SMEM missing w1
            &[0b111000 << 26],                 // MUBUF missing w1
            &[0b110111 << 26],                 // GLOBAL missing w1
            &[(0b111100 << 26) | (3 << 1), 0], // MIMG NSA=3 missing 3 NSA words
            &[0b111110 << 26],                 // EXP missing w1
            &[(3u32 << 25) | 250u32],          // VOP2 DPP16 missing DPP word
            &[(0b10 << 30) | 255u32],          // SOP2 missing literal
        ];
        for words in truncated_cases {
            assert!(Rdna2Decoder::decode(words).is_err());
        }

        // 3. Cyclic self-loop and out-of-range branch targets handled safely without panic/hang.
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(0, Rdna2Operand::InlineInt(0));
        let loop_hdr = enc.current_word_offset();
        enc.s_add_u32(0, Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(1));
        enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(4));
        let br = enc.s_cbranch_scc1(0);
        enc.patch_sopp_branch(br, loop_hdr);
        enc.s_endpgm();
        let words = enc.finish();
        let insns = Rdna2Decoder::decode(&words).expect("valid cyclic loop decodes");
        let mut module = lift_rdna2_to_ir(
            "entry914_cyclic",
            ShaderStage::Compute,
            [64, 1, 1],
            vec![BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::StorageBufferF32 { readonly: false },
                name: "out".to_owned(),
            }],
            &insns,
        )
        .expect("cyclic loop lifts");
        let _ = lower_wave64_to_wave32(&mut module, WaveTarget::Wave32);
        let _ = lower_bvh_to_ray_query(&mut module, None);
        let _ = structurize_cfg(&mut module);
        let _ = emit_spirv(&module);

        // Out-of-range branch target must return Err cleanly.
        let mut bad_br = Rdna2Encoder::new();
        bad_br.s_branch(1000);
        let bad_insns = Rdna2Decoder::decode(&bad_br.finish()).expect("decode bad branch");
        assert!(lift_rdna2_to_ir(
            "bad_br",
            ShaderStage::Compute,
            [64, 1, 1],
            Vec::new(),
            &bad_insns
        )
        .is_err());
    });
}

#[test]
fn fuzz_hlsl_frontend_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry914-hlsl-fuzz", || {
        let mut rng = XorShift64(0xE914_484C_534C_0001);
        let fragments = [
            "float4 ",
            "uint ",
            "int ",
            "bool ",
            "struct S { float4 a; }; ",
            "cbuffer C : register(b0) { float4 u; }; ",
            "main(float4 p : SV_Position) : SV_Target ",
            "{ ",
            "} ",
            "(",
            ")",
            "[",
            "]",
            ";",
            ",",
            "+",
            "-",
            "*",
            "/",
            "?",
            ":",
            "return ",
            "if ",
            "else ",
            "for ",
            "while ",
            "#define M(x) (x+1)\n",
            "#if 1\n",
            "#endif\n",
            "\"\\\u{00E9}\"",
            "0x1234u",
            "1.5f",
            "M(p)",
        ];
        let targets = ["ps_5_0", "vs_5_0", "cs_5_0", "ms_6_5"];
        let defines = [HlslDefine {
            name: "FUZZ_DEF".to_owned(),
            value: "1".to_owned(),
        }];

        for case in 0..1_000usize {
            let count = (rng.next_usize(24)) + 1;
            let mut src = String::with_capacity(256);
            for _ in 0..count {
                src.push_str(fragments[rng.next_usize(fragments.len())]);
            }
            let opts = HlslCompileOptions {
                source_name: "fuzz.hlsl",
                entry_point: "main",
                target: targets[case % targets.len()],
                defines: &defines,
                flags: if (case & 1) == 0 { 0 } else { 0x8 },
            };
            if opts.target == "ms_6_5" {
                let _ = compile_hlsl_to_spirv(&src, &opts);
            } else {
                let _ = compile_hlsl_to_dxbc(&src, &opts);
            }
        }
    });
}

#[test]
fn fuzz_dxbc_sm5_decoder_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry914-dxbc-fuzz", || {
        let mut rng = XorShift64(0xE914_4458_4243_0002);
        let seed_dxbc = compile_hlsl_to_dxbc(
            "float4 main(float4 p : SV_Position) : SV_Target { return p * 0.5f; }",
            &HlslCompileOptions {
                source_name: "seed.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("seed HLSL compiles to DXBC");

        for case in 0..1_000usize {
            match case % 5 {
                0 => {
                    let mut mutated = seed_dxbc.clone();
                    let flips = (rng.next_usize(6)) + 1;
                    for _ in 0..flips {
                        let pos = rng.next_usize(mutated.len());
                        mutated[pos] ^= (rng.next_u32() | 1) as u8;
                    }
                    let cut = rng.next_usize(mutated.len() + 1);
                    if let Ok(container) = parse_dxbc_container(&mutated[..cut]) {
                        let _ = al_shader::dxbc::lower_dxbc_to_spirv(
                            &container,
                            "fuzz",
                            WaveTarget::Wave32,
                            None,
                        );
                    }
                }
                1 => {
                    let words = (rng.next_usize(24)) + 2;
                    let mut shex = Vec::with_capacity(words * 4);
                    let stage_raw = (rng.next_u32() % 16) << 16;
                    shex.extend_from_slice(&(stage_raw | 0x50).to_le_bytes());
                    shex.extend_from_slice(&(words as u32).to_le_bytes());
                    for _ in 2..words {
                        shex.extend_from_slice(&rng.next_u32().to_le_bytes());
                    }
                    let _ = parse_sm5_program(&shex);
                }
                2 => {
                    let len = rng.next_usize(128);
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        *b = rng.next_u32() as u8;
                    }
                    let _ = parse_rdef_payload(&buf);
                    let _ = parse_dxbc_signature_payload(&buf, [24, 28, 32][case % 3]);
                }
                3 => {
                    let len = rng.next_usize(128);
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        *b = rng.next_u32() as u8;
                    }
                    let _ = parse_rdat_subobjects_payload(&buf);
                    let _ = parse_rts0_payload(&buf);
                }
                _ => {
                    let len = rng.next_usize(128);
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        *b = rng.next_u32() as u8;
                    }
                    let _ = parse_psv0_payload(&buf);
                }
            }
        }
    });
}

#[test]
fn fuzz_rdna2_decoder_and_lifter_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry914-rdna2-fuzz", || {
        let mut rng = XorShift64(0xE914_5244_4E41_0003);
        let bindings = vec![BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "buf0".to_owned(),
        }];

        for case in 0..1_000usize {
            let word_count = (rng.next_usize(32)) + 1;
            let mut words = Vec::with_capacity(word_count + 1);
            if (case & 1) == 0 {
                // Pure random RDNA2 machine words.
                for _ in 0..word_count {
                    words.push(rng.next_u32());
                }
            } else {
                // Structured random control-flow + ALU + memory ops with backward/forward branches.
                let mut enc = Rdna2Encoder::new();
                let ops = (rng.next_usize(12)) + 1;
                for _ in 0..ops {
                    match rng.next_usize(9) {
                        0 => enc.s_mov_b32(
                            (rng.next_u32() % 16) as u8,
                            Rdna2Operand::InlineInt((rng.next_u32() % 16) as i32),
                        ),
                        1 => enc.s_add_u32(
                            (rng.next_u32() % 16) as u8,
                            Rdna2Operand::Sgpr(0),
                            Rdna2Operand::InlineInt(1),
                        ),
                        2 => enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(8)),
                        3 => {
                            let rel = ((rng.next_u32() % 9) as i16) - 4;
                            let _ = enc.s_cbranch_scc1(rel);
                        }
                        4 => {
                            let rel = ((rng.next_u32() % 9) as i16) - 4;
                            let _ = enc.s_branch(rel);
                        }
                        5 => enc.v_add_f32((rng.next_u32() % 8) as u8, Rdna2Operand::Vgpr(0), 1),
                        6 => enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(0), 1),
                        7 => enc.buffer_store_dword(0, 0, 0, 0),
                        _ => enc.s_endpgm(),
                    }
                }
                enc.s_endpgm();
                words = enc.finish();
            }

            if let Ok(insns) = Rdna2Decoder::decode(&words) {
                if let Ok(mut module) = lift_rdna2_to_ir(
                    "fuzz_rdna2",
                    ShaderStage::Compute,
                    [64, 1, 1],
                    bindings.clone(),
                    &insns,
                ) {
                    let _ = lower_wave64_to_wave32(
                        &mut module,
                        if (case & 2) == 0 {
                            WaveTarget::Wave32
                        } else {
                            WaveTarget::Wave64
                        },
                    );
                    let _ = lower_bvh_to_ray_query(&mut module, None);
                    let _ = structurize_cfg(&mut module);
                    let _ = emit_spirv(&module);
                }
            }
        }
    });
}
