//! Entry #938: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-shader` `spv_opt` optimizer and `spirv` validator/parser on malformed,
//! truncated, oversized, cyclic, self-referential, and deeply nested SPIR-V
//! word streams.

use al_shader::spirv::{
    shift_spirv_bindings, transform_spirv_bindings, validate_spirv, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};
use al_shader::spv_opt::{optimize_spirv, optimize_spirv_with_stats};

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

fn push_inst(words: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    words.push((wc << 16) | u32::from(op));
    words.extend_from_slice(ops);
}

fn header(bound: u32) -> Vec<u32> {
    vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0]
}

#[test]
fn spirv_validator_malformed_cyclic_and_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry938-spirv-val-fuzz-1000", || {
        // 1. Truncated, bad magic, bad version, bad bound, nonzero schema, zero/overflow word count.
        for bad in [
            vec![],
            vec![SPIRV_MAGIC],
            vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 10, 0],
            vec![0xDEAD_BEEF, SPIRV_VERSION_1_5, 0, 10, 0, (2 << 16) | 17, 1],
            vec![SPIRV_MAGIC, 0x0000_0000, 0, 10, 0, (2 << 16) | 17, 1],
            vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 0, 0, (2 << 16) | 17, 1],
            vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 1, 0, (2 << 16) | 17, 1],
            vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 10, 1, (2 << 16) | 17, 1],
            vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 10, 0, 17], // wc = 0
            vec![
                SPIRV_MAGIC,
                SPIRV_VERSION_1_5,
                0,
                10,
                0,
                (0xFFFF << 16) | 17,
                1,
            ], // wc > len
        ] {
            assert!(validate_spirv(&bad).is_err());
            let mut copy = bad.clone();
            transform_spirv_bindings(&mut copy, |b| b.wrapping_add(1));
            shift_spirv_bindings(&mut copy, 3);
        }

        // 2. Self-referential / cyclic types and cyclic OpFunctionCall graph.
        {
            let mut spv = header(32);
            push_inst(&mut spv, 17, &[1]); // OpCapability Shader
            push_inst(&mut spv, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
            push_inst(&mut spv, 15, &[5, 10, 0x6E69_616D, 0]); // OpEntryPoint GLCompute %10 "main"
            push_inst(&mut spv, 16, &[10, 17, 1, 1, 1]); // LocalSize 1 1 1
            push_inst(&mut spv, 19, &[1]); // OpTypeVoid %1
            push_inst(&mut spv, 33, &[2, 1]); // OpTypeFunction %2 %1
            push_inst(&mut spv, 30, &[3, 3]); // Cyclic OpTypeStruct %3 containing %3
            push_inst(&mut spv, 32, &[4, 7, 4]); // Cyclic OpTypePointer %4 -> %4
            push_inst(&mut spv, 23, &[5, 5, u32::MAX]); // Oversized self-ref OpTypeVector
            push_inst(&mut spv, 54, &[1, 10, 0, 2]); // OpFunction %10
            push_inst(&mut spv, 248, &[11]); // OpLabel %11
            push_inst(&mut spv, 57, &[1, 12, 10]); // Recursive self OpFunctionCall %10
            push_inst(&mut spv, 249, &[11]); // Self-loop OpBranch %11
            push_inst(&mut spv, 56, &[]); // OpFunctionEnd
            assert!(validate_spirv(&spv).is_err());
        }

        // 3. Deeply chained 128-block CFG on 1 MiB stack must not stack-overflow.
        {
            let mut spv = header(512);
            push_inst(&mut spv, 17, &[1]);
            push_inst(&mut spv, 14, &[0, 1]);
            push_inst(&mut spv, 15, &[5, 10, 0x6E69_616D, 0]);
            push_inst(&mut spv, 16, &[10, 17, 1, 1, 1]);
            push_inst(&mut spv, 19, &[1]);
            push_inst(&mut spv, 33, &[2, 1]);
            push_inst(&mut spv, 54, &[1, 10, 0, 2]);
            for i in 0..128u32 {
                let lbl = 100 + i;
                push_inst(&mut spv, 248, &[lbl]);
                if i + 1 < 128 {
                    push_inst(&mut spv, 249, &[lbl + 1]);
                } else {
                    push_inst(&mut spv, 253, &[]);
                }
            }
            push_inst(&mut spv, 56, &[]);
            assert!(validate_spirv(&spv).is_ok());
        }

        // 4. 1,000-case deterministic fuzzer over validate_spirv & binding transforms.
        let mut rng = XorShift64(0xE938_5B1D_AAAA_1111);
        let interesting_ops: &[u16] = &[
            1, 5, 10, 11, 12, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 28, 30, 32, 33, 41, 42, 43,
            44, 46, 54, 55, 56, 57, 59, 61, 62, 65, 71, 72, 79, 80, 81, 82, 83, 124, 128, 129, 135,
            169, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 333, 339, 349, 4445, 4473,
            4477, 5294, 5295, 0xFF01, 0xFF02,
        ];
        let mut words = Vec::with_capacity(256);
        for case in 0..1000usize {
            words.clear();
            let bound = match case % 5 {
                0 => 0,
                1 => 1,
                2 => 32,
                3 => 256,
                _ => u32::MAX,
            };
            words.extend_from_slice(&[
                if case % 11 == 0 {
                    rng.next_u32()
                } else {
                    SPIRV_MAGIC
                },
                SPIRV_VERSION_1_5,
                0,
                bound,
                if case % 17 == 0 { 1 } else { 0 },
            ]);
            let inst_count = 1 + rng.next_usize(48);
            for _ in 0..inst_count {
                let op = if rng.next_usize(5) == 0 {
                    (rng.next_u32() & 0xFFFF) as u16
                } else {
                    interesting_ops[rng.next_usize(interesting_ops.len())]
                };
                let n_ops = rng.next_usize(10);
                let wc = if rng.next_usize(29) == 0 {
                    rng.next_usize(256)
                } else {
                    n_ops + 1
                };
                words.push(((wc as u32) << 16) | u32::from(op));
                for _ in 0..n_ops {
                    let v = match rng.next_usize(5) {
                        0 => rng.next_u32() % 24,
                        1 => 0,
                        2 => u32::MAX,
                        3 => 0x8000_0000,
                        _ => rng.next_u32(),
                    };
                    words.push(v);
                }
            }
            let _ = validate_spirv(&words);
            transform_spirv_bindings(&mut words, |b| b.wrapping_add(1));
            shift_spirv_bindings(&mut words, 2);
        }
    });
}

#[test]
fn spv_opt_malformed_internal_opcodes_cyclic_and_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry938-spvopt-fuzz-1000", || {
        // 1. Regression: injected synthetic internal opcodes (0xFF01 / 0xFF02) with huge
        //    slot indices must be rejected cleanly by SpvModule::parse without panicking.
        {
            let mut spv = header(32);
            push_inst(&mut spv, 17, &[1]); // OpCapability Shader
            push_inst(&mut spv, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
            push_inst(&mut spv, 15, &[5, 10, 0x6E69_616D, 0]);
            push_inst(&mut spv, 16, &[10, 17, 1, 1, 1]);
            push_inst(&mut spv, 19, &[1]); // void
            push_inst(&mut spv, 33, &[2, 1]); // fn void()
            push_inst(&mut spv, 22, &[3, 32]); // f32
            push_inst(&mut spv, 32, &[4, 7, 3]); // ptr Function f32
            push_inst(&mut spv, 54, &[1, 10, 0, 2]);
            push_inst(&mut spv, 248, &[11]); // entry label
            push_inst(&mut spv, 59, &[4, 12, 7]); // promotable OpVariable
            push_inst(&mut spv, 0xFF01, &[3, 13, 999_999]); // hostile OP_INTERNAL_SLOT_LOAD
            push_inst(&mut spv, 0xFF02, &[999_999, 13]); // hostile OP_INTERNAL_SLOT_STORE
            push_inst(&mut spv, 253, &[]);
            push_inst(&mut spv, 56, &[]);
            let out = optimize_spirv(spv.clone()).expect("fallback ok");
            assert_eq!(out, spv);
        }

        // 2. Regression: malformed OpTypeVector with component count = u32::MAX + OpVectorShuffle
        //    must not overflow or panic.
        {
            let mut spv = header(32);
            push_inst(&mut spv, 17, &[1]);
            push_inst(&mut spv, 14, &[0, 1]);
            push_inst(&mut spv, 19, &[1]);
            push_inst(&mut spv, 33, &[2, 1]);
            push_inst(&mut spv, 22, &[3, 32]);
            push_inst(&mut spv, 23, &[4, 3, u32::MAX]); // hostile huge vector count
            push_inst(&mut spv, 1, &[4, 5]); // OpUndef %4 %5
            push_inst(&mut spv, 54, &[1, 10, 0, 2]);
            push_inst(&mut spv, 248, &[11]);
            push_inst(&mut spv, 79, &[4, 12, 5, 5, 0, 1, u32::MAX, u32::MAX - 1]);
            push_inst(&mut spv, 253, &[]);
            push_inst(&mut spv, 56, &[]);
            let _ = optimize_spirv_with_stats(spv).expect("no panic");
        }

        // 3. Cyclic OpPhi, cyclic OpCopyObject, i32::MIN / -1, shift >= 32, and self-loop CFG.
        {
            let mut spv = header(64);
            push_inst(&mut spv, 17, &[1]);
            push_inst(&mut spv, 14, &[0, 1]);
            push_inst(&mut spv, 19, &[1]);
            push_inst(&mut spv, 33, &[2, 1]);
            push_inst(&mut spv, 21, &[3, 32, 1]); // i32
            push_inst(&mut spv, 43, &[3, 4, 0x8000_0000]); // i32::MIN
            push_inst(&mut spv, 43, &[3, 5, 0xFFFF_FFFF]); // -1
            push_inst(&mut spv, 43, &[3, 6, 0]); // 0
            push_inst(&mut spv, 43, &[3, 7, 40]); // shift >= 32
            push_inst(&mut spv, 54, &[1, 10, 0, 2]);
            push_inst(&mut spv, 248, &[11]);
            push_inst(&mut spv, 249, &[12]);
            push_inst(&mut spv, 248, &[12]);
            push_inst(&mut spv, 245, &[3, 13, 4, 11, 13, 12]); // cyclic OpPhi
            push_inst(&mut spv, 83, &[3, 14, 15]); // mutually cyclic OpCopyObject
            push_inst(&mut spv, 83, &[3, 15, 14]);
            push_inst(&mut spv, 135, &[3, 16, 4, 5]); // OpSDiv i32::MIN / -1
            push_inst(&mut spv, 138, &[3, 17, 4, 5]); // OpSRem i32::MIN % -1
            push_inst(&mut spv, 134, &[3, 18, 4, 6]); // OpUDiv / 0
            push_inst(&mut spv, 196, &[3, 19, 4, 7]); // OpShiftLeftLogical by 40
            push_inst(&mut spv, 249, &[12]); // self-loop
            push_inst(&mut spv, 56, &[]);
            let _ = optimize_spirv_with_stats(spv).expect("no panic or hang");
        }

        // 4. Deeply nested 256-block dominator chain on 1 MiB stack (verifies iterative mem2reg + GVN).
        {
            let mut spv = header(1024);
            push_inst(&mut spv, 17, &[1]);
            push_inst(&mut spv, 14, &[0, 1]);
            push_inst(&mut spv, 15, &[5, 10, 0x6E69_616D, 0]);
            push_inst(&mut spv, 16, &[10, 17, 1, 1, 1]);
            push_inst(&mut spv, 19, &[1]);
            push_inst(&mut spv, 33, &[2, 1]);
            push_inst(&mut spv, 21, &[3, 32, 0]); // u32
            push_inst(&mut spv, 32, &[4, 7, 3]); // ptr Function u32
            push_inst(&mut spv, 43, &[3, 5, 1]); // const 1
            push_inst(&mut spv, 54, &[1, 10, 0, 2]);
            for i in 0..256u32 {
                let lbl = 100 + i;
                push_inst(&mut spv, 248, &[lbl]);
                if i == 0 {
                    push_inst(&mut spv, 59, &[4, 20, 7]); // local var
                    push_inst(&mut spv, 62, &[20, 5]); // store 1
                } else {
                    let ld = 400 + i * 2;
                    let add = 400 + i * 2 + 1;
                    push_inst(&mut spv, 61, &[3, ld, 20]);
                    push_inst(&mut spv, 128, &[3, add, ld, 5]);
                    push_inst(&mut spv, 62, &[20, add]);
                }
                if i + 1 < 256 {
                    push_inst(&mut spv, 249, &[lbl + 1]);
                } else {
                    push_inst(&mut spv, 253, &[]);
                }
            }
            push_inst(&mut spv, 56, &[]);
            let (opt, _) =
                optimize_spirv_with_stats(spv).expect("deep chain optimized on 1 MiB stack");
            assert!(validate_spirv(&opt).is_ok());
        }

        // 5. 1,000-case deterministic structured + chaotic fuzzer over optimize_spirv_with_stats.
        let mut rng = XorShift64(0xE938_0B70_DEAD_C0DE);
        let alu_ops: &[u16] = &[
            83, 124, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 169, 170,
            171, 194, 195, 196, 197, 198, 199, 200,
        ];
        for case in 0..1000usize {
            let mut spv = header(128);
            push_inst(&mut spv, 17, &[1]);
            push_inst(&mut spv, 14, &[0, 1]);
            push_inst(&mut spv, 19, &[1]); // void
            push_inst(&mut spv, 33, &[2, 1]); // fn
            push_inst(&mut spv, 20, &[3]); // bool
            push_inst(&mut spv, 21, &[4, 32, rng.next_u32() & 1]); // i32/u32
            push_inst(&mut spv, 22, &[5, 32]); // f32
            push_inst(
                &mut spv,
                23,
                &[
                    6,
                    5,
                    if case % 13 == 0 {
                        u32::MAX
                    } else {
                        2 + (rng.next_u32() % 3)
                    },
                ],
            );
            push_inst(&mut spv, 32, &[7, 7, 4]); // ptr Function int
            push_inst(&mut spv, 41, &[3, 8]); // true
            push_inst(&mut spv, 42, &[3, 9]); // false
            push_inst(&mut spv, 43, &[4, 10, rng.next_u32()]);
            push_inst(&mut spv, 43, &[5, 11, rng.next_u32()]);
            push_inst(&mut spv, 54, &[1, 15, 0, 2]); // OpFunction

            let n_blocks = 1 + rng.next_usize(6);
            let mut next_id = 30u32;
            for b in 0..n_blocks {
                let lbl = 20 + b as u32;
                push_inst(&mut spv, 248, &[lbl]);
                if b > 0 && rng.next_usize(2) == 0 {
                    let phi_id = next_id;
                    next_id += 1;
                    let ty = if rng.next_usize(2) == 0 { 4 } else { 5 };
                    let pred0 = 20 + rng.next_usize(n_blocks) as u32;
                    let pred1 = 20 + rng.next_usize(n_blocks) as u32;
                    let v0 = if rng.next_usize(3) == 0 {
                        phi_id
                    } else {
                        10 + (rng.next_u32() % 2)
                    };
                    let v1 = if rng.next_usize(3) == 0 {
                        phi_id
                    } else {
                        10 + (rng.next_u32() % 2)
                    };
                    push_inst(&mut spv, 245, &[ty, phi_id, v0, pred0, v1, pred1]);
                }
                if b == 0 && rng.next_usize(2) == 0 {
                    push_inst(&mut spv, 59, &[7, 29, 7]);
                }
                let n_insts = rng.next_usize(8);
                for _ in 0..n_insts {
                    let rid = next_id;
                    next_id += 1;
                    let pick = rng.next_usize(6);
                    match pick {
                        0 => push_inst(&mut spv, 61, &[4, rid, 29]), // Load
                        1 => push_inst(&mut spv, 62, &[29, 10]),     // Store
                        2 => {
                            let op = alu_ops[rng.next_usize(alu_ops.len())];
                            let ty = if rng.next_usize(2) == 0 { 4 } else { 5 };
                            let a = 10 + (rng.next_u32() % (next_id - 10).max(1));
                            let c = 10 + (rng.next_u32() % (next_id - 10).max(1));
                            if matches!(op, 83 | 124 | 126 | 127 | 200) {
                                push_inst(&mut spv, op, &[ty, rid, a]);
                            } else if op == 169 {
                                push_inst(&mut spv, op, &[ty, rid, 8 + (rng.next_u32() & 1), a, c]);
                            } else {
                                push_inst(&mut spv, op, &[ty, rid, a, c]);
                            }
                        }
                        3 => {
                            push_inst(
                                &mut spv,
                                79,
                                &[6, rid, 11, 11, rng.next_u32() % 8, rng.next_u32() % 8],
                            );
                        }
                        4 if case % 19 == 0 => {
                            push_inst(&mut spv, 0xFF01, &[4, rid, rng.next_u32()]);
                        }
                        _ => {
                            push_inst(&mut spv, 80, &[6, rid, 11, 11]);
                        }
                    }
                }
                if b + 1 == n_blocks && rng.next_usize(3) != 0 {
                    push_inst(&mut spv, 253, &[]);
                } else {
                    match rng.next_usize(3) {
                        0 => {
                            let tgt = 20 + rng.next_usize(n_blocks) as u32;
                            push_inst(&mut spv, 249, &[tgt]);
                        }
                        1 => {
                            let t1 = 20 + rng.next_usize(n_blocks) as u32;
                            let t2 = 20 + rng.next_usize(n_blocks) as u32;
                            push_inst(&mut spv, 250, &[8 + (rng.next_u32() & 1), t1, t2]);
                        }
                        _ => {
                            let def_t = 20 + rng.next_usize(n_blocks) as u32;
                            let c_t = 20 + rng.next_usize(n_blocks) as u32;
                            push_inst(&mut spv, 251, &[10, def_t, rng.next_u32() % 4, c_t]);
                        }
                    }
                }
            }
            push_inst(&mut spv, 56, &[]);
            spv[3] = next_id + 4;

            // Occasionally corrupt a random word or truncate to exercise parser hardening.
            if case % 7 == 0 && spv.len() > 6 {
                let idx = 5 + rng.next_usize(spv.len() - 5);
                spv[idx] = rng.next_u32();
            } else if case % 11 == 0 && spv.len() > 6 {
                let cut = 5 + rng.next_usize(spv.len() - 5);
                spv.truncate(cut);
            }

            let (out, _) =
                optimize_spirv_with_stats(spv).expect("optimizer must never error/panic");
            let _ = validate_spirv(&out);
        }
    });
}
