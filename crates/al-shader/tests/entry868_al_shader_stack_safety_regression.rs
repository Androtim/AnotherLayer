//! Entry #868 regression tests: debug-mode stack safety across `al-shader`.
//!
//! GitHub Actions CI (`windows-latest` and `ubuntu-latest`) overflowed the default
//! 2 MiB Rust test thread stack in `entry846_fuzz_1000_dxil_spv_opt_validator`
//! inside `al_shader::spv_opt::visit_dom`, a 1,600+ line recursive function whose
//! debug stack frame was ~14 KiB per dominator-tree level.
//!
//! These tests run on explicit tight worker thread stacks (`1 MiB`) to guarantee
//! `spv_opt` (dominator-tree GVN/peephole and mem2reg renaming) and DXIL lowering
//! remain O(1)-stack-safe on deep dominator trees and real/fuzzed DXIL workloads.

use std::collections::BTreeMap;
use std::path::PathBuf;

use al_shader::compile_dxil_library_entry_to_spirv;
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, parse_psv0_payload};
use al_shader::dxil::{extract_dxil_spirv_bindings_and_wg, extract_dxil_wave_size};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_I_ADD: u16 = 128;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;

struct MiniSpv {
    next_id: u32,
    words: Vec<u32>,
}

impl MiniSpv {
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

/// Builds a valid SPIR-V 1.5 fragment shader with `depth` chained non-constant
/// `if (in != 0)` selection diamonds, producing a dominator tree of height > `depth`
/// that exercises both `mem2reg` SSA renaming and `peephole_and_gvn_pass` GVN.
fn build_deep_dominator_chain_spv(depth: usize) -> Vec<u32> {
    let mut spv = MiniSpv::new();
    spv.push(OP_CAPABILITY, &[1]); // Shader
    let ext = spv.alloc();
    spv.push(
        OP_EXT_INST_IMPORT,
        &[
            ext,
            u32::from_le_bytes(*b"GLSL"),
            u32::from_le_bytes(*b".std"),
            u32::from_le_bytes(*b".450"),
            0,
        ],
    );
    spv.push(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

    let f_main = spv.alloc();
    let v_in = spv.alloc();
    let v_out = spv.alloc();
    spv.push(
        OP_ENTRY_POINT,
        &[4, f_main, u32::from_le_bytes(*b"main"), 0, v_in, v_out],
    );
    spv.push(OP_EXECUTION_MODE, &[f_main, 7]); // OriginUpperLeft
    spv.push(OP_DECORATE, &[v_in, 30, 0]); // Location 0
    spv.push(OP_DECORATE, &[v_in, 14]); // Flat
    spv.push(OP_DECORATE, &[v_out, 30, 0]); // Location 0

    let t_void = spv.alloc();
    let t_bool = spv.alloc();
    let t_u32 = spv.alloc();
    let t_fn_u32_ptr = spv.alloc();
    let t_in_u32_ptr = spv.alloc();
    let t_out_u32_ptr = spv.alloc();
    let t_fn = spv.alloc();

    spv.push(OP_TYPE_VOID, &[t_void]);
    spv.push(OP_TYPE_BOOL, &[t_bool]);
    spv.push(OP_TYPE_INT, &[t_u32, 32, 0]);
    spv.push(OP_TYPE_POINTER, &[t_fn_u32_ptr, SC_FUNCTION, t_u32]);
    spv.push(OP_TYPE_POINTER, &[t_in_u32_ptr, SC_INPUT, t_u32]);
    spv.push(OP_TYPE_POINTER, &[t_out_u32_ptr, SC_OUTPUT, t_u32]);
    spv.push(OP_TYPE_FUNCTION, &[t_fn, t_void]);

    let c_0 = spv.alloc();
    let c_1 = spv.alloc();
    spv.push(OP_CONSTANT, &[t_u32, c_0, 0]);
    spv.push(OP_CONSTANT, &[t_u32, c_1, 1]);

    spv.push(OP_VARIABLE, &[t_in_u32_ptr, v_in, SC_INPUT]);
    spv.push(OP_VARIABLE, &[t_out_u32_ptr, v_out, SC_OUTPUT]);

    spv.push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);

    let mut header_labels = Vec::with_capacity(depth + 1);
    let mut then_labels = Vec::with_capacity(depth);
    for _ in 0..=depth {
        header_labels.push(spv.alloc());
    }
    for _ in 0..depth {
        then_labels.push(spv.alloc());
    }

    // Entry block
    spv.push(OP_LABEL, &[header_labels[0]]);
    let v_acc = spv.alloc();
    spv.push(OP_VARIABLE, &[t_fn_u32_ptr, v_acc, SC_FUNCTION]);
    let in_val = spv.alloc();
    spv.push(OP_LOAD, &[t_u32, in_val, v_in]);
    spv.push(OP_STORE, &[v_acc, in_val]);
    let cond = spv.alloc();
    spv.push(OP_I_NOT_EQUAL, &[t_bool, cond, in_val, c_0]);

    for i in 0..depth {
        if i > 0 {
            spv.push(OP_LABEL, &[header_labels[i]]);
        }
        let merge_lbl = header_labels[i + 1];
        let then_lbl = then_labels[i];
        // Duplicate pure arithmetic to exercise GVN across deep dominator levels.
        let gvn_sum = spv.alloc();
        spv.push(OP_I_ADD, &[t_u32, gvn_sum, in_val, c_1]);
        spv.push(OP_SELECTION_MERGE, &[merge_lbl, 0]);
        spv.push(OP_BRANCH_CONDITIONAL, &[cond, then_lbl, merge_lbl]);

        spv.push(OP_LABEL, &[then_lbl]);
        let cur = spv.alloc();
        spv.push(OP_LOAD, &[t_u32, cur, v_acc]);
        let next = spv.alloc();
        spv.push(OP_I_ADD, &[t_u32, next, cur, gvn_sum]);
        spv.push(OP_STORE, &[v_acc, next]);
        spv.push(OP_BRANCH, &[merge_lbl]);
    }

    // Final merge block
    spv.push(OP_LABEL, &[header_labels[depth]]);
    let final_val = spv.alloc();
    spv.push(OP_LOAD, &[t_u32, final_val, v_acc]);
    spv.push(OP_STORE, &[v_out, final_val]);
    spv.push(OP_RETURN, &[]);
    spv.push(OP_FUNCTION_END, &[]);

    spv.finish()
}

fn load_entry846_fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("entry846")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", p.display()))
}

#[test]
fn entry868_deep_dominator_chain_spv_opt_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("entry868-deep-dom-1mib".into())
        .stack_size(1024 * 1024)
        .spawn(|| {
            // 320 chained selection diamonds = 641 blocks, dominator tree height > 320.
            // Previously recursive `visit_dom` (~14 KiB/frame in debug) would need >4.4 MiB.
            let spv = build_deep_dominator_chain_spv(320);
            validate_spirv(&spv).expect("pre-opt synthetic deep-dom SPIR-V must be valid");
            let (opt1, _stats1) =
                optimize_spirv_with_stats(spv).expect("spv_opt pass 1 on deep-dom chain");
            validate_spirv(&opt1).expect("post-opt synthetic deep-dom SPIR-V must be valid");
            let (opt2, _stats2) =
                optimize_spirv_with_stats(opt1.clone()).expect("spv_opt pass 2 on deep-dom chain");
            assert_eq!(opt1, opt2, "spv_opt must reach a bit-identical fixed point");
        })
        .expect("spawn 1 MiB worker thread");
    handle
        .join()
        .expect("deep dominator chain spv_opt must not overflow a 1 MiB stack");
}

#[test]
fn entry868_entry846_corpus_and_fuzz_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("entry868-fuzz-1mib".into())
        .stack_size(1024 * 1024)
        .spawn(|| {
            let standalone_names = [
                "ps_6_6_sparse_residency_2darray_cubearray.dxil",
                "ps_6_6_sparse_residency_tex3d_load.dxil",
                "ps_6_6_conservative_vrs_sample_eval_cov.dxil",
                "cs_6_6_wave_multiprefix_vectors.dxil",
                "ps_6_6_quad_read_across_vectors.dxil",
                "cs_6_6_wave64_multiprefix_quad_half4.dxil",
                "cs_6_6_bindless_aliased_heaps_64bit_idx.dxil",
                "ps_6_6_bindless_nonuniform_sparse_sample.dxil",
                "as_6_6_dynamic_meshlet_cull.dxil",
                "ms_6_6_dynamic_counts_packed_16_32.dxil",
                "ps_6_6_packed_mesh_vrs_shading_rate.dxil",
            ];
            let lib_bytes =
                load_entry846_fixture("lib_6_6_dxr_anyhit_proc_intersect_chit_miss.dxil");

            let mut dxil_corpus: Vec<Vec<u8>> = standalone_names
                .iter()
                .map(|n| load_entry846_fixture(n))
                .collect();
            dxil_corpus.push(lib_bytes.clone());

            let mut spv_corpus: Vec<Vec<u32>> = Vec::new();
            for name in standalone_names {
                let bytes = load_entry846_fixture(name);
                let c = parse_dxbc_container(&bytes).expect("seed parse");
                let lowered =
                    lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
                validate_spirv(&lowered.spirv.words).expect("seed validate");
                let (opt, _) =
                    optimize_spirv_with_stats(lowered.spirv.words.clone()).expect("seed opt");
                validate_spirv(&opt).expect("seed opt validate");
                spv_corpus.push(lowered.spirv.words);
            }

            let no_local: BTreeMap<u32, u32> = BTreeMap::new();
            for export in [
                "RayGenMain",
                "IntersectCapsule",
                "AnyHitCutout",
                "ClosestHitShade",
                "MissEnv",
            ] {
                let (compiled, _) = compile_dxil_library_entry_to_spirv(
                    &lib_bytes,
                    export,
                    &no_local,
                    WaveTarget::Wave64,
                    None,
                    (0x10DE, 0x2684, 560_000),
                    None,
                )
                .expect("seed dxr lower");
                validate_spirv(&compiled.spirv.words).expect("seed dxr validate");
                let (opt, _) =
                    optimize_spirv_with_stats(compiled.spirv.words.clone()).expect("seed dxr opt");
                validate_spirv(&opt).expect("seed dxr opt validate");
                spv_corpus.push(compiled.spirv.words);
            }

            // Deterministic mutation sweep on the tight 1 MiB stack.
            let mut state: u64 = 0x8680_CAFE_BABE_1337;
            let mut next_u64 = || -> u64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };

            for case_idx in 0..160usize {
                let mut buf = dxil_corpus[case_idx % dxil_corpus.len()].clone();
                let pos = (next_u64() as usize) % buf.len();
                buf[pos] ^= 1u8 << (next_u64() % 8);
                if let Ok(container) = parse_dxbc_container(&buf) {
                    if let Some(psv) = container.chunks.iter().find(|c| &c.fourcc == b"PSV0") {
                        let _ = parse_psv0_payload(&psv.payload);
                    }
                    let _ = extract_dxil_spirv_bindings_and_wg(&container);
                    let _ = extract_dxil_wave_size(&container);
                    let wave = if case_idx % 2 == 0 {
                        WaveTarget::Wave64
                    } else {
                        WaveTarget::Wave32
                    };
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz868", wave, None) {
                        let _ = validate_spirv(&lowered.spirv.words);
                        if let Ok((opt, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                            let _ = validate_spirv(&opt);
                        }
                    }
                }
            }

            for case_idx in 0..64usize {
                let mut words = spv_corpus[case_idx % spv_corpus.len()].clone();
                if words.len() > 5 {
                    let pos = 5 + ((next_u64() as usize) % (words.len() - 5));
                    words[pos] ^= 1u32 << (next_u64() % 32);
                }
                let _ = validate_spirv(&words);
                if let Ok((opt, _)) = optimize_spirv_with_stats(words) {
                    let _ = validate_spirv(&opt);
                }
            }
        })
        .expect("spawn 1 MiB worker thread");
    handle
        .join()
        .expect("entry846 corpus + fuzz must not overflow a 1 MiB stack");
}
