use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::ir::{lift_rdna2_to_ir, BindingDesc, BindingKind, ShaderStage};
use al_shader::passes::{
    demerge_stages, lower_bvh_to_ray_query, lower_wave64_to_wave32, structurize_cfg, WaveTarget,
};
use al_shader::rdna2::Rdna2Decoder;
use al_shader::spirv::{
    build_rdna2_4k_rtoff_program, build_rdna2_4k_rton_program, build_rdna2_compute_alu_program,
    build_rdna2_compute_loop_program, build_rdna2_expanded_tex_branch_program,
    build_rdna2_m6_wave_ballot_program, build_rdna2_m7_bitfield_frexp_ldexp_program,
    build_rdna2_m7_depth_gather_compute_program, build_rdna2_pkrtz_program,
    build_rdna2_rayquery_program, build_rdna2_valu_program, emit_spirv, validate_spirv,
    SPIRV_MAGIC, SPIRV_VERSION_1_5,
};
use al_shader::spv_opt::optimize_spirv_with_stats;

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

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn find_spirv_val() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SPIRV_VAL") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    #[cfg(windows)]
    {
        for known in [
            r"D:\AnotherLayer-cache\wsl-test-apps\w110_701\apps\spirv-tools\spirv-val.exe",
            r"D:\Temp\spirv-val.exe",
        ] {
            let pb = PathBuf::from(known);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    #[cfg(windows)]
    let candidates = ["spirv-val.exe", "spirv-val"];
    #[cfg(not(windows))]
    let candidates = ["spirv-val"];
    for bin in candidates {
        if let Ok(out) = Command::new(bin).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(bin));
            }
        }
    }
    None
}

fn run_spirv_val(bin: &PathBuf, name: &str, tag: &str, words: &[u32]) {
    let dir = std::env::temp_dir().join("al_shader_entry773_spv");
    let _ = std::fs::create_dir_all(&dir);
    let spv_path = dir.join(format!("{name}_{tag}.spv"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp spv");
    let env = if words.get(1).copied().unwrap_or(0) >= 0x0001_0600 {
        "vulkan1.3"
    } else {
        "vulkan1.2"
    };
    let out = Command::new(bin)
        .arg("--target-env")
        .arg(env)
        .arg(&spv_path)
        .output()
        .unwrap_or_else(|e| panic!("{name} ({tag}): failed to spawn spirv-val: {e}"));
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        panic!(
            "{name} ({tag}): spirv-val --target-env {env} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}\n(dumped at {})",
            spv_path.display()
        );
    }
}

const DXC_FIXTURES: &[(&str, &[u8])] = &[
    // entry750
    (
        "e750_cs_6_6_atomics_packed",
        include_bytes!("fixtures/entry750/cs_6_6_atomics_packed.dxil"),
    ),
    (
        "e750_cs_6_6_derivatives",
        include_bytes!("fixtures/entry750/cs_6_6_derivatives.dxil"),
    ),
    (
        "e750_ds_6_5_quad",
        include_bytes!("fixtures/entry750/ds_6_5_quad.dxil"),
    ),
    (
        "e750_ds_6_5_tri",
        include_bytes!("fixtures/entry750/ds_6_5_tri.dxil"),
    ),
    (
        "e750_gs_6_5_layered",
        include_bytes!("fixtures/entry750/gs_6_5_layered.dxil"),
    ),
    (
        "e750_gs_6_5_multistream",
        include_bytes!("fixtures/entry750/gs_6_5_multistream.dxil"),
    ),
    (
        "e750_hs_6_5_quad",
        include_bytes!("fixtures/entry750/hs_6_5_quad.dxil"),
    ),
    (
        "e750_hs_6_5_tri",
        include_bytes!("fixtures/entry750/hs_6_5_tri.dxil"),
    ),
    (
        "e750_ps_6_5_eval_depth_ge",
        include_bytes!("fixtures/entry750/ps_6_5_eval_depth_ge.dxil"),
    ),
    (
        "e750_ps_6_5_inner_cov_depth_le",
        include_bytes!("fixtures/entry750/ps_6_5_inner_cov_depth_le.dxil"),
    ),
    // entry756
    (
        "e756_cs_6_6_append_consume_counter",
        include_bytes!("fixtures/entry756/cs_6_6_append_consume_counter.dxil"),
    ),
    (
        "e756_cs_6_6_nonuniform_resources",
        include_bytes!("fixtures/entry756/cs_6_6_nonuniform_resources.dxil"),
    ),
    (
        "e756_cs_6_6_rwtex_1d_3d_dims",
        include_bytes!("fixtures/entry756/cs_6_6_rwtex_1d_3d_dims.dxil"),
    ),
    (
        "e756_cs_6_6_typed_raw_buffers",
        include_bytes!("fixtures/entry756/cs_6_6_typed_raw_buffers.dxil"),
    ),
    (
        "e756_ps_6_5_msaa_gather_cmp",
        include_bytes!("fixtures/entry756/ps_6_5_msaa_gather_cmp.dxil"),
    ),
    (
        "e756_ps_6_5_sparse_residency",
        include_bytes!("fixtures/entry756/ps_6_5_sparse_residency.dxil"),
    ),
    (
        "e756_ps_6_5_tex1d_3d_cube",
        include_bytes!("fixtures/entry756/ps_6_5_tex1d_3d_cube.dxil"),
    ),
    // entry761
    (
        "e761_cs_6_5_wave_ops",
        include_bytes!("fixtures/entry761/cs_6_5_wave_ops.dxil"),
    ),
    (
        "e761_cs_6_6_atomics_64bit",
        include_bytes!("fixtures/entry761/cs_6_6_atomics_64bit.dxil"),
    ),
    (
        "e761_cs_6_6_barriers_groupshared_atomics",
        include_bytes!("fixtures/entry761/cs_6_6_barriers_groupshared_atomics.dxil"),
    ),
    (
        "e761_cs_6_6_bitops_math_intrinsics",
        include_bytes!("fixtures/entry761/cs_6_6_bitops_math_intrinsics.dxil"),
    ),
    (
        "e761_cs_6_6_fp16_i64_wave_and_tex64_atomics",
        include_bytes!("fixtures/entry761/cs_6_6_fp16_i64_wave_and_tex64_atomics.dxil"),
    ),
    (
        "e761_cs_6_6_fp16_native16",
        include_bytes!("fixtures/entry761/cs_6_6_fp16_native16.dxil"),
    ),
    (
        "e761_cs_6_6_packed_dot8",
        include_bytes!("fixtures/entry761/cs_6_6_packed_dot8.dxil"),
    ),
    (
        "e761_ps_6_5_quad_ops",
        include_bytes!("fixtures/entry761/ps_6_5_quad_ops.dxil"),
    ),
    (
        "e761_ps_6_6_derivs_pull_interp",
        include_bytes!("fixtures/entry761/ps_6_6_derivs_pull_interp.dxil"),
    ),
    // entry765
    (
        "e765_cs_6_6_bindless_mixed",
        include_bytes!("fixtures/entry765/cs_6_6_bindless_mixed.dxil"),
    ),
    (
        "e765_cs_6_6_cfg_complex_o3",
        include_bytes!("fixtures/entry765/cs_6_6_cfg_complex_o3.dxil"),
    ),
    (
        "e765_cs_6_6_cfg_complex_od",
        include_bytes!("fixtures/entry765/cs_6_6_cfg_complex_od.dxil"),
    ),
    (
        "e765_cs_6_6_compute_derivs",
        include_bytes!("fixtures/entry765/cs_6_6_compute_derivs.dxil"),
    ),
    (
        "e765_cs_6_7_quad_wave_rawbuf",
        include_bytes!("fixtures/entry765/cs_6_7_quad_wave_rawbuf.dxil"),
    ),
    (
        "e765_ps_6_6_bary_helper",
        include_bytes!("fixtures/entry765/ps_6_6_bary_helper.dxil"),
    ),
    (
        "e765_ps_6_6_bindless_mixed",
        include_bytes!("fixtures/entry765/ps_6_6_bindless_mixed.dxil"),
    ),
    (
        "e765_ps_6_6_cfg_discard_o3",
        include_bytes!("fixtures/entry765/ps_6_6_cfg_discard_o3.dxil"),
    ),
    (
        "e765_ps_6_6_cfg_discard_od",
        include_bytes!("fixtures/entry765/ps_6_6_cfg_discard_od.dxil"),
    ),
    (
        "e765_ps_6_7_samplecmplevel_quad",
        include_bytes!("fixtures/entry765/ps_6_7_samplecmplevel_quad.dxil"),
    ),
    // entry769
    (
        "e769_as_6_6_payload_array",
        include_bytes!("fixtures/entry769/as_6_6_payload_array.dxil"),
    ),
    (
        "e769_cs_6_6_double_wave_product",
        include_bytes!("fixtures/entry769/cs_6_6_double_wave_product.dxil"),
    ),
    (
        "e769_cs_6_6_rayquery_aabb",
        include_bytes!("fixtures/entry769/cs_6_6_rayquery_aabb.dxil"),
    ),
    (
        "e769_ms_6_6_vrs_cull_prim",
        include_bytes!("fixtures/entry769/ms_6_6_vrs_cull_prim.dxil"),
    ),
    (
        "e769_ps_6_6_msaa_cov_depth_stencil",
        include_bytes!("fixtures/entry769/ps_6_6_msaa_cov_depth_stencil.dxil"),
    ),
    (
        "e769_ps_6_6_rayquery_aabb",
        include_bytes!("fixtures/entry769/ps_6_6_rayquery_aabb.dxil"),
    ),
    (
        "e769_ps_6_6_unbounded_checkaccess",
        include_bytes!("fixtures/entry769/ps_6_6_unbounded_checkaccess.dxil"),
    ),
    (
        "e769_ps_6_7_vrs_checkaccess",
        include_bytes!("fixtures/entry769/ps_6_7_vrs_checkaccess.dxil"),
    ),
    (
        "e769_vs_6_6_multiview_clip_cull",
        include_bytes!("fixtures/entry769/vs_6_6_multiview_clip_cull.dxil"),
    ),
];

fn sample_bindings() -> Vec<BindingDesc> {
    vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "u32_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 3,
            kind: BindingKind::AccelerationStructure,
            name: "tlas".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 4,
            kind: BindingKind::SampledImage2d,
            name: "tex2d".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 5,
            kind: BindingKind::Sampler,
            name: "samp".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 6,
            kind: BindingKind::UniformBuffer { vec4_count: 16 },
            name: "ubo".to_owned(),
        },
    ]
}

fn rdna2_corpus() -> Vec<Vec<u32>> {
    vec![
        build_rdna2_compute_alu_program(),
        build_rdna2_valu_program(),
        build_rdna2_pkrtz_program(),
        build_rdna2_rayquery_program(),
        build_rdna2_4k_rtoff_program(),
        build_rdna2_4k_rton_program(),
        build_rdna2_expanded_tex_branch_program(),
        build_rdna2_compute_loop_program(),
        build_rdna2_m6_wave_ballot_program(),
        build_rdna2_m7_bitfield_frexp_ldexp_program(),
        build_rdna2_m7_depth_gather_compute_program(),
    ]
}

fn mutate_words(rng: &mut SplitMix64, seed: &[u32], mode: usize) -> Vec<u32> {
    let mut words = seed.to_vec();
    match mode % 7 {
        0 => {
            // Single or multi bit flips
            let flips = 1 + rng.next_usize(4);
            for _ in 0..flips {
                if !words.is_empty() {
                    let idx = rng.next_usize(words.len());
                    let bit = rng.next_usize(32);
                    words[idx] ^= 1u32 << bit;
                }
            }
        }
        1 => {
            // Word replacement with interesting boundary values
            let interesting = [
                0u32,
                1,
                0xFFFF,
                0xFFFF_FFFF,
                0x8000_0000,
                0xBF81_0000, // s_endpgm
                0xBF82_FFFF, // s_branch -1
                0xBF84_FFFF, // s_cbranch_scc0 -1
                0xBF85_FFFF, // s_cbranch_scc1 -1
                0xBF86_FFFF, // s_cbranch_vccz -1
                0xBF87_FFFF, // s_cbranch_vccnz -1
                0xBF85_8000, // s_cbranch_scc1 i16::MIN
                0xBF85_7FFF, // s_cbranch_scc1 i16::MAX
                0xBE80_0AFF, // s_wqm_b64 s0, lit
                0xF19C_0F07, // MIMG BVH64 NSA=3
            ];
            let count = 1 + rng.next_usize(3);
            for _ in 0..count {
                if !words.is_empty() {
                    let idx = rng.next_usize(words.len());
                    words[idx] = interesting[rng.next_usize(interesting.len())];
                }
            }
        }
        2 => {
            // Random truncation
            if !words.is_empty() {
                let new_len = rng.next_usize(words.len());
                words.truncate(new_len);
            }
        }
        3 => {
            // Insert/splice random words
            let pos = rng.next_usize(words.len() + 1);
            let n = 1 + rng.next_usize(4);
            for _ in 0..n {
                words.insert(pos, rng.next_u32());
            }
        }
        4 => {
            // Delete a slice
            if words.len() > 1 {
                let start = rng.next_usize(words.len());
                let len = 1 + rng.next_usize(words.len() - start).min(4);
                words.drain(start..start + len);
            }
        }
        5 => {
            // Pure random stream
            let len = rng.next_usize(24);
            words = (0..len).map(|_| rng.next_u32()).collect();
        }
        _ => {
            // Swap two words and flip a byte
            if words.len() >= 2 {
                let a = rng.next_usize(words.len());
                let b = rng.next_usize(words.len());
                words.swap(a, b);
                let idx = rng.next_usize(words.len());
                words[idx] ^= rng.next_u32() & 0x00FF_FFFF;
            }
        }
    }
    words
}

#[test]
fn fuzz_rdna2_decode_and_lift_1000_cases() {
    let start = Instant::now();
    let corpus = rdna2_corpus();
    let bindings = sample_bindings();
    let simple_bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];
    let mut rng = SplitMix64::new(0x0773_AA01_1000_0001);
    let mut decoded_ok = 0usize;
    let mut lifted_ok = 0usize;
    let mut emitted_ok = 0usize;

    for case in 0..1000usize {
        let seed = &corpus[case % corpus.len()];
        let words = if case < corpus.len() {
            seed.clone()
        } else {
            mutate_words(&mut rng, seed, case)
        };
        let stage = if case < corpus.len() {
            ShaderStage::Compute
        } else {
            match case % 3 {
                0 => ShaderStage::Compute,
                1 => ShaderStage::Vertex,
                _ => ShaderStage::Fragment,
            }
        };
        let target = if case % 2 == 0 {
            WaveTarget::Wave32
        } else {
            WaveTarget::Wave64
        };
        let case_bindings = if case % 2 == 0 {
            simple_bindings.clone()
        } else {
            bindings.clone()
        };

        if let Ok(insns) = Rdna2Decoder::decode(&words) {
            decoded_ok += 1;
            if let Ok(ir) = lift_rdna2_to_ir(
                format!("fuzz_rdna2_{case}"),
                stage,
                [8, 8, 1],
                case_bindings,
                &insns,
            ) {
                lifted_ok += 1;
                if let Ok(mut modules) = demerge_stages(&ir) {
                    for m in &mut modules {
                        let _ = lower_wave64_to_wave32(m, target);
                        let _ = lower_bvh_to_ray_query(m, None);
                        if structurize_cfg(m).is_ok() {
                            if let Ok(spv) = emit_spirv(m) {
                                emitted_ok += 1;
                                let _ = validate_spirv(&spv.words);
                            }
                        }
                    }
                }
            }
        }
    }

    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(30),
        "RDNA2 1000-case fuzz took too long: {elapsed:?}"
    );
    eprintln!(
        "[entry773] RDNA2 1000-case fuzz: decoded_ok={decoded_ok}, lifted_ok={lifted_ok}, emitted_ok={emitted_ok}, elapsed={elapsed:?}"
    );
}

fn collect_real_spirv_corpus() -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for &(name, bytes) in DXC_FIXTURES.iter().step_by(3) {
        let parsed = parse_dxbc_container(bytes)
            .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
        let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
            .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
        out.push(lowered.spirv.words);
    }
    out
}

fn mutate_spirv_words(rng: &mut SplitMix64, seed: &[u32], mode: usize) -> Vec<u32> {
    let mut w = seed.to_vec();
    match mode % 10 {
        0 => {
            // Mutate header bound/version/reserved
            if w.len() >= 5 {
                match rng.next_usize(4) {
                    0 => w[3] = 0,
                    1 => w[3] = 1,
                    2 => w[3] = u32::MAX,
                    _ => w[1] = rng.next_u32(),
                }
            }
        }
        1 => {
            // Flip random bits in instruction stream (after header)
            if w.len() > 5 {
                let flips = 1 + rng.next_usize(3);
                for _ in 0..flips {
                    let idx = 5 + rng.next_usize(w.len() - 5);
                    let bit = rng.next_usize(32);
                    w[idx] ^= 1u32 << bit;
                }
            }
        }
        2 => {
            // Truncate at random word boundary
            let new_len = rng.next_usize(w.len().max(1));
            w.truncate(new_len);
        }
        3 => {
            // Corrupt an instruction wordcount (0, 1, 2, or huge)
            let mut idx = 5usize;
            let mut inst_starts = Vec::new();
            while idx < w.len() {
                let wc = (w[idx] >> 16) as usize;
                if wc == 0 || idx + wc > w.len() {
                    break;
                }
                inst_starts.push(idx);
                idx += wc;
            }
            if !inst_starts.is_empty() {
                let pos = inst_starts[rng.next_usize(inst_starts.len())];
                let op = w[pos] & 0xFFFF;
                let bad_wc = [0u32, 1, 2, 0xFFFF][rng.next_usize(4)];
                w[pos] = (bad_wc << 16) | op;
            }
        }
        4 => {
            // Corrupt an instruction opcode to a random/interesting SPIR-V opcode
            let mut idx = 5usize;
            let mut inst_starts = Vec::new();
            while idx < w.len() {
                let wc = (w[idx] >> 16) as usize;
                if wc == 0 || idx + wc > w.len() {
                    break;
                }
                inst_starts.push(idx);
                idx += wc;
            }
            if !inst_starts.is_empty() {
                let pos = inst_starts[rng.next_usize(inst_starts.len())];
                let wc = w[pos] & 0xFFFF_0000;
                let interesting_ops: [u32; 16] = [
                    20,   // OpTypeBool
                    44,   // OpConstantComposite
                    59,   // OpVariable
                    61,   // OpLoad
                    62,   // OpStore
                    245,  // OpPhi
                    248,  // OpLabel
                    249,  // OpBranch
                    250,  // OpBranchConditional
                    251,  // OpSwitch
                    56,   // OpFunctionEnd
                    334,  // OpGroupNonUniformAll
                    4473, // OpRayQueryInitializeKHR
                    4477, // OpRayQueryProceedKHR
                    4445, // OpTraceRayKHR
                    12,   // OpExtInst
                ];
                let op = interesting_ops[rng.next_usize(interesting_ops.len())];
                w[pos] = wc | op;
            }
        }
        5 => {
            // Delete a random instruction cleanly
            let mut idx = 5usize;
            let mut insts = Vec::new();
            while idx < w.len() {
                let wc = (w[idx] >> 16) as usize;
                if wc == 0 || idx + wc > w.len() {
                    break;
                }
                insts.push((idx, wc));
                idx += wc;
            }
            if !insts.is_empty() {
                let (pos, wc) = insts[rng.next_usize(insts.len())];
                w.drain(pos..pos + wc);
            }
        }
        6 => {
            // Inject a short/malformed instruction with valid header
            let ops_to_inject: [(u16, &[u32]); 9] = [
                (20, &[]),   // 1-word OpTypeBool
                (44, &[]),   // 1-word OpConstantComposite
                (59, &[]),   // 1-word OpVariable
                (61, &[1]),  // 2-word OpLoad
                (62, &[1]),  // 2-word OpStore
                (245, &[1]), // 2-word OpPhi
                (249, &[]),  // 1-word OpBranch
                (250, &[1]), // 2-word OpBranchConditional
                (251, &[1]), // 2-word OpSwitch
            ];
            let (op, ops) = ops_to_inject[rng.next_usize(ops_to_inject.len())];
            let mut ins = Vec::with_capacity(1 + ops.len());
            ins.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
            ins.extend_from_slice(ops);
            if w.len() > 5 {
                let pos = 5 + rng.next_usize(w.len() - 5);
                w.splice(pos..pos, ins);
            }
        }
        7 => {
            // Inject cyclic OpPhi or cyclic OpTypeStruct into a minimal valid shell
            let bound = 16u32;
            let mut m = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0];
            let push = |out: &mut Vec<u32>, op: u16, ops: &[u32]| {
                out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
                out.extend_from_slice(ops);
            };
            push(&mut m, 17, &[1]); // OpCapability Shader
            push(&mut m, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
            push(&mut m, 15, &[5, 4, 0x6E69_616D, 0, 22]); // OpEntryPoint GLCompute %4 "main" %22
            push(&mut m, 16, &[4, 17, 1, 1, 1]); // OpExecutionMode LocalSize 1 1 1
            push(&mut m, 19, &[1]); // %1 = OpTypeVoid
            push(&mut m, 33, &[2, 1]); // %2 = OpTypeFunction %1
            push(&mut m, 21, &[3, 32, 0]); // %3 = OpTypeInt 32 0
            if rng.next_usize(2) == 0 {
                // Cyclic OpTypeStruct %12 -> %12
                push(&mut m, 30, &[12, 12]);
            }
            push(&mut m, 54, &[1, 4, 0, 2]); // %4 = OpFunction
            push(&mut m, 248, &[5]); // %5 = OpLabel
            push(&mut m, 249, &[6]); // OpBranch %6
            push(&mut m, 248, &[6]); // %6 = OpLabel
                                     // Cyclic OpPhi: %10 = OpPhi %3 %11 %5 %11 %6; %11 = OpPhi %3 %10 %5 %10 %6
            push(&mut m, 245, &[3, 10, 11, 5, 11, 6]);
            push(&mut m, 245, &[3, 11, 10, 5, 10, 6]);
            push(&mut m, 249, &[6]); // OpBranch %6
            push(&mut m, 56, &[]); // OpFunctionEnd
            w = m;
        }
        8 => {
            // Pure random garbage with SPIR-V magic header
            let len = 5 + rng.next_usize(64);
            w = Vec::with_capacity(len);
            w.push(SPIRV_MAGIC);
            w.push(SPIRV_VERSION_1_5);
            w.push(0);
            w.push(rng.next_u32());
            w.push(0);
            for _ in 5..len {
                w.push(rng.next_u32());
            }
        }
        _ => {
            // Replace random operand word inside an instruction with 0 or out-of-bound ID
            if w.len() > 6 {
                let idx = 6 + rng.next_usize(w.len() - 6);
                w[idx] = [0u32, 1, 2, 0xFFFF, u32::MAX][rng.next_usize(5)];
            }
        }
    }
    w
}

#[test]
fn fuzz_spv_opt_1000_cases() {
    let start = Instant::now();
    let corpus = collect_real_spirv_corpus();
    let mut rng = SplitMix64::new(0x0773_BB02_1000_0002);
    let mut parsed_count = 0usize;
    let mut valid_in_count = 0usize;

    for case in 0..1000usize {
        let seed = &corpus[case % corpus.len()];
        let words = mutate_spirv_words(&mut rng, seed, case);
        let input_valid = validate_spirv(&words).is_ok();
        let res = optimize_spirv_with_stats(words);
        if let Ok((opt_words, stats)) = res {
            if stats.insts_before > 0 {
                parsed_count += 1;
            }
            if input_valid {
                valid_in_count += 1;
                validate_spirv(&opt_words).unwrap_or_else(|e| {
                    panic!(
                        "spv_opt fuzz case {case}: valid input became invalid after spv_opt: {e:?}"
                    )
                });
            }
        }
    }

    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(30),
        "spv_opt 1000-case fuzz took too long: {elapsed:?}"
    );
    eprintln!(
        "[entry773] spv_opt 1000-case fuzz: parsed={parsed_count}, valid_in_preserved={valid_in_count}, elapsed={elapsed:?}"
    );
}

#[test]
fn fuzz_spirv_validator_1000_cases() {
    let start = Instant::now();
    let corpus = collect_real_spirv_corpus();
    let mut rng = SplitMix64::new(0x0773_CC03_1000_0003);
    let mut accepted = 0usize;
    let mut rejected = 0usize;

    for case in 0..1000usize {
        let seed = &corpus[case % corpus.len()];
        let words = mutate_spirv_words(&mut rng, seed, case);
        match validate_spirv(&words) {
            Ok(_) => accepted += 1,
            Err(_) => rejected += 1,
        }
    }

    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(30),
        "spirv validator 1000-case fuzz took too long: {elapsed:?}"
    );
    assert!(
        rejected > 500,
        "validator should reject most mutated streams"
    );
    eprintln!(
        "[entry773] spirv validator 1000-case fuzz: accepted={accepted}, rejected={rejected}, elapsed={elapsed:?}"
    );
}

#[test]
fn dxc_fixtures_spv_opt_spirv_val_cross_check() {
    let spv_val = find_spirv_val();
    let mut validated_external = 0usize;

    for &(name, bytes) in DXC_FIXTURES {
        let parsed = parse_dxbc_container(bytes)
            .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
        let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
            .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
        validate_spirv(&lowered.spirv.words)
            .unwrap_or_else(|e| panic!("{name}: raw validate_spirv failed: {e:?}"));

        let (opt_words, stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
            .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
        assert!(
            stats.insts_before > 0,
            "{name}: spv_opt silently skipped module"
        );
        validate_spirv(&opt_words)
            .unwrap_or_else(|e| panic!("{name}: post-opt validate_spirv failed: {e:?}"));

        if let Some(ref bin) = spv_val {
            run_spirv_val(bin, name, "raw", &lowered.spirv.words);
            run_spirv_val(bin, name, "opt", &opt_words);
            validated_external += 1;
        }
    }

    eprintln!(
        "[entry773] DXC cross-check: {}/{} fixtures passed raw+opt validate_spirv (external spirv-val verified: {})",
        DXC_FIXTURES.len(),
        DXC_FIXTURES.len(),
        validated_external
    );
}

#[test]
fn regression_spv_opt_rejects_short_malformed_opcodes_without_panic() {
    let push = |out: &mut Vec<u32>, op: u16, ops: &[u32]| {
        out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        out.extend_from_slice(ops);
    };

    // Short malformed instructions that previously triggered out-of-bounds panics in visit_used_ids_mut / ModuleTables::build / successors.
    let malformed_insts: &[(u16, &[u32])] = &[
        (20, &[]),   // 1-word OpTypeBool
        (44, &[]),   // 1-word OpConstantComposite
        (59, &[]),   // 1-word OpVariable
        (61, &[1]),  // 2-word OpLoad
        (62, &[1]),  // 2-word OpStore
        (245, &[1]), // 2-word OpPhi
        (249, &[]),  // 1-word OpBranch
        (250, &[1]), // 2-word OpBranchConditional
        (251, &[1]), // 2-word OpSwitch
    ];
    for &(op, ops) in malformed_insts {
        let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 16, 0];
        push(&mut w, 17, &[1]); // OpCapability Shader
        push(&mut w, 14, &[0, 1]); // OpMemoryModel
        push(&mut w, op, ops);
        let (out, stats) = optimize_spirv_with_stats(w.clone()).expect("must not error or panic");
        assert_eq!(
            stats.insts_before, 0,
            "malformed op {op} must bail safely before optimizing"
        );
        assert_eq!(out, w);
    }

    // Header bound = 0 and bound = u32::MAX must bail cleanly without integer overflow.
    for bad_bound in [0u32, u32::MAX] {
        let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bad_bound, 0];
        push(&mut w, 17, &[1]);
        push(&mut w, 14, &[0, 1]);
        let (out, stats) = optimize_spirv_with_stats(w.clone()).expect("must not panic");
        assert_eq!(stats.insts_before, 0);
        assert_eq!(out, w);
    }

    // Duplicate OpLabel in same function must bail cleanly.
    let mut dup_lbl = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 16, 0];
    push(&mut dup_lbl, 19, &[1]); // OpTypeVoid
    push(&mut dup_lbl, 33, &[2, 1]); // OpTypeFunction
    push(&mut dup_lbl, 54, &[1, 3, 0, 2]); // OpFunction
    push(&mut dup_lbl, 248, &[4]); // OpLabel %4
    push(&mut dup_lbl, 249, &[4]); // OpBranch %4
    push(&mut dup_lbl, 248, &[4]); // duplicate OpLabel %4
    push(&mut dup_lbl, 253, &[]); // OpReturn
    push(&mut dup_lbl, 56, &[]); // OpFunctionEnd
    let (_, stats) = optimize_spirv_with_stats(dup_lbl).expect("must not panic");
    assert_eq!(stats.insts_before, 0);
}

#[test]
fn regression_spv_opt_cyclic_phi_remap_terminates_without_hang() {
    let start = Instant::now();
    let push = |out: &mut Vec<u32>, op: u16, ops: &[u32]| {
        out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        out.extend_from_slice(ops);
    };
    let mut m = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 16, 0];
    push(&mut m, 17, &[1]);
    push(&mut m, 14, &[0, 1]);
    push(&mut m, 15, &[5, 4, 0x6E69_616D, 0]);
    push(&mut m, 16, &[4, 17, 1, 1, 1]);
    push(&mut m, 19, &[1]);
    push(&mut m, 33, &[2, 1]);
    push(&mut m, 21, &[3, 32, 0]);
    push(&mut m, 54, &[1, 4, 0, 2]);
    push(&mut m, 248, &[5]);
    push(&mut m, 249, &[6]);
    push(&mut m, 248, &[6]);
    push(&mut m, 245, &[3, 10, 11, 5, 11, 6]); // %10 = OpPhi %11
    push(&mut m, 245, &[3, 11, 10, 5, 10, 6]); // %11 = OpPhi %10
    push(&mut m, 249, &[6]);
    push(&mut m, 56, &[]);

    let _ = optimize_spirv_with_stats(m).expect("cyclic OpPhi must not hang or panic");
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "cyclic OpPhi took too long"
    );
}

#[test]
fn regression_spv_opt_preserves_aligned_memory_operand_literal() {
    let push = |out: &mut Vec<u32>, op: u16, ops: &[u32]| {
        out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        out.extend_from_slice(ops);
    };
    // Build a valid module where %16 is a dead OpConstant (so ID compaction shifts IDs)
    // and OpLoad / OpStore use MemoryOperands = Aligned (0x02) with literal alignment = 16.
    let mut m = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 32, 0];
    push(&mut m, 17, &[1]); // OpCapability Shader
    push(&mut m, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
    push(&mut m, 15, &[5, 4, 0x6E69_616D, 0, 22]); // OpEntryPoint GLCompute %4 "main" %22
    push(&mut m, 16, &[4, 17, 1, 1, 1]); // OpExecutionMode LocalSize 1 1 1
    push(&mut m, 71, &[20, 2]); // OpDecorate %20 Block
    push(&mut m, 72, &[20, 0, 35, 0]); // OpMemberDecorate %20 0 Offset 0
    push(&mut m, 71, &[22, 34, 0]); // OpDecorate %22 DescriptorSet 0
    push(&mut m, 71, &[22, 33, 0]); // OpDecorate %22 Binding 0
    push(&mut m, 19, &[1]); // %1 = OpTypeVoid
    push(&mut m, 33, &[2, 1]); // %2 = OpTypeFunction %1
    push(&mut m, 21, &[3, 32, 0]); // %3 = OpTypeInt 32 0
    push(&mut m, 43, &[3, 15, 0]); // %15 = OpConstant %3 0
    push(&mut m, 43, &[3, 16, 42]); // %16 = OpConstant %3 42 (dead, will be dropped)
    push(&mut m, 30, &[20, 3]); // %20 = OpTypeStruct %3
    push(&mut m, 32, &[21, 12, 20]); // %21 = OpTypePointer StorageBuffer %20
    push(&mut m, 59, &[21, 22, 12]); // %22 = OpVariable %21 StorageBuffer
    push(&mut m, 32, &[23, 12, 3]); // %23 = OpTypePointer StorageBuffer %3
    push(&mut m, 54, &[1, 4, 0, 2]); // %4 = OpFunction
    push(&mut m, 248, &[5]); // %5 = OpLabel
    push(&mut m, 65, &[23, 24, 22, 15]); // %24 = OpAccessChain %23 %22 %15
    push(&mut m, 61, &[3, 25, 24, 0x02, 16]); // %25 = OpLoad %3 %24 Aligned 16
    push(&mut m, 62, &[24, 25, 0x02, 16]); // OpStore %24 %25 Aligned 16
    push(&mut m, 253, &[]); // OpReturn
    push(&mut m, 56, &[]); // OpFunctionEnd

    validate_spirv(&m).expect("raw aligned module valid");
    let (opt, stats) = optimize_spirv_with_stats(m).expect("opt succeeds");
    assert!(stats.insts_before > 0);
    validate_spirv(&opt).expect("opt aligned module valid");

    // Verify both OpLoad and OpStore still carry literal alignment 16 (not a compacted ID).
    let mut i = 5usize;
    let mut saw_load_align_16 = false;
    let mut saw_store_align_16 = false;
    while i < opt.len() {
        let wc = (opt[i] >> 16) as usize;
        let op = (opt[i] & 0xFFFF) as u16;
        let ops = &opt[i + 1..i + wc];
        if op == 61 && ops.len() >= 5 && ops[3] == 0x02 {
            assert_eq!(ops[4], 16, "OpLoad Aligned literal was corrupted");
            saw_load_align_16 = true;
        }
        if op == 62 && ops.len() >= 4 && ops[2] == 0x02 {
            assert_eq!(ops[3], 16, "OpStore Aligned literal was corrupted");
            saw_store_align_16 = true;
        }
        i += wc;
    }
    assert!(saw_load_align_16 && saw_store_align_16);
    if let Some(bin) = find_spirv_val() {
        run_spirv_val(&bin, "regression_aligned_literal", "opt", &opt);
    }
}

#[test]
fn regression_spirv_validator_rejects_undefined_sparse_resident_code() {
    let push = |out: &mut Vec<u32>, op: u16, ops: &[u32]| {
        out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        out.extend_from_slice(ops);
    };
    let mut m = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 16, 0];
    push(&mut m, 17, &[1]); // Shader
    push(&mut m, 17, &[41]); // SparseResidency
    push(&mut m, 14, &[0, 1]);
    push(&mut m, 15, &[5, 4, 0x6E69_616D, 0]);
    push(&mut m, 16, &[4, 17, 1, 1, 1]);
    push(&mut m, 19, &[1]); // %1 = void
    push(&mut m, 33, &[2, 1]); // %2 = fn()
    push(&mut m, 20, &[3]); // %3 = bool
    push(&mut m, 54, &[1, 4, 0, 2]);
    push(&mut m, 248, &[5]);
    push(&mut m, 316, &[3, 6, 12]); // %6 = OpImageSparseTexelsResident %3 %12 (UNDEFINED %12!)
    push(&mut m, 253, &[]);
    push(&mut m, 56, &[]);

    let err = validate_spirv(&m).expect_err("undefined resident code must be rejected");
    assert!(
        err.to_string().contains("undefined"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn regression_rdna2_lifter_trailing_cbranch_and_type_coercion() {
    use al_shader::rdna2::{Rdna2Encoder, Rdna2Operand};

    // 1. Trailing conditional branch with no fallthrough block must return Err cleanly.
    let mut enc = Rdna2Encoder::new();
    enc.s_cbranch_scc0(0);
    let insns = Rdna2Decoder::decode(&enc.finish()).expect("decode ok");
    assert!(
        lift_rdna2_to_ir(
            "trailing_cbranch",
            ShaderStage::Compute,
            [1, 1, 1],
            Vec::new(),
            &insns
        )
        .is_err(),
        "trailing conditional branch without fallthrough block must be rejected"
    );

    // 2. Extreme negative branch offset i16::MIN must return Err cleanly without wrapping.
    let mut enc2 = Rdna2Encoder::new();
    enc2.s_branch(i16::MIN);
    enc2.s_endpgm();
    let insns2 = Rdna2Decoder::decode(&enc2.finish()).expect("decode ok");
    assert!(lift_rdna2_to_ir(
        "neg_branch",
        ShaderStage::Compute,
        [1, 1, 1],
        Vec::new(),
        &insns2
    )
    .is_err());

    // 3. F32 VGPR used as buffer address index + U64 s_wqm_b64 SGPR read by V_ADD_F32 must coerce cleanly to valid SPIR-V.
    let mut enc3 = Rdna2Encoder::new();
    enc3.s_wqm_b64(Rdna2Operand::Sgpr(0), Rdna2Operand::ExecLo);
    enc3.v_mov_b32(0, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc3.v_add_f32(1, Rdna2Operand::Sgpr(0), 0);
    enc3.buffer_load_dword(2, 0, 0, 0);
    enc3.buffer_store_dword(2, 0, 4, 0);
    enc3.s_endpgm();
    let insns3 = Rdna2Decoder::decode(&enc3.finish()).expect("decode ok");
    let mut ir = lift_rdna2_to_ir(
        "coerced_addr_wqm",
        ShaderStage::Compute,
        [64, 1, 1],
        vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "in_buf".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::StorageBufferF32 { readonly: false },
                name: "out_buf".to_owned(),
            },
        ],
        &insns3,
    )
    .expect("lift ok");
    lower_wave64_to_wave32(&mut ir, WaveTarget::Wave32).expect("wave32 ok");
    structurize_cfg(&mut ir).expect("structurize ok");
    let spv = emit_spirv(&ir).expect("emit valid spirv");
    validate_spirv(&spv.words).expect("validate_spirv ok");
}

#[test]
fn regression_rdna2_lifter_unaligned_vs_fetch_and_offen_load_advance_cursor() {
    use al_shader::rdna2::Rdna2Encoder;

    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];

    // 1. Unaligned Vertex-stage buffer_load_dword (offset=2 on VertexIndex v0) hits
    //    `is_unaligned_vs_fetch` and must advance past the instruction cleanly.
    let mut enc_vs = Rdna2Encoder::new();
    enc_vs.buffer_load_dword(2, 0, 0, 2);
    enc_vs.s_endpgm();
    let insns_vs = Rdna2Decoder::decode(&enc_vs.finish()).expect("decode unaligned vs fetch");
    let mut ir_vs = lift_rdna2_to_ir(
        "unaligned_vs_fetch",
        ShaderStage::Vertex,
        [1, 1, 1],
        bindings.clone(),
        &insns_vs,
    )
    .expect("lift unaligned vs fetch");
    lower_wave64_to_wave32(&mut ir_vs, WaveTarget::Wave32).expect("wave32 ok");
    structurize_cfg(&mut ir_vs).expect("structurize ok");
    let spv_vs = emit_spirv(&ir_vs).expect("emit valid spirv");
    validate_spirv(&spv_vs.words).expect("validate_spirv ok");

    // 2. Unaligned MUBUF byte-offset load (offen=true, idxen=false, offset=2) hits
    //    `is_unaligned_offen_load` and must advance past the instruction cleanly.
    let mut enc_offen = Rdna2Encoder::new();
    enc_offen.mubuf(0x0E, 2, 0, 0, 0x80, 2, true, false);
    enc_offen.buffer_store_dword(2, 0, 4, 0);
    enc_offen.s_endpgm();
    let insns_offen = Rdna2Decoder::decode(&enc_offen.finish()).expect("decode unaligned offen");
    let mut ir_offen = lift_rdna2_to_ir(
        "unaligned_offen_load",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &insns_offen,
    )
    .expect("lift unaligned offen load");
    lower_wave64_to_wave32(&mut ir_offen, WaveTarget::Wave32).expect("wave32 ok");
    structurize_cfg(&mut ir_offen).expect("structurize ok");
    let spv_offen = emit_spirv(&ir_offen).expect("emit valid spirv");
    validate_spirv(&spv_offen.words).expect("validate_spirv ok");
}
