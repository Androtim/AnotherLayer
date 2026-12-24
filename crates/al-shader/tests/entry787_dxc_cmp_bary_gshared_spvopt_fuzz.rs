use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries};

// SPIR-V opcodes
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_DECORATE: u16 = 71;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;

// SPIR-V capabilities / execution modes / decorations / builtins
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_FRAGMENT_FULLY_COVERED_EXT: u32 = 5265;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;

const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;

const DEC_BUILTIN: u32 = 11;
const DEC_PER_VERTEX_KHR: u32 = 5285;

const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_FULLY_COVERED_EXT: u32 = 5264;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

const DIM_2D: u32 = 1;
const DIM_CUBE: u32 = 3;

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn has_cap(insts: &[(u16, Vec<u32>)], cap: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first().copied() == Some(cap))
}

fn count_op(insts: &[(u16, Vec<u32>)], target: u16) -> usize {
    insts.iter().filter(|(op, _)| *op == target).count()
}

fn has_op(insts: &[(u16, Vec<u32>)], target: u16) -> bool {
    count_op(insts, target) > 0
}

fn has_exec_mode(insts: &[(u16, Vec<u32>)], mode: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops.get(1).copied() == Some(mode))
}

fn has_local_size(insts: &[(u16, Vec<u32>)], x: u32, y: u32, z: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(EXEC_MODE_LOCAL_SIZE)
            && ops.get(2).copied() == Some(x)
            && ops.get(3).copied() == Some(y)
            && ops.get(4).copied() == Some(z)
    })
}

fn has_image_type(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
    })
}

fn has_dec(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn has_dec_val(insts: &[(u16, Vec<u32>)], dec: u32, val: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(dec) && ops.get(2).copied() == Some(val)
    })
}

fn find_spirv_val() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SPIRV_VAL_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    #[cfg(windows)]
    {
        let known = r"D:\AnotherLayer-cache\wsl-test-apps\w110_701\apps\spirv-tools\spirv-val.exe";
        let pb = PathBuf::from(known);
        if pb.is_file() {
            return Some(pb);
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

fn run_external_spirv_val(name: &str, tag: &str, words: &[u32]) {
    let Some(val_bin) = find_spirv_val() else {
        return;
    };
    let tmp_dir = std::env::temp_dir().join("al_shader_entry787_val");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let spv_path = tmp_dir.join(format!("{name}_{tag}.spv"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp spv");

    for env in ["vulkan1.3", "spv1.6"] {
        let out = Command::new(&val_bin)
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
}

fn lower_and_validate(name: &str, bytes: &[u8], expected_stage: ShaderStage) -> Vec<u32> {
    let parsed = parse_dxbc_container(bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
    let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
    assert_eq!(lowered.stage, expected_stage, "{name}: stage mismatch");
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(raw) failed: {e:?}"));
    run_external_spirv_val(name, "raw", &lowered.spirv.words);

    let (opt_words, _stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(opt) failed: {e:?}"));
    run_external_spirv_val(name, "opt", &opt_words);
    opt_words
}

#[test]
fn entry787_dxc_shadow_comparison_sampling() {
    let spv_2d = lower_and_validate(
        "ps_6_6_shadow_cmp_2d_array",
        include_bytes!("fixtures/entry787/ps_6_6_shadow_cmp_2d_array.dxil"),
        ShaderStage::Fragment,
    );
    let insts_2d = decode_spv_insts(&spv_2d);
    assert!(has_image_type(&insts_2d, DIM_2D, 0), "missing 2D image");
    assert!(
        has_image_type(&insts_2d, DIM_2D, 1),
        "missing 2DArray image"
    );
    assert!(
        has_op(&insts_2d, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
        "missing OpImageSampleDrefImplicitLod"
    );
    assert!(
        has_op(&insts_2d, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
        "missing OpImageSampleDrefExplicitLod"
    );
    assert!(
        has_op(&insts_2d, OP_IMAGE_DREF_GATHER),
        "missing OpImageDrefGather"
    );

    let spv_cube = lower_and_validate(
        "ps_6_6_shadow_cmp_cube_array",
        include_bytes!("fixtures/entry787/ps_6_6_shadow_cmp_cube_array.dxil"),
        ShaderStage::Fragment,
    );
    let insts_cube = decode_spv_insts(&spv_cube);
    assert!(
        has_image_type(&insts_cube, DIM_CUBE, 0),
        "missing Cube image"
    );
    assert!(
        has_image_type(&insts_cube, DIM_CUBE, 1),
        "missing CubeArray image"
    );
    assert!(has_op(&insts_cube, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD));
    assert!(has_op(&insts_cube, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_op(&insts_cube, OP_IMAGE_DREF_GATHER));

    let spv_cs = lower_and_validate(
        "cs_6_6_shadow_cmp_compute",
        include_bytes!("fixtures/entry787/cs_6_6_shadow_cmp_compute.dxil"),
        ShaderStage::Compute,
    );
    let insts_cs = decode_spv_insts(&spv_cs);
    assert!(has_local_size(&insts_cs, 8, 8, 1));
    assert!(has_image_type(&insts_cs, DIM_2D, 0));
    assert!(has_image_type(&insts_cs, DIM_2D, 1));
    assert!(has_image_type(&insts_cs, DIM_CUBE, 0));
    assert!(has_image_type(&insts_cs, DIM_CUBE, 1));
    assert!(has_op(&insts_cs, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_op(&insts_cs, OP_IMAGE_DREF_GATHER));
}

#[test]
fn entry787_dxc_groupshared_struct_atomics_and_barriers() {
    let spv_u = lower_and_validate(
        "cs_6_6_gshared_struct_atomics_uint",
        include_bytes!("fixtures/entry787/cs_6_6_gshared_struct_atomics_uint.dxil"),
        ShaderStage::Compute,
    );
    let insts_u = decode_spv_insts(&spv_u);
    assert!(has_local_size(&insts_u, 64, 1, 1));
    assert!(has_op(&insts_u, OP_ATOMIC_I_ADD), "missing OpAtomicIAdd");
    assert!(has_op(&insts_u, OP_ATOMIC_U_MIN), "missing OpAtomicUMin");
    assert!(has_op(&insts_u, OP_ATOMIC_U_MAX), "missing OpAtomicUMax");
    assert!(has_op(&insts_u, OP_ATOMIC_AND), "missing OpAtomicAnd");
    assert!(has_op(&insts_u, OP_ATOMIC_OR), "missing OpAtomicOr");
    assert!(has_op(&insts_u, OP_ATOMIC_XOR), "missing OpAtomicXor");
    assert!(
        has_op(&insts_u, OP_ATOMIC_EXCHANGE),
        "missing OpAtomicExchange"
    );
    assert!(
        has_op(&insts_u, OP_ATOMIC_COMPARE_EXCHANGE),
        "missing OpAtomicCompareExchange"
    );
    assert!(
        count_op(&insts_u, OP_CONTROL_BARRIER) >= 3,
        "expected >=3 control barriers"
    );

    let spv_i = lower_and_validate(
        "cs_6_6_gshared_atomics_int",
        include_bytes!("fixtures/entry787/cs_6_6_gshared_atomics_int.dxil"),
        ShaderStage::Compute,
    );
    let insts_i = decode_spv_insts(&spv_i);
    assert!(has_local_size(&insts_i, 64, 1, 1));
    assert!(has_op(&insts_i, OP_ATOMIC_I_ADD));
    assert!(has_op(&insts_i, OP_ATOMIC_S_MIN), "missing OpAtomicSMin");
    assert!(has_op(&insts_i, OP_ATOMIC_S_MAX), "missing OpAtomicSMax");
    assert!(has_op(&insts_i, OP_ATOMIC_AND));
    assert!(has_op(&insts_i, OP_ATOMIC_OR));
    assert!(has_op(&insts_i, OP_ATOMIC_XOR));
    assert!(has_op(&insts_i, OP_ATOMIC_EXCHANGE));
    assert!(has_op(&insts_i, OP_ATOMIC_COMPARE_EXCHANGE));
    assert!(has_op(&insts_i, OP_CONTROL_BARRIER));
    assert!(has_op(&insts_i, OP_MEMORY_BARRIER));
}

#[test]
fn entry787_dxc_conservative_coverage_stencil_depth_outputs() {
    let spv_ge = lower_and_validate(
        "ps_6_6_conserv_cov_stencil_depth_ge",
        include_bytes!("fixtures/entry787/ps_6_6_conserv_cov_stencil_depth_ge.dxil"),
        ShaderStage::Fragment,
    );
    let insts_ge = decode_spv_insts(&spv_ge);
    assert!(has_exec_mode(&insts_ge, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&insts_ge, EXEC_MODE_DEPTH_GREATER));
    assert!(has_exec_mode(
        &insts_ge,
        EXEC_MODE_STENCIL_REF_REPLACING_EXT
    ));
    assert!(has_cap(&insts_ge, CAP_STENCIL_EXPORT_EXT));
    assert!(has_cap(&insts_ge, CAP_FRAGMENT_FULLY_COVERED_EXT));
    assert!(has_dec_val(&insts_ge, DEC_BUILTIN, BUILTIN_FRAG_DEPTH));
    assert!(has_dec_val(&insts_ge, DEC_BUILTIN, BUILTIN_SAMPLE_MASK));
    assert!(has_dec_val(
        &insts_ge,
        DEC_BUILTIN,
        BUILTIN_FRAG_STENCIL_REF_EXT
    ));
    assert!(has_dec_val(
        &insts_ge,
        DEC_BUILTIN,
        BUILTIN_FULLY_COVERED_EXT
    ));

    let spv_le = lower_and_validate(
        "ps_6_6_depth_le_cov",
        include_bytes!("fixtures/entry787/ps_6_6_depth_le_cov.dxil"),
        ShaderStage::Fragment,
    );
    let insts_le = decode_spv_insts(&spv_le);
    assert!(has_exec_mode(&insts_le, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&insts_le, EXEC_MODE_DEPTH_LESS));
    assert!(has_dec_val(&insts_le, DEC_BUILTIN, BUILTIN_FRAG_DEPTH));
    assert!(has_dec_val(&insts_le, DEC_BUILTIN, BUILTIN_SAMPLE_MASK));
}

#[test]
fn entry787_dxc_earlydepth_barycentrics_and_pull_model() {
    let spv = lower_and_validate(
        "ps_6_6_earlydepth_bary_pull",
        include_bytes!("fixtures/entry787/ps_6_6_earlydepth_bary_pull.dxil"),
        ShaderStage::Fragment,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_exec_mode(&insts, EXEC_MODE_EARLY_FRAGMENT_TESTS));
    assert!(has_cap(&insts, CAP_FRAGMENT_BARYCENTRIC_KHR));
    assert!(has_dec_val(&insts, DEC_BUILTIN, BUILTIN_BARY_COORD_KHR));
    assert!(has_dec(&insts, DEC_PER_VERTEX_KHR));
}

#[test]
fn entry787_dxc_packed_dot_and_bitfield_ops() {
    let bytes = include_bytes!("fixtures/entry787/cs_6_6_packed_dot_bitops.dxil");
    let spv = lower_and_validate("cs_6_6_packed_dot_bitops", bytes, ShaderStage::Compute);
    let insts = decode_spv_insts(&spv);
    assert!(has_local_size(&insts, 64, 1, 1));
    assert!(has_op(&insts, OP_BIT_REVERSE), "missing OpBitReverse");
    assert!(has_op(&insts, OP_BIT_COUNT), "missing OpBitCount");

    let parsed = parse_dxbc_container(bytes).expect("parse container");
    let (stage, wg, bindings) =
        extract_dxil_spirv_bindings_and_wg(&parsed).expect("extract bindings");
    assert_eq!(stage, ShaderStage::Compute);
    assert_eq!(wg, [64, 1, 1]);
    assert!(bindings.len() >= 2);
}

#[test]
fn entry787_dxc_dxr11_multi_entry_library() {
    let bytes = include_bytes!("fixtures/entry787/lib_6_6_dxr11_multi_entry.dxil");
    let entries = inspect_dxil_library_entries(bytes).expect("inspect lib_6_6 entries");
    assert_eq!(entries.len(), 6, "expected 6 DXR entries, got {entries:?}");

    let expected = [
        ("RayGenMain", ShaderStage::RayGeneration, OP_TRACE_RAY_KHR),
        ("MissMain", ShaderStage::Miss, 0),
        (
            "ClosestHitMain",
            ShaderStage::ClosestHit,
            OP_EXECUTE_CALLABLE_KHR,
        ),
        (
            "AnyHitMain",
            ShaderStage::AnyHit,
            OP_IGNORE_INTERSECTION_KHR,
        ),
        (
            "IntersectionMain",
            ShaderStage::Intersection,
            OP_REPORT_INTERSECTION_KHR,
        ),
        ("CallableMain", ShaderStage::Callable, 0),
    ];

    let no_local = BTreeMap::new();
    for (export_name, expected_stage, required_op) in expected {
        assert!(
            entries
                .iter()
                .any(|e| e.export_name == export_name && e.stage == expected_stage),
            "missing export {export_name} ({expected_stage:?}) in {entries:?}"
        );
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("compile {export_name} failed: {e}"));
        assert_eq!(compiled.stage, expected_stage);
        validate_spirv(&compiled.spirv.words)
            .unwrap_or_else(|e| panic!("{export_name}: validate_spirv(raw) failed: {e:?}"));
        run_external_spirv_val(export_name, "raw", &compiled.spirv.words);

        let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
            .unwrap_or_else(|e| panic!("{export_name}: spv_opt failed: {e:?}"));
        validate_spirv(&opt_words)
            .unwrap_or_else(|e| panic!("{export_name}: validate_spirv(opt) failed: {e:?}"));
        run_external_spirv_val(export_name, "opt", &opt_words);

        let insts = decode_spv_insts(&opt_words);
        if required_op != 0 {
            assert!(
                has_op(&insts, required_op),
                "{export_name}: missing expected SPIR-V opcode {required_op}"
            );
        }
        if export_name == "ClosestHitMain" {
            assert!(
                has_op(&insts, OP_VECTOR_SHUFFLE),
                "ClosestHitMain missing OpVectorShuffle"
            );
        }
        if export_name == "AnyHitMain" {
            assert!(
                has_op(&insts, OP_TERMINATE_RAY_KHR),
                "AnyHitMain missing OpTerminateRayKHR"
            );
        }
    }
}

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

#[test]
fn entry787_fuzz_1000_spv_opt_and_validator() {
    // Seed corpus from real DXC-lowered SPIR-V modules across PS, CS, and DXR.
    let seed_dxils: &[(&str, &[u8])] = &[
        (
            "shadow_ps",
            include_bytes!("fixtures/entry787/ps_6_6_shadow_cmp_2d_array.dxil"),
        ),
        (
            "gshared_cs",
            include_bytes!("fixtures/entry787/cs_6_6_gshared_struct_atomics_uint.dxil"),
        ),
        (
            "packed_cs",
            include_bytes!("fixtures/entry787/cs_6_6_packed_dot_bitops.dxil"),
        ),
    ];
    let mut corpus: Vec<Vec<u32>> = Vec::new();
    for &(name, bytes) in seed_dxils {
        let parsed = parse_dxbc_container(bytes).expect("seed parse");
        let lowered =
            lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None).expect("seed lower");
        corpus.push(lowered.spirv.words);
    }

    let mut rng = XorShift64(0x0787_500F_A11C_E55D);
    let mut ok_val = 0usize;
    let mut err_val = 0usize;
    let mut opt_parsed = 0usize;
    let mut opt_fallback = 0usize;
    let mut err_opt = 0usize;

    for case in 0..1000usize {
        let mut words = match case % 6 {
            0 | 1 => {
                // Structured-framing mutation: keep header + instruction boundaries valid so
                // SpvModule::parse succeeds and hammers spv_opt CFG/dominator/SSA/DCE/GVN passes
                // with invalid IDs, cyclic branches, self-referential OpPhi, and broken operands.
                let base = &corpus[rng.next_usize(corpus.len())];
                let mut insts = decode_spv_insts(base);
                let mut hdr = base[..5].to_vec();
                let mut fn_start = None;
                let mut fn_end = None;
                for (i, (op, _)) in insts.iter().enumerate() {
                    if *op == 54 && fn_start.is_none() {
                        fn_start = Some(i);
                    } else if *op == 56 && fn_start.is_some() {
                        fn_end = Some(i);
                        break;
                    }
                }
                if let (Some(fs), Some(fe)) = (fn_start, fn_end) {
                    if fe > fs + 2 {
                        let edits = 1 + rng.next_usize(5);
                        for _ in 0..edits {
                            let idx = fs + 2 + rng.next_usize(fe - fs - 2);
                            let op = insts[idx].0;
                            match rng.next_usize(6) {
                                0 => {
                                    // Corrupt an operand ID inside the function body
                                    if !insts[idx].1.is_empty() {
                                        let oidx = rng.next_usize(insts[idx].1.len());
                                        insts[idx].1[oidx] = match rng.next_usize(4) {
                                            0 => 0,
                                            1 => 1 + rng.next_u32() % 32,
                                            2 => hdr[3].saturating_add(5),
                                            _ => u32::MAX,
                                        };
                                    }
                                }
                                1 => {
                                    // Inject a cyclic self-loop block before OpFunctionEnd
                                    let lbl = hdr[3];
                                    hdr[3] = hdr[3].saturating_add(2);
                                    let phi_id = lbl.saturating_add(1);
                                    let insert_at = insts.len().saturating_sub(1);
                                    insts.insert(insert_at, (248, vec![lbl])); // OpLabel
                                    insts.insert(
                                        insert_at + 1,
                                        (245, vec![2, phi_id, phi_id, lbl, phi_id, lbl]), // cyclic OpPhi
                                    );
                                    insts.insert(insert_at + 2, (249, vec![lbl]));
                                    // OpBranch %lbl
                                }
                                2 => {
                                    // Replace a non-label instruction with OpBranch to an earlier label
                                    if op != 248 && op != 56 {
                                        let target = 1 + rng.next_u32() % hdr[3].max(2);
                                        insts[idx] = (249, vec![target]);
                                    }
                                }
                                3 => {
                                    // Inject OpPhi with mismatched/odd operand count or duplicate labels
                                    let res = hdr[3];
                                    hdr[3] = hdr[3].saturating_add(1);
                                    let ty = 1 + rng.next_u32() % 16;
                                    let bad_ops = if rng.next_u32() & 1 == 0 {
                                        vec![ty, res, res] // odd count
                                    } else {
                                        vec![ty, res, 0, 0, res, res]
                                    };
                                    insts.insert(idx, (245, bad_ops));
                                }
                                4 => {
                                    // Inject an unreachable dead block with OpBranchConditional cycle
                                    let l1 = hdr[3];
                                    let l2 = l1.saturating_add(1);
                                    hdr[3] = hdr[3].saturating_add(2);
                                    let insert_at = insts.len().saturating_sub(1);
                                    insts.insert(insert_at, (248, vec![l1]));
                                    insts.insert(insert_at + 1, (250, vec![1, l2, l1]));
                                    insts.insert(insert_at + 2, (248, vec![l2]));
                                    insts.insert(insert_at + 3, (249, vec![l1]));
                                }
                                _ => {
                                    // Swap two instructions inside the function body
                                    let idx2 = fs + 2 + rng.next_usize(fe - fs - 2);
                                    if idx < insts.len() && idx2 < insts.len() {
                                        insts.swap(idx, idx2);
                                    }
                                }
                            }
                        }
                    }
                }
                let mut w = hdr;
                for (op, ops) in insts {
                    let wc = (ops.len() + 1) as u32;
                    w.push((wc << 16) | u32::from(op));
                    w.extend_from_slice(&ops);
                }
                w
            }
            2 | 3 => {
                // Raw byte/word corruption of a real SPIR-V module
                let base = &corpus[rng.next_usize(corpus.len())];
                let mut w = base.clone();
                let ops = 1 + rng.next_usize(8);
                for _ in 0..ops {
                    if w.is_empty() {
                        break;
                    }
                    match rng.next_usize(8) {
                        0 => {
                            let idx = rng.next_usize(w.len());
                            let bit = 1u32 << rng.next_usize(32);
                            w[idx] ^= bit;
                        }
                        1 => {
                            let new_len = rng.next_usize(w.len());
                            w.truncate(new_len);
                        }
                        2 => {
                            let h = rng.next_usize(5.min(w.len()));
                            w[h] = match rng.next_usize(4) {
                                0 => 0,
                                1 => u32::MAX,
                                2 => 0x0723_0203,
                                _ => rng.next_u32(),
                            };
                        }
                        3 => {
                            if w.len() > 10 {
                                let pos = 5 + rng.next_usize(w.len() - 5);
                                let target = 1 + rng.next_u32() % 64;
                                w.splice(pos..pos, [(2u32 << 16) | 249, target]);
                            }
                        }
                        4 => {
                            if w.len() > 8 {
                                let start = 5 + rng.next_usize(w.len() - 6);
                                let len = 1 + rng.next_usize((w.len() - start).min(12));
                                let slice = w[start..start + len].to_vec();
                                w.splice(start..start, slice);
                            }
                        }
                        5 => {
                            let idx = 5.min(w.len().saturating_sub(1))
                                + rng.next_usize(w.len().saturating_sub(5).max(1));
                            if idx < w.len() {
                                let bad_wc = if rng.next_u32() & 1 == 0 { 0 } else { 0xFFFF };
                                w[idx] = (bad_wc << 16) | (w[idx] & 0xFFFF);
                            }
                        }
                        6 => {
                            let idx = rng.next_usize(w.len());
                            w[idx] = if rng.next_u32() & 1 == 0 {
                                0
                            } else {
                                0x7FFF_FFFF
                            };
                        }
                        _ => {
                            if w.len() > 8 {
                                let start = rng.next_usize(w.len() - 2);
                                let end = (start + 1 + rng.next_usize(6)).min(w.len());
                                w.drain(start..end);
                            }
                        }
                    }
                }
                w
            }
            4 => {
                // Synthetic valid-header random SPIR-V stream with malformed CFG / opcodes
                let len = rng.next_usize(96);
                let mut w = Vec::with_capacity(len + 5);
                w.push(0x0723_0203);
                w.push(0x0001_0600);
                w.push(0);
                w.push(1 + rng.next_u32() % 256);
                w.push(0);
                for _ in 0..len {
                    let wc = 1 + (rng.next_u32() % 6);
                    let op = rng.next_u32() % 400;
                    w.push((wc << 16) | op);
                    for _ in 1..wc {
                        w.push(rng.next_u32() % 128);
                    }
                }
                w
            }
            _ => {
                // Completely raw random word stream (0..64 words)
                let len = rng.next_usize(64);
                (0..len).map(|_| rng.next_u32()).collect()
            }
        };

        // Cap size so fuzzing stays fast and bounded
        if words.len() > 8192 {
            words.truncate(8192);
        }

        match validate_spirv(&words) {
            Ok(_) => ok_val += 1,
            Err(_) => err_val += 1,
        }
        match optimize_spirv_with_stats(words) {
            Ok((opt, stats)) => {
                if stats.insts_before > 0 {
                    opt_parsed += 1;
                } else {
                    opt_fallback += 1;
                }
                let _ = validate_spirv(&opt);
            }
            Err(_) => err_opt += 1,
        }
    }

    eprintln!(
        "entry787 spv_opt+validator fuzz: 1000 cases complete (val ok={ok_val} err={err_val}, opt parsed={opt_parsed} fallback={opt_fallback} err={err_opt})"
    );
    assert!(err_val > 0, "expected malformed SPIR-V rejections");
    assert!(
        opt_parsed >= 100,
        "expected >=100 mutated SPIR-V cases to penetrate spv_opt passes (got {opt_parsed})"
    );
}
