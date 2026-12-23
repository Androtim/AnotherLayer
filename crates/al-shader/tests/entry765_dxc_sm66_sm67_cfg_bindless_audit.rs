use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes verified structurally on both raw and post-opt modules.
const OP_EXTENSION: u16 = 10;
const OP_CAPABILITY: u16 = 17;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LOOP_MERGE: u16 = 246;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;

// SPIR-V capabilities.
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_NV: u32 = 5288;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;

// SPIR-V decorations.
const DECO_NON_UNIFORM: u32 = 5300;
const DECO_PER_VERTEX_KHR: u32 = 5285;

// SPIR-V execution modes.
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_NV: u32 = 5289;
const EXEC_MODE_SUBGROUP_SIZE: u32 = 35;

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

fn has_op(insts: &[(u16, Vec<u32>)], target: u16) -> bool {
    insts.iter().any(|(op, _)| *op == target)
}

fn has_deco(insts: &[(u16, Vec<u32>)], deco: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(deco))
}

fn has_exec_mode(insts: &[(u16, Vec<u32>)], mode: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops.get(1).copied() == Some(mode))
}

fn has_extension(insts: &[(u16, Vec<u32>)], expected: &str) -> bool {
    insts.iter().any(|(op, ops)| {
        if *op != OP_EXTENSION {
            return false;
        }
        let mut bytes = Vec::with_capacity(ops.len() * 4);
        for &w in ops {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        std::str::from_utf8(&bytes[..nul]).ok() == Some(expected)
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry765_val");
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

fn lower_and_audit(name: &str, bytes: &[u8], expected_stage: ShaderStage) -> (Vec<u32>, Vec<u32>) {
    let parsed = parse_dxbc_container(bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
    let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
    assert_eq!(lowered.stage, expected_stage, "{name}: stage mismatch");
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: raw validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "raw", &lowered.spirv.words);

    let (opt_words, stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
    assert!(
        stats.insts_before > 0,
        "{name}: spv_opt failed to parse module (silently skipped)"
    );
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{name}: post-opt validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "opt", &opt_words);
    (lowered.spirv.words, opt_words)
}

#[test]
fn real_dxc_cs66_bindless_mixed_audit() {
    let bytes = include_bytes!("fixtures/entry765/cs_6_6_bindless_mixed.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_bindless_mixed", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: expected RuntimeDescriptorArray capability"
        );
        assert!(
            has_deco(&insts, DECO_NON_UNIFORM),
            "{tag}: expected NonUniform decoration for NonUniformResourceIndex"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: expected OpImageSampleExplicitLod for bindless SampleLevel"
        );
    }
}

#[test]
fn real_dxc_ps66_bindless_mixed_audit() {
    let bytes = include_bytes!("fixtures/entry765/ps_6_6_bindless_mixed.dxil");
    let (raw, opt) = lower_and_audit("ps_6_6_bindless_mixed", bytes, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: expected RuntimeDescriptorArray capability"
        );
        assert!(
            has_deco(&insts, DECO_NON_UNIFORM),
            "{tag}: expected NonUniform decoration for NonUniformResourceIndex"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: expected OpImageSampleImplicitLod for bindless ps Sample"
        );
    }
}

#[test]
fn real_dxc_cs66_compute_derivs_audit() {
    let bytes = include_bytes!("fixtures/entry765/cs_6_6_compute_derivs.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_compute_derivs", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_NV),
            "{tag}: expected ComputeDerivativeGroupQuadsNV capability"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_DERIVATIVE_GROUP_QUADS_NV),
            "{tag}: expected DerivativeGroupQuadsNV execution mode"
        );
        assert!(
            has_op(&insts, OP_DPDX)
                || has_op(&insts, OP_DPDX_FINE)
                || has_op(&insts, OP_DPDX_COARSE),
            "{tag}: expected derivative X opcode in compute shader"
        );
        assert!(
            has_op(&insts, OP_DPDY)
                || has_op(&insts, OP_DPDY_FINE)
                || has_op(&insts, OP_DPDY_COARSE),
            "{tag}: expected derivative Y opcode in compute shader"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: expected OpImageSampleImplicitLod for compute Sample/SampleBias"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_LOD),
            "{tag}: expected OpImageQueryLod for CalculateLevelOfDetail"
        );
        let _ = has_op(&insts, OP_FWIDTH);
        let _ = has_exec_mode(&insts, EXEC_MODE_SUBGROUP_SIZE);
    }
}

#[test]
fn real_dxc_ps66_bary_helper_audit() {
    let bytes = include_bytes!("fixtures/entry765/ps_6_6_bary_helper.dxil");
    let (raw, opt) = lower_and_audit("ps_6_6_bary_helper", bytes, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_FRAGMENT_BARYCENTRIC_KHR),
            "{tag}: expected FragmentBarycentricKHR capability"
        );
        assert!(
            has_extension(&insts, "SPV_KHR_fragment_shader_barycentric"),
            "{tag}: expected SPV_KHR_fragment_shader_barycentric extension"
        );
        assert!(
            has_deco(&insts, DECO_PER_VERTEX_KHR),
            "{tag}: expected PerVertexKHR decoration for GetAttributeAtVertex"
        );
        assert!(
            has_cap(&insts, CAP_DEMOTE_TO_HELPER_INVOCATION),
            "{tag}: expected DemoteToHelperInvocation capability"
        );
        assert!(
            has_op(&insts, OP_IS_HELPER_INVOCATION_EXT),
            "{tag}: expected OpIsHelperInvocationEXT for IsHelperLane"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT)
                && has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: expected WaveActiveCountBits lowering"
        );
    }
}

#[test]
fn real_dxc_cs67_quad_wave_rawbuf_audit() {
    let bytes = include_bytes!("fixtures/entry765/cs_6_7_quad_wave_rawbuf.dxil");
    let (raw, opt) = lower_and_audit("cs_6_7_quad_wave_rawbuf", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM)
                && has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT)
                && has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: expected GroupNonUniform + Ballot + Quad capabilities"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP)
                || has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST),
            "{tag}: expected quad opcodes for QuadAny/QuadAll"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD)
                && has_op(&insts, OP_ATOMIC_U_MAX)
                && has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: expected image atomic opcodes for RWTexture2DArray & RWTexture3D"
        );
    }
}

#[test]
fn real_dxc_ps67_samplecmplevel_quad_audit() {
    let bytes = include_bytes!("fixtures/entry765/ps_6_7_samplecmplevel_quad.dxil");
    let (raw, opt) = lower_and_audit("ps_6_7_samplecmplevel_quad", bytes, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: expected OpImageSampleDrefExplicitLod for SM6.7 SampleCmpLevel"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: expected GroupNonUniformQuad capability"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD),
            "{tag}: expected OpAtomicIAdd for RWTexture2DArray atomic"
        );
    }
}

#[test]
fn real_dxc_cs66_cfg_complex_o3_and_od_audit() {
    for (name, bytes) in [
        (
            "cs_6_6_cfg_complex_o3",
            include_bytes!("fixtures/entry765/cs_6_6_cfg_complex_o3.dxil").as_slice(),
        ),
        (
            "cs_6_6_cfg_complex_od",
            include_bytes!("fixtures/entry765/cs_6_6_cfg_complex_od.dxil").as_slice(),
        ),
    ] {
        let (raw, opt) = lower_and_audit(name, bytes, ShaderStage::Compute);
        for (tag, words) in [("raw", &raw), ("opt", &opt)] {
            let insts = decode_spv_insts(words);
            assert!(
                has_op(&insts, OP_SELECTION_MERGE) && has_op(&insts, OP_LOOP_MERGE),
                "{name} ({tag}): expected structured selection and loop merges"
            );
            let _ = has_op(&insts, OP_SWITCH);
        }
    }
}

#[test]
fn real_dxc_ps66_cfg_discard_o3_and_od_audit() {
    for (name, bytes) in [
        (
            "ps_6_6_cfg_discard_o3",
            include_bytes!("fixtures/entry765/ps_6_6_cfg_discard_o3.dxil").as_slice(),
        ),
        (
            "ps_6_6_cfg_discard_od",
            include_bytes!("fixtures/entry765/ps_6_6_cfg_discard_od.dxil").as_slice(),
        ),
    ] {
        let (raw, opt) = lower_and_audit(name, bytes, ShaderStage::Fragment);
        for (tag, words) in [("raw", &raw), ("opt", &opt)] {
            let insts = decode_spv_insts(words);
            assert!(
                has_op(&insts, OP_SELECTION_MERGE),
                "{name} ({tag}): expected structured selection merge"
            );
            assert!(
                has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION) || has_op(&insts, OP_KILL),
                "{name} ({tag}): expected discard/demote opcode"
            );
            assert!(
                has_op(&insts, OP_IS_HELPER_INVOCATION_EXT),
                "{name} ({tag}): expected OpIsHelperInvocationEXT"
            );
        }
    }
}
