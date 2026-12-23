use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes verified structurally on both raw and post-opt modules.
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST: u16 = 12;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_IMAGE: u16 = 25;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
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
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;

// GLSL.std.450 extended instruction opcodes.
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;
const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

// SPIR-V capabilities.
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_INT64_IMAGE_EXT: u32 = 5016;
const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;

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

fn count_op(insts: &[(u16, Vec<u32>)], target: u16) -> usize {
    insts.iter().filter(|(op, _)| *op == target).count()
}

fn has_glsl_ext(insts: &[(u16, Vec<u32>)], ext_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(ext_op))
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

fn has_int_width(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_INT && ops.get(1).copied() == Some(width))
}

fn has_float_width(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(width))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry761_val");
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

fn maybe_dump_spv(subdir: &str, name: &str, words: &[u32]) {
    if let Ok(dir) = std::env::var("AL_SHADER_ENTRY761_DUMP_SPV") {
        let out_dir = std::path::Path::new(&dir).join(subdir);
        let _ = std::fs::create_dir_all(&out_dir);
        let path = out_dir.join(format!("{name}.spv"));
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(&path, &bytes).expect("write dumped spv");
    }
}

fn lower_and_audit(name: &str, bytes: &[u8], expected_stage: ShaderStage) -> (Vec<u32>, Vec<u32>) {
    let parsed = parse_dxbc_container(bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
    let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
    assert_eq!(lowered.stage, expected_stage, "{name}: stage mismatch");
    maybe_dump_spv("raw", name, &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: raw validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "raw", &lowered.spirv.words);

    let (opt_words, stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
    maybe_dump_spv("opt", name, &opt_words);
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
fn entry761_dxc_cs65_wave_ops() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry761/cs_6_5_wave_ops.dxil");
    let (raw, opt) = lower_and_audit("cs_6_5_wave_ops", DXIL, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        for cap in [
            CAP_GROUP_NON_UNIFORM,
            CAP_GROUP_NON_UNIFORM_VOTE,
            CAP_GROUP_NON_UNIFORM_ARITHMETIC,
            CAP_GROUP_NON_UNIFORM_BALLOT,
            CAP_GROUP_NON_UNIFORM_SHUFFLE,
        ] {
            assert!(has_cap(&insts, cap), "{tag}: missing capability {cap}");
        }
        for op in [
            OP_GROUP_NON_UNIFORM_ELECT,
            OP_GROUP_NON_UNIFORM_ALL,
            OP_GROUP_NON_UNIFORM_ANY,
            OP_GROUP_NON_UNIFORM_ALL_EQUAL,
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
            OP_GROUP_NON_UNIFORM_BALLOT,
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            OP_GROUP_NON_UNIFORM_I_ADD,
            OP_GROUP_NON_UNIFORM_F_ADD,
            OP_GROUP_NON_UNIFORM_I_MUL,
            OP_GROUP_NON_UNIFORM_F_MUL,
            OP_GROUP_NON_UNIFORM_S_MIN,
            OP_GROUP_NON_UNIFORM_U_MIN,
            OP_GROUP_NON_UNIFORM_F_MIN,
            OP_GROUP_NON_UNIFORM_S_MAX,
            OP_GROUP_NON_UNIFORM_U_MAX,
            OP_GROUP_NON_UNIFORM_F_MAX,
            OP_GROUP_NON_UNIFORM_BITWISE_AND,
            OP_GROUP_NON_UNIFORM_BITWISE_OR,
            OP_GROUP_NON_UNIFORM_BITWISE_XOR,
        ] {
            assert!(has_op(&insts, op), "{tag}: missing wave opcode {op}");
        }
    }
}

#[test]
fn entry761_dxc_ps65_quad_ops() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry761/ps_6_5_quad_ops.dxil");
    let (raw, opt) = lower_and_audit("ps_6_5_quad_ops", DXIL, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM),
            "{tag}: missing GroupNonUniform"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: missing GroupNonUniformQuad"
        );
        assert!(
            count_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP) >= 15,
            "{tag}: expected QuadReadAcrossX/Y/Diagonal ops"
        );
        assert!(
            count_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST) >= 17,
            "{tag}: expected QuadReadLaneAt ops"
        );
    }
}

#[test]
fn entry761_dxc_cs66_fp16_native16() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry761/cs_6_6_fp16_native16.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_fp16_native16", DXIL, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: missing Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: missing Int16");
        assert!(has_float_width(&insts, 16), "{tag}: missing OpTypeFloat 16");
        assert!(has_int_width(&insts, 16), "{tag}: missing OpTypeInt 16");
    }
}

#[test]
fn entry761_dxc_cs66_atomics_64bit() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry761/cs_6_6_atomics_64bit.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_atomics_64bit", DXIL, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_cap(&insts, CAP_INT64), "{tag}: missing Int64");
        assert!(
            has_cap(&insts, CAP_INT64_ATOMICS),
            "{tag}: missing Int64Atomics"
        );
        assert!(has_int_width(&insts, 64), "{tag}: missing OpTypeInt 64");
        for op in [
            OP_ATOMIC_I_ADD,
            OP_ATOMIC_U_MIN,
            OP_ATOMIC_U_MAX,
            OP_ATOMIC_S_MIN,
            OP_ATOMIC_S_MAX,
            OP_ATOMIC_AND,
            OP_ATOMIC_OR,
            OP_ATOMIC_XOR,
            OP_ATOMIC_EXCHANGE,
            OP_ATOMIC_COMPARE_EXCHANGE,
        ] {
            assert!(
                has_op(&insts, op),
                "{tag}: missing 64-bit atomic opcode {op}"
            );
        }
    }
}

#[test]
fn entry761_dxc_cs66_packed_dot8() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry761/cs_6_6_packed_dot8.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_packed_dot8", DXIL, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            count_op(&insts, OP_BIT_FIELD_S_EXTRACT) >= 8,
            "{tag}: expected signed 8-bit extractions for dot4add_i8packed + unpack_s8s32"
        );
        assert!(
            count_op(&insts, OP_BIT_FIELD_U_EXTRACT) >= 8,
            "{tag}: expected unsigned 8-bit extractions for dot4add_u8packed + unpack_u8u32"
        );
    }
}

#[test]
fn entry761_dxc_cs66_barriers_groupshared_atomics() {
    const DXIL: &[u8] =
        include_bytes!("fixtures/entry761/cs_6_6_barriers_groupshared_atomics.dxil");
    let (raw, opt) = lower_and_audit(
        "cs_6_6_barriers_groupshared_atomics",
        DXIL,
        ShaderStage::Compute,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            count_op(&insts, OP_MEMORY_BARRIER) >= 3,
            "{tag}: expected Group/Device/AllMemoryBarrier ops"
        );
        assert!(
            count_op(&insts, OP_CONTROL_BARRIER) >= 3,
            "{tag}: expected *WithGroupSync OpControlBarrier ops"
        );
        for op in [
            OP_ATOMIC_I_ADD,
            OP_ATOMIC_U_MIN,
            OP_ATOMIC_U_MAX,
            OP_ATOMIC_S_MIN,
            OP_ATOMIC_S_MAX,
            OP_ATOMIC_AND,
            OP_ATOMIC_OR,
            OP_ATOMIC_XOR,
            OP_ATOMIC_EXCHANGE,
            OP_ATOMIC_COMPARE_EXCHANGE,
        ] {
            assert!(
                has_op(&insts, op),
                "{tag}: missing groupshared/buffer atomic opcode {op}"
            );
        }
    }
}

#[test]
fn entry761_dxc_ps66_derivs_pull_interp() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry761/ps_6_6_derivs_pull_interp.dxil");
    let (raw, opt) = lower_and_audit("ps_6_6_derivs_pull_interp", DXIL, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_DERIVATIVE_CONTROL),
            "{tag}: missing DerivativeControl capability"
        );
        assert!(
            has_cap(&insts, CAP_INTERPOLATION_FUNCTION),
            "{tag}: missing InterpolationFunction capability"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: missing SampleRateShading capability"
        );
        assert!(
            has_cap(&insts, CAP_DEMOTE_TO_HELPER_INVOCATION),
            "{tag}: missing DemoteToHelperInvocation capability"
        );
        assert!(
            has_op(&insts, OP_DPDX_FINE),
            "{tag}: ddx_fine must lower to OpDPdxFine"
        );
        assert!(
            has_op(&insts, OP_DPDY_FINE),
            "{tag}: ddy_fine must lower to OpDPdyFine"
        );
        assert!(
            has_op(&insts, OP_DPDX_COARSE),
            "{tag}: ddx_coarse must lower to OpDPdxCoarse"
        );
        assert!(
            has_op(&insts, OP_DPDY_COARSE),
            "{tag}: ddy_coarse must lower to OpDPdyCoarse"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_CENTROID),
            "{tag}: missing InterpolateAtCentroid"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_SAMPLE),
            "{tag}: missing InterpolateAtSample"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_OFFSET),
            "{tag}: missing InterpolateAtOffset"
        );
        assert!(
            has_op(&insts, OP_IS_HELPER_INVOCATION_EXT),
            "{tag}: missing OpIsHelperInvocationEXT"
        );
    }
}

#[test]
fn entry761_dxc_cs66_bitops_math_intrinsics() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry761/cs_6_6_bitops_math_intrinsics.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_bitops_math_intrinsics", DXIL, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_FLOAT64),
            "{tag}: missing Float64 for fma(double)"
        );
        assert!(has_op(&insts, OP_BIT_COUNT), "{tag}: missing OpBitCount");
        assert!(
            has_op(&insts, OP_BIT_REVERSE),
            "{tag}: missing OpBitReverse"
        );
        assert!(has_op(&insts, OP_IS_INF), "{tag}: missing OpIsInf");
        assert!(has_op(&insts, OP_IS_NAN), "{tag}: missing OpIsNan");
        assert!(
            has_glsl_ext(&insts, GLSL_FIND_U_MSB),
            "{tag}: missing FindUMsb"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_FIND_S_MSB),
            "{tag}: missing FindSMsb"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_FIND_I_LSB),
            "{tag}: missing FindILsb"
        );
        assert!(has_glsl_ext(&insts, GLSL_FMA), "{tag}: missing Fma");
        assert!(
            has_glsl_ext(&insts, GLSL_PACK_HALF_2X16),
            "{tag}: missing PackHalf2x16"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_UNPACK_HALF_2X16),
            "{tag}: missing UnpackHalf2x16"
        );
    }
}

#[test]
fn entry761_dxc_cs66_fp16_i64_wave_and_tex64_atomics() {
    const DXIL: &[u8] =
        include_bytes!("fixtures/entry761/cs_6_6_fp16_i64_wave_and_tex64_atomics.dxil");
    let (raw, opt) = lower_and_audit(
        "cs_6_6_fp16_i64_wave_and_tex64_atomics",
        DXIL,
        ShaderStage::Compute,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        for cap in [
            CAP_FLOAT16,
            CAP_INT16,
            CAP_INT64,
            CAP_INT64_ATOMICS,
            CAP_INT64_IMAGE_EXT,
            CAP_GROUP_NON_UNIFORM,
            CAP_GROUP_NON_UNIFORM_ARITHMETIC,
            CAP_GROUP_NON_UNIFORM_BALLOT,
        ] {
            assert!(has_cap(&insts, cap), "{tag}: missing capability {cap}");
        }
        assert!(
            has_extension(&insts, "SPV_EXT_shader_image_int64"),
            "{tag}: missing SPV_EXT_shader_image_int64 extension"
        );
        assert!(has_op(&insts, OP_TYPE_IMAGE), "{tag}: missing OpTypeImage");
        assert!(
            has_op(&insts, OP_IMAGE_TEXEL_POINTER),
            "{tag}: missing OpImageTexelPointer for RWTexture2D<uint64_t> atomics"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_U_MAX),
            "{tag}: missing 64-bit image OpAtomicUMax"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: missing 64-bit image OpAtomicCompareExchange"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_ADD),
            "{tag}: missing FP16 OpGroupNonUniformFAdd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD),
            "{tag}: missing 64-bit OpGroupNonUniformIAdd"
        );
    }
}
