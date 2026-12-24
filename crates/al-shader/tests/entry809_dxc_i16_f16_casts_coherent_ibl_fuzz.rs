//! Entry #809 integration tests:
//! 1. Real Microsoft DXC SM6.6 fixtures covering:
//!    - Native 16-bit integer & half-float arithmetic (`-enable-16bit-types`) and full
//!      width/signedness conversion matrix (`SExt`, `ZExt`, `Trunc`, `SIToFP`, `UIToFP`,
//!      `FPToSI`, `FPToUI`, `FPExt`, `FPTrunc`) across `i16`/`u16`/`f16`/`i32`/`u32`/`f32`/`i64`/`u64`
//!      in `cs_6_6` and `ps_6_6`, plus legacy `min16int`/`min16uint`/`min16float` in `cs_6_6`.
//!    - `WaveActiveMin`, `WaveActiveMax`, `WaveActiveSum`, `WavePrefixSum` on 16-bit and
//!      64-bit integer & float types (`cs_6_6`).
//!    - `globallycoherent RWStructuredBuffer<Struct>` with `DeviceMemoryBarrier`,
//!      `AllMemoryBarrier`, `AllMemoryBarrierWithGroupSync`, and `InterlockedCompareExchange`
//!      spinlock + ring-buffer append (`cs_6_6`).
//!    - `Texture2DArray` + `TextureCube` + `Texture3D` mixed `SampleCmpLevelZero`,
//!      `SampleLevel`, `Gather`, and `GetDimensions` in combined PBR IBL + shadow `ps_6_6`
//!      and `cs_6_6`.
//! 2. Both unoptimized and `spv_opt`-optimized SPIR-V validated with internal `validate_spirv`
//!    and real external `spirv-val --target-env vulkan1.3`.
//! 3. 1,000-case deterministic fuzzer targeting integer/float width conversions + `spv_opt`
//!    + `validate_spirv`.

use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_MUL: u16 = 132;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;

// SPIR-V capabilities
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;

// Execution models & modes
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Decorations
const DEC_COHERENT: u32 = 23;

// GLSL.std.450 opcodes
const GLSL_U_MAX: u32 = 41;
const GLSL_S_MAX: u32 = 42;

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

fn has_entry_model(insts: &[(u16, Vec<u32>)], model: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first().copied() == Some(model))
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

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry809_val");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let spv_path = tmp_dir.join(format!("{name}_{tag}.spv"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp spv");
    let out = Command::new(&val_bin)
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&spv_path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        out.status.success(),
        "spirv-val failed on {name} ({tag}):\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn load_fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("entry809")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()))
}

struct LoweredFixture {
    pre_insts: Vec<(u16, Vec<u32>)>,
    opt_insts: Vec<(u16, Vec<u32>)>,
    wg: [u32; 3],
    binding_count: usize,
}

fn lower_and_validate_fixture(name: &str) -> LoweredFixture {
    let bytes = load_fixture(name);
    let container = parse_dxbc_container(&bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e}"));
    let (_, wg, bindings) = extract_dxil_spirv_bindings_and_wg(&container)
        .unwrap_or_else(|e| panic!("{name}: extract_dxil_spirv_bindings_and_wg failed: {e}"));
    let lowered = lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e}"));
    let pre = lowered.spirv.words;
    assert!(
        pre.len() > 20 && pre[0] == SPIRV_MAGIC,
        "{name}: invalid SPIR-V header"
    );
    validate_spirv(&pre)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(pre) failed: {e}"));
    run_external_spirv_val(name, "pre", &pre);

    let (opt, _stats) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("{name}: spv_opt failed: {e}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(opt) failed: {e}"));
    run_external_spirv_val(name, "opt", &opt);

    let (opt2, _) = optimize_spirv_with_stats(opt.clone())
        .unwrap_or_else(|e| panic!("{name}: second spv_opt pass failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(opt2) failed: {e}"));

    let pre_insts = decode_spv_insts(&pre);
    let opt_insts = decode_spv_insts(&opt);
    LoweredFixture {
        pre_insts,
        opt_insts,
        wg,
        binding_count: bindings.len(),
    }
}

#[test]
fn entry809_dxc_i16_f16_casts_cs_and_ps_and_min16() {
    // 1. Compute shader with native 16-bit int/half arithmetic + 16/32/64 casts
    let cs = lower_and_validate_fixture("cs_6_6_i16_f16_casts.dxil");
    for (tag, insts) in [("pre", &cs.pre_insts), ("opt", &cs.opt_insts)] {
        assert!(
            has_entry_model(insts, EXEC_MODEL_GL_COMPUTE),
            "{tag}: missing GLCompute"
        );
        assert!(has_cap(insts, CAP_FLOAT16), "{tag}: missing Float16 cap");
        assert!(has_cap(insts, CAP_INT16), "{tag}: missing Int16 cap");
        assert!(has_cap(insts, CAP_INT64), "{tag}: missing Int64 cap");
        assert!(has_int_width(insts, 16), "{tag}: missing OpTypeInt 16");
        assert!(has_float_width(insts, 16), "{tag}: missing OpTypeFloat 16");
        assert!(has_op(insts, OP_S_CONVERT), "{tag}: missing OpSConvert");
        assert!(has_op(insts, OP_U_CONVERT), "{tag}: missing OpUConvert");
        assert!(has_op(insts, OP_F_CONVERT), "{tag}: missing OpFConvert");
        assert!(
            has_op(insts, OP_CONVERT_S_TO_F),
            "{tag}: missing OpConvertSToF"
        );
        assert!(
            has_op(insts, OP_CONVERT_U_TO_F),
            "{tag}: missing OpConvertUToF"
        );
        assert!(
            has_op(insts, OP_CONVERT_F_TO_S),
            "{tag}: missing OpConvertFToS"
        );
        assert!(
            has_op(insts, OP_CONVERT_F_TO_U),
            "{tag}: missing OpConvertFToU"
        );
    }
    assert_eq!(cs.wg, [64, 1, 1], "cs_6_6_i16_f16_casts wg");
    assert!(
        cs.binding_count >= 2,
        "expected >= 2 bindings, got {}",
        cs.binding_count
    );

    // 2. Pixel shader with native 16-bit derivatives + casts
    let ps = lower_and_validate_fixture("ps_6_6_i16_f16_casts.dxil");
    for (tag, insts) in [("pre", &ps.pre_insts), ("opt", &ps.opt_insts)] {
        assert!(
            has_entry_model(insts, EXEC_MODEL_FRAGMENT),
            "{tag}: missing Fragment"
        );
        assert!(has_cap(insts, CAP_FLOAT16), "{tag}: missing Float16 cap");
        assert!(has_cap(insts, CAP_INT16), "{tag}: missing Int16 cap");
        assert!(
            has_cap(insts, CAP_DERIVATIVE_CONTROL),
            "{tag}: missing DerivativeControl"
        );
        assert!(has_op(insts, OP_DPDX_FINE), "{tag}: missing OpDPdxFine");
        assert!(has_op(insts, OP_DPDY_FINE), "{tag}: missing OpDPdyFine");
        assert!(has_op(insts, OP_F_CONVERT), "{tag}: missing OpFConvert");
        assert!(
            has_op(insts, OP_S_CONVERT) || has_op(insts, OP_U_CONVERT),
            "{tag}: missing int width convert"
        );
    }

    // 3. Legacy min16int/min16uint/min16float compute shader
    let min16 = lower_and_validate_fixture("cs_6_6_min16_legacy_types.dxil");
    for (tag, insts) in [("pre", &min16.pre_insts), ("opt", &min16.opt_insts)] {
        assert!(
            has_entry_model(insts, EXEC_MODEL_GL_COMPUTE),
            "{tag}: missing GLCompute"
        );
    }
    assert_eq!(min16.wg, [64, 1, 1], "cs_6_6_min16_legacy_types wg");
    assert!(min16.binding_count >= 2, "expected >= 2 bindings for min16");
}

#[test]
fn entry809_dxc_wave_16bit_and_64bit() {
    let w16 = lower_and_validate_fixture("cs_6_6_wave_16bit.dxil");
    for (tag, insts) in [("pre", &w16.pre_insts), ("opt", &w16.opt_insts)] {
        assert!(
            has_entry_model(insts, EXEC_MODEL_GL_COMPUTE),
            "{tag}: missing GLCompute"
        );
        assert!(has_cap(insts, CAP_FLOAT16), "{tag}: missing Float16 cap");
        assert!(has_cap(insts, CAP_INT16), "{tag}: missing Int16 cap");
        assert!(
            has_cap(insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: missing GroupNonUniformArithmetic"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_S_MIN),
            "{tag}: missing GroupNonUniformSMin"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_S_MAX),
            "{tag}: missing GroupNonUniformSMax"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_U_MIN),
            "{tag}: missing GroupNonUniformUMin"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_U_MAX),
            "{tag}: missing GroupNonUniformUMax"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_F_MIN),
            "{tag}: missing GroupNonUniformFMin"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_F_MAX),
            "{tag}: missing GroupNonUniformFMax"
        );
        assert!(
            count_op(insts, OP_GROUP_NON_UNIFORM_I_ADD) >= 2,
            "{tag}: missing GroupNonUniformIAdd"
        );
        assert!(
            count_op(insts, OP_GROUP_NON_UNIFORM_F_ADD) >= 2,
            "{tag}: missing GroupNonUniformFAdd"
        );
    }

    let w64 = lower_and_validate_fixture("cs_6_6_wave_64bit.dxil");
    for (tag, insts) in [("pre", &w64.pre_insts), ("opt", &w64.opt_insts)] {
        assert!(
            has_entry_model(insts, EXEC_MODEL_GL_COMPUTE),
            "{tag}: missing GLCompute"
        );
        assert!(has_cap(insts, CAP_INT64), "{tag}: missing Int64 cap");
        assert!(
            has_cap(insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: missing GroupNonUniformArithmetic"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_S_MIN),
            "{tag}: missing GroupNonUniformSMin"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_S_MAX),
            "{tag}: missing GroupNonUniformSMax"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_U_MIN),
            "{tag}: missing GroupNonUniformUMin"
        );
        assert!(
            has_op(insts, OP_GROUP_NON_UNIFORM_U_MAX),
            "{tag}: missing GroupNonUniformUMax"
        );
        assert!(
            count_op(insts, OP_GROUP_NON_UNIFORM_I_ADD) >= 2,
            "{tag}: missing GroupNonUniformIAdd"
        );
        assert!(
            count_op(insts, OP_GROUP_NON_UNIFORM_F_ADD) >= 2,
            "{tag}: missing GroupNonUniformFAdd"
        );
    }
}

#[test]
fn entry809_dxc_coherent_ring_spinlock() {
    let coh = lower_and_validate_fixture("cs_6_6_coherent_ring_spinlock.dxil");
    for (tag, insts) in [("pre", &coh.pre_insts), ("opt", &coh.opt_insts)] {
        assert!(
            has_entry_model(insts, EXEC_MODEL_GL_COMPUTE),
            "{tag}: missing GLCompute"
        );
        assert!(
            has_decoration(insts, DEC_COHERENT),
            "{tag}: missing Coherent decoration"
        );
        assert!(
            has_op(insts, OP_MEMORY_BARRIER),
            "{tag}: missing OpMemoryBarrier"
        );
        assert!(
            has_op(insts, OP_CONTROL_BARRIER),
            "{tag}: missing OpControlBarrier"
        );
        assert!(
            has_op(insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: missing OpAtomicCompareExchange"
        );
        assert!(
            has_op(insts, OP_ATOMIC_EXCHANGE),
            "{tag}: missing OpAtomicExchange"
        );
        assert!(
            has_op(insts, OP_ATOMIC_I_ADD),
            "{tag}: missing OpAtomicIAdd"
        );
    }
    assert_eq!(coh.wg, [64, 1, 1], "coherent ring spinlock wg");
    assert!(
        coh.binding_count >= 3,
        "expected >= 3 bindings, got {}",
        coh.binding_count
    );
}

#[test]
fn entry809_dxc_pbr_ibl_shadow_ps_and_cs() {
    let ps = lower_and_validate_fixture("ps_6_6_pbr_ibl_shadow.dxil");
    for (tag, insts) in [("pre", &ps.pre_insts), ("opt", &ps.opt_insts)] {
        assert!(
            has_entry_model(insts, EXEC_MODEL_FRAGMENT),
            "{tag}: missing Fragment"
        );
        assert!(
            has_cap(insts, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery cap"
        );
        assert!(
            has_op(insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: missing OpImageSampleDrefExplicitLod"
        );
        assert!(
            has_op(insts, OP_IMAGE_GATHER),
            "{tag}: missing OpImageGather"
        );
        assert!(
            count_op(insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 2,
            "{tag}: expected >= 2 OpImageSampleExplicitLod (Cube + 3D)"
        );
        assert!(
            has_op(insts, OP_IMAGE_QUERY_SIZE_LOD),
            "{tag}: missing OpImageQuerySizeLod"
        );
        assert!(
            has_op(insts, OP_IMAGE_QUERY_LEVELS),
            "{tag}: missing OpImageQueryLevels"
        );
    }

    let cs = lower_and_validate_fixture("cs_6_6_pbr_ibl_shadow.dxil");
    for (tag, insts) in [("pre", &cs.pre_insts), ("opt", &cs.opt_insts)] {
        assert!(
            has_entry_model(insts, EXEC_MODEL_GL_COMPUTE),
            "{tag}: missing GLCompute"
        );
        assert!(
            has_cap(insts, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery cap"
        );
        assert!(
            has_op(insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: missing OpImageSampleDrefExplicitLod"
        );
        assert!(
            has_op(insts, OP_IMAGE_GATHER),
            "{tag}: missing OpImageGather"
        );
        assert!(
            count_op(insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 2,
            "{tag}: expected >= 2 OpImageSampleExplicitLod (Cube + 3D)"
        );
        assert!(
            has_op(insts, OP_IMAGE_QUERY_SIZE_LOD),
            "{tag}: missing OpImageQuerySizeLod"
        );
        assert!(
            has_op(insts, OP_IMAGE_QUERY_LEVELS),
            "{tag}: missing OpImageQueryLevels"
        );
        assert!(has_op(insts, OP_IMAGE_WRITE), "{tag}: missing OpImageWrite");
    }
    assert_eq!(cs.wg, [8, 8, 1], "cs_6_6_pbr_ibl_shadow wg");
}

fn push_inst(out: &mut Vec<u32>, op: u16, operands: &[u32]) {
    let wc = (operands.len() + 1) as u32;
    out.push((wc << 16) | u32::from(op));
    out.extend_from_slice(operands);
}

fn push_str_words(out: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let total = bytes.len() + 1;
    let words = total.div_ceil(4);
    for w in 0..words {
        let mut v = 0u32;
        for b in 0..4 {
            let idx = w * 4 + b;
            let byte = if idx < bytes.len() { bytes[idx] } else { 0 };
            v |= u32::from(byte) << (b * 8);
        }
        out.push(v);
    }
}

/// Builds a valid SPIR-V 1.5 compute shader exercising a deterministic random chain of
/// integer & float width conversions (`i16`/`u16`/`f16`/`i32`/`u32`/`f32`/`i64`/`u64`),
/// native 16/32/64 arithmetic, and GLSL SMax/UMax.
fn build_width_conv_spv(seed: u64) -> Vec<u32> {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // Fixed IDs:
    // 1: GLSL.std.450 ext
    // 2: void, 3: fn() -> void, 4: main
    // 5: i16, 6: u16, 7: f16, 8: i32, 9: u32, 10: f32, 11: i64, 12: u64
    // 13..=20: constants of each scalar type
    // 21: entry label
    const ID_GLSL: u32 = 1;
    const ID_VOID: u32 = 2;
    const ID_FN_TY: u32 = 3;
    const ID_MAIN: u32 = 4;
    const ID_I16: u32 = 5;
    const ID_U16: u32 = 6;
    const ID_F16: u32 = 7;
    const ID_I32: u32 = 8;
    const ID_U32: u32 = 9;
    const ID_F32: u32 = 10;
    const ID_I64: u32 = 11;
    const ID_U64: u32 = 12;
    const ID_C_I16: u32 = 13;
    const ID_C_U16: u32 = 14;
    const ID_C_F16: u32 = 15;
    const ID_C_I32: u32 = 16;
    const ID_C_U32: u32 = 17;
    const ID_C_F32: u32 = 18;
    const ID_C_I64: u32 = 19;
    const ID_C_U64: u32 = 20;
    const ID_LABEL: u32 = 21;

    // Type slots: 0=i16, 1=u16, 2=f16, 3=i32, 4=u32, 5=f32, 6=i64, 7=u64
    const TY_IDS: [u32; 8] = [
        ID_I16, ID_U16, ID_F16, ID_I32, ID_U32, ID_F32, ID_I64, ID_U64,
    ];
    const TY_WIDTHS: [u32; 8] = [16, 16, 16, 32, 32, 32, 64, 64];
    const TY_IS_FLOAT: [bool; 8] = [false, false, true, false, false, true, false, false];
    const TY_IS_SIGNED: [bool; 8] = [true, false, false, true, false, false, true, false];

    let mut cur_vals: [u32; 8] = [
        ID_C_I16, ID_C_U16, ID_C_F16, ID_C_I32, ID_C_U32, ID_C_F32, ID_C_I64, ID_C_U64,
    ];
    let mut next_id = 22u32;
    let mut body = Vec::new();

    let steps = 8 + (next() as usize % 16);
    for _ in 0..steps {
        let src_slot = (next() as usize) % 8;
        let dst_slot = (next() as usize) % 8;
        let src_id = cur_vals[src_slot];
        let dst_ty = TY_IDS[dst_slot];

        if src_slot == dst_slot {
            // Native width ALU op
            let res = next_id;
            next_id += 1;
            if TY_IS_FLOAT[src_slot] {
                push_inst(&mut body, OP_F_ADD, &[dst_ty, res, src_id, src_id]);
            } else if (next() & 3) == 0 {
                let glsl_op = if TY_IS_SIGNED[src_slot] {
                    GLSL_S_MAX
                } else {
                    GLSL_U_MAX
                };
                push_inst(
                    &mut body,
                    OP_EXT_INST,
                    &[dst_ty, res, ID_GLSL, glsl_op, src_id, src_id],
                );
            } else if (next() & 1) == 0 {
                push_inst(&mut body, OP_I_ADD, &[dst_ty, res, src_id, src_id]);
            } else {
                push_inst(&mut body, OP_I_MUL, &[dst_ty, res, src_id, src_id]);
            }
            cur_vals[dst_slot] = res;
            continue;
        }

        let sw = TY_WIDTHS[src_slot];
        let dw = TY_WIDTHS[dst_slot];
        let sf = TY_IS_FLOAT[src_slot];
        let df = TY_IS_FLOAT[dst_slot];
        let res = next_id;
        next_id += 1;

        if sf && df {
            // f16 <-> f32
            push_inst(&mut body, OP_F_CONVERT, &[dst_ty, res, src_id]);
        } else if !sf && !df {
            if sw == dw {
                // Same-width int signedness reinterpretation
                push_inst(&mut body, OP_BITCAST, &[dst_ty, res, src_id]);
            } else if TY_IS_SIGNED[dst_slot] {
                push_inst(&mut body, OP_S_CONVERT, &[dst_ty, res, src_id]);
            } else {
                push_inst(&mut body, OP_U_CONVERT, &[dst_ty, res, src_id]);
            }
        } else if !sf && df {
            // int -> float
            let op = if TY_IS_SIGNED[src_slot] {
                OP_CONVERT_S_TO_F
            } else {
                OP_CONVERT_U_TO_F
            };
            push_inst(&mut body, op, &[dst_ty, res, src_id]);
        } else {
            // float -> int
            let op = if TY_IS_SIGNED[dst_slot] {
                OP_CONVERT_F_TO_S
            } else {
                OP_CONVERT_F_TO_U
            };
            push_inst(&mut body, op, &[dst_ty, res, src_id]);
        }
        cur_vals[dst_slot] = res;
    }

    let mut words = Vec::with_capacity(128 + body.len());
    words.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, next_id, 0]);
    push_inst(&mut words, OP_CAPABILITY, &[CAP_SHADER]);
    push_inst(&mut words, OP_CAPABILITY, &[CAP_FLOAT16]);
    push_inst(&mut words, OP_CAPABILITY, &[CAP_INT16]);
    push_inst(&mut words, OP_CAPABILITY, &[CAP_INT64]);

    let mut ext_ops = vec![ID_GLSL];
    push_str_words(&mut ext_ops, "GLSL.std.450");
    push_inst(&mut words, OP_EXT_INST_IMPORT, &ext_ops);

    push_inst(&mut words, OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
    let mut ep_ops = vec![EXEC_MODEL_GL_COMPUTE, ID_MAIN];
    push_str_words(&mut ep_ops, "main");
    push_inst(&mut words, OP_ENTRY_POINT, &ep_ops);
    push_inst(
        &mut words,
        OP_EXECUTION_MODE,
        &[ID_MAIN, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );

    push_inst(&mut words, OP_TYPE_VOID, &[ID_VOID]);
    push_inst(&mut words, OP_TYPE_FUNCTION, &[ID_FN_TY, ID_VOID]);
    push_inst(&mut words, OP_TYPE_INT, &[ID_I16, 16, 1]);
    push_inst(&mut words, OP_TYPE_INT, &[ID_U16, 16, 0]);
    push_inst(&mut words, OP_TYPE_FLOAT, &[ID_F16, 16]);
    push_inst(&mut words, OP_TYPE_INT, &[ID_I32, 32, 1]);
    push_inst(&mut words, OP_TYPE_INT, &[ID_U32, 32, 0]);
    push_inst(&mut words, OP_TYPE_FLOAT, &[ID_F32, 32]);
    push_inst(&mut words, OP_TYPE_INT, &[ID_I64, 64, 1]);
    push_inst(&mut words, OP_TYPE_INT, &[ID_U64, 64, 0]);

    let c16 = (next() as u32 & 0x7FFF).max(1);
    let c32 = (next() as u32 & 0x000F_FFFF).max(1);
    let c64_lo = (next() as u32) | 1;
    let c64_hi = (next() as u32) & 0x00FF_FFFF;
    push_inst(&mut words, OP_CONSTANT, &[ID_I16, ID_C_I16, c16]);
    push_inst(&mut words, OP_CONSTANT, &[ID_U16, ID_C_U16, c16]);
    push_inst(&mut words, OP_CONSTANT, &[ID_F16, ID_C_F16, 0x3C00]); // 1.0h
    push_inst(&mut words, OP_CONSTANT, &[ID_I32, ID_C_I32, c32]);
    push_inst(&mut words, OP_CONSTANT, &[ID_U32, ID_C_U32, c32]);
    push_inst(
        &mut words,
        OP_CONSTANT,
        &[ID_F32, ID_C_F32, 1.5f32.to_bits()],
    );
    push_inst(&mut words, OP_CONSTANT, &[ID_I64, ID_C_I64, c64_lo, c64_hi]);
    push_inst(&mut words, OP_CONSTANT, &[ID_U64, ID_C_U64, c64_lo, c64_hi]);

    push_inst(&mut words, OP_FUNCTION, &[ID_VOID, ID_MAIN, 0, ID_FN_TY]);
    push_inst(&mut words, OP_LABEL, &[ID_LABEL]);
    words.extend_from_slice(&body);
    push_inst(&mut words, OP_RETURN, &[]);
    push_inst(&mut words, OP_FUNCTION_END, &[]);
    words
}

#[test]
fn entry809_fuzz_1000_width_conversions_spv_opt_and_validator() {
    let fixture_names = [
        "cs_6_6_i16_f16_casts.dxil",
        "ps_6_6_i16_f16_casts.dxil",
        "cs_6_6_min16_legacy_types.dxil",
        "cs_6_6_wave_16bit.dxil",
        "cs_6_6_wave_64bit.dxil",
        "cs_6_6_coherent_ring_spinlock.dxil",
        "ps_6_6_pbr_ibl_shadow.dxil",
        "cs_6_6_pbr_ibl_shadow.dxil",
    ];
    let spv_seeds: Vec<Vec<u32>> = fixture_names
        .iter()
        .map(|name| {
            let bytes = load_fixture(name);
            let c = parse_dxbc_container(&bytes).expect("parse fixture");
            lower_dxbc_to_spirv(&c, name, WaveTarget::Wave32, None)
                .expect("lower fixture")
                .spirv
                .words
        })
        .collect();

    let mut rng = 0x8090_C0DE_5EED_BEEFu64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut synth_ok = 0usize;
    let mut synth_ext_val = 0usize;
    let mut mut_cases = 0usize;
    let mut mut_opt_ok = 0usize;
    let mut mut_val_ok = 0usize;

    for case_idx in 0..1000usize {
        if case_idx < 500 {
            // 500 valid synthetic width-conversion SPIR-V modules
            let pre = build_width_conv_spv(0x809_0000 + case_idx as u64);
            validate_spirv(&pre).unwrap_or_else(|e| {
                panic!("entry809 synth case {case_idx} failed pre validate_spirv: {e}")
            });
            let (opt, _) = optimize_spirv_with_stats(pre.clone())
                .unwrap_or_else(|e| panic!("entry809 synth case {case_idx} failed spv_opt: {e}"));
            validate_spirv(&opt).unwrap_or_else(|e| {
                panic!("entry809 synth case {case_idx} failed post validate_spirv: {e}")
            });
            let (opt2, _) = optimize_spirv_with_stats(opt.clone()).unwrap_or_else(|e| {
                panic!("entry809 synth case {case_idx} failed second spv_opt: {e}")
            });
            validate_spirv(&opt2).unwrap_or_else(|e| {
                panic!("entry809 synth case {case_idx} failed opt2 validate_spirv: {e}")
            });
            if case_idx % 50 == 0 {
                run_external_spirv_val(&format!("synth_{case_idx}"), "pre", &pre);
                run_external_spirv_val(&format!("synth_{case_idx}"), "opt", &opt);
                synth_ext_val += 1;
            }
            synth_ok += 1;
        } else {
            // 500 mutated SPIR-V streams derived from the 8 real DXC SM6.6 modules
            mut_cases += 1;
            let mut words = spv_seeds[case_idx % spv_seeds.len()].clone();
            let mode = case_idx % 5;
            match mode {
                0 => {
                    if words.len() > 6 {
                        let pos = 5 + (next_u64() as usize) % (words.len() - 5);
                        words[pos] ^= 1u32 << (next_u64() as u32 & 31);
                    }
                }
                1 => {
                    let new_len = (next_u64() as usize) % words.len().max(1);
                    words.truncate(new_len);
                }
                2 => {
                    let pos = (next_u64() as usize) % words.len().clamp(1, 5);
                    words[pos] = next_u64() as u32;
                }
                3 => {
                    // Mutate an instruction opcode to a conversion opcode
                    let conv_ops = [
                        OP_U_CONVERT,
                        OP_S_CONVERT,
                        OP_F_CONVERT,
                        OP_CONVERT_S_TO_F,
                        OP_CONVERT_U_TO_F,
                        OP_CONVERT_F_TO_S,
                        OP_CONVERT_F_TO_U,
                        OP_BITCAST,
                    ];
                    let mut i = 5usize;
                    let mut offsets = Vec::new();
                    while i < words.len() {
                        let wc = (words[i] >> 16) as usize;
                        if wc == 0 || i + wc > words.len() {
                            break;
                        }
                        if wc == 4 {
                            offsets.push(i);
                        }
                        i += wc;
                    }
                    if !offsets.is_empty() {
                        let idx = offsets[(next_u64() as usize) % offsets.len()];
                        let wc = words[idx] & 0xFFFF_0000;
                        let new_op = conv_ops[(next_u64() as usize) % conv_ops.len()];
                        words[idx] = wc | u32::from(new_op);
                    }
                }
                _ => {
                    let extra = 1 + (next_u64() as usize % 8);
                    for _ in 0..extra {
                        words.push(next_u64() as u32);
                    }
                }
            }
            if validate_spirv(&words).is_ok() {
                mut_val_ok += 1;
            }
            if let Ok((opt_words, _)) = optimize_spirv_with_stats(words) {
                mut_opt_ok += 1;
                if validate_spirv(&opt_words).is_ok() {
                    mut_val_ok += 1;
                }
            }
        }
    }

    eprintln!(
        "[entry809 fuzz] 1000 cases complete: synth_ok={synth_ok} synth_ext_val={synth_ext_val} mut_cases={mut_cases} mut_opt_ok={mut_opt_ok} mut_val_ok={mut_val_ok}"
    );
    assert_eq!(synth_ok, 500);
    assert_eq!(mut_cases, 500);
    assert_eq!(synth_ext_val, 10);
}
