//! Entry #874 integration tests:
//! 1. 12 real Microsoft DXC SM6.6 shader fixtures covering:
//!    - `ps_6_6_helperlane_eval_attr_derivs` and `ps_6_6_helperlane_discard_fine_coarse_mrt`:
//!      `IsHelperLane()`, `EvaluateAttributeAtSample`, `EvaluateAttributeSnapped`,
//!      `EvaluateAttributeCentroid`, `ddx_fine`/`ddy_fine`/`ddx_coarse`/`ddy_coarse`, and
//!      demote-to-helper `discard`.
//!    - `cs_6_6_quad_derivs_wavematch_multiprefix_w32`,
//!      `cs_6_6_quad_derivs_wavematch_multiprefix_w64`, and
//!      `cs_6_6_wavematch_multiprefix_u64_f32_allequal`: Compute-shader SM6.6 quad derivatives
//!      (`ddx_fine`/`ddy_fine`/`ddx_coarse`/`ddy_coarse` on 2x2 compute quads), `WaveMatch`,
//!      `WaveMultiPrefixSum`, `WaveMultiPrefixBitOr`/`And`/`Xor`/`CountBits`, and
//!      `WaveActiveAllEqual`, plus Wave32 vs Wave64 cache separation and RDNA2/RDNA4 lowering audit.
//!    - `lib_6_6_dxr11_anyhit_intersect_chit_miss` and
//!      `lib_6_6_dxr11_anyhit_shadow_accept_ignore`: DXR 1.1 libraries (`lib_6_6`) with `AnyHit`
//!      calling `IgnoreHit()` and `AcceptHitAndEndSearch()`, procedural `Intersection` calling
//!      `ReportHit()`, `ClosestHit` reading `RayTCurrent()`, `ObjectToWorld3x4()`,
//!      `WorldToObject4x3()`, and `CommittedInstanceContributionToHitGroupIndex()`, plus `Miss`.
//!    - `cs_6_6_atomic64_minmax_bitwise_bab_tex2d` and `cs_6_6_bitfield_bfe_bfi_firstbit_rev_cnt`:
//!      64-bit `InterlockedMin`/`InterlockedMax`/`InterlockedAnd`/`InterlockedOr`/`InterlockedXor`
//!      on `RWByteAddressBuffer` and `RWTexture2D<uint64_t>`/`RWTexture2D<int64_t>` plus
//!      `firstbithigh`/`firstbitlow`/`reversebits`/`countbits`/bitfield extract & insert.
//!    - `ps_6_6_snorm_unorm_buf_tex1darr_tex3d_grad_clamp`,
//!      `cs_6_6_snorm_unorm_buf_tex3d_samplegrad_clamp`, and
//!      `ps_6_6_tex1darr_tex3d_samplegrad_eval_helper`: `Buffer<snorm float4>`,
//!      `Buffer<unorm float4>`, `Texture1DArray`, and `Texture3D` `SampleGrad` with explicit
//!      `ddx`/`ddy` gradients + clamp.
//! 2. PSV0/reflection determinism, bit-identical SPIR-V emission, `spv_opt` fixed-point
//!    idempotence, internal `validate_spirv`, external Khronos `spirv-val --target-env vulkan1.2`
//!    on pre-opt and post-opt SPIR-V, and RDNA2/RDNA4 structural/wave audit.
//! 3. Fast deterministic 1,000-case fuzzer executed on a tight 1 MiB stack thread (`< 4s`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;
use std::thread;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, parse_psv0_payload};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, extract_dxil_spirv_bindings_and_wg,
    extract_dxil_wave_size, inspect_dxil_library_entries,
};
use al_shader::ir::{
    IrBlock, IrInst, IrOp, IrTerminator, IrType, ShaderModule, ShaderStage, StageTag, ValueId,
};
use al_shader::passes::{lower_wave64_to_wave32, structurize_cfg, WaveTarget};
use al_shader::spirv::{emit_spirv, validate_spirv};
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_ATOMIC_SMIN: u16 = 236;
const OP_ATOMIC_UMIN: u16 = 237;
const OP_ATOMIC_SMAX: u16 = 238;
const OP_ATOMIC_UMAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_RAY_QUERY_GET_INTERSECTION_SBT_OFFSET_KHR: u16 = 6021;

// GLSL.std.450 extended instruction IDs
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;
const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

// SPIR-V capabilities
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_MIN_LOD: u32 = 42;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_INT64_IMAGE_EXT: u32 = 5016;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;
const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;

// Execution models & modes
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GEN_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;

// Storage classes
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const BUILTIN_HELPER_INVOCATION: u32 = 23;
const BUILTIN_RAY_TMAX_KHR: u32 = 5326;
const BUILTIN_OBJECT_TO_WORLD_KHR: u32 = 5330;
const BUILTIN_WORLD_TO_OBJECT_KHR: u32 = 5331;

// Image operands bits for OpImageSampleExplicitLod
const IMAGE_OPERAND_GRAD: u32 = 0x0004;
const IMAGE_OPERAND_MIN_LOD: u32 = 0x0080;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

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

fn has_entry_model(insts: &[(u16, Vec<u32>)], model: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first().copied() == Some(model))
}

fn has_exec_mode(insts: &[(u16, Vec<u32>)], mode: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops.get(1).copied() == Some(mode))
}

fn has_glsl_ext(insts: &[(u16, Vec<u32>)], glsl_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(glsl_op))
}

fn count_storage_buffer_vars(insts: &[(u16, Vec<u32>)]) -> usize {
    insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_VARIABLE && ops.get(2).copied() == Some(STORAGE_CLASS_STORAGE_BUFFER)
        })
        .count()
}

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILTIN)
            && ops.get(2).copied() == Some(builtin))
            || (*op == OP_MEMBER_DECORATE
                && ops.get(2).copied() == Some(DEC_BUILTIN)
                && ops.get(3).copied() == Some(builtin))
    })
}

fn has_sample_grad_with_clamp(insts: &[(u16, Vec<u32>)]) -> bool {
    insts.iter().any(|(op, ops)| {
        if *op != OP_IMAGE_SAMPLE_EXPLICIT_LOD {
            return false;
        }
        // Operands: ResultType(0), ResultId(1), SampledImage(2), Coordinate(3), ImageOperands(4)
        ops.get(4).copied().is_some_and(|mask| {
            (mask & IMAGE_OPERAND_GRAD) != 0 && (mask & IMAGE_OPERAND_MIN_LOD) != 0
        })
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
        let known = r"C:\AnotherLayer-cache\tools\spirv-val.exe";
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

fn run_external_spirv_val(tag: &str, words: &[u32]) {
    let Some(val_bin) = find_spirv_val() else {
        return;
    };
    let mut spv_path = std::env::temp_dir();
    spv_path.push(format!(
        "al_entry874_{}_{}.spv",
        std::process::id(),
        tag.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    ));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp .spv");
    let out = Command::new(&val_bin)
        .arg("--target-env")
        .arg("vulkan1.2")
        .arg(&spv_path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        out.status.success(),
        "external spirv-val (--target-env vulkan1.2) failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn load_fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("entry874")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", p.display()))
}

fn lower_and_audit(name: &str, wave: WaveTarget) -> (Vec<u32>, Vec<u32>) {
    let bytes = load_fixture(name);
    let container = parse_dxbc_container(&bytes)
        .unwrap_or_else(|e| panic!("parse_dxbc_container failed for {name}: {e}"));
    if let Some(psv_chunk) = container.chunks.iter().find(|c| &c.fourcc == b"PSV0") {
        let psv_a = parse_psv0_payload(&psv_chunk.payload)
            .unwrap_or_else(|e| panic!("parse_psv0_payload failed for {name}: {e}"));
        let psv_b = parse_psv0_payload(&psv_chunk.payload)
            .unwrap_or_else(|e| panic!("parse_psv0_payload repeat failed for {name}: {e}"));
        assert_eq!(
            psv_a, psv_b,
            "{name}: PSV0 reflection must be deterministic"
        );
    }
    let (stage_a, wg_a, bindings_a) = extract_dxil_spirv_bindings_and_wg(&container)
        .unwrap_or_else(|e| panic!("reflection failed for {name}: {e}"));
    let (stage_b, wg_b, bindings_b) = extract_dxil_spirv_bindings_and_wg(&container)
        .unwrap_or_else(|e| panic!("reflection repeat failed for {name}: {e}"));
    assert_eq!(stage_a, stage_b, "{name}: stage reflection determinism");
    assert_eq!(wg_a, wg_b, "{name}: workgroup size reflection determinism");
    assert_eq!(
        bindings_a, bindings_b,
        "{name}: bindings reflection determinism"
    );

    let lowered_a = lower_dxbc_to_spirv(&container, name, wave, None)
        .unwrap_or_else(|e| panic!("lower_dxbc_to_spirv failed for {name}: {e}"));
    let lowered_b = lower_dxbc_to_spirv(&container, name, wave, None)
        .unwrap_or_else(|e| panic!("lower_dxbc_to_spirv repeat failed for {name}: {e}"));
    assert_eq!(
        lowered_a.spirv.words, lowered_b.spirv.words,
        "{name}: lowered SPIR-V must be bit-identical across runs"
    );

    let pre = lowered_a.spirv.words;
    assert_eq!(pre.first().copied(), Some(SPIRV_MAGIC));
    validate_spirv(&pre)
        .unwrap_or_else(|e| panic!("internal validate_spirv pre-opt failed for {name}: {e}"));
    run_external_spirv_val(&format!("{name}_{wave:?}_pre"), &pre);

    let (opt1, _stats1) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("spv_opt pass 1 failed for {name}: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("internal validate_spirv post-opt failed for {name}: {e}"));
    run_external_spirv_val(&format!("{name}_{wave:?}_post"), &opt1);

    let (opt2, _stats2) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("spv_opt pass 2 failed for {name}: {e}"));
    assert_eq!(
        opt1, opt2,
        "{name}: spv_opt must reach a bit-identical fixed point"
    );

    (pre, opt1)
}

#[test]
fn entry874_helperlane_eval_attr_and_fine_coarse_derivs() {
    let (p1_pre, p1_opt) = lower_and_audit(
        "ps_6_6_helperlane_eval_attr_derivs.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("p1_pre", &p1_pre), ("p1_post", &p1_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_DERIVATIVE_CONTROL),
            "{tag}: DerivativeControl"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: SampleRateShading for EvaluateAttribute*"
        );
        assert!(
            has_cap(&insts, CAP_INTERPOLATION_FUNCTION),
            "{tag}: InterpolationFunction for EvaluateAttribute*"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_CENTROID),
            "{tag}: InterpolateAtCentroid"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_SAMPLE),
            "{tag}: InterpolateAtSample"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_OFFSET),
            "{tag}: InterpolateAtOffset"
        );
        assert!(
            has_builtin(&insts, BUILTIN_HELPER_INVOCATION)
                || has_op(&insts, OP_IS_HELPER_INVOCATION_EXT),
            "{tag}: HelperInvocation builtin or OpIsHelperInvocationEXT"
        );
        assert!(has_op(&insts, OP_DPDX_FINE), "{tag}: OpDPdxFine");
        assert!(has_op(&insts, OP_DPDY_FINE), "{tag}: OpDPdyFine");
        assert!(has_op(&insts, OP_DPDX_COARSE), "{tag}: OpDPdxCoarse");
        assert!(has_op(&insts, OP_DPDY_COARSE), "{tag}: OpDPdyCoarse");
    }

    let (p2_pre, p2_opt) = lower_and_audit(
        "ps_6_6_helperlane_discard_fine_coarse_mrt.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("p2_pre", &p2_pre), ("p2_post", &p2_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_DERIVATIVE_CONTROL),
            "{tag}: DerivativeControl"
        );
        assert!(
            has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION) || has_op(&insts, OP_KILL),
            "{tag}: OpDemoteToHelperInvocation or OpKill"
        );
        assert!(
            has_cap(&insts, CAP_DEMOTE_TO_HELPER_INVOCATION)
                || has_builtin(&insts, BUILTIN_HELPER_INVOCATION)
                || has_op(&insts, OP_IS_HELPER_INVOCATION_EXT),
            "{tag}: helper invocation support"
        );
        assert!(has_op(&insts, OP_DPDX_FINE), "{tag}: OpDPdxFine");
        assert!(has_op(&insts, OP_DPDY_FINE), "{tag}: OpDPdyFine");
        assert!(has_op(&insts, OP_DPDX_COARSE), "{tag}: OpDPdxCoarse");
        assert!(has_op(&insts, OP_DPDY_COARSE), "{tag}: OpDPdyCoarse");
    }
}

#[test]
fn entry874_compute_quad_derivs_wavematch_multiprefix_and_rdna_audit() {
    let w32_bytes = load_fixture("cs_6_6_quad_derivs_wavematch_multiprefix_w32.dxil");
    let w32_container = parse_dxbc_container(&w32_bytes).expect("parse w32");
    assert_eq!(
        extract_dxil_wave_size(&w32_container).expect("wave size w32"),
        Some(32)
    );

    let w64_bytes = load_fixture("cs_6_6_quad_derivs_wavematch_multiprefix_w64.dxil");
    let w64_container = parse_dxbc_container(&w64_bytes).expect("parse w64");
    assert_eq!(
        extract_dxil_wave_size(&w64_container).expect("wave size w64"),
        Some(64)
    );

    let (_w32_pre, w32_opt) = lower_and_audit(
        "cs_6_6_quad_derivs_wavematch_multiprefix_w32.dxil",
        WaveTarget::Wave32,
    );
    let (_w64_pre, w64_opt) = lower_and_audit(
        "cs_6_6_quad_derivs_wavematch_multiprefix_w64.dxil",
        WaveTarget::Wave64,
    );
    let (_w64_on_w32_pre, w64_on_w32_opt) = lower_and_audit(
        "cs_6_6_quad_derivs_wavematch_multiprefix_w64.dxil",
        WaveTarget::Wave32,
    );
    let (_mp_pre, mp_opt) = lower_and_audit(
        "cs_6_6_wavematch_multiprefix_u64_f32_allequal.dxil",
        WaveTarget::Wave64,
    );

    for (tag, words) in [
        ("w32_opt", &w32_opt),
        ("w64_opt", &w64_opt),
        ("w64_on_w32_opt", &w64_on_w32_opt),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR),
            "{tag}: ComputeDerivativeGroupQuadsKHR for compute quad derivatives"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR),
            "{tag}: ExecutionMode DerivativeGroupQuadsKHR"
        );
        assert!(has_op(&insts, OP_DPDX_FINE), "{tag}: OpDPdxFine");
        assert!(has_op(&insts, OP_DPDY_FINE), "{tag}: OpDPdyFine");
        assert!(has_op(&insts, OP_DPDX_COARSE), "{tag}: OpDPdxCoarse");
        assert!(has_op(&insts, OP_DPDY_COARSE), "{tag}: OpDPdyCoarse");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: GroupNonUniformBallot for WaveMatch/MultiPrefix"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: GroupNonUniformShuffle for WaveMatch/MultiPrefix"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: OpGroupNonUniformShuffle"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_ALL_EQUAL),
            "{tag}: OpGroupNonUniformAllEqual"
        );
    }

    let mp_insts = decode_spv_insts(&mp_opt);
    assert!(has_entry_model(&mp_insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&mp_insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&mp_insts, OP_GROUP_NON_UNIFORM_ALL_EQUAL));

    // LocalShaderCache Wave32 vs Wave64 key separation
    let cache_dir = std::env::temp_dir().join(format!("al_entry874_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_quad_derivs_wavematch_multiprefix_w32.dxil",
        source_bytes: &w32_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry874-audit",
        device_vendor_id: 0x1002,
        device_id: 0x73DF,
        driver_version: 24_000,
    };
    let key64 = ShaderCacheBytesKeyInput {
        wave_target: WaveTarget::Wave64,
        ..key32.clone()
    };
    assert_ne!(
        LocalShaderCache::compute_bytes_key(&key64).1,
        LocalShaderCache::compute_bytes_key(&key32).1,
        "Wave64 and Wave32 cache keys must differ"
    );
    let miss32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            let report = validate_spirv(&w32_opt)?;
            Ok((w32_opt.len(), w32_opt.clone(), report))
        })
        .expect("cache miss32");
    assert!(!miss32.cache_hit);
    let hit32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            panic!("expected cache hit for Wave32")
        })
        .expect("cache hit32");
    assert!(hit32.cache_hit);
    assert_eq!(hit32.spirv_words, w32_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry874_rdna2_rdna4_wave_audit",
        ShaderStage::Compute,
        [64, 1, 1],
        Vec::new(),
    );
    rdna_mod.blocks = vec![IrBlock {
        id: al_shader::BlockId(0),
        label: "entry".into(),
        ops: vec![
            IrInst {
                result: Some(ValueId(1)),
                ty: IrType::Bool,
                op: IrOp::ConstBool(true),
                stage_tag: StageTag::Shared,
            },
            IrInst {
                result: Some(ValueId(2)),
                ty: IrType::U64,
                op: IrOp::Wave64Ballot { pred: ValueId(1) },
                stage_tag: StageTag::Shared,
            },
            IrInst {
                result: Some(ValueId(3)),
                ty: IrType::U64,
                op: IrOp::Wave64ExecMask,
                stage_tag: StageTag::Shared,
            },
            IrInst {
                result: Some(ValueId(4)),
                ty: IrType::U32,
                op: IrOp::Wave64BallotBitCount { pred: ValueId(1) },
                stage_tag: StageTag::Shared,
            },
        ],
        terminator: IrTerminator::Return,
    }];
    rdna_mod.next_value_id = 5;
    for target in [WaveTarget::Wave32, WaveTarget::Wave64] {
        let mut m = rdna_mod.clone();
        let report = lower_wave64_to_wave32(&mut m, target).expect("lower_wave64_to_wave32");
        assert!(report.wave64_ops_lowered >= 3);
        assert!(report.subgroup_ops_emitted >= 3);
        structurize_cfg(&mut m).expect("structurize_cfg");
        let spv = emit_spirv(&m).expect("emit_spirv after RDNA2/RDNA4 wave lowering");
        validate_spirv(&spv.words).expect("validate_spirv on RDNA2/RDNA4 wave-lowered module");
        run_external_spirv_val(&format!("rdna_ir_{target:?}"), &spv.words);
    }
}

#[test]
fn entry874_dxr11_anyhit_ignore_accept_intersect_chit_miss() {
    let no_local: BTreeMap<u32, u32> = BTreeMap::new();

    // Library 1: RayGen + ProcIntersect + AnyHit (IgnoreHit + AcceptHitAndEndSearch) + ClosestHit + Miss
    let lib1 = load_fixture("lib_6_6_dxr11_anyhit_intersect_chit_miss.dxil");
    let entries1 = inspect_dxil_library_entries(&lib1).expect("inspect DXR lib1");
    let names1: BTreeSet<&str> = entries1.iter().map(|e| e.export_name.as_str()).collect();
    for expected in ["RayGen", "ProcIntersect", "AnyHit", "ClosestHit", "Miss"] {
        assert!(
            names1.contains(expected),
            "missing DXR export {expected}; got {names1:?}"
        );
    }

    let expected_lib1: &[(&str, u32)] = &[
        ("RayGen", EXEC_MODEL_RAY_GEN_KHR),
        ("ProcIntersect", EXEC_MODEL_INTERSECTION_KHR),
        ("AnyHit", EXEC_MODEL_ANY_HIT_KHR),
        ("ClosestHit", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("Miss", EXEC_MODEL_MISS_KHR),
    ];

    for &(export, model) in expected_lib1 {
        let (compiled_a, _) = compile_dxil_library_entry_to_spirv(
            &lib1,
            export,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x1002, 0x73DF, 24_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR export {export} failed: {e}"));
        let (compiled_b, _) = compile_dxil_library_entry_to_spirv(
            &lib1,
            export,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x1002, 0x73DF, 24_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR export {export} repeat failed: {e}"));
        assert_eq!(
            compiled_a.spirv.words, compiled_b.spirv.words,
            "DXR export {export}: lowered SPIR-V must be deterministic"
        );

        let pre = compiled_a.spirv.words;
        validate_spirv(&pre)
            .unwrap_or_else(|e| panic!("validate_spirv pre-opt failed for {export}: {e}"));
        run_external_spirv_val(&format!("dxr1_{export}_pre"), &pre);

        let (opt1, _) = optimize_spirv_with_stats(pre.clone())
            .unwrap_or_else(|e| panic!("spv_opt pass 1 failed for {export}: {e}"));
        validate_spirv(&opt1)
            .unwrap_or_else(|e| panic!("validate_spirv post-opt failed for {export}: {e}"));
        run_external_spirv_val(&format!("dxr1_{export}_post"), &opt1);

        let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
            .unwrap_or_else(|e| panic!("spv_opt pass 2 failed for {export}: {e}"));
        assert_eq!(opt1, opt2, "DXR export {export}: spv_opt fixed point");

        let insts = decode_spv_insts(&opt1);
        assert!(has_entry_model(&insts, model), "{export}: execution model");
        assert!(
            has_cap(&insts, CAP_RAY_TRACING_KHR),
            "{export}: RayTracingKHR"
        );

        match export {
            "RayGen" => {
                assert!(has_op(&insts, OP_TRACE_RAY_KHR), "RayGen: OpTraceRayKHR");
            }
            "ProcIntersect" => {
                assert!(
                    has_op(&insts, OP_REPORT_INTERSECTION_KHR),
                    "ProcIntersect: OpReportIntersectionKHR"
                );
            }
            "AnyHit" => {
                assert!(
                    has_op(&insts, OP_IGNORE_INTERSECTION_KHR),
                    "AnyHit: OpIgnoreIntersectionKHR"
                );
                assert!(
                    has_op(&insts, OP_TERMINATE_RAY_KHR),
                    "AnyHit: OpTerminateRayKHR"
                );
            }
            "ClosestHit" => {
                assert!(
                    has_builtin(&insts, BUILTIN_RAY_TMAX_KHR),
                    "ClosestHit: RayTmaxKHR (RayTCurrent)"
                );
                assert!(
                    has_builtin(&insts, BUILTIN_OBJECT_TO_WORLD_KHR),
                    "ClosestHit: ObjectToWorldKHR"
                );
                assert!(
                    has_builtin(&insts, BUILTIN_WORLD_TO_OBJECT_KHR),
                    "ClosestHit: WorldToObjectKHR"
                );
                assert!(
                    has_cap(&insts, CAP_RAY_QUERY_KHR),
                    "ClosestHit: RayQueryKHR"
                );
                assert!(
                    has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_SBT_OFFSET_KHR),
                    "ClosestHit: OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR"
                );
            }
            "Miss" => {}
            _ => unreachable!(),
        }
    }

    // Library 2: ShadowRayGen + ShadowAnyHit + ShadowClosestHit + ShadowMiss
    let lib2 = load_fixture("lib_6_6_dxr11_anyhit_shadow_accept_ignore.dxil");
    let expected_lib2: &[(&str, u32)] = &[
        ("ShadowRayGen", EXEC_MODEL_RAY_GEN_KHR),
        ("ShadowAnyHit", EXEC_MODEL_ANY_HIT_KHR),
        ("ShadowClosestHit", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("ShadowMiss", EXEC_MODEL_MISS_KHR),
    ];
    for &(export, model) in expected_lib2 {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &lib2,
            export,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x1002, 0x73DF, 24_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR2 export {export} failed: {e}"));
        let pre = compiled.spirv.words;
        validate_spirv(&pre)
            .unwrap_or_else(|e| panic!("validate_spirv pre-opt failed for {export}: {e}"));
        run_external_spirv_val(&format!("dxr2_{export}_pre"), &pre);

        let (opt, _) = optimize_spirv_with_stats(pre)
            .unwrap_or_else(|e| panic!("spv_opt failed for {export}: {e}"));
        validate_spirv(&opt)
            .unwrap_or_else(|e| panic!("validate_spirv post-opt failed for {export}: {e}"));
        run_external_spirv_val(&format!("dxr2_{export}_post"), &opt);

        let insts = decode_spv_insts(&opt);
        assert!(has_entry_model(&insts, model), "{export}: execution model");
        if export == "ShadowAnyHit" {
            assert!(has_op(&insts, OP_IGNORE_INTERSECTION_KHR));
            assert!(has_op(&insts, OP_TERMINATE_RAY_KHR));
        }
    }
}

#[test]
fn entry874_atomic64_minmax_bitwise_and_bitfield_ops() {
    let (a1_pre, a1_opt) = lower_and_audit(
        "cs_6_6_atomic64_minmax_bitwise_bab_tex2d.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("a1_pre", &a1_pre), ("a1_post", &a1_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(has_cap(&insts, CAP_INT64_ATOMICS), "{tag}: Int64Atomics");
        assert!(
            has_cap(&insts, CAP_INT64_IMAGE_EXT),
            "{tag}: Int64ImageEXT for RWTexture2D<uint64_t>"
        );
        assert!(
            has_op(&insts, OP_IMAGE_TEXEL_POINTER),
            "{tag}: OpImageTexelPointer"
        );
        assert!(has_op(&insts, OP_ATOMIC_UMIN), "{tag}: OpAtomicUMin");
        assert!(has_op(&insts, OP_ATOMIC_UMAX), "{tag}: OpAtomicUMax");
        assert!(has_op(&insts, OP_ATOMIC_AND), "{tag}: OpAtomicAnd");
        assert!(has_op(&insts, OP_ATOMIC_OR), "{tag}: OpAtomicOr");
        assert!(has_op(&insts, OP_ATOMIC_XOR), "{tag}: OpAtomicXor");
    }

    let (b1_pre, b1_opt) = lower_and_audit(
        "cs_6_6_bitfield_bfe_bfi_firstbit_rev_cnt.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("b1_pre", &b1_pre), ("b1_post", &b1_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(has_cap(&insts, CAP_INT64_ATOMICS), "{tag}: Int64Atomics");
        assert!(has_op(&insts, OP_BIT_REVERSE), "{tag}: OpBitReverse");
        assert!(has_op(&insts, OP_BIT_COUNT), "{tag}: OpBitCount");
        assert!(
            has_glsl_ext(&insts, GLSL_FIND_U_MSB),
            "{tag}: FindUMsb (firstbithigh unsigned)"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_FIND_S_MSB),
            "{tag}: FindSMsb (firstbithigh signed)"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_FIND_I_LSB),
            "{tag}: FindILsb (firstbitlow)"
        );
        assert!(has_op(&insts, OP_ATOMIC_SMIN), "{tag}: OpAtomicSMin");
        assert!(has_op(&insts, OP_ATOMIC_SMAX), "{tag}: OpAtomicSMax");
        assert!(has_op(&insts, OP_ATOMIC_UMIN), "{tag}: OpAtomicUMin");
    }
}

#[test]
fn entry874_snorm_unorm_buf_tex1darr_tex3d_samplegrad_clamp() {
    let (ps1_pre, ps1_opt) = lower_and_audit(
        "ps_6_6_snorm_unorm_buf_tex1darr_tex3d_grad_clamp.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps1_pre", &ps1_pre), ("ps1_post", &ps1_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            count_storage_buffer_vars(&insts) >= 2,
            "{tag}: StorageBuffer bindings for Buffer<snorm/unorm float4>"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLED_1D),
            "{tag}: Sampled1D for Texture1DArray"
        );
        assert!(
            has_cap(&insts, CAP_MIN_LOD),
            "{tag}: MinLod for SampleGrad clamp"
        );
        assert!(
            has_sample_grad_with_clamp(&insts),
            "{tag}: OpImageSampleExplicitLod with Grad + MinLod"
        );
    }

    let (cs1_pre, cs1_opt) = lower_and_audit(
        "cs_6_6_snorm_unorm_buf_tex3d_samplegrad_clamp.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("cs1_pre", &cs1_pre), ("cs1_post", &cs1_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            count_storage_buffer_vars(&insts) >= 3,
            "{tag}: StorageBuffer bindings for Buffer<snorm/unorm float4> + RWStructuredBuffer"
        );
        assert!(has_cap(&insts, CAP_SAMPLED_1D), "{tag}: Sampled1D");
        assert!(has_cap(&insts, CAP_MIN_LOD), "{tag}: MinLod");
        assert!(
            has_sample_grad_with_clamp(&insts),
            "{tag}: OpImageSampleExplicitLod with Grad + MinLod"
        );
    }

    let (ps2_pre, ps2_opt) = lower_and_audit(
        "ps_6_6_tex1darr_tex3d_samplegrad_eval_helper.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps2_pre", &ps2_pre), ("ps2_post", &ps2_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            count_storage_buffer_vars(&insts) >= 2,
            "{tag}: StorageBuffer bindings for Buffer<snorm/unorm float4>"
        );
        assert!(has_cap(&insts, CAP_SAMPLED_1D), "{tag}: Sampled1D");
        assert!(has_cap(&insts, CAP_MIN_LOD), "{tag}: MinLod");
        assert!(
            has_sample_grad_with_clamp(&insts),
            "{tag}: OpImageSampleExplicitLod with Grad + MinLod"
        );
    }
}

#[test]
fn entry874_fuzz_1000_dxil_spv_opt_validator_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry874_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let single_stage_fixtures = [
                "ps_6_6_helperlane_eval_attr_derivs.dxil",
                "ps_6_6_helperlane_discard_fine_coarse_mrt.dxil",
                "cs_6_6_quad_derivs_wavematch_multiprefix_w32.dxil",
                "cs_6_6_quad_derivs_wavematch_multiprefix_w64.dxil",
                "cs_6_6_wavematch_multiprefix_u64_f32_allequal.dxil",
                "cs_6_6_atomic64_minmax_bitwise_bab_tex2d.dxil",
                "cs_6_6_bitfield_bfe_bfi_firstbit_rev_cnt.dxil",
                "ps_6_6_snorm_unorm_buf_tex1darr_tex3d_grad_clamp.dxil",
                "cs_6_6_snorm_unorm_buf_tex3d_samplegrad_clamp.dxil",
                "ps_6_6_tex1darr_tex3d_samplegrad_eval_helper.dxil",
            ];
            let dxr_fixtures = [
                ("lib_6_6_dxr11_anyhit_intersect_chit_miss.dxil", "AnyHit"),
                (
                    "lib_6_6_dxr11_anyhit_shadow_accept_ignore.dxil",
                    "ShadowClosestHit",
                ),
            ];

            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(12);
            let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(12);

            for name in single_stage_fixtures {
                let bytes = load_fixture(name);
                let c = parse_dxbc_container(&bytes).expect("seed parse");
                let lowered =
                    lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
                dxil_corpus.push(bytes);
                spv_corpus.push(lowered.spirv.words);
            }
            let no_local: BTreeMap<u32, u32> = BTreeMap::new();
            for (name, export) in dxr_fixtures {
                let bytes = load_fixture(name);
                let (compiled, _) = compile_dxil_library_entry_to_spirv(
                    &bytes,
                    export,
                    &no_local,
                    WaveTarget::Wave64,
                    None,
                    (0x1002, 0x73DF, 24_000),
                    None,
                )
                .expect("seed DXR lower");
                dxil_corpus.push(bytes);
                spv_corpus.push(compiled.spirv.words);
            }
            assert_eq!(dxil_corpus.len(), 12);
            assert_eq!(spv_corpus.len(), 12);

            let mut state: u64 = 0x8740_CAFE_BABE_1337;
            let mut next_u64 = || -> u64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };

            let mut dxbc_ok = 0usize;
            let mut lower_ok = 0usize;
            let mut opt_ok = 0usize;
            let mut spv_mut_ok = 0usize;

            // 750 DXIL mutations -> parse_dxbc_container -> PSV0 -> reflection -> lower -> spv_opt -> validate_spirv
            for case_idx in 0..750usize {
                let idx = case_idx % dxil_corpus.len();
                let mut buf = dxil_corpus[idx].clone();
                let mode = next_u64() % 6;
                match mode {
                    0 => {
                        let pos = (next_u64() as usize) % buf.len();
                        buf[pos] ^= 1u8 << (next_u64() % 8);
                    }
                    1 => {
                        let start = 32usize.min(buf.len().saturating_sub(1));
                        let span = buf.len().saturating_sub(start).max(1);
                        let pos = start + ((next_u64() as usize) % span);
                        let count = 1 + ((next_u64() as usize) % 8);
                        for i in 0..count {
                            if pos + i < buf.len() {
                                buf[pos + i] = (next_u64() & 0xFF) as u8;
                            }
                        }
                    }
                    2 => {
                        let new_len = (next_u64() as usize) % buf.len().max(1);
                        buf.truncate(new_len);
                    }
                    3 => {
                        if buf.len() >= 40 {
                            let pos = 20 + ((next_u64() as usize) % 20);
                            buf[pos] = buf[pos].wrapping_add((next_u64() & 0x7F) as u8);
                        }
                    }
                    4 => {
                        let extra = 1 + ((next_u64() as usize) % 64);
                        for _ in 0..extra {
                            buf.push((next_u64() & 0xFF) as u8);
                        }
                    }
                    _ => {
                        if buf.len() >= 64 {
                            let a = 32 + (((next_u64() as usize) % (buf.len() - 36)) & !3);
                            let b = 32 + (((next_u64() as usize) % (buf.len() - 36)) & !3);
                            for k in 0..4 {
                                buf.swap(a + k, b + k);
                            }
                        }
                    }
                }

                if let Ok(container) = parse_dxbc_container(&buf) {
                    dxbc_ok += 1;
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
                    if idx >= 10 {
                        let _ = inspect_dxil_library_entries(&buf);
                        let export = if idx == 10 {
                            "AnyHit"
                        } else {
                            "ShadowClosestHit"
                        };
                        if let Ok((compiled, _)) = compile_dxil_library_entry_to_spirv(
                            &buf,
                            export,
                            &no_local,
                            wave,
                            None,
                            (0x1002, 0x73DF, 24_000),
                            None,
                        ) {
                            lower_ok += 1;
                            let _ = validate_spirv(&compiled.spirv.words);
                            if let Ok((opt, _)) = optimize_spirv_with_stats(compiled.spirv.words) {
                                opt_ok += 1;
                                let _ = validate_spirv(&opt);
                            }
                        }
                    } else if let Ok(lowered) =
                        lower_dxbc_to_spirv(&container, "fuzz874", wave, None)
                    {
                        lower_ok += 1;
                        let _ = validate_spirv(&lowered.spirv.words);
                        if let Ok((opt, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                            opt_ok += 1;
                            let _ = validate_spirv(&opt);
                        }
                    }
                }
            }

            // 250 direct SPIR-V mutations -> validate_spirv -> spv_opt -> validate_spirv
            for case_idx in 0..250usize {
                let mut words = spv_corpus[case_idx % spv_corpus.len()].clone();
                let mode = next_u64() % 5;
                match mode {
                    0 => {
                        if words.len() > 5 {
                            let pos = 5 + ((next_u64() as usize) % (words.len() - 5));
                            words[pos] ^= 1u32 << (next_u64() % 32);
                        }
                    }
                    1 => {
                        let pos = (next_u64() as usize) % words.len().min(5);
                        words[pos] = next_u64() as u32;
                    }
                    2 => {
                        let new_len = (next_u64() as usize) % words.len().max(1);
                        words.truncate(new_len);
                    }
                    3 => {
                        if words.len() > 6 {
                            let pos = 5 + ((next_u64() as usize) % (words.len() - 5));
                            words[pos] = 0;
                        }
                    }
                    _ => {
                        words.push(next_u64() as u32);
                        words.push(next_u64() as u32);
                    }
                }

                let _ = validate_spirv(&words);
                if let Ok((opt, _)) = optimize_spirv_with_stats(words) {
                    spv_mut_ok += 1;
                    let _ = validate_spirv(&opt);
                }
            }

            assert!(
                dxbc_ok > 0,
                "expected at least some mutated DXBC containers to parse"
            );
            println!(
                "entry874_fuzz_1000_1mib: dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB fuzzer thread");
    handle.join().expect("1 MiB fuzzer thread must not panic");
}
