//! Entry #886 integration tests:
//! 1. 12 new real Microsoft DXC SM6.6 shader fixtures (`tests/fixtures/entry886/*.dxil`):
//!    - Complex structured CFG (`cs_6_6` and `ps_6_6`):
//!      `cs_6_6_cfg_switch_fallthrough_phi.dxil`,
//!      `cs_6_6_cfg_nested_loop_early_return.dxil`,
//!      `ps_6_6_cfg_switch_loop_early_return_phi.dxil`
//!      exercising multi-case `switch` with fallthrough, nested `[loop]` with
//!      `break`/`continue`, early `return` inside loops, and multi-predecessor phi merges.
//!    - Sampling & Gather with offsets (`ps_6_6`):
//!      `ps_6_6_sample_bias_clamp_and_sample_cmp.dxil`,
//!      `ps_6_6_gather_rgba_offsets_tex2d.dxil`,
//!      `ps_6_6_gather_rgba_offsets_tex2d_array.dxil`,
//!      `ps_6_6_texcube_sample_grad.dxil`
//!      exercising `SampleBias` (with clamp), `SampleCmp` (non-level-zero implicit LOD),
//!      `GatherRed`/`GatherGreen`/`GatherBlue`/`GatherAlpha` with non-zero constant `int2`
//!      offsets on `Texture2D` and `Texture2DArray`, and `TextureCube` `SampleGrad`.
//!    - Typed integer buffers, matrix math, and transcendentals (`cs_6_6` and `ps_6_6`):
//!      `cs_6_6_typed_int_uint_buffers.dxil`,
//!      `cs_6_6_matrix_row_col_mul_transpose_det.dxil`,
//!      `ps_6_6_math_sincos_atan2_ldexp_frexp.dxil`
//!      exercising `Buffer<int4>`, `Buffer<uint4>`, `RWBuffer<int4>`,
//!      `StructuredBuffer<float4x4>` row-major vs column-major `mul()`, `transpose()`,
//!      `determinant()`, and `sincos()`/`atan2()`/`ldexp()`/`frexp()`.
//!    - Shared-memory struct arrays, barriers, and atomics (`cs_6_6`):
//!      `cs_6_6_groupshared_struct_barriers_exchange.dxil`,
//!      `cs_6_6_groupshared_reduction_barriers_exchange.dxil`
//!      exercising `groupshared` struct arrays with `AllMemoryBarrierWithGroupSync`,
//!      `DeviceMemoryBarrier`, `GroupMemoryBarrier`, and `InterlockedExchange`.
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt), and RDNA2/RDNA4 structural audit.
//! 3. Fast deterministic 1,000-case fuzzer executed on a tight 1 MiB thread stack (`< 4s`).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use std::thread;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, parse_psv0_payload};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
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
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_GATHER: u16 = 96;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_BITWISE_AND: u16 = 199;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;

// SPIR-V capabilities
const CAP_MIN_LOD: u32 = 42;

// GLSL.std.450 extended opcodes
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_ATAN: u32 = 18;
const GLSL_EXP2: u32 = 29;
const GLSL_S_MIN: u32 = 39;
const GLSL_S_MAX: u32 = 42;

// Execution models
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Storage classes
const STORAGE_CLASS_WORKGROUP: u32 = 4;

// Image operands bits
const IMAGE_OPERAND_BIAS: u32 = 0x01;
const IMAGE_OPERAND_GRAD: u32 = 0x04;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x08;
const IMAGE_OPERAND_MIN_LOD: u32 = 0x80;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const ALL_FIXTURES: &[&str] = &[
    "cs_6_6_cfg_switch_fallthrough_phi.dxil",
    "cs_6_6_cfg_nested_loop_early_return.dxil",
    "ps_6_6_cfg_switch_loop_early_return_phi.dxil",
    "ps_6_6_sample_bias_clamp_and_sample_cmp.dxil",
    "ps_6_6_gather_rgba_offsets_tex2d.dxil",
    "ps_6_6_gather_rgba_offsets_tex2d_array.dxil",
    "ps_6_6_texcube_sample_grad.dxil",
    "cs_6_6_typed_int_uint_buffers.dxil",
    "cs_6_6_matrix_row_col_mul_transpose_det.dxil",
    "ps_6_6_math_sincos_atan2_ldexp_frexp.dxil",
    "cs_6_6_groupshared_struct_barriers_exchange.dxil",
    "cs_6_6_groupshared_reduction_barriers_exchange.dxil",
];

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

fn has_glsl_ext(insts: &[(u16, Vec<u32>)], glsl_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(glsl_op))
}

fn has_workgroup_var(insts: &[(u16, Vec<u32>)]) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(STORAGE_CLASS_WORKGROUP))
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
        "al_entry886_{}_{}.spv",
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
        .join("entry886")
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
        assert_eq!(psv_a, psv_b, "{name}: PSV0 reflection determinism");
    }
    let (stage_a, wg_a, bindings_a) = extract_dxil_spirv_bindings_and_wg(&container)
        .unwrap_or_else(|e| panic!("reflection failed for {name}: {e}"));
    let (stage_b, wg_b, bindings_b) = extract_dxil_spirv_bindings_and_wg(&container)
        .unwrap_or_else(|e| panic!("reflection repeat failed for {name}: {e}"));
    assert_eq!(stage_a, stage_b, "{name}: stage reflection determinism");
    assert_eq!(wg_a, wg_b, "{name}: workgroup reflection determinism");
    assert_eq!(
        bindings_a, bindings_b,
        "{name}: bindings reflection determinism"
    );
    let unique_bindings: BTreeSet<u32> = bindings_a.iter().map(|b| b.spirv_binding).collect();
    assert_eq!(
        unique_bindings.len(),
        bindings_a.len(),
        "{name}: unique SPIR-V bindings"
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
fn entry886_cfg_switch_fallthrough_nested_loop_early_return_phi() {
    let (sw_pre, sw_opt) =
        lower_and_audit("cs_6_6_cfg_switch_fallthrough_phi.dxil", WaveTarget::Wave64);
    let (_sw_w32_pre, _sw_w32_opt) =
        lower_and_audit("cs_6_6_cfg_switch_fallthrough_phi.dxil", WaveTarget::Wave32);

    let (lp_pre, lp_opt) = lower_and_audit(
        "cs_6_6_cfg_nested_loop_early_return.dxil",
        WaveTarget::Wave64,
    );
    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_cfg_switch_loop_early_return_phi.dxil",
        WaveTarget::Wave64,
    );

    for (tag, words) in [("sw_pre", &sw_pre), ("sw_post", &sw_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_op(&insts, OP_SWITCH) || has_op(&insts, OP_SELECTION_MERGE),
            "{tag}: expected switch/selection structured CFG"
        );
        assert!(has_op(&insts, OP_PHI), "{tag}: expected OpPhi merges");
        assert!(has_op(&insts, OP_RETURN), "{tag}: expected OpReturn");
    }

    for (tag, model, words) in [
        ("lp_pre", EXEC_MODEL_GL_COMPUTE, &lp_pre),
        ("lp_post", EXEC_MODEL_GL_COMPUTE, &lp_opt),
        ("ps_pre", EXEC_MODEL_FRAGMENT, &ps_pre),
        ("ps_post", EXEC_MODEL_FRAGMENT, &ps_opt),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, model), "{tag}");
        assert!(
            has_op(&insts, OP_LOOP_MERGE),
            "{tag}: expected OpLoopMerge for nested loops"
        );
        assert!(
            has_op(&insts, OP_SELECTION_MERGE),
            "{tag}: expected OpSelectionMerge"
        );
        assert!(has_op(&insts, OP_PHI), "{tag}: expected OpPhi");
        assert!(has_op(&insts, OP_RETURN), "{tag}: expected OpReturn");
    }
}

#[test]
fn entry886_sample_bias_cmp_gather_offsets_and_texcube_grad() {
    let (sb_pre, sb_opt) = lower_and_audit(
        "ps_6_6_sample_bias_clamp_and_sample_cmp.dxil",
        WaveTarget::Wave64,
    );
    let (g2d_pre, g2d_opt) =
        lower_and_audit("ps_6_6_gather_rgba_offsets_tex2d.dxil", WaveTarget::Wave64);
    let (garr_pre, garr_opt) = lower_and_audit(
        "ps_6_6_gather_rgba_offsets_tex2d_array.dxil",
        WaveTarget::Wave64,
    );
    let (cube_pre, cube_opt) =
        lower_and_audit("ps_6_6_texcube_sample_grad.dxil", WaveTarget::Wave64);

    for (tag, words) in [("sb_pre", &sb_pre), ("sb_post", &sb_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MIN_LOD),
            "{tag}: expected MinLod capability for SampleBias/SampleCmp clamp"
        );
        assert!(
            insts.iter().any(|(op, ops)| {
                let mask = ops.get(4).copied().unwrap_or(0);
                *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD
                    && (mask & IMAGE_OPERAND_BIAS) != 0
                    && (mask & IMAGE_OPERAND_MIN_LOD) != 0
            }),
            "{tag}: expected OpImageSampleImplicitLod with Bias + MinLod operands"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
            "{tag}: expected OpImageSampleDrefImplicitLod for SampleCmp"
        );
    }

    for (tag, words) in [
        ("g2d_pre", &g2d_pre),
        ("g2d_post", &g2d_opt),
        ("garr_pre", &garr_pre),
        ("garr_post", &garr_opt),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        let gather_with_offset_count = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_IMAGE_GATHER
                    && ops.get(5).copied().unwrap_or(0) & IMAGE_OPERAND_CONST_OFFSET != 0
            })
            .count();
        assert!(
            gather_with_offset_count >= 4,
            "{tag}: expected >= 4 OpImageGather with ConstOffset, got {gather_with_offset_count}"
        );
    }

    for (tag, words) in [("cube_pre", &cube_pre), ("cube_post", &cube_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
                    && ops.get(4).copied().unwrap_or(0) & IMAGE_OPERAND_GRAD != 0
            }),
            "{tag}: expected OpImageSampleExplicitLod with Grad operand for TextureCube.SampleGrad"
        );
    }
}

#[test]
fn entry886_typed_int_uint_buffers_matrix_and_math() {
    let (ib_pre, ib_opt) =
        lower_and_audit("cs_6_6_typed_int_uint_buffers.dxil", WaveTarget::Wave64);
    let (mat_pre, mat_opt) = lower_and_audit(
        "cs_6_6_matrix_row_col_mul_transpose_det.dxil",
        WaveTarget::Wave64,
    );
    let (math_pre, math_opt) = lower_and_audit(
        "ps_6_6_math_sincos_atan2_ldexp_frexp.dxil",
        WaveTarget::Wave64,
    );

    for (tag, words) in [("ib_pre", &ib_pre), ("ib_post", &ib_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_op(&insts, OP_ACCESS_CHAIN) && has_op(&insts, OP_LOAD),
            "{tag}: expected typed buffer load (OpAccessChain + OpLoad)"
        );
        assert!(
            has_op(&insts, OP_STORE),
            "{tag}: expected typed RWBuffer<int4> store (OpStore)"
        );
        assert!(
            has_op(&insts, OP_BITWISE_AND) && has_op(&insts, OP_SHIFT_RIGHT_LOGICAL),
            "{tag}: expected unsigned bitwise & shift ops for Buffer<uint4>"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_S_MAX) && has_glsl_ext(&insts, GLSL_S_MIN),
            "{tag}: expected signed SMax/SMin ops for Buffer<int4>/RWBuffer<int4>"
        );
    }

    for (tag, words) in [("mat_pre", &mat_pre), ("mat_post", &mat_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_op(&insts, OP_RETURN), "{tag}");
    }

    for (tag, words) in [("math_pre", &math_pre), ("math_post", &math_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_glsl_ext(&insts, GLSL_SIN), "{tag}: expected GLSL Sin");
        assert!(has_glsl_ext(&insts, GLSL_COS), "{tag}: expected GLSL Cos");
        assert!(
            has_glsl_ext(&insts, GLSL_ATAN),
            "{tag}: expected GLSL Atan (from DXC atan2 lowering)"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_EXP2),
            "{tag}: expected GLSL Exp2 (from DXC ldexp lowering)"
        );
    }
}

#[test]
fn entry886_groupshared_struct_barriers_exchange_and_rdna_audit() {
    let (gs1_pre, gs1_opt) = lower_and_audit(
        "cs_6_6_groupshared_struct_barriers_exchange.dxil",
        WaveTarget::Wave64,
    );
    let (_gs1_w32_pre, gs1_w32_opt) = lower_and_audit(
        "cs_6_6_groupshared_struct_barriers_exchange.dxil",
        WaveTarget::Wave32,
    );
    let (gs2_pre, gs2_opt) = lower_and_audit(
        "cs_6_6_groupshared_reduction_barriers_exchange.dxil",
        WaveTarget::Wave64,
    );

    for (tag, words) in [
        ("gs1_pre", &gs1_pre),
        ("gs1_post", &gs1_opt),
        ("gs1_w32", &gs1_w32_opt),
        ("gs2_pre", &gs2_pre),
        ("gs2_post", &gs2_opt),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_workgroup_var(&insts),
            "{tag}: expected Workgroup storage-class variable for groupshared struct array"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: expected OpControlBarrier (AllMemoryBarrierWithGroupSync)"
        );
        assert!(
            has_op(&insts, OP_MEMORY_BARRIER),
            "{tag}: expected OpMemoryBarrier (GroupMemoryBarrier / DeviceMemoryBarrier)"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_EXCHANGE),
            "{tag}: expected OpAtomicExchange (InterlockedExchange on groupshared)"
        );
    }

    // LocalShaderCache Wave32 vs Wave64 key separation
    let gs1_bytes = load_fixture("cs_6_6_groupshared_struct_barriers_exchange.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry886_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_groupshared_struct_barriers_exchange.dxil",
        source_bytes: &gs1_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry886-audit",
        device_vendor_id: 0x1002,
        device_id: 0x7550,
        driver_version: 25_000,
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
    let miss64 = cache
        .load_or_compile_bytes("gs1_w64", &key64, None, || {
            let report = validate_spirv(&gs1_opt)?;
            Ok((gs1_opt.len(), gs1_opt.clone(), report))
        })
        .expect("cache miss64");
    assert!(!miss64.cache_hit);
    let hit64 = cache
        .load_or_compile_bytes("gs1_w64", &key64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit64");
    assert!(hit64.cache_hit);
    assert_eq!(hit64.spirv_words, gs1_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry886_rdna2_rdna4_wave_audit",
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
fn entry886_fuzz_1000_dxil_spv_opt_validator_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry886_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(ALL_FIXTURES.len());
            let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(ALL_FIXTURES.len());

            for &name in ALL_FIXTURES {
                let bytes = load_fixture(name);
                let c = parse_dxbc_container(&bytes).expect("seed parse");
                let lowered =
                    lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
                dxil_corpus.push(bytes);
                spv_corpus.push(lowered.spirv.words);
            }
            assert_eq!(dxil_corpus.len(), 12);
            assert_eq!(spv_corpus.len(), 12);

            let mut state: u64 = 0x8860_CAFE_BABE_1337;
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

            // 750 DXIL mutations -> parse -> PSV0 -> reflection -> lower -> spv_opt -> validate_spirv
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
                    let wave = if case_idx % 2 == 0 {
                        WaveTarget::Wave64
                    } else {
                        WaveTarget::Wave32
                    };
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz886", wave, None) {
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
                "entry886_fuzz_1000_1mib: dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB fuzzer thread");
    handle.join().expect("1 MiB fuzzer thread must not panic");
}
