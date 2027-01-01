//! Entry #866 integration tests:
//! 1. 12 real Microsoft DXC SM6.6 shader fixtures covering modern D3D12 patterns:
//!    - `cs_6_6_bindless_nonuniform_rwtex_sampler` and `ps_6_6_bindless_nonuniform_cubemap_mrt`:
//!      SM6.6 Dynamic Resources (`ResourceDescriptorHeap[i]` + `SamplerDescriptorHeap[j]`) with
//!      `NonUniformResourceIndex` in both compute and pixel shaders.
//!    - `cs_6_6_fp16_int16_structbuf_arith_casts` and `ps_6_6_fp16_int16_shading_casts`:
//!      16-bit native types (`-enable-16bit-types`: `float16_t4`, `uint16_t`, `int16_t` math,
//!      casts, and structured buffer load/store).
//!    - `ps_6_6_quad_read_lane_across_wave_bits`, `cs_6_6_quad_wave32_prefix_bitops`, and
//!      `cs_6_6_quad_wave64_prefix_bitops`: Quad wave intrinsics (`QuadReadLaneAt`,
//!      `QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal`) + `WaveActiveBitAnd` /
//!      `WaveActiveBitOr` / `WaveActiveBitXor` + `WavePrefixCountBits`, plus Wave32 vs Wave64
//!      `LocalShaderCache` key separation and RDNA2/RDNA4 Wave64 -> Wave32 lowering audit.
//!    - `ps_6_6_shadow_samplecmp_gathercmp_2darray` and
//!      `ps_6_6_shadow_cubearray_samplecmp_gather`: Shadow-map and depth comparisons
//!      (`SampleCmpLevelZero`, `SampleCmp`, `GatherCmpRed`, `GatherCmp`, `TextureCubeArray`).
//!    - `cs_6_6_atomic64_cas_rw_bab_unaligned` and `cs_6_6_atomic32_64_compare_exchange_store`:
//!      64-bit integer atomics, 32-bit/64-bit `InterlockedCompareExchange` /
//!      `InterlockedCompareStore`, and `RWByteAddressBuffer` unaligned loads/stores.
//!    - `ps_6_6_mrt4_coverage_inout_discard_frontface`: 4-MRT pixel shader with `SV_Coverage`
//!      input + output (`SampleMask`), `discard` / `clip`, and `SV_IsFrontFace`.
//! 2. PSV0/reflection determinism, bit-identical SPIR-V emission, `spv_opt` fixed-point
//!    idempotence, internal `validate_spirv`, external Khronos `spirv-val --target-env vulkan1.2`
//!    on pre-opt and post-opt SPIR-V, and RDNA2/RDNA4 structural/wave audit.
//! 3. Fast deterministic 1,000-case fuzzer mutating all 12 DXIL fixtures and lowered SPIR-V
//!    modules through parsing, reflection, lowering, `spv_opt`, and `validate_spirv`.

use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, parse_psv0_payload};
use al_shader::dxil::{extract_dxil_spirv_bindings_and_wg, extract_dxil_wave_size};
use al_shader::ir::{
    IrBlock, IrInst, IrOp, IrTerminator, IrType, ShaderModule, ShaderStage, StageTag, ValueId,
};
use al_shader::passes::{lower_wave64_to_wave32, structurize_cfg, WaveTarget};
use al_shader::spirv::{emit_spirv, validate_spirv};
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_IADD: u16 = 234;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_FADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;

// SPIR-V capabilities
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_INT64_IMAGE_EXT: u32 = 5016;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

// Storage classes
const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_OUTPUT: u32 = 3;

// Execution models
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_NON_UNIFORM: u32 = 5300;

const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_MASK: u32 = 20;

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

fn has_deco(insts: &[(u16, Vec<u32>)], deco: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE && ops.get(1).copied() == Some(deco))
            || (*op == OP_MEMBER_DECORATE && ops.get(2).copied() == Some(deco))
    })
}

fn has_deco_val(insts: &[(u16, Vec<u32>)], deco: u32, val: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(deco) && ops.get(2).copied() == Some(val)
    })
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

fn has_builtin_in_storage_class(
    insts: &[(u16, Vec<u32>)],
    builtin: u32,
    storage_class: u32,
) -> bool {
    insts.iter().any(|(op, ops)| {
        if *op != OP_VARIABLE || ops.get(2).copied() != Some(storage_class) {
            return false;
        }
        let Some(var_id) = ops.get(1).copied() else {
            return false;
        };
        insts.iter().any(|(dop, dops)| {
            *dop == OP_DECORATE
                && dops.first().copied() == Some(var_id)
                && dops.get(1).copied() == Some(DEC_BUILTIN)
                && dops.get(2).copied() == Some(builtin)
        })
    })
}

fn has_type_width(insts: &[(u16, Vec<u32>)], type_op: u16, width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == type_op && ops.get(1).copied() == Some(width))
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
        "al_entry866_{}_{}.spv",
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
        .join("entry866")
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
fn entry866_bindless_nonuniform_compute_and_pixel() {
    let (cs_pre, cs_opt) = lower_and_audit(
        "cs_6_6_bindless_nonuniform_rwtex_sampler.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("cs_pre", &cs_pre), ("cs_post", &cs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: RuntimeDescriptorArray"
        );
        assert!(
            has_cap(&insts, CAP_SHADER_NON_UNIFORM),
            "{tag}: ShaderNonUniform"
        );
        assert!(has_deco(&insts, DEC_NON_UNIFORM), "{tag}: NonUniform");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: OpImageSampleExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: bindless OpImageSampleDrefExplicitLod"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_FADD),
            "{tag}: OpGroupNonUniformFAdd"
        );
    }

    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_bindless_nonuniform_cubemap_mrt.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: RuntimeDescriptorArray"
        );
        assert!(
            has_cap(&insts, CAP_SHADER_NON_UNIFORM),
            "{tag}: ShaderNonUniform"
        );
        assert!(has_deco(&insts, DEC_NON_UNIFORM), "{tag}: NonUniform");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: OpImageSampleImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: OpImageSampleExplicitLod"
        );
    }
}

#[test]
fn entry866_fp16_int16_math_casts_and_structbuf() {
    let (cs_pre, cs_opt) = lower_and_audit(
        "cs_6_6_fp16_int16_structbuf_arith_casts.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("cs_pre", &cs_pre), ("cs_post", &cs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(
            has_type_width(&insts, OP_TYPE_FLOAT, 16),
            "{tag}: OpTypeFloat 16"
        );
        assert!(
            has_type_width(&insts, OP_TYPE_INT, 16),
            "{tag}: OpTypeInt 16"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: FP16 OpGroupNonUniformQuadSwap"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_FADD),
            "{tag}: FP16 OpGroupNonUniformFAdd"
        );
    }

    let (ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_fp16_int16_shading_casts.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(
            has_type_width(&insts, OP_TYPE_FLOAT, 16),
            "{tag}: OpTypeFloat 16"
        );
    }
}

#[test]
fn entry866_quad_intrinsics_wave_bitops_and_rdna2_audit() {
    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_quad_read_lane_across_wave_bits.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST),
            "{tag}: OpGroupNonUniformQuadBroadcast"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: OpGroupNonUniformQuadSwap"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_AND),
            "{tag}: OpGroupNonUniformBitwiseAnd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_OR),
            "{tag}: OpGroupNonUniformBitwiseOr"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_XOR),
            "{tag}: OpGroupNonUniformBitwiseXor"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: OpGroupNonUniformBallotBitCount"
        );
    }

    let w32_bytes = load_fixture("cs_6_6_quad_wave32_prefix_bitops.dxil");
    let w32_container = parse_dxbc_container(&w32_bytes).expect("parse w32");
    assert_eq!(
        extract_dxil_wave_size(&w32_container).expect("wave size w32"),
        Some(32)
    );
    let w64_bytes = load_fixture("cs_6_6_quad_wave64_prefix_bitops.dxil");
    let w64_container = parse_dxbc_container(&w64_bytes).expect("parse w64");
    assert_eq!(
        extract_dxil_wave_size(&w64_container).expect("wave size w64"),
        Some(64)
    );

    let (_w32_pre, w32_opt) =
        lower_and_audit("cs_6_6_quad_wave32_prefix_bitops.dxil", WaveTarget::Wave32);
    let (_w64_pre, w64_opt) =
        lower_and_audit("cs_6_6_quad_wave64_prefix_bitops.dxil", WaveTarget::Wave64);
    for (tag, words) in [("w32_opt", &w32_opt), ("w64_opt", &w64_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST),
            "{tag}: OpGroupNonUniformQuadBroadcast"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: OpGroupNonUniformQuadSwap"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_AND),
            "{tag}: OpGroupNonUniformBitwiseAnd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_OR),
            "{tag}: OpGroupNonUniformBitwiseOr"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_XOR),
            "{tag}: OpGroupNonUniformBitwiseXor"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: OpGroupNonUniformBallotBitCount"
        );
    }

    // LocalShaderCache Wave32 vs Wave64 key separation
    let cache_dir = std::env::temp_dir().join(format!("al_entry866_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_quad_wave32_prefix_bitops.dxil",
        source_bytes: &w32_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry866-audit",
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
        "entry866_rdna2_wave_audit",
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
        let spv = emit_spirv(&m).expect("emit_spirv after RDNA2 wave lowering");
        validate_spirv(&spv.words).expect("validate_spirv on RDNA2 wave-lowered module");
        run_external_spirv_val(&format!("rdna2_ir_{target:?}"), &spv.words);
    }
}

#[test]
fn entry866_shadow_samplecmp_gathercmp_and_cubearray() {
    let (s2d_pre, s2d_opt) = lower_and_audit(
        "ps_6_6_shadow_samplecmp_gathercmp_2darray.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("s2d_pre", &s2d_pre), ("s2d_post", &s2d_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: OpImageSampleDrefExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
            "{tag}: OpImageSampleDrefImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_DREF_GATHER),
            "{tag}: OpImageDrefGather"
        );
    }

    let (cube_pre, cube_opt) = lower_and_audit(
        "ps_6_6_shadow_cubearray_samplecmp_gather.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("cube_pre", &cube_pre), ("cube_post", &cube_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SAMPLED_CUBE_ARRAY),
            "{tag}: SampledCubeArray"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: OpImageSampleDrefExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_DREF_GATHER),
            "{tag}: OpImageDrefGather"
        );
    }
}

#[test]
fn entry866_atomic64_cas_and_rw_bab_unaligned() {
    let (a1_pre, a1_opt) = lower_and_audit(
        "cs_6_6_atomic64_cas_rw_bab_unaligned.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("a1_pre", &a1_pre), ("a1_post", &a1_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(has_cap(&insts, CAP_INT64_ATOMICS), "{tag}: Int64Atomics");
        assert!(
            has_cap(&insts, CAP_INT64_IMAGE_EXT),
            "{tag}: Int64ImageEXT for RWTexture2D<uint64_t> atomics"
        );
        assert!(
            has_op(&insts, OP_IMAGE_TEXEL_POINTER),
            "{tag}: OpImageTexelPointer for RWTexture2D<uint64_t> atomics"
        );
        assert!(has_op(&insts, OP_ATOMIC_IADD), "{tag}: OpAtomicIAdd");
        assert!(
            has_op(&insts, OP_ATOMIC_EXCHANGE),
            "{tag}: OpAtomicExchange"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: OpAtomicCompareExchange"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: OpControlBarrier"
        );
    }

    let (a2_pre, a2_opt) = lower_and_audit(
        "cs_6_6_atomic32_64_compare_exchange_store.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("a2_pre", &a2_pre), ("a2_post", &a2_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(has_cap(&insts, CAP_INT64_ATOMICS), "{tag}: Int64Atomics");
        assert!(
            has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: OpAtomicCompareExchange"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: OpControlBarrier"
        );
    }
}

#[test]
fn entry866_mrt4_coverage_inout_discard_frontface() {
    let (pre, opt) = lower_and_audit(
        "ps_6_6_mrt4_coverage_inout_discard_frontface.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("pre", &pre), ("post", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_builtin_in_storage_class(&insts, BUILTIN_SAMPLE_MASK, STORAGE_CLASS_INPUT),
            "{tag}: SampleMask Input (SV_Coverage in)"
        );
        assert!(
            has_builtin_in_storage_class(&insts, BUILTIN_SAMPLE_MASK, STORAGE_CLASS_OUTPUT),
            "{tag}: SampleMask Output (SV_Coverage out)"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FRONT_FACING),
            "{tag}: FrontFacing (SV_IsFrontFace)"
        );
        assert!(
            has_op(&insts, OP_KILL) || has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION),
            "{tag}: OpKill or OpDemoteToHelperInvocation"
        );
        for loc in 0..4u32 {
            assert!(
                has_deco_val(&insts, DEC_LOCATION, loc),
                "{tag}: MRT SV_Target{loc} Location {loc}"
            );
        }
    }
}

#[test]
fn entry866_fuzz_1000_dxil_spv_opt_validator() {
    let fixtures = [
        "cs_6_6_bindless_nonuniform_rwtex_sampler.dxil",
        "ps_6_6_bindless_nonuniform_cubemap_mrt.dxil",
        "cs_6_6_fp16_int16_structbuf_arith_casts.dxil",
        "ps_6_6_fp16_int16_shading_casts.dxil",
        "ps_6_6_quad_read_lane_across_wave_bits.dxil",
        "cs_6_6_quad_wave32_prefix_bitops.dxil",
        "cs_6_6_quad_wave64_prefix_bitops.dxil",
        "ps_6_6_shadow_samplecmp_gathercmp_2darray.dxil",
        "ps_6_6_shadow_cubearray_samplecmp_gather.dxil",
        "cs_6_6_atomic64_cas_rw_bab_unaligned.dxil",
        "cs_6_6_atomic32_64_compare_exchange_store.dxil",
        "ps_6_6_mrt4_coverage_inout_discard_frontface.dxil",
    ];

    let dxil_corpus: Vec<Vec<u8>> = fixtures.iter().map(|n| load_fixture(n)).collect();
    let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(fixtures.len());
    for (name, bytes) in fixtures.iter().zip(dxil_corpus.iter()) {
        let c = parse_dxbc_container(bytes).expect("seed parse");
        let lowered = lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
        spv_corpus.push(lowered.spirv.words);
    }
    assert_eq!(dxil_corpus.len(), 12);
    assert_eq!(spv_corpus.len(), 12);

    // Deterministic xorshift64 PRNG
    let mut state: u64 = 0x8660_DEAD_BEEF_4242;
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
            if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz866", wave, None) {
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
        "entry866_fuzz_1000: dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
    );
}
