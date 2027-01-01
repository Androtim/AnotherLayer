//! Entry #852 integration tests:
//! 1. 12 real Microsoft DXC SM6.6 AAA shader fixtures covering gaps not yet in 839/841/846:
//!    - `cs_6_6_quad_derivs_fine_coarse`: Compute-stage `ddx_fine`/`ddy_fine`/`ddx_coarse`/
//!      `ddy_coarse` (`[numthreads(8,8,1)]` quad derivatives).
//!    - `ps_6_6_eval_snapped_rt_sample_pos`: Pixel-stage `EvaluateAttributeSnapped`,
//!      `EvaluateAttributeAtSample`, `GetRenderTargetSamplePosition`, and
//!      `GetRenderTargetSampleCount` with `SV_SampleIndex`.
//!    - `cs_6_6_bab_load_store_16_64_struct`: `RWByteAddressBuffer` / `ByteAddressBuffer`
//!      templated 16-bit/64-bit struct `Load<T>` / `Store<T>` (`float16_t4`, `uint16_t4`,
//!      `uint64_t2`, and mixed packed struct).
//!    - `cs_6_6_atomics_uav_gshared_float_bitops`: `InterlockedMin`/`Max`/`And`/`Or`/`Xor`/
//!      `Add`/`Exchange`/`CompareExchange` across `groupshared`, `RWByteAddressBuffer`, and
//!      `RWStructuredBuffer`, including a CAS loop for bitwise float atomic add.
//!    - `cs_6_6_wave32_readlane_bitops_u64_half4` & `cs_6_6_wave64_readlane_bitops_u64_half4`:
//!      `WaveReadLaneAt`, `WaveReadLaneFirst`, `WaveActiveBitAnd`/`Or`/`Xor`, and
//!      `WavePrefixCountBits` on `uint64_t` and `float16_t4` (`half4`), audited on both
//!      `WaveTarget::Wave32` and `WaveTarget::Wave64` plus RDNA2 Wave64->Wave32 IR lowering.
//!    - `ps_6_6_nonsquare_mat_cbuf_static_samplers`: Non-square `row_major float3x4`,
//!      `column_major float4x3`, `row_major float16_t2x3`, `column_major float16_t3x2` matrix
//!      `mul` in cbuffer + Root Signature v1.1 static samplers with all three border colors.
//!    - `cs_6_6_rayquery_proc_xform_tcurrent` & `ps_6_6_rayquery_proc_xform_tcurrent`:
//!      DXR 1.1 `RayQuery` in Compute and Pixel with procedural primitives,
//!      `CandidateObjectToWorld3x4`/`WorldToObject3x4`, `CommittedObjectToWorld3x4`/
//!      `WorldToObject3x4`, `CommittedRayT`, and `RayTMin`.
//!    - `hs_6_6_quad_clip_cull` + `ds_6_6_quad_clip_cull` + `gs_6_6_instanced_vp_clip_cull`:
//!      Hull -> Domain -> Geometry shader pipeline with `SV_GSInstanceID` (`[instance(4)]`),
//!      `SV_ViewportArrayIndex`, `SV_RenderTargetArrayIndex`, and `SV_ClipDistance` /
//!      `SV_CullDistance` arrays.
//! 2. PSV0/reflection determinism, bit-identical SPIR-V emission, `spv_opt` fixed-point
//!    idempotence, `LocalShaderCache` Wave32/Wave64 key separation, internal `validate_spirv`,
//!    external Khronos `spirv-val --target-env vulkan1.3` on pre-opt and post-opt SPIR-V, and
//!    RDNA2 Wave64/Wave32 subgroup lowering audit.
//! 3. Deterministic 1,000-case fuzzer mutating all 12 DXIL fixtures and all 12 lowered SPIR-V
//!    modules through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{
    lower_dxbc_to_spirv, parse_dxbc_container, parse_dxbc_root_signature, parse_psv0_payload,
};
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
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_IADD: u16 = 234;
const OP_ATOMIC_UMIN: u16 = 237;
const OP_ATOMIC_UMAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_RAY_TMIN_KHR: u16 = 6016;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;
const OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR: u16 = 6032;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;

// Execution models
const EXEC_MODEL_TESS_CONTROL: u32 = 1;
const EXEC_MODEL_TESS_EVAL: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Execution modes
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_SAMPLE_ID: u32 = 18;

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

fn has_exec_mode_val(insts: &[(u16, Vec<u32>)], mode: u32, val: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(mode)
            && ops.get(2).copied() == Some(val)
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
        "al_entry852_{}_{}.spv",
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
        .arg("vulkan1.3")
        .arg(&spv_path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        out.status.success(),
        "external spirv-val failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn load_fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("entry852")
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
    assert_eq!(
        stage_a, stage_b,
        "{name}: reflection stage must be deterministic"
    );
    assert_eq!(
        bindings_a, bindings_b,
        "{name}: reflection bindings must be deterministic"
    );
    assert_eq!(
        wg_a, wg_b,
        "{name}: reflection workgroup size must be deterministic"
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
fn entry852_compute_quad_derivs_and_pixel_eval_snapped_rt_sample_pos() {
    let (cs_pre, cs_opt) =
        lower_and_audit("cs_6_6_quad_derivs_fine_coarse.dxil", WaveTarget::Wave64);
    for (tag, words) in [("cs_pre", &cs_pre), ("cs_post", &cs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_DERIVATIVE_CONTROL),
            "{tag}: DerivativeControl"
        );
        assert!(
            has_cap(&insts, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR),
            "{tag}: ComputeDerivativeGroupQuadsKHR"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR),
            "{tag}: DerivativeGroupQuadsKHR"
        );
        assert!(has_op(&insts, OP_DPDX_FINE), "{tag}: OpDPdxFine");
        assert!(has_op(&insts, OP_DPDY_FINE), "{tag}: OpDPdyFine");
        assert!(has_op(&insts, OP_DPDX_COARSE), "{tag}: OpDPdxCoarse");
        assert!(has_op(&insts, OP_DPDY_COARSE), "{tag}: OpDPdyCoarse");
    }

    let (ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_eval_snapped_rt_sample_pos.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: SampleRateShading"
        );
        assert!(has_builtin(&insts, BUILTIN_SAMPLE_ID), "{tag}: SampleId");
    }
}

#[test]
fn entry852_bab_16_64_struct_and_atomics_uav_gshared_float_bitops() {
    let (bab_pre, bab_opt) = lower_and_audit(
        "cs_6_6_bab_load_store_16_64_struct.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("bab_pre", &bab_pre), ("bab_post", &bab_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
    }

    let (at_pre, at_opt) = lower_and_audit(
        "cs_6_6_atomics_uav_gshared_float_bitops.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("at_pre", &at_pre), ("at_post", &at_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_op(&insts, OP_ATOMIC_UMIN), "{tag}: OpAtomicUMin");
        assert!(has_op(&insts, OP_ATOMIC_UMAX), "{tag}: OpAtomicUMax");
        assert!(has_op(&insts, OP_ATOMIC_AND), "{tag}: OpAtomicAnd");
        assert!(has_op(&insts, OP_ATOMIC_OR), "{tag}: OpAtomicOr");
        assert!(has_op(&insts, OP_ATOMIC_XOR), "{tag}: OpAtomicXor");
        assert!(
            has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: OpAtomicCompareExchange"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_EXCHANGE),
            "{tag}: OpAtomicExchange"
        );
        assert!(has_op(&insts, OP_ATOMIC_IADD), "{tag}: OpAtomicIAdd");
    }
}

#[test]
fn entry852_wave_readlane_bitops_u64_half4_and_rdna2_audit() {
    // 1. Wave32 compute fixture
    let w32_bytes = load_fixture("cs_6_6_wave32_readlane_bitops_u64_half4.dxil");
    let w32_container = parse_dxbc_container(&w32_bytes).expect("parse w32");
    assert_eq!(
        extract_dxil_wave_size(&w32_container).expect("wave size w32"),
        Some(32)
    );
    let (_w32_pre, w32_opt) = lower_and_audit(
        "cs_6_6_wave32_readlane_bitops_u64_half4.dxil",
        WaveTarget::Wave32,
    );
    let (_w32_on64_pre, w32_on64_opt) = lower_and_audit(
        "cs_6_6_wave32_readlane_bitops_u64_half4.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("w32_opt", &w32_opt), ("w32_on64_opt", &w32_on64_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: GroupNonUniformBallot"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: GroupNonUniformShuffle"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: GroupNonUniformArithmetic"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: OpGroupNonUniformShuffle"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "{tag}: OpGroupNonUniformBroadcastFirst"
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
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: OpGroupNonUniformBallot"
        );
    }

    // 2. Wave64 compute fixture
    let w64_bytes = load_fixture("cs_6_6_wave64_readlane_bitops_u64_half4.dxil");
    let w64_container = parse_dxbc_container(&w64_bytes).expect("parse w64");
    assert_eq!(
        extract_dxil_wave_size(&w64_container).expect("wave size w64"),
        Some(64)
    );
    let (_w64_pre, w64_opt) = lower_and_audit(
        "cs_6_6_wave64_readlane_bitops_u64_half4.dxil",
        WaveTarget::Wave64,
    );
    let (_w64_on32_pre, w64_on32_opt) = lower_and_audit(
        "cs_6_6_wave64_readlane_bitops_u64_half4.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("w64_opt", &w64_opt), ("w64_on32_opt", &w64_on32_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: OpGroupNonUniformShuffle"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "{tag}: OpGroupNonUniformBroadcastFirst"
        );
    }

    // 3. LocalShaderCache Wave64 vs Wave32 key separation & deterministic round-trip
    let cache_dir = std::env::temp_dir().join(format!("al_entry852_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_wave64_readlane_bitops_u64_half4.dxil",
        source_bytes: &w64_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry852-audit",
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
    let miss64 = cache
        .load_or_compile_bytes("w64", &key64, None, || {
            let report = validate_spirv(&w64_opt)?;
            Ok((w64_opt.len(), w64_opt.clone(), report))
        })
        .expect("cache miss64");
    assert!(!miss64.cache_hit);
    let hit64 = cache
        .load_or_compile_bytes("w64", &key64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit64");
    assert!(hit64.cache_hit);
    assert_eq!(hit64.spirv_words, w64_opt);

    let miss32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            let report = validate_spirv(&w64_on32_opt)?;
            Ok((w64_on32_opt.len(), w64_on32_opt.clone(), report))
        })
        .expect("cache miss32");
    assert!(!miss32.cache_hit);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // 4. RDNA2 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry852_rdna2_wave_audit",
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
fn entry852_nonsquare_mat_cbuf_and_rootsig_static_samplers() {
    let bytes = load_fixture("ps_6_6_nonsquare_mat_cbuf_static_samplers.dxil");
    let container = parse_dxbc_container(&bytes).expect("parse rsig fixture");
    assert!(
        container.chunks.iter().any(|c| &c.fourcc == b"RTS0"),
        "expected embedded RTS0 root signature v1.1 chunk"
    );
    let rsig_a = parse_dxbc_root_signature(&bytes)
        .expect("parse root signature")
        .expect("expected Some(DxbcRootSignature)");
    let rsig_b = parse_dxbc_root_signature(&bytes)
        .expect("parse root signature repeat")
        .expect("expected Some(DxbcRootSignature) repeat");
    assert_eq!(
        rsig_a, rsig_b,
        "root signature parsing must be deterministic"
    );
    assert_eq!(
        rsig_a.static_samplers.len(),
        3,
        "expected 3 static samplers"
    );
    // s0: OPAQUE_BLACK (1), s1: OPAQUE_WHITE (2), s2: TRANSPARENT_BLACK (0), all address mode BORDER (4)
    assert_eq!(rsig_a.static_samplers[0].shader_register, 0);
    assert_eq!(rsig_a.static_samplers[0].border_color, 1);
    assert_eq!(rsig_a.static_samplers[0].address_u, 4);
    assert_eq!(rsig_a.static_samplers[1].shader_register, 1);
    assert_eq!(rsig_a.static_samplers[1].border_color, 2);
    assert_eq!(rsig_a.static_samplers[1].address_v, 4);
    assert_eq!(rsig_a.static_samplers[2].shader_register, 2);
    assert_eq!(rsig_a.static_samplers[2].border_color, 0);
    assert_eq!(rsig_a.static_samplers[2].address_w, 4);

    let (pre, opt) = lower_and_audit(
        "ps_6_6_nonsquare_mat_cbuf_static_samplers.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("pre", &pre), ("post", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
    }
}

#[test]
fn entry852_dxr11_rayquery_proc_xform_compute_and_pixel() {
    let (cs_pre, cs_opt) = lower_and_audit(
        "cs_6_6_rayquery_proc_xform_tcurrent.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("cs_pre", &cs_pre), ("cs_post", &cs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_RAY_QUERY_KHR), "{tag}: RayQueryKHR");
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: OpRayQueryInitializeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR),
            "{tag}: OpRayQueryGenerateIntersectionKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_RAY_TMIN_KHR),
            "{tag}: OpRayQueryGetRayTMinKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_T_KHR),
            "{tag}: OpRayQueryGetIntersectionTKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR),
            "{tag}: OpRayQueryGetIntersectionObjectToWorldKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR),
            "{tag}: OpRayQueryGetIntersectionWorldToObjectKHR"
        );
    }

    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_rayquery_proc_xform_tcurrent.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_RAY_QUERY_KHR), "{tag}: RayQueryKHR");
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: OpRayQueryInitializeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR),
            "{tag}: OpRayQueryGenerateIntersectionKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR),
            "{tag}: OpRayQueryGetIntersectionObjectToWorldKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR),
            "{tag}: OpRayQueryGetIntersectionWorldToObjectKHR"
        );
    }
}

#[test]
fn entry852_hs_ds_gs_instanced_vp_clip_cull_pipeline() {
    let (hs_pre, hs_opt) = lower_and_audit("hs_6_6_quad_clip_cull.dxil", WaveTarget::Wave64);
    for (tag, words) in [("hs_pre", &hs_pre), ("hs_post", &hs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_TESS_CONTROL), "{tag}");
        assert!(has_cap(&insts, CAP_TESSELLATION), "{tag}: Tessellation");
        assert!(
            has_exec_mode_val(&insts, EXEC_MODE_OUTPUT_VERTICES, 4),
            "{tag}: OutputVertices 4"
        );
    }

    let (ds_pre, ds_opt) = lower_and_audit("ds_6_6_quad_clip_cull.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ds_pre", &ds_pre), ("ds_post", &ds_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_TESS_EVAL), "{tag}");
        assert!(has_cap(&insts, CAP_TESSELLATION), "{tag}: Tessellation");
        assert!(has_exec_mode(&insts, EXEC_MODE_QUADS), "{tag}: Quads");
        assert!(has_cap(&insts, CAP_CLIP_DISTANCE), "{tag}: ClipDistance");
        assert!(has_cap(&insts, CAP_CULL_DISTANCE), "{tag}: CullDistance");
        assert!(
            has_builtin(&insts, BUILTIN_CLIP_DISTANCE),
            "{tag}: ClipDistance builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_DISTANCE),
            "{tag}: CullDistance builtin"
        );
    }

    let (gs_pre, gs_opt) =
        lower_and_audit("gs_6_6_instanced_vp_clip_cull.dxil", WaveTarget::Wave64);
    for (tag, words) in [("gs_pre", &gs_pre), ("gs_post", &gs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GEOMETRY), "{tag}");
        assert!(has_cap(&insts, CAP_GEOMETRY), "{tag}: Geometry");
        assert!(has_cap(&insts, CAP_MULTI_VIEWPORT), "{tag}: MultiViewport");
        assert!(has_cap(&insts, CAP_CLIP_DISTANCE), "{tag}: ClipDistance");
        assert!(has_cap(&insts, CAP_CULL_DISTANCE), "{tag}: CullDistance");
        assert!(
            has_exec_mode_val(&insts, EXEC_MODE_INVOCATIONS, 4),
            "{tag}: Invocations 4"
        );
        assert!(
            has_builtin(&insts, BUILTIN_INVOCATION_ID),
            "{tag}: InvocationId"
        );
        assert!(
            has_builtin(&insts, BUILTIN_VIEWPORT_INDEX),
            "{tag}: ViewportIndex"
        );
        assert!(has_builtin(&insts, BUILTIN_LAYER), "{tag}: Layer");
        assert!(
            has_builtin(&insts, BUILTIN_CLIP_DISTANCE),
            "{tag}: ClipDistance builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_DISTANCE),
            "{tag}: CullDistance builtin"
        );
    }
}

#[test]
fn entry852_fuzz_1000_dxil_spv_opt_validator() {
    let fixture_names = [
        "cs_6_6_quad_derivs_fine_coarse.dxil",
        "ps_6_6_eval_snapped_rt_sample_pos.dxil",
        "cs_6_6_bab_load_store_16_64_struct.dxil",
        "cs_6_6_atomics_uav_gshared_float_bitops.dxil",
        "cs_6_6_wave32_readlane_bitops_u64_half4.dxil",
        "cs_6_6_wave64_readlane_bitops_u64_half4.dxil",
        "ps_6_6_nonsquare_mat_cbuf_static_samplers.dxil",
        "cs_6_6_rayquery_proc_xform_tcurrent.dxil",
        "ps_6_6_rayquery_proc_xform_tcurrent.dxil",
        "hs_6_6_quad_clip_cull.dxil",
        "ds_6_6_quad_clip_cull.dxil",
        "gs_6_6_instanced_vp_clip_cull.dxil",
    ];

    let dxil_corpus: Vec<Vec<u8>> = fixture_names.iter().map(|n| load_fixture(n)).collect();
    let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(fixture_names.len());
    for (name, bytes) in fixture_names.iter().zip(dxil_corpus.iter()) {
        let c = parse_dxbc_container(bytes).expect("seed parse");
        let lowered = lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
        spv_corpus.push(lowered.spirv.words);
    }
    assert_eq!(dxil_corpus.len(), 12);
    assert_eq!(spv_corpus.len(), 12);

    // Deterministic xorshift64 PRNG
    let mut state: u64 = 0x8520_FEED_FACE_C0DE;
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
        let mut buf = dxil_corpus[case_idx % dxil_corpus.len()].clone();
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
            if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz852", wave, None) {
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
        "entry852_fuzz_1000: dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
    );
}
