//! Entry #881 integration tests:
//! 1. 12 new real Microsoft DXC SM6.6 shader fixtures (`tests/fixtures/entry881/*.dxil`):
//!    - Inline `RayQuery<RAY_FLAG_NONE>` in both `cs_6_6` and `ps_6_6`:
//!      `cs_6_6_rayquery_cand_commit_tri_proc.dxil`, `ps_6_6_rayquery_cand_commit_tri_proc.dxil`
//!      exercising `Proceed()`, `CandidateType()`, `CandidateTriangleBarycentrics()`,
//!      `CommitNonOpaqueTriangleHit()`, `CommitProceduralPrimitiveHit(t)`, `Abort()`,
//!      `CommittedStatus()`, `CommittedRayT()`, `CommittedObjectToWorld3x4()`, and
//!      `CommittedInstanceContributionToHitGroupIndex()`.
//!    - Wave32 (`[WaveSize(32)]`) vs Wave64 (`[WaveSize(64)]`) subgroup portability:
//!      `cs_6_6_wave_portability_w32.dxil`, `cs_6_6_wave_portability_w64.dxil`,
//!      `ps_6_6_wave_portability_subgroup.dxil` exercising `WaveGetLaneCount`,
//!      `WaveGetLaneIndex`, `WaveReadLaneFirst`, `WaveReadLaneAt`, `WaveActiveBallot`,
//!      `WaveActiveSum`/`Min`/`Max`, and `WavePrefixSum` across compute and pixel stages.
//!    - Typed UAV read-modify-write & format packing + Root Signature 1.1:
//!      `cs_6_6_typed_uav_rmw_f16_pack.dxil`, `ps_6_6_typed_uav_rmw_dp4a_pack.dxil`
//!      exercising `RWBuffer<unorm float4>`, `RWTexture2D<snorm float4>`, `RWTexture3D<uint4>`,
//!      `f32tof16`/`f16tof32`, `pack_s8`/`unpack_s8s32`, `dot4add_i8packed`, `dot4add_u8packed`,
//!      and embedded Root Signature 1.1 (`RTS0`) static samplers + descriptor ranges.
//!    - 5-stage classic graphics pipeline (`vs_6_6`, `hs_6_6`, `ds_6_6`, `gs_6_6`, `ps_6_6`):
//!      `vs_6_6_5stage_clip_cull.dxil`, `hs_6_6_5stage_tri_patch.dxil`,
//!      `ds_6_6_5stage_clip_cull.dxil`, `gs_6_6_5stage_primid_clip_cull.dxil`,
//!      `ps_6_6_5stage_primid_rootsig11.dxil` with `SV_PrimitiveID`, `SV_ClipDistance`,
//!      `SV_CullDistance`, and Root Signature 1.1 static samplers + descriptor ranges.
//! 2. PSV0/RTS0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt), and RDNA2/RDNA4 structural audit.
//! 3. Fast deterministic 1,000-case fuzzer executed on a tight 1 MiB thread stack (`< 4s`).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use std::thread;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{
    lower_dxbc_to_spirv, parse_dxbc_container, parse_dxbc_root_signature, parse_psv0_payload,
    parse_rts0_payload, DxbcRootParameterKind,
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
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_SBT_OFFSET_KHR: u16 = 6021;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;

// GLSL.std.450 extended opcodes
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_RAY_QUERY_KHR: u32 = 4472;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESS_CONTROL: u32 = 1;
const EXEC_MODEL_TESS_EVAL: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const ALL_FIXTURES: &[&str] = &[
    "cs_6_6_rayquery_cand_commit_tri_proc.dxil",
    "ps_6_6_rayquery_cand_commit_tri_proc.dxil",
    "cs_6_6_wave_portability_w32.dxil",
    "cs_6_6_wave_portability_w64.dxil",
    "ps_6_6_wave_portability_subgroup.dxil",
    "cs_6_6_typed_uav_rmw_f16_pack.dxil",
    "ps_6_6_typed_uav_rmw_dp4a_pack.dxil",
    "vs_6_6_5stage_clip_cull.dxil",
    "hs_6_6_5stage_tri_patch.dxil",
    "ds_6_6_5stage_clip_cull.dxil",
    "gs_6_6_5stage_primid_clip_cull.dxil",
    "ps_6_6_5stage_primid_rootsig11.dxil",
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
        "al_entry881_{}_{}.spv",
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
        .join("entry881")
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
fn entry881_inline_rayquery_candidate_committed_tri_proc_cs_and_ps() {
    let (cs_pre, cs_opt) = lower_and_audit(
        "cs_6_6_rayquery_cand_commit_tri_proc.dxil",
        WaveTarget::Wave64,
    );
    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_rayquery_cand_commit_tri_proc.dxil",
        WaveTarget::Wave64,
    );

    for (tag, model, words) in [
        ("cs_pre", EXEC_MODEL_GL_COMPUTE, &cs_pre),
        ("cs_post", EXEC_MODEL_GL_COMPUTE, &cs_opt),
        ("ps_pre", EXEC_MODEL_FRAGMENT, &ps_pre),
        ("ps_post", EXEC_MODEL_FRAGMENT, &ps_opt),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, model), "{tag}: execution model");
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
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
            "{tag}: OpRayQueryGetIntersectionTypeKHR (CandidateType/CommittedStatus)"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR),
            "{tag}: OpRayQueryGetIntersectionBarycentricsKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR),
            "{tag}: OpRayQueryConfirmIntersectionKHR (CommitNonOpaqueTriangleHit)"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR),
            "{tag}: OpRayQueryGenerateIntersectionKHR (CommitProceduralPrimitiveHit)"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_TERMINATE_KHR),
            "{tag}: OpRayQueryTerminateKHR (Abort)"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_T_KHR),
            "{tag}: OpRayQueryGetIntersectionTKHR (CommittedRayT)"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR),
            "{tag}: OpRayQueryGetIntersectionObjectToWorldKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_SBT_OFFSET_KHR),
            "{tag}: OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR"
        );
    }
}

#[test]
fn entry881_wave32_vs_wave64_subgroup_portability_and_rdna_audit() {
    let w32_bytes = load_fixture("cs_6_6_wave_portability_w32.dxil");
    let w32_container = parse_dxbc_container(&w32_bytes).expect("parse w32");
    assert_eq!(
        extract_dxil_wave_size(&w32_container).expect("wave size w32"),
        Some(32)
    );

    let w64_bytes = load_fixture("cs_6_6_wave_portability_w64.dxil");
    let w64_container = parse_dxbc_container(&w64_bytes).expect("parse w64");
    assert_eq!(
        extract_dxil_wave_size(&w64_container).expect("wave size w64"),
        Some(64)
    );

    let (_w32_pre, w32_opt) =
        lower_and_audit("cs_6_6_wave_portability_w32.dxil", WaveTarget::Wave32);
    let (_w64_pre, w64_opt) =
        lower_and_audit("cs_6_6_wave_portability_w64.dxil", WaveTarget::Wave64);
    let (_w64_on_w32_pre, w64_on_w32_opt) =
        lower_and_audit("cs_6_6_wave_portability_w64.dxil", WaveTarget::Wave32);
    let (_ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_wave_portability_subgroup.dxil", WaveTarget::Wave64);
    let (_ps_w32_pre, ps_w32_opt) =
        lower_and_audit("ps_6_6_wave_portability_subgroup.dxil", WaveTarget::Wave32);

    for (tag, model, words) in [
        ("w32", EXEC_MODEL_GL_COMPUTE, &w32_opt),
        ("w64", EXEC_MODEL_GL_COMPUTE, &w64_opt),
        ("w64_on_w32", EXEC_MODEL_GL_COMPUTE, &w64_on_w32_opt),
        ("ps_w64", EXEC_MODEL_FRAGMENT, &ps_opt),
        ("ps_w32", EXEC_MODEL_FRAGMENT, &ps_w32_opt),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, model), "{tag}: execution model");
        assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM), "{tag}");
        assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT), "{tag}");
        assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE), "{tag}");
        assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC), "{tag}");
        assert!(
            has_builtin(&insts, BUILTIN_SUBGROUP_SIZE),
            "{tag}: SubgroupSize (WaveGetLaneCount)"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID),
            "{tag}: SubgroupLocalInvocationId (WaveGetLaneIndex)"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "{tag}: OpGroupNonUniformBroadcastFirst (WaveReadLaneFirst)"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: OpGroupNonUniformShuffle (WaveReadLaneAt)"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: OpGroupNonUniformBallot (WaveActiveBallot)"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_ADD),
            "{tag}: OpGroupNonUniformFAdd (WaveActiveSum / WavePrefixSum)"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MIN),
            "{tag}: OpGroupNonUniformFMin (WaveActiveMin)"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MAX),
            "{tag}: OpGroupNonUniformFMax (WaveActiveMax)"
        );
        if model == EXEC_MODEL_GL_COMPUTE {
            assert!(
                has_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD),
                "{tag}: OpGroupNonUniformIAdd (integer WavePrefixSum)"
            );
        }
    }

    // LocalShaderCache Wave32 vs Wave64 key separation
    let cache_dir = std::env::temp_dir().join(format!("al_entry881_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_wave_portability_w32.dxil",
        source_bytes: &w32_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry881-audit",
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
        "entry881_rdna2_rdna4_wave_audit",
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
fn entry881_typed_uav_rmw_format_packing_and_rootsig11() {
    let (cs_pre, cs_opt) =
        lower_and_audit("cs_6_6_typed_uav_rmw_f16_pack.dxil", WaveTarget::Wave64);
    let (ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_typed_uav_rmw_dp4a_pack.dxil", WaveTarget::Wave64);

    for (tag, model, words) in [
        ("cs_pre", EXEC_MODEL_GL_COMPUTE, &cs_pre),
        ("cs_post", EXEC_MODEL_GL_COMPUTE, &cs_opt),
        ("ps_pre", EXEC_MODEL_FRAGMENT, &ps_pre),
        ("ps_post", EXEC_MODEL_FRAGMENT, &ps_opt),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, model), "{tag}: execution model");
        assert!(
            has_op(&insts, OP_IMAGE_READ),
            "{tag}: OpImageRead (typed UAV read)"
        );
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: OpImageWrite (typed UAV write)"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_PACK_HALF_2X16),
            "{tag}: PackHalf2x16 (f32tof16)"
        );
        assert!(
            has_glsl_ext(&insts, GLSL_UNPACK_HALF_2X16),
            "{tag}: UnpackHalf2x16 (f16tof32)"
        );
        assert!(
            has_op(&insts, OP_BIT_FIELD_S_EXTRACT),
            "{tag}: OpBitFieldSExtract (dot4add_i8packed / unpack_s8s32)"
        );
        assert!(
            has_op(&insts, OP_BIT_FIELD_U_EXTRACT),
            "{tag}: OpBitFieldUExtract (dot4add_u8packed)"
        );
    }

    // Verify Root Signature 1.1 (RTS0) on ps_6_6_typed_uav_rmw_dp4a_pack.dxil
    let ps_bytes = load_fixture("ps_6_6_typed_uav_rmw_dp4a_pack.dxil");
    let container = parse_dxbc_container(&ps_bytes).expect("parse ps container");
    let rts0 = container
        .chunks
        .iter()
        .find(|c| &c.fourcc == b"RTS0")
        .expect("expected RTS0 chunk in ps_6_6_typed_uav_rmw_dp4a_pack.dxil");
    let rs = parse_rts0_payload(&rts0.payload).expect("parse_rts0_payload");
    let rs_helper = parse_dxbc_root_signature(&ps_bytes)
        .expect("parse_dxbc_root_signature")
        .expect("expected Some(DxbcRootSignature)");
    assert_eq!(rs, rs_helper);
    assert_eq!(rs.version, 2, "expected Root Signature 1.1 (version=2)");
    assert_eq!(rs.parameters.len(), 3);
    assert!(matches!(
        rs.parameters[0].kind,
        DxbcRootParameterKind::Cbv {
            shader_register: 0,
            register_space: 0,
            ..
        }
    ));
    match &rs.parameters[1].kind {
        DxbcRootParameterKind::DescriptorTable { ranges } => {
            assert_eq!(ranges.len(), 1);
            assert_eq!(ranges[0].range_type, 1); // UAV
            assert_eq!(ranges[0].num_descriptors, 3);
            assert_eq!(ranges[0].base_shader_register, 0);
            assert_eq!(ranges[0].register_space, 0);
        }
        other => panic!("expected UAV DescriptorTable, got {other:?}"),
    }
    match &rs.parameters[2].kind {
        DxbcRootParameterKind::DescriptorTable { ranges } => {
            assert_eq!(ranges.len(), 1);
            assert_eq!(ranges[0].range_type, 0); // SRV
            assert_eq!(ranges[0].num_descriptors, 2);
            assert_eq!(ranges[0].base_shader_register, 0);
            assert_eq!(ranges[0].register_space, 1);
        }
        other => panic!("expected SRV DescriptorTable, got {other:?}"),
    }
    assert_eq!(rs.static_samplers.len(), 2);
    assert_eq!(rs.static_samplers[0].shader_register, 0);
    assert_eq!(rs.static_samplers[1].shader_register, 1);
    assert_eq!(rs.static_samplers[1].comparison_func, 4); // COMPARISON_LESS_EQUAL
}

#[test]
fn entry881_five_stage_classic_pipeline_primid_clip_cull_and_rootsig11() {
    let (_vs_pre, vs_opt) = lower_and_audit("vs_6_6_5stage_clip_cull.dxil", WaveTarget::Wave64);
    let (_hs_pre, hs_opt) = lower_and_audit("hs_6_6_5stage_tri_patch.dxil", WaveTarget::Wave64);
    let (_ds_pre, ds_opt) = lower_and_audit("ds_6_6_5stage_clip_cull.dxil", WaveTarget::Wave64);
    let (_gs_pre, gs_opt) =
        lower_and_audit("gs_6_6_5stage_primid_clip_cull.dxil", WaveTarget::Wave64);
    let (ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_5stage_primid_rootsig11.dxil", WaveTarget::Wave64);

    let vs_insts = decode_spv_insts(&vs_opt);
    assert!(has_entry_model(&vs_insts, EXEC_MODEL_VERTEX));
    assert!(has_cap(&vs_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&vs_insts, CAP_CULL_DISTANCE));
    assert!(has_builtin(&vs_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&vs_insts, BUILTIN_CULL_DISTANCE));

    let hs_insts = decode_spv_insts(&hs_opt);
    assert!(has_entry_model(&hs_insts, EXEC_MODEL_TESS_CONTROL));
    assert!(has_cap(&hs_insts, CAP_TESSELLATION));
    assert!(has_builtin(&hs_insts, BUILTIN_PRIMITIVE_ID));

    let ds_insts = decode_spv_insts(&ds_opt);
    assert!(has_entry_model(&ds_insts, EXEC_MODEL_TESS_EVAL));
    assert!(has_cap(&ds_insts, CAP_TESSELLATION));
    assert!(has_cap(&ds_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&ds_insts, CAP_CULL_DISTANCE));
    assert!(has_builtin(&ds_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&ds_insts, BUILTIN_CULL_DISTANCE));

    let gs_insts = decode_spv_insts(&gs_opt);
    assert!(has_entry_model(&gs_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&gs_insts, CAP_GEOMETRY));
    assert!(has_cap(&gs_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&gs_insts, CAP_CULL_DISTANCE));
    assert!(has_builtin(&gs_insts, BUILTIN_PRIMITIVE_ID));
    assert!(has_builtin(&gs_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&gs_insts, BUILTIN_CULL_DISTANCE));
    assert!(has_op(&gs_insts, OP_EMIT_VERTEX));
    assert!(has_op(&gs_insts, OP_END_PRIMITIVE));

    let ps_insts = decode_spv_insts(&ps_opt);
    assert!(has_entry_model(&ps_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_builtin(&ps_insts, BUILTIN_PRIMITIVE_ID));
    assert!(has_op(
        &decode_spv_insts(&ps_pre),
        OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
    ));

    // Verify Root Signature 1.1 (RTS0) on ps_6_6_5stage_primid_rootsig11.dxil
    let ps_bytes = load_fixture("ps_6_6_5stage_primid_rootsig11.dxil");
    let container = parse_dxbc_container(&ps_bytes).expect("parse ps5 container");
    let (_, _, bindings) = extract_dxil_spirv_bindings_and_wg(&container).expect("reflect ps5");
    let unique_spv_bindings: BTreeSet<u32> = bindings.iter().map(|b| b.spirv_binding).collect();
    assert_eq!(unique_spv_bindings.len(), bindings.len());

    let rs = parse_dxbc_root_signature(&ps_bytes)
        .expect("parse_dxbc_root_signature ps5")
        .expect("expected Some(DxbcRootSignature)");
    assert_eq!(rs.version, 2, "expected Root Signature 1.1 (version=2)");
    assert_eq!(rs.parameters.len(), 2);
    assert!(matches!(
        rs.parameters[0].kind,
        DxbcRootParameterKind::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 4,
        }
    ));
    match &rs.parameters[1].kind {
        DxbcRootParameterKind::DescriptorTable { ranges } => {
            assert_eq!(ranges.len(), 1);
            assert_eq!(ranges[0].range_type, 0); // SRV
            assert_eq!(ranges[0].num_descriptors, 2);
            assert_eq!(ranges[0].base_shader_register, 0);
            assert_eq!(ranges[0].register_space, 0);
        }
        other => panic!("expected SRV DescriptorTable, got {other:?}"),
    }
    assert_eq!(rs.static_samplers.len(), 2);
    assert_eq!(rs.static_samplers[0].max_anisotropy, 8);
    assert_eq!(rs.static_samplers[1].comparison_func, 7); // COMPARISON_GREATER_EQUAL
}

#[test]
fn entry881_fuzz_1000_dxil_rts0_spv_opt_validator_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry881_fuzz_1mib".to_owned())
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

            let mut state: u64 = 0x8810_FACE_FEED_C0DE;
            let mut next_u64 = || -> u64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };

            let mut dxbc_ok = 0usize;
            let mut rts0_ok = 0usize;
            let mut lower_ok = 0usize;
            let mut opt_ok = 0usize;
            let mut spv_mut_ok = 0usize;

            // 750 DXIL + RTS0 mutations -> parse -> PSV0/RTS0 -> reflection -> lower -> spv_opt -> validate_spirv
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
                    if let Some(rts) = container.chunks.iter().find(|c| &c.fourcc == b"RTS0") {
                        if parse_rts0_payload(&rts.payload).is_ok() {
                            rts0_ok += 1;
                        }
                    }
                    let _ = extract_dxil_spirv_bindings_and_wg(&container);
                    let _ = extract_dxil_wave_size(&container);
                    let wave = if case_idx % 2 == 0 {
                        WaveTarget::Wave64
                    } else {
                        WaveTarget::Wave32
                    };
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz881", wave, None) {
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
                "entry881_fuzz_1000_1mib: dxbc_ok={dxbc_ok}, rts0_ok={rts0_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB fuzzer thread");
    handle.join().expect("1 MiB fuzzer thread must not panic");
}
