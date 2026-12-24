//! Entry #841 integration tests:
//! 1. 12 real Microsoft DXC SM6.6 AAA shader fixtures (17 SPIR-V modules: 11 standalone + 6 DXR
//!    library exports):
//!    - `ps_6_6_msaa_array_gather_cmp_offsets`: `Texture2DMSArray<float4, 4>` (`Load` with sample
//!      offset, `GetDimensions`, `GetSamplePosition`), `SampleCmp` & `SampleCmpLevelZero` with
//!      offsets, `GatherCmpRed`/`Green`/`Blue`/`Alpha` with offsets, `Texture2DArray` `GatherCmp`.
//!    - `cs_6_6_nested_cfg_switch_loop_phi`: Compute shader with nested `switch` inside dynamic
//!      `for`/`while` loops, `break`/`continue`, early `return`, multi-path phi merges, and
//!      `groupshared` sync.
//!    - `ps_6_6_nested_cfg_switch_discard_phi`: Pixel shader with nested `switch` + dynamic loop +
//!      `break`/`continue` + conditional `discard` + early `return` + dual-MRT phi merge.
//!    - `ms_6_6_nested_cfg_switch_mesh_emit`: Mesh shader with nested `switch` + dynamic loop +
//!      `break`/`continue` + early `return` + `SetMeshOutputCounts`.
//!    - `as_6_6_packed_payload_cull` + `ms_6_6_packed_payload_prim_attrs` +
//!      `ps_6_6_mesh_prim_attrs_interp`: Amplification -> Mesh -> Pixel pipeline with rich packed
//!      16-bit/32-bit payload, `nointerpolation`/`centroid`/`sample` vertex qualifiers, multiple
//!      per-primitive attributes, `SV_CullPrimitive`, `SV_RenderTargetArrayIndex`,
//!      `SV_IsFrontFace`, and `SV_SampleIndex`.
//!    - `lib_6_6_dxr_traced_callable_report_hit`: DXR 1.1 library with 6 entry points (`RayGen`,
//!      `IntersectSphere` calling `ReportHit`, `AnyHitAlpha` with `IgnoreHit`/
//!      `AcceptHitAndEndSearch`, `ClosestHitProc` calling `CallShader`, `MissSky`, and `EvalBrdf`
//!      callable).
//!    - `cs_6_6_rayquery_tri_and_aabb_attrs`: Inline `RayQuery` handling BOTH candidate/committed
//!      non-opaque triangles AND procedural AABBs (`CommitNonOpaqueTriangleHit`,
//!      `CommitProceduralPrimitiveHit`, barycentrics, front-face, object/world 3x4 transforms,
//!      instance/geometry/primitive IDs).
//!    - `ps_6_6_rayquery_inline_shadow_ao`: Fragment dual inline `RayQuery` (opaque shadow ray +
//!      non-opaque AO ray with `Abort()`).
//!    - `cs_6_6_wave64_f16_i16_i64_bab_templated`: `[WaveSize(64)]` prefix/ballot/shuffle/readlane
//!      with `float16_t`/`uint16_t`/`int16_t`/`uint64_t`/`int64_t` scalars + `ByteAddressBuffer`
//!      templated `Load<T>`/`Store<T>`.
//!    - `cs_6_6_wave32_shuffle_ballot_bab_templated`: `[WaveSize(32)]` butterfly XOR shuffles +
//!      ballot/countbits/prefixcountbits/bitops with 16-bit & 64-bit scalars + templated
//!      `ByteAddressBuffer` `Load<T>`/`Store<T>`.
//! 2. PSV0/reflection determinism, bit-identical SPIR-V emission, `spv_opt` fixed-point
//!    idempotence, `LocalShaderCache` round-trip determinism, internal `validate_spirv`, external
//!    Khronos `spirv-val --target-env vulkan1.3` on pre-opt and post-opt SPIR-V, and RDNA2
//!    Wave64/Wave32 subgroup lowering audit.
//! 3. Deterministic 1,000-case fuzzer mutating all 12 DXIL fixtures and all 17 lowered SPIR-V
//!    modules through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::collections::{BTreeMap, BTreeSet};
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
use al_shader::{compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries};

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_IADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_FADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_SMIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_SMAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_UMAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;

// SPIR-V capabilities
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_IMAGE_MS_ARRAY: u32 = 48;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GEN_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Storage classes
const STORAGE_CLASS_WORKGROUP: u32 = 4;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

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

fn has_dec(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE && ops.get(1).copied() == Some(dec))
            || (*op == OP_MEMBER_DECORATE && ops.get(2).copied() == Some(dec))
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

fn has_var_storage_class(insts: &[(u16, Vec<u32>)], sc: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(sc))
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

fn run_external_spirv_val(tag: &str, words: &[u32]) {
    let Some(val_bin) = find_spirv_val() else {
        return;
    };
    let mut spv_path = std::env::temp_dir();
    spv_path.push(format!(
        "al_entry841_{}_{}.spv",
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
        .join("entry841")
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
fn entry841_ps_msaa_array_gather_cmp_offsets() {
    let (pre, opt) = lower_and_audit(
        "ps_6_6_msaa_array_gather_cmp_offsets.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("pre", &pre), ("post", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_FRAGMENT),
            "{tag}: missing Fragment"
        );
        assert!(
            has_cap(&insts, CAP_IMAGE_MS_ARRAY),
            "{tag}: missing ImageMSArray capability"
        );
        assert!(
            has_cap(&insts, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery capability"
        );
        assert!(
            has_op(&insts, OP_IMAGE_FETCH),
            "{tag}: missing OpImageFetch for Texture2DMSArray"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SIZE),
            "{tag}: missing OpImageQuerySize"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SAMPLES),
            "{tag}: missing OpImageQuerySamples"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
            "{tag}: missing OpImageSampleDrefImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: missing OpImageSampleDrefExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_DREF_GATHER),
            "{tag}: missing OpImageDrefGather"
        );
    }
}

#[test]
fn entry841_nested_cfg_compute_pixel_mesh() {
    let (cs_pre, cs_opt) =
        lower_and_audit("cs_6_6_nested_cfg_switch_loop_phi.dxil", WaveTarget::Wave64);
    for (tag, words) in [("cs_pre", &cs_pre), ("cs_post", &cs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE),
            "{tag}: missing GLCompute"
        );
        assert!(has_op(&insts, OP_SWITCH), "{tag}: missing OpSwitch");
        assert!(has_op(&insts, OP_LOOP_MERGE), "{tag}: missing OpLoopMerge");
        assert!(
            has_op(&insts, OP_SELECTION_MERGE),
            "{tag}: missing OpSelectionMerge"
        );
        assert!(has_op(&insts, OP_PHI), "{tag}: missing OpPhi");
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: missing OpControlBarrier"
        );
        assert!(
            has_var_storage_class(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: missing groupshared"
        );
    }

    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_nested_cfg_switch_discard_phi.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_FRAGMENT),
            "{tag}: missing Fragment"
        );
        assert!(has_op(&insts, OP_SWITCH), "{tag}: missing OpSwitch");
        assert!(has_op(&insts, OP_LOOP_MERGE), "{tag}: missing OpLoopMerge");
        assert!(
            has_op(&insts, OP_KILL) || has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION),
            "{tag}: missing discard lowering"
        );
    }

    let (ms_pre, ms_opt) = lower_and_audit(
        "ms_6_6_nested_cfg_switch_mesh_emit.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ms_pre", &ms_pre), ("ms_post", &ms_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_MESH_EXT),
            "{tag}: missing MeshEXT"
        );
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: missing MeshShadingEXT"
        );
        assert!(
            has_op(&insts, OP_SET_MESH_OUTPUTS_EXT),
            "{tag}: missing OpSetMeshOutputsEXT"
        );
        assert!(has_op(&insts, OP_SWITCH), "{tag}: missing OpSwitch");
        assert!(has_op(&insts, OP_LOOP_MERGE), "{tag}: missing OpLoopMerge");
        assert!(
            has_exec_mode_val(&insts, EXEC_MODE_OUTPUT_VERTICES, 12),
            "{tag}: OutputVertices 12"
        );
        assert!(
            has_exec_mode_val(&insts, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 4),
            "{tag}: OutputPrimitivesEXT 4"
        );
    }
}

#[test]
fn entry841_amplification_mesh_pixel_packed_payload_and_prim_attrs() {
    let (as_pre, as_opt) = lower_and_audit("as_6_6_packed_payload_cull.dxil", WaveTarget::Wave64);
    for (tag, words) in [("as_pre", &as_pre), ("as_post", &as_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TASK_EXT),
            "{tag}: missing TaskEXT"
        );
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: missing MeshShadingEXT"
        );
        assert!(
            has_op(&insts, OP_EMIT_MESH_TASKS_EXT),
            "{tag}: missing OpEmitMeshTasksEXT"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: missing WaveActiveBallot"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: missing WaveCountBits"
        );
    }

    let (ms_pre, ms_opt) =
        lower_and_audit("ms_6_6_packed_payload_prim_attrs.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ms_pre", &ms_pre), ("ms_post", &ms_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_MESH_EXT),
            "{tag}: missing MeshEXT"
        );
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: missing MeshShadingEXT"
        );
        assert!(
            has_op(&insts, OP_SET_MESH_OUTPUTS_EXT),
            "{tag}: missing OpSetMeshOutputsEXT"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT),
            "{tag}: missing OutputTrianglesEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_POSITION),
            "{tag}: missing Position"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_PRIMITIVE_EXT),
            "{tag}: missing CullPrimitiveEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_LAYER),
            "{tag}: missing Layer (SV_RenderTargetArrayIndex)"
        );
        assert!(
            has_dec(&insts, DEC_PER_PRIMITIVE_EXT),
            "{tag}: missing PerPrimitiveEXT"
        );
    }

    let (ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_mesh_prim_attrs_interp.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_FRAGMENT),
            "{tag}: missing Fragment"
        );
        assert!(
            has_dec(&insts, DEC_FLAT),
            "{tag}: missing Flat (nointerpolation)"
        );
        assert!(has_dec(&insts, DEC_CENTROID), "{tag}: missing Centroid");
        assert!(has_dec(&insts, DEC_SAMPLE), "{tag}: missing Sample");
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: missing SampleRateShading"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FRONT_FACING),
            "{tag}: missing FrontFacing"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SAMPLE_ID),
            "{tag}: missing SampleId"
        );
        assert!(has_builtin(&insts, BUILTIN_LAYER), "{tag}: missing Layer");
    }
}

#[test]
fn entry841_dxr_library_and_inline_rayquery_tri_aabb() {
    let lib_bytes = load_fixture("lib_6_6_dxr_traced_callable_report_hit.dxil");
    let exports =
        inspect_dxil_library_entries(&lib_bytes).expect("inspect_dxil_library_entries failed");
    let names: BTreeSet<String> = exports.iter().map(|e| e.export_name.clone()).collect();
    for expected in [
        "RayGen",
        "IntersectSphere",
        "AnyHitAlpha",
        "ClosestHitProc",
        "MissSky",
        "EvalBrdf",
    ] {
        assert!(
            names.contains(expected),
            "missing DXR export {expected}; got {names:?}"
        );
    }

    let expected_models: BTreeMap<&str, u32> = BTreeMap::from([
        ("RayGen", EXEC_MODEL_RAY_GEN_KHR),
        ("IntersectSphere", EXEC_MODEL_INTERSECTION_KHR),
        ("AnyHitAlpha", EXEC_MODEL_ANY_HIT_KHR),
        ("ClosestHitProc", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("MissSky", EXEC_MODEL_MISS_KHR),
        ("EvalBrdf", EXEC_MODEL_CALLABLE_KHR),
    ]);

    let no_local: BTreeMap<u32, u32> = BTreeMap::new();
    for (entry_name, model) in expected_models {
        let (compiled_a, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            entry_name,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| {
            panic!("compile_dxil_library_entry_to_spirv({entry_name}) failed: {e}")
        });
        let (compiled_b, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            entry_name,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| {
            panic!("compile_dxil_library_entry_to_spirv({entry_name}) repeat failed: {e}")
        });
        assert_eq!(
            compiled_a.spirv.words, compiled_b.spirv.words,
            "{entry_name}: determinism"
        );

        let pre = compiled_a.spirv.words;
        validate_spirv(&pre)
            .unwrap_or_else(|e| panic!("{entry_name} pre-opt validate_spirv failed: {e}"));
        run_external_spirv_val(&format!("lib_{entry_name}_pre"), &pre);

        let (opt1, _) = optimize_spirv_with_stats(pre.clone())
            .unwrap_or_else(|e| panic!("{entry_name} spv_opt failed: {e}"));
        validate_spirv(&opt1)
            .unwrap_or_else(|e| panic!("{entry_name} post-opt validate_spirv failed: {e}"));
        run_external_spirv_val(&format!("lib_{entry_name}_post"), &opt1);

        let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
            .unwrap_or_else(|e| panic!("{entry_name} spv_opt pass 2 failed: {e}"));
        assert_eq!(opt1, opt2, "{entry_name}: spv_opt idempotence");

        let insts = decode_spv_insts(&opt1);
        assert!(
            has_entry_model(&insts, model),
            "{entry_name}: wrong execution model"
        );
        assert!(
            has_cap(&insts, CAP_RAY_TRACING_KHR),
            "{entry_name}: missing RayTracingKHR"
        );
        match entry_name {
            "RayGen" => {
                assert!(
                    has_op(&insts, OP_TRACE_RAY_KHR),
                    "RayGen: missing OpTraceRayKHR"
                );
                assert!(
                    has_op(&insts, OP_EXECUTE_CALLABLE_KHR),
                    "RayGen: missing OpExecuteCallableKHR"
                );
            }
            "IntersectSphere" => {
                assert!(
                    has_op(&insts, OP_REPORT_INTERSECTION_KHR),
                    "IntersectSphere: missing OpReportIntersectionKHR"
                );
            }
            "AnyHitAlpha" => {
                assert!(
                    has_op(&insts, OP_IGNORE_INTERSECTION_KHR),
                    "AnyHitAlpha: missing OpIgnoreIntersectionKHR"
                );
                assert!(
                    has_op(&insts, OP_TERMINATE_RAY_KHR),
                    "AnyHitAlpha: missing OpTerminateRayKHR"
                );
            }
            "ClosestHitProc" => {
                assert!(
                    has_op(&insts, OP_EXECUTE_CALLABLE_KHR),
                    "ClosestHitProc: missing OpExecuteCallableKHR"
                );
            }
            _ => {}
        }
    }

    let (rq_cs_pre, rq_cs_opt) = lower_and_audit(
        "cs_6_6_rayquery_tri_and_aabb_attrs.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("rq_cs_pre", &rq_cs_pre), ("rq_cs_post", &rq_cs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE),
            "{tag}: missing GLCompute"
        );
        assert!(
            has_cap(&insts, CAP_RAY_QUERY_KHR),
            "{tag}: missing RayQueryKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: missing RayQueryInitialize"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: missing RayQueryProceed"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR),
            "{tag}: missing ConfirmIntersection"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR),
            "{tag}: missing GenerateIntersection"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
            "{tag}: missing GetIntersectionType"
        );
    }

    let (rq_ps_pre, rq_ps_opt) =
        lower_and_audit("ps_6_6_rayquery_inline_shadow_ao.dxil", WaveTarget::Wave64);
    for (tag, words) in [("rq_ps_pre", &rq_ps_pre), ("rq_ps_post", &rq_ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_FRAGMENT),
            "{tag}: missing Fragment"
        );
        assert!(
            has_cap(&insts, CAP_RAY_QUERY_KHR),
            "{tag}: missing RayQueryKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: missing RayQueryInitialize"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: missing RayQueryProceed"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_TERMINATE_KHR),
            "{tag}: missing RayQueryTerminate (Abort)"
        );
    }
}

#[test]
fn entry841_wave64_wave32_f16_i16_i64_bab_templated_and_rdna2_audit() {
    // 1. Wave64 fixture compiled for BOTH Wave64 and Wave32 targets + wave size reflection check
    let w64_bytes = load_fixture("cs_6_6_wave64_f16_i16_i64_bab_templated.dxil");
    let w64_container = parse_dxbc_container(&w64_bytes).expect("parse w64");
    assert_eq!(
        extract_dxil_wave_size(&w64_container).expect("wave size w64"),
        Some(64)
    );

    let (_w64_pre, w64_opt) = lower_and_audit(
        "cs_6_6_wave64_f16_i16_i64_bab_templated.dxil",
        WaveTarget::Wave64,
    );
    let (_w64_on32_pre, w64_on32_opt) = lower_and_audit(
        "cs_6_6_wave64_f16_i16_i64_bab_templated.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("w64_opt", &w64_opt), ("w64_on32_opt", &w64_on32_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: missing Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: missing Int16");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: missing Int64");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: missing GroupNonUniformArithmetic"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: missing GroupNonUniformBallot"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: missing GroupNonUniformShuffle"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_FADD),
            "{tag}: missing GroupNonUniformFAdd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_IADD),
            "{tag}: missing GroupNonUniformIAdd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SMIN),
            "{tag}: missing GroupNonUniformSMin"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SMAX),
            "{tag}: missing GroupNonUniformSMax"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: missing GroupNonUniformShuffle"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "{tag}: missing BroadcastFirst"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: missing Ballot"
        );
    }

    // 2. Wave32 fixture compiled for BOTH Wave32 and Wave64 targets + wave size reflection check
    let w32_bytes = load_fixture("cs_6_6_wave32_shuffle_ballot_bab_templated.dxil");
    let w32_container = parse_dxbc_container(&w32_bytes).expect("parse w32");
    assert_eq!(
        extract_dxil_wave_size(&w32_container).expect("wave size w32"),
        Some(32)
    );

    let (_w32_pre, w32_opt) = lower_and_audit(
        "cs_6_6_wave32_shuffle_ballot_bab_templated.dxil",
        WaveTarget::Wave32,
    );
    let (_w32_on64_pre, w32_on64_opt) = lower_and_audit(
        "cs_6_6_wave32_shuffle_ballot_bab_templated.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("w32_opt", &w32_opt), ("w32_on64_opt", &w32_on64_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: missing Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: missing Int16");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: missing Int64");
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: missing Shuffle"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: missing Ballot"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: missing BallotBitCount"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_UMAX),
            "{tag}: missing UMax"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_AND),
            "{tag}: missing BitwiseAnd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_OR),
            "{tag}: missing BitwiseOr"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_XOR),
            "{tag}: missing BitwiseXor"
        );
    }

    // 3. LocalShaderCache Wave64 vs Wave32 key separation & deterministic round-trip
    let cache_dir = std::env::temp_dir().join(format!("al_entry841_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_wave64_f16_i16_i64_bab_templated.dxil",
        source_bytes: &w64_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry841-audit",
        device_vendor_id: 0x10DE,
        device_id: 0x2684,
        driver_version: 560_000,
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
        .expect("cache miss w64");
    assert!(!miss64.cache_hit);
    let hit64 = cache
        .load_or_compile_bytes("w64", &key64, None, || {
            panic!("cache hit w64 should not recompile");
        })
        .expect("cache hit w64");
    assert!(hit64.cache_hit);
    assert_eq!(hit64.spirv_words, w64_opt);

    let miss32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            let report = validate_spirv(&w64_on32_opt)?;
            Ok((w64_on32_opt.len(), w64_on32_opt.clone(), report))
        })
        .expect("cache miss w32");
    assert!(!miss32.cache_hit);
    let hit32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            panic!("cache hit w32 should not recompile");
        })
        .expect("cache hit w32");
    assert!(hit32.cache_hit);
    assert_eq!(hit32.spirv_words, w64_on32_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // 4. RDNA2 IR Wave64 -> Wave32 & WWM subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry841_rdna2_wave_audit",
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
        assert!(
            report.wave64_ops_lowered >= 3,
            "{target:?}: expected wave64 ops lowered"
        );
        assert!(
            report.subgroup_ops_emitted >= 3,
            "{target:?}: expected subgroup ops emitted"
        );
        structurize_cfg(&mut m).expect("structurize_cfg");
        let spv = emit_spirv(&m).expect("emit_spirv after RDNA2 wave lowering");
        validate_spirv(&spv.words).expect("validate_spirv on RDNA2 wave-lowered module");
        run_external_spirv_val(&format!("rdna2_ir_{target:?}"), &spv.words);
    }
}

#[test]
fn entry841_fuzz_1000_dxil_spv_opt_validator() {
    let standalone_names = [
        "ps_6_6_msaa_array_gather_cmp_offsets.dxil",
        "cs_6_6_nested_cfg_switch_loop_phi.dxil",
        "ps_6_6_nested_cfg_switch_discard_phi.dxil",
        "ms_6_6_nested_cfg_switch_mesh_emit.dxil",
        "as_6_6_packed_payload_cull.dxil",
        "ms_6_6_packed_payload_prim_attrs.dxil",
        "ps_6_6_mesh_prim_attrs_interp.dxil",
        "cs_6_6_rayquery_tri_and_aabb_attrs.dxil",
        "ps_6_6_rayquery_inline_shadow_ao.dxil",
        "cs_6_6_wave64_f16_i16_i64_bab_templated.dxil",
        "cs_6_6_wave32_shuffle_ballot_bab_templated.dxil",
    ];
    let lib_bytes = load_fixture("lib_6_6_dxr_traced_callable_report_hit.dxil");

    let mut dxil_corpus: Vec<Vec<u8>> = standalone_names.iter().map(|n| load_fixture(n)).collect();
    dxil_corpus.push(lib_bytes.clone());

    let mut spv_corpus: Vec<Vec<u32>> = Vec::new();
    for name in standalone_names {
        let bytes = load_fixture(name);
        let c = parse_dxbc_container(&bytes).expect("seed parse");
        let lowered = lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
        spv_corpus.push(lowered.spirv.words);
    }
    let no_local: BTreeMap<u32, u32> = BTreeMap::new();
    for export in [
        "RayGen",
        "IntersectSphere",
        "AnyHitAlpha",
        "ClosestHitProc",
        "MissSky",
        "EvalBrdf",
    ] {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            export,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .expect("seed dxr lower");
        spv_corpus.push(compiled.spirv.words);
    }
    assert_eq!(dxil_corpus.len(), 12);
    assert_eq!(spv_corpus.len(), 17);

    // Deterministic xorshift64 PRNG
    let mut state: u64 = 0x8410_CAFE_BABE_1337;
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
                // Single-byte bitflip
                let pos = (next_u64() as usize) % buf.len();
                buf[pos] ^= 1u8 << (next_u64() % 8);
            }
            1 => {
                // Multi-byte overwrite in payload region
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
                // Truncation
                let new_len = (next_u64() as usize) % buf.len().max(1);
                buf.truncate(new_len);
            }
            3 => {
                // Chunk length / offset perturbation
                if buf.len() >= 40 {
                    let pos = 20 + ((next_u64() as usize) % 20);
                    buf[pos] = buf[pos].wrapping_add((next_u64() & 0x7F) as u8);
                }
            }
            4 => {
                // Trailing garbage append
                let extra = 1 + ((next_u64() as usize) % 64);
                for _ in 0..extra {
                    buf.push((next_u64() & 0xFF) as u8);
                }
            }
            _ => {
                // Swap two 4-byte words inside DXIL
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
            if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz841", wave, None) {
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
                // Bitflip inside body
                if words.len() > 5 {
                    let pos = 5 + ((next_u64() as usize) % (words.len() - 5));
                    words[pos] ^= 1u32 << (next_u64() % 32);
                }
            }
            1 => {
                // Header word corruption
                let pos = (next_u64() as usize) % words.len().min(5);
                words[pos] = next_u64() as u32;
            }
            2 => {
                // Truncate
                let new_len = (next_u64() as usize) % words.len().max(1);
                words.truncate(new_len);
            }
            3 => {
                // Zero out an instruction word
                if words.len() > 6 {
                    let pos = 5 + ((next_u64() as usize) % (words.len() - 5));
                    words[pos] = 0;
                }
            }
            _ => {
                // Append bogus opcode word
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
        "entry841_fuzz_1000: dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
    );
}
