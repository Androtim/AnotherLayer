//! Entry #838 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 AAA shader fixtures:
//!    - `cs_6_6_wave_radix_histogram`: Wave-cooperative radix histogram & prefix-sum
//!      (`WavePrefixSum`, `WaveActiveBallot`, `WaveActiveBitOr`, `WaveActiveCountBits`,
//!      `groupshared` reduction + `GroupMemoryBarrierWithGroupSync`).
//!    - `ps_6_6_bindless_gbuffer_depth_cov`: Bindless multi-material G-buffer
//!      (`ResourceDescriptorHeap` + `SamplerDescriptorHeap` + `NonUniformResourceIndex` +
//!      `SampleGrad` + `SampleBias` + `SV_Coverage` + `SV_DepthLessEqual`).
//!    - `vs_6_6_csm4_instanced` + `gs_6_6_csm4_instanced` + `ps_6_6_csm4_alpha_cutout`:
//!      4-cascade CSM instanced Geometry Shader (`[instance(4)]`, `SV_GSInstanceID`,
//!      `SV_RenderTargetArrayIndex`, `SV_ClipDistance`, `RestartStrip()`, alpha-cutout `discard` PS).
//!    - `cs_6_6_atomics64_packed16`: `RWByteAddressBuffer` & `RWStructuredBuffer` 64-bit integer
//!      atomics (`InterlockedAdd64`, `InterlockedMin64`, `InterlockedMax64`,
//!      `InterlockedCompareExchange64`) + packed `float16_t`/`uint16_t` struct `Load<T>`/`Store<T>`.
//!    - `cs_6_6_sparse_vol3d_clipmap`: 3D sparse volumetric clipmap (`Texture3D.SampleLevel` with
//!      `CheckAccessFullyMapped` residency status + `RWTexture3D` mip write + `GetDimensions`).
//!    - `as_6_6_lod_meshlet_cull` + `ms_6_6_lod_vrs_cull_rtai`: Dynamic LOD meshlet culling with
//!      per-primitive `SV_ShadingRate` (VRS), `SV_CullPrimitive`, and `SV_RenderTargetArrayIndex`.
//!    - `lib_6_6_dxr_callable_rq_in_chit`: DXR 1.1 library combining `TraceRay` + procedural AABB
//!      `Intersection` + `Callable` material shader (`CallShader`) + inline `RayQuery` shadow ray
//!      inside `ClosestHit` + `Miss`.
//! 2. Bit-identical emission determinism, `spv_opt` fixed-point idempotence, `LocalShaderCache`
//!    round-trip determinism, internal `validate_spirv`, and external Khronos
//!    `spirv-val --target-env vulkan1.3` on BOTH pre-opt and post-opt SPIR-V.
//! 3. Deterministic 1,000-case fuzzer mutating all 10 DXIL fixtures and all 14 lowered SPIR-V
//!    modules through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries};

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_IADD: u16 = 234;
const OP_ATOMIC_SMIN: u16 = 236;
const OP_ATOMIC_UMIN: u16 = 237;
const OP_ATOMIC_SMAX: u16 = 238;
const OP_ATOMIC_UMAX: u16 = 239;
const OP_ATOMIC_OR: u16 = 241;
const OP_KILL: u16 = 252;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_IADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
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
const CAP_GEOMETRY: u32 = 2;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SPARSE_RESIDENCY: u32 = 55;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_FRAGMENT_SHADING_RATE_KHR: u32 = 4422;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GEN_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Storage classes
const STORAGE_CLASS_OUTPUT: u32 = 3;
const STORAGE_CLASS_WORKGROUP: u32 = 4;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_NON_UNIFORM: u32 = 5300;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_PRIMITIVE_SHADING_RATE_KHR: u32 = 4432;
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
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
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

fn output_locations(insts: &[(u16, Vec<u32>)]) -> BTreeSet<u32> {
    let mut output_vars = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_VARIABLE && ops.get(2).copied() == Some(STORAGE_CLASS_OUTPUT) {
            if let Some(&id) = ops.get(1) {
                output_vars.insert(id);
            }
        }
    }
    let mut locs = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_LOCATION) {
            if let (Some(&target), Some(&loc)) = (ops.first(), ops.get(2)) {
                if output_vars.contains(&target) {
                    locs.insert(loc);
                }
            }
        }
    }
    locs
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry838_val");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let spv_path = tmp_dir.join(format!("{name}_{tag}.spv"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp .spv");
    let out = Command::new(&val_bin)
        .args(["--target-env", "vulkan1.3"])
        .arg(&spv_path)
        .output()
        .expect("invoke spirv-val");
    assert!(
        out.status.success(),
        "spirv-val FAILED on {name} ({tag}):\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("entry838")
        .join(name)
}

fn load_fixture(name: &str) -> Vec<u8> {
    let p = fixture_path(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", p.display()))
}

struct VerifiedModule {
    raw_words: Vec<u32>,
    opt_words: Vec<u32>,
    raw_insts: Vec<(u16, Vec<u32>)>,
    opt_insts: Vec<(u16, Vec<u32>)>,
}

fn lower_verify_and_optimize(name: &str) -> VerifiedModule {
    let bytes = load_fixture(name);
    let container = parse_dxbc_container(&bytes)
        .unwrap_or_else(|e| panic!("parse_dxbc_container({name}) failed: {e}"));

    let lowered_a = lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("lower_dxbc_to_spirv({name}) #1 failed: {e}"));
    let lowered_b = lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("lower_dxbc_to_spirv({name}) #2 failed: {e}"));
    assert_eq!(
        lowered_a.spirv.words, lowered_b.spirv.words,
        "{name}: DXIL -> SPIR-V lowering must be bit-identical across runs"
    );
    assert_eq!(lowered_a.spirv.words.first().copied(), Some(SPIRV_MAGIC));

    validate_spirv(&lowered_a.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv (pre-opt) failed: {e}"));
    run_external_spirv_val(name, "preopt", &lowered_a.spirv.words);

    let (opt_words, _stats) = optimize_spirv_with_stats(lowered_a.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv (post-opt) failed: {e}"));
    run_external_spirv_val(name, "postopt", &opt_words);

    // Fixed-point determinism check on second spv_opt pass
    let (opt_again, _) = optimize_spirv_with_stats(opt_words.clone())
        .unwrap_or_else(|e| panic!("{name}: second spv_opt pass failed: {e}"));
    assert_eq!(
        opt_words, opt_again,
        "{name}: spv_opt must reach a deterministic fixed point"
    );

    let raw_insts = decode_spv_insts(&lowered_a.spirv.words);
    let opt_insts = decode_spv_insts(&opt_words);
    VerifiedModule {
        raw_words: lowered_a.spirv.words,
        opt_words,
        raw_insts,
        opt_insts,
    }
}

#[test]
fn entry838_cs_6_6_wave_radix_histogram() {
    let m = lower_verify_and_optimize("cs_6_6_wave_radix_histogram.dxil");
    assert!(has_entry_model(&m.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&m.opt_insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_cap(&m.opt_insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_op(&m.opt_insts, OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&m.opt_insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
    assert!(has_op(&m.opt_insts, OP_GROUP_NON_UNIFORM_BITWISE_OR));
    assert!(has_op(&m.opt_insts, OP_GROUP_NON_UNIFORM_IADD));
    assert!(has_op(&m.opt_insts, OP_CONTROL_BARRIER));
    assert!(has_op(&m.opt_insts, OP_ATOMIC_IADD));
    assert!(has_var_storage_class(&m.opt_insts, STORAGE_CLASS_WORKGROUP));
    // Repeat lowering 4 times to guard against HashMap-order nondeterminism in spv_opt LCD hoisting.
    let bytes = load_fixture("cs_6_6_wave_radix_histogram.dxil");
    let container = parse_dxbc_container(&bytes).expect("parse wave radix fixture");
    for run in 0..4 {
        let again = lower_dxbc_to_spirv(
            &container,
            "cs_6_6_wave_radix_histogram.dxil",
            WaveTarget::Wave32,
            None,
        )
        .unwrap_or_else(|e| panic!("Wave32 repeat #{run} failed: {e}"));
        assert_eq!(
            m.raw_words, again.spirv.words,
            "cs_6_6_wave_radix_histogram must be bit-identical on repeat #{run}"
        );
    }
    let w64 = lower_dxbc_to_spirv(
        &container,
        "cs_6_6_wave_radix_histogram.dxil",
        WaveTarget::Wave64,
        None,
    )
    .expect("Wave64 lowering failed");
    validate_spirv(&w64.spirv.words).expect("Wave64 pre-opt validate_spirv failed");
    run_external_spirv_val(
        "cs_6_6_wave_radix_histogram_w64",
        "preopt",
        &w64.spirv.words,
    );
    assert!(!m.raw_words.is_empty() && !m.opt_words.is_empty());
}

#[test]
fn entry838_ps_6_6_bindless_gbuffer_depth_cov() {
    let m = lower_verify_and_optimize("ps_6_6_bindless_gbuffer_depth_cov.dxil");
    assert!(has_entry_model(&m.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&m.opt_insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_dec(&m.opt_insts, DEC_NON_UNIFORM));
    assert!(has_op(&m.opt_insts, OP_TYPE_RUNTIME_ARRAY));
    assert!(has_op(&m.opt_insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(has_op(&m.opt_insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    assert!(has_builtin(&m.opt_insts, BUILTIN_SAMPLE_MASK));
    assert!(has_builtin(&m.opt_insts, BUILTIN_FRAG_DEPTH));
    assert!(has_exec_mode(&m.opt_insts, EXEC_MODE_DEPTH_LESS));
    let locs = output_locations(&m.opt_insts);
    assert!(
        locs.contains(&0) && locs.contains(&1),
        "expected G-buffer output locations 0 & 1, got {locs:?}"
    );
}

#[test]
fn entry838_csm4_instanced_vs_gs_ps_pipeline() {
    let vs = lower_verify_and_optimize("vs_6_6_csm4_instanced.dxil");
    assert!(has_entry_model(&vs.opt_insts, EXEC_MODEL_VERTEX));

    let gs = lower_verify_and_optimize("gs_6_6_csm4_instanced.dxil");
    assert!(has_entry_model(&gs.opt_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&gs.opt_insts, CAP_GEOMETRY));
    assert!(has_cap(&gs.opt_insts, CAP_CLIP_DISTANCE));
    assert!(has_exec_mode_val(&gs.opt_insts, EXEC_MODE_INVOCATIONS, 4));
    assert!(has_exec_mode_val(
        &gs.opt_insts,
        EXEC_MODE_OUTPUT_VERTICES,
        6
    ));
    assert!(has_builtin(&gs.opt_insts, BUILTIN_INVOCATION_ID));
    assert!(has_builtin(&gs.opt_insts, BUILTIN_LAYER));
    assert!(has_builtin(&gs.opt_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&gs.opt_insts, BUILTIN_POSITION));
    assert!(has_op(&gs.opt_insts, OP_EMIT_VERTEX));
    assert!(has_op(&gs.opt_insts, OP_END_PRIMITIVE));

    let ps = lower_verify_and_optimize("ps_6_6_csm4_alpha_cutout.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(
        has_op(&ps.opt_insts, OP_KILL) || has_op(&ps.opt_insts, OP_DEMOTE_TO_HELPER_INVOCATION),
        "expected discard/kill or demote in alpha-cutout PS"
    );
    assert!(has_builtin(&ps.opt_insts, BUILTIN_LAYER));
    let locs = output_locations(&ps.opt_insts);
    assert!(
        locs.contains(&0),
        "expected output location 0, got {locs:?}"
    );
}

#[test]
fn entry838_cs_6_6_atomics64_packed16() {
    let m = lower_verify_and_optimize("cs_6_6_atomics64_packed16.dxil");
    assert!(has_entry_model(&m.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&m.opt_insts, CAP_INT64));
    assert!(has_cap(&m.opt_insts, CAP_INT64_ATOMICS));
    assert!(
        has_cap(&m.opt_insts, CAP_FLOAT16)
            || has_cap(&m.opt_insts, CAP_INT16)
            || has_cap(&m.opt_insts, CAP_STORAGE_BUFFER_16BIT_ACCESS),
        "expected 16-bit capability in packed float16_t/uint16_t shader"
    );
    assert!(has_op(&m.opt_insts, OP_ATOMIC_IADD));
    assert!(has_op(&m.opt_insts, OP_ATOMIC_SMIN));
    assert!(has_op(&m.opt_insts, OP_ATOMIC_UMIN));
    assert!(has_op(&m.opt_insts, OP_ATOMIC_SMAX));
    assert!(has_op(&m.opt_insts, OP_ATOMIC_UMAX));
    assert!(has_op(&m.opt_insts, OP_ATOMIC_EXCHANGE));
    assert!(has_op(&m.opt_insts, OP_ATOMIC_OR));
    assert!(has_op(&m.opt_insts, OP_ATOMIC_COMPARE_EXCHANGE));
}

#[test]
fn entry838_cs_6_6_sparse_vol3d_clipmap() {
    let m = lower_verify_and_optimize("cs_6_6_sparse_vol3d_clipmap.dxil");
    assert!(has_entry_model(&m.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&m.opt_insts, CAP_SPARSE_RESIDENCY));
    assert!(has_cap(&m.opt_insts, CAP_IMAGE_QUERY));
    assert!(has_op(&m.opt_insts, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD));
    assert!(has_op(&m.opt_insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT));
    assert!(has_op(&m.opt_insts, OP_IMAGE_WRITE));
    assert!(
        has_op(&m.opt_insts, OP_IMAGE_QUERY_SIZE_LOD) || has_op(&m.opt_insts, OP_IMAGE_QUERY_SIZE),
        "expected GetDimensions image size query"
    );
}

#[test]
fn entry838_as_ms_6_6_lod_vrs_cull_rtai() {
    let as_mod = lower_verify_and_optimize("as_6_6_lod_meshlet_cull.dxil");
    assert!(has_entry_model(&as_mod.opt_insts, EXEC_MODEL_TASK_EXT));
    assert!(has_cap(&as_mod.opt_insts, CAP_MESH_SHADING_EXT));
    assert!(has_op(&as_mod.opt_insts, OP_EMIT_MESH_TASKS_EXT));
    assert!(has_op(
        &as_mod.opt_insts,
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
    ));

    let ms_mod = lower_verify_and_optimize("ms_6_6_lod_vrs_cull_rtai.dxil");
    assert!(has_entry_model(&ms_mod.opt_insts, EXEC_MODEL_MESH_EXT));
    assert!(has_cap(&ms_mod.opt_insts, CAP_MESH_SHADING_EXT));
    assert!(has_cap(&ms_mod.opt_insts, CAP_FRAGMENT_SHADING_RATE_KHR));
    assert!(has_op(&ms_mod.opt_insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_exec_mode(&ms_mod.opt_insts, EXEC_MODE_OUTPUT_VERTICES));
    assert!(has_exec_mode(
        &ms_mod.opt_insts,
        EXEC_MODE_OUTPUT_PRIMITIVES_EXT
    ));
    assert!(has_exec_mode(
        &ms_mod.opt_insts,
        EXEC_MODE_OUTPUT_TRIANGLES_EXT
    ));
    assert!(has_builtin(&ms_mod.opt_insts, BUILTIN_POSITION));
    assert!(has_builtin(
        &ms_mod.opt_insts,
        BUILTIN_PRIMITIVE_SHADING_RATE_KHR
    ));
    assert!(has_builtin(&ms_mod.opt_insts, BUILTIN_CULL_PRIMITIVE_EXT));
    assert!(has_builtin(&ms_mod.opt_insts, BUILTIN_LAYER));
    assert!(!ms_mod.raw_insts.is_empty());
}

#[test]
fn entry838_lib_6_6_dxr_callable_rq_in_chit() {
    let bytes = load_fixture("lib_6_6_dxr_callable_rq_in_chit.dxil");
    let entries = inspect_dxil_library_entries(&bytes)
        .unwrap_or_else(|e| panic!("inspect_dxil_library_entries failed: {e}"));
    let names: BTreeSet<String> = entries.iter().map(|e| e.export_name.clone()).collect();
    for expected in [
        "RayGen",
        "ProceduralSphereIS",
        "MaterialCallable",
        "ClosestHit",
        "Miss",
    ] {
        assert!(
            names.contains(expected),
            "DXR library missing export {expected}; got {names:?}"
        );
    }

    let no_local = BTreeMap::new();
    let compile_and_verify = |export_name: &str| -> Vec<(u16, Vec<u32>)> {
        let (c1, _) = compile_dxil_library_entry_to_spirv(
            &bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| {
            panic!("compile_dxil_library_entry_to_spirv({export_name}) #1 failed: {e}")
        });
        let (c2, _) = compile_dxil_library_entry_to_spirv(
            &bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| {
            panic!("compile_dxil_library_entry_to_spirv({export_name}) #2 failed: {e}")
        });
        assert_eq!(
            c1.spirv.words, c2.spirv.words,
            "DXR export {export_name}: lowering must be deterministic"
        );
        validate_spirv(&c1.spirv.words).unwrap_or_else(|e| {
            panic!("DXR export {export_name} pre-opt validate_spirv failed: {e}")
        });
        run_external_spirv_val(
            &format!("lib_6_6_dxr_callable_rq_in_chit_{export_name}"),
            "preopt",
            &c1.spirv.words,
        );

        let (opt_words, _) = optimize_spirv_with_stats(c1.spirv.words.clone())
            .unwrap_or_else(|e| panic!("DXR export {export_name} spv_opt failed: {e}"));
        validate_spirv(&opt_words).unwrap_or_else(|e| {
            panic!("DXR export {export_name} post-opt validate_spirv failed: {e}")
        });
        run_external_spirv_val(
            &format!("lib_6_6_dxr_callable_rq_in_chit_{export_name}"),
            "postopt",
            &opt_words,
        );
        let (opt_again, _) = optimize_spirv_with_stats(opt_words.clone())
            .unwrap_or_else(|e| panic!("DXR export {export_name} second spv_opt failed: {e}"));
        assert_eq!(
            opt_words, opt_again,
            "DXR export {export_name}: spv_opt fixed-point"
        );

        decode_spv_insts(&opt_words)
    };

    let rg = compile_and_verify("RayGen");
    assert!(has_entry_model(&rg, EXEC_MODEL_RAY_GEN_KHR));
    assert!(has_cap(&rg, CAP_RAY_TRACING_KHR));
    assert!(has_op(&rg, OP_TRACE_RAY_KHR));

    let is = compile_and_verify("ProceduralSphereIS");
    assert!(has_entry_model(&is, EXEC_MODEL_INTERSECTION_KHR));
    assert!(has_cap(&is, CAP_RAY_TRACING_KHR));
    assert!(has_op(&is, OP_REPORT_INTERSECTION_KHR));

    let call = compile_and_verify("MaterialCallable");
    assert!(has_entry_model(&call, EXEC_MODEL_CALLABLE_KHR));
    assert!(has_cap(&call, CAP_RAY_TRACING_KHR));

    let chit = compile_and_verify("ClosestHit");
    assert!(has_entry_model(&chit, EXEC_MODEL_CLOSEST_HIT_KHR));
    assert!(has_cap(&chit, CAP_RAY_TRACING_KHR));
    assert!(has_cap(&chit, CAP_RAY_QUERY_KHR));
    assert!(has_op(&chit, OP_EXECUTE_CALLABLE_KHR));
    assert!(has_op(&chit, OP_RAY_QUERY_INITIALIZE_KHR));
    assert!(has_op(&chit, OP_RAY_QUERY_TERMINATE_KHR));
    assert!(has_op(&chit, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR));
    assert!(has_op(&chit, OP_RAY_QUERY_PROCEED_KHR));
    assert!(has_op(&chit, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR));
    assert!(has_op(&chit, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR));

    let miss = compile_and_verify("Miss");
    assert!(has_entry_model(&miss, EXEC_MODEL_MISS_KHR));
    assert!(has_cap(&miss, CAP_RAY_TRACING_KHR));
}

#[test]
fn entry838_cache_roundtrip_determinism() {
    let cache_dir =
        std::env::temp_dir().join(format!("al_shader_entry838_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("create local shader cache");

    let fixtures = [
        "cs_6_6_wave_radix_histogram.dxil",
        "ps_6_6_bindless_gbuffer_depth_cov.dxil",
        "vs_6_6_csm4_instanced.dxil",
        "gs_6_6_csm4_instanced.dxil",
        "ps_6_6_csm4_alpha_cutout.dxil",
        "cs_6_6_atomics64_packed16.dxil",
        "cs_6_6_sparse_vol3d_clipmap.dxil",
        "as_6_6_lod_meshlet_cull.dxil",
        "ms_6_6_lod_vrs_cull_rtai.dxil",
    ];

    for name in fixtures {
        let bytes = load_fixture(name);
        let key_w32 = ShaderCacheBytesKeyInput {
            source_tag: name,
            source_bytes: &bytes,
            wave_target: WaveTarget::Wave32,
            compiler_version: "entry838-audit",
            device_vendor_id: 0x10DE,
            device_id: 0x2684,
            driver_version: 560_000,
        };
        let key_w64 = ShaderCacheBytesKeyInput {
            wave_target: WaveTarget::Wave64,
            ..key_w32.clone()
        };
        assert_ne!(
            LocalShaderCache::compute_bytes_key(&key_w32).1,
            LocalShaderCache::compute_bytes_key(&key_w64).1,
            "{name}: Wave32 and Wave64 cache keys must differ"
        );

        let miss = cache
            .load_or_compile_bytes(name, &key_w32, None, || {
                let c = parse_dxbc_container(&bytes)?;
                let l = lower_dxbc_to_spirv(&c, name, WaveTarget::Wave32, None)?;
                let (opt, _) = optimize_spirv_with_stats(l.spirv.words)?;
                let report = validate_spirv(&opt)?;
                Ok((opt.len(), opt, report))
            })
            .unwrap_or_else(|e| panic!("cache miss compile failed for {name}: {e}"));
        assert!(!miss.cache_hit);

        let hit = cache
            .load_or_compile_bytes(name, &key_w32, None, || {
                panic!("cache hit for {name} should not re-compile");
            })
            .unwrap_or_else(|e| panic!("cache hit load failed for {name}: {e}"));
        assert!(hit.cache_hit);
        assert_eq!(miss.key_hex, hit.key_hex);
        assert_eq!(miss.spirv_sha256_hex, hit.spirv_sha256_hex);
        assert_eq!(miss.spirv_words, hit.spirv_words);
    }

    let stats = cache.stats();
    assert_eq!(stats.cache_misses, fixtures.len() as u64);
    assert_eq!(stats.cache_hits, fixtures.len() as u64);
    assert_eq!(stats.corrupt_evictions, 0);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn entry838_fuzz_1000_dxil_spv_opt_validator() {
    let standalone_fixtures = [
        "cs_6_6_wave_radix_histogram.dxil",
        "ps_6_6_bindless_gbuffer_depth_cov.dxil",
        "vs_6_6_csm4_instanced.dxil",
        "gs_6_6_csm4_instanced.dxil",
        "ps_6_6_csm4_alpha_cutout.dxil",
        "cs_6_6_atomics64_packed16.dxil",
        "cs_6_6_sparse_vol3d_clipmap.dxil",
        "as_6_6_lod_meshlet_cull.dxil",
        "ms_6_6_lod_vrs_cull_rtai.dxil",
    ];
    let lib_fixture = "lib_6_6_dxr_callable_rq_in_chit.dxil";

    let mut dxil_seeds: Vec<Vec<u8>> = standalone_fixtures
        .iter()
        .map(|n| load_fixture(n))
        .collect();
    let lib_bytes = load_fixture(lib_fixture);
    dxil_seeds.push(lib_bytes.clone());

    let mut spv_seeds: Vec<Vec<u32>> = Vec::with_capacity(standalone_fixtures.len() + 5);
    for (idx, name) in standalone_fixtures.iter().enumerate() {
        let container = parse_dxbc_container(&dxil_seeds[idx]).expect("parse seed");
        let lowered =
            lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None).expect("lower seed");
        spv_seeds.push(lowered.spirv.words);
    }
    let no_local = BTreeMap::new();
    for export_name in [
        "RayGen",
        "ProceduralSphereIS",
        "MaterialCallable",
        "ClosestHit",
        "Miss",
    ] {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .expect("compile DXR lib seed");
        spv_seeds.push(compiled.spirv.words);
    }

    let mut rng = XorShift64(0xE838_2026_C5A4_7913u64);
    let mut lowered_ok = 0usize;
    let mut opt_ok = 0usize;
    let mut refl_ok = 0usize;
    let mut spv_fuzz_cases = 0usize;

    for case_idx in 0..1000usize {
        if case_idx % 4 == 0 {
            spv_fuzz_cases += 1;
            let mut spv = spv_seeds[(case_idx / 4) % spv_seeds.len()].clone();
            match (rng.next() % 4) as u32 {
                0 => {
                    if spv.len() > 6 {
                        let pos = 5 + (rng.next() as usize % (spv.len() - 5));
                        spv[pos] ^= 1u32 << (rng.next() % 32);
                    }
                }
                1 => {
                    let new_len = (rng.next() as usize) % spv.len().max(1);
                    spv.truncate(new_len);
                }
                2 => {
                    if spv.len() > 6 {
                        let pos = (rng.next() as usize) % spv.len();
                        spv[pos] = rng.next() as u32;
                    }
                }
                _ => {
                    let extra = 1 + (rng.next() as usize % 8);
                    for _ in 0..extra {
                        spv.push(rng.next() as u32);
                    }
                }
            }
            let _ = validate_spirv(&spv);
            if let Ok((opt, _)) = optimize_spirv_with_stats(spv) {
                opt_ok += 1;
                let _ = validate_spirv(&opt);
            }
            continue;
        }

        let seed_idx = case_idx % dxil_seeds.len();
        let mut mutated = dxil_seeds[seed_idx].clone();
        match (rng.next() % 6) as u32 {
            0 => {
                let flips = 1 + (rng.next() as usize % 4);
                for _ in 0..flips {
                    if !mutated.is_empty() {
                        let idx = (rng.next() as usize) % mutated.len();
                        mutated[idx] ^= (1u8 << (rng.next() % 8)) | ((rng.next() & 0xFF) as u8);
                    }
                }
            }
            1 => {
                let new_len = (rng.next() as usize) % mutated.len().max(1);
                mutated.truncate(new_len);
            }
            2 => {
                if mutated.len() >= 8 {
                    let off = ((rng.next() as usize) % (mutated.len() - 4)) & !3;
                    let val = (rng.next() as u32).to_le_bytes();
                    mutated[off..off + 4].copy_from_slice(&val);
                }
            }
            3 => {
                let extra = 1 + (rng.next() as usize % 64);
                for _ in 0..extra {
                    mutated.push((rng.next() & 0xFF) as u8);
                }
            }
            4 => {
                if mutated.len() > 64 {
                    let start = 32 + (rng.next() as usize % (mutated.len() - 48));
                    let len = 1 + (rng.next() as usize % 16);
                    for b in &mut mutated[start..start + len] {
                        *b = 0;
                    }
                }
            }
            _ => {
                let other = &dxil_seeds[(case_idx + 3) % dxil_seeds.len()];
                if mutated.len() > 64 && other.len() > 64 {
                    let dst = 32 + (rng.next() as usize % (mutated.len() - 48));
                    let src = 32 + (rng.next() as usize % (other.len() - 48));
                    let len = 4 + (rng.next() as usize % 12);
                    mutated[dst..dst + len].copy_from_slice(&other[src..src + len]);
                }
            }
        }

        if seed_idx == dxil_seeds.len() - 1 {
            if let Ok(entries) = inspect_dxil_library_entries(&mutated) {
                refl_ok += 1;
                if let Some(first) = entries.first() {
                    if let Ok((compiled, _)) = compile_dxil_library_entry_to_spirv(
                        &mutated,
                        &first.export_name,
                        &no_local,
                        WaveTarget::Wave32,
                        None,
                        (0x10DE, 0x2684, 560_000),
                        None,
                    ) {
                        lowered_ok += 1;
                        let _ = validate_spirv(&compiled.spirv.words);
                        if let Ok((opt, _)) = optimize_spirv_with_stats(compiled.spirv.words) {
                            opt_ok += 1;
                            let _ = validate_spirv(&opt);
                        }
                    }
                }
            }
            continue;
        }

        if let Ok(container) = parse_dxbc_container(&mutated) {
            if extract_dxil_spirv_bindings_and_wg(&container).is_ok() {
                refl_ok += 1;
            }
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, "fuzz838", WaveTarget::Wave32, None)
            {
                lowered_ok += 1;
                let _ = validate_spirv(&lowered.spirv.words);
                if let Ok((opt, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                    opt_ok += 1;
                    let _ = validate_spirv(&opt);
                }
            }
        }
    }

    assert_eq!(spv_fuzz_cases, 250);
    assert!(
        refl_ok > 0 || lowered_ok > 0 || opt_ok > 0,
        "expected non-trivial fuzzer coverage (refl={refl_ok}, lowered={lowered_ok}, opt={opt_ok})"
    );
}
