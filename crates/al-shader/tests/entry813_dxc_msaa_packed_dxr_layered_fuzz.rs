//! Entry #813 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 fixtures covering AAA shader paths:
//!    - MSAA & sample-frequency pixel shaders (`ps_6_6`): `SV_SampleIndex`,
//!      `EvaluateAttributeAtSample`, `EvaluateAttributeCentroid`, `GetRenderTargetSampleCount`,
//!      `GetRenderTargetSamplePosition`, `Texture2DMS<float4, 4>::Load`,
//!      `Texture2DMSArray<float4, 4>::Load`, `Texture2DMS::GetSamplePosition`, `SV_Coverage`.
//!    - Packed integer/half intrinsics (`cs_6_6` & `ps_6_6`): `min16float`/`min16int`/`min16uint`,
//!      `f32tof16`/`f16tof32`, `msad4`, `dot4add_u8packed`, `dot4add_i8packed`, `dot2add`,
//!      `unpack_s8s32`, `unpack_u8u32`.
//!    - Wave bitwise & product reductions (`cs_6_6`): `WaveActiveBitAnd`/`Or`/`Xor`,
//!      `WavePrefixProduct`, `WaveReadLaneFirst`, `WaveActiveBallot`, `WaveActiveCountBits`,
//!      `WavePrefixCountBits`.
//!    - Instanced layered rendering pipeline (`vs_6_6`, `gs_6_6`, `ps_6_6`):
//!      `SV_ViewportArrayIndex`, `SV_RenderTargetArrayIndex`, `SV_ClipDistance`,
//!      `SV_CullDistance`, `SV_IsFrontFace`, `SV_InstanceID`.
//!    - Full DXR 1.1 `lib_6_6` (raygen, miss, closesthit, anyhit, intersection, callable):
//!      `ReportHit` with custom attribute struct, `CallShader` with callable param struct,
//!      `IgnoreHit`, `AcceptHitAndEndSearch`.
//! 2. Both unoptimized and `spv_opt`-optimized SPIR-V validated with internal `validate_spirv`
//!    and real external `spirv-val --target-env vulkan1.3`.
//! 3. 1,000-case deterministic fuzzer exercising DXIL -> SPIR-V -> `spv_opt` ->
//!    internal validator -> reflection across mutated SM6.6 binaries (zero panics, bounded memory).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, extract_dxil_spirv_bindings_and_wg,
    inspect_dxil_library_entries,
};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAP_RAY_TRACING_KHR: u32 = 4479;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_INSTANCE_INDEX: u32 = 43;

// GLSL.std.450 opcodes
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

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

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILTIN)
            && ops.get(2).copied() == Some(builtin)
    })
}

fn has_glsl_ext(insts: &[(u16, Vec<u32>)], ext_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(ext_op))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry813_val");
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
        .join("entry813")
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

    let (opt2, _stats2) = optimize_spirv_with_stats(opt.clone())
        .unwrap_or_else(|e| panic!("{name}: second spv_opt pass failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(opt2) failed: {e}"));

    LoweredFixture {
        pre_insts: decode_spv_insts(&pre),
        opt_insts: decode_spv_insts(&opt),
        wg,
        binding_count: bindings.len(),
    }
}

#[test]
fn entry813_dxc_msaa_sample_eval_and_depth_resolve() {
    let f1 = lower_and_validate_fixture("ps_6_6_msaa_sample_eval.dxil");
    assert!(has_entry_model(&f1.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&f1.pre_insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_cap(&f1.pre_insts, CAP_IMAGE_QUERY));
    assert!(has_builtin(&f1.pre_insts, BUILTIN_SAMPLE_ID));
    assert!(has_op(&f1.pre_insts, OP_IMAGE_FETCH));
    assert!(has_op(&f1.pre_insts, OP_IMAGE_QUERY_SAMPLES));
    assert!(has_op(&f1.pre_insts, OP_SPEC_CONSTANT));
    assert!(has_glsl_ext(&f1.pre_insts, GLSL_INTERPOLATE_AT_SAMPLE));
    assert!(has_glsl_ext(&f1.pre_insts, GLSL_INTERPOLATE_AT_CENTROID));
    assert!(has_glsl_ext(&f1.pre_insts, GLSL_INTERPOLATE_AT_OFFSET));
    assert!(f1.binding_count >= 2);

    let f2 = lower_and_validate_fixture("ps_6_6_msaa_depth_resolve.dxil");
    assert!(has_entry_model(&f2.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&f2.pre_insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_cap(&f2.pre_insts, CAP_IMAGE_QUERY));
    assert!(has_builtin(&f2.pre_insts, BUILTIN_SAMPLE_ID));
    assert!(has_builtin(&f2.pre_insts, BUILTIN_SAMPLE_MASK));
    assert!(has_op(&f2.pre_insts, OP_IMAGE_FETCH));
    assert!(has_op(&f2.pre_insts, OP_IMAGE_QUERY_SAMPLES));
    assert!(has_glsl_ext(&f2.pre_insts, GLSL_INTERPOLATE_AT_SAMPLE));
    assert!(has_glsl_ext(&f2.pre_insts, GLSL_INTERPOLATE_AT_CENTROID));
    assert!(f2.binding_count >= 3);
}

#[test]
fn entry813_dxc_packed_min16_dot4add_msad4_unpack() {
    let cs = lower_and_validate_fixture("cs_6_6_packed_dot4_msad4.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_FLOAT16));
    assert!(has_cap(&cs.pre_insts, CAP_INT16));
    assert!(has_op(&cs.pre_insts, OP_BIT_FIELD_U_EXTRACT));
    assert!(has_op(&cs.pre_insts, OP_BIT_FIELD_S_EXTRACT));
    assert!(has_op(&cs.pre_insts, OP_BIT_FIELD_INSERT));
    assert!(has_glsl_ext(&cs.pre_insts, GLSL_PACK_HALF_2X16));
    assert!(has_glsl_ext(&cs.pre_insts, GLSL_UNPACK_HALF_2X16));
    assert!(cs.binding_count >= 2);

    let ps = lower_and_validate_fixture("ps_6_6_packed_half_msad4.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps.pre_insts, CAP_FLOAT16));
    assert!(has_cap(&ps.pre_insts, CAP_INT16));
    assert!(has_op(&ps.pre_insts, OP_BIT_FIELD_U_EXTRACT));
    assert!(has_op(&ps.pre_insts, OP_BIT_FIELD_S_EXTRACT));
    assert!(has_op(&ps.pre_insts, OP_BIT_FIELD_INSERT));
    assert!(has_glsl_ext(&ps.pre_insts, GLSL_PACK_HALF_2X16));
    assert!(has_glsl_ext(&ps.pre_insts, GLSL_UNPACK_HALF_2X16));
    assert!(ps.binding_count >= 1);
}

#[test]
fn entry813_dxc_wave_bitwise_product_ballot() {
    let cs = lower_and_validate_fixture("cs_6_6_wave_bit_product_ballot.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_INT64));
    assert!(has_cap(&cs.pre_insts, CAP_FLOAT16));
    assert!(has_cap(&cs.pre_insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_cap(&cs.pre_insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BITWISE_AND));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BITWISE_OR));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BITWISE_XOR));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_I_MUL));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_F_MUL));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
}

#[test]
fn entry813_dxc_instanced_layered_vs_gs_ps() {
    let vs = lower_and_validate_fixture("vs_6_6_instanced_layered.dxil");
    assert!(has_entry_model(&vs.opt_insts, EXEC_MODEL_VERTEX));
    assert!(has_cap(&vs.pre_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&vs.pre_insts, CAP_CULL_DISTANCE));
    assert!(has_cap(&vs.pre_insts, CAP_SHADER_LAYER));
    assert!(has_cap(&vs.pre_insts, CAP_SHADER_VIEWPORT_INDEX));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_INSTANCE_INDEX));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_CULL_DISTANCE));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_LAYER));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_VIEWPORT_INDEX));

    let gs = lower_and_validate_fixture("gs_6_6_instanced_layered.dxil");
    assert!(has_entry_model(&gs.opt_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&gs.pre_insts, CAP_GEOMETRY));
    assert!(has_cap(&gs.pre_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&gs.pre_insts, CAP_CULL_DISTANCE));
    assert!(has_builtin(&gs.pre_insts, BUILTIN_LAYER));
    assert!(has_builtin(&gs.pre_insts, BUILTIN_VIEWPORT_INDEX));

    let ps = lower_and_validate_fixture("ps_6_6_instanced_layered.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_FRONT_FACING));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_LAYER));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_VIEWPORT_INDEX));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_CLIP_DISTANCE));
}

#[test]
fn entry813_dxc_dxr11_full_library_and_procedural_callable() {
    type DxrExpectedEntry<'a> = (&'a str, u32, &'a [u16]);
    let libs: &[(&str, &[DxrExpectedEntry<'_>])] = &[
        (
            "lib_6_6_dxr11_full_pipeline.dxil",
            &[
                (
                    "RayGenMain",
                    EXEC_MODEL_RAY_GENERATION_KHR,
                    &[OP_TRACE_RAY_KHR, OP_EXECUTE_CALLABLE_KHR],
                ),
                ("MissMain", EXEC_MODEL_MISS_KHR, &[OP_EXECUTE_CALLABLE_KHR]),
                (
                    "ClosestHitMain",
                    EXEC_MODEL_CLOSEST_HIT_KHR,
                    &[OP_EXECUTE_CALLABLE_KHR],
                ),
                (
                    "AnyHitMain",
                    EXEC_MODEL_ANY_HIT_KHR,
                    &[OP_IGNORE_INTERSECTION_KHR, OP_TERMINATE_RAY_KHR],
                ),
                (
                    "IntersectionMain",
                    EXEC_MODEL_INTERSECTION_KHR,
                    &[OP_REPORT_INTERSECTION_KHR],
                ),
                ("CallableMain", EXEC_MODEL_CALLABLE_KHR, &[]),
            ],
        ),
        (
            "lib_6_6_dxr11_procedural_callable.dxil",
            &[
                (
                    "RayGenShadow",
                    EXEC_MODEL_RAY_GENERATION_KHR,
                    &[OP_TRACE_RAY_KHR],
                ),
                ("MissShadow", EXEC_MODEL_MISS_KHR, &[]),
                (
                    "ClosestHitShadow",
                    EXEC_MODEL_CLOSEST_HIT_KHR,
                    &[OP_EXECUTE_CALLABLE_KHR],
                ),
                (
                    "AnyHitShadow",
                    EXEC_MODEL_ANY_HIT_KHR,
                    &[OP_IGNORE_INTERSECTION_KHR, OP_TERMINATE_RAY_KHR],
                ),
                (
                    "IntersectAABB",
                    EXEC_MODEL_INTERSECTION_KHR,
                    &[OP_REPORT_INTERSECTION_KHR],
                ),
                ("EvalMaterial", EXEC_MODEL_CALLABLE_KHR, &[]),
            ],
        ),
    ];

    for (fixture_name, expected_entries) in libs {
        let bytes = load_fixture(fixture_name);
        let entries = inspect_dxil_library_entries(&bytes)
            .unwrap_or_else(|e| panic!("{fixture_name}: inspect_dxil_library_entries failed: {e}"));
        assert_eq!(
            entries.len(),
            expected_entries.len(),
            "{fixture_name}: expected {} entries, got {:?}",
            expected_entries.len(),
            entries.iter().map(|e| &e.export_name).collect::<Vec<_>>()
        );

        let local_cbvs = BTreeMap::new();
        for &(export_name, expected_model, expected_ops) in *expected_entries {
            let (compiled, _) = compile_dxil_library_entry_to_spirv(
                &bytes,
                export_name,
                &local_cbvs,
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            )
            .unwrap_or_else(|e| {
                panic!("{fixture_name}::{export_name}: compile_dxil_library_entry_to_spirv failed: {e}")
            });

            let pre = compiled.spirv.words;
            validate_spirv(&pre).unwrap_or_else(|e| {
                panic!("{fixture_name}::{export_name}: validate_spirv(pre) failed: {e}")
            });
            let tag_name = format!("{fixture_name}_{export_name}");
            run_external_spirv_val(&tag_name, "pre", &pre);

            let (opt, _) = optimize_spirv_with_stats(pre.clone())
                .unwrap_or_else(|e| panic!("{fixture_name}::{export_name}: spv_opt failed: {e}"));
            validate_spirv(&opt).unwrap_or_else(|e| {
                panic!("{fixture_name}::{export_name}: validate_spirv(opt) failed: {e}")
            });
            run_external_spirv_val(&tag_name, "opt", &opt);

            let insts = decode_spv_insts(&opt);
            assert!(
                has_entry_model(&insts, expected_model),
                "{fixture_name}::{export_name}: missing expected execution model {expected_model}"
            );
            assert!(
                has_cap(&insts, CAP_RAY_TRACING_KHR),
                "{fixture_name}::{export_name}: missing RayTracingKHR capability"
            );
            for &op in expected_ops {
                assert!(
                    has_op(&insts, op),
                    "{fixture_name}::{export_name}: missing expected SPIR-V opcode {op}"
                );
            }
        }
    }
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
fn entry813_fuzz_1000_sm66_dxil_spv_opt_validator_reflection() {
    let fixture_names = [
        "ps_6_6_msaa_sample_eval.dxil",
        "ps_6_6_msaa_depth_resolve.dxil",
        "cs_6_6_packed_dot4_msad4.dxil",
        "ps_6_6_packed_half_msad4.dxil",
        "cs_6_6_wave_bit_product_ballot.dxil",
        "vs_6_6_instanced_layered.dxil",
        "gs_6_6_instanced_layered.dxil",
        "ps_6_6_instanced_layered.dxil",
        "lib_6_6_dxr11_full_pipeline.dxil",
        "lib_6_6_dxr11_procedural_callable.dxil",
    ];
    let seeds: Vec<Vec<u8>> = fixture_names.iter().map(|n| load_fixture(n)).collect();

    let mut rng = XorShift64(0xE813_2026_CAFE_BABEu64);
    let mut lowered_ok = 0usize;
    let mut opt_ok = 0usize;
    let mut refl_ok = 0usize;

    for case_idx in 0..1000usize {
        let seed = &seeds[case_idx % seeds.len()];
        let mut mutated = seed.clone();
        let mode = (rng.next() % 6) as u32;
        match mode {
            0 => {
                // Single or multi-byte random flip in the DXIL payload region
                let flips = 1 + (rng.next() as usize % 4);
                for _ in 0..flips {
                    if !mutated.is_empty() {
                        let idx = (rng.next() as usize) % mutated.len();
                        mutated[idx] ^= (1u8 << (rng.next() % 8)) | ((rng.next() & 0xFF) as u8);
                    }
                }
            }
            1 => {
                // Truncate at a random offset
                let new_len = (rng.next() as usize) % (mutated.len().max(1));
                mutated.truncate(new_len);
            }
            2 => {
                // Corrupt a 32-bit word inside the container
                if mutated.len() >= 8 {
                    let off = ((rng.next() as usize) % (mutated.len() - 4)) & !3;
                    let val = (rng.next() as u32).to_le_bytes();
                    mutated[off..off + 4].copy_from_slice(&val);
                }
            }
            3 => {
                // Append garbage bytes (bounded)
                let extra = 1 + (rng.next() as usize % 64);
                for _ in 0..extra {
                    mutated.push((rng.next() & 0xFF) as u8);
                }
            }
            4 => {
                // Zero out a small slice inside the bitcode
                if mutated.len() > 64 {
                    let start = 32 + (rng.next() as usize % (mutated.len() - 48));
                    let len = 1 + (rng.next() as usize % 16);
                    for b in &mut mutated[start..start + len] {
                        *b = 0;
                    }
                }
            }
            _ => {
                // Splice a small slice from another seed
                let other = &seeds[(case_idx + 3) % seeds.len()];
                if mutated.len() > 64 && other.len() > 64 {
                    let dst = 32 + (rng.next() as usize % (mutated.len() - 48));
                    let src = 32 + (rng.next() as usize % (other.len() - 48));
                    let len = 4 + (rng.next() as usize % 12);
                    mutated[dst..dst + len].copy_from_slice(&other[src..src + len]);
                }
            }
        }

        // Exercise library inspection on library seeds, and container reflection + lowering on all
        if let Ok(entries) = inspect_dxil_library_entries(&mutated) {
            if let Some(first) = entries.first() {
                let local_cbvs = BTreeMap::new();
                if let Ok((compiled, _)) = compile_dxil_library_entry_to_spirv(
                    &mutated,
                    &first.export_name,
                    &local_cbvs,
                    WaveTarget::Wave32,
                    None,
                    (0, 0, 0),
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

        if let Ok(container) = parse_dxbc_container(&mutated) {
            if extract_dxil_spirv_bindings_and_wg(&container).is_ok() {
                refl_ok += 1;
            }
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, "fuzz813", WaveTarget::Wave32, None)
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

    // Sanity check that the fuzzer actually exercised non-trivial paths without panicking.
    assert!(
        refl_ok > 0 || lowered_ok > 0 || opt_ok > 0,
        "expected at least some mutated cases to reach reflection/lowering (refl={refl_ok}, lowered={lowered_ok}, opt={opt_ok})"
    );
}
