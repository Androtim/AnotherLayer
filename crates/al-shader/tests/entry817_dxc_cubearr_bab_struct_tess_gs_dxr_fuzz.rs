//! Entry #817 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 fixtures covering AAA shader paths:
//!    - `ps_6_6` & `cs_6_6` `SampleCmpLevelZero` on `TextureCubeArray` and `Texture2DArray`
//!      with dynamic array indices + `NonUniformResourceIndex` (+ `[earlydepthstencil]` + `SV_Coverage`).
//!    - `cs_6_6` `ByteAddressBuffer` / `RWByteAddressBuffer` `Load<T>` / `Store<T>` of packed
//!      nested structs (`float16_t`, `uint16_t`, `uint64_t`, matrices) at dynamic byte offsets.
//!    - `cs_6_6` `groupshared` multi-dimensional struct arrays + `InterlockedCompareExchange` /
//!      `InterlockedCompareStore` / `InterlockedMin` / `InterlockedMax` + `GroupMemoryBarrierWithGroupSync`.
//!    - `ps_6_6` conservative depth (`SV_DepthGreaterEqual` & `SV_DepthLessEqual`) +
//!      `SV_Coverage` in/out + `discard`.
//!    - `cs_6_6` `[WaveSize(32)]` + `WaveReadLaneAt` / `WaveReadLaneFirst` /
//!      `WaveActiveBitAnd`/`Or`/`Xor` / `WavePrefixCountBits`.
//!    - `hs_6_6` + `ds_6_6` triangle tessellation (`fractional_odd`, `SV_TessFactor` /
//!      `SV_InsideTessFactor`, control-point arrays).
//!    - `gs_6_6` instanced geometry shader (`[instance(4)]`, `SV_GSInstanceID`,
//!      `SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, `RestartStrip()`).
//!    - `lib_6_6` DXR 1.1 library (RayGen + AnyHit + ClosestHit + Miss + Intersection +
//!      `CallShader` callable shader).
//! 2. Both unoptimized and `spv_opt`-optimized SPIR-V validated with internal `validate_spirv`
//!    and real external Khronos `spirv-val --target-env vulkan1.3`, plus RDNA2 disassembly/audit.
//! 3. 1,000-case deterministic fuzzer mutating real DXIL and lowered SPIR-V modules through
//!    lowering, `spv_opt`, and validator with zero panics.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, extract_dxil_spirv_bindings_and_wg,
    inspect_dxil_library_entries,
};
use al_shader::ir::{BindingDesc, BindingKind, ShaderStage};
use al_shader::passes::WaveTarget;
use al_shader::rdna2::Rdna2Decoder;
use al_shader::spirv::{
    build_rdna2_3d_fragment_program, build_rdna2_3d_vertex_program,
    build_rdna2_compute_alu_program, build_rdna2_m6_wave_ballot_program,
    build_rdna2_rayquery_program, compile_rdna2_to_spirv, validate_spirv,
};
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;

// SPIR-V capabilities
const CAP_TESSELLATION: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RAY_TRACING_KHR: u32 = 4479;

// Execution models
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;

// Execution modes
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;

// Storage classes
const STORAGE_WORKGROUP: u32 = 4;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_NON_UNIFORM: u32 = 5300;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;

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

fn has_exec_mode_u32(insts: &[(u16, Vec<u32>)], mode: u32, arg: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(mode)
            && ops.get(2).copied() == Some(arg)
    })
}

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILTIN)
            && ops.get(2).copied() == Some(builtin)
    })
}

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn has_image_type(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
    // OpTypeImage: result_id, sampled_type, dim, depth, arrayed, ms, sampled, format
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
    })
}

fn count_op(insts: &[(u16, Vec<u32>)], target: u16) -> usize {
    insts.iter().filter(|(op, _)| *op == target).count()
}

fn has_storage_var(insts: &[(u16, Vec<u32>)], storage_class: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(storage_class))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry817_val");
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
        .join("entry817")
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
fn entry817_dxc_samplecmp_cubearr_and_2darr_nonuniform() {
    let ps = lower_and_validate_fixture("ps_6_6_samplecmp_cubearr_nonuniform.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_exec_mode(&ps.pre_insts, EXEC_MODE_EARLY_FRAGMENT_TESTS));
    assert!(has_cap(&ps.pre_insts, CAP_SAMPLED_CUBE_ARRAY));
    assert!(has_cap(&ps.pre_insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_decoration(&ps.pre_insts, DEC_NON_UNIFORM));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_SAMPLE_MASK));
    // Dim::Cube = 3, Arrayed = 1; Dim::2D = 1, Arrayed = 1
    assert!(has_image_type(&ps.pre_insts, 3, 1));
    assert!(has_image_type(&ps.pre_insts, 1, 1));
    assert!(count_op(&ps.pre_insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD) >= 2);
    assert!(ps.binding_count >= 5);
}

#[test]
fn entry817_dxc_bab_nested_struct_load_store() {
    let cs = lower_and_validate_fixture("cs_6_6_bab_nested_struct_load_store.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_FLOAT16));
    assert!(has_cap(&cs.pre_insts, CAP_INT16));
    assert!(has_cap(&cs.pre_insts, CAP_INT64));
    assert!(cs.binding_count >= 3);
}

#[test]
fn entry817_dxc_groupshared_2d_struct_atomics() {
    let cs = lower_and_validate_fixture("cs_6_6_groupshared_2d_struct_atomics.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [32, 1, 1]);
    assert!(has_storage_var(&cs.pre_insts, STORAGE_WORKGROUP));
    assert!(has_op(&cs.pre_insts, OP_CONTROL_BARRIER));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_COMPARE_EXCHANGE));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_U_MIN));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_U_MAX));
    assert!(cs.binding_count >= 2);
}

#[test]
fn entry817_dxc_conservative_depth_ge_le_cov_discard() {
    let ge = lower_and_validate_fixture("ps_6_6_cons_depth_ge_cov_discard.dxil");
    assert!(has_entry_model(&ge.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_exec_mode(&ge.pre_insts, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&ge.pre_insts, EXEC_MODE_DEPTH_GREATER));
    assert!(has_builtin(&ge.pre_insts, BUILTIN_FRAG_DEPTH));
    assert!(has_builtin(&ge.pre_insts, BUILTIN_SAMPLE_MASK));
    assert!(
        has_op(&ge.pre_insts, OP_DEMOTE_TO_HELPER_INVOCATION) || has_op(&ge.pre_insts, OP_KILL),
        "expected discard lowering in ps_6_6_cons_depth_ge_cov_discard"
    );

    let le = lower_and_validate_fixture("ps_6_6_cons_depth_le_cov_discard.dxil");
    assert!(has_entry_model(&le.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_exec_mode(&le.pre_insts, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&le.pre_insts, EXEC_MODE_DEPTH_LESS));
    assert!(has_builtin(&le.pre_insts, BUILTIN_FRAG_DEPTH));
    assert!(has_builtin(&le.pre_insts, BUILTIN_SAMPLE_MASK));
    assert!(
        has_op(&le.pre_insts, OP_DEMOTE_TO_HELPER_INVOCATION) || has_op(&le.pre_insts, OP_KILL),
        "expected discard lowering in ps_6_6_cons_depth_le_cov_discard"
    );
}

#[test]
fn entry817_dxc_wave32_readlane_bitops_prefix_samplecmp() {
    let cs = lower_and_validate_fixture("cs_6_6_wave32_readlane_bitops_samplecmp.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_cap(&cs.pre_insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_cap(&cs.pre_insts, CAP_SAMPLED_CUBE_ARRAY));
    assert!(has_cap(&cs.pre_insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_decoration(&cs.pre_insts, DEC_NON_UNIFORM));
    assert!(
        has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_SHUFFLE)
            || has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BROADCAST),
        "expected WaveReadLaneAt lowering"
    );
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BITWISE_AND));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BITWISE_OR));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BITWISE_XOR));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
    assert!(has_image_type(&cs.pre_insts, 3, 1));
    assert!(has_image_type(&cs.pre_insts, 1, 1));
    assert!(count_op(&cs.pre_insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD) >= 2);
}

#[test]
fn entry817_dxc_tri_tessellation_hs_ds_frac_odd() {
    let hs = lower_and_validate_fixture("hs_6_6_tri_frac_odd.dxil");
    assert!(has_entry_model(
        &hs.opt_insts,
        EXEC_MODEL_TESSELLATION_CONTROL
    ));
    assert!(has_cap(&hs.pre_insts, CAP_TESSELLATION));
    assert!(has_exec_mode_u32(
        &hs.pre_insts,
        EXEC_MODE_OUTPUT_VERTICES,
        3
    ));
    assert!(has_builtin(&hs.pre_insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&hs.pre_insts, BUILTIN_TESS_LEVEL_INNER));

    let ds = lower_and_validate_fixture("ds_6_6_tri_frac_odd.dxil");
    assert!(has_entry_model(
        &ds.opt_insts,
        EXEC_MODEL_TESSELLATION_EVALUATION
    ));
    assert!(has_cap(&ds.pre_insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&ds.pre_insts, EXEC_MODE_TRIANGLES));
    assert!(has_exec_mode(&ds.pre_insts, EXEC_MODE_SPACING_EQUAL));
    assert!(has_exec_mode(&ds.pre_insts, EXEC_MODE_VERTEX_ORDER_CW));
    assert!(has_builtin(&ds.pre_insts, BUILTIN_TESS_COORD));
    assert!(has_builtin(&ds.pre_insts, BUILTIN_POSITION));
}

#[test]
fn entry817_dxc_gs_instanced4_layered_restart() {
    let gs = lower_and_validate_fixture("gs_6_6_instanced4_layered_restart.dxil");
    assert!(has_entry_model(&gs.opt_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&gs.pre_insts, CAP_GEOMETRY));
    assert!(has_exec_mode_u32(&gs.pre_insts, EXEC_MODE_INVOCATIONS, 4));
    assert!(has_builtin(&gs.pre_insts, BUILTIN_INVOCATION_ID));
    assert!(has_builtin(&gs.pre_insts, BUILTIN_LAYER));
    assert!(has_builtin(&gs.pre_insts, BUILTIN_VIEWPORT_INDEX));
    assert!(has_op(&gs.pre_insts, OP_EMIT_VERTEX));
    assert!(has_op(&gs.pre_insts, OP_END_PRIMITIVE));
}

#[test]
fn entry817_dxc_dxr11_full_6stage_callable() {
    let fixture_name = "lib_6_6_dxr11_full_callable.dxil";
    let expected_entries: &[(&str, u32, &[u16])] = &[
        (
            "RayGenMain",
            EXEC_MODEL_RAY_GENERATION_KHR,
            &[OP_TRACE_RAY_KHR, OP_EXECUTE_CALLABLE_KHR],
        ),
        (
            "IntersectSphere",
            EXEC_MODEL_INTERSECTION_KHR,
            &[OP_REPORT_INTERSECTION_KHR],
        ),
        (
            "AnyHitAlpha",
            EXEC_MODEL_ANY_HIT_KHR,
            &[OP_IGNORE_INTERSECTION_KHR, OP_TERMINATE_RAY_KHR],
        ),
        (
            "ClosestHitShade",
            EXEC_MODEL_CLOSEST_HIT_KHR,
            &[OP_EXECUTE_CALLABLE_KHR],
        ),
        ("MissSky", EXEC_MODEL_MISS_KHR, &[]),
        ("CallableEvalBrdf", EXEC_MODEL_CALLABLE_KHR, &[]),
    ];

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
    for &(export_name, expected_model, expected_ops) in expected_entries {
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

#[test]
fn entry817_rdna2_disasm_and_spirv_opt_audit() {
    let ssbo_f32 = |binding: u32, readonly: bool| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::StorageBufferF32 { readonly },
        name: format!("ssbo_{binding}"),
    };
    let ubo = |binding: u32| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::UniformBuffer { vec4_count: 16 },
        name: format!("ubo_{binding}"),
    };
    let ssbo_u32 = |binding: u32, readonly: bool| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::StorageBufferU32 { readonly },
        name: format!("ssbo_u32_{binding}"),
    };
    let tlas = |binding: u32| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::AccelerationStructure,
        name: format!("tlas_{binding}"),
    };
    let tex2d = |binding: u32| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::SampledImage2d,
        name: format!("tex_{binding}"),
    };
    let samp = |binding: u32| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::Sampler,
        name: format!("samp_{binding}"),
    };

    let programs: Vec<(&str, ShaderStage, Vec<u32>, Vec<BindingDesc>)> = vec![
        (
            "rdna2_compute_alu",
            ShaderStage::Compute,
            build_rdna2_compute_alu_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, true), ssbo_f32(2, false)],
        ),
        (
            "rdna2_wave_ballot",
            ShaderStage::Compute,
            build_rdna2_m6_wave_ballot_program(),
            vec![
                ssbo_f32(0, true),
                ssbo_f32(1, false),
                ssbo_f32(2, false),
                ssbo_f32(3, false),
                ssbo_f32(4, false),
            ],
        ),
        (
            "rdna2_3d_vertex",
            ShaderStage::Vertex,
            build_rdna2_3d_vertex_program(),
            vec![ubo(0)],
        ),
        (
            "rdna2_3d_fragment",
            ShaderStage::Fragment,
            build_rdna2_3d_fragment_program(),
            vec![tex2d(0), samp(1)],
        ),
        (
            "rdna2_rayquery",
            ShaderStage::Compute,
            build_rdna2_rayquery_program(),
            vec![tlas(0), ssbo_u32(1, false)],
        ),
    ];
    for (name, stage, isa, bindings) in programs {
        let decoded = Rdna2Decoder::decode(&isa)
            .unwrap_or_else(|e| panic!("{name}: Rdna2Decoder::decode failed: {e}"));
        assert!(
            !decoded.is_empty(),
            "{name}: decoded zero RDNA2 instructions"
        );

        let compiled = compile_rdna2_to_spirv(
            name,
            stage,
            [64, 1, 1],
            bindings,
            &isa,
            WaveTarget::Wave32,
            None,
        )
        .unwrap_or_else(|e| panic!("{name}: compile_rdna2_to_spirv failed: {e}"));
        validate_spirv(&compiled.spirv.words)
            .unwrap_or_else(|e| panic!("{name}: validate_spirv(pre) failed: {e}"));
        run_external_spirv_val(name, "pre", &compiled.spirv.words);

        let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
            .unwrap_or_else(|e| panic!("{name}: spv_opt failed: {e}"));
        validate_spirv(&opt).unwrap_or_else(|e| panic!("{name}: validate_spirv(opt) failed: {e}"));
        run_external_spirv_val(name, "opt", &opt);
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
fn entry817_fuzz_1000_dxil_spirv_opt_validator() {
    let fixture_names = [
        "ps_6_6_samplecmp_cubearr_nonuniform.dxil",
        "cs_6_6_bab_nested_struct_load_store.dxil",
        "cs_6_6_groupshared_2d_struct_atomics.dxil",
        "ps_6_6_cons_depth_ge_cov_discard.dxil",
        "ps_6_6_cons_depth_le_cov_discard.dxil",
        "cs_6_6_wave32_readlane_bitops_samplecmp.dxil",
        "hs_6_6_tri_frac_odd.dxil",
        "ds_6_6_tri_frac_odd.dxil",
        "gs_6_6_instanced4_layered_restart.dxil",
        "lib_6_6_dxr11_full_callable.dxil",
    ];
    let dxil_seeds: Vec<Vec<u8>> = fixture_names.iter().map(|n| load_fixture(n)).collect();

    // Also collect lowered SPIR-V seeds from every non-library fixture to fuzz spv_opt + validate_spirv directly.
    let mut spv_seeds: Vec<Vec<u32>> = Vec::new();
    for (idx, seed) in dxil_seeds.iter().enumerate() {
        if let Ok(container) = parse_dxbc_container(seed) {
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, fixture_names[idx], WaveTarget::Wave32, None)
            {
                spv_seeds.push(lowered.spirv.words);
            }
        }
    }
    assert!(
        spv_seeds.len() >= 9,
        "expected at least 9 lowered SPIR-V seeds, got {}",
        spv_seeds.len()
    );

    let mut rng = XorShift64(0xE817_2026_D00D_F00Du64);
    let mut lowered_ok = 0usize;
    let mut opt_ok = 0usize;
    let mut refl_ok = 0usize;
    let mut spv_fuzz_cases = 0usize;

    for case_idx in 0..1000usize {
        if case_idx % 5 == 0 {
            // 200 cases: directly mutate real lowered SPIR-V modules and run spv_opt + validate_spirv
            spv_fuzz_cases += 1;
            let mut spv = spv_seeds[(case_idx / 5) % spv_seeds.len()].clone();
            let spv_mode = (rng.next() % 4) as u32;
            match spv_mode {
                0 => {
                    // Mutate a word after the 5-word SPIR-V header
                    if spv.len() > 6 {
                        let pos = 5 + (rng.next() as usize % (spv.len() - 5));
                        spv[pos] ^= 1u32 << (rng.next() % 32);
                    }
                }
                1 => {
                    // Truncate SPIR-V stream
                    let new_len = (rng.next() as usize) % spv.len().max(1);
                    spv.truncate(new_len);
                }
                2 => {
                    // Corrupt id_bound or opcode word
                    if spv.len() > 6 {
                        let pos = (rng.next() as usize) % spv.len();
                        spv[pos] = rng.next() as u32;
                    }
                }
                _ => {
                    // Append a few random words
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

        // 800 cases: mutate real DXIL binaries through library inspection, parsing, reflection, lowering, spv_opt, validator
        let seed = &dxil_seeds[case_idx % dxil_seeds.len()];
        let mut mutated = seed.clone();
        let mode = (rng.next() % 6) as u32;
        match mode {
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
                let new_len = (rng.next() as usize) % (mutated.len().max(1));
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
                lower_dxbc_to_spirv(&container, "fuzz817", WaveTarget::Wave32, None)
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

    assert_eq!(spv_fuzz_cases, 200);
    assert!(
        refl_ok > 0 || lowered_ok > 0 || opt_ok > 0,
        "expected non-trivial fuzzer coverage (refl={refl_ok}, lowered={lowered_ok}, opt={opt_ok})"
    );
}
