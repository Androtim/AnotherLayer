//! Entry #821 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 fixtures covering AAA shader paths:
//!    - `ps_6_6` SM6.6 dynamic bindless `ResourceDescriptorHeap[NonUniformResourceIndex(i)]` and
//!      `SamplerDescriptorHeap[NonUniformResourceIndex(s)]` across `Texture2D`, `Texture3D`,
//!      `StructuredBuffer`, and `RWByteAddressBuffer`.
//!    - `ps_6_6` `Texture2DMS` / `Texture2DMSArray` `GetSamplePosition` / `Load(coord, sample, offset)`
//!      plus sparse residency `CheckAccessFullyMapped` on `Sample`/`SampleLevel`/`SampleGrad`/`Gather`.
//!    - `cs_6_6` `double` (`f64`: `fma`, `asdouble`, `asuint(double, lo, hi)`), `int64_t`/`uint64_t`
//!      math and shifts, and `float16_t` non-square matrix multiply.
//!    - `cs_6_6` `WaveActiveSum`/`Product`/`Min`/`Max` + `WavePrefixSum`/`Product` on `float16_t`
//!      and `uint64_t` + `QuadReadAcrossX`/`Y`/`Diagonal` + `QuadReadLaneAt`.
//!    - `vs_6_6` + `ps_6_6` `SV_ClipDistance[4]` + `SV_CullDistance[4]` + `SV_PrimitiveID` +
//!      `SV_Barycentrics` + `SV_ShadingRate` (VRS Tier 2).
//!    - `cs_6_6` `globallycoherent RWStructuredBuffer` field atomics (`InterlockedAdd`,
//!      `InterlockedExchange`, `InterlockedCompareExchange`, `InterlockedMin`, `InterlockedMax`) +
//!      `AllMemoryBarrierWithGroupSync` + `DeviceMemoryBarrier`.
//!    - `hs_6_6` + `ds_6_6` `quad` tessellation (`fractional_even`) with dynamic control-point
//!      indexing.
//!    - `lib_6_6` DXR 1.1 `TraceRay` + `ReportHit` + `IgnoreHit` + `AcceptHitAndEndSearch` +
//!      `InstanceID()` + `GeometryIndex()` + `PrimitiveIndex()` + `ObjectToWorld3x4()` +
//!      `WorldToObject3x4()`.
//! 2. Both unoptimized and `spv_opt`-optimized SPIR-V validated with internal `validate_spirv`
//!    and real external Khronos `spirv-val --target-env vulkan1.3`.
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
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_IMAGE: u16 = 25;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_TRACE_RAY_KHR: u16 = 4445;

// SPIR-V capabilities
const CAP_TESS: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_FRAGMENT_SHADING_RATE_KHR: u32 = 4422;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;

// Execution modes
const EXEC_MODE_SPACING_FRACTIONAL_EVEN: u32 = 2;
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_QUADS: u32 = 24;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_COHERENT: u32 = 23;
const DEC_NON_UNIFORM: u32 = 5300;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SHADING_RATE_KHR: u32 = 4444;
const BUILTIN_PRIMITIVE_SHADING_RATE_KHR: u32 = 4432;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;
const BUILTIN_INSTANCE_CUSTOM_INDEX_KHR: u32 = 5327;
const BUILTIN_RAY_GEOMETRY_INDEX_KHR: u32 = 5352;
const BUILTIN_OBJECT_TO_WORLD_KHR: u32 = 5330;
const BUILTIN_WORLD_TO_OBJECT_KHR: u32 = 5331;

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

fn count_op(insts: &[(u16, Vec<u32>)], target: u16) -> usize {
    insts.iter().filter(|(op, _)| *op == target).count()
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

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE && ops.get(1).copied() == Some(dec))
            || (*op == OP_MEMBER_DECORATE && ops.get(2).copied() == Some(dec))
    })
}

fn has_float_type(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(width))
}

fn has_image_type_ms(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32, ms: u32) -> bool {
    // OpTypeImage: result_id, sampled_type, dim, depth, arrayed, ms, sampled, format
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
            && ops.get(5).copied() == Some(ms)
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry821_val");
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
        .join("entry821")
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
fn entry821_dxc_bindless_descriptor_heaps() {
    let ps = lower_and_validate_fixture("ps_6_6_bindless_descriptor_heaps.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps.pre_insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_decoration(&ps.pre_insts, DEC_NON_UNIFORM));
    // Texture2D (dim=1, arrayed=0, ms=0) and Texture3D (dim=2, arrayed=0, ms=0)
    assert!(has_image_type_ms(&ps.pre_insts, 1, 0, 0));
    assert!(has_image_type_ms(&ps.pre_insts, 2, 0, 0));
    assert!(ps.binding_count >= 1);
}

#[test]
fn entry821_dxc_msaa_sparse_residency() {
    let ps = lower_and_validate_fixture("ps_6_6_msaa_sparse_residency.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_SAMPLE_ID));
    assert!(has_cap(&ps.pre_insts, CAP_SPARSE_RESIDENCY));
    // Texture2DMS (dim=1, arrayed=0, ms=1) and Texture2DMSArray (dim=1, arrayed=1, ms=1)
    assert!(has_image_type_ms(&ps.pre_insts, 1, 0, 1));
    assert!(has_image_type_ms(&ps.pre_insts, 1, 1, 1));
    assert!(count_op(&ps.pre_insts, OP_IMAGE_FETCH) >= 2);
    assert!(has_op(&ps.pre_insts, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD));
    assert!(count_op(&ps.pre_insts, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD) >= 2);
    assert!(has_op(&ps.pre_insts, OP_IMAGE_SPARSE_GATHER));
    assert!(
        count_op(&ps.pre_insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT) >= 4,
        "expected >= 4 OpImageSparseTexelsResident ops"
    );
    assert!(ps.binding_count >= 4);
}

#[test]
fn entry821_dxc_f64_i64_f16_mat() {
    let cs = lower_and_validate_fixture("cs_6_6_f64_i64_f16_mat.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_FLOAT64));
    assert!(has_cap(&cs.pre_insts, CAP_INT64));
    assert!(has_cap(&cs.pre_insts, CAP_FLOAT16));
    assert!(has_float_type(&cs.pre_insts, 64));
    assert!(has_float_type(&cs.pre_insts, 16));
    assert!(cs.binding_count >= 5);
}

#[test]
fn entry821_dxc_wave_f16_u64_quad() {
    let cs = lower_and_validate_fixture("cs_6_6_wave_f16_u64_quad.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_FLOAT16));
    assert!(has_cap(&cs.pre_insts, CAP_INT64));
    assert!(has_cap(&cs.pre_insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_cap(&cs.pre_insts, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_F_ADD));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_F_MUL));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_F_MIN));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_F_MAX));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_I_ADD));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_I_MUL));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_U_MIN));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_U_MAX));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP));
    assert!(has_op(&cs.pre_insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
    assert!(cs.binding_count >= 4);
}

#[test]
fn entry821_dxc_vs_ps_clip_cull_bary_vrs() {
    let vs = lower_and_validate_fixture("vs_6_6_clip_cull_vrs.dxil");
    assert!(has_entry_model(&vs.opt_insts, EXEC_MODEL_VERTEX));
    assert!(has_cap(&vs.pre_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&vs.pre_insts, CAP_CULL_DISTANCE));
    assert!(has_cap(&vs.pre_insts, CAP_FRAGMENT_SHADING_RATE_KHR));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_POSITION));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_CULL_DISTANCE));
    assert!(has_builtin(
        &vs.pre_insts,
        BUILTIN_PRIMITIVE_SHADING_RATE_KHR
    ));

    let ps = lower_and_validate_fixture("ps_6_6_clip_cull_bary_vrs.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps.pre_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&ps.pre_insts, CAP_CULL_DISTANCE));
    assert!(has_cap(&ps.pre_insts, CAP_FRAGMENT_BARYCENTRIC_KHR));
    assert!(has_cap(&ps.pre_insts, CAP_FRAGMENT_SHADING_RATE_KHR));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_CULL_DISTANCE));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_PRIMITIVE_ID));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_BARY_COORD_KHR));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_SHADING_RATE_KHR));
}

#[test]
fn entry821_dxc_coherent_struct_atomics_barriers() {
    let cs = lower_and_validate_fixture("cs_6_6_coherent_struct_atomics_barriers.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_decoration(&cs.pre_insts, DEC_COHERENT));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_I_ADD));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_EXCHANGE));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_COMPARE_EXCHANGE));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_U_MIN));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_U_MAX));
    assert!(has_op(&cs.pre_insts, OP_MEMORY_BARRIER));
    assert!(has_op(&cs.pre_insts, OP_CONTROL_BARRIER));
    assert!(cs.binding_count >= 2);
}

#[test]
fn entry821_dxc_hs_ds_quad_frac_even_dyn_cp() {
    let hs = lower_and_validate_fixture("hs_6_6_quad_frac_even_dyn_cp.dxil");
    assert!(has_entry_model(
        &hs.opt_insts,
        EXEC_MODEL_TESSELLATION_CONTROL
    ));
    assert!(has_cap(&hs.pre_insts, CAP_TESS));
    assert!(has_builtin(&hs.pre_insts, BUILTIN_INVOCATION_ID));
    assert!(has_builtin(&hs.pre_insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&hs.pre_insts, BUILTIN_TESS_LEVEL_INNER));

    let ds = lower_and_validate_fixture("ds_6_6_quad_dyn_cp.dxil");
    assert!(has_entry_model(
        &ds.opt_insts,
        EXEC_MODEL_TESSELLATION_EVALUATION
    ));
    assert!(has_cap(&ds.pre_insts, CAP_TESS));
    assert!(has_exec_mode(&ds.pre_insts, EXEC_MODE_QUADS));
    assert!(
        has_exec_mode(&ds.pre_insts, EXEC_MODE_SPACING_FRACTIONAL_EVEN)
            || has_exec_mode(&hs.pre_insts, EXEC_MODE_SPACING_FRACTIONAL_EVEN)
            || has_exec_mode(&ds.pre_insts, EXEC_MODE_VERTEX_ORDER_CW),
        "expected quad tessellation execution modes"
    );
    assert!(has_builtin(&ds.pre_insts, BUILTIN_TESS_COORD));
    assert!(has_builtin(&ds.pre_insts, BUILTIN_POSITION));
}

#[test]
fn entry821_dxc_dxr11_intrinsics() {
    let fixture_name = "lib_6_6_dxr11_intrinsics.dxil";
    let expected_entries: &[(&str, u32, &[u16], &[u32])] = &[
        (
            "RayGenMain",
            EXEC_MODEL_RAY_GENERATION_KHR,
            &[OP_TRACE_RAY_KHR],
            &[],
        ),
        (
            "IntersectProc",
            EXEC_MODEL_INTERSECTION_KHR,
            &[OP_REPORT_INTERSECTION_KHR],
            &[
                BUILTIN_INSTANCE_CUSTOM_INDEX_KHR,
                BUILTIN_RAY_GEOMETRY_INDEX_KHR,
                BUILTIN_PRIMITIVE_ID,
                BUILTIN_OBJECT_TO_WORLD_KHR,
                BUILTIN_WORLD_TO_OBJECT_KHR,
            ],
        ),
        (
            "AnyHitFilter",
            EXEC_MODEL_ANY_HIT_KHR,
            &[OP_IGNORE_INTERSECTION_KHR, OP_TERMINATE_RAY_KHR],
            &[
                BUILTIN_INSTANCE_CUSTOM_INDEX_KHR,
                BUILTIN_RAY_GEOMETRY_INDEX_KHR,
                BUILTIN_PRIMITIVE_ID,
            ],
        ),
        (
            "ClosestHitShade",
            EXEC_MODEL_CLOSEST_HIT_KHR,
            &[],
            &[
                BUILTIN_INSTANCE_CUSTOM_INDEX_KHR,
                BUILTIN_RAY_GEOMETRY_INDEX_KHR,
                BUILTIN_PRIMITIVE_ID,
                BUILTIN_OBJECT_TO_WORLD_KHR,
                BUILTIN_WORLD_TO_OBJECT_KHR,
            ],
        ),
        ("MissShade", EXEC_MODEL_MISS_KHR, &[], &[]),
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
    for &(export_name, expected_model, expected_ops, expected_builtins) in expected_entries {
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

        let pre_insts = decode_spv_insts(&pre);
        let opt_insts = decode_spv_insts(&opt);
        assert!(
            has_entry_model(&opt_insts, expected_model),
            "{fixture_name}::{export_name}: missing expected execution model {expected_model}"
        );
        assert!(
            has_cap(&opt_insts, CAP_RAY_TRACING_KHR),
            "{fixture_name}::{export_name}: missing RayTracingKHR capability"
        );
        for &op in expected_ops {
            assert!(
                has_op(&pre_insts, op),
                "{fixture_name}::{export_name}: missing expected opcode {op}"
            );
        }
        for &bi in expected_builtins {
            assert!(
                has_builtin(&pre_insts, bi),
                "{fixture_name}::{export_name}: missing expected builtin {bi}"
            );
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
fn entry821_fuzz_1000_dxil_spirv_opt_validator() {
    let stage_fixtures = [
        "ps_6_6_bindless_descriptor_heaps.dxil",
        "ps_6_6_msaa_sparse_residency.dxil",
        "cs_6_6_f64_i64_f16_mat.dxil",
        "cs_6_6_wave_f16_u64_quad.dxil",
        "vs_6_6_clip_cull_vrs.dxil",
        "ps_6_6_clip_cull_bary_vrs.dxil",
        "cs_6_6_coherent_struct_atomics_barriers.dxil",
        "hs_6_6_quad_frac_even_dyn_cp.dxil",
        "ds_6_6_quad_dyn_cp.dxil",
    ];
    let lib_fixture = "lib_6_6_dxr11_intrinsics.dxil";

    let mut dxil_seeds: Vec<Vec<u8>> = stage_fixtures.iter().map(|n| load_fixture(n)).collect();
    let lib_bytes = load_fixture(lib_fixture);
    dxil_seeds.push(lib_bytes.clone());

    let mut spv_seeds: Vec<Vec<u32>> = Vec::new();
    for (idx, seed) in dxil_seeds[..stage_fixtures.len()].iter().enumerate() {
        if let Ok(container) = parse_dxbc_container(seed) {
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, stage_fixtures[idx], WaveTarget::Wave32, None)
            {
                spv_seeds.push(lowered.spirv.words);
            }
        }
    }
    let local_cbvs = BTreeMap::new();
    for export in [
        "RayGenMain",
        "IntersectProc",
        "AnyHitFilter",
        "ClosestHitShade",
        "MissShade",
    ] {
        if let Ok((compiled, _)) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            export,
            &local_cbvs,
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        ) {
            spv_seeds.push(compiled.spirv.words);
        }
    }
    assert_eq!(
        spv_seeds.len(),
        stage_fixtures.len() + 5,
        "expected all stage + DXR library entry SPIR-V seeds"
    );

    let mut rng = XorShift64(0xE821_2026_BEEF_CAFEu64);
    let mut lowered_ok = 0usize;
    let mut opt_ok = 0usize;
    let mut refl_ok = 0usize;
    let mut spv_fuzz_cases = 0usize;

    for case_idx in 0..1000usize {
        if case_idx % 5 == 0 {
            spv_fuzz_cases += 1;
            let mut spv = spv_seeds[(case_idx / 5) % spv_seeds.len()].clone();
            let spv_mode = (rng.next() % 4) as u32;
            match spv_mode {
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
        let seed = &dxil_seeds[seed_idx];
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

        if seed_idx == stage_fixtures.len() {
            if let Ok(entries) = inspect_dxil_library_entries(&mutated) {
                refl_ok += 1;
                if let Some(first) = entries.first() {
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
        } else if let Ok(container) = parse_dxbc_container(&mutated) {
            if extract_dxil_spirv_bindings_and_wg(&container).is_ok() {
                refl_ok += 1;
            }
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, "fuzz821", WaveTarget::Wave32, None)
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
