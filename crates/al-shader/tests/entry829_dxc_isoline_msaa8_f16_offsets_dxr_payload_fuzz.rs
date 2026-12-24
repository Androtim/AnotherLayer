//! Entry #829 integration tests:
//! 1. 10 real Microsoft DXC SM6.6/SM6.7 fixtures covering AAA shader patterns:
//!    - `cs_6_6_f16_i64_math_casts`: 16-bit (`float16_t`, `int16_t`, `uint16_t`) math/casts
//!      (`mad`, `clamp`, `lerp`, `smoothstep`, `asfloat16`, `asuint16`) + `int64_t`/`uint64_t`
//!      shifts and comparisons.
//!    - `cs_6_6_groupshared_scan_hist`: `groupshared` parallel prefix scan with
//!      `GroupMemoryBarrierWithGroupSync` inside loops + atomic histogram (`InterlockedAdd`,
//!      `InterlockedExchange`, `InterlockedCompareExchange`).
//!    - `ps_6_6_msaa8_msarray_cov`: `Texture2DMS<float4, 8>` & `Texture2DMSArray<uint4, 4>`
//!      `GetDimensions` + `Load(coord, sampleIdx)` + `SV_SampleIndex` + `SV_Coverage` mask write.
//!    - `hs_6_6_isoline_tess` + `ds_6_6_isoline_tess`: Isoline tessellation
//!      (`[domain("isoline")]`, `[partitioning("integer")]`, `[outputtopology("line")]`)
//!      with patch-constant function reading control points.
//!    - `gs_6_6_tri_clip_cull_primid` + `gs_6_6_line_clip_cull_primid`: Geometry shaders
//!      (`TriangleStream` and `LineStream`) emitting `SV_PrimitiveID`, `SV_ClipDistance[2]`,
//!      and `SV_CullDistance[2]`.
//!    - `ps_6_6_extreme_offsets_checkaccess` + `ps_6_7_offsets_samplecmplevel`: Extreme constant
//!      integer texel offsets (`int2(-8, 7)`, `int2(7, -8)`, `int3(-8, 0, 7)`) on
//!      `Texture2D`/`Texture2DArray`/`Texture3D` `SampleLevel`/`SampleBias`/`SampleGrad`/
//!      `GatherRed`/SM6.7 `SampleCmpLevel` + `CheckAccessFullyMapped`.
//!    - `lib_6_6_dxr_multi_payload`: DXR 1.1 multi-payload library (RayGen tracing with 2 distinct
//!      payload structs + MissPrimary + MissShadow + ClosestHitPrimary + AnyHitShadow +
//!      CallableTint + `WorldRayOrigin`/`WorldRayDirection`/`RayTMin`/`RayTCurrent`/`HitKind`).
//! 2. Bit-identical deterministic emission across repeated compilations (pre-opt and post-opt),
//!    `LocalShaderCache` round-trip determinism, and validation with both internal `validate_spirv`
//!    and external Khronos `spirv-val --target-env vulkan1.3`.
//! 3. Deterministic 1,000-case fuzzer mutating all 10 DXIL fixtures and lowered SPIR-V modules
//!    through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries, ShaderStage};

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXTENSION: u16 = 10;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_BITCAST: u16 = 124;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_IADD: u16 = 234;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_RAY_TRACING_KHR: u32 = 4479;

// Execution models
const EXEC_MODEL_TESS_CONTROL: u32 = 1;
const EXEC_MODEL_TESS_EVAL: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;

// Execution modes
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_INPUT_LINES: u32 = 20;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_ISOLINES: u32 = 25;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_LINE_STRIP: u32 = 28;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;

// Storage classes
const STORAGE_CLASS_WORKGROUP: u32 = 4;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_WORLD_RAY_ORIGIN_KHR: u32 = 5321;
const BUILTIN_WORLD_RAY_DIRECTION_KHR: u32 = 5322;
const BUILTIN_RAY_TMIN_KHR: u32 = 5325;
const BUILTIN_RAY_TMAX_KHR: u32 = 5326;
const BUILTIN_HIT_KIND_KHR: u32 = 5333;

// Image operands bitmask
const IMG_OP_CONST_OFFSET: u32 = 0x08;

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

fn decode_spv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn has_extension(insts: &[(u16, Vec<u32>)], ext: &str) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXTENSION && decode_spv_string(ops) == ext)
}

fn has_image_operand_flag(
    insts: &[(u16, Vec<u32>)],
    target_op: u16,
    mask_idx: usize,
    flag: u32,
) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == target_op && ops.get(mask_idx).is_some_and(|&m| (m & flag) != 0))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry829_val");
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
        .join("entry829")
        .join(name)
}

fn load_fixture(name: &str) -> Vec<u8> {
    std::fs::read(fixture_path(name)).unwrap_or_else(|e| panic!("failed to read {name}: {e}"))
}

fn lower_opt_validate_deterministic(name: &str) -> (Vec<u32>, Vec<u32>) {
    let bytes = load_fixture(name);
    let container = parse_dxbc_container(&bytes)
        .unwrap_or_else(|e| panic!("parse_dxbc_container({name}) failed: {e}"));

    let lowered_a = lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("lower_dxbc_to_spirv({name}) #1 failed: {e}"));
    let lowered_b = lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("lower_dxbc_to_spirv({name}) #2 failed: {e}"));
    let pre = lowered_a.spirv.words;
    assert_eq!(
        pre, lowered_b.spirv.words,
        "{name}: non-deterministic pre-opt SPIR-V emission across repeated compilations"
    );
    assert!(pre.len() >= 5 && pre[0] == SPIRV_MAGIC);

    validate_spirv(&pre).unwrap_or_else(|e| panic!("validate_spirv(pre) failed for {name}: {e}"));
    run_external_spirv_val(name, "pre", &pre);

    let (opt_a, _) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("spv_opt({name}) #1 failed: {e}"));
    let (opt_b, _) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("spv_opt({name}) #2 failed: {e}"));
    assert_eq!(
        opt_a, opt_b,
        "{name}: non-deterministic spv_opt SPIR-V emission across repeated runs"
    );
    assert!(opt_a.len() >= 5 && opt_a[0] == SPIRV_MAGIC);
    validate_spirv(&opt_a).unwrap_or_else(|e| panic!("validate_spirv(opt) failed for {name}: {e}"));
    run_external_spirv_val(name, "opt", &opt_a);

    (pre, opt_a)
}

#[test]
fn entry829_cs66_f16_i64_math_casts_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_f16_i64_math_casts.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_FLOAT16));
    assert!(has_cap(&insts, CAP_INT16));
    assert!(has_cap(&insts, CAP_INT64));
    assert!(has_op(&insts, OP_BITCAST));
    assert!(has_op(&insts, OP_SHIFT_LEFT_LOGICAL));
    assert!(has_op(&insts, OP_SHIFT_RIGHT_LOGICAL));
    assert!(has_op(&insts, OP_SHIFT_RIGHT_ARITHMETIC));
}

#[test]
fn entry829_cs66_groupshared_scan_hist_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_groupshared_scan_hist.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_var_storage_class(&insts, STORAGE_CLASS_WORKGROUP));
    assert!(has_op(&insts, OP_CONTROL_BARRIER));
    assert!(has_op(&insts, OP_ATOMIC_IADD));
    assert!(has_op(&insts, OP_ATOMIC_EXCHANGE));
    assert!(has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE));
}

#[test]
fn entry829_ps66_msaa8_msarray_cov_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("ps_6_6_msaa8_msarray_cov.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(has_cap(&insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_builtin(&insts, BUILTIN_SAMPLE_ID));
    assert!(has_builtin(&insts, BUILTIN_SAMPLE_MASK));
    assert!(has_op(&insts, OP_IMAGE_QUERY_SIZE));
    assert!(has_op(&insts, OP_IMAGE_QUERY_SAMPLES));
    assert!(has_op(&insts, OP_IMAGE_FETCH));
}

#[test]
fn entry829_hs66_ds66_isoline_tess_spirv_val() {
    let (hs_pre, _hs_opt) = lower_opt_validate_deterministic("hs_6_6_isoline_tess.dxil");
    let hs_insts = decode_spv_insts(&hs_pre);
    assert!(has_entry_model(&hs_insts, EXEC_MODEL_TESS_CONTROL));
    assert!(has_cap(&hs_insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&hs_insts, EXEC_MODE_OUTPUT_VERTICES));
    assert!(has_builtin(&hs_insts, BUILTIN_TESS_LEVEL_OUTER));

    let (ds_pre, _ds_opt) = lower_opt_validate_deterministic("ds_6_6_isoline_tess.dxil");
    let ds_insts = decode_spv_insts(&ds_pre);
    assert!(has_entry_model(&ds_insts, EXEC_MODEL_TESS_EVAL));
    assert!(has_cap(&ds_insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&ds_insts, EXEC_MODE_ISOLINES));
    assert!(has_exec_mode(&ds_insts, EXEC_MODE_SPACING_EQUAL));
    assert!(has_builtin(&ds_insts, BUILTIN_TESS_COORD));
    assert!(has_builtin(&ds_insts, BUILTIN_POSITION));
}

#[test]
fn entry829_gs66_tri_and_line_clip_cull_primid_spirv_val() {
    let (tri_pre, _tri_opt) = lower_opt_validate_deterministic("gs_6_6_tri_clip_cull_primid.dxil");
    let tri_insts = decode_spv_insts(&tri_pre);
    assert!(has_entry_model(&tri_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&tri_insts, CAP_GEOMETRY));
    assert!(has_cap(&tri_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&tri_insts, CAP_CULL_DISTANCE));
    assert!(has_exec_mode(&tri_insts, EXEC_MODE_TRIANGLES));
    assert!(has_exec_mode(&tri_insts, EXEC_MODE_OUTPUT_TRIANGLE_STRIP));
    assert!(has_builtin(&tri_insts, BUILTIN_PRIMITIVE_ID));
    assert!(has_builtin(&tri_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&tri_insts, BUILTIN_CULL_DISTANCE));
    assert!(has_op(&tri_insts, OP_EMIT_VERTEX));
    assert!(has_op(&tri_insts, OP_END_PRIMITIVE));

    let (line_pre, _line_opt) =
        lower_opt_validate_deterministic("gs_6_6_line_clip_cull_primid.dxil");
    let line_insts = decode_spv_insts(&line_pre);
    assert!(has_entry_model(&line_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&line_insts, CAP_GEOMETRY));
    assert!(has_cap(&line_insts, CAP_CLIP_DISTANCE));
    assert!(has_cap(&line_insts, CAP_CULL_DISTANCE));
    assert!(has_exec_mode(&line_insts, EXEC_MODE_INPUT_LINES));
    assert!(has_exec_mode(&line_insts, EXEC_MODE_OUTPUT_LINE_STRIP));
    assert!(has_builtin(&line_insts, BUILTIN_PRIMITIVE_ID));
    assert!(has_builtin(&line_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&line_insts, BUILTIN_CULL_DISTANCE));
    assert!(has_op(&line_insts, OP_EMIT_VERTEX));
    assert!(has_op(&line_insts, OP_END_PRIMITIVE));
}

#[test]
fn entry829_ps66_ps67_extreme_offsets_checkaccess_spirv_val() {
    let (pre66, _opt66) =
        lower_opt_validate_deterministic("ps_6_6_extreme_offsets_checkaccess.dxil");
    let insts66 = decode_spv_insts(&pre66);
    assert!(has_entry_model(&insts66, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts66, CAP_SPARSE_RESIDENCY));
    assert!(has_op(&insts66, OP_IMAGE_SPARSE_TEXELS_RESIDENT));
    assert!(has_image_operand_flag(
        &insts66,
        OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD,
        4,
        IMG_OP_CONST_OFFSET
    ));
    assert!(has_image_operand_flag(
        &insts66,
        OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD,
        4,
        IMG_OP_CONST_OFFSET
    ));
    assert!(has_image_operand_flag(
        &insts66,
        OP_IMAGE_SPARSE_GATHER,
        5,
        IMG_OP_CONST_OFFSET
    ));

    let (pre67, _opt67) = lower_opt_validate_deterministic("ps_6_7_offsets_samplecmplevel.dxil");
    let insts67 = decode_spv_insts(&pre67);
    assert!(has_entry_model(&insts67, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts67, CAP_SPARSE_RESIDENCY));
    assert!(has_op(&insts67, OP_IMAGE_SPARSE_TEXELS_RESIDENT));
    assert!(has_image_operand_flag(
        &insts67,
        OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD,
        5,
        IMG_OP_CONST_OFFSET
    ));
    assert!(has_image_operand_flag(
        &insts67,
        OP_IMAGE_SPARSE_GATHER,
        5,
        IMG_OP_CONST_OFFSET
    ));
}

#[test]
fn entry829_lib66_dxr_multi_payload_spirv_val() {
    let bytes = load_fixture("lib_6_6_dxr_multi_payload.dxil");
    let entries = inspect_dxil_library_entries(&bytes).expect("inspect lib_6_6 entries");
    assert_eq!(entries.len(), 6, "expected 6 DXR entries, got {entries:?}");

    let expected = [
        (
            "RayGenMain",
            ShaderStage::RayGeneration,
            EXEC_MODEL_RAY_GENERATION_KHR,
        ),
        ("MissPrimary", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
        ("MissShadow", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
        (
            "ClosestHitPrimary",
            ShaderStage::ClosestHit,
            EXEC_MODEL_CLOSEST_HIT_KHR,
        ),
        ("AnyHitShadow", ShaderStage::AnyHit, EXEC_MODEL_ANY_HIT_KHR),
        (
            "CallableTint",
            ShaderStage::Callable,
            EXEC_MODEL_CALLABLE_KHR,
        ),
    ];

    let no_local = BTreeMap::new();
    for (export_name, expected_stage, expected_model) in expected {
        assert!(
            entries
                .iter()
                .any(|e| e.export_name == export_name && e.stage == expected_stage),
            "missing export {export_name} ({expected_stage:?}) in {entries:?}"
        );
        let (compiled_a, _) = compile_dxil_library_entry_to_spirv(
            &bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile {export_name} #1 failed: {e}"));
        let (compiled_b, _) = compile_dxil_library_entry_to_spirv(
            &bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile {export_name} #2 failed: {e}"));
        assert_eq!(compiled_a.stage, expected_stage);
        assert_eq!(
            compiled_a.spirv.words, compiled_b.spirv.words,
            "{export_name}: non-deterministic pre-opt SPIR-V"
        );
        validate_spirv(&compiled_a.spirv.words)
            .unwrap_or_else(|e| panic!("{export_name}: validate_spirv(pre) failed: {e}"));
        run_external_spirv_val(export_name, "pre", &compiled_a.spirv.words);

        let (opt_a, _) = optimize_spirv_with_stats(compiled_a.spirv.words.clone())
            .unwrap_or_else(|e| panic!("{export_name}: spv_opt #1 failed: {e}"));
        let (opt_b, _) = optimize_spirv_with_stats(compiled_a.spirv.words.clone())
            .unwrap_or_else(|e| panic!("{export_name}: spv_opt #2 failed: {e}"));
        assert_eq!(opt_a, opt_b, "{export_name}: non-deterministic opt SPIR-V");
        validate_spirv(&opt_a)
            .unwrap_or_else(|e| panic!("{export_name}: validate_spirv(opt) failed: {e}"));
        run_external_spirv_val(export_name, "opt", &opt_a);

        let insts = decode_spv_insts(&compiled_a.spirv.words);
        assert!(has_entry_model(&insts, expected_model));
        assert!(has_cap(&insts, CAP_RAY_TRACING_KHR));
        assert!(has_extension(&insts, "SPV_KHR_ray_tracing"));

        match export_name {
            "RayGenMain" => {
                let trace_count = insts
                    .iter()
                    .filter(|(op, _)| *op == OP_TRACE_RAY_KHR)
                    .count();
                assert!(
                    trace_count >= 2,
                    "RayGenMain: expected >= 2 OpTraceRayKHR calls for 2 distinct payloads, got {trace_count}"
                );
            }
            "ClosestHitPrimary" => {
                assert!(has_op(&insts, OP_EXECUTE_CALLABLE_KHR));
                assert!(has_builtin(&insts, BUILTIN_WORLD_RAY_ORIGIN_KHR));
                assert!(has_builtin(&insts, BUILTIN_WORLD_RAY_DIRECTION_KHR));
                assert!(has_builtin(&insts, BUILTIN_RAY_TMIN_KHR));
                assert!(has_builtin(&insts, BUILTIN_RAY_TMAX_KHR));
                assert!(has_builtin(&insts, BUILTIN_HIT_KIND_KHR));
            }
            "AnyHitShadow" => {
                assert!(has_op(&insts, OP_IGNORE_INTERSECTION_KHR));
                assert!(has_op(&insts, OP_TERMINATE_RAY_KHR));
                assert!(has_builtin(&insts, BUILTIN_RAY_TMAX_KHR));
                assert!(has_builtin(&insts, BUILTIN_HIT_KIND_KHR));
            }
            _ => {}
        }
    }
}

#[test]
fn entry829_validator_rejects_bad_sub32_constant_high_bits() {
    // Regression test for Entry #829: validate_spirv must reject sub-32-bit scalar
    // OpConstant literals whose high-order bits violate SPIR-V sign/zero-extension rules.
    let (valid_pre, _) = lower_opt_validate_deterministic("cs_6_6_f16_i64_math_casts.dxil");

    // Locate the negative int16 OpConstant (sign-extended 0xFFFF_FF9C for -100i16)
    // and corrupt its high 16 bits to zero (0x0000_FF9C).
    let mut bad_i16 = valid_pre.clone();
    let mut patched_i16 = false;
    let mut i = 5usize;
    while i < bad_i16.len() {
        let wc = (bad_i16[i] >> 16) as usize;
        let op = (bad_i16[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > bad_i16.len() {
            break;
        }
        if op == 43 && wc == 4 && (bad_i16[i + 3] & 0xFFFF_0000) == 0xFFFF_0000 {
            let val = bad_i16[i + 3];
            if val == 0xFFFF_FF9C {
                bad_i16[i + 3] = 0x0000_FF9C;
                patched_i16 = true;
                break;
            }
        }
        i += wc;
    }
    assert!(
        patched_i16,
        "expected sign-extended -100i16 (0xFFFFFF9C) OpConstant in cs_6_6_f16_i64_math_casts.dxil"
    );
    let err = validate_spirv(&bad_i16)
        .expect_err("validate_spirv must reject non-sign-extended negative int16 OpConstant");
    assert!(
        err.to_string().contains("invalid high-order literal bits"),
        "unexpected error message: {err}"
    );
}

#[test]
fn entry829_shader_cache_determinism_all_fixtures() {
    let fixtures = [
        "cs_6_6_f16_i64_math_casts.dxil",
        "cs_6_6_groupshared_scan_hist.dxil",
        "ps_6_6_msaa8_msarray_cov.dxil",
        "hs_6_6_isoline_tess.dxil",
        "ds_6_6_isoline_tess.dxil",
        "gs_6_6_tri_clip_cull_primid.dxil",
        "gs_6_6_line_clip_cull_primid.dxil",
        "ps_6_6_extreme_offsets_checkaccess.dxil",
        "ps_6_7_offsets_samplecmplevel.dxil",
    ];
    let cache_dir = std::env::temp_dir().join("al_shader_entry829_cache_det");
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("create LocalShaderCache");

    for name in fixtures {
        let bytes = load_fixture(name);
        let key_w32 = ShaderCacheBytesKeyInput {
            source_tag: name,
            source_bytes: &bytes,
            wave_target: WaveTarget::Wave32,
            compiler_version: "entry829-audit",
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
                let container = parse_dxbc_container(&bytes)?;
                let lowered = lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None)?;
                let (opt, _) = optimize_spirv_with_stats(lowered.spirv.words)?;
                let report = validate_spirv(&opt)?;
                Ok((opt.len(), opt, report))
            })
            .unwrap_or_else(|e| panic!("cache miss compile failed for {name}: {e}"));
        assert!(!miss.cache_hit, "{name}: first lookup must be a cache miss");

        let hit = cache
            .load_or_compile_bytes(name, &key_w32, None, || {
                panic!("{name}: compile_fn must not run on cache hit")
            })
            .unwrap_or_else(|e| panic!("cache hit load failed for {name}: {e}"));
        assert!(hit.cache_hit, "{name}: second lookup must be a cache hit");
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
fn entry829_fuzz_1000_dxil_spv_opt_validator() {
    let standalone_fixtures = [
        "cs_6_6_f16_i64_math_casts.dxil",
        "cs_6_6_groupshared_scan_hist.dxil",
        "ps_6_6_msaa8_msarray_cov.dxil",
        "hs_6_6_isoline_tess.dxil",
        "ds_6_6_isoline_tess.dxil",
        "gs_6_6_tri_clip_cull_primid.dxil",
        "gs_6_6_line_clip_cull_primid.dxil",
        "ps_6_6_extreme_offsets_checkaccess.dxil",
        "ps_6_7_offsets_samplecmplevel.dxil",
    ];
    let lib_fixture = "lib_6_6_dxr_multi_payload.dxil";

    let mut dxil_seeds: Vec<Vec<u8>> = standalone_fixtures
        .iter()
        .map(|n| load_fixture(n))
        .collect();
    let lib_bytes = load_fixture(lib_fixture);
    dxil_seeds.push(lib_bytes.clone());

    let mut spv_seeds: Vec<Vec<u32>> = Vec::with_capacity(standalone_fixtures.len() + 2);
    for (idx, name) in standalone_fixtures.iter().enumerate() {
        let container = parse_dxbc_container(&dxil_seeds[idx]).expect("parse seed");
        let lowered =
            lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None).expect("lower seed");
        spv_seeds.push(lowered.spirv.words);
    }
    let no_local = BTreeMap::new();
    for export_name in ["RayGenMain", "ClosestHitPrimary"] {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .expect("compile lib seed");
        spv_seeds.push(compiled.spirv.words);
    }

    let mut rng = XorShift64(0xE829_2026_CAFE_BABEu64);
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
                lower_dxbc_to_spirv(&container, "fuzz829", WaveTarget::Wave32, None)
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
