//! Entry #839 integration tests:
//! 1. 11 real Microsoft DXC SM6.6 AAA shader fixtures:
//!    - `cs_6_6_wave64_quad_match`: `[WaveSize(64)]` subgroup & quad compute
//!      (`WaveReadLaneFirst`, `WaveActiveAllEqual`, `WavePrefixProduct`, `QuadReadAcrossX`/`Y`/
//!      `Diagonal`, `QuadReadLaneAt`, `WaveMatch`, `WaveMultiPrefixBitXor`).
//!    - `ps_6_6_helperlane_eval_bary_depthge`: `IsHelperLane()`, `ddx_fine`/`ddy_fine`/
//!      `ddx_coarse`/`ddy_coarse`, `EvaluateAttributeAtSample`/`Centroid`/`Snapped`,
//!      `SV_Barycentrics`, and `SV_DepthGreaterEqual`.
//!    - `vs_6_6_adj_tess_gs` + `hs_6_6_tri_frac_even` + `ds_6_6_tri_frac_even` +
//!      `gs_6_6_triadj_viewport`: 4-stage VS+HS+DS+GS adjacency pipeline (HS `tri`/`fractional_even`,
//!      DS tri output, GS `triangleadj` emitting `TriangleStream` with `SV_ViewportArrayIndex`).
//!    - `cs_6_6_neural_gemm_f16_f64_i64_dp4a`: Mixed-precision neural GEMM tile
//!      (`groupshared float16_t`, `dot4add_u8packed`, `dot4add_i8packed`, `dot2add`,
//!      `double` `fma`/`asdouble`/`asuint`, `int64_t`).
//!    - `ps_6_6_rov_uav_atomics_stencil`: Typed UAV atomics (`RWTexture2D<uint>` `InterlockedMax`/
//!      `Min`/`CompareExchange`) + `RasterizerOrderedTexture2D<float4>` + `SV_StencilRef`.
//!    - `as_6_6_meshlet_instancing` + `ms_6_6_meshlet_instancing_rtai_vp`: Meshlet instancing +
//!      `uint3` triangle indices + per-primitive `SV_RenderTargetArrayIndex` &
//!      `SV_ViewportArrayIndex`.
//!    - `lib_6_6_dxr_multihit_callable`: Multi-HitGroup DXR 1.1 library (2 ClosestHit + 2 AnyHit +
//!      Miss + Intersection + Callable + RayGen using `ObjectRayOrigin`/`ObjectRayDirection`/
//!      `InstanceIndex`/`GeometryIndex`).
//! 2. PSV0/reflection metadata & bit-identical emission determinism, `spv_opt` fixed-point
//!    idempotence, `LocalShaderCache` round-trip determinism, internal `validate_spirv`, and
//!    external Khronos `spirv-val --target-env vulkan1.3` on BOTH pre-opt and post-opt SPIR-V.
//! 3. Deterministic 1,000-case fuzzer mutating all 11 DXIL fixtures and all 18 lowered SPIR-V
//!    modules through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, parse_psv0_payload};
use al_shader::dxil::{extract_dxil_spirv_bindings_and_wg, extract_dxil_wave_size};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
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
const OP_BITWISE_XOR: u16 = 198;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_UMIN: u16 = 237;
const OP_ATOMIC_UMAX: u16 = 239;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_IMUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_BEGIN_INVOCATION_INTERLOCK_EXT: u16 = 5364;
const OP_END_INVOCATION_INTERLOCK_EXT: u16 = 5365;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;

// SPIR-V capabilities
const CAP_TESSELLATION: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT: u32 = 5378;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESS_CONTROL: u32 = 1;
const EXEC_MODEL_TESS_EVAL: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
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
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_INPUT_TRIANGLES_ADJACENCY: u32 = 23;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT: u32 = 5366;

// Storage classes
const STORAGE_CLASS_WORKGROUP: u32 = 4;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_INSTANCE_ID: u32 = 6;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;
const BUILTIN_OBJECT_RAY_ORIGIN_KHR: u32 = 5323;
const BUILTIN_OBJECT_RAY_DIRECTION_KHR: u32 = 5324;
const BUILTIN_RAY_GEOMETRY_INDEX_KHR: u32 = 5352;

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
        "al_entry839_{}_{}.spv",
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
        .join("entry839")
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
    assert_eq!(lowered_a.spirv.words.first().copied(), Some(SPIRV_MAGIC));

    validate_spirv(&lowered_a.spirv.words)
        .unwrap_or_else(|e| panic!("internal validate_spirv (pre-opt) failed for {name}: {e}"));
    run_external_spirv_val(&format!("{name}_{wave:?}_preopt"), &lowered_a.spirv.words);

    let (opt_a, _stats_a) = optimize_spirv_with_stats(lowered_a.spirv.words.clone())
        .unwrap_or_else(|e| panic!("spv_opt failed for {name}: {e}"));
    let (opt_b, _stats_b) = optimize_spirv_with_stats(lowered_a.spirv.words.clone())
        .unwrap_or_else(|e| panic!("spv_opt repeat failed for {name}: {e}"));
    assert_eq!(
        opt_a, opt_b,
        "{name}: spv_opt must be bit-identical across runs"
    );

    validate_spirv(&opt_a)
        .unwrap_or_else(|e| panic!("internal validate_spirv (post-opt) failed for {name}: {e}"));
    run_external_spirv_val(&format!("{name}_{wave:?}_postopt"), &opt_a);

    let (opt_idem, _) = optimize_spirv_with_stats(opt_a.clone())
        .unwrap_or_else(|e| panic!("spv_opt idempotence pass failed for {name}: {e}"));
    assert_eq!(
        opt_a, opt_idem,
        "{name}: spv_opt must reach fixed-point idempotence"
    );

    (lowered_a.spirv.words, opt_a)
}

#[test]
fn entry839_cs_6_6_wave64_quad_match() {
    let bytes = load_fixture("cs_6_6_wave64_quad_match.dxil");
    let container = parse_dxbc_container(&bytes).expect("parse wave64 container");
    assert_eq!(
        extract_dxil_wave_size(&container).expect("extract_dxil_wave_size"),
        Some(64),
        "cs_6_6_wave64_quad_match must report [WaveSize(64)]"
    );
    let psv_chunk = container
        .chunks
        .iter()
        .find(|c| &c.fourcc == b"PSV0")
        .expect("cs_6_6_wave64_quad_match must contain PSV0");
    let psv = parse_psv0_payload(&psv_chunk.payload).expect("parse wave64 PSV0");
    assert_eq!(psv.num_threads, Some([8, 8, 1]));
    assert_eq!(psv.resources.len(), 2);

    let (_pre, opt) = lower_and_audit("cs_6_6_wave64_quad_match.dxil", WaveTarget::Wave64);
    let insts = decode_spv_insts(&opt);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_ALL_EQUAL));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_IMUL));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP));
    assert!(has_op(&insts, OP_BITWISE_XOR));

    // Also verify Wave32 lowering passes cleanly
    let _ = lower_and_audit("cs_6_6_wave64_quad_match.dxil", WaveTarget::Wave32);
}

#[test]
fn entry839_ps_6_6_helperlane_eval_bary_depthge() {
    let (_pre, opt) = lower_and_audit(
        "ps_6_6_helperlane_eval_bary_depthge.dxil",
        WaveTarget::Wave32,
    );
    let insts = decode_spv_insts(&opt);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_DERIVATIVE_CONTROL));
    assert!(has_cap(&insts, CAP_INTERPOLATION_FUNCTION));
    assert!(has_cap(&insts, CAP_FRAGMENT_BARYCENTRIC_KHR));
    assert!(has_op(&insts, OP_IS_HELPER_INVOCATION_EXT));
    assert!(has_op(&insts, OP_DPDX_FINE));
    assert!(has_op(&insts, OP_DPDY_FINE));
    assert!(has_op(&insts, OP_DPDX_COARSE));
    assert!(has_op(&insts, OP_DPDY_COARSE));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_GREATER));
    assert!(has_builtin(&insts, BUILTIN_FRAG_DEPTH));
    assert!(has_builtin(&insts, BUILTIN_BARY_COORD_KHR));
}

#[test]
fn entry839_4stage_vs_hs_ds_gs_triadj_viewport() {
    let (_vs_pre, vs_opt) = lower_and_audit("vs_6_6_adj_tess_gs.dxil", WaveTarget::Wave32);
    let vs_insts = decode_spv_insts(&vs_opt);
    assert!(has_entry_model(&vs_insts, EXEC_MODEL_VERTEX));

    let (_hs_pre, hs_opt) = lower_and_audit("hs_6_6_tri_frac_even.dxil", WaveTarget::Wave32);
    let hs_insts = decode_spv_insts(&hs_opt);
    assert!(has_entry_model(&hs_insts, EXEC_MODEL_TESS_CONTROL));
    assert!(has_cap(&hs_insts, CAP_TESSELLATION));
    assert!(has_exec_mode_val(&hs_insts, EXEC_MODE_OUTPUT_VERTICES, 3));

    let (_ds_pre, ds_opt) = lower_and_audit("ds_6_6_tri_frac_even.dxil", WaveTarget::Wave32);
    let ds_insts = decode_spv_insts(&ds_opt);
    assert!(has_entry_model(&ds_insts, EXEC_MODEL_TESS_EVAL));
    assert!(has_cap(&ds_insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&ds_insts, EXEC_MODE_TRIANGLES));
    assert!(has_exec_mode(&ds_insts, EXEC_MODE_SPACING_EQUAL));
    assert!(has_builtin(&ds_insts, BUILTIN_POSITION));

    let (_gs_pre, gs_opt) = lower_and_audit("gs_6_6_triadj_viewport.dxil", WaveTarget::Wave32);
    let gs_insts = decode_spv_insts(&gs_opt);
    assert!(has_entry_model(&gs_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&gs_insts, CAP_GEOMETRY));
    assert!(has_cap(&gs_insts, CAP_MULTI_VIEWPORT));
    assert!(has_exec_mode(
        &gs_insts,
        EXEC_MODE_INPUT_TRIANGLES_ADJACENCY
    ));
    assert!(has_exec_mode_val(&gs_insts, EXEC_MODE_OUTPUT_VERTICES, 6));
    assert!(has_op(&gs_insts, OP_EMIT_VERTEX));
    assert!(has_op(&gs_insts, OP_END_PRIMITIVE));
    assert!(has_builtin(&gs_insts, BUILTIN_VIEWPORT_INDEX));
}

#[test]
fn entry839_cs_6_6_neural_gemm_f16_f64_i64_dp4a() {
    let (_pre, opt) = lower_and_audit(
        "cs_6_6_neural_gemm_f16_f64_i64_dp4a.dxil",
        WaveTarget::Wave32,
    );
    let insts = decode_spv_insts(&opt);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_FLOAT16));
    assert!(has_cap(&insts, CAP_FLOAT64));
    assert!(has_cap(&insts, CAP_INT64));
    assert!(has_var_storage_class(&insts, STORAGE_CLASS_WORKGROUP));
    assert!(has_op(&insts, OP_CONTROL_BARRIER));
    assert!(has_op(&insts, OP_BIT_FIELD_S_EXTRACT));
    assert!(has_op(&insts, OP_BIT_FIELD_U_EXTRACT));
}

#[test]
fn entry839_ps_6_6_rov_uav_atomics_stencil() {
    let (_pre, opt) = lower_and_audit("ps_6_6_rov_uav_atomics_stencil.dxil", WaveTarget::Wave32);
    let insts = decode_spv_insts(&opt);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_STENCIL_EXPORT_EXT));
    assert!(has_cap(&insts, CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT));
    assert!(has_exec_mode(&insts, EXEC_MODE_STENCIL_REF_REPLACING_EXT));
    assert!(has_exec_mode(&insts, EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT));
    assert!(has_builtin(&insts, BUILTIN_FRAG_STENCIL_REF_EXT));
    assert!(has_op(&insts, OP_BEGIN_INVOCATION_INTERLOCK_EXT));
    assert!(has_op(&insts, OP_END_INVOCATION_INTERLOCK_EXT));
    assert!(has_op(&insts, OP_ATOMIC_UMAX));
    assert!(has_op(&insts, OP_ATOMIC_UMIN));
    assert!(has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE));
}

#[test]
fn entry839_as_ms_meshlet_instancing_rtai_vp() {
    let (_as_pre, as_opt) = lower_and_audit("as_6_6_meshlet_instancing.dxil", WaveTarget::Wave32);
    let as_insts = decode_spv_insts(&as_opt);
    assert!(has_entry_model(&as_insts, EXEC_MODEL_TASK_EXT));
    assert!(has_cap(&as_insts, CAP_MESH_SHADING_EXT));
    assert!(has_op(&as_insts, OP_EMIT_MESH_TASKS_EXT));

    let (_ms_pre, ms_opt) =
        lower_and_audit("ms_6_6_meshlet_instancing_rtai_vp.dxil", WaveTarget::Wave32);
    let ms_insts = decode_spv_insts(&ms_opt);
    assert!(has_entry_model(&ms_insts, EXEC_MODEL_MESH_EXT));
    assert!(has_cap(&ms_insts, CAP_MESH_SHADING_EXT));
    assert!(has_op(&ms_insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_PRIMITIVES_EXT));
    assert!(has_builtin(&ms_insts, BUILTIN_LAYER));
    assert!(has_builtin(&ms_insts, BUILTIN_VIEWPORT_INDEX));
}

#[test]
fn entry839_lib_6_6_dxr_multihit_callable() {
    let lib_bytes = load_fixture("lib_6_6_dxr_multihit_callable.dxil");
    let lib_container = parse_dxbc_container(&lib_bytes).expect("parse DXR lib container");
    if let Some(psv_chunk) = lib_container.chunks.iter().find(|c| &c.fourcc == b"PSV0") {
        let psv_a = parse_psv0_payload(&psv_chunk.payload).expect("parse DXR lib PSV0");
        let psv_b = parse_psv0_payload(&psv_chunk.payload).expect("parse DXR lib PSV0 repeat");
        assert_eq!(psv_a, psv_b, "DXR lib PSV0 must be deterministic");
    }
    let entries = inspect_dxil_library_entries(&lib_bytes).expect("inspect DXR library entries");
    let export_names: BTreeSet<String> = entries.iter().map(|e| e.export_name.clone()).collect();
    for expected in [
        "RayGen",
        "ClosestHitPrimary",
        "ClosestHitSecondary",
        "AnyHitAlpha",
        "AnyHitShadow",
        "MissMain",
        "IntersectBox",
        "ShadeMaterial",
    ] {
        assert!(
            export_names.contains(expected),
            "expected DXR export {expected} in {export_names:?}"
        );
    }

    let expected_models = [
        ("RayGen", EXEC_MODEL_RAY_GEN_KHR),
        ("ClosestHitPrimary", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("ClosestHitSecondary", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("AnyHitAlpha", EXEC_MODEL_ANY_HIT_KHR),
        ("AnyHitShadow", EXEC_MODEL_ANY_HIT_KHR),
        ("MissMain", EXEC_MODEL_MISS_KHR),
        ("IntersectBox", EXEC_MODEL_INTERSECTION_KHR),
        ("ShadeMaterial", EXEC_MODEL_CALLABLE_KHR),
    ];

    let no_local = BTreeMap::new();
    for (export_name, expected_model) in expected_models {
        let (compiled_a, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR export {export_name} failed: {e}"));
        let (compiled_b, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR export {export_name} repeat failed: {e}"));
        assert_eq!(
            compiled_a.spirv.words, compiled_b.spirv.words,
            "DXR export {export_name} must be deterministic"
        );

        validate_spirv(&compiled_a.spirv.words)
            .unwrap_or_else(|e| panic!("validate_spirv pre-opt failed for {export_name}: {e}"));
        run_external_spirv_val(
            &format!("dxr839_{export_name}_preopt"),
            &compiled_a.spirv.words,
        );

        let (opt_a, _) = optimize_spirv_with_stats(compiled_a.spirv.words.clone())
            .unwrap_or_else(|e| panic!("spv_opt failed for {export_name}: {e}"));
        let (opt_b, _) = optimize_spirv_with_stats(compiled_a.spirv.words.clone())
            .unwrap_or_else(|e| panic!("spv_opt repeat failed for {export_name}: {e}"));
        assert_eq!(
            opt_a, opt_b,
            "DXR export {export_name} spv_opt must be deterministic"
        );

        validate_spirv(&opt_a)
            .unwrap_or_else(|e| panic!("validate_spirv post-opt failed for {export_name}: {e}"));
        run_external_spirv_val(&format!("dxr839_{export_name}_postopt"), &opt_a);

        let (opt_idem, _) = optimize_spirv_with_stats(opt_a.clone())
            .unwrap_or_else(|e| panic!("spv_opt idempotence failed for {export_name}: {e}"));
        assert_eq!(
            opt_a, opt_idem,
            "DXR export {export_name} spv_opt must be idempotent"
        );

        let insts = decode_spv_insts(&opt_a);
        assert!(has_entry_model(&insts, expected_model));
        assert!(has_cap(&insts, CAP_RAY_TRACING_KHR));
        match export_name {
            "RayGen" => assert!(has_op(&insts, OP_TRACE_RAY_KHR)),
            "ClosestHitPrimary" => {
                assert!(has_op(&insts, OP_EXECUTE_CALLABLE_KHR));
                assert!(has_builtin(&insts, BUILTIN_OBJECT_RAY_ORIGIN_KHR));
                assert!(has_builtin(&insts, BUILTIN_OBJECT_RAY_DIRECTION_KHR));
                assert!(has_builtin(&insts, BUILTIN_INSTANCE_ID));
                assert!(has_builtin(&insts, BUILTIN_RAY_GEOMETRY_INDEX_KHR));
            }
            "ClosestHitSecondary" => {
                assert!(has_builtin(&insts, BUILTIN_OBJECT_RAY_DIRECTION_KHR));
                assert!(has_builtin(&insts, BUILTIN_INSTANCE_ID));
                assert!(has_builtin(&insts, BUILTIN_RAY_GEOMETRY_INDEX_KHR));
            }
            "AnyHitAlpha" => assert!(has_op(&insts, OP_IGNORE_INTERSECTION_KHR)),
            "AnyHitShadow" => assert!(has_op(&insts, OP_TERMINATE_RAY_KHR)),
            "IntersectBox" => {
                assert!(has_op(&insts, OP_REPORT_INTERSECTION_KHR));
                assert!(has_builtin(&insts, BUILTIN_OBJECT_RAY_ORIGIN_KHR));
                assert!(has_builtin(&insts, BUILTIN_OBJECT_RAY_DIRECTION_KHR));
            }
            _ => {}
        }
    }
}

#[test]
fn entry839_local_shader_cache_determinism() {
    let fixtures = [
        "cs_6_6_wave64_quad_match.dxil",
        "ps_6_6_helperlane_eval_bary_depthge.dxil",
        "vs_6_6_adj_tess_gs.dxil",
        "hs_6_6_tri_frac_even.dxil",
        "ds_6_6_tri_frac_even.dxil",
        "gs_6_6_triadj_viewport.dxil",
        "cs_6_6_neural_gemm_f16_f64_i64_dp4a.dxil",
        "ps_6_6_rov_uav_atomics_stencil.dxil",
        "as_6_6_meshlet_instancing.dxil",
        "ms_6_6_meshlet_instancing_rtai_vp.dxil",
    ];
    let mut cache_dir = std::env::temp_dir();
    cache_dir.push(format!("al_entry839_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("create cache");

    for name in fixtures {
        let bytes = load_fixture(name);
        let key_w32 = ShaderCacheBytesKeyInput {
            source_tag: name,
            source_bytes: &bytes,
            wave_target: WaveTarget::Wave32,
            compiler_version: "entry839-audit",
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
fn entry839_fuzz_1000_dxil_spv_opt_validator() {
    let standalone_fixtures = [
        "cs_6_6_wave64_quad_match.dxil",
        "ps_6_6_helperlane_eval_bary_depthge.dxil",
        "vs_6_6_adj_tess_gs.dxil",
        "hs_6_6_tri_frac_even.dxil",
        "ds_6_6_tri_frac_even.dxil",
        "gs_6_6_triadj_viewport.dxil",
        "cs_6_6_neural_gemm_f16_f64_i64_dp4a.dxil",
        "ps_6_6_rov_uav_atomics_stencil.dxil",
        "as_6_6_meshlet_instancing.dxil",
        "ms_6_6_meshlet_instancing_rtai_vp.dxil",
    ];
    let lib_fixture = "lib_6_6_dxr_multihit_callable.dxil";

    let mut dxil_seeds: Vec<Vec<u8>> = standalone_fixtures
        .iter()
        .map(|n| load_fixture(n))
        .collect();
    let lib_bytes = load_fixture(lib_fixture);
    dxil_seeds.push(lib_bytes.clone());

    let mut spv_seeds: Vec<Vec<u32>> = Vec::with_capacity(standalone_fixtures.len() + 8);
    for (idx, name) in standalone_fixtures.iter().enumerate() {
        let container = parse_dxbc_container(&dxil_seeds[idx]).expect("parse seed");
        let lowered =
            lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None).expect("lower seed");
        spv_seeds.push(lowered.spirv.words);
    }
    let no_local = BTreeMap::new();
    for export_name in [
        "RayGen",
        "ClosestHitPrimary",
        "ClosestHitSecondary",
        "AnyHitAlpha",
        "AnyHitShadow",
        "MissMain",
        "IntersectBox",
        "ShadeMaterial",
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

    let mut rng = XorShift64(0xE839_2026_A1F3_4219u64);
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
            if let Some(psv_chunk) = container.chunks.iter().find(|c| &c.fourcc == b"PSV0") {
                let _ = parse_psv0_payload(&psv_chunk.payload);
            }
            if extract_dxil_spirv_bindings_and_wg(&container).is_ok() {
                refl_ok += 1;
            }
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, "fuzz839", WaveTarget::Wave32, None)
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
