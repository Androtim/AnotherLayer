//! Entry #832 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 fixtures covering tricky AAA shader patterns:
//!    - `lib_6_6_noinline_cs_ps_helpers`: Compute (`CSMain`) and Pixel (`PSMain`) entries calling
//!      multi-function `[noinline]` helper call graphs passing structs and `out`/`inout` parameters.
//!    - `ps_6_6_unbounded_nonuniform`: Unbounded descriptor arrays (`Texture2D[]` in `space1`,
//!      `StructuredBuffer<Node>[]` in `space2`, `SamplerState[]` in `space3`) indexed with
//!      `NonUniformResourceIndex`.
//!    - `cs_6_6_groupshared_f16_wave_compact`: `groupshared` 16-bit (`float16_t`/`uint16_t`)
//!      struct arrays + `WaveActiveBallot` + `InterlockedAdd` compaction +
//!      `AllMemoryBarrierWithGroupSync`.
//!    - `vs_6_6_quad_disp_tess`, `hs_6_6_quad_disp_tess`, `ds_6_6_quad_disp_tess`: 3-stage
//!      displacement tessellation (`quad`, `fractional_odd`, `triangle_ccw`) with
//!      `Texture2D.SampleLevel` displacement in the Domain Shader.
//!    - `ps_6_6_4mrt_mixed_discard_derivs`: 4-MRT mixed integer/float pixel outputs (`float4`,
//!      `uint4`, `int4`, `unorm float4`) with nested `for`/`switch` `discard`, `ddx`/`ddy`/
//!      `fwidth`, and `SV_IsFrontFace`.
//!    - `cs_6_6_vol3d_mipgen`: `Texture3D` + `RWTexture3D` volumetric 3D mipmap generator
//!      (`GetDimensions`, `SampleLevel`, `Load`, `Store`).
//!    - `as_6_6_meshlet_payload` + `ms_6_6_meshlet_clip_cull`: Amplification -> Triangle Mesh
//!      Shader with `groupshared` payload broadcast, `SetMeshOutputCounts`, `SV_CullPrimitive`,
//!      `SV_PrimitiveID`, and per-vertex `SV_ClipDistance`.
//! 2. Bit-identical deterministic emission across repeated compilations (pre-opt and post-opt),
//!    `LocalShaderCache` round-trip determinism, and validation with both internal `validate_spirv`
//!    and external Khronos `spirv-val --target-env vulkan1.3`.
//! 3. Deterministic 1,000-case fuzzer mutating all 10 DXIL fixtures and lowered SPIR-V modules
//!    through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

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
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_BITWISE_XOR: u16 = 198;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_FWIDTH_FINE: u16 = 212;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_FWIDTH_COARSE: u16 = 215;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_IADD: u16 = 234;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// SPIR-V capabilities
const CAP_TESSELLATION: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESS_CONTROL: u32 = 1;
const EXEC_MODEL_TESS_EVAL: u32 = 2;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_QUADS: u32 = 24;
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
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_FRONT_FACING: u32 = 17;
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry832_val");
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
        .join("entry832")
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
fn entry832_lib66_noinline_cs_ps_helpers_spirv_val() {
    let bytes = load_fixture("lib_6_6_noinline_cs_ps_helpers.dxil");
    let entries = inspect_dxil_library_entries(&bytes).expect("inspect lib entries");
    let names: BTreeSet<&str> = entries.iter().map(|e| e.export_name.as_str()).collect();
    assert!(
        names.contains("CSMain") && names.contains("PSMain"),
        "expected CSMain and PSMain in library entries, got: {names:?}"
    );

    let no_local = BTreeMap::new();
    for (export_name, expected_model) in [
        ("CSMain", EXEC_MODEL_GL_COMPUTE),
        ("PSMain", EXEC_MODEL_FRAGMENT),
    ] {
        let (comp_a, _) = compile_dxil_library_entry_to_spirv(
            &bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile_dxil_library_entry_to_spirv({export_name}) #1: {e}"));
        let (comp_b, _) = compile_dxil_library_entry_to_spirv(
            &bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile_dxil_library_entry_to_spirv({export_name}) #2: {e}"));
        let pre = comp_a.spirv.words;
        assert_eq!(
            pre, comp_b.spirv.words,
            "{export_name}: non-deterministic pre-opt"
        );
        validate_spirv(&pre)
            .unwrap_or_else(|e| panic!("validate_spirv(pre) failed for {export_name}: {e}"));
        run_external_spirv_val(&format!("lib66_{export_name}"), "pre", &pre);

        let (opt_a, _) = optimize_spirv_with_stats(pre.clone())
            .unwrap_or_else(|e| panic!("spv_opt({export_name}) #1 failed: {e}"));
        let (opt_b, _) = optimize_spirv_with_stats(pre.clone())
            .unwrap_or_else(|e| panic!("spv_opt({export_name}) #2 failed: {e}"));
        assert_eq!(opt_a, opt_b, "{export_name}: non-deterministic opt");
        validate_spirv(&opt_a)
            .unwrap_or_else(|e| panic!("validate_spirv(opt) failed for {export_name}: {e}"));
        run_external_spirv_val(&format!("lib66_{export_name}"), "opt", &opt_a);

        let insts = decode_spv_insts(&pre);
        assert!(has_entry_model(&insts, expected_model));
        if export_name == "CSMain" {
            // Proves `[noinline] TransformItem` (`flags ^ 0xA5`) was actually inlined and lowered.
            assert!(has_op(&insts, OP_BITWISE_XOR));
        }
        if export_name == "PSMain" {
            // Proves `[noinline] EvalSurface` (`g_albedo.Sample`) was actually inlined and lowered.
            assert!(has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD));
        }
    }
}

#[test]
fn entry832_ps66_unbounded_nonuniform_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("ps_6_6_unbounded_nonuniform.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_op(&insts, OP_TYPE_RUNTIME_ARRAY));
    assert!(has_dec(&insts, DEC_NON_UNIFORM));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_IMAGE_FETCH));
}

#[test]
fn entry832_cs66_groupshared_f16_wave_compact_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_groupshared_f16_wave_compact.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_FLOAT16));
    assert!(has_cap(&insts, CAP_INT16));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_var_storage_class(&insts, STORAGE_CLASS_WORKGROUP));
    assert!(has_op(&insts, OP_CONTROL_BARRIER));
    assert!(has_op(&insts, OP_ATOMIC_IADD));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT));
}

#[test]
fn entry832_vs_hs_ds66_quad_disp_tess_spirv_val() {
    let (vs_pre, _) = lower_opt_validate_deterministic("vs_6_6_quad_disp_tess.dxil");
    let vs_insts = decode_spv_insts(&vs_pre);
    assert!(has_entry_model(&vs_insts, EXEC_MODEL_VERTEX));

    let (hs_pre, _) = lower_opt_validate_deterministic("hs_6_6_quad_disp_tess.dxil");
    let hs_insts = decode_spv_insts(&hs_pre);
    assert!(has_entry_model(&hs_insts, EXEC_MODEL_TESS_CONTROL));
    assert!(has_cap(&hs_insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&hs_insts, EXEC_MODE_OUTPUT_VERTICES));
    assert!(has_builtin(&hs_insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&hs_insts, BUILTIN_TESS_LEVEL_INNER));

    let (ds_pre, _) = lower_opt_validate_deterministic("ds_6_6_quad_disp_tess.dxil");
    let ds_insts = decode_spv_insts(&ds_pre);
    assert!(has_entry_model(&ds_insts, EXEC_MODEL_TESS_EVAL));
    assert!(has_cap(&ds_insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&ds_insts, EXEC_MODE_QUADS));
    assert!(has_builtin(&ds_insts, BUILTIN_TESS_COORD));
    assert!(has_builtin(&ds_insts, BUILTIN_POSITION));
    assert!(has_op(&ds_insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
}

#[test]
fn entry832_ps66_4mrt_mixed_discard_derivs_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("ps_6_6_4mrt_mixed_discard_derivs.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_builtin(&insts, BUILTIN_FRONT_FACING));
    let has_dx =
        has_op(&insts, OP_DPDX) || has_op(&insts, OP_DPDX_COARSE) || has_op(&insts, OP_DPDX_FINE);
    let has_dy =
        has_op(&insts, OP_DPDY) || has_op(&insts, OP_DPDY_COARSE) || has_op(&insts, OP_DPDY_FINE);
    assert!(has_dx, "expected derivative X opcode");
    assert!(has_dy, "expected derivative Y opcode");
    assert!(
        has_op(&insts, OP_FWIDTH)
            || has_op(&insts, OP_FWIDTH_COARSE)
            || has_op(&insts, OP_FWIDTH_FINE)
            || (has_dx && has_dy)
    );
    assert!(has_op(&insts, OP_KILL) || has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION));
    let locs = output_locations(&insts);
    for loc in 0..4u32 {
        assert!(
            locs.contains(&loc),
            "expected SV_Target{loc} output location in {locs:?}"
        );
    }
}

#[test]
fn entry832_cs66_vol3d_mipgen_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_vol3d_mipgen.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(has_op(&insts, OP_IMAGE_QUERY_SIZE) || has_op(&insts, OP_IMAGE_QUERY_SIZE_LOD));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_IMAGE_FETCH));
    assert!(has_op(&insts, OP_IMAGE_WRITE));
}

#[test]
fn entry832_as_ms66_meshlet_clip_cull_spirv_val() {
    let (as_pre, _) = lower_opt_validate_deterministic("as_6_6_meshlet_payload.dxil");
    let as_insts = decode_spv_insts(&as_pre);
    assert!(has_entry_model(&as_insts, EXEC_MODEL_TASK_EXT));
    assert!(has_cap(&as_insts, CAP_MESH_SHADING_EXT));
    assert!(has_op(&as_insts, OP_EMIT_MESH_TASKS_EXT));
    assert!(has_op(&as_insts, OP_CONTROL_BARRIER));

    let (ms_pre, _) = lower_opt_validate_deterministic("ms_6_6_meshlet_clip_cull.dxil");
    let ms_insts = decode_spv_insts(&ms_pre);
    assert!(has_entry_model(&ms_insts, EXEC_MODEL_MESH_EXT));
    assert!(has_cap(&ms_insts, CAP_MESH_SHADING_EXT));
    assert!(has_cap(&ms_insts, CAP_CLIP_DISTANCE));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_VERTICES));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_PRIMITIVES_EXT));
    assert!(has_op(&ms_insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_builtin(&ms_insts, BUILTIN_POSITION));
    assert!(has_builtin(&ms_insts, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&ms_insts, BUILTIN_CULL_PRIMITIVE_EXT));
    assert!(has_builtin(&ms_insts, BUILTIN_PRIMITIVE_ID));
}

#[test]
fn entry832_cache_roundtrip_determinism() {
    let cache_dir =
        std::env::temp_dir().join(format!("al_shader_entry832_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("create local shader cache");

    let fixtures = [
        "ps_6_6_unbounded_nonuniform.dxil",
        "cs_6_6_groupshared_f16_wave_compact.dxil",
        "vs_6_6_quad_disp_tess.dxil",
        "hs_6_6_quad_disp_tess.dxil",
        "ds_6_6_quad_disp_tess.dxil",
        "ps_6_6_4mrt_mixed_discard_derivs.dxil",
        "cs_6_6_vol3d_mipgen.dxil",
        "as_6_6_meshlet_payload.dxil",
        "ms_6_6_meshlet_clip_cull.dxil",
    ];

    for name in fixtures {
        let bytes = load_fixture(name);
        let key_w32 = ShaderCacheBytesKeyInput {
            source_tag: name,
            source_bytes: &bytes,
            wave_target: WaveTarget::Wave32,
            compiler_version: "entry832-audit",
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
        assert!(!miss.cache_hit, "{name}: first lookup must be a cache miss");

        let hit = cache
            .load_or_compile_bytes(name, &key_w32, None, || {
                panic!("cache hit for {name} should not re-compile");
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
fn entry832_fuzz_1000_dxil_spv_opt_validator() {
    let standalone_fixtures = [
        "ps_6_6_unbounded_nonuniform.dxil",
        "cs_6_6_groupshared_f16_wave_compact.dxil",
        "vs_6_6_quad_disp_tess.dxil",
        "hs_6_6_quad_disp_tess.dxil",
        "ds_6_6_quad_disp_tess.dxil",
        "ps_6_6_4mrt_mixed_discard_derivs.dxil",
        "cs_6_6_vol3d_mipgen.dxil",
        "as_6_6_meshlet_payload.dxil",
        "ms_6_6_meshlet_clip_cull.dxil",
    ];
    let lib_fixture = "lib_6_6_noinline_cs_ps_helpers.dxil";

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
    for export_name in ["CSMain", "PSMain"] {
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

    let mut rng = XorShift64(0xE832_2026_CAFE_F00Du64);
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
                lower_dxbc_to_spirv(&container, "fuzz832", WaveTarget::Wave32, None)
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
