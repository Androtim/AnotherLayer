//! Entry #835 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 AAA shader fixtures:
//!    - `cs_6_6_dual_quat_skinning`: Dual-quaternion GPU skinning + tangent-frame orthonormalization
//!      reading `StructuredBuffer` bones & `ByteAddressBuffer` vertices, writing `RWByteAddressBuffer`.
//!    - `ps_6_6_deferred_pbr_gbuffer`: Full Deferred PBR G-Buffer + Clearcoat + Anisotropic GGX +
//!      Triplanar normal mapping with `SampleGrad`, `ddx_fine`/`ddy_fine`, and 4-MRT packed outputs.
//!    - `cs_6_6_tiled_light_decal_cull`: Tiled Light & Decal Culling compute shader (`groupshared`
//!      frustum AABB min/max atomic reduction + `WaveActiveMin`/`WaveActiveMax` + `InterlockedAdd`).
//!    - `cs_6_6_volumetric_froxel_fog`: Volumetric Froxel Fog Raymarch + Temporal Reprojection
//!      (`Texture3D` + `RWTexture3D` + `SampleLevel` + Henyey-Greenstein + `NonUniformResourceIndex`).
//!    - `ps_6_6_ssr_hiz_raymarch`: Screen-Space Reflections + Hi-Z hierarchical mip raymarch
//!      (`Texture2D.Load` across dynamic mip levels + `GetDimensions` + early-exit loop + `discard`).
//!    - `as_6_6_meshlet_cull` + `ms_6_6_meshlet_cull`: Frustum + Cone + Hi-Z Meshlet Culling
//!      Amplification -> Mesh shader (`WavePrefixCountBits`, `WaveActiveCountBits`, `groupshared`
//!      compacted payload, `DispatchMesh`, `SetMeshOutputCounts`, `SV_CullPrimitive`, `SV_PrimitiveID`).
//!    - `lib_6_6_dxr_pathtracer`: DXR 1.1 Path-Tracer Library (`RayGen`, `ClosestHit`, `AnyHit`
//!      alpha-cutout, `Miss` sky, `ShadowMiss`, recursive shadow `TraceRay`, and
//!      `ResourceDescriptorHeap` + `SamplerDescriptorHeap` bindless lookups inside ClosestHit/AnyHit).
//!    - `cs_6_6_bitonic_sort_u64`: GPU Bitonic Sort with `groupshared` ping-pong + 64-bit
//!      key/payload packing (`uint64_t`) + `GroupMemoryBarrierWithGroupSync`.
//!    - `cs_6_6_spvopt_algebra_dce_cse_cfg`: `-Od` compiled compute shader with algebraic identities,
//!      dead branches, redundant CSE matrix/quaternion subexpressions, and loop invariants to stress
//!      `spv_opt` optimization passes.
//! 2. Deep `spv_opt` verification, bit-identical emission determinism, `LocalShaderCache` round-trip,
//!    internal `validate_spirv` + external Khronos `spirv-val --target-env vulkan1.3`.
//! 3. RDNA2 ISA encoder/decoder audit + malformed word fuzzing.
//! 4. Deterministic 1,000-case fuzzer mutating all 10 DXIL fixtures and lowered SPIR-V modules
//!    through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::passes::WaveTarget;
use al_shader::rdna2::{Rdna2Decoder, Rdna2Encoder, Rdna2Operand};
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
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_IADD: u16 = 234;
const OP_ATOMIC_UMIN: u16 = 237;
const OP_ATOMIC_UMAX: u16 = 239;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_UMIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_UMAX: u16 = 357;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;

// SPIR-V capabilities
const CAP_INT64: u32 = 11;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;

// Execution models
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GEN_KHR: u32 = 5313;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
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
const BUILTIN_PRIMITIVE_ID: u32 = 7;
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry835_val");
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
        .join("entry835")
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

    let (opt_a, stats) = optimize_spirv_with_stats(pre.clone())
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

    eprintln!(
        "[entry835] {name}: pre={}w -> opt={}w ({:?})",
        pre.len(),
        opt_a.len(),
        stats
    );

    (pre, opt_a)
}

#[test]
fn entry835_cs66_dual_quat_skinning_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_dual_quat_skinning.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
}

#[test]
fn entry835_ps66_deferred_pbr_gbuffer_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("ps_6_6_deferred_pbr_gbuffer.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_DPDX_FINE) || has_op(&insts, OP_DPDX));
    assert!(has_op(&insts, OP_DPDY_FINE) || has_op(&insts, OP_DPDY));
    let locs = output_locations(&insts);
    for loc in 0..4u32 {
        assert!(
            locs.contains(&loc),
            "expected SV_Target{loc} output location in {locs:?}"
        );
    }
}

#[test]
fn entry835_cs66_tiled_light_decal_cull_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_tiled_light_decal_cull.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_var_storage_class(&insts, STORAGE_CLASS_WORKGROUP));
    assert!(has_op(&insts, OP_CONTROL_BARRIER));
    assert!(has_op(&insts, OP_ATOMIC_IADD));
    assert!(has_op(&insts, OP_ATOMIC_UMIN));
    assert!(has_op(&insts, OP_ATOMIC_UMAX));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_UMIN));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_UMAX));
}

#[test]
fn entry835_cs66_volumetric_froxel_fog_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_volumetric_froxel_fog.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_op(&insts, OP_TYPE_RUNTIME_ARRAY));
    assert!(has_dec(&insts, DEC_NON_UNIFORM));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_IMAGE_WRITE));
}

#[test]
fn entry835_ps66_ssr_hiz_raymarch_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("ps_6_6_ssr_hiz_raymarch.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(has_op(&insts, OP_IMAGE_QUERY_SIZE) || has_op(&insts, OP_IMAGE_QUERY_SIZE_LOD));
    assert!(has_op(&insts, OP_IMAGE_FETCH));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_KILL) || has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION));
}

#[test]
fn entry835_as_ms66_meshlet_cull_spirv_val() {
    let (as_pre, _) = lower_opt_validate_deterministic("as_6_6_meshlet_cull.dxil");
    let as_insts = decode_spv_insts(&as_pre);
    assert!(has_entry_model(&as_insts, EXEC_MODEL_TASK_EXT));
    assert!(has_cap(&as_insts, CAP_MESH_SHADING_EXT));
    assert!(has_cap(&as_insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&as_insts, OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&as_insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
    assert!(has_op(&as_insts, OP_EMIT_MESH_TASKS_EXT));
    assert!(has_op(&as_insts, OP_CONTROL_BARRIER));

    let (ms_pre, _) = lower_opt_validate_deterministic("ms_6_6_meshlet_cull.dxil");
    let ms_insts = decode_spv_insts(&ms_pre);
    assert!(has_entry_model(&ms_insts, EXEC_MODEL_MESH_EXT));
    assert!(has_cap(&ms_insts, CAP_MESH_SHADING_EXT));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_VERTICES));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_PRIMITIVES_EXT));
    assert!(has_op(&ms_insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_builtin(&ms_insts, BUILTIN_POSITION));
    assert!(has_builtin(&ms_insts, BUILTIN_PRIMITIVE_ID));
    assert!(has_builtin(&ms_insts, BUILTIN_CULL_PRIMITIVE_EXT));
}

#[test]
fn entry835_lib66_dxr_pathtracer_bindless_spirv_val() {
    let bytes = load_fixture("lib_6_6_dxr_pathtracer.dxil");
    let entries = inspect_dxil_library_entries(&bytes).expect("inspect DXR lib entries");
    let names: BTreeSet<&str> = entries.iter().map(|e| e.export_name.as_str()).collect();
    for expected in ["RayGen", "AnyHit", "ClosestHit", "Miss", "ShadowMiss"] {
        assert!(
            names.contains(expected),
            "expected {expected} in DXR library entries, got: {names:?}"
        );
    }

    let no_local = BTreeMap::new();
    for (export_name, expected_model) in [
        ("RayGen", EXEC_MODEL_RAY_GEN_KHR),
        ("AnyHit", EXEC_MODEL_ANY_HIT_KHR),
        ("ClosestHit", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("Miss", EXEC_MODEL_MISS_KHR),
        ("ShadowMiss", EXEC_MODEL_MISS_KHR),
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
        run_external_spirv_val(&format!("dxr_{export_name}"), "pre", &pre);

        let (opt_a, stats) = optimize_spirv_with_stats(pre.clone())
            .unwrap_or_else(|e| panic!("spv_opt({export_name}) #1 failed: {e}"));
        let (opt_b, _) = optimize_spirv_with_stats(pre.clone())
            .unwrap_or_else(|e| panic!("spv_opt({export_name}) #2 failed: {e}"));
        assert_eq!(opt_a, opt_b, "{export_name}: non-deterministic opt");
        validate_spirv(&opt_a)
            .unwrap_or_else(|e| panic!("validate_spirv(opt) failed for {export_name}: {e}"));
        run_external_spirv_val(&format!("dxr_{export_name}"), "opt", &opt_a);

        eprintln!(
            "[entry835] dxr::{export_name}: pre={}w -> opt={}w ({:?})",
            pre.len(),
            opt_a.len(),
            stats
        );

        let insts = decode_spv_insts(&pre);
        assert!(has_entry_model(&insts, expected_model));
        assert!(has_cap(&insts, CAP_RAY_TRACING_KHR));
        match export_name {
            "RayGen" => {
                assert!(has_op(&insts, OP_TRACE_RAY_KHR));
                assert!(has_op(&insts, OP_IMAGE_WRITE));
            }
            "AnyHit" => {
                assert!(has_op(&insts, OP_IGNORE_INTERSECTION_KHR));
                assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
            }
            "ClosestHit" => {
                assert!(has_op(&insts, OP_TRACE_RAY_KHR));
                assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
            }
            _ => {}
        }
    }
}

#[test]
fn entry835_cs66_bitonic_sort_u64_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_bitonic_sort_u64.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_INT64));
    assert!(has_var_storage_class(&insts, STORAGE_CLASS_WORKGROUP));
    assert!(has_op(&insts, OP_CONTROL_BARRIER));
}

#[test]
fn entry835_cs66_spvopt_algebra_dce_cse_cfg_stress() {
    // 1. Verify the -Od DXC fixture lowers cleanly (DXIL pipeline runs spv_opt internally),
    //    passes internal + external spirv-val, and reaches a fixed point (idempotent on re-run).
    let (pre, opt) = lower_opt_validate_deterministic("cs_6_6_spvopt_algebra_dce_cse_cfg.dxil");
    let insts_opt = decode_spv_insts(&opt);
    assert!(has_entry_model(&insts_opt, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(
        pre, opt,
        "second spv_opt pass on already-optimized DXIL output must be fixed-point idempotent"
    );

    // 2. Deep direct spv_opt stress test: build a valid unoptimized SPIR-V 1.5 compute shader
    //    containing Function-var mem2reg opportunities, algebraic identities (x + 0, x * 1, x ^ x),
    //    duplicate CSE/GVN expressions, dead instructions, and a trivial constant-condition branch.
    //    Verify spv_opt shrinks it, records real optimization stats, is deterministic + idempotent,
    //    and passes BOTH internal validate_spirv and external Khronos spirv-val.
    let mut raw: Vec<u32> = vec![
        SPIRV_MAGIC,
        0x0001_0500, // SPIR-V 1.5
        0,           // generator
        45,          // bound
        0,           // schema
    ];
    let mut emit = |op: u16, ops: &[u32]| {
        raw.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        raw.extend_from_slice(ops);
    };
    // Capabilities & memory model
    emit(OP_CAPABILITY, &[1]); // Shader
    emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450
                       // Entry point: GLCompute %10 "main" with interface %7 (SPIR-V 1.4+)
    emit(
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, 10, 0x6E69_616D, 0, 7],
    );
    emit(OP_EXECUTION_MODE, &[10, 17, 1, 1, 1]); // LocalSize 1 1 1

    // Decorations: SSBO struct %5 with Block, member 0 Offset 0; runtime array %4 ArrayStride 4;
    // var %7 DescriptorSet 0, Binding 0
    emit(OP_DECORATE, &[4, 6, 4]); // ArrayStride 4
    emit(OP_DECORATE, &[5, 2]); // Block
    emit(OP_MEMBER_DECORATE, &[5, 0, 35, 0]); // Offset 0
    emit(OP_DECORATE, &[7, 34, 0]); // DescriptorSet 0
    emit(OP_DECORATE, &[7, 33, 0]); // Binding 0

    // Types & constants
    emit(19, &[1]); // %1 = OpTypeVoid
    emit(33, &[2, 1]); // %2 = OpTypeFunction %1
    emit(21, &[3, 32, 0]); // %3 = OpTypeInt 32 0 (u32)
    emit(OP_TYPE_RUNTIME_ARRAY, &[4, 3]); // %4 = OpTypeRuntimeArray %3
    emit(30, &[5, 4]); // %5 = OpTypeStruct %4
    emit(32, &[6, 12, 5]); // %6 = OpTypePointer StorageBuffer %5
    emit(OP_VARIABLE, &[6, 7, 12]); // %7 = OpVariable %6 StorageBuffer
    emit(32, &[8, 12, 3]); // %8 = OpTypePointer StorageBuffer %3
    emit(32, &[9, 7, 3]); // %9 = OpTypePointer Function %3
    emit(43, &[3, 11, 0]); // %11 = u32(0)
    emit(43, &[3, 12, 1]); // %12 = u32(1)
    emit(43, &[3, 13, 7]); // %13 = u32(7)
    emit(20, &[14]); // %14 = OpTypeBool
    emit(41, &[14, 15]); // %15 = OpConstantTrue

    // Function %10
    emit(54, &[1, 10, 0, 2]); // OpFunction
    emit(248, &[16]); // %16 = OpLabel
    emit(OP_VARIABLE, &[9, 17, 7]); // %17 = local Function u32 var (mem2reg target)
    emit(65, &[8, 18, 7, 11, 11]); // %18 = AccessChain &buf[0]
    emit(61, &[3, 19, 18]); // %19 = Load buf[0]

    // Algebraic identities: (%19 + 0), (* 1), (%19 ^ %19)
    emit(128, &[3, 20, 19, 11]); // %20 = IAdd %19, 0  (peephole -> %19)
    emit(132, &[3, 21, 20, 12]); // %21 = IMul %20, 1  (peephole -> %19)
    emit(198, &[3, 22, 19, 19]); // %22 = BitwiseXor %19, %19 (peephole -> 0)

    // Duplicate CSE/GVN expressions
    emit(128, &[3, 23, 21, 13]); // %23 = IAdd %21, 7
    emit(128, &[3, 24, 21, 13]); // %24 = IAdd %21, 7 (GVN/CSE -> %23)
    emit(128, &[3, 25, 23, 24]); // %25 = IAdd %23, %24

    // Local var store + load forwarding (mem2reg)
    emit(62, &[17, 25]); // Store %17, %25
    emit(61, &[3, 26, 17]); // %26 = Load %17

    // Dead code (DCE target)
    emit(132, &[3, 27, 26, 13]); // %27 = IMul %26, 7 (unused)
    emit(128, &[3, 28, 27, 12]); // %28 = IAdd %27, 1 (unused)

    // Constant-condition branch (CFG simplify target)
    emit(247, &[31, 0]); // OpSelectionMerge %31 None
    emit(250, &[15, 29, 30]); // OpBranchConditional true %29 %30
    emit(248, &[29]); // %29 = OpLabel
    emit(128, &[3, 32, 26, 22]); // %32 = IAdd %26, %22
    emit(62, &[18, 32]); // Store buf[0], %32
    emit(249, &[31]); // OpBranch %31
    emit(248, &[30]); // %30 = OpLabel (dead arm)
    emit(62, &[18, 13]); // Store buf[0], 7
    emit(249, &[31]); // OpBranch %31
    emit(248, &[31]); // %31 = OpLabel
    emit(253, &[]); // OpReturn
    emit(56, &[]); // OpFunctionEnd

    validate_spirv(&raw).expect("raw spv_opt stress module must be internally valid");
    run_external_spirv_val("spvopt_stress_raw", "pre", &raw);

    let (opt1, stats1) =
        optimize_spirv_with_stats(raw.clone()).expect("spv_opt on raw stress module #1");
    let (opt2, _) =
        optimize_spirv_with_stats(raw.clone()).expect("spv_opt on raw stress module #2");
    assert_eq!(
        opt1, opt2,
        "spv_opt on raw stress module must be deterministic"
    );
    validate_spirv(&opt1).expect("optimized spv_opt stress module must be internally valid");
    run_external_spirv_val("spvopt_stress_raw", "opt", &opt1);

    eprintln!(
        "[entry835] spvopt_stress_raw: pre={}w -> opt={}w ({:?})",
        raw.len(),
        opt1.len(),
        stats1
    );
    assert!(
        stats1.insts_after < stats1.insts_before && opt1.len() < raw.len(),
        "expected spv_opt to shrink raw stress module: {stats1:?}"
    );
    let total_opts = stats1.peephole_folds
        + stats1.strength_reductions
        + stats1.gvn_cse_eliminated
        + stats1.local_loads_forwarded
        + stats1.dce_eliminated;
    assert!(
        total_opts >= 4,
        "expected multiple optimization passes to fire on raw stress module: {stats1:?}"
    );
}

#[test]
fn entry835_rdna2_isa_roundtrip_and_fuzz_audit() {
    let mut enc = Rdna2Encoder::new();
    enc.s_mov_b32(0, Rdna2Operand::InlineInt(1));
    enc.s_mov_b64(126, Rdna2Operand::InlineInt(-1));
    enc.s_wqm_b64(Rdna2Operand::ExecLo, Rdna2Operand::ExecLo);
    enc.s_add_u32(
        2,
        Rdna2Operand::Sgpr(0),
        Rdna2Operand::Literal32(0x1234_5678),
    );
    enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(2), Rdna2Operand::InlineInt(64));
    let br_idx = enc.s_cbranch_scc0(0);
    enc.s_bcnt1_i32_b64(3, Rdna2Operand::ExecLo);
    enc.v_add_f32_dpp(0, 1, 2, 0x130, 0xF, 0xF, true);
    let target = enc.current_word_offset();
    enc.patch_sopp_branch(br_idx, target);
    let words = enc.finish();

    let decoded_a = Rdna2Decoder::decode(&words).expect("decode RDNA2 sequence #1");
    let decoded_b = Rdna2Decoder::decode(&words).expect("decode RDNA2 sequence #2");
    assert_eq!(decoded_a, decoded_b, "RDNA2 decode must be deterministic");
    assert_eq!(decoded_a.len(), 8);

    // Deterministic malformed/random RDNA2 word stream audit (zero panics)
    let mut rng = XorShift64(0x8350_AD4A_2026_15A0u64);
    for case in 0..256usize {
        let len = 1 + (rng.next() as usize % 16);
        let mut stream = Vec::with_capacity(len);
        for _ in 0..len {
            stream.push(rng.next() as u32);
        }
        if case % 4 == 0 && !words.is_empty() {
            let mut mutated = words.clone();
            let pos = (rng.next() as usize) % mutated.len();
            mutated[pos] ^= 1u32 << (rng.next() % 32);
            let _ = Rdna2Decoder::decode(&mutated);
        } else {
            let _ = Rdna2Decoder::decode(&stream);
        }
    }
}

#[test]
fn entry835_cache_roundtrip_determinism() {
    let cache_dir =
        std::env::temp_dir().join(format!("al_shader_entry835_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("create local shader cache");

    let fixtures = [
        "cs_6_6_dual_quat_skinning.dxil",
        "ps_6_6_deferred_pbr_gbuffer.dxil",
        "cs_6_6_tiled_light_decal_cull.dxil",
        "cs_6_6_volumetric_froxel_fog.dxil",
        "ps_6_6_ssr_hiz_raymarch.dxil",
        "as_6_6_meshlet_cull.dxil",
        "ms_6_6_meshlet_cull.dxil",
        "cs_6_6_bitonic_sort_u64.dxil",
        "cs_6_6_spvopt_algebra_dce_cse_cfg.dxil",
    ];

    for name in fixtures {
        let bytes = load_fixture(name);
        let key_w32 = ShaderCacheBytesKeyInput {
            source_tag: name,
            source_bytes: &bytes,
            wave_target: WaveTarget::Wave32,
            compiler_version: "entry835-audit",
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
fn entry835_fuzz_1000_dxil_spv_opt_validator() {
    let standalone_fixtures = [
        "cs_6_6_dual_quat_skinning.dxil",
        "ps_6_6_deferred_pbr_gbuffer.dxil",
        "cs_6_6_tiled_light_decal_cull.dxil",
        "cs_6_6_volumetric_froxel_fog.dxil",
        "ps_6_6_ssr_hiz_raymarch.dxil",
        "as_6_6_meshlet_cull.dxil",
        "ms_6_6_meshlet_cull.dxil",
        "cs_6_6_bitonic_sort_u64.dxil",
        "cs_6_6_spvopt_algebra_dce_cse_cfg.dxil",
    ];
    let lib_fixture = "lib_6_6_dxr_pathtracer.dxil";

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
    for export_name in ["RayGen", "AnyHit", "ClosestHit", "Miss", "ShadowMiss"] {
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

    let mut rng = XorShift64(0xE835_2026_BEEF_CAFEu64);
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
                lower_dxbc_to_spirv(&container, "fuzz835", WaveTarget::Wave32, None)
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
