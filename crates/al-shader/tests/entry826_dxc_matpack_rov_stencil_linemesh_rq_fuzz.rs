//! Entry #826 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 fixtures covering AAA shader patterns:
//!    - `cs_6_6_matpack_cbuffer`: `row_major` vs `column_major` non-square matrices
//!      (`float3x4`, `float4x3`, `float2x3`, `float3x2`) inside `cbuffer` with `packoffset`
//!      and `ConstantBuffer<T>` with dynamic struct-array indexing.
//!    - `vs_6_6_viewid_multiview`: `SV_ViewID`, `SV_RenderTargetArrayIndex`,
//!      `SV_ViewportArrayIndex`, and `ConstantBuffer<T>` non-square matrix indexing by view ID.
//!    - `ps_6_6_stencil_depth_viewid`: `SV_ViewID`, `SV_RenderTargetArrayIndex`,
//!      `SV_ViewportArrayIndex`, `SV_Depth`, and `SV_StencilRef` (`SPV_EXT_shader_stencil_export`).
//!    - `ps_6_6_rov_oit_linked_list`: `RasterizerOrderedTexture2D`,
//!      `RasterizerOrderedStructuredBuffer`, and `RasterizerOrderedByteAddressBuffer`
//!      implementing an OIT linked-list append with atomics.
//!    - `cs_6_6_wave_int_reduce`: integer wave reductions (`WaveActiveBitAnd`/`Or`/`Xor`,
//!      `WaveActiveMin`/`Max` on `int32`/`uint32`/`int16`/`uint16`), `WavePrefixSum`, and
//!      `WaveReadLaneAt` with dynamic lane index.
//!    - `ps_6_7_cubearray_gather`: SM6.7 `TextureCube` & `TextureCubeArray` `GatherRed`/
//!      `Green`/`Blue`/`Alpha`, `SampleLevel`, `SampleCmpLevel`, `SampleGrad`, and
//!      `GetDimensions`.
//!    - `as_6_6_line_dispatch` + `ms_6_6_line_topology`: Amplification -> Line-topology Mesh
//!      Shader (`[outputtopology("line")]`, `uint2` primitive indices, dynamic `DispatchMesh`).
//!    - `cs_6_6_rayquery_proc_nonopaque` + `ps_6_6_rayquery_proc_nonopaque`: `RayQuery` with
//!      procedural AABB `CommitProceduralPrimitiveHit`, non-opaque triangle
//!      `CommitNonOpaqueTriangleHit`, `CandidateTriangleBarycentrics`, and
//!      `CommittedObjectToWorld3x4`.
//! 2. Bit-identical deterministic emission across repeated compilations (both pre-opt and post-opt)
//!    and validation with internal `validate_spirv` and external Khronos
//!    `spirv-val --target-env vulkan1.3`.
//! 3. Deterministic 1,000-case fuzzer mutating all 10 DXIL fixtures and lowered SPIR-V modules
//!    through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXTENSION: u16 = 10;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_IADD: u16 = 234;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_IADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_SMIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_UMIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_SMAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_UMAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_BEGIN_INVOCATION_INTERLOCK_EXT: u16 = 5364;
const OP_END_INVOCATION_INTERLOCK_EXT: u16 = 5365;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;

// SPIR-V capabilities
const CAP_INT16: u32 = 22;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_MULTI_VIEW: u32 = 4439;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT: u32 = 5378;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;
const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
const EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT: u32 = 5366;

// Decorations & BuiltIns
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_VIEW_INDEX: u32 = 4440;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;

// Image operands bitmask
const IMG_OP_LOD: u32 = 0x02;
const IMG_OP_GRAD: u32 = 0x04;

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

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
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

fn has_image_sample_operand_flag(insts: &[(u16, Vec<u32>)], target_op: u16, flag: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == target_op && ops.get(4).is_some_and(|&mask| (mask & flag) != 0))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry826_val");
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
        .join("entry826")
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
fn entry826_cs66_matpack_cbuffer_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_matpack_cbuffer.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_op(&insts, OP_ACCESS_CHAIN));
    assert!(has_decoration(&insts, DEC_BLOCK));
    assert!(has_decoration(&insts, DEC_ARRAY_STRIDE));
    assert!(has_decoration(&insts, DEC_OFFSET));
}

#[test]
fn entry826_vs66_viewid_multiview_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("vs_6_6_viewid_multiview.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_VERTEX));
    assert!(has_cap(&insts, CAP_MULTI_VIEW));
    assert!(has_builtin(&insts, BUILTIN_VIEW_INDEX));
    assert!(has_builtin(&insts, BUILTIN_LAYER));
    assert!(has_builtin(&insts, BUILTIN_VIEWPORT_INDEX));
}

#[test]
fn entry826_ps66_stencil_depth_viewid_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("ps_6_6_stencil_depth_viewid.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_MULTI_VIEW));
    assert!(has_cap(&insts, CAP_STENCIL_EXPORT_EXT));
    assert!(has_extension(&insts, "SPV_EXT_shader_stencil_export"));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&insts, EXEC_MODE_STENCIL_REF_REPLACING_EXT));
    assert!(has_builtin(&insts, BUILTIN_VIEW_INDEX));
    assert!(has_builtin(&insts, BUILTIN_LAYER));
    assert!(has_builtin(&insts, BUILTIN_VIEWPORT_INDEX));
    assert!(has_builtin(&insts, BUILTIN_FRAG_DEPTH));
    assert!(has_builtin(&insts, BUILTIN_FRAG_STENCIL_REF_EXT));
}

#[test]
fn entry826_ps66_rov_oit_linked_list_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("ps_6_6_rov_oit_linked_list.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_extension(&insts, "SPV_EXT_fragment_shader_interlock"));
    assert!(has_cap(&insts, CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT));
    assert!(has_exec_mode(&insts, EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT));
    assert!(has_op(&insts, OP_BEGIN_INVOCATION_INTERLOCK_EXT));
    assert!(has_op(&insts, OP_END_INVOCATION_INTERLOCK_EXT));
    assert!(has_op(&insts, OP_ATOMIC_IADD));
    assert!(has_op(&insts, OP_ATOMIC_EXCHANGE));
}

#[test]
fn entry826_cs66_wave_int_reduce_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("cs_6_6_wave_int_reduce.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_INT16));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_AND));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_OR));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_XOR));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_SMIN));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_SMAX));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_UMIN));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_UMAX));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_IADD));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE));
}

#[test]
fn entry826_ps67_cubearray_gather_spirv_val() {
    let (pre, _opt) = lower_opt_validate_deterministic("ps_6_7_cubearray_gather.dxil");
    let insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_SAMPLED_CUBE_ARRAY));
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(has_op(&insts, OP_IMAGE_GATHER));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_IMAGE_QUERY_SIZE_LOD));
    assert!(has_op(&insts, OP_IMAGE_QUERY_LEVELS));
    assert!(has_image_sample_operand_flag(
        &insts,
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        IMG_OP_LOD
    ));
    assert!(has_image_sample_operand_flag(
        &insts,
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        IMG_OP_GRAD
    ));
}

#[test]
fn entry826_as66_ms66_line_topology_spirv_val() {
    let (as_pre, _as_opt) = lower_opt_validate_deterministic("as_6_6_line_dispatch.dxil");
    let as_insts = decode_spv_insts(&as_pre);
    assert!(has_entry_model(&as_insts, EXEC_MODEL_TASK_EXT));
    assert!(has_cap(&as_insts, CAP_MESH_SHADING_EXT));
    assert!(has_extension(&as_insts, "SPV_EXT_mesh_shader"));
    assert!(has_op(&as_insts, OP_EMIT_MESH_TASKS_EXT));

    let (ms_pre, _ms_opt) = lower_opt_validate_deterministic("ms_6_6_line_topology.dxil");
    let ms_insts = decode_spv_insts(&ms_pre);
    assert!(has_entry_model(&ms_insts, EXEC_MODEL_MESH_EXT));
    assert!(has_cap(&ms_insts, CAP_MESH_SHADING_EXT));
    assert!(has_extension(&ms_insts, "SPV_EXT_mesh_shader"));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_LINES_EXT));
    assert!(has_op(&ms_insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_builtin(&ms_insts, BUILTIN_PRIMITIVE_LINE_INDICES_EXT));
}

#[test]
fn entry826_cs66_ps66_rayquery_proc_nonopaque_spirv_val() {
    for (fixture, model) in [
        ("cs_6_6_rayquery_proc_nonopaque.dxil", EXEC_MODEL_GL_COMPUTE),
        ("ps_6_6_rayquery_proc_nonopaque.dxil", EXEC_MODEL_FRAGMENT),
    ] {
        let (pre, _opt) = lower_opt_validate_deterministic(fixture);
        let insts = decode_spv_insts(&pre);
        assert!(has_entry_model(&insts, model), "{fixture}: wrong model");
        assert!(
            has_cap(&insts, CAP_RAY_QUERY_KHR),
            "{fixture}: missing RayQueryKHR"
        );
        assert!(
            has_extension(&insts, "SPV_KHR_ray_query"),
            "{fixture}: missing SPV_KHR_ray_query"
        );
        assert!(has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR));
        assert!(has_op(&insts, OP_RAY_QUERY_PROCEED_KHR));
        assert!(has_op(&insts, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR));
        assert!(has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR));
        assert!(has_op(
            &insts,
            OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
        ));
        assert!(has_op(
            &insts,
            OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR
        ));
    }
}

#[test]
fn entry826_shader_cache_determinism_all_fixtures() {
    let fixtures = [
        "cs_6_6_matpack_cbuffer.dxil",
        "vs_6_6_viewid_multiview.dxil",
        "ps_6_6_stencil_depth_viewid.dxil",
        "ps_6_6_rov_oit_linked_list.dxil",
        "cs_6_6_wave_int_reduce.dxil",
        "ps_6_7_cubearray_gather.dxil",
        "as_6_6_line_dispatch.dxil",
        "ms_6_6_line_topology.dxil",
        "cs_6_6_rayquery_proc_nonopaque.dxil",
        "ps_6_6_rayquery_proc_nonopaque.dxil",
    ];
    let cache_dir = std::env::temp_dir().join("al_shader_entry826_cache_det");
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("create LocalShaderCache");

    for name in fixtures {
        let bytes = load_fixture(name);
        let key_w32 = ShaderCacheBytesKeyInput {
            source_tag: name,
            source_bytes: &bytes,
            wave_target: WaveTarget::Wave32,
            compiler_version: "entry826-audit",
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
fn entry826_fuzz_1000_dxil_spv_opt_validator() {
    let fixtures = [
        "cs_6_6_matpack_cbuffer.dxil",
        "vs_6_6_viewid_multiview.dxil",
        "ps_6_6_stencil_depth_viewid.dxil",
        "ps_6_6_rov_oit_linked_list.dxil",
        "cs_6_6_wave_int_reduce.dxil",
        "ps_6_7_cubearray_gather.dxil",
        "as_6_6_line_dispatch.dxil",
        "ms_6_6_line_topology.dxil",
        "cs_6_6_rayquery_proc_nonopaque.dxil",
        "ps_6_6_rayquery_proc_nonopaque.dxil",
    ];

    let dxil_seeds: Vec<Vec<u8>> = fixtures.iter().map(|n| load_fixture(n)).collect();
    let mut spv_seeds: Vec<Vec<u32>> = Vec::with_capacity(fixtures.len());
    for (idx, seed) in dxil_seeds.iter().enumerate() {
        let container = parse_dxbc_container(seed).expect("parse seed");
        let lowered = lower_dxbc_to_spirv(&container, fixtures[idx], WaveTarget::Wave32, None)
            .expect("lower seed");
        spv_seeds.push(lowered.spirv.words);
    }

    let mut rng = XorShift64(0xE826_2026_D00D_F00Du64);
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

        if let Ok(container) = parse_dxbc_container(&mutated) {
            if extract_dxil_spirv_bindings_and_wg(&container).is_ok() {
                refl_ok += 1;
            }
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, "fuzz826", WaveTarget::Wave32, None)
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
