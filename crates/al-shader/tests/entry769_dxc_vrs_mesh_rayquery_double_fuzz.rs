use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;
const OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR: u16 = 6032;
const OP_TYPE_FLOAT: u16 = 22;

// SPIR-V capabilities
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_FLOAT64: u32 = 10;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_FRAGMENT_SHADING_RATE_KHR: u32 = 4422;

// SPIR-V decorations & built-ins
const DECO_BUILTIN: u32 = 11;
const DECO_NON_UNIFORM: u32 = 5300;
const DECO_PER_PRIMITIVE_EXT: u32 = 5271;

const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;
const BUILTIN_PRIMITIVE_SHADING_RATE_KHR: u32 = 4432;
const BUILTIN_SHADING_RATE_KHR: u32 = 4444;

// SPIR-V execution modes
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;

const ALL_FIXTURES: &[(&str, ShaderStage, &[u8])] = &[
    (
        "vs_6_6_multiview_clip_cull",
        ShaderStage::Vertex,
        include_bytes!("fixtures/entry769/vs_6_6_multiview_clip_cull.dxil"),
    ),
    (
        "ps_6_6_msaa_cov_depth_stencil",
        ShaderStage::Fragment,
        include_bytes!("fixtures/entry769/ps_6_6_msaa_cov_depth_stencil.dxil"),
    ),
    (
        "ps_6_6_unbounded_checkaccess",
        ShaderStage::Fragment,
        include_bytes!("fixtures/entry769/ps_6_6_unbounded_checkaccess.dxil"),
    ),
    (
        "as_6_6_payload_array",
        ShaderStage::Amplification,
        include_bytes!("fixtures/entry769/as_6_6_payload_array.dxil"),
    ),
    (
        "ms_6_6_vrs_cull_prim",
        ShaderStage::Mesh,
        include_bytes!("fixtures/entry769/ms_6_6_vrs_cull_prim.dxil"),
    ),
    (
        "cs_6_6_rayquery_aabb",
        ShaderStage::Compute,
        include_bytes!("fixtures/entry769/cs_6_6_rayquery_aabb.dxil"),
    ),
    (
        "ps_6_6_rayquery_aabb",
        ShaderStage::Fragment,
        include_bytes!("fixtures/entry769/ps_6_6_rayquery_aabb.dxil"),
    ),
    (
        "cs_6_6_double_wave_product",
        ShaderStage::Compute,
        include_bytes!("fixtures/entry769/cs_6_6_double_wave_product.dxil"),
    ),
    (
        "ps_6_7_vrs_checkaccess",
        ShaderStage::Fragment,
        include_bytes!("fixtures/entry769/ps_6_7_vrs_checkaccess.dxil"),
    ),
];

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

fn has_deco(insts: &[(u16, Vec<u32>)], deco: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(deco))
}

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE && ops.get(1) == Some(&DECO_BUILTIN) && ops.get(2) == Some(&builtin))
            || (*op == OP_MEMBER_DECORATE
                && ops.get(2) == Some(&DECO_BUILTIN)
                && ops.get(3) == Some(&builtin))
    })
}

fn has_exec_mode(insts: &[(u16, Vec<u32>)], mode: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops.get(1).copied() == Some(mode))
}

fn has_extension(insts: &[(u16, Vec<u32>)], expected: &str) -> bool {
    insts.iter().any(|(op, ops)| {
        if *op != OP_EXTENSION {
            return false;
        }
        let mut bytes = Vec::with_capacity(ops.len() * 4);
        for &w in ops {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        std::str::from_utf8(&bytes[..nul]).ok() == Some(expected)
    })
}

fn has_float_width(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(width))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry769_val");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let spv_path = tmp_dir.join(format!("{name}_{tag}.spv"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp spv");

    for env in ["vulkan1.3", "spv1.6"] {
        let out = Command::new(&val_bin)
            .arg("--target-env")
            .arg(env)
            .arg(&spv_path)
            .output()
            .unwrap_or_else(|e| panic!("{name} ({tag}): failed to spawn spirv-val: {e}"));
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            panic!(
                "{name} ({tag}): spirv-val --target-env {env} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}\n(dumped at {})",
                spv_path.display()
            );
        }
    }
}

fn lower_and_audit(name: &str, bytes: &[u8], expected_stage: ShaderStage) -> (Vec<u32>, Vec<u32>) {
    let parsed = parse_dxbc_container(bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
    let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
    assert_eq!(lowered.stage, expected_stage, "{name}: stage mismatch");
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: raw validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "raw", &lowered.spirv.words);

    let (opt_words, stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
    assert!(
        stats.insts_before > 0,
        "{name}: spv_opt failed to parse module (silently skipped)"
    );
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{name}: post-opt validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "opt", &opt_words);
    (lowered.spirv.words, opt_words)
}

#[test]
fn real_dxc_vs66_multiview_clip_cull_audit() {
    let bytes = include_bytes!("fixtures/entry769/vs_6_6_multiview_clip_cull.dxil");
    let (raw, opt) = lower_and_audit("vs_6_6_multiview_clip_cull", bytes, ShaderStage::Vertex);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_CLIP_DISTANCE),
            "{tag}: expected ClipDistance capability"
        );
        assert!(
            has_cap(&insts, CAP_CULL_DISTANCE),
            "{tag}: expected CullDistance capability"
        );
        assert!(
            has_cap(&insts, CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT)
                || has_cap(&insts, CAP_SHADER_LAYER),
            "{tag}: expected viewport/layer capability"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CLIP_DISTANCE),
            "{tag}: expected ClipDistance builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_DISTANCE),
            "{tag}: expected CullDistance builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_VIEWPORT_INDEX),
            "{tag}: expected ViewportIndex builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_LAYER),
            "{tag}: expected Layer builtin"
        );
    }
}

#[test]
fn real_dxc_ps66_msaa_cov_depth_stencil_audit() {
    let bytes = include_bytes!("fixtures/entry769/ps_6_6_msaa_cov_depth_stencil.dxil");
    let (raw, opt) = lower_and_audit(
        "ps_6_6_msaa_cov_depth_stencil",
        bytes,
        ShaderStage::Fragment,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: expected SampleRateShading capability"
        );
        assert!(
            has_cap(&insts, CAP_STENCIL_EXPORT_EXT),
            "{tag}: expected StencilExportEXT capability"
        );
        assert!(
            has_cap(&insts, CAP_CLIP_DISTANCE),
            "{tag}: expected ClipDistance capability for PS SV_ClipDistance input"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CLIP_DISTANCE),
            "{tag}: expected ClipDistance builtin for PS SV_ClipDistance input"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SAMPLE_ID),
            "{tag}: expected SampleId builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SAMPLE_MASK),
            "{tag}: expected SampleMask builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FRAG_DEPTH),
            "{tag}: expected FragDepth builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FRAG_STENCIL_REF_EXT),
            "{tag}: expected FragStencilRefEXT builtin"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_DEPTH_LESS),
            "{tag}: expected DepthLess execution mode for SV_DepthLessEqual"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_STENCIL_REF_REPLACING_EXT),
            "{tag}: expected StencilRefReplacingEXT execution mode"
        );
    }
}

#[test]
fn real_dxc_ps66_unbounded_checkaccess_audit() {
    let bytes = include_bytes!("fixtures/entry769/ps_6_6_unbounded_checkaccess.dxil");
    let (raw, opt) = lower_and_audit("ps_6_6_unbounded_checkaccess", bytes, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: expected RuntimeDescriptorArray capability"
        );
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: expected SparseResidency capability"
        );
        assert!(
            has_deco(&insts, DECO_NON_UNIFORM),
            "{tag}: expected NonUniform decoration"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD)
                || has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: expected sparse implicit sample"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD)
                || has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: expected sparse explicit sample"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_FETCH),
            "{tag}: expected OpImageSparseFetch for Load with residency status"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_GATHER) || has_op(&insts, OP_IMAGE_GATHER),
            "{tag}: expected sparse gather"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: expected OpImageSparseTexelsResident for CheckAccessFullyMapped"
        );
    }
}

#[test]
fn real_dxc_as66_payload_array_audit() {
    let bytes = include_bytes!("fixtures/entry769/as_6_6_payload_array.dxil");
    let (raw, opt) = lower_and_audit("as_6_6_payload_array", bytes, ShaderStage::Amplification);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: expected MeshShadingEXT capability"
        );
        assert!(
            has_extension(&insts, "SPV_EXT_mesh_shader"),
            "{tag}: expected SPV_EXT_mesh_shader extension"
        );
        assert!(
            has_op(&insts, OP_EMIT_MESH_TASKS_EXT),
            "{tag}: expected OpEmitMeshTasksEXT for DispatchMesh"
        );
    }
}

#[test]
fn real_dxc_ms66_vrs_cull_prim_audit() {
    let bytes = include_bytes!("fixtures/entry769/ms_6_6_vrs_cull_prim.dxil");
    let (raw, opt) = lower_and_audit("ms_6_6_vrs_cull_prim", bytes, ShaderStage::Mesh);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: expected MeshShadingEXT capability"
        );
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADING_RATE_KHR),
            "{tag}: expected FragmentShadingRateKHR capability"
        );
        assert!(
            has_op(&insts, OP_SET_MESH_OUTPUTS_EXT),
            "{tag}: expected OpSetMeshOutputsEXT"
        );
        assert!(
            has_deco(&insts, DECO_PER_PRIMITIVE_EXT),
            "{tag}: expected PerPrimitiveEXT decoration"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_PRIMITIVE_EXT),
            "{tag}: expected CullPrimitiveEXT builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_SHADING_RATE_KHR),
            "{tag}: expected PrimitiveShadingRateKHR builtin"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_ID),
            "{tag}: expected PrimitiveId builtin"
        );
    }
}

#[test]
fn real_dxc_cs66_rayquery_aabb_audit() {
    let bytes = include_bytes!("fixtures/entry769/cs_6_6_rayquery_aabb.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_rayquery_aabb", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_RAY_QUERY_KHR),
            "{tag}: expected RayQueryKHR capability"
        );
        assert!(
            has_extension(&insts, "SPV_KHR_ray_query"),
            "{tag}: expected SPV_KHR_ray_query extension"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: expected OpRayQueryInitializeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: expected OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR),
            "{tag}: expected OpRayQueryGenerateIntersectionKHR for CommitProceduralPrimitiveHit"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR),
            "{tag}: expected OpRayQueryConfirmIntersectionKHR for CommitNonOpaqueTriangleHit"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR),
            "{tag}: expected OpRayQueryGetIntersectionObjectToWorldKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR),
            "{tag}: expected OpRayQueryGetIntersectionWorldToObjectKHR"
        );
    }
}

#[test]
fn real_dxc_ps66_rayquery_aabb_audit() {
    let bytes = include_bytes!("fixtures/entry769/ps_6_6_rayquery_aabb.dxil");
    let (raw, opt) = lower_and_audit("ps_6_6_rayquery_aabb", bytes, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_RAY_QUERY_KHR),
            "{tag}: expected RayQueryKHR capability"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: expected OpRayQueryInitializeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: expected OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR),
            "{tag}: expected OpRayQueryGenerateIntersectionKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR),
            "{tag}: expected OpRayQueryGetIntersectionObjectToWorldKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR),
            "{tag}: expected OpRayQueryGetIntersectionWorldToObjectKHR"
        );
    }
}

#[test]
fn real_dxc_cs66_double_wave_product_audit() {
    let bytes = include_bytes!("fixtures/entry769/cs_6_6_double_wave_product.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_double_wave_product", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_FLOAT64),
            "{tag}: expected Float64 capability"
        );
        assert!(
            has_float_width(&insts, 64),
            "{tag}: expected OpTypeFloat 64"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM)
                && has_cap(&insts, CAP_GROUP_NON_UNIFORM_VOTE)
                && has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: expected GroupNonUniform + Vote + Arithmetic capabilities"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MUL),
            "{tag}: expected OpGroupNonUniformFMul for float WaveActiveProduct/WavePrefixProduct"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_MUL),
            "{tag}: expected OpGroupNonUniformIMul for uint WaveActiveProduct/WavePrefixProduct"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_ALL_EQUAL),
            "{tag}: expected OpGroupNonUniformAllEqual for WaveActiveAllEqual"
        );
    }
}

#[test]
fn real_dxc_ps67_vrs_checkaccess_audit() {
    let bytes = include_bytes!("fixtures/entry769/ps_6_7_vrs_checkaccess.dxil");
    let (raw, opt) = lower_and_audit("ps_6_7_vrs_checkaccess", bytes, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADING_RATE_KHR),
            "{tag}: expected FragmentShadingRateKHR capability"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SHADING_RATE_KHR),
            "{tag}: expected ShadingRateKHR builtin for SV_ShadingRate PS input"
        );
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: expected SparseResidency capability"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD)
                || has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: expected SampleCmpLevel lowering"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_DREF_GATHER) || has_op(&insts, OP_IMAGE_DREF_GATHER),
            "{tag}: expected GatherCmp lowering"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: expected OpImageSparseTexelsResident"
        );
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

fn find_dxil_chunk_range(buf: &[u8]) -> Option<(usize, usize)> {
    if buf.len() < 32 || &buf[0..4] != b"DXBC" {
        return None;
    }
    let chunk_count = u32::from_le_bytes(buf[28..32].try_into().ok()?) as usize;
    let table_end = 32usize.checked_add(chunk_count.checked_mul(4)?)?;
    if table_end > buf.len() {
        return None;
    }
    for i in 0..chunk_count {
        let off = u32::from_le_bytes(buf[32 + i * 4..36 + i * 4].try_into().ok()?) as usize;
        if off + 8 <= buf.len() && &buf[off..off + 4] == b"DXIL" {
            let size = u32::from_le_bytes(buf[off + 4..off + 8].try_into().ok()?) as usize;
            let start = off + 8;
            let end = start.saturating_add(size).min(buf.len());
            return Some((start, end));
        }
    }
    None
}

#[test]
fn real_dxil_1000_case_mutation_fuzz_no_panics() {
    let mut rng = XorShift64(0xE769_A15E_D00B_F022);
    let mut parsed_ok = 0usize;
    let mut lowered_ok = 0usize;
    let mut opt_ok = 0usize;

    for case in 0..1000usize {
        let (name, _stage, seed) = ALL_FIXTURES[case % ALL_FIXTURES.len()];
        let mut mutated = seed.to_vec();
        let dxil_range = find_dxil_chunk_range(&mutated);

        match case % 10 {
            0 => {
                // Single-bit flip inside DXIL bitcode payload.
                if let Some((start, end)) = dxil_range {
                    if end > start + 24 {
                        let pos = start + 24 + rng.next_usize(end - start - 24);
                        let bit = 1u8 << (rng.next_usize(8) as u8);
                        mutated[pos] ^= bit;
                    }
                }
            }
            1 => {
                // Multi-bit flips (2..=8) spread across bitcode stream (metadata/type/CFG tables).
                if let Some((start, end)) = dxil_range {
                    if end > start {
                        let flips = 2 + rng.next_usize(7);
                        for _ in 0..flips {
                            let pos = start + rng.next_usize(end - start);
                            mutated[pos] ^= (rng.next_u64() & 0xFF) as u8;
                        }
                    }
                }
            }
            2 => {
                // Truncate stream at arbitrary byte boundary (including header, chunk table, mid-bitcode).
                let new_len = match case % 5 {
                    0 => rng.next_usize(36),
                    1 => 32 + rng.next_usize(mutated.len().saturating_sub(32).max(1)),
                    _ => {
                        if let Some((start, end)) = dxil_range {
                            let span = end.saturating_sub(start).max(1);
                            start + rng.next_usize(span)
                        } else {
                            rng.next_usize(mutated.len())
                        }
                    }
                };
                mutated.truncate(new_len.min(mutated.len()));
            }
            3 => {
                // Corrupt DXIL program header fields (version, size, bitcode offset/size).
                if let Some((start, end)) = dxil_range {
                    if end >= start + 24 {
                        let field = start + (rng.next_usize(6) * 4);
                        let val = (rng.next_u64() as u32).to_le_bytes();
                        mutated[field..field + 4].copy_from_slice(&val);
                    }
                }
            }
            4 => {
                // Corrupt DXBC container header / chunk table offsets / chunk sizes.
                let pos = rng.next_usize(mutated.len().min(96));
                let len = (1 + rng.next_usize(4)).min(mutated.len() - pos);
                for b in &mut mutated[pos..pos + len] {
                    *b ^= (rng.next_u64() & 0xFF) as u8;
                }
            }
            5 => {
                // Zero-fill a slice inside the DXIL bitcode body (breaks abbrev/CFG/type blocks).
                if let Some((start, end)) = dxil_range {
                    if end > start + 28 {
                        let off = start + 24 + rng.next_usize(end - start - 28);
                        let zlen = (4 + rng.next_usize(64)).min(end - off);
                        mutated[off..off + zlen].fill(0);
                    }
                }
            }
            6 => {
                // 0xFF-fill a slice inside the DXIL bitcode body (triggers max VBR / huge IDs).
                if let Some((start, end)) = dxil_range {
                    if end > start + 28 {
                        let off = start + 24 + rng.next_usize(end - start - 28);
                        let flen = (2 + rng.next_usize(32)).min(end - off);
                        mutated[off..off + flen].fill(0xFF);
                    }
                }
            }
            7 => {
                // Duplicate/splice one slice of the bitcode over another (corrupts metadata/function blocks).
                if let Some((start, end)) = dxil_range {
                    if end > start + 64 {
                        let span = end - start - 24;
                        let src = start + 24 + rng.next_usize(span / 2);
                        let dst = start + 24 + rng.next_usize(span / 2);
                        let clen = (8 + rng.next_usize(48)).min(end - src).min(end - dst);
                        let copy = mutated[src..src + clen].to_vec();
                        mutated[dst..dst + clen].copy_from_slice(&copy);
                    }
                }
            }
            8 => {
                // Corrupt signature / PSV0 / non-DXIL chunks while keeping DXIL intact.
                if let Some((dxil_start, _)) = dxil_range {
                    if dxil_start > 48 {
                        let pos = 32 + rng.next_usize(dxil_start - 32);
                        mutated[pos] ^= (rng.next_u64() & 0xFF) as u8;
                    }
                }
            }
            _ => {
                // Append garbage or mutate random bytes across the entire container.
                let flips = 1 + rng.next_usize(12);
                for _ in 0..flips {
                    let pos = rng.next_usize(mutated.len());
                    mutated[pos] ^= (rng.next_u64() & 0xFF) as u8;
                }
                let extra = rng.next_usize(32);
                for _ in 0..extra {
                    mutated.push((rng.next_u64() & 0xFF) as u8);
                }
            }
        }

        if let Ok(parsed) = parse_dxbc_container(&mutated) {
            parsed_ok += 1;
            let label = format!("{name}_fuzz_{case}");
            if let Ok(lowered) = lower_dxbc_to_spirv(&parsed, &label, WaveTarget::Wave32, None) {
                lowered_ok += 1;
                let _ = validate_spirv(&lowered.spirv.words);
                if let Ok((opt_words, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                    opt_ok += 1;
                    let _ = validate_spirv(&opt_words);
                }
            }
        }
    }

    eprintln!(
        "entry769 DXIL mutation fuzz: 1000 cases complete (parsed_ok={parsed_ok}, lowered_ok={lowered_ok}, opt_ok={opt_ok}, 0 panics)"
    );
    assert!(
        parsed_ok > 50,
        "expected mutated fixtures to reach parser/translator ({parsed_ok})"
    );
}
