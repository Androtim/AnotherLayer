//! Entry #860 integration tests:
//! 1. 12 real Microsoft DXC SM6.6 AAA shader fixtures covering gaps not yet in 839/841/846/852:
//!    - `as_6_6_mesh_cull_vrs_layered`, `ms_6_6_mesh_cull_vrs_layered`, and
//!      `ps_6_6_mesh_cull_vrs_layered`: Full AS -> MS -> PS mesh-shader pipeline with per-primitive
//!      `SV_CullPrimitive`, `SV_ShadingRate`, `SV_RenderTargetArrayIndex`, and
//!      `SV_ViewportArrayIndex`.
//!    - `ps_6_6_tex2dmsarray_load_calc_lod`: `Texture2DMSArray<float4>` multi-sample `Load` and
//!      `GetDimensions` alongside `CalculateLevelOfDetail` and `CalculateLevelOfDetailUnclamped`.
//!    - `lib_6_6_dxr11_callable_hitgroup_geom_prim`: DXR 1.1 library with RayGen, ClosestHit,
//!      Miss, and Callable shaders exercising `CallShader`, `GeometryIndex`, `PrimitiveIndex`,
//!      `InstanceIndex`, `InstanceID`, and inline RayQuery
//!      `CandidateInstanceContributionToHitGroupIndex` /
//!      `CommittedInstanceContributionToHitGroupIndex`.
//!    - `cs_6_6_typed_buf_globallycoherent_barriers` and `cs_6_6_typed_buf_wave32_coherent`:
//!      Typed `Buffer<uint4>` / `globallycoherent RWBuffer<float4>`, `AllMemoryBarrierWithGroupSync`,
//!      and `DeviceMemoryBarrier`, plus Wave32 vs Wave64 audit, `LocalShaderCache` key separation,
//!      and RDNA2 Wave64 -> Wave32 IR lowering audit.
//!    - `ps_6_6_dualsrc_depth_le`, `ps_6_6_dualsrc_depth_ge`, and
//!      `ps_6_6_earlydepthstencil_dualsrc`: Dual-source blending (`SV_Target0` + `SV_Target1`) with
//!      `SV_DepthLessEqual`, `SV_DepthGreaterEqual`, and `[earlydepthstencil]` UAV side-effect.
//!    - `vs_6_6_vertex_pull_bab_interp` and `ps_6_6_vertex_pull_interp_qualifiers`: Vertex pulling
//!      via `ByteAddressBuffer` + `SV_VertexID` / `SV_InstanceID` + `nointerpolation`, `centroid`,
//!      `noperspective sample`, and `linear sample` interpolation qualifiers.
//! 2. PSV0/reflection determinism, bit-identical SPIR-V emission, `spv_opt` fixed-point
//!    idempotence, `LocalShaderCache` Wave32/Wave64 key separation, internal `validate_spirv`,
//!    external Khronos `spirv-val --target-env vulkan1.3` on pre-opt and post-opt SPIR-V, and
//!    RDNA2 Wave64/Wave32 subgroup lowering audit.
//! 3. Deterministic 1,000-case fuzzer mutating all 12 DXIL fixtures and all lowered SPIR-V modules
//!    through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, parse_psv0_payload};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, extract_dxil_spirv_bindings_and_wg,
    extract_dxil_wave_size, inspect_dxil_library_entries,
    lower_dxil_container_to_spirv_with_options, DxilLowerOptions,
};
use al_shader::ir::{
    IrBlock, IrInst, IrOp, IrTerminator, IrType, ShaderModule, ShaderStage, StageTag, ValueId,
};
use al_shader::passes::{lower_wave64_to_wave32, structurize_cfg, WaveTarget};
use al_shader::spirv::{emit_spirv, validate_spirv};
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_RAY_QUERY_GET_INTERSECTION_SBT_OFFSET_KHR: u16 = 6021;

// SPIR-V capabilities
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAP_FRAGMENT_SHADING_RATE_KHR: u32 = 4422;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GEN_KHR: u32 = 5313;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_COHERENT: u32 = 23;
const DEC_INDEX: u32 = 32;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;

const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_PRIMITIVE_SHADING_RATE_KHR: u32 = 4432;
const BUILTIN_SHADING_RATE_KHR: u32 = 4444;
const BUILTIN_RAY_GEOMETRY_INDEX_KHR: u32 = 5352;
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

fn has_deco(insts: &[(u16, Vec<u32>)], deco: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE && ops.get(1).copied() == Some(deco))
            || (*op == OP_MEMBER_DECORATE && ops.get(2).copied() == Some(deco))
    })
}

fn has_deco_val(insts: &[(u16, Vec<u32>)], deco: u32, val: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(deco) && ops.get(2).copied() == Some(val)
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

fn find_spirv_val() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SPIRV_VAL_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    #[cfg(windows)]
    {
        let known = r"C:\AnotherLayer-cache\tools\spirv-val.exe";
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
        "al_entry860_{}_{}.spv",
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
        .join("entry860")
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

    let pre = lowered_a.spirv.words;
    assert_eq!(pre.first().copied(), Some(SPIRV_MAGIC));
    validate_spirv(&pre)
        .unwrap_or_else(|e| panic!("internal validate_spirv pre-opt failed for {name}: {e}"));
    run_external_spirv_val(&format!("{name}_{wave:?}_pre"), &pre);

    let (opt1, _stats1) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("spv_opt pass 1 failed for {name}: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("internal validate_spirv post-opt failed for {name}: {e}"));
    run_external_spirv_val(&format!("{name}_{wave:?}_post"), &opt1);

    let (opt2, _stats2) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("spv_opt pass 2 failed for {name}: {e}"));
    assert_eq!(
        opt1, opt2,
        "{name}: spv_opt must reach a bit-identical fixed point"
    );

    (pre, opt1)
}

#[test]
fn entry860_mesh_pipeline_cull_vrs_layered_vp() {
    let (as_pre, as_opt) = lower_and_audit("as_6_6_mesh_cull_vrs_layered.dxil", WaveTarget::Wave64);
    for (tag, words) in [("as_pre", &as_pre), ("as_post", &as_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_TASK_EXT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_op(&insts, OP_EMIT_MESH_TASKS_EXT),
            "{tag}: OpEmitMeshTasksEXT"
        );
    }

    let (ms_pre, ms_opt) = lower_and_audit("ms_6_6_mesh_cull_vrs_layered.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ms_pre", &ms_pre), ("ms_post", &ms_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_MESH_EXT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADING_RATE_KHR),
            "{tag}: FragmentShadingRateKHR"
        );
        assert!(has_cap(&insts, CAP_SHADER_LAYER), "{tag}: ShaderLayer");
        assert!(
            has_cap(&insts, CAP_SHADER_VIEWPORT_INDEX),
            "{tag}: ShaderViewportIndex"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT),
            "{tag}: OutputTrianglesEXT"
        );
        assert!(
            has_op(&insts, OP_SET_MESH_OUTPUTS_EXT),
            "{tag}: OpSetMeshOutputsEXT"
        );
        assert!(
            has_deco(&insts, DEC_PER_PRIMITIVE_EXT),
            "{tag}: PerPrimitiveEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_PRIMITIVE_EXT),
            "{tag}: CullPrimitiveEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_SHADING_RATE_KHR),
            "{tag}: PrimitiveShadingRateKHR"
        );
        assert!(has_builtin(&insts, BUILTIN_LAYER), "{tag}: Layer");
        assert!(
            has_builtin(&insts, BUILTIN_VIEWPORT_INDEX),
            "{tag}: ViewportIndex"
        );
    }

    let (ps_pre, ps_opt) = lower_and_audit("ps_6_6_mesh_cull_vrs_layered.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADING_RATE_KHR),
            "{tag}: FragmentShadingRateKHR"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SHADING_RATE_KHR),
            "{tag}: ShadingRateKHR"
        );
        assert!(has_builtin(&insts, BUILTIN_LAYER), "{tag}: Layer");
        assert!(
            has_builtin(&insts, BUILTIN_VIEWPORT_INDEX),
            "{tag}: ViewportIndex"
        );
    }
}

#[test]
fn entry860_tex2dmsarray_load_and_calculate_lod() {
    let (pre, opt) = lower_and_audit("ps_6_6_tex2dmsarray_load_calc_lod.dxil", WaveTarget::Wave64);
    for (tag, words) in [("pre", &pre), ("post", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_IMAGE_QUERY), "{tag}: ImageQuery");
        assert!(has_op(&insts, OP_IMAGE_QUERY_LOD), "{tag}: OpImageQueryLod");
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SAMPLES),
            "{tag}: OpImageQuerySamples"
        );
    }
}

#[test]
fn entry860_dxr11_callable_hitgroup_geom_prim_library() {
    let bytes = load_fixture("lib_6_6_dxr11_callable_hitgroup_geom_prim.dxil");
    let entries = inspect_dxil_library_entries(&bytes).expect("inspect DXR library");
    let names: BTreeSet<&str> = entries.iter().map(|e| e.export_name.as_str()).collect();
    for expected in ["RayGenMain", "ClosestHitMain", "MissMain", "CallableEval"] {
        assert!(
            names.contains(expected),
            "missing DXR export {expected}; got {names:?}"
        );
    }

    let no_local: BTreeMap<u32, u32> = BTreeMap::new();
    let expected_stages: &[(&str, u32)] = &[
        ("RayGenMain", EXEC_MODEL_RAY_GEN_KHR),
        ("ClosestHitMain", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("MissMain", EXEC_MODEL_MISS_KHR),
        ("CallableEval", EXEC_MODEL_CALLABLE_KHR),
    ];

    for &(export, model) in expected_stages {
        let (compiled_a, _) = compile_dxil_library_entry_to_spirv(
            &bytes,
            export,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR export {export} failed: {e}"));
        let (compiled_b, _) = compile_dxil_library_entry_to_spirv(
            &bytes,
            export,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR export {export} repeat failed: {e}"));
        assert_eq!(
            compiled_a.spirv.words, compiled_b.spirv.words,
            "DXR export {export}: lowered SPIR-V must be deterministic"
        );

        let pre = compiled_a.spirv.words;
        validate_spirv(&pre)
            .unwrap_or_else(|e| panic!("validate_spirv pre-opt failed for {export}: {e}"));
        run_external_spirv_val(&format!("dxr_{export}_pre"), &pre);

        let (opt1, _) = optimize_spirv_with_stats(pre.clone())
            .unwrap_or_else(|e| panic!("spv_opt pass 1 failed for {export}: {e}"));
        validate_spirv(&opt1)
            .unwrap_or_else(|e| panic!("validate_spirv post-opt failed for {export}: {e}"));
        run_external_spirv_val(&format!("dxr_{export}_post"), &opt1);

        let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
            .unwrap_or_else(|e| panic!("spv_opt pass 2 failed for {export}: {e}"));
        assert_eq!(
            opt1, opt2,
            "DXR export {export}: spv_opt must reach a bit-identical fixed point"
        );

        for (tag, words) in [
            (format!("{export}_pre"), &pre),
            (format!("{export}_post"), &opt1),
        ] {
            let insts = decode_spv_insts(words);
            assert!(has_entry_model(&insts, model), "{tag}: entry model {model}");
            assert!(has_cap(&insts, CAP_RAY_TRACING_KHR), "{tag}: RayTracingKHR");
            match export {
                "RayGenMain" => {
                    assert!(has_op(&insts, OP_TRACE_RAY_KHR), "{tag}: OpTraceRayKHR");
                    assert!(
                        has_op(&insts, OP_EXECUTE_CALLABLE_KHR),
                        "{tag}: OpExecuteCallableKHR"
                    );
                }
                "ClosestHitMain" => {
                    assert!(
                        has_op(&insts, OP_EXECUTE_CALLABLE_KHR),
                        "{tag}: OpExecuteCallableKHR"
                    );
                    assert!(
                        has_builtin(&insts, BUILTIN_RAY_GEOMETRY_INDEX_KHR),
                        "{tag}: RayGeometryIndexKHR"
                    );
                    assert!(
                        has_builtin(&insts, BUILTIN_PRIMITIVE_ID),
                        "{tag}: PrimitiveId"
                    );
                    assert!(has_cap(&insts, CAP_RAY_QUERY_KHR), "{tag}: RayQueryKHR");
                    assert!(
                        has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_SBT_OFFSET_KHR),
                        "{tag}: OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR"
                    );
                }
                "MissMain" => {
                    assert!(
                        has_op(&insts, OP_EXECUTE_CALLABLE_KHR),
                        "{tag}: OpExecuteCallableKHR"
                    );
                }
                _ => {}
            }
        }
    }
}

#[test]
fn entry860_typed_buf_globallycoherent_barriers_and_rdna2_audit() {
    let (cs_pre, cs_opt) = lower_and_audit(
        "cs_6_6_typed_buf_globallycoherent_barriers.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("cs_pre", &cs_pre), ("cs_post", &cs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_deco(&insts, DEC_COHERENT), "{tag}: Coherent");
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: OpControlBarrier"
        );
        assert!(has_op(&insts, OP_MEMORY_BARRIER), "{tag}: OpMemoryBarrier");
    }

    let w32_bytes = load_fixture("cs_6_6_typed_buf_wave32_coherent.dxil");
    let w32_container = parse_dxbc_container(&w32_bytes).expect("parse w32");
    assert_eq!(
        extract_dxil_wave_size(&w32_container).expect("wave size w32"),
        Some(32)
    );
    let (_w32_pre, w32_opt) =
        lower_and_audit("cs_6_6_typed_buf_wave32_coherent.dxil", WaveTarget::Wave32);
    let (_w64_pre, w64_opt) =
        lower_and_audit("cs_6_6_typed_buf_wave32_coherent.dxil", WaveTarget::Wave64);
    for (tag, words) in [("w32_opt", &w32_opt), ("w64_opt", &w64_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_deco(&insts, DEC_COHERENT), "{tag}: Coherent");
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: OpControlBarrier"
        );
        assert!(has_op(&insts, OP_MEMORY_BARRIER), "{tag}: OpMemoryBarrier");
    }

    // LocalShaderCache Wave32 vs Wave64 key separation & deterministic round-trip
    let cache_dir = std::env::temp_dir().join(format!("al_entry860_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_typed_buf_wave32_coherent.dxil",
        source_bytes: &w32_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry860-audit",
        device_vendor_id: 0x1002,
        device_id: 0x73DF,
        driver_version: 24_000,
    };
    let key64 = ShaderCacheBytesKeyInput {
        wave_target: WaveTarget::Wave64,
        ..key32.clone()
    };
    assert_ne!(
        LocalShaderCache::compute_bytes_key(&key64).1,
        LocalShaderCache::compute_bytes_key(&key32).1,
        "Wave64 and Wave32 cache keys must differ"
    );
    let miss32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            let report = validate_spirv(&w32_opt)?;
            Ok((w32_opt.len(), w32_opt.clone(), report))
        })
        .expect("cache miss32");
    assert!(!miss32.cache_hit);
    let hit32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            panic!("expected cache hit for Wave32")
        })
        .expect("cache hit32");
    assert!(hit32.cache_hit);
    assert_eq!(hit32.spirv_words, w32_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry860_rdna2_wave_audit",
        ShaderStage::Compute,
        [64, 1, 1],
        Vec::new(),
    );
    rdna_mod.blocks = vec![IrBlock {
        id: al_shader::BlockId(0),
        label: "entry".into(),
        ops: vec![
            IrInst {
                result: Some(ValueId(1)),
                ty: IrType::Bool,
                op: IrOp::ConstBool(true),
                stage_tag: StageTag::Shared,
            },
            IrInst {
                result: Some(ValueId(2)),
                ty: IrType::U64,
                op: IrOp::Wave64Ballot { pred: ValueId(1) },
                stage_tag: StageTag::Shared,
            },
            IrInst {
                result: Some(ValueId(3)),
                ty: IrType::U64,
                op: IrOp::Wave64ExecMask,
                stage_tag: StageTag::Shared,
            },
            IrInst {
                result: Some(ValueId(4)),
                ty: IrType::U32,
                op: IrOp::Wave64BallotBitCount { pred: ValueId(1) },
                stage_tag: StageTag::Shared,
            },
        ],
        terminator: IrTerminator::Return,
    }];
    rdna_mod.next_value_id = 5;
    for target in [WaveTarget::Wave32, WaveTarget::Wave64] {
        let mut m = rdna_mod.clone();
        let report = lower_wave64_to_wave32(&mut m, target).expect("lower_wave64_to_wave32");
        assert!(report.wave64_ops_lowered >= 3);
        assert!(report.subgroup_ops_emitted >= 3);
        structurize_cfg(&mut m).expect("structurize_cfg");
        let spv = emit_spirv(&m).expect("emit_spirv after RDNA2 wave lowering");
        validate_spirv(&spv.words).expect("validate_spirv on RDNA2 wave-lowered module");
        run_external_spirv_val(&format!("rdna2_ir_{target:?}"), &spv.words);
    }
}

#[test]
fn entry860_dualsrc_depth_le_ge_and_earlydepthstencil() {
    let audit_dual_src = |fixture: &str, required_mode: u32, need_frag_depth: bool| {
        let (pre, opt) = lower_and_audit(fixture, WaveTarget::Wave64);
        for (tag, words) in [("mrt_pre", &pre), ("mrt_post", &opt)] {
            let insts = decode_spv_insts(words);
            assert!(
                has_entry_model(&insts, EXEC_MODEL_FRAGMENT),
                "{fixture} {tag}"
            );
            assert!(
                has_exec_mode(&insts, required_mode),
                "{fixture} {tag}: exec mode {required_mode}"
            );
            if need_frag_depth {
                assert!(
                    has_builtin(&insts, BUILTIN_FRAG_DEPTH),
                    "{fixture} {tag}: FragDepth"
                );
            }
        }

        // Also lower with explicit dual-source blending (Location 0 Index 0 + Location 0 Index 1)
        let bytes = load_fixture(fixture);
        let parsed = parse_dxbc_container(&bytes).expect("parse dualsrc container");
        let opts = DxilLowerOptions {
            dual_source_blending: true,
        };
        let ds_a = lower_dxil_container_to_spirv_with_options(
            &parsed,
            fixture,
            WaveTarget::Wave64,
            opts,
            None,
        )
        .unwrap_or_else(|e| panic!("dual-source lowering failed for {fixture}: {e}"));
        let ds_b = lower_dxil_container_to_spirv_with_options(
            &parsed,
            fixture,
            WaveTarget::Wave64,
            opts,
            None,
        )
        .unwrap_or_else(|e| panic!("dual-source lowering repeat failed for {fixture}: {e}"));
        assert_eq!(
            ds_a.spirv.words, ds_b.spirv.words,
            "{fixture}: dual-source lowering must be bit-identical"
        );
        validate_spirv(&ds_a.spirv.words)
            .unwrap_or_else(|e| panic!("validate_spirv(ds pre) failed for {fixture}: {e}"));
        run_external_spirv_val(&format!("{fixture}_ds_pre"), &ds_a.spirv.words);

        let (ds_opt1, _) = optimize_spirv_with_stats(ds_a.spirv.words.clone())
            .unwrap_or_else(|e| panic!("spv_opt(ds pass 1) failed for {fixture}: {e}"));
        validate_spirv(&ds_opt1)
            .unwrap_or_else(|e| panic!("validate_spirv(ds post) failed for {fixture}: {e}"));
        run_external_spirv_val(&format!("{fixture}_ds_post"), &ds_opt1);

        let (ds_opt2, _) = optimize_spirv_with_stats(ds_opt1.clone())
            .unwrap_or_else(|e| panic!("spv_opt(ds pass 2) failed for {fixture}: {e}"));
        assert_eq!(
            ds_opt1, ds_opt2,
            "{fixture}: dual-source spv_opt must reach fixed point"
        );

        for (tag, words) in [("ds_pre", &ds_a.spirv.words), ("ds_post", &ds_opt1)] {
            let insts = decode_spv_insts(words);
            assert!(
                has_exec_mode(&insts, required_mode),
                "{fixture} {tag}: exec mode {required_mode}"
            );
            assert!(
                has_deco_val(&insts, DEC_INDEX, 0),
                "{fixture} {tag}: dual-source SV_Target0 must have Index 0"
            );
            assert!(
                has_deco_val(&insts, DEC_INDEX, 1),
                "{fixture} {tag}: dual-source SV_Target1 must have Index 1"
            );
            if need_frag_depth {
                assert!(
                    has_builtin(&insts, BUILTIN_FRAG_DEPTH),
                    "{fixture} {tag}: FragDepth"
                );
            }
        }
    };

    audit_dual_src("ps_6_6_dualsrc_depth_le.dxil", EXEC_MODE_DEPTH_LESS, true);
    audit_dual_src(
        "ps_6_6_dualsrc_depth_ge.dxil",
        EXEC_MODE_DEPTH_GREATER,
        true,
    );
    audit_dual_src(
        "ps_6_6_earlydepthstencil_dualsrc.dxil",
        EXEC_MODE_EARLY_FRAGMENT_TESTS,
        false,
    );
}

#[test]
fn entry860_vertex_pull_bab_and_interpolation_qualifiers() {
    let (vs_pre, vs_opt) =
        lower_and_audit("vs_6_6_vertex_pull_bab_interp.dxil", WaveTarget::Wave64);
    for (tag, words) in [("vs_pre", &vs_pre), ("vs_post", &vs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_VERTEX), "{tag}");
        assert!(
            has_builtin(&insts, BUILTIN_VERTEX_INDEX),
            "{tag}: VertexIndex"
        );
        assert!(
            has_builtin(&insts, BUILTIN_INSTANCE_INDEX),
            "{tag}: InstanceIndex"
        );
    }

    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_vertex_pull_interp_qualifiers.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: SampleRateShading"
        );
        assert!(has_deco(&insts, DEC_FLAT), "{tag}: Flat");
        assert!(has_deco(&insts, DEC_CENTROID), "{tag}: Centroid");
        assert!(has_deco(&insts, DEC_SAMPLE), "{tag}: Sample");
        assert!(has_deco(&insts, DEC_NO_PERSPECTIVE), "{tag}: NoPerspective");
    }
}

#[test]
fn entry860_fuzz_1000_dxil_spv_opt_validator() {
    let standalone_fixtures = [
        "as_6_6_mesh_cull_vrs_layered.dxil",
        "ms_6_6_mesh_cull_vrs_layered.dxil",
        "ps_6_6_mesh_cull_vrs_layered.dxil",
        "ps_6_6_tex2dmsarray_load_calc_lod.dxil",
        "cs_6_6_typed_buf_globallycoherent_barriers.dxil",
        "cs_6_6_typed_buf_wave32_coherent.dxil",
        "ps_6_6_dualsrc_depth_le.dxil",
        "ps_6_6_dualsrc_depth_ge.dxil",
        "ps_6_6_earlydepthstencil_dualsrc.dxil",
        "vs_6_6_vertex_pull_bab_interp.dxil",
        "ps_6_6_vertex_pull_interp_qualifiers.dxil",
    ];
    let lib_fixture = "lib_6_6_dxr11_callable_hitgroup_geom_prim.dxil";

    let mut dxil_corpus: Vec<Vec<u8>> = standalone_fixtures
        .iter()
        .map(|n| load_fixture(n))
        .collect();
    let lib_bytes = load_fixture(lib_fixture);
    dxil_corpus.push(lib_bytes.clone());

    let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(standalone_fixtures.len() + 4);
    for (name, bytes) in standalone_fixtures.iter().zip(dxil_corpus.iter()) {
        let c = parse_dxbc_container(bytes).expect("seed parse");
        let lowered = lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
        spv_corpus.push(lowered.spirv.words);
    }
    let no_local: BTreeMap<u32, u32> = BTreeMap::new();
    for export in ["RayGenMain", "ClosestHitMain", "MissMain", "CallableEval"] {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            export,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .expect("seed DXR compile");
        spv_corpus.push(compiled.spirv.words);
    }
    assert_eq!(dxil_corpus.len(), 12);
    assert_eq!(spv_corpus.len(), 15);

    // Deterministic xorshift64 PRNG
    let mut state: u64 = 0x8600_CAFE_BABE_1337;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut dxbc_ok = 0usize;
    let mut lower_ok = 0usize;
    let mut opt_ok = 0usize;
    let mut spv_mut_ok = 0usize;

    // 750 DXIL mutations -> parse_dxbc_container -> PSV0 -> reflection -> lower / lib-entry -> spv_opt -> validate_spirv
    for case_idx in 0..750usize {
        let idx = case_idx % dxil_corpus.len();
        let mut buf = dxil_corpus[idx].clone();
        let mode = next_u64() % 6;
        match mode {
            0 => {
                let pos = (next_u64() as usize) % buf.len();
                buf[pos] ^= 1u8 << (next_u64() % 8);
            }
            1 => {
                let start = 32usize.min(buf.len().saturating_sub(1));
                let span = buf.len().saturating_sub(start).max(1);
                let pos = start + ((next_u64() as usize) % span);
                let count = 1 + ((next_u64() as usize) % 8);
                for i in 0..count {
                    if pos + i < buf.len() {
                        buf[pos + i] = (next_u64() & 0xFF) as u8;
                    }
                }
            }
            2 => {
                let new_len = (next_u64() as usize) % buf.len().max(1);
                buf.truncate(new_len);
            }
            3 => {
                if buf.len() >= 40 {
                    let pos = 20 + ((next_u64() as usize) % 20);
                    buf[pos] = buf[pos].wrapping_add((next_u64() & 0x7F) as u8);
                }
            }
            4 => {
                let extra = 1 + ((next_u64() as usize) % 64);
                for _ in 0..extra {
                    buf.push((next_u64() & 0xFF) as u8);
                }
            }
            _ => {
                if buf.len() >= 64 {
                    let a = 32 + (((next_u64() as usize) % (buf.len() - 36)) & !3);
                    let b = 32 + (((next_u64() as usize) % (buf.len() - 36)) & !3);
                    for k in 0..4 {
                        buf.swap(a + k, b + k);
                    }
                }
            }
        }

        if let Ok(container) = parse_dxbc_container(&buf) {
            dxbc_ok += 1;
            if let Some(psv) = container.chunks.iter().find(|c| &c.fourcc == b"PSV0") {
                let _ = parse_psv0_payload(&psv.payload);
            }
            let _ = extract_dxil_spirv_bindings_and_wg(&container);
            let _ = extract_dxil_wave_size(&container);
            let wave = if case_idx % 2 == 0 {
                WaveTarget::Wave64
            } else {
                WaveTarget::Wave32
            };
            if idx == 11 {
                let _ = inspect_dxil_library_entries(&buf);
                if let Ok((compiled, _)) = compile_dxil_library_entry_to_spirv(
                    &buf,
                    "ClosestHitMain",
                    &no_local,
                    wave,
                    None,
                    (0x10DE, 0x2684, 560_000),
                    None,
                ) {
                    lower_ok += 1;
                    let _ = validate_spirv(&compiled.spirv.words);
                    if let Ok((opt, _)) = optimize_spirv_with_stats(compiled.spirv.words) {
                        opt_ok += 1;
                        let _ = validate_spirv(&opt);
                    }
                }
            } else if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz860", wave, None) {
                lower_ok += 1;
                let _ = validate_spirv(&lowered.spirv.words);
                if let Ok((opt, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                    opt_ok += 1;
                    let _ = validate_spirv(&opt);
                }
            }
        }
    }

    // 250 direct SPIR-V mutations -> validate_spirv -> spv_opt -> validate_spirv
    for case_idx in 0..250usize {
        let mut words = spv_corpus[case_idx % spv_corpus.len()].clone();
        let mode = next_u64() % 5;
        match mode {
            0 => {
                if words.len() > 5 {
                    let pos = 5 + ((next_u64() as usize) % (words.len() - 5));
                    words[pos] ^= 1u32 << (next_u64() % 32);
                }
            }
            1 => {
                let pos = (next_u64() as usize) % words.len().min(5);
                words[pos] = next_u64() as u32;
            }
            2 => {
                let new_len = (next_u64() as usize) % words.len().max(1);
                words.truncate(new_len);
            }
            3 => {
                if words.len() > 6 {
                    let pos = 5 + ((next_u64() as usize) % (words.len() - 5));
                    words[pos] = 0;
                }
            }
            _ => {
                words.push(next_u64() as u32);
                words.push(next_u64() as u32);
            }
        }

        let _ = validate_spirv(&words);
        if let Ok((opt, _)) = optimize_spirv_with_stats(words) {
            spv_mut_ok += 1;
            let _ = validate_spirv(&opt);
        }
    }

    assert!(
        dxbc_ok > 0,
        "expected at least some mutated DXBC containers to parse"
    );
    println!(
        "entry860_fuzz_1000: dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
    );
}
