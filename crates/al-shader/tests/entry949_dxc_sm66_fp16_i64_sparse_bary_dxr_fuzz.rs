//! Entry #949 integration tests:
//! 1. 16 real Microsoft DXC SM6.6 advanced shader fixtures
//!    (`tests/fixtures/entry949/*.dxil`):
//!    - `cs_6_6_fp16_neural_postfx.dxil`:
//!      Native 16-bit FP16/INT16 (`-enable-16bit-types`, `float16_t4`, `uint16_t`)
//!      neural tonemapping & sharpening post-FX compute kernel.
//!    - `cs_6_6_i64_visbuf_raster.dxil`:
//!      64-bit integer atomics (`InterlockedMax`/`InterlockedMin` on
//!      `RWStructuredBuffer<uint64_t>`) visibility buffer software rasterizer.
//!    - `ps_6_6_sparse_virtual_tex.dxil`:
//!      Sparse/tiled virtual texturing pixel shader with
//!      `Sample(s, uv, offset, clamp, status)` and `CheckAccessFullyMapped(status)`.
//!    - `ps_6_6_barycentrics_edge_aa.dxil`:
//!      `SV_Barycentrics` + `GetAttributeAtVertex` analytical edge anti-aliasing
//!      pixel shader.
//!    - `ps_6_6_inner_coverage_voxel.dxil`:
//!      `SV_InnerCoverage` conservative rasterization voxelization pixel shader.
//!    - `cs_6_6_wave_quad_prefix_ballot.dxil` + `ps_6_6_quad_ops_shading.dxil`:
//!      Wave64/Wave32 quad-ops (`QuadReadAcrossX`/`Y`/`Diagonal`, `WavePrefixSum`,
//!      `WaveActiveBallot`, `WaveReadLaneFirst`) compute and pixel shaders.
//!    - `ps_6_6_bindless_material_heap.dxil`:
//!      SM6.6 bindless `ResourceDescriptorHeap` + `SamplerDescriptorHeap` with
//!      `NonUniformResourceIndex` dynamic material lookup.
//!    - `as_6_6_meshlet_frustum_cone_cull.dxil` + `ms_6_6_meshlet_frustum_cone_gen.dxil`:
//!      Mesh + Amplification (`as_6_6` + `ms_6_6`) frustum + cone-culling meshlet
//!      generator with `WavePrefixCountBits`/`WaveActiveCountBits`, `DispatchMesh`,
//!      and `SetMeshOutputCounts`.
//!    - `hs_6_6_ocean_displacement.dxil` + `ds_6_6_ocean_displacement.dxil`:
//!      Tessellation (`hs_6_6` + `ds_6_6`) adaptive displacement-mapped ocean/water
//!      quad patch.
//!    - `gs_6_6_csm_4layer_instanced.dxil`:
//!      Geometry shader (`gs_6_6`) cascaded shadow-map 4-layer instanced emitter
//!      (`[instance(4)]`, `SV_GSInstanceID`, `SV_RenderTargetArrayIndex`).
//!    - `lib_6_6_dxr11_procedural_callable.dxil`:
//!      DXR 1.1 library exporting 5 shaders (`ProceduralRayGen`,
//!      `SphereAabbIntersection`, `ProceduralClosestHit`, `BrdfMaterialCallable`,
//!      `SkyMiss`) covering procedural AABB `ReportHit`, `CallShader`, and `TraceRay`.
//!    - `cs_6_6_rayquery_volumetric_fog.dxil`:
//!      Compute `RayQuery` volumetric fog transmittance marcher (`Proceed` /
//!      `CommittedStatus` / `CommittedRayT`).
//!    - `ps_6_6_dual_src_blend_depth_ge.dxil`:
//!      Pixel shader dual-source blending (`SV_Target0` + `SV_Target1`) +
//!      `SV_DepthGreaterEqual` conservative depth output.
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt across Wave64 and
//!    Wave32), and RDNA2/RDNA4 compatibility audit.
//! 3. Fast deterministic 1,050-case mutation/boundary fuzzer executed strictly inside
//!    an explicit 1 MiB thread stack (without `RUST_MIN_STACK`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{
    lower_dxbc_to_spirv, parse_dxbc_container, parse_dxbc_root_signature, parse_psv0_payload,
};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, extract_dxil_spirv_bindings_and_wg,
    inspect_dxil_library_entries,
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
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_IMAGE: u16 = 25;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_WRITE: u16 = 99;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// SPIR-V capabilities
const CAP_TESSELLATION: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_FRAGMENT_FULLY_COVERED_EXT: u32 = 5265;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5301;

// Execution models
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_SPACING_FRACTIONAL_EVEN: u32 = 2;
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_PER_VERTEX_KHR: u32 = 5285;
const DEC_NON_UNIFORM: u32 = 5300;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_FULLY_COVERED_EXT: u32 = 5264;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

// Image Dim
const DIM_3D: u32 = 2;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const SINGLE_ENTRY_FIXTURES: &[&str] = &[
    "cs_6_6_fp16_neural_postfx.dxil",
    "cs_6_6_i64_visbuf_raster.dxil",
    "ps_6_6_sparse_virtual_tex.dxil",
    "ps_6_6_barycentrics_edge_aa.dxil",
    "ps_6_6_inner_coverage_voxel.dxil",
    "cs_6_6_wave_quad_prefix_ballot.dxil",
    "ps_6_6_quad_ops_shading.dxil",
    "ps_6_6_bindless_material_heap.dxil",
    "as_6_6_meshlet_frustum_cone_cull.dxil",
    "ms_6_6_meshlet_frustum_cone_gen.dxil",
    "hs_6_6_ocean_displacement.dxil",
    "ds_6_6_ocean_displacement.dxil",
    "gs_6_6_csm_4layer_instanced.dxil",
    "cs_6_6_rayquery_volumetric_fog.dxil",
    "ps_6_6_dual_src_blend_depth_ge.dxil",
];

const ALL_FIXTURES: &[&str] = &[
    "cs_6_6_fp16_neural_postfx.dxil",
    "cs_6_6_i64_visbuf_raster.dxil",
    "ps_6_6_sparse_virtual_tex.dxil",
    "ps_6_6_barycentrics_edge_aa.dxil",
    "ps_6_6_inner_coverage_voxel.dxil",
    "cs_6_6_wave_quad_prefix_ballot.dxil",
    "ps_6_6_quad_ops_shading.dxil",
    "ps_6_6_bindless_material_heap.dxil",
    "as_6_6_meshlet_frustum_cone_cull.dxil",
    "ms_6_6_meshlet_frustum_cone_gen.dxil",
    "hs_6_6_ocean_displacement.dxil",
    "ds_6_6_ocean_displacement.dxil",
    "gs_6_6_csm_4layer_instanced.dxil",
    "cs_6_6_rayquery_volumetric_fog.dxil",
    "ps_6_6_dual_src_blend_depth_ge.dxil",
    "lib_6_6_dxr11_procedural_callable.dxil",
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

fn has_exec_mode_u32(insts: &[(u16, Vec<u32>)], mode: u32, literal: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(mode)
            && ops.get(2).copied() == Some(literal)
    })
}

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILT_IN)
            && ops.get(2).copied() == Some(builtin))
            || (*op == OP_MEMBER_DECORATE
                && ops.get(2).copied() == Some(DEC_BUILT_IN)
                && ops.get(3).copied() == Some(builtin))
    })
}

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn has_location(insts: &[(u16, Vec<u32>)], loc: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_LOCATION)
            && ops.get(2).copied() == Some(loc)
    })
}

fn has_storage_class_var(insts: &[(u16, Vec<u32>)], sc: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(sc))
}

fn has_image_dim(insts: &[(u16, Vec<u32>)], dim: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(2).copied() == Some(dim))
}

fn has_type_float(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(width))
}

fn has_type_int(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_INT && ops.get(1).copied() == Some(width))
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
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let Some(val_bin) = find_spirv_val() else {
        return;
    };
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut spv_path = std::env::temp_dir();
    spv_path.push(format!(
        "al_entry949_{}_{}_{}.spv",
        std::process::id(),
        seq,
        tag.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    ));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp .spv");
    let out = Command::new(&val_bin)
        .arg("--target-env")
        .arg("vulkan1.2")
        .arg(&spv_path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        out.status.success(),
        "external spirv-val (--target-env vulkan1.2) failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn load_fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("entry949")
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
        assert_eq!(psv_a, psv_b, "{name}: PSV0 reflection determinism");
    }
    let (stage_a, wg_a, bindings_a) = extract_dxil_spirv_bindings_and_wg(&container)
        .unwrap_or_else(|e| panic!("reflection failed for {name}: {e}"));
    let (stage_b, wg_b, bindings_b) = extract_dxil_spirv_bindings_and_wg(&container)
        .unwrap_or_else(|e| panic!("reflection repeat failed for {name}: {e}"));
    assert_eq!(stage_a, stage_b, "{name}: stage reflection determinism");
    assert_eq!(wg_a, wg_b, "{name}: workgroup reflection determinism");
    assert_eq!(
        bindings_a, bindings_b,
        "{name}: bindings reflection determinism"
    );
    let unique_bindings: BTreeSet<u32> = bindings_a.iter().map(|b| b.spirv_binding).collect();
    assert_eq!(
        unique_bindings.len(),
        bindings_a.len(),
        "{name}: unique SPIR-V bindings"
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
fn entry949_fp16_i64_sparse_bary_and_inner_coverage_conformance() {
    // 1. Native 16-bit FP16/INT16 neural post-FX compute kernel
    let (fp16_pre, fp16_opt) =
        lower_and_audit("cs_6_6_fp16_neural_postfx.dxil", WaveTarget::Wave64);
    let (_fp16_w32_pre, _fp16_w32_opt) =
        lower_and_audit("cs_6_6_fp16_neural_postfx.dxil", WaveTarget::Wave32);
    for (tag, words) in [("fp16_pre", &fp16_pre), ("fp16_opt", &fp16_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16 capability");
        assert!(has_type_float(&insts, 16), "{tag}: OpTypeFloat 16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16 capability");
        assert!(has_type_int(&insts, 16), "{tag}: OpTypeInt 16");
        assert!(has_op(&insts, OP_IMAGE_FETCH), "{tag}: FP16 texture load");
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: FP16 texture write");
    }

    // 2. 64-bit integer atomics visibility buffer software rasterizer
    let (i64_pre, i64_opt) = lower_and_audit("cs_6_6_i64_visbuf_raster.dxil", WaveTarget::Wave64);
    let (_i64_w32_pre, _i64_w32_opt) =
        lower_and_audit("cs_6_6_i64_visbuf_raster.dxil", WaveTarget::Wave32);
    for (tag, words) in [("i64_pre", &i64_pre), ("i64_opt", &i64_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64 capability");
        assert!(
            has_cap(&insts, CAP_INT64_ATOMICS),
            "{tag}: Int64Atomics capability"
        );
        assert!(has_type_int(&insts, 64), "{tag}: OpTypeInt 64");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: RWStructuredBuffer<uint64_t> visibility buffers"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_U_MAX) && has_op(&insts, OP_ATOMIC_U_MIN),
            "{tag}: 64-bit InterlockedMax/Min"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD),
            "{tag}: stats InterlockedAdd"
        );
    }

    // 3. Sparse/tiled virtual texturing pixel shader
    let (sparse_pre, sparse_opt) =
        lower_and_audit("ps_6_6_sparse_virtual_tex.dxil", WaveTarget::Wave64);
    let (_sparse_w32_pre, _sparse_w32_opt) =
        lower_and_audit("ps_6_6_sparse_virtual_tex.dxil", WaveTarget::Wave32);
    for (tag, words) in [("sparse_pre", &sparse_pre), ("sparse_opt", &sparse_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: SparseResidency capability"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD),
            "{tag}: OpImageSparseSampleImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: CheckAccessFullyMapped -> OpImageSparseTexelsResident"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: fallback SampleLevel"
        );
    }

    // 4. SV_Barycentrics + GetAttributeAtVertex analytical edge AA pixel shader
    let (bary_pre, bary_opt) =
        lower_and_audit("ps_6_6_barycentrics_edge_aa.dxil", WaveTarget::Wave64);
    let (_bary_w32_pre, _bary_w32_opt) =
        lower_and_audit("ps_6_6_barycentrics_edge_aa.dxil", WaveTarget::Wave32);
    for (tag, words) in [("bary_pre", &bary_pre), ("bary_opt", &bary_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_FRAGMENT_BARYCENTRIC_KHR),
            "{tag}: FragmentBarycentricKHR capability"
        );
        assert!(
            has_builtin(&insts, BUILTIN_BARY_COORD_KHR),
            "{tag}: BuiltIn BaryCoordKHR"
        );
        assert!(
            has_decoration(&insts, DEC_PER_VERTEX_KHR),
            "{tag}: PerVertexKHR for GetAttributeAtVertex"
        );
    }

    // 5. SV_InnerCoverage conservative rasterization voxelization pixel shader
    let (cov_pre, cov_opt) =
        lower_and_audit("ps_6_6_inner_coverage_voxel.dxil", WaveTarget::Wave64);
    let (_cov_w32_pre, _cov_w32_opt) =
        lower_and_audit("ps_6_6_inner_coverage_voxel.dxil", WaveTarget::Wave32);
    for (tag, words) in [("cov_pre", &cov_pre), ("cov_opt", &cov_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_FRAGMENT_FULLY_COVERED_EXT),
            "{tag}: FragmentFullyCoveredEXT capability"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FULLY_COVERED_EXT),
            "{tag}: BuiltIn FullyCoveredEXT"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_U_MAX),
            "{tag}: voxel grid InterlockedMax"
        );
    }
}

#[test]
fn entry949_wave_quad_bindless_and_dual_src_depth_ge_conformance() {
    // 6a. Wave64/Wave32 quad-ops + prefix + ballot compute shader
    let (cs_quad_pre, cs_quad_opt) =
        lower_and_audit("cs_6_6_wave_quad_prefix_ballot.dxil", WaveTarget::Wave64);
    let (_cs_quad_w32_pre, _cs_quad_w32_opt) =
        lower_and_audit("cs_6_6_wave_quad_prefix_ballot.dxil", WaveTarget::Wave32);
    for (tag, words) in [("cs_quad_pre", &cs_quad_pre), ("cs_quad_opt", &cs_quad_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: GroupNonUniformQuad"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: GroupNonUniformBallot"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: GroupNonUniformArithmetic"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: QuadReadAcrossX/Y/Diagonal"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: WaveActiveBallot"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD),
            "{tag}: WavePrefixSum"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "{tag}: WaveReadLaneFirst"
        );
    }

    // 6b. Wave64/Wave32 quad-ops + prefix + ballot pixel shader
    let (ps_quad_pre, ps_quad_opt) =
        lower_and_audit("ps_6_6_quad_ops_shading.dxil", WaveTarget::Wave64);
    let (_ps_quad_w32_pre, _ps_quad_w32_opt) =
        lower_and_audit("ps_6_6_quad_ops_shading.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ps_quad_pre", &ps_quad_pre), ("ps_quad_opt", &ps_quad_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: pixel QuadReadAcrossX/Y/Diagonal"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: pixel WaveActiveBallot"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD),
            "{tag}: pixel WavePrefixSum"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "{tag}: pixel WaveReadLaneFirst"
        );
    }

    // 7. Bindless ResourceDescriptorHeap + SamplerDescriptorHeap with NonUniformResourceIndex
    let (bindless_pre, bindless_opt) =
        lower_and_audit("ps_6_6_bindless_material_heap.dxil", WaveTarget::Wave64);
    let (_bindless_w32_pre, _bindless_w32_opt) =
        lower_and_audit("ps_6_6_bindless_material_heap.dxil", WaveTarget::Wave32);
    for (tag, words) in [
        ("bindless_pre", &bindless_pre),
        ("bindless_opt", &bindless_opt),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: RuntimeDescriptorArray"
        );
        assert!(
            has_decoration(&insts, DEC_NON_UNIFORM),
            "{tag}: NonUniform decoration"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: bindless sampled texture lookup"
        );
    }

    // 13. Dual-source blending (SV_Target0 + SV_Target1) + SV_DepthGreaterEqual
    let (dual_pre, dual_opt) =
        lower_and_audit("ps_6_6_dual_src_blend_depth_ge.dxil", WaveTarget::Wave64);
    let (_dual_w32_pre, _dual_w32_opt) =
        lower_and_audit("ps_6_6_dual_src_blend_depth_ge.dxil", WaveTarget::Wave32);
    for (tag, words) in [("dual_pre", &dual_pre), ("dual_opt", &dual_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_exec_mode(&insts, EXEC_MODE_DEPTH_REPLACING),
            "{tag}: DepthReplacing"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_DEPTH_GREATER),
            "{tag}: DepthGreater for SV_DepthGreaterEqual"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FRAG_DEPTH),
            "{tag}: BuiltIn FragDepth"
        );
        assert!(
            has_location(&insts, 0) && has_location(&insts, 1),
            "{tag}: dual outputs Location 0 & 1"
        );
    }
}

#[test]
fn entry949_meshlet_as_ms_ocean_hs_ds_and_csm_gs_conformance() {
    // 8a. Meshlet frustum + cone-culling Amplification Shader
    let (as_pre, as_opt) =
        lower_and_audit("as_6_6_meshlet_frustum_cone_cull.dxil", WaveTarget::Wave64);
    let (_as_w32_pre, _as_w32_opt) =
        lower_and_audit("as_6_6_meshlet_frustum_cone_cull.dxil", WaveTarget::Wave32);
    for (tag, words) in [("as_pre", &as_pre), ("as_opt", &as_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_TASK_EXT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT)
                || has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: WavePrefixCountBits / WaveActiveCountBits"
        );
        assert!(
            has_op(&insts, OP_EMIT_MESH_TASKS_EXT),
            "{tag}: DispatchMesh -> OpEmitMeshTasksEXT"
        );
        assert!(
            has_storage_class_var(&insts, SC_TASK_PAYLOAD_WORKGROUP_EXT),
            "{tag}: TaskPayloadWorkgroupEXT"
        );
    }

    // 8b. Meshlet generator Mesh Shader
    let (ms_pre, ms_opt) =
        lower_and_audit("ms_6_6_meshlet_frustum_cone_gen.dxil", WaveTarget::Wave64);
    let (_ms_w32_pre, _ms_w32_opt) =
        lower_and_audit("ms_6_6_meshlet_frustum_cone_gen.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ms_pre", &ms_pre), ("ms_opt", &ms_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_MESH_EXT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT),
            "{tag}: OutputTrianglesEXT"
        );
        assert!(
            has_op(&insts, OP_SET_MESH_OUTPUTS_EXT),
            "{tag}: SetMeshOutputCounts -> OpSetMeshOutputsEXT"
        );
        assert!(
            has_storage_class_var(&insts, SC_TASK_PAYLOAD_WORKGROUP_EXT),
            "{tag}: TaskPayloadWorkgroupEXT"
        );
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: SV_Position");
    }

    // 9a. Ocean adaptive displacement Hull Shader (quad, fractional_even)
    let (hs_pre, hs_opt) = lower_and_audit("hs_6_6_ocean_displacement.dxil", WaveTarget::Wave64);
    let (_hs_w32_pre, _hs_w32_opt) =
        lower_and_audit("hs_6_6_ocean_displacement.dxil", WaveTarget::Wave32);
    for (tag, words) in [("hs_pre", &hs_pre), ("hs_opt", &hs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TESSELLATION_CONTROL),
            "{tag}"
        );
        assert!(
            has_cap(&insts, CAP_TESSELLATION),
            "{tag}: Tessellation capability"
        );
        assert!(
            has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 4),
            "{tag}: OutputVertices(4)"
        );
        assert!(
            has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER)
                && has_builtin(&insts, BUILTIN_TESS_LEVEL_INNER),
            "{tag}: TessLevelOuter & TessLevelInner"
        );
    }

    // 9b. Ocean adaptive displacement Domain Shader (quad)
    let (ds_pre, ds_opt) = lower_and_audit("ds_6_6_ocean_displacement.dxil", WaveTarget::Wave64);
    let (_ds_w32_pre, _ds_w32_opt) =
        lower_and_audit("ds_6_6_ocean_displacement.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ds_pre", &ds_pre), ("ds_opt", &ds_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TESSELLATION_EVALUATION),
            "{tag}"
        );
        assert!(
            has_cap(&insts, CAP_TESSELLATION),
            "{tag}: Tessellation capability"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_QUADS),
            "{tag}: Quads domain"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_VERTEX_ORDER_CW)
                || has_exec_mode(&insts, EXEC_MODE_SPACING_FRACTIONAL_EVEN),
            "{tag}: ocean tessellation execution mode"
        );
        assert!(
            has_builtin(&insts, BUILTIN_TESS_COORD),
            "{tag}: SV_DomainLocation -> TessCoord"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: ocean displacement SampleLevel"
        );
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: SV_Position");
    }

    // 10. Cascaded shadow-map 4-layer instanced Geometry Shader
    let (gs_pre, gs_opt) = lower_and_audit("gs_6_6_csm_4layer_instanced.dxil", WaveTarget::Wave64);
    let (_gs_w32_pre, _gs_w32_opt) =
        lower_and_audit("gs_6_6_csm_4layer_instanced.dxil", WaveTarget::Wave32);
    for (tag, words) in [("gs_pre", &gs_pre), ("gs_opt", &gs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GEOMETRY), "{tag}");
        assert!(has_cap(&insts, CAP_GEOMETRY), "{tag}: Geometry capability");
        assert!(
            has_exec_mode(&insts, EXEC_MODE_TRIANGLES),
            "{tag}: Triangles input"
        );
        assert!(
            has_exec_mode_u32(&insts, EXEC_MODE_INVOCATIONS, 4),
            "{tag}: Invocations(4) for [instance(4)]"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLE_STRIP),
            "{tag}: OutputTriangleStrip"
        );
        assert!(
            has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 3),
            "{tag}: OutputVertices(3)"
        );
        assert!(
            has_builtin(&insts, BUILTIN_INVOCATION_ID),
            "{tag}: SV_GSInstanceID -> InvocationId"
        );
        assert!(
            has_builtin(&insts, BUILTIN_LAYER),
            "{tag}: SV_RenderTargetArrayIndex -> Layer"
        );
        assert!(
            has_op(&insts, OP_EMIT_VERTEX) && has_op(&insts, OP_END_PRIMITIVE),
            "{tag}: EmitVertex / EndPrimitive"
        );
    }
}

#[test]
fn entry949_dxr11_procedural_callable_and_rayquery_fog_conformance() {
    // 11. DXR 1.1 Procedural AABB Intersection + ReportHit + CallShader + TraceRay library
    let dxr_bytes = load_fixture("lib_6_6_dxr11_procedural_callable.dxil");
    let dxr_entries = inspect_dxil_library_entries(&dxr_bytes)
        .expect("inspect DXR 1.1 procedural + callable library");
    assert_eq!(
        dxr_entries.len(),
        5,
        "expected 5 DXR exports (RayGen, Intersection, ClosestHit, Callable, Miss), got {dxr_entries:?}"
    );
    let no_local = BTreeMap::new();
    for (export_name, expected_stage, expected_model) in [
        (
            "ProceduralRayGen",
            ShaderStage::RayGeneration,
            EXEC_MODEL_RAY_GENERATION_KHR,
        ),
        (
            "SphereAabbIntersection",
            ShaderStage::Intersection,
            EXEC_MODEL_INTERSECTION_KHR,
        ),
        (
            "ProceduralClosestHit",
            ShaderStage::ClosestHit,
            EXEC_MODEL_CLOSEST_HIT_KHR,
        ),
        (
            "BrdfMaterialCallable",
            ShaderStage::Callable,
            EXEC_MODEL_CALLABLE_KHR,
        ),
        ("SkyMiss", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
    ] {
        assert!(
            dxr_entries
                .iter()
                .any(|e| e.export_name == export_name && e.stage == expected_stage),
            "missing DXR export {export_name} ({expected_stage:?}) in {dxr_entries:?}"
        );
        for wave in [WaveTarget::Wave64, WaveTarget::Wave32] {
            let (compiled, _) = compile_dxil_library_entry_to_spirv(
                &dxr_bytes,
                export_name,
                &no_local,
                wave,
                None,
                (0x1002, 0x7550, 25_000),
                None,
            )
            .unwrap_or_else(|e| panic!("compile DXR export {export_name} ({wave:?}) failed: {e}"));
            let pre = compiled.spirv.words;
            validate_spirv(&pre).unwrap_or_else(|e| {
                panic!("internal validate_spirv pre-opt failed for {export_name}: {e}")
            });
            run_external_spirv_val(&format!("dxr949_{export_name}_{wave:?}_pre"), &pre);

            let (opt1, _) = optimize_spirv_with_stats(pre.clone())
                .unwrap_or_else(|e| panic!("spv_opt failed for {export_name}: {e}"));
            validate_spirv(&opt1).unwrap_or_else(|e| {
                panic!("internal validate_spirv post-opt failed for {export_name}: {e}")
            });
            run_external_spirv_val(&format!("dxr949_{export_name}_{wave:?}_post"), &opt1);

            let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("spv_opt pass 2");
            assert_eq!(opt1, opt2, "{export_name}: spv_opt fixed-point idempotence");

            for (tag, words) in [
                (format!("{export_name}_{wave:?}_pre"), &pre),
                (format!("{export_name}_{wave:?}_opt"), &opt1),
            ] {
                let insts = decode_spv_insts(words);
                assert!(has_cap(&insts, CAP_RAY_TRACING_KHR), "{tag}: RayTracingKHR");
                assert!(
                    has_entry_model(&insts, expected_model),
                    "{tag}: execution model {expected_model}"
                );
                match expected_stage {
                    ShaderStage::RayGeneration => {
                        assert!(has_op(&insts, OP_TRACE_RAY_KHR), "{tag}: OpTraceRayKHR");
                        assert!(
                            has_storage_class_var(&insts, SC_RAY_PAYLOAD_KHR),
                            "{tag}: RayPayloadKHR"
                        );
                        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: g_output write");
                    }
                    ShaderStage::Intersection => {
                        assert!(
                            has_op(&insts, OP_REPORT_INTERSECTION_KHR),
                            "{tag}: ReportHit -> OpReportIntersectionKHR"
                        );
                        assert!(
                            has_storage_class_var(&insts, SC_HIT_ATTRIBUTE_KHR),
                            "{tag}: HitAttributeKHR"
                        );
                    }
                    ShaderStage::ClosestHit => {
                        assert!(
                            has_op(&insts, OP_EXECUTE_CALLABLE_KHR),
                            "{tag}: CallShader -> OpExecuteCallableKHR"
                        );
                        assert!(
                            has_storage_class_var(&insts, SC_CALLABLE_DATA_KHR),
                            "{tag}: CallableDataKHR"
                        );
                        assert!(
                            has_storage_class_var(&insts, SC_INCOMING_RAY_PAYLOAD_KHR),
                            "{tag}: IncomingRayPayloadKHR"
                        );
                        assert!(
                            has_op(&insts, OP_TRACE_RAY_KHR),
                            "{tag}: shadow OpTraceRayKHR"
                        );
                    }
                    ShaderStage::Callable => {
                        assert!(
                            has_storage_class_var(&insts, SC_INCOMING_CALLABLE_DATA_KHR),
                            "{tag}: IncomingCallableDataKHR"
                        );
                    }
                    ShaderStage::Miss => {
                        assert!(
                            has_storage_class_var(&insts, SC_INCOMING_RAY_PAYLOAD_KHR),
                            "{tag}: IncomingRayPayloadKHR"
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    // 12. Compute RayQuery volumetric fog transmittance marcher
    let (rq_pre, rq_opt) =
        lower_and_audit("cs_6_6_rayquery_volumetric_fog.dxil", WaveTarget::Wave64);
    let (_rq_w32_pre, _rq_w32_opt) =
        lower_and_audit("cs_6_6_rayquery_volumetric_fog.dxil", WaveTarget::Wave32);
    for (tag, words) in [("rq_pre", &rq_pre), ("rq_opt", &rq_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_RAY_QUERY_KHR), "{tag}: RayQueryKHR");
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: TraceRayInline -> OpRayQueryInitializeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: Proceed -> OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
            "{tag}: CommittedStatus -> OpRayQueryGetIntersectionTypeKHR"
        );
        assert!(has_image_dim(&insts, DIM_3D), "{tag}: 3D fog volume");
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: RWTexture3D write");
    }
}

#[test]
fn entry949_rdna2_rdna4_wave_cache_and_subgroup_audit() {
    let (_quad_pre, quad_opt) =
        lower_and_audit("cs_6_6_wave_quad_prefix_ballot.dxil", WaveTarget::Wave64);
    let quad_bytes = load_fixture("cs_6_6_wave_quad_prefix_ballot.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry949_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");

    // RDNA2 (0x73BF) & RDNA4 (0x7550) Wave32 vs Wave64 key separation
    let key_rdna4_w32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_wave_quad_prefix_ballot.dxil",
        source_bytes: &quad_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry949-audit",
        device_vendor_id: 0x1002,
        device_id: 0x7550,
        driver_version: 25_000,
    };
    let key_rdna4_w64 = ShaderCacheBytesKeyInput {
        wave_target: WaveTarget::Wave64,
        ..key_rdna4_w32.clone()
    };
    let key_rdna2_w32 = ShaderCacheBytesKeyInput {
        device_id: 0x73BF,
        ..key_rdna4_w32.clone()
    };
    assert_ne!(
        LocalShaderCache::compute_bytes_key(&key_rdna4_w64).1,
        LocalShaderCache::compute_bytes_key(&key_rdna4_w32).1,
        "Wave64 and Wave32 cache keys must differ"
    );
    assert_ne!(
        LocalShaderCache::compute_bytes_key(&key_rdna4_w32).1,
        LocalShaderCache::compute_bytes_key(&key_rdna2_w32).1,
        "RDNA4 and RDNA2 cache keys must differ"
    );

    let miss = cache
        .load_or_compile_bytes("wave_quad_prefix_w64", &key_rdna4_w64, None, || {
            let report = validate_spirv(&quad_opt)?;
            Ok((quad_opt.len(), quad_opt.clone(), report))
        })
        .expect("cache miss");
    assert!(!miss.cache_hit);
    let hit = cache
        .load_or_compile_bytes("wave_quad_prefix_w64", &key_rdna4_w64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit");
    assert!(hit.cache_hit);
    assert_eq!(hit.spirv_words, quad_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry949_rdna2_rdna4_wave_audit",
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
        let spv = emit_spirv(&m).expect("emit_spirv after RDNA2/RDNA4 wave lowering");
        validate_spirv(&spv.words).expect("validate_spirv on RDNA2/RDNA4 wave-lowered module");
        run_external_spirv_val(&format!("rdna949_ir_{target:?}"), &spv.words);
    }
}

#[test]
fn entry949_fuzz_1050_fp16_i64_sparse_bary_dxr_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry949_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(ALL_FIXTURES.len());
            let mut spv_corpus: Vec<Vec<u32>> =
                Vec::with_capacity(SINGLE_ENTRY_FIXTURES.len() + 5);

            for &name in ALL_FIXTURES {
                dxil_corpus.push(load_fixture(name));
            }
            for &name in SINGLE_ENTRY_FIXTURES {
                let bytes = load_fixture(name);
                let c = parse_dxbc_container(&bytes).expect("seed parse");
                let lowered =
                    lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
                spv_corpus.push(lowered.spirv.words);
            }
            let dxr_bytes = load_fixture("lib_6_6_dxr11_procedural_callable.dxil");
            let no_local = BTreeMap::new();
            for export_name in [
                "ProceduralRayGen",
                "SphereAabbIntersection",
                "ProceduralClosestHit",
                "BrdfMaterialCallable",
                "SkyMiss",
            ] {
                let (compiled, _) = compile_dxil_library_entry_to_spirv(
                    &dxr_bytes,
                    export_name,
                    &no_local,
                    WaveTarget::Wave32,
                    None,
                    (0x1002, 0x7550, 25_000),
                    None,
                )
                .expect("seed DXR compile");
                spv_corpus.push(compiled.spirv.words);
            }

            assert_eq!(dxil_corpus.len(), ALL_FIXTURES.len());
            assert_eq!(spv_corpus.len(), SINGLE_ENTRY_FIXTURES.len() + 5);

            let mut state: u64 = 0x9490_CAFE_BABE_1337;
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

            // 800 DXIL mutations -> parse -> PSV0 -> reflection -> lower -> spv_opt -> validate_spirv
            for case_idx in 0..800usize {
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
                    let _ = parse_dxbc_root_signature(&buf);
                    let _ = extract_dxil_spirv_bindings_and_wg(&container);
                    let wave = if case_idx % 2 == 0 {
                        WaveTarget::Wave64
                    } else {
                        WaveTarget::Wave32
                    };
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz949", wave, None) {
                        lower_ok += 1;
                        let _ = validate_spirv(&lowered.spirv.words);
                        if let Ok((opt, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                            opt_ok += 1;
                            let _ = validate_spirv(&opt);
                        }
                    } else if let Ok(entries) = inspect_dxil_library_entries(&buf) {
                        if let Some(first) = entries.first() {
                            if let Ok((compiled, _)) = compile_dxil_library_entry_to_spirv(
                                &buf,
                                &first.export_name,
                                &no_local,
                                wave,
                                None,
                                (0x1002, 0x7550, 25_000),
                                None,
                            ) {
                                lower_ok += 1;
                                let _ = validate_spirv(&compiled.spirv.words);
                                if let Ok((opt, _)) = optimize_spirv_with_stats(compiled.spirv.words)
                                {
                                    opt_ok += 1;
                                    let _ = validate_spirv(&opt);
                                }
                            }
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
                dxbc_ok > 50,
                "expected >= 50 valid mutated DXBC containers, got {dxbc_ok}"
            );
            assert!(
                lower_ok > 20,
                "expected >= 20 valid mutated lowerings, got {lower_ok}"
            );
            assert!(
                opt_ok > 20,
                "expected >= 20 valid mutated optimizations, got {opt_ok}"
            );
            eprintln!(
                "entry949 fuzz complete (1 MiB stack): dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB stack fuzzer thread");

    handle
        .join()
        .expect("1 MiB stack fuzzer thread panicked or overflowed stack");
}
