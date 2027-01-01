//! Entry #930 integration tests:
//! 1. 13 real Microsoft DXC SM6.6 advanced rendering shader fixtures
//!    (`tests/fixtures/entry930/*.dxil`):
//!    - `cs_6_6_restir_rtgi_rayquery.dxil`:
//!      ReSTIR RTGI temporal/spatial reservoir resampling with inline `RayQuery`
//!      visibility verification (`TraceRayInline`, `Proceed`, `CommittedStatus`,
//!      `CommittedRayT`, `CommittedTriangleBarycentrics`, `CommittedInstanceID`).
//!    - `ps_6_6_pbr_clearcoat_aniso_sss.dxil`:
//!      Multi-lobe PBR Pixel Shader with anisotropic GGX specular, dual-lobe clearcoat,
//!      and pre-integrated LUT + thickness subsurface scattering.
//!    - `cs_6_6_hair_strand_solver.dxil`:
//!      XPBD hair strand physics solver in `groupshared` memory with distance/bending
//!      sub-iterations, `GroupMemoryBarrierWithGroupSync`, and capsule collisions.
//!    - `ps_6_6_deferred_decal_project.dxil`:
//!      Deferred OBB decal projection reconstructing world space from depth, clipping
//!      outside the unit box, sampling albedo/normal/ORM via `ddx`/`ddy` + `SampleGrad`,
//!      and writing 3 MRT outputs (`SV_Target0..2`).
//!    - `cs_6_6_aces_lut3d_postfx.dxil`:
//!      HDR bloom combine, vignette, ACES Filmic RRT+ODT tone mapping, `Texture3D` LUT3D
//!      color grading, film grain, and sRGB OETF encoding.
//!    - `ps_6_6_svt_page_feedback.dxil`:
//!      Streaming Virtual Texturing (SVT) analytical mip computation (`ddx`/`ddy`/`log2`),
//!      page-table indirection, physical atlas `SampleGrad`, and `InterlockedMin` feedback.
//!    - `as_6_6_quantized_meshlet_cull.dxil` + `ms_6_6_quantized_meshlet_decode.dxil`:
//!      Quantized Meshlet Amplification + Mesh Shader pair: frustum & normal-cone culling
//!      with `WavePrefixCountBits`/`WaveActiveCountBits` + `DispatchMesh`, followed by
//!      `SetMeshOutputCounts` and 10-10-10 position + octahedral normal decoding.
//!    - `cs_6_6_particle_bitonic_sort.dxil`:
//!      Local 128-element bitonic merge sort of depth-keyed particles in `groupshared`
//!      memory with barrier-synchronized butterfly compare-and-swap stages.
//!    - `cs_6_6_volumetric_cloud_raymarch.dxil`:
//!      Volumetric cloud raymarcher sampling dual `Texture3D` shape/detail noise + weather
//!      map, dual-lobe Henyey-Greenstein phase, and secondary sun march (Beer-Powder law).
//!    - `ps_6_6_pcss_soft_shadows.dxil`:
//!      Percentage-Closer Soft Shadows (PCSS) with rotated Poisson-disk blocker search,
//!      penumbra estimation, and variable-radius `SampleCmpLevelZero` PCF filtering.
//!    - `gs_6_6_ribbon_lineadj.dxil`:
//!      `lineadj` Ribbon Geometry Shader (`InputLinesAdjacency` -> `OutputTriangleStrip`)
//!      computing mitered camera-facing ribbon strips from 4 adjacent control points.
//!    - `lib_6_6_dxr11_multi_hitgroup.dxil`:
//!      Multi-HitGroup DXR 1.1 library exporting 6 shaders (`MultiHgRayGen`,
//!      `OpaqueClosestHit`, `AlphaTestAnyHit`, `GlassClosestHit`, `PrimaryMiss`,
//!      `ShadowMiss`).
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt across Wave64 and Wave32),
//!    and RDNA2/RDNA4 compatibility audit.
//! 3. Fast deterministic 1,000-case mutation/boundary fuzzer executed strictly inside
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
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_WRITE: u16 = 99;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_LOOP_MERGE: u16 = 246;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_DEMOTE_TO_HELPER_INVOCATION_EXT: u16 = 5380;

// GLSL.std.450 extended instructions
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_INPUT_LINES_ADJACENCY: u32 = 21;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const STORAGE_CLASS_OUTPUT: u32 = 3;
const STORAGE_CLASS_WORKGROUP: u32 = 4;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;
const BUILTIN_POSITION: u32 = 0;

// Image Dim
const DIM_3D: u32 = 2;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const SINGLE_ENTRY_FIXTURES: &[&str] = &[
    "cs_6_6_restir_rtgi_rayquery.dxil",
    "ps_6_6_pbr_clearcoat_aniso_sss.dxil",
    "cs_6_6_hair_strand_solver.dxil",
    "ps_6_6_deferred_decal_project.dxil",
    "cs_6_6_aces_lut3d_postfx.dxil",
    "ps_6_6_svt_page_feedback.dxil",
    "as_6_6_quantized_meshlet_cull.dxil",
    "ms_6_6_quantized_meshlet_decode.dxil",
    "cs_6_6_particle_bitonic_sort.dxil",
    "cs_6_6_volumetric_cloud_raymarch.dxil",
    "ps_6_6_pcss_soft_shadows.dxil",
    "gs_6_6_ribbon_lineadj.dxil",
];

const ALL_FIXTURES: &[&str] = &[
    "cs_6_6_restir_rtgi_rayquery.dxil",
    "ps_6_6_pbr_clearcoat_aniso_sss.dxil",
    "cs_6_6_hair_strand_solver.dxil",
    "ps_6_6_deferred_decal_project.dxil",
    "cs_6_6_aces_lut3d_postfx.dxil",
    "ps_6_6_svt_page_feedback.dxil",
    "as_6_6_quantized_meshlet_cull.dxil",
    "ms_6_6_quantized_meshlet_decode.dxil",
    "cs_6_6_particle_bitonic_sort.dxil",
    "cs_6_6_volumetric_cloud_raymarch.dxil",
    "ps_6_6_pcss_soft_shadows.dxil",
    "gs_6_6_ribbon_lineadj.dxil",
    "lib_6_6_dxr11_multi_hitgroup.dxil",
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

fn has_ext_inst(insts: &[(u16, Vec<u32>)], ext_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(ext_op))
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
            && ops.get(1).copied() == Some(DEC_BUILT_IN)
            && ops.get(2).copied() == Some(builtin))
            || (*op == OP_MEMBER_DECORATE
                && ops.get(2).copied() == Some(DEC_BUILT_IN)
                && ops.get(3).copied() == Some(builtin))
    })
}

fn has_storage_class_var(insts: &[(u16, Vec<u32>)], sc: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(sc))
}

fn has_image_dim(insts: &[(u16, Vec<u32>)], dim: u32) -> bool {
    // OpTypeImage operands: ResultId, SampledType, Dim, Depth, Arrayed, MS, Sampled, Format
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(2).copied() == Some(dim))
}

fn collect_interface_locations(insts: &[(u16, Vec<u32>)], storage_class: u32) -> BTreeSet<u32> {
    let vars: BTreeSet<u32> = insts
        .iter()
        .filter_map(|(op, ops)| {
            if *op == OP_VARIABLE && ops.get(2).copied() == Some(storage_class) {
                ops.get(1).copied()
            } else {
                None
            }
        })
        .collect();
    let mut locs = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_LOCATION) {
            if let (Some(&target), Some(&loc)) = (ops.first(), ops.get(2)) {
                if vars.contains(&target) {
                    locs.insert(loc);
                }
            }
        }
    }
    locs
}

fn has_image_sample_grad(insts: &[(u16, Vec<u32>)]) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD && ops.get(4).is_some_and(|&mask| (mask & 0x04) != 0)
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
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let Some(val_bin) = find_spirv_val() else {
        return;
    };
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut spv_path = std::env::temp_dir();
    spv_path.push(format!(
        "al_entry930_{}_{}_{}.spv",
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
        .join("entry930")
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
fn entry930_restir_pbr_hair_and_decal_conformance() {
    let (rq_pre, rq_opt) = lower_and_audit("cs_6_6_restir_rtgi_rayquery.dxil", WaveTarget::Wave64);
    let (_rq_w32_pre, _rq_w32_opt) =
        lower_and_audit("cs_6_6_restir_rtgi_rayquery.dxil", WaveTarget::Wave32);
    for (tag, words) in [("rq_pre", &rq_pre), ("rq_opt", &rq_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_RAY_QUERY_KHR), "{tag}: RayQueryKHR");
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR)
                && has_op(&insts, OP_RAY_QUERY_PROCEED_KHR)
                && has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
            "{tag}: inline RayQuery ops"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: Reservoir StructuredBuffer / RWStructuredBuffer"
        );
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: GI output write");
    }

    let (pbr_pre, pbr_opt) =
        lower_and_audit("ps_6_6_pbr_clearcoat_aniso_sss.dxil", WaveTarget::Wave64);
    let (_pbr_w32_pre, _pbr_w32_opt) =
        lower_and_audit("ps_6_6_pbr_clearcoat_aniso_sss.dxil", WaveTarget::Wave32);
    for (tag, words) in [("pbr_pre", &pbr_pre), ("pbr_opt", &pbr_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: PBR texture & SSS LUT sampling"
        );
        assert!(
            has_ext_inst(&insts, GLSL_SQRT),
            "{tag}: anisotropic aspect/normalize sqrt"
        );
    }

    let (hair_pre, hair_opt) =
        lower_and_audit("cs_6_6_hair_strand_solver.dxil", WaveTarget::Wave64);
    let (_hair_w32_pre, _hair_w32_opt) =
        lower_and_audit("cs_6_6_hair_strand_solver.dxil", WaveTarget::Wave32);
    for (tag, words) in [("hair_pre", &hair_pre), ("hair_opt", &hair_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: groupshared hair strand nodes"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: XPBD solver barriers"
        );
        assert!(
            has_op(&insts, OP_LOOP_MERGE),
            "{tag}: solver sub-iterations"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: HairNode RWStructuredBuffer"
        );
    }

    let (dec_pre, dec_opt) =
        lower_and_audit("ps_6_6_deferred_decal_project.dxil", WaveTarget::Wave64);
    let (_dec_w32_pre, _dec_w32_opt) =
        lower_and_audit("ps_6_6_deferred_decal_project.dxil", WaveTarget::Wave32);
    for (tag, words) in [("dec_pre", &dec_pre), ("dec_opt", &dec_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_op(&insts, OP_KILL) || has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION_EXT),
            "{tag}: OBB clip discard"
        );
        assert!(
            (has_op(&insts, OP_DPDX)
                || has_op(&insts, OP_DPDX_COARSE)
                || has_op(&insts, OP_DPDX_FINE))
                && (has_op(&insts, OP_DPDY)
                    || has_op(&insts, OP_DPDY_COARSE)
                    || has_op(&insts, OP_DPDY_FINE)),
            "{tag}: analytical decal UV derivatives"
        );
        assert!(
            has_image_sample_grad(&insts),
            "{tag}: SampleGrad decal texture projection"
        );
        let mrt_locs = collect_interface_locations(&insts, STORAGE_CLASS_OUTPUT);
        assert!(
            mrt_locs.contains(&0) && mrt_locs.contains(&1) && mrt_locs.contains(&2),
            "{tag}: expected 3 MRT outputs (SV_Target0..2), got {mrt_locs:?}"
        );
    }
}

#[test]
fn entry930_aces_svt_particles_clouds_and_pcss_conformance() {
    let (aces_pre, aces_opt) = lower_and_audit("cs_6_6_aces_lut3d_postfx.dxil", WaveTarget::Wave64);
    let (_aces_w32_pre, _aces_w32_opt) =
        lower_and_audit("cs_6_6_aces_lut3d_postfx.dxil", WaveTarget::Wave32);
    for (tag, words) in [("aces_pre", &aces_pre), ("aces_opt", &aces_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_image_dim(&insts, DIM_3D), "{tag}: Texture3D LUT3D");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: LUT3D / bloom SampleLevel"
        );
        assert!(has_op(&insts, OP_IMAGE_FETCH), "{tag}: HDR Load");
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: LDR RWTexture2D store"
        );
    }

    let (svt_pre, svt_opt) = lower_and_audit("ps_6_6_svt_page_feedback.dxil", WaveTarget::Wave64);
    let (_svt_w32_pre, _svt_w32_opt) =
        lower_and_audit("ps_6_6_svt_page_feedback.dxil", WaveTarget::Wave32);
    for (tag, words) in [("svt_pre", &svt_pre), ("svt_opt", &svt_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_image_sample_grad(&insts),
            "{tag}: physical atlas SampleGrad"
        );
        assert!(has_op(&insts, OP_IMAGE_FETCH), "{tag}: page table Load");
        assert!(
            has_op(&insts, OP_ATOMIC_U_MIN) || has_op(&insts, OP_ATOMIC_S_MIN),
            "{tag}: InterlockedMin SVT page feedback"
        );
        assert!(
            has_ext_inst(&insts, GLSL_LOG2) && has_ext_inst(&insts, GLSL_EXP2),
            "{tag}: mip calculation log2/exp2"
        );
    }

    let (sort_pre, sort_opt) =
        lower_and_audit("cs_6_6_particle_bitonic_sort.dxil", WaveTarget::Wave64);
    let (_sort_w32_pre, _sort_w32_opt) =
        lower_and_audit("cs_6_6_particle_bitonic_sort.dxil", WaveTarget::Wave32);
    for (tag, words) in [("sort_pre", &sort_pre), ("sort_opt", &sort_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: groupshared bitonic arrays"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: bitonic stage barriers"
        );
        assert!(has_op(&insts, OP_LOOP_MERGE), "{tag}: bitonic loops");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: ParticleKey RWStructuredBuffer"
        );
    }

    let (cld_pre, cld_opt) =
        lower_and_audit("cs_6_6_volumetric_cloud_raymarch.dxil", WaveTarget::Wave64);
    let (_cld_w32_pre, _cld_w32_opt) =
        lower_and_audit("cs_6_6_volumetric_cloud_raymarch.dxil", WaveTarget::Wave32);
    for (tag, words) in [("cld_pre", &cld_pre), ("cld_opt", &cld_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_image_dim(&insts, DIM_3D),
            "{tag}: Texture3D cloud shape/detail noise"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: 3D cloud SampleLevel"
        );
        assert!(
            has_ext_inst(&insts, GLSL_EXP2),
            "{tag}: Beer-Powder exponential transmittance"
        );
        assert!(has_op(&insts, OP_LOOP_MERGE), "{tag}: cloud raymarch loop");
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: cloud RGBA output");
    }

    let (pcss_pre, pcss_opt) = lower_and_audit("ps_6_6_pcss_soft_shadows.dxil", WaveTarget::Wave64);
    let (_pcss_w32_pre, _pcss_w32_opt) =
        lower_and_audit("ps_6_6_pcss_soft_shadows.dxil", WaveTarget::Wave32);
    for (tag, words) in [("pcss_pre", &pcss_pre), ("pcss_opt", &pcss_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: blocker search SampleLevel"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD)
                || has_op(&insts, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
            "{tag}: PCSS SampleCmpLevelZero depth comparison"
        );
        assert!(
            has_ext_inst(&insts, GLSL_SIN) && has_ext_inst(&insts, GLSL_COS),
            "{tag}: rotated Poisson disk sincos"
        );
    }
}

#[test]
fn entry930_meshlet_as_ms_lineadj_gs_and_dxr11_multi_hitgroup() {
    let (as_pre, as_opt) =
        lower_and_audit("as_6_6_quantized_meshlet_cull.dxil", WaveTarget::Wave64);
    let (_as_w32_pre, _as_w32_opt) =
        lower_and_audit("as_6_6_quantized_meshlet_cull.dxil", WaveTarget::Wave32);
    for (tag, words) in [("as_pre", &as_pre), ("as_opt", &as_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_TASK_EXT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: GroupNonUniformBallot"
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

    let (ms_pre, ms_opt) =
        lower_and_audit("ms_6_6_quantized_meshlet_decode.dxil", WaveTarget::Wave64);
    let (_ms_w32_pre, _ms_w32_opt) =
        lower_and_audit("ms_6_6_quantized_meshlet_decode.dxil", WaveTarget::Wave32);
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

    let (gs_pre, gs_opt) = lower_and_audit("gs_6_6_ribbon_lineadj.dxil", WaveTarget::Wave64);
    let (_gs_w32_pre, _gs_w32_opt) =
        lower_and_audit("gs_6_6_ribbon_lineadj.dxil", WaveTarget::Wave32);
    for (tag, words) in [("gs_pre", &gs_pre), ("gs_opt", &gs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GEOMETRY), "{tag}");
        assert!(has_cap(&insts, CAP_GEOMETRY), "{tag}: Geometry capability");
        assert!(
            has_exec_mode(&insts, EXEC_MODE_INPUT_LINES_ADJACENCY),
            "{tag}: InputLinesAdjacency for lineadj"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLE_STRIP),
            "{tag}: OutputTriangleStrip"
        );
        assert!(
            has_op(&insts, OP_EMIT_VERTEX) && has_op(&insts, OP_END_PRIMITIVE),
            "{tag}: EmitVertex / EndPrimitive"
        );
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: SV_Position");
    }

    // Multi-HitGroup DXR 1.1 Library (6 exports across Wave64 and Wave32)
    let dxr_bytes = load_fixture("lib_6_6_dxr11_multi_hitgroup.dxil");
    let dxr_entries =
        inspect_dxil_library_entries(&dxr_bytes).expect("inspect DXR 1.1 multi-hitgroup library");
    assert_eq!(
        dxr_entries.len(),
        6,
        "expected 6 DXR exports (RayGen, 2 ClosestHit, AnyHit, 2 Miss), got {dxr_entries:?}"
    );
    let no_local = BTreeMap::new();
    for (export_name, expected_stage, expected_model) in [
        (
            "MultiHgRayGen",
            ShaderStage::RayGeneration,
            EXEC_MODEL_RAY_GENERATION_KHR,
        ),
        (
            "OpaqueClosestHit",
            ShaderStage::ClosestHit,
            EXEC_MODEL_CLOSEST_HIT_KHR,
        ),
        (
            "AlphaTestAnyHit",
            ShaderStage::AnyHit,
            EXEC_MODEL_ANY_HIT_KHR,
        ),
        (
            "GlassClosestHit",
            ShaderStage::ClosestHit,
            EXEC_MODEL_CLOSEST_HIT_KHR,
        ),
        ("PrimaryMiss", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
        ("ShadowMiss", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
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
            run_external_spirv_val(&format!("dxr_{export_name}_{wave:?}_pre"), &pre);

            let (opt1, _) = optimize_spirv_with_stats(pre.clone())
                .unwrap_or_else(|e| panic!("spv_opt failed for {export_name}: {e}"));
            validate_spirv(&opt1).unwrap_or_else(|e| {
                panic!("internal validate_spirv post-opt failed for {export_name}: {e}")
            });
            run_external_spirv_val(&format!("dxr_{export_name}_{wave:?}_post"), &opt1);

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
                        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: g_out store");
                    }
                    ShaderStage::ClosestHit => {
                        assert!(
                            has_storage_class_var(&insts, SC_INCOMING_RAY_PAYLOAD_KHR),
                            "{tag}: IncomingRayPayloadKHR"
                        );
                        assert!(
                            has_storage_class_var(&insts, SC_HIT_ATTRIBUTE_KHR),
                            "{tag}: HitAttributeKHR"
                        );
                    }
                    ShaderStage::AnyHit => {
                        assert!(
                            has_op(&insts, OP_IGNORE_INTERSECTION_KHR),
                            "{tag}: OpIgnoreIntersectionKHR"
                        );
                        assert!(
                            has_storage_class_var(&insts, SC_HIT_ATTRIBUTE_KHR),
                            "{tag}: HitAttributeKHR"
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
}

#[test]
fn entry930_rdna2_rdna4_wave_cache_and_subgroup_audit() {
    let (_as_pre, as_opt) =
        lower_and_audit("as_6_6_quantized_meshlet_cull.dxil", WaveTarget::Wave64);
    let as_bytes = load_fixture("as_6_6_quantized_meshlet_cull.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry930_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");

    // RDNA2 (0x73BF) & RDNA4 (0x7550) Wave32 vs Wave64 key separation
    let key_rdna4_w32 = ShaderCacheBytesKeyInput {
        source_tag: "as_6_6_quantized_meshlet_cull.dxil",
        source_bytes: &as_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry930-audit",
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
        .load_or_compile_bytes("meshlet_cull_w64", &key_rdna4_w64, None, || {
            let report = validate_spirv(&as_opt)?;
            Ok((as_opt.len(), as_opt.clone(), report))
        })
        .expect("cache miss");
    assert!(!miss.cache_hit);
    let hit = cache
        .load_or_compile_bytes("meshlet_cull_w64", &key_rdna4_w64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit");
    assert!(hit.cache_hit);
    assert_eq!(hit.spirv_words, as_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry930_rdna2_rdna4_wave_audit",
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
        run_external_spirv_val(&format!("rdna_ir_{target:?}"), &spv.words);
    }
}

#[test]
fn entry930_fuzz_1000_restir_svt_clouds_pcss_dxr_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry930_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(ALL_FIXTURES.len());
            let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(SINGLE_ENTRY_FIXTURES.len() + 6);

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
            let dxr_bytes = load_fixture("lib_6_6_dxr11_multi_hitgroup.dxil");
            let no_local = BTreeMap::new();
            for export_name in [
                "MultiHgRayGen",
                "OpaqueClosestHit",
                "AlphaTestAnyHit",
                "GlassClosestHit",
                "PrimaryMiss",
                "ShadowMiss",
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
            assert_eq!(spv_corpus.len(), SINGLE_ENTRY_FIXTURES.len() + 6);

            let mut state: u64 = 0x9300_DEAD_BEEF_1337;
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

            // 750 DXIL mutations -> parse -> PSV0 -> reflection -> lower -> spv_opt -> validate_spirv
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
                    let _ = parse_dxbc_root_signature(&buf);
                    let _ = extract_dxil_spirv_bindings_and_wg(&container);
                    let wave = if case_idx % 2 == 0 {
                        WaveTarget::Wave64
                    } else {
                        WaveTarget::Wave32
                    };
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz930", wave, None) {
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
                "entry930 fuzz complete (1 MiB stack): dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB stack fuzzer thread");

    handle
        .join()
        .expect("1 MiB stack fuzzer thread panicked or overflowed stack");
}
