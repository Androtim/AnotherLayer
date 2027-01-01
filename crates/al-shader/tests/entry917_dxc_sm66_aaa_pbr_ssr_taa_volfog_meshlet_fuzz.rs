//! Entry #917 integration tests:
//! 1. 13 real Microsoft DXC SM6.6 AAA rendering pipeline shader fixtures
//!    (`tests/fixtures/entry917/*.dxil`):
//!    - `vs_6_6_pbr_gbuffer.dxil`:
//!      PBR G-Buffer Vertex Shader with 4-bone skinning, TBN transform, and velocity clips.
//!    - `ps_6_6_pbr_gbuffer_4mrt.dxil`:
//!      4-MRT PBR G-Buffer Pixel Shader with alpha-test `clip`, TBN normal mapping, ORM, and velocity.
//!    - `ps_6_6_deferred_ggx_ibl_csm.dxil`:
//!      Deferred Cook-Torrance GGX PBR + `TextureCube` IBL + 4-cascade CSM `SampleCmpLevelZero` PS.
//!    - `cs_6_6_hiz_ssr.dxil`:
//!      Hi-Z Screen-Space Reflections compute (`WaveActiveMin`/`WaveActiveMax` + `RWTexture2D`).
//!    - `cs_6_6_clustered_light_culling.dxil`:
//!      Clustered Light Culling compute (sphere-vs-AABB test + `groupshared` `InterlockedAdd` compaction).
//!    - `cs_6_6_taa_resolve_ycocg_bicubic.dxil`:
//!      TAA Resolve compute (3x3 YCoCg variance clamp + 5-tap Catmull-Rom bicubic history).
//!    - `cs_6_6_gpu_skinning_morph.dxil`:
//!      GPU Skinning + Morph-Target compute (`ByteAddressBuffer` 3x4 matrix palette + `RWByteAddressBuffer`).
//!    - `cs_6_6_volfog_froxel_scatter_integrate.dxil`:
//!      Volumetric Fog 3D Froxel Scattering + Integration compute (`Texture3D` trilinear + `RWTexture3D`).
//!    - `ps_6_6_atmospheric_sky_lut.dxil`:
//!      Atmospheric Sky Rayleigh/Mie Scattering LUT Pixel Shader.
//!    - `cs_6_6_hiz_occlusion_indirect_cull.dxil`:
//!      GPU Frustum + Hi-Z Occlusion Culling -> `DrawIndexedInstancedIndirect` args compute.
//!    - `as_6_6_meshlet_cull.dxil`:
//!      Meshlet Culling Amplification Shader (`WavePrefixCountBits`/`WaveActiveCountBits` + `DispatchMesh`).
//!    - `ms_6_6_meshlet_packed_indices.dxil`:
//!      Packed-Index Mesh Shader (`in payload`, `SetMeshOutputCounts`, `SV_PrimitiveID`, `SV_CullPrimitive`).
//!    - `cs_6_6_rayquery_rtao_reflections.dxil`:
//!      Inline `RayQuery` RTAO (4 Halton cosine-hemisphere rays) + glossy reflection compute.
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt across Wave64 and Wave32),
//!    VS->PS and AS->MS stage linkage audits, and RDNA2/RDNA4 compatibility audit.
//! 3. Fast deterministic 1,000-case mutation/boundary fuzzer executed strictly inside
//!    an explicit 1 MiB thread stack (without `RUST_MIN_STACK`).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use std::thread;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{
    lower_dxbc_to_spirv, parse_dxbc_container, parse_dxbc_root_signature, parse_psv0_payload,
};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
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
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_WRITE: u16 = 99;
const OP_BITCAST: u16 = 124;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// GLSL.std.450 extended instructions
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;

// SPIR-V capabilities
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Image Dims
const DIM_3D: u32 = 2;
const DIM_CUBE: u32 = 3;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_OUTPUT: u32 = 3;
const STORAGE_CLASS_WORKGROUP: u32 = 4;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const AAA_FIXTURES: &[&str] = &[
    "vs_6_6_pbr_gbuffer.dxil",
    "ps_6_6_pbr_gbuffer_4mrt.dxil",
    "ps_6_6_deferred_ggx_ibl_csm.dxil",
    "cs_6_6_hiz_ssr.dxil",
    "cs_6_6_clustered_light_culling.dxil",
    "cs_6_6_taa_resolve_ycocg_bicubic.dxil",
    "cs_6_6_gpu_skinning_morph.dxil",
    "cs_6_6_volfog_froxel_scatter_integrate.dxil",
    "ps_6_6_atmospheric_sky_lut.dxil",
    "cs_6_6_hiz_occlusion_indirect_cull.dxil",
    "as_6_6_meshlet_cull.dxil",
    "ms_6_6_meshlet_packed_indices.dxil",
    "cs_6_6_rayquery_rtao_reflections.dxil",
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
        *op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILT_IN)
            && ops.get(2).copied() == Some(builtin)
    })
}

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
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
        "al_entry917_{}_{}.spv",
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
        .join("entry917")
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
fn entry917_pbr_gbuffer_vs_ps_linkage_and_deferred_ggx_ibl_csm() {
    let (vs_pre, vs_opt) = lower_and_audit("vs_6_6_pbr_gbuffer.dxil", WaveTarget::Wave64);
    let (_vs_w32_pre, _vs_w32_opt) = lower_and_audit("vs_6_6_pbr_gbuffer.dxil", WaveTarget::Wave32);
    for (tag, words) in [("vs_pre", &vs_pre), ("vs_opt", &vs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_VERTEX), "{tag}");
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: Position");
        let out_locs = collect_interface_locations(&insts, STORAGE_CLASS_OUTPUT);
        assert!(
            out_locs.len() >= 6,
            "{tag}: expected >= 6 VS output locations, got {out_locs:?}"
        );
    }

    let (ps_pre, ps_opt) = lower_and_audit("ps_6_6_pbr_gbuffer_4mrt.dxil", WaveTarget::Wave64);
    let (_ps_w32_pre, _ps_w32_opt) =
        lower_and_audit("ps_6_6_pbr_gbuffer_4mrt.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_opt", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION) || has_op(&insts, OP_KILL),
            "{tag}: alpha-test clip must emit OpDemoteToHelperInvocation or OpKill"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: G-Buffer texture sampling"
        );
        let mrt_locs = collect_interface_locations(&insts, STORAGE_CLASS_OUTPUT);
        for mrt in 0..4u32 {
            assert!(
                mrt_locs.contains(&mrt),
                "{tag}: missing SV_Target{mrt} output location in {mrt_locs:?}"
            );
        }
    }

    // VS -> PS stage linkage audit: every PS input location must be written by VS.
    let vs_outs = collect_interface_locations(&decode_spv_insts(&vs_opt), STORAGE_CLASS_OUTPUT);
    let ps_ins = collect_interface_locations(&decode_spv_insts(&ps_opt), STORAGE_CLASS_INPUT);
    assert!(
        !ps_ins.is_empty(),
        "PS must have interpolated input locations"
    );
    for loc in &ps_ins {
        assert!(
            vs_outs.contains(loc),
            "VS->PS stage linkage mismatch: PS input location {loc} not in VS outputs {vs_outs:?}"
        );
    }

    let (def_pre, def_opt) =
        lower_and_audit("ps_6_6_deferred_ggx_ibl_csm.dxil", WaveTarget::Wave64);
    let (_def_w32_pre, _def_w32_opt) =
        lower_and_audit("ps_6_6_deferred_ggx_ibl_csm.dxil", WaveTarget::Wave32);
    for (tag, words) in [("def_pre", &def_pre), ("def_opt", &def_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: 4-cascade CSM SampleCmpLevelZero"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: IBL / G-Buffer SampleLevel"
        );
        assert!(
            has_image_dim(&insts, DIM_CUBE),
            "{tag}: TextureCube IBL irradiance/prefilter"
        );
    }
}

#[test]
fn entry917_hiz_ssr_clustered_culling_taa_and_gpu_skinning() {
    let (ssr_pre, ssr_opt) = lower_and_audit("cs_6_6_hiz_ssr.dxil", WaveTarget::Wave64);
    let (_ssr_w32_pre, _ssr_w32_opt) = lower_and_audit("cs_6_6_hiz_ssr.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ssr_pre", &ssr_pre), ("ssr_opt", &ssr_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: GroupNonUniformArithmetic"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MIN),
            "{tag}: WaveActiveMin"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MAX),
            "{tag}: WaveActiveMax"
        );
        assert!(has_op(&insts, OP_IMAGE_FETCH), "{tag}: Hi-Z depth Load");
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: RWTexture2D store");
    }

    let (cl_pre, cl_opt) =
        lower_and_audit("cs_6_6_clustered_light_culling.dxil", WaveTarget::Wave64);
    let (_cl_w32_pre, _cl_w32_opt) =
        lower_and_audit("cs_6_6_clustered_light_culling.dxil", WaveTarget::Wave32);
    for (tag, words) in [("cl_pre", &cl_pre), ("cl_opt", &cl_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: groupshared compaction buffer"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: GroupMemoryBarrierWithGroupSync"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD),
            "{tag}: InterlockedAdd compaction"
        );
    }

    let (taa_pre, taa_opt) =
        lower_and_audit("cs_6_6_taa_resolve_ycocg_bicubic.dxil", WaveTarget::Wave64);
    let (_taa_w32_pre, _taa_w32_opt) =
        lower_and_audit("cs_6_6_taa_resolve_ycocg_bicubic.dxil", WaveTarget::Wave32);
    for (tag, words) in [("taa_pre", &taa_pre), ("taa_opt", &taa_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_FETCH),
            "{tag}: 3x3 neighborhood Load"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: 5-tap Catmull-Rom bicubic SampleLevel"
        );
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: resolved output store"
        );
    }

    let (sk_pre, sk_opt) = lower_and_audit("cs_6_6_gpu_skinning_morph.dxil", WaveTarget::Wave64);
    let (_sk_w32_pre, _sk_w32_opt) =
        lower_and_audit("cs_6_6_gpu_skinning_morph.dxil", WaveTarget::Wave32);
    for (tag, words) in [("sk_pre", &sk_pre), ("sk_opt", &sk_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: ByteAddressBuffer / RWByteAddressBuffer"
        );
        assert!(
            has_op(&insts, OP_BITCAST),
            "{tag}: asfloat/asuint bitcasts for ByteAddressBuffer"
        );
    }
}

#[test]
fn entry917_volfog_sky_lut_hiz_occlusion_meshlet_linkage_and_rayquery() {
    let (vf_pre, vf_opt) = lower_and_audit(
        "cs_6_6_volfog_froxel_scatter_integrate.dxil",
        WaveTarget::Wave64,
    );
    let (_vf_w32_pre, _vf_w32_opt) = lower_and_audit(
        "cs_6_6_volfog_froxel_scatter_integrate.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("vf_pre", &vf_pre), ("vf_opt", &vf_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_image_dim(&insts, DIM_3D),
            "{tag}: Texture3D / RWTexture3D froxel volume"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: Texture3D trilinear SampleLevel"
        );
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: RWTexture3D store");
    }

    let (sky_pre, sky_opt) = lower_and_audit("ps_6_6_atmospheric_sky_lut.dxil", WaveTarget::Wave64);
    let (_sky_w32_pre, _sky_w32_opt) =
        lower_and_audit("ps_6_6_atmospheric_sky_lut.dxil", WaveTarget::Wave32);
    for (tag, words) in [("sky_pre", &sky_pre), ("sky_opt", &sky_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_ext_inst(&insts, GLSL_EXP2) && has_ext_inst(&insts, GLSL_LOG2),
            "{tag}: atmospheric transmittance exp2/log2 math"
        );
        assert!(
            has_ext_inst(&insts, GLSL_SQRT),
            "{tag}: ray-sphere intersection sqrt"
        );
    }

    let (occ_pre, occ_opt) = lower_and_audit(
        "cs_6_6_hiz_occlusion_indirect_cull.dxil",
        WaveTarget::Wave64,
    );
    let (_occ_w32_pre, _occ_w32_opt) = lower_and_audit(
        "cs_6_6_hiz_occlusion_indirect_cull.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("occ_pre", &occ_pre), ("occ_opt", &occ_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: Hi-Z pyramid SampleLevel"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD),
            "{tag}: indirect draw counter InterlockedAdd"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: indirect draw args RWByteAddressBuffer"
        );
    }

    let (as_pre, as_opt) = lower_and_audit("as_6_6_meshlet_cull.dxil", WaveTarget::Wave64);
    let (_as_w32_pre, _as_w32_opt) =
        lower_and_audit("as_6_6_meshlet_cull.dxil", WaveTarget::Wave32);
    for (tag, words) in [("as_pre", &as_pre), ("as_opt", &as_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_TASK_EXT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: GroupNonUniformBallot for WavePrefixCountBits"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT)
                || has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: wave ballot compaction"
        );
        assert!(
            has_op(&insts, OP_EMIT_MESH_TASKS_EXT),
            "{tag}: OpEmitMeshTasksEXT"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT),
            "{tag}: TaskPayloadWorkgroupEXT for AS->MS linkage"
        );
    }

    let (ms_pre, ms_opt) =
        lower_and_audit("ms_6_6_meshlet_packed_indices.dxil", WaveTarget::Wave64);
    let (_ms_w32_pre, _ms_w32_opt) =
        lower_and_audit("ms_6_6_meshlet_packed_indices.dxil", WaveTarget::Wave32);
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
            "{tag}: OpSetMeshOutputsEXT"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT),
            "{tag}: TaskPayloadWorkgroupEXT for AS->MS linkage"
        );
        assert!(
            has_decoration(&insts, DEC_PER_PRIMITIVE_EXT),
            "{tag}: PerPrimitiveEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_PRIMITIVE_EXT),
            "{tag}: BuiltIn::CullPrimitiveEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_ID),
            "{tag}: BuiltIn::PrimitiveId"
        );
    }

    let (rq_pre, rq_opt) =
        lower_and_audit("cs_6_6_rayquery_rtao_reflections.dxil", WaveTarget::Wave64);
    let (_rq_w32_pre, _rq_w32_opt) =
        lower_and_audit("cs_6_6_rayquery_rtao_reflections.dxil", WaveTarget::Wave32);
    for (tag, words) in [("rq_pre", &rq_pre), ("rq_opt", &rq_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_RAY_QUERY_KHR), "{tag}: RayQueryKHR");
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: OpRayQueryInitializeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
            "{tag}: OpRayQueryGetIntersectionTypeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_T_KHR),
            "{tag}: OpRayQueryGetIntersectionTKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR),
            "{tag}: OpRayQueryGetIntersectionBarycentricsKHR"
        );
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: RWTexture2D store");
    }
}

#[test]
fn entry917_rdna2_rdna4_wave_cache_and_subgroup_audit() {
    // Verify LocalShaderCache separates Wave32 (RDNA2/RDNA4 native) vs Wave64 keys
    let (_ssr_pre, ssr_opt) = lower_and_audit("cs_6_6_hiz_ssr.dxil", WaveTarget::Wave64);
    let ssr_bytes = load_fixture("cs_6_6_hiz_ssr.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry917_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");

    // RDNA2 (0x73BF) & RDNA4 (0x7550) Wave32 vs Wave64 key separation
    let key_rdna4_w32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_hiz_ssr.dxil",
        source_bytes: &ssr_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry917-audit",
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
        .load_or_compile_bytes("ssr_w64", &key_rdna4_w64, None, || {
            let report = validate_spirv(&ssr_opt)?;
            Ok((ssr_opt.len(), ssr_opt.clone(), report))
        })
        .expect("cache miss");
    assert!(!miss.cache_hit);
    let hit = cache
        .load_or_compile_bytes("ssr_w64", &key_rdna4_w64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit");
    assert!(hit.cache_hit);
    assert_eq!(hit.spirv_words, ssr_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry917_rdna2_rdna4_wave_audit",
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
fn entry917_fuzz_1000_aaa_dxil_spv_opt_validator_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry917_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(AAA_FIXTURES.len());
            let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(AAA_FIXTURES.len());

            for &name in AAA_FIXTURES {
                let bytes = load_fixture(name);
                let c = parse_dxbc_container(&bytes).expect("seed parse");
                let lowered =
                    lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
                dxil_corpus.push(bytes);
                spv_corpus.push(lowered.spirv.words);
            }

            assert_eq!(dxil_corpus.len(), AAA_FIXTURES.len());
            assert_eq!(spv_corpus.len(), AAA_FIXTURES.len());

            let mut state: u64 = 0x9170_DEAD_BEEF_4242;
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
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz917", wave, None) {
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
                "entry917 fuzz complete (1 MiB stack): dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB stack fuzzer thread");

    handle
        .join()
        .expect("1 MiB stack fuzzer thread panicked or overflowed stack");
}
