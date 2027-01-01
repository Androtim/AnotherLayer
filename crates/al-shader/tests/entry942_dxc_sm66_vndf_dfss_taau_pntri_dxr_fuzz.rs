//! Entry #942 integration tests:
//! 1. 14 real Microsoft DXC SM6.6 engine workload shader fixtures
//!    (`tests/fixtures/entry942/*.dxil`):
//!    - `cs_6_6_ggx_vndf_ssr.dxil`:
//!      GGX VNDF Stochastic Screen-Space Reflections compute shader using Eric Heitz
//!      visible-normal distribution sampling, view-space ray marching, and G-buffer
//!      depth/radiance lookup into `RWTexture2D`.
//!    - `ps_6_6_terrain_8layer_splat.dxil`:
//!      8-Layer height-blended terrain splatting pixel shader reading dual RGBA splat
//!      weight maps and `Texture2DArray` albedo/height + normal/roughness arrays with
//!      explicit `ddx`/`ddy` `SampleGrad`.
//!    - `cs_6_6_multigrid_fluid_3d.dxil`:
//!      3D Multigrid Red-Black Gauss-Seidel pressure Poisson relaxation compute kernel
//!      with a `6x6x6` `groupshared` halo tile, `GroupMemoryBarrierWithGroupSync`,
//!      `RWTexture3D` write, and `WaveActiveSum` + `InterlockedAdd` residual reduction.
//!    - `vs_6_6_vtf_crowd_skinning.dxil`:
//!      Vertex Texture Fetch (VTF) instanced crowd skinning vertex shader reading 3x4
//!      baked animation bone rows from `Texture2D` indexed by `SV_InstanceID` and
//!      per-agent `StructuredBuffer`.
//!    - `cs_6_6_sdf_soft_shadows_3d.dxil`:
//!      3D Signed Distance Field (SDF) sphere-traced soft shadows compute shader
//!      sampling a `Texture3D` global SDF volume with improved penumbra estimation.
//!    - `cs_6_6_taau_temporal_upscale.dxil`:
//!      Temporal Anti-Aliasing Upscaling (TAAU) compute shader with 3x3 YCoCg variance
//!      clipping, motion-vector reprojection, and 5-tap Catmull-Rom bicubic history
//!      resampling.
//!    - `as_6_6_quadtree_terrain_cull.dxil` + `ms_6_6_quadtree_terrain_gen.dxil`:
//!      Quadtree Terrain Meshlet Amplification + Mesh Shader pair: frustum & LOD
//!      culling with `WavePrefixCountBits`/`WaveActiveCountBits` + `DispatchMesh`,
//!      paired with `SetMeshOutputCounts`, heightmap displacement, and 5x5 terrain
//!      meshlet generation.
//!    - `cs_6_6_spatial_hash_grid.dxil`:
//!      3D spatial hash grid compute shader hashing particle coordinates into prime
//!      XOR buckets with `InterlockedExchange` linked-list insertion and
//!      `InterlockedAdd` cell counting.
//!    - `ps_6_6_eye_skin_sss_pbr.dxil`:
//!      Eye/Skin pre-integrated Subsurface Scattering (SSS) PBR pixel shader with
//!      cornea parallax refraction, curvature-based SSS LUT sampling, transmission
//!      attenuation, and dual-lobe GGX specular.
//!    - `gs_6_6_polyline_miter.dxil`:
//!      Polyline miter Geometry Shader (`lineadj` -> `TriangleStream`) computing
//!      screen-space miter normals with bevel clamping and edge AA distance.
//!    - `hs_6_6_pn_triangles.dxil` + `ds_6_6_pn_triangles.dxil`:
//!      PN-Triangles curved tessellation Hull + Domain Shader pair (`tri`,
//!      `fractional_odd`, `triangle_cw`) computing Vlachos cubic Bezier surface and
//!      quadratic normal control points with displacement mapping.
//!    - `lib_6_6_dxr11_multibounce_gi.dxil`:
//!      Multi-Bounce GI DXR 1.1 library exporting 5 shaders (`MultiBounceGIRayGen`,
//!      `DiffuseBounceClosestHit`, `AlphaCutoutAnyHit`, `SkyDomeMiss`,
//!      `ShadowRayMiss`).
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt across Wave64 and
//!    Wave32), and RDNA2/RDNA4 compatibility audit.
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
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_WRITE: u16 = 99;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_FWIDTH_FINE: u16 = 212;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_FWIDTH_COARSE: u16 = 215;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_LOOP_MERGE: u16 = 246;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// GLSL.std.450 extended instructions
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP: u32 = 27;
const GLSL_EXP2: u32 = 29;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;

// SPIR-V capabilities
const CAP_TESSELLATION: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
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
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_INPUT_LINES_ADJACENCY: u32 = 21;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const STORAGE_CLASS_WORKGROUP: u32 = 4;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_INSTANCE_INDEX: u32 = 43;

// Image Dim
const DIM_2D: u32 = 1;
const DIM_3D: u32 = 2;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const SINGLE_ENTRY_FIXTURES: &[&str] = &[
    "cs_6_6_ggx_vndf_ssr.dxil",
    "ps_6_6_terrain_8layer_splat.dxil",
    "cs_6_6_multigrid_fluid_3d.dxil",
    "vs_6_6_vtf_crowd_skinning.dxil",
    "cs_6_6_sdf_soft_shadows_3d.dxil",
    "cs_6_6_taau_temporal_upscale.dxil",
    "as_6_6_quadtree_terrain_cull.dxil",
    "ms_6_6_quadtree_terrain_gen.dxil",
    "cs_6_6_spatial_hash_grid.dxil",
    "ps_6_6_eye_skin_sss_pbr.dxil",
    "gs_6_6_polyline_miter.dxil",
    "hs_6_6_pn_triangles.dxil",
    "ds_6_6_pn_triangles.dxil",
];

const ALL_FIXTURES: &[&str] = &[
    "cs_6_6_ggx_vndf_ssr.dxil",
    "ps_6_6_terrain_8layer_splat.dxil",
    "cs_6_6_multigrid_fluid_3d.dxil",
    "vs_6_6_vtf_crowd_skinning.dxil",
    "cs_6_6_sdf_soft_shadows_3d.dxil",
    "cs_6_6_taau_temporal_upscale.dxil",
    "as_6_6_quadtree_terrain_cull.dxil",
    "ms_6_6_quadtree_terrain_gen.dxil",
    "cs_6_6_spatial_hash_grid.dxil",
    "ps_6_6_eye_skin_sss_pbr.dxil",
    "gs_6_6_polyline_miter.dxil",
    "hs_6_6_pn_triangles.dxil",
    "ds_6_6_pn_triangles.dxil",
    "lib_6_6_dxr11_multibounce_gi.dxil",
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

fn has_image_dim_arrayed(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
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
        "al_entry942_{}_{}_{}.spv",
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
        .join("entry942")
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
fn entry942_ssr_terrain_splat_fluid_and_vtf_skinning_conformance() {
    let (ssr_pre, ssr_opt) = lower_and_audit("cs_6_6_ggx_vndf_ssr.dxil", WaveTarget::Wave64);
    let (_ssr_w32_pre, _ssr_w32_opt) =
        lower_and_audit("cs_6_6_ggx_vndf_ssr.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ssr_pre", &ssr_pre), ("ssr_opt", &ssr_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_op(&insts, OP_IMAGE_FETCH), "{tag}: G-buffer Load");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: SSR SampleLevel"
        );
        assert!(
            has_ext_inst(&insts, GLSL_SIN) && has_ext_inst(&insts, GLSL_COS),
            "{tag}: VNDF azimuth sin/cos"
        );
        assert!(
            has_ext_inst(&insts, GLSL_SQRT) || has_ext_inst(&insts, GLSL_INVERSE_SQRT),
            "{tag}: VNDF sqrt/rsqrt"
        );
        assert!(has_op(&insts, OP_LOOP_MERGE), "{tag}: SSR raymarch loop");
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: SSR output write");
    }

    let (splat_pre, splat_opt) =
        lower_and_audit("ps_6_6_terrain_8layer_splat.dxil", WaveTarget::Wave64);
    let (_splat_w32_pre, _splat_w32_opt) =
        lower_and_audit("ps_6_6_terrain_8layer_splat.dxil", WaveTarget::Wave32);
    for (tag, words) in [("splat_pre", &splat_pre), ("splat_opt", &splat_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_image_dim_arrayed(&insts, DIM_2D, 1),
            "{tag}: Texture2DArray terrain layers"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: splat weight map Sample"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: layer SampleGrad"
        );
        assert!(
            (has_op(&insts, OP_DPDX)
                || has_op(&insts, OP_DPDX_COARSE)
                || has_op(&insts, OP_DPDX_FINE))
                && (has_op(&insts, OP_DPDY)
                    || has_op(&insts, OP_DPDY_COARSE)
                    || has_op(&insts, OP_DPDY_FINE)),
            "{tag}: explicit ddx/ddy derivatives"
        );
    }

    let (fluid_pre, fluid_opt) =
        lower_and_audit("cs_6_6_multigrid_fluid_3d.dxil", WaveTarget::Wave64);
    let (_fluid_w32_pre, _fluid_w32_opt) =
        lower_and_audit("cs_6_6_multigrid_fluid_3d.dxil", WaveTarget::Wave32);
    for (tag, words) in [("fluid_pre", &fluid_pre), ("fluid_opt", &fluid_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_image_dim(&insts, DIM_3D), "{tag}: 3D pressure volume");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: groupshared 6x6x6 halo tile"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: halo tile barrier"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: GroupNonUniformArithmetic for WaveActiveSum"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_ADD),
            "{tag}: WaveActiveSum residual"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD),
            "{tag}: InterlockedAdd residual accumulation"
        );
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: RWTexture3D pressure write"
        );
    }

    let (vtf_pre, vtf_opt) = lower_and_audit("vs_6_6_vtf_crowd_skinning.dxil", WaveTarget::Wave64);
    let (_vtf_w32_pre, _vtf_w32_opt) =
        lower_and_audit("vs_6_6_vtf_crowd_skinning.dxil", WaveTarget::Wave32);
    for (tag, words) in [("vtf_pre", &vtf_pre), ("vtf_opt", &vtf_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_VERTEX), "{tag}");
        assert!(
            has_builtin(&insts, BUILTIN_POSITION),
            "{tag}: SV_Position output"
        );
        assert!(
            has_builtin(&insts, BUILTIN_INSTANCE_INDEX),
            "{tag}: SV_InstanceID -> InstanceIndex"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: per-agent StructuredBuffer"
        );
        assert!(
            has_op(&insts, OP_IMAGE_FETCH),
            "{tag}: VTF bone matrix Texture2D Load"
        );
    }
}

#[test]
fn entry942_sdf_shadows_taau_spatial_hash_and_sss_pbr_conformance() {
    let (sdf_pre, sdf_opt) = lower_and_audit("cs_6_6_sdf_soft_shadows_3d.dxil", WaveTarget::Wave64);
    let (_sdf_w32_pre, _sdf_w32_opt) =
        lower_and_audit("cs_6_6_sdf_soft_shadows_3d.dxil", WaveTarget::Wave32);
    for (tag, words) in [("sdf_pre", &sdf_pre), ("sdf_opt", &sdf_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_image_dim(&insts, DIM_3D), "{tag}: 3D global SDF volume");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: SDF SampleLevel"
        );
        assert!(
            has_ext_inst(&insts, GLSL_SQRT),
            "{tag}: improved penumbra sqrt"
        );
        assert!(
            has_op(&insts, OP_LOOP_MERGE),
            "{tag}: SDF sphere-trace loop"
        );
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: shadow output write");
    }

    let (taau_pre, taau_opt) =
        lower_and_audit("cs_6_6_taau_temporal_upscale.dxil", WaveTarget::Wave64);
    let (_taau_w32_pre, _taau_w32_opt) =
        lower_and_audit("cs_6_6_taau_temporal_upscale.dxil", WaveTarget::Wave32);
    for (tag, words) in [("taau_pre", &taau_pre), ("taau_opt", &taau_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: 3x3 neighborhood + Catmull-Rom SampleLevel"
        );
        assert!(
            has_ext_inst(&insts, GLSL_SQRT),
            "{tag}: YCoCg variance sigma sqrt"
        );
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: resolved upscaled output write"
        );
    }

    let (hash_pre, hash_opt) = lower_and_audit("cs_6_6_spatial_hash_grid.dxil", WaveTarget::Wave64);
    let (_hash_w32_pre, _hash_w32_opt) =
        lower_and_audit("cs_6_6_spatial_hash_grid.dxil", WaveTarget::Wave32);
    for (tag, words) in [("hash_pre", &hash_pre), ("hash_opt", &hash_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: particle + hash grid buffers"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_EXCHANGE),
            "{tag}: InterlockedExchange cell head insert"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD),
            "{tag}: InterlockedAdd cell count"
        );
    }

    let (sss_pre, sss_opt) = lower_and_audit("ps_6_6_eye_skin_sss_pbr.dxil", WaveTarget::Wave64);
    let (_sss_w32_pre, _sss_w32_opt) =
        lower_and_audit("ps_6_6_eye_skin_sss_pbr.dxil", WaveTarget::Wave32);
    for (tag, words) in [("sss_pre", &sss_pre), ("sss_opt", &sss_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: refracted albedo/normal sampling"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: pre-integrated SSS LUT SampleLevel"
        );
        assert!(
            has_op(&insts, OP_FWIDTH)
                || has_op(&insts, OP_FWIDTH_COARSE)
                || has_op(&insts, OP_FWIDTH_FINE)
                || has_op(&insts, OP_DPDX)
                || has_op(&insts, OP_DPDX_COARSE)
                || has_op(&insts, OP_DPDX_FINE),
            "{tag}: curvature screen-space derivatives"
        );
        assert!(
            has_ext_inst(&insts, GLSL_EXP) || has_ext_inst(&insts, GLSL_EXP2),
            "{tag}: subsurface transmission exp/exp2"
        );
    }
}

#[test]
fn entry942_quadtree_as_ms_polyline_gs_pntri_hs_ds_and_dxr11_gi() {
    let (as_pre, as_opt) = lower_and_audit("as_6_6_quadtree_terrain_cull.dxil", WaveTarget::Wave64);
    let (_as_w32_pre, _as_w32_opt) =
        lower_and_audit("as_6_6_quadtree_terrain_cull.dxil", WaveTarget::Wave32);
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

    let (ms_pre, ms_opt) = lower_and_audit("ms_6_6_quadtree_terrain_gen.dxil", WaveTarget::Wave64);
    let (_ms_w32_pre, _ms_w32_opt) =
        lower_and_audit("ms_6_6_quadtree_terrain_gen.dxil", WaveTarget::Wave32);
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
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: heightmap SampleLevel"
        );
        assert!(
            has_storage_class_var(&insts, SC_TASK_PAYLOAD_WORKGROUP_EXT),
            "{tag}: TaskPayloadWorkgroupEXT"
        );
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: SV_Position");
    }

    let (gs_pre, gs_opt) = lower_and_audit("gs_6_6_polyline_miter.dxil", WaveTarget::Wave64);
    let (_gs_w32_pre, _gs_w32_opt) =
        lower_and_audit("gs_6_6_polyline_miter.dxil", WaveTarget::Wave32);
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
            has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 6),
            "{tag}: OutputVertices(6)"
        );
        assert!(
            has_op(&insts, OP_EMIT_VERTEX) && has_op(&insts, OP_END_PRIMITIVE),
            "{tag}: EmitVertex / EndPrimitive"
        );
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: SV_Position");
    }

    let (hs_pre, hs_opt) = lower_and_audit("hs_6_6_pn_triangles.dxil", WaveTarget::Wave64);
    let (_hs_w32_pre, _hs_w32_opt) =
        lower_and_audit("hs_6_6_pn_triangles.dxil", WaveTarget::Wave32);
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
            has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 3),
            "{tag}: OutputVertices(3)"
        );
        assert!(
            has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER)
                && has_builtin(&insts, BUILTIN_TESS_LEVEL_INNER),
            "{tag}: TessLevelOuter & TessLevelInner"
        );
    }

    let (ds_pre, ds_opt) = lower_and_audit("ds_6_6_pn_triangles.dxil", WaveTarget::Wave64);
    let (_ds_w32_pre, _ds_w32_opt) =
        lower_and_audit("ds_6_6_pn_triangles.dxil", WaveTarget::Wave32);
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
            has_exec_mode(&insts, EXEC_MODE_TRIANGLES),
            "{tag}: Triangles domain"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_VERTEX_ORDER_CW),
            "{tag}: VertexOrderCw"
        );
        assert!(
            has_builtin(&insts, BUILTIN_TESS_COORD),
            "{tag}: SV_DomainLocation -> TessCoord"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: displacement map SampleLevel"
        );
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: SV_Position");
    }

    // Multi-Bounce GI DXR 1.1 Library (5 exports across Wave64 and Wave32)
    let dxr_bytes = load_fixture("lib_6_6_dxr11_multibounce_gi.dxil");
    let dxr_entries =
        inspect_dxil_library_entries(&dxr_bytes).expect("inspect DXR 1.1 multi-bounce GI library");
    assert_eq!(
        dxr_entries.len(),
        5,
        "expected 5 DXR exports (RayGen, ClosestHit, AnyHit, 2 Miss), got {dxr_entries:?}"
    );
    let no_local = BTreeMap::new();
    for (export_name, expected_stage, expected_model) in [
        (
            "MultiBounceGIRayGen",
            ShaderStage::RayGeneration,
            EXEC_MODEL_RAY_GENERATION_KHR,
        ),
        (
            "DiffuseBounceClosestHit",
            ShaderStage::ClosestHit,
            EXEC_MODEL_CLOSEST_HIT_KHR,
        ),
        (
            "AlphaCutoutAnyHit",
            ShaderStage::AnyHit,
            EXEC_MODEL_ANY_HIT_KHR,
        ),
        ("SkyDomeMiss", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
        ("ShadowRayMiss", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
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
                        assert!(has_op(&insts, OP_LOOP_MERGE), "{tag}: multi-bounce loop");
                        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: g_giOutput store");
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
                        assert!(
                            has_op(&insts, OP_TRACE_RAY_KHR),
                            "{tag}: secondary shadow OpTraceRayKHR"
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
fn entry942_rdna2_rdna4_wave_cache_and_subgroup_audit() {
    let (_as_pre, as_opt) =
        lower_and_audit("as_6_6_quadtree_terrain_cull.dxil", WaveTarget::Wave64);
    let as_bytes = load_fixture("as_6_6_quadtree_terrain_cull.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry942_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");

    // RDNA2 (0x73BF) & RDNA4 (0x7550) Wave32 vs Wave64 key separation
    let key_rdna4_w32 = ShaderCacheBytesKeyInput {
        source_tag: "as_6_6_quadtree_terrain_cull.dxil",
        source_bytes: &as_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry942-audit",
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
        .load_or_compile_bytes("quadtree_terrain_cull_w64", &key_rdna4_w64, None, || {
            let report = validate_spirv(&as_opt)?;
            Ok((as_opt.len(), as_opt.clone(), report))
        })
        .expect("cache miss");
    assert!(!miss.cache_hit);
    let hit = cache
        .load_or_compile_bytes("quadtree_terrain_cull_w64", &key_rdna4_w64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit");
    assert!(hit.cache_hit);
    assert_eq!(hit.spirv_words, as_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry942_rdna2_rdna4_wave_audit",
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
fn entry942_fuzz_1000_vndf_dfss_taau_pntri_dxr_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry942_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(ALL_FIXTURES.len());
            let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(SINGLE_ENTRY_FIXTURES.len() + 5);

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
            let dxr_bytes = load_fixture("lib_6_6_dxr11_multibounce_gi.dxil");
            let no_local = BTreeMap::new();
            for export_name in [
                "MultiBounceGIRayGen",
                "DiffuseBounceClosestHit",
                "AlphaCutoutAnyHit",
                "SkyDomeMiss",
                "ShadowRayMiss",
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

            let mut state: u64 = 0x9420_DEAD_BEEF_1337;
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
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz942", wave, None) {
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
                "entry942 fuzz complete (1 MiB stack): dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB stack fuzzer thread");

    handle
        .join()
        .expect("1 MiB stack fuzzer thread panicked or overflowed stack");
}
