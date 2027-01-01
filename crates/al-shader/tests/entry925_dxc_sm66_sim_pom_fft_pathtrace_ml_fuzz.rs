//! Entry #925 integration tests:
//! 1. 13 real Microsoft DXC SM6.6 complex simulation, shading, tessellation, geometry,
//!    FFT, DXR 1.1 path-tracing, and FP16/DP4a ML super-resolution shader fixtures
//!    (`tests/fixtures/entry925/*.dxil`):
//!    - `cs_6_6_nested_switch_loop_cfg.dxil`:
//!      Nested `switch` inside loops and inner loops inside `switch` cases with `break`/`continue`.
//!    - `ps_6_6_triplanar_pom_samplegrad.dxil`:
//!      Triplanar blending + Parallax Occlusion Mapping using explicit `ddx`/`ddy` + `SampleGrad`.
//!    - `cs_6_6_waveprefix_radix_histogram.dxil`:
//!      4-bit radix sort histogram + prefix-scan scatter using `WavePrefixCountBits`,
//!      `WaveActiveCountBits`, `WavePrefixSum`, `groupshared` histograms, and `InterlockedAdd`.
//!    - `ps_6_6_instanced_foliage_coverage.dxil`:
//!      Instanced foliage Pixel Shader with `SV_IsFrontFace`, `SV_Coverage` input/output,
//!      and alpha-to-coverage mask rotation.
//!    - `cs_6_6_atrous_wavelet_denoiser.dxil`:
//!      Edge-stopping 5x5 A-Trous wavelet spatial denoiser compute shader.
//!    - `ps_6_6_gerstner_water_refraction.dxil`:
//!      4-wave Gerstner normal perturbation + Snell refraction, chromatic aberration,
//!      and Beer-Lambert depth absorption Pixel Shader.
//!    - `cs_6_6_fluid_advection_vorticity.dxil`:
//!      2D Eulerian fluid semi-Lagrangian advection + curl/vorticity confinement compute shader.
//!    - `gs_6_6_silhouette_triangleadj.dxil`:
//!      Adjacency Geometry Shader (`triangleadj`) detecting silhouette edges and emitting fins.
//!    - `hs_6_6_terrain_quad_tess.dxil` + `ds_6_6_terrain_quad_displace.dxil`:
//!      Terrain displacement quad tessellation Hull + Domain Shaders (`fractional_even`,
//!      heightmap displacement, finite-difference normals).
//!    - `cs_6_6_fft_2d_butterfly.dxil`:
//!      64-point radix-2 Cooley-Tukey 2D FFT butterfly compute shader in `groupshared`
//!      ping-pong memory with `reversebits` and `sincos` twiddle factors.
//!    - `lib_6_6_dxr11_pathtracer.dxil`:
//!      Multi-export DXR 1.1 path-tracer library (`PathTraceRayGen`, `PathTraceClosestHit`,
//!      `PathTraceAnyHit`, `PathTraceMiss`).
//!    - `cs_6_6_fp16_dp4a_ml_superres.dxil`:
//!      FP16 (`float16_t` / `-enable-16bit-types`) + DP4a (`dot4add_i8packed`,
//!      `dot4add_u8packed`, `pack_s8`, `pack_u8`) ML super-resolution tile kernel.
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt across Wave64 and Wave32),
//!    HS->DS tessellation validation, and RDNA2/RDNA4 compatibility audit.
//! 3. Fast deterministic 1,000-case mutation/boundary fuzzer executed strictly inside
//!    an explicit 1 MiB thread stack (without `RUST_MIN_STACK`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;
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
use al_shader::tessellation::validate_tessellation_spirv;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_WRITE: u16 = 99;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_LOOP_MERGE: u16 = 246;
const OP_SWITCH: u16 = 251;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_S_DOT: u16 = 4450;
const OP_U_DOT: u16 = 4451;

// GLSL.std.450 extended instructions
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_RAY_TRACING_KHR: u32 = 4479;

// Execution models
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;

// Execution modes
const EXEC_MODE_INPUT_TRIANGLES_ADJACENCY: u32 = 23;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_OUTPUT: u32 = 3;
const STORAGE_CLASS_WORKGROUP: u32 = 4;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_MASK: u32 = 20;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const SINGLE_ENTRY_FIXTURES: &[&str] = &[
    "cs_6_6_nested_switch_loop_cfg.dxil",
    "ps_6_6_triplanar_pom_samplegrad.dxil",
    "cs_6_6_waveprefix_radix_histogram.dxil",
    "ps_6_6_instanced_foliage_coverage.dxil",
    "cs_6_6_atrous_wavelet_denoiser.dxil",
    "ps_6_6_gerstner_water_refraction.dxil",
    "cs_6_6_fluid_advection_vorticity.dxil",
    "gs_6_6_silhouette_triangleadj.dxil",
    "hs_6_6_terrain_quad_tess.dxil",
    "ds_6_6_terrain_quad_displace.dxil",
    "cs_6_6_fft_2d_butterfly.dxil",
    "cs_6_6_fp16_dp4a_ml_superres.dxil",
];

const ALL_FIXTURES: &[&str] = &[
    "cs_6_6_nested_switch_loop_cfg.dxil",
    "ps_6_6_triplanar_pom_samplegrad.dxil",
    "cs_6_6_waveprefix_radix_histogram.dxil",
    "ps_6_6_instanced_foliage_coverage.dxil",
    "cs_6_6_atrous_wavelet_denoiser.dxil",
    "ps_6_6_gerstner_water_refraction.dxil",
    "cs_6_6_fluid_advection_vorticity.dxil",
    "gs_6_6_silhouette_triangleadj.dxil",
    "hs_6_6_terrain_quad_tess.dxil",
    "ds_6_6_terrain_quad_displace.dxil",
    "cs_6_6_fft_2d_butterfly.dxil",
    "lib_6_6_dxr11_pathtracer.dxil",
    "cs_6_6_fp16_dp4a_ml_superres.dxil",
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

fn has_storage_class_var(insts: &[(u16, Vec<u32>)], sc: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(sc))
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
    // OpImageSampleExplicitLod operands: ResultType, ResultId, SampledImage, Coordinate, ImageOperands, ...
    // ImageOperands bit 0x04 = Grad.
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
    let Some(val_bin) = find_spirv_val() else {
        return;
    };
    let mut spv_path = std::env::temp_dir();
    spv_path.push(format!(
        "al_entry925_{}_{}.spv",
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
        .join("entry925")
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
fn entry925_cfg_pom_radix_foliage_conformance() {
    let (cfg_pre, cfg_opt) =
        lower_and_audit("cs_6_6_nested_switch_loop_cfg.dxil", WaveTarget::Wave64);
    let (_cfg_w32_pre, _cfg_w32_opt) =
        lower_and_audit("cs_6_6_nested_switch_loop_cfg.dxil", WaveTarget::Wave32);
    for (tag, words) in [("cfg_pre", &cfg_pre), ("cfg_opt", &cfg_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_op(&insts, OP_LOOP_MERGE), "{tag}: nested loop CFG");
        assert!(
            has_op(&insts, OP_SWITCH),
            "{tag}: nested switch dispatch CFG"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: StructuredBuffer / RWStructuredBuffer"
        );
    }

    let (pom_pre, pom_opt) =
        lower_and_audit("ps_6_6_triplanar_pom_samplegrad.dxil", WaveTarget::Wave64);
    let (_pom_w32_pre, _pom_w32_opt) =
        lower_and_audit("ps_6_6_triplanar_pom_samplegrad.dxil", WaveTarget::Wave32);
    for (tag, words) in [("pom_pre", &pom_pre), ("pom_opt", &pom_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            (has_op(&insts, OP_DPDX)
                || has_op(&insts, OP_DPDX_COARSE)
                || has_op(&insts, OP_DPDX_FINE))
                && (has_op(&insts, OP_DPDY)
                    || has_op(&insts, OP_DPDY_COARSE)
                    || has_op(&insts, OP_DPDY_FINE)),
            "{tag}: explicit ddx/ddy derivatives for triplanar POM"
        );
        assert!(
            has_image_sample_grad(&insts),
            "{tag}: SampleGrad explicit gradient sampling (ImageOperands::Grad)"
        );
    }

    let (rad_pre, rad_opt) =
        lower_and_audit("cs_6_6_waveprefix_radix_histogram.dxil", WaveTarget::Wave64);
    let (_rad_w32_pre, _rad_w32_opt) =
        lower_and_audit("cs_6_6_waveprefix_radix_histogram.dxil", WaveTarget::Wave32);
    for (tag, words) in [("rad_pre", &rad_pre), ("rad_opt", &rad_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: GroupNonUniformBallot"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: GroupNonUniformArithmetic"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT)
                || has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: WavePrefixCountBits / WaveActiveCountBits"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD),
            "{tag}: WavePrefixSum"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: groupshared radix histogram"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: GroupMemoryBarrierWithGroupSync"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD),
            "{tag}: InterlockedAdd histogram update"
        );
    }

    let (fol_pre, fol_opt) =
        lower_and_audit("ps_6_6_instanced_foliage_coverage.dxil", WaveTarget::Wave64);
    let (_fol_w32_pre, _fol_w32_opt) =
        lower_and_audit("ps_6_6_instanced_foliage_coverage.dxil", WaveTarget::Wave32);
    for (tag, words) in [("fol_pre", &fol_pre), ("fol_opt", &fol_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_builtin(&insts, BUILTIN_FRONT_FACING),
            "{tag}: SV_IsFrontFace"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SAMPLE_MASK),
            "{tag}: SV_Coverage SampleMask"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: foliage texture sampling"
        );
    }
}

#[test]
fn entry925_atrous_gerstner_fluid_and_fft_conformance() {
    let (at_pre, at_opt) =
        lower_and_audit("cs_6_6_atrous_wavelet_denoiser.dxil", WaveTarget::Wave64);
    let (_at_w32_pre, _at_w32_opt) =
        lower_and_audit("cs_6_6_atrous_wavelet_denoiser.dxil", WaveTarget::Wave32);
    for (tag, words) in [("at_pre", &at_pre), ("at_opt", &at_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_op(&insts, OP_IMAGE_FETCH), "{tag}: A-Trous tap Load");
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: denoised RWTexture2D store"
        );
        assert!(
            has_ext_inst(&insts, GLSL_EXP2) && has_ext_inst(&insts, GLSL_SQRT),
            "{tag}: edge-stopping exp2/sqrt weights"
        );
    }

    let (wat_pre, wat_opt) =
        lower_and_audit("ps_6_6_gerstner_water_refraction.dxil", WaveTarget::Wave64);
    let (_wat_w32_pre, _wat_w32_opt) =
        lower_and_audit("ps_6_6_gerstner_water_refraction.dxil", WaveTarget::Wave32);
    for (tag, words) in [("wat_pre", &wat_pre), ("wat_opt", &wat_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_ext_inst(&insts, GLSL_SIN) && has_ext_inst(&insts, GLSL_COS),
            "{tag}: Gerstner wave sincos"
        );
        assert!(
            has_ext_inst(&insts, GLSL_EXP2) && has_ext_inst(&insts, GLSL_LOG2),
            "{tag}: Fresnel/Beer-Lambert transmittance math"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: chromatic refraction + depth sampling"
        );
    }

    let (fl_pre, fl_opt) =
        lower_and_audit("cs_6_6_fluid_advection_vorticity.dxil", WaveTarget::Wave64);
    let (_fl_w32_pre, _fl_w32_opt) =
        lower_and_audit("cs_6_6_fluid_advection_vorticity.dxil", WaveTarget::Wave32);
    for (tag, words) in [("fl_pre", &fl_pre), ("fl_opt", &fl_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_FETCH),
            "{tag}: curl neighbor velocity Load"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: semi-Lagrangian SampleLevel advection"
        );
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: velocity/dye RWTexture2D outputs"
        );
    }

    let (fft_pre, fft_opt) = lower_and_audit("cs_6_6_fft_2d_butterfly.dxil", WaveTarget::Wave64);
    let (_fft_w32_pre, _fft_w32_opt) =
        lower_and_audit("cs_6_6_fft_2d_butterfly.dxil", WaveTarget::Wave32);
    for (tag, words) in [("fft_pre", &fft_pre), ("fft_opt", &fft_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: groupshared FFT ping-pong buffers"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: butterfly stage barriers"
        );
        assert!(
            has_op(&insts, OP_BIT_REVERSE),
            "{tag}: reversebits bit-reversal permutation"
        );
        assert!(
            has_ext_inst(&insts, GLSL_SIN) && has_ext_inst(&insts, GLSL_COS),
            "{tag}: FFT twiddle sincos"
        );
        assert!(has_op(&insts, OP_IMAGE_FETCH), "{tag}: spectrum Load");
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: spectrum store");
    }
}

#[test]
fn entry925_gs_triangleadj_terrain_tess_dxr11_and_fp16_dp4a_ml() {
    let (gs_pre, gs_opt) =
        lower_and_audit("gs_6_6_silhouette_triangleadj.dxil", WaveTarget::Wave64);
    let (_gs_w32_pre, _gs_w32_opt) =
        lower_and_audit("gs_6_6_silhouette_triangleadj.dxil", WaveTarget::Wave32);
    for (tag, words) in [("gs_pre", &gs_pre), ("gs_opt", &gs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GEOMETRY), "{tag}");
        assert!(has_cap(&insts, CAP_GEOMETRY), "{tag}: Geometry capability");
        assert!(
            has_exec_mode(&insts, EXEC_MODE_INPUT_TRIANGLES_ADJACENCY),
            "{tag}: InputTrianglesAdjacency for triangleadj"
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

    let (hs_pre, hs_opt) = lower_and_audit("hs_6_6_terrain_quad_tess.dxil", WaveTarget::Wave64);
    let (_hs_w32_pre, _hs_w32_opt) =
        lower_and_audit("hs_6_6_terrain_quad_tess.dxil", WaveTarget::Wave32);
    for (tag, words) in [("hs_pre", &hs_pre), ("hs_opt", &hs_opt)] {
        validate_tessellation_spirv(words)
            .unwrap_or_else(|e| panic!("validate_tessellation_spirv failed for {tag}: {e}"));
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TESSELLATION_CONTROL),
            "{tag}"
        );
        assert!(has_cap(&insts, CAP_TESSELLATION), "{tag}: Tessellation");
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_VERTICES),
            "{tag}: OutputVertices"
        );
        assert!(
            has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER)
                && has_builtin(&insts, BUILTIN_TESS_LEVEL_INNER),
            "{tag}: TessLevelOuter / TessLevelInner"
        );
    }

    let (ds_pre, ds_opt) = lower_and_audit("ds_6_6_terrain_quad_displace.dxil", WaveTarget::Wave64);
    let (_ds_w32_pre, _ds_w32_opt) =
        lower_and_audit("ds_6_6_terrain_quad_displace.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ds_pre", &ds_pre), ("ds_opt", &ds_opt)] {
        validate_tessellation_spirv(words)
            .unwrap_or_else(|e| panic!("validate_tessellation_spirv failed for {tag}: {e}"));
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TESSELLATION_EVALUATION),
            "{tag}"
        );
        assert!(has_cap(&insts, CAP_TESSELLATION), "{tag}: Tessellation");
        assert!(has_exec_mode(&insts, EXEC_MODE_QUADS), "{tag}: Quads");
        assert!(
            has_builtin(&insts, BUILTIN_TESS_COORD),
            "{tag}: TessCoord for SV_DomainLocation"
        );
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: SV_Position");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: heightmap displacement SampleLevel"
        );
    }

    // HS -> DS stage linkage audit: every DS input location must be written by HS.
    let hs_outs = collect_interface_locations(&decode_spv_insts(&hs_opt), STORAGE_CLASS_OUTPUT);
    let ds_ins = collect_interface_locations(&decode_spv_insts(&ds_opt), STORAGE_CLASS_INPUT);
    assert!(
        !ds_ins.is_empty(),
        "DS must have control-point input locations"
    );
    for loc in &ds_ins {
        assert!(
            hs_outs.contains(loc),
            "HS->DS stage linkage mismatch: DS input location {loc} not in HS outputs {hs_outs:?}"
        );
    }

    // DXR 1.1 Path-Tracer Library (4 exports across Wave64 and Wave32)
    let dxr_bytes = load_fixture("lib_6_6_dxr11_pathtracer.dxil");
    let dxr_entries =
        inspect_dxil_library_entries(&dxr_bytes).expect("inspect DXR 1.1 path-tracer library");
    assert_eq!(
        dxr_entries.len(),
        4,
        "expected 4 DXR exports (RayGen, ClosestHit, AnyHit, Miss), got {dxr_entries:?}"
    );
    let no_local = BTreeMap::new();
    for (export_name, expected_stage, expected_model) in [
        (
            "PathTraceRayGen",
            ShaderStage::RayGeneration,
            EXEC_MODEL_RAY_GENERATION_KHR,
        ),
        (
            "PathTraceClosestHit",
            ShaderStage::ClosestHit,
            EXEC_MODEL_CLOSEST_HIT_KHR,
        ),
        (
            "PathTraceAnyHit",
            ShaderStage::AnyHit,
            EXEC_MODEL_ANY_HIT_KHR,
        ),
        ("PathTraceMiss", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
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
                        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: OutputHdr store");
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

    // FP16 + DP4a ML Super-Resolution Tile Kernel
    let (ml_pre, ml_opt) = lower_and_audit("cs_6_6_fp16_dp4a_ml_superres.dxil", WaveTarget::Wave64);
    let (_ml_w32_pre, _ml_w32_opt) =
        lower_and_audit("cs_6_6_fp16_dp4a_ml_superres.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ml_pre", &ml_pre), ("ml_opt", &ml_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16 capability");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: groupshared FP16 tile"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: tile load barrier"
        );
        assert!(
            has_op(&insts, OP_S_DOT)
                || has_op(&insts, OP_U_DOT)
                || (has_op(&insts, OP_BIT_FIELD_S_EXTRACT)
                    && has_op(&insts, OP_BIT_FIELD_U_EXTRACT)),
            "{tag}: DP4a packed i8/u8 dot product lowering"
        );
        assert!(has_op(&insts, OP_IMAGE_FETCH), "{tag}: LowResIn Load");
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: HighResOut store");
    }
}

#[test]
fn entry925_rdna2_rdna4_wave_cache_and_subgroup_audit() {
    let (_rad_pre, rad_opt) =
        lower_and_audit("cs_6_6_waveprefix_radix_histogram.dxil", WaveTarget::Wave64);
    let rad_bytes = load_fixture("cs_6_6_waveprefix_radix_histogram.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry925_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");

    // RDNA2 (0x73BF) & RDNA4 (0x7550) Wave32 vs Wave64 key separation
    let key_rdna4_w32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_waveprefix_radix_histogram.dxil",
        source_bytes: &rad_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry925-audit",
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
        .load_or_compile_bytes("radix_w64", &key_rdna4_w64, None, || {
            let report = validate_spirv(&rad_opt)?;
            Ok((rad_opt.len(), rad_opt.clone(), report))
        })
        .expect("cache miss");
    assert!(!miss.cache_hit);
    let hit = cache
        .load_or_compile_bytes("radix_w64", &key_rdna4_w64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit");
    assert!(hit.cache_hit);
    assert_eq!(hit.spirv_words, rad_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry925_rdna2_rdna4_wave_audit",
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
fn entry925_fuzz_1000_sim_pom_fft_dxr_ml_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry925_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(ALL_FIXTURES.len());
            let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(SINGLE_ENTRY_FIXTURES.len() + 4);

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
            let dxr_bytes = load_fixture("lib_6_6_dxr11_pathtracer.dxil");
            let no_local = BTreeMap::new();
            for export_name in [
                "PathTraceRayGen",
                "PathTraceClosestHit",
                "PathTraceAnyHit",
                "PathTraceMiss",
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
            assert_eq!(spv_corpus.len(), SINGLE_ENTRY_FIXTURES.len() + 4);

            let mut state: u64 = 0x9250_CAFE_BABE_7711;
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
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz925", wave, None) {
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
                "entry925 fuzz complete (1 MiB stack): dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB stack fuzzer thread");

    handle
        .join()
        .expect("1 MiB stack fuzzer thread panicked or overflowed stack");
}
