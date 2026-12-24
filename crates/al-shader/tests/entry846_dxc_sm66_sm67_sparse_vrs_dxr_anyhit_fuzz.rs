//! Entry #846 integration tests:
//! 1. 12 real Microsoft DXC SM6.6 AAA shader fixtures (16 SPIR-V modules: 11 standalone + 5 DXR
//!    1.1 library exports):
//!    - `ps_6_6_sparse_residency_2darray_cubearray`: `CheckAccessFullyMapped` + `SampleBias` /
//!      `SampleGrad` / `Load` with status out-param on `Texture2DArray` & `TextureCubeArray`.
//!    - `ps_6_6_sparse_residency_tex3d_load`: `CheckAccessFullyMapped` + `SampleBias` /
//!      `SampleGrad` / `SampleLevel` / `Load` with status out-param on `Texture3D` + `RWTexture3D`.
//!    - `ps_6_6_conservative_vrs_sample_eval_cov`: Conservative rasterization (`SV_InnerCoverage`) +
//!      `SV_SampleIndex` + `SV_ShadingRate` + `EvaluateAttributeAtSample` /
//!      `EvaluateAttributeSnapped` / `EvaluateAttributeCentroid` + `SV_Coverage` out.
//!    - `cs_6_6_wave_multiprefix_vectors`: `[WaveSize(32)]` `WaveMultiPrefixSum`,
//!      `WaveMultiPrefixBitAnd`, `WaveMultiPrefixProduct`, `WaveMultiPrefixCountBits` +
//!      `WaveMatch` on `float4` / `uint4` / `float16_t4` / `uint16_t4`.
//!    - `ps_6_6_quad_read_across_vectors`: Pixel `QuadReadAcrossX` / `QuadReadAcrossY` /
//!      `QuadReadAcrossDiagonal` + `WaveMultiPrefixSum` / `BitAnd` / `Product` on `float4` /
//!      `uint4` / `float16_t4`.
//!    - `cs_6_6_wave64_multiprefix_quad_half4`: `[WaveSize(64)]` compute combining
//!      `WaveMultiPrefix*` + `QuadReadAcross*` on `float4` / `uint4` / `float16_t4` (audited on
//!      both `WaveTarget::Wave64` and `WaveTarget::Wave32`).
//!    - `lib_6_6_dxr_anyhit_proc_intersect_chit_miss`: DXR 1.1 library with 5 exports
//!      (`RayGenMain`, `IntersectCapsule` calling `ReportHit` with custom attribute struct,
//!      `AnyHitCutout` calling `IgnoreHit` + `AcceptHitAndEndSearch`, `ClosestHitShade`,
//!      `MissEnv`).
//!    - `cs_6_6_bindless_aliased_heaps_64bit_idx`: Dynamic descriptor heap
//!      (`ResourceDescriptorHeap` + `SamplerDescriptorHeap`) with `NonUniformResourceIndex`
//!      across multiple aliased buffer/texture formats + 64-bit resource index arithmetic.
//!    - `ps_6_6_bindless_nonuniform_sparse_sample`: Pixel bindless `ResourceDescriptorHeap` +
//!      `SamplerDescriptorHeap` with `NonUniformResourceIndex` + sparse `SampleBias` /
//!      `SampleGrad` + `CheckAccessFullyMapped`.
//!    - `as_6_6_dynamic_meshlet_cull` + `ms_6_6_dynamic_counts_packed_16_32` +
//!      `ps_6_6_packed_mesh_vrs_shading_rate`: Amplification -> Mesh -> Pixel pipeline with
//!      dynamic variable `SetMeshOutputCounts`, 32-bit/16-bit packed vertex & primitive
//!      attributes, `SV_CullPrimitive`, `SV_ShadingRate`, `SV_InnerCoverage`, `SV_SampleIndex`,
//!      `EvaluateAttributeAtSample`, and `SV_Coverage` out.
//! 2. PSV0/reflection determinism, bit-identical SPIR-V emission, `spv_opt` fixed-point
//!    idempotence, `LocalShaderCache` round-trip determinism, internal `validate_spirv`, external
//!    Khronos `spirv-val --target-env vulkan1.3` on pre-opt and post-opt SPIR-V, and RDNA2
//!    Wave64/Wave32 subgroup lowering audit.
//! 3. Deterministic 1,000-case fuzzer mutating all 12 DXIL fixtures and all 16 lowered SPIR-V
//!    modules through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, parse_psv0_payload};
use al_shader::dxil::{extract_dxil_spirv_bindings_and_wg, extract_dxil_wave_size};
use al_shader::ir::{
    IrBlock, IrInst, IrOp, IrTerminator, IrType, ShaderModule, ShaderStage, StageTag, ValueId,
};
use al_shader::passes::{lower_wave64_to_wave32, structurize_cfg, WaveTarget};
use al_shader::spirv::{emit_spirv, validate_spirv};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries};

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;

// SPIR-V capabilities
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_FRAGMENT_SHADING_RATE_KHR: u32 = 4422;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_FRAGMENT_FULLY_COVERED_EXT: u32 = 5265;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

// Execution models
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GEN_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_NON_UNIFORM: u32 = 5300;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_SHADING_RATE_KHR: u32 = 4444;
const BUILTIN_PRIMITIVE_SHADING_RATE_KHR: u32 = 4432;
const BUILTIN_FULLY_COVERED_EXT: u32 = 5264;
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

fn has_exec_mode_val(insts: &[(u16, Vec<u32>)], mode: u32, val: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(mode)
            && ops.get(2).copied() == Some(val)
    })
}

fn has_dec(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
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

fn run_external_spirv_val(tag: &str, words: &[u32]) {
    let Some(val_bin) = find_spirv_val() else {
        return;
    };
    let mut spv_path = std::env::temp_dir();
    spv_path.push(format!(
        "al_entry846_{}_{}.spv",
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
        .join("entry846")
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
fn entry846_sparse_residency_2darray_cubearray_and_tex3d() {
    let (pre_arr, opt_arr) = lower_and_audit(
        "ps_6_6_sparse_residency_2darray_cubearray.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("arr_pre", &pre_arr), ("arr_post", &opt_arr)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: SparseResidency"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLED_CUBE_ARRAY),
            "{tag}: SampledCubeArray"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD),
            "{tag}: OpImageSparseSampleImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD),
            "{tag}: OpImageSparseSampleExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_FETCH),
            "{tag}: OpImageSparseFetch"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: OpImageSparseTexelsResident"
        );
    }

    let (pre_3d, opt_3d) = lower_and_audit(
        "ps_6_6_sparse_residency_tex3d_load.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("3d_pre", &pre_3d), ("3d_post", &opt_3d)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: SparseResidency"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD),
            "{tag}: OpImageSparseSampleImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD),
            "{tag}: OpImageSparseSampleExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_FETCH),
            "{tag}: OpImageSparseFetch"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: OpImageSparseTexelsResident"
        );
    }
}

#[test]
fn entry846_conservative_raster_vrs_sample_eval_coverage() {
    let (pre, opt) = lower_and_audit(
        "ps_6_6_conservative_vrs_sample_eval_cov.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("pre", &pre), ("post", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_FRAGMENT_FULLY_COVERED_EXT),
            "{tag}: FragmentFullyCoveredEXT"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: SampleRateShading"
        );
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADING_RATE_KHR),
            "{tag}: FragmentShadingRateKHR"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FULLY_COVERED_EXT),
            "{tag}: FullyCoveredEXT"
        );
        assert!(has_builtin(&insts, BUILTIN_SAMPLE_ID), "{tag}: SampleId");
        assert!(
            has_builtin(&insts, BUILTIN_SAMPLE_MASK),
            "{tag}: SampleMask"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SHADING_RATE_KHR),
            "{tag}: ShadingRateKHR"
        );
    }
}

#[test]
fn entry846_wave_multiprefix_and_quad_read_vectors_rdna2_audit() {
    // 1. Wave32 WaveMultiPrefix compute fixture
    let w32_bytes = load_fixture("cs_6_6_wave_multiprefix_vectors.dxil");
    let w32_container = parse_dxbc_container(&w32_bytes).expect("parse w32");
    assert_eq!(
        extract_dxil_wave_size(&w32_container).expect("wave size w32"),
        Some(32)
    );
    let (_w32_pre, w32_opt) =
        lower_and_audit("cs_6_6_wave_multiprefix_vectors.dxil", WaveTarget::Wave32);
    let (_w32_on64_pre, w32_on64_opt) =
        lower_and_audit("cs_6_6_wave_multiprefix_vectors.dxil", WaveTarget::Wave64);
    for (tag, words) in [("w32_opt", &w32_opt), ("w32_on64_opt", &w32_on64_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: GroupNonUniformBallot"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: OpGroupNonUniformBallot"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: OpGroupNonUniformShuffle"
        );
    }

    // 2. Pixel QuadReadAcrossX/Y/Diagonal + WaveMultiPrefix on float4/uint4/half4
    let (ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_quad_read_across_vectors.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: OpGroupNonUniformQuadSwap"
        );
    }

    // 3. Wave64 Compute combining WaveMultiPrefix + QuadReadAcross on float4/uint4/half4
    let w64_bytes = load_fixture("cs_6_6_wave64_multiprefix_quad_half4.dxil");
    let w64_container = parse_dxbc_container(&w64_bytes).expect("parse w64");
    assert_eq!(
        extract_dxil_wave_size(&w64_container).expect("wave size w64"),
        Some(64)
    );
    let (_w64_pre, w64_opt) = lower_and_audit(
        "cs_6_6_wave64_multiprefix_quad_half4.dxil",
        WaveTarget::Wave64,
    );
    let (_w64_on32_pre, w64_on32_opt) = lower_and_audit(
        "cs_6_6_wave64_multiprefix_quad_half4.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("w64_opt", &w64_opt), ("w64_on32_opt", &w64_on32_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: OpGroupNonUniformQuadSwap"
        );
    }

    // 4. LocalShaderCache Wave64 vs Wave32 key separation & deterministic round-trip
    let cache_dir = std::env::temp_dir().join(format!("al_entry846_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_wave64_multiprefix_quad_half4.dxil",
        source_bytes: &w64_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry846-audit",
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
    let miss64 = cache
        .load_or_compile_bytes("w64", &key64, None, || {
            let report = validate_spirv(&w64_opt)?;
            Ok((w64_opt.len(), w64_opt.clone(), report))
        })
        .expect("cache miss w64");
    assert!(!miss64.cache_hit);
    let hit64 = cache
        .load_or_compile_bytes("w64", &key64, None, || {
            panic!("cache hit w64 should not recompile");
        })
        .expect("cache hit w64");
    assert!(hit64.cache_hit);
    assert_eq!(hit64.spirv_words, w64_opt);

    let miss32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            let report = validate_spirv(&w64_on32_opt)?;
            Ok((w64_on32_opt.len(), w64_on32_opt.clone(), report))
        })
        .expect("cache miss w32");
    assert!(!miss32.cache_hit);
    let hit32 = cache
        .load_or_compile_bytes("w32", &key32, None, || {
            panic!("cache hit w32 should not recompile");
        })
        .expect("cache hit w32");
    assert!(hit32.cache_hit);
    assert_eq!(hit32.spirv_words, w64_on32_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // 5. RDNA2 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry846_rdna2_wave_audit",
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
fn entry846_dxr11_anyhit_proc_intersect_chit_miss() {
    let bytes = load_fixture("lib_6_6_dxr_anyhit_proc_intersect_chit_miss.dxil");
    let entries = inspect_dxil_library_entries(&bytes).expect("inspect DXR library");
    let names: BTreeSet<&str> = entries.iter().map(|e| e.export_name.as_str()).collect();
    for expected in [
        "RayGenMain",
        "IntersectCapsule",
        "AnyHitCutout",
        "ClosestHitShade",
        "MissEnv",
    ] {
        assert!(
            names.contains(expected),
            "missing DXR export {expected}; got {names:?}"
        );
    }

    let no_local: BTreeMap<u32, u32> = BTreeMap::new();
    let expected_stages: &[(&str, u32, Option<u16>, Option<u16>)] = &[
        (
            "RayGenMain",
            EXEC_MODEL_RAY_GEN_KHR,
            Some(OP_TRACE_RAY_KHR),
            None,
        ),
        (
            "IntersectCapsule",
            EXEC_MODEL_INTERSECTION_KHR,
            Some(OP_REPORT_INTERSECTION_KHR),
            None,
        ),
        (
            "AnyHitCutout",
            EXEC_MODEL_ANY_HIT_KHR,
            Some(OP_IGNORE_INTERSECTION_KHR),
            Some(OP_TERMINATE_RAY_KHR),
        ),
        ("ClosestHitShade", EXEC_MODEL_CLOSEST_HIT_KHR, None, None),
        ("MissEnv", EXEC_MODEL_MISS_KHR, None, None),
    ];

    for &(export, model, req_op1, req_op2) in expected_stages {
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
            "DXR export {export}: spv_opt fixed-point failed"
        );

        for (tag, words) in [("pre", &pre), ("post", &opt1)] {
            let insts = decode_spv_insts(words);
            assert!(
                has_cap(&insts, CAP_RAY_TRACING_KHR),
                "{export}/{tag}: missing RayTracingKHR"
            );
            assert!(
                has_entry_model(&insts, model),
                "{export}/{tag}: wrong execution model"
            );
            if let Some(op1) = req_op1 {
                assert!(has_op(&insts, op1), "{export}/{tag}: missing opcode {op1}");
            }
            if let Some(op2) = req_op2 {
                assert!(has_op(&insts, op2), "{export}/{tag}: missing opcode {op2}");
            }
        }
    }
}

#[test]
fn entry846_bindless_aliased_heaps_64bit_and_sparse() {
    let (cs_pre, cs_opt) = lower_and_audit(
        "cs_6_6_bindless_aliased_heaps_64bit_idx.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("cs_pre", &cs_pre), ("cs_post", &cs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(
            has_cap(&insts, CAP_SHADER_NON_UNIFORM),
            "{tag}: ShaderNonUniform"
        );
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: RuntimeDescriptorArray"
        );
        assert!(has_dec(&insts, DEC_NON_UNIFORM), "{tag}: NonUniform");
    }

    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_bindless_nonuniform_sparse_sample.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SHADER_NON_UNIFORM),
            "{tag}: ShaderNonUniform"
        );
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: RuntimeDescriptorArray"
        );
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: SparseResidency"
        );
        assert!(has_dec(&insts, DEC_NON_UNIFORM), "{tag}: NonUniform");
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: OpImageSparseTexelsResident"
        );
    }
}

#[test]
fn entry846_amplification_mesh_pixel_dynamic_counts_packed_16_32() {
    let (as_pre, as_opt) = lower_and_audit("as_6_6_dynamic_meshlet_cull.dxil", WaveTarget::Wave64);
    for (tag, words) in [("as_pre", &as_pre), ("as_post", &as_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_TASK_EXT), "{tag}");
        assert!(has_cap(&insts, CAP_MESH_SHADING_EXT), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(
            has_op(&insts, OP_EMIT_MESH_TASKS_EXT),
            "{tag}: OpEmitMeshTasksEXT"
        );
    }

    let (ms_pre, ms_opt) = lower_and_audit(
        "ms_6_6_dynamic_counts_packed_16_32.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ms_pre", &ms_pre), ("ms_post", &ms_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_MESH_EXT), "{tag}");
        assert!(has_cap(&insts, CAP_MESH_SHADING_EXT), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADING_RATE_KHR),
            "{tag}: FragmentShadingRateKHR"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT),
            "{tag}: OutputTrianglesEXT"
        );
        assert!(
            has_exec_mode_val(&insts, EXEC_MODE_OUTPUT_VERTICES, 64),
            "{tag}: OutputVertices 64"
        );
        assert!(
            has_exec_mode_val(&insts, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 32),
            "{tag}: OutputPrimitivesEXT 32"
        );
        assert!(
            has_op(&insts, OP_SET_MESH_OUTPUTS_EXT),
            "{tag}: OpSetMeshOutputsEXT"
        );
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: Position");
        assert!(
            has_builtin(&insts, BUILTIN_CULL_PRIMITIVE_EXT),
            "{tag}: CullPrimitiveEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_SHADING_RATE_KHR),
            "{tag}: PrimitiveShadingRateKHR"
        );
        assert!(
            has_dec(&insts, DEC_PER_PRIMITIVE_EXT),
            "{tag}: PerPrimitiveEXT"
        );
    }

    let (ps_pre, ps_opt) = lower_and_audit(
        "ps_6_6_packed_mesh_vrs_shading_rate.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ps_pre", &ps_pre), ("ps_post", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(
            has_cap(&insts, CAP_FRAGMENT_FULLY_COVERED_EXT),
            "{tag}: FragmentFullyCoveredEXT"
        );
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADING_RATE_KHR),
            "{tag}: FragmentShadingRateKHR"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FULLY_COVERED_EXT),
            "{tag}: FullyCoveredEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SHADING_RATE_KHR),
            "{tag}: ShadingRateKHR"
        );
        assert!(has_builtin(&insts, BUILTIN_SAMPLE_ID), "{tag}: SampleId");
        assert!(
            has_builtin(&insts, BUILTIN_SAMPLE_MASK),
            "{tag}: SampleMask"
        );
    }
}

#[test]
fn entry846_fuzz_1000_dxil_spv_opt_validator() {
    let standalone_names = [
        "ps_6_6_sparse_residency_2darray_cubearray.dxil",
        "ps_6_6_sparse_residency_tex3d_load.dxil",
        "ps_6_6_conservative_vrs_sample_eval_cov.dxil",
        "cs_6_6_wave_multiprefix_vectors.dxil",
        "ps_6_6_quad_read_across_vectors.dxil",
        "cs_6_6_wave64_multiprefix_quad_half4.dxil",
        "cs_6_6_bindless_aliased_heaps_64bit_idx.dxil",
        "ps_6_6_bindless_nonuniform_sparse_sample.dxil",
        "as_6_6_dynamic_meshlet_cull.dxil",
        "ms_6_6_dynamic_counts_packed_16_32.dxil",
        "ps_6_6_packed_mesh_vrs_shading_rate.dxil",
    ];
    let lib_bytes = load_fixture("lib_6_6_dxr_anyhit_proc_intersect_chit_miss.dxil");

    let mut dxil_corpus: Vec<Vec<u8>> = standalone_names.iter().map(|n| load_fixture(n)).collect();
    dxil_corpus.push(lib_bytes.clone());

    let mut spv_corpus: Vec<Vec<u32>> = Vec::new();
    for name in standalone_names {
        let bytes = load_fixture(name);
        let c = parse_dxbc_container(&bytes).expect("seed parse");
        let lowered = lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
        spv_corpus.push(lowered.spirv.words);
    }
    let no_local: BTreeMap<u32, u32> = BTreeMap::new();
    for export in [
        "RayGenMain",
        "IntersectCapsule",
        "AnyHitCutout",
        "ClosestHitShade",
        "MissEnv",
    ] {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &lib_bytes,
            export,
            &no_local,
            WaveTarget::Wave64,
            None,
            (0x10DE, 0x2684, 560_000),
            None,
        )
        .expect("seed dxr lower");
        spv_corpus.push(compiled.spirv.words);
    }
    assert_eq!(dxil_corpus.len(), 12);
    assert_eq!(spv_corpus.len(), 16);

    // Deterministic xorshift64 PRNG
    let mut state: u64 = 0x8460_CAFE_BABE_1337;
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

    // 750 DXIL mutations -> parse_dxbc_container -> PSV0 -> reflection -> lower -> spv_opt -> validate_spirv
    for case_idx in 0..750usize {
        let mut buf = dxil_corpus[case_idx % dxil_corpus.len()].clone();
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
            if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz846", wave, None) {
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
        "entry846_fuzz_1000: dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
    );
}
