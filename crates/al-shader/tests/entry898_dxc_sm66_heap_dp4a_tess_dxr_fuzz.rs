//! Entry #898 integration tests:
//! 1. 15 real Microsoft DXC SM6.6 shader fixtures (`tests/fixtures/entry898/*.dxil`):
//!    - Dynamic resource/sampler heaps:
//!      `ps_6_6_dynamic_resource_sampler_heap.dxil` (`ResourceDescriptorHeap[]` +
//!      `SamplerDescriptorHeap[]` direct dynamic indexing + `NonUniformResourceIndex`).
//!    - DP4a packed ops (`-enable-16bit-types`):
//!      `cs_6_6_dp4a_pack_unpack_dot2add.dxil` (`pack_s8`, `pack_u8`, `unpack_s8s32`,
//!      `unpack_u8u32`, `dot4add_i8packed`, `dot4add_u8packed`, `dot2add`).
//!    - Explicit `[WaveSize(32)]` + `WaveMultiPrefixSum` + `WaveActiveProduct`:
//!      `cs_6_6_wavesize32_multiprefix_product.dxil`.
//!    - Barycentrics & interpolation modifiers:
//!      `ps_6_6_barycentrics_interp_modifiers.dxil` (`SV_Barycentrics`, `nointerpolation`,
//!      `noperspective`, `centroid`, `sample`).
//!    - VRS Tier 2 + conservative inner coverage:
//!      `ps_6_6_vrs_shadingrate_innercoverage.dxil` (`SV_ShadingRate`, `SV_InnerCoverage`).
//!    - Sparse `Texture3D`/`TextureCubeArray` + `CheckAccessFullyMapped` + `CalculateLevelOfDetail`:
//!      `ps_6_6_sparse_tex3d_cubearray_calc_lod.dxil`.
//!    - Templated `ByteAddressBuffer.Load<T>` / `RWByteAddressBuffer.Store<T>` (16/64-bit/struct)
//!      and `InterlockedCompareExchangeFloatBitwise` with explicit `[WaveSize(64)]`:
//!      `cs_6_6_bab_templated_load_store_fatomic.dxil`.
//!    - `AppendStructuredBuffer`/`ConsumeStructuredBuffer` counters + `globallycoherent` UAVs:
//!      `cs_6_6_append_consume_counters_coherent.dxil`.
//!    - `groupshared` nested struct arrays + `AllMemoryBarrierWithGroupSync` + divergent
//!      `NonUniformResourceIndex`:
//!      `cs_6_6_groupshared_nested_nonuniform.dxil`.
//!    - DXR 1.1 library (`CallableShader` / `CallShader`, `IntersectionShader` / `ReportHit`,
//!      `MissShader`):
//!      `lib_6_6_dxr_callable_intersection_miss.dxil`.
//!    - Quad and isoline tessellation HS/DS (`fractional_even` / `fractional_odd`):
//!      `hs_6_6_quad_fractional_even.dxil`,
//!      `ds_6_6_quad_tess_eval.dxil`,
//!      `hs_6_6_isoline_fractional_odd.dxil`,
//!      `ds_6_6_isoline_tess_eval.dxil`.
//!    - Embedded `[RootSignature("...")]` with static comparison/anisotropic samplers and root
//!      constants:
//!      `ps_6_6_embedded_rootsig_samplers.dxil`.
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt), and RDNA2/RDNA4 audit.
//! 3. Fast deterministic 1,000-case fuzzer executed on a tight 1 MiB thread stack.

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
    extract_dxil_wave_size, inspect_dxil_library_entries,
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
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_F_CONVERT: u16 = 115;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_INCREMENT: u16 = 232;
const OP_ATOMIC_I_DECREMENT: u16 = 233;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_LOOP_MERGE: u16 = 246;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;

// SPIR-V capabilities
const CAP_TESSELLATION: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_FRAGMENT_SHADING_RATE_KHR: u32 = 4422;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const CAP_FRAGMENT_FULLY_COVERED_EXT: u32 = 5265;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

// Execution models
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;

// Execution modes
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_ISOLINES: u32 = 25;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_COHERENT: u32 = 23;
const DEC_NON_UNIFORM: u32 = 5300;
const STORAGE_CLASS_WORKGROUP: u32 = 4;
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_SHADING_RATE_KHR: u32 = 4444;
const BUILTIN_FULLY_COVERED_EXT: u32 = 5264;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const ALL_FIXTURES: &[&str] = &[
    "ps_6_6_dynamic_resource_sampler_heap.dxil",
    "cs_6_6_dp4a_pack_unpack_dot2add.dxil",
    "cs_6_6_wavesize32_multiprefix_product.dxil",
    "ps_6_6_barycentrics_interp_modifiers.dxil",
    "ps_6_6_vrs_shadingrate_innercoverage.dxil",
    "ps_6_6_sparse_tex3d_cubearray_calc_lod.dxil",
    "cs_6_6_bab_templated_load_store_fatomic.dxil",
    "cs_6_6_append_consume_counters_coherent.dxil",
    "cs_6_6_groupshared_nested_nonuniform.dxil",
    "lib_6_6_dxr_callable_intersection_miss.dxil",
    "hs_6_6_quad_fractional_even.dxil",
    "ds_6_6_quad_tess_eval.dxil",
    "hs_6_6_isoline_fractional_odd.dxil",
    "ds_6_6_isoline_tess_eval.dxil",
    "ps_6_6_embedded_rootsig_samplers.dxil",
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
        "al_entry898_{}_{}.spv",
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
        .join("entry898")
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
fn entry898_dynamic_heap_dp4a_wavesize32() {
    let (heap_pre, heap_opt) = lower_and_audit(
        "ps_6_6_dynamic_resource_sampler_heap.dxil",
        WaveTarget::Wave64,
    );
    let (_heap_w32_pre, _heap_w32_opt) = lower_and_audit(
        "ps_6_6_dynamic_resource_sampler_heap.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("heap_pre", &heap_pre), ("heap_opt", &heap_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SHADER_NON_UNIFORM),
            "{tag}: expected ShaderNonUniform capability for dynamic descriptor heap"
        );
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: expected RuntimeDescriptorArray capability for dynamic descriptor heap"
        );
        assert!(
            has_decoration(&insts, DEC_NON_UNIFORM),
            "{tag}: expected NonUniform decoration"
        );
    }

    let (dp4a_pre, dp4a_opt) =
        lower_and_audit("cs_6_6_dp4a_pack_unpack_dot2add.dxil", WaveTarget::Wave64);
    let (_dp4a_w32_pre, _dp4a_w32_opt) =
        lower_and_audit("cs_6_6_dp4a_pack_unpack_dot2add.dxil", WaveTarget::Wave32);
    for (tag, words) in [("dp4a_pre", &dp4a_pre), ("dp4a_opt", &dp4a_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_FLOAT16),
            "{tag}: expected Float16 for dot2add"
        );
        assert!(
            has_op(&insts, OP_BIT_FIELD_S_EXTRACT),
            "{tag}: expected OpBitFieldSExtract for unpack_s8s32/dot4add_i8packed"
        );
        assert!(
            has_op(&insts, OP_BIT_FIELD_U_EXTRACT),
            "{tag}: expected OpBitFieldUExtract for unpack_u8u32/dot4add_u8packed"
        );
        assert!(
            has_op(&insts, OP_F_CONVERT),
            "{tag}: expected OpFConvert for dot2add fp16->fp32 accumulation"
        );
    }

    let w32_bytes = load_fixture("cs_6_6_wavesize32_multiprefix_product.dxil");
    let w32_container = parse_dxbc_container(&w32_bytes).expect("parse w32");
    assert_eq!(
        extract_dxil_wave_size(&w32_container).expect("extract wave size"),
        Some(32),
        "expected explicit [WaveSize(32)] reflected from DXIL metadata"
    );
    let (w32_pre, w32_opt) = lower_and_audit(
        "cs_6_6_wavesize32_multiprefix_product.dxil",
        WaveTarget::Wave32,
    );
    let (_w64_pre, _w64_opt) = lower_and_audit(
        "cs_6_6_wavesize32_multiprefix_product.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("w32_pre", &w32_pre), ("w32_opt", &w32_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: expected GroupNonUniformArithmetic"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MUL),
            "{tag}: expected OpGroupNonUniformFMul for WaveActiveProduct"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT)
                && has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST)
                && has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE)
                && has_op(&insts, OP_LOOP_MERGE),
            "{tag}: expected portable subgroup ballot/broadcast-first/shuffle loop for WaveMatch + WaveMultiPrefixSum"
        );
    }
}

#[test]
fn entry898_barycentrics_vrs_innercoverage_sparse_lod() {
    let (bary_pre, bary_opt) = lower_and_audit(
        "ps_6_6_barycentrics_interp_modifiers.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("bary_pre", &bary_pre), ("bary_opt", &bary_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_FRAGMENT_BARYCENTRIC_KHR),
            "{tag}: expected FragmentBarycentricKHR"
        );
        assert!(
            has_builtin(&insts, BUILTIN_BARY_COORD_KHR),
            "{tag}: expected BuiltIn::BaryCoordKHR"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: expected SampleRateShading for sample interpolation"
        );
        assert!(
            has_decoration(&insts, DEC_FLAT),
            "{tag}: expected Flat for nointerpolation"
        );
        assert!(
            has_decoration(&insts, DEC_NO_PERSPECTIVE),
            "{tag}: expected NoPerspective"
        );
        assert!(
            has_decoration(&insts, DEC_CENTROID),
            "{tag}: expected Centroid"
        );
        assert!(has_decoration(&insts, DEC_SAMPLE), "{tag}: expected Sample");
    }

    let (vrs_pre, vrs_opt) = lower_and_audit(
        "ps_6_6_vrs_shadingrate_innercoverage.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("vrs_pre", &vrs_pre), ("vrs_opt", &vrs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADING_RATE_KHR),
            "{tag}: expected FragmentShadingRateKHR"
        );
        assert!(
            has_builtin(&insts, BUILTIN_SHADING_RATE_KHR),
            "{tag}: expected BuiltIn::ShadingRateKHR"
        );
        assert!(
            has_cap(&insts, CAP_FRAGMENT_FULLY_COVERED_EXT),
            "{tag}: expected FragmentFullyCoveredEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_FULLY_COVERED_EXT),
            "{tag}: expected BuiltIn::FullyCoveredEXT"
        );
    }

    let (sp_pre, sp_opt) = lower_and_audit(
        "ps_6_6_sparse_tex3d_cubearray_calc_lod.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("sparse3d_pre", &sp_pre), ("sparse3d_opt", &sp_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: expected SparseResidency"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLED_CUBE_ARRAY),
            "{tag}: expected SampledCubeArray"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD),
            "{tag}: expected OpImageSparseSampleImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: expected OpImageSparseTexelsResident"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_LOD),
            "{tag}: expected OpImageQueryLod for CalculateLevelOfDetail"
        );
    }
}

#[test]
fn entry898_bab_templated_append_consume_groupshared_nonuniform() {
    let bab_bytes = load_fixture("cs_6_6_bab_templated_load_store_fatomic.dxil");
    let bab_container = parse_dxbc_container(&bab_bytes).expect("parse bab");
    assert_eq!(
        extract_dxil_wave_size(&bab_container).expect("extract wave size"),
        Some(64),
        "expected explicit [WaveSize(64)] reflected from DXIL metadata"
    );
    let (bab_pre, bab_opt) = lower_and_audit(
        "cs_6_6_bab_templated_load_store_fatomic.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("bab_pre", &bab_pre), ("bab_opt", &bab_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(has_cap(&insts, CAP_FLOAT64), "{tag}: Float64");
        assert!(
            has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: expected OpAtomicCompareExchange for InterlockedCompareExchangeFloatBitwise"
        );
    }

    let (ac_pre, ac_opt) = lower_and_audit(
        "cs_6_6_append_consume_counters_coherent.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("ac_pre", &ac_pre), ("ac_opt", &ac_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_decoration(&insts, DEC_COHERENT),
            "{tag}: expected Coherent decoration for globallycoherent UAVs"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD)
                || has_op(&insts, OP_ATOMIC_I_INCREMENT)
                || has_op(&insts, OP_ATOMIC_I_DECREMENT),
            "{tag}: expected atomic counter operations for Append/Consume/InterlockedAdd"
        );
    }

    let (gs_pre, gs_opt) = lower_and_audit(
        "cs_6_6_groupshared_nested_nonuniform.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("gs_pre", &gs_pre), ("gs_opt", &gs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: expected Workgroup variable for groupshared nested struct array"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: expected OpControlBarrier for AllMemoryBarrierWithGroupSync"
        );
        assert!(
            has_cap(&insts, CAP_SHADER_NON_UNIFORM),
            "{tag}: expected ShaderNonUniform"
        );
        assert!(
            has_decoration(&insts, DEC_NON_UNIFORM),
            "{tag}: expected NonUniform decoration"
        );
    }
}

#[test]
fn entry898_dxr_tessellation_embedded_rootsig_and_rdna_cache() {
    let dxr_bytes = load_fixture("lib_6_6_dxr_callable_intersection_miss.dxil");
    let dxr_entries =
        inspect_dxil_library_entries(&dxr_bytes).expect("inspect lib_6_6 DXR entries");
    assert_eq!(
        dxr_entries.len(),
        3,
        "expected 3 DXR exports (CallableEval, ProceduralIntersect, SkyMiss), got {dxr_entries:?}"
    );
    let no_local = BTreeMap::new();
    for (export_name, expected_stage, expected_model) in [
        (
            "CallableEval",
            ShaderStage::Callable,
            EXEC_MODEL_CALLABLE_KHR,
        ),
        (
            "ProceduralIntersect",
            ShaderStage::Intersection,
            EXEC_MODEL_INTERSECTION_KHR,
        ),
        ("SkyMiss", ShaderStage::Miss, EXEC_MODEL_MISS_KHR),
    ] {
        assert!(
            dxr_entries
                .iter()
                .any(|e| e.export_name == export_name && e.stage == expected_stage),
            "missing DXR export {export_name} ({expected_stage:?}) in {dxr_entries:?}"
        );
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &dxr_bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x1002, 0x7550, 25_000),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR export {export_name} failed: {e}"));
        let pre = compiled.spirv.words;
        validate_spirv(&pre).unwrap_or_else(|e| {
            panic!("internal validate_spirv pre-opt failed for {export_name}: {e}")
        });
        run_external_spirv_val(&format!("dxr_{export_name}_pre"), &pre);
        let (opt1, _) = optimize_spirv_with_stats(pre.clone())
            .unwrap_or_else(|e| panic!("spv_opt failed for {export_name}: {e}"));
        validate_spirv(&opt1).unwrap_or_else(|e| {
            panic!("internal validate_spirv post-opt failed for {export_name}: {e}")
        });
        run_external_spirv_val(&format!("dxr_{export_name}_post"), &opt1);
        let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("spv_opt pass 2");
        assert_eq!(opt1, opt2, "{export_name}: spv_opt fixed-point idempotence");

        for (tag, words) in [
            (format!("{export_name}_pre"), &pre),
            (format!("{export_name}_opt"), &opt1),
        ] {
            let insts = decode_spv_insts(words);
            assert!(
                has_cap(&insts, CAP_RAY_TRACING_KHR),
                "{tag}: expected RayTracingKHR"
            );
            assert!(
                has_entry_model(&insts, expected_model),
                "{tag}: expected execution model {expected_model}"
            );
            match expected_stage {
                ShaderStage::Callable => {
                    assert!(
                        has_storage_class_var(&insts, SC_INCOMING_CALLABLE_DATA_KHR),
                        "{tag}: expected IncomingCallableDataKHR"
                    );
                }
                ShaderStage::Intersection => {
                    assert!(
                        has_op(&insts, OP_REPORT_INTERSECTION_KHR),
                        "{tag}: expected OpReportIntersectionKHR"
                    );
                    assert!(
                        has_storage_class_var(&insts, SC_HIT_ATTRIBUTE_KHR),
                        "{tag}: expected HitAttributeKHR"
                    );
                }
                ShaderStage::Miss => {
                    assert!(
                        has_op(&insts, OP_EXECUTE_CALLABLE_KHR),
                        "{tag}: expected OpExecuteCallableKHR for CallShader"
                    );
                    assert!(
                        has_storage_class_var(&insts, SC_INCOMING_RAY_PAYLOAD_KHR),
                        "{tag}: expected IncomingRayPayloadKHR"
                    );
                    assert!(
                        has_storage_class_var(&insts, SC_CALLABLE_DATA_KHR),
                        "{tag}: expected CallableDataKHR"
                    );
                }
                _ => {}
            }
        }
    }

    let (hs_quad_pre, hs_quad_opt) =
        lower_and_audit("hs_6_6_quad_fractional_even.dxil", WaveTarget::Wave64);
    for (tag, words) in [("hs_quad_pre", &hs_quad_pre), ("hs_quad_opt", &hs_quad_opt)] {
        validate_tessellation_spirv(words)
            .unwrap_or_else(|e| panic!("validate_tessellation_spirv failed for {tag}: {e}"));
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TESSELLATION_CONTROL),
            "{tag}: expected TessellationControl"
        );
        assert!(
            has_cap(&insts, CAP_TESSELLATION),
            "{tag}: expected Tessellation capability"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_VERTICES),
            "{tag}: expected OutputVertices execution mode on TessellationControl"
        );
        assert!(
            has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER),
            "{tag}: expected BuiltIn::TessLevelOuter"
        );
        assert!(
            has_builtin(&insts, BUILTIN_TESS_LEVEL_INNER),
            "{tag}: expected BuiltIn::TessLevelInner"
        );
    }

    let (ds_quad_pre, ds_quad_opt) =
        lower_and_audit("ds_6_6_quad_tess_eval.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ds_quad_pre", &ds_quad_pre), ("ds_quad_opt", &ds_quad_opt)] {
        validate_tessellation_spirv(words)
            .unwrap_or_else(|e| panic!("validate_tessellation_spirv failed for {tag}: {e}"));
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TESSELLATION_EVALUATION),
            "{tag}: expected TessellationEvaluation"
        );
        assert!(
            has_cap(&insts, CAP_TESSELLATION),
            "{tag}: expected Tessellation capability"
        );
        assert!(has_exec_mode(&insts, EXEC_MODE_QUADS), "{tag}: Quads");
        assert!(
            has_builtin(&insts, BUILTIN_TESS_COORD),
            "{tag}: expected BuiltIn::TessCoord for SV_DomainLocation"
        );
    }

    let (hs_iso_pre, hs_iso_opt) =
        lower_and_audit("hs_6_6_isoline_fractional_odd.dxil", WaveTarget::Wave64);
    for (tag, words) in [("hs_iso_pre", &hs_iso_pre), ("hs_iso_opt", &hs_iso_opt)] {
        validate_tessellation_spirv(words)
            .unwrap_or_else(|e| panic!("validate_tessellation_spirv failed for {tag}: {e}"));
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TESSELLATION_CONTROL),
            "{tag}: expected TessellationControl"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_VERTICES),
            "{tag}: expected OutputVertices execution mode on TessellationControl"
        );
        assert!(
            has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER),
            "{tag}: expected BuiltIn::TessLevelOuter"
        );
    }

    let (ds_iso_pre, ds_iso_opt) =
        lower_and_audit("ds_6_6_isoline_tess_eval.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ds_iso_pre", &ds_iso_pre), ("ds_iso_opt", &ds_iso_opt)] {
        validate_tessellation_spirv(words)
            .unwrap_or_else(|e| panic!("validate_tessellation_spirv failed for {tag}: {e}"));
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TESSELLATION_EVALUATION),
            "{tag}: expected TessellationEvaluation"
        );
        assert!(has_exec_mode(&insts, EXEC_MODE_ISOLINES), "{tag}: Isolines");
        assert!(
            has_builtin(&insts, BUILTIN_TESS_COORD),
            "{tag}: expected BuiltIn::TessCoord for SV_DomainLocation"
        );
    }

    let (rs_pre, rs_opt) =
        lower_and_audit("ps_6_6_embedded_rootsig_samplers.dxil", WaveTarget::Wave64);
    for (tag, words) in [("rs_pre", &rs_pre), ("rs_opt", &rs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
    }
    let rs_bytes = load_fixture("ps_6_6_embedded_rootsig_samplers.dxil");
    let rs_container = parse_dxbc_container(&rs_bytes).expect("parse rootsig container");
    assert!(
        rs_container.chunks.iter().any(|c| &c.fourcc == b"RTS0"),
        "expected embedded RTS0 root signature chunk"
    );
    let parsed_rs = parse_dxbc_root_signature(&rs_bytes)
        .expect("parse_dxbc_root_signature")
        .expect("embedded root signature must be present");
    assert_eq!(
        parsed_rs.parameters.len(),
        2,
        "expected 2 root parameters (RootConstants + DescriptorTable)"
    );
    assert_eq!(
        parsed_rs.static_samplers.len(),
        2,
        "expected 2 static samplers (anisotropic + comparison)"
    );
    assert!(
        parsed_rs
            .static_samplers
            .iter()
            .any(|s| s.max_anisotropy == 8),
        "expected anisotropic static sampler with maxAnisotropy=8"
    );
    assert!(
        parsed_rs
            .static_samplers
            .iter()
            .any(|s| s.comparison_func != 0),
        "expected comparison static sampler"
    );

    // LocalShaderCache Wave32 vs Wave64 key separation
    let cs_bytes = load_fixture("cs_6_6_dp4a_pack_unpack_dot2add.dxil");
    let (_dp4a_pre, dp4a_opt) =
        lower_and_audit("cs_6_6_dp4a_pack_unpack_dot2add.dxil", WaveTarget::Wave64);
    let cache_dir = std::env::temp_dir().join(format!("al_entry898_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_dp4a_pack_unpack_dot2add.dxil",
        source_bytes: &cs_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry898-audit",
        device_vendor_id: 0x1002,
        device_id: 0x7550,
        driver_version: 25_000,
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
        .load_or_compile_bytes("dp4a_w64", &key64, None, || {
            let report = validate_spirv(&dp4a_opt)?;
            Ok((dp4a_opt.len(), dp4a_opt.clone(), report))
        })
        .expect("cache miss64");
    assert!(!miss64.cache_hit);
    let hit64 = cache
        .load_or_compile_bytes("dp4a_w64", &key64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit64");
    assert!(hit64.cache_hit);
    assert_eq!(hit64.spirv_words, dp4a_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry898_rdna2_rdna4_wave_audit",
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
fn entry898_fuzz_1000_dxil_spv_opt_validator_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry898_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(ALL_FIXTURES.len());
            let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(ALL_FIXTURES.len());

            for &name in ALL_FIXTURES {
                let bytes = load_fixture(name);
                let c = parse_dxbc_container(&bytes).expect("seed parse");
                let lowered =
                    lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
                dxil_corpus.push(bytes);
                spv_corpus.push(lowered.spirv.words);
            }
            assert_eq!(dxil_corpus.len(), ALL_FIXTURES.len());
            assert_eq!(spv_corpus.len(), ALL_FIXTURES.len());

            let mut state: u64 = 0x8980_CAFE_BABE_1337;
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
                    let _ = inspect_dxil_library_entries(&buf);
                    let _ = extract_dxil_spirv_bindings_and_wg(&container);
                    let wave = if case_idx % 2 == 0 {
                        WaveTarget::Wave64
                    } else {
                        WaveTarget::Wave32
                    };
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz898", wave, None) {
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

            assert!(dxbc_ok > 50, "expected >= 50 valid mutated DXBC containers, got {dxbc_ok}");
            assert!(lower_ok > 20, "expected >= 20 valid mutated lowerings, got {lower_ok}");
            assert!(opt_ok > 20, "expected >= 20 valid mutated optimizations, got {opt_ok}");
            eprintln!(
                "entry898 fuzz complete (1 MiB stack): dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB stack fuzzer thread");

    handle
        .join()
        .expect("1 MiB stack fuzzer thread panicked or overflowed stack");
}
