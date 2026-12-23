use std::collections::BTreeMap;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::{compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_I_SUB: u16 = 235;

const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5306;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;

const DEC_NON_UNIFORM: u32 = 5300;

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

fn count_op(insts: &[(u16, Vec<u32>)], target: u16) -> usize {
    insts.iter().filter(|(op, _)| *op == target).count()
}

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn maybe_dump_spv(subdir: &str, name: &str, words: &[u32]) {
    if let Ok(dir) = std::env::var("AL_SHADER_ENTRY756_DUMP_SPV") {
        let out_dir = std::path::Path::new(&dir).join(subdir);
        let _ = std::fs::create_dir_all(&out_dir);
        let path = out_dir.join(format!("{name}.spv"));
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(&path, &bytes).expect("write dumped spv");
    }
}

fn lower_and_opt_stage_fixture(
    name: &str,
    bytes: &[u8],
    expected_stage: ShaderStage,
) -> (Vec<u32>, Vec<u32>) {
    let parsed = parse_dxbc_container(bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
    let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
    assert_eq!(lowered.stage, expected_stage, "{name}: stage mismatch");
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: raw validate_spirv failed: {e:?}"));
    maybe_dump_spv("raw", name, &lowered.spirv.words);

    let (opt_words, stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
    assert!(
        stats.insts_before > 0,
        "{name}: spv_opt failed to parse module (silently skipped)"
    );
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{name}: post-opt validate_spirv failed: {e:?}"));
    maybe_dump_spv("opt", name, &opt_words);
    (lowered.spirv.words, opt_words)
}

#[test]
fn entry756_dxc_ps65_tex1d_3d_cube_matrix() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry756/ps_6_5_tex1d_3d_cube.dxil");
    let (raw, opt) =
        lower_and_opt_stage_fixture("entry756_ps_6_5_tex1d_3d_cube", DXIL, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_cap(&insts, CAP_SAMPLED_1D), "{tag}: missing Sampled1D");
        assert!(
            has_cap(&insts, CAP_SAMPLED_CUBE_ARRAY),
            "{tag}: missing SampledCubeArray"
        );
        assert!(
            has_cap(&insts, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: missing OpImageSampleExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
            "{tag}: missing OpImageSampleDrefImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: missing OpImageSampleDrefExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_FETCH),
            "{tag}: missing OpImageFetch"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SIZE_LOD),
            "{tag}: missing OpImageQuerySizeLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_LEVELS),
            "{tag}: missing OpImageQueryLevels"
        );
        // Verify Dim=1D(0), 3D(2), Cube(3) image types exist.
        let has_dim = |dim: u32, arrayed: u32| {
            insts.iter().any(|(op, ops)| {
                *op == OP_TYPE_IMAGE
                    && ops.get(2).copied() == Some(dim)
                    && ops.get(4).copied() == Some(arrayed)
            })
        };
        assert!(has_dim(0, 0), "{tag}: missing 1D image type");
        assert!(has_dim(0, 1), "{tag}: missing 1DArray image type");
        assert!(has_dim(2, 0), "{tag}: missing 3D image type");
        assert!(has_dim(3, 0), "{tag}: missing Cube image type");
        assert!(has_dim(3, 1), "{tag}: missing CubeArray image type");
    }
}

#[test]
fn entry756_dxc_ps65_msaa_and_gather_cmp() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry756/ps_6_5_msaa_gather_cmp.dxil");
    let (raw, opt) = lower_and_opt_stage_fixture(
        "entry756_ps_6_5_msaa_gather_cmp",
        DXIL,
        ShaderStage::Fragment,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLED_CUBE_ARRAY),
            "{tag}: missing SampledCubeArray"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SIZE),
            "{tag}: missing OpImageQuerySize for MSAA"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SAMPLES),
            "{tag}: missing OpImageQuerySamples for MSAA"
        );
        assert!(
            count_op(&insts, OP_IMAGE_FETCH) >= 2,
            "{tag}: expected MSAA OpImageFetch"
        );
        assert!(
            count_op(&insts, OP_IMAGE_DREF_GATHER) >= 5,
            "{tag}: expected 5 OpImageDrefGather ops"
        );
    }
}

#[test]
fn entry756_dxc_ps65_sparse_residency() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry756/ps_6_5_sparse_residency.dxil");
    let (raw, opt) = lower_and_opt_stage_fixture(
        "entry756_ps_6_5_sparse_residency",
        DXIL,
        ShaderStage::Fragment,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: missing SparseResidency"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: missing OpImageSparseTexelsResident"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD)
                || has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD)
                || has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD)
                || has_op(&insts, OP_IMAGE_SPARSE_FETCH)
                || has_op(&insts, OP_IMAGE_SPARSE_GATHER)
                || has_op(&insts, OP_IMAGE_SPARSE_DREF_GATHER),
            "{tag}: missing sparse image ops"
        );
    }
}

#[test]
fn entry756_dxc_cs66_typed_and_raw_buffers() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry756/cs_6_6_typed_raw_buffers.dxil");
    let (raw, opt) = lower_and_opt_stage_fixture(
        "entry756_cs_6_6_typed_raw_buffers",
        DXIL,
        ShaderStage::Compute,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        // All 5 buffers (Buffer<float4>, Buffer<uint4>, ByteAddressBuffer, RWBuffer<uint4>, RWByteAddressBuffer)
        // must query dimensions via OpArrayLength.
        assert_eq!(
            count_op(&insts, OP_ARRAY_LENGTH),
            5,
            "{tag}: expected 5 OpArrayLength ops for typed + raw buffers"
        );
    }
}

#[test]
fn entry756_dxc_cs66_append_consume_counter() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry756/cs_6_6_append_consume_counter.dxil");
    let (raw, opt) = lower_and_opt_stage_fixture(
        "entry756_cs_6_6_append_consume_counter",
        DXIL,
        ShaderStage::Compute,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_op(&insts, OP_ATOMIC_I_ADD) || has_op(&insts, OP_ATOMIC_I_SUB),
            "{tag}: expected counter atomic ops for Append/Consume/IncrementCounter/DecrementCounter"
        );
    }
}

#[test]
fn entry756_dxc_cs66_nonuniform_resources() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry756/cs_6_6_nonuniform_resources.dxil");
    let (raw, opt) = lower_and_opt_stage_fixture(
        "entry756_cs_6_6_nonuniform_resources",
        DXIL,
        ShaderStage::Compute,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_cap(&insts, CAP_SHADER_NON_UNIFORM),
            "{tag}: missing ShaderNonUniform"
        );
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: missing RuntimeDescriptorArray"
        );
        assert!(
            has_cap(&insts, CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
            "{tag}: missing UniformBufferArrayNonUniformIndexing"
        );
        assert!(
            has_cap(&insts, CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
            "{tag}: missing StorageBufferArrayNonUniformIndexing"
        );
        assert!(
            has_cap(&insts, CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
            "{tag}: missing StorageImageArrayNonUniformIndexing"
        );
        assert!(
            has_decoration(&insts, DEC_NON_UNIFORM),
            "{tag}: missing NonUniform decoration"
        );
    }
}

#[test]
fn entry756_dxc_cs66_rwtex_1d_3d_dims_and_buffer_residency() {
    const DXIL: &[u8] = include_bytes!("fixtures/entry756/cs_6_6_rwtex_1d_3d_dims.dxil");
    let (raw, opt) = lower_and_opt_stage_fixture(
        "entry756_cs_6_6_rwtex_1d_3d_dims",
        DXIL,
        ShaderStage::Compute,
    );
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_cap(&insts, CAP_IMAGE_1D), "{tag}: missing Image1D");
        assert!(
            has_cap(&insts, CAP_IMAGE_QUERY),
            "{tag}: missing ImageQuery"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SIZE),
            "{tag}: missing OpImageQuerySize"
        );
        assert!(has_op(&insts, OP_IMAGE_READ), "{tag}: missing OpImageRead");
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: missing OpImageWrite"
        );
        // StorageBuffer loads are always resident in Vulkan; must NOT pass literal 0 to OpImageSparseTexelsResident.
        assert!(
            !has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: non-sparse buffer residency must fold to true instead of OpImageSparseTexelsResident(0)"
        );
    }
}

#[test]
fn entry756_spv_opt_soundness_audit_all_dxc_fixtures() {
    let stage_fixtures: &[(&str, &[u8], ShaderStage)] = &[
        // Entry #731
        (
            "e731_sm64_hyperbolic_double_msad_dot4",
            include_bytes!("fixtures/entry731/sm64_hyperbolic_double_msad_dot4.dxil"),
            ShaderStage::Compute,
        ),
        (
            "e731_sm66_fp16_double_fma_pack4x8",
            include_bytes!("fixtures/entry731/sm66_fp16_double_fma_pack4x8.dxil"),
            ShaderStage::Compute,
        ),
        // Entry #735
        (
            "e735_sm65_amplification",
            include_bytes!("fixtures/entry735/sm65_amplification.dxil"),
            ShaderStage::Amplification,
        ),
        (
            "e735_sm65_as_mixed_groupshared",
            include_bytes!("fixtures/entry735/sm65_as_mixed_groupshared.dxil"),
            ShaderStage::Amplification,
        ),
        (
            "e735_sm65_mesh",
            include_bytes!("fixtures/entry735/sm65_mesh.dxil"),
            ShaderStage::Mesh,
        ),
        (
            "e735_sm65_mesh_lines",
            include_bytes!("fixtures/entry735/sm65_mesh_lines.dxil"),
            ShaderStage::Mesh,
        ),
        (
            "e735_sm65_rayquery_cs",
            include_bytes!("fixtures/entry735/sm65_rayquery_cs.dxil"),
            ShaderStage::Compute,
        ),
        (
            "e735_sm65_rayquery_dual_and_cand",
            include_bytes!("fixtures/entry735/sm65_rayquery_dual_and_cand.dxil"),
            ShaderStage::Compute,
        ),
        (
            "e735_sm65_rayquery_procedural",
            include_bytes!("fixtures/entry735/sm65_rayquery_procedural.dxil"),
            ShaderStage::Compute,
        ),
        (
            "e735_sm65_rayquery_ps",
            include_bytes!("fixtures/entry735/sm65_rayquery_ps.dxil"),
            ShaderStage::Fragment,
        ),
        (
            "e735_sm66_bindless_advanced",
            include_bytes!("fixtures/entry735/sm66_bindless_advanced.dxil"),
            ShaderStage::Compute,
        ),
        (
            "e735_sm66_bindless_heap",
            include_bytes!("fixtures/entry735/sm66_bindless_heap.dxil"),
            ShaderStage::Compute,
        ),
        (
            "e735_sm66_bindless_rayquery",
            include_bytes!("fixtures/entry735/sm66_bindless_rayquery.dxil"),
            ShaderStage::Compute,
        ),
        (
            "e735_sm66_bindless_shapes_phi",
            include_bytes!("fixtures/entry735/sm66_bindless_shapes_phi.dxil"),
            ShaderStage::Compute,
        ),
        // Entry #750
        (
            "e750_hs_6_5_tri",
            include_bytes!("fixtures/entry750/hs_6_5_tri.dxil"),
            ShaderStage::Hull,
        ),
        (
            "e750_ds_6_5_tri",
            include_bytes!("fixtures/entry750/ds_6_5_tri.dxil"),
            ShaderStage::Domain,
        ),
        (
            "e750_hs_6_5_quad",
            include_bytes!("fixtures/entry750/hs_6_5_quad.dxil"),
            ShaderStage::Hull,
        ),
        (
            "e750_ds_6_5_quad",
            include_bytes!("fixtures/entry750/ds_6_5_quad.dxil"),
            ShaderStage::Domain,
        ),
        (
            "e750_gs_6_5_layered",
            include_bytes!("fixtures/entry750/gs_6_5_layered.dxil"),
            ShaderStage::Geometry,
        ),
        (
            "e750_gs_6_5_multistream",
            include_bytes!("fixtures/entry750/gs_6_5_multistream.dxil"),
            ShaderStage::Geometry,
        ),
        (
            "e750_ps_6_5_eval_depth_ge",
            include_bytes!("fixtures/entry750/ps_6_5_eval_depth_ge.dxil"),
            ShaderStage::Fragment,
        ),
        (
            "e750_ps_6_5_inner_cov_depth_le",
            include_bytes!("fixtures/entry750/ps_6_5_inner_cov_depth_le.dxil"),
            ShaderStage::Fragment,
        ),
        (
            "e750_cs_6_6_atomics_packed",
            include_bytes!("fixtures/entry750/cs_6_6_atomics_packed.dxil"),
            ShaderStage::Compute,
        ),
        (
            "e750_cs_6_6_derivatives",
            include_bytes!("fixtures/entry750/cs_6_6_derivatives.dxil"),
            ShaderStage::Compute,
        ),
    ];

    let mut total_audited = 0usize;
    for &(name, bytes, stage) in stage_fixtures {
        let _ = lower_and_opt_stage_fixture(name, bytes, stage);
        total_audited += 1;
    }

    // Entry #742 DXR lib_6_5 / lib_6_6 fixtures (all library entry points).
    let lib_fixtures: &[(&str, &[u8])] = &[
        (
            "e742_dxr_lib65_procedural",
            include_bytes!("fixtures/entry742/dxr_lib65_procedural.dxil"),
        ),
        (
            "e742_dxr_lib66_advanced",
            include_bytes!("fixtures/entry742/dxr_lib66_advanced.dxil"),
        ),
        (
            "e742_dxr_lib66_bindless_sbt",
            include_bytes!("fixtures/entry742/dxr_lib66_bindless_sbt.dxil"),
        ),
        (
            "e742_dxr_lib66_pipeline",
            include_bytes!("fixtures/entry742/dxr_lib66_pipeline.dxil"),
        ),
    ];

    for &(lib_name, bytes) in lib_fixtures {
        let entries = inspect_dxil_library_entries(bytes)
            .unwrap_or_else(|e| panic!("{lib_name}: inspect_dxil_library_entries failed: {e:?}"));
        assert!(!entries.is_empty(), "{lib_name}: expected library entries");
        let empty_local = BTreeMap::new();
        for entry in entries {
            let full_name = format!("{lib_name}__{}", entry.export_name);
            let (lowered, _) = compile_dxil_library_entry_to_spirv(
                bytes,
                &entry.export_name,
                &empty_local,
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            )
            .unwrap_or_else(|e| {
                panic!("{full_name}: compile_dxil_library_entry_to_spirv failed: {e:?}")
            });
            validate_spirv(&lowered.spirv.words)
                .unwrap_or_else(|e| panic!("{full_name}: raw validate_spirv failed: {e:?}"));
            maybe_dump_spv("raw", &full_name, &lowered.spirv.words);

            let (opt_words, stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
                .unwrap_or_else(|e| panic!("{full_name}: optimize_spirv_with_stats failed: {e:?}"));
            assert!(
                stats.insts_before > 0,
                "{full_name}: spv_opt failed to parse module (silently skipped)"
            );
            validate_spirv(&opt_words)
                .unwrap_or_else(|e| panic!("{full_name}: post-opt validate_spirv failed: {e:?}"));
            maybe_dump_spv("opt", &full_name, &opt_words);
            total_audited += 1;
        }
    }

    assert!(
        total_audited >= 38,
        "expected at least 38 pre-existing DXC shaders audited, got {total_audited}"
    );
}
