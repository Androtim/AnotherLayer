use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::{
    extract_dxil_spirv_bindings_and_wg, extract_dxil_wave_size, lower_dxil_container_to_spirv,
};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Execution modes
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;

// Decorations, storage classes, builtins
const DEC_BUILT_IN: u32 = 11;
const DEC_PATCH: u32 = 15;
const DEC_LOCATION: u32 = 30;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;

const BUILTIN_CLIP_DISTANCE: u32 = 3;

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

fn count_op(insts: &[(u16, Vec<u32>)], target: u16) -> usize {
    insts.iter().filter(|(op, _)| *op == target).count()
}

fn has_op(insts: &[(u16, Vec<u32>)], target: u16) -> bool {
    count_op(insts, target) > 0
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

fn has_exec_mode_arg(insts: &[(u16, Vec<u32>)], mode: u32, arg: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(mode)
            && ops.get(2).copied() == Some(arg)
    })
}

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    const OP_MEMBER_DECORATE: u16 = 72;
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILT_IN)
            && ops.get(2).copied() == Some(builtin))
            || (*op == OP_MEMBER_DECORATE
                && ops.get(2).copied() == Some(DEC_BUILT_IN)
                && ops.get(3).copied() == Some(builtin))
    })
}

fn collect_io_locations(
    insts: &[(u16, Vec<u32>)],
    storage_class: u32,
) -> (BTreeSet<u32>, BTreeSet<u32>) {
    let mut var_sc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut patch_vars: BTreeSet<u32> = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_VARIABLE && ops.len() >= 3 {
            var_sc.insert(ops[1], ops[2]);
        } else if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_PATCH) {
            if let Some(&id) = ops.first() {
                patch_vars.insert(id);
            }
        }
    }
    let mut normal_locs = BTreeSet::new();
    let mut patch_locs = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_LOCATION) {
            if let (Some(&id), Some(&loc)) = (ops.first(), ops.get(2)) {
                if var_sc.get(&id).copied() == Some(storage_class) {
                    if patch_vars.contains(&id) {
                        patch_locs.insert(loc);
                    } else {
                        normal_locs.insert(loc);
                    }
                }
            }
        }
    }
    (normal_locs, patch_locs)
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry800_val");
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

fn lower_and_validate(name: &str, bytes: &[u8], expected_stage: ShaderStage) -> Vec<u32> {
    let parsed = parse_dxbc_container(bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
    let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
    assert_eq!(lowered.stage, expected_stage, "{name}: stage mismatch");
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(raw) failed: {e:?}"));
    run_external_spirv_val(name, "raw", &lowered.spirv.words);

    let (opt_words, _stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(opt) failed: {e:?}"));
    run_external_spirv_val(name, "opt", &opt_words);
    opt_words
}

#[test]
fn entry800_dxc_ps_sample_cmp_ms_lod() {
    let spv = lower_and_validate(
        "ps_6_6_sample_cmp_ms_lod",
        include_bytes!("fixtures/entry800/ps_6_6_sample_cmp_ms_lod.dxil"),
        ShaderStage::Fragment,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(
        has_cap(&insts, CAP_IMAGE_QUERY),
        "expected ImageQuery capability"
    );
    assert!(
        has_op(&insts, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
        "expected OpImageSampleDrefImplicitLod for SampleCmp"
    );
    assert!(
        has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
        "expected OpImageSampleDrefExplicitLod for SampleCmpLevelZero"
    );
    assert!(
        has_op(&insts, OP_IMAGE_DREF_GATHER),
        "expected OpImageDrefGather for GatherCmpRed"
    );
    assert!(
        has_op(&insts, OP_IMAGE_FETCH),
        "expected OpImageFetch for Texture2DMS::Load"
    );
    assert!(
        has_op(&insts, OP_IMAGE_QUERY_SIZE) || has_op(&insts, OP_IMAGE_QUERY_SAMPLES),
        "expected OpImageQuerySize or OpImageQuerySamples for Texture2DMS::GetDimensions"
    );
    assert!(
        count_op(&insts, OP_IMAGE_QUERY_LOD) >= 2,
        "expected >=2 OpImageQueryLod for TextureCube + Texture3D CalculateLevelOfDetail"
    );
    assert!(
        count_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 2,
        "expected >=2 OpImageSampleExplicitLod for TextureCube + Texture3D SampleLevel"
    );
}

#[test]
fn entry800_dxc_cs_compute_derivatives_sample() {
    let spv = lower_and_validate(
        "cs_6_6_compute_derivatives_sample",
        include_bytes!("fixtures/entry800/cs_6_6_compute_derivatives_sample.dxil"),
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(
        has_cap(&insts, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR),
        "expected ComputeDerivativeGroupQuadsKHR capability"
    );
    assert!(
        has_exec_mode(&insts, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR),
        "expected DerivativeGroupQuadsKHR execution mode"
    );
    assert!(
        has_cap(&insts, CAP_DERIVATIVE_CONTROL),
        "expected DerivativeControl capability"
    );
    assert!(has_op(&insts, OP_DPDX_FINE), "expected OpDPdxFine");
    assert!(has_op(&insts, OP_DPDY_FINE), "expected OpDPdyFine");
    assert!(has_op(&insts, OP_DPDX_COARSE), "expected OpDPdxCoarse");
    assert!(has_op(&insts, OP_DPDY_COARSE), "expected OpDPdyCoarse");
    assert!(
        count_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD) >= 4,
        "expected >=4 OpImageSampleImplicitLod in cs_6_6 (Sample, SampleBias, Cube, 3D)"
    );
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_IMAGE_FETCH));
    assert!(count_op(&insts, OP_IMAGE_QUERY_LOD) >= 2);
}

#[test]
fn entry800_dxc_typed_uav_load_store_cs_and_ps() {
    let cs_bytes = include_bytes!("fixtures/entry800/cs_6_6_typed_uav_load_store.dxil");
    let cs_parsed = parse_dxbc_container(cs_bytes).expect("parse cs typed uav");
    let (cs_stage, cs_wg, cs_bindings) =
        extract_dxil_spirv_bindings_and_wg(&cs_parsed).expect("extract cs typed uav bindings");
    assert_eq!(cs_stage, ShaderStage::Compute);
    assert_eq!(cs_wg, [4, 4, 4], "expected [numthreads(4,4,4)]");
    assert_eq!(
        cs_bindings.len(),
        10,
        "expected 10 typed UAV bindings in cs"
    );

    let cs_spv = lower_and_validate(
        "cs_6_6_typed_uav_load_store",
        cs_bytes,
        ShaderStage::Compute,
    );
    let cs_insts = decode_spv_insts(&cs_spv);
    assert!(has_entry_model(&cs_insts, EXEC_MODEL_GL_COMPUTE));
    assert!(
        count_op(&cs_insts, OP_IMAGE_READ) >= 10,
        "expected >=10 OpImageRead in cs typed UAV, got {}",
        count_op(&cs_insts, OP_IMAGE_READ)
    );
    assert!(
        count_op(&cs_insts, OP_IMAGE_WRITE) >= 10,
        "expected >=10 OpImageWrite in cs typed UAV, got {}",
        count_op(&cs_insts, OP_IMAGE_WRITE)
    );

    let ps_bytes = include_bytes!("fixtures/entry800/ps_6_6_typed_uav_load_store.dxil");
    let ps_parsed = parse_dxbc_container(ps_bytes).expect("parse ps typed uav");
    let (ps_stage, _, ps_bindings) =
        extract_dxil_spirv_bindings_and_wg(&ps_parsed).expect("extract ps typed uav bindings");
    assert_eq!(ps_stage, ShaderStage::Fragment);
    assert_eq!(
        ps_bindings.len(),
        10,
        "expected 10 typed UAV bindings in ps"
    );

    let ps_spv = lower_and_validate(
        "ps_6_6_typed_uav_load_store",
        ps_bytes,
        ShaderStage::Fragment,
    );
    let ps_insts = decode_spv_insts(&ps_spv);
    assert!(has_entry_model(&ps_insts, EXEC_MODEL_FRAGMENT));
    assert!(
        count_op(&ps_insts, OP_IMAGE_READ) >= 10,
        "expected >=10 OpImageRead in ps typed UAV, got {}",
        count_op(&ps_insts, OP_IMAGE_READ)
    );
    assert!(
        count_op(&ps_insts, OP_IMAGE_WRITE) >= 10,
        "expected >=10 OpImageWrite in ps typed UAV, got {}",
        count_op(&ps_insts, OP_IMAGE_WRITE)
    );
}

#[test]
fn entry800_dxc_groupshared_2d_soa_wave_bit_minmax_prefix() {
    let spv = lower_and_validate(
        "cs_6_6_groupshared_2d_wave_bit_minmax_prefix",
        include_bytes!("fixtures/entry800/cs_6_6_groupshared_2d_wave_bit_minmax_prefix.dxil"),
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    let wg_vars = insts
        .iter()
        .filter(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(SC_WORKGROUP))
        .count();
    assert!(
        wg_vars >= 3,
        "expected >=3 Workgroup variables (2D arrays + SoA), got {wg_vars}"
    );
    assert!(
        has_op(&insts, OP_CONTROL_BARRIER),
        "expected OpControlBarrier"
    );
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_AND));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_OR));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_XOR));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_S_MIN));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_S_MAX));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_U_MIN));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_U_MAX));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_F_MIN));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_F_MAX));
    assert!(
        count_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD) >= 2,
        "expected >=2 OpGroupNonUniformIAdd for int + uint WavePrefixSum"
    );
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_F_ADD));
}

#[test]
fn entry800_dxc_5stage_pipeline_vs_hs_ds_gs_ps_interface_match() {
    let vs_spv = lower_and_validate(
        "vs_6_6_pipeline5",
        include_bytes!("fixtures/entry800/vs_6_6_pipeline5.dxil"),
        ShaderStage::Vertex,
    );
    let hs_spv = lower_and_validate(
        "hs_6_6_pipeline5",
        include_bytes!("fixtures/entry800/hs_6_6_pipeline5.dxil"),
        ShaderStage::Hull,
    );
    let ds_spv = lower_and_validate(
        "ds_6_6_pipeline5",
        include_bytes!("fixtures/entry800/ds_6_6_pipeline5.dxil"),
        ShaderStage::Domain,
    );
    let gs_spv = lower_and_validate(
        "gs_6_6_pipeline5",
        include_bytes!("fixtures/entry800/gs_6_6_pipeline5.dxil"),
        ShaderStage::Geometry,
    );
    let ps_spv = lower_and_validate(
        "ps_6_6_pipeline5",
        include_bytes!("fixtures/entry800/ps_6_6_pipeline5.dxil"),
        ShaderStage::Fragment,
    );

    let vs_i = decode_spv_insts(&vs_spv);
    let hs_i = decode_spv_insts(&hs_spv);
    let ds_i = decode_spv_insts(&ds_spv);
    let gs_i = decode_spv_insts(&gs_spv);
    let ps_i = decode_spv_insts(&ps_spv);

    assert!(has_entry_model(&vs_i, EXEC_MODEL_VERTEX));
    assert!(has_entry_model(&hs_i, EXEC_MODEL_TESSELLATION_CONTROL));
    assert!(has_entry_model(&ds_i, EXEC_MODEL_TESSELLATION_EVALUATION));
    assert!(has_entry_model(&gs_i, EXEC_MODEL_GEOMETRY));
    assert!(has_entry_model(&ps_i, EXEC_MODEL_FRAGMENT));

    assert!(has_cap(&hs_i, CAP_TESSELLATION));
    assert!(has_exec_mode_arg(&hs_i, EXEC_MODE_OUTPUT_VERTICES, 3));

    assert!(has_cap(&ds_i, CAP_TESSELLATION));
    assert!(has_exec_mode(&ds_i, EXEC_MODE_TRIANGLES));
    assert!(has_exec_mode(&ds_i, EXEC_MODE_VERTEX_ORDER_CW));

    assert!(has_cap(&gs_i, CAP_GEOMETRY));
    assert!(has_exec_mode(&gs_i, EXEC_MODE_TRIANGLES));
    assert!(has_exec_mode(&gs_i, EXEC_MODE_OUTPUT_TRIANGLE_STRIP));
    assert!(has_exec_mode_arg(&gs_i, EXEC_MODE_OUTPUT_VERTICES, 3));
    assert!(has_op(&gs_i, OP_EMIT_VERTEX));
    assert!(has_op(&gs_i, OP_END_PRIMITIVE));

    // ClipDistance across all 5 stages
    for (stage_name, insts) in [
        ("VS", &vs_i),
        ("HS", &hs_i),
        ("DS", &ds_i),
        ("GS", &gs_i),
        ("PS", &ps_i),
    ] {
        assert!(
            has_cap(insts, CAP_CLIP_DISTANCE),
            "{stage_name}: expected ClipDistance capability"
        );
        assert!(
            has_builtin(insts, BUILTIN_CLIP_DISTANCE),
            "{stage_name}: expected BuiltIn ClipDistance"
        );
    }

    // Cross-stage interface location matching
    let (vs_out, _) = collect_io_locations(&vs_i, SC_OUTPUT);
    let (hs_in, _) = collect_io_locations(&hs_i, SC_INPUT);
    let (hs_out, hs_patch_out) = collect_io_locations(&hs_i, SC_OUTPUT);
    let (ds_in, ds_patch_in) = collect_io_locations(&ds_i, SC_INPUT);
    let (ds_out, _) = collect_io_locations(&ds_i, SC_OUTPUT);
    let (gs_in, _) = collect_io_locations(&gs_i, SC_INPUT);
    let (gs_out, _) = collect_io_locations(&gs_i, SC_OUTPUT);
    let (ps_in, _) = collect_io_locations(&ps_i, SC_INPUT);

    assert!(
        hs_in.is_subset(&vs_out),
        "HS input locs {hs_in:?} must be subset of VS output locs {vs_out:?}"
    );
    assert!(
        ds_in.is_subset(&hs_out),
        "DS input locs {ds_in:?} must be subset of HS output locs {hs_out:?}"
    );
    assert!(
        !hs_patch_out.is_empty() && ds_patch_in.is_subset(&hs_patch_out),
        "DS patch input locs {ds_patch_in:?} must be subset of HS patch output locs {hs_patch_out:?}"
    );
    assert!(
        gs_in.is_subset(&ds_out),
        "GS input locs {gs_in:?} must be subset of DS output locs {ds_out:?}"
    );
    assert!(
        ps_in.is_subset(&gs_out),
        "PS input locs {ps_in:?} must be subset of GS output locs {gs_out:?}"
    );
}

#[test]
fn entry800_fuzz_1000_full_pipeline_sm66_sm67() {
    let corpus: [&[u8]; 10] = [
        include_bytes!("fixtures/entry800/ps_6_6_sample_cmp_ms_lod.dxil"),
        include_bytes!("fixtures/entry800/cs_6_6_compute_derivatives_sample.dxil"),
        include_bytes!("fixtures/entry800/cs_6_6_typed_uav_load_store.dxil"),
        include_bytes!("fixtures/entry800/ps_6_6_typed_uav_load_store.dxil"),
        include_bytes!("fixtures/entry800/cs_6_6_groupshared_2d_wave_bit_minmax_prefix.dxil"),
        include_bytes!("fixtures/entry800/vs_6_6_pipeline5.dxil"),
        include_bytes!("fixtures/entry800/hs_6_6_pipeline5.dxil"),
        include_bytes!("fixtures/entry800/ds_6_6_pipeline5.dxil"),
        include_bytes!("fixtures/entry800/gs_6_6_pipeline5.dxil"),
        include_bytes!("fixtures/entry800/ps_6_6_pipeline5.dxil"),
    ];

    let mut state: u64 = 0xE800_D1C6_75A5_1234;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut dxbc_ok = 0usize;
    let mut lower_ok = 0usize;
    let mut lower_err = 0usize;
    let mut opt_ok = 0usize;
    let mut bindings_ok = 0usize;

    for case_idx in 0..1000usize {
        let base = corpus[case_idx % corpus.len()];
        let mut buf = base.to_vec();
        let mode = case_idx % 8;

        match mode {
            0 => {
                // Random bit flips in DXIL payload area
                let flips = 1 + (next_u64() as usize % 6);
                for _ in 0..flips {
                    if !buf.is_empty() {
                        let pos = (next_u64() as usize) % buf.len();
                        let bit = 1u8 << (next_u64() as u8 & 7);
                        buf[pos] ^= bit;
                    }
                }
            }
            1 => {
                // Truncate at arbitrary offset
                if buf.len() > 16 {
                    let new_len = 16 + (next_u64() as usize) % (buf.len() - 16);
                    buf.truncate(new_len);
                }
            }
            2 => {
                // Corrupt DXBC header / chunk table
                let limit = buf.len().min(96);
                let flips = 1 + (next_u64() as usize % 4);
                for _ in 0..flips {
                    let pos = (next_u64() as usize) % limit;
                    buf[pos] = next_u64() as u8;
                }
            }
            3 => {
                // Corrupt 4-byte word in middle/end
                if buf.len() >= 8 {
                    let pos = ((next_u64() as usize) % (buf.len() - 4)) & !3;
                    let w = (next_u64() as u32).to_le_bytes();
                    buf[pos..pos + 4].copy_from_slice(&w);
                }
            }
            4 => {
                // Overwrite short span with 0xFF or 0x00
                if buf.len() > 32 {
                    let start = (next_u64() as usize) % (buf.len() - 16);
                    let len = 1 + (next_u64() as usize % 16);
                    let fill = if (next_u64() & 1) == 0 { 0x00 } else { 0xFF };
                    for b in &mut buf[start..start + len] {
                        *b = fill;
                    }
                }
            }
            5 => {
                // Duplicate or splice a slice (bounded size)
                if buf.len() > 64 {
                    let start = (next_u64() as usize) % (buf.len() - 32);
                    let len = 4 + (next_u64() as usize % 28);
                    let slice = buf[start..start + len].to_vec();
                    buf.extend_from_slice(&slice);
                }
            }
            6 => {
                // Flip a single byte in signature/reflection region (first 40%)
                let region = (buf.len() * 2 / 5).max(1);
                let pos = (next_u64() as usize) % region;
                buf[pos] ^= 0x55;
            }
            _ => {
                // Unmutated or tiny tail append
                let extra = (next_u64() as usize) % 12;
                for _ in 0..extra {
                    buf.push(next_u64() as u8);
                }
            }
        }

        if let Ok(parsed) = parse_dxbc_container(&buf) {
            dxbc_ok += 1;
            if extract_dxil_spirv_bindings_and_wg(&parsed).is_ok() {
                bindings_ok += 1;
            }
            let _ = extract_dxil_wave_size(&parsed);
            let _ =
                lower_dxil_container_to_spirv(&parsed, "fuzz_entry800", WaveTarget::Wave32, None);
            match lower_dxbc_to_spirv(&parsed, "fuzz_entry800", WaveTarget::Wave32, None) {
                Ok(lowered) => {
                    lower_ok += 1;
                    let _ = validate_spirv(&lowered.spirv.words);
                    if let Ok((opt_words, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                        opt_ok += 1;
                        let _ = validate_spirv(&opt_words);
                    }
                }
                Err(_) => {
                    lower_err += 1;
                }
            }
        }
    }

    eprintln!(
        "[entry800 fuzz] 1000 cases complete: dxbc_ok={dxbc_ok} lower_ok={lower_ok} lower_err={lower_err} opt_ok={opt_ok} bindings_ok={bindings_ok}"
    );
    assert!(
        dxbc_ok >= 100,
        "expected >=100 parseable containers, got {dxbc_ok}"
    );
    assert!(
        lower_ok >= 100,
        "expected >=100 lowered modules, got {lower_ok}"
    );
    assert!(
        opt_ok >= 100,
        "expected >=100 optimized modules, got {opt_ok}"
    );
}
