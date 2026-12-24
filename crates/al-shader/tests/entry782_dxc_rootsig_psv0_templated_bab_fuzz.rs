use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{
    build_dxbc_container, lower_dxbc_to_spirv, parse_dxbc_container, parse_dxbc_root_signature,
    parse_dxbc_signature_payload, parse_dxil_psv0, parse_dxil_rdat_subobjects, parse_psv0_payload,
    parse_rdat_subobjects_payload, parse_rts0_payload, DxbcRootParameterKind,
    DxilRdatSubobjectKind,
};
use al_shader::dxil::{compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_IMAGE: u16 = 25;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;

// SPIR-V capabilities
const CAP_TESSELLATION: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_IMAGE_MS_ARRAY: u32 = 48;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_MIN_LOD: u32 = 42;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_RAY_TRACING_KHR: u32 = 4479;

// Execution models / modes / decorations / builtins
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;

const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;

const DEC_BUILTIN: u32 = 11;
const BUILTIN_TESS_COORD: u32 = 13;

const DIM_2D: u32 = 1;
const DIM_CUBE: u32 = 3;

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

fn has_float_width(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(width))
}

fn has_int_width(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_INT && ops.get(1).copied() == Some(width))
}

fn has_local_size(insts: &[(u16, Vec<u32>)], x: u32, y: u32, z: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(EXEC_MODE_LOCAL_SIZE)
            && ops.get(2).copied() == Some(x)
            && ops.get(3).copied() == Some(y)
            && ops.get(4).copied() == Some(z)
    })
}

fn has_output_vertices(insts: &[(u16, Vec<u32>)], verts: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(EXEC_MODE_OUTPUT_VERTICES)
            && ops.get(2).copied() == Some(verts)
    })
}

fn has_image_type(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32, ms: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
            && ops.get(5).copied() == Some(ms)
    })
}

fn has_builtin(insts: &[(u16, Vec<u32>)], bi: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_BUILTIN) && ops.get(2) == Some(&bi)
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

fn run_external_spirv_val(name: &str, tag: &str, words: &[u32]) {
    let Some(val_bin) = find_spirv_val() else {
        return;
    };
    let tmp_dir = std::env::temp_dir().join("al_shader_entry782_val");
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
fn entry782_dxc_rootsig_v11_vs_ps_cs() {
    // 1. vs_6_6_rootsig_v11
    let vs_bytes = include_bytes!("fixtures/entry782/vs_6_6_rootsig_v11.dxil");
    let vs_spv = lower_and_validate("vs_6_6_rootsig_v11", vs_bytes, ShaderStage::Vertex);
    let vs_insts = decode_spv_insts(&vs_spv);
    assert!(
        has_op(&vs_insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
        "VS should emit SampleLevel"
    );

    let vs_rs = parse_dxbc_root_signature(vs_bytes)
        .expect("parse VS RTS0")
        .expect("VS must contain RTS0");
    assert_eq!(vs_rs.version, 2, "expected RootSignature v1.1");
    assert_eq!(vs_rs.flags & 1, 1, "ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT");
    assert_eq!(vs_rs.parameters.len(), 4);
    assert_eq!(vs_rs.static_samplers.len(), 1);
    assert!(matches!(
        vs_rs.parameters[0].kind,
        DxbcRootParameterKind::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 4
        }
    ));
    assert!(matches!(
        vs_rs.parameters[1].kind,
        DxbcRootParameterKind::Cbv {
            shader_register: 1,
            register_space: 0,
            flags: 8 // DATA_STATIC
        }
    ));
    assert!(matches!(
        vs_rs.parameters[2].kind,
        DxbcRootParameterKind::Srv {
            shader_register: 0,
            register_space: 0,
            flags: 4 // DATA_STATIC_WHILE_SET_AT_EXECUTE
        }
    ));
    match &vs_rs.parameters[3].kind {
        DxbcRootParameterKind::DescriptorTable { ranges } => {
            assert_eq!(ranges.len(), 1);
            assert_eq!(ranges[0].range_type, 0); // SRV
            assert_eq!(ranges[0].num_descriptors, 2);
            assert_eq!(ranges[0].base_shader_register, 1);
            assert_eq!(ranges[0].flags, 1); // DESCRIPTORS_VOLATILE
        }
        other => panic!("expected DescriptorTable, got {other:?}"),
    }
    assert_eq!(vs_rs.static_samplers[0].shader_register, 0);
    assert_eq!(vs_rs.static_samplers[0].shader_visibility, 1); // VERTEX

    let vs_psv = parse_dxil_psv0(vs_bytes)
        .expect("parse VS PSV0")
        .expect("VS must contain PSV0");
    assert_eq!(vs_psv.shader_stage, Some(1)); // Vertex
    assert_eq!(vs_psv.entry_function_name.as_deref(), Some("main"));
    assert_eq!(vs_psv.input_elements.len(), 3);
    assert_eq!(vs_psv.output_elements.len(), 3);
    assert!(vs_psv.resources.len() >= 4);

    // 2. ps_6_6_rootsig_v11
    let ps_bytes = include_bytes!("fixtures/entry782/ps_6_6_rootsig_v11.dxil");
    let ps_spv = lower_and_validate("ps_6_6_rootsig_v11", ps_bytes, ShaderStage::Fragment);
    let ps_insts = decode_spv_insts(&ps_spv);
    assert!(
        has_op(&ps_insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
        "PS should emit SampleCmpLevelZero"
    );
    assert!(
        has_op(&ps_insts, OP_ATOMIC_I_ADD),
        "PS should emit InterlockedAdd"
    );
    assert!(
        has_op(&ps_insts, OP_IMAGE_WRITE),
        "PS should emit RWTexture2D store"
    );

    let ps_rs = parse_dxbc_root_signature(ps_bytes)
        .expect("parse PS RTS0")
        .expect("PS must contain RTS0");
    assert_eq!(ps_rs.version, 2);
    assert_ne!(ps_rs.flags & 2, 0, "DENY_VERTEX_SHADER_ROOT_ACCESS");
    assert_eq!(ps_rs.parameters.len(), 4);
    assert_eq!(ps_rs.static_samplers.len(), 2);
    assert_eq!(ps_rs.static_samplers[0].max_anisotropy, 8);
    assert_eq!(ps_rs.static_samplers[1].shader_register, 1);
    match &ps_rs.parameters[3].kind {
        DxbcRootParameterKind::DescriptorTable { ranges } => {
            assert_eq!(ranges.len(), 2);
            assert_eq!(ranges[0].range_type, 0); // SRV
            assert_eq!(ranges[0].num_descriptors, 4);
            assert_eq!(ranges[0].flags, 8); // DATA_STATIC
            assert_eq!(ranges[1].range_type, 1); // UAV
            assert_eq!(ranges[1].num_descriptors, 1);
            assert_eq!(ranges[1].flags, 1); // DESCRIPTORS_VOLATILE
        }
        other => panic!("expected DescriptorTable, got {other:?}"),
    }

    let ps_psv = parse_dxil_psv0(ps_bytes)
        .expect("parse PS PSV0")
        .expect("PS must contain PSV0");
    assert_eq!(ps_psv.shader_stage, Some(0)); // Pixel
    assert_eq!(ps_psv.entry_function_name.as_deref(), Some("main"));

    // 3. cs_6_6_rootsig_v11
    let cs_bytes = include_bytes!("fixtures/entry782/cs_6_6_rootsig_v11.dxil");
    let cs_spv = lower_and_validate("cs_6_6_rootsig_v11", cs_bytes, ShaderStage::Compute);
    let cs_insts = decode_spv_insts(&cs_spv);
    assert!(has_local_size(&cs_insts, 8, 8, 1));

    let cs_rs = parse_dxbc_root_signature(cs_bytes)
        .expect("parse CS RTS0")
        .expect("CS must contain RTS0");
    assert_eq!(cs_rs.version, 2);
    assert_eq!(cs_rs.parameters.len(), 5);
    assert_eq!(cs_rs.static_samplers.len(), 1);

    let cs_psv = parse_dxil_psv0(cs_bytes)
        .expect("parse CS PSV0")
        .expect("CS must contain PSV0");
    assert_eq!(cs_psv.shader_stage, Some(5)); // Compute
    assert_eq!(cs_psv.num_threads, Some([8, 8, 1]));
    assert_eq!(cs_psv.entry_function_name.as_deref(), Some("main"));
}

#[test]
fn entry782_dxc_templated_bab_16bit_64bit() {
    let bytes = include_bytes!("fixtures/entry782/cs_6_6_templated_bab_16bit.dxil");
    let spv = lower_and_validate("cs_6_6_templated_bab_16bit", bytes, ShaderStage::Compute);
    let insts = decode_spv_insts(&spv);
    assert!(has_local_size(&insts, 64, 1, 1));
    assert!(has_cap(&insts, CAP_FLOAT16), "expected Float16 capability");
    assert!(has_cap(&insts, CAP_INT16), "expected Int16 capability");
    assert!(has_cap(&insts, CAP_INT64), "expected Int64 capability");
    assert!(has_float_width(&insts, 16), "expected OpTypeFloat 16");
    assert!(has_int_width(&insts, 16), "expected OpTypeInt 16");
    assert!(has_int_width(&insts, 64), "expected OpTypeInt 64");

    let psv = parse_dxil_psv0(bytes)
        .expect("parse PSV0")
        .expect("PSV0 present");
    assert_eq!(psv.num_threads, Some([64, 1, 1]));
    assert_eq!(psv.resources.len(), 2);
}

#[test]
fn entry782_dxc_msarray_cubearray_samplegrad_and_sm67_quad() {
    let bytes = include_bytes!("fixtures/entry782/ps_6_6_msarray_cubearray_samplegrad.dxil");
    let spv = lower_and_validate(
        "ps_6_6_msarray_cubearray_samplegrad",
        bytes,
        ShaderStage::Fragment,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_cap(&insts, CAP_IMAGE_MS_ARRAY));
    assert!(has_cap(&insts, CAP_SAMPLED_CUBE_ARRAY));
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(has_cap(&insts, CAP_DERIVATIVE_CONTROL));
    assert!(has_cap(&insts, CAP_MIN_LOD));
    assert!(
        has_image_type(&insts, DIM_2D, 1, 1),
        "expected Texture2DMSArray (Dim2D, arrayed=1, ms=1)"
    );
    assert!(
        has_image_type(&insts, DIM_CUBE, 1, 0),
        "expected TextureCubeArray (DimCube, arrayed=1, ms=0)"
    );
    assert!(has_op(&insts, OP_IMAGE_QUERY_SIZE));
    assert!(has_op(&insts, OP_IMAGE_QUERY_SAMPLES));
    assert!(has_op(&insts, OP_IMAGE_FETCH));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));

    // Also audit real SM6.7 fixture (QuadAny/QuadAll + SampleCmpLevel)
    let sm67_bytes = include_bytes!("fixtures/entry782/ps_6_7_quadvote_samplecmplevel.dxil");
    let sm67_container = parse_dxbc_container(sm67_bytes).expect("parse SM6.7 container");
    let dxil_info = sm67_container.dxil_info.as_ref().expect("DXIL info");
    assert_eq!((dxil_info.sm_major, dxil_info.sm_minor), (6, 7));
    let sm67_spv = lower_and_validate(
        "ps_6_7_quadvote_samplecmplevel",
        sm67_bytes,
        ShaderStage::Fragment,
    );
    let sm67_insts = decode_spv_insts(&sm67_spv);
    assert!(has_op(&sm67_insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_cap(&sm67_insts, CAP_GROUP_NON_UNIFORM));
}

#[test]
fn entry782_dxc_wavematch_and_multiprefix() {
    let bytes = include_bytes!("fixtures/entry782/cs_6_6_wavematch_multiprefix.dxil");
    let spv = lower_and_validate("cs_6_6_wavematch_multiprefix", bytes, ShaderStage::Compute);
    let insts = decode_spv_insts(&spv);
    assert!(has_local_size(&insts, 64, 1, 1));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_VOTE));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_ALL));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_ANY));
}

#[test]
fn entry782_dxc_tessellation_hs_ds_and_pcsg_psv0() {
    let hs_odd = include_bytes!("fixtures/entry782/hs_6_6_tess_frac_odd.dxil");
    let hs_odd_c = parse_dxbc_container(hs_odd).expect("parse hs_odd");
    assert_eq!(
        hs_odd_c.patch_constant_signature.len(),
        5,
        "HS tri patch constant signature should have 3x SV_TessFactor + SV_InsideTessFactor + COLOR"
    );
    assert!(hs_odd_c
        .patch_constant_signature
        .iter()
        .any(|e| e.semantic_name == "SV_TessFactor"));
    let hs_odd_psv = parse_dxil_psv0(hs_odd)
        .expect("parse hs_odd PSV0")
        .expect("hs_odd PSV0 present");
    assert_eq!(hs_odd_psv.shader_stage, Some(3)); // Hull
    assert_eq!(hs_odd_psv.patch_const_or_prim_elements.len(), 3);
    let hs_odd_spv = lower_and_validate("hs_6_6_tess_frac_odd", hs_odd, ShaderStage::Hull);
    let hs_odd_insts = decode_spv_insts(&hs_odd_spv);
    assert!(has_cap(&hs_odd_insts, CAP_TESSELLATION));
    assert!(has_entry_model(
        &hs_odd_insts,
        EXEC_MODEL_TESSELLATION_CONTROL
    ));
    assert!(has_output_vertices(&hs_odd_insts, 3));

    let hs_even = include_bytes!("fixtures/entry782/hs_6_6_tess_frac_even.dxil");
    let hs_even_c = parse_dxbc_container(hs_even).expect("parse hs_even");
    assert_eq!(
        hs_even_c.patch_constant_signature.len(),
        7,
        "HS quad patch constant signature should have 4x SV_TessFactor + 2x SV_InsideTessFactor + TEXCOORD"
    );
    let hs_even_spv = lower_and_validate("hs_6_6_tess_frac_even", hs_even, ShaderStage::Hull);
    let hs_even_insts = decode_spv_insts(&hs_even_spv);
    assert!(has_cap(&hs_even_insts, CAP_TESSELLATION));
    assert!(has_output_vertices(&hs_even_insts, 4));

    let ds_bytes = include_bytes!("fixtures/entry782/ds_6_6_tess_disp.dxil");
    let ds_c = parse_dxbc_container(ds_bytes).expect("parse ds");
    assert_eq!(ds_c.patch_constant_signature.len(), 5);
    let ds_psv = parse_dxil_psv0(ds_bytes)
        .expect("parse ds PSV0")
        .expect("ds PSV0 present");
    assert_eq!(ds_psv.shader_stage, Some(4)); // Domain
    let ds_spv = lower_and_validate("ds_6_6_tess_disp", ds_bytes, ShaderStage::Domain);
    let ds_insts = decode_spv_insts(&ds_spv);
    assert!(has_cap(&ds_insts, CAP_TESSELLATION));
    assert!(has_entry_model(
        &ds_insts,
        EXEC_MODEL_TESSELLATION_EVALUATION
    ));
    assert!(has_builtin(&ds_insts, BUILTIN_TESS_COORD));
    assert!(has_op(&ds_insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
}

#[test]
fn entry782_dxc_dxr_lib66_rdat_rootsig_and_spirv() {
    let lib_bytes = include_bytes!("fixtures/entry782/lib_6_6_dxr_callable_isect_miss.dxil");
    let subobjects = parse_dxil_rdat_subobjects(lib_bytes).expect("parse RDAT subobjects");
    assert_eq!(subobjects.len(), 6);

    let mut saw_global_rs = false;
    let mut saw_local_rs = false;
    let mut saw_assoc = false;
    for sub in &subobjects {
        match &sub.kind {
            DxilRdatSubobjectKind::GlobalRootSignature { serialized_rts0 } => {
                let rs = parse_rts0_payload(serialized_rts0).expect("parse GlobalRS RTS0");
                assert_eq!(rs.version, 2);
                assert_eq!(rs.parameters.len(), 3);
                saw_global_rs = true;
            }
            DxilRdatSubobjectKind::LocalRootSignature { serialized_rts0 } => {
                let rs = parse_rts0_payload(serialized_rts0).expect("parse LocalRS RTS0");
                assert_eq!(rs.version, 2);
                assert_eq!(rs.parameters.len(), 1);
                assert_ne!(rs.flags & 0x80, 0, "LOCAL_ROOT_SIGNATURE flag");
                saw_local_rs = true;
            }
            DxilRdatSubobjectKind::SubobjectToExportsAssociation {
                subobject_to_associate,
                exports,
            } => {
                assert_eq!(subobject_to_associate, "LocalRS");
                assert_eq!(exports.len(), 3);
                saw_assoc = true;
            }
            _ => {}
        }
    }
    assert!(saw_global_rs && saw_local_rs && saw_assoc);

    let entries = inspect_dxil_library_entries(lib_bytes).expect("inspect lib entries");
    assert_eq!(entries.len(), 4);

    for (ename, expected_model, expect_report_hit) in [
        ("CallableShadeA", EXEC_MODEL_CALLABLE_KHR, false),
        ("CallableShadeB", EXEC_MODEL_CALLABLE_KHR, false),
        ("IsectSphere", EXEC_MODEL_INTERSECTION_KHR, true),
        ("MissSky", EXEC_MODEL_MISS_KHR, false),
    ] {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            lib_bytes,
            ename,
            &BTreeMap::new(),
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .unwrap_or_else(|e| panic!("lib_6_6/{ename} compile failed: {e:?}"));
        validate_spirv(&compiled.spirv.words).expect("raw validate_spirv");
        run_external_spirv_val(&format!("lib_{ename}"), "raw", &compiled.spirv.words);
        let (opt_words, _) =
            optimize_spirv_with_stats(compiled.spirv.words.clone()).expect("spv_opt");
        validate_spirv(&opt_words).expect("opt validate_spirv");
        run_external_spirv_val(&format!("lib_{ename}"), "opt", &opt_words);
        let insts = decode_spv_insts(&opt_words);
        assert!(has_cap(&insts, CAP_RAY_TRACING_KHR));
        assert!(has_entry_model(&insts, expected_model));
        if expect_report_hit {
            assert!(has_op(&insts, OP_REPORT_INTERSECTION_KHR));
        }
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, max: usize) -> usize {
        if max == 0 {
            0
        } else {
            (self.next_u64() as usize) % max
        }
    }
}

fn mutate_bytes(rng: &mut XorShift64, seed: &[u8]) -> Vec<u8> {
    let mut buf = seed.to_vec();
    let mode = rng.next_usize(6);
    match mode {
        0 => {
            // Flip 1..=6 random bytes
            if !buf.is_empty() {
                let n = 1 + rng.next_usize(6);
                for _ in 0..n {
                    let idx = rng.next_usize(buf.len());
                    buf[idx] ^= (rng.next_u64() as u8) | 1;
                }
            }
        }
        1 => {
            // Truncate to random length
            if !buf.is_empty() {
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
        }
        2 => {
            // Inject adversarial boundary u32 at 4-byte aligned offset
            const ADVERSARIAL: &[u32] = &[
                0,
                1,
                2,
                7,
                8,
                24,
                0x7FFF_FFFF,
                0x8000_0000,
                0xFFFF_FFFE,
                0xFFFF_FFFF,
                0x0100_0001,
            ];
            if buf.len() >= 4 {
                let words = buf.len() / 4;
                let wi = rng.next_usize(words);
                let val = ADVERSARIAL[rng.next_usize(ADVERSARIAL.len())];
                buf[wi * 4..wi * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        3 => {
            // Append random tail bytes
            let extra = 1 + rng.next_usize(32);
            for _ in 0..extra {
                buf.push(rng.next_u64() as u8);
            }
        }
        4 => {
            // Overwrite a slice with zeros or 0xFF
            if !buf.is_empty() {
                let start = rng.next_usize(buf.len());
                let len = (1 + rng.next_usize(24)).min(buf.len() - start);
                let fill = if rng.next_u64() & 1 == 0 { 0x00 } else { 0xFF };
                buf[start..start + len].fill(fill);
            }
        }
        _ => {
            // Pure random garbage payload (0..=96 bytes)
            let len = rng.next_usize(97);
            buf.clear();
            buf.reserve(len);
            for _ in 0..len {
                buf.push(rng.next_u64() as u8);
            }
        }
    }
    buf
}

#[test]
fn entry782_fuzz_1000_rootsig_psv0_rdat_signatures() {
    let vs_bytes = include_bytes!("fixtures/entry782/vs_6_6_rootsig_v11.dxil");
    let ps_bytes = include_bytes!("fixtures/entry782/ps_6_6_rootsig_v11.dxil");
    let cs_bytes = include_bytes!("fixtures/entry782/cs_6_6_rootsig_v11.dxil");
    let hs_bytes = include_bytes!("fixtures/entry782/hs_6_6_tess_frac_odd.dxil");
    let ds_bytes = include_bytes!("fixtures/entry782/ds_6_6_tess_disp.dxil");
    let lib_bytes = include_bytes!("fixtures/entry782/lib_6_6_dxr_callable_isect_miss.dxil");

    let containers = [
        parse_dxbc_container(vs_bytes).unwrap(),
        parse_dxbc_container(ps_bytes).unwrap(),
        parse_dxbc_container(cs_bytes).unwrap(),
        parse_dxbc_container(hs_bytes).unwrap(),
        parse_dxbc_container(ds_bytes).unwrap(),
        parse_dxbc_container(lib_bytes).unwrap(),
    ];

    let mut rts0_seeds: Vec<Vec<u8>> = Vec::new();
    let mut psv0_seeds: Vec<Vec<u8>> = Vec::new();
    let mut rdat_seeds: Vec<Vec<u8>> = Vec::new();
    let mut sig_seeds: Vec<(Vec<u8>, usize)> = Vec::new();

    for c in &containers {
        for ch in &c.chunks {
            match &ch.fourcc {
                b"RTS0" => rts0_seeds.push(ch.payload.clone()),
                b"PSV0" => psv0_seeds.push(ch.payload.clone()),
                b"RDAT" => rdat_seeds.push(ch.payload.clone()),
                b"ISG1" | b"OSG1" | b"PSG1" => sig_seeds.push((ch.payload.clone(), 32)),
                b"ISGN" | b"OSGN" | b"PCSG" => sig_seeds.push((ch.payload.clone(), 24)),
                b"OSG5" => sig_seeds.push((ch.payload.clone(), 28)),
                _ => {}
            }
        }
    }
    assert!(!rts0_seeds.is_empty());
    assert!(!psv0_seeds.is_empty());
    assert!(!rdat_seeds.is_empty());
    assert!(!sig_seeds.is_empty());

    // Also verify duplicate PCSG/RTS0/PSV0 chunks are cleanly rejected
    let dup_pcsg = build_dxbc_container(&[(b"PSG1", &sig_seeds[0].0), (b"PSG1", &sig_seeds[0].0)]);
    assert!(parse_dxbc_container(&dup_pcsg).is_err());
    let dup_rts0 = build_dxbc_container(&[(b"RTS0", &rts0_seeds[0]), (b"RTS0", &rts0_seeds[0])]);
    assert!(parse_dxbc_root_signature(&dup_rts0).is_err());
    let dup_psv0 = build_dxbc_container(&[(b"PSV0", &psv0_seeds[0]), (b"PSV0", &psv0_seeds[0])]);
    assert!(parse_dxil_psv0(&dup_psv0).is_err());

    let mut rng = XorShift64(0xE782_CAFE_BABE_1337);
    let mut ok_rts0 = 0usize;
    let mut ok_psv0 = 0usize;
    let mut ok_rdat = 0usize;
    let mut ok_sig = 0usize;
    let mut ok_container = 0usize;

    for case_idx in 0..1000usize {
        match case_idx % 5 {
            0 => {
                let seed = &rts0_seeds[rng.next_usize(rts0_seeds.len())];
                let mutated = mutate_bytes(&mut rng, seed);
                if let Ok(rs) = parse_rts0_payload(&mutated) {
                    assert!(rs.parameters.len() <= 256);
                    assert!(rs.static_samplers.len() <= 256);
                    ok_rts0 += 1;
                }
            }
            1 => {
                let seed = &psv0_seeds[rng.next_usize(psv0_seeds.len())];
                let mutated = mutate_bytes(&mut rng, seed);
                if let Ok(psv) = parse_psv0_payload(&mutated) {
                    assert!(psv.resources.len() <= 4096);
                    ok_psv0 += 1;
                }
            }
            2 => {
                let seed = &rdat_seeds[rng.next_usize(rdat_seeds.len())];
                let mutated = mutate_bytes(&mut rng, seed);
                if let Ok(subs) = parse_rdat_subobjects_payload(&mutated) {
                    assert!(subs.len() <= 4096);
                    ok_rdat += 1;
                }
            }
            3 => {
                let (seed, stride) = &sig_seeds[rng.next_usize(sig_seeds.len())];
                let mutated = mutate_bytes(&mut rng, seed);
                let test_stride = match case_idx % 3 {
                    0 => *stride,
                    1 => 24,
                    _ => 28,
                };
                if let Ok(elems) = parse_dxbc_signature_payload(&mutated, test_stride) {
                    assert!(elems.len() <= 1024);
                    ok_sig += 1;
                }
            }
            _ => {
                let raw_seeds: &[&[u8]] =
                    &[vs_bytes, ps_bytes, cs_bytes, hs_bytes, ds_bytes, lib_bytes];
                let seed = raw_seeds[rng.next_usize(raw_seeds.len())];
                let mutated = mutate_bytes(&mut rng, seed);
                if parse_dxbc_container(&mutated).is_ok() {
                    ok_container += 1;
                }
                let _ = parse_dxbc_root_signature(&mutated);
                let _ = parse_dxil_psv0(&mutated);
                let _ = parse_dxil_rdat_subobjects(&mutated);
            }
        }
    }

    println!(
        "Entry #782 1,000-case fuzz complete (zero panics, bounded allocations): ok_rts0={ok_rts0}, ok_psv0={ok_psv0}, ok_rdat={ok_rdat}, ok_sig={ok_sig}, ok_container={ok_container}"
    );
}
