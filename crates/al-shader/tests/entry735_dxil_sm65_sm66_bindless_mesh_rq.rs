use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::SPIRV_BINDING_BINDLESS_ACCEL_ARRAY;
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;

const OP_EXTENSION: u16 = 10;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_CONSTANT: u16 = 43;
const OP_DECORATE: u16 = 71;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;

const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

const DEC_BINDING: u32 = 33;
const DEC_NON_UNIFORM: u32 = 5300;

const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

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

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn has_binding_decoration(insts: &[(u16, Vec<u32>)], binding: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BINDING)
            && ops.get(2).copied() == Some(binding)
    })
}

fn has_exec_mode(insts: &[(u16, Vec<u32>)], mode: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops.get(1).copied() == Some(mode))
}

fn has_extension(insts: &[(u16, Vec<u32>)], ext_name: &str) -> bool {
    insts.iter().any(|(op, ops)| {
        if *op != OP_EXTENSION {
            return false;
        }
        let mut bytes = Vec::with_capacity(ops.len() * 4);
        for &w in ops {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        if let Some(nul) = bytes.iter().position(|&b| b == 0) {
            bytes.truncate(nul);
        }
        bytes.as_slice() == ext_name.as_bytes()
    })
}

fn const_u32_val(insts: &[(u16, Vec<u32>)], id: u32) -> Option<u32> {
    insts.iter().find_map(|(op, ops)| {
        if *op == OP_CONSTANT && ops.get(1).copied() == Some(id) {
            ops.get(2).copied()
        } else {
            None
        }
    })
}

fn ray_query_init_flag_values(insts: &[(u16, Vec<u32>)]) -> Vec<Option<u32>> {
    insts
        .iter()
        .filter(|(op, _)| *op == OP_RAY_QUERY_INITIALIZE_KHR)
        .map(|(_, ops)| ops.get(2).copied().and_then(|id| const_u32_val(insts, id)))
        .collect()
}

fn maybe_dump_spv(name: &str, words: &[u32]) {
    if let Ok(dir) = std::env::var("AL_SHADER_ENTRY735_DUMP_SPV") {
        let path = std::path::Path::new(&dir).join(format!("{name}.spv"));
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("dump SPIR-V for external validation");
    }
}

#[test]
fn real_dxc_sm66_bindless_heap_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm66_bindless_heap.dxil");
    let container = parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.6 bindless DXIL");
    assert!(container.dxil_info.is_some());

    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm66_bindless_cs", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.6 bindless DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    assert!(lowered.has_dxil);
    maybe_dump_spv("sm66_bindless_heap", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.6 bindless SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(has_cap(&insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_extension(&insts, "SPV_EXT_descriptor_indexing"));
    assert!(has_decoration(&insts, DEC_NON_UNIFORM));
}

#[test]
fn real_dxc_sm66_bindless_advanced_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm66_bindless_advanced.dxil");
    let container = parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.6 advanced DXIL");
    let lowered = lower_dxbc_to_spirv(
        &container,
        "dxc_sm66_bindless_adv",
        WaveTarget::Wave32,
        None,
    )
    .expect("lower real dxc SM6.6 advanced DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    maybe_dump_spv("sm66_bindless_advanced", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.6 advanced SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(has_cap(&insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_decoration(&insts, DEC_NON_UNIFORM));
}

#[test]
fn real_dxc_sm66_bindless_shapes_phi_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm66_bindless_shapes_phi.dxil");
    let container =
        parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.6 bindless shapes DXIL");
    let lowered = lower_dxbc_to_spirv(
        &container,
        "dxc_sm66_bindless_shapes",
        WaveTarget::Wave32,
        None,
    )
    .expect("lower real dxc SM6.6 bindless shapes DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    maybe_dump_spv("sm66_bindless_shapes_phi", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.6 bindless shapes SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    // Verify multi-shape bindless texture heap preserves 2D, Cube (dim=3), and 2DArray (dim=1, arrayed=1).
    let has_2d = insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(2) == Some(&1) && ops.get(4) == Some(&0));
    let has_cube = insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(2) == Some(&3) && ops.get(4) == Some(&0));
    let has_2d_array = insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(2) == Some(&1) && ops.get(4) == Some(&1));
    assert!(has_2d, "expected bindless 2D image type");
    assert!(has_cube, "expected bindless Cube image type");
    assert!(has_2d_array, "expected bindless 2DArray image type");
}

#[test]
fn real_dxc_sm66_bindless_rayquery_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm66_bindless_rayquery.dxil");
    let container =
        parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.6 bindless RQ DXIL");
    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm66_bindless_rq", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.6 bindless RQ DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    maybe_dump_spv("sm66_bindless_rayquery", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.6 bindless RQ SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_RAY_QUERY_KHR));
    assert!(has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(has_extension(&insts, "SPV_KHR_ray_query"));
    assert!(has_extension(&insts, "SPV_EXT_descriptor_indexing"));
    assert!(has_op(&insts, OP_TYPE_ACCELERATION_STRUCTURE_KHR));
    assert!(has_op(&insts, OP_TYPE_RUNTIME_ARRAY));
    assert!(has_binding_decoration(
        &insts,
        SPIRV_BINDING_BINDLESS_ACCEL_ARRAY
    ));
    // RayQuery<RAY_FLAG_FORCE_OPAQUE> (constRayFlags = 1) | RAY_FLAG_NONE (0) == 1.
    assert_eq!(ray_query_init_flag_values(&insts), vec![Some(1)]);
}

#[test]
fn real_dxc_sm65_amplification_shader_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm65_amplification.dxil");
    let container = parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.5 AS DXIL");
    assert!(container.dxil_info.is_some());

    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm65_as", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.5 AS DXIL");
    assert_eq!(lowered.stage, ShaderStage::Amplification);
    assert!(lowered.has_dxil);
    maybe_dump_spv("sm65_amplification", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.5 AS SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_MESH_SHADING_EXT));
    assert!(has_extension(&insts, "SPV_EXT_mesh_shader"));
    assert!(has_op(&insts, OP_EMIT_MESH_TASKS_EXT));
}

#[test]
fn real_dxc_sm65_as_mixed_groupshared_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm65_as_mixed_groupshared.dxil");
    let container =
        parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.5 AS mixed groupshared DXIL");
    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm65_as_mixed", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.5 AS mixed groupshared DXIL");
    assert_eq!(lowered.stage, ShaderStage::Amplification);
    maybe_dump_spv("sm65_as_mixed_groupshared", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.5 AS mixed SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_MESH_SHADING_EXT));
    assert!(has_op(&insts, OP_EMIT_MESH_TASKS_EXT));
}

#[test]
fn real_dxc_sm65_mesh_shader_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm65_mesh.dxil");
    let container = parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.5 MS DXIL");
    assert!(container.dxil_info.is_some());

    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm65_ms", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.5 MS DXIL");
    assert_eq!(lowered.stage, ShaderStage::Mesh);
    assert!(lowered.has_dxil);
    maybe_dump_spv("sm65_mesh", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.5 MS SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_MESH_SHADING_EXT));
    assert!(has_extension(&insts, "SPV_EXT_mesh_shader"));
    assert!(has_op(&insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT));
}

#[test]
fn real_dxc_sm65_mesh_lines_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm65_mesh_lines.dxil");
    let container = parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.5 mesh lines DXIL");
    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm65_mesh_lines", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.5 mesh lines DXIL");
    assert_eq!(lowered.stage, ShaderStage::Mesh);
    maybe_dump_spv("sm65_mesh_lines", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.5 mesh lines SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_MESH_SHADING_EXT));
    assert!(has_op(&insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_exec_mode(&insts, EXEC_MODE_OUTPUT_LINES_EXT));
}

#[test]
fn real_dxc_sm65_rayquery_cs_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm65_rayquery_cs.dxil");
    let container =
        parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.5 RayQuery CS DXIL");
    assert!(container.dxil_info.is_some());

    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm65_rq_cs", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.5 RayQuery CS DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    assert!(lowered.has_dxil);
    maybe_dump_spv("sm65_rayquery_cs", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.5 RayQuery CS SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_RAY_QUERY_KHR));
    assert!(has_extension(&insts, "SPV_KHR_ray_query"));
    assert!(has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR));
    assert!(has_op(&insts, OP_RAY_QUERY_PROCEED_KHR));
    assert!(has_op(&insts, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR));
    assert!(has_op(&insts, OP_RAY_QUERY_TERMINATE_KHR));
    assert!(has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR));
    assert!(has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_T_KHR));
    assert!(has_op(
        &insts,
        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
    ));
    // RayQuery<RAY_FLAG_NONE> (0) | RAY_FLAG_CULL_BACK_FACING_TRIANGLES (16) == 16.
    assert_eq!(ray_query_init_flag_values(&insts), vec![Some(16)]);
}

#[test]
fn real_dxc_sm65_rayquery_ps_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm65_rayquery_ps.dxil");
    let container =
        parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.5 RayQuery PS DXIL");
    assert!(container.dxil_info.is_some());

    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm65_rq_ps", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.5 RayQuery PS DXIL");
    assert_eq!(lowered.stage, ShaderStage::Fragment);
    assert!(lowered.has_dxil);
    maybe_dump_spv("sm65_rayquery_ps", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.5 RayQuery PS SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_cap(&insts, CAP_RAY_QUERY_KHR));
    assert!(has_extension(&insts, "SPV_KHR_ray_query"));
    assert!(has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR));
    assert!(has_op(&insts, OP_RAY_QUERY_PROCEED_KHR));
    assert!(has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR));
    assert!(has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_T_KHR));
    assert!(has_op(
        &insts,
        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
    ));
    // RayQuery<RAY_FLAG_FORCE_OPAQUE (1) | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH (4)> | 0 == 5.
    assert_eq!(ray_query_init_flag_values(&insts), vec![Some(5)]);
}

#[test]
fn real_dxc_sm65_rayquery_procedural_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm65_rayquery_procedural.dxil");
    let container =
        parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.5 RQ procedural DXIL");
    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm65_rq_proc", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.5 RQ procedural DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    maybe_dump_spv("sm65_rayquery_procedural", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.5 RQ procedural SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    assert!(has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR));
    // RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES (16)> | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH (4) == 20.
    assert_eq!(ray_query_init_flag_values(&insts), vec![Some(20)]);
}

#[test]
fn real_dxc_sm65_rayquery_dual_and_cand_lowers_and_validates() {
    let dxil_bytes = include_bytes!("fixtures/entry735/sm65_rayquery_dual_and_cand.dxil");
    let container = parse_dxbc_container(dxil_bytes).expect("parse real dxc SM6.5 RQ dual DXIL");
    let lowered = lower_dxbc_to_spirv(&container, "dxc_sm65_rq_dual", WaveTarget::Wave32, None)
        .expect("lower real dxc SM6.5 RQ dual DXIL");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    maybe_dump_spv("sm65_rayquery_dual_and_cand", &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words).expect("validate real dxc SM6.5 RQ dual SPIR-V");

    let insts = decode_spv_insts(&lowered.spirv.words);
    // q1: 0 | 0 == 0; q2: (1 | 4) | 32 (CULL_FRONT_FACING_TRIANGLES) == 37.
    assert_eq!(ray_query_init_flag_values(&insts), vec![Some(0), Some(37)]);
}
