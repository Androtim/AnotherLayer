use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;

const OP_EXTENSION: u16 = 10;
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_EMIT_STREAM_VERTEX: u16 = 220;
const OP_END_STREAM_PRIMITIVE: u16 = 221;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;

const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_GEOMETRY_STREAMS: u32 = 54;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;
const CAP_FRAGMENT_FULLY_COVERED_EXT: u32 = 5265;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;

const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_INPUT_LINES: u32 = 20;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;

const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_PATCH: u32 = 15;
const DEC_STREAM: u32 = 29;
const DEC_LOCATION: u32 = 30;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_FRAG_STENCIL_REF_EXT: u32 = 5014;
const BUILTIN_FULLY_COVERED_EXT: u32 = 5264;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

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

fn has_exec_mode_u32(insts: &[(u16, Vec<u32>)], mode: u32, arg0: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(mode)
            && ops.get(2).copied() == Some(arg0)
    })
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

fn has_builtin(insts: &[(u16, Vec<u32>)], bi: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_BUILTIN) && ops.get(2) == Some(&bi)
    })
}

fn builtin_var_ids(insts: &[(u16, Vec<u32>)], bi: u32) -> Vec<u32> {
    insts
        .iter()
        .filter_map(|(op, ops)| {
            if *op == OP_DECORATE
                && ops.get(1).copied() == Some(DEC_BUILTIN)
                && ops.get(2) == Some(&bi)
            {
                ops.first().copied()
            } else {
                None
            }
        })
        .collect()
}

fn has_dec_on(insts: &[(u16, Vec<u32>)], id: u32, dec: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.first().copied() == Some(id) && ops.get(1).copied() == Some(dec)
    })
}

fn has_dec_val(insts: &[(u16, Vec<u32>)], dec: u32, val: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(dec) && ops.get(2).copied() == Some(val)
    })
}

fn var_storage_class(insts: &[(u16, Vec<u32>)], id: u32) -> Option<u32> {
    insts.iter().find_map(|(op, ops)| {
        if *op == OP_VARIABLE && ops.get(1).copied() == Some(id) {
            ops.get(2).copied()
        } else {
            None
        }
    })
}

fn count_vars_in_sc(insts: &[(u16, Vec<u32>)], sc: u32) -> usize {
    insts
        .iter()
        .filter(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(sc))
        .count()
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

fn has_glsl_ext(insts: &[(u16, Vec<u32>)], ext_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(ext_op))
}

fn maybe_dump_spv(name: &str, words: &[u32]) {
    if let Ok(dir) = std::env::var("AL_SHADER_ENTRY750_DUMP_SPV") {
        let path = std::path::Path::new(&dir).join(format!("{name}.spv"));
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("dump SPIR-V for external validation");
    }
}

fn lower_and_check(name: &str, dxil_bytes: &[u8], expected_stage: ShaderStage) -> Vec<u32> {
    let container = parse_dxbc_container(dxil_bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
    assert!(container.dxil_info.is_some(), "{name}: missing dxil_info");
    let lowered = lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
    assert_eq!(lowered.stage, expected_stage, "{name}: stage mismatch");
    assert!(lowered.has_dxil, "{name}: expected has_dxil=true");
    maybe_dump_spv(name, &lowered.spirv.words);
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv failed: {e:?}"));
    lowered.spirv.words
}

#[test]
fn real_dxc_hs_6_5_tri() {
    let words = lower_and_check(
        "hs_6_5_tri",
        include_bytes!("fixtures/entry750/hs_6_5_tri.dxil"),
        ShaderStage::Hull,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_TESSELLATION_CONTROL));
    assert!(has_cap(&insts, CAP_TESSELLATION));
    assert!(has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 3));
    assert!(has_builtin(&insts, BUILTIN_INVOCATION_ID));
    assert!(has_builtin(&insts, BUILTIN_PRIMITIVE_ID));
    assert!(has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&insts, BUILTIN_TESS_LEVEL_INNER));
    for id in builtin_var_ids(&insts, BUILTIN_TESS_LEVEL_OUTER) {
        assert!(has_dec_on(&insts, id, DEC_PATCH));
    }
    // Regression check for VUID-StandaloneSpirv-ExecutionModel-07320:
    // TCS OpControlBarrier under GLSL450 must use Invocation (4) memory scope, not Workgroup (2).
    let barriers: Vec<_> = insts
        .iter()
        .filter(|(op, _)| *op == OP_CONTROL_BARRIER)
        .collect();
    assert!(!barriers.is_empty());
    for (_, ops) in barriers {
        assert_eq!(const_u32_val(&insts, ops[0]), Some(2));
        assert_eq!(const_u32_val(&insts, ops[1]), Some(4));
        assert_eq!(const_u32_val(&insts, ops[2]), Some(0));
    }
}

#[test]
fn real_dxc_ds_6_5_tri() {
    let words = lower_and_check(
        "ds_6_5_tri",
        include_bytes!("fixtures/entry750/ds_6_5_tri.dxil"),
        ShaderStage::Domain,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_TESSELLATION_EVALUATION));
    assert!(has_cap(&insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&insts, EXEC_MODE_TRIANGLES));
    assert!(has_builtin(&insts, BUILTIN_TESS_COORD));
    assert!(has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&insts, BUILTIN_TESS_LEVEL_INNER));
    assert!(has_builtin(&insts, BUILTIN_POSITION));
}

#[test]
fn real_dxc_hs_6_5_quad() {
    let words = lower_and_check(
        "hs_6_5_quad",
        include_bytes!("fixtures/entry750/hs_6_5_quad.dxil"),
        ShaderStage::Hull,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_TESSELLATION_CONTROL));
    assert!(has_cap(&insts, CAP_TESSELLATION));
    assert!(has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 4));
    assert!(has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&insts, BUILTIN_TESS_LEVEL_INNER));
    let barriers: Vec<_> = insts
        .iter()
        .filter(|(op, _)| *op == OP_CONTROL_BARRIER)
        .collect();
    assert!(!barriers.is_empty());
    for (_, ops) in barriers {
        assert_eq!(const_u32_val(&insts, ops[1]), Some(4));
        assert_eq!(const_u32_val(&insts, ops[2]), Some(0));
    }
}

#[test]
fn real_dxc_ds_6_5_quad() {
    let words = lower_and_check(
        "ds_6_5_quad",
        include_bytes!("fixtures/entry750/ds_6_5_quad.dxil"),
        ShaderStage::Domain,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_TESSELLATION_EVALUATION));
    assert!(has_cap(&insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&insts, EXEC_MODE_QUADS));
    assert!(has_builtin(&insts, BUILTIN_TESS_COORD));
    assert!(has_builtin(&insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&insts, BUILTIN_TESS_LEVEL_INNER));
    assert!(has_builtin(&insts, BUILTIN_POSITION));
}

#[test]
fn real_dxc_gs_6_5_layered() {
    let words = lower_and_check(
        "gs_6_5_layered",
        include_bytes!("fixtures/entry750/gs_6_5_layered.dxil"),
        ShaderStage::Geometry,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&insts, CAP_GEOMETRY));
    assert!(has_cap(&insts, CAP_MULTI_VIEWPORT));
    assert!(has_exec_mode_u32(&insts, EXEC_MODE_INVOCATIONS, 2));
    assert!(has_exec_mode(&insts, EXEC_MODE_TRIANGLES));
    assert!(has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 6));
    assert!(has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLE_STRIP));
    assert!(has_builtin(&insts, BUILTIN_INVOCATION_ID));
    assert!(has_builtin(&insts, BUILTIN_LAYER));
    assert!(has_builtin(&insts, BUILTIN_VIEWPORT_INDEX));
    assert!(has_builtin(&insts, BUILTIN_POSITION));
    // Both Input and Output PrimitiveId must be declared.
    let pid_vars = builtin_var_ids(&insts, BUILTIN_PRIMITIVE_ID);
    assert!(pid_vars
        .iter()
        .any(|&id| var_storage_class(&insts, id) == Some(SC_INPUT)));
    assert!(pid_vars
        .iter()
        .any(|&id| var_storage_class(&insts, id) == Some(SC_OUTPUT)));
    // Must not emit bogus Location 0xFFFFFFFF for sentinel system-value inputs.
    assert!(!has_dec_val(&insts, DEC_LOCATION, u32::MAX));
    assert!(count_op(&insts, OP_EMIT_VERTEX) >= 6);
    assert!(count_op(&insts, OP_END_PRIMITIVE) >= 2);
}

#[test]
fn real_dxc_gs_6_5_multistream() {
    let words = lower_and_check(
        "gs_6_5_multistream",
        include_bytes!("fixtures/entry750/gs_6_5_multistream.dxil"),
        ShaderStage::Geometry,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&insts, CAP_GEOMETRY));
    assert!(has_cap(&insts, CAP_GEOMETRY_STREAMS));
    assert!(has_exec_mode(&insts, EXEC_MODE_INPUT_LINES));
    assert!(has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 4));
    assert!(has_exec_mode(&insts, EXEC_MODE_OUTPUT_POINTS));
    assert!(has_dec_val(&insts, DEC_STREAM, 1));
    assert!(!has_dec_val(&insts, DEC_LOCATION, u32::MAX));
    assert!(count_op(&insts, OP_EMIT_STREAM_VERTEX) >= 2);
    assert!(count_op(&insts, OP_END_STREAM_PRIMITIVE) >= 2);
}

#[test]
fn real_dxc_ps_6_5_eval_depth_ge() {
    let words = lower_and_check(
        "ps_6_5_eval_depth_ge",
        include_bytes!("fixtures/entry750/ps_6_5_eval_depth_ge.dxil"),
        ShaderStage::Fragment,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_cap(&insts, CAP_INTERPOLATION_FUNCTION));
    assert!(has_cap(&insts, CAP_STENCIL_EXPORT_EXT));
    assert!(has_cap(&insts, CAP_FRAGMENT_BARYCENTRIC_KHR));
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(has_extension(&insts, "SPV_EXT_shader_stencil_export"));
    assert!(has_extension(&insts, "SPV_KHR_fragment_shader_barycentric"));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_GREATER));
    assert!(has_exec_mode(&insts, EXEC_MODE_STENCIL_REF_REPLACING_EXT));
    assert!(has_builtin(&insts, BUILTIN_SAMPLE_MASK));
    assert!(has_builtin(&insts, BUILTIN_FRAG_STENCIL_REF_EXT));
    assert!(has_builtin(&insts, BUILTIN_BARY_COORD_KHR));
    assert!(has_builtin(&insts, BUILTIN_FRAG_DEPTH));
    assert!(has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_CENTROID));
    assert!(has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_SAMPLE));
    assert!(has_glsl_ext(&insts, GLSL_INTERPOLATE_AT_OFFSET));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_op(&insts, OP_IMAGE_QUERY_LOD));
}

#[test]
fn real_dxc_ps_6_5_inner_cov_depth_le() {
    let words = lower_and_check(
        "ps_6_5_inner_cov_depth_le",
        include_bytes!("fixtures/entry750/ps_6_5_inner_cov_depth_le.dxil"),
        ShaderStage::Fragment,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_cap(&insts, CAP_FRAGMENT_FULLY_COVERED_EXT));
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(has_extension(&insts, "SPV_EXT_fragment_fully_covered"));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_LESS));
    assert!(has_builtin(&insts, BUILTIN_FULLY_COVERED_EXT));
    assert!(has_builtin(&insts, BUILTIN_FRONT_FACING));
    assert!(has_builtin(&insts, BUILTIN_FRAG_DEPTH));
    // Regression check for VUID-StandaloneSpirv-Flat-04744: SampleId must be decorated Flat.
    let sid_vars = builtin_var_ids(&insts, BUILTIN_SAMPLE_ID);
    assert!(!sid_vars.is_empty());
    for id in sid_vars {
        assert!(has_dec_on(&insts, id, DEC_FLAT));
    }
    assert!(has_op(&insts, OP_IMAGE_QUERY_LOD));
}

#[test]
fn real_dxc_cs_6_6_atomics_packed() {
    let words = lower_and_check(
        "cs_6_6_atomics_packed",
        include_bytes!("fixtures/entry750/cs_6_6_atomics_packed.dxil"),
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_INT64));
    assert!(has_cap(&insts, CAP_INT64_ATOMICS));
    assert!(has_exec_mode_u32(&insts, EXEC_MODE_LOCAL_SIZE, 64));
    assert!(count_vars_in_sc(&insts, SC_WORKGROUP) >= 2);
    assert!(has_op(&insts, OP_CONTROL_BARRIER));
    assert!(has_op(&insts, OP_MEMORY_BARRIER));
    assert!(count_op(&insts, OP_ATOMIC_I_ADD) >= 6);
    assert!(count_op(&insts, OP_ATOMIC_U_MIN) >= 2);
    assert!(count_op(&insts, OP_ATOMIC_S_MIN) >= 2);
    assert!(count_op(&insts, OP_ATOMIC_U_MAX) >= 6);
    assert!(count_op(&insts, OP_ATOMIC_AND) >= 4);
    assert!(count_op(&insts, OP_ATOMIC_OR) >= 4);
    assert!(count_op(&insts, OP_ATOMIC_XOR) >= 4);
    assert!(count_op(&insts, OP_ATOMIC_EXCHANGE) >= 4);
    assert!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE) >= 6);
}

#[test]
fn real_dxc_cs_6_6_derivatives() {
    let words = lower_and_check(
        "cs_6_6_derivatives",
        include_bytes!("fixtures/entry750/cs_6_6_derivatives.dxil"),
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&words);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(has_cap(&insts, CAP_DERIVATIVE_CONTROL));
    assert!(has_extension(&insts, "SPV_KHR_compute_shader_derivatives"));
    assert!(has_exec_mode_u32(&insts, EXEC_MODE_LOCAL_SIZE, 8));
    assert!(has_exec_mode(&insts, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(has_op(&insts, OP_DPDX_COARSE) || has_op(&insts, OP_DPDX_FINE));
    assert!(has_op(&insts, OP_DPDY_COARSE) || has_op(&insts, OP_DPDY_FINE));
    assert!(has_op(&insts, OP_IMAGE_QUERY_LOD));
}
