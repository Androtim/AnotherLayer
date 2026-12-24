use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::ir::{BindingDesc, BindingKind, ShaderStage};
use al_shader::passes::WaveTarget;
use al_shader::rdna2::Rdna2Decoder;
use al_shader::spirv::{
    build_rdna2_3d_fragment_program, build_rdna2_3d_vertex_program, build_rdna2_4k_rtoff_program,
    build_rdna2_4k_rton_program, build_rdna2_compute_alu_program, build_rdna2_compute_loop_program,
    build_rdna2_expanded_tex_branch_program, build_rdna2_m6_visibility_compute_program,
    build_rdna2_m6_wave_ballot_program, build_rdna2_m7_bitfield_frexp_ldexp_program,
    build_rdna2_pkrtz_program, build_rdna2_rayquery_program, build_rdna2_ubo_compute_program,
    build_rdna2_valu_program, compile_rdna2_to_spirv, validate_spirv,
};
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_FETCH: u16 = 95;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_KILL: u16 = 252;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// SPIR-V capabilities
const CAP_INT64: u32 = 11;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_FRAGMENT_SHADING_RATE_KHR: u32 = 4422;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations & storage classes & builtins
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

const BUILTIN_LAYER: u32 = 9;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_PRIMITIVE_SHADING_RATE_KHR: u32 = 4432;
const BUILTIN_SHADING_RATE_KHR: u32 = 4444;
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

fn has_storage_class(insts: &[(u16, Vec<u32>)], sc: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(sc))
}

fn collect_io_locations(insts: &[(u16, Vec<u32>)], storage_class: u32) -> BTreeSet<u32> {
    let mut var_sc: BTreeMap<u32, u32> = BTreeMap::new();
    for (op, ops) in insts {
        if *op == OP_VARIABLE && ops.len() >= 3 {
            var_sc.insert(ops[1], ops[2]);
        }
    }
    let mut locs = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_LOCATION) {
            if let (Some(&id), Some(&loc)) = (ops.first(), ops.get(2)) {
                if var_sc.get(&id).copied() == Some(storage_class) {
                    locs.insert(loc);
                }
            }
        }
    }
    locs
}

fn collect_per_primitive_locations(insts: &[(u16, Vec<u32>)], storage_class: u32) -> BTreeSet<u32> {
    let mut var_sc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut per_prim: BTreeSet<u32> = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_VARIABLE && ops.len() >= 3 {
            var_sc.insert(ops[1], ops[2]);
        } else if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_PER_PRIMITIVE_EXT) {
            if let Some(&id) = ops.first() {
                per_prim.insert(id);
            }
        }
    }
    let mut locs = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_LOCATION) {
            if let (Some(&id), Some(&loc)) = (ops.first(), ops.get(2)) {
                if var_sc.get(&id).copied() == Some(storage_class) && per_prim.contains(&id) {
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry801_val");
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

// ---------------------------------------------------------------------------
// 1. Full 3-stage Mesh Pipeline (AS -> MS -> PS) with structured payload and
//    per-vertex + per-primitive outputs (SV_CullPrimitive, SV_ShadingRate,
//    SV_RenderTargetArrayIndex)
// ---------------------------------------------------------------------------

#[test]
fn entry801_dxc_3stage_mesh_pipeline_as_ms_ps() {
    let as_bytes = include_bytes!("fixtures/entry801/as_6_6_mesh3.dxil");
    let ms_bytes = include_bytes!("fixtures/entry801/ms_6_6_mesh3.dxil");
    let ps_bytes = include_bytes!("fixtures/entry801/ps_6_6_mesh3.dxil");

    let as_spv = lower_and_validate("as_6_6_mesh3", as_bytes, ShaderStage::Amplification);
    let ms_spv = lower_and_validate("ms_6_6_mesh3", ms_bytes, ShaderStage::Mesh);
    let ps_spv = lower_and_validate("ps_6_6_mesh3", ps_bytes, ShaderStage::Fragment);

    let as_insts = decode_spv_insts(&as_spv);
    let ms_insts = decode_spv_insts(&ms_spv);
    let ps_insts = decode_spv_insts(&ps_spv);

    // Amplification shader checks
    assert!(has_entry_model(&as_insts, EXEC_MODEL_TASK_EXT));
    assert!(has_cap(&as_insts, CAP_MESH_SHADING_EXT));
    assert!(has_op(&as_insts, OP_EMIT_MESH_TASKS_EXT));
    assert!(has_storage_class(&as_insts, SC_TASK_PAYLOAD_WORKGROUP_EXT));

    // Mesh shader checks
    assert!(has_entry_model(&ms_insts, EXEC_MODEL_MESH_EXT));
    assert!(has_cap(&ms_insts, CAP_MESH_SHADING_EXT));
    assert!(has_cap(&ms_insts, CAP_FRAGMENT_SHADING_RATE_KHR));
    assert!(has_exec_mode(&ms_insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT));
    assert!(has_op(&ms_insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_storage_class(&ms_insts, SC_TASK_PAYLOAD_WORKGROUP_EXT));
    assert!(
        has_builtin(&ms_insts, BUILTIN_CULL_PRIMITIVE_EXT),
        "ms_6_6_mesh3 must emit BuiltIn CullPrimitiveEXT"
    );
    assert!(
        has_builtin(&ms_insts, BUILTIN_PRIMITIVE_SHADING_RATE_KHR),
        "ms_6_6_mesh3 must emit BuiltIn PrimitiveShadingRateKHR"
    );
    assert!(
        has_builtin(&ms_insts, BUILTIN_LAYER),
        "ms_6_6_mesh3 must emit BuiltIn Layer for SV_RenderTargetArrayIndex"
    );

    // Pixel shader checks
    assert!(has_entry_model(&ps_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps_insts, CAP_FRAGMENT_SHADING_RATE_KHR));
    assert!(
        has_builtin(&ps_insts, BUILTIN_LAYER),
        "ps_6_6_mesh3 must consume BuiltIn Layer for SV_RenderTargetArrayIndex"
    );
    assert!(
        has_builtin(&ps_insts, BUILTIN_SHADING_RATE_KHR),
        "ps_6_6_mesh3 must consume BuiltIn ShadingRateKHR for SV_ShadingRate"
    );

    // Cross-stage reflection: MS outputs cover all PS custom inputs, and per-primitive outputs match
    let ms_out_locs = collect_io_locations(&ms_insts, SC_OUTPUT);
    let ps_in_locs = collect_io_locations(&ps_insts, SC_INPUT);
    assert!(
        !ps_in_locs.is_empty(),
        "ps_6_6_mesh3 should consume custom locations"
    );
    assert!(
        ps_in_locs.is_subset(&ms_out_locs),
        "MS outputs {ms_out_locs:?} must cover PS inputs {ps_in_locs:?}"
    );
    let ms_per_prim_locs = collect_per_primitive_locations(&ms_insts, SC_OUTPUT);
    assert!(
        !ms_per_prim_locs.is_empty(),
        "MS must emit at least one PerPrimitiveEXT custom output location"
    );

    // Verify binding extraction succeeds on all 3 stages
    for (name, bytes) in [
        ("as_6_6_mesh3", as_bytes.as_slice()),
        ("ms_6_6_mesh3", ms_bytes.as_slice()),
        ("ps_6_6_mesh3", ps_bytes.as_slice()),
    ] {
        let parsed = parse_dxbc_container(bytes).expect(name);
        let (_stage, _wg, bindings) = extract_dxil_spirv_bindings_and_wg(&parsed)
            .unwrap_or_else(|e| panic!("{name}: extract_dxil_spirv_bindings_and_wg failed: {e:?}"));
        if name == "as_6_6_mesh3" {
            assert!(
                bindings.len() >= 2,
                "AS should expose CBV + SRV bindings, got {bindings:?}"
            );
        } else if name == "ms_6_6_mesh3" {
            assert!(
                !bindings.is_empty(),
                "MS should expose SRV binding, got {bindings:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 64-bit integer & bitwise edge-case suite (cs_6_6 & ps_6_6)
// ---------------------------------------------------------------------------

#[test]
fn entry801_dxc_i64_and_bitwise_edge_cases() {
    let cs_bytes = include_bytes!("fixtures/entry801/cs_6_6_i64_bitwise.dxil");
    let ps_bytes = include_bytes!("fixtures/entry801/ps_6_6_i64_bitwise.dxil");

    let cs_spv = lower_and_validate("cs_6_6_i64_bitwise", cs_bytes, ShaderStage::Compute);
    let ps_spv = lower_and_validate("ps_6_6_i64_bitwise", ps_bytes, ShaderStage::Fragment);

    let cs_insts = decode_spv_insts(&cs_spv);
    let ps_insts = decode_spv_insts(&ps_spv);

    assert!(has_entry_model(&cs_insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_entry_model(&ps_insts, EXEC_MODEL_FRAGMENT));
    assert!(
        has_cap(&cs_insts, CAP_INT64),
        "cs_6_6_i64_bitwise must emit Capability Int64"
    );
    assert!(
        has_cap(&ps_insts, CAP_INT64),
        "ps_6_6_i64_bitwise must emit Capability Int64"
    );
    assert!(has_op(&cs_insts, OP_BIT_COUNT), "cs must emit OpBitCount");
    assert!(
        has_op(&cs_insts, OP_BIT_REVERSE),
        "cs must emit OpBitReverse"
    );
    assert!(has_op(&ps_insts, OP_BIT_COUNT), "ps must emit OpBitCount");
    assert!(
        has_op(&ps_insts, OP_BIT_REVERSE),
        "ps must emit OpBitReverse"
    );
    // Verify 64-bit SMin/SMax/UMin/UMax emit 64-bit OpExtInst results (no 32-bit truncation)
    const OP_TYPE_INT: u16 = 21;
    const OP_EXT_INST: u16 = 12;
    for (name, insts) in [
        ("cs_6_6_i64_bitwise", &cs_insts),
        ("ps_6_6_i64_bitwise", &ps_insts),
    ] {
        let i64_type_ids: BTreeSet<u32> = insts
            .iter()
            .filter_map(|(op, ops)| {
                if *op == OP_TYPE_INT && ops.len() >= 3 && ops[1] == 64 {
                    Some(ops[0])
                } else {
                    None
                }
            })
            .collect();
        assert!(
            !i64_type_ids.is_empty(),
            "{name}: expected OpTypeInt 64 declarations"
        );
        let i64_ext_minmax = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_EXT_INST
                    && ops.len() >= 4
                    && i64_type_ids.contains(&ops[0])
                    && matches!(ops[3], 38 | 39 | 41 | 42) // SMin, UMin, SMax, UMax
            })
            .count();
        assert!(
            i64_ext_minmax >= 4,
            "{name}: expected >=4 64-bit SMin/SMax/UMin/UMax OpExtInst ops, got {i64_ext_minmax}"
        );
    }
    // Optional bitfield ops may be lowered via shifts/masks or direct OpBitField*; count for telemetry
    let _bf_ops = count_op(&cs_insts, OP_BIT_FIELD_INSERT)
        + count_op(&cs_insts, OP_BIT_FIELD_U_EXTRACT)
        + count_op(&ps_insts, OP_BIT_FIELD_INSERT)
        + count_op(&ps_insts, OP_BIT_FIELD_U_EXTRACT);
}

// ---------------------------------------------------------------------------
// 3. Complex ConstantBuffer<Struct> & cbuffer packoffset + mixed row_major /
//    column_major non-square matrices + nested struct arrays (vs/ps/cs)
// ---------------------------------------------------------------------------

#[test]
fn entry801_dxc_cbuf_packoffset_and_nonsquare_matrices() {
    let vs_bytes = include_bytes!("fixtures/entry801/vs_6_6_cbuf_pack_matrices.dxil");
    let ps_bytes = include_bytes!("fixtures/entry801/ps_6_6_cbuf_pack_matrices.dxil");
    let cs_bytes = include_bytes!("fixtures/entry801/cs_6_6_cbuf_pack_matrices.dxil");

    let vs_spv = lower_and_validate("vs_6_6_cbuf_pack_matrices", vs_bytes, ShaderStage::Vertex);
    let ps_spv = lower_and_validate("ps_6_6_cbuf_pack_matrices", ps_bytes, ShaderStage::Fragment);
    let cs_spv = lower_and_validate("cs_6_6_cbuf_pack_matrices", cs_bytes, ShaderStage::Compute);

    let vs_insts = decode_spv_insts(&vs_spv);
    let ps_insts = decode_spv_insts(&ps_spv);
    let cs_insts = decode_spv_insts(&cs_spv);

    assert!(has_entry_model(&vs_insts, EXEC_MODEL_VERTEX));
    assert!(has_entry_model(&ps_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_entry_model(&cs_insts, EXEC_MODEL_GL_COMPUTE));

    // Verify VS outputs cover PS inputs
    let vs_out = collect_io_locations(&vs_insts, SC_OUTPUT);
    let ps_in = collect_io_locations(&ps_insts, SC_INPUT);
    assert!(
        ps_in.is_subset(&vs_out),
        "VS outputs {vs_out:?} must cover PS inputs {ps_in:?}"
    );

    // Verify reflection reports both CBVs (b0 + b1) on every stage
    for (name, bytes, min_bindings) in [
        ("vs_6_6_cbuf_pack_matrices", vs_bytes.as_slice(), 2usize),
        ("ps_6_6_cbuf_pack_matrices", ps_bytes.as_slice(), 2usize),
        ("cs_6_6_cbuf_pack_matrices", cs_bytes.as_slice(), 3usize),
    ] {
        let parsed = parse_dxbc_container(bytes).expect(name);
        let (_stage, _wg, bindings) = extract_dxil_spirv_bindings_and_wg(&parsed)
            .unwrap_or_else(|e| panic!("{name}: bindings failed: {e:?}"));
        assert!(
            bindings.len() >= min_bindings,
            "{name}: expected >= {min_bindings} bindings, got {bindings:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Wave-level parallel prefix-sum & ballot compaction (cs_6_6)
// ---------------------------------------------------------------------------

#[test]
fn entry801_dxc_wave_prefix_sum_and_ballot_compaction() {
    let cs_bytes = include_bytes!("fixtures/entry801/cs_6_6_wave_prefix_scan.dxil");
    let cs_spv = lower_and_validate("cs_6_6_wave_prefix_scan", cs_bytes, ShaderStage::Compute);
    let insts = decode_spv_insts(&cs_spv);

    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_VOTE));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_storage_class(&insts, SC_WORKGROUP));
    assert!(has_op(&insts, OP_CONTROL_BARRIER));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_ALL));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_ANY));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
    assert!(
        count_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD) >= 2,
        "expected both WaveActiveSum and WavePrefixSum to emit OpGroupNonUniformIAdd"
    );
}

// ---------------------------------------------------------------------------
// 5. Complex pixel shader control-flow & MSAA / dual-source blend (ps_6_6)
// ---------------------------------------------------------------------------

#[test]
fn entry801_dxc_ps_control_flow_msaa_dualsrc() {
    let ps_bytes = include_bytes!("fixtures/entry801/ps_6_6_cf_msaa_dualsrc.dxil");
    let ps_spv = lower_and_validate("ps_6_6_cf_msaa_dualsrc", ps_bytes, ShaderStage::Fragment);
    let insts = decode_spv_insts(&ps_spv);

    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts, CAP_DERIVATIVE_CONTROL));
    assert!(has_exec_mode(&insts, EXEC_MODE_DEPTH_REPLACING));
    assert!(has_builtin(&insts, BUILTIN_FRAG_DEPTH));
    assert!(has_builtin(&insts, BUILTIN_SAMPLE_ID));
    assert!(has_op(&insts, OP_DPDX_FINE));
    assert!(has_op(&insts, OP_DPDY_FINE));
    assert!(has_op(&insts, OP_IMAGE_FETCH));
    assert!(
        has_op(&insts, OP_KILL) || has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION),
        "ps_6_6_cf_msaa_dualsrc must emit OpKill or OpDemoteToHelperInvocation"
    );
    let out_locs = collect_io_locations(&insts, SC_OUTPUT);
    assert!(
        out_locs.contains(&0) && out_locs.contains(&1),
        "expected dual-source outputs at locations 0 and 1, got {out_locs:?}"
    );
}

// ---------------------------------------------------------------------------
// 6. 1,000-case deterministic RDNA2 ISA lifter + SPIR-V emitter + spv_opt +
//    internal validator fuzzer (zero panics, bounded memory)
// ---------------------------------------------------------------------------

#[test]
fn entry801_fuzz_1000_rdna2_spirv_spv_opt_validator() {
    let mut seed: u64 = 0xE801_2026_1224_AA55;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let ssbo_f32 = |binding: u32, readonly: bool| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::StorageBufferF32 { readonly },
        name: format!("ssbo_{binding}"),
    };
    let ubo = |binding: u32| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::UniformBuffer { vec4_count: 16 },
        name: format!("ubo_{binding}"),
    };
    let tlas = |binding: u32| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::AccelerationStructure,
        name: format!("tlas_{binding}"),
    };
    let tex2d = |binding: u32| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::SampledImage2d,
        name: format!("tex_{binding}"),
    };
    let samp = |binding: u32| BindingDesc {
        set: 0,
        binding,
        kind: BindingKind::Sampler,
        name: format!("samp_{binding}"),
    };

    let seed_programs: Vec<(ShaderStage, Vec<u32>, Vec<BindingDesc>)> = vec![
        (
            ShaderStage::Compute,
            build_rdna2_compute_alu_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, true), ssbo_f32(2, false)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_valu_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, true), ssbo_f32(2, false)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_pkrtz_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, false)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_compute_loop_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, false)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_ubo_compute_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, false), ubo(2)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_m6_visibility_compute_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, true), ssbo_f32(2, false)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_m6_wave_ballot_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, false)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_m7_bitfield_frexp_ldexp_program(),
            vec![ssbo_f32(0, true), ssbo_f32(1, false)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_rayquery_program(),
            vec![ssbo_f32(0, false), tlas(1)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_4k_rtoff_program(),
            vec![ssbo_f32(0, false)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_4k_rton_program(),
            vec![ssbo_f32(0, false), tlas(1)],
        ),
        (
            ShaderStage::Compute,
            build_rdna2_expanded_tex_branch_program(),
            vec![ssbo_f32(0, false), tex2d(1), samp(2)],
        ),
        (
            ShaderStage::Vertex,
            build_rdna2_3d_vertex_program(),
            vec![ubo(0)],
        ),
        (
            ShaderStage::Fragment,
            build_rdna2_3d_fragment_program(),
            vec![ubo(0)],
        ),
    ];

    // Also keep a pool of valid SPIR-V outputs for direct SPIR-V / spv_opt mutation cases
    let mut spv_seeds: Vec<Vec<u32>> = Vec::new();
    for (idx, (stage, prog, bindings)) in seed_programs.iter().enumerate() {
        if let Ok(compiled) = compile_rdna2_to_spirv(
            format!("seed_{idx}"),
            *stage,
            [64, 1, 1],
            bindings.clone(),
            prog,
            WaveTarget::Wave32,
            None,
        ) {
            spv_seeds.push(compiled.spirv.words);
        }
    }
    assert!(
        !spv_seeds.is_empty(),
        "expected valid RDNA2 SPIR-V seeds for fuzzer"
    );

    let mut decode_ok = 0usize;
    let mut compile_ok = 0usize;
    let mut compile_err = 0usize;
    let mut opt_ok = 0usize;
    let mut val_ok = 0usize;
    let mut spv_mut_cases = 0usize;

    for case_idx in 0..1000usize {
        if case_idx % 4 == 3 {
            // 250 cases: directly mutate emitted SPIR-V word streams and exercise spv_opt + validate_spirv
            spv_mut_cases += 1;
            let mut words = spv_seeds[case_idx % spv_seeds.len()].clone();
            let mode = (case_idx / 4) % 5;
            match mode {
                0 => {
                    // Bit-flip in instruction stream
                    if words.len() > 6 {
                        let pos = 5 + (next_u64() as usize) % (words.len() - 5);
                        words[pos] ^= 1u32 << (next_u64() as u32 & 31);
                    }
                }
                1 => {
                    // Truncate at arbitrary word boundary
                    let new_len = (next_u64() as usize) % words.len().max(1);
                    words.truncate(new_len);
                }
                2 => {
                    // Corrupt header words (magic / version / bound)
                    let pos = (next_u64() as usize) % words.len().clamp(1, 5);
                    words[pos] = next_u64() as u32;
                }
                3 => {
                    // Overwrite opcode/wordcount word
                    if words.len() > 6 {
                        let pos = 5 + (next_u64() as usize) % (words.len() - 5);
                        words[pos] = next_u64() as u32;
                    }
                }
                _ => {
                    // Append random trailing words (bounded)
                    let extra = 1 + (next_u64() as usize % 8);
                    for _ in 0..extra {
                        words.push(next_u64() as u32);
                    }
                }
            }
            if validate_spirv(&words).is_ok() {
                val_ok += 1;
            }
            if let Ok((opt_words, _)) = optimize_spirv_with_stats(words) {
                opt_ok += 1;
                if validate_spirv(&opt_words).is_ok() {
                    val_ok += 1;
                }
            }
            continue;
        }

        // 750 cases: mutate RDNA2 machine-word programs and run decoder + lifter + SPIR-V emitter + spv_opt + validator
        let (stage, base_prog, bindings) = &seed_programs[case_idx % seed_programs.len()];
        let mut words = base_prog.clone();
        let mode = case_idx % 7;

        match mode {
            0 => {
                // Single-bit flip in an instruction word
                if !words.is_empty() {
                    let pos = (next_u64() as usize) % words.len();
                    words[pos] ^= 1u32 << (next_u64() as u32 & 31);
                }
            }
            1 => {
                // Multi-word random replacement (1..=3 words)
                let flips = 1 + (next_u64() as usize % 3);
                for _ in 0..flips {
                    if !words.is_empty() {
                        let pos = (next_u64() as usize) % words.len();
                        words[pos] = next_u64() as u32;
                    }
                }
            }
            2 => {
                // Truncate program
                if words.len() > 1 {
                    let new_len = 1 + (next_u64() as usize) % words.len();
                    words.truncate(new_len);
                }
            }
            3 => {
                // Duplicate a short slice (bounded)
                if words.len() >= 2 && words.len() < 256 {
                    let start = (next_u64() as usize) % words.len();
                    let len = (1 + (next_u64() as usize % 4)).min(words.len() - start);
                    let slice = words[start..start + len].to_vec();
                    words.extend_from_slice(&slice);
                }
            }
            4 => {
                // Swap two instruction words
                if words.len() >= 2 {
                    let a = (next_u64() as usize) % words.len();
                    let b = (next_u64() as usize) % words.len();
                    words.swap(a, b);
                }
            }
            5 => {
                // Pure random RDNA2 word stream (2..=24 words)
                let len = 2 + (next_u64() as usize % 23);
                words.clear();
                for _ in 0..len {
                    words.push(next_u64() as u32);
                }
            }
            _ => {
                // Valid-preserving mutation: flip an immediate/operand bit or append S_NOP / S_ENDPGM
                if (next_u64() & 1) == 0 {
                    words.push(0xBF80_0000); // S_NOP 0
                } else {
                    words.push(0xBF81_0000); // S_ENDPGM
                }
            }
        }

        if Rdna2Decoder::decode(&words).is_ok() {
            decode_ok += 1;
        }
        let wave_target = if (case_idx & 1) == 0 {
            WaveTarget::Wave32
        } else {
            WaveTarget::Wave64
        };
        match compile_rdna2_to_spirv(
            "fuzz_rdna2_entry801",
            *stage,
            [64, 1, 1],
            bindings.clone(),
            &words,
            wave_target,
            None,
        ) {
            Ok(compiled) => {
                compile_ok += 1;
                if validate_spirv(&compiled.spirv.words).is_ok() {
                    val_ok += 1;
                }
                if let Ok((opt_words, _)) = optimize_spirv_with_stats(compiled.spirv.words) {
                    opt_ok += 1;
                    if validate_spirv(&opt_words).is_ok() {
                        val_ok += 1;
                    }
                }
            }
            Err(_) => {
                compile_err += 1;
            }
        }
    }

    eprintln!(
        "[entry801 fuzz] 1000 cases complete: decode_ok={decode_ok} compile_ok={compile_ok} compile_err={compile_err} opt_ok={opt_ok} val_ok={val_ok} spv_mut_cases={spv_mut_cases}"
    );
    assert!(
        decode_ok >= 100,
        "expected >=100 decoded RDNA2 streams, got {decode_ok}"
    );
    assert!(
        compile_ok >= 100,
        "expected >=100 compiled RDNA2 shaders, got {compile_ok}"
    );
    assert!(
        opt_ok >= 100,
        "expected >=100 optimized SPIR-V modules, got {opt_ok}"
    );
}
