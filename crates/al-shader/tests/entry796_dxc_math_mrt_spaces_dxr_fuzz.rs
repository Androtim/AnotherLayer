use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{
    lower_dxbc_to_spirv, parse_dxbc_container, parse_dxil_rdat_subobjects, parse_rdef_payload,
};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, extract_dxil_spirv_bindings_and_wg,
    extract_dxil_wave_size, inspect_dxil_library_entries, lower_dxil_container_to_spirv,
};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::sm5_spirv::{
    detect_dxbc_dual_source_outputs, extract_dxbc_spirv_bindings, extract_dxbc_workgroup_size,
};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// SPIR-V capabilities
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_FLOAT64: u32 = 10;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

// Decorations & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;

const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_LAUNCH_ID_KHR: u32 = 5319;
const BUILTIN_LAUNCH_SIZE_KHR: u32 = 5320;
const BUILTIN_WORLD_RAY_ORIGIN_KHR: u32 = 5321;
const BUILTIN_WORLD_RAY_DIRECTION_KHR: u32 = 5322;
const BUILTIN_OBJECT_RAY_ORIGIN_KHR: u32 = 5323;
const BUILTIN_OBJECT_RAY_DIRECTION_KHR: u32 = 5324;
const BUILTIN_RAY_TMIN_KHR: u32 = 5325;
const BUILTIN_RAY_TMAX_KHR: u32 = 5326;
const BUILTIN_INSTANCE_CUSTOM_INDEX_KHR: u32 = 5327;
const BUILTIN_OBJECT_TO_WORLD_KHR: u32 = 5330;
const BUILTIN_WORLD_TO_OBJECT_KHR: u32 = 5331;
const BUILTIN_HIT_KIND_KHR: u32 = 5333;
const BUILTIN_INCOMING_RAY_FLAGS_KHR: u32 = 5351;
const BUILTIN_RAY_GEOMETRY_INDEX_KHR: u32 = 5352;
const BUILTIN_INSTANCE_ID: u32 = 6;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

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

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILT_IN)
            && ops.get(2).copied() == Some(builtin)
    })
}

fn collect_locations(insts: &[(u16, Vec<u32>)]) -> BTreeSet<u32> {
    let mut locs = BTreeSet::new();
    for (op, ops) in insts {
        if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_LOCATION) {
            if let Some(&loc) = ops.get(2) {
                locs.insert(loc);
            }
        }
    }
    locs
}

fn collect_descriptor_sets_and_bindings(insts: &[(u16, Vec<u32>)]) -> (BTreeSet<u32>, usize) {
    let mut sets = BTreeSet::new();
    let mut bindings = 0usize;
    for (op, ops) in insts {
        if *op == OP_DECORATE {
            if ops.get(1).copied() == Some(DEC_DESCRIPTOR_SET) {
                if let Some(&s) = ops.get(2) {
                    sets.insert(s);
                }
            } else if ops.get(1).copied() == Some(DEC_BINDING) {
                bindings += 1;
            }
        }
    }
    (sets, bindings)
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry796_val");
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
fn entry796_dxc_raw_struct_and_float_bitwise_atomics() {
    let spv = lower_and_validate(
        "cs_6_6_raw_struct_atomics",
        include_bytes!("fixtures/entry796/cs_6_6_raw_struct_atomics.dxil"),
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&spv);
    assert!(
        has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE),
        "raw struct atomics missing GLCompute"
    );
    assert!(
        count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE) >= 4,
        "expected >=4 OpAtomicCompareExchange (CompareStore + CompareStoreFloatBitwise + CompareExchangeFloatBitwise + CompareExchange), got {}",
        count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE)
    );
}

#[test]
fn entry796_dxc_wavesize32_product_allequal_cs_and_ms() {
    let cs_bytes = include_bytes!("fixtures/entry796/cs_6_6_wavesize32_product_allequal.dxil");
    let cs_parsed = parse_dxbc_container(cs_bytes).expect("parse wavesize32 cs");
    assert_eq!(
        extract_dxil_wave_size(&cs_parsed).expect("extract_dxil_wave_size cs"),
        Some(32),
        "cs_6_6_wavesize32_product_allequal should report WaveSize(32)"
    );
    let spv_cs = lower_and_validate(
        "cs_6_6_wavesize32_product_allequal",
        cs_bytes,
        ShaderStage::Compute,
    );
    let insts_cs = decode_spv_insts(&spv_cs);
    assert!(has_entry_model(&insts_cs, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts_cs, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&insts_cs, CAP_GROUP_NON_UNIFORM_VOTE));
    assert!(has_cap(&insts_cs, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_op(&insts_cs, OP_GROUP_NON_UNIFORM_ELECT));
    assert!(has_op(&insts_cs, OP_GROUP_NON_UNIFORM_ALL_EQUAL));
    assert!(has_op(&insts_cs, OP_GROUP_NON_UNIFORM_I_MUL));
    assert!(has_op(&insts_cs, OP_GROUP_NON_UNIFORM_F_MUL));
    assert!(has_builtin(&insts_cs, BUILTIN_SUBGROUP_SIZE));
    assert!(has_builtin(&insts_cs, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID));

    let ms_bytes = include_bytes!("fixtures/entry796/ms_6_6_wave_product_allequal.dxil");
    let ms_parsed = parse_dxbc_container(ms_bytes).expect("parse wave ms");
    assert_eq!(
        extract_dxil_wave_size(&ms_parsed).expect("extract_dxil_wave_size ms"),
        None,
        "ms_6_6_wave_product_allequal has no explicit WaveSize attribute"
    );
    let spv_ms = lower_and_validate("ms_6_6_wave_product_allequal", ms_bytes, ShaderStage::Mesh);
    let insts_ms = decode_spv_insts(&spv_ms);
    assert!(has_entry_model(&insts_ms, EXEC_MODEL_MESH_EXT));
    assert!(has_cap(&insts_ms, CAP_MESH_SHADING_EXT));
    assert!(has_op(&insts_ms, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_op(&insts_ms, OP_GROUP_NON_UNIFORM_ELECT));
    assert!(has_op(&insts_ms, OP_GROUP_NON_UNIFORM_ALL_EQUAL));
    assert!(has_op(&insts_ms, OP_GROUP_NON_UNIFORM_I_MUL));
    assert!(has_op(&insts_ms, OP_GROUP_NON_UNIFORM_F_MUL));
}

#[test]
fn entry796_dxc_math_transcendental_numeric_cs_and_ps() {
    let spv_cs = lower_and_validate(
        "cs_6_6_math_transcendental_numeric",
        include_bytes!("fixtures/entry796/cs_6_6_math_transcendental_numeric.dxil"),
        ShaderStage::Compute,
    );
    let insts_cs = decode_spv_insts(&spv_cs);
    assert!(has_entry_model(&insts_cs, EXEC_MODEL_GL_COMPUTE));
    assert!(has_cap(&insts_cs, CAP_FLOAT64));
    assert!(has_op(&insts_cs, OP_IS_NAN));
    assert!(has_op(&insts_cs, OP_IS_INF));

    let spv_ps = lower_and_validate(
        "ps_6_6_math_transcendental_numeric",
        include_bytes!("fixtures/entry796/ps_6_6_math_transcendental_numeric.dxil"),
        ShaderStage::Fragment,
    );
    let insts_ps = decode_spv_insts(&spv_ps);
    assert!(has_entry_model(&insts_ps, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&insts_ps, CAP_FLOAT64));
    assert!(has_op(&insts_ps, OP_IS_NAN));
    assert!(has_op(&insts_ps, OP_IS_INF));
}

#[test]
fn entry796_dxc_mrt8_mixed_sysvals_vs_and_ps() {
    let spv_vs = lower_and_validate(
        "vs_6_6_clip_cull_multispace_rs",
        include_bytes!("fixtures/entry796/vs_6_6_clip_cull_multispace_rs.dxil"),
        ShaderStage::Vertex,
    );
    let insts_vs = decode_spv_insts(&spv_vs);
    assert!(has_entry_model(&insts_vs, EXEC_MODEL_VERTEX));
    assert!(has_cap(&insts_vs, CAP_CLIP_DISTANCE));
    assert!(has_cap(&insts_vs, CAP_CULL_DISTANCE));
    assert!(has_builtin(&insts_vs, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&insts_vs, BUILTIN_CULL_DISTANCE));

    let spv_ps = lower_and_validate(
        "ps_6_6_mrt8_mixed_sysvals",
        include_bytes!("fixtures/entry796/ps_6_6_mrt8_mixed_sysvals.dxil"),
        ShaderStage::Fragment,
    );
    let insts_ps = decode_spv_insts(&spv_ps);
    assert!(has_entry_model(&insts_ps, EXEC_MODEL_FRAGMENT));
    assert!(has_builtin(&insts_ps, BUILTIN_FRONT_FACING));
    assert!(has_builtin(&insts_ps, BUILTIN_SAMPLE_ID));
    assert!(has_builtin(&insts_ps, BUILTIN_PRIMITIVE_ID));
    assert!(has_builtin(&insts_ps, BUILTIN_CLIP_DISTANCE));
    assert!(has_builtin(&insts_ps, BUILTIN_CULL_DISTANCE));
    let locs = collect_locations(&insts_ps);
    for rt in 0..8u32 {
        assert!(
            locs.contains(&rt),
            "ps_6_6_mrt8_mixed_sysvals missing SV_Target{rt} location (found {locs:?})"
        );
    }
}

#[test]
fn entry796_dxc_multispace_rootsig_v1_1_vs_ps_cs() {
    let cases: [(&str, &[u8], ShaderStage, u32); 3] = [
        (
            "vs_6_6_clip_cull_multispace_rs",
            include_bytes!("fixtures/entry796/vs_6_6_clip_cull_multispace_rs.dxil"),
            ShaderStage::Vertex,
            EXEC_MODEL_VERTEX,
        ),
        (
            "ps_6_6_multispace_rootsig_v1_1",
            include_bytes!("fixtures/entry796/ps_6_6_multispace_rootsig_v1_1.dxil"),
            ShaderStage::Fragment,
            EXEC_MODEL_FRAGMENT,
        ),
        (
            "cs_6_6_multispace_rootsig_v1_1",
            include_bytes!("fixtures/entry796/cs_6_6_multispace_rootsig_v1_1.dxil"),
            ShaderStage::Compute,
            EXEC_MODEL_GL_COMPUTE,
        ),
    ];

    for (name, bytes, stage, model) in cases {
        let parsed = parse_dxbc_container(bytes).expect("parse container");
        let (_stage, _wg, bindings) =
            extract_dxil_spirv_bindings_and_wg(&parsed).expect("extract bindings");
        assert!(
            bindings.len() >= 4,
            "{name}: expected >=4 reflected bindings across spaces 0..3, got {}",
            bindings.len()
        );

        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        assert!(has_entry_model(&insts, model));
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{name}: missing RuntimeDescriptorArray for unbounded Texture2D[]"
        );
        let (_sets, binding_decs) = collect_descriptor_sets_and_bindings(&insts);
        assert!(
            binding_decs >= 4,
            "{name}: expected >=4 Binding decorations, got {binding_decs}"
        );
    }
}

#[test]
fn entry796_dxc_dxr11_sysvals_matrix_lib() {
    let bytes = include_bytes!("fixtures/entry796/lib_6_6_dxr_sysvals_matrix.dxil");
    let entries = inspect_dxil_library_entries(bytes).expect("inspect lib_6_6 entries");
    assert_eq!(entries.len(), 5, "expected 5 DXR entries, got {entries:?}");

    let expected = [
        ("RayGenMain", ShaderStage::RayGeneration, OP_TRACE_RAY_KHR),
        ("ClosestHitMain", ShaderStage::ClosestHit, 0),
        (
            "AnyHitMain",
            ShaderStage::AnyHit,
            OP_IGNORE_INTERSECTION_KHR,
        ),
        ("MissMain", ShaderStage::Miss, 0),
        (
            "IntersectionMain",
            ShaderStage::Intersection,
            OP_REPORT_INTERSECTION_KHR,
        ),
    ];

    let no_local = BTreeMap::new();
    for (export_name, expected_stage, required_op) in expected {
        assert!(
            entries
                .iter()
                .any(|e| e.export_name == export_name && e.stage == expected_stage),
            "missing export {export_name} ({expected_stage:?})"
        );
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            bytes,
            export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("compile {export_name} failed: {e}"));
        assert_eq!(compiled.stage, expected_stage);
        validate_spirv(&compiled.spirv.words)
            .unwrap_or_else(|e| panic!("{export_name}: validate_spirv(raw) failed: {e:?}"));
        run_external_spirv_val(export_name, "raw", &compiled.spirv.words);

        let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
            .unwrap_or_else(|e| panic!("{export_name}: spv_opt failed: {e:?}"));
        validate_spirv(&opt_words)
            .unwrap_or_else(|e| panic!("{export_name}: validate_spirv(opt) failed: {e:?}"));
        run_external_spirv_val(export_name, "opt", &opt_words);

        let insts = decode_spv_insts(&opt_words);
        assert!(has_cap(&insts, CAP_RAY_TRACING_KHR));
        if required_op != 0 {
            assert!(
                has_op(&insts, required_op),
                "{export_name}: missing expected SPIR-V opcode {required_op}"
            );
        }
        if export_name == "RayGenMain" {
            assert!(has_builtin(&insts, BUILTIN_LAUNCH_ID_KHR));
            assert!(has_builtin(&insts, BUILTIN_LAUNCH_SIZE_KHR));
        } else if export_name == "ClosestHitMain" {
            for bi in [
                BUILTIN_WORLD_RAY_ORIGIN_KHR,
                BUILTIN_WORLD_RAY_DIRECTION_KHR,
                BUILTIN_OBJECT_RAY_ORIGIN_KHR,
                BUILTIN_OBJECT_RAY_DIRECTION_KHR,
                BUILTIN_RAY_TMIN_KHR,
                BUILTIN_RAY_TMAX_KHR,
                BUILTIN_PRIMITIVE_ID,
                BUILTIN_INSTANCE_ID,
                BUILTIN_INSTANCE_CUSTOM_INDEX_KHR,
                BUILTIN_RAY_GEOMETRY_INDEX_KHR,
                BUILTIN_HIT_KIND_KHR,
                BUILTIN_INCOMING_RAY_FLAGS_KHR,
                BUILTIN_OBJECT_TO_WORLD_KHR,
                BUILTIN_WORLD_TO_OBJECT_KHR,
            ] {
                assert!(
                    has_builtin(&insts, bi),
                    "ClosestHitMain missing DXR BuiltIn {bi}"
                );
            }
        }
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() & 0xFFFF_FFFF) as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn find_chunk_range(container: &[u8], fourccs: &[&[u8; 4]]) -> Option<(usize, usize)> {
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return None;
    }
    let chunk_count = u32::from_le_bytes(container[28..32].try_into().ok()?) as usize;
    if chunk_count > 64 || 32 + chunk_count * 4 > container.len() {
        return None;
    }
    for i in 0..chunk_count {
        let off = u32::from_le_bytes(container[32 + i * 4..36 + i * 4].try_into().ok()?) as usize;
        if off + 8 > container.len() {
            continue;
        }
        let fcc = &container[off..off + 4];
        let size = u32::from_le_bytes(container[off + 4..off + 8].try_into().ok()?) as usize;
        if fourccs.iter().any(|target| *target == fcc) && off + 8 + size <= container.len() {
            return Some((off + 8, off + 8 + size));
        }
    }
    None
}

fn inject_synthetic_chunk(container: &[u8], fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return container.to_vec();
    }
    let chunk_count = u32::from_le_bytes(container[28..32].try_into().unwrap_or([0; 4])) as usize;
    if chunk_count > 64 || 32 + chunk_count * 4 > container.len() {
        return container.to_vec();
    }
    let header_end = 32 + chunk_count * 4;
    let mut out = Vec::with_capacity(container.len() + 12 + payload.len());
    out.extend_from_slice(&container[0..28]);
    out.extend_from_slice(&((chunk_count + 1) as u32).to_le_bytes());
    for i in 0..chunk_count {
        let old_off = u32::from_le_bytes(
            container[32 + i * 4..36 + i * 4]
                .try_into()
                .unwrap_or([0; 4]),
        );
        out.extend_from_slice(&(old_off.saturating_add(4)).to_le_bytes());
    }
    let new_chunk_off = (container.len() + 4) as u32;
    out.extend_from_slice(&new_chunk_off.to_le_bytes());
    out.extend_from_slice(&container[header_end..]);
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let total_size = out.len() as u32;
    out[24..28].copy_from_slice(&total_size.to_le_bytes());
    out
}

#[test]
fn entry796_fuzz_1000_shader_interface_reflection_and_lowering() {
    let corpus: [&[u8]; 10] = [
        include_bytes!("fixtures/entry796/cs_6_6_raw_struct_atomics.dxil"),
        include_bytes!("fixtures/entry796/cs_6_6_wavesize32_product_allequal.dxil"),
        include_bytes!("fixtures/entry796/ms_6_6_wave_product_allequal.dxil"),
        include_bytes!("fixtures/entry796/cs_6_6_math_transcendental_numeric.dxil"),
        include_bytes!("fixtures/entry796/ps_6_6_math_transcendental_numeric.dxil"),
        include_bytes!("fixtures/entry796/vs_6_6_clip_cull_multispace_rs.dxil"),
        include_bytes!("fixtures/entry796/ps_6_6_mrt8_mixed_sysvals.dxil"),
        include_bytes!("fixtures/entry796/ps_6_6_multispace_rootsig_v1_1.dxil"),
        include_bytes!("fixtures/entry796/cs_6_6_multispace_rootsig_v1_1.dxil"),
        include_bytes!("fixtures/entry796/lib_6_6_dxr_sysvals_matrix.dxil"),
    ];

    let mut rng = XorShift64::new(0xE796_A1B2_C3D4_E5F6);
    let mut dxbc_ok = 0usize;
    let mut lower_ok = 0usize;
    let mut lower_err = 0usize;
    let mut opt_ok = 0usize;
    let mut bindings_ok = 0usize;
    let mut rdat_ok = 0usize;
    let mut lib_ok = 0usize;

    for case in 0..1000usize {
        let base = corpus[rng.next_usize(corpus.len())];
        let mutated: Vec<u8> = match case % 7 {
            0 => {
                // Signature chunk mutations (ISGN / OSGN / ISG1 / OSG1 / PCSG / PSG1)
                let mut buf = base.to_vec();
                if let Some((start, end)) = find_chunk_range(
                    &buf,
                    &[b"ISG1", b"OSG1", b"ISGN", b"OSGN", b"PSG1", b"PCSG"],
                ) {
                    let n = 1 + rng.next_usize(10);
                    for _ in 0..n {
                        let pos = start + rng.next_usize(end - start);
                        buf[pos] ^= (rng.next_u32() & 0xFF) as u8;
                    }
                } else {
                    let mut sig = vec![0u8; 16 + rng.next_usize(96)];
                    for b in &mut sig {
                        *b = (rng.next_u32() & 0xFF) as u8;
                    }
                    buf = inject_synthetic_chunk(&buf, b"ISG1", &sig);
                }
                buf
            }
            1 => {
                // Root signature (RTS0) and RDAT / PSV0 reflection mutations
                let mut buf = base.to_vec();
                if let Some((start, end)) = find_chunk_range(&buf, &[b"RTS0", b"RDAT", b"PSV0"]) {
                    let n = 1 + rng.next_usize(12);
                    for _ in 0..n {
                        let pos = start + rng.next_usize(end - start);
                        buf[pos] ^= (rng.next_u32() & 0xFF) as u8;
                    }
                } else {
                    let mut rdat = vec![0u8; 16 + rng.next_usize(80)];
                    for b in &mut rdat {
                        *b = (rng.next_u32() & 0xFF) as u8;
                    }
                    buf = inject_synthetic_chunk(&buf, b"RDAT", &rdat);
                }
                buf
            }
            2 => {
                // Synthetic RDEF / SFI0 injection or mutation
                let mut buf = base.to_vec();
                let mut payload = vec![0u8; 12 + rng.next_usize(120)];
                for b in &mut payload {
                    *b = (rng.next_u32() & 0xFF) as u8;
                }
                let fcc = if rng.next_usize(2) == 0 {
                    b"RDEF"
                } else {
                    b"SFI0"
                };
                buf = inject_synthetic_chunk(&buf, fcc, &payload);
                buf
            }
            3 | 4 => {
                // Targeted DXIL bitcode mutations
                let mut buf = base.to_vec();
                if let Some((dxil_start, dxil_end)) = find_chunk_range(&buf, &[b"DXIL", b"ILDB"]) {
                    if dxil_start + 24 < dxil_end {
                        let bc_start = dxil_start + 24;
                        let bc_len = dxil_end - bc_start;
                        let n_muts = 1 + rng.next_usize(6);
                        for _ in 0..n_muts {
                            let pos = bc_start + rng.next_usize(bc_len);
                            match rng.next_usize(3) {
                                0 => buf[pos] ^= 1u8 << rng.next_usize(8),
                                1 => buf[pos] = 0,
                                _ => buf[pos] = (rng.next_u32() & 0xFF) as u8,
                            }
                        }
                    }
                }
                buf
            }
            5 => {
                // Container framing mutations (truncation, chunk count, offsets)
                let mut buf = base.to_vec();
                match rng.next_usize(3) {
                    0 => {
                        let keep = rng.next_usize(buf.len().max(1));
                        buf.truncate(keep);
                    }
                    1 => {
                        let val = rng.next_u32() & 0x3F;
                        buf[28..32].copy_from_slice(&val.to_le_bytes());
                    }
                    _ => {
                        let pos = rng.next_usize(buf.len().min(128));
                        buf[pos] ^= 1u8 << rng.next_usize(8);
                    }
                }
                buf
            }
            _ => {
                // Light non-fatal perturbation to ensure lowering + spv_opt + reflection all run
                let mut buf = base.to_vec();
                if let Some((start, end)) = find_chunk_range(&buf, &[b"HASH", b"SFI0", b"STAT"]) {
                    let pos = start + rng.next_usize(end - start);
                    buf[pos] ^= 1u8 << rng.next_usize(8);
                }
                buf
            }
        };

        if let Ok(parsed) = parse_dxbc_container(&mutated) {
            dxbc_ok += 1;
            let _ = extract_dxbc_spirv_bindings(&parsed);
            let _ = extract_dxbc_workgroup_size(&parsed);
            let _ = detect_dxbc_dual_source_outputs(&parsed);
            if let Some(rdef_chunk) = parsed.chunks.iter().find(|c| &c.fourcc == b"RDEF") {
                let _ = parse_rdef_payload(&rdef_chunk.payload);
            }
            if parse_dxil_rdat_subobjects(&mutated).is_ok() {
                rdat_ok += 1;
            }
            if extract_dxil_spirv_bindings_and_wg(&parsed).is_ok() {
                bindings_ok += 1;
            }
            let _ = extract_dxil_wave_size(&parsed);
            match lower_dxbc_to_spirv(&parsed, "fuzz796", WaveTarget::Wave32, None) {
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
            if let Ok(lowered) =
                lower_dxil_container_to_spirv(&parsed, "fuzz796", WaveTarget::Wave32, None)
            {
                let _ = validate_spirv(&lowered.spirv.words);
            }
        }
        if let Ok(entries) = inspect_dxil_library_entries(&mutated) {
            if !entries.is_empty() {
                lib_ok += 1;
            }
        }
    }

    eprintln!(
        "entry796 interface/reflection/lowering fuzz: 1000 cases complete (dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, lower_err={lower_err}, opt_ok={opt_ok}, bindings_ok={bindings_ok}, rdat_ok={rdat_ok}, lib_ok={lib_ok})"
    );
    assert!(
        dxbc_ok >= 700,
        "expected >=700 mutated containers to parse DXBC framing (got {dxbc_ok})"
    );
    assert!(
        lower_ok >= 150 && opt_ok >= 150,
        "expected >=150 cases to reach SPIR-V lowering + spv_opt (lower_ok={lower_ok}, opt_ok={opt_ok})"
    );
    assert!(
        lower_err > 0,
        "expected corrupted cases to cleanly return Err"
    );
}
