use std::collections::BTreeMap;

use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries,
    SPIRV_BINDING_BINDLESS_ACCEL_ARRAY,
};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;

const OP_EXTENSION: u16 = 10;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;

const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;

const DEC_BUILTIN: u32 = 11;
const DEC_VOLATILE: u32 = 21;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_NON_UNIFORM: u32 = 5300;

const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_SHADER_RECORD_BUFFER_KHR: u32 = 5343;
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;

const BUILTIN_INSTANCE_ID: u32 = 6;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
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

fn builtin_var_id(insts: &[(u16, Vec<u32>)], bi: u32) -> Option<u32> {
    insts.iter().find_map(|(op, ops)| {
        if *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_BUILTIN) && ops.get(2) == Some(&bi)
        {
            ops.first().copied()
        } else {
            None
        }
    })
}

fn has_decoration_on(insts: &[(u16, Vec<u32>)], id: u32, dec: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.first().copied() == Some(id) && ops.get(1).copied() == Some(dec)
    })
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

fn count_vars_in_storage_class(insts: &[(u16, Vec<u32>)], sc: u32) -> usize {
    insts
        .iter()
        .filter(|(op, ops)| *op == OP_VARIABLE && ops.get(2).copied() == Some(sc))
        .count()
}

fn has_location_decoration(insts: &[(u16, Vec<u32>)], loc: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_LOCATION) && ops.get(2) == Some(&loc)
    })
}

fn maybe_dump_spv(name: &str, words: &[u32]) {
    if let Ok(dir) = std::env::var("AL_SHADER_ENTRY742_DUMP_SPV") {
        std::fs::create_dir_all(&dir).expect("create dump dir");
        let path = std::path::Path::new(&dir).join(format!("{name}.spv"));
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("dump SPIR-V for external validation");
    }
}

fn compile_and_check(
    dxil: &[u8],
    export: &str,
    dump_prefix: &str,
    expected_stage: ShaderStage,
    local_cbvs: &BTreeMap<u32, u32>,
) -> Vec<(u16, Vec<u32>)> {
    let (compiled, _) = compile_dxil_library_entry_to_spirv(
        dxil,
        export,
        local_cbvs,
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .unwrap_or_else(|e| panic!("failed to lower {export}: {e}"));
    assert_eq!(compiled.stage, expected_stage);
    maybe_dump_spv(&format!("{dump_prefix}_{export}"), &compiled.spirv.words);
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("internal validate_spirv failed for {export}: {e}"));
    let insts = decode_spv_insts(&compiled.spirv.words);
    assert!(has_cap(&insts, CAP_RAY_TRACING_KHR));
    assert!(has_extension(&insts, "SPV_KHR_ray_tracing"));
    insts
}

#[test]
fn real_dxc_lib66_pipeline_all_stages() {
    let dxil = include_bytes!("fixtures/entry742/dxr_lib66_pipeline.dxil");
    let entries = inspect_dxil_library_entries(dxil).expect("inspect lib66_pipeline entries");
    let names: Vec<(&str, ShaderStage)> = entries
        .iter()
        .map(|e| (e.export_name.as_str(), e.stage))
        .collect();
    for expected in [
        ("RayGenMain", ShaderStage::RayGeneration),
        ("ClosestHitMain", ShaderStage::ClosestHit),
        ("AnyHitMain", ShaderStage::AnyHit),
        ("MissMain", ShaderStage::Miss),
        ("CallableMain", ShaderStage::Callable),
    ] {
        assert!(names.contains(&expected), "entries={names:?}");
    }

    let no_local = BTreeMap::new();

    // 1. RayGeneration: DispatchRaysIndex/Dimensions, TraceRay, CallShader, payload + callable data.
    let rg = compile_and_check(
        dxil,
        "RayGenMain",
        "lib66",
        ShaderStage::RayGeneration,
        &no_local,
    );
    assert!(has_entry_model(&rg, EXEC_MODEL_RAY_GENERATION_KHR));
    assert!(has_builtin(&rg, BUILTIN_LAUNCH_ID_KHR));
    assert!(has_builtin(&rg, BUILTIN_LAUNCH_SIZE_KHR));
    assert!(has_op(&rg, OP_TYPE_ACCELERATION_STRUCTURE_KHR));
    assert!(has_op(&rg, OP_TRACE_RAY_KHR));
    assert!(has_op(&rg, OP_EXECUTE_CALLABLE_KHR));
    assert_eq!(count_vars_in_storage_class(&rg, SC_RAY_PAYLOAD_KHR), 1);
    assert_eq!(count_vars_in_storage_class(&rg, SC_CALLABLE_DATA_KHR), 1);

    // 2. ClosestHit: full DXR system values, 3x4 transforms, triangle barycentrics, recursive TraceRay.
    let ch = compile_and_check(
        dxil,
        "ClosestHitMain",
        "lib66",
        ShaderStage::ClosestHit,
        &no_local,
    );
    assert!(has_entry_model(&ch, EXEC_MODEL_CLOSEST_HIT_KHR));
    for bi in [
        BUILTIN_WORLD_RAY_ORIGIN_KHR,
        BUILTIN_WORLD_RAY_DIRECTION_KHR,
        BUILTIN_OBJECT_RAY_ORIGIN_KHR,
        BUILTIN_OBJECT_RAY_DIRECTION_KHR,
        BUILTIN_OBJECT_TO_WORLD_KHR,
        BUILTIN_WORLD_TO_OBJECT_KHR,
        BUILTIN_RAY_TMIN_KHR,
        BUILTIN_RAY_TMAX_KHR,
        BUILTIN_HIT_KIND_KHR,
        BUILTIN_INSTANCE_CUSTOM_INDEX_KHR,
        BUILTIN_INSTANCE_ID,
        BUILTIN_PRIMITIVE_ID,
        BUILTIN_RAY_GEOMETRY_INDEX_KHR,
        BUILTIN_INCOMING_RAY_FLAGS_KHR,
    ] {
        assert!(has_builtin(&ch, bi), "ClosestHitMain missing BuiltIn {bi}");
    }
    assert!(has_op(&ch, OP_TRACE_RAY_KHR));
    assert_eq!(
        count_vars_in_storage_class(&ch, SC_INCOMING_RAY_PAYLOAD_KHR),
        1
    );
    assert_eq!(count_vars_in_storage_class(&ch, SC_RAY_PAYLOAD_KHR), 1);
    assert_eq!(count_vars_in_storage_class(&ch, SC_HIT_ATTRIBUTE_KHR), 1);

    // 3. AnyHit: IgnoreHit + AcceptHitAndEndSearch + HitKind + RayTCurrent.
    let ah = compile_and_check(dxil, "AnyHitMain", "lib66", ShaderStage::AnyHit, &no_local);
    assert!(has_entry_model(&ah, EXEC_MODEL_ANY_HIT_KHR));
    assert!(has_builtin(&ah, BUILTIN_RAY_TMAX_KHR));
    assert!(has_builtin(&ah, BUILTIN_HIT_KIND_KHR));
    assert!(has_op(&ah, OP_IGNORE_INTERSECTION_KHR));
    assert!(has_op(&ah, OP_TERMINATE_RAY_KHR));
    assert_eq!(
        count_vars_in_storage_class(&ah, SC_INCOMING_RAY_PAYLOAD_KHR),
        1
    );
    assert_eq!(count_vars_in_storage_class(&ah, SC_HIT_ATTRIBUTE_KHR), 1);

    // 4. Miss: WorldRayDirection, RayTMin, RayTCurrent, RayFlags.
    let ms = compile_and_check(dxil, "MissMain", "lib66", ShaderStage::Miss, &no_local);
    assert!(has_entry_model(&ms, EXEC_MODEL_MISS_KHR));
    assert!(has_builtin(&ms, BUILTIN_WORLD_RAY_DIRECTION_KHR));
    assert!(has_builtin(&ms, BUILTIN_RAY_TMIN_KHR));
    assert!(has_builtin(&ms, BUILTIN_RAY_TMAX_KHR));
    assert!(has_builtin(&ms, BUILTIN_INCOMING_RAY_FLAGS_KHR));
    assert_eq!(
        count_vars_in_storage_class(&ms, SC_INCOMING_RAY_PAYLOAD_KHR),
        1
    );

    // 5. Callable: IncomingCallableDataKHR read/write.
    let cb = compile_and_check(
        dxil,
        "CallableMain",
        "lib66",
        ShaderStage::Callable,
        &no_local,
    );
    assert!(has_entry_model(&cb, EXEC_MODEL_CALLABLE_KHR));
    assert_eq!(
        count_vars_in_storage_class(&cb, SC_INCOMING_CALLABLE_DATA_KHR),
        1
    );
}

#[test]
fn real_dxc_lib65_procedural_intersection_all_stages() {
    let dxil = include_bytes!("fixtures/entry742/dxr_lib65_procedural.dxil");
    let entries = inspect_dxil_library_entries(dxil).expect("inspect lib65_procedural entries");
    let names: Vec<(&str, ShaderStage)> = entries
        .iter()
        .map(|e| (e.export_name.as_str(), e.stage))
        .collect();
    for expected in [
        ("IntersectSphere", ShaderStage::Intersection),
        ("ClosestHitProc", ShaderStage::ClosestHit),
        ("AnyHitProc", ShaderStage::AnyHit),
    ] {
        assert!(names.contains(&expected), "entries={names:?}");
    }

    let no_local = BTreeMap::new();

    // Intersection: ReportHit with custom SphereAttr + Volatile RayTmaxKHR.
    let isect = compile_and_check(
        dxil,
        "IntersectSphere",
        "lib65",
        ShaderStage::Intersection,
        &no_local,
    );
    assert!(has_entry_model(&isect, EXEC_MODEL_INTERSECTION_KHR));
    assert!(has_op(&isect, OP_REPORT_INTERSECTION_KHR));
    assert_eq!(count_vars_in_storage_class(&isect, SC_HIT_ATTRIBUTE_KHR), 1);
    let tmax_var = builtin_var_id(&isect, BUILTIN_RAY_TMAX_KHR)
        .expect("IntersectSphere must declare RayTmaxKHR");
    assert!(
        has_decoration_on(&isect, tmax_var, DEC_VOLATILE),
        "RayTmaxKHR in IntersectionKHR must be decorated Volatile"
    );

    let ch = compile_and_check(
        dxil,
        "ClosestHitProc",
        "lib65",
        ShaderStage::ClosestHit,
        &no_local,
    );
    assert!(has_entry_model(&ch, EXEC_MODEL_CLOSEST_HIT_KHR));
    assert!(has_builtin(&ch, BUILTIN_OBJECT_TO_WORLD_KHR));
    assert_eq!(count_vars_in_storage_class(&ch, SC_HIT_ATTRIBUTE_KHR), 1);

    let ah = compile_and_check(dxil, "AnyHitProc", "lib65", ShaderStage::AnyHit, &no_local);
    assert!(has_entry_model(&ah, EXEC_MODEL_ANY_HIT_KHR));
    assert!(has_op(&ah, OP_IGNORE_INTERSECTION_KHR));
    assert!(has_op(&ah, OP_TERMINATE_RAY_KHR));
    assert_eq!(count_vars_in_storage_class(&ah, SC_HIT_ATTRIBUTE_KHR), 1);
}

#[test]
fn real_dxc_lib66_bindless_sbt_all_stages() {
    let dxil = include_bytes!("fixtures/entry742/dxr_lib66_bindless_sbt.dxil");
    let entries = inspect_dxil_library_entries(dxil).expect("inspect lib66_bindless_sbt entries");
    let names: Vec<(&str, ShaderStage)> = entries
        .iter()
        .map(|e| (e.export_name.as_str(), e.stage))
        .collect();
    for expected in [
        ("RayGenBindless", ShaderStage::RayGeneration),
        ("ClosestHitSbt", ShaderStage::ClosestHit),
        ("CallableTint", ShaderStage::Callable),
    ] {
        assert!(names.contains(&expected), "entries={names:?}");
    }

    let mut local_cbvs = BTreeMap::new();
    local_cbvs.insert(0u32, 0u32);

    // RayGenBindless: 32-byte SBT local CBV -> ShaderRecordBufferKHR + NonUniform bindless TLAS.
    let rg = compile_and_check(
        dxil,
        "RayGenBindless",
        "lib66",
        ShaderStage::RayGeneration,
        &local_cbvs,
    );
    assert!(has_cap(&rg, CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(has_cap(&rg, CAP_SHADER_NON_UNIFORM));
    assert!(has_extension(&rg, "SPV_EXT_descriptor_indexing"));
    assert!(has_op(&rg, OP_TYPE_RUNTIME_ARRAY));
    assert!(has_decoration(&rg, DEC_NON_UNIFORM));
    assert!(has_binding_decoration(
        &rg,
        SPIRV_BINDING_BINDLESS_ACCEL_ARRAY
    ));
    assert_eq!(
        count_vars_in_storage_class(&rg, SC_SHADER_RECORD_BUFFER_KHR),
        1
    );

    let ch = compile_and_check(
        dxil,
        "ClosestHitSbt",
        "lib66",
        ShaderStage::ClosestHit,
        &local_cbvs,
    );
    assert!(has_op(&ch, OP_EXECUTE_CALLABLE_KHR));
    assert_eq!(
        count_vars_in_storage_class(&ch, SC_SHADER_RECORD_BUFFER_KHR),
        1
    );

    let cb = compile_and_check(
        dxil,
        "CallableTint",
        "lib66",
        ShaderStage::Callable,
        &local_cbvs,
    );
    assert_eq!(
        count_vars_in_storage_class(&cb, SC_SHADER_RECORD_BUFFER_KHR),
        1
    );
}

#[test]
fn real_dxc_lib66_advanced_multi_payload_4x3_twohit() {
    let dxil = include_bytes!("fixtures/entry742/dxr_lib66_advanced.dxil");
    let entries = inspect_dxil_library_entries(dxil).expect("inspect lib66_advanced entries");
    let names: Vec<(&str, ShaderStage)> = entries
        .iter()
        .map(|e| (e.export_name.as_str(), e.stage))
        .collect();
    for expected in [
        ("RayGenMultiPayload", ShaderStage::RayGeneration),
        ("ClosestHit4x3AndShadow", ShaderStage::ClosestHit),
        ("IntersectTwoHit", ShaderStage::Intersection),
    ] {
        assert!(names.contains(&expected), "entries={names:?}");
    }

    let no_local = BTreeMap::new();

    // Two distinct RayPayloadKHR structs (Locations 0 & 1) and two CallableDataKHR structs (Locations 0 & 1).
    let rg = compile_and_check(
        dxil,
        "RayGenMultiPayload",
        "lib66",
        ShaderStage::RayGeneration,
        &no_local,
    );
    assert_eq!(count_op(&rg, OP_TRACE_RAY_KHR), 2);
    assert_eq!(count_op(&rg, OP_EXECUTE_CALLABLE_KHR), 2);
    assert_eq!(count_vars_in_storage_class(&rg, SC_RAY_PAYLOAD_KHR), 2);
    assert_eq!(count_vars_in_storage_class(&rg, SC_CALLABLE_DATA_KHR), 2);
    assert!(has_location_decoration(&rg, 0));
    assert!(has_location_decoration(&rg, 1));

    // ClosestHit with ObjectToWorld4x3 + WorldToObject4x3 + secondary ShadowPayload TraceRay.
    let ch = compile_and_check(
        dxil,
        "ClosestHit4x3AndShadow",
        "lib66",
        ShaderStage::ClosestHit,
        &no_local,
    );
    assert!(has_builtin(&ch, BUILTIN_OBJECT_TO_WORLD_KHR));
    assert!(has_builtin(&ch, BUILTIN_WORLD_TO_OBJECT_KHR));
    assert!(has_op(&ch, OP_TRACE_RAY_KHR));
    assert_eq!(
        count_vars_in_storage_class(&ch, SC_INCOMING_RAY_PAYLOAD_KHR),
        1
    );
    assert_eq!(count_vars_in_storage_class(&ch, SC_RAY_PAYLOAD_KHR), 1);

    // Intersection with two ReportHit calls and early return on first hit (structured CFG).
    let isect = compile_and_check(
        dxil,
        "IntersectTwoHit",
        "lib66",
        ShaderStage::Intersection,
        &no_local,
    );
    assert_eq!(count_op(&isect, OP_REPORT_INTERSECTION_KHR), 2);
    let tmax_var = builtin_var_id(&isect, BUILTIN_RAY_TMAX_KHR)
        .expect("IntersectTwoHit must declare RayTmaxKHR");
    assert!(has_decoration_on(&isect, tmax_var, DEC_VOLATILE));
}
