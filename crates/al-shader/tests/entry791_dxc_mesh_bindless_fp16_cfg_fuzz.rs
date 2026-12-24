use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::{
    extract_dxil_spirv_bindings_and_wg, inspect_dxil_library_entries, lower_dxil_container_to_spirv,
};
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
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_FRAGMENT_SHADING_RATE_KHR: u32 = 4422;

// Execution models
const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_ISOLINES: u32 = 25;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations & builtins
const DEC_BUILTIN: u32 = 11;
const DEC_NON_UNIFORM: u32 = 5300;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;

const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_PRIMITIVE_SHADING_RATE_KHR: u32 = 4432;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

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

fn has_exec_mode_u32(insts: &[(u16, Vec<u32>)], mode: u32, arg0: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(mode)
            && ops.get(2).copied() == Some(arg0)
    })
}

fn has_dec(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn has_builtin(insts: &[(u16, Vec<u32>)], bi: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(DEC_BUILTIN) && ops.get(2) == Some(&bi)
    })
}

fn has_image_type(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
    })
}

fn has_type_float(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(width))
}

fn has_type_int(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_INT && ops.get(1).copied() == Some(width))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry791_val");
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
fn entry791_dxc_amplification_and_mesh_shaders() {
    let spv_as = lower_and_validate(
        "as_6_6_mesh_payload",
        include_bytes!("fixtures/entry791/as_6_6_mesh_payload.dxil"),
        ShaderStage::Amplification,
    );
    let insts_as = decode_spv_insts(&spv_as);
    assert!(
        has_cap(&insts_as, CAP_MESH_SHADING_EXT),
        "AS missing MeshShadingEXT"
    );
    assert!(
        has_entry_model(&insts_as, EXEC_MODEL_TASK_EXT),
        "AS missing TaskEXT"
    );
    assert!(
        has_op(&insts_as, OP_EMIT_MESH_TASKS_EXT),
        "AS missing OpEmitMeshTasksEXT"
    );

    let spv_tri = lower_and_validate(
        "ms_6_6_tri_perprim_vrs",
        include_bytes!("fixtures/entry791/ms_6_6_tri_perprim_vrs.dxil"),
        ShaderStage::Mesh,
    );
    let insts_tri = decode_spv_insts(&spv_tri);
    assert!(
        has_cap(&insts_tri, CAP_MESH_SHADING_EXT),
        "MS tri missing MeshShadingEXT"
    );
    assert!(
        has_entry_model(&insts_tri, EXEC_MODEL_MESH_EXT),
        "MS tri missing MeshEXT"
    );
    assert!(
        has_op(&insts_tri, OP_SET_MESH_OUTPUTS_EXT),
        "MS tri missing OpSetMeshOutputsEXT"
    );
    assert!(
        has_exec_mode(&insts_tri, EXEC_MODE_OUTPUT_TRIANGLES_EXT),
        "MS tri missing OutputTrianglesEXT"
    );
    assert!(
        has_exec_mode(&insts_tri, EXEC_MODE_OUTPUT_PRIMITIVES_EXT),
        "MS tri missing OutputPrimitivesEXT"
    );
    assert!(
        has_dec(&insts_tri, DEC_PER_PRIMITIVE_EXT),
        "MS tri missing PerPrimitiveEXT"
    );
    assert!(
        has_builtin(&insts_tri, BUILTIN_CULL_PRIMITIVE_EXT),
        "MS tri missing CullPrimitiveEXT"
    );
    assert!(
        has_builtin(&insts_tri, BUILTIN_LAYER),
        "MS tri missing Layer builtin"
    );
    assert!(
        has_builtin(&insts_tri, BUILTIN_VIEWPORT_INDEX),
        "MS tri missing ViewportIndex builtin"
    );
    assert!(
        has_cap(&insts_tri, CAP_FRAGMENT_SHADING_RATE_KHR),
        "MS tri missing FragmentShadingRateKHR"
    );
    assert!(
        has_builtin(&insts_tri, BUILTIN_PRIMITIVE_SHADING_RATE_KHR),
        "MS tri missing PrimitiveShadingRateKHR"
    );

    let spv_lines = lower_and_validate(
        "ms_6_6_lines_perprim",
        include_bytes!("fixtures/entry791/ms_6_6_lines_perprim.dxil"),
        ShaderStage::Mesh,
    );
    let insts_lines = decode_spv_insts(&spv_lines);
    assert!(
        has_cap(&insts_lines, CAP_MESH_SHADING_EXT),
        "MS lines missing MeshShadingEXT"
    );
    assert!(
        has_entry_model(&insts_lines, EXEC_MODEL_MESH_EXT),
        "MS lines missing MeshEXT"
    );
    assert!(
        has_op(&insts_lines, OP_SET_MESH_OUTPUTS_EXT),
        "MS lines missing OpSetMeshOutputsEXT"
    );
    assert!(
        has_exec_mode(&insts_lines, EXEC_MODE_OUTPUT_LINES_EXT),
        "MS lines missing OutputLinesEXT"
    );
    assert!(
        has_builtin(&insts_lines, BUILTIN_CULL_PRIMITIVE_EXT),
        "MS lines missing CullPrimitiveEXT"
    );
    assert!(
        has_builtin(&insts_lines, BUILTIN_LAYER),
        "MS lines missing Layer"
    );
    assert!(
        has_builtin(&insts_lines, BUILTIN_VIEWPORT_INDEX),
        "MS lines missing ViewportIndex"
    );
}

#[test]
fn entry791_dxc_bindless_heaps_and_fp16_cfg() {
    let spv_ps_bindless = lower_and_validate(
        "ps_6_6_bindless_heaps",
        include_bytes!("fixtures/entry791/ps_6_6_bindless_heaps.dxil"),
        ShaderStage::Fragment,
    );
    let insts_ps = decode_spv_insts(&spv_ps_bindless);
    assert!(has_entry_model(&insts_ps, EXEC_MODEL_FRAGMENT));
    assert!(
        has_cap(&insts_ps, CAP_SHADER_NON_UNIFORM),
        "PS bindless missing ShaderNonUniform"
    );
    assert!(
        has_cap(&insts_ps, CAP_RUNTIME_DESCRIPTOR_ARRAY),
        "PS bindless missing RuntimeDescriptorArray"
    );
    assert!(
        has_dec(&insts_ps, DEC_NON_UNIFORM),
        "PS bindless missing NonUniform decoration"
    );
    assert!(
        has_image_type(&insts_ps, DIM_2D, 0),
        "PS bindless missing Texture2D"
    );
    assert!(
        has_image_type(&insts_ps, DIM_2D, 1),
        "PS bindless missing Texture2DArray"
    );
    assert!(
        has_image_type(&insts_ps, DIM_CUBE, 0),
        "PS bindless missing TextureCube"
    );

    let spv_cs = lower_and_validate(
        "cs_6_6_bindless_fp16_rw",
        include_bytes!("fixtures/entry791/cs_6_6_bindless_fp16_rw.dxil"),
        ShaderStage::Compute,
    );
    let insts_cs = decode_spv_insts(&spv_cs);
    assert!(has_entry_model(&insts_cs, EXEC_MODEL_GL_COMPUTE));
    assert!(
        has_cap(&insts_cs, CAP_SHADER_NON_UNIFORM),
        "CS bindless missing ShaderNonUniform"
    );
    assert!(
        has_cap(&insts_cs, CAP_FLOAT16),
        "CS fp16 missing Float16 capability"
    );
    assert!(
        has_cap(&insts_cs, CAP_INT16),
        "CS fp16 missing Int16 capability"
    );
    assert!(
        has_type_float(&insts_cs, 16),
        "CS fp16 missing OpTypeFloat 16"
    );
    assert!(has_type_int(&insts_cs, 16), "CS fp16 missing OpTypeInt 16");
    assert!(
        has_image_type(&insts_cs, DIM_2D, 0),
        "CS bindless missing Texture2D"
    );
    assert!(
        has_image_type(&insts_cs, DIM_2D, 1),
        "CS bindless missing Texture2DArray"
    );
    assert!(
        has_image_type(&insts_cs, DIM_CUBE, 0),
        "CS bindless missing TextureCube"
    );

    let spv_ps_cfg = lower_and_validate(
        "ps_6_6_fp16_cfg_discard",
        include_bytes!("fixtures/entry791/ps_6_6_fp16_cfg_discard.dxil"),
        ShaderStage::Fragment,
    );
    let insts_cfg = decode_spv_insts(&spv_ps_cfg);
    assert!(has_entry_model(&insts_cfg, EXEC_MODEL_FRAGMENT));
    assert!(
        has_cap(&insts_cfg, CAP_FLOAT16),
        "PS fp16 cfg missing Float16"
    );
    assert!(has_cap(&insts_cfg, CAP_INT16), "PS fp16 cfg missing Int16");
    assert!(
        has_type_float(&insts_cfg, 16),
        "PS fp16 cfg missing OpTypeFloat 16"
    );
    assert!(
        has_type_int(&insts_cfg, 16),
        "PS fp16 cfg missing OpTypeInt 16"
    );
    assert!(
        has_op(&insts_cfg, OP_KILL) || has_op(&insts_cfg, OP_DEMOTE_TO_HELPER_INVOCATION),
        "PS fp16 cfg missing discard (OpKill or OpDemoteToHelperInvocation)"
    );
    assert!(
        has_op(&insts_cfg, OP_SWITCH) || count_op(&insts_cfg, 250) >= 4,
        "PS fp16 cfg missing structured switch/branching"
    );
}

#[test]
fn entry791_dxc_i64_f64_and_atomic64() {
    let spv = lower_and_validate(
        "cs_6_6_i64_f64_atomic64",
        include_bytes!("fixtures/entry791/cs_6_6_i64_f64_atomic64.dxil"),
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_cap(&insts, CAP_INT64), "missing Int64 capability");
    assert!(has_cap(&insts, CAP_FLOAT64), "missing Float64 capability");
    assert!(
        has_cap(&insts, CAP_INT64_ATOMICS),
        "missing Int64Atomics capability"
    );
    assert!(has_type_int(&insts, 64), "missing OpTypeInt 64");
    assert!(has_type_float(&insts, 64), "missing OpTypeFloat 64");
    assert!(
        count_op(&insts, OP_ATOMIC_I_ADD) >= 3,
        "expected >=3 64-bit AtomicIAdd"
    );
    assert!(
        count_op(&insts, OP_ATOMIC_U_MIN) >= 3,
        "expected >=3 64-bit AtomicUMin"
    );
    assert!(
        count_op(&insts, OP_ATOMIC_U_MAX) >= 3,
        "expected >=3 64-bit AtomicUMax"
    );
    assert!(
        count_op(&insts, OP_ATOMIC_AND) >= 3,
        "expected >=3 64-bit AtomicAnd"
    );
    assert!(
        count_op(&insts, OP_ATOMIC_OR) >= 3,
        "expected >=3 64-bit AtomicOr"
    );
    assert!(
        count_op(&insts, OP_ATOMIC_XOR) >= 3,
        "expected >=3 64-bit AtomicXor"
    );
    assert!(
        count_op(&insts, OP_ATOMIC_EXCHANGE) >= 3,
        "expected >=3 64-bit AtomicExchange"
    );
    assert!(
        count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE) >= 3,
        "expected >=3 64-bit AtomicCompareExchange"
    );
}

#[test]
fn entry791_dxc_gs_instanced_and_isoline_tess() {
    let spv_gs = lower_and_validate(
        "gs_6_6_instanced_restart",
        include_bytes!("fixtures/entry791/gs_6_6_instanced_restart.dxil"),
        ShaderStage::Geometry,
    );
    let insts_gs = decode_spv_insts(&spv_gs);
    assert!(
        has_cap(&insts_gs, CAP_GEOMETRY),
        "GS missing Geometry capability"
    );
    assert!(
        has_entry_model(&insts_gs, EXEC_MODEL_GEOMETRY),
        "GS missing Geometry entry model"
    );
    assert!(
        has_exec_mode_u32(&insts_gs, EXEC_MODE_INVOCATIONS, 4),
        "GS missing Invocations 4"
    );
    assert!(
        has_exec_mode(&insts_gs, EXEC_MODE_OUTPUT_TRIANGLE_STRIP),
        "GS missing OutputTriangleStrip"
    );
    assert!(
        has_exec_mode_u32(&insts_gs, EXEC_MODE_OUTPUT_VERTICES, 6),
        "GS missing OutputVertices 6"
    );
    assert!(
        has_builtin(&insts_gs, BUILTIN_INVOCATION_ID),
        "GS missing InvocationId"
    );
    assert!(has_builtin(&insts_gs, BUILTIN_LAYER), "GS missing Layer");
    assert!(
        has_builtin(&insts_gs, BUILTIN_VIEWPORT_INDEX),
        "GS missing ViewportIndex"
    );
    assert!(
        count_op(&insts_gs, OP_EMIT_VERTEX) >= 6,
        "GS expected >=6 EmitVertex"
    );
    assert!(
        count_op(&insts_gs, OP_END_PRIMITIVE) >= 2,
        "GS expected >=2 EndPrimitive"
    );

    let spv_hs = lower_and_validate(
        "hs_6_6_isoline_tess",
        include_bytes!("fixtures/entry791/hs_6_6_isoline_tess.dxil"),
        ShaderStage::Hull,
    );
    let insts_hs = decode_spv_insts(&spv_hs);
    assert!(
        has_cap(&insts_hs, CAP_TESSELLATION),
        "HS missing Tessellation capability"
    );
    assert!(
        has_entry_model(&insts_hs, EXEC_MODEL_TESSELLATION_CONTROL),
        "HS missing TessellationControl"
    );
    assert!(
        has_exec_mode_u32(&insts_hs, EXEC_MODE_OUTPUT_VERTICES, 4),
        "HS missing OutputVertices 4"
    );
    assert!(
        has_builtin(&insts_hs, BUILTIN_TESS_LEVEL_OUTER),
        "HS missing TessLevelOuter"
    );

    let spv_ds = lower_and_validate(
        "ds_6_6_isoline_tess",
        include_bytes!("fixtures/entry791/ds_6_6_isoline_tess.dxil"),
        ShaderStage::Domain,
    );
    let insts_ds = decode_spv_insts(&spv_ds);
    assert!(
        has_cap(&insts_ds, CAP_TESSELLATION),
        "DS missing Tessellation capability"
    );
    assert!(
        has_entry_model(&insts_ds, EXEC_MODEL_TESSELLATION_EVALUATION),
        "DS missing TessellationEvaluation"
    );
    assert!(
        has_exec_mode(&insts_ds, EXEC_MODE_ISOLINES),
        "DS missing Isolines execution mode"
    );
    assert!(
        has_builtin(&insts_ds, BUILTIN_TESS_COORD),
        "DS missing TessCoord builtin"
    );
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
        self.next_u64() as u32
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

/// Locate the (bitcode_start, bitcode_end) byte range of the DXIL chunk payload
/// inside a real DXBC container, skipping the 24-byte DxilProgramHeader.
fn find_dxil_bitcode_range(container: &[u8]) -> Option<(usize, usize)> {
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return None;
    }
    let chunk_count = u32::from_le_bytes(container[28..32].try_into().ok()?) as usize;
    for i in 0..chunk_count {
        let off_pos = 32 + i * 4;
        if off_pos + 4 > container.len() {
            break;
        }
        let chunk_off =
            u32::from_le_bytes(container[off_pos..off_pos + 4].try_into().ok()?) as usize;
        if chunk_off + 8 > container.len() {
            continue;
        }
        let fourcc = &container[chunk_off..chunk_off + 4];
        let chunk_len =
            u32::from_le_bytes(container[chunk_off + 4..chunk_off + 8].try_into().ok()?) as usize;
        if fourcc == b"DXIL" || fourcc == b"ILDB" {
            let payload_start = chunk_off + 8;
            let payload_end = (payload_start + chunk_len).min(container.len());
            if payload_start + 24 < payload_end {
                return Some((payload_start + 24, payload_end));
            }
        }
    }
    None
}

/// Rebuild a minimal valid DXBC container wrapping a mutated DXIL chunk payload
/// so mutations penetrate past DXBC framing directly into the DXIL bitcode reader,
/// metadata/type-table parser, and function-body decoder.
fn wrap_dxil_payload_in_dxbc(dxil_payload: &[u8]) -> Vec<u8> {
    let chunk_off: u32 = 36;
    let total_size = 36 + 8 + dxil_payload.len();
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]); // hash
    out.extend_from_slice(&1u32.to_le_bytes()); // version
    out.extend_from_slice(&(total_size as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // chunk count = 1
    out.extend_from_slice(&chunk_off.to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&(dxil_payload.len() as u32).to_le_bytes());
    out.extend_from_slice(dxil_payload);
    out
}

#[test]
fn entry791_fuzz_1000_dxil_bitcode_decoder() {
    let corpus: [&[u8]; 10] = [
        include_bytes!("fixtures/entry791/as_6_6_mesh_payload.dxil"),
        include_bytes!("fixtures/entry791/ms_6_6_tri_perprim_vrs.dxil"),
        include_bytes!("fixtures/entry791/ms_6_6_lines_perprim.dxil"),
        include_bytes!("fixtures/entry791/ps_6_6_bindless_heaps.dxil"),
        include_bytes!("fixtures/entry791/cs_6_6_bindless_fp16_rw.dxil"),
        include_bytes!("fixtures/entry791/ps_6_6_fp16_cfg_discard.dxil"),
        include_bytes!("fixtures/entry791/cs_6_6_i64_f64_atomic64.dxil"),
        include_bytes!("fixtures/entry791/gs_6_6_instanced_restart.dxil"),
        include_bytes!("fixtures/entry791/hs_6_6_isoline_tess.dxil"),
        include_bytes!("fixtures/entry791/ds_6_6_isoline_tess.dxil"),
    ];

    let mut rng = XorShift64::new(0xE791_D411_B17C_0DE5);
    let mut dxbc_ok = 0usize;
    let mut lower_ok = 0usize;
    let mut lower_err = 0usize;
    let mut bindings_ok = 0usize;

    for case in 0..1000usize {
        let base = corpus[rng.next_usize(corpus.len())];
        let mutated: Vec<u8> = match case % 5 {
            0 | 1 => {
                // Targeted bitcode mutations inside the DXIL chunk (after DxilProgramHeader)
                // targeting LLVM bitstream blocks, abbrevs, type table, metadata, and function body.
                let mut buf = base.to_vec();
                if let Some((bc_start, bc_end)) = find_dxil_bitcode_range(&buf) {
                    let bc_len = bc_end - bc_start;
                    let n_muts = 1 + rng.next_usize(12);
                    for _ in 0..n_muts {
                        match rng.next_usize(7) {
                            0 => {
                                // Single-bit flip in bitcode stream
                                let pos = bc_start + rng.next_usize(bc_len);
                                buf[pos] ^= 1u8 << rng.next_usize(8);
                            }
                            1 => {
                                // Corrupt a 32-bit word (block length, VBR6, or record operand)
                                if bc_len >= 8 {
                                    let pos = bc_start + 4 + rng.next_usize(bc_len - 4);
                                    let val = match rng.next_usize(5) {
                                        0 => 0u32,
                                        1 => u32::MAX,
                                        2 => 0xFFFF_FFF0,
                                        3 => 0x0000_0001,
                                        _ => rng.next_u32(),
                                    };
                                    let end = (pos + 4).min(bc_end);
                                    let bytes = val.to_le_bytes();
                                    let copy_len = end - pos;
                                    buf[pos..end].copy_from_slice(&bytes[..copy_len]);
                                }
                            }
                            2 => {
                                // Overwrite a short slice in the first third (TYPE_BLOCK / CONSTANTS)
                                let region = (bc_len / 3).max(1);
                                let pos = bc_start + rng.next_usize(region);
                                let span = (1 + rng.next_usize(16)).min(bc_end - pos);
                                for b in &mut buf[pos..pos + span] {
                                    *b = (rng.next_u32() & 0xFF) as u8;
                                }
                            }
                            3 => {
                                // Overwrite a short slice in the middle (FUNCTION_BLOCK)
                                let mid = bc_start + bc_len / 3;
                                let region = (bc_len / 3).max(1);
                                let pos = mid + rng.next_usize(region);
                                let span = (1 + rng.next_usize(16)).min(bc_end - pos);
                                for b in &mut buf[pos..pos + span] {
                                    *b = (rng.next_u32() & 0xFF) as u8;
                                }
                            }
                            4 => {
                                // Overwrite a short slice in the tail (METADATA_BLOCK / STRINGS)
                                let tail = bc_start + (bc_len * 2) / 3;
                                let region = (bc_end - tail).max(1);
                                let pos = tail + rng.next_usize(region);
                                let span = (1 + rng.next_usize(16)).min(bc_end - pos);
                                for b in &mut buf[pos..pos + span] {
                                    *b = (rng.next_u32() & 0xFF) as u8;
                                }
                            }
                            5 => {
                                // Zero out a chunk of bitcode (triggers END_BLOCK / nested subblock edge cases)
                                let pos = bc_start + rng.next_usize(bc_len);
                                let span = (1 + rng.next_usize(32)).min(bc_end - pos);
                                for b in &mut buf[pos..pos + span] {
                                    *b = 0;
                                }
                            }
                            _ => {
                                // Fill with 0xFF (triggers max VBR6 continuation loops)
                                let pos = bc_start + rng.next_usize(bc_len);
                                let span = (1 + rng.next_usize(24)).min(bc_end - pos);
                                for b in &mut buf[pos..pos + span] {
                                    *b = 0xFF;
                                }
                            }
                        }
                    }
                }
                buf
            }
            2 => {
                // Truncated DXIL bitcode wrapped in a valid DXBC container
                if let Some((bc_start, bc_end)) = find_dxil_bitcode_range(base) {
                    let hdr_start = bc_start - 24;
                    let keep_bc = (rng.next_usize((bc_end - bc_start).max(4))) & !3;
                    let keep = 24 + keep_bc;
                    let mut payload = base[hdr_start..hdr_start + keep].to_vec();
                    let size_words = (payload.len() / 4) as u32;
                    let bc_size = keep_bc as u32;
                    payload[4..8].copy_from_slice(&size_words.to_le_bytes());
                    payload[20..24].copy_from_slice(&bc_size.to_le_bytes());
                    wrap_dxil_payload_in_dxbc(&payload)
                } else {
                    base.to_vec()
                }
            }
            3 => {
                // Synthetic valid-header DXIL container with hostile bitstream (deep subblocks, VBR floods)
                if let Some((bc_start, _)) = find_dxil_bitcode_range(base) {
                    let hdr_start = bc_start - 24;
                    let mut payload = base[hdr_start..bc_start].to_vec();
                    // LLVM IR magic "BC\xC0\xDE"
                    payload.extend_from_slice(&[0x42, 0x43, 0xC0, 0xDE]);
                    let body_len = rng.next_usize(512);
                    match rng.next_usize(3) {
                        0 => {
                            // Repeating ENTER_SUBBLOCK pattern (0b01)
                            payload.resize(payload.len() + body_len, 0x55);
                        }
                        1 => {
                            // VBR continuation flood
                            payload.resize(payload.len() + body_len, 0xFE);
                        }
                        _ => {
                            for _ in 0..body_len {
                                payload.push((rng.next_u32() & 0xFF) as u8);
                            }
                        }
                    }
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }
                    let size_words = (payload.len() / 4) as u32;
                    let bc_size = (payload.len() - 24) as u32;
                    payload[4..8].copy_from_slice(&size_words.to_le_bytes());
                    payload[20..24].copy_from_slice(&bc_size.to_le_bytes());
                    wrap_dxil_payload_in_dxbc(&payload)
                } else {
                    base.to_vec()
                }
            }
            _ => {
                // DxilProgramHeader corruption (bad BitcodeOffset / BitcodeSize / stage / magic)
                let mut buf = base.to_vec();
                if let Some((bc_start, _)) = find_dxil_bitcode_range(&buf) {
                    let hdr_start = bc_start - 24;
                    let field = rng.next_usize(6) * 4;
                    let val = match rng.next_usize(5) {
                        0 => 0u32,
                        1 => u32::MAX,
                        2 => 0x7FFF_FFFF,
                        3 => 16,
                        _ => rng.next_u32(),
                    };
                    buf[hdr_start + field..hdr_start + field + 4]
                        .copy_from_slice(&val.to_le_bytes());
                }
                buf
            }
        };

        // Exercise DXBC parser + full DXIL lowering + direct DXIL container lowering + bindings + library inspection
        if let Ok(parsed) = parse_dxbc_container(&mutated) {
            dxbc_ok += 1;
            match lower_dxbc_to_spirv(&parsed, "fuzz", WaveTarget::Wave32, None) {
                Ok(lowered) => {
                    lower_ok += 1;
                    let _ = validate_spirv(&lowered.spirv.words);
                }
                Err(_) => {
                    lower_err += 1;
                }
            }
            if let Ok(lowered) =
                lower_dxil_container_to_spirv(&parsed, "fuzz", WaveTarget::Wave32, None)
            {
                let _ = validate_spirv(&lowered.spirv.words);
            }
            if extract_dxil_spirv_bindings_and_wg(&parsed).is_ok() {
                bindings_ok += 1;
            }
        }
        let _ = inspect_dxil_library_entries(&mutated);
    }

    eprintln!(
        "entry791 DXIL bitcode decoder fuzz: 1000 cases complete (dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, lower_err={lower_err}, bindings_ok={bindings_ok})"
    );
    assert!(
        dxbc_ok >= 800,
        "expected >=800 mutated containers to pass DXBC framing and penetrate DXIL decoder (got {dxbc_ok})"
    );
    assert!(
        lower_err > 0,
        "expected corrupted DXIL bitcode cases to cleanly return Err"
    );
}
