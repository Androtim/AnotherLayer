//! Entry #892 integration tests:
//! 1. 12 new real Microsoft DXC SM6.6 shader fixtures (`tests/fixtures/entry892/*.dxil`):
//!    - Multi-View stereo rendering (`SV_ViewID` across `vs_6_6`, `ps_6_6`, `ms_6_6`):
//!      `vs_6_6_multiview_stereo_transform.dxil`,
//!      `ps_6_6_multiview_stereo_reproject.dxil`,
//!      `ms_6_6_multiview_stereo_meshlet.dxil`.
//!    - Rasterizer Ordered Views (`ps_6_6`):
//!      `ps_6_6_rov_oit_tex2d_blend.dxil` (`RasterizerOrderedTexture2D<float4>`),
//!      `ps_6_6_rov_histogram_bab.dxil` (`RasterizerOrderedByteAddressBuffer`),
//!      `ps_6_6_rov_oit_structbuf_composite.dxil` (`RasterizerOrderedStructuredBuffer` +
//!      `RasterizerOrderedTexture2D<float4>`).
//!    - Mesh + Amplification (`as_6_6`, `ms_6_6`, `ps_6_6`) with packed 16/32-bit payload struct,
//!      per-primitive `SV_PrimitiveID`, and `nointerpolation` flat attributes:
//!      `as_6_6_packed_payload_cull_dispatch.dxil`,
//!      `ms_6_6_packed_payload_primid_flat.dxil`,
//!      `ps_6_6_mesh_primid_flat_shading.dxil`.
//!    - Mixed 16/32/64-bit (`-enable-16bit-types`) wave reductions (`WaveActiveSum`,
//!      `WavePrefixProduct`, `WaveActiveMin`/`Max` on `float16_t`, `uint16_t`, `uint64_t`, plus
//!      `double` `f64` math) and `CheckAccessFullyMapped` sparse feedback on `Texture2D` /
//!      `TextureCube`:
//!      `cs_6_6_wave_mixed_f16_u16_u64_f64.dxil`,
//!      `ps_6_6_wave_mixed_f16_u16_u64_f64.dxil`,
//!      `ps_6_6_sparse_feedback_tex2d_texcube.dxil`.
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt), and RDNA2/RDNA4 structural audit.
//! 3. Fast deterministic 1,000-case fuzzer executed on a tight 1 MiB thread stack (`< 4s`).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use std::thread;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, parse_psv0_payload};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::ir::{
    IrBlock, IrInst, IrOp, IrTerminator, IrType, ShaderModule, ShaderStage, StageTag, ValueId,
};
use al_shader::passes::{lower_wave64_to_wave32, structurize_cfg, WaveTarget};
use al_shader::spirv::{emit_spirv, validate_spirv};
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_BEGIN_INVOCATION_INTERLOCK_EXT: u16 = 5364;
const OP_END_INVOCATION_INTERLOCK_EXT: u16 = 5365;

// SPIR-V capabilities
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_MULTI_VIEW: u32 = 4439;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT: u32 = 5378;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT: u32 = 5366;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_VIEW_INDEX: u32 = 4440;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const ALL_FIXTURES: &[&str] = &[
    "vs_6_6_multiview_stereo_transform.dxil",
    "ps_6_6_multiview_stereo_reproject.dxil",
    "ms_6_6_multiview_stereo_meshlet.dxil",
    "ps_6_6_rov_oit_tex2d_blend.dxil",
    "ps_6_6_rov_histogram_bab.dxil",
    "ps_6_6_rov_oit_structbuf_composite.dxil",
    "as_6_6_packed_payload_cull_dispatch.dxil",
    "ms_6_6_packed_payload_primid_flat.dxil",
    "ps_6_6_mesh_primid_flat_shading.dxil",
    "cs_6_6_wave_mixed_f16_u16_u64_f64.dxil",
    "ps_6_6_wave_mixed_f16_u16_u64_f64.dxil",
    "ps_6_6_sparse_feedback_tex2d_texcube.dxil",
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

fn op_first_index(insts: &[(u16, Vec<u32>)], target: u16) -> Option<usize> {
    insts.iter().position(|(op, _)| *op == target)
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
        "al_entry892_{}_{}.spv",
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
        .join("entry892")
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
fn entry892_multiview_stereo_vs_ps_ms() {
    let (vs_pre, vs_opt) =
        lower_and_audit("vs_6_6_multiview_stereo_transform.dxil", WaveTarget::Wave64);
    let (ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_multiview_stereo_reproject.dxil", WaveTarget::Wave64);
    let (ms_pre, ms_opt) =
        lower_and_audit("ms_6_6_multiview_stereo_meshlet.dxil", WaveTarget::Wave64);
    let (_ms_w32_pre, _ms_w32_opt) =
        lower_and_audit("ms_6_6_multiview_stereo_meshlet.dxil", WaveTarget::Wave32);

    for (tag, words, expected_model) in [
        ("vs_pre", &vs_pre, EXEC_MODEL_VERTEX),
        ("vs_opt", &vs_opt, EXEC_MODEL_VERTEX),
        ("ps_pre", &ps_pre, EXEC_MODEL_FRAGMENT),
        ("ps_opt", &ps_opt, EXEC_MODEL_FRAGMENT),
        ("ms_pre", &ms_pre, EXEC_MODEL_MESH_EXT),
        ("ms_opt", &ms_opt, EXEC_MODEL_MESH_EXT),
    ] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, expected_model),
            "{tag}: expected execution model {expected_model}"
        );
        assert!(
            has_cap(&insts, CAP_MULTI_VIEW),
            "{tag}: expected Capability::MultiView"
        );
        assert!(
            has_builtin(&insts, BUILTIN_VIEW_INDEX),
            "{tag}: expected BuiltIn::ViewIndex for SV_ViewID"
        );
    }

    let ms_insts = decode_spv_insts(&ms_opt);
    assert!(
        has_cap(&ms_insts, CAP_MESH_SHADING_EXT),
        "ms_opt: expected MeshShadingEXT"
    );
    assert!(
        has_op(&ms_insts, OP_SET_MESH_OUTPUTS_EXT),
        "ms_opt: expected OpSetMeshOutputsEXT"
    );
    assert!(
        has_decoration(&ms_insts, DEC_PER_PRIMITIVE_EXT),
        "ms_opt: expected PerPrimitiveEXT decoration on per-primitive eyeId"
    );
}

#[test]
fn entry892_rov_tex2d_bab_structbuf() {
    let (tex_pre, tex_opt) = lower_and_audit("ps_6_6_rov_oit_tex2d_blend.dxil", WaveTarget::Wave64);
    let (bab_pre, bab_opt) = lower_and_audit("ps_6_6_rov_histogram_bab.dxil", WaveTarget::Wave64);
    let (sb_pre, sb_opt) = lower_and_audit(
        "ps_6_6_rov_oit_structbuf_composite.dxil",
        WaveTarget::Wave64,
    );
    let (_sb_w32_pre, _sb_w32_opt) = lower_and_audit(
        "ps_6_6_rov_oit_structbuf_composite.dxil",
        WaveTarget::Wave32,
    );

    for (tag, words, expect_image_rw) in [
        ("rov_tex_pre", &tex_pre, true),
        ("rov_tex_opt", &tex_opt, true),
        ("rov_bab_pre", &bab_pre, false),
        ("rov_bab_opt", &bab_opt, false),
        ("rov_sb_pre", &sb_pre, true),
        ("rov_sb_opt", &sb_opt, true),
    ] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_FRAGMENT),
            "{tag}: expected Fragment execution model"
        );
        assert!(
            has_cap(&insts, CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT),
            "{tag}: expected FragmentShaderPixelInterlockEXT capability for ROV"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT),
            "{tag}: expected PixelInterlockOrderedEXT execution mode"
        );
        let begin_idx = op_first_index(&insts, OP_BEGIN_INVOCATION_INTERLOCK_EXT)
            .unwrap_or_else(|| panic!("{tag}: expected OpBeginInvocationInterlockEXT"));
        let end_idx = op_first_index(&insts, OP_END_INVOCATION_INTERLOCK_EXT)
            .unwrap_or_else(|| panic!("{tag}: expected OpEndInvocationInterlockEXT"));
        assert!(
            begin_idx < end_idx,
            "{tag}: OpBeginInvocationInterlockEXT ({begin_idx}) must precede OpEndInvocationInterlockEXT ({end_idx})"
        );
        if expect_image_rw {
            assert!(
                has_op(&insts, OP_IMAGE_READ) && has_op(&insts, OP_IMAGE_WRITE),
                "{tag}: expected OpImageRead + OpImageWrite for RasterizerOrderedTexture2D"
            );
        }
    }
}

#[test]
fn entry892_mesh_amplification_packed_payload_primid_flat() {
    let (as_pre, as_opt) = lower_and_audit(
        "as_6_6_packed_payload_cull_dispatch.dxil",
        WaveTarget::Wave64,
    );
    let (_as_w32_pre, _as_w32_opt) = lower_and_audit(
        "as_6_6_packed_payload_cull_dispatch.dxil",
        WaveTarget::Wave32,
    );
    let (ms_pre, ms_opt) =
        lower_and_audit("ms_6_6_packed_payload_primid_flat.dxil", WaveTarget::Wave64);
    let (ps_pre, ps_opt) =
        lower_and_audit("ps_6_6_mesh_primid_flat_shading.dxil", WaveTarget::Wave64);

    for (tag, words) in [("as_pre", &as_pre), ("as_opt", &as_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_TASK_EXT),
            "{tag}: TaskEXT"
        );
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_op(&insts, OP_EMIT_MESH_TASKS_EXT),
            "{tag}: OpEmitMeshTasksEXT"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT),
            "{tag}: expected TaskPayloadWorkgroupEXT payload variable"
        );
    }

    for (tag, words) in [("ms_pre", &ms_pre), ("ms_opt", &ms_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_MESH_EXT),
            "{tag}: MeshEXT"
        );
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_op(&insts, OP_SET_MESH_OUTPUTS_EXT),
            "{tag}: OpSetMeshOutputsEXT"
        );
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT),
            "{tag}: expected TaskPayloadWorkgroupEXT payload input variable"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_ID),
            "{tag}: expected BuiltIn::PrimitiveId"
        );
        assert!(
            has_decoration(&insts, DEC_PER_PRIMITIVE_EXT),
            "{tag}: expected PerPrimitiveEXT decoration on primitive outputs"
        );
    }

    for (tag, words) in [("ps_pre", &ps_pre), ("ps_opt", &ps_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_FRAGMENT),
            "{tag}: Fragment"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_ID),
            "{tag}: expected BuiltIn::PrimitiveId"
        );
        assert!(
            has_decoration(&insts, DEC_FLAT),
            "{tag}: expected Decoration::Flat for nointerpolation attributes"
        );
    }
}

#[test]
fn entry892_mixed16_32_64_wave_and_sparse_feedback_plus_rdna_cache() {
    let (cs_pre, cs_opt) =
        lower_and_audit("cs_6_6_wave_mixed_f16_u16_u64_f64.dxil", WaveTarget::Wave64);
    let (_cs_w32_pre, _cs_w32_opt) =
        lower_and_audit("cs_6_6_wave_mixed_f16_u16_u64_f64.dxil", WaveTarget::Wave32);
    let (ps_wave_pre, ps_wave_opt) =
        lower_and_audit("ps_6_6_wave_mixed_f16_u16_u64_f64.dxil", WaveTarget::Wave64);
    let (sp_pre, sp_opt) = lower_and_audit(
        "ps_6_6_sparse_feedback_tex2d_texcube.dxil",
        WaveTarget::Wave64,
    );

    for (tag, words, model) in [
        ("cs_wave_pre", &cs_pre, EXEC_MODEL_GL_COMPUTE),
        ("cs_wave_opt", &cs_opt, EXEC_MODEL_GL_COMPUTE),
        ("ps_wave_pre", &ps_wave_pre, EXEC_MODEL_FRAGMENT),
        ("ps_wave_opt", &ps_wave_opt, EXEC_MODEL_FRAGMENT),
    ] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, model), "{tag}: exec model");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: GroupNonUniformArithmetic"
        );
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(has_cap(&insts, CAP_FLOAT64), "{tag}: Float64");
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_ADD),
            "{tag}: OpGroupNonUniformFAdd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD),
            "{tag}: OpGroupNonUniformIAdd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MUL),
            "{tag}: OpGroupNonUniformFMul"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_MUL),
            "{tag}: OpGroupNonUniformIMul"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MIN),
            "{tag}: OpGroupNonUniformFMin"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_U_MAX),
            "{tag}: OpGroupNonUniformUMax"
        );
    }

    let cs_insts = decode_spv_insts(&cs_opt);
    assert!(
        has_op(&cs_insts, OP_GROUP_NON_UNIFORM_F_MAX),
        "cs_opt: OpGroupNonUniformFMax"
    );
    assert!(
        has_op(&cs_insts, OP_GROUP_NON_UNIFORM_U_MIN),
        "cs_opt: OpGroupNonUniformUMin"
    );

    for (tag, words) in [("sparse_pre", &sp_pre), ("sparse_opt", &sp_opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_entry_model(&insts, EXEC_MODEL_FRAGMENT),
            "{tag}: Fragment"
        );
        assert!(
            has_cap(&insts, CAP_SPARSE_RESIDENCY),
            "{tag}: SparseResidency capability"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD),
            "{tag}: OpImageSparseSampleImplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD),
            "{tag}: OpImageSparseSampleExplicitLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_FETCH),
            "{tag}: OpImageSparseFetch"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{tag}: OpImageSparseTexelsResident"
        );
    }

    // LocalShaderCache Wave32 vs Wave64 key separation
    let cs_bytes = load_fixture("cs_6_6_wave_mixed_f16_u16_u64_f64.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry892_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_wave_mixed_f16_u16_u64_f64.dxil",
        source_bytes: &cs_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry892-audit",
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
        .load_or_compile_bytes("wave_mixed_w64", &key64, None, || {
            let report = validate_spirv(&cs_opt)?;
            Ok((cs_opt.len(), cs_opt.clone(), report))
        })
        .expect("cache miss64");
    assert!(!miss64.cache_hit);
    let hit64 = cache
        .load_or_compile_bytes("wave_mixed_w64", &key64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit64");
    assert!(hit64.cache_hit);
    assert_eq!(hit64.spirv_words, cs_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry892_rdna2_rdna4_wave_audit",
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
fn entry892_fuzz_1000_dxil_spv_opt_validator_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry892_fuzz_1mib".to_owned())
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
            assert_eq!(dxil_corpus.len(), 12);
            assert_eq!(spv_corpus.len(), 12);

            let mut state: u64 = 0x8920_CAFE_BABE_1337;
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
                    let _ = extract_dxil_spirv_bindings_and_wg(&container);
                    let wave = if case_idx % 2 == 0 {
                        WaveTarget::Wave64
                    } else {
                        WaveTarget::Wave32
                    };
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz892", wave, None) {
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

            assert!(
                dxbc_ok > 0,
                "expected at least some mutated DXBC containers to parse"
            );
            println!(
                "entry892_fuzz_1000_1mib: dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB fuzzer thread");
    handle.join().expect("1 MiB fuzzer thread must not panic");
}
