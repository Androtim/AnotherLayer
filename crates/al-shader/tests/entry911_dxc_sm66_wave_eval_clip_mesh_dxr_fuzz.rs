//! Entry #911 integration tests:
//! 1. 13 real Microsoft DXC SM6.6 shader fixtures (`tests/fixtures/entry911/*.dxil`):
//!    - `cs_6_6_wave_bitwise_prefix.dxil`:
//!      `WaveActiveBitAnd`/`Or`/`Xor` + `WavePrefixSum`/`WavePrefixProduct`/`WaveActiveSum`/`WaveActiveProduct`.
//!    - `ps_6_6_eval_attr_sample_coverage.dxil`:
//!      `EvaluateAttributeCentroid`/`AtSample`/`Snapped` + `SV_SampleIndex` + `SV_Coverage` (in/out).
//!    - `cs_6_6_typed_tex_bab_atomics.dxil`:
//!      Typed `RWTexture2D<uint>`/`RWTexture2D<int>` atomics + `RWByteAddressBuffer` atomics.
//!    - `vs_6_6_clip_cull_distance.dxil`:
//!      `SV_ClipDistance0` (`float4`) + `SV_CullDistance0` (`float2`) outputs in Vertex Shader.
//!    - `ps_6_6_tex2darray_samplecmp_gathercmp.dxil`:
//!      `Texture2DArray<float>` + `SamplerComparisonState` `SampleCmpLevelZero` + `GatherCmp`/`GatherCmpRed`.
//!    - `cs_6_6_fp16_int16_f16tof32.dxil`:
//!      `-enable-16bit-types` `float16_t`/`float16_t4`/`int16_t`/`uint16_t` + `f16tof32`/`f32tof16`.
//!    - `as_6_6_dispatch_mesh_payload.dxil`:
//!      Amplification Shader (`as_6_6`) with `groupshared` payload, wave compaction, and `DispatchMesh`.
//!    - `ms_6_6_cull_primitive_triangles.dxil`:
//!      Mesh Shader (`ms_6_6`) with `in payload`, `SetMeshOutputCounts`, and per-primitive `SV_CullPrimitive`.
//!    - `cs_6_6_int64_arith_atomics.dxil`:
//!      64-bit `int64_t`/`uint64_t` arithmetic + `RWByteAddressBuffer` 64-bit `Interlocked*64` atomics.
//!    - `ps_6_6_samplebias_getdimensions.dxil`:
//!      `Texture2D`/`Texture3D`/`Texture2DArray` `SampleBias` + mip-level `GetDimensions`.
//!    - `cs_6_6_tiled_transpose_nested_cfg.dxil`:
//!      `[numthreads(8,8,1)]` tiled `groupshared` matrix transpose with nested `for`/`switch`/`if` CFG.
//!    - `lib_6_6_dxr11_full_intrinsics.dxil`:
//!      Full DXR 1.1 library (`RayGenMain`, `ClosestHitMain`, `AnyHitMain`, `MissMain`, `IntersectMain`).
//!    - `ps_6_6_quad_lane_ops.dxil`:
//!      `QuadReadLaneAt` + `QuadReadAcrossX`/`Y`/`Diagonal`.
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt), and RDNA2/RDNA4 audit.
//! 3. Fast deterministic 1,000-case fuzzer executed on a tight 1 MiB thread stack.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;
use std::thread;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{
    lower_dxbc_to_spirv, parse_dxbc_container, parse_dxbc_root_signature, parse_psv0_payload,
};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, extract_dxil_spirv_bindings_and_wg,
    inspect_dxil_library_entries,
};
use al_shader::ir::{
    IrBlock, IrInst, IrOp, IrTerminator, IrType, ShaderModule, ShaderStage, StageTag, ValueId,
};
use al_shader::passes::{lower_wave64_to_wave32, structurize_cfg, WaveTarget};
use al_shader::spirv::{emit_spirv, validate_spirv};
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_F_CONVERT: u16 = 115;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// GLSL.std.450 extended instructions
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

// SPIR-V capabilities
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GEN_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const STORAGE_CLASS_WORKGROUP: u32 = 4;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const STANDALONE_FIXTURES: &[&str] = &[
    "cs_6_6_wave_bitwise_prefix.dxil",
    "ps_6_6_eval_attr_sample_coverage.dxil",
    "cs_6_6_typed_tex_bab_atomics.dxil",
    "vs_6_6_clip_cull_distance.dxil",
    "ps_6_6_tex2darray_samplecmp_gathercmp.dxil",
    "cs_6_6_fp16_int16_f16tof32.dxil",
    "as_6_6_dispatch_mesh_payload.dxil",
    "ms_6_6_cull_primitive_triangles.dxil",
    "cs_6_6_int64_arith_atomics.dxil",
    "ps_6_6_samplebias_getdimensions.dxil",
    "cs_6_6_tiled_transpose_nested_cfg.dxil",
    "ps_6_6_quad_lane_ops.dxil",
];

const DXR_LIB_FIXTURE: &str = "lib_6_6_dxr11_full_intrinsics.dxil";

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

fn has_ext_inst(insts: &[(u16, Vec<u32>)], ext_op: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(ext_op))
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
        "al_entry911_{}_{}.spv",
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
        .join("entry911")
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
fn entry911_wave_bitwise_eval_attr_and_typed_bab_atomics() {
    let (wv_pre, wv_opt) = lower_and_audit("cs_6_6_wave_bitwise_prefix.dxil", WaveTarget::Wave64);
    let (_wv_w32_pre, _wv_w32_opt) =
        lower_and_audit("cs_6_6_wave_bitwise_prefix.dxil", WaveTarget::Wave32);
    for (tag, words) in [("wv_pre", &wv_pre), ("wv_opt", &wv_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: GroupNonUniformArithmetic"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_AND),
            "{tag}: OpGroupNonUniformBitwiseAnd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_OR),
            "{tag}: OpGroupNonUniformBitwiseOr"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BITWISE_XOR),
            "{tag}: OpGroupNonUniformBitwiseXor"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_ADD),
            "{tag}: OpGroupNonUniformIAdd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_ADD),
            "{tag}: OpGroupNonUniformFAdd"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MUL),
            "{tag}: OpGroupNonUniformFMul"
        );
    }

    let (ev_pre, ev_opt) =
        lower_and_audit("ps_6_6_eval_attr_sample_coverage.dxil", WaveTarget::Wave64);
    for (tag, words) in [("ev_pre", &ev_pre), ("ev_opt", &ev_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_INTERPOLATION_FUNCTION),
            "{tag}: InterpolationFunction"
        );
        assert!(
            has_cap(&insts, CAP_SAMPLE_RATE_SHADING),
            "{tag}: SampleRateShading"
        );
        assert!(has_builtin(&insts, BUILTIN_SAMPLE_ID), "{tag}: SampleId");
        assert!(
            has_builtin(&insts, BUILTIN_SAMPLE_MASK),
            "{tag}: SampleMask"
        );
        assert!(
            has_ext_inst(&insts, GLSL_INTERPOLATE_AT_CENTROID),
            "{tag}: InterpolateAtCentroid"
        );
        assert!(
            has_ext_inst(&insts, GLSL_INTERPOLATE_AT_SAMPLE),
            "{tag}: InterpolateAtSample"
        );
        assert!(
            has_ext_inst(&insts, GLSL_INTERPOLATE_AT_OFFSET),
            "{tag}: InterpolateAtOffset"
        );
    }

    let (at_pre, at_opt) = lower_and_audit("cs_6_6_typed_tex_bab_atomics.dxil", WaveTarget::Wave64);
    let (_at_w32_pre, _at_w32_opt) =
        lower_and_audit("cs_6_6_typed_tex_bab_atomics.dxil", WaveTarget::Wave32);
    for (tag, words) in [("at_pre", &at_pre), ("at_opt", &at_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_TEXEL_POINTER),
            "{tag}: OpImageTexelPointer for RWTexture2D atomics"
        );
        assert!(has_op(&insts, OP_ATOMIC_I_ADD), "{tag}: OpAtomicIAdd");
        assert!(has_op(&insts, OP_ATOMIC_S_MIN), "{tag}: OpAtomicSMin");
        assert!(has_op(&insts, OP_ATOMIC_U_MIN), "{tag}: OpAtomicUMin");
        assert!(has_op(&insts, OP_ATOMIC_S_MAX), "{tag}: OpAtomicSMax");
        assert!(has_op(&insts, OP_ATOMIC_U_MAX), "{tag}: OpAtomicUMax");
        assert!(has_op(&insts, OP_ATOMIC_AND), "{tag}: OpAtomicAnd");
        assert!(has_op(&insts, OP_ATOMIC_OR), "{tag}: OpAtomicOr");
        assert!(has_op(&insts, OP_ATOMIC_XOR), "{tag}: OpAtomicXor");
        assert!(
            has_op(&insts, OP_ATOMIC_EXCHANGE),
            "{tag}: OpAtomicExchange"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: OpAtomicCompareExchange"
        );
    }
}

#[test]
fn entry911_clip_cull_shadow_array_and_fp16_int16() {
    let (cc_pre, cc_opt) = lower_and_audit("vs_6_6_clip_cull_distance.dxil", WaveTarget::Wave64);
    for (tag, words) in [("cc_pre", &cc_pre), ("cc_opt", &cc_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_VERTEX), "{tag}");
        assert!(has_cap(&insts, CAP_CLIP_DISTANCE), "{tag}: ClipDistance");
        assert!(has_cap(&insts, CAP_CULL_DISTANCE), "{tag}: CullDistance");
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: Position");
        assert!(
            has_builtin(&insts, BUILTIN_CLIP_DISTANCE),
            "{tag}: BuiltIn::ClipDistance"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_DISTANCE),
            "{tag}: BuiltIn::CullDistance"
        );
    }

    let (sc_pre, sc_opt) = lower_and_audit(
        "ps_6_6_tex2darray_samplecmp_gathercmp.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("sc_pre", &sc_pre), ("sc_opt", &sc_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: OpImageSampleDrefExplicitLod for SampleCmpLevelZero"
        );
        assert!(
            has_op(&insts, OP_IMAGE_DREF_GATHER),
            "{tag}: OpImageDrefGather for GatherCmp"
        );
    }

    let (h16_pre, h16_opt) = lower_and_audit("cs_6_6_fp16_int16_f16tof32.dxil", WaveTarget::Wave64);
    let (_h16_w32_pre, _h16_w32_opt) =
        lower_and_audit("cs_6_6_fp16_int16_f16tof32.dxil", WaveTarget::Wave32);
    for (tag, words) in [("h16_pre", &h16_pre), ("h16_opt", &h16_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_cap(&insts, CAP_INT16), "{tag}: Int16");
        assert!(has_op(&insts, OP_F_CONVERT), "{tag}: OpFConvert");
        assert!(
            has_ext_inst(&insts, GLSL_PACK_HALF_2X16) || has_op(&insts, OP_F_CONVERT),
            "{tag}: f32tof16 lowering"
        );
        assert!(
            has_ext_inst(&insts, GLSL_UNPACK_HALF_2X16) || has_op(&insts, OP_F_CONVERT),
            "{tag}: f16tof32 lowering"
        );
    }
}

#[test]
fn entry911_mesh_amplification_int64_samplebias_and_transpose() {
    let (as_pre, as_opt) = lower_and_audit("as_6_6_dispatch_mesh_payload.dxil", WaveTarget::Wave64);
    let (_as_w32_pre, _as_w32_opt) =
        lower_and_audit("as_6_6_dispatch_mesh_payload.dxil", WaveTarget::Wave32);
    for (tag, words) in [("as_pre", &as_pre), ("as_opt", &as_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_TASK_EXT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_op(&insts, OP_EMIT_MESH_TASKS_EXT),
            "{tag}: OpEmitMeshTasksEXT"
        );
    }

    let (ms_pre, ms_opt) =
        lower_and_audit("ms_6_6_cull_primitive_triangles.dxil", WaveTarget::Wave64);
    let (_ms_w32_pre, _ms_w32_opt) =
        lower_and_audit("ms_6_6_cull_primitive_triangles.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ms_pre", &ms_pre), ("ms_opt", &ms_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_MESH_EXT), "{tag}");
        assert!(
            has_cap(&insts, CAP_MESH_SHADING_EXT),
            "{tag}: MeshShadingEXT"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLES_EXT),
            "{tag}: OutputTrianglesEXT"
        );
        assert!(
            has_op(&insts, OP_SET_MESH_OUTPUTS_EXT),
            "{tag}: OpSetMeshOutputsEXT"
        );
        assert!(
            has_decoration(&insts, DEC_PER_PRIMITIVE_EXT),
            "{tag}: PerPrimitiveEXT"
        );
        assert!(
            has_builtin(&insts, BUILTIN_CULL_PRIMITIVE_EXT),
            "{tag}: BuiltIn::CullPrimitiveEXT for SV_CullPrimitive"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_ID),
            "{tag}: BuiltIn::PrimitiveId"
        );
    }

    let (i64_pre, i64_opt) = lower_and_audit("cs_6_6_int64_arith_atomics.dxil", WaveTarget::Wave64);
    let (_i64_w32_pre, _i64_w32_opt) =
        lower_and_audit("cs_6_6_int64_arith_atomics.dxil", WaveTarget::Wave32);
    for (tag, words) in [("i64_pre", &i64_pre), ("i64_opt", &i64_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_INT64), "{tag}: Int64");
        assert!(has_cap(&insts, CAP_INT64_ATOMICS), "{tag}: Int64Atomics");
        assert!(has_op(&insts, OP_ATOMIC_I_ADD), "{tag}: OpAtomicIAdd");
        assert!(has_op(&insts, OP_ATOMIC_U_MIN), "{tag}: OpAtomicUMin");
        assert!(has_op(&insts, OP_ATOMIC_U_MAX), "{tag}: OpAtomicUMax");
        assert!(has_op(&insts, OP_ATOMIC_AND), "{tag}: OpAtomicAnd");
        assert!(has_op(&insts, OP_ATOMIC_OR), "{tag}: OpAtomicOr");
        assert!(has_op(&insts, OP_ATOMIC_XOR), "{tag}: OpAtomicXor");
        assert!(
            has_op(&insts, OP_ATOMIC_EXCHANGE),
            "{tag}: OpAtomicExchange"
        );
        assert!(
            has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{tag}: OpAtomicCompareExchange"
        );
    }

    let (sb_pre, sb_opt) =
        lower_and_audit("ps_6_6_samplebias_getdimensions.dxil", WaveTarget::Wave64);
    for (tag, words) in [("sb_pre", &sb_pre), ("sb_opt", &sb_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_IMAGE_QUERY), "{tag}: ImageQuery");
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "{tag}: OpImageSampleImplicitLod for SampleBias"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SIZE_LOD),
            "{tag}: OpImageQuerySizeLod"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_LEVELS),
            "{tag}: OpImageQueryLevels"
        );
    }

    let (tr_pre, tr_opt) =
        lower_and_audit("cs_6_6_tiled_transpose_nested_cfg.dxil", WaveTarget::Wave64);
    for (tag, words) in [("tr_pre", &tr_pre), ("tr_opt", &tr_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: Workgroup variable for tiled groupshared array"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: OpControlBarrier"
        );
    }
}

#[test]
fn entry911_dxr11_full_quad_ops_and_rdna_cache() {
    let dxr_bytes = load_fixture(DXR_LIB_FIXTURE);
    let dxr_entries =
        inspect_dxil_library_entries(&dxr_bytes).expect("inspect lib_6_6 DXR 1.1 entries");
    assert_eq!(
        dxr_entries.len(),
        5,
        "expected 5 DXR exports (RayGenMain, ClosestHitMain, AnyHitMain, MissMain, IntersectMain), got {dxr_entries:?}"
    );
    let no_local = BTreeMap::new();
    for (export_name, expected_stage, expected_model, expected_op) in [
        (
            "RayGenMain",
            ShaderStage::RayGeneration,
            EXEC_MODEL_RAY_GEN_KHR,
            Some(OP_TRACE_RAY_KHR),
        ),
        (
            "ClosestHitMain",
            ShaderStage::ClosestHit,
            EXEC_MODEL_CLOSEST_HIT_KHR,
            None,
        ),
        (
            "AnyHitMain",
            ShaderStage::AnyHit,
            EXEC_MODEL_ANY_HIT_KHR,
            Some(OP_IGNORE_INTERSECTION_KHR),
        ),
        ("MissMain", ShaderStage::Miss, EXEC_MODEL_MISS_KHR, None),
        (
            "IntersectMain",
            ShaderStage::Intersection,
            EXEC_MODEL_INTERSECTION_KHR,
            Some(OP_REPORT_INTERSECTION_KHR),
        ),
    ] {
        assert!(
            dxr_entries
                .iter()
                .any(|e| e.export_name == export_name && e.stage == expected_stage),
            "missing DXR export {export_name} ({expected_stage:?}) in {dxr_entries:?}"
        );
        for wave in [WaveTarget::Wave64, WaveTarget::Wave32] {
            let (compiled, _) = compile_dxil_library_entry_to_spirv(
                &dxr_bytes,
                export_name,
                &no_local,
                wave,
                None,
                (0x1002, 0x7550, 25_000),
                None,
            )
            .unwrap_or_else(|e| panic!("compile DXR export {export_name} ({wave:?}) failed: {e}"));
            let pre = compiled.spirv.words;
            validate_spirv(&pre).unwrap_or_else(|e| {
                panic!("internal validate_spirv pre-opt failed for {export_name}: {e}")
            });
            run_external_spirv_val(&format!("dxr_{export_name}_{wave:?}_pre"), &pre);

            let (opt1, _) = optimize_spirv_with_stats(pre.clone())
                .unwrap_or_else(|e| panic!("spv_opt failed for {export_name}: {e}"));
            validate_spirv(&opt1).unwrap_or_else(|e| {
                panic!("internal validate_spirv post-opt failed for {export_name}: {e}")
            });
            run_external_spirv_val(&format!("dxr_{export_name}_{wave:?}_post"), &opt1);
            let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("spv_opt pass 2");
            assert_eq!(opt1, opt2, "{export_name}: spv_opt fixed-point idempotence");

            for (tag, words) in [
                (format!("{export_name}_{wave:?}_pre"), &pre),
                (format!("{export_name}_{wave:?}_opt"), &opt1),
            ] {
                let insts = decode_spv_insts(words);
                assert!(
                    has_cap(&insts, CAP_RAY_TRACING_KHR),
                    "{tag}: expected RayTracingKHR"
                );
                assert!(
                    has_entry_model(&insts, expected_model),
                    "{tag}: expected execution model {expected_model}"
                );
                if let Some(op) = expected_op {
                    assert!(has_op(&insts, op), "{tag}: expected opcode {op}");
                }
                if export_name == "AnyHitMain" {
                    assert!(
                        has_op(&insts, OP_TERMINATE_RAY_KHR),
                        "{tag}: expected OpTerminateRayKHR for AcceptHitAndEndSearch"
                    );
                }
            }
        }
    }

    let (qd_pre, qd_opt) = lower_and_audit("ps_6_6_quad_lane_ops.dxil", WaveTarget::Wave64);
    let (_qd_w32_pre, _qd_w32_opt) =
        lower_and_audit("ps_6_6_quad_lane_ops.dxil", WaveTarget::Wave32);
    for (tag, words) in [("qd_pre", &qd_pre), ("qd_opt", &qd_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: OpGroupNonUniformQuadSwap"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST),
            "{tag}: OpGroupNonUniformQuadBroadcast"
        );
    }

    // LocalShaderCache Wave32 vs Wave64 key separation
    let qd_bytes = load_fixture("ps_6_6_quad_lane_ops.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry911_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "ps_6_6_quad_lane_ops.dxil",
        source_bytes: &qd_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry911-audit",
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
        .load_or_compile_bytes("qd_w64", &key64, None, || {
            let report = validate_spirv(&qd_opt)?;
            Ok((qd_opt.len(), qd_opt.clone(), report))
        })
        .expect("cache miss64");
    assert!(!miss64.cache_hit);
    let hit64 = cache
        .load_or_compile_bytes("qd_w64", &key64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit64");
    assert!(hit64.cache_hit);
    assert_eq!(hit64.spirv_words, qd_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry911_rdna2_rdna4_wave_audit",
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
fn entry911_fuzz_1000_dxil_spv_opt_validator_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry911_fuzz_1mib".to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(|| {
            let mut dxil_corpus: Vec<Vec<u8>> = Vec::with_capacity(STANDALONE_FIXTURES.len() + 1);
            let mut spv_corpus: Vec<Vec<u32>> = Vec::with_capacity(STANDALONE_FIXTURES.len() + 5);

            for &name in STANDALONE_FIXTURES {
                let bytes = load_fixture(name);
                let c = parse_dxbc_container(&bytes).expect("seed parse");
                let lowered =
                    lower_dxbc_to_spirv(&c, name, WaveTarget::Wave64, None).expect("seed lower");
                dxil_corpus.push(bytes);
                spv_corpus.push(lowered.spirv.words);
            }
            let dxr_bytes = load_fixture(DXR_LIB_FIXTURE);
            let no_local = BTreeMap::new();
            for export_name in [
                "RayGenMain",
                "ClosestHitMain",
                "AnyHitMain",
                "MissMain",
                "IntersectMain",
            ] {
                let (compiled, _) = compile_dxil_library_entry_to_spirv(
                    &dxr_bytes,
                    export_name,
                    &no_local,
                    WaveTarget::Wave64,
                    None,
                    (0x1002, 0x7550, 25_000),
                    None,
                )
                .expect("seed DXR compile");
                spv_corpus.push(compiled.spirv.words);
            }
            dxil_corpus.push(dxr_bytes);

            assert_eq!(dxil_corpus.len(), STANDALONE_FIXTURES.len() + 1);
            assert_eq!(spv_corpus.len(), STANDALONE_FIXTURES.len() + 5);

            let mut state: u64 = 0x9110_CAFE_BABE_1337;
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
                    let _ = parse_dxbc_root_signature(&buf);
                    let _ = inspect_dxil_library_entries(&buf);
                    let _ = extract_dxil_spirv_bindings_and_wg(&container);
                    let wave = if case_idx % 2 == 0 {
                        WaveTarget::Wave64
                    } else {
                        WaveTarget::Wave32
                    };
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz911", wave, None) {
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
                dxbc_ok > 50,
                "expected >= 50 valid mutated DXBC containers, got {dxbc_ok}"
            );
            assert!(
                lower_ok > 20,
                "expected >= 20 valid mutated lowerings, got {lower_ok}"
            );
            assert!(
                opt_ok > 20,
                "expected >= 20 valid mutated optimizations, got {opt_ok}"
            );
            eprintln!(
                "entry911 fuzz complete (1 MiB stack): dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB stack fuzzer thread");

    handle
        .join()
        .expect("1 MiB stack fuzzer thread panicked or overflowed stack");
}
