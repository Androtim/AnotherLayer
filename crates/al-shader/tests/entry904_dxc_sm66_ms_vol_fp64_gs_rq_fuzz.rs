//! Entry #904 integration tests:
//! 1. 12 real Microsoft DXC SM6.6 shader fixtures (`tests/fixtures/entry904/*.dxil`):
//!    - `ps_6_6_tex2dms_sample_pos_count.dxil`:
//!      `Texture2DMS` sample loads + `GetSamplePosition` + `GetRenderTargetSampleCount`.
//!    - `cs_6_6_rwtex3d_2darray_1d_rmw_dims.dxil`:
//!      `RWTexture3D<float4>` + `RWTexture2DArray<uint>` + `RWTexture1D<float>` RMW + `GetDimensions`.
//!    - `cs_6_6_typed_buffer_rwbuffer_load_store.dxil`:
//!      Typed `Buffer<float4>` / `RWBuffer<float4>` / `RWBuffer<uint4>` + `Load`/`Store`/`GetDimensions`.
//!    - `cs_6_6_bitops_mad_fma_ldexp_frexp_sincos.dxil`:
//!      Bit-manipulation (`firstbithigh`, `firstbitlow`, `countbits`, `reversebits`) +
//!      `mad`/`fma`/`ldexp`/`frexp`/`sincos`.
//!    - `cs_6_6_fp64_double_fp16_mixed.dxil`:
//!      FP64 `double` (`asdouble`, `asuint(double, lo, hi)`, `fma`) + `float16_t` mixed precision.
//!    - `gs_6_6_instanced_rt_vp_array_restart.dxil`:
//!      `[instance(4)]` Geometry Shader with `TriangleStream`, `SV_RenderTargetArrayIndex`,
//!      `SV_ViewportArrayIndex`, and `RestartStrip()`.
//!    - `cs_6_6_3d_groupshared_atomics.dxil`:
//!      `[numthreads(4,4,4)]` 3D groupshared atomics (`InterlockedMin`/`Max`/`And`/`Or`/`Xor`).
//!    - `ps_6_6_conservative_depth_clip_frontface_primid.dxil`:
//!      `SV_DepthGreaterEqual` + `clip()`/`discard` + `SV_IsFrontFace` + `SV_PrimitiveID`.
//!    - `ps_6_6_cube_cubearray_samplegrad_gather.dxil`:
//!      `TextureCube` & `TextureCubeArray` `SampleGrad` +
//!      `GatherRed`/`GatherGreen`/`GatherBlue`/`GatherAlpha`.
//!    - `vs_6_6_templated_cbv_row_col_matrices.dxil`:
//!      `ConstantBuffer<MyStruct>` templated CBV + `row_major`/`column_major` `float3x4`/`float4x4` `mul`.
//!    - `cs_6_6_wave_readlane_ballot_allequal_quaddiag.dxil`:
//!      `WaveReadLaneAt` + `WaveReadLaneFirst` + `WavePrefixCountBits` + `WaveActiveBallot` +
//!      `WaveActiveAllEqual` + `QuadReadAcrossDiagonal`.
//!    - `ps_6_6_inline_rayquery_committed.dxil`:
//!      Inline `RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES>` in Pixel Shader
//!      (`CommittedRayT`, `CommittedTriangleBarycentrics`, `CommittedObjectToWorld3x4`).
//! 2. PSV0/binding reflection determinism, bit-identical SPIR-V emission, `spv_opt`
//!    fixed-point idempotence, internal `validate_spirv`, external Khronos
//!    `spirv-val --target-env vulkan1.2` (pre-opt and post-opt), and RDNA2/RDNA4 audit.
//! 3. Fast deterministic 1,000-case fuzzer executed on a tight 1 MiB thread stack.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use std::thread;

use al_shader::cache::{LocalShaderCache, ShaderCacheBytesKeyInput};
use al_shader::dxbc::{
    lower_dxbc_to_spirv, parse_dxbc_container, parse_dxbc_root_signature, parse_psv0_payload,
};
use al_shader::dxil::{extract_dxil_spirv_bindings_and_wg, inspect_dxil_library_entries};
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
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_F_CONVERT: u16 = 115;
const OP_BITCAST: u16 = 124;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_KILL: u16 = 252;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;

// GLSL.std.450 extended instructions
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_FMA: u32 = 50;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_U_MSB: u32 = 75;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_RAY_QUERY_KHR: u32 = 4472;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Execution modes
const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;

// Decorations, Storage Classes & BuiltIns
const DEC_BUILT_IN: u32 = 11;
const STORAGE_CLASS_WORKGROUP: u32 = 4;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_FRAG_DEPTH: u32 = 22;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

const ALL_FIXTURES: &[&str] = &[
    "ps_6_6_tex2dms_sample_pos_count.dxil",
    "cs_6_6_rwtex3d_2darray_1d_rmw_dims.dxil",
    "cs_6_6_typed_buffer_rwbuffer_load_store.dxil",
    "cs_6_6_bitops_mad_fma_ldexp_frexp_sincos.dxil",
    "cs_6_6_fp64_double_fp16_mixed.dxil",
    "gs_6_6_instanced_rt_vp_array_restart.dxil",
    "cs_6_6_3d_groupshared_atomics.dxil",
    "ps_6_6_conservative_depth_clip_frontface_primid.dxil",
    "ps_6_6_cube_cubearray_samplegrad_gather.dxil",
    "vs_6_6_templated_cbv_row_col_matrices.dxil",
    "cs_6_6_wave_readlane_ballot_allequal_quaddiag.dxil",
    "ps_6_6_inline_rayquery_committed.dxil",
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

fn has_exec_mode_u32(insts: &[(u16, Vec<u32>)], mode: u32, arg: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(mode)
            && ops.get(2).copied() == Some(arg)
    })
}

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILT_IN)
            && ops.get(2).copied() == Some(builtin)
    })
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
        "al_entry904_{}_{}.spv",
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
        .join("entry904")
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
fn entry904_tex2dms_rwtex_vol_and_typed_buffers() {
    let (ms_pre, ms_opt) =
        lower_and_audit("ps_6_6_tex2dms_sample_pos_count.dxil", WaveTarget::Wave64);
    let (_ms_w32_pre, _ms_w32_opt) =
        lower_and_audit("ps_6_6_tex2dms_sample_pos_count.dxil", WaveTarget::Wave32);
    for (tag, words) in [("ms_pre", &ms_pre), ("ms_opt", &ms_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_IMAGE_QUERY), "{tag}: ImageQuery");
        assert!(
            has_op(&insts, OP_IMAGE_FETCH),
            "{tag}: expected OpImageFetch for Texture2DMS.Load"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SAMPLES),
            "{tag}: expected OpImageQuerySamples for Texture2DMS.GetDimensions"
        );
    }

    let (vol_pre, vol_opt) = lower_and_audit(
        "cs_6_6_rwtex3d_2darray_1d_rmw_dims.dxil",
        WaveTarget::Wave64,
    );
    let (_vol_w32_pre, _vol_w32_opt) = lower_and_audit(
        "cs_6_6_rwtex3d_2darray_1d_rmw_dims.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("vol_pre", &vol_pre), ("vol_opt", &vol_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_IMAGE_QUERY), "{tag}: ImageQuery");
        assert!(
            has_cap(&insts, CAP_IMAGE_1D) || has_cap(&insts, CAP_SAMPLED_1D),
            "{tag}: expected Image1D/Sampled1D capability for RWTexture1D"
        );
        assert!(
            has_op(&insts, OP_IMAGE_QUERY_SIZE),
            "{tag}: OpImageQuerySize"
        );
        assert!(has_op(&insts, OP_IMAGE_READ), "{tag}: OpImageRead");
        assert!(has_op(&insts, OP_IMAGE_WRITE), "{tag}: OpImageWrite");
    }

    let (tb_pre, tb_opt) = lower_and_audit(
        "cs_6_6_typed_buffer_rwbuffer_load_store.dxil",
        WaveTarget::Wave64,
    );
    let (_tb_w32_pre, _tb_w32_opt) = lower_and_audit(
        "cs_6_6_typed_buffer_rwbuffer_load_store.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("tb_pre", &tb_pre), ("tb_opt", &tb_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_STORAGE_BUFFER),
            "{tag}: expected StorageBuffer variables for typed Buffer/RWBuffer"
        );
        assert!(
            has_op(&insts, OP_ARRAY_LENGTH),
            "{tag}: expected OpArrayLength for typed Buffer.GetDimensions"
        );
        assert!(
            has_op(&insts, OP_LOAD),
            "{tag}: expected OpLoad for typed Buffer/RWBuffer Load"
        );
        assert!(
            has_op(&insts, OP_STORE),
            "{tag}: expected OpStore for typed RWBuffer Store"
        );
    }
}

#[test]
fn entry904_bitops_math_fp64_fp16_and_gs_instanced() {
    let (bit_pre, bit_opt) = lower_and_audit(
        "cs_6_6_bitops_mad_fma_ldexp_frexp_sincos.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("bit_pre", &bit_pre), ("bit_opt", &bit_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_op(&insts, OP_BIT_COUNT), "{tag}: OpBitCount");
        assert!(has_op(&insts, OP_BIT_REVERSE), "{tag}: OpBitReverse");
        assert!(
            has_ext_inst(&insts, GLSL_FIND_U_MSB),
            "{tag}: GLSL.std.450 FindUMsb"
        );
        assert!(
            has_ext_inst(&insts, GLSL_FIND_I_LSB),
            "{tag}: GLSL.std.450 FindILsb"
        );
        assert!(has_ext_inst(&insts, GLSL_FMA), "{tag}: GLSL.std.450 Fma");
        assert!(
            has_ext_inst(&insts, GLSL_EXP2),
            "{tag}: GLSL.std.450 Exp2 (DXC ldexp lowering)"
        );
        assert!(
            has_op(&insts, OP_BITCAST),
            "{tag}: OpBitcast (DXC frexp bit extraction)"
        );
        assert!(has_ext_inst(&insts, GLSL_SIN), "{tag}: GLSL.std.450 Sin");
        assert!(has_ext_inst(&insts, GLSL_COS), "{tag}: GLSL.std.450 Cos");
    }

    let (fp_pre, fp_opt) =
        lower_and_audit("cs_6_6_fp64_double_fp16_mixed.dxil", WaveTarget::Wave64);
    for (tag, words) in [("fp_pre", &fp_pre), ("fp_opt", &fp_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(has_cap(&insts, CAP_FLOAT64), "{tag}: Float64");
        assert!(has_cap(&insts, CAP_FLOAT16), "{tag}: Float16");
        assert!(has_op(&insts, OP_F_CONVERT), "{tag}: OpFConvert");
        assert!(has_ext_inst(&insts, GLSL_FMA), "{tag}: GLSL.std.450 Fma");
    }

    let (gs_pre, gs_opt) = lower_and_audit(
        "gs_6_6_instanced_rt_vp_array_restart.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("gs_pre", &gs_pre), ("gs_opt", &gs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GEOMETRY), "{tag}");
        assert!(has_cap(&insts, CAP_GEOMETRY), "{tag}: Geometry");
        assert!(
            has_cap(&insts, CAP_MULTI_VIEWPORT)
                || has_cap(&insts, CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT)
                || has_cap(&insts, CAP_SHADER_LAYER),
            "{tag}: expected MultiViewport or ShaderLayer capability for RT/VP array index"
        );
        assert!(
            has_exec_mode_u32(&insts, EXEC_MODE_INVOCATIONS, 4),
            "{tag}: expected Invocations=4 for [instance(4)]"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_TRIANGLES),
            "{tag}: Triangles"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_OUTPUT_TRIANGLE_STRIP),
            "{tag}: OutputTriangleStrip"
        );
        assert!(
            has_exec_mode_u32(&insts, EXEC_MODE_OUTPUT_VERTICES, 6),
            "{tag}: OutputVertices=6"
        );
        assert!(
            has_builtin(&insts, BUILTIN_INVOCATION_ID),
            "{tag}: InvocationId"
        );
        assert!(has_builtin(&insts, BUILTIN_LAYER), "{tag}: Layer");
        assert!(
            has_builtin(&insts, BUILTIN_VIEWPORT_INDEX),
            "{tag}: ViewportIndex"
        );
        assert!(has_op(&insts, OP_EMIT_VERTEX), "{tag}: OpEmitVertex");
        assert!(has_op(&insts, OP_END_PRIMITIVE), "{tag}: OpEndPrimitive");
    }
}

#[test]
fn entry904_3d_atomics_depth_cube_and_templated_cbv() {
    let (at_pre, at_opt) =
        lower_and_audit("cs_6_6_3d_groupshared_atomics.dxil", WaveTarget::Wave64);
    for (tag, words) in [("at_pre", &at_pre), ("at_opt", &at_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_storage_class_var(&insts, STORAGE_CLASS_WORKGROUP),
            "{tag}: Workgroup variable"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: OpControlBarrier"
        );
        assert!(has_op(&insts, OP_ATOMIC_U_MIN), "{tag}: OpAtomicUMin");
        assert!(has_op(&insts, OP_ATOMIC_U_MAX), "{tag}: OpAtomicUMax");
        assert!(has_op(&insts, OP_ATOMIC_AND), "{tag}: OpAtomicAnd");
        assert!(has_op(&insts, OP_ATOMIC_OR), "{tag}: OpAtomicOr");
        assert!(has_op(&insts, OP_ATOMIC_XOR), "{tag}: OpAtomicXor");
    }

    let (dp_pre, dp_opt) = lower_and_audit(
        "ps_6_6_conservative_depth_clip_frontface_primid.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("dp_pre", &dp_pre), ("dp_opt", &dp_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_exec_mode(&insts, EXEC_MODE_DEPTH_REPLACING),
            "{tag}: DepthReplacing"
        );
        assert!(
            has_exec_mode(&insts, EXEC_MODE_DEPTH_GREATER),
            "{tag}: DepthGreater for SV_DepthGreaterEqual"
        );
        assert!(has_builtin(&insts, BUILTIN_FRAG_DEPTH), "{tag}: FragDepth");
        assert!(
            has_builtin(&insts, BUILTIN_FRONT_FACING),
            "{tag}: FrontFacing"
        );
        assert!(
            has_builtin(&insts, BUILTIN_PRIMITIVE_ID),
            "{tag}: PrimitiveId"
        );
        assert!(
            has_op(&insts, OP_KILL) || has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION),
            "{tag}: expected OpKill or OpDemoteToHelperInvocation for clip()/discard"
        );
    }

    let (cb_pre, cb_opt) = lower_and_audit(
        "ps_6_6_cube_cubearray_samplegrad_gather.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("cb_pre", &cb_pre), ("cb_opt", &cb_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(
            has_cap(&insts, CAP_SAMPLED_CUBE_ARRAY),
            "{tag}: SampledCubeArray"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{tag}: OpImageSampleExplicitLod for SampleGrad"
        );
        assert!(has_op(&insts, OP_IMAGE_GATHER), "{tag}: OpImageGather");
    }

    let (vs_pre, vs_opt) = lower_and_audit(
        "vs_6_6_templated_cbv_row_col_matrices.dxil",
        WaveTarget::Wave64,
    );
    for (tag, words) in [("vs_pre", &vs_pre), ("vs_opt", &vs_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_VERTEX), "{tag}");
        assert!(has_builtin(&insts, BUILTIN_POSITION), "{tag}: Position");
    }
}

#[test]
fn entry904_wave_quad_ps_rayquery_and_rdna_cache() {
    let (wv_pre, wv_opt) = lower_and_audit(
        "cs_6_6_wave_readlane_ballot_allequal_quaddiag.dxil",
        WaveTarget::Wave64,
    );
    let (_wv_w32_pre, _wv_w32_opt) = lower_and_audit(
        "cs_6_6_wave_readlane_ballot_allequal_quaddiag.dxil",
        WaveTarget::Wave32,
    );
    for (tag, words) in [("wv_pre", &wv_pre), ("wv_opt", &wv_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE), "{tag}");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: GroupNonUniformBallot"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: GroupNonUniformShuffle"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_VOTE),
            "{tag}: GroupNonUniformVote"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{tag}: GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{tag}: OpGroupNonUniformShuffle for WaveReadLaneAt"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "{tag}: OpGroupNonUniformBroadcastFirst for WaveReadLaneFirst"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{tag}: OpGroupNonUniformBallot for WaveActiveBallot"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{tag}: OpGroupNonUniformBallotBitCount for WavePrefixCountBits"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_ALL_EQUAL),
            "{tag}: OpGroupNonUniformAllEqual for WaveActiveAllEqual"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{tag}: OpGroupNonUniformQuadSwap for QuadReadAcrossDiagonal"
        );
    }

    let (rq_pre, rq_opt) =
        lower_and_audit("ps_6_6_inline_rayquery_committed.dxil", WaveTarget::Wave64);
    let (_rq_w32_pre, _rq_w32_opt) =
        lower_and_audit("ps_6_6_inline_rayquery_committed.dxil", WaveTarget::Wave32);
    for (tag, words) in [("rq_pre", &rq_pre), ("rq_opt", &rq_opt)] {
        let insts = decode_spv_insts(words);
        assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT), "{tag}");
        assert!(has_cap(&insts, CAP_RAY_QUERY_KHR), "{tag}: RayQueryKHR");
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{tag}: OpRayQueryInitializeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{tag}: OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
            "{tag}: OpRayQueryGetIntersectionTypeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_T_KHR),
            "{tag}: OpRayQueryGetIntersectionTKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR),
            "{tag}: OpRayQueryGetIntersectionBarycentricsKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR),
            "{tag}: OpRayQueryGetIntersectionObjectToWorldKHR"
        );
    }

    // LocalShaderCache Wave32 vs Wave64 key separation
    let wv_bytes = load_fixture("cs_6_6_wave_readlane_ballot_allequal_quaddiag.dxil");
    let cache_dir = std::env::temp_dir().join(format!("al_entry904_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = LocalShaderCache::new(&cache_dir).expect("open cache");
    let key32 = ShaderCacheBytesKeyInput {
        source_tag: "cs_6_6_wave_readlane_ballot_allequal_quaddiag.dxil",
        source_bytes: &wv_bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: "entry904-audit",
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
        .load_or_compile_bytes("wv_w64", &key64, None, || {
            let report = validate_spirv(&wv_opt)?;
            Ok((wv_opt.len(), wv_opt.clone(), report))
        })
        .expect("cache miss64");
    assert!(!miss64.cache_hit);
    let hit64 = cache
        .load_or_compile_bytes("wv_w64", &key64, None, || {
            panic!("expected cache hit for Wave64")
        })
        .expect("cache hit64");
    assert!(hit64.cache_hit);
    assert_eq!(hit64.spirv_words, wv_opt);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // RDNA2/RDNA4 IR Wave64 -> Wave32 subgroup lowering audit
    let mut rdna_mod = ShaderModule::new(
        "entry904_rdna2_rdna4_wave_audit",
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
fn entry904_fuzz_1000_dxil_spv_opt_validator_1mib_stack() {
    let handle = thread::Builder::new()
        .name("entry904_fuzz_1mib".to_owned())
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
            assert_eq!(dxil_corpus.len(), ALL_FIXTURES.len());
            assert_eq!(spv_corpus.len(), ALL_FIXTURES.len());

            let mut state: u64 = 0x9040_DEAD_BEEF_1337;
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
                    if let Ok(lowered) = lower_dxbc_to_spirv(&container, "fuzz904", wave, None) {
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
                "entry904 fuzz complete (1 MiB stack): dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, opt_ok={opt_ok}, spv_mut_ok={spv_mut_ok}"
            );
        })
        .expect("spawn 1 MiB stack fuzzer thread");

    handle
        .join()
        .expect("1 MiB stack fuzzer thread panicked or overflowed stack");
}
