//! Entry #823 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 fixtures covering AAA shader paths:
//!    - `cs_6_6_cfg_switch_loop_return`: nested `switch` with fallthrough, dynamic `[loop]` with
//!      nested `break`/`continue` and early `return`, verifying strict structured CFG under
//!      `spirv-val` and `spv_opt`.
//!    - `ps_6_6_cfg_switch_discard_return`: pixel shader `switch` fallthrough, dynamic `[loop]`
//!      with `continue`/`break`, `discard`, and early `return`.
//!    - `cs_6_6_bitfield_transcendental`: `firstbithigh` (signed/unsigned), `firstbitlow`,
//!      `countbits`, `reversebits`, `mad`/`fma`, `rcp`, `rsqrt`, `sincos`, `frexp`, `ldexp`,
//!      `modf`, `f16tof32`/`f32tof16`, `isnan`/`isinf`/`isfinite`.
//!    - `vs_6_6_vertex_pull_interp` + `ps_6_6_vertex_pull_interp`: manual vertex pulling
//!      (`SV_VertexID`, `SV_InstanceID`, `ByteAddressBuffer` packed loads) + mixed
//!      `nointerpolation`/`noperspective`/`centroid`/`sample` interpolators.
//!    - `cs_6_6_typed_rwbuffer_spaces`: `Buffer<float4>`, `Buffer<int4>`, `RWBuffer<float4>`,
//!      `RWBuffer<uint>` + `GetDimensions` across `space0`..`space3`.
//!    - `ps_6_6_tex1d_derivs_calclod`: `Texture1D`, `Texture1DArray`, `RWTexture1D` +
//!      `CalculateLevelOfDetail` / `CalculateLevelOfDetailUnclamped` + `SampleBias` +
//!      `SampleGrad` + `ddx_fine`/`ddy_fine`/`ddx_coarse`/`ddy_coarse`.
//!    - `ps_6_6_wave_quad_vote`: `WaveActiveAllEqual`, `WaveActiveAllTrue`, `WaveActiveAnyTrue`,
//!      `WaveActiveBallot`, `WaveActiveCountBits`, `WaveIsFirstLane`, `WaveGetLaneCount`,
//!      `WaveGetLaneIndex`, plus quad reduction (`QuadReadAcrossX`/`Y`/`Diagonal`, `QuadReadLaneAt`).
//!    - `ps_6_6_rootsig_v1_1`: embedded `[RootSignature(...)]` v1.1 (`RTS0` chunk) with root
//!      constants, root CBV/SRV/UAV, multi-space descriptor tables, and static anisotropic and
//!      comparison samplers (testing both `RTS0` reflection and SPIR-V lowering).
//!    - `ps_6_6_sample_cmp_minlod`: `SampleCmpLevelZero` and `Sample` with explicit `minLOD`
//!      clamp across `Texture2D`, `Texture2DArray`, `TextureCube`, and `Texture3D`.
//! 2. Both unoptimized and `spv_opt`-optimized SPIR-V validated with internal `validate_spirv`
//!    and real external Khronos `spirv-val --target-env vulkan1.3`.
//! 3. Deterministic 1,000-case fuzzer mutating real DXIL fixtures, embedded `RTS0` root
//!    signatures, and lowered SPIR-V modules through reflection, lowering, `spv_opt`, and
//!    `validate_spirv` with zero panics.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{
    build_dxbc_container, encode_dxbc_signature_chunk, lower_dxbc_to_spirv, parse_dxbc_container,
    parse_dxbc_root_signature, parse_rts0_payload, DxbcProgramStage, DxbcRootParameterKind,
    DxbcSpirvBinding,
};
use al_shader::dxil::{
    extract_dxil_spirv_bindings_and_wg, wrap_bitcode_as_dxil_chunk, BitcodeWriter,
};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;

// SPIR-V capabilities
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_MIN_LOD: u32 = 42;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

// GLSL.std.450 extended opcodes
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_ILSB: u32 = 73;
const GLSL_FIND_SMSB: u32 = 74;
const GLSL_FIND_UMSB: u32 = 75;
const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

// Image operands bitmask
const IMG_OP_BIAS: u32 = 0x01;
const IMG_OP_GRAD: u32 = 0x04;
const IMG_OP_MIN_LOD: u32 = 0x80;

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

fn has_glsl_op(insts: &[(u16, Vec<u32>)], ext_op: u32) -> bool {
    // OpExtInst: result_type, result_id, set, instruction, operands...
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3).copied() == Some(ext_op))
}

fn has_entry_model(insts: &[(u16, Vec<u32>)], model: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first().copied() == Some(model))
}

fn has_builtin(insts: &[(u16, Vec<u32>)], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILTIN)
            && ops.get(2).copied() == Some(builtin))
            || (*op == OP_MEMBER_DECORATE
                && ops.get(2).copied() == Some(DEC_BUILTIN)
                && ops.get(3).copied() == Some(builtin))
    })
}

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        (*op == OP_DECORATE && ops.get(1).copied() == Some(dec))
            || (*op == OP_MEMBER_DECORATE && ops.get(2).copied() == Some(dec))
    })
}

fn has_image_dim(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
    // OpTypeImage: result_id, sampled_type, dim, depth, arrayed, ms, sampled, format
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
    })
}

fn has_image_sample_operand_flag(insts: &[(u16, Vec<u32>)], target_op: u16, flag: u32) -> bool {
    // OpImageSampleImplicitLod / OpImageSampleExplicitLod:
    // result_type, result_id, sampled_image, coord, [image_operands, ...]
    insts
        .iter()
        .any(|(op, ops)| *op == target_op && ops.get(4).is_some_and(|&mask| (mask & flag) != 0))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry823_val");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let spv_path = tmp_dir.join(format!("{name}_{tag}.spv"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&spv_path, &bytes).expect("write temp spv");
    let out = Command::new(&val_bin)
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&spv_path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        out.status.success(),
        "spirv-val failed on {name} ({tag}):\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn load_fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("entry823")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()))
}

struct LoweredFixture {
    pre_insts: Vec<(u16, Vec<u32>)>,
    opt_insts: Vec<(u16, Vec<u32>)>,
    wg: [u32; 3],
    bindings: Vec<DxbcSpirvBinding>,
}

fn lower_and_validate_fixture(name: &str) -> LoweredFixture {
    let bytes = load_fixture(name);
    let container = parse_dxbc_container(&bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e}"));
    let (_, wg, bindings) = extract_dxil_spirv_bindings_and_wg(&container)
        .unwrap_or_else(|e| panic!("{name}: extract_dxil_spirv_bindings_and_wg failed: {e}"));
    let lowered = lower_dxbc_to_spirv(&container, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e}"));
    let pre = lowered.spirv.words;
    assert!(
        pre.len() > 20 && pre[0] == SPIRV_MAGIC,
        "{name}: invalid SPIR-V header"
    );
    validate_spirv(&pre)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(pre) failed: {e}"));
    run_external_spirv_val(name, "pre", &pre);

    let (opt, _stats) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("{name}: spv_opt failed: {e}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(opt) failed: {e}"));
    run_external_spirv_val(name, "opt", &opt);

    let (opt2, _stats2) = optimize_spirv_with_stats(opt.clone())
        .unwrap_or_else(|e| panic!("{name}: second spv_opt pass failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{name}: internal validate_spirv(opt2) failed: {e}"));

    LoweredFixture {
        pre_insts: decode_spv_insts(&pre),
        opt_insts: decode_spv_insts(&opt),
        wg,
        bindings,
    }
}

#[test]
fn entry823_dxc_cfg_switch_loop_early_return() {
    let cs = lower_and_validate_fixture("cs_6_6_cfg_switch_loop_return.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_op(&cs.pre_insts, OP_SELECTION_MERGE));
    assert!(has_op(&cs.pre_insts, OP_LOOP_MERGE));
    assert!(has_op(&cs.pre_insts, OP_SWITCH));
    assert!(has_op(&cs.pre_insts, OP_RETURN));
    assert!(cs.bindings.len() >= 2);

    let ps = lower_and_validate_fixture("ps_6_6_cfg_switch_discard_return.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_op(&ps.pre_insts, OP_SELECTION_MERGE));
    assert!(has_op(&ps.pre_insts, OP_LOOP_MERGE));
    assert!(
        has_op(&ps.pre_insts, OP_KILL) || has_op(&ps.pre_insts, OP_DEMOTE_TO_HELPER_INVOCATION),
        "expected discard lowering in ps_6_6_cfg_switch_discard_return"
    );
    assert!(has_op(&ps.pre_insts, OP_RETURN));
}

#[test]
fn entry823_dxc_bitfield_transcendental() {
    let cs = lower_and_validate_fixture("cs_6_6_bitfield_transcendental.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_op(&cs.pre_insts, OP_BIT_COUNT));
    assert!(has_op(&cs.pre_insts, OP_BIT_REVERSE));
    assert!(has_op(&cs.pre_insts, OP_IS_NAN));
    assert!(has_op(&cs.pre_insts, OP_IS_INF));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_FIND_UMSB));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_FIND_SMSB));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_FIND_ILSB));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_SIN));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_COS));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_EXP2));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_INVERSE_SQRT));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_FMA));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_PACK_HALF_2X16));
    assert!(has_glsl_op(&cs.pre_insts, GLSL_UNPACK_HALF_2X16));
    assert!(cs.bindings.len() >= 4);
}

#[test]
fn entry823_dxc_vertex_pull_and_interpolators() {
    let vs = lower_and_validate_fixture("vs_6_6_vertex_pull_interp.dxil");
    assert!(has_entry_model(&vs.opt_insts, EXEC_MODEL_VERTEX));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_VERTEX_INDEX));
    assert!(has_builtin(&vs.pre_insts, BUILTIN_INSTANCE_INDEX));
    assert!(vs.bindings.len() >= 2);

    let ps = lower_and_validate_fixture("ps_6_6_vertex_pull_interp.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_decoration(&ps.pre_insts, DEC_FLAT));
    assert!(has_decoration(&ps.pre_insts, DEC_NO_PERSPECTIVE));
    assert!(has_decoration(&ps.pre_insts, DEC_CENTROID));
    assert!(has_decoration(&ps.pre_insts, DEC_SAMPLE));
    assert!(has_cap(&ps.pre_insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_glsl_op(&ps.pre_insts, GLSL_INTERPOLATE_AT_CENTROID));
    assert!(has_glsl_op(&ps.pre_insts, GLSL_INTERPOLATE_AT_SAMPLE));
    assert!(has_glsl_op(&ps.pre_insts, GLSL_INTERPOLATE_AT_OFFSET));
}

#[test]
fn entry823_dxc_typed_rwbuffer_multi_space() {
    let cs = lower_and_validate_fixture("cs_6_6_typed_rwbuffer_spaces.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert_eq!(cs.bindings.len(), 4);
    // All 4 buffers use register 0 in distinct spaces (space0..space3) and must receive
    // 4 distinct SPIR-V bindings without colliding.
    let spaces: BTreeSet<u32> = cs.bindings.iter().map(|b| b.space).collect();
    let spv_bindings: BTreeSet<u32> = cs.bindings.iter().map(|b| b.spirv_binding).collect();
    assert_eq!(spaces, BTreeSet::from([0, 1, 2, 3]));
    assert_eq!(spv_bindings.len(), 4);
    assert!(cs.bindings.iter().all(|b| b.register == 0));
    assert!(
        count_op(&cs.pre_insts, OP_ARRAY_LENGTH) >= 4,
        "expected >= 4 OpArrayLength ops for 4 typed buffer GetDimensions calls"
    );
}

#[test]
fn entry823_dxc_tex1d_derivs_calclod() {
    let ps = lower_and_validate_fixture("ps_6_6_tex1d_derivs_calclod.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps.pre_insts, CAP_SAMPLED_1D));
    assert!(has_cap(&ps.pre_insts, CAP_IMAGE_1D));
    assert!(has_cap(&ps.pre_insts, CAP_IMAGE_QUERY));
    assert!(has_cap(&ps.pre_insts, CAP_DERIVATIVE_CONTROL));
    // Texture1D (dim=0, arrayed=0) and Texture1DArray (dim=0, arrayed=1)
    assert!(has_image_dim(&ps.pre_insts, 0, 0));
    assert!(has_image_dim(&ps.pre_insts, 0, 1));
    assert!(count_op(&ps.pre_insts, OP_IMAGE_QUERY_LOD) >= 2);
    assert!(has_op(&ps.pre_insts, OP_DPDX_FINE));
    assert!(has_op(&ps.pre_insts, OP_DPDY_FINE));
    assert!(has_op(&ps.pre_insts, OP_DPDX_COARSE));
    assert!(has_op(&ps.pre_insts, OP_DPDY_COARSE));
    assert!(has_image_sample_operand_flag(
        &ps.pre_insts,
        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
        IMG_OP_BIAS
    ));
    assert!(has_image_sample_operand_flag(
        &ps.pre_insts,
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        IMG_OP_GRAD
    ));
    assert!(ps.bindings.len() >= 4);
}

#[test]
fn entry823_dxc_wave_and_quad_vote() {
    let ps = lower_and_validate_fixture("ps_6_6_wave_quad_vote.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps.pre_insts, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&ps.pre_insts, CAP_GROUP_NON_UNIFORM_VOTE));
    assert!(has_cap(&ps.pre_insts, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_cap(&ps.pre_insts, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(has_op(&ps.pre_insts, OP_GROUP_NON_UNIFORM_ALL_EQUAL));
    assert!(has_op(&ps.pre_insts, OP_GROUP_NON_UNIFORM_ALL));
    assert!(has_op(&ps.pre_insts, OP_GROUP_NON_UNIFORM_ANY));
    assert!(has_op(&ps.pre_insts, OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&ps.pre_insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));
    assert!(has_op(&ps.pre_insts, OP_GROUP_NON_UNIFORM_ELECT));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_SUBGROUP_SIZE));
    assert!(has_builtin(
        &ps.pre_insts,
        BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID
    ));
    assert!(has_op(&ps.pre_insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP));
    assert!(has_op(&ps.pre_insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
}

#[test]
fn entry823_dxc_rootsig_v1_1_reflection_and_lowering() {
    let bytes = load_fixture("ps_6_6_rootsig_v1_1.dxil");
    let container = parse_dxbc_container(&bytes).expect("parse rootsig DXBC container");
    let rts0 = container
        .chunks
        .iter()
        .find(|c| c.fourcc == *b"RTS0")
        .expect("embedded [RootSignature] must emit RTS0 chunk");
    let rs = parse_rts0_payload(&rts0.payload).expect("parse RTS0 v1.1 root signature");
    assert_eq!(rs.version, 2, "expected D3D_ROOT_SIGNATURE_VERSION_1_1 (2)");
    assert_eq!(
        rs.flags & 0x1,
        0x1,
        "expected ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT flag"
    );
    assert_eq!(rs.parameters.len(), 6, "expected 6 root parameters");
    assert_eq!(rs.static_samplers.len(), 2, "expected 2 static samplers");

    // Verify parameter 0: 8x32-bit root constants at b0, space0
    assert_eq!(
        rs.parameters[0].kind,
        DxbcRootParameterKind::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 8,
        }
    );
    // Verify parameter 1..3: root CBV (b1, space0), root SRV (t0, space1), root UAV (u0, space2)
    assert!(matches!(
        rs.parameters[1].kind,
        DxbcRootParameterKind::Cbv {
            shader_register: 1,
            register_space: 0,
            ..
        }
    ));
    assert!(matches!(
        rs.parameters[2].kind,
        DxbcRootParameterKind::Srv {
            shader_register: 0,
            register_space: 1,
            ..
        }
    ));
    assert!(matches!(
        rs.parameters[3].kind,
        DxbcRootParameterKind::Uav {
            shader_register: 0,
            register_space: 2,
            ..
        }
    ));
    // Verify parameter 4: multi-space DescriptorTable (SRV t1[4] space1 + UAV u1[2] space2)
    match &rs.parameters[4].kind {
        DxbcRootParameterKind::DescriptorTable { ranges } => {
            assert_eq!(ranges.len(), 2);
            assert_eq!(ranges[0].range_type, 0); // SRV
            assert_eq!(ranges[0].num_descriptors, 4);
            assert_eq!(ranges[0].base_shader_register, 1);
            assert_eq!(ranges[0].register_space, 1);
            assert_eq!(ranges[1].range_type, 1); // UAV
            assert_eq!(ranges[1].num_descriptors, 2);
            assert_eq!(ranges[1].base_shader_register, 1);
            assert_eq!(ranges[1].register_space, 2);
        }
        other => panic!("expected DescriptorTable for param 4, got {other:?}"),
    }
    // Verify parameter 5: Sampler table s0[2] space0
    match &rs.parameters[5].kind {
        DxbcRootParameterKind::DescriptorTable { ranges } => {
            assert_eq!(ranges.len(), 1);
            assert_eq!(ranges[0].range_type, 3); // SAMPLER
            assert_eq!(ranges[0].num_descriptors, 2);
            assert_eq!(ranges[0].base_shader_register, 0);
            assert_eq!(ranges[0].register_space, 0);
        }
        other => panic!("expected Sampler DescriptorTable for param 5, got {other:?}"),
    }
    // Verify static samplers: anisotropic maxAnisotropy=8 (s0, space1) + comparison (s1, space1)
    assert_eq!(rs.static_samplers[0].shader_register, 0);
    assert_eq!(rs.static_samplers[0].register_space, 1);
    assert_eq!(rs.static_samplers[0].max_anisotropy, 8);
    assert_eq!(rs.static_samplers[1].shader_register, 1);
    assert_eq!(rs.static_samplers[1].register_space, 1);
    assert_eq!(rs.static_samplers[1].comparison_func, 4); // COMPARISON_LESS_EQUAL

    let rs_from_helper = parse_dxbc_root_signature(&bytes)
        .expect("parse_dxbc_root_signature")
        .expect("expected Some(DxbcRootSignature)");
    assert_eq!(rs, rs_from_helper);

    // Lower and validate the shader itself through spv_opt + spirv-val
    let ps = lower_and_validate_fixture("ps_6_6_rootsig_v1_1.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_op(&ps.pre_insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert_eq!(ps.bindings.len(), 9, "expected all 9 multi-space bindings");
    let unique_spv_bindings: BTreeSet<u32> = ps.bindings.iter().map(|b| b.spirv_binding).collect();
    assert_eq!(
        unique_spv_bindings.len(),
        ps.bindings.len(),
        "multi-space bindings must not collide in SPIR-V"
    );
}

#[test]
fn entry823_dxc_sample_cmp_and_minlod_clamp() {
    let ps = lower_and_validate_fixture("ps_6_6_sample_cmp_minlod.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps.pre_insts, CAP_MIN_LOD));
    // Texture2D (1,0), Texture2DArray (1,1), TextureCube (3,0), Texture3D (2,0)
    assert!(has_image_dim(&ps.pre_insts, 1, 0));
    assert!(has_image_dim(&ps.pre_insts, 1, 1));
    assert!(has_image_dim(&ps.pre_insts, 3, 0));
    assert!(has_image_dim(&ps.pre_insts, 2, 0));
    assert!(
        count_op(&ps.pre_insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD) >= 3,
        "expected >= 3 SampleCmpLevelZero ops"
    );
    assert!(has_image_sample_operand_flag(
        &ps.pre_insts,
        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
        IMG_OP_MIN_LOD
    ));
    assert!(ps.bindings.len() >= 6);
}

#[test]
fn entry823_sm67_quad_vote_any_all_spirv_val() {
    // Build a minimal SM6.7 pixel shader exercising dx.op.quadVote(op=222) for both
    // QuadAny (kind=0) and QuadAll (kind=1) and validate through spv_opt + spirv-val.
    let mut bw = BitcodeWriter::new();
    let mod_pos = bw.enter_subblock(2, 8, 3); // MODULE_BLOCK (abw=3)

    // TYPE_BLOCK (17, abw=4)
    let ty_pos = bw.enter_subblock(3, 17, 4);
    bw.write_unabbrev(4, 1, &[9]); // NUMENTRY = 9
    bw.write_unabbrev(4, 2, &[]); // 0: void
    bw.write_unabbrev(4, 3, &[]); // 1: f32
    bw.write_unabbrev(4, 7, &[32]); // 2: i32
    bw.write_unabbrev(4, 7, &[8]); // 3: i8
    bw.write_unabbrev(4, 7, &[1]); // 4: i1
    bw.write_unabbrev(4, 21, &[0, 0]); // 5: void ()
    bw.write_unabbrev(4, 21, &[0, 1, 2, 2, 2, 3, 2]); // 6: f32 (i32, i32, i32, i8, i32) -> loadInput.f32
    bw.write_unabbrev(4, 21, &[0, 4, 2, 4, 3]); // 7: i1 (i32, i1, i8) -> quadVote
    bw.write_unabbrev(4, 21, &[0, 0, 2, 2, 2, 3, 1]); // 8: void (i32, i32, i32, i8, f32) -> storeOutput.f32
    bw.end_subblock(4, ty_pos);

    // Functions (MODULE_CODE_FUNCTION = 8): 0=main, 1=loadInput.f32, 2=quadVote, 3=storeOutput.f32
    bw.write_unabbrev(3, 8, &[5, 0, 0, 0]);
    bw.write_unabbrev(3, 8, &[6, 0, 1, 0]);
    bw.write_unabbrev(3, 8, &[7, 0, 1, 0]);
    bw.write_unabbrev(3, 8, &[8, 0, 1, 0]);

    // VALUE_SYMTAB_BLOCK (14, abw=4)
    let sym_pos = bw.enter_subblock(3, 14, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.loadInput.f32"),
        (2, "dx.op.quadVote"),
        (3, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        bw.write_unabbrev(4, 1, &ops);
    }
    bw.end_subblock(4, sym_pos);

    // CONSTANTS_BLOCK (11, abw=4)
    let const_pos = bw.enter_subblock(3, 11, 4);
    bw.write_unabbrev(4, 1, &[2]); // SETTYPE i32
    bw.write_unabbrev(4, 4, &[4 << 1]); // 4: i32 4 (DXOP_LOAD_INPUT)
    bw.write_unabbrev(4, 4, &[0]); // 5: i32 0
    bw.write_unabbrev(4, 4, &[222 << 1]); // 6: i32 222 (DXOP_QUAD_VOTE)
    bw.write_unabbrev(4, 4, &[5 << 1]); // 7: i32 5 (DXOP_STORE_OUTPUT)
    bw.write_unabbrev(4, 1, &[3]); // SETTYPE i8
    bw.write_unabbrev(4, 4, &[0]); // 8: i8 0
    bw.write_unabbrev(4, 4, &[1 << 1]); // 9: i8 1
    bw.write_unabbrev(4, 4, &[2 << 1]); // 10: i8 2
    bw.write_unabbrev(4, 4, &[3 << 1]); // 11: i8 3
    bw.write_unabbrev(4, 1, &[1]); // SETTYPE f32
    bw.write_unabbrev(4, 6, &[0.0f32.to_bits() as u64]); // 12: f32 0.0
    bw.write_unabbrev(4, 6, &[1.0f32.to_bits() as u64]); // 13: f32 1.0
    bw.end_subblock(4, const_pos);

    // FUNCTION_BLOCK (12, abw=4) for main
    let fn_pos = bw.enter_subblock(3, 12, 4);
    bw.write_unabbrev(4, 1, &[1]); // DECLAREBLOCKS = 1

    // 14: call f32 @dx.op.loadInput.f32(4, 0, 0, i8 0, 0)
    bw.write_unabbrev(4, 34, &[0, 0, 1, 4, 5, 5, 8, 5]);
    // 15: fcmp ogt f32 %14, 0.0 (pred=2)
    bw.write_unabbrev(4, 28, &[1, 14, 12, 2]);
    // 16: call i1 @dx.op.quadVote(222, %15, i8 0)  ; QuadAny
    bw.write_unabbrev(4, 34, &[0, 0, 2, 6, 15, 8]);
    // 17: call i1 @dx.op.quadVote(222, %15, i8 1)  ; QuadAll
    bw.write_unabbrev(4, 34, &[0, 0, 2, 6, 15, 9]);
    // 18: select %16, 1.0, 0.0
    bw.write_unabbrev(4, 29, &[13, 12, 16]);
    // 19: select %17, 1.0, 0.0
    bw.write_unabbrev(4, 29, &[13, 12, 17]);
    // storeOutput(5, 0, 0, i8 0..3, val)
    bw.write_unabbrev(4, 34, &[0, 0, 3, 7, 5, 5, 8, 18]);
    bw.write_unabbrev(4, 34, &[0, 0, 3, 7, 5, 5, 9, 19]);
    bw.write_unabbrev(4, 34, &[0, 0, 3, 7, 5, 5, 10, 12]);
    bw.write_unabbrev(4, 34, &[0, 0, 3, 7, 5, 5, 11, 13]);
    bw.write_unabbrev(4, 10, &[]); // RET void
    bw.end_subblock(4, fn_pos);

    bw.end_subblock(3, mod_pos); // MODULE_BLOCK
    let bc = bw.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 7, &bc);
    let isgn = encode_dxbc_signature_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil_chunk)]);

    let container = parse_dxbc_container(&dxbc).expect("parse SM6.7 quadVote container");
    let lowered = lower_dxbc_to_spirv(&container, "ps_6_7_quad_vote", WaveTarget::Wave32, None)
        .expect("lower SM6.7 quadVote");
    let pre = lowered.spirv.words;
    validate_spirv(&pre).expect("validate_spirv(pre) on SM6.7 quadVote");
    run_external_spirv_val("ps_6_7_quad_vote", "pre", &pre);

    let (opt, _) = optimize_spirv_with_stats(pre.clone()).expect("spv_opt on SM6.7 quadVote");
    validate_spirv(&opt).expect("validate_spirv(opt) on SM6.7 quadVote");
    run_external_spirv_val("ps_6_7_quad_vote", "opt", &opt);

    let pre_insts = decode_spv_insts(&pre);
    assert!(has_entry_model(&pre_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&pre_insts, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&pre_insts, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(count_op(&pre_insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP) >= 4);
    assert!(has_op(&pre_insts, OP_LOGICAL_OR));
    assert!(has_op(&pre_insts, OP_LOGICAL_AND));
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn entry823_fuzz_1000_dxil_rootsig_spv_opt_validator() {
    let fixtures = [
        "cs_6_6_cfg_switch_loop_return.dxil",
        "ps_6_6_cfg_switch_discard_return.dxil",
        "cs_6_6_bitfield_transcendental.dxil",
        "vs_6_6_vertex_pull_interp.dxil",
        "ps_6_6_vertex_pull_interp.dxil",
        "cs_6_6_typed_rwbuffer_spaces.dxil",
        "ps_6_6_tex1d_derivs_calclod.dxil",
        "ps_6_6_wave_quad_vote.dxil",
        "ps_6_6_rootsig_v1_1.dxil",
        "ps_6_6_sample_cmp_minlod.dxil",
    ];

    let dxil_seeds: Vec<Vec<u8>> = fixtures.iter().map(|n| load_fixture(n)).collect();
    let rts0_seed: Vec<u8> = {
        let c = parse_dxbc_container(&dxil_seeds[8]).expect("parse rootsig seed");
        c.chunks
            .iter()
            .find(|ch| ch.fourcc == *b"RTS0")
            .expect("RTS0 chunk")
            .payload
            .clone()
    };

    let mut spv_seeds: Vec<Vec<u32>> = Vec::new();
    for (idx, seed) in dxil_seeds.iter().enumerate() {
        let container = parse_dxbc_container(seed).expect("parse seed");
        let lowered = lower_dxbc_to_spirv(&container, fixtures[idx], WaveTarget::Wave32, None)
            .expect("lower seed");
        spv_seeds.push(lowered.spirv.words);
    }
    assert_eq!(spv_seeds.len(), fixtures.len());

    let mut rng = XorShift64(0xE823_2026_CAFE_BABEu64);
    let mut lowered_ok = 0usize;
    let mut opt_ok = 0usize;
    let mut refl_ok = 0usize;
    let mut rts0_fuzz_cases = 0usize;
    let mut spv_fuzz_cases = 0usize;

    for case_idx in 0..1000usize {
        if case_idx % 5 == 0 {
            spv_fuzz_cases += 1;
            let mut spv = spv_seeds[(case_idx / 5) % spv_seeds.len()].clone();
            match (rng.next() % 4) as u32 {
                0 => {
                    if spv.len() > 6 {
                        let pos = 5 + (rng.next() as usize % (spv.len() - 5));
                        spv[pos] ^= 1u32 << (rng.next() % 32);
                    }
                }
                1 => {
                    let new_len = (rng.next() as usize) % spv.len().max(1);
                    spv.truncate(new_len);
                }
                2 => {
                    if spv.len() > 6 {
                        let pos = (rng.next() as usize) % spv.len();
                        spv[pos] = rng.next() as u32;
                    }
                }
                _ => {
                    let extra = 1 + (rng.next() as usize % 8);
                    for _ in 0..extra {
                        spv.push(rng.next() as u32);
                    }
                }
            }
            let _ = validate_spirv(&spv);
            if let Ok((opt, _)) = optimize_spirv_with_stats(spv) {
                opt_ok += 1;
                let _ = validate_spirv(&opt);
            }
            continue;
        }

        if case_idx % 5 == 1 {
            rts0_fuzz_cases += 1;
            let mut rts = rts0_seed.clone();
            match (rng.next() % 5) as u32 {
                0 => {
                    let flips = 1 + (rng.next() as usize % 4);
                    for _ in 0..flips {
                        if !rts.is_empty() {
                            let idx = (rng.next() as usize) % rts.len();
                            rts[idx] ^= (1u8 << (rng.next() % 8)) | ((rng.next() & 0xFF) as u8);
                        }
                    }
                }
                1 => {
                    let new_len = (rng.next() as usize) % rts.len().max(1);
                    rts.truncate(new_len);
                }
                2 => {
                    if rts.len() >= 8 {
                        let off = ((rng.next() as usize) % (rts.len() - 4)) & !3;
                        let val = (rng.next() as u32).to_le_bytes();
                        rts[off..off + 4].copy_from_slice(&val);
                    }
                }
                3 => {
                    let extra = 1 + (rng.next() as usize % 32);
                    for _ in 0..extra {
                        rts.push((rng.next() & 0xFF) as u8);
                    }
                }
                _ => {
                    if rts.len() >= 24 {
                        // Flip version / counts / offsets directly
                        let field = (rng.next() as usize % 6) * 4;
                        let val = (rng.next() as u32).to_le_bytes();
                        rts[field..field + 4].copy_from_slice(&val);
                    }
                }
            }
            if parse_rts0_payload(&rts).is_ok() {
                refl_ok += 1;
            }
            continue;
        }

        let seed_idx = case_idx % dxil_seeds.len();
        let mut mutated = dxil_seeds[seed_idx].clone();
        match (rng.next() % 6) as u32 {
            0 => {
                let flips = 1 + (rng.next() as usize % 4);
                for _ in 0..flips {
                    if !mutated.is_empty() {
                        let idx = (rng.next() as usize) % mutated.len();
                        mutated[idx] ^= (1u8 << (rng.next() % 8)) | ((rng.next() & 0xFF) as u8);
                    }
                }
            }
            1 => {
                let new_len = (rng.next() as usize) % mutated.len().max(1);
                mutated.truncate(new_len);
            }
            2 => {
                if mutated.len() >= 8 {
                    let off = ((rng.next() as usize) % (mutated.len() - 4)) & !3;
                    let val = (rng.next() as u32).to_le_bytes();
                    mutated[off..off + 4].copy_from_slice(&val);
                }
            }
            3 => {
                let extra = 1 + (rng.next() as usize % 64);
                for _ in 0..extra {
                    mutated.push((rng.next() & 0xFF) as u8);
                }
            }
            4 => {
                if mutated.len() > 64 {
                    let start = 32 + (rng.next() as usize % (mutated.len() - 48));
                    let len = 1 + (rng.next() as usize % 16);
                    for b in &mut mutated[start..start + len] {
                        *b = 0;
                    }
                }
            }
            _ => {
                let other = &dxil_seeds[(case_idx + 3) % dxil_seeds.len()];
                if mutated.len() > 64 && other.len() > 64 {
                    let dst = 32 + (rng.next() as usize % (mutated.len() - 48));
                    let src = 32 + (rng.next() as usize % (other.len() - 48));
                    let len = 4 + (rng.next() as usize % 12);
                    mutated[dst..dst + len].copy_from_slice(&other[src..src + len]);
                }
            }
        }

        if let Ok(container) = parse_dxbc_container(&mutated) {
            if let Some(rts0) = container.chunks.iter().find(|c| c.fourcc == *b"RTS0") {
                if parse_rts0_payload(&rts0.payload).is_ok() {
                    refl_ok += 1;
                }
            }
            if extract_dxil_spirv_bindings_and_wg(&container).is_ok() {
                refl_ok += 1;
            }
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, "fuzz823", WaveTarget::Wave32, None)
            {
                lowered_ok += 1;
                let _ = validate_spirv(&lowered.spirv.words);
                if let Ok((opt, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                    opt_ok += 1;
                    let _ = validate_spirv(&opt);
                }
            }
        }
    }

    assert_eq!(spv_fuzz_cases, 200);
    assert_eq!(rts0_fuzz_cases, 200);
    assert!(
        refl_ok > 0 || lowered_ok > 0 || opt_ok > 0,
        "expected non-trivial fuzzer coverage (refl={refl_ok}, lowered={lowered_ok}, opt={opt_ok})"
    );
}
