//! Entry #818 integration tests:
//! 1. 10 real Microsoft DXC SM6.6 fixtures covering AAA shader paths:
//!    - `ps_6_6` `GatherCmp` / `GatherCmpRed` / `SampleCmp` on `Texture2D` & `Texture2DArray`
//!      with integer offsets + `NonUniformResourceIndex`.
//!    - `cs_6_6` `RWTexture2DArray` & `RWTexture3D` typed UAV load/store (`float4`, `uint`,
//!      `unorm float4`) + `GetDimensions`.
//!    - `cs_6_6` `AppendStructuredBuffer` / `ConsumeStructuredBuffer` + `RWStructuredBuffer`
//!      `IncrementCounter` / `DecrementCounter` across multiple register spaces.
//!    - `ps_6_6` Dual-Source Blending (`SV_Target0`/`SV_Target1`) + `EvaluateAttributeSnapped` /
//!      `EvaluateAttributeCentroid` / `EvaluateAttributeAtSample` + `SV_IsFrontFace`.
//!    - `cs_6_6` SM6.6 DP4a packed integer dot products (`dot4add_u8packed`, `dot4add_i8packed`,
//!      `dot2add`) + `pack_u8`/`pack_s8`/`unpack_s8s32`/`unpack_u8u32`.
//!    - `cs_6_6` SM6.5+ `WaveMatch` + `WaveMultiPrefixSum` + `WaveMultiPrefixBitOr` +
//!      `WaveMultiPrefixProduct` + `WaveMultiPrefixCountBits`.
//!    - `as_6_6` + `ms_6_6` + `ps_6_6` Amplification -> Mesh -> Pixel with `SV_CullPrimitive` +
//!      `SV_ViewportArrayIndex` + per-primitive `nointerpolation` attributes.
//!    - `cs_6_6` 64-bit integer atomics (`InterlockedAdd64`, `InterlockedMin64`,
//!      `InterlockedMax64`, `InterlockedAnd64`, `InterlockedOr64`, `InterlockedXor64`,
//!      `InterlockedCompareExchange64`) on `RWByteAddressBuffer` & `RWTexture2D<uint64_t>`.
//! 2. Both unoptimized and `spv_opt`-optimized SPIR-V validated with internal `validate_spirv`
//!    and real external Khronos `spirv-val --target-env vulkan1.3`.
//! 3. 1,000-case deterministic fuzzer mutating real DXIL and lowered SPIR-V modules through
//!    lowering, `spv_opt`, and validator with zero panics.

use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_IMAGE: u16 = 25;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

// SPIR-V capabilities
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution models
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution modes
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Decorations & BuiltIns
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_LOCATION: u32 = 30;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const DEC_NON_UNIFORM: u32 = 5300;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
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

fn has_op_with_int_width(insts: &[(u16, Vec<u32>)], target_op: u16, width: u32) -> bool {
    let mut matching_types = Vec::new();
    for (op, ops) in insts {
        if *op == OP_TYPE_INT && ops.get(1).copied() == Some(width) {
            if let Some(&ty_id) = ops.first() {
                matching_types.push(ty_id);
            }
        }
    }
    insts.iter().any(|(op, ops)| {
        *op == target_op && ops.first().is_some_and(|ty| matching_types.contains(ty))
    })
}

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn has_decoration_val(insts: &[(u16, Vec<u32>)], dec: u32, val: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(dec) && ops.get(2).copied() == Some(val)
    })
}

fn has_image_type(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
    // OpTypeImage: result_id, sampled_type, dim, depth, arrayed, ms, sampled, format
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
    })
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry818_val");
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
        .join("entry818")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()))
}

struct LoweredFixture {
    pre_insts: Vec<(u16, Vec<u32>)>,
    opt_insts: Vec<(u16, Vec<u32>)>,
    wg: [u32; 3],
    binding_count: usize,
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
        binding_count: bindings.len(),
    }
}

#[test]
fn entry818_dxc_gathercmp_samplecmp_offset_nonuniform() {
    let ps = lower_and_validate_fixture("ps_6_6_gathercmp_samplecmp_offset_nonuniform.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps.pre_insts, CAP_SHADER_NON_UNIFORM));
    assert!(has_decoration(&ps.pre_insts, DEC_NON_UNIFORM));
    // Dim::2D = 1, non-arrayed = 0 and arrayed = 1
    assert!(has_image_type(&ps.pre_insts, 1, 0));
    assert!(has_image_type(&ps.pre_insts, 1, 1));
    assert!(
        count_op(&ps.pre_insts, OP_IMAGE_DREF_GATHER) >= 4,
        "expected >= 4 OpImageDrefGather ops"
    );
    assert!(
        count_op(&ps.pre_insts, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD)
            + count_op(&ps.pre_insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD)
            >= 2,
        "expected >= 2 SampleCmp ops"
    );
    assert!(ps.binding_count >= 4);
}

#[test]
fn entry818_dxc_rwtex2darr_rwtex3d_typed_getdims() {
    let cs = lower_and_validate_fixture("cs_6_6_rwtex2darr_rwtex3d_typed_getdims.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [4, 4, 2]);
    // Dim::2D = 1 arrayed = 1, Dim::3D = 2 arrayed = 0
    assert!(has_image_type(&cs.pre_insts, 1, 1));
    assert!(has_image_type(&cs.pre_insts, 2, 0));
    assert!(count_op(&cs.pre_insts, OP_IMAGE_QUERY_SIZE) >= 2);
    assert!(count_op(&cs.pre_insts, OP_IMAGE_READ) >= 4);
    assert!(count_op(&cs.pre_insts, OP_IMAGE_WRITE) >= 4);
    assert!(cs.binding_count >= 4);
}

#[test]
fn entry818_dxc_append_consume_counters_multispaces() {
    let cs = lower_and_validate_fixture("cs_6_6_append_consume_counters_multispaces.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_I_ADD));
    assert!(has_decoration_val(&cs.pre_insts, DEC_DESCRIPTOR_SET, 0));
    assert!(cs.binding_count >= 5);
}

#[test]
fn entry818_dxc_dual_source_eval_attr_frontface() {
    let ps = lower_and_validate_fixture("ps_6_6_dual_source_eval_attr_frontface.dxil");
    assert!(has_entry_model(&ps.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_cap(&ps.pre_insts, CAP_INTERPOLATION_FUNCTION));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_FRONT_FACING));
    assert!(has_builtin(&ps.pre_insts, BUILTIN_SAMPLE_ID));
    assert!(has_decoration_val(&ps.pre_insts, DEC_LOCATION, 0));
    assert!(has_decoration_val(&ps.pre_insts, DEC_LOCATION, 1));
}

#[test]
fn entry818_dxc_dp4a_dot2add_pack_unpack() {
    let cs = lower_and_validate_fixture("cs_6_6_dp4a_dot2add_pack_unpack.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_FLOAT16));
    assert!(has_cap(&cs.pre_insts, CAP_INT16));
    assert!(has_op(&cs.pre_insts, OP_BIT_FIELD_S_EXTRACT));
    assert!(has_op(&cs.pre_insts, OP_BIT_FIELD_U_EXTRACT));
    assert!(cs.binding_count >= 2);
}

#[test]
fn entry818_dxc_wavematch_multiprefix() {
    let cs = lower_and_validate_fixture("cs_6_6_wavematch_multiprefix.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_INT64));
    assert!(
        has_cap(&cs.pre_insts, CAP_GROUP_NON_UNIFORM_BALLOT)
            || has_cap(&cs.pre_insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
        "expected GroupNonUniform capability for WaveMatch / WaveMultiPrefix"
    );
    assert!(
        has_op_with_int_width(&cs.pre_insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, 64),
        "expected 64-bit OpGroupNonUniformBroadcastFirst for WaveMatch(uint64_t)"
    );
    assert!(cs.binding_count >= 2);
}

#[test]
fn entry818_dxc_as_ms_ps_mesh_cull_viewport_perprim() {
    let as_mod = lower_and_validate_fixture("as_6_6_meshlet_cull_dispatch.dxil");
    assert!(has_entry_model(&as_mod.opt_insts, EXEC_MODEL_TASK_EXT));
    assert!(has_cap(&as_mod.pre_insts, CAP_MESH_SHADING_EXT));
    assert!(has_op(&as_mod.pre_insts, OP_EMIT_MESH_TASKS_EXT));
    assert_eq!(as_mod.wg, [32, 1, 1]);

    let ms_mod = lower_and_validate_fixture("ms_6_6_cullprim_viewport_perprim.dxil");
    assert!(has_entry_model(&ms_mod.opt_insts, EXEC_MODEL_MESH_EXT));
    assert!(has_cap(&ms_mod.pre_insts, CAP_MESH_SHADING_EXT));
    assert!(has_exec_mode(
        &ms_mod.pre_insts,
        EXEC_MODE_OUTPUT_TRIANGLES_EXT
    ));
    assert!(has_op(&ms_mod.pre_insts, OP_SET_MESH_OUTPUTS_EXT));
    assert!(has_builtin(&ms_mod.pre_insts, BUILTIN_POSITION));
    assert!(has_builtin(&ms_mod.pre_insts, BUILTIN_VIEWPORT_INDEX));
    assert!(has_builtin(&ms_mod.pre_insts, BUILTIN_CULL_PRIMITIVE_EXT));
    assert!(has_decoration(&ms_mod.pre_insts, DEC_PER_PRIMITIVE_EXT));
    assert_eq!(ms_mod.wg, [32, 1, 1]);

    let ps_mod = lower_and_validate_fixture("ps_6_6_mesh_perprim_viewport.dxil");
    assert!(has_entry_model(&ps_mod.opt_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_builtin(&ps_mod.pre_insts, BUILTIN_VIEWPORT_INDEX));
    assert!(has_decoration(&ps_mod.pre_insts, DEC_FLAT));
}

#[test]
fn entry818_dxc_atomic64_bab_rwtex2d() {
    let cs = lower_and_validate_fixture("cs_6_6_atomic64_bab_rwtex2d.dxil");
    assert!(has_entry_model(&cs.opt_insts, EXEC_MODEL_GL_COMPUTE));
    assert_eq!(cs.wg, [64, 1, 1]);
    assert!(has_cap(&cs.pre_insts, CAP_INT64));
    assert!(has_cap(&cs.pre_insts, CAP_INT64_ATOMICS));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_I_ADD));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_U_MIN));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_U_MAX));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_AND));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_OR));
    assert!(has_op(&cs.pre_insts, OP_ATOMIC_XOR));
    assert!(
        has_op(&cs.pre_insts, OP_ATOMIC_COMPARE_EXCHANGE)
            || has_op(&cs.pre_insts, OP_ATOMIC_EXCHANGE)
    );
    assert!(cs.binding_count >= 3);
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
fn entry818_fuzz_1000_dxil_spirv_opt_validator() {
    let fixture_names = [
        "ps_6_6_gathercmp_samplecmp_offset_nonuniform.dxil",
        "cs_6_6_rwtex2darr_rwtex3d_typed_getdims.dxil",
        "cs_6_6_append_consume_counters_multispaces.dxil",
        "ps_6_6_dual_source_eval_attr_frontface.dxil",
        "cs_6_6_dp4a_dot2add_pack_unpack.dxil",
        "cs_6_6_wavematch_multiprefix.dxil",
        "as_6_6_meshlet_cull_dispatch.dxil",
        "ms_6_6_cullprim_viewport_perprim.dxil",
        "ps_6_6_mesh_perprim_viewport.dxil",
        "cs_6_6_atomic64_bab_rwtex2d.dxil",
    ];
    let dxil_seeds: Vec<Vec<u8>> = fixture_names.iter().map(|n| load_fixture(n)).collect();

    let mut spv_seeds: Vec<Vec<u32>> = Vec::new();
    for (idx, seed) in dxil_seeds.iter().enumerate() {
        if let Ok(container) = parse_dxbc_container(seed) {
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, fixture_names[idx], WaveTarget::Wave32, None)
            {
                spv_seeds.push(lowered.spirv.words);
            }
        }
    }
    assert_eq!(
        spv_seeds.len(),
        fixture_names.len(),
        "expected all {} fixtures to lower to SPIR-V seeds",
        fixture_names.len()
    );

    let mut rng = XorShift64(0xE818_2026_CAFE_BABEu64);
    let mut lowered_ok = 0usize;
    let mut opt_ok = 0usize;
    let mut refl_ok = 0usize;
    let mut spv_fuzz_cases = 0usize;

    for case_idx in 0..1000usize {
        if case_idx % 5 == 0 {
            spv_fuzz_cases += 1;
            let mut spv = spv_seeds[(case_idx / 5) % spv_seeds.len()].clone();
            let spv_mode = (rng.next() % 4) as u32;
            match spv_mode {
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

        let seed = &dxil_seeds[case_idx % dxil_seeds.len()];
        let mut mutated = seed.clone();
        let mode = (rng.next() % 6) as u32;
        match mode {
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
                let new_len = (rng.next() as usize) % (mutated.len().max(1));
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
            if extract_dxil_spirv_bindings_and_wg(&container).is_ok() {
                refl_ok += 1;
            }
            if let Ok(lowered) =
                lower_dxbc_to_spirv(&container, "fuzz818", WaveTarget::Wave32, None)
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
    assert!(
        refl_ok > 0 || lowered_ok > 0 || opt_ok > 0,
        "expected non-trivial fuzzer coverage (refl={refl_ok}, lowered={lowered_ok}, opt={opt_ok})"
    );
}
