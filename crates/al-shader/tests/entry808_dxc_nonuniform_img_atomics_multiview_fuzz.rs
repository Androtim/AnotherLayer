use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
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
const OP_KILL: u16 = 252;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_BEGIN_INVOCATION_INTERLOCK_EXT: u16 = 5364;
const OP_END_INVOCATION_INTERLOCK_EXT: u16 = 5365;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;

// SPIR-V capabilities
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_MULTI_VIEW: u32 = 4439;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT: u32 = 5378;

// Execution models
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Execution modes
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Decorations & builtins
const DEC_BUILT_IN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_NON_UNIFORM: u32 = 5300;

const BUILTIN_HELPER_INVOCATION: u32 = 23;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_VIEW_INDEX: u32 = 4440;

// All 10 real Microsoft DXC SM6.6 fixtures
const FIX_NONUNIFORM_CS: &[u8] = include_bytes!("fixtures/entry808/cs_6_6_nonuniform_arrays.dxil");
const FIX_NONUNIFORM_PS: &[u8] = include_bytes!("fixtures/entry808/ps_6_6_nonuniform_arrays.dxil");
const FIX_IMG_ATOMICS_CS: &[u8] = include_bytes!("fixtures/entry808/cs_6_6_image_atomics.dxil");
const FIX_IMG_ATOMICS_PS: &[u8] = include_bytes!("fixtures/entry808/ps_6_6_image_atomics.dxil");
const FIX_HELPER_QUAD_PS: &[u8] =
    include_bytes!("fixtures/entry808/ps_6_6_helper_quad_discard.dxil");
const FIX_MULTIVIEW_VS: &[u8] = include_bytes!("fixtures/entry808/vs_6_6_multiview_interp.dxil");
const FIX_MULTIVIEW_PS: &[u8] = include_bytes!("fixtures/entry808/ps_6_6_multiview_interp.dxil");
const FIX_3D_STENCIL_CS: &[u8] =
    include_bytes!("fixtures/entry808/cs_6_6_3d_stencil_transpose.dxil");
const FIX_MULTI_TLAS_CS: &[u8] =
    include_bytes!("fixtures/entry808/cs_6_6_multi_tlas_rayquery.dxil");
const FIX_MULTI_TLAS_PS: &[u8] =
    include_bytes!("fixtures/entry808/ps_6_6_multi_tlas_rayquery.dxil");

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

fn has_decoration(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry808_val");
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
        .unwrap_or_else(|e| panic!("{name} (unopt): internal validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "unopt", &lowered.spirv.words);

    let (opt_words, stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{name} (opt): internal validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "opt", &opt_words);

    let (refl_stage, _wg, bindings) = extract_dxil_spirv_bindings_and_wg(&parsed)
        .unwrap_or_else(|e| panic!("{name}: extract_dxil_spirv_bindings_and_wg failed: {e:?}"));
    assert_eq!(
        refl_stage, expected_stage,
        "{name}: reflection stage mismatch"
    );

    eprintln!(
        "[entry808] {name}: OK (unopt={}w -> opt={}w, bindings={}, insts {}->{})",
        lowered.spirv.words.len(),
        opt_words.len(),
        bindings.len(),
        stats.insts_before,
        stats.insts_after
    );
    opt_words
}

#[test]
fn entry808_nonuniform_resource_index_arrays_cs_and_ps() {
    for (name, bytes, stage, model) in [
        (
            "cs_6_6_nonuniform_arrays",
            FIX_NONUNIFORM_CS,
            ShaderStage::Compute,
            EXEC_MODEL_GL_COMPUTE,
        ),
        (
            "ps_6_6_nonuniform_arrays",
            FIX_NONUNIFORM_PS,
            ShaderStage::Fragment,
            EXEC_MODEL_FRAGMENT,
        ),
    ] {
        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        assert!(has_entry_model(&insts, model), "{name}: wrong entry model");
        assert!(
            has_cap(&insts, CAP_SHADER_NON_UNIFORM),
            "{name}: missing ShaderNonUniform capability"
        );
        assert!(
            has_decoration(&insts, DEC_NON_UNIFORM),
            "{name}: missing NonUniform decoration on dynamic resource array index"
        );
        // Regression check: SamplerState[] with NonUniformResourceIndex must emit OpTypeRuntimeArray %OpTypeSampler
        let sampler_ty_id = insts
            .iter()
            .find_map(|(op, ops)| (*op == OP_TYPE_SAMPLER).then(|| ops[0]))
            .unwrap_or_else(|| panic!("{name}: missing OpTypeSampler"));
        let has_sampler_rt_array = insts
            .iter()
            .any(|(op, ops)| *op == OP_TYPE_RUNTIME_ARRAY && ops.get(1) == Some(&sampler_ty_id));
        assert!(
            has_sampler_rt_array,
            "{name}: expected OpTypeRuntimeArray of OpTypeSampler for dynamic SamplerState[]"
        );
        // Regression check: non-ROV PS with structured/raw buffers must NOT emit spurious pixel interlock
        assert!(
            !has_cap(&insts, CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT),
            "{name}: unexpected FragmentShaderPixelInterlockEXT on non-ROV shader"
        );
        assert!(
            !has_op(&insts, OP_BEGIN_INVOCATION_INTERLOCK_EXT)
                && !has_op(&insts, OP_END_INVOCATION_INTERLOCK_EXT),
            "{name}: unexpected invocation interlock ops on non-ROV shader"
        );
    }
}

#[test]
fn entry808_image_atomics_cs_and_ps() {
    for (name, bytes, stage, model) in [
        (
            "cs_6_6_image_atomics",
            FIX_IMG_ATOMICS_CS,
            ShaderStage::Compute,
            EXEC_MODEL_GL_COMPUTE,
        ),
        (
            "ps_6_6_image_atomics",
            FIX_IMG_ATOMICS_PS,
            ShaderStage::Fragment,
            EXEC_MODEL_FRAGMENT,
        ),
    ] {
        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        assert!(has_entry_model(&insts, model), "{name}: wrong entry model");
        assert!(
            count_op(&insts, OP_IMAGE_TEXEL_POINTER) >= 10,
            "{name}: expected >=10 OpImageTexelPointer ops, got {}",
            count_op(&insts, OP_IMAGE_TEXEL_POINTER)
        );
        for (op, op_name) in [
            (OP_ATOMIC_I_ADD, "OpAtomicIAdd"),
            (OP_ATOMIC_U_MIN, "OpAtomicUMin"),
            (OP_ATOMIC_U_MAX, "OpAtomicUMax"),
            (OP_ATOMIC_S_MIN, "OpAtomicSMin"),
            (OP_ATOMIC_S_MAX, "OpAtomicSMax"),
            (OP_ATOMIC_AND, "OpAtomicAnd"),
            (OP_ATOMIC_OR, "OpAtomicOr"),
            (OP_ATOMIC_XOR, "OpAtomicXor"),
            (OP_ATOMIC_EXCHANGE, "OpAtomicExchange"),
            (OP_ATOMIC_COMPARE_EXCHANGE, "OpAtomicCompareExchange"),
        ] {
            assert!(has_op(&insts, op), "{name}: missing {op_name}");
        }
        // Check 2D, 3D, and 2DArray image types present
        let has_2d = insts.iter().any(|(op, ops)| {
            *op == OP_TYPE_IMAGE && ops.get(2) == Some(&1) && ops.get(4) == Some(&0)
        });
        let has_3d = insts.iter().any(|(op, ops)| {
            *op == OP_TYPE_IMAGE && ops.get(2) == Some(&2) && ops.get(4) == Some(&0)
        });
        let has_2da = insts.iter().any(|(op, ops)| {
            *op == OP_TYPE_IMAGE && ops.get(2) == Some(&1) && ops.get(4) == Some(&1)
        });
        assert!(
            has_2d && has_3d && has_2da,
            "{name}: expected 2D, 3D, and 2DArray storage images"
        );
    }
}

#[test]
fn entry808_helper_lane_quad_derivatives_discard_ps() {
    let spv = lower_and_validate(
        "ps_6_6_helper_quad_discard",
        FIX_HELPER_QUAD_PS,
        ShaderStage::Fragment,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_entry_model(&insts, EXEC_MODEL_FRAGMENT));
    assert!(
        has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
        "missing GroupNonUniformQuad capability"
    );
    assert!(
        has_op(&insts, OP_DPDX) || has_op(&insts, OP_DPDX_COARSE),
        "missing OpDPdx / OpDPdxCoarse"
    );
    assert!(
        has_op(&insts, OP_DPDY) || has_op(&insts, OP_DPDY_COARSE),
        "missing OpDPdy / OpDPdyCoarse"
    );
    assert!(
        has_op(&insts, OP_FWIDTH)
            || (count_op(&insts, OP_DPDX_COARSE) + count_op(&insts, OP_DPDY_COARSE) >= 4),
        "missing fwidth / coarse derivatives"
    );
    assert!(
        count_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP) >= 3,
        "expected >=3 OpGroupNonUniformQuadSwap instructions"
    );
    assert!(
        has_op(&insts, OP_DEMOTE_TO_HELPER_INVOCATION) || has_op(&insts, OP_KILL),
        "expected discard (OpDemoteToHelperInvocation or OpKill)"
    );
    assert!(
        has_op(&insts, OP_IS_HELPER_INVOCATION_EXT)
            || has_builtin(&insts, BUILTIN_HELPER_INVOCATION),
        "expected IsHelperLane lowering (OpIsHelperInvocationEXT or BuiltIn HelperInvocation)"
    );
    // Regression check: PS with RWStructuredBuffer (shader_flags bit 4 = 0x10) must NOT emit ROV pixel interlock
    assert!(
        !has_cap(&insts, CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT),
        "unexpected FragmentShaderPixelInterlockEXT on non-ROV pixel shader"
    );
    assert!(
        !has_op(&insts, OP_BEGIN_INVOCATION_INTERLOCK_EXT)
            && !has_op(&insts, OP_END_INVOCATION_INTERLOCK_EXT),
        "unexpected OpBegin/EndInvocationInterlockEXT on non-ROV pixel shader"
    );
}

#[test]
fn entry808_multiview_vr_and_interpolation_modifiers_vs_ps() {
    let vs_spv = lower_and_validate(
        "vs_6_6_multiview_interp",
        FIX_MULTIVIEW_VS,
        ShaderStage::Vertex,
    );
    let vs_insts = decode_spv_insts(&vs_spv);
    assert!(has_entry_model(&vs_insts, EXEC_MODEL_VERTEX));
    assert!(
        has_cap(&vs_insts, CAP_MULTI_VIEW),
        "vs: missing MultiView capability"
    );
    assert!(
        has_builtin(&vs_insts, BUILTIN_VERTEX_INDEX),
        "vs: missing VertexIndex"
    );
    assert!(
        has_builtin(&vs_insts, BUILTIN_INSTANCE_INDEX),
        "vs: missing InstanceIndex"
    );
    assert!(
        has_builtin(&vs_insts, BUILTIN_VIEW_INDEX),
        "vs: missing ViewIndex"
    );

    let ps_spv = lower_and_validate(
        "ps_6_6_multiview_interp",
        FIX_MULTIVIEW_PS,
        ShaderStage::Fragment,
    );
    let ps_insts = decode_spv_insts(&ps_spv);
    assert!(has_entry_model(&ps_insts, EXEC_MODEL_FRAGMENT));
    assert!(
        has_cap(&ps_insts, CAP_MULTI_VIEW),
        "ps: missing MultiView capability"
    );
    assert!(
        has_builtin(&ps_insts, BUILTIN_VIEW_INDEX),
        "ps: missing ViewIndex"
    );
    assert!(
        has_decoration(&ps_insts, DEC_FLAT),
        "ps: missing Flat decoration"
    );
    assert!(
        has_decoration(&ps_insts, DEC_NO_PERSPECTIVE),
        "ps: missing NoPerspective decoration"
    );
    assert!(
        has_decoration(&ps_insts, DEC_CENTROID),
        "ps: missing Centroid decoration"
    );
    assert!(
        has_decoration(&ps_insts, DEC_SAMPLE),
        "ps: missing Sample decoration"
    );
    assert!(
        has_cap(&ps_insts, CAP_SAMPLE_RATE_SHADING),
        "ps: missing SampleRateShading capability"
    );
}

#[test]
fn entry808_3d_compute_stencil_and_tiled_transpose_cs() {
    let spv = lower_and_validate(
        "cs_6_6_3d_stencil_transpose",
        FIX_3D_STENCIL_CS,
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    let has_local_4x4x4 = insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1) == Some(&EXEC_MODE_LOCAL_SIZE)
            && ops.get(2) == Some(&4)
            && ops.get(3) == Some(&4)
            && ops.get(4) == Some(&4)
    });
    assert!(has_local_4x4x4, "expected LocalSize(4, 4, 4)");
    assert!(
        has_builtin(&insts, BUILTIN_WORKGROUP_ID),
        "missing WorkgroupId"
    );
    assert!(
        has_builtin(&insts, BUILTIN_LOCAL_INVOCATION_ID),
        "missing LocalInvocationId"
    );
    assert!(
        has_builtin(&insts, BUILTIN_GLOBAL_INVOCATION_ID),
        "missing GlobalInvocationId"
    );
    assert!(
        has_builtin(&insts, BUILTIN_LOCAL_INVOCATION_INDEX),
        "missing LocalInvocationIndex"
    );
    assert!(
        has_op(&insts, OP_CONTROL_BARRIER),
        "missing OpControlBarrier for GroupMemoryBarrierWithGroupSync"
    );
}

#[test]
fn entry808_multi_tlas_rayquery_cs_and_ps() {
    for (name, bytes, stage, model) in [
        (
            "cs_6_6_multi_tlas_rayquery",
            FIX_MULTI_TLAS_CS,
            ShaderStage::Compute,
            EXEC_MODEL_GL_COMPUTE,
        ),
        (
            "ps_6_6_multi_tlas_rayquery",
            FIX_MULTI_TLAS_PS,
            ShaderStage::Fragment,
            EXEC_MODEL_FRAGMENT,
        ),
    ] {
        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        assert!(has_entry_model(&insts, model), "{name}: wrong entry model");
        assert!(
            has_cap(&insts, CAP_RAY_QUERY_KHR),
            "{name}: missing RayQueryKHR capability"
        );
        assert!(
            count_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR) >= 2,
            "{name}: expected >=2 OpRayQueryInitializeKHR for multi-TLAS"
        );
        assert!(
            count_op(&insts, OP_RAY_QUERY_PROCEED_KHR) >= 2,
            "{name}: expected >=2 OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_TERMINATE_KHR),
            "{name}: missing OpRayQueryTerminateKHR (Abort)"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
            "{name}: missing OpRayQueryGetIntersectionTypeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR),
            "{name}: missing OpRayQueryConfirmIntersectionKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR),
            "{name}: missing OpRayQueryGenerateIntersectionKHR"
        );
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

#[test]
fn entry808_fuzz_1000_spirv_spvopt_and_dxil_pipeline() {
    let fixtures: [&[u8]; 10] = [
        FIX_NONUNIFORM_CS,
        FIX_NONUNIFORM_PS,
        FIX_IMG_ATOMICS_CS,
        FIX_IMG_ATOMICS_PS,
        FIX_HELPER_QUAD_PS,
        FIX_MULTIVIEW_VS,
        FIX_MULTIVIEW_PS,
        FIX_3D_STENCIL_CS,
        FIX_MULTI_TLAS_CS,
        FIX_MULTI_TLAS_PS,
    ];

    // Pre-lower all 10 valid real DXC fixtures to valid SPIR-V seeds for SPIR-V / spv_opt fuzzing.
    let mut spv_seeds: Vec<Vec<u32>> = Vec::with_capacity(fixtures.len());
    for (idx, fx) in fixtures.iter().enumerate() {
        let parsed = parse_dxbc_container(fx).expect("seed parse_dxbc_container");
        let lowered =
            lower_dxbc_to_spirv(&parsed, &format!("seed808_{idx}"), WaveTarget::Wave32, None)
                .expect("seed lower_dxbc_to_spirv");
        spv_seeds.push(lowered.spirv.words);
    }

    let adversarial_u32s: [u32; 12] = [
        0,
        1,
        4,
        5,
        0x0723_0203,
        0x0001_0000,
        0x0001_FFFF,
        0xFFFF_0000,
        0x7FFF_FFFF,
        0x8000_0000,
        u32::MAX - 1,
        u32::MAX,
    ];

    let mut rng = XorShift64(0x0808_50F0_CAFE_BABEu64);
    let mut ok_spv_val = 0usize;
    let mut ok_spv_opt = 0usize;
    let mut ok_dxil_lower = 0usize;
    let mut ok_dxil_opt = 0usize;
    let mut stages_seen = BTreeSet::new();

    for case in 0..1000usize {
        if case % 2 == 0 {
            // 500 cases: mutate valid real DXC SPIR-V binaries and run validate_spirv + optimize_spirv_with_stats
            let mut words = spv_seeds[rng.next_usize(spv_seeds.len())].clone();
            let sub = (case / 2) % 8;
            match sub {
                0 => {
                    // Clean seed baseline
                }
                1 => {
                    // Corrupt a random instruction header word (opcode or word count)
                    if words.len() > 6 {
                        let idx = 5 + rng.next_usize(words.len() - 5);
                        words[idx] ^= (rng.next_u64() as u32) | 1;
                    }
                }
                2 => {
                    // Corrupt SPIR-V header (magic, version, bound, schema)
                    let off = rng.next_usize(5.min(words.len()));
                    words[off] = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                }
                3 => {
                    // Truncate SPIR-V stream at arbitrary word boundary
                    let new_len = rng.next_usize(words.len());
                    words.truncate(new_len);
                }
                4 => {
                    // Inject zero or huge word-count instruction mid-stream
                    if words.len() > 8 {
                        let idx = 5 + rng.next_usize(words.len() - 5);
                        words[idx] = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                    }
                }
                5 => {
                    // Swap two payload words to create malformed SSA/CFG references
                    if words.len() > 10 {
                        let a = 5 + rng.next_usize(words.len() - 5);
                        let b = 5 + rng.next_usize(words.len() - 5);
                        words.swap(a, b);
                    }
                }
                6 => {
                    // Duplicate a short slice of words (duplicate ID definitions / blocks)
                    if words.len() > 12 {
                        let start = 5 + rng.next_usize(words.len() - 10);
                        let chunk = words[start..start + 4].to_vec();
                        words.extend_from_slice(&chunk);
                    }
                }
                _ => {
                    // Pure random u32 word stream with valid magic header
                    let len = 5 + rng.next_usize(64);
                    words = Vec::with_capacity(len);
                    words.push(0x0723_0203);
                    words.push(0x0001_0600);
                    words.push(0);
                    words.push(1 + (rng.next_u64() as u32 % 128));
                    words.push(0);
                    for _ in 5..len {
                        words.push(rng.next_u64() as u32);
                    }
                }
            }

            if validate_spirv(&words).is_ok() {
                ok_spv_val += 1;
            }
            if let Ok((opt_words, _)) = optimize_spirv_with_stats(words) {
                ok_spv_opt += 1;
                let _ = validate_spirv(&opt_words);
            }
        } else {
            // 500 cases: mutate real DXC SM6.6 binaries and run full DXIL -> SPIR-V -> spv_opt -> validate
            let mut buf = fixtures[rng.next_usize(fixtures.len())].to_vec();
            let sub = (case / 2) % 6;
            match sub {
                0 => {
                    // Clean real SM6.6 fixture
                }
                1 => {
                    // Flip 1..3 bits in payload after DXBC header
                    if buf.len() > 36 {
                        let n = 1 + rng.next_usize(3);
                        for _ in 0..n {
                            let idx = 32 + rng.next_usize(buf.len() - 32);
                            buf[idx] ^= 1u8 << rng.next_usize(8);
                        }
                    }
                }
                2 => {
                    // Truncate at arbitrary byte boundary
                    let new_len = rng.next_usize(buf.len());
                    buf.truncate(new_len);
                }
                3 => {
                    // Corrupt DXBC container header fields
                    if buf.len() >= 36 {
                        let off = [24, 28, 32][rng.next_usize(3)];
                        let val = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
                4 => {
                    // Bit-flip inside DXIL bitcode body
                    if buf.len() > 128 {
                        let idx = 64 + rng.next_usize(buf.len() - 64);
                        buf[idx] ^= (rng.next_u64() as u8) | 1;
                    }
                }
                _ => {
                    // Pure random bytes
                    let len = rng.next_usize(256);
                    buf = (0..len).map(|_| rng.next_u64() as u8).collect();
                }
            }

            if let Ok(parsed) = parse_dxbc_container(&buf) {
                let _ = extract_dxil_spirv_bindings_and_wg(&parsed);
                if let Ok(lowered) =
                    lower_dxbc_to_spirv(&parsed, "fuzz_entry808", WaveTarget::Wave32, None)
                {
                    ok_dxil_lower += 1;
                    stages_seen.insert(format!("{:?}", lowered.stage));
                    let _ = validate_spirv(&lowered.spirv.words);
                    if let Ok((opt_words, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                        ok_dxil_opt += 1;
                        let _ = validate_spirv(&opt_words);
                    }
                }
            }
        }
    }

    eprintln!(
        "[entry808_fuzz_1000] 1000/1000 cases complete (0 panics): ok_spv_val={ok_spv_val}, ok_spv_opt={ok_spv_opt}, ok_dxil_lower={ok_dxil_lower}, ok_dxil_opt={ok_dxil_opt}, stages={stages_seen:?}"
    );
    assert!(ok_spv_val > 0 && ok_spv_opt > 0);
    assert!(ok_dxil_lower > 0 && ok_dxil_opt > 0);
    assert!(
        stages_seen.len() >= 3,
        "expected >=3 distinct shader stages exercised, got {stages_seen:?}"
    );
}
