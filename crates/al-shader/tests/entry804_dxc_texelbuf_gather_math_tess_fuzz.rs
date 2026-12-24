use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

use al_core::sha256;
use al_shader::cache::{
    compress_lz_bytes, crc32_ieee, decompress_lz_bytes, LocalShaderCache, ShaderCacheBytesKeyInput,
    ALSC_CODEC_LZ, ALSC_CODEC_RAW, DEFAULT_COMPILER_VERSION, MAX_ALZ1_DECOMPRESSED_BYTES,
};
use al_shader::dxbc::{
    encode_dxbc_rdef_chunk, lower_dxbc_to_spirv, parse_dxbc_container,
    parse_dxbc_signature_payload, parse_psv0_payload, parse_rdef_payload, DxbcConstantBufferDesc,
    DxbcResourceBindingDesc,
};
use al_shader::dxil::extract_dxil_spirv_bindings_and_wg;
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::tessellation::validate_tessellation_spirv;

// SPIR-V opcodes
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_FETCH: u16 = 95;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;

// SPIR-V capabilities
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

// Execution models
const EXEC_MODEL_TESS_CONTROL: u32 = 1;
const EXEC_MODEL_TESS_EVAL: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

// Execution modes
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_OUTPUT_LINE_STRIP: u32 = 28;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;

// Image dims & operands
const DIM_1D: u32 = 0;
const DIM_2D: u32 = 1;
const DIM_3D: u32 = 2;
const DIM_CUBE: u32 = 3;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x8;

// Decorations & builtins
const DEC_BUILT_IN: u32 = 11;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;

// All 11 real Microsoft DXC SM6.6 fixtures
const FIX_TYPED_TEXEL_CS: &[u8] = include_bytes!("fixtures/entry804/cs_6_6_typed_texel_buf.dxil");
const FIX_TYPED_TEXEL_PS: &[u8] = include_bytes!("fixtures/entry804/ps_6_6_typed_texel_buf.dxil");
const FIX_TEX_GATHER_PS: &[u8] = include_bytes!("fixtures/entry804/ps_6_6_tex_gather_offset.dxil");
const FIX_TEX_GATHER_CS: &[u8] = include_bytes!("fixtures/entry804/cs_6_6_tex_gather_offset.dxil");
const FIX_WAVE_QUAD_CS: &[u8] = include_bytes!("fixtures/entry804/cs_6_6_wave_quad_shuffle.dxil");
const FIX_WAVE_QUAD_MATH_PS: &[u8] = include_bytes!("fixtures/entry804/ps_6_6_wave_quad_math.dxil");
const FIX_GS_TRI_RT_VP: &[u8] = include_bytes!("fixtures/entry804/gs_6_6_tri_rt_vp.dxil");
const FIX_GS_LINE_RT_VP: &[u8] = include_bytes!("fixtures/entry804/gs_6_6_line_rt_vp.dxil");
const FIX_HS_QUAD_TESS: &[u8] = include_bytes!("fixtures/entry804/hs_6_6_quad_tess.dxil");
const FIX_DS_QUAD_TESS: &[u8] = include_bytes!("fixtures/entry804/ds_6_6_quad_tess.dxil");
const FIX_MATH_LIB_CS: &[u8] = include_bytes!("fixtures/entry804/cs_6_6_math_lib.dxil");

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

fn has_image_type(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry804_val");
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
        "[entry804] {name}: OK (unopt={}w -> opt={}w, bindings={}, insts {}->{})",
        lowered.spirv.words.len(),
        opt_words.len(),
        bindings.len(),
        stats.insts_before,
        stats.insts_after
    );
    opt_words
}

#[test]
fn entry804_dxc_typed_texel_buf_cs66_and_ps66() {
    for (name, bytes, stage, model) in [
        (
            "cs_6_6_typed_texel_buf",
            FIX_TYPED_TEXEL_CS,
            ShaderStage::Compute,
            EXEC_MODEL_GL_COMPUTE,
        ),
        (
            "ps_6_6_typed_texel_buf",
            FIX_TYPED_TEXEL_PS,
            ShaderStage::Fragment,
            EXEC_MODEL_FRAGMENT,
        ),
    ] {
        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        assert!(has_entry_model(&insts, model), "{name}: execution model");
        // TypedBuffer<T> / RWTypedBuffer<T> lower to StorageBuffer SSBOs with element-stride
        // addressing and component-count clamped loads/stores.
        assert!(
            count_op(&insts, OP_LOAD) >= 20,
            "{name}: expected typed buffer loads"
        );
        // Regression guard for Entry #804 typed_buffer_component_mask fix:
        // RWBuffer<int> (1 component) must emit 1 OpStore (not 4), plus 4 for RWBuffer<float4>.
        // In PS, SV_Target0 float4 adds 4 local accumulator stores + 1 output store (10 vs 13 pre-fix).
        let store_count = count_op(&insts, OP_STORE);
        let expected_stores = if stage == ShaderStage::Compute { 5 } else { 10 };
        assert_eq!(
            store_count, expected_stores,
            "{name}: expected exactly {expected_stores} OpStore"
        );
        assert!(has_op(&insts, OP_ATOMIC_I_ADD), "{name}: OpAtomicIAdd");
        assert!(has_op(&insts, OP_ATOMIC_U_MIN), "{name}: OpAtomicUMin");
        assert!(has_op(&insts, OP_ATOMIC_U_MAX), "{name}: OpAtomicUMax");
        assert!(
            has_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            "{name}: OpAtomicCompareExchange"
        );
    }
}

#[test]
fn entry804_dxc_tex_gather_offset_ps66_and_cs66() {
    let ps_spv = lower_and_validate(
        "ps_6_6_tex_gather_offset",
        FIX_TEX_GATHER_PS,
        ShaderStage::Fragment,
    );
    let ps_insts = decode_spv_insts(&ps_spv);
    assert!(has_entry_model(&ps_insts, EXEC_MODEL_FRAGMENT));
    assert!(has_image_type(&ps_insts, DIM_1D, 0), "PS Texture1D");
    assert!(has_image_type(&ps_insts, DIM_1D, 1), "PS Texture1DArray");
    assert!(has_image_type(&ps_insts, DIM_2D, 0), "PS Texture2D");
    assert!(has_image_type(&ps_insts, DIM_2D, 1), "PS Texture2DArray");
    assert!(
        has_image_type(&ps_insts, DIM_CUBE, 1),
        "PS TextureCubeArray"
    );
    assert!(has_image_type(&ps_insts, DIM_3D, 0), "PS Texture3D");
    assert!(has_cap(&ps_insts, CAP_SAMPLED_1D), "PS Sampled1D cap");
    assert!(
        has_cap(&ps_insts, CAP_SAMPLED_CUBE_ARRAY),
        "PS SampledCubeArray cap"
    );
    assert!(
        ps_insts.iter().any(|(op, ops)| {
            *op == OP_IMAGE_GATHER
                && ops
                    .get(5)
                    .is_some_and(|&mask| (mask & IMAGE_OPERAND_CONST_OFFSET) != 0)
        }),
        "PS OpImageGather must carry ConstOffset operand"
    );
    assert!(
        has_op(&ps_insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
        "PS SampleBias -> OpImageSampleImplicitLod"
    );
    assert!(
        has_op(&ps_insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
        "PS SampleLevel/Grad -> OpImageSampleExplicitLod"
    );
    assert!(
        count_op(&ps_insts, OP_IMAGE_FETCH) >= 4,
        "PS Load w/ offset"
    );
    assert!(
        count_op(&ps_insts, OP_IMAGE_GATHER) >= 16,
        "PS Gather R/G/B/A w/ 4-offset arrays (4x4=16)"
    );

    let cs_spv = lower_and_validate(
        "cs_6_6_tex_gather_offset",
        FIX_TEX_GATHER_CS,
        ShaderStage::Compute,
    );
    let cs_insts = decode_spv_insts(&cs_spv);
    assert!(has_entry_model(&cs_insts, EXEC_MODEL_GL_COMPUTE));
    assert!(has_image_type(&cs_insts, DIM_1D, 0), "CS Texture1D");
    assert!(has_image_type(&cs_insts, DIM_1D, 1), "CS Texture1DArray");
    assert!(has_image_type(&cs_insts, DIM_2D, 0), "CS Texture2D");
    assert!(has_image_type(&cs_insts, DIM_2D, 1), "CS Texture2DArray");
    assert!(
        has_image_type(&cs_insts, DIM_CUBE, 1),
        "CS TextureCubeArray"
    );
    assert!(has_image_type(&cs_insts, DIM_3D, 0), "CS Texture3D");
    assert!(
        cs_insts.iter().any(|(op, ops)| {
            *op == OP_IMAGE_GATHER
                && ops
                    .get(5)
                    .is_some_and(|&mask| (mask & IMAGE_OPERAND_CONST_OFFSET) != 0)
        }),
        "CS OpImageGather must carry ConstOffset operand"
    );
    assert!(
        has_op(&cs_insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
        "CS SampleLevel/Grad"
    );
    assert!(
        count_op(&cs_insts, OP_IMAGE_FETCH) >= 4,
        "CS Load w/ offset"
    );
    assert!(
        count_op(&cs_insts, OP_IMAGE_GATHER) >= 16,
        "CS Gather R/G/B/A w/ 4-offset arrays (4x4=16)"
    );
}

#[test]
fn entry804_dxc_wave_quad_shuffle_cs66_and_ps66() {
    for (name, bytes, stage, model) in [
        (
            "cs_6_6_wave_quad_shuffle",
            FIX_WAVE_QUAD_CS,
            ShaderStage::Compute,
            EXEC_MODEL_GL_COMPUTE,
        ),
        (
            "ps_6_6_wave_quad_math",
            FIX_WAVE_QUAD_MATH_PS,
            ShaderStage::Fragment,
            EXEC_MODEL_FRAGMENT,
        ),
    ] {
        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        assert!(has_entry_model(&insts, model), "{name}: execution model");
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM),
            "{name}: GroupNonUniform"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_VOTE),
            "{name}: GroupNonUniformVote"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{name}: GroupNonUniformArithmetic"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE),
            "{name}: GroupNonUniformShuffle"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{name}: GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{name}: WaveReadLaneAt dynamic -> OpGroupNonUniformShuffle"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_ALL_EQUAL),
            "{name}: WaveActiveAllEqual -> OpGroupNonUniformAllEqual"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MUL),
            "{name}: WavePrefixProduct(float) -> OpGroupNonUniformFMul"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_I_MUL),
            "{name}: WavePrefixProduct(int/uint) -> OpGroupNonUniformIMul"
        );
        assert!(
            count_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST) >= 4,
            "{name}: QuadReadLaneAt(0..3)"
        );
    }
}

#[test]
fn entry804_dxc_gs_multistream_rt_vp() {
    let tri_spv = lower_and_validate("gs_6_6_tri_rt_vp", FIX_GS_TRI_RT_VP, ShaderStage::Geometry);
    let tri_insts = decode_spv_insts(&tri_spv);
    assert!(has_entry_model(&tri_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&tri_insts, CAP_GEOMETRY));
    assert!(has_cap(&tri_insts, CAP_MULTI_VIEWPORT));
    assert!(has_exec_mode(&tri_insts, EXEC_MODE_TRIANGLES));
    assert!(has_exec_mode(&tri_insts, EXEC_MODE_OUTPUT_TRIANGLE_STRIP));
    assert!(has_builtin(&tri_insts, BUILTIN_LAYER));
    assert!(has_builtin(&tri_insts, BUILTIN_VIEWPORT_INDEX));
    assert!(has_op(&tri_insts, OP_EMIT_VERTEX));
    assert!(has_op(&tri_insts, OP_END_PRIMITIVE));

    let line_spv = lower_and_validate(
        "gs_6_6_line_rt_vp",
        FIX_GS_LINE_RT_VP,
        ShaderStage::Geometry,
    );
    let line_insts = decode_spv_insts(&line_spv);
    assert!(has_entry_model(&line_insts, EXEC_MODEL_GEOMETRY));
    assert!(has_cap(&line_insts, CAP_GEOMETRY));
    assert!(has_cap(&line_insts, CAP_MULTI_VIEWPORT));
    assert!(has_exec_mode(&line_insts, EXEC_MODE_OUTPUT_LINE_STRIP));
    assert!(has_builtin(&line_insts, BUILTIN_LAYER));
    assert!(has_builtin(&line_insts, BUILTIN_VIEWPORT_INDEX));
    assert!(has_op(&line_insts, OP_EMIT_VERTEX));
    assert!(has_op(&line_insts, OP_END_PRIMITIVE));
}

#[test]
fn entry804_dxc_quad_tess_hs_ds() {
    let hs_spv = lower_and_validate("hs_6_6_quad_tess", FIX_HS_QUAD_TESS, ShaderStage::Hull);
    let hs_insts = decode_spv_insts(&hs_spv);
    assert!(has_entry_model(&hs_insts, EXEC_MODEL_TESS_CONTROL));
    assert!(has_cap(&hs_insts, CAP_TESSELLATION));
    assert!(has_builtin(&hs_insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&hs_insts, BUILTIN_TESS_LEVEL_INNER));

    let hs_report = validate_tessellation_spirv(&hs_spv)
        .expect("validate_tessellation_spirv(hs_6_6_quad_tess)");
    assert_eq!(hs_report.output_vertices, Some(4), "HS OutputVertices=4");

    let ds_spv = lower_and_validate("ds_6_6_quad_tess", FIX_DS_QUAD_TESS, ShaderStage::Domain);
    let ds_insts = decode_spv_insts(&ds_spv);
    assert!(has_entry_model(&ds_insts, EXEC_MODEL_TESS_EVAL));
    assert!(has_cap(&ds_insts, CAP_TESSELLATION));
    assert!(has_exec_mode(&ds_insts, EXEC_MODE_QUADS));
    assert!(has_builtin(&ds_insts, BUILTIN_TESS_COORD));
    assert!(has_builtin(&ds_insts, BUILTIN_TESS_LEVEL_OUTER));
    assert!(has_builtin(&ds_insts, BUILTIN_TESS_LEVEL_INNER));
    validate_tessellation_spirv(&ds_spv).expect("validate_tessellation_spirv(ds_6_6_quad_tess)");
}

#[test]
fn entry804_dxc_math_lib_cs66() {
    let spv = lower_and_validate("cs_6_6_math_lib", FIX_MATH_LIB_CS, ShaderStage::Compute);
    let insts = decode_spv_insts(&spv);
    assert!(has_entry_model(&insts, EXEC_MODEL_GL_COMPUTE));
    assert!(
        spv.len() > 100,
        "expected non-trivial math library SPIR-V output"
    );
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

fn re_sign_alsc(buf: &mut [u8], update_crc: bool) {
    if buf.len() < 72 + 32 {
        return;
    }
    if update_crc {
        let payload = &buf[72..buf.len() - 32];
        let crc = crc32_ieee(payload);
        buf[64..68].copy_from_slice(&crc.to_le_bytes());
    }
    let body_len = buf.len() - 32;
    let digest = sha256(&buf[..body_len]);
    buf[body_len..].copy_from_slice(&digest);
}

#[test]
fn entry804_fuzz_1000_cache_link_interface_dxil_spvopt() {
    let fixtures: [&[u8]; 11] = [
        FIX_TYPED_TEXEL_CS,
        FIX_TYPED_TEXEL_PS,
        FIX_TEX_GATHER_PS,
        FIX_TEX_GATHER_CS,
        FIX_WAVE_QUAD_CS,
        FIX_WAVE_QUAD_MATH_PS,
        FIX_GS_TRI_RT_VP,
        FIX_GS_LINE_RT_VP,
        FIX_HS_QUAD_TESS,
        FIX_DS_QUAD_TESS,
        FIX_MATH_LIB_CS,
    ];

    // Seed a real ALSC v2 cache file on disk from FIX_TYPED_TEXEL_CS
    let tmp_cache_dir = std::env::temp_dir().join("al_shader_entry804_cache_fuzz");
    let _ = std::fs::remove_dir_all(&tmp_cache_dir);
    let cache = LocalShaderCache::new(&tmp_cache_dir).expect("create temp shader cache");
    let parsed_seed = parse_dxbc_container(FIX_TYPED_TEXEL_CS).expect("parse seed");
    let lowered_seed = lower_dxbc_to_spirv(&parsed_seed, "entry804_seed", WaveTarget::Wave32, None)
        .expect("lower seed");
    let key_in = ShaderCacheBytesKeyInput {
        source_tag: "entry804_seed",
        source_bytes: FIX_TYPED_TEXEL_CS,
        wave_target: WaveTarget::Wave32,
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: 0x10DE,
        device_id: 0x2684,
        driver_version: 1,
    };
    let (seed_key, seed_hex) = LocalShaderCache::compute_bytes_key(&key_in);
    let cached = cache
        .load_or_compile_bytes("entry804_seed", &key_in, None, || {
            let report = validate_spirv(&lowered_seed.spirv.words)?;
            Ok((
                lowered_seed.spirv.words.len(),
                lowered_seed.spirv.words.clone(),
                report,
            ))
        })
        .expect("populate ALSC v2 entry");
    assert!(!cached.cache_hit);
    let cached_hit = cache
        .load_or_compile_bytes("entry804_seed", &key_in, None, || {
            panic!("expected cache hit on second lookup")
        })
        .expect("hit ALSC v2 entry");
    assert!(cached_hit.cache_hit);

    let seed_alsc = std::fs::read(cache.entry_path(&seed_hex)).expect("read seed alsc file");
    let mut seed_raw_spv_bytes = Vec::with_capacity(lowered_seed.spirv.words.len() * 4);
    for &w in &lowered_seed.spirv.words {
        seed_raw_spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let seed_lz = compress_lz_bytes(&seed_raw_spv_bytes);

    // Harvest real PSV0, ISG1/OSG1/PSG1, and RDEF chunks from all 11 fixtures
    let mut seed_psv0: Vec<Vec<u8>> = Vec::new();
    let mut seed_sigs: Vec<(Vec<u8>, usize)> = Vec::new();
    let mut seed_rdef: Vec<Vec<u8>> = Vec::new();
    for fix in fixtures {
        if let Ok(c) = parse_dxbc_container(fix) {
            for ch in &c.chunks {
                match &ch.fourcc {
                    b"PSV0" => seed_psv0.push(ch.payload.clone()),
                    b"ISG1" | b"OSG1" | b"PSG1" => seed_sigs.push((ch.payload.clone(), 32)),
                    b"ISGN" | b"OSGN" | b"PCSG" => seed_sigs.push((ch.payload.clone(), 24)),
                    b"RDEF" => seed_rdef.push(ch.payload.clone()),
                    _ => {}
                }
            }
        }
    }
    if seed_rdef.is_empty() {
        let cb = DxbcConstantBufferDesc {
            name: "CB0".to_string(),
            buffer_type: 0,
            variables: 2,
            size_bytes: 64,
            flags: 0,
        };
        let rb = DxbcResourceBindingDesc {
            name: "bufF4".to_string(),
            shader_input_type: 4,
            return_type: 5,
            dimension: 1,
            num_samples: 0,
            bind_point: 0,
            bind_count: 1,
            flags: 0,
        };
        seed_rdef.push(encode_dxbc_rdef_chunk(
            &[cb],
            &[rb],
            0x0005,
            "Microsoft (R) HLSL Shader Compiler 10.1",
        ));
    }
    assert!(!seed_psv0.is_empty(), "expected PSV0 chunks from fixtures");
    assert!(
        !seed_sigs.is_empty(),
        "expected signature chunks from fixtures"
    );
    assert!(!seed_rdef.is_empty(), "expected RDEF seed");

    let mut rng = XorShift64(0xE804_C0DE_5EED_CAFE);
    let adversarial_u32s: [u32; 10] = [
        0,
        1,
        4,
        32,
        64,
        1024,
        0x7FFF_FFFF,
        0xFFFF_FFF0,
        0xFFFF_FFFE,
        u32::MAX,
    ];

    let mut ok_alsc = 0usize;
    let mut ok_lz = 0usize;
    let mut ok_psv0 = 0usize;
    let mut ok_sig = 0usize;
    let mut ok_rdef = 0usize;
    let mut ok_dxil_lower = 0usize;
    let mut ok_spv_opt = 0usize;
    let mut ok_refl = 0usize;
    let mut stages_seen: BTreeSet<String> = BTreeSet::new();

    for case in 0..1000usize {
        let mode = case % 6;
        let sub = case / 6;
        match mode {
            0 => {
                // ALSC v2 binary fuzzing (with optional CRC32 + SHA-256 re-signing)
                let mut buf = seed_alsc.clone();
                match sub % 8 {
                    0 => {}
                    1 => {
                        let n = 1 + rng.next_usize(5);
                        for _ in 0..n {
                            let idx = rng.next_usize(buf.len());
                            buf[idx] ^= (rng.next_u64() as u8) | 1;
                        }
                    }
                    2 => {
                        let off = [4, 40, 52, 56, 60, 64, 68][rng.next_usize(7)];
                        let val = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        re_sign_alsc(&mut buf, false);
                    }
                    3 => {
                        let payload_len = buf.len() - 72 - 32;
                        let idx = 72 + rng.next_usize(payload_len);
                        buf[idx] ^= (rng.next_u64() as u8) | 1;
                        re_sign_alsc(&mut buf, true);
                    }
                    4 => {
                        let codec = [ALSC_CODEC_RAW, ALSC_CODEC_LZ, 3, u32::MAX][rng.next_usize(4)];
                        buf[60..64].copy_from_slice(&codec.to_le_bytes());
                        re_sign_alsc(&mut buf, true);
                    }
                    5 => {
                        let new_len = rng.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                    6 => {
                        let idx = 8 + rng.next_usize(32);
                        buf[idx] ^= 0x40;
                        re_sign_alsc(&mut buf, true);
                    }
                    _ => {
                        let len = rng.next_usize(200);
                        buf = (0..len).map(|_| rng.next_u64() as u8).collect();
                    }
                }
                if LocalShaderCache::decode_verified_alsc_bytes(&buf, &seed_key).is_ok() {
                    ok_alsc += 1;
                }
            }
            1 => {
                // ALZ1 LZ77 decompressor fuzzing
                let mut stream = seed_lz.clone();
                let expected = match sub % 6 {
                    0 => seed_raw_spv_bytes.len(),
                    1 => {
                        let idx = rng.next_usize(stream.len());
                        stream[idx] ^= (rng.next_u64() as u8) | 1;
                        seed_raw_spv_bytes.len()
                    }
                    2 => {
                        let new_len = rng.next_usize(stream.len());
                        stream.truncate(new_len);
                        seed_raw_spv_bytes.len()
                    }
                    3 => MAX_ALZ1_DECOMPRESSED_BYTES + 1 + rng.next_usize(1024),
                    4 => usize::MAX,
                    _ => {
                        let len = rng.next_usize(96);
                        stream = (0..len).map(|_| rng.next_u64() as u8).collect();
                        rng.next_usize(1024)
                    }
                };
                if decompress_lz_bytes(&stream, expected).is_ok() {
                    ok_lz += 1;
                }
            }
            2 => {
                // PSV0 reflection fuzzing
                let mut buf = seed_psv0[rng.next_usize(seed_psv0.len())].clone();
                match sub % 5 {
                    0 => {}
                    1 => {
                        let n = 1 + rng.next_usize(4);
                        for _ in 0..n {
                            let idx = rng.next_usize(buf.len());
                            buf[idx] ^= (rng.next_u64() as u8) | 1;
                        }
                    }
                    2 => {
                        if buf.len() >= 8 {
                            let off = rng.next_usize(buf.len() / 4) * 4;
                            let val = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    3 => {
                        let new_len = rng.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                    _ => {
                        let len = rng.next_usize(192);
                        buf = (0..len).map(|_| rng.next_u64() as u8).collect();
                    }
                }
                if parse_psv0_payload(&buf).is_ok() {
                    ok_psv0 += 1;
                }
            }
            3 => {
                // Signature / interface chunk fuzzing (ISG1 / OSG1 / PSG1) + RDEF
                let (orig, stride) = &seed_sigs[rng.next_usize(seed_sigs.len())];
                let mut buf = orig.clone();
                match sub % 4 {
                    0 => {}
                    1 => {
                        if buf.len() >= 8 {
                            let off = if rng.next_usize(2) == 0 { 0 } else { 4 };
                            let val = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    2 => {
                        let new_len = rng.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                    _ => {
                        let n = 1 + rng.next_usize(4);
                        for _ in 0..n {
                            let idx = rng.next_usize(buf.len());
                            buf[idx] ^= (rng.next_u64() as u8) | 1;
                        }
                    }
                }
                if parse_dxbc_signature_payload(&buf, *stride).is_ok() {
                    ok_sig += 1;
                }
                if !seed_rdef.is_empty() {
                    let mut rbuf = seed_rdef[rng.next_usize(seed_rdef.len())].clone();
                    if sub % 3 == 1 && !rbuf.is_empty() {
                        let idx = rng.next_usize(rbuf.len());
                        rbuf[idx] ^= 0x55;
                    }
                    if parse_rdef_payload(&rbuf).is_ok() {
                        ok_rdef += 1;
                    }
                } else {
                    let len = rng.next_usize(128);
                    let rbuf: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
                    if parse_rdef_payload(&rbuf).is_ok() {
                        ok_rdef += 1;
                    }
                }
            }
            _ => {
                // Full DXIL -> SPIR-V -> spv_opt + reflection fuzzing on real SM6.6 binaries
                let mut buf = fixtures[rng.next_usize(fixtures.len())].to_vec();
                match sub % 6 {
                    0 => {
                        // Clean real SM6.6 binary baseline
                    }
                    1 => {
                        // Bit-flip in payload (outside DXBC header magic)
                        if buf.len() > 36 {
                            let n = 1 + rng.next_usize(3);
                            for _ in 0..n {
                                let idx = 32 + rng.next_usize(buf.len() - 32);
                                buf[idx] ^= 1u8 << (rng.next_usize(8));
                            }
                        }
                    }
                    2 => {
                        // Truncate at arbitrary byte boundary
                        let new_len = rng.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                    3 => {
                        // Corrupt DXBC container chunk count / total size
                        if buf.len() >= 36 {
                            let off = [24, 28, 32][rng.next_usize(3)];
                            let val = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    4 => {
                        // Bit-flip inside the DXIL bitcode region specifically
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
                    if extract_dxil_spirv_bindings_and_wg(&parsed).is_ok() {
                        ok_refl += 1;
                    }
                    if let Ok(lowered) =
                        lower_dxbc_to_spirv(&parsed, "fuzz_entry804", WaveTarget::Wave32, None)
                    {
                        ok_dxil_lower += 1;
                        stages_seen.insert(format!("{:?}", lowered.stage));
                        let _ = validate_spirv(&lowered.spirv.words);
                        if let Ok((opt_words, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                            ok_spv_opt += 1;
                            let _ = validate_spirv(&opt_words);
                        }
                    }
                }
            }
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_cache_dir);
    eprintln!(
        "[entry804_fuzz_1000] 1000/1000 cases complete (0 panics): ok_alsc={ok_alsc}, ok_lz={ok_lz}, ok_psv0={ok_psv0}, ok_sig={ok_sig}, ok_rdef={ok_rdef}, ok_refl={ok_refl}, ok_dxil_lower={ok_dxil_lower}, ok_spv_opt={ok_spv_opt}, stages={stages_seen:?}"
    );
    assert!(ok_alsc > 0 && ok_lz > 0 && ok_psv0 > 0 && ok_sig > 0);
    assert!(ok_refl > 0 && ok_dxil_lower > 0 && ok_spv_opt > 0);
    assert!(
        stages_seen.len() >= 4,
        "expected >=4 distinct shader stages exercised, got {stages_seen:?}"
    );
}
