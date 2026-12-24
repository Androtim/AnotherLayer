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
use al_shader::dxil::{
    extract_dxil_spirv_bindings_and_wg, lower_dxil_container_to_spirv_with_options,
    DxilLowerOptions,
};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_IMAGE: u16 = 25;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;

// SPIR-V capabilities
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

// Execution modes / decorations / builtins / image dims
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_INDEX: u32 = 32;

const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

const DIM_2D: u32 = 1;
const DIM_3D: u32 = 2;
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

fn has_local_size(insts: &[(u16, Vec<u32>)], x: u32, y: u32, z: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE
            && ops.get(1).copied() == Some(EXEC_MODE_LOCAL_SIZE)
            && ops.get(2).copied() == Some(x)
            && ops.get(3).copied() == Some(y)
            && ops.get(4).copied() == Some(z)
    })
}

fn has_image_type(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
    })
}

fn has_dec(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn has_dec_val(insts: &[(u16, Vec<u32>)], dec: u32, val: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1).copied() == Some(dec) && ops.get(2).copied() == Some(val)
    })
}

fn builtin_var_id(insts: &[(u16, Vec<u32>)], bi: u32) -> Option<u32> {
    insts.iter().find_map(|(op, ops)| {
        if *op == OP_DECORATE
            && ops.get(1).copied() == Some(DEC_BUILTIN)
            && ops.get(2).copied() == Some(bi)
        {
            ops.first().copied()
        } else {
            None
        }
    })
}

fn var_has_dec(insts: &[(u16, Vec<u32>)], id: u32, dec: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.first().copied() == Some(id) && ops.get(1).copied() == Some(dec)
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry784_val");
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
fn entry784_dxc_matrix_layouts() {
    let fixtures: &[(&str, &[u8], ShaderStage, usize)] = &[
        (
            "vs_6_6_mat_rowmajor",
            include_bytes!("fixtures/entry784/vs_6_6_mat_rowmajor.dxil"),
            ShaderStage::Vertex,
            2, // CameraCB (b0) + gInstances (t0)
        ),
        (
            "vs_6_6_mat_colmajor",
            include_bytes!("fixtures/entry784/vs_6_6_mat_colmajor.dxil"),
            ShaderStage::Vertex,
            2,
        ),
        (
            "cs_6_6_mat_rowmajor",
            include_bytes!("fixtures/entry784/cs_6_6_mat_rowmajor.dxil"),
            ShaderStage::Compute,
            3, // GlobalMats (b0) + gIn (t0) + gOut (u0)
        ),
        (
            "cs_6_6_mat_colmajor",
            include_bytes!("fixtures/entry784/cs_6_6_mat_colmajor.dxil"),
            ShaderStage::Compute,
            3,
        ),
    ];

    for &(name, bytes, stage, min_bindings) in fixtures {
        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        if stage == ShaderStage::Compute {
            assert!(
                has_local_size(&insts, 64, 1, 1),
                "{name}: expected LocalSize(64,1,1)"
            );
        }
        let parsed = parse_dxbc_container(bytes).expect("parse container");
        let (refl_stage, wg, bindings) =
            extract_dxil_spirv_bindings_and_wg(&parsed).expect("extract bindings");
        assert_eq!(refl_stage, stage, "{name}: reflection stage mismatch");
        if stage == ShaderStage::Compute {
            assert_eq!(wg, [64, 1, 1], "{name}: reflection workgroup mismatch");
        }
        assert!(
            bindings.len() >= min_bindings,
            "{name}: expected >= {min_bindings} bindings, got {}",
            bindings.len()
        );
    }
}

#[test]
fn entry784_dxc_wave_quad_dynamic() {
    let cs_spv = lower_and_validate(
        "cs_6_6_wave_quad_dynamic",
        include_bytes!("fixtures/entry784/cs_6_6_wave_quad_dynamic.dxil"),
        ShaderStage::Compute,
    );
    let cs_insts = decode_spv_insts(&cs_spv);
    assert!(has_cap(&cs_insts, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&cs_insts, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_cap(&cs_insts, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(has_op(&cs_insts, OP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&cs_insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
    assert!(builtin_var_id(&cs_insts, BUILTIN_SUBGROUP_SIZE).is_some());
    assert!(builtin_var_id(&cs_insts, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID).is_some());
    assert!(has_local_size(&cs_insts, 64, 1, 1));

    let ps_spv = lower_and_validate(
        "ps_6_6_wave_quad_dynamic",
        include_bytes!("fixtures/entry784/ps_6_6_wave_quad_dynamic.dxil"),
        ShaderStage::Fragment,
    );
    let ps_insts = decode_spv_insts(&ps_spv);
    assert!(has_cap(&ps_insts, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&ps_insts, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_cap(&ps_insts, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(has_op(&ps_insts, OP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&ps_insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));

    // Vulkan 1.3 VUID-StandaloneSpirv-Flat-04744 regression guard:
    // SubgroupSize and SubgroupLocalInvocationId in Fragment shaders must have Flat decoration.
    let sub_size_id =
        builtin_var_id(&ps_insts, BUILTIN_SUBGROUP_SIZE).expect("SubgroupSize builtin");
    let sub_lane_id = builtin_var_id(&ps_insts, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
        .expect("SubgroupLocalInvocationId builtin");
    assert!(
        var_has_dec(&ps_insts, sub_size_id, DEC_FLAT),
        "Fragment SubgroupSize must be decorated Flat"
    );
    assert!(
        var_has_dec(&ps_insts, sub_lane_id, DEC_FLAT),
        "Fragment SubgroupLocalInvocationId must be decorated Flat"
    );
}

#[test]
fn entry784_dxc_rwtex3d_2darr_atomics() {
    let spv = lower_and_validate(
        "cs_6_6_rwtex3d_2darr_atomics",
        include_bytes!("fixtures/entry784/cs_6_6_rwtex3d_2darr_atomics.dxil"),
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_local_size(&insts, 4, 4, 4));
    assert!(
        has_image_type(&insts, DIM_3D, 0),
        "expected RWTexture3D (Dim 3D, arrayed=0)"
    );
    assert!(
        has_image_type(&insts, DIM_2D, 1),
        "expected RWTexture2DArray (Dim 2D, arrayed=1)"
    );
    assert!(count_op(&insts, OP_ATOMIC_I_ADD) >= 2);
    assert!(count_op(&insts, OP_ATOMIC_U_MAX) >= 2);
    assert!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE) >= 2);
    assert!(has_op(&insts, OP_IMAGE_QUERY_SIZE));
}

#[test]
fn entry784_dxc_texcube_gather_bias_lod() {
    let spv = lower_and_validate(
        "ps_6_6_texcube_gather_bias_lod",
        include_bytes!("fixtures/entry784/ps_6_6_texcube_gather_bias_lod.dxil"),
        ShaderStage::Fragment,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_image_type(&insts, DIM_CUBE, 0), "expected TextureCube");
    assert!(
        count_op(&insts, OP_IMAGE_GATHER) >= 4,
        "expected GatherRed/Green/Blue/Alpha (4 OpImageGather)"
    );
    assert!(
        has_op(&insts, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
        "expected SampleBias -> OpImageSampleImplicitLod"
    );
    assert!(has_cap(&insts, CAP_IMAGE_QUERY));
    assert!(
        has_op(&insts, OP_IMAGE_QUERY_LOD),
        "expected CalculateLevelOfDetailUnclamped -> OpImageQueryLod"
    );
}

#[test]
fn entry784_dxc_dualsrc_interp_sysvals() {
    let bytes = include_bytes!("fixtures/entry784/ps_6_6_dualsrc_interp_sysvals.dxil");

    // 1. Standard MRT lowering (Location 0 + Location 1)
    let mrt_spv = lower_and_validate(
        "ps_6_6_dualsrc_interp_sysvals_mrt",
        bytes,
        ShaderStage::Fragment,
    );
    let mrt_insts = decode_spv_insts(&mrt_spv);
    assert!(
        has_dec(&mrt_insts, DEC_FLAT),
        "expected nointerpolation -> Flat"
    );
    assert!(
        has_dec(&mrt_insts, DEC_NO_PERSPECTIVE),
        "expected noperspective -> NoPerspective"
    );
    assert!(
        has_dec(&mrt_insts, DEC_CENTROID),
        "expected centroid -> Centroid"
    );
    assert!(has_dec(&mrt_insts, DEC_SAMPLE), "expected sample -> Sample");
    assert!(
        builtin_var_id(&mrt_insts, BUILTIN_FRONT_FACING).is_some(),
        "expected SV_IsFrontFace -> FrontFacing"
    );
    assert!(
        builtin_var_id(&mrt_insts, BUILTIN_PRIMITIVE_ID).is_some(),
        "expected SV_PrimitiveID -> PrimitiveId"
    );

    // 2. Dual-source blending lowering (Location 0 Index 0 + Location 0 Index 1)
    let parsed = parse_dxbc_container(bytes).expect("parse dualsrc container");
    let opts = DxilLowerOptions {
        dual_source_blending: true,
    };
    let ds = lower_dxil_container_to_spirv_with_options(
        &parsed,
        "ps_6_6_dualsrc_interp_sysvals_ds",
        WaveTarget::Wave32,
        opts,
        None,
    )
    .expect("dual-source lowering succeeds");
    validate_spirv(&ds.spirv.words).expect("internal validate_spirv(ds raw)");
    run_external_spirv_val("ps_6_6_dualsrc_interp_sysvals_ds", "raw", &ds.spirv.words);

    let (ds_opt, _) =
        optimize_spirv_with_stats(ds.spirv.words.clone()).expect("optimize dual-source SPIR-V");
    validate_spirv(&ds_opt).expect("internal validate_spirv(ds opt)");
    run_external_spirv_val("ps_6_6_dualsrc_interp_sysvals_ds", "opt", &ds_opt);

    let ds_insts = decode_spv_insts(&ds_opt);
    assert!(
        has_dec_val(&ds_insts, DEC_INDEX, 0),
        "dual-source SV_Target0 must have Index 0"
    );
    assert!(
        has_dec_val(&ds_insts, DEC_INDEX, 1),
        "dual-source SV_Target1 must have Index 1"
    );
}

#[test]
fn entry784_dxc_nested_cbuf_dyn_structbuf() {
    let bytes = include_bytes!("fixtures/entry784/cs_6_6_nested_cbuf_dyn_structbuf.dxil");
    let spv = lower_and_validate(
        "cs_6_6_nested_cbuf_dyn_structbuf",
        bytes,
        ShaderStage::Compute,
    );
    let insts = decode_spv_insts(&spv);
    assert!(has_local_size(&insts, 64, 1, 1));
    assert!(
        has_op(&insts, OP_ARRAY_LENGTH),
        "expected StructuredBuffer::GetDimensions -> OpArrayLength"
    );
    let parsed = parse_dxbc_container(bytes).expect("parse container");
    let (stage, wg, bindings) =
        extract_dxil_spirv_bindings_and_wg(&parsed).expect("extract bindings");
    assert_eq!(stage, ShaderStage::Compute);
    assert_eq!(wg, [64, 1, 1]);
    assert!(bindings.len() >= 3);
}

#[test]
fn entry784_alsc_v2_real_dxil_cache_roundtrip_and_tamper_guards() {
    let bytes = include_bytes!("fixtures/entry784/ps_6_6_texcube_gather_bias_lod.dxil");
    let spv_words = lower_and_validate(
        "ps_6_6_texcube_gather_bias_lod_cache",
        bytes,
        ShaderStage::Fragment,
    );
    let validation = validate_spirv(&spv_words).expect("validate_spirv");

    let dir = std::env::temp_dir().join(format!("al_shader_entry784_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = LocalShaderCache::new(&dir).expect("create cache");

    let key_in = ShaderCacheBytesKeyInput {
        source_tag: "dxil-entry784-texcube",
        source_bytes: bytes,
        wave_target: WaveTarget::Wave32,
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 566_000,
    };
    let (key_digest, _) = LocalShaderCache::compute_bytes_key(&key_in);

    let cold = cache
        .load_or_compile_bytes("texcube_cache", &key_in, None, || {
            Ok((spv_words.len(), spv_words.clone(), validation))
        })
        .expect("cold compile");
    assert!(!cold.cache_hit);
    assert_eq!(cold.spirv_words, spv_words);
    assert_eq!(cold.compression_codec, ALSC_CODEC_LZ);

    let warm = cache
        .load_or_compile_bytes("texcube_cache", &key_in, None, || {
            panic!("warm cache hit must not recompile")
        })
        .expect("warm hit");
    assert!(warm.cache_hit);
    assert_eq!(warm.spirv_words, spv_words);

    // In-memory ALSC v2 encode/decode parity
    let encoded = LocalShaderCache::encode_alsc_entry_bytes(&key_digest, 128, 42, &spv_words);
    let decoded = LocalShaderCache::decode_verified_alsc_bytes(&encoded, &key_digest)
        .expect("in-memory ALSC decode");
    assert_eq!(decoded.spirv_words, spv_words);
    assert_eq!(decoded.rdna2_insn_count, 128);
    assert_eq!(decoded.compile_us, 42);

    // Wrong key must be rejected
    let mut wrong_key = key_digest;
    wrong_key[0] ^= 0xFF;
    assert!(LocalShaderCache::decode_verified_alsc_bytes(&encoded, &wrong_key).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[derive(Clone, Copy)]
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

fn re_sign_alsc(buf: &mut [u8], fix_payload_crc: bool) {
    if buf.len() <= 72 + 32 {
        return;
    }
    let body_end = buf.len() - 32;
    if fix_payload_crc {
        let payload_crc = crc32_ieee(&buf[72..body_end]);
        buf[68..72].copy_from_slice(&payload_crc.to_le_bytes());
    }
    let digest = sha256(&buf[..body_end]);
    buf[body_end..].copy_from_slice(&digest);
}

#[test]
fn entry784_fuzz_1000_alsc_cache_lz_and_reflection() {
    let fixture_slices: &[&[u8]] = &[
        include_bytes!("fixtures/entry784/vs_6_6_mat_rowmajor.dxil"),
        include_bytes!("fixtures/entry784/cs_6_6_wave_quad_dynamic.dxil"),
        include_bytes!("fixtures/entry784/cs_6_6_rwtex3d_2darr_atomics.dxil"),
        include_bytes!("fixtures/entry784/ps_6_6_texcube_gather_bias_lod.dxil"),
        include_bytes!("fixtures/entry784/ps_6_6_dualsrc_interp_sysvals.dxil"),
        include_bytes!("fixtures/entry784/cs_6_6_nested_cbuf_dyn_structbuf.dxil"),
    ];

    // Seed real SPIR-V -> ALSC v2 entry + real ALZ1 stream
    let seed_spv = lower_and_validate("fuzz_seed_spv", fixture_slices[3], ShaderStage::Fragment);
    let seed_key = sha256(b"entry784-fuzz-alsc-key");
    let seed_alsc = LocalShaderCache::encode_alsc_entry_bytes(&seed_key, 64, 123, &seed_spv);
    let mut seed_raw_spv_bytes = Vec::with_capacity(seed_spv.len() * 4);
    for &w in &seed_spv {
        seed_raw_spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let seed_lz = compress_lz_bytes(&seed_raw_spv_bytes);

    // Seed real RDEF reflection payload
    let seed_rdef = encode_dxbc_rdef_chunk(
        &[
            DxbcConstantBufferDesc {
                name: "CameraCB".to_owned(),
                buffer_type: 0,
                variables: 3,
                size_bytes: 192,
                flags: 0,
            },
            DxbcConstantBufferDesc {
                name: "NestedTableCB".to_owned(),
                buffer_type: 0,
                variables: 2,
                size_bytes: 1040,
                flags: 0,
            },
        ],
        &[
            DxbcResourceBindingDesc {
                name: "gEnv".to_owned(),
                shader_input_type: 2,
                return_type: 5,
                dimension: 9,
                num_samples: 0,
                bind_point: 0,
                bind_count: 1,
                flags: 0,
            },
            DxbcResourceBindingDesc {
                name: "gSamp".to_owned(),
                shader_input_type: 3,
                return_type: 0,
                dimension: 0,
                num_samples: 0,
                bind_point: 0,
                bind_count: 1,
                flags: 0,
            },
        ],
        0xFFFF,
        "Microsoft (R) HLSL Shader Compiler 10.1",
    );

    // Extract real PSV0 and ISG1/OSG1 chunks from our real DXC fixtures
    let mut seed_psv0: Vec<Vec<u8>> = Vec::new();
    let mut seed_sigs: Vec<(Vec<u8>, usize)> = Vec::new();
    for &fx in fixture_slices {
        let parsed = parse_dxbc_container(fx).expect("seed container parses");
        for ch in &parsed.chunks {
            match &ch.fourcc {
                b"PSV0" => seed_psv0.push(ch.payload.clone()),
                b"ISG1" | b"OSG1" => seed_sigs.push((ch.payload.clone(), 32)),
                _ => {}
            }
        }
    }
    assert!(!seed_psv0.is_empty());
    assert!(!seed_sigs.is_empty());

    let mut rng = XorShift64(0xE784_2026_CAFE_BABE);
    let mut ok_alsc = 0usize;
    let mut ok_lz = 0usize;
    let mut ok_rdef = 0usize;
    let mut ok_psv0 = 0usize;
    let mut ok_sig = 0usize;
    let mut ok_container = 0usize;

    let adversarial_u32s: &[u32] = &[
        0,
        1,
        4,
        16,
        32,
        64,
        255,
        4096,
        0x00FF_FFFF,
        0x7FFF_FFFF,
        0x8000_0000,
        u32::MAX - 1,
        u32::MAX,
    ];

    for case in 0..1000usize {
        let mode = case % 6;
        let sub = case / 6;
        match mode {
            0 => {
                // ALSC v2 binary fuzzing (with optional SHA-256 + CRC32 re-signing to penetrate deeper!)
                let mut buf = seed_alsc.clone();
                let strat = sub % 9;
                match strat {
                    0 => {
                        // Clean valid entry baseline
                    }
                    1 => {
                        // Flip random bytes without re-signing
                        let n = 1 + rng.next_usize(6);
                        for _ in 0..n {
                            let idx = rng.next_usize(buf.len());
                            buf[idx] ^= (rng.next_u64() as u8) | 1;
                        }
                    }
                    2 => {
                        // Mutate header fields (word_count, stored_len, codec, crc32) and re-sign SHA-256
                        let field_off = [4, 40, 52, 56, 60, 64, 68][rng.next_usize(7)];
                        let val = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                        buf[field_off..field_off + 4].copy_from_slice(&val.to_le_bytes());
                        re_sign_alsc(&mut buf, false);
                    }
                    3 => {
                        // Mutate compressed LZ payload and re-sign both payload CRC32 and SHA-256
                        let payload_len = buf.len() - 72 - 32;
                        let idx = 72 + rng.next_usize(payload_len);
                        buf[idx] ^= (rng.next_u64() as u8) | 1;
                        re_sign_alsc(&mut buf, true);
                    }
                    4 => {
                        // Flip codec between RAW and LZ (or invalid tag) and re-sign
                        let codec = [ALSC_CODEC_RAW, ALSC_CODEC_LZ, 2, u32::MAX][rng.next_usize(4)];
                        buf[60..64].copy_from_slice(&codec.to_le_bytes());
                        re_sign_alsc(&mut buf, true);
                    }
                    5 => {
                        // Truncate at arbitrary boundary
                        let new_len = rng.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                    6 => {
                        // Append trailing garbage
                        let extra = 1 + rng.next_usize(64);
                        for _ in 0..extra {
                            buf.push(rng.next_u64() as u8);
                        }
                    }
                    7 => {
                        // Mutate key digest
                        let idx = 8 + rng.next_usize(32);
                        buf[idx] ^= 0x80;
                        re_sign_alsc(&mut buf, true);
                    }
                    _ => {
                        // Pure random bytes
                        let len = rng.next_usize(256);
                        buf = (0..len).map(|_| rng.next_u64() as u8).collect();
                    }
                }
                if LocalShaderCache::decode_verified_alsc_bytes(&buf, &seed_key).is_ok() {
                    ok_alsc += 1;
                }
            }
            1 => {
                // ALZ1 LZ77 decompressor fuzzing with adversarial expected_len values
                let mut stream = seed_lz.clone();
                let expected = match sub % 7 {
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
                    3 => {
                        // Adversarial oversized expected_len
                        MAX_ALZ1_DECOMPRESSED_BYTES + 1 + rng.next_usize(4096)
                    }
                    4 => usize::MAX,
                    5 => rng.next_usize(32),
                    _ => {
                        let len = rng.next_usize(128);
                        stream = (0..len).map(|_| rng.next_u64() as u8).collect();
                        rng.next_usize(2048)
                    }
                };
                if decompress_lz_bytes(&stream, expected).is_ok() {
                    ok_lz += 1;
                }
            }
            2 => {
                // RDEF reflection binary fuzzing (including RD11 header + adversarial strides/counts)
                let mut buf = seed_rdef.clone();
                match sub % 6 {
                    0 => {}
                    1 => {
                        if buf.len() >= 28 {
                            let off = [0, 4, 8, 12, 16, 24][rng.next_usize(6)];
                            let val = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    2 => {
                        // Inject RD11 header signature + adversarial rb_stride
                        if buf.len() < 60 {
                            buf.resize(60, 0);
                        }
                        buf[16..20].copy_from_slice(&0x0001_0501u32.to_le_bytes());
                        buf[28..32].copy_from_slice(b"RD11");
                        let stride = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                        buf[40..44].copy_from_slice(&stride.to_le_bytes());
                    }
                    3 => {
                        let n = 1 + rng.next_usize(5);
                        for _ in 0..n {
                            let idx = rng.next_usize(buf.len());
                            buf[idx] ^= (rng.next_u64() as u8) | 1;
                        }
                    }
                    4 => {
                        let new_len = rng.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                    _ => {
                        let len = rng.next_usize(256);
                        buf = (0..len).map(|_| rng.next_u64() as u8).collect();
                    }
                }
                if parse_rdef_payload(&buf).is_ok() {
                    ok_rdef += 1;
                }
            }
            3 => {
                // PSV0 reflection fuzzing on real Entry #784 PSV0 chunks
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
                            let off = (rng.next_usize(buf.len() / 4)) * 4;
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
            4 => {
                // Signature reflection fuzzing (ISG1/OSG1/ISGN/OSGN)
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
                        let n = 1 + rng.next_usize(5);
                        for _ in 0..n {
                            let idx = rng.next_usize(buf.len());
                            buf[idx] ^= (rng.next_u64() as u8) | 1;
                        }
                    }
                }
                if parse_dxbc_signature_payload(&buf, *stride).is_ok() {
                    ok_sig += 1;
                }
            }
            _ => {
                // Full DXBC/DXIL container + reflection binding extraction fuzzing
                let mut buf = fixture_slices[rng.next_usize(fixture_slices.len())].to_vec();
                match sub % 5 {
                    0 => {}
                    1 => {
                        let n = 1 + rng.next_usize(6);
                        for _ in 0..n {
                            let idx = rng.next_usize(buf.len());
                            buf[idx] ^= (rng.next_u64() as u8) | 1;
                        }
                    }
                    2 => {
                        let new_len = rng.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                    3 => {
                        if buf.len() >= 36 {
                            let off = [24, 28, 32][rng.next_usize(3)];
                            let val = adversarial_u32s[rng.next_usize(adversarial_u32s.len())];
                            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    _ => {
                        let len = rng.next_usize(256);
                        buf = (0..len).map(|_| rng.next_u64() as u8).collect();
                    }
                }
                if let Ok(parsed) = parse_dxbc_container(&buf) {
                    ok_container += 1;
                    let _ = extract_dxil_spirv_bindings_and_wg(&parsed);
                }
            }
        }
    }

    eprintln!(
        "[entry784_fuzz_1000] 1000/1000 cases completed with 0 panics (ok_alsc={ok_alsc}, ok_lz={ok_lz}, ok_rdef={ok_rdef}, ok_psv0={ok_psv0}, ok_sig={ok_sig}, ok_container={ok_container})"
    );
    assert!(
        ok_alsc > 0 && ok_lz > 0 && ok_rdef > 0 && ok_psv0 > 0 && ok_sig > 0 && ok_container > 0
    );
}
