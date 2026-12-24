use std::path::PathBuf;
use std::process::Command;

use al_shader::dxbc::{
    build_dxbc_container, build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc,
    build_m8_compute_mad_dxbc, encode_dxbc_rdef_chunk, encode_dxbc_signature_chunk,
    lower_dxbc_to_spirv, parse_dxbc_container, parse_sm5_program, DxbcConstantBufferDesc,
    DxbcResourceBindingDesc,
};
use al_shader::ir::ShaderStage;
use al_shader::passes::WaveTarget;
use al_shader::sm5_spirv::{extract_dxbc_spirv_bindings, extract_dxbc_workgroup_size};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_IMAGE: u16 = 25;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;

// SPIR-V capabilities
const CAP_FLOAT16: u32 = 9;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

// SPIR-V decorations & execution modes
const DECO_NON_UNIFORM: u32 = 5300;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// SPIR-V Dim values for OpTypeImage
const DIM_2D: u32 = 1;
const DIM_3D: u32 = 2;

const MAX_FUZZ_SPIRV_WORDS: usize = 4 * 1024 * 1024;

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

fn has_deco(insts: &[(u16, Vec<u32>)], deco: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(deco))
}

fn has_extension(insts: &[(u16, Vec<u32>)], expected: &str) -> bool {
    insts.iter().any(|(op, ops)| {
        if *op != OP_EXTENSION {
            return false;
        }
        let mut bytes = Vec::with_capacity(ops.len() * 4);
        for &w in ops {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        std::str::from_utf8(&bytes[..nul]).ok() == Some(expected)
    })
}

fn has_float_width(insts: &[(u16, Vec<u32>)], width: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1).copied() == Some(width))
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

fn has_image_dim(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32) -> bool {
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry778_val");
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

fn lower_and_audit(name: &str, bytes: &[u8], expected_stage: ShaderStage) -> (Vec<u32>, Vec<u32>) {
    let parsed = parse_dxbc_container(bytes)
        .unwrap_or_else(|e| panic!("{name}: parse_dxbc_container failed: {e:?}"));
    let lowered = lower_dxbc_to_spirv(&parsed, name, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("{name}: lower_dxbc_to_spirv failed: {e:?}"));
    assert_eq!(lowered.stage, expected_stage, "{name}: stage mismatch");
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: raw validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "raw", &lowered.spirv.words);

    let (opt_words, stats) = optimize_spirv_with_stats(lowered.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv_with_stats failed: {e:?}"));
    assert!(
        stats.insts_before > 0,
        "{name}: spv_opt failed to parse module (silently skipped)"
    );
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{name}: post-opt validate_spirv failed: {e:?}"));
    run_external_spirv_val(name, "opt", &opt_words);
    (lowered.spirv.words, opt_words)
}

#[test]
fn real_dxc_cs66_deferred_pbr_ggx_audit() {
    let bytes = include_bytes!("fixtures/entry778/cs_6_6_deferred_pbr_ggx.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_deferred_pbr_ggx", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_local_size(&insts, 8, 8, 1),
            "{tag}: expected LocalSize(8, 8, 1)"
        );
        assert!(
            has_op(&insts, OP_IMAGE_FETCH) || has_op(&insts, OP_IMAGE_READ),
            "{tag}: expected G-buffer image load"
        );
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: expected HDR RWTexture2D image write"
        );
    }
}

#[test]
fn real_dxc_cs66_dual_quat_skinning_audit() {
    let bytes = include_bytes!("fixtures/entry778/cs_6_6_dual_quat_skinning.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_dual_quat_skinning", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_local_size(&insts, 64, 1, 1),
            "{tag}: expected LocalSize(64, 1, 1)"
        );
    }
}

#[test]
fn real_dxc_ps66_csm_pcf_shadow_audit() {
    let bytes = include_bytes!("fixtures/entry778/ps_6_6_csm_pcf_shadow.dxil");
    let (raw, opt) = lower_and_audit("ps_6_6_csm_pcf_shadow", bytes, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_image_dim(&insts, DIM_2D, 1),
            "{tag}: expected Texture2DArray image type"
        );
        assert!(
            has_op(&insts, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
            "{tag}: expected OpImageSampleDrefExplicitLod for SampleCmpLevelZero"
        );
        assert!(
            has_op(&insts, OP_DPDX)
                || has_op(&insts, OP_DPDX_COARSE)
                || has_op(&insts, OP_DPDX_FINE),
            "{tag}: expected ddx derivative for receiver plane depth bias"
        );
        assert!(
            has_op(&insts, OP_DPDY)
                || has_op(&insts, OP_DPDY_COARSE)
                || has_op(&insts, OP_DPDY_FINE),
            "{tag}: expected ddy derivative for receiver plane depth bias"
        );
    }
}

#[test]
fn real_dxc_cs66_volumetric_froxel_fog_audit() {
    let bytes = include_bytes!("fixtures/entry778/cs_6_6_volumetric_froxel_fog.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_volumetric_froxel_fog", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_local_size(&insts, 8, 8, 1),
            "{tag}: expected LocalSize(8, 8, 1)"
        );
        assert!(
            has_image_dim(&insts, DIM_3D, 0),
            "{tag}: expected 3D image type for froxel volume"
        );
        assert!(
            has_op(&insts, OP_IMAGE_WRITE),
            "{tag}: expected RWTexture3D image write"
        );
    }
}

#[test]
fn real_dxc_cs66_gpu_particle_sim_audit() {
    let bytes = include_bytes!("fixtures/entry778/cs_6_6_gpu_particle_sim.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_gpu_particle_sim", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_local_size(&insts, 64, 1, 1),
            "{tag}: expected LocalSize(64, 1, 1)"
        );
        assert!(
            count_op(&insts, OP_ATOMIC_I_ADD) >= 2,
            "{tag}: expected atomic counter + indirect draw InterlockedAdd ops"
        );
    }
}

#[test]
fn real_dxc_cs66_hiz_pyramid_downsample_audit() {
    let bytes = include_bytes!("fixtures/entry778/cs_6_6_hiz_pyramid_downsample.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_hiz_pyramid_downsample", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_local_size(&insts, 8, 8, 1),
            "{tag}: expected LocalSize(8, 8, 1)"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM),
            "{tag}: expected GroupNonUniform capability"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            "{tag}: expected GroupNonUniformArithmetic capability"
        );
        assert!(
            has_op(&insts, OP_CONTROL_BARRIER),
            "{tag}: expected GroupMemoryBarrierWithGroupSync barrier"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_F_MIN)
                && has_op(&insts, OP_GROUP_NON_UNIFORM_F_MAX),
            "{tag}: expected WaveActiveMin / WaveActiveMax ops"
        );
        assert!(
            count_op(&insts, OP_IMAGE_WRITE) >= 4,
            "{tag}: expected multi-mip RWTexture2D writes (mips 0..3)"
        );
    }
}

#[test]
fn real_dxc_cs66_rayquery_bindless_refl_audit() {
    let bytes = include_bytes!("fixtures/entry778/cs_6_6_rayquery_bindless_refl.dxil");
    let (raw, opt) = lower_and_audit("cs_6_6_rayquery_bindless_refl", bytes, ShaderStage::Compute);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            has_local_size(&insts, 8, 8, 1),
            "{tag}: expected LocalSize(8, 8, 1)"
        );
        assert!(
            has_cap(&insts, CAP_RAY_QUERY_KHR),
            "{tag}: expected RayQueryKHR capability"
        );
        assert!(
            has_extension(&insts, "SPV_KHR_ray_query"),
            "{tag}: expected SPV_KHR_ray_query extension"
        );
        assert!(
            has_cap(&insts, CAP_RUNTIME_DESCRIPTOR_ARRAY),
            "{tag}: expected RuntimeDescriptorArray capability for ResourceDescriptorHeap"
        );
        assert!(
            has_deco(&insts, DECO_NON_UNIFORM),
            "{tag}: expected NonUniform decoration for NonUniformResourceIndex"
        );
        assert!(
            has_cap(&insts, CAP_FLOAT16) && has_float_width(&insts, 16),
            "{tag}: expected Float16 capability and 16-bit float type"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR)
                && has_op(&insts, OP_RAY_QUERY_PROCEED_KHR)
                && has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_T_KHR)
                && has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR),
            "{tag}: expected inline RayQuery trace/proceed/query instructions"
        );
    }
}

#[test]
fn real_dxc_ps66_aces_taa_clamp_audit() {
    let bytes = include_bytes!("fixtures/entry778/ps_6_6_aces_taa_clamp.dxil");
    let (raw, opt) = lower_and_audit("ps_6_6_aces_taa_clamp", bytes, ShaderStage::Fragment);
    for (tag, words) in [("raw", &raw), ("opt", &opt)] {
        let insts = decode_spv_insts(words);
        assert!(
            count_op(&insts, OP_IMAGE_GATHER) >= 3,
            "{tag}: expected GatherRed/Green/Blue ops"
        );
        assert!(
            count_op(&insts, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 9,
            "{tag}: expected 3x3 offset SampleLevel + motion/history taps"
        );
    }
}

// ============================================================================
// Deterministic 1,000-case DXBC SM5.1 binary container/chunk/bytecode fuzzer
// ============================================================================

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

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn encode_sm5_opcode_token(opcode: u16, length: u32) -> u32 {
    (opcode as u32 & 0x7FF) | ((length & 0x7F) << 24)
}

/// Build a synthetic SM5.1 compute DXBC container (`SHEX` version 5.1 + `RDEF` + `STAT`)
/// exercising SM5.1 resource-range declarations, structured buffer loads/stores, and ALU ops.
fn build_sm51_compute_seed() -> Vec<u8> {
    let mut shex_words: Vec<u32> = vec![
        // Version token: compute (5 << 16) | major 5 (5 << 4) | minor 1
        (5u32 << 16) | (5u32 << 4) | 1u32,
        // Placeholder length in dwords
        0,
        // dcl_globalFlags (0x6A), length 1
        encode_sm5_opcode_token(0x6A, 1),
        // dcl_thread_group 8, 8, 1 (0x9B), length 4
        encode_sm5_opcode_token(0x9B, 4),
        8,
        8,
        1,
        // dcl_temps 4 (0x68), length 2
        encode_sm5_opcode_token(0x68, 2),
        4,
        // dcl_constantbuffer cb0[0:0][4] (SM5.1 3-dim operand style), length 6
        encode_sm5_opcode_token(0x59, 6),
        // Operand: 4-component (2), swizzle (1<<2), type CB (8<<12), 3D index (3<<20)
        2 | (1 << 2) | (8 << 12) | (3 << 20),
        0, // range ID
        0, // lower bound
        0, // upper bound
        0, // register space
        // dcl_resource_structured t0, 16 (0xA2), length 4
        encode_sm5_opcode_token(0xA2, 4),
        (7 << 12) | (1 << 20),
        0,
        16,
        // dcl_uav_structured u0, 16 (0x9F), length 4
        encode_sm5_opcode_token(0x9F, 4),
        (30 << 12) | (1 << 20),
        0,
        16,
        // customdata immediate constant buffer (0x35), length 6 (opcode, total_dwords, 4 floats)
        0x35,
        6,
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        3.0f32.to_bits(),
        4.0f32.to_bits(),
        // mov r0.xyzw, l(1.0, 2.0, 3.0, 4.0)
        encode_sm5_opcode_token(0x36, 8),
        2 | (0xF << 4) | (1 << 20), // r0.xyzw
        0,
        2 | (4 << 12), // imm32 4-comp
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        3.0f32.to_bits(),
        4.0f32.to_bits(),
        // ret (0x3E), length 1
        encode_sm5_opcode_token(0x3E, 1),
    ];

    let total_dwords = shex_words.len() as u32;
    shex_words[1] = total_dwords;

    let rdef = encode_dxbc_rdef_chunk(
        &[DxbcConstantBufferDesc {
            name: "CB0".to_string(),
            buffer_type: 0,
            variables: 1,
            size_bytes: 64,
            flags: 0,
        }],
        &[
            DxbcResourceBindingDesc {
                name: "CB0".to_string(),
                shader_input_type: 0, // CBUFFER
                return_type: 0,
                dimension: 0,
                num_samples: 0,
                bind_point: 0,
                bind_count: 1,
                flags: 0,
            },
            DxbcResourceBindingDesc {
                name: "SrcBuf".to_string(),
                shader_input_type: 5, // STRUCTURED
                return_type: 7,
                dimension: 1,
                num_samples: 16,
                bind_point: 0,
                bind_count: 1,
                flags: 0,
            },
            DxbcResourceBindingDesc {
                name: "DstBuf".to_string(),
                shader_input_type: 6, // UAV_RWSTRUCTURED
                return_type: 7,
                dimension: 1,
                num_samples: 16,
                bind_point: 0,
                bind_count: 1,
                flags: 0,
            },
        ],
        0x4353,
        "entry778_sm51_fuzz",
    );

    let shex_bytes = words_to_bytes(&shex_words);
    build_dxbc_container(&[(b"RDEF", &rdef), (b"SHEX", &shex_bytes)])
}

/// Build a synthetic SM5.1 pixel DXBC container with ISGN, OSGN, RDEF, and SHEX (5.1).
fn build_sm51_pixel_seed() -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x3),
    ]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);

    let mut shex_words: Vec<u32> = vec![
        // Pixel shader (0 << 16) | SM5.1 ((5 << 4) | 1)
        (5u32 << 4) | 1u32,
        0,
        // dcl_temps 2
        encode_sm5_opcode_token(0x68, 2),
        2,
        // dcl_output o0.xyzw (0x65)
        encode_sm5_opcode_token(0x65, 3),
        2 | (0xF << 4) | (2 << 12) | (1 << 20),
        0,
        // mov o0.xyzw, l(0.25, 0.5, 0.75, 1.0)
        encode_sm5_opcode_token(0x36, 8),
        2 | (0xF << 4) | (2 << 12) | (1 << 20),
        0,
        2 | (4 << 12),
        0.25f32.to_bits(),
        0.5f32.to_bits(),
        0.75f32.to_bits(),
        1.0f32.to_bits(),
        // ret
        encode_sm5_opcode_token(0x3E, 1),
    ];

    let total_dwords = shex_words.len() as u32;
    shex_words[1] = total_dwords;

    let shex_bytes = words_to_bytes(&shex_words);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex_bytes)])
}

fn find_chunk_range(buf: &[u8], fourcc: &[u8; 4]) -> Option<(usize, usize)> {
    if buf.len() < 32 || &buf[0..4] != b"DXBC" {
        return None;
    }
    let chunk_count = u32::from_le_bytes(buf[28..32].try_into().ok()?) as usize;
    let table_end = 32usize.checked_add(chunk_count.checked_mul(4)?)?;
    if table_end > buf.len() {
        return None;
    }
    for i in 0..chunk_count {
        let off = u32::from_le_bytes(buf[32 + i * 4..36 + i * 4].try_into().ok()?) as usize;
        if off + 8 <= buf.len() && &buf[off..off + 4] == fourcc {
            let size = u32::from_le_bytes(buf[off + 4..off + 8].try_into().ok()?) as usize;
            let start = off + 8;
            let end = start.saturating_add(size).min(buf.len());
            return Some((start, end));
        }
    }
    None
}

#[test]
fn dxbc_sm51_1000_case_container_and_bytecode_fuzz_no_panics() {
    let seeds: Vec<(&str, Vec<u8>)> = vec![
        ("m8_vertex", build_m8_3d_vertex_dxbc()),
        ("m8_pixel", build_m8_3d_pixel_dxbc()),
        ("m8_compute", build_m8_compute_mad_dxbc()),
        ("sm51_compute", build_sm51_compute_seed()),
        ("sm51_pixel", build_sm51_pixel_seed()),
    ];

    let mut rng = XorShift64(0xE778_DB51_F022_C0DE);
    let mut parsed_ok = 0usize;
    let mut sm5_ok = 0usize;
    let mut lowered_ok = 0usize;
    let mut opt_ok = 0usize;

    let poison_u32s = [
        0u32,
        1,
        2,
        4,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
    ];

    for case in 0..1000usize {
        let (seed_name, seed_bytes) = &seeds[case % seeds.len()];
        let mut mutated = seed_bytes.clone();
        let shex_range =
            find_chunk_range(&mutated, b"SHEX").or_else(|| find_chunk_range(&mutated, b"SHDR"));
        let rdef_range = find_chunk_range(&mutated, b"RDEF");
        let sig_range =
            find_chunk_range(&mutated, b"ISGN").or_else(|| find_chunk_range(&mutated, b"OSGN"));

        match case % 12 {
            0 => {
                // Corrupt DXBC header fields (magic, total_size, chunk_count).
                let field = match rng.next_usize(4) {
                    0 => 0usize,
                    1 => 20,
                    2 => 24,
                    _ => 28,
                };
                if field + 4 <= mutated.len() {
                    let v = poison_u32s[rng.next_usize(poison_u32s.len())];
                    mutated[field..field + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            1 => {
                // Corrupt chunk offset table entries (overlapping, OOB, misaligned).
                if mutated.len() >= 36 {
                    let off = 32 + rng.next_usize((mutated.len() - 32).min(32) / 4) * 4;
                    if off + 4 <= mutated.len() {
                        let v = if rng.next_usize(2) == 0 {
                            poison_u32s[rng.next_usize(poison_u32s.len())]
                        } else {
                            rng.next_usize(mutated.len() + 64) as u32
                        };
                        mutated[off..off + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            2 => {
                // Corrupt chunk FourCC or chunk size header (e.g. ISG1/OSG1/RD11/RDAT/PSV0).
                let fourccs: &[[u8; 4]] = &[
                    *b"ISG1", *b"OSG1", *b"PCSG", *b"RD11", *b"RDAT", *b"SHDR", *b"SHEX", *b"DXIL",
                ];
                if let Some((start, _)) = shex_range.or(rdef_range).or(sig_range) {
                    if start >= 8 {
                        if rng.next_usize(2) == 0 {
                            let tag = fourccs[rng.next_usize(fourccs.len())];
                            mutated[start - 8..start - 4].copy_from_slice(&tag);
                        } else {
                            let sz = poison_u32s[rng.next_usize(poison_u32s.len())];
                            mutated[start - 4..start].copy_from_slice(&sz.to_le_bytes());
                        }
                    }
                }
            }
            3 => {
                // Corrupt ISGN/OSGN signature header counts, element offsets, or semantic string offsets.
                if let Some((start, end)) = sig_range {
                    if end > start + 4 {
                        let pos = start + rng.next_usize((end - start) / 4) * 4;
                        if pos + 4 <= end {
                            let v = poison_u32s[rng.next_usize(poison_u32s.len())];
                            mutated[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            4 => {
                // Corrupt RDEF constant buffer / binding table counts and string offsets.
                if let Some((start, end)) = rdef_range {
                    if end > start + 4 {
                        let flips = 1 + rng.next_usize(3);
                        for _ in 0..flips {
                            let pos = start + rng.next_usize((end - start) / 4) * 4;
                            if pos + 4 <= end {
                                let v = if rng.next_usize(2) == 0 {
                                    poison_u32s[rng.next_usize(poison_u32s.len())]
                                } else {
                                    rng.next_u64() as u32
                                };
                                mutated[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                }
            }
            5 => {
                // Corrupt SHEX/SHDR version token or declared dword count.
                if let Some((start, end)) = shex_range {
                    if end >= start + 8 {
                        let off = start + (rng.next_usize(2) * 4);
                        let v = if rng.next_usize(2) == 0 {
                            poison_u32s[rng.next_usize(poison_u32s.len())]
                        } else {
                            // Random stage + SM5.1 / SM6.0 version
                            ((rng.next_u64() as u32 & 0xF) << 16) | 0x51
                        };
                        mutated[off..off + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            6 => {
                // Corrupt SM5.1 instruction opcode / length / extended-opcode bit inside SHEX.
                if let Some((start, end)) = shex_range {
                    if end > start + 12 {
                        let dwords = (end - start - 8) / 4;
                        if dwords > 0 {
                            let flips = 1 + rng.next_usize(4);
                            for _ in 0..flips {
                                let off = start + 8 + rng.next_usize(dwords) * 4;
                                let mut w =
                                    u32::from_le_bytes(mutated[off..off + 4].try_into().unwrap());
                                match rng.next_usize(4) {
                                    0 => w ^= 1u32 << 31,                         // toggle extended opcode bit
                                    1 => w = (w & 0x00FF_FFFF) | (0x7Fu32 << 24), // max inst length
                                    2 => w = (w & 0xFFFF_F800) | 0x35, // force customdata opcode
                                    _ => w ^= rng.next_u64() as u32,
                                }
                                mutated[off..off + 4].copy_from_slice(&w.to_le_bytes());
                            }
                        }
                    }
                }
            }
            7 => {
                // Single/multi-bit flips inside SHEX operand tokens (reg types, index dims, swizzles).
                if let Some((start, end)) = shex_range {
                    if end > start + 8 {
                        let flips = 1 + rng.next_usize(6);
                        for _ in 0..flips {
                            let pos = start + 8 + rng.next_usize(end - start - 8);
                            mutated[pos] ^= 1u8 << (rng.next_usize(8) as u8);
                        }
                    }
                }
            }
            8 => {
                // Truncate at arbitrary boundary (header, chunk table, mid-chunk, mid-instruction).
                let new_len = match case % 4 {
                    0 => rng.next_usize(36),
                    1 => rng.next_usize(mutated.len().min(96)),
                    _ => rng.next_usize(mutated.len()),
                };
                mutated.truncate(new_len.min(mutated.len()));
            }
            9 => {
                // Zero-fill or 0xFF-fill a slice inside the container.
                if mutated.len() > 16 {
                    let off = rng.next_usize(mutated.len() - 4);
                    let len = (2 + rng.next_usize(48)).min(mutated.len() - off);
                    let fill_byte = if rng.next_usize(2) == 0 { 0x00 } else { 0xFF };
                    mutated[off..off + len].fill(fill_byte);
                }
            }
            10 => {
                // Splice/duplicate a slice of bytes over another part of the container.
                if mutated.len() > 48 {
                    let src = rng.next_usize(mutated.len() - 16);
                    let dst = rng.next_usize(mutated.len() - 16);
                    let len = (4 + rng.next_usize(32))
                        .min(mutated.len() - src)
                        .min(mutated.len() - dst);
                    let copy = mutated[src..src + len].to_vec();
                    mutated[dst..dst + len].copy_from_slice(&copy);
                }
            }
            _ => {
                // Random byte mutations + trailing garbage bytes.
                let flips = 1 + rng.next_usize(10);
                for _ in 0..flips {
                    let pos = rng.next_usize(mutated.len());
                    mutated[pos] ^= (rng.next_u64() & 0xFF) as u8;
                }
                let extra = rng.next_usize(32);
                for _ in 0..extra {
                    mutated.push((rng.next_u64() & 0xFF) as u8);
                }
            }
        }

        if let Ok(parsed) = parse_dxbc_container(&mutated) {
            parsed_ok += 1;
            let _ = extract_dxbc_spirv_bindings(&parsed);
            let _ = extract_dxbc_workgroup_size(&parsed);
            if let Some(chunk) = parsed
                .chunks
                .iter()
                .find(|c| &c.fourcc == b"SHEX" || &c.fourcc == b"SHDR")
            {
                if parse_sm5_program(&chunk.payload).is_ok() {
                    sm5_ok += 1;
                }
            }
            let label = format!("{seed_name}_fuzz_{case}");
            if let Ok(lowered) = lower_dxbc_to_spirv(&parsed, &label, WaveTarget::Wave32, None) {
                lowered_ok += 1;
                assert!(
                    lowered.spirv.words.len() <= MAX_FUZZ_SPIRV_WORDS,
                    "fuzz case {case} produced oversized SPIR-V"
                );
                let _ = validate_spirv(&lowered.spirv.words);
                if let Ok((opt_words, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                    opt_ok += 1;
                    assert!(
                        opt_words.len() <= MAX_FUZZ_SPIRV_WORDS,
                        "fuzz case {case} produced oversized optimized SPIR-V"
                    );
                    let _ = validate_spirv(&opt_words);
                }
            }
        }
    }

    eprintln!(
        "entry778 DXBC SM5.1 fuzz: 1000 cases complete (parsed_ok={parsed_ok}, sm5_ok={sm5_ok}, lowered_ok={lowered_ok}, opt_ok={opt_ok}, 0 panics)"
    );
    assert!(
        parsed_ok > 100,
        "expected mutated DXBC containers to reach parser/decoder ({parsed_ok})"
    );
    assert!(
        sm5_ok > 50,
        "expected mutated SM5.1 programs to reach bytecode decoder ({sm5_ok})"
    );
}
