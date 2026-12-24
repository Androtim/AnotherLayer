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
const OP_TYPE_IMAGE: u16 = 25;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_DECORATE: u16 = 71;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR: u16 = 6027;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR: u16 = 6028;
const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;
const OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR: u16 = 6032;
const OP_BEGIN_INVOCATION_INTERLOCK_EXT: u16 = 5364;
const OP_END_INVOCATION_INTERLOCK_EXT: u16 = 5365;

// SPIR-V capabilities
const CAP_SAMPLED_1D: u32 = 43;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const DEC_COHERENT: u32 = 23;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT: u32 = 5378;

// Execution models & modes
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT: u32 = 5366;

// Image dims
const DIM_1D: u32 = 0;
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

fn has_dec(insts: &[(u16, Vec<u32>)], dec: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1).copied() == Some(dec))
}

fn has_image_type(insts: &[(u16, Vec<u32>)], dim: u32, arrayed: u32, ms: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_TYPE_IMAGE
            && ops.get(2).copied() == Some(dim)
            && ops.get(4).copied() == Some(arrayed)
            && ops.get(5).copied() == Some(ms)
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
    let tmp_dir = std::env::temp_dir().join("al_shader_entry792_val");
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
fn entry792_dxc_append_consume_and_rov() {
    let spv_ac = lower_and_validate(
        "cs_6_6_append_consume_counters",
        include_bytes!("fixtures/entry792/cs_6_6_append_consume_counters.dxil"),
        ShaderStage::Compute,
    );
    let insts_ac = decode_spv_insts(&spv_ac);
    assert!(
        has_entry_model(&insts_ac, EXEC_MODEL_GL_COMPUTE),
        "append/consume missing GLCompute"
    );
    assert!(
        count_op(&insts_ac, OP_ATOMIC_I_ADD) >= 4,
        "expected >=4 OpAtomicIAdd (Consume/Append/IncrementCounter/DecrementCounter + InterlockedAdd), got {}",
        count_op(&insts_ac, OP_ATOMIC_I_ADD)
    );

    let spv_rov = lower_and_validate(
        "ps_6_6_rov_textures_buffers",
        include_bytes!("fixtures/entry792/ps_6_6_rov_textures_buffers.dxil"),
        ShaderStage::Fragment,
    );
    let insts_rov = decode_spv_insts(&spv_rov);
    assert!(
        has_entry_model(&insts_rov, EXEC_MODEL_FRAGMENT),
        "ROV missing Fragment"
    );
    assert!(
        has_cap(&insts_rov, CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT),
        "ROV missing FragmentShaderPixelInterlockEXT capability"
    );
    assert!(
        has_exec_mode(&insts_rov, EXEC_MODE_PIXEL_INTERLOCK_ORDERED_EXT),
        "ROV missing PixelInterlockOrderedEXT execution mode"
    );
    assert!(
        has_op(&insts_rov, OP_BEGIN_INVOCATION_INTERLOCK_EXT),
        "ROV missing OpBeginInvocationInterlockEXT"
    );
    assert!(
        has_op(&insts_rov, OP_END_INVOCATION_INTERLOCK_EXT),
        "ROV missing OpEndInvocationInterlockEXT"
    );
    assert!(
        has_dec(&insts_rov, DEC_COHERENT),
        "ROV UAV variables missing Coherent decoration"
    );
}

#[test]
fn entry792_dxc_sparse_residency_ps_and_cs() {
    let spv_ps = lower_and_validate(
        "ps_6_6_sparse_residency",
        include_bytes!("fixtures/entry792/ps_6_6_sparse_residency.dxil"),
        ShaderStage::Fragment,
    );
    let insts_ps = decode_spv_insts(&spv_ps);
    assert!(
        has_cap(&insts_ps, CAP_SPARSE_RESIDENCY),
        "ps sparse missing SparseResidency capability"
    );
    assert!(
        has_op(&insts_ps, OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD)
            || has_op(&insts_ps, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD),
        "ps sparse missing sparse sample op"
    );
    assert!(
        has_op(&insts_ps, OP_IMAGE_SPARSE_FETCH),
        "ps sparse missing OpImageSparseFetch"
    );
    assert!(
        has_op(&insts_ps, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
        "ps sparse missing OpImageSparseTexelsResident"
    );

    let spv_cs = lower_and_validate(
        "cs_6_6_sparse_residency",
        include_bytes!("fixtures/entry792/cs_6_6_sparse_residency.dxil"),
        ShaderStage::Compute,
    );
    let insts_cs = decode_spv_insts(&spv_cs);
    assert!(
        has_cap(&insts_cs, CAP_SPARSE_RESIDENCY),
        "cs sparse missing SparseResidency capability"
    );
    assert!(
        has_op(&insts_cs, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD),
        "cs sparse missing OpImageSparseSampleExplicitLod"
    );
    assert!(
        has_op(&insts_cs, OP_IMAGE_SPARSE_FETCH),
        "cs sparse missing OpImageSparseFetch"
    );
    assert!(
        has_op(&insts_cs, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
        "cs sparse missing OpImageSparseTexelsResident"
    );
}

#[test]
fn entry792_dxc_tex_query_lod_and_exotic_matrix() {
    let spv_ps = lower_and_validate(
        "ps_6_6_tex_query_lod_exotic",
        include_bytes!("fixtures/entry792/ps_6_6_tex_query_lod_exotic.dxil"),
        ShaderStage::Fragment,
    );
    let insts_ps = decode_spv_insts(&spv_ps);
    assert!(
        has_cap(&insts_ps, CAP_IMAGE_QUERY),
        "ps query missing ImageQuery capability"
    );
    assert!(
        has_cap(&insts_ps, CAP_SAMPLED_1D),
        "ps query missing Sampled1D capability"
    );
    assert!(
        has_cap(&insts_ps, CAP_SAMPLED_CUBE_ARRAY),
        "ps query missing SampledCubeArray capability"
    );
    assert!(
        count_op(&insts_ps, OP_ARRAY_LENGTH) >= 2,
        "ps query missing OpArrayLength for Buffer<float4> and RWBuffer<uint>"
    );
    assert!(
        has_op(&insts_ps, OP_IMAGE_QUERY_LOD),
        "ps query missing OpImageQueryLod"
    );
    assert!(
        has_op(&insts_ps, OP_IMAGE_QUERY_LEVELS),
        "ps query missing OpImageQueryLevels"
    );
    assert!(
        has_op(&insts_ps, OP_IMAGE_QUERY_SAMPLES),
        "ps query missing OpImageQuerySamples"
    );
    assert!(
        has_op(&insts_ps, OP_IMAGE_QUERY_SIZE_LOD) && has_op(&insts_ps, OP_IMAGE_QUERY_SIZE),
        "ps query missing OpImageQuerySizeLod/OpImageQuerySize"
    );
    assert!(
        has_image_type(&insts_ps, DIM_1D, 0, 0) && has_image_type(&insts_ps, DIM_1D, 1, 0),
        "ps query missing Texture1D / Texture1DArray image types"
    );
    assert!(
        has_image_type(&insts_ps, DIM_2D, 0, 1) && has_image_type(&insts_ps, DIM_2D, 1, 1),
        "ps query missing Texture2DMS / Texture2DMSArray image types"
    );
    assert!(
        has_image_type(&insts_ps, DIM_3D, 0, 0) && has_image_type(&insts_ps, DIM_CUBE, 1, 0),
        "ps query missing Texture3D / TextureCubeArray image types"
    );
    assert!(
        has_op(&insts_ps, OP_IMAGE_SAMPLE_IMPLICIT_LOD) && has_op(&insts_ps, OP_IMAGE_FETCH),
        "ps query missing sampling/fetch ops"
    );

    let spv_cs = lower_and_validate(
        "cs_6_6_tex_query_exotic_rwbuf",
        include_bytes!("fixtures/entry792/cs_6_6_tex_query_exotic_rwbuf.dxil"),
        ShaderStage::Compute,
    );
    let insts_cs = decode_spv_insts(&spv_cs);
    assert!(
        has_cap(&insts_cs, CAP_IMAGE_QUERY),
        "cs query missing ImageQuery capability"
    );
    assert!(
        has_op(&insts_cs, OP_IMAGE_QUERY_LEVELS) && has_op(&insts_cs, OP_IMAGE_QUERY_SAMPLES),
        "cs query missing levels/samples query ops"
    );
    assert!(
        has_op(&insts_cs, OP_IMAGE_SAMPLE_EXPLICIT_LOD) && has_op(&insts_cs, OP_IMAGE_FETCH),
        "cs query missing explicit lod/fetch ops"
    );
    assert!(
        has_op(&insts_cs, OP_ATOMIC_I_ADD),
        "cs query missing RWBuffer InterlockedAdd atomic op"
    );
}

#[test]
fn entry792_dxc_wave_multiprefix_and_quad_ps_cs() {
    for (name, bytes, stage) in [
        (
            "cs_6_6_wave_multiprefix_quad",
            include_bytes!("fixtures/entry792/cs_6_6_wave_multiprefix_quad.dxil").as_slice(),
            ShaderStage::Compute,
        ),
        (
            "ps_6_6_wave_multiprefix_quad",
            include_bytes!("fixtures/entry792/ps_6_6_wave_multiprefix_quad.dxil").as_slice(),
            ShaderStage::Fragment,
        ),
    ] {
        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_BALLOT),
            "{name}: missing GroupNonUniformBallot"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_SHUFFLE),
            "{name}: missing GroupNonUniformShuffle"
        );
        assert!(
            has_cap(&insts, CAP_GROUP_NON_UNIFORM_QUAD),
            "{name}: missing GroupNonUniformQuad"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "{name}: missing OpGroupNonUniformBroadcastFirst"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT),
            "{name}: missing OpGroupNonUniformBallot"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            "{name}: missing OpGroupNonUniformBallotBitCount"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE),
            "{name}: missing OpGroupNonUniformShuffle"
        );
        assert!(
            has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP)
                && has_op(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST),
            "{name}: missing QuadSwap/QuadBroadcast ops"
        );
    }
}

#[test]
fn entry792_dxc_rayquery_procedural_and_triangle_ps_cs() {
    for (name, bytes, stage) in [
        (
            "cs_6_6_rayquery_procedural_tri",
            include_bytes!("fixtures/entry792/cs_6_6_rayquery_procedural_tri.dxil").as_slice(),
            ShaderStage::Compute,
        ),
        (
            "ps_6_6_rayquery_procedural_tri",
            include_bytes!("fixtures/entry792/ps_6_6_rayquery_procedural_tri.dxil").as_slice(),
            ShaderStage::Fragment,
        ),
    ] {
        let spv = lower_and_validate(name, bytes, stage);
        let insts = decode_spv_insts(&spv);
        assert!(
            has_cap(&insts, CAP_RAY_QUERY_KHR),
            "{name}: missing RayQueryKHR capability"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_INITIALIZE_KHR),
            "{name}: missing OpRayQueryInitializeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_PROCEED_KHR),
            "{name}: missing OpRayQueryProceedKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GENERATE_INTERSECTION_KHR),
            "{name}: missing OpRayQueryGenerateIntersectionKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR),
            "{name}: missing OpRayQueryConfirmIntersectionKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
            "{name}: missing OpRayQueryGetIntersectionTypeKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR),
            "{name}: missing OpRayQueryGetIntersectionBarycentricsKHR"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR)
                && has_op(
                    &insts,
                    OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR
                ),
            "{name}: missing CandidateObjectRayOrigin/Direction ops"
        );
        assert!(
            has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR)
                && has_op(&insts, OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR),
            "{name}: missing ObjectToWorld/WorldToObject ops"
        );
    }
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

fn find_chunk_range(container: &[u8], target_fourccs: &[&[u8; 4]]) -> Option<(usize, usize)> {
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
        if target_fourccs.iter().any(|fc| fourcc == *fc) {
            let start = chunk_off + 8;
            let end = (start + chunk_len).min(container.len());
            if start < end {
                return Some((start, end));
            }
        }
    }
    None
}

fn inject_synthetic_chunk(container: &[u8], fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return container.to_vec();
    }
    let old_count = u32::from_le_bytes(container[28..32].try_into().unwrap_or([0; 4])) as usize;
    let header_end = 32 + old_count * 4;
    if header_end > container.len() {
        return container.to_vec();
    }
    let mut out = Vec::with_capacity(container.len() + 12 + payload.len());
    out.extend_from_slice(&container[0..28]);
    out.extend_from_slice(&((old_count + 1) as u32).to_le_bytes());
    // Shift existing chunk offsets by +4 bytes to make room for one new offset entry
    for i in 0..old_count {
        let off = u32::from_le_bytes(
            container[32 + i * 4..36 + i * 4]
                .try_into()
                .unwrap_or([0; 4]),
        );
        out.extend_from_slice(&off.saturating_add(4).to_le_bytes());
    }
    let new_chunk_off = (container.len() + 4) as u32;
    out.extend_from_slice(&new_chunk_off.to_le_bytes());
    out.extend_from_slice(&container[header_end..]);
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let total_size = out.len() as u32;
    out[24..28].copy_from_slice(&total_size.to_le_bytes());
    out
}

#[test]
fn entry792_fuzz_1000_container_sfi0_rdef_dxil_spvopt_pipeline() {
    let corpus: [&[u8]; 10] = [
        include_bytes!("fixtures/entry792/cs_6_6_append_consume_counters.dxil"),
        include_bytes!("fixtures/entry792/ps_6_6_rov_textures_buffers.dxil"),
        include_bytes!("fixtures/entry792/ps_6_6_sparse_residency.dxil"),
        include_bytes!("fixtures/entry792/cs_6_6_sparse_residency.dxil"),
        include_bytes!("fixtures/entry792/ps_6_6_tex_query_lod_exotic.dxil"),
        include_bytes!("fixtures/entry792/cs_6_6_tex_query_exotic_rwbuf.dxil"),
        include_bytes!("fixtures/entry792/cs_6_6_wave_multiprefix_quad.dxil"),
        include_bytes!("fixtures/entry792/ps_6_6_wave_multiprefix_quad.dxil"),
        include_bytes!("fixtures/entry792/cs_6_6_rayquery_procedural_tri.dxil"),
        include_bytes!("fixtures/entry792/ps_6_6_rayquery_procedural_tri.dxil"),
    ];

    let mut rng = XorShift64::new(0xE792_C0A7_5F10_8DEF);
    let mut dxbc_ok = 0usize;
    let mut lower_ok = 0usize;
    let mut lower_err = 0usize;
    let mut opt_ok = 0usize;
    let mut bindings_ok = 0usize;

    for case in 0..1000usize {
        let base = corpus[rng.next_usize(corpus.len())];
        let mutated: Vec<u8> = match case % 6 {
            0 => {
                // Container header & chunk table mutations (offsets, sizes, FourCCs, truncations)
                let mut buf = base.to_vec();
                match rng.next_usize(4) {
                    0 => {
                        // Mutate chunk count or total size in DXBC header
                        let pos = if rng.next_usize(2) == 0 { 24 } else { 28 };
                        let val = match rng.next_usize(4) {
                            0 => 0u32,
                            1 => 1u32,
                            2 => 0xFFFF_FFFFu32,
                            _ => rng.next_u32() & 0xFF,
                        };
                        buf[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
                    }
                    1 => {
                        // Corrupt one chunk offset or chunk length
                        let count = u32::from_le_bytes(buf[28..32].try_into().unwrap_or([0; 4]))
                            .min(32) as usize;
                        if count > 0 {
                            let idx = rng.next_usize(count);
                            let off_pos = 32 + idx * 4;
                            if off_pos + 4 <= buf.len() {
                                let val = rng.next_u32();
                                buf[off_pos..off_pos + 4].copy_from_slice(&val.to_le_bytes());
                            }
                        }
                    }
                    2 => {
                        // Truncate container at arbitrary byte offset
                        let keep = rng.next_usize(buf.len().max(1));
                        buf.truncate(keep);
                    }
                    _ => {
                        // Flip a few bytes in the chunk FourCC / headers
                        let n = 1 + rng.next_usize(6);
                        for _ in 0..n {
                            let pos = rng.next_usize(buf.len().min(256));
                            buf[pos] ^= 1u8 << rng.next_usize(8);
                        }
                    }
                }
                buf
            }
            1 => {
                // SFI0 feature flags chunk mutation / hostile SFI0 injection
                let mut buf = base.to_vec();
                if let Some((start, end)) = find_chunk_range(&buf, &[b"SFI0"]) {
                    for b in &mut buf[start..end] {
                        *b ^= (rng.next_u32() & 0xFF) as u8;
                    }
                } else {
                    let mut sfi = Vec::new();
                    let len = match rng.next_usize(4) {
                        0 => 0,
                        1 => 4,
                        2 => 8,
                        _ => 16,
                    };
                    for _ in 0..len {
                        sfi.push((rng.next_u32() & 0xFF) as u8);
                    }
                    buf = inject_synthetic_chunk(&buf, b"SFI0", &sfi);
                }
                buf
            }
            2 => {
                // RDEF / STAT / PSV0 / ISG1 / OSG1 chunk mutation or hostile RDEF injection
                let mut buf = base.to_vec();
                if rng.next_usize(2) == 0 {
                    if let Some((start, end)) =
                        find_chunk_range(&buf, &[b"PSV0", b"ISG1", b"OSG1", b"STAT", b"RDEF"])
                    {
                        let n = 1 + rng.next_usize(12);
                        for _ in 0..n {
                            let pos = start + rng.next_usize(end - start);
                            buf[pos] ^= (rng.next_u32() & 0xFF) as u8;
                        }
                    }
                } else {
                    let mut rdef = vec![0u8; 28 + rng.next_usize(128)];
                    for b in &mut rdef {
                        *b = (rng.next_u32() & 0xFF) as u8;
                    }
                    buf = inject_synthetic_chunk(&buf, b"RDEF", &rdef);
                }
                buf
            }
            3 | 4 => {
                // Targeted DXIL bitcode mutations (penetrates past DXBC framing into DXIL->SPIR-V->spv_opt)
                let mut buf = base.to_vec();
                if let Some((dxil_start, dxil_end)) = find_chunk_range(&buf, &[b"DXIL", b"ILDB"]) {
                    if dxil_start + 24 < dxil_end {
                        let bc_start = dxil_start + 24;
                        let bc_len = dxil_end - bc_start;
                        let n_muts = 1 + rng.next_usize(8);
                        for _ in 0..n_muts {
                            match rng.next_usize(4) {
                                0 => {
                                    let pos = bc_start + rng.next_usize(bc_len);
                                    buf[pos] ^= 1u8 << rng.next_usize(8);
                                }
                                1 => {
                                    let pos = bc_start + rng.next_usize(bc_len);
                                    let span = (1 + rng.next_usize(16)).min(dxil_end - pos);
                                    for b in &mut buf[pos..pos + span] {
                                        *b = 0;
                                    }
                                }
                                2 => {
                                    let pos = bc_start + rng.next_usize(bc_len);
                                    let span = (1 + rng.next_usize(16)).min(dxil_end - pos);
                                    for b in &mut buf[pos..pos + span] {
                                        *b = 0xFF;
                                    }
                                }
                                _ => {
                                    let pos = bc_start + rng.next_usize(bc_len);
                                    buf[pos] = (rng.next_u32() & 0xFF) as u8;
                                }
                            }
                        }
                    }
                }
                buf
            }
            _ => {
                // Light metadata / signature perturbation designed to still lower to SPIR-V and stress spv_opt
                let mut buf = base.to_vec();
                if let Some((start, end)) = find_chunk_range(&buf, &[b"SFI0", b"PSV0", b"HASH"]) {
                    let pos = start + rng.next_usize(end - start);
                    buf[pos] ^= 1u8 << rng.next_usize(8);
                }
                buf
            }
        };

        if let Ok(parsed) = parse_dxbc_container(&mutated) {
            dxbc_ok += 1;
            match lower_dxbc_to_spirv(&parsed, "fuzz792", WaveTarget::Wave32, None) {
                Ok(lowered) => {
                    lower_ok += 1;
                    let _ = validate_spirv(&lowered.spirv.words);
                    if let Ok((opt_words, _)) = optimize_spirv_with_stats(lowered.spirv.words) {
                        opt_ok += 1;
                        let _ = validate_spirv(&opt_words);
                    }
                }
                Err(_) => {
                    lower_err += 1;
                }
            }
            if let Ok(lowered) =
                lower_dxil_container_to_spirv(&parsed, "fuzz792", WaveTarget::Wave32, None)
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
        "entry792 container/SFI0/RDEF/DXIL/spv_opt fuzz: 1000 cases complete (dxbc_ok={dxbc_ok}, lower_ok={lower_ok}, lower_err={lower_err}, opt_ok={opt_ok}, bindings_ok={bindings_ok})"
    );
    assert!(
        dxbc_ok >= 700,
        "expected >=700 mutated containers to parse DXBC framing (got {dxbc_ok})"
    );
    assert!(
        lower_ok >= 100 && opt_ok >= 100,
        "expected >=100 cases to reach SPIR-V lowering + spv_opt (lower_ok={lower_ok}, opt_ok={opt_ok})"
    );
    assert!(
        lower_err > 0,
        "expected corrupted cases to cleanly return Err"
    );
}
