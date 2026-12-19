#![forbid(unsafe_code)]
//! Deterministic CPU-only mutation, malformed-cache, SPIR-V validator, tiling, allocator,
//! and render-graph hardening suite for `al-rhi`.
//!
//! Strictly CPU-only (zero Vulkan device creation, zero WSI or GPU calls). Exercises:
//! - `ALPC` pipeline cache and `ALSP` SPIR-V cache decoding under forged valid-SHA256 headers,
//!   bad magic/version/UUID/flags, oversized payload/binding/signature/word counts, truncations,
//!   and deterministic byte mutations.
//! - `validate_spirv_declared_bindings` and `extract_storage_image_kinds_into` on truncated,
//!   corrupt, zero-word-count, cyclic-type, and mutated SPIR-V word streams.
//! - `enumerate_region_tile_indices`, `compute_resource_tiling`, `GpuResourceAllocator`,
//!   and `RenderGraph::compile` under extreme sizes, overflow edges, and randomized graphs.

use al_core::{sha256, TelemetryMemoryClass};
use al_rhi::d3d12_vk_exec::cache::{
    decode_pipeline_cache_blob, decode_spirv_blob, encode_pipeline_cache_blob, encode_spirv_blob,
    PipelineCacheDeviceKey,
};
use al_rhi::d3d12_vk_exec::{
    compute_resource_tiling, enumerate_region_tile_indices, extract_storage_image_kinds_into,
    validate_spirv_declared_bindings, D3d12ExecResourceTiling, D3d12ExecShaderBindingSpec,
    D3d12ExecSubresourceTiling, D3d12ExecTileCoordinate, D3d12ExecTileRegion, D3d12ExecTileShape,
    D3d12PackedMipInfo, D3d12ShaderContainerKind, StorageImageScalarKind,
};
use al_rhi::render_graph::{
    GraphAccessState, GraphPassId, GraphResourceId, PassKind, PassResourceAccess, RenderGraph,
};
use al_rhi::{AllocatorConfig, GpuResourceAllocator};
use al_shader::{
    build_m8_dxil_vertex_dxbc, compile_dxil_to_spirv, DxbcBindingKind, DxbcSpirvBinding, WaveTarget,
};
use std::collections::BTreeMap;
use std::time::Instant;

const HANG_GUARD_SECS: f64 = 30.0;

/// Deterministic 64-bit `splitmix64` PRNG for reproducible fuzz runs.
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn mutate_bytes(&mut self, seed: &[u8]) -> Vec<u8> {
        if seed.is_empty() {
            return Vec::new();
        }
        let mut out = seed.to_vec();
        let ops = 1 + self.next_usize(4);
        for _ in 0..ops {
            if out.is_empty() {
                break;
            }
            match self.next_usize(5) {
                0 => {
                    let idx = self.next_usize(out.len());
                    out[idx] ^= 1u8 << self.next_usize(8);
                }
                1 if out.len() >= 4 => {
                    let poisons = [0xFFFF_FFFFu32, 0x8000_0000u32, 0x7FFF_FFFFu32, 0u32];
                    let off = self.next_usize(out.len() - 3);
                    let val = poisons[self.next_usize(poisons.len())];
                    out[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                2 => {
                    let new_len = self.next_usize(out.len());
                    out.truncate(new_len);
                }
                3 => {
                    let extra = 1 + self.next_usize(24);
                    for _ in 0..extra {
                        out.push(self.next_u64() as u8);
                    }
                }
                _ => {
                    let idx = self.next_usize(out.len());
                    out[idx] = self.next_u64() as u8;
                }
            }
        }
        out
    }
}

fn seal_sha256(body: &[u8]) -> Vec<u8> {
    let mut out = body.to_vec();
    let digest = sha256(&out);
    out.extend_from_slice(&digest);
    out
}

fn build_forged_alpc(
    magic: [u8; 4],
    version: u32,
    key: &PipelineCacheDeviceKey,
    payload_len_field: u64,
    payload: &[u8],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(44 + payload.len());
    body.extend_from_slice(&magic);
    body.extend_from_slice(&version.to_le_bytes());
    body.extend_from_slice(&key.vendor_id.to_le_bytes());
    body.extend_from_slice(&key.device_id.to_le_bytes());
    body.extend_from_slice(&key.driver_version.to_le_bytes());
    body.extend_from_slice(&key.pipeline_cache_uuid);
    body.extend_from_slice(&payload_len_field.to_le_bytes());
    body.extend_from_slice(payload);
    seal_sha256(&body)
}

#[allow(clippy::too_many_arguments)]
fn build_forged_alsp(
    magic: [u8; 4],
    version: u32,
    key_digest: &[u8; 32],
    kind_code: u8,
    stage_code: u8,
    wave_code: u8,
    has_dxil: u8,
    binding_count: u32,
    in_sig_count: u32,
    out_sig_count: u32,
    word_count: u32,
    tail: &[u8],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(80 + tail.len());
    body.extend_from_slice(&magic);
    body.extend_from_slice(&version.to_le_bytes());
    body.extend_from_slice(key_digest);
    body.push(kind_code);
    body.push(stage_code);
    body.push(wave_code);
    body.push(has_dxil);
    body.extend_from_slice(&0u32.to_le_bytes()); // decoded_instruction_count
    body.extend_from_slice(&0u32.to_le_bytes()); // lowered_ir_ops
    body.extend_from_slice(&[0u8; 12]); // workgroup_size
    body.extend_from_slice(&binding_count.to_le_bytes());
    body.extend_from_slice(&in_sig_count.to_le_bytes());
    body.extend_from_slice(&out_sig_count.to_le_bytes());
    body.extend_from_slice(&word_count.to_le_bytes());
    body.extend_from_slice(tail);
    seal_sha256(&body)
}

#[test]
fn alpc_and_alsp_cache_reject_forged_headers_bombs_and_mutations() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0255_A150_0001);

    let key = PipelineCacheDeviceKey {
        vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 0x1234_5678,
        pipeline_cache_uuid: [0x5A; 16],
    };
    let valid_alpc = encode_pipeline_cache_blob(&key, b"synthetic-vk-pipeline-cache");
    assert_eq!(
        decode_pipeline_cache_blob(&valid_alpc, &key).as_deref(),
        Some(b"synthetic-vk-pipeline-cache".as_slice())
    );

    // Every prefix truncation must fail cleanly.
    for len in 0..valid_alpc.len() {
        assert!(decode_pipeline_cache_blob(&valid_alpc[..len], &key).is_none());
    }

    // Forged valid-SHA256 ALPC blobs.
    let bad_key = PipelineCacheDeviceKey {
        vendor_id: 0x1002,
        ..key
    };
    let forged_alpc = [
        build_forged_alpc(*b"NOPE", 1, &key, 0, &[]),
        build_forged_alpc(*b"ALPC", 0, &key, 0, &[]),
        build_forged_alpc(*b"ALPC", u32::MAX, &key, 0, &[]),
        build_forged_alpc(*b"ALPC", 1, &bad_key, 0, &[]),
        build_forged_alpc(*b"ALPC", 1, &key, u64::MAX, &[]),
        build_forged_alpc(*b"ALPC", 1, &key, (1u64 << 32) + 4, b"abcd"),
        build_forged_alpc(*b"ALPC", 1, &key, 8, b"abcd"),
        build_forged_alpc(*b"ALPC", 1, &key, 0, b"trailing"),
    ];
    for blob in &forged_alpc {
        assert!(decode_pipeline_cache_blob(blob, &key).is_none());
    }

    // Valid ALSP round-trip using a real compiled synthetic vertex shader.
    let vs_bytes = build_m8_dxil_vertex_dxbc();
    let (mut compiled, _) = compile_dxil_to_spirv(
        &vs_bytes,
        "fuzz_vs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile synthetic dxil vs");
    // Ensure a binding exists in the round-trip test.
    if compiled.bindings.is_empty() {
        compiled.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::ConstantBuffer,
            register: 0,
            space: 0,
            spirv_binding: 0,
            vec4_count_or_stride: 4,
        });
    }
    let digest = sha256(&vs_bytes);
    let valid_alsp = encode_spirv_blob(&digest, D3d12ShaderContainerKind::DxilContainer, &compiled);
    let (decoded_kind, decoded_shader) =
        decode_spirv_blob(&valid_alsp, &digest, "cached_vs").expect("valid ALSP round-trip");
    assert_eq!(decoded_kind, D3d12ShaderContainerKind::DxilContainer);
    assert_eq!(decoded_shader.spirv.words, compiled.spirv.words);

    for len in 0..valid_alsp.len() {
        assert!(decode_spirv_blob(&valid_alsp[..len], &digest, "trunc").is_none());
    }

    // Forged valid-SHA256 ALSP headers: bad magic/version/key/kind/stage/wave/has_dxil/counts.
    let wrong_digest = [0xEEu8; 32];
    let forged_alsp = [
        build_forged_alsp(*b"BAD!", 2, &digest, 0, 0, 0, 0, 0, 0, 0, 5, &[0; 20]),
        build_forged_alsp(*b"ALSP", 1, &digest, 0, 0, 0, 0, 0, 0, 0, 5, &[0; 20]),
        build_forged_alsp(
            *b"ALSP",
            u32::MAX,
            &digest,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            5,
            &[0; 20],
        ),
        build_forged_alsp(*b"ALSP", 2, &wrong_digest, 0, 0, 0, 0, 0, 0, 0, 5, &[0; 20]),
        build_forged_alsp(*b"ALSP", 2, &digest, 99, 0, 0, 0, 0, 0, 0, 5, &[0; 20]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 99, 0, 0, 0, 0, 0, 5, &[0; 20]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 2, 0, 0, 0, 0, 5, &[0; 20]),
        // Strict boolean check on has_dxil (must reject 2..=255).
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 2, 0, 0, 0, 5, &[0; 20]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 255, 0, 0, 0, 5, &[0; 20]),
        // Oversized binding_count / sig_count / word_count bombs.
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 0, u32::MAX, 0, 0, 5, &[]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 0, 4097, 0, 0, 5, &[]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 0, 0, u32::MAX, 0, 5, &[]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 0, 0, 0, u32::MAX, 5, &[]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 0, 0, 0, 0, u32::MAX, &[]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 0, 0, 0, 0, 0x100_0001, &[]),
        build_forged_alsp(*b"ALSP", 2, &digest, 0, 0, 0, 0, 0, 0, 0, 4, &[0; 16]),
    ];
    for blob in &forged_alsp {
        assert!(decode_spirv_blob(blob, &digest, "forged").is_none());
    }

    // Oversized signature semantic_name (> 4096 bytes) with valid SHA-256.
    let mut sig_bomb_tail = Vec::new();
    let big_name = vec![b'A'; 4097];
    sig_bomb_tail.extend_from_slice(&(big_name.len() as u32).to_le_bytes());
    sig_bomb_tail.extend_from_slice(&big_name);
    sig_bomb_tail.extend_from_slice(&[0u8; 18]);
    let sig_bomb = build_forged_alsp(*b"ALSP", 2, &digest, 0, 1, 0, 0, 0, 1, 0, 5, &sig_bomb_tail);
    assert!(decode_spirv_blob(&sig_bomb, &digest, "sig_bomb").is_none());

    // 2,000 deterministic byte mutations across ALPC & ALSP blobs.
    for iter in 0..2_000 {
        if (iter & 1) == 0 {
            let mut m = rng.mutate_bytes(&valid_alpc);
            if m == valid_alpc {
                m[0] ^= 0x01;
            }
            assert!(decode_pipeline_cache_blob(&m, &key).is_none());
        } else {
            let mut m = rng.mutate_bytes(&valid_alsp);
            if m == valid_alsp {
                m[0] ^= 0x01;
            }
            assert!(decode_spirv_blob(&m, &digest, "mut").is_none());
        }
    }

    assert!(
        start.elapsed().as_secs_f64() < HANG_GUARD_SECS,
        "ALPC/ALSP fuzz test exceeded {HANG_GUARD_SECS}s: {:?}",
        start.elapsed()
    );
}

fn spv_op(wc: u16, op: u16) -> u32 {
    (u32::from(wc) << 16) | u32::from(op)
}

#[test]
fn spirv_binding_validator_and_storage_image_scanner_fuzz_2000_cases() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0255_5910_0002);

    // Build a valid minimal SPIR-V module declaring a storage image at (set=0, binding=3).
    let valid_words = vec![
        0x0723_0203, // magic
        0x0001_0500, // version 1.5
        0,
        16, // bound
        0,  // schema
        spv_op(4, 71),
        10,
        33,
        3, // OpDecorate %10 Binding 3
        spv_op(4, 71),
        10,
        34,
        0, // OpDecorate %10 DescriptorSet 0
        spv_op(4, 21),
        1,
        32,
        0, // OpTypeInt %1 32 0 (uint)
        spv_op(9, 25),
        2,
        1,
        1,
        0,
        0,
        0,
        2,
        0, // OpTypeImage %2 uint ... Sampled=2
        spv_op(4, 32),
        3,
        0,
        2, // OpTypePointer %3 UniformConstant %2
        spv_op(4, 59),
        3,
        10,
        0, // OpVariable %3 %10 UniformConstant
    ];

    let declared = [D3d12ExecShaderBindingSpec {
        kind: 10,
        register: 0,
        space: 0,
        spirv_binding: 3,
    }];
    validate_spirv_declared_bindings("cs", 7, &valid_words, &declared)
        .expect("declared binding 3 passes");
    assert!(validate_spirv_declared_bindings("cs", 7, &valid_words, &[]).is_err());

    let mut kinds: BTreeMap<u32, StorageImageScalarKind> = BTreeMap::new();
    extract_storage_image_kinds_into(&valid_words, &mut kinds);
    assert_eq!(kinds.get(&3), Some(&StorageImageScalarKind::Uint));

    // Edge cases: empty, short, wrong magic, wc==0, wc==u16::MAX, cyclic pointer/array types.
    let edge_streams: Vec<Vec<u32>> = vec![
        vec![],
        vec![0x0723_0203],
        vec![0x0723_0203, 0, 0, 0],
        vec![0xDEAD_BEEF, 0, 0, 0, 0, spv_op(4, 59), 1, 2, 0],
        vec![0x0723_0203, 0, 0, 0, 0, 0],
        vec![0x0723_0203, 0, 0, 0, 0, spv_op(u16::MAX, 71), 1, 33, 0],
        vec![
            0x0723_0203,
            0,
            0,
            8,
            0,
            spv_op(4, 71),
            5,
            33,
            0,
            spv_op(4, 32),
            1,
            0,
            2,
            spv_op(3, 29),
            2,
            1,
            spv_op(4, 59),
            1,
            5,
            0,
        ],
    ];
    for stream in &edge_streams {
        let mut map = BTreeMap::new();
        extract_storage_image_kinds_into(stream, &mut map);
        let _ = validate_spirv_declared_bindings("ps", 9, stream, &declared);
    }

    // 2,000 deterministic mutated / random SPIR-V word streams.
    for iter in 0..2_000 {
        let words = if iter % 2 == 0 {
            let mut w = valid_words.clone();
            let ops = 1 + rng.next_usize(4);
            for _ in 0..ops {
                if w.is_empty() {
                    break;
                }
                match rng.next_usize(4) {
                    0 => {
                        let i = rng.next_usize(w.len());
                        w[i] ^= 1u32 << rng.next_usize(32);
                    }
                    1 => {
                        let i = rng.next_usize(w.len());
                        w[i] = rng.next_u32();
                    }
                    2 => {
                        let new_len = rng.next_usize(w.len());
                        w.truncate(new_len);
                    }
                    _ => {
                        let wc = rng.next_u16();
                        let op = [21u16, 22, 25, 28, 29, 32, 59, 71][rng.next_usize(8)];
                        w.push(spv_op(wc, op));
                    }
                }
            }
            w
        } else {
            let len = rng.next_usize(64);
            let mut w = Vec::with_capacity(len);
            if len > 0 {
                w.push(0x0723_0203);
            }
            while w.len() < len {
                w.push(rng.next_u32());
            }
            w
        };
        let mut map = BTreeMap::new();
        extract_storage_image_kinds_into(&words, &mut map);
        let _ = validate_spirv_declared_bindings("vs", iter as u64, &words, &declared);
    }

    assert!(
        start.elapsed().as_secs_f64() < HANG_GUARD_SECS,
        "SPIR-V validator fuzz test exceeded {HANG_GUARD_SECS}s: {:?}",
        start.elapsed()
    );
}

#[test]
fn tiling_allocator_and_render_graph_overflow_and_mutation_fuzz() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0255_711E_0003);

    // 1. compute_resource_tiling extreme inputs must never panic or OOM.
    let extreme_tilings = [
        (0, 0, 0, 0, None, None, None),
        (u32::MAX, u32::MAX, u32::MAX, 1, None, None, None),
        (
            16_384,
            16_384,
            64,
            28,
            Some([0, 0, 0]),
            Some(0),
            Some(u64::MAX),
        ),
        (
            1,
            1,
            32,
            71,
            Some([u32::MAX, u32::MAX, u32::MAX]),
            None,
            Some(1),
        ),
    ];
    for (w, h, mips, fmt, gran, lod, tail) in extreme_tilings {
        let t = compute_resource_tiling(w, h, mips, fmt, gran, lod, tail);
        assert!(t.subresource_tilings.len() <= u32::BITS as usize);
    }

    // 2. enumerate_region_tile_indices overflow & bomb inputs must stay bounded and never panic.
    let tiling = D3d12ExecResourceTiling {
        num_tiles_for_entire_resource: 16,
        packed_mip_info: D3d12PackedMipInfo {
            num_standard_mips: 1,
            num_packed_mips: 1,
            num_tiles_for_packed_mips: u32::MAX,
            start_tile_index_in_overall_resource: 12,
        },
        tile_shape: D3d12ExecTileShape {
            width_in_texels: 128,
            height_in_texels: 128,
            depth_in_texels: 1,
        },
        subresource_tilings: vec![D3d12ExecSubresourceTiling {
            width_in_tiles: u32::MAX,
            height_in_tiles: u16::MAX,
            depth_in_tiles: u16::MAX,
            start_tile_index_in_overall_resource: u32::MAX - 2,
        }],
    };
    let bomb_coords = [
        D3d12ExecTileCoordinate {
            x: u32::MAX,
            y: u32::MAX,
            z: u32::MAX,
            subresource: 0,
        },
        D3d12ExecTileCoordinate {
            x: u32::MAX,
            y: 0,
            z: 0,
            subresource: 1,
        },
        D3d12ExecTileCoordinate {
            x: 0,
            y: 0,
            z: 0,
            subresource: 0,
        },
    ];
    let bomb_regions = [
        D3d12ExecTileRegion {
            num_tiles: u32::MAX,
            use_box: true,
            width: u32::MAX,
            height: u16::MAX,
            depth: u16::MAX,
        },
        D3d12ExecTileRegion {
            num_tiles: u32::MAX,
            use_box: false,
            width: 0,
            height: 0,
            depth: 0,
        },
    ];
    for c in bomb_coords {
        for r in bomb_regions {
            let idxs = enumerate_region_tile_indices(&tiling, c, r);
            assert!(idxs.len() <= 16);
        }
    }

    // 3. GpuResourceAllocator overflow & invalid argument guards.
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    for bad_size in [0u64, u64::MAX, u64::MAX - 1, (1u64 << 63) + 1] {
        assert!(alloc
            .alloc_placed(TelemetryMemoryClass::DeviceLocal, bad_size, 65_536, None)
            .is_err());
    }
    for bad_align in [0u64, 3, 6, u64::MAX, (1u64 << 63) + 1] {
        assert!(alloc
            .alloc_placed(TelemetryMemoryClass::DeviceLocal, 4096, bad_align, None)
            .is_err());
    }
    assert!(alloc
        .alloc_placed(TelemetryMemoryClass::DeviceLocal, 4096, 1u64 << 63, None)
        .is_ok());
    assert!(alloc
        .alloc_placed(
            TelemetryMemoryClass::DeviceLocal,
            (1u64 << 63) + 1,
            1u64 << 63,
            None
        )
        .is_err());
    assert!(alloc.alloc_small_texture(0, None).is_err());
    assert!(alloc.alloc_small_texture(u64::MAX, None).is_err());

    // 4. 1,000 randomized tiling queries + 1,000 randomized RenderGraph compilations.
    let ok_tiling = compute_resource_tiling(1024, 1024, 8, 28, None, None, None);
    for _ in 0..1_000 {
        let coord = D3d12ExecTileCoordinate {
            x: rng.next_u32() % 64,
            y: rng.next_u32() % 64,
            z: rng.next_u32() % 4,
            subresource: rng.next_u32() % 12,
        };
        let region = D3d12ExecTileRegion {
            num_tiles: rng.next_u32() % 128,
            use_box: (rng.next_u32() & 1) == 0,
            width: rng.next_u32() % 16,
            height: rng.next_u16() % 16,
            depth: rng.next_u16() % 4,
        };
        let out = enumerate_region_tile_indices(&ok_tiling, coord, region);
        assert!(out
            .iter()
            .all(|&i| i < ok_tiling.num_tiles_for_entire_resource));
    }

    let states = [
        GraphAccessState::Undefined,
        GraphAccessState::ComputeWrite,
        GraphAccessState::IndirectRead,
        GraphAccessState::DepthAttachmentWrite,
        GraphAccessState::FragmentShaderRead,
        GraphAccessState::ColorAttachmentWrite,
        GraphAccessState::TransferSrc,
    ];
    let pass_kinds = [PassKind::Compute, PassKind::Graphics, PassKind::Transfer];

    for round in 0..1_000 {
        let mut g = RenderGraph::new();
        let res_count = 1 + rng.next_usize(6);
        for r in 0..res_count {
            match rng.next_usize(3) {
                0 => {
                    g.add_buffer(format!("buf{r}"), rng.next_u64());
                }
                1 => {
                    g.add_depth_image(format!("depth{r}"), rng.next_u32(), rng.next_u32());
                }
                _ => {
                    g.add_color_image(format!("color{r}"), rng.next_u32(), rng.next_u32());
                }
            }
        }
        let pass_count = 1 + rng.next_usize(6);
        for p in 0..pass_count {
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            let mut deps = Vec::new();
            if rng.next_usize(2) == 0 {
                let rid = if round % 17 == 0 {
                    GraphResourceId(u32::MAX)
                } else {
                    GraphResourceId(rng.next_usize(res_count) as u32)
                };
                reads.push(PassResourceAccess {
                    resource: rid,
                    access: states[rng.next_usize(states.len())],
                });
            }
            if rng.next_usize(2) == 0 {
                let rid = GraphResourceId(rng.next_usize(res_count) as u32);
                writes.push(PassResourceAccess {
                    resource: rid,
                    access: states[rng.next_usize(states.len())],
                });
            }
            if rng.next_usize(3) == 0 {
                let dep = if round % 19 == 0 {
                    GraphPassId(u32::MAX)
                } else {
                    GraphPassId(rng.next_usize(pass_count) as u32)
                };
                deps.push(dep);
            }
            g.add_pass(
                format!("pass{p}"),
                pass_kinds[rng.next_usize(pass_kinds.len())],
                reads,
                writes,
                deps,
            );
        }
        if round % 5 == 0 {
            g.mark_export(
                GraphResourceId(rng.next_usize(res_count) as u32),
                states[rng.next_usize(states.len())],
            );
        }
        if let Ok(compiled) = g.compile() {
            assert_eq!(compiled.execution_order.len(), pass_count);
            assert_eq!(compiled.passes.len(), pass_count);
        }
    }

    assert!(
        start.elapsed().as_secs_f64() < HANG_GUARD_SECS,
        "tiling/allocator/render_graph fuzz test exceeded {HANG_GUARD_SECS}s: {:?}",
        start.elapsed()
    );
}
