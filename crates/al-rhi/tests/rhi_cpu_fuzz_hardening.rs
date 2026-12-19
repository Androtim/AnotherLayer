//! Deterministic CPU-only mutation, malformed-payload, and boundary hardening suite for
//! `al-rhi` pure-CPU parsers and controllers.
//!
//! Strictly CPU-only (zero Vulkan device creation, zero WSI/GPU calls). Exercises:
//! - `al_rhi::pso_prewarm`: `WarmupManifest` (`ALPW`) decoding under truncations, trailing bytes,
//!   mutated bytes, and forged valid-checksum headers (`entry_count = 0xFFFF_FFFF`, bad version,
//!   non-zero flags, unsorted/duplicate keys), plus `PrewarmConfig` NaN/Inf/0/usize::MAX limits.
//! - `al_rhi::enhanced_barriers`: arbitrary/invalid sync, access, layout, and subresource masks,
//!   split-barrier state machine interleaving, and `VkDependencyInfo` / `coalesce` invariants.
//! - `al_rhi::pm4`: Type-3 header decoding, 16-bit state tags, empty/truncated/overflowing/random
//!   streams, and mutated multi-pass graphics+compute PM4 streams.
//! - `al_rhi` adaptive VRAM budget controller & allocator under NaN/0/`u64::MAX` snapshots.

use al_core::{sha256, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_rhi::cmd_translate::{
    GuestBufferDesc, GuestBufferId, GuestBufferRole, GuestImageDesc, GuestImageId, GuestImageRole,
    GuestPipelineDesc, GuestPipelineId, GuestPipelineKind, GuestResourceState,
};
use al_rhi::d3d12_vk_exec::{
    build_rt_shader_group_descs, d3d12_patch_topology_control_points,
    d3d12_shading_rate_combiner_to_vk, d3d12_shading_rate_enum_to_size,
    d3d12_shading_rate_to_vk_extent, map_sbt_region_to_vk_aligned, pack_sbt_buffer,
    resolve_tessellation_patch_control_points, validate_vk_pipeline_cache_header, D3d12ExecCommand,
    D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    PipelineCacheDeviceKey, SbtAlignment, SbtRecord, VK_PIPELINE_CACHE_HEADER_MIN_BYTES,
    VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
};
use al_rhi::enhanced_barriers::{
    coalesce_barriers_with_stats, translate_barrier_access, translate_barrier_layout,
    translate_barrier_layout_for_resource, translate_barrier_sync,
    translate_barrier_sync_with_caps, translate_buffer_barrier, translate_global_barrier,
    translate_subresource_range, translate_texture_barrier, valid_access_mask_for_stages,
    BarrierQueueKind, BufferBarrierResourceInfo, D3d12BarrierAccess, D3d12BarrierGroup,
    D3d12BarrierGroupPtr, D3d12BarrierLayout, D3d12BarrierSubresourceRange, D3d12BarrierSync,
    D3d12GlobalBarrier, D3d12TextureBarrierFlags, EnhancedBarrierDesc, EnhancedBarrierTranslator,
    Sync2DeviceCaps, TextureBarrierResourceInfo, TranslatedBarrier, TranslatedBarrierBatch,
    VkAccessFlags2, VkImageLayout, VkPipelineStageFlags2,
};
use al_rhi::pm4::{
    decode_pm4_stream, decode_resource_state_tag, decode_type3_header, encode_resource_state_tag,
    encode_type3_header, Pm4EventKind, Pm4IndexType, Pm4Opcode, Pm4ResourceTable, Pm4StreamEncoder,
    CTX_REG_BLEND_STATE, CTX_REG_COLOR_TARGET_ID, CTX_REG_DEPTH_STATE, CTX_REG_DEPTH_TARGET_ID,
    CTX_REG_PASS_CONTROL, CTX_REG_TARGET_HEIGHT, CTX_REG_TARGET_WIDTH, PM4_SHADER_TYPE_COMPUTE,
    PM4_SHADER_TYPE_GRAPHICS, SH_REG_PIPELINE_ID, SH_REG_STORAGE_BASE, SH_REG_TEXTURE_BASE,
    SH_REG_UBO_BASE, SH_REG_VERTEX_BUFFER_BASE,
};
use al_rhi::pso_prewarm::{
    PipelineKey, PrewarmConfig, PrewarmPriority, PsoCompiler, PsoPrewarmer, WarmupManifest,
    WarmupManifestEntry, PREWARM_MANIFEST_MAGIC, PREWARM_MANIFEST_VERSION,
};
use al_rhi::{
    AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig, GpuResourceAllocator,
    MemoryBudgetSnapshot,
};
use al_shader::crc32_ieee;
use std::sync::Arc;
use std::time::Instant;

/// Deterministic 64-bit `splitmix64` PRNG for reproducible fuzzing.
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

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn mutate_bytes(&mut self, seed_buf: &[u8]) -> Vec<u8> {
        if seed_buf.is_empty() {
            return Vec::new();
        }
        let mut out = seed_buf.to_vec();
        match self.next_usize(5) {
            0 => {
                let flips = 1 + self.next_usize(6);
                for _ in 0..flips {
                    let idx = self.next_usize(out.len());
                    let bit = 1u8 << self.next_usize(8);
                    out[idx] ^= bit;
                }
            }
            1 => {
                let start = self.next_usize(out.len());
                let len = 1 + self.next_usize(16.min(out.len() - start));
                for b in &mut out[start..start + len] {
                    *b = self.next_u64() as u8;
                }
            }
            2 => {
                let poisons = [0xFFFF_FFFFu32, 0x8000_0000u32, 0x7FFF_FFFFu32, 0u32];
                if out.len() >= 4 {
                    let off = self.next_usize(out.len() - 3);
                    let val = poisons[self.next_usize(poisons.len())];
                    out[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            3 => {
                let new_len = self.next_usize(out.len());
                out.truncate(new_len);
            }
            _ => {
                let extra = 1 + self.next_usize(32);
                for _ in 0..extra {
                    out.push(self.next_u64() as u8);
                }
            }
        }
        out
    }

    fn mutate_u32_words(&mut self, seed_words: &[u32]) -> Vec<u32> {
        if seed_words.is_empty() {
            return Vec::new();
        }
        let mut out = seed_words.to_vec();
        match self.next_usize(5) {
            0 => {
                let idx = self.next_usize(out.len());
                out[idx] ^= 1u32 << self.next_usize(32);
            }
            1 => {
                let idx = self.next_usize(out.len());
                out[idx] = self.next_u32();
            }
            2 => {
                let poisons = [0u32, 1, 0xFFFF_FFFF, 0x8000_0000, 0xC000_0000, 0x3FFF_FFFF];
                let idx = self.next_usize(out.len());
                out[idx] = poisons[self.next_usize(poisons.len())];
            }
            3 => {
                let new_len = self.next_usize(out.len());
                out.truncate(new_len);
            }
            _ => {
                let extra = 1 + self.next_usize(8);
                for _ in 0..extra {
                    out.push(self.next_u32());
                }
            }
        }
        out
    }
}

/// Helper that seals an arbitrary ALPW body with valid IEEE CRC-32 and SHA-256 trailers
/// so malformed header/entry validation paths are reached directly past checksum gates.
fn seal_forged_alpw(body: &[u8]) -> Vec<u8> {
    let mut out = body.to_vec();
    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    let digest = sha256(&out);
    out.extend_from_slice(&digest);
    out
}

fn build_forged_alpw(
    magic: [u8; 4],
    version: u32,
    flags: u32,
    entry_count: u32,
    snapshot_frame: u64,
    entries: &[WarmupManifestEntry],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(24 + entries.len() * 32);
    body.extend_from_slice(&magic);
    body.extend_from_slice(&version.to_le_bytes());
    body.extend_from_slice(&flags.to_le_bytes());
    body.extend_from_slice(&entry_count.to_le_bytes());
    body.extend_from_slice(&snapshot_frame.to_le_bytes());
    for entry in entries {
        body.extend_from_slice(&entry.key.to_le_bytes());
        body.extend_from_slice(&entry.hit_count.to_le_bytes());
        body.extend_from_slice(&entry.last_used_frame.to_le_bytes());
    }
    seal_forged_alpw(&body)
}

#[test]
fn alpw_warmup_manifest_rejects_truncations_mutations_and_forged_headers() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1360_A1F0_0001);

    // Valid empty & populated round-trips.
    let empty = WarmupManifest::new(0, []);
    let empty_bytes = empty.encode();
    assert_eq!(
        WarmupManifest::decode(&empty_bytes).expect("decode empty"),
        empty
    );

    let entries = vec![
        WarmupManifestEntry {
            key: PipelineKey::from_u64(30),
            hit_count: 2,
            last_used_frame: 10,
        },
        WarmupManifestEntry {
            key: PipelineKey::from_u64(10),
            hit_count: 5,
            last_used_frame: 20,
        },
        WarmupManifestEntry {
            key: PipelineKey::from_u64(10),
            hit_count: 7,
            last_used_frame: 25,
        },
        WarmupManifestEntry {
            key: PipelineKey::from_u128(0xDEAD_BEEF_CAFE_BABE_0000_0000_0000_0001),
            hit_count: u64::MAX,
            last_used_frame: u64::MAX,
        },
    ];
    let manifest = WarmupManifest::new(42, entries);
    assert_eq!(manifest.entries().len(), 3);
    assert_eq!(manifest.entries()[0].hit_count, 12);
    let encoded = manifest.encode();
    let decoded = WarmupManifest::decode(&encoded).expect("decode populated manifest");
    assert_eq!(decoded, manifest);
    assert_eq!(decoded.entries_by_hotness().len(), 3);

    // Every single prefix truncation must fail cleanly.
    for len in 0..encoded.len() {
        assert!(
            WarmupManifest::decode(&encoded[..len]).is_err(),
            "truncated length {len} must fail"
        );
    }

    // Trailing garbage bytes must fail cleanly.
    let mut with_trailer = encoded.clone();
    with_trailer.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    assert!(WarmupManifest::decode(&with_trailer).is_err());

    // Forged valid-checksum headers testing huge counts, bad magic/version/flags, unsorted/dup keys.
    let k1 = PipelineKey::from_u64(1);
    let k2 = PipelineKey::from_u64(2);
    let e1 = WarmupManifestEntry {
        key: k1,
        hit_count: 1,
        last_used_frame: 1,
    };
    let e2 = WarmupManifestEntry {
        key: k2,
        hit_count: 1,
        last_used_frame: 2,
    };
    let forged_cases = vec![
        build_forged_alpw(*b"NOPE", PREWARM_MANIFEST_VERSION, 0, 0, 0, &[]),
        build_forged_alpw(PREWARM_MANIFEST_MAGIC, 0, 0, 0, 0, &[]),
        build_forged_alpw(PREWARM_MANIFEST_MAGIC, 2, 0, 0, 0, &[]),
        build_forged_alpw(PREWARM_MANIFEST_MAGIC, u32::MAX, 0, 0, 0, &[]),
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            1,
            0,
            0,
            &[],
        ),
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            u32::MAX,
            0,
            0,
            &[],
        ),
        // Huge entry_count with 0 payload bytes (must reject before Vec::with_capacity).
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            0,
            u32::MAX,
            0,
            &[],
        ),
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            0,
            0x8000_0000,
            0,
            &[],
        ),
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            0,
            0x0800_0000,
            0,
            &[],
        ),
        // Mismatched entry_count vs actual payload length.
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            0,
            2,
            0,
            &[e1],
        ),
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            0,
            0,
            0,
            &[e1],
        ),
        // Duplicate keys with valid checksum.
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            0,
            2,
            0,
            &[e1, e1],
        ),
        // Descending keys with valid checksum.
        build_forged_alpw(
            PREWARM_MANIFEST_MAGIC,
            PREWARM_MANIFEST_VERSION,
            0,
            2,
            0,
            &[e2, e1],
        ),
    ];
    for forged in &forged_cases {
        assert!(WarmupManifest::decode(forged).is_err());
    }

    // 2,000 deterministic mutations across valid encoded manifests + random blobs.
    for iter in 0..2_000 {
        let mut mutated = if iter % 3 == 0 {
            let len = rng.next_usize(256);
            let mut raw = vec![0u8; len];
            for b in &mut raw {
                *b = rng.next_u64() as u8;
            }
            raw
        } else {
            rng.mutate_bytes(&encoded)
        };
        if mutated == encoded {
            mutated[0] ^= 0x01;
        }
        assert!(WarmupManifest::decode(&mutated).is_err());
    }

    assert!(
        WarmupManifest::load_from_file(std::path::Path::new("nonexistent_alpw_fuzz.bin")).is_err()
    );

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "ALPW manifest fuzz test took too long: {:?}",
        start.elapsed()
    );
}

#[derive(Default)]
struct NoopCpuCompiler;

impl PsoCompiler for NoopCpuCompiler {
    type Desc = u64;
    type Output = u64;

    fn compile(
        &self,
        _key: PipelineKey,
        desc: &Self::Desc,
    ) -> Result<Self::Output, al_core::AlError> {
        Ok(*desc)
    }
}

#[test]
fn prewarm_config_and_adaptive_vram_controller_handle_nan_zero_and_u64_max() {
    // PrewarmConfig invalid configurations must return Err without panicking.
    let bad_configs = [
        PrewarmConfig {
            headroom_fraction: f32::NAN,
            ..Default::default()
        },
        PrewarmConfig {
            headroom_fraction: 0.0,
            ..Default::default()
        },
        PrewarmConfig {
            headroom_fraction: 0.99,
            ..Default::default()
        },
        PrewarmConfig {
            pressure_ema_alpha: f32::NAN,
            ..Default::default()
        },
        PrewarmConfig {
            pressure_ema_alpha: 0.0,
            ..Default::default()
        },
        PrewarmConfig {
            throttle_start_ratio: 0.9,
            throttle_full_ratio: 0.5,
            ..Default::default()
        },
        PrewarmConfig {
            throttle_start_ratio: f32::NAN,
            ..Default::default()
        },
        PrewarmConfig {
            max_workers_cap: Some(0),
            ..Default::default()
        },
    ];
    for cfg in &bad_configs {
        assert!(cfg.validate().is_err());
        for hw in [0usize, 1, 8, usize::MAX] {
            let pool = cfg.worker_pool_size(hw);
            assert!(pool >= 1);
        }
        for pressure in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
            0.0,
            0.75,
            5.0,
        ] {
            let budget = cfg.active_background_budget(8, pressure);
            assert!((1..=8).contains(&budget));
        }
    }

    // Exercise single-worker PsoPrewarmer headroom throttling under extreme ratios.
    let prewarmer = PsoPrewarmer::with_hardware_parallelism(
        Arc::new(NoopCpuCompiler),
        2,
        PrewarmConfig::default(),
    )
    .expect("create single-worker prewarmer");
    assert!(prewarmer.report_frame_headroom(0, 0) >= 1);
    assert!(prewarmer.report_frame_headroom(u64::MAX, 0) >= 1);
    assert!(prewarmer.report_frame_headroom(u64::MAX, 1) >= 1);
    assert!(prewarmer.report_frame_headroom(u64::MAX, u64::MAX) >= 1);
    let submit = prewarmer.submit(PipelineKey::from_u64(1), 77, PrewarmPriority::Background);
    assert_eq!(submit.key, PipelineKey::from_u64(1));
    prewarmer.wait_idle();
    prewarmer.shutdown();

    // AdaptiveBudgetConfig invalid NaN / Inf / inverted thresholds.
    let bad_vram_cfgs = [
        AdaptiveBudgetConfig {
            ema_alpha: f32::NAN,
            ..Default::default()
        },
        AdaptiveBudgetConfig {
            ema_alpha: 0.0,
            ..Default::default()
        },
        AdaptiveBudgetConfig {
            enter_elevated_ratio: f32::NAN,
            ..Default::default()
        },
        AdaptiveBudgetConfig {
            enter_elevated_ratio: 0.70,
            exit_elevated_ratio: 0.80,
            ..Default::default()
        },
        AdaptiveBudgetConfig {
            min_reported_budget_scale: f32::NAN,
            ..Default::default()
        },
        AdaptiveBudgetConfig {
            min_reported_budget_scale: 0.0,
            ..Default::default()
        },
    ];
    for cfg in &bad_vram_cfgs {
        assert!(cfg.validate().is_err());
        assert!(AdaptiveVramController::new(*cfg).is_err());
    }

    // AdaptiveVramController + GpuResourceAllocator + FlightRecorder under 0 / u64::MAX / oscillating budgets.
    let mut ctrl =
        AdaptiveVramController::new(AdaptiveBudgetConfig::default()).expect("default vram ctrl");
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry136-vram",
        "AnotherLayer",
        "entry136",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));

    let zero_snap = MemoryBudgetSnapshot {
        used_bytes: u64::MAX,
        budget_bytes: 0,
        external_process_bytes: u64::MAX,
        timestamp_ns: 0,
    };
    assert!(!zero_snap.is_valid());
    assert_eq!(zero_snap.headroom_bytes(), 0);
    assert_eq!(zero_snap.utilization_ratio(), 0.0);
    assert!(ctrl.update(&zero_snap).is_err());
    assert!(alloc
        .update_adaptive_budget(&mut ctrl, &zero_snap, Some(&rec))
        .is_err());

    let mut rng = SplitMix64::new(0x1360_B0D6_0002);
    let fixed_snaps = [
        MemoryBudgetSnapshot {
            used_bytes: 0,
            budget_bytes: u64::MAX,
            external_process_bytes: 0,
            timestamp_ns: 1,
        },
        MemoryBudgetSnapshot {
            used_bytes: u64::MAX,
            budget_bytes: u64::MAX,
            external_process_bytes: u64::MAX,
            timestamp_ns: 2,
        },
        MemoryBudgetSnapshot {
            used_bytes: u64::MAX,
            budget_bytes: 1,
            external_process_bytes: 0,
            timestamp_ns: 3,
        },
    ];
    for i in 0..1_000 {
        let snap = if i < fixed_snaps.len() {
            fixed_snaps[i]
        } else {
            MemoryBudgetSnapshot {
                used_bytes: rng.next_u64(),
                budget_bytes: rng.next_u64().max(1),
                external_process_bytes: rng.next_u64(),
                timestamp_ns: i as u64,
            }
        };
        let act = alloc
            .update_adaptive_budget(&mut ctrl, &snap, Some(&rec))
            .expect("valid non-zero budget updates cleanly");
        assert!(act.smoothed_utilization.is_finite());
        assert!(act.throttle_factor.is_finite() && (0.0..=1.0).contains(&act.throttle_factor));
        assert!(
            act.reported_budget_clamp_ratio.is_finite()
                && (0.0..=1.0).contains(&act.reported_budget_clamp_ratio)
        );
    }

    let telem = rec.snapshot(0);
    assert!(telem.memory.pressure_0_1.is_finite());
    assert!(!telem.to_summary_json().contains("NaN"));
}

#[test]
fn enhanced_barriers_fuzz_invalid_enums_bitmasks_subresources_and_splits() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1360_BA44_0003);
    let queues = [
        BarrierQueueKind::Direct,
        BarrierQueueKind::Compute,
        BarrierQueueKind::Copy,
    ];
    let caps_variants = [Sync2DeviceCaps::default(), Sync2DeviceCaps::core_1_3()];

    // Exhaustively test single-bit and extreme sync/access/layout values.
    let mut sync_samples = vec![
        D3d12BarrierSync::NONE,
        D3d12BarrierSync::SPLIT,
        D3d12BarrierSync::from_bits_retain(u32::MAX),
        D3d12BarrierSync::from_bits_retain(0x0400_0000),
        D3d12BarrierSync::from_bits_retain(0xFFFF_FFFE),
    ];
    for bit in 0..32 {
        sync_samples.push(D3d12BarrierSync::from_bits_retain(1u32 << bit));
    }

    let mut access_samples = vec![
        D3d12BarrierAccess::COMMON,
        D3d12BarrierAccess::NO_ACCESS,
        D3d12BarrierAccess::from_bits_retain(u32::MAX),
        D3d12BarrierAccess::from_bits_retain(0x7FFF_FFFF),
        D3d12BarrierAccess::from_bits_retain(0x3FFF_FFFF),
    ];
    for bit in 0..32 {
        access_samples.push(D3d12BarrierAccess::from_bits_retain(1u32 << bit));
    }

    for &sync in &sync_samples {
        let _ = translate_barrier_sync(sync);
        for &acc in &access_samples {
            for &q in &queues {
                for caps in &caps_variants {
                    let stage = translate_barrier_sync_with_caps(sync, acc, q, caps);
                    let translated_acc = translate_barrier_access(acc, stage, None, false);
                    let allowed = valid_access_mask_for_stages(stage);
                    assert_eq!(
                        translated_acc.0 & !allowed.0,
                        0,
                        "translated access {translated_acc:?} has illegal bits for stage {stage:?}"
                    );
                }
            }
        }
    }

    // Invalid and out-of-range D3d12BarrierLayout values.
    for raw_layout in (0u32..=40).chain([u32::MAX - 1, u32::MAX, 0xDEAD_BEEF]) {
        let layout = D3d12BarrierLayout(raw_layout);
        let _ = layout.is_read_only();
        let _ = translate_barrier_layout(layout);
        let _ = translate_barrier_layout_for_resource(layout, true);
    }

    // Subresource range edge cases including mip_levels=0, array_layers=0, u32::MAX.
    for _ in 0..500 {
        let range = D3d12BarrierSubresourceRange {
            index_or_first_mip_level: rng.next_u32(),
            num_mip_levels: if rng.next_usize(3) == 0 {
                0
            } else if rng.next_usize(4) == 0 {
                u32::MAX
            } else {
                rng.next_u32()
            },
            first_array_slice: rng.next_u32(),
            num_array_slices: rng.next_u32(),
            first_plane: rng.next_u32(),
            num_planes: rng.next_u32(),
        };
        let vk_range = translate_subresource_range(
            range,
            if rng.next_usize(4) == 0 {
                0
            } else {
                rng.next_u32()
            },
            if rng.next_usize(4) == 0 {
                0
            } else {
                rng.next_u32()
            },
            rng.next_u32(),
        );
        assert_ne!(vk_range.aspect_mask, 0);
    }

    // 1,500 randomized barriers through direct translators + stateful split-barrier translator + coalescer.
    let mut translator =
        EnhancedBarrierTranslator::new(BarrierQueueKind::Direct, Sync2DeviceCaps::core_1_3());
    let mut descs = Vec::with_capacity(256);
    for iter in 0..1_500 {
        let sync_before = D3d12BarrierSync::from_bits_retain(rng.next_u32());
        let sync_after = D3d12BarrierSync::from_bits_retain(rng.next_u32());
        let access_before = D3d12BarrierAccess::from_bits_retain(rng.next_u32());
        let access_after = D3d12BarrierAccess::from_bits_retain(rng.next_u32());
        let q = queues[iter % queues.len()];
        let caps = &caps_variants[iter % caps_variants.len()];

        let gb = D3d12GlobalBarrier {
            sync_before,
            sync_after,
            access_before,
            access_after,
        };
        let mb = translate_global_barrier(&gb, q, caps, None);
        assert!(valid_access_mask_for_stages(mb.src_stage_mask).contains(mb.src_access_mask));
        assert!(valid_access_mask_for_stages(mb.dst_stage_mask).contains(mb.dst_access_mask));

        let bb = translate_buffer_barrier(
            sync_before,
            sync_after,
            access_before,
            access_after,
            rng.next_u64(),
            rng.next_u64(),
            if iter % 5 == 0 { 0 } else { rng.next_u64() },
            q,
            caps,
            None,
        );
        assert!(valid_access_mask_for_stages(bb.src_stage_mask).contains(bb.src_access_mask));
        assert!(valid_access_mask_for_stages(bb.dst_stage_mask).contains(bb.dst_access_mask));

        let layout_before = D3d12BarrierLayout(if iter % 7 == 0 {
            u32::MAX
        } else {
            rng.next_u32() % 35
        });
        let layout_after = D3d12BarrierLayout(if iter % 9 == 0 {
            u32::MAX
        } else {
            rng.next_u32() % 35
        });
        let res = TextureBarrierResourceInfo {
            vk_image: (iter % 8) as u64 + 1,
            mip_levels: (rng.next_u32() % 8),
            array_layers: (rng.next_u32() % 6),
            aspect_mask: rng.next_u32(),
            is_swapchain: (iter & 1) == 0,
            tracked_layout: if iter % 3 == 0 {
                Some(VkImageLayout::GENERAL)
            } else {
                None
            },
        };
        let sub = D3d12BarrierSubresourceRange::all();
        let flags = D3d12TextureBarrierFlags::from_bits_retain(rng.next_u32());
        let tb = translate_texture_barrier(
            sync_before,
            sync_after,
            access_before,
            access_after,
            layout_before,
            layout_after,
            res,
            sub,
            flags,
            q,
            caps,
            None,
        );
        if let TranslatedBarrier::Image(ib) = tb {
            assert_ne!(ib.new_layout, VkImageLayout::UNDEFINED);
            if ib.old_layout == VkImageLayout::UNDEFINED {
                assert_eq!(ib.src_access_mask, VkAccessFlags2::NONE);
            }
            assert!(valid_access_mask_for_stages(ib.src_stage_mask).contains(ib.src_access_mask));
            assert!(valid_access_mask_for_stages(ib.dst_stage_mask).contains(ib.dst_access_mask));
        }

        let desc = match iter % 3 {
            0 => EnhancedBarrierDesc::Global(gb),
            1 => EnhancedBarrierDesc::Buffer {
                sync_before,
                sync_after,
                access_before,
                access_after,
                resource: BufferBarrierResourceInfo {
                    vk_buffer: (iter % 4) as u64 + 1,
                },
                offset: 0,
                size: u64::MAX,
            },
            _ => EnhancedBarrierDesc::Texture {
                sync_before,
                sync_after,
                access_before,
                access_after,
                layout_before,
                layout_after,
                resource: res,
                subresources: sub,
                flags,
            },
        };
        descs.push(desc);
    }

    let mut batch = translator.translate_descs(&descs);
    let flushed = translator.flush_pending_splits();
    assert_eq!(translator.pending_split_count(), 0);
    let _ = batch.coalesce();
    let _ = batch.as_vk_dependency_info();
    let _ = flushed.as_vk_dependency_info();

    // Direct coalesce_barriers_with_stats fuzzing with arbitrary stage/access/layout values.
    let mut flat = Vec::with_capacity(64);
    for mb in &batch.memory_barriers {
        flat.push(TranslatedBarrier::Memory(*mb));
    }
    for bb in &batch.buffer_barriers {
        flat.push(TranslatedBarrier::Buffer(*bb));
    }
    for ib in &batch.image_barriers {
        flat.push(TranslatedBarrier::Image(*ib));
    }
    let _ = coalesce_barriers_with_stats(&flat);

    // Raw FFI group safety edge cases: null ptr, 0 count, unknown barrier_type.
    let groups = [
        D3d12BarrierGroup {
            barrier_type: 0xFFFF_FFFF,
            num_barriers: 16,
            barriers: D3d12BarrierGroupPtr {
                raw: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
            },
        },
        D3d12BarrierGroup {
            barrier_type: 0,
            num_barriers: 0,
            barriers: D3d12BarrierGroupPtr {
                raw: std::ptr::null(),
            },
        },
        D3d12BarrierGroup {
            barrier_type: 1,
            num_barriers: 8,
            barriers: D3d12BarrierGroupPtr {
                raw: std::ptr::null(),
            },
        },
    ];
    // SAFETY: Every group above either has null pointer, zero count, or invalid barrier_type,
    // all of which are ignored without dereferencing.
    let ffi_batch: TranslatedBarrierBatch = unsafe {
        translator.translate_barrier_groups(
            &groups,
            |_| TextureBarrierResourceInfo::default(),
            |_| BufferBarrierResourceInfo::default(),
        )
    };
    assert!(ffi_batch.is_empty());

    // Confirm VkPipelineStageFlags2 / VkAccessFlags2 stay type-checked.
    let _ = VkPipelineStageFlags2::NONE;

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "enhanced_barriers fuzz test took too long: {:?}",
        start.elapsed()
    );
}

fn build_valid_pm4_seed() -> (Vec<u32>, Pm4ResourceTable) {
    let mut res = Pm4ResourceTable::new();
    res.register_buffer(
        GuestBufferId(1),
        GuestBufferDesc {
            size_bytes: 1024,
            element_count: 64,
            stride_bytes: 16,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::VertexBuffer,
        },
    );
    res.register_buffer(
        GuestBufferId(2),
        GuestBufferDesc {
            size_bytes: 1024,
            element_count: 512,
            stride_bytes: 2,
            role: GuestBufferRole::Index,
            initial_state: GuestResourceState::IndexBuffer,
        },
    );
    res.register_buffer(
        GuestBufferId(3),
        GuestBufferDesc {
            size_bytes: 1024,
            element_count: 64,
            stride_bytes: 16,
            role: GuestBufferRole::Uniform,
            initial_state: GuestResourceState::UniformBuffer,
        },
    );
    res.register_buffer(
        GuestBufferId(4),
        GuestBufferDesc {
            size_bytes: 1024,
            element_count: 64,
            stride_bytes: 16,
            role: GuestBufferRole::ComputeOutput,
            initial_state: GuestResourceState::StorageReadWrite,
        },
    );
    res.register_buffer(
        GuestBufferId(5),
        GuestBufferDesc {
            size_bytes: 1024,
            element_count: 16,
            stride_bytes: 20,
            role: GuestBufferRole::IndirectArgs,
            initial_state: GuestResourceState::StorageReadWrite,
        },
    );
    res.register_image(
        GuestImageId(10),
        GuestImageDesc {
            width: 64,
            height: 64,
            role: GuestImageRole::ColorTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    res.register_image(
        GuestImageId(11),
        GuestImageDesc {
            width: 64,
            height: 64,
            role: GuestImageRole::DepthTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    res.register_image(
        GuestImageId(12),
        GuestImageDesc {
            width: 64,
            height: 64,
            role: GuestImageRole::Sampled2d,
            initial_state: GuestResourceState::ShaderRead,
        },
    );
    res.register_pipeline(
        GuestPipelineId(1),
        GuestPipelineDesc {
            kind: GuestPipelineKind::Graphics,
        },
    );
    res.register_pipeline(
        GuestPipelineId(2),
        GuestPipelineDesc {
            kind: GuestPipelineKind::Compute,
        },
    );

    let mut enc = Pm4StreamEncoder::new();
    enc.nop(&[0x1234_5678]).expect("nop");
    enc.set_sh_reg(PM4_SHADER_TYPE_COMPUTE, SH_REG_PIPELINE_ID, &[2])
        .expect("bind compute");
    enc.set_sh_reg(
        PM4_SHADER_TYPE_COMPUTE,
        SH_REG_UBO_BASE,
        &[0, 3, 0, 0, 64, 0],
    )
    .expect("ubo");
    enc.set_sh_reg(
        PM4_SHADER_TYPE_COMPUTE,
        SH_REG_STORAGE_BASE,
        &[1, 4, 0, 0, 64, 0, 1],
    )
    .expect("storage");
    enc.dispatch_direct(2, 2, 1).expect("dispatch");
    enc.acquire_mem_buffer(
        GuestBufferId(5),
        0,
        1024,
        GuestResourceState::StorageReadWrite,
        GuestResourceState::IndirectBuffer,
    )
    .expect("acquire indirect");
    enc.dispatch_indirect(GuestBufferId(5), 0)
        .expect("dispatch indirect");
    enc.event_write(Pm4EventKind::CsDone, 1).expect("event");

    enc.acquire_mem_buffer(
        GuestBufferId(4),
        0,
        256,
        GuestResourceState::StorageReadWrite,
        GuestResourceState::ShaderRead,
    )
    .expect("acquire buf");
    enc.acquire_mem_image(
        GuestImageId(10),
        false,
        GuestResourceState::Undefined,
        GuestResourceState::ColorAttachment,
    )
    .expect("acquire img");
    enc.acquire_mem_image(
        GuestImageId(11),
        true,
        GuestResourceState::Undefined,
        GuestResourceState::DepthAttachment,
    )
    .expect("acquire depth");
    enc.set_context_reg(CTX_REG_COLOR_TARGET_ID, &[10])
        .expect("ct");
    enc.set_context_reg(CTX_REG_DEPTH_TARGET_ID, &[11])
        .expect("dt");
    enc.set_context_reg(CTX_REG_TARGET_WIDTH, &[64]).expect("w");
    enc.set_context_reg(CTX_REG_TARGET_HEIGHT, &[64])
        .expect("h");
    enc.set_context_reg(CTX_REG_BLEND_STATE, &[0])
        .expect("blend");
    enc.set_context_reg(CTX_REG_DEPTH_STATE, &[0])
        .expect("depth");
    enc.set_context_reg(CTX_REG_PASS_CONTROL, &[1])
        .expect("begin pass");
    enc.set_viewport_scissor(0.0, 0.0, 64.0, 64.0, 0.0, 1.0, 0, 0, 64, 64)
        .expect("vp");
    enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_PIPELINE_ID, &[1])
        .expect("bind gfx");
    enc.set_sh_reg(
        PM4_SHADER_TYPE_GRAPHICS,
        SH_REG_VERTEX_BUFFER_BASE,
        &[1, 0, 0, 16, 16],
    )
    .expect("vb");
    enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_TEXTURE_BASE, &[0, 12])
        .expect("tex");
    enc.index_type(Pm4IndexType::U16).expect("idx type");
    enc.index_base(GuestBufferId(2), 0, 12).expect("idx base");
    enc.draw_index_2(6, 1, 0, 0, 0).expect("draw");
    enc.draw_index_indirect(GuestBufferId(5), 0, 20)
        .expect("draw indirect");
    enc.draw_index_indirect_multi(GuestBufferId(5), 0, 2, 20)
        .expect("draw indirect multi");
    enc.set_context_reg(CTX_REG_PASS_CONTROL, &[0])
        .expect("end pass");
    enc.event_write(Pm4EventKind::PsDone, 2).expect("ps done");

    (enc.into_words(), res)
}

#[test]
fn pm4_decoder_fuzzing_and_malformed_stream_hardening() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1360_FA44_0004);

    // Exhaustive 16-bit resource state tag check.
    for tag in 0..=u16::MAX {
        let decoded = decode_resource_state_tag(tag);
        if tag <= 10 {
            let st = decoded.expect("known state tag");
            assert_eq!(encode_resource_state_tag(st), tag);
        } else {
            assert!(decoded.is_none());
        }
    }

    // Header encoder boundary checks.
    assert!(encode_type3_header(0, Pm4Opcode::Nop, 0).is_err());
    assert!(encode_type3_header(16_385, Pm4Opcode::Nop, 0).is_err());
    assert!(encode_type3_header(1, Pm4Opcode::Nop, 2).is_err());

    // Header decoder fuzzing across reserved bits, non-Type-3 packets, and all 256 opcodes.
    for raw_op in 0u8..=u8::MAX {
        let hdr = (3u32 << 30) | (u32::from(raw_op) << 8);
        let res = decode_type3_header(hdr);
        assert_eq!(res.is_ok(), Pm4Opcode::from_raw(raw_op).is_some());
    }
    for _ in 0..2_000 {
        let _ = decode_type3_header(rng.next_u32());
    }

    let (seed_words, res) = build_valid_pm4_seed();
    let baseline = decode_pm4_stream(&seed_words, &res).expect("seed PM4 stream is valid");
    assert!(baseline.packet_count > 10);

    // Explicit edge-case rejections.
    assert!(decode_pm4_stream(&[], &res).is_err());
    let huge_len_hdr = encode_type3_header(16_384, Pm4Opcode::Nop, 0).expect("hdr");
    assert!(decode_pm4_stream(&[huge_len_hdr], &res).is_err());

    // Prefix truncations of valid PM4 stream must all fail cleanly (except exact valid boundaries).
    for len in 0..seed_words.len() {
        let _ = decode_pm4_stream(&seed_words[..len], &res);
    }

    // 2,000 deterministic mutations of the valid multi-pass PM4 stream.
    for _ in 0..2_000 {
        let mutated = rng.mutate_u32_words(&seed_words);
        let _ = decode_pm4_stream(&mutated, &res);
    }

    // 1,000 completely random &[u32] streams (lengths 1..=48).
    for _ in 0..1_000 {
        let len = 1 + rng.next_usize(48);
        let mut words = Vec::with_capacity(len);
        for _ in 0..len {
            words.push(rng.next_u32());
        }
        let _ = decode_pm4_stream(&words, &res);
    }

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "PM4 decoder fuzz test took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn vk_pipeline_cache_header_validation_fuzz_hardening() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x2920_CACA_0001);
    let key = PipelineCacheDeviceKey {
        vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 0x0001_0002,
        pipeline_cache_uuid: [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 9, 10, 11, 12, 13, 14, 15, 16,
        ],
    };

    let make_hdr =
        |hdr_sz: u32, hdr_ver: u32, vendor: u32, device: u32, uuid: [u8; 16], tail_len: usize| {
            let mut out = Vec::with_capacity(32 + tail_len);
            out.extend_from_slice(&hdr_sz.to_le_bytes());
            out.extend_from_slice(&hdr_ver.to_le_bytes());
            out.extend_from_slice(&vendor.to_le_bytes());
            out.extend_from_slice(&device.to_le_bytes());
            out.extend_from_slice(&uuid);
            out.resize(32 + tail_len, 0xAA);
            out
        };

    let valid = make_hdr(
        VK_PIPELINE_CACHE_HEADER_MIN_BYTES as u32,
        VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
        key.vendor_id,
        key.device_id,
        key.pipeline_cache_uuid,
        64,
    );
    assert!(validate_vk_pipeline_cache_header(&valid, &key));
    let valid_ext = make_hdr(
        48,
        1,
        key.vendor_id,
        key.device_id,
        key.pipeline_cache_uuid,
        64,
    );
    assert!(validate_vk_pipeline_cache_header(&valid_ext, &key));

    // All truncations below minimum header size must reject.
    for len in 0..VK_PIPELINE_CACHE_HEADER_MIN_BYTES {
        assert!(!validate_vk_pipeline_cache_header(&valid[..len], &key));
    }

    // Bad headerSize, version, vendor, device, UUID.
    assert!(!validate_vk_pipeline_cache_header(
        &make_hdr(
            0,
            1,
            key.vendor_id,
            key.device_id,
            key.pipeline_cache_uuid,
            64
        ),
        &key
    ));
    assert!(!validate_vk_pipeline_cache_header(
        &make_hdr(
            31,
            1,
            key.vendor_id,
            key.device_id,
            key.pipeline_cache_uuid,
            64
        ),
        &key
    ));
    assert!(!validate_vk_pipeline_cache_header(
        &make_hdr(
            97,
            1,
            key.vendor_id,
            key.device_id,
            key.pipeline_cache_uuid,
            64
        ),
        &key
    ));
    assert!(!validate_vk_pipeline_cache_header(
        &make_hdr(
            u32::MAX,
            1,
            key.vendor_id,
            key.device_id,
            key.pipeline_cache_uuid,
            64
        ),
        &key
    ));
    for bad_ver in [0u32, 2, 0xFFFF_FFFF] {
        assert!(!validate_vk_pipeline_cache_header(
            &make_hdr(
                32,
                bad_ver,
                key.vendor_id,
                key.device_id,
                key.pipeline_cache_uuid,
                16
            ),
            &key
        ));
    }
    assert!(!validate_vk_pipeline_cache_header(
        &make_hdr(
            32,
            1,
            key.vendor_id ^ 1,
            key.device_id,
            key.pipeline_cache_uuid,
            16
        ),
        &key
    ));
    assert!(!validate_vk_pipeline_cache_header(
        &make_hdr(
            32,
            1,
            key.vendor_id,
            key.device_id ^ 1,
            key.pipeline_cache_uuid,
            16
        ),
        &key
    ));
    let mut bad_uuid = key.pipeline_cache_uuid;
    bad_uuid[15] ^= 0x80;
    assert!(!validate_vk_pipeline_cache_header(
        &make_hdr(32, 1, key.vendor_id, key.device_id, bad_uuid, 16),
        &key
    ));

    // 1,000 deterministic mutations + random blobs.
    for i in 0..1_000 {
        let blob = if i % 2 == 0 {
            rng.mutate_bytes(&valid)
        } else {
            let len = rng.next_usize(128);
            (0..len).map(|_| rng.next_u64() as u8).collect()
        };
        let _ = validate_vk_pipeline_cache_header(&blob, &key);
    }

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "vk_pipeline_cache_header fuzz test took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn rt_sbt_alignment_packing_and_shader_group_descs_fuzz_hardening() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x2920_5B70_0002);

    // Explicit overflow / wrap-to-zero / oversized alignment regressions.
    let overflow_align = SbtAlignment::from_adapter_props(32, 64, u32::MAX);
    let h32 = [0xABu8; 32];
    assert!(
        pack_sbt_buffer(overflow_align, SbtRecord::handle_only(&h32), &[], &[], &[]).is_err(),
        "oversized base_alignment must fail safely instead of OOM"
    );
    let huge_handle_align = SbtAlignment::from_adapter_props(32, u32::MAX, u32::MAX);
    assert!(pack_sbt_buffer(
        huge_handle_align,
        SbtRecord::handle_only(&h32),
        &[],
        &[],
        &[]
    )
    .is_err());

    let normal = SbtAlignment::from_adapter_props(32, 32, 64);
    assert!(
        map_sbt_region_to_vk_aligned(u64::MAX - 15, 16, 64, 32, normal, false).is_err(),
        "BDA wraparound to zero must be rejected"
    );
    assert!(
        map_sbt_region_to_vk_aligned(0x1000, 0, u64::MAX, 32, normal, true).is_err(),
        "raygen size alignment overflow must be rejected"
    );
    // Misaligned BDA, undersized stride, misaligned stride.
    assert!(map_sbt_region_to_vk_aligned(0x1004, 0, 64, 32, normal, false).is_err());
    assert!(map_sbt_region_to_vk_aligned(0x1000, 0, 64, 16, normal, false).is_err());
    assert!(map_sbt_region_to_vk_aligned(0x1000, 0, 64, 48, normal, false).is_err());
    // Zero BDA or zero size returns empty default region cleanly.
    assert_eq!(
        map_sbt_region_to_vk_aligned(0, 0, 64, 32, normal, false)
            .expect("zero bda")
            .size,
        0
    );
    assert_eq!(
        map_sbt_region_to_vk_aligned(0x1000, 0, 0, 32, normal, true)
            .expect("zero size")
            .size,
        0
    );

    // 600 randomized SbtAlignment / pack_sbt_buffer / map_sbt_region_to_vk_aligned cases.
    let align_choices = [0u32, 1, 16, 32, 64, 128, 256, 1024, u32::MAX];
    let payload_choices = [0usize, 1, 7, 16, 32, 48, 96];
    let h_pool = [0x5Au8; 256];
    let d_pool = [0xC3u8; 128];
    for iter in 0..600 {
        let hs = align_choices[rng.next_usize(align_choices.len())];
        let ha = align_choices[rng.next_usize(align_choices.len())];
        let ba = align_choices[rng.next_usize(align_choices.len())];
        let align = SbtAlignment::from_adapter_props(hs, ha, ba);
        let eff_hs = align.effective_handle_size();
        assert!(eff_hs > 0);
        let _ = align.aligned_record_stride(if iter % 17 == 0 {
            u64::MAX
        } else {
            rng.next_u64() % 512
        });

        let handle_len = if iter % 5 == 0 {
            rng.next_usize(96)
        } else {
            (eff_hs as usize).min(h_pool.len())
        };
        let p_len = payload_choices[rng.next_usize(payload_choices.len())];
        let rg = SbtRecord {
            handle: &h_pool[..handle_len],
            data: &d_pool[..p_len],
        };
        let ms_count = rng.next_usize(4);
        let ms: Vec<SbtRecord<'_>> = (0..ms_count)
            .map(|_| SbtRecord {
                handle: &h_pool[..handle_len],
                data: &d_pool[..payload_choices[rng.next_usize(payload_choices.len())]],
            })
            .collect();
        let hg_count = rng.next_usize(4);
        let hg: Vec<SbtRecord<'_>> = (0..hg_count)
            .map(|_| SbtRecord {
                handle: &h_pool[..handle_len],
                data: &d_pool[..payload_choices[rng.next_usize(payload_choices.len())]],
            })
            .collect();
        let cb_count = rng.next_usize(3);
        let cb: Vec<SbtRecord<'_>> = (0..cb_count)
            .map(|_| SbtRecord {
                handle: &h_pool[..handle_len],
                data: &d_pool[..payload_choices[rng.next_usize(payload_choices.len())]],
            })
            .collect();
        if let Ok((buf, layout)) = pack_sbt_buffer(align, rg, &ms, &hg, &cb) {
            assert_eq!(buf.len() as u64, layout.total_bytes);
            assert_eq!(layout.raygen.size, layout.raygen.stride);
            let _ = layout.raygen.to_vk_region(0x10_0000);
            let _ = layout.miss.to_dispatch_region(42);
            let _ = layout.hit_group.to_dispatch_region(42);
            let _ = layout.callable.to_dispatch_region(42);
        }

        let bda = if iter % 8 == 0 {
            u64::MAX - (rng.next_u64() % 64)
        } else {
            rng.next_u64()
        };
        let off = rng.next_u64() % 2048;
        let sz = if iter % 9 == 0 {
            u64::MAX
        } else {
            rng.next_u64() % 1024
        };
        let strd = rng.next_u64() % 512;
        if let Ok(r) = map_sbt_region_to_vk_aligned(bda, off, sz, strd, align, (iter & 1) == 0) {
            if bda != 0 && sz != 0 {
                assert_eq!(r.device_address % align.effective_base_alignment(), 0);
            }
        }
    }

    // 400 randomized build_rt_shader_group_descs specs covering valid + malformed graphs.
    let stages = [
        D3d12ExecRtShaderStage::RayGeneration,
        D3d12ExecRtShaderStage::Miss,
        D3d12ExecRtShaderStage::Callable,
        D3d12ExecRtShaderStage::ClosestHit,
        D3d12ExecRtShaderStage::AnyHit,
        D3d12ExecRtShaderStage::Intersection,
    ];
    let empty_spec = D3d12ExecRtPsoSpec {
        id: 1,
        shaders: Vec::new(),
        hit_groups: Vec::new(),
        max_recursion_depth: 0,
    };
    assert!(build_rt_shader_group_descs(&empty_spec).is_err());

    for iter in 0..400 {
        let num_shaders = rng.next_usize(8);
        let mut shaders = Vec::with_capacity(num_shaders);
        for s_idx in 0..num_shaders {
            shaders.push(D3d12ExecRtShaderSpec {
                export_name: format!("exp_{s_idx}"),
                stage: stages[rng.next_usize(stages.len())],
                spirv: Vec::new(),
                bindings: Vec::new(),
            });
        }
        let pick_export = |rng: &mut SplitMix64| -> Option<String> {
            match rng.next_usize(4) {
                0 => None,
                1 => Some(format!("exp_{}", rng.next_usize(num_shaders.max(1)))),
                2 => Some("missing_export".to_owned()),
                _ => Some(String::new()),
            }
        };
        let num_hg = rng.next_usize(5);
        let mut hit_groups = Vec::with_capacity(num_hg);
        for h_idx in 0..num_hg {
            hit_groups.push(D3d12ExecRtHitGroupSpec {
                name: format!("hg_{h_idx}"),
                group_type: match rng.next_usize(4) {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => u32::MAX,
                },
                closest_hit_export: pick_export(&mut rng),
                any_hit_export: pick_export(&mut rng),
                intersection_export: pick_export(&mut rng),
            });
        }
        let spec = D3d12ExecRtPsoSpec {
            id: iter as u64,
            shaders,
            hit_groups,
            max_recursion_depth: rng.next_u32(),
        };
        if let Ok(groups) = build_rt_shader_group_descs(&spec) {
            assert!(!groups.is_empty());
        }
    }

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "RT SBT / shader group fuzz test took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn vrs_shading_rate_combiner_and_patch_topology_fuzz_hardening() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x2920_F540_0003);

    // Exhaustive patch control point topology mapping + extreme values.
    for topo in (0u32..=128).chain([u32::MAX - 1, u32::MAX]) {
        let cp = d3d12_patch_topology_control_points(topo);
        if (33..=64).contains(&topo) {
            assert_eq!(cp, Some(topo - 32));
        } else {
            assert_eq!(cp, None);
        }
        for max_ps in [0u32, 1, 3, 4, 16, 32, 64, u32::MAX] {
            let resolved = resolve_tessellation_patch_control_points(topo, topo, max_ps);
            let cap = max_ps.clamp(1, 32);
            assert!((1..=cap).contains(&resolved));
        }
    }

    // 1,000 randomized SetShadingRate / extent / combiner / patch topology commands.
    let valid_dims = [1u32, 2, 4];
    for iter in 0..1_000 {
        let raw_enum = rng.next_u32();
        let (ew, eh) = d3d12_shading_rate_enum_to_size(raw_enum);
        assert!(valid_dims.contains(&ew) && valid_dims.contains(&eh));

        let cmd = D3d12ExecCommand::SetShadingRate {
            width: if iter % 3 == 0 { rng.next_u32() } else { ew },
            height: if iter % 5 == 0 { rng.next_u32() } else { eh },
            combiners: [rng.next_u32(), rng.next_u32()],
        };
        if let D3d12ExecCommand::SetShadingRate {
            width,
            height,
            combiners,
        } = cmd
        {
            let max_size = [rng.next_u32() % 8, rng.next_u32() % 8];
            let (vw, vh) = d3d12_shading_rate_to_vk_extent(width, height, max_size);
            assert!(valid_dims.contains(&vw) && valid_dims.contains(&vh));
            for c in combiners {
                for stage_ok in [false, true] {
                    for nt_ok in [false, true] {
                        let vk_c = d3d12_shading_rate_combiner_to_vk(c, stage_ok, nt_ok);
                        assert!(vk_c <= 4);
                        if !stage_ok {
                            assert_eq!(vk_c, 0);
                        }
                        if !nt_ok {
                            assert!(vk_c <= 1);
                        }
                    }
                }
            }
        }
        let exp_cp = rng.next_u32();
        let topo = rng.next_u32();
        let max_p = rng.next_u32();
        let out_cp = resolve_tessellation_patch_control_points(exp_cp, topo, max_p);
        assert!((1..=32).contains(&out_cp));
    }

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "VRS/patch topology fuzz test took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn enhanced_barriers_split_begin_end_sequences_fuzz_hardening() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x2920_5917_0004);
    let sync_pool = [
        D3d12BarrierSync::NONE,
        D3d12BarrierSync::SPLIT,
        D3d12BarrierSync::from_bits_retain(D3d12BarrierSync::SPLIT.0 | 0x0000_0001),
        D3d12BarrierSync::from_bits_retain(D3d12BarrierSync::SPLIT.0 | 0x0000_0002),
        D3d12BarrierSync::from_bits_retain(D3d12BarrierSync::SPLIT.0 | 0x0000_0010),
        D3d12BarrierSync::from_bits_retain(0x0000_0020),
        D3d12BarrierSync::from_bits_retain(u32::MAX),
    ];
    let access_pool = [
        D3d12BarrierAccess::COMMON,
        D3d12BarrierAccess::NO_ACCESS,
        D3d12BarrierAccess::from_bits_retain(D3d12BarrierAccess::NO_ACCESS.0 | 0x0000_0040),
        D3d12BarrierAccess::from_bits_retain(0x0000_0080),
        D3d12BarrierAccess::from_bits_retain(0x0000_0200),
        D3d12BarrierAccess::from_bits_retain(u32::MAX),
    ];
    let layout_pool = [
        D3d12BarrierLayout::COMMON,
        D3d12BarrierLayout::UNDEFINED,
        D3d12BarrierLayout(4),
        D3d12BarrierLayout(7),
        D3d12BarrierLayout(18),
        D3d12BarrierLayout(24),
        D3d12BarrierLayout(99),
        D3d12BarrierLayout(u32::MAX),
    ];

    let mut translator =
        EnhancedBarrierTranslator::new(BarrierQueueKind::Direct, Sync2DeviceCaps::core_1_3());

    // 1,000 randomized Begin/End/Both/Normal split sequences reusing a small handle set so
    // pairing, duplicate-Begin conflict flushing, and cross-list orphan Ends all trigger heavily.
    let mut seq = Vec::with_capacity(1_000);
    for i in 0..1_000 {
        let sync_before = sync_pool[rng.next_usize(sync_pool.len())];
        let sync_after = sync_pool[rng.next_usize(sync_pool.len())];
        let access_before = access_pool[rng.next_usize(access_pool.len())];
        let access_after = access_pool[rng.next_usize(access_pool.len())];
        let desc = match i % 3 {
            0 => EnhancedBarrierDesc::Global(D3d12GlobalBarrier {
                sync_before,
                sync_after,
                access_before,
                access_after,
            }),
            1 => EnhancedBarrierDesc::Buffer {
                sync_before,
                sync_after,
                access_before,
                access_after,
                resource: BufferBarrierResourceInfo {
                    vk_buffer: (rng.next_usize(3) as u64) + 1,
                },
                offset: if (i & 3) == 0 {
                    0
                } else {
                    rng.next_u64() % 1024
                },
                size: if (i & 1) == 0 { u64::MAX } else { 256 },
            },
            _ => EnhancedBarrierDesc::Texture {
                sync_before,
                sync_after,
                access_before,
                access_after,
                layout_before: layout_pool[rng.next_usize(layout_pool.len())],
                layout_after: layout_pool[rng.next_usize(layout_pool.len())],
                resource: TextureBarrierResourceInfo {
                    vk_image: (rng.next_usize(3) as u64) + 1,
                    mip_levels: (rng.next_u32() % 4).max(1),
                    array_layers: (rng.next_u32() % 4).max(1),
                    aspect_mask: if (i & 1) == 0 { 1 } else { rng.next_u32() },
                    is_swapchain: (i % 7) == 0,
                    tracked_layout: if (i & 1) == 0 {
                        Some(VkImageLayout::GENERAL)
                    } else {
                        None
                    },
                },
                subresources: D3d12BarrierSubresourceRange::all(),
                flags: D3d12TextureBarrierFlags::from_bits_retain(if i % 4 == 0 {
                    1
                } else {
                    rng.next_u32()
                }),
            },
        };
        seq.push(desc);
    }

    let mut batch = translator.translate_descs(&seq);
    let flushed = translator.flush_pending_splits();
    assert_eq!(translator.pending_split_count(), 0);

    for b in [&batch, &flushed] {
        for mb in &b.memory_barriers {
            assert!(valid_access_mask_for_stages(mb.src_stage_mask).contains(mb.src_access_mask));
            assert!(valid_access_mask_for_stages(mb.dst_stage_mask).contains(mb.dst_access_mask));
        }
        for bb in &b.buffer_barriers {
            assert!(valid_access_mask_for_stages(bb.src_stage_mask).contains(bb.src_access_mask));
            assert!(valid_access_mask_for_stages(bb.dst_stage_mask).contains(bb.dst_access_mask));
        }
        for ib in &b.image_barriers {
            assert_ne!(ib.new_layout, VkImageLayout::UNDEFINED);
            if ib.old_layout == VkImageLayout::UNDEFINED {
                assert_eq!(ib.src_access_mask, VkAccessFlags2::NONE);
            }
            assert!(valid_access_mask_for_stages(ib.src_stage_mask).contains(ib.src_access_mask));
            assert!(valid_access_mask_for_stages(ib.dst_stage_mask).contains(ib.dst_access_mask));
        }
    }
    let _ = batch.coalesce();
    let _ = batch.as_vk_dependency_info();

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "split enhanced barriers fuzz test took too long: {:?}",
        start.elapsed()
    );
}
