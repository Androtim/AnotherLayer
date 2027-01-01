//! Entry #871: Deep hardening regression tests and 2x 1,000-case deterministic CPU-only fuzz
//! harnesses for `al-rhi` (tiling, tile enumeration, shader/pipeline cache deserializers,
//! SPIR-V descriptor scanners, prewarm manifests, device tuner, timeline tracker, swapchain)
//! and `al-bench` (JSON parser/report validator, frame stats, ABBA evaluator, frame pacer).
//!
//! Strictly CPU-only (zero GPU / Vulkan ICD required) and verified on a tight 1 MiB debug thread
//! stack without `RUST_MIN_STACK`.

use al_bench::{
    compute_frame_stats, evaluate_abba_pairs, validate_json_syntax, AbbaConfig,
    AbbaPairObservation, BenchmarkReport, FramePaceTarget, FramePacer,
};
use al_rhi::d3d12_vk_exec::cache::{
    decode_pipeline_cache_blob, decode_spirv_blob, encode_pipeline_cache_blob,
    validate_vk_pipeline_cache_header, PipelineCacheDeviceKey,
};
use al_rhi::d3d12_vk_exec::{
    compute_resource_tiling, compute_resource_tiling_for_dim, detect_shader_container_kind,
    enumerate_region_tile_indices, extract_storage_image_kinds_into,
    validate_spirv_declared_bindings, D3d12ExecResourceTiling, D3d12ExecShaderBindingSpec,
    D3d12ExecSubresourceTiling, D3d12ExecTileCoordinate, D3d12ExecTileRegion, D3d12ExecTileShape,
    D3d12PackedMipInfo, D3D12_PACKED_TILE_INDEX,
};
use al_rhi::pso_prewarm::{PipelineKey, WarmupManifest, WarmupManifestEntry};
use al_rhi::swapchain::{PresentMode, SwapchainCapabilities, SwapchainColorFormat};
use al_rhi::{
    AsyncComputeTopology, DeviceCapabilityProfile, DeviceCapabilitySignals,
    TimelineDependencyTracker,
};
use std::collections::BTreeMap;
use std::thread;
use std::time::Instant;

const TIGHT_STACK_BYTES: usize = 1024 * 1024;

struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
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

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn next_usize(&mut self, max: usize) -> usize {
        if max == 0 {
            0
        } else {
            (self.next_u64() as usize) % max
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = thread::Builder::new()
        .name(name.to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(f)
        .expect("spawn 1 MiB worker thread");
    handle.join().expect("1 MiB worker thread must not panic");
}

#[test]
fn regression_rhi_resource_tiling_oom_and_tile_enum_hang() {
    run_on_1mib_stack("entry871_rhi_tiling_reg", || {
        // 1. Massive array_layers must be clamped to 2048 instead of OOM-panicking in Vec::with_capacity.
        let tiling =
            compute_resource_tiling_for_dim(4096, 4096, 1, u32::MAX, 32, 28, None, None, None);
        assert_eq!(tiling.subresource_tilings.len(), 2048 * 32);

        // 2. enumerate_region_tile_indices with use_box=true, out-of-range coord, and u32::MAX box
        // must finish immediately instead of spinning 2^64 iterations.
        let small = compute_resource_tiling(256, 256, 1, 28, None, None, None);
        let t0 = Instant::now();
        let indices = enumerate_region_tile_indices(
            &small,
            D3d12ExecTileCoordinate {
                x: 1000,
                y: 0,
                z: 0,
                subresource: 0,
            },
            D3d12ExecTileRegion {
                num_tiles: 0,
                use_box: true,
                width: u32::MAX,
                height: u16::MAX,
                depth: u16::MAX,
            },
        );
        assert!(indices.is_empty());
        assert!(
            t0.elapsed().as_millis() < 100,
            "out-of-range box enumeration took too long: {:?}",
            t0.elapsed()
        );

        // 3. Packed subresource with D3D12_PACKED_TILE_INDEX and huge box must also return immediately.
        let packed_tiling = D3d12ExecResourceTiling {
            num_tiles_for_entire_resource: 16,
            packed_mip_info: D3d12PackedMipInfo {
                num_standard_mips: 2,
                num_packed_mips: 0,
                num_tiles_for_packed_mips: 0,
                start_tile_index_in_overall_resource: 0,
            },
            tile_shape: D3d12ExecTileShape {
                width_in_texels: 128,
                height_in_texels: 128,
                depth_in_texels: 1,
            },
            subresource_tilings: vec![D3d12ExecSubresourceTiling {
                width_in_tiles: 0,
                height_in_tiles: 0,
                depth_in_tiles: 0,
                start_tile_index_in_overall_resource: D3D12_PACKED_TILE_INDEX,
            }],
        };
        let packed_indices = enumerate_region_tile_indices(
            &packed_tiling,
            D3d12ExecTileCoordinate {
                x: 0,
                y: 0,
                z: 0,
                subresource: 0,
            },
            D3d12ExecTileRegion {
                num_tiles: 0,
                use_box: true,
                width: u32::MAX,
                height: u16::MAX,
                depth: u16::MAX,
            },
        );
        assert!(packed_indices.is_empty());

        // 4. TimelineDependencyTracker rejects zero slots and out-of-order frame indices cleanly.
        assert!(TimelineDependencyTracker::new(0).is_err());
        let mut tracker = TimelineDependencyTracker::new(3).expect("valid tracker");
        assert!(tracker.schedule_frame(u64::MAX).is_err());
        assert!(tracker.schedule_frame(0).is_ok());

        // 5. Deeply nested JSON in al-bench hits depth cap cleanly on a 1 MiB thread stack.
        let deep_arr = format!("{}{}", "[".repeat(512), "]".repeat(512));
        assert!(validate_json_syntax(&deep_arr).is_err());
        let deep_obj = format!(
            "{}{}",
            "{\"a\":".repeat(512),
            "0".to_owned() + &"}".repeat(512)
        );
        assert!(validate_json_syntax(&deep_obj).is_err());
    });
}

#[test]
fn fuzz_1000_rhi_tiling_descriptors_caches_manifests_1mib_stack() {
    run_on_1mib_stack("entry871_fuzz_rhi_1000", || {
        let mut rng = XorShift64::new(0x0871_CCCC_5555_6666);
        let key = PipelineCacheDeviceKey {
            vendor_id: 0x10DE,
            device_id: 0x2684,
            driver_version: 1,
            pipeline_cache_uuid: [0xA5; 16],
        };
        let valid_blob = encode_pipeline_cache_blob(&key, b"payload-data-12345");
        let manifest = WarmupManifest::new(
            10,
            [WarmupManifestEntry {
                key: PipelineKey::from_u64(42),
                hit_count: 5,
                last_used_frame: 10,
            }],
        );
        let valid_manifest = manifest.encode();

        for case in 0..1_000usize {
            match case % 6 {
                0 => {
                    // Resource tiling + tile enumeration fuzz.
                    let w = rng.next_u32() % 16384;
                    let h = rng.next_u32() % 16384;
                    let d = 1 + (rng.next_u32() % 64);
                    let layers = match rng.next_usize(4) {
                        0 => 0,
                        1 => 1,
                        2 => 4,
                        _ => rng.next_u32(),
                    };
                    let mips = rng.next_u32() % 40;
                    let fmt = rng.next_u32() % 120;
                    let gran = if rng.next_usize(2) == 0 {
                        Some([
                            rng.next_u32() % 256,
                            rng.next_u32() % 256,
                            rng.next_u32() % 8,
                        ])
                    } else {
                        None
                    };
                    let tiling = compute_resource_tiling_for_dim(
                        w,
                        h,
                        d,
                        layers,
                        mips,
                        fmt,
                        gran,
                        if rng.next_usize(2) == 0 {
                            Some(rng.next_u32() % 16)
                        } else {
                            None
                        },
                        if rng.next_usize(2) == 0 {
                            Some(rng.next_u64())
                        } else {
                            None
                        },
                    );
                    let coord = D3d12ExecTileCoordinate {
                        x: rng.next_u32(),
                        y: rng.next_u32(),
                        z: rng.next_u32(),
                        subresource: rng.next_u32() % 64,
                    };
                    let region = D3d12ExecTileRegion {
                        num_tiles: rng.next_u32() % 1024,
                        use_box: (rng.next_u32() & 1) != 0,
                        width: if rng.next_usize(4) == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 64
                        },
                        height: if rng.next_usize(4) == 0 {
                            u16::MAX
                        } else {
                            rng.next_u16() % 64
                        },
                        depth: if rng.next_usize(4) == 0 {
                            u16::MAX
                        } else {
                            rng.next_u16() % 16
                        },
                    };
                    let _ = enumerate_region_tile_indices(&tiling, coord, region);
                }
                1 => {
                    // Pipeline cache & SPIR-V disk cache blob fuzz.
                    let mut buf = if rng.next_usize(2) == 0 {
                        valid_blob.clone()
                    } else {
                        let len = rng.next_usize(192);
                        (0..len).map(|_| (rng.next_u32() & 0xFF) as u8).collect()
                    };
                    if !buf.is_empty() {
                        let idx = rng.next_usize(buf.len());
                        buf[idx] ^= (rng.next_u32() & 0xFF) as u8;
                    }
                    let _ = validate_vk_pipeline_cache_header(&buf, &key);
                    let _ = decode_pipeline_cache_blob(&buf, &key);
                    let _ = decode_spirv_blob(&buf, &[0x11; 32], "fuzz");
                }
                2 => {
                    // ALPW warmup manifest decoder fuzz.
                    let mut buf = if rng.next_usize(2) == 0 {
                        valid_manifest.clone()
                    } else {
                        let len = rng.next_usize(256);
                        (0..len).map(|_| (rng.next_u32() & 0xFF) as u8).collect()
                    };
                    if !buf.is_empty() {
                        let idx = rng.next_usize(buf.len());
                        buf[idx] ^= (rng.next_u32() & 0xFF) as u8;
                    }
                    let _ = WarmupManifest::decode(&buf);
                }
                3 => {
                    // SPIR-V descriptor scanners and container detection fuzz.
                    let n = rng.next_usize(48);
                    let mut words = Vec::with_capacity(n);
                    if n >= 5 {
                        words.push(0x0723_0203);
                        words.push(0x0001_0500);
                        words.push(0);
                        words.push(64);
                        words.push(0);
                        for _ in 5..n {
                            words.push(rng.next_u32());
                        }
                    }
                    let mut kinds = BTreeMap::new();
                    extract_storage_image_kinds_into(&words, &mut kinds);
                    let declared: [D3d12ExecShaderBindingSpec; 0] = [];
                    let _ = validate_spirv_declared_bindings("cs", 1, &words, &declared);

                    let byte_len = rng.next_usize(128);
                    let bytes: Vec<u8> = (0..byte_len)
                        .map(|_| (rng.next_u32() & 0xFF) as u8)
                        .collect();
                    let _ = detect_shader_container_kind(&bytes);
                }
                4 => {
                    // DeviceCapabilityProfile signal fuzz.
                    let signals = DeviceCapabilitySignals {
                        device_name: "FuzzGPU".to_owned(),
                        vendor_id: rng.next_u32(),
                        device_id: rng.next_u32(),
                        is_discrete: (rng.next_u32() & 1) != 0,
                        api_version: (1, (rng.next_u32() % 5) as u16, 0),
                        subgroup_size: rng.next_u32() % 128,
                        min_subgroup_size: rng.next_u32() % 128,
                        max_subgroup_size: rng.next_u32() % 128,
                        subgroup_size_control: (rng.next_u32() & 1) != 0,
                        min_uniform_buffer_offset_alignment: rng.next_u64() % 1024,
                        min_storage_buffer_offset_alignment: rng.next_u64() % 1024,
                        max_push_constants_size: rng.next_u32() % 512,
                        max_compute_shared_memory_size: rng.next_u32(),
                        max_compute_work_group_invocations: rng.next_u32(),
                        max_compute_work_group_count: [
                            rng.next_u32(),
                            rng.next_u32(),
                            rng.next_u32(),
                        ],
                        async_compute_topology: match rng.next_usize(3) {
                            0 => AsyncComputeTopology::DedicatedFamily,
                            1 => AsyncComputeTopology::SecondaryInGraphicsFamily,
                            _ => AsyncComputeTopology::SharedGraphicsQueue,
                        },
                        has_async_transfer_queue: (rng.next_u32() & 1) != 0,
                        ray_query_supported: (rng.next_u32() & 1) != 0,
                        acceleration_structure_supported: (rng.next_u32() & 1) != 0,
                        buffer_device_address_supported: (rng.next_u32() & 1) != 0,
                        draw_indirect_count: (rng.next_u32() & 1) != 0,
                        memory_budget_supported: (rng.next_u32() & 1) != 0,
                        vram_budget_bytes: rng.next_u64(),
                        vram_used_bytes: rng.next_u64(),
                        small_texture_alignment_bytes: rng.next_u64() % 131_072,
                        timestamp_compute_and_graphics: (rng.next_u32() & 1) != 0,
                        timestamp_period_ns: f32::from_bits(rng.next_u32()),
                    };
                    let prof = DeviceCapabilityProfile::from_signals(signals);
                    let _ = prof.supports_wave64();
                    let _ = prof.is_subgroup_size_aligned(rng.next_u32() % 128);
                    let _ = prof.preferred_subgroup_size_raw();
                }
                _ => {
                    // Swapchain capability negotiation fuzz.
                    let caps = SwapchainCapabilities {
                        supported_formats: vec![SwapchainColorFormat::SdrSrgb],
                        supported_present_modes: vec![PresentMode::Fifo],
                        dxgi_allow_tearing: (rng.next_u32() & 1) != 0,
                        vk_khr_surface: (rng.next_u32() & 1) != 0,
                        vk_khr_swapchain: (rng.next_u32() & 1) != 0,
                        vk_ext_swapchain_colorspace: (rng.next_u32() & 1) != 0,
                        vk_ext_hdr_metadata: (rng.next_u32() & 1) != 0,
                    };
                    let _ = caps.select_color_format(SwapchainColorFormat::Hdr10St2084);
                    let _ = caps.select_present_mode(PresentMode::ImmediateAllowTearing);
                }
            }
        }
    });
}

#[test]
fn fuzz_1000_al_bench_json_stats_abba_pacer_1mib_stack() {
    run_on_1mib_stack("entry871_fuzz_bench_1000", || {
        let mut rng = XorShift64::new(0x0871_DDDD_7777_8888);
        let seed_report = BenchmarkReport::from_frame_times(
            "run-871",
            "cpu-ci",
            "vulkan",
            1920,
            1080,
            false,
            0,
            0.0,
            &[8.0, 8.2, 8.1, 8.4, 7.9],
        )
        .expect("seed report builds");
        let seed_json = seed_report.to_json();
        let parsed_seed = BenchmarkReport::from_json(&seed_json).expect("roundtrip");
        assert_eq!(parsed_seed.run_id, seed_report.run_id);
        assert!((parsed_seed.stats.mean_fps - seed_report.stats.mean_fps).abs() < 1e-5);

        let frags = [
            "{",
            "}",
            "[",
            "]",
            ":",
            ",",
            "\"a\"",
            "\"stats\"",
            "\"schema_version\"",
            "1",
            "-0",
            "1e309",
            "1e-400",
            "true",
            "false",
            "null",
            "\\uD800",
            "\\u0000",
            "\\u1234",
            "18446744073709551616",
        ];

        for case in 0..1_000usize {
            match case % 4 {
                0 => {
                    // Mutated BenchmarkReport JSON + arbitrary JSON syntax fuzz.
                    let mut s = if rng.next_usize(2) == 0 {
                        let mut b = seed_json.as_bytes().to_vec();
                        let idx = rng.next_usize(b.len());
                        b[idx] ^= (rng.next_u32() & 0x7F) as u8;
                        String::from_utf8_lossy(&b).into_owned()
                    } else {
                        let n = 1 + rng.next_usize(48);
                        let mut out = String::new();
                        for _ in 0..n {
                            out.push_str(frags[rng.next_usize(frags.len())]);
                        }
                        out
                    };
                    if case % 20 == 0 {
                        let d = 100 + rng.next_usize(80);
                        s = format!("{}{}", "[".repeat(d), "]".repeat(d));
                    }
                    let _ = validate_json_syntax(&s);
                    let _ = BenchmarkReport::from_json(&s);
                }
                1 => {
                    // FrameStats adversarial f64 slices (NaN, Inf, subnormal, 0, negative, extreme).
                    let len = rng.next_usize(24);
                    let samples: Vec<f64> = (0..len)
                        .map(|_| match rng.next_usize(6) {
                            0 => f64::NAN,
                            1 => f64::INFINITY,
                            2 => -1.0,
                            3 => 0.0,
                            4 => f64::MIN_POSITIVE,
                            _ => f64::from_bits(rng.next_u64()),
                        })
                        .collect();
                    let _ = compute_frame_stats(&samples);
                }
                2 => {
                    // ABBA statistical evaluator fuzz.
                    let pairs_n = 3 + rng.next_usize(6);
                    let cfg = AbbaConfig {
                        pairs_n,
                        min_effect_pct: f64::from_bits(rng.next_u64()),
                        min_snr_over_iqr: f64::from_bits(rng.next_u64()),
                        lower_is_better: (rng.next_u32() & 1) != 0,
                        ..AbbaConfig::default()
                    };
                    let pairs: Vec<AbbaPairObservation> = (0..pairs_n)
                        .map(|i| AbbaPairObservation {
                            pair_index: i,
                            a1: (rng.next_u32() % 1000) as f64 * 0.01 + 0.1,
                            b1: (rng.next_u32() % 1000) as f64 * 0.01 + 0.1,
                            b2: (rng.next_u32() % 1000) as f64 * 0.01 + 0.1,
                            a2: (rng.next_u32() % 1000) as f64 * 0.01 + 0.1,
                        })
                        .collect();
                    if let Ok(rep) = evaluate_abba_pairs(cfg, &pairs) {
                        let json = rep.to_json();
                        assert!(validate_json_syntax(&json).is_ok());
                    }
                }
                _ => {
                    // FramePaceTarget & FramePacer config edge cases (no sleep).
                    let target = match rng.next_usize(4) {
                        0 => FramePaceTarget::Fps30,
                        1 => FramePaceTarget::Fps60,
                        2 => FramePaceTarget::Fps120,
                        _ => FramePaceTarget::CustomFps(rng.next_u32()),
                    };
                    assert!(target.target_fps() >= 1);
                    assert!(target.frame_period_ns() >= 1);
                    let _ = FramePacer::with_max_history(target, rng.next_usize(10));
                }
            }
        }
    });
}
