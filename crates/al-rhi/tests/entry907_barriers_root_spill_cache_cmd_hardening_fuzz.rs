//! Entry #907: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-rhi` Enhanced Barriers coalescer/splitter, `RootSpillRing`, persistent
//! pipeline cache / `ALPW` warm-up manifest deserialization, and `cmd_translate`
//! indirect-arg preclamping and command list bounds.

use al_rhi::cmd_translate::{
    preclamp_indirect_compute_args_cpu, preclamp_indirect_draw_args_cpu,
    validate_and_lower_command_list, DispatchIndirectArgs, GuestBarrier, GuestBufferDesc,
    GuestBufferId, GuestBufferRole, GuestCommand, GuestCommandList, GuestImageDesc, GuestImageId,
    GuestImageRole, GuestPipelineDesc, GuestPipelineId, GuestPipelineKind, GuestResourceState,
    GuestResourceTarget, IndirectComputeBounds, IndirectDrawBounds,
};
use al_rhi::d3d12_vk_exec::cache::{
    decode_pipeline_cache_blob, decode_spirv_blob, encode_pipeline_cache_blob,
    validate_vk_pipeline_cache_header, PipelineCacheDeviceKey,
};
use al_rhi::enhanced_barriers::{
    coalesce_barriers_with_stats, translate_subresource_range, BarrierQueueKind,
    BufferBarrierResourceInfo, D3d12BarrierAccess, D3d12BarrierGroup, D3d12BarrierGroupPtr,
    D3d12BarrierLayout, D3d12BarrierSubresourceRange, D3d12BarrierSync, D3d12GlobalBarrier,
    D3d12TextureBarrierFlags, EnhancedBarrierDesc, EnhancedBarrierTranslator, Sync2DeviceCaps,
    TextureBarrierResourceInfo, TranslatedBarrier, D3D12_BARRIER_TYPE_GLOBAL,
    D3D12_BARRIER_TYPE_TEXTURE, MAX_BARRIERS_PER_GROUP, MAX_PENDING_SPLIT_BARRIERS,
};
use al_rhi::pso_cache::{BlendMode, DescriptorPoolRing, PsoCache, PsoKey};
use al_rhi::pso_prewarm::{
    PipelineKey, WarmupManifest, WarmupManifestEntry, MAX_WARMUP_MANIFEST_BYTES,
};
use al_rhi::render_graph::DrawIndexedIndirectArgs;
use al_rhi::root_spill::{RootSpillRing, MAX_ROOT_SPILL_RING_BYTES};
use std::ffi::c_void;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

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

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

#[test]
fn enhanced_barriers_split_cap_noncanonical_groups_and_subresource_bounds() {
    run_on_1mib_stack("entry907-rhi-barriers", || {
        // 1. Unpaired split Begin barriers cannot grow pending_splits past MAX_PENDING_SPLIT_BARRIERS.
        let mut tr = EnhancedBarrierTranslator::default();
        let mut batch = al_rhi::enhanced_barriers::TranslatedBarrierBatch::default();
        for i in 0..(MAX_PENDING_SPLIT_BARRIERS + 64) {
            tr.push_desc(
                EnhancedBarrierDesc::Buffer {
                    sync_before: D3d12BarrierSync::COMPUTE_SHADING,
                    sync_after: D3d12BarrierSync::SPLIT,
                    access_before: D3d12BarrierAccess::UNORDERED_ACCESS,
                    access_after: D3d12BarrierAccess::SHADER_RESOURCE,
                    resource: BufferBarrierResourceInfo {
                        vk_buffer: (i as u64) + 1,
                    },
                    offset: 0,
                    size: 256,
                },
                &mut batch,
            );
        }
        assert!(tr.pending_split_count() <= MAX_PENDING_SPLIT_BARRIERS);
        assert!(tr.diagnostics.unpaired_split_flushes >= MAX_PENDING_SPLIT_BARRIERS as u32);
        let flushed = tr.flush_pending_splits();
        assert_eq!(tr.pending_split_count(), 0);
        assert!(!flushed.is_empty());

        // 2. Raw D3D12_BARRIER_GROUP with null, low-page, misaligned, non-canonical pointers,
        //    or huge num_barriers must be rejected safely without crashing or panicking.
        let valid_gb = D3d12GlobalBarrier {
            sync_before: D3d12BarrierSync::COMPUTE_SHADING,
            sync_after: D3d12BarrierSync::COMPUTE_SHADING,
            access_before: D3d12BarrierAccess::UNORDERED_ACCESS,
            access_after: D3d12BarrierAccess::SHADER_RESOURCE,
        };
        let bad_groups = [
            D3d12BarrierGroup {
                barrier_type: D3D12_BARRIER_TYPE_GLOBAL,
                num_barriers: u32::MAX,
                barriers: D3d12BarrierGroupPtr {
                    p_global_barriers: &valid_gb,
                },
            },
            D3d12BarrierGroup {
                barrier_type: D3D12_BARRIER_TYPE_GLOBAL,
                num_barriers: (MAX_BARRIERS_PER_GROUP as u32) + 1,
                barriers: D3d12BarrierGroupPtr {
                    p_global_barriers: &valid_gb,
                },
            },
            D3d12BarrierGroup {
                barrier_type: D3D12_BARRIER_TYPE_GLOBAL,
                num_barriers: 4,
                barriers: D3d12BarrierGroupPtr {
                    raw: 0x10usize as *const c_void,
                },
            },
            D3d12BarrierGroup {
                barrier_type: D3D12_BARRIER_TYPE_TEXTURE,
                num_barriers: 2,
                barriers: D3d12BarrierGroupPtr {
                    raw: 0xDEAD_BEEF_DEAD_BEEFu64 as usize as *const c_void,
                },
            },
            D3d12BarrierGroup {
                barrier_type: D3D12_BARRIER_TYPE_GLOBAL,
                num_barriers: 1,
                barriers: D3d12BarrierGroupPtr {
                    // Misaligned pointer (offset +1 from valid struct).
                    raw: (&valid_gb as *const D3d12GlobalBarrier)
                        .cast::<u8>()
                        .wrapping_add(1)
                        .cast(),
                },
            },
        ];
        let out = unsafe {
            tr.translate_barrier_groups(
                &bad_groups,
                |_| TextureBarrierResourceInfo::default(),
                |_| BufferBarrierResourceInfo::default(),
            )
        };
        assert!(out.is_empty());

        // 3. Subresource range arithmetic handles zero mip_levels / array_layers without div-by-zero.
        let r0 = translate_subresource_range(
            D3d12BarrierSubresourceRange::single_subresource(7),
            0,
            0,
            0,
        );
        assert_eq!(r0.level_count, 1);
        assert_eq!(r0.layer_count, 1);
    });
}

#[test]
fn root_spill_ring_and_pipeline_cache_manifest_bounds() {
    run_on_1mib_stack("entry907-rhi-cache-bounds", || {
        // 1. RootSpillRing rejects zero, unaligned, overflowing base_bda and invalid capacity.
        assert!(RootSpillRing::new(0, 4096).is_err());
        assert!(RootSpillRing::new(0x1004, 4096).is_err());
        assert!(RootSpillRing::new(u64::MAX - 15, 256).is_err());
        assert!(RootSpillRing::new(0x10000, 128).is_err());
        assert!(RootSpillRing::new(0x10000, MAX_ROOT_SPILL_RING_BYTES + 16).is_err());

        let mut ring = RootSpillRing::new(0x1_0000_0000, 256).expect("valid ring");
        let giant_dwords = vec![0xA5A5_5A5Au32; 256];
        assert!(ring.allocate_and_stage(&giant_dwords).is_err());

        // 2. WarmupManifest rejects truncated, oversized, corrupt SHA-256 / CRC-32, and bad files.
        assert!(WarmupManifest::decode(&[]).is_err());
        assert!(WarmupManifest::decode(&[0u8; 32]).is_err());

        let manifest = WarmupManifest::new(
            42,
            [
                WarmupManifestEntry {
                    key: PipelineKey::from_u64(10),
                    hit_count: 5,
                    last_used_frame: 40,
                },
                WarmupManifestEntry {
                    key: PipelineKey::from_u64(20),
                    hit_count: 9,
                    last_used_frame: 42,
                },
            ],
        );
        let encoded = manifest.encode();
        assert_eq!(WarmupManifest::decode(&encoded).expect("valid"), manifest);

        // Corrupt a byte -> SHA-256 verification fails.
        let mut corrupt = encoded.clone();
        corrupt[8] ^= 0x01;
        assert!(WarmupManifest::decode(&corrupt).is_err());

        // Oversized on-disk manifest (> MAX_WARMUP_MANIFEST_BYTES) rejected before fs::read.
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = std::env::temp_dir().join(format!(
            "al_entry907_oversized_{}_{seq}.alpw",
            std::process::id()
        ));
        {
            let f = fs::File::create(&tmp_path).expect("create sparse file");
            f.set_len((MAX_WARMUP_MANIFEST_BYTES as u64) + 64)
                .expect("set_len oversized");
        }
        assert!(WarmupManifest::load_from_file(&tmp_path).is_err());
        let _ = fs::remove_file(&tmp_path);

        // 3. PsoCache / DescriptorPoolRing invalid configs rejected cleanly.
        assert!(PsoCache::<u32>::new(0).is_err());
        assert!(DescriptorPoolRing::new(vec![], 16).is_err());
        assert!(DescriptorPoolRing::new(vec![1], 0).is_err());

        // 4. ALPC / ALSP / VkPipelineCacheHeader bounds.
        let dev_key = PipelineCacheDeviceKey {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 560,
            pipeline_cache_uuid: [0x11; 16],
        };
        assert!(!validate_vk_pipeline_cache_header(&[], &dev_key));
        assert!(decode_pipeline_cache_blob(&[], &dev_key).is_none());
        assert!(decode_spirv_blob(&[], &[0u8; 32], "test").is_none());
    });
}

#[test]
fn cmd_translate_indirect_preclamp_and_command_list_bounds() {
    run_on_1mib_stack("entry907-rhi-cmd-bounds", || {
        // 1. preclamp_indirect_draw_args_cpu rejects overflowed first_index + index_count,
        //    negative vertex_offset, zero counts, and oversized draw_count.
        let raw_draws = [
            DrawIndexedIndirectArgs {
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            DrawIndexedIndirectArgs {
                index_count: u32::MAX,
                instance_count: 1,
                first_index: 10,
                vertex_offset: 0,
                first_instance: 0,
            },
            DrawIndexedIndirectArgs {
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                vertex_offset: -1,
                first_instance: 0,
            },
            DrawIndexedIndirectArgs {
                index_count: 0,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
        ];
        let bounds = IndirectDrawBounds {
            max_index_count: 12,
            max_vertex_count: 8,
            max_instance_count: 4,
            max_draw_count: 16,
        };
        let (clamped, report) = preclamp_indirect_draw_args_cpu(&raw_draws, u32::MAX, bounds);
        assert_eq!(clamped.len(), 4);
        assert_eq!(report.passed_entries, 1);
        assert_eq!(report.clamped_entries, 3);
        assert_eq!(clamped[1].index_count, 0);
        assert_eq!(clamped[2].index_count, 0);
        assert_eq!(clamped[3].index_count, 0);

        // 2. preclamp_indirect_compute_args_cpu clamps u32::MAX axes cleanly.
        let raw_dispatches = [
            DispatchIndirectArgs {
                x: u32::MAX,
                y: u32::MAX,
                z: u32::MAX,
            },
            DispatchIndirectArgs { x: 4, y: 2, z: 1 },
        ];
        let cbounds =
            IndirectComputeBounds::from_device_and_cap([65535, 65535, 65535], [256, 64, 8]);
        let (c_out, c_rep) = preclamp_indirect_compute_args_cpu(&raw_dispatches, cbounds);
        assert_eq!(
            c_out[0],
            DispatchIndirectArgs {
                x: 256,
                y: 64,
                z: 8
            }
        );
        assert_eq!(c_out[1], DispatchIndirectArgs { x: 4, y: 2, z: 1 });
        assert_eq!(c_rep.clamped_dispatches, 1);
        assert_eq!(c_rep.passed_dispatches, 1);

        // 3. validate_and_lower_command_list rejects overflowing barrier offset+size and unclosed pass.
        let mut list = GuestCommandList::new();
        list.register_buffer(
            GuestBufferId(1),
            GuestBufferDesc {
                size_bytes: 256,
                element_count: 64,
                stride_bytes: 4,
                role: GuestBufferRole::IndirectArgs,
                initial_state: GuestResourceState::CopyDst,
            },
        );
        list.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: GuestBufferId(1),
                offset: u64::MAX - 8,
                size: 16,
            },
            before: GuestResourceState::CopyDst,
            after: GuestResourceState::IndirectBuffer,
        }]));
        assert!(validate_and_lower_command_list(&list).is_err());
    });
}

#[test]
fn fuzz_enhanced_barriers_and_coalescer_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry907-rhi-barriers-fuzz", || {
        let mut rng = XorShift64(0xE907_4241_5252_0001);
        let queues = [
            BarrierQueueKind::Direct,
            BarrierQueueKind::Compute,
            BarrierQueueKind::Copy,
        ];
        let layouts = [
            D3d12BarrierLayout::UNDEFINED,
            D3d12BarrierLayout::COMMON,
            D3d12BarrierLayout::GENERIC_READ,
            D3d12BarrierLayout::RENDER_TARGET,
            D3d12BarrierLayout::UNORDERED_ACCESS,
            D3d12BarrierLayout::SHADER_RESOURCE,
            D3d12BarrierLayout::COPY_SOURCE,
            D3d12BarrierLayout::COPY_DEST,
            D3d12BarrierLayout(999),
        ];

        for case in 0..1_000usize {
            let mut tr = EnhancedBarrierTranslator::new(
                queues[case % queues.len()],
                if (case & 1) == 0 {
                    Sync2DeviceCaps::default()
                } else {
                    Sync2DeviceCaps::core_1_3()
                },
            );
            let mut descs = Vec::with_capacity(8);
            let count = (rng.next_usize(8)) + 1;
            for _ in 0..count {
                match rng.next_usize(3) {
                    0 => descs.push(EnhancedBarrierDesc::Global(D3d12GlobalBarrier {
                        sync_before: D3d12BarrierSync(rng.next_u32()),
                        sync_after: D3d12BarrierSync(rng.next_u32()),
                        access_before: D3d12BarrierAccess(rng.next_u32()),
                        access_after: D3d12BarrierAccess(rng.next_u32()),
                    })),
                    1 => descs.push(EnhancedBarrierDesc::Buffer {
                        sync_before: D3d12BarrierSync(rng.next_u32()),
                        sync_after: D3d12BarrierSync(rng.next_u32()),
                        access_before: D3d12BarrierAccess(rng.next_u32()),
                        access_after: D3d12BarrierAccess(rng.next_u32()),
                        resource: BufferBarrierResourceInfo {
                            vk_buffer: (rng.next_u64() % 4) + 1,
                        },
                        offset: rng.next_u64() % 1024,
                        size: if (rng.next_u32() & 1) == 0 {
                            u64::MAX
                        } else {
                            rng.next_u64() % 4096
                        },
                    }),
                    _ => descs.push(EnhancedBarrierDesc::Texture {
                        sync_before: D3d12BarrierSync(rng.next_u32()),
                        sync_after: D3d12BarrierSync(rng.next_u32()),
                        access_before: D3d12BarrierAccess(rng.next_u32()),
                        access_after: D3d12BarrierAccess(rng.next_u32()),
                        layout_before: layouts[rng.next_usize(layouts.len())],
                        layout_after: layouts[rng.next_usize(layouts.len())],
                        resource: TextureBarrierResourceInfo {
                            vk_image: (rng.next_u64() % 4) + 1,
                            mip_levels: rng.next_u32() % 8,
                            array_layers: rng.next_u32() % 4,
                            aspect_mask: rng.next_u32() & 7,
                            is_swapchain: (rng.next_u32() & 1) != 0,
                            tracked_layout: None,
                        },
                        subresources: D3d12BarrierSubresourceRange {
                            index_or_first_mip_level: rng.next_u32() % 16,
                            num_mip_levels: rng.next_u32() % 4,
                            first_array_slice: rng.next_u32() % 4,
                            num_array_slices: rng.next_u32() % 4,
                            first_plane: rng.next_u32() % 3,
                            num_planes: rng.next_u32() % 3,
                        },
                        flags: D3d12TextureBarrierFlags(rng.next_u32() & 1),
                    }),
                }
            }
            let mut batch = tr.translate_descs(&descs);
            let flat: Vec<TranslatedBarrier> = batch
                .memory_barriers
                .iter()
                .copied()
                .map(TranslatedBarrier::Memory)
                .chain(
                    batch
                        .buffer_barriers
                        .iter()
                        .copied()
                        .map(TranslatedBarrier::Buffer),
                )
                .chain(
                    batch
                        .image_barriers
                        .iter()
                        .copied()
                        .map(TranslatedBarrier::Image),
                )
                .collect();
            let (coalesced, stats) = coalesce_barriers_with_stats(&flat);
            assert!(coalesced.len() <= flat.len());
            assert_eq!(stats.output_count, coalesced.len());
            let _ = batch.coalesce();
            let _ = tr.flush_pending_splits();
        }
    });
}

#[test]
fn fuzz_pipeline_cache_manifest_and_root_spill_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry907-rhi-cache-spill-fuzz", || {
        let mut rng = XorShift64(0xE907_4341_4348_0002);
        let key = PipelineCacheDeviceKey {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 560,
            pipeline_cache_uuid: [0x5A; 16],
        };
        let seed_alpc = encode_pipeline_cache_blob(&key, b"synthetic-vk-cache-data");
        let seed_manifest = WarmupManifest::new(
            100,
            [WarmupManifestEntry {
                key: PipelineKey::from_u64(1),
                hit_count: 3,
                last_used_frame: 99,
            }],
        )
        .encode();

        let mut ring = RootSpillRing::new(0x0000_0010_0000_0000, 4096).expect("ring");
        let mut pso_cache = PsoCache::<u64>::new(16).expect("pso cache");

        for case in 0..1_000usize {
            // 1. Fuzz ALPW manifest decoder.
            let mut m = seed_manifest.clone();
            let flips = 1 + rng.next_usize(4);
            for _ in 0..flips {
                let p = rng.next_usize(m.len());
                m[p] ^= (rng.next_u32() | 1) as u8;
            }
            let cut = rng.next_usize(m.len() + 1);
            let _ = WarmupManifest::decode(&m[..cut]);

            // 2. Fuzz ALPC / ALSP / VkPipelineCacheHeader decoders.
            let mut c = seed_alpc.clone();
            let p = rng.next_usize(c.len());
            c[p] ^= (rng.next_u32() | 1) as u8;
            let cut_c = rng.next_usize(c.len() + 1);
            let _ = decode_pipeline_cache_blob(&c[..cut_c], &key);
            let _ = validate_vk_pipeline_cache_header(&c[..cut_c], &key);
            let _ = decode_spirv_blob(&c[..cut_c], &[0xAA; 32], "fuzz");

            // 3. Fuzz RootSpillRing staging across inline + spill + wraparound + oversize.
            let dwords_len = rng.next_usize(1200);
            let dwords = vec![case as u32; dwords_len];
            if let Ok(alloc) = ring.allocate_and_stage(&dwords) {
                if alloc.is_spilled {
                    assert_eq!(alloc.spill_bda_addr % 16, 0);
                    assert!(alloc.spill_bda_addr >= ring.base_bda());
                } else {
                    assert_eq!(alloc.spill_bda_addr, 0);
                }
            }

            // 4. Fuzz PsoCache LRU eviction.
            let pkey = PsoKey {
                vs_hash: rng.next_u64() % 32,
                fs_hash: rng.next_u64() % 32,
                cull_mode: al_rhi::oracle::CullMode::Back,
                depth_test: (case & 1) != 0,
                depth_write: (case & 2) != 0,
                blend_mode: match case % 3 {
                    0 => BlendMode::Opaque,
                    1 => BlendMode::AlphaBlend,
                    _ => BlendMode::Additive,
                },
                color_format: 37,
                depth_format: 126,
            };
            let _ = pso_cache.get_or_compile_with(pkey, |k| Ok(k.digest_fnv1a()), |_, _| {});
            assert!(pso_cache.stats().live_entries <= 16);
        }
    });
}

#[test]
fn fuzz_cmd_translate_and_indirect_preclamp_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry907-rhi-cmd-fuzz", || {
        let mut rng = XorShift64(0xE907_434D_4454_0003);

        for case in 0..1_000usize {
            let draw_bounds = IndirectDrawBounds {
                max_index_count: rng.next_u32() % 1024,
                max_vertex_count: rng.next_u32() % 512,
                max_instance_count: rng.next_u32() % 64,
                max_draw_count: rng.next_u32() % 32,
            };
            let n = rng.next_usize(16);
            let mut draws = Vec::with_capacity(n);
            for _ in 0..n {
                draws.push(DrawIndexedIndirectArgs {
                    index_count: rng.next_u32(),
                    instance_count: rng.next_u32(),
                    first_index: rng.next_u32(),
                    vertex_offset: rng.next_u32() as i32,
                    first_instance: rng.next_u32(),
                });
            }
            let (out_d, rep_d) =
                preclamp_indirect_draw_args_cpu(&draws, rng.next_u32(), draw_bounds);
            assert_eq!(out_d.len(), rep_d.total_entries as usize);
            assert_eq!(
                rep_d.passed_entries + rep_d.clamped_entries,
                rep_d.total_entries
            );

            let cmp_bounds = IndirectComputeBounds::from_device_and_cap(
                [rng.next_u32(), rng.next_u32(), rng.next_u32()],
                [
                    rng.next_u32() % 512,
                    rng.next_u32() % 512,
                    rng.next_u32() % 64,
                ],
            );
            let dispatches = [
                DispatchIndirectArgs {
                    x: rng.next_u32(),
                    y: rng.next_u32(),
                    z: rng.next_u32(),
                },
                DispatchIndirectArgs {
                    x: rng.next_u32() % 16,
                    y: rng.next_u32() % 16,
                    z: rng.next_u32() % 16,
                },
            ];
            let (out_c, _) = preclamp_indirect_compute_args_cpu(&dispatches, cmp_bounds);
            for d in out_c {
                assert!(d.x <= cmp_bounds.max_work_group_count[0]);
                assert!(d.y <= cmp_bounds.max_work_group_count[1]);
                assert!(d.z <= cmp_bounds.max_work_group_count[2]);
            }

            // Fuzz GuestCommandList validation against adversarial draw/barrier/pass sequences.
            let mut list = GuestCommandList::new();
            list.register_buffer(
                GuestBufferId(1),
                GuestBufferDesc {
                    size_bytes: u64::from((rng.next_u32() % 4096).max(16)),
                    element_count: 16,
                    stride_bytes: 4,
                    role: GuestBufferRole::IndirectArgs,
                    initial_state: GuestResourceState::IndirectBuffer,
                },
            );
            list.register_image(
                GuestImageId(1),
                GuestImageDesc {
                    width: 64,
                    height: 64,
                    role: GuestImageRole::ColorTarget,
                    initial_state: GuestResourceState::ColorAttachment,
                },
            );
            list.register_pipeline(
                GuestPipelineId(1),
                GuestPipelineDesc {
                    kind: if (case & 1) == 0 {
                        GuestPipelineKind::Graphics
                    } else {
                        GuestPipelineKind::Compute
                    },
                },
            );
            list.push(GuestCommand::BeginRenderPass {
                color_target: GuestImageId(1),
                depth_target: None,
                clear_color: [0.0, 0.0, 0.0, 1.0],
                clear_depth: 1.0,
                width: rng.next_u32() % 128,
                height: rng.next_u32() % 128,
            });
            list.push(GuestCommand::DrawIndexedIndirect {
                indirect_buffer: GuestBufferId(1),
                offset: rng.next_u64(),
                draw_count: rng.next_u32(),
                stride: rng.next_u32(),
            });
            if (case & 2) == 0 {
                list.push(GuestCommand::EndRenderPass);
            }
            let _ = validate_and_lower_command_list(&list);
        }
    });
}
