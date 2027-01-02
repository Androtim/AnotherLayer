//! Additional unit and fuzz tests for `d3d12_com` (Entries #506, #511, #719).
//! Split out of `d3d12_com.rs` for modularity (Entry #766).

use super::*;

#[cfg(test)]
mod entry506_upload_range_tests {
    use super::*;

    fn make_synthetic_bridge() -> Arc<D3D12ComBridge> {
        let sim =
            crate::SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "entry506-upload-range-test",
            "AnotherLayer",
            "0.1.0",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        D3D12ComBridge::new(caps, budget, None, None, rec).expect("synthetic D3D12ComBridge")
    }

    fn make_buffer_entry(
        width: u64,
        heap_kind: u32,
        host_upload_capable: bool,
        dirty_from_cpu: bool,
        gpu_va: u64,
    ) -> ResourceEntry {
        let desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            layout: 1,
            ..Default::default()
        };
        let len = resource_backing_len(&desc);
        ResourceEntry {
            desc,
            heap_kind,
            host_upload_capable,
            dirty_from_cpu,
            mapped_cpu_write_count: 0,
            current_state: 0,
            gpu_va,
            cpu_backing: Some(Pin::new(vec![0u8; len].into_boxed_slice())),
            placed_heap: None,
            vram_charged_bytes: 0,
            is_swapchain_backbuffer: false,
            resident: true,
            residency_count: 1,
            residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
            is_reserved: false,
        }
    }

    #[test]
    fn merge_byte_interval_coalesces_adjacent_overlapping_and_caps() {
        let mut ranges = Vec::new();
        merge_byte_interval(&mut ranges, 100, 150);
        merge_byte_interval(&mut ranges, 200, 220);
        merge_byte_interval(&mut ranges, 150, 200);
        merge_byte_interval(&mut ranges, 50, 110);
        merge_byte_interval(&mut ranges, 300, 300); // empty ignored
        merge_byte_interval(&mut ranges, 400, 350); // inverted ignored
        assert_eq!(ranges, vec![(50, 220)]);

        // Exceeding MAX_UPLOAD_RANGES_PER_BUFFER collapses safely to enclosing span.
        let mut many = Vec::new();
        for i in 0..=(MAX_UPLOAD_RANGES_PER_BUFFER as u64) {
            let s = i * 16;
            merge_byte_interval(&mut many, s, s + 8);
        }
        assert_eq!(many.len(), 1);
        assert_eq!(many[0].0, 0);
        assert_eq!(many[0].1, MAX_UPLOAD_RANGES_PER_BUFFER as u64 * 16 + 8);
        for i in
            (MAX_UPLOAD_RANGES_PER_BUFFER as u64 + 1)..(MAX_UPLOAD_RANGES_PER_BUFFER as u64 + 5)
        {
            let s = i * 16;
            merge_byte_interval(&mut many, s, s + 8);
        }
        assert_eq!(many.len(), 5);
        assert!(many.len() <= MAX_UPLOAD_RANGES_PER_BUFFER);
    }

    #[test]
    fn tracker_merges_ranges_and_falls_back_to_full() {
        let mut tr = UploadRangeTracker::default();
        tr.record_range(1, 512, 256);
        tr.record_range(1, 768, 128);
        tr.record_range(1, 4096, 64);
        assert_eq!(
            tr.entries.get(&1),
            Some(&UploadByteCoverage::Ranges(vec![(512, 896), (4096, 4160)]))
        );

        // Zero-length opt_range falls back to Full and dominates later ranges.
        tr.record_opt_range(2, 128, 0);
        tr.record_range(2, 0, 64);
        assert_eq!(tr.entries.get(&2), Some(&UploadByteCoverage::Full));

        // Bound slot recording covers CBV, SRV, TexelBuffer, AS, and DescriptorArray.
        let slots = vec![
            D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 0,
                stages: 0x1F,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 10,
                    offset: 256,
                    size: 512,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 1,
                kind: 2,
                stages: 0x1F,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 10,
                    offset: 1024,
                    size: 128,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 2,
                kind: 12,
                stages: 0x1F,
                payload: D3d12ExecResolvedBinding::TexelBuffer {
                    resource_id: 10,
                    dxgi_format: 28,
                    offset: 512,
                    size: 64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 3,
                kind: 11,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::AccelerationStructure {
                    resource_id: 11,
                    offset: 0,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 4,
                kind: 6,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::DescriptorArray(vec![(
                    0,
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 12,
                        offset: 64,
                        size: 32,
                    },
                )]),
            },
            D3d12ExecBoundSlot {
                spirv_binding: 5,
                kind: 1,
                stages: 0x10,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(99, 0, 1),
            },
        ];
        tr.record_bound_slots(&slots);
        assert_eq!(
            tr.entries.get(&10),
            Some(&UploadByteCoverage::Ranges(vec![(256, 768), (1024, 1152)]))
        );
        assert_eq!(tr.entries.get(&11), Some(&UploadByteCoverage::Full));
        assert_eq!(
            tr.entries.get(&12),
            Some(&UploadByteCoverage::Ranges(vec![(64, 96)]))
        );
        assert!(!tr.entries.contains_key(&99));
    }

    #[test]
    fn copy_buffer_to_texture_byte_len_handles_rgba_bc_and_3d() {
        assert_eq!(copy_buffer_to_texture_byte_len(0, 256, 4, 4, 1), None);
        // RGBA8 10x10 with 256-byte row pitch: 9 full rows + 40 bytes on row 9.
        assert_eq!(
            copy_buffer_to_texture_byte_len(28, 256, 10, 10, 1),
            Some(9 * 256 + 40)
        );
        // BC1 8x8 (2x2 blocks, 8 B/block) with 256-byte row pitch: 1*256 + 16.
        assert_eq!(
            copy_buffer_to_texture_byte_len(71, 256, 8, 8, 1),
            Some(256 + 16)
        );
        // 3D RGBA8 4x4x3 with 256-byte pitch: 2 slices of 4*256 + final slice (3*256 + 16).
        assert_eq!(
            copy_buffer_to_texture_byte_len(28, 256, 4, 4, 3),
            Some(2 * 4 * 256 + 3 * 256 + 16)
        );
    }

    #[test]
    fn collect_referenced_uploads_slices_large_persistent_ring_without_unmap() {
        let bridge = make_synthetic_bridge();
        let mut st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ring_size = 30 * 1024 * 1024u64; // 30 MiB upload ring buffer
        let mut ring = make_buffer_entry(ring_size, 2, true, true, 0x1_0000_0000);
        if let Some(buf) = ring.cpu_backing.as_mut() {
            buf[0x1000..0x1100].fill(0xA5);
            buf[0x80_0000..0x80_0200].fill(0x5A);
        }
        st.resources.insert(27, ring);
        // Unmapped default buffer must never be uploaded.
        st.resources
            .insert(28, make_buffer_entry(4096, 1, false, false, 0x2_0000_0000));

        // Batch 1 references only [0x1000..0x1100) while dirty_from_cpu=true (no Unmap).
        let mut tr = UploadRangeTracker::default();
        tr.record_range(27, 0x1000, 0x100);
        let mut out = Vec::new();
        collect_referenced_uploads(&mut st, &tr, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].res_id, 27);
        assert_eq!(out[0].offset, 0x1000);
        assert_eq!(out[0].bytes.len(), 0x100);
        assert!(out[0].bytes.iter().all(|&b| b == 0xA5));
        assert!(!st.resources.get(&27).unwrap().dirty_from_cpu);

        // Batch 2 references disjoint [0x800000..0x800200) without Unmap or Map again.
        tr.clear();
        tr.record_range(27, 0x80_0000, 0x200);
        out.clear();
        collect_referenced_uploads(&mut st, &tr, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].res_id, 27);
        assert_eq!(out[0].offset, 0x80_0000);
        assert_eq!(out[0].bytes.len(), 0x200);
        assert!(out[0].bytes.iter().all(|&b| b == 0x5A));

        // Unmap range without command reference uploads only that range.
        if let Some(r) = st.resources.get_mut(&27) {
            if let Some(buf) = r.cpu_backing.as_mut() {
                buf[0x2000..0x2040].fill(0x33);
            }
            r.dirty_from_cpu = true;
            let ranges = st.unmapped_dirty_ranges.entry(27).or_default();
            merge_byte_interval(ranges, 0x2000, 0x2040);
        }
        tr.clear();
        out.clear();
        collect_referenced_uploads(&mut st, &tr, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].offset, 0x2000);
        assert_eq!(out[0].bytes.len(), 0x40);
        assert!(out[0].bytes.iter().all(|&b| b == 0x33));

        // Explicit full fallback uploads the entire buffer.
        tr.clear();
        tr.record_full(27);
        out.clear();
        collect_referenced_uploads(&mut st, &tr, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].offset, 0);
        assert_eq!(out[0].bytes.len(), ring_size as usize);
    }

    #[test]
    fn collect_referenced_uploads_slices_placed_heap_buffer_accurately() {
        let bridge = make_synthetic_bridge();
        let mut st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut heap_data = vec![0u8; 65536];
        heap_data[4096 + 128..4096 + 256].fill(0x7E);
        st.heaps.insert(
            5,
            HeapEntry {
                desc: D3d12HeapDesc::default(),
                heap_kind: 2,
                host_upload_capable: true,
                data: Pin::new(heap_data.into_boxed_slice()),
                vram_charged_bytes: 0,
                placed_ref_count: 1,
                com_released: false,
                resident: true,
                residency_count: 1,
                residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
            },
        );
        st.resources.insert(
            42,
            ResourceEntry {
                desc: D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    width: 8192,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 0,
                    layout: 1,
                    ..Default::default()
                },
                heap_kind: 2,
                host_upload_capable: true,
                dirty_from_cpu: false,
                mapped_cpu_write_count: 0,
                current_state: 0,
                gpu_va: 0x3_0000_0000,
                cpu_backing: None,
                placed_heap: Some((5, 4096)),
                vram_charged_bytes: 0,
                is_swapchain_backbuffer: false,
                resident: true,
                residency_count: 1,
                residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
                is_reserved: false,
            },
        );
        let mut tr = UploadRangeTracker::default();
        tr.record_range(42, 128, 128);
        let mut out = Vec::new();
        collect_referenced_uploads(&mut st, &tr, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].res_id, 42);
        assert_eq!(out[0].offset, 128);
        assert_eq!(out[0].bytes.len(), 128);
        assert!(out[0].bytes.iter().all(|&b| b == 0x7E));
    }

    #[test]
    fn unmap_range_records_dirty_span_and_ignores_empty_or_readback() {
        let bridge = make_synthetic_bridge();
        {
            let mut st = bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.resources
                .insert(70, make_buffer_entry(4096, 2, true, false, 0x4_0000_0000));
            st.resources
                .insert(71, make_buffer_entry(4096, 3, false, false, 0x5_0000_0000));
        }
        let upload_obj = bridge.alloc_com(ComObjectKind::D3d12Resource, 70);
        let readback_obj = bridge.alloc_com(ComObjectKind::D3d12Resource, 71);
        unsafe {
            let empty = D3d12Range { begin: 64, end: 64 };
            d3d12_res_unmap_impl(upload_obj, 0, &empty);
            let span = D3d12Range {
                begin: 128,
                end: 384,
            };
            d3d12_res_unmap_impl(upload_obj, 0, &span);
            d3d12_res_unmap_impl(readback_obj, 0, &span);
        }
        let st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(
            st.unmapped_dirty_ranges.get(&70).map(Vec::as_slice),
            Some([(128, 384)].as_slice())
        );
        assert!(st.resources.get(&70).unwrap().dirty_from_cpu);
        assert!(!st.unmapped_dirty_ranges.contains_key(&71));
        assert!(!st.resources.get(&71).unwrap().dirty_from_cpu);
    }

    #[test]
    fn split_render_state_preserves_vb_ib_upload_ranges() {
        let mut split = IndirectSplitRenderState::default();
        split.vbs.insert(0, (50, 1024, 32));
        split.vb_ranges.insert(0, (50, 1024, 512));
        split.ib = Some(Some((51, 256, 57)));
        split.ib_range = Some(Some((51, 256, 128)));

        let mut refs = Vec::new();
        let mut tr = UploadRangeTracker::default();
        let mut cmds = Vec::new();
        split.emit_into_with_ranges(&mut refs, &mut tr, &mut cmds);
        assert_eq!(refs, vec![50, 51]);
        assert_eq!(
            tr.entries.get(&50),
            Some(&UploadByteCoverage::Ranges(vec![(1024, 1536)]))
        );
        assert_eq!(
            tr.entries.get(&51),
            Some(&UploadByteCoverage::Ranges(vec![(256, 384)]))
        );
    }
}

#[cfg(test)]
mod entry511_async_query_readback_tests {
    use super::*;

    fn make_synthetic_bridge() -> Arc<D3D12ComBridge> {
        let sim =
            crate::SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "entry511-async-query-readback-test",
            "AnotherLayer",
            "0.1.0",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        D3D12ComBridge::new(caps, budget, None, None, rec).expect("synthetic D3D12ComBridge")
    }

    #[test]
    fn pending_async_readback_dedup_and_range_overlap() {
        let mut map: BTreeMap<u64, Vec<PendingAsyncReadback>> = BTreeMap::new();
        for frame in 0u64..9 {
            let slot = frame % 3;
            record_pending_async_readback(
                &mut map,
                42,
                PendingAsyncReadback {
                    queue_slot: 0,
                    timeline_val: Some(frame + 1),
                    offset: slot * 16,
                    len: 16,
                },
            );
        }
        let entries = map.get(&42).expect("entries for resource 42");
        assert_eq!(
            entries.len(),
            3,
            "identical (offset, len) slots must update in place"
        );
        assert_eq!(entries[0].timeline_val, Some(7));
        assert_eq!(entries[1].timeline_val, Some(8));
        assert_eq!(entries[2].timeline_val, Some(9));

        // Disjoint read ranges only overlap their own slot.
        assert!(pending_readback_overlaps(&entries[0], 0, 16));
        assert!(!pending_readback_overlaps(&entries[0], 16, 32));
        assert!(!pending_readback_overlaps(&entries[0], 32, 48));
        assert!(pending_readback_overlaps(&entries[1], 16, 32));
        assert!(pending_readback_overlaps(&entries[2], 32, 48));
        // Partial edge overlap.
        assert!(pending_readback_overlaps(&entries[1], 24, 40));
        assert!(pending_readback_overlaps(&entries[2], 24, 40));
        assert!(!pending_readback_overlaps(&entries[0], 24, 40));
        // Full range overlaps all slots.
        assert!(entries
            .iter()
            .all(|e| pending_readback_overlaps(e, 0, u64::MAX)));
    }

    #[test]
    fn map_unmap_readback_refcount_and_release_cleanup() {
        let bridge = make_synthetic_bridge();
        let rb_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width: 64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            layout: 1,
            ..Default::default()
        };
        let rb_id = 9001u64;
        {
            let mut st = bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.resources.insert(
                rb_id,
                ResourceEntry {
                    desc: rb_desc,
                    heap_kind: 3, // READBACK
                    host_upload_capable: false,
                    dirty_from_cpu: false,
                    mapped_cpu_write_count: 0,
                    current_state: 0,
                    gpu_va: 0x2000_0000,
                    cpu_backing: Some(Pin::new(vec![0u8; 64].into_boxed_slice())),
                    placed_heap: None,
                    vram_charged_bytes: 0,
                    is_swapchain_backbuffer: false,
                    resident: true,
                    residency_count: 1,
                    residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
                    is_reserved: false,
                },
            );
            record_pending_async_readback(
                &mut st.pending_async_readbacks,
                rb_id,
                PendingAsyncReadback {
                    queue_slot: 0,
                    timeline_val: Some(5),
                    offset: 16,
                    len: 16,
                },
            );
        }

        let rb_obj = bridge.alloc_com(ComObjectKind::D3d12Resource, rb_id);
        let mut mapped_ptr: *mut c_void = ptr::null_mut();
        let read_rng = D3d12Range { begin: 16, end: 32 };
        unsafe {
            assert_eq!(
                d3d12_res_map_impl(rb_obj, 0, &read_rng, &mut mapped_ptr),
                S_OK
            );
            assert!(!mapped_ptr.is_null());
            assert_eq!(
                bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .mapped_readback_counts
                    .get(&rb_id)
                    .copied(),
                Some(1)
            );
            // Nested persistent Map increments refcount; Unmap(NULL) decrements cleanly.
            let mut mapped_ptr2: *mut c_void = ptr::null_mut();
            assert_eq!(
                d3d12_res_map_impl(rb_obj, 0, ptr::null(), &mut mapped_ptr2),
                S_OK
            );
            assert_eq!(mapped_ptr, mapped_ptr2);
            assert_eq!(
                bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .mapped_readback_counts
                    .get(&rb_id)
                    .copied(),
                Some(2)
            );
            d3d12_res_unmap_impl(rb_obj, 0, ptr::null());
            assert_eq!(
                bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .mapped_readback_counts
                    .get(&rb_id)
                    .copied(),
                Some(1)
            );
            // Releasing the COM resource cleans up both pending_async_readbacks and mapped_readback_counts.
            assert_eq!(com_release(rb_obj), 0);
        }
        let st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(!st.pending_async_readbacks.contains_key(&rb_id));
        assert!(!st.mapped_readback_counts.contains_key(&rb_id));
        drop(st);
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn non_canonical_high_guest_ptrs_rejected() {
        let bridge = make_synthetic_bridge();
        let dev = bridge.create_d3d12_device();
        let low = 0x0000_0000_0000_1000usize as *mut GuestComObject;
        let high_non_canon = 0x645f_3fa8_0000_0000usize as *mut GuestComObject;
        let kernel_hi = 0xFFFF_8000_0000_0000usize as *mut GuestComObject;
        for bad in [ptr::null_mut(), low, high_non_canon, kernel_hi] {
            assert!(!is_valid_ptr(bad.cast_const()));
            assert!(!is_valid_mut_ptr(bad));
            unsafe {
                assert!(valid_obj(bad).is_none());
                assert_eq!(iunknown_release_impl(bad), 0);
                assert!(read_cstring_guest(bad as usize as u64).is_empty());
                assert!(read_widestring_guest(bad.cast::<u16>()).is_none());
                assert!(read_guest_bytecode_slice(bad as usize as u64, 16).is_empty());
                assert!(parse_d3d12_input_elements(bad as usize as u64, 1).is_empty());
                let owner = valid_obj(dev).unwrap();
                assert!(
                    collect_pageable_ids(owner, 1, bad.cast::<*mut GuestComObject>()).is_none()
                );
            }
        }
        unsafe {
            iunknown_release_impl(dev);
        }
    }

    #[test]
    fn per_instance_vb_shifts_advance_only_instance_slots() {
        let mut pso = PipelineStateEntry {
            is_compute: false,
            vs_is_alr2: false,
            any_is_alr2: false,
            alr2_dt_fallbacks: BTreeMap::new(),
            alr2_vs_vb0_binding: None,
            alr2_vs_stride_bytes: None,
            vs_alr2_source: None,
            desc_hash: 0,
            root_signature_id: 0,
            vs_spirv: None,
            hs_spirv: None,
            ds_spirv: None,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: None,
            cs_spirv: None,
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: vec![
                D3d12ExecInputElement {
                    semantic_name: "POSITION".to_string(),
                    semantic_index: 0,
                    dxgi_format: 16,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    input_slot_class: 0, // PER_VERTEX_DATA
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "INST_RECT".to_string(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 1,
                    aligned_byte_offset: 0,
                    input_slot_class: 1, // PER_INSTANCE_DATA
                    instance_data_step_rate: 1,
                },
                D3d12ExecInputElement {
                    semantic_name: "INST_COLOR".to_string(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 1,
                    aligned_byte_offset: 16,
                    input_slot_class: 1, // same slot, must not duplicate
                    instance_data_step_rate: 1,
                },
                D3d12ExecInputElement {
                    semantic_name: "INST_GROUP".to_string(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 2,
                    aligned_byte_offset: 0,
                    input_slot_class: 1,
                    instance_data_step_rate: 2,
                },
            ],
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 8,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0x0F; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
        };
        let mut active_vbs = BTreeMap::new();
        active_vbs.insert(0, (100u64, 0u64, 8u32));
        active_vbs.insert(1, (200u64, 16u64, 32u32));
        active_vbs.insert(2, (300u64, 0u64, 16u32));

        assert!(compute_per_instance_vb_shifts(Some(&pso), &active_vbs, 0).is_empty());
        let shifts = compute_per_instance_vb_shifts(Some(&pso), &active_vbs, 3);
        assert_eq!(shifts.len(), 2);
        assert_eq!(shifts[0], (1, 200, 16 + 3 * 32, 16, 32));
        assert_eq!(shifts[1], (2, 300, 16, 0, 16));

        pso.input_elements.retain(|e| e.input_slot_class == 0);
        assert!(compute_per_instance_vb_shifts(Some(&pso), &active_vbs, 3).is_empty());
    }
}

#[cfg(test)]
mod entry719_d3d12_dxgi_hardening_fuzz_tests {
    use super::*;

    fn new_cpu_bridge() -> Arc<D3D12ComBridge> {
        let sim =
            crate::SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "entry719-d3d12-dxgi-hardening-fuzz",
            "AnotherLayer",
            "0.1.0",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        D3D12ComBridge::new(caps, budget, None, None, rec).expect("synthetic D3D12ComBridge")
    }

    struct SplitMix64(u64);
    impl SplitMix64 {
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
        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() as usize) % bound.max(1)
        }
    }

    fn bogus_ptr<T>(seed: u64) -> *mut T {
        match seed % 6 {
            0 => ptr::null_mut(),
            1 => 0x10usize as *mut T,
            2 => 0x0000_0000_0000_FFFEusize as *mut T,
            3 => 0xDEAD_BEEF_DEAD_BEEFusize as *mut T,
            4 => 0x8000_0000_0000_0000usize as *mut T,
            _ => usize::MAX as *mut T,
        }
    }

    #[test]
    fn hardening_d3d12_refcount_saturation_and_stale_release() {
        let bridge = new_cpu_bridge();
        let dev = bridge.create_d3d12_device();
        unsafe {
            // Saturating AddRef never wraps to 0.
            (*dev).ref_count.store(u32::MAX - 1, Ordering::Relaxed);
            assert_eq!(iunknown_add_ref_impl(dev), u32::MAX);
            assert_eq!(iunknown_add_ref_impl(dev), u32::MAX);
            let mut out: *mut c_void = ptr::null_mut();
            assert_eq!(
                iunknown_query_interface_impl(dev, &IID_ID3D12_DEVICE, &mut out),
                S_OK
            );
            assert_eq!((*dev).ref_count.load(Ordering::Relaxed), u32::MAX);

            // Reset refcount back to 1 and verify release destroys cleanly.
            (*dev).ref_count.store(1, Ordering::Relaxed);
            assert_eq!(iunknown_release_impl(dev), 0);

            // Invalid/non-canonical pointers return safely without dereferencing.
            for s in 0..6u64 {
                let bad: *mut GuestComObject = bogus_ptr(s);
                assert_eq!(iunknown_add_ref_impl(bad), 0);
                assert_eq!(iunknown_release_impl(bad), 0);
                assert_eq!(
                    iunknown_query_interface_impl(bad, &IID_IUNKNOWN, &mut out),
                    E_INVALIDARG
                );
            }
            assert_eq!(
                iunknown_query_interface_impl(ptr::null_mut(), ptr::null(), bogus_ptr(3)),
                E_INVALIDARG
            );
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn hardening_d3d12_overflow_bounds_and_cross_device_checks() {
        let bridge_a = new_cpu_bridge();
        let bridge_b = new_cpu_bridge();
        let dev_a = bridge_a.create_d3d12_device();
        let dev_b = bridge_b.create_d3d12_device();
        unsafe {
            // 1. Huge buffer width and allocation info alignment cannot panic.
            let huge_buf = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                width: u64::MAX,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_UNKNOWN,
                ..Default::default()
            };
            let mut alloc_info = D3d12ResourceAllocationInfo::default();
            d3d12_dev_get_resource_allocation_info_impl(dev_a, &mut alloc_info, 0, 1, &huge_buf);
            assert!(alloc_info.alignment >= 4096);
            let mut info1 = D3d12ResourceAllocationInfo1::default();
            d3d12_dev_get_resource_allocation_info1_impl(
                dev_a,
                &mut alloc_info,
                0,
                1,
                &huge_buf,
                &mut info1,
            );
            assert!(info1.size_in_bytes >= 4096);

            // 2. Oversized CreateCommittedResource returns E_OUTOFMEMORY cleanly.
            let default_hp = D3d12HeapProperties {
                kind: 1,
                ..Default::default()
            };
            let mut res_out: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                d3d12_dev_create_committed_resource_impl(
                    dev_a,
                    &default_hp,
                    0,
                    &huge_buf,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut res_out,
                ),
                E_OUTOFMEMORY
            );
            assert!(res_out.is_null());

            // 3. GetCopyableFootprints with u32::MAX subresources returns immediately.
            let small_tex = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            };
            let mut total_bytes = 0u64;
            d3d12_dev_get_copyable_footprints_impl(
                dev_a,
                &small_tex,
                u32::MAX,
                u32::MAX,
                u64::MAX - 10,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut total_bytes,
            );

            // 4. Cross-device object mismatches are rejected.
            let q_desc = D3d12CommandQueueDesc::default();
            let mut q_a: *mut GuestComObject = ptr::null_mut();
            let mut alloc_b: *mut GuestComObject = ptr::null_mut();
            let mut fence_b: *mut GuestComObject = ptr::null_mut();
            let mut heap_b: *mut GuestComObject = ptr::null_mut();
            let mut cl_out: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                d3d12_dev_create_command_queue_impl(
                    dev_a,
                    &q_desc,
                    &IID_ID3D12_COMMAND_QUEUE,
                    &mut q_a
                ),
                S_OK
            );
            assert_eq!(
                d3d12_dev_create_command_allocator_impl(
                    dev_b,
                    0,
                    &IID_ID3D12_COMMAND_ALLOCATOR,
                    &mut alloc_b
                ),
                S_OK
            );
            assert_eq!(
                d3d12_dev_create_fence_impl(dev_b, 0, 0, &IID_ID3D12_FENCE, &mut fence_b),
                S_OK
            );
            let heap_desc = D3d12HeapDesc {
                size_in_bytes: 65536,
                properties: default_hp,
                alignment: 65536,
                flags: 0,
            };
            assert_eq!(
                d3d12_dev_create_heap_impl(dev_b, &heap_desc, &IID_ID3D12_HEAP, &mut heap_b),
                S_OK
            );

            assert_eq!(
                d3d12_dev_create_command_list_impl(
                    dev_a,
                    0,
                    0,
                    alloc_b,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                    &mut cl_out,
                ),
                E_INVALIDARG
            );
            assert_eq!(d3d12_queue_signal_impl(q_a, fence_b, 42), E_INVALIDARG);
            assert_eq!(d3d12_queue_wait_impl(q_a, fence_b, 42), E_INVALIDARG);
            let small_buf = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                width: 256,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_UNKNOWN,
                ..Default::default()
            };
            assert_eq!(
                d3d12_dev_create_placed_resource_impl(
                    dev_a,
                    heap_b,
                    0,
                    &small_buf,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut res_out,
                ),
                E_INVALIDARG
            );

            // 5. Same-device placed resource offset overflow is rejected.
            let mut heap_a: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                d3d12_dev_create_heap_impl(dev_a, &heap_desc, &IID_ID3D12_HEAP, &mut heap_a),
                S_OK
            );
            assert_eq!(
                d3d12_dev_create_placed_resource_impl(
                    dev_a,
                    heap_a,
                    u64::MAX - 16,
                    &small_buf,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut res_out,
                ),
                E_INVALIDARG
            );

            // 6. Queue ExecuteCommandLists / UpdateTileMappings / MakeResident with u32::MAX do not OOM or hang.
            d3d12_queue_execute_command_lists_impl(q_a, u32::MAX, bogus_ptr(3));
            let ids_buf = [ptr::null_mut(); 1];
            assert_eq!(
                d3d12_dev_make_resident_impl(dev_a, u32::MAX, ids_buf.as_ptr()),
                E_INVALIDARG
            );
            assert_eq!(
                d3d12_dev_evict_impl(dev_a, u32::MAX, ids_buf.as_ptr()),
                E_INVALIDARG
            );

            // 7. Descriptor RTV/UAV 3D shift overflow with mip >= 32 is safe.
            let mut tex_a: *mut GuestComObject = ptr::null_mut();
            let tex3d = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                width: 8,
                height: 8,
                depth_or_array_size: 8,
                mip_levels: 4,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            };
            assert_eq!(
                d3d12_dev_create_committed_resource_impl(
                    dev_a,
                    &default_hp,
                    0,
                    &tex3d,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut tex_a,
                ),
                S_OK
            );
            let mut rtv_desc = [0u32; 6];
            rtv_desc[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            rtv_desc[1] = 8; // Texture3D
            rtv_desc[2] = u32::MAX; // mip >= 32
            d3d12_dev_create_rtv_impl(
                dev_a,
                tex_a,
                rtv_desc.as_ptr().cast(),
                D3d12CpuDescriptorHandle { ptr: 0xDEAD_1000 },
            );
            d3d12_dev_create_uav_impl(
                dev_a,
                tex_a,
                ptr::null_mut(),
                rtv_desc.as_ptr().cast(),
                D3d12CpuDescriptorHandle { ptr: 0xDEAD_1020 },
            );

            // 8. PrivateData oversized / non-canonical pointers are rejected.
            assert_eq!(
                obj_set_private_data_impl(dev_a, &IID_IUNKNOWN, u32::MAX, bogus_ptr(3)),
                E_INVALIDARG
            );
            assert_eq!(
                obj_set_private_data_impl(dev_a, bogus_ptr(3), 4, bogus_ptr(1)),
                E_INVALIDARG
            );

            // 9. GPU VA alignment near u64::MAX does not panic.
            {
                let mut st = bridge_a.state.lock().unwrap();
                let _ = st.alloc_gpu_va(u64::MAX);
            }

            // 10. CopyTiles box overflow is safe.
            let mut alloc_a: *mut GuestComObject = ptr::null_mut();
            let mut cl_a: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                d3d12_dev_create_command_allocator_impl(
                    dev_a,
                    0,
                    &IID_ID3D12_COMMAND_ALLOCATOR,
                    &mut alloc_a
                ),
                S_OK
            );
            assert_eq!(
                d3d12_dev_create_command_list_impl(
                    dev_a,
                    0,
                    0,
                    alloc_a,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                    &mut cl_a,
                ),
                S_OK
            );
            let coord = D3d12TiledResourceCoordinate::default();
            let huge_region = D3d12TileRegionSize {
                num_tiles: 0,
                use_box: 1,
                width: u32::MAX,
                height: u16::MAX,
                depth: u16::MAX,
            };
            d3d12_cl_copy_tiles_impl(cl_a, tex_a, &coord, &huge_region, tex_a, 0, 0);
            let _ = d3d12_cl_close_impl(cl_a);

            // 11. SetRoot32BitConstants and UpdateTileMappings reject bad pointers/huge counts.
            d3d12_cl_set_cmp_root_consts_impl(cl_a, 0, u32::MAX, bogus_ptr(3), 0);
            d3d12_cl_set_gfx_root_consts_impl(cl_a, 0, u32::MAX, bogus_ptr(4), 0);
            d3d12_queue_update_tile_mappings_impl(
                q_a,
                tex_a,
                u32::MAX,
                bogus_ptr(3),
                bogus_ptr(4),
                heap_a,
                u32::MAX,
                bogus_ptr(3),
                bogus_ptr(4),
                bogus_ptr(5),
                0,
            );

            // 12. CheckFeatureSupport rejects non-canonical pointers and out-of-range size.
            assert_eq!(
                d3d12_dev_check_feature_support_impl(dev_a, 0, bogus_ptr(3), 64),
                E_INVALIDARG
            );
            let mut feat_buf = [0u8; 64];
            assert_eq!(
                d3d12_dev_check_feature_support_impl(
                    dev_a,
                    0,
                    feat_buf.as_mut_ptr().cast(),
                    u32::MAX
                ),
                E_INVALIDARG
            );

            // Release all COM objects cleanly.
            iunknown_release_impl(cl_a);
            iunknown_release_impl(alloc_a);
            iunknown_release_impl(tex_a);
            iunknown_release_impl(heap_a);
            iunknown_release_impl(q_a);
            iunknown_release_impl(dev_a);

            iunknown_release_impl(heap_b);
            iunknown_release_impl(fence_b);
            iunknown_release_impl(alloc_b);
            iunknown_release_impl(dev_b);
        }
        assert_eq!(bridge_a.leaked_com_object_count(), 0);
        assert_eq!(bridge_b.leaked_com_object_count(), 0);
    }

    #[test]
    fn hardening_dxgi_bounds_null_and_non_canonical_pointers() {
        let bridge = new_cpu_bridge();
        let factory = bridge.create_dxgi_factory4();
        let dev = bridge.create_d3d12_device();
        unsafe {
            let mut adapter: *mut GuestComObject = ptr::null_mut();
            let mut missing_adapter: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                dxgi_factory_enum_adapters1_impl(factory, 0, &mut adapter),
                S_OK
            );
            assert_eq!(
                dxgi_factory_enum_adapters1_impl(factory, u32::MAX, &mut missing_adapter),
                DXGI_ERROR_NOT_FOUND
            );
            assert!(missing_adapter.is_null());
            assert_eq!(
                dxgi_factory_enum_adapters1_impl(factory, 0, bogus_ptr(3)),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_factory_enum_adapters1_impl(factory, 0, ptr::null_mut()),
                E_POINTER
            );

            // CheckFeatureSupport rejects non-canonical pointers and wrapping sizes.
            let mut tearing = 0u32;
            assert_eq!(
                dxgi_factory5_check_feature_support_impl(
                    factory,
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    (&mut tearing as *mut u32).cast(),
                    4,
                ),
                S_OK
            );
            assert_eq!(tearing, 1);
            assert_eq!(
                dxgi_factory5_check_feature_support_impl(
                    factory,
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    (&mut tearing as *mut u32).cast(),
                    u32::MAX,
                ),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_factory5_check_feature_support_impl(
                    factory,
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    bogus_ptr(3),
                    4,
                ),
                E_INVALIDARG
            );

            // Swapchain rejects u32::MAX dims and bogus format.
            let mut sc: *mut GuestComObject = ptr::null_mut();
            let bad_desc = DxgiSwapChainDesc1 {
                width: u32::MAX,
                height: u32::MAX,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                buffer_count: 2,
                ..Default::default()
            };
            assert_eq!(
                dxgi_factory_create_swapchain_for_hwnd_impl(
                    factory,
                    dev,
                    0,
                    &bad_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc,
                ),
                E_INVALIDARG
            );
            let bad_fmt_desc = DxgiSwapChainDesc1 {
                width: 64,
                height: 64,
                format: u32::MAX,
                buffer_count: 2,
                ..Default::default()
            };
            assert_eq!(
                dxgi_factory_create_swapchain_for_hwnd_impl(
                    factory,
                    dev,
                    0,
                    &bad_fmt_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc,
                ),
                E_INVALIDARG
            );

            // Excessive buffer_count (u32::MAX > DXGI_MAX_SWAP_CHAIN_BUFFERS=16) is rejected,
            // while a valid 0x0 swapchain falls back cleanly and ResizeBuffers rejects extreme dims/format.
            let bad_count_desc = DxgiSwapChainDesc1 {
                width: 0,
                height: 0,
                format: 0,
                buffer_count: u32::MAX,
                ..Default::default()
            };
            assert_eq!(
                dxgi_factory_create_swapchain_for_hwnd_impl(
                    factory,
                    dev,
                    0,
                    &bad_count_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc,
                ),
                E_INVALIDARG
            );
            let zero_desc = DxgiSwapChainDesc1 {
                width: 0,
                height: 0,
                format: 0,
                buffer_count: 0,
                ..Default::default()
            };
            assert_eq!(
                dxgi_factory_create_swapchain_for_hwnd_impl(
                    factory,
                    dev,
                    0,
                    &zero_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc,
                ),
                S_OK
            );
            assert_eq!(
                dxgi_swapchain_resize_buffers_impl(sc, 2, u32::MAX, 64, 0, 0),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_swapchain_resize_buffers_impl(sc, 2, 64, 64, u32::MAX, 0),
                E_INVALIDARG
            );
            assert_eq!(dxgi_swapchain_resize_buffers_impl(sc, 0, 0, 0, 0, 0), S_OK);
            assert_eq!(dxgi_swapchain_present_impl(sc, 0, 0), S_OK);

            // GetBuffer out of range & bad pointers.
            let mut bb: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                dxgi_swapchain_get_buffer_impl(sc, u32::MAX, &IID_ID3D12_RESOURCE, &mut bb),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_swapchain_get_buffer_impl(sc, 0, bogus_ptr(3), &mut bb),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_swapchain_get_buffer_impl(sc, 0, &IID_ID3D12_RESOURCE, bogus_ptr(4)),
                E_INVALIDARG
            );

            // SetHDRMetaData rejects non-canonical metadata pointers.
            assert_eq!(
                dxgi_swapchain_set_hdr_metadata_impl(
                    sc,
                    DXGI_HDR_METADATA_TYPE_HDR10,
                    size_of::<DxgiHdrMetadataHdr10>() as u32,
                    bogus_ptr(3),
                ),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_swapchain_set_hdr_metadata_impl(
                    sc,
                    DXGI_HDR_METADATA_TYPE_HDR10PLUS,
                    DXGI_HDR_METADATA_HDR10PLUS_BYTES,
                    bogus_ptr(4),
                ),
                E_INVALIDARG
            );

            // Adapter QueryVideoMemoryInfo and Output GetDesc reject bad pointers.
            assert_eq!(
                dxgi_adapter_query_video_memory_info_impl(adapter, 0, 0, bogus_ptr(3)),
                E_INVALIDARG
            );
            let mut info = DxgiQueryVideoMemoryInfo::default();
            assert_eq!(
                dxgi_adapter_query_video_memory_info_impl(adapter, u32::MAX, 0, &mut info),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_adapter_query_video_memory_info_impl(adapter, 0, u32::MAX, &mut info),
                E_INVALIDARG
            );
            let mut output: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                dxgi_adapter_enum_outputs_impl(adapter, 0, &mut output),
                S_OK
            );
            assert_eq!(
                dxgi_output_get_desc_impl(output, bogus_ptr(3)),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_output6_get_desc1_impl(output, bogus_ptr(4)),
                E_INVALIDARG
            );
            assert_eq!(
                dxgi_output6_check_hardware_composition_support_impl(output, bogus_ptr(5)),
                E_INVALIDARG
            );

            iunknown_release_impl(output);
            iunknown_release_impl(sc);
            iunknown_release_impl(adapter);
            iunknown_release_impl(dev);
            iunknown_release_impl(factory);
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn fuzz_1000_d3d12_com_sequences() {
        let mut rng = SplitMix64(0x0719_D3D1_2C0F_0001);
        let bridge = new_cpu_bridge();
        let other_bridge = new_cpu_bridge();
        unsafe {
            let dev = bridge.create_d3d12_device();
            let other_dev = other_bridge.create_d3d12_device();
            let mut queues: Vec<*mut GuestComObject> = Vec::new();
            let mut allocs: Vec<*mut GuestComObject> = Vec::new();
            let mut lists: Vec<*mut GuestComObject> = Vec::new();
            let mut resources: Vec<*mut GuestComObject> = Vec::new();
            let mut heaps: Vec<*mut GuestComObject> = Vec::new();
            let mut desc_heaps: Vec<*mut GuestComObject> = Vec::new();
            let mut fences: Vec<*mut GuestComObject> = Vec::new();
            let mut root_sigs: Vec<*mut GuestComObject> = Vec::new();
            let mut query_heaps: Vec<*mut GuestComObject> = Vec::new();
            let mut cmd_sigs: Vec<*mut GuestComObject> = Vec::new();

            let mut foreign_fence: *mut GuestComObject = ptr::null_mut();
            let _ =
                d3d12_dev_create_fence_impl(other_dev, 0, 0, &IID_ID3D12_FENCE, &mut foreign_fence);

            for case_idx in 0..1000usize {
                let op = rng.next_usize(18);
                let bad_mode = (case_idx % 7) == 0;
                match op {
                    0 => {
                        let desc = D3d12CommandQueueDesc {
                            kind: rng.next_u32() % 5,
                            priority: rng.next_u32() as i32,
                            flags: rng.next_u32(),
                            node_mask: rng.next_u32(),
                        };
                        let mut q: *mut GuestComObject = ptr::null_mut();
                        if d3d12_dev_create_command_queue_impl(
                            dev,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &desc
                            },
                            &IID_ID3D12_COMMAND_QUEUE,
                            &mut q,
                        ) == S_OK
                        {
                            queues.push(q);
                        }
                    }
                    1 => {
                        let mut a: *mut GuestComObject = ptr::null_mut();
                        let riid: *const Guid = if bad_mode {
                            bogus_ptr::<Guid>(rng.next_u64()).cast_const()
                        } else {
                            &IID_ID3D12_COMMAND_ALLOCATOR
                        };
                        if d3d12_dev_create_command_allocator_impl(
                            dev,
                            rng.next_u32() % 6,
                            riid,
                            &mut a,
                        ) == S_OK
                        {
                            allocs.push(a);
                        }
                    }
                    2 => {
                        if let Some(&alloc) = allocs.first() {
                            let mut cl: *mut GuestComObject = ptr::null_mut();
                            let alloc_arg = if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                alloc
                            };
                            if d3d12_dev_create_command_list_impl(
                                dev,
                                0,
                                rng.next_u32() % 4,
                                alloc_arg,
                                if bad_mode {
                                    foreign_fence
                                } else {
                                    ptr::null_mut()
                                },
                                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                                &mut cl,
                            ) == S_OK
                            {
                                lists.push(cl);
                            }
                        }
                    }
                    3 => {
                        let hp = D3d12HeapProperties {
                            kind: (rng.next_u32() % 6) + 1,
                            cpu_page_property: rng.next_u32() % 4,
                            memory_pool_preference: rng.next_u32() % 3,
                            ..Default::default()
                        };
                        let dim = if bad_mode {
                            rng.next_u32()
                        } else {
                            match rng.next_usize(3) {
                                0 => D3D12_RESOURCE_DIMENSION_BUFFER,
                                1 => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                _ => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                            }
                        };
                        let desc = D3d12ResourceDesc {
                            dimension: dim,
                            alignment: 0,
                            width: if bad_mode {
                                u64::MAX
                            } else {
                                (rng.next_u64() % 256).max(1)
                            },
                            height: if bad_mode {
                                u32::MAX
                            } else {
                                (rng.next_u32() % 64).max(1)
                            },
                            depth_or_array_size: if bad_mode {
                                u16::MAX
                            } else {
                                (rng.next_u32() % 8).max(1) as u16
                            },
                            mip_levels: if bad_mode {
                                u16::MAX
                            } else {
                                (rng.next_u32() % 4).max(1) as u16
                            },
                            format: rng.next_u32() % 130,
                            sample_desc: DxgiSampleDesc {
                                count: 1,
                                quality: 0,
                            },
                            layout: 0,
                            flags: rng.next_u32() % 8,
                        };
                        let mut r: *mut GuestComObject = ptr::null_mut();
                        if bad_mode
                            || dim == D3D12_RESOURCE_DIMENSION_BUFFER && desc.width <= 4096
                            || (dim != D3D12_RESOURCE_DIMENSION_BUFFER
                                && desc.width <= 64
                                && desc.height <= 64)
                        {
                            let res_desc = if dim != D3D12_RESOURCE_DIMENSION_BUFFER && bad_mode {
                                // Keep CPU backing safe from multi-GiB texture allocs during fuzz.
                                D3d12ResourceDesc {
                                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                                    width: u64::MAX,
                                    ..desc
                                }
                            } else {
                                desc
                            };
                            if d3d12_dev_create_committed_resource_impl(
                                dev,
                                &hp,
                                0,
                                &res_desc,
                                rng.next_u32(),
                                ptr::null(),
                                &IID_ID3D12_RESOURCE,
                                &mut r,
                            ) == S_OK
                            {
                                resources.push(r);
                            }
                        }
                    }
                    4 => {
                        let desc = D3d12HeapDesc {
                            size_in_bytes: if bad_mode { 0 } else { 65536 },
                            properties: D3d12HeapProperties {
                                kind: (rng.next_u32() % 4) + 1,
                                ..Default::default()
                            },
                            alignment: 65536,
                            flags: rng.next_u32(),
                        };
                        let mut h: *mut GuestComObject = ptr::null_mut();
                        if d3d12_dev_create_heap_impl(dev, &desc, &IID_ID3D12_HEAP, &mut h) == S_OK
                        {
                            heaps.push(h);
                        }
                    }
                    5 => {
                        if let Some(&h) = heaps.first() {
                            let desc = D3d12ResourceDesc {
                                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                                width: if bad_mode { u64::MAX } else { 256 },
                                height: 1,
                                depth_or_array_size: 1,
                                mip_levels: 1,
                                ..Default::default()
                            };
                            let mut r: *mut GuestComObject = ptr::null_mut();
                            let off = if bad_mode {
                                u64::MAX - (rng.next_u64() % 128)
                            } else {
                                (rng.next_u64() % 1024) & !255
                            };
                            if d3d12_dev_create_placed_resource_impl(
                                dev,
                                if bad_mode { foreign_fence } else { h },
                                off,
                                &desc,
                                0,
                                ptr::null(),
                                &IID_ID3D12_RESOURCE,
                                &mut r,
                            ) == S_OK
                            {
                                resources.push(r);
                            }
                        }
                    }
                    6 => {
                        let desc = D3d12DescriptorHeapDesc {
                            kind: rng.next_u32() % 6,
                            num_descriptors: if bad_mode {
                                u32::MAX
                            } else {
                                (rng.next_u32() % 64).max(1)
                            },
                            flags: rng.next_u32() % 2,
                            node_mask: 0,
                        };
                        let mut dh: *mut GuestComObject = ptr::null_mut();
                        if d3d12_dev_create_descriptor_heap_impl(
                            dev,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &desc
                            },
                            &IID_ID3D12_DESCRIPTOR_HEAP,
                            &mut dh,
                        ) == S_OK
                        {
                            desc_heaps.push(dh);
                        }
                    }
                    7 => {
                        let mut f: *mut GuestComObject = ptr::null_mut();
                        if d3d12_dev_create_fence_impl(
                            dev,
                            rng.next_u64(),
                            0,
                            &IID_ID3D12_FENCE,
                            &mut f,
                        ) == S_OK
                        {
                            fences.push(f);
                        }
                    }
                    8 => {
                        let blob = [rng.next_u32() as u8; 16];
                        let mut rs: *mut GuestComObject = ptr::null_mut();
                        let len = if bad_mode { usize::MAX } else { blob.len() };
                        if d3d12_dev_create_root_signature_impl(
                            dev,
                            0,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                blob.as_ptr()
                            },
                            len,
                            &IID_ID3D12_ROOT_SIGNATURE,
                            &mut rs,
                        ) == S_OK
                        {
                            root_sigs.push(rs);
                        }
                    }
                    9 => {
                        let desc = D3d12QueryHeapDesc {
                            ty: rng.next_u32() % 8,
                            count: if bad_mode {
                                0
                            } else {
                                (rng.next_u32() % 32).max(1)
                            },
                            node_mask: 0,
                        };
                        let mut qh: *mut GuestComObject = ptr::null_mut();
                        if d3d12_dev_create_query_heap_impl(
                            dev,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &desc
                            },
                            &IID_ID3D12_QUERY_HEAP,
                            &mut qh,
                        ) == S_OK
                        {
                            query_heaps.push(qh);
                        }
                    }
                    10 => {
                        let desc = D3d12CommandSignatureDesc {
                            byte_stride: rng.next_u32(),
                            num_argument_descs: if bad_mode { u32::MAX } else { 0 },
                            p_argument_descs: if bad_mode { rng.next_u64() } else { 0 },
                            node_mask: 0,
                        };
                        let mut cs: *mut GuestComObject = ptr::null_mut();
                        if d3d12_dev_create_command_signature_impl(
                            dev,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &desc
                            },
                            ptr::null_mut(),
                            &IID_ID3D12_COMMAND_SIGNATURE,
                            &mut cs,
                        ) == S_OK
                        {
                            cmd_sigs.push(cs);
                        }
                    }
                    11 => {
                        if let Some(&q) = queues.get(rng.next_usize(queues.len().max(1))) {
                            let f = if bad_mode {
                                foreign_fence
                            } else if let Some(&lf) =
                                fences.get(rng.next_usize(fences.len().max(1)))
                            {
                                lf
                            } else {
                                bogus_ptr(rng.next_u64())
                            };
                            let _ = d3d12_queue_signal_impl(q, f, rng.next_u64());
                            let _ = d3d12_queue_wait_impl(q, f, rng.next_u64());
                            if bad_mode {
                                d3d12_queue_execute_command_lists_impl(
                                    q,
                                    u32::MAX,
                                    bogus_ptr(rng.next_u64()),
                                );
                            }
                        }
                    }
                    12 => {
                        if let Some(&r) = resources.get(rng.next_usize(resources.len().max(1))) {
                            let rr = D3d12Range {
                                begin: rng.next_u64(),
                                end: rng.next_u64(),
                            };
                            let mut p: *mut c_void = ptr::null_mut();
                            let _ = d3d12_res_map_impl(
                                r,
                                rng.next_u32(),
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    &rr
                                },
                                &mut p,
                            );
                            d3d12_res_unmap_impl(
                                r,
                                rng.next_u32(),
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    &rr
                                },
                            );
                            let mut out_desc = D3d12ResourceDesc::default();
                            let _ = d3d12_res_get_desc_impl(r, &mut out_desc);
                            let _ = d3d12_res_get_gpu_va_impl(r);
                        }
                    }
                    13 => {
                        let desc = D3d12ResourceDesc {
                            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            width: if bad_mode {
                                u64::MAX
                            } else {
                                rng.next_u64() % 65536
                            },
                            height: 1,
                            depth_or_array_size: 1,
                            mip_levels: 1,
                            ..Default::default()
                        };
                        let mut info = D3d12ResourceAllocationInfo::default();
                        d3d12_dev_get_resource_allocation_info_impl(dev, &mut info, 0, 1, &desc);
                        let mut total = 0u64;
                        d3d12_dev_get_copyable_footprints_impl(
                            dev,
                            &desc,
                            rng.next_u32(),
                            if bad_mode { u32::MAX } else { 0 },
                            rng.next_u64(),
                            ptr::null_mut(),
                            ptr::null_mut(),
                            ptr::null_mut(),
                            &mut total,
                        );
                    }
                    14 => {
                        if let Some(&cl) = lists.get(rng.next_usize(lists.len().max(1))) {
                            d3d12_cl_draw_instanced_impl(cl, rng.next_u32(), rng.next_u32(), 0, 0);
                            d3d12_cl_dispatch_impl(cl, rng.next_u32() % 64, rng.next_u32() % 64, 1);
                            d3d12_cl_set_cmp_root_consts_impl(
                                cl,
                                0,
                                if bad_mode { u32::MAX } else { 0 },
                                bogus_ptr(rng.next_u64()),
                                0,
                            );
                            d3d12_cl_set_gfx_root_consts_impl(
                                cl,
                                0,
                                if bad_mode { u32::MAX } else { 0 },
                                bogus_ptr(rng.next_u64()),
                                0,
                            );
                            d3d12_cl_om_set_render_targets_impl(
                                cl,
                                if bad_mode { u32::MAX } else { 0 },
                                bogus_ptr(rng.next_u64()),
                                1,
                                bogus_ptr(rng.next_u64()),
                            );
                            if let Some(&r) = resources.first() {
                                d3d12_cl_copy_buffer_region_impl(
                                    cl,
                                    r,
                                    rng.next_u64(),
                                    if bad_mode { foreign_fence } else { r },
                                    rng.next_u64(),
                                    rng.next_u64(),
                                );
                                d3d12_cl_copy_resource_impl(
                                    cl,
                                    r,
                                    if bad_mode { foreign_fence } else { r },
                                );
                            }
                            if rng.next_usize(3) == 0 {
                                let _ = d3d12_cl_close_impl(cl);
                            }
                        }
                    }
                    15 => {
                        if let Some(&f) = fences.get(rng.next_usize(fences.len().max(1))) {
                            let _ = d3d12_fence_signal_impl(f, rng.next_u64());
                            let _ = d3d12_fence_get_completed_value_impl(f);
                        }
                    }
                    16 => {
                        let mut data = [0u8; 64];
                        let feat = rng.next_u32() % 64;
                        let sz = if bad_mode {
                            u32::MAX
                        } else {
                            data.len() as u32
                        };
                        let p = if bad_mode {
                            bogus_ptr(rng.next_u64())
                        } else {
                            data.as_mut_ptr().cast()
                        };
                        let _ = d3d12_dev_check_feature_support_impl(dev, feat, p, sz);
                    }
                    _ => {
                        // Randomized AddRef / Release churn on created objects.
                        if let Some(obj) = resources.pop() {
                            if rng.next_usize(2) == 0 {
                                assert!(iunknown_add_ref_impl(obj) >= 2);
                                assert!(iunknown_release_impl(obj) >= 1);
                            }
                            assert_eq!(iunknown_release_impl(obj), 0);
                        }
                    }
                }
            }

            // Clean up all remaining live objects and verify zero leaks.
            for p in cmd_sigs {
                iunknown_release_impl(p);
            }
            for p in query_heaps {
                iunknown_release_impl(p);
            }
            for p in root_sigs {
                iunknown_release_impl(p);
            }
            for p in fences {
                iunknown_release_impl(p);
            }
            for p in desc_heaps {
                iunknown_release_impl(p);
            }
            for p in heaps {
                iunknown_release_impl(p);
            }
            for p in resources {
                iunknown_release_impl(p);
            }
            for p in lists {
                iunknown_release_impl(p);
            }
            for p in allocs {
                iunknown_release_impl(p);
            }
            for p in queues {
                iunknown_release_impl(p);
            }
            iunknown_release_impl(dev);

            iunknown_release_impl(foreign_fence);
            iunknown_release_impl(other_dev);
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
        assert_eq!(other_bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn fuzz_1000_dxgi_com_sequences() {
        let mut rng = SplitMix64(0x0719_D3D1_2D90_0002);
        let bridge = new_cpu_bridge();
        unsafe {
            let factory = bridge.create_dxgi_factory4();
            let dev = bridge.create_d3d12_device();
            let mut adapter: *mut GuestComObject = ptr::null_mut();
            let mut output: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                dxgi_factory_enum_adapters1_impl(factory, 0, &mut adapter),
                S_OK
            );
            assert_eq!(
                dxgi_adapter_enum_outputs_impl(adapter, 0, &mut output),
                S_OK
            );
            let mut swapchains: Vec<*mut GuestComObject> = Vec::new();

            for case_idx in 0..1000usize {
                let op = rng.next_usize(12);
                let bad_mode = (case_idx % 5) == 0;
                match op {
                    0 => {
                        let w = if bad_mode {
                            u32::MAX
                        } else {
                            rng.next_u32() % 512
                        };
                        let h = if bad_mode {
                            u32::MAX
                        } else {
                            rng.next_u32() % 512
                        };
                        let fmt = if bad_mode {
                            u32::MAX
                        } else {
                            [0, 28, 29, 87, 91][rng.next_usize(5)]
                        };
                        let desc = DxgiSwapChainDesc1 {
                            width: w,
                            height: h,
                            format: fmt,
                            buffer_count: if bad_mode {
                                u32::MAX
                            } else {
                                rng.next_u32() % 8
                            },
                            flags: rng.next_u32(),
                            ..Default::default()
                        };
                        let mut sc: *mut GuestComObject = ptr::null_mut();
                        if swapchains.len() < 8
                            && dxgi_factory_create_swapchain_for_hwnd_impl(
                                factory,
                                dev,
                                0,
                                if bad_mode && (case_idx % 2 == 0) {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    &desc
                                },
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    ptr::null()
                                },
                                ptr::null_mut(),
                                &mut sc,
                            ) == S_OK
                        {
                            swapchains.push(sc);
                        }
                    }
                    1 => {
                        if let Some(&sc) = swapchains.get(rng.next_usize(swapchains.len().max(1))) {
                            let w = if bad_mode {
                                u32::MAX
                            } else {
                                rng.next_u32() % 512
                            };
                            let h = if bad_mode {
                                u32::MAX
                            } else {
                                rng.next_u32() % 512
                            };
                            let fmt = if bad_mode {
                                u32::MAX
                            } else {
                                [0, 28, 87][rng.next_usize(3)]
                            };
                            let _ = dxgi_swapchain_resize_buffers_impl(
                                sc,
                                rng.next_u32() % 8,
                                w,
                                h,
                                fmt,
                                rng.next_u32(),
                            );
                        }
                    }
                    2 => {
                        if let Some(&sc) = swapchains.get(rng.next_usize(swapchains.len().max(1))) {
                            let _ =
                                dxgi_swapchain_present_impl(sc, rng.next_u32() % 8, rng.next_u32());
                        }
                    }
                    3 => {
                        if let Some(&sc) = swapchains.get(rng.next_usize(swapchains.len().max(1))) {
                            let mut bb: *mut GuestComObject = ptr::null_mut();
                            let idx = if bad_mode {
                                u32::MAX
                            } else {
                                rng.next_u32() % 6
                            };
                            let hr = dxgi_swapchain_get_buffer_impl(
                                sc,
                                idx,
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    &IID_ID3D12_RESOURCE
                                },
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    &mut bb
                                },
                            );
                            if hr == S_OK && !bb.is_null() {
                                iunknown_release_impl(bb);
                            }
                        }
                    }
                    4 => {
                        let mut info = DxgiQueryVideoMemoryInfo::default();
                        let node = if bad_mode {
                            u32::MAX
                        } else {
                            rng.next_u32() % 2
                        };
                        let seg = if bad_mode {
                            u32::MAX
                        } else {
                            rng.next_u32() % 3
                        };
                        let _ = dxgi_adapter_query_video_memory_info_impl(
                            adapter,
                            node,
                            seg,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut info
                            },
                        );
                        let _ = dxgi_adapter3_set_video_memory_reservation_impl(
                            adapter,
                            node,
                            seg,
                            if bad_mode {
                                u64::MAX
                            } else {
                                rng.next_u64() % 1024
                            },
                        );
                    }
                    5 => {
                        let mut v = 0u32;
                        let _ = dxgi_factory5_check_feature_support_impl(
                            factory,
                            rng.next_u32() % 4,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                (&mut v as *mut u32).cast()
                            },
                            if bad_mode { u32::MAX } else { 4 },
                        );
                    }
                    6 => {
                        let mut out_a: *mut GuestComObject = ptr::null_mut();
                        let hr = dxgi_factory6_enum_adapter_by_gpu_preference_impl(
                            factory,
                            if bad_mode {
                                u32::MAX
                            } else {
                                rng.next_u32() % 3
                            },
                            if bad_mode {
                                u32::MAX
                            } else {
                                rng.next_u32() % 4
                            },
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &IID_IDXGI_ADAPTER3
                            },
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut out_a
                            },
                        );
                        if hr == S_OK && !out_a.is_null() {
                            iunknown_release_impl(out_a);
                        }
                    }
                    7 => {
                        let mut d: DxgiAdapterDesc = std::mem::zeroed();
                        let mut d1: DxgiAdapterDesc1 = std::mem::zeroed();
                        let mut d2: DxgiAdapterDesc2 = std::mem::zeroed();
                        let mut d3: DxgiAdapterDesc3 = std::mem::zeroed();
                        let _ = dxgi_adapter_get_desc_impl(
                            adapter,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut d
                            },
                        );
                        let _ = dxgi_adapter_get_desc1_impl(
                            adapter,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut d1
                            },
                        );
                        let _ = dxgi_adapter_get_desc2_impl(
                            adapter,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut d2
                            },
                        );
                        let _ = dxgi_adapter_get_desc3_impl(
                            adapter,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut d3
                            },
                        );
                    }
                    8 => {
                        let mut od: DxgiOutputDesc = std::mem::zeroed();
                        let mut od1: DxgiOutputDesc1 = std::mem::zeroed();
                        let mut flags = 0u32;
                        let _ = dxgi_output_get_desc_impl(
                            output,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut od
                            },
                        );
                        let _ = dxgi_output6_get_desc1_impl(
                            output,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut od1
                            },
                        );
                        let _ = dxgi_output6_check_hardware_composition_support_impl(
                            output,
                            if bad_mode {
                                bogus_ptr(rng.next_u64())
                            } else {
                                &mut flags
                            },
                        );
                    }
                    9 => {
                        if let Some(&sc) = swapchains.get(rng.next_usize(swapchains.len().max(1))) {
                            let hdr10 = DxgiHdrMetadataHdr10::default();
                            let _ = dxgi_swapchain_set_hdr_metadata_impl(
                                sc,
                                rng.next_u32() % 4,
                                if bad_mode {
                                    u32::MAX
                                } else {
                                    size_of::<DxgiHdrMetadataHdr10>() as u32
                                },
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    (&hdr10 as *const DxgiHdrMetadataHdr10).cast()
                                },
                            );
                            let mut sup = 0u32;
                            let _ = dxgi_swapchain_check_color_space_support_impl(
                                sc,
                                rng.next_u32() % 20,
                                &mut sup,
                            );
                            let _ = dxgi_swapchain_set_color_space1_impl(sc, rng.next_u32() % 20);
                        }
                    }
                    10 => {
                        if let Some(&sc) = swapchains.get(rng.next_usize(swapchains.len().max(1))) {
                            let mut sd = DxgiSwapChainDesc::default();
                            let mut sd1 = DxgiSwapChainDesc1::default();
                            let mut fs = 0i32;
                            let _ = dxgi_swapchain_get_desc_impl(
                                sc,
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    &mut sd
                                },
                            );
                            let _ = dxgi_swapchain_get_desc1_impl(
                                sc,
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    &mut sd1
                                },
                            );
                            let _ = dxgi_swapchain_set_fullscreen_state_impl(
                                sc,
                                rng.next_u32() as i32,
                                ptr::null_mut(),
                            );
                            let _ = dxgi_swapchain_get_fullscreen_state_impl(
                                sc,
                                if bad_mode {
                                    bogus_ptr(rng.next_u64())
                                } else {
                                    &mut fs
                                },
                                ptr::null_mut(),
                            );
                            let _ = dxgi_swapchain_get_current_backbuffer_index_impl(sc);
                        }
                    }
                    _ => {
                        if let Some(sc) = swapchains.pop() {
                            assert_eq!(iunknown_release_impl(sc), 0);
                        }
                    }
                }
            }

            for sc in swapchains {
                iunknown_release_impl(sc);
            }
            iunknown_release_impl(output);
            iunknown_release_impl(adapter);
            iunknown_release_impl(dev);
            iunknown_release_impl(factory);
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }
}

#[cfg(test)]
mod entry965_com_sret_abi_tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    macro_rules! sret_fn {
        (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
            unsafe extern "win64" fn($($arg),*) -> $ret
        };
    }

    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! sret_fn {
        (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
            unsafe extern "system" fn($($arg),*) -> $ret
        };
    }

    fn make_bridge() -> Arc<D3D12ComBridge> {
        let sim =
            crate::SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let mut caps = sim.capabilities().clone();
        caps.adapter_luid = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x01];
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "entry965-com-sret-abi-test",
            "AnotherLayer",
            "0.1.0",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        D3D12ComBridge::new(caps, budget, None, None, rec).expect("synthetic D3D12ComBridge")
    }

    unsafe fn vtbl_slot(obj: *mut GuestComObject, slot: usize) -> *const c_void {
        *(*obj).lp_vtbl.add(slot)
    }

    unsafe fn struct_bytes<T>(val: &T) -> &[u8] {
        std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }

    #[test]
    fn d3d12_sret_methods_support_both_msvc_and_cinterface_abis() {
        let bridge = make_bridge();
        let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);
        let dev_vtbl = unsafe { (*dev).lp_vtbl };

        // 1. ID3D12Device::GetCustomHeapProperties (slot 26)
        // Exercise consecutive calls in BOTH (this, out) and (out, this) orders
        // across DEFAULT (1), UPLOAD (2), and READBACK (3).
        unsafe {
            let slot26 = vtbl_slot(dev, 26);
            let f_msvc: sret_fn!(
                fn(
                    *mut GuestComObject,
                    *mut D3d12HeapProperties,
                    u32,
                    u32,
                ) -> *mut D3d12HeapProperties
            ) = std::mem::transmute(slot26);
            let f_swapped: sret_fn!(
                fn(
                    *mut D3d12HeapProperties,
                    *mut GuestComObject,
                    u32,
                    u32,
                ) -> *mut D3d12HeapProperties
            ) = std::mem::transmute(slot26);

            let expected = [
                (1u32, 1u32, 2u32), // DEFAULT -> NOT_AVAILABLE (1), L1 (2)
                (2u32, 2u32, 1u32), // UPLOAD -> WRITE_COMBINE (2), L0 (1)
                (3u32, 3u32, 1u32), // READBACK -> WRITE_BACK (3), L0 (1)
            ];

            for (heap_type, exp_cpu, exp_pool) in expected {
                let mut out_a = D3d12HeapProperties::default();
                let ret_a = f_msvc(dev, &mut out_a, 1, heap_type);
                assert_eq!(ret_a, &mut out_a as *mut _);
                assert_eq!((*dev).lp_vtbl, dev_vtbl, "vtable must stay intact (MSVC)");
                assert_eq!(out_a.kind, 4);
                assert_eq!(out_a.cpu_page_property, exp_cpu);
                assert_eq!(out_a.memory_pool_preference, exp_pool);
                assert_eq!(out_a.creation_node_mask, 1);
                assert_eq!(out_a.visible_node_mask, 1);

                let mut out_b = D3d12HeapProperties::default();
                let ret_b = f_swapped(&mut out_b, dev, 1, heap_type);
                assert_eq!(ret_b, &mut out_b as *mut _);
                assert_eq!(
                    (*dev).lp_vtbl,
                    dev_vtbl,
                    "vtable must stay intact (swapped)"
                );
                assert_eq!(out_b, out_a);
            }
        }

        // 2. ID3D12Device::GetAdapterLuid (slot 43)
        unsafe {
            let slot43 = vtbl_slot(dev, 43);
            let f_msvc: sret_fn!(fn(*mut GuestComObject, *mut DxgiLuid) -> *mut DxgiLuid) =
                std::mem::transmute(slot43);
            let f_swapped: sret_fn!(fn(*mut DxgiLuid, *mut GuestComObject) -> *mut DxgiLuid) =
                std::mem::transmute(slot43);

            let mut luid_a = DxgiLuid::default();
            let mut luid_b = DxgiLuid::default();
            assert_eq!(f_msvc(dev, &mut luid_a), &mut luid_a as *mut _);
            assert_eq!(f_swapped(&mut luid_b, dev), &mut luid_b as *mut _);
            assert_eq!((*dev).lp_vtbl, dev_vtbl);
            assert_eq!(luid_a.low_part, 0x4433_2211);
            assert_eq!(luid_a.high_part, 0x0177_6655);
            assert_eq!(luid_b.low_part, luid_a.low_part);
            assert_eq!(luid_b.high_part, luid_a.high_part);
        }

        // 3. ID3D12Device::GetResourceAllocationInfo (slot 25), Info1 (slot 56), Info2 (slot 68)
        let buf_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 131_072,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags: 0,
        };
        unsafe {
            let slot25 = vtbl_slot(dev, 25);
            let f_msvc: sret_fn!(
                fn(
                    *mut GuestComObject,
                    *mut D3d12ResourceAllocationInfo,
                    u32,
                    u32,
                    *const D3d12ResourceDesc,
                ) -> *mut D3d12ResourceAllocationInfo
            ) = std::mem::transmute(slot25);
            let f_swapped: sret_fn!(
                fn(
                    *mut D3d12ResourceAllocationInfo,
                    *mut GuestComObject,
                    u32,
                    u32,
                    *const D3d12ResourceDesc,
                ) -> *mut D3d12ResourceAllocationInfo
            ) = std::mem::transmute(slot25);

            let mut info_a = D3d12ResourceAllocationInfo::default();
            let mut info_b = D3d12ResourceAllocationInfo::default();
            assert_eq!(
                f_msvc(dev, &mut info_a, 0, 1, &buf_desc),
                &mut info_a as *mut _
            );
            assert_eq!(
                f_swapped(&mut info_b, dev, 0, 1, &buf_desc),
                &mut info_b as *mut _
            );
            assert_eq!((*dev).lp_vtbl, dev_vtbl);
            assert_eq!(info_a.size_in_bytes, 131_072);
            assert_eq!(info_a.alignment, 65_536);
            assert_eq!(struct_bytes(&info_b), struct_bytes(&info_a));

            let slot56 = vtbl_slot(dev, 56);
            let f1_msvc: sret_fn!(
                fn(
                    *mut GuestComObject,
                    *mut D3d12ResourceAllocationInfo,
                    u32,
                    u32,
                    *const D3d12ResourceDesc,
                    *mut D3d12ResourceAllocationInfo1,
                ) -> *mut D3d12ResourceAllocationInfo
            ) = std::mem::transmute(slot56);
            let f1_swapped: sret_fn!(
                fn(
                    *mut D3d12ResourceAllocationInfo,
                    *mut GuestComObject,
                    u32,
                    u32,
                    *const D3d12ResourceDesc,
                    *mut D3d12ResourceAllocationInfo1,
                ) -> *mut D3d12ResourceAllocationInfo
            ) = std::mem::transmute(slot56);

            let mut a1_out = D3d12ResourceAllocationInfo::default();
            let mut a1_extra = D3d12ResourceAllocationInfo1::default();
            let mut b1_out = D3d12ResourceAllocationInfo::default();
            let mut b1_extra = D3d12ResourceAllocationInfo1::default();
            assert_eq!(
                f1_msvc(dev, &mut a1_out, 0, 1, &buf_desc, &mut a1_extra),
                &mut a1_out as *mut _
            );
            assert_eq!(
                f1_swapped(&mut b1_out, dev, 0, 1, &buf_desc, &mut b1_extra),
                &mut b1_out as *mut _
            );
            assert_eq!((*dev).lp_vtbl, dev_vtbl);
            assert_eq!(struct_bytes(&b1_out), struct_bytes(&a1_out));
            assert_eq!(b1_extra.size_in_bytes, 131_072);
            assert_eq!(b1_extra.alignment, 65_536);

            let desc1 = D3d12ResourceDesc1 {
                dimension: buf_desc.dimension,
                alignment: buf_desc.alignment,
                width: buf_desc.width,
                height: buf_desc.height,
                depth_or_array_size: buf_desc.depth_or_array_size,
                mip_levels: buf_desc.mip_levels,
                format: buf_desc.format,
                sample_desc: buf_desc.sample_desc,
                layout: buf_desc.layout,
                flags: buf_desc.flags,
                sampler_feedback_mip_region: D3d12MipRegion::default(),
            };
            let slot68 = vtbl_slot(dev, 68);
            let f2_msvc: sret_fn!(
                fn(
                    *mut GuestComObject,
                    *mut D3d12ResourceAllocationInfo,
                    u32,
                    u32,
                    *const D3d12ResourceDesc1,
                    *mut D3d12ResourceAllocationInfo1,
                ) -> *mut D3d12ResourceAllocationInfo
            ) = std::mem::transmute(slot68);
            let f2_swapped: sret_fn!(
                fn(
                    *mut D3d12ResourceAllocationInfo,
                    *mut GuestComObject,
                    u32,
                    u32,
                    *const D3d12ResourceDesc1,
                    *mut D3d12ResourceAllocationInfo1,
                ) -> *mut D3d12ResourceAllocationInfo
            ) = std::mem::transmute(slot68);

            let mut a2_out = D3d12ResourceAllocationInfo::default();
            let mut b2_out = D3d12ResourceAllocationInfo::default();
            let mut a2_extra = D3d12ResourceAllocationInfo1::default();
            let mut b2_extra = D3d12ResourceAllocationInfo1::default();
            assert_eq!(
                f2_msvc(dev, &mut a2_out, 0, 1, &desc1, &mut a2_extra),
                &mut a2_out as *mut _
            );
            assert_eq!(
                f2_swapped(&mut b2_out, dev, 0, 1, &desc1, &mut b2_extra),
                &mut b2_out as *mut _
            );
            assert_eq!((*dev).lp_vtbl, dev_vtbl);
            assert_eq!(struct_bytes(&b2_out), struct_bytes(&a2_out));
            assert_eq!(b2_extra.size_in_bytes, 131_072);
        }

        // 4. ID3D12CommandQueue::GetDesc (slot 18)
        let mut queue: *mut GuestComObject = ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc {
            kind: 2, // COMPUTE
            priority: 100,
            flags: 1,
            node_mask: 1,
        };
        unsafe {
            assert_eq!(
                d3d12_dev_create_command_queue_impl(
                    dev,
                    &qdesc,
                    &IID_ID3D12_COMMAND_QUEUE,
                    &mut queue
                ),
                S_OK
            );
            let q_vtbl = (*queue).lp_vtbl;
            let slot18 = vtbl_slot(queue, 18);
            let f_msvc: sret_fn!(
                fn(*mut GuestComObject, *mut D3d12CommandQueueDesc) -> *mut D3d12CommandQueueDesc
            ) = std::mem::transmute(slot18);
            let f_swapped: sret_fn!(
                fn(*mut D3d12CommandQueueDesc, *mut GuestComObject) -> *mut D3d12CommandQueueDesc
            ) = std::mem::transmute(slot18);

            let mut qa = D3d12CommandQueueDesc::default();
            let mut qb = D3d12CommandQueueDesc::default();
            assert_eq!(f_msvc(queue, &mut qa), &mut qa as *mut _);
            assert_eq!(f_swapped(&mut qb, queue), &mut qb as *mut _);
            assert_eq!((*queue).lp_vtbl, q_vtbl);
            assert_eq!(qa.kind, 2);
            assert_eq!(qb, qa);
        }

        // 5. ID3D12DescriptorHeap::GetDesc (8), GetCPUStart (9), GetGPUStart (10)
        let mut dheap: *mut GuestComObject = ptr::null_mut();
        let dh_desc = D3d12DescriptorHeapDesc {
            kind: 0, // CBV_SRV_UAV
            num_descriptors: 256,
            flags: 1, // SHADER_VISIBLE
            node_mask: 0,
        };
        unsafe {
            assert_eq!(
                d3d12_dev_create_descriptor_heap_impl(
                    dev,
                    &dh_desc,
                    &IID_ID3D12_DESCRIPTOR_HEAP,
                    &mut dheap
                ),
                S_OK
            );
            let dh_vtbl = (*dheap).lp_vtbl;

            let f_desc_m: sret_fn!(
                fn(
                    *mut GuestComObject,
                    *mut D3d12DescriptorHeapDesc,
                ) -> *mut D3d12DescriptorHeapDesc
            ) = std::mem::transmute(vtbl_slot(dheap, 8));
            let f_desc_s: sret_fn!(
                fn(
                    *mut D3d12DescriptorHeapDesc,
                    *mut GuestComObject,
                ) -> *mut D3d12DescriptorHeapDesc
            ) = std::mem::transmute(vtbl_slot(dheap, 8));
            let mut da = D3d12DescriptorHeapDesc::default();
            let mut db = D3d12DescriptorHeapDesc::default();
            assert_eq!(f_desc_m(dheap, &mut da), &mut da as *mut _);
            assert_eq!(f_desc_s(&mut db, dheap), &mut db as *mut _);
            assert_eq!((*dheap).lp_vtbl, dh_vtbl);
            assert_eq!(da.num_descriptors, 256);
            assert_eq!(db, da);

            let f_cpu_m: sret_fn!(
                fn(
                    *mut GuestComObject,
                    *mut D3d12CpuDescriptorHandle,
                ) -> *mut D3d12CpuDescriptorHandle
            ) = std::mem::transmute(vtbl_slot(dheap, 9));
            let f_cpu_s: sret_fn!(
                fn(
                    *mut D3d12CpuDescriptorHandle,
                    *mut GuestComObject,
                ) -> *mut D3d12CpuDescriptorHandle
            ) = std::mem::transmute(vtbl_slot(dheap, 9));
            let mut ca = D3d12CpuDescriptorHandle::default();
            let mut cb = D3d12CpuDescriptorHandle::default();
            assert_eq!(f_cpu_m(dheap, &mut ca), &mut ca as *mut _);
            assert_eq!(f_cpu_s(&mut cb, dheap), &mut cb as *mut _);
            assert_eq!((*dheap).lp_vtbl, dh_vtbl);
            assert_ne!(ca.ptr, 0);
            assert_eq!(cb.ptr, ca.ptr);

            let f_gpu_m: sret_fn!(
                fn(
                    *mut GuestComObject,
                    *mut D3d12GpuDescriptorHandle,
                ) -> *mut D3d12GpuDescriptorHandle
            ) = std::mem::transmute(vtbl_slot(dheap, 10));
            let f_gpu_s: sret_fn!(
                fn(
                    *mut D3d12GpuDescriptorHandle,
                    *mut GuestComObject,
                ) -> *mut D3d12GpuDescriptorHandle
            ) = std::mem::transmute(vtbl_slot(dheap, 10));
            let mut ga = D3d12GpuDescriptorHandle::default();
            let mut gb = D3d12GpuDescriptorHandle::default();
            assert_eq!(f_gpu_m(dheap, &mut ga), &mut ga as *mut _);
            assert_eq!(f_gpu_s(&mut gb, dheap), &mut gb as *mut _);
            assert_eq!((*dheap).lp_vtbl, dh_vtbl);
            assert_ne!(ga.ptr, 0);
            assert_eq!(gb.ptr, ga.ptr);
        }

        // 6. ID3D12Heap::GetDesc (slot 8)
        let mut heap: *mut GuestComObject = ptr::null_mut();
        let h_desc = D3d12HeapDesc {
            size_in_bytes: 262_144,
            properties: D3d12HeapProperties {
                kind: 1,
                cpu_page_property: 0,
                memory_pool_preference: 0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            },
            alignment: 65_536,
            flags: 0,
        };
        unsafe {
            assert_eq!(
                d3d12_dev_create_heap_impl(dev, &h_desc, &IID_ID3D12_HEAP, &mut heap),
                S_OK
            );
            let h_vtbl = (*heap).lp_vtbl;
            let f_m: sret_fn!(fn(*mut GuestComObject, *mut D3d12HeapDesc) -> *mut D3d12HeapDesc) =
                std::mem::transmute(vtbl_slot(heap, 8));
            let f_s: sret_fn!(fn(*mut D3d12HeapDesc, *mut GuestComObject) -> *mut D3d12HeapDesc) =
                std::mem::transmute(vtbl_slot(heap, 8));
            let mut ha = D3d12HeapDesc::default();
            let mut hb = D3d12HeapDesc::default();
            assert_eq!(f_m(heap, &mut ha), &mut ha as *mut _);
            assert_eq!(f_s(&mut hb, heap), &mut hb as *mut _);
            assert_eq!((*heap).lp_vtbl, h_vtbl);
            assert_eq!(ha.size_in_bytes, 262_144);
            assert_eq!(struct_bytes(&hb), struct_bytes(&ha));
        }

        // 7. ID3D12Resource::GetDesc (slot 10)
        let mut res: *mut GuestComObject = ptr::null_mut();
        let heap_props = D3d12HeapProperties {
            kind: 2, // UPLOAD
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        unsafe {
            assert_eq!(
                d3d12_dev_create_committed_resource_impl(
                    dev,
                    &heap_props,
                    0,
                    &buf_desc,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut res
                ),
                S_OK
            );
            let r_vtbl = (*res).lp_vtbl;
            let f_m: sret_fn!(
                fn(*mut GuestComObject, *mut D3d12ResourceDesc) -> *mut D3d12ResourceDesc
            ) = std::mem::transmute(vtbl_slot(res, 10));
            let f_s: sret_fn!(
                fn(*mut D3d12ResourceDesc, *mut GuestComObject) -> *mut D3d12ResourceDesc
            ) = std::mem::transmute(vtbl_slot(res, 10));
            let mut ra = D3d12ResourceDesc::default();
            let mut rb = D3d12ResourceDesc::default();
            assert_eq!(f_m(res, &mut ra), &mut ra as *mut _);
            assert_eq!(f_s(&mut rb, res), &mut rb as *mut _);
            assert_eq!((*res).lp_vtbl, r_vtbl);
            assert_eq!(ra.width, 131_072);
            assert_eq!(struct_bytes(&rb), struct_bytes(&ra));

            assert_eq!(iunknown_release_impl(res), 0);
            assert_eq!(iunknown_release_impl(heap), 0);
            assert_eq!(iunknown_release_impl(dheap), 0);
            assert_eq!(iunknown_release_impl(queue), 0);
            assert_eq!(iunknown_release_impl(dev), 0);
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }
}
