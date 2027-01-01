//! Entry #961: M13/M15 deep hardening & 1 MiB stack fuzzing for `al-rhi`
//! CPU-side command translation (`cmd_translate`), directional GPU allocator (`allocator`),
//! multi-queue async compute timeline/queue selection (`async_compute`), BDA root-argument
//! spilling (`root_spill`), X11/XCB pointer decoding (`x11_pointer`), and WSI presenter
//! mouse/keyboard/surface state (`wsi_presenter`, `wsi`).
//!
//! Strictly CPU-only, offline, zero external crates, zero panics or stack overflows
//! on 1,200+ deterministic malformed/adversarial inputs executing on explicit
//! 1 MiB worker thread stacks (`RUST_MIN_STACK` unset).

use al_core::TelemetryMemoryClass;
use al_rhi::allocator::{
    AllocatorConfig, GpuResourceAllocator, SmallTexSlabSize, SmallTexturePool, SMALL_TEX_MAX_BYTES,
};
use al_rhi::async_compute::{
    select_async_compute_queue, QueueFamilyProps, TimelineDependencyTracker,
};
use al_rhi::cmd_translate::{
    preclamp_indirect_compute_args_cpu, preclamp_indirect_draw_args_cpu,
    validate_and_lower_command_list, DispatchIndirectArgs, GuestBarrier, GuestBufferDesc,
    GuestBufferId, GuestBufferRole, GuestCommand, GuestCommandList, GuestImageDesc, GuestImageId,
    GuestImageRole, GuestPipelineDesc, GuestPipelineId, GuestPipelineKind, GuestResourceState,
    GuestResourceTarget, IndirectComputeBounds, IndirectDrawBounds,
};
use al_rhi::pm4::{decode_pm4_stream, Pm4ResourceTable};
use al_rhi::render_graph::DrawIndexedIndirectArgs;
use al_rhi::root_spill::{RootSpillRing, MAX_ROOT_SPILL_RING_BYTES, ROOT_SPILL_ALIGN_BYTES};
use al_rhi::wsi_presenter::{
    virtual_key_for_scan, KeyboardProfile, MouseState, MAX_PENDING_MOUSE_EVENTS,
};
use al_rhi::x11_pointer::{
    decode_xcb_pointer_event, translate_xcb_button_event, translate_xcb_crossing_event,
    translate_xcb_motion_event, translate_xcb_pointer_event, translate_xcb_typed_pointer_event,
    xcb_button_press_event_t, xcb_enter_notify_event_t, xcb_motion_notify_event_t,
    XCB_BUTTON_PRESS, XCB_BUTTON_RELEASE, XCB_ENTER_NOTIFY, XCB_LEAVE_NOTIFY, XCB_MOTION_NOTIFY,
    XCB_SEND_EVENT_BIT,
};
use al_rhi::{AdaptiveBudgetConfig, AdaptiveVramController, MemoryBudgetSnapshot};

const FUZZ_CASES: usize = 1_200;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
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

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive == 0 {
            0
        } else {
            (self.next_u64() as usize) % max_exclusive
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

fn random_resource_state(rng: &mut SplitMix64) -> GuestResourceState {
    match rng.next_usize(11) {
        0 => GuestResourceState::Undefined,
        1 => GuestResourceState::CopySrc,
        2 => GuestResourceState::CopyDst,
        3 => GuestResourceState::VertexBuffer,
        4 => GuestResourceState::IndexBuffer,
        5 => GuestResourceState::UniformBuffer,
        6 => GuestResourceState::ShaderRead,
        7 => GuestResourceState::StorageReadWrite,
        8 => GuestResourceState::ColorAttachment,
        9 => GuestResourceState::DepthAttachment,
        _ => GuestResourceState::IndirectBuffer,
    }
}

#[test]
fn entry961_rhi_cmd_allocator_wsi_1mib_stack_fuzz_1200_cases() {
    run_on_1mib_stack("entry961-rhi-1mib-fuzz", || {
        let mut rng = SplitMix64::new(0x0961_F00D_CAFE_BEEF);
        let mut small_pool = SmallTexturePool::new(SmallTexSlabSize::Slab64KiB, true);
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
        let mut vram_ctrl =
            AdaptiveVramController::new(AdaptiveBudgetConfig::default()).expect("valid config");
        let mut live_small: Vec<u64> = Vec::new();
        let mut live_placed: Vec<al_rhi::allocator::PlacedResourceHandle> = Vec::new();
        let mut live_dma: Vec<al_rhi::allocator::DmaBufferHandle> = Vec::new();
        let mut ring = RootSpillRing::new(0x1000_0000, 1024).expect("valid root spill ring");
        let mut mouse = MouseState::default();

        for case_idx in 0..FUZZ_CASES {
            match case_idx % 6 {
                // 0: cmd_translate GuestCommandList validation/lowering & indirect pre-clamp
                0 => {
                    let mut list = GuestCommandList::new();
                    list.register_buffer(
                        GuestBufferId(1),
                        GuestBufferDesc {
                            size_bytes: 1024,
                            element_count: 32,
                            stride_bytes: 32,
                            role: GuestBufferRole::Vertex,
                            initial_state: GuestResourceState::Undefined,
                        },
                    );
                    list.register_buffer(
                        GuestBufferId(2),
                        GuestBufferDesc {
                            size_bytes: 256,
                            element_count: 128,
                            stride_bytes: 2,
                            role: GuestBufferRole::Index,
                            initial_state: GuestResourceState::Undefined,
                        },
                    );
                    list.register_buffer(
                        GuestBufferId(3),
                        GuestBufferDesc {
                            size_bytes: 512,
                            element_count: 128,
                            stride_bytes: 4,
                            role: GuestBufferRole::ComputeOutput,
                            initial_state: GuestResourceState::Undefined,
                        },
                    );
                    list.register_image(
                        GuestImageId(1),
                        GuestImageDesc {
                            width: 64,
                            height: 64,
                            role: GuestImageRole::ColorTarget,
                            initial_state: GuestResourceState::Undefined,
                        },
                    );
                    list.register_image(
                        GuestImageId(2),
                        GuestImageDesc {
                            width: 64,
                            height: 64,
                            role: GuestImageRole::DepthTarget,
                            initial_state: GuestResourceState::Undefined,
                        },
                    );
                    list.register_pipeline(
                        GuestPipelineId(1),
                        GuestPipelineDesc {
                            kind: GuestPipelineKind::Graphics,
                        },
                    );
                    list.register_pipeline(
                        GuestPipelineId(2),
                        GuestPipelineDesc {
                            kind: GuestPipelineKind::Compute,
                        },
                    );

                    let cmd_count = 1 + rng.next_usize(12);
                    for _ in 0..cmd_count {
                        let cmd = match rng.next_usize(11) {
                            0 => GuestCommand::ResourceBarrier(vec![GuestBarrier {
                                target: if rng.next_usize(2) == 0 {
                                    GuestResourceTarget::Buffer {
                                        id: GuestBufferId(1 + (rng.next_u32() % 4)),
                                        offset: if rng.next_usize(4) == 0 {
                                            u64::MAX
                                        } else {
                                            rng.next_u64() % 2048
                                        },
                                        size: if rng.next_usize(4) == 0 {
                                            u64::MAX
                                        } else {
                                            rng.next_u64() % 2048
                                        },
                                    }
                                } else {
                                    GuestResourceTarget::Image {
                                        id: GuestImageId(1 + (rng.next_u32() % 3)),
                                        is_depth: rng.next_usize(2) == 0,
                                    }
                                },
                                before: random_resource_state(&mut rng),
                                after: random_resource_state(&mut rng),
                            }]),
                            1 => GuestCommand::BeginRenderPass {
                                color_target: GuestImageId(1 + (rng.next_u32() % 3)),
                                depth_target: if rng.next_usize(2) == 0 {
                                    Some(GuestImageId(1 + (rng.next_u32() % 3)))
                                } else {
                                    None
                                },
                                clear_color: [0.0, 0.0, 0.0, 1.0],
                                clear_depth: 1.0,
                                width: rng.next_u32() % 128,
                                height: rng.next_u32() % 128,
                            },
                            2 => GuestCommand::EndRenderPass,
                            3 => GuestCommand::BindGraphicsPipeline(GuestPipelineId(
                                1 + (rng.next_u32() % 3),
                            )),
                            4 => GuestCommand::BindComputePipeline(GuestPipelineId(
                                1 + (rng.next_u32() % 3),
                            )),
                            5 => GuestCommand::BindVertexBuffer {
                                slot: rng.next_u32() % 4,
                                buffer: GuestBufferId(1 + (rng.next_u32() % 4)),
                                offset: if rng.next_usize(4) == 0 {
                                    u64::MAX
                                } else {
                                    rng.next_u64() % 2048
                                },
                                vertex_count: rng.next_u32() % 512,
                                stride_bytes: rng.next_u32() % 64,
                            },
                            6 => GuestCommand::BindIndexBuffer {
                                buffer: GuestBufferId(1 + (rng.next_u32() % 4)),
                                offset: rng.next_u64() % 2048,
                                index_count: rng.next_u32() % 512,
                            },
                            7 => GuestCommand::SetViewportScissor {
                                x: if rng.next_usize(6) == 0 {
                                    f32::NAN
                                } else {
                                    0.0
                                },
                                y: 0.0,
                                width: if rng.next_usize(6) == 0 { -1.0 } else { 64.0 },
                                height: if rng.next_usize(6) == 0 {
                                    f32::INFINITY
                                } else {
                                    64.0
                                },
                                min_depth: 0.0,
                                max_depth: 1.0,
                                scissor_x: 0,
                                scissor_y: 0,
                                scissor_w: rng.next_u32() % 64,
                                scissor_h: rng.next_u32() % 64,
                            },
                            8 => GuestCommand::DrawIndexed {
                                index_count: rng.next_u32(),
                                instance_count: rng.next_u32(),
                                first_index: rng.next_u32(),
                                vertex_offset: rng.next_u32() as i32,
                                first_instance: rng.next_u32(),
                            },
                            9 => GuestCommand::DrawIndexedIndirect {
                                indirect_buffer: GuestBufferId(1 + (rng.next_u32() % 4)),
                                offset: rng.next_u64(),
                                draw_count: rng.next_u32(),
                                stride: rng.next_u32(),
                            },
                            _ => GuestCommand::DispatchCompute {
                                group_count_x: rng.next_u32() % 8,
                                group_count_y: rng.next_u32() % 8,
                                group_count_z: rng.next_u32() % 8,
                            },
                        };
                        list.push(cmd);
                    }
                    let _ = validate_and_lower_command_list(&list);

                    // Indirect draw & compute pre-clamp fuzzing
                    let draw_args = [
                        DrawIndexedIndirectArgs {
                            index_count: rng.next_u32(),
                            instance_count: rng.next_u32(),
                            first_index: rng.next_u32(),
                            vertex_offset: rng.next_u32() as i32,
                            first_instance: rng.next_u32(),
                        },
                        DrawIndexedIndirectArgs {
                            index_count: u32::MAX,
                            instance_count: u32::MAX,
                            first_index: u32::MAX,
                            vertex_offset: i32::MIN,
                            first_instance: u32::MAX,
                        },
                    ];
                    let _ = preclamp_indirect_draw_args_cpu(
                        &draw_args,
                        rng.next_u32(),
                        IndirectDrawBounds {
                            max_index_count: rng.next_u32(),
                            max_vertex_count: rng.next_u32(),
                            max_instance_count: rng.next_u32(),
                            max_draw_count: rng.next_u32(),
                        },
                    );
                    let cmp_args = [
                        DispatchIndirectArgs {
                            x: rng.next_u32(),
                            y: rng.next_u32(),
                            z: rng.next_u32(),
                        },
                        DispatchIndirectArgs {
                            x: u32::MAX,
                            y: 0,
                            z: u32::MAX,
                        },
                    ];
                    let bounds = IndirectComputeBounds::from_device_and_cap(
                        [rng.next_u32(), rng.next_u32(), rng.next_u32()],
                        [rng.next_u32(), rng.next_u32(), rng.next_u32()],
                    );
                    let _ = preclamp_indirect_compute_args_cpu(&cmp_args, bounds);

                    // Random PM4 stream decoding into GuestCommandList
                    let words_len = rng.next_usize(48);
                    let words: Vec<u32> = (0..words_len).map(|_| rng.next_u32()).collect();
                    let _ = decode_pm4_stream(&words, &Pm4ResourceTable::default());
                }
                // 1: allocator (SmallTexturePool + GpuResourceAllocator + adaptive budget + DMA)
                1 => {
                    let req = match rng.next_usize(5) {
                        0 => 0,
                        1 => SMALL_TEX_MAX_BYTES + 1,
                        2 => u64::MAX,
                        _ => 1 + (rng.next_u64() % SMALL_TEX_MAX_BYTES),
                    };
                    if let Ok(a) = small_pool.alloc(req, None) {
                        live_small.push(a.id);
                    }
                    if live_small.len() > 16 {
                        let id = live_small.remove(0);
                        let _ = small_pool.free(id, None);
                        let _ = small_pool.free(id, None); // double free rejected
                    }

                    let class = match rng.next_usize(4) {
                        0 => TelemetryMemoryClass::DeviceLocal,
                        1 => TelemetryMemoryClass::TransientAliased,
                        2 => TelemetryMemoryClass::Upload,
                        _ => TelemetryMemoryClass::Readback,
                    };
                    let p_req = match rng.next_usize(5) {
                        0 => 0,
                        1 => u64::MAX,
                        _ => 1 + (rng.next_u64() % (2 * 1024 * 1024)),
                    };
                    let align = match rng.next_usize(4) {
                        0 => 0,
                        1 => 3,
                        2 => 64 * 1024,
                        _ => 1u64 << (rng.next_u32() % 24),
                    };
                    if let Ok(h) = alloc.alloc_placed(class, p_req, align, None) {
                        live_placed.push(h);
                    }
                    if let Ok(d) = if rng.next_usize(2) == 0 {
                        alloc.alloc_upload_buffer(1 + (rng.next_u64() % (256 * 1024)), None)
                    } else {
                        alloc.alloc_readback_buffer(1 + (rng.next_u64() % (256 * 1024)), None)
                    } {
                        live_dma.push(d);
                    }
                    if let (Some(p), Some(d)) = (live_placed.first(), live_dma.first()) {
                        let len = if rng.next_usize(4) == 0 {
                            u64::MAX
                        } else {
                            rng.next_u64() % (512 * 1024)
                        };
                        let _ = alloc.submit_dma_upload(d, p, len, None);
                        let _ = alloc.submit_readback(p, d, len, None);
                    }
                    if live_placed.len() > 8 {
                        let p = live_placed.remove(0);
                        let _ = alloc.release_placed(p.id, case_idx as u64, None);
                        let _ = alloc.release_placed(p.id, case_idx as u64, None);
                    }
                    if live_dma.len() > 8 {
                        let d = live_dma.remove(0);
                        let _ = alloc.free_dma_buffer(d.id, None);
                    }
                    alloc.advance_fence_epoch(case_idx as u64, None);
                    let snap = MemoryBudgetSnapshot {
                        used_bytes: rng.next_u64(),
                        budget_bytes: rng.next_u64(),
                        external_process_bytes: rng.next_u64(),
                        timestamp_ns: (case_idx as u64).saturating_add(1),
                    };
                    let _ = alloc.update_adaptive_budget(&mut vram_ctrl, &snap, None);
                    if case_idx % 12 == 1 {
                        alloc.begin_frame();
                    }
                }
                // 2: async_compute (queue selection + TimelineDependencyTracker)
                2 => {
                    let count = rng.next_usize(8);
                    let families: Vec<QueueFamilyProps> = (0..count)
                        .map(|i| QueueFamilyProps {
                            index: if rng.next_usize(4) == 0 {
                                rng.next_u32()
                            } else {
                                i as u32
                            },
                            queue_flags: rng.next_u32() & 0x0F,
                            queue_count: rng.next_u32() % 5,
                        })
                        .collect();
                    let _ = select_async_compute_queue(&families, rng.next_u32() % 6);

                    let depth = match rng.next_usize(5) {
                        0 => 0,
                        1 => 1,
                        2 => 3,
                        3 => 16,
                        _ => usize::MAX,
                    };
                    if let Ok(mut tr) = TimelineDependencyTracker::new(depth) {
                        let frames = 1 + rng.next_usize(8);
                        for f in 0..frames as u64 {
                            let _ = tr.schedule_frame(f);
                            let _ = tr.schedule_frame(u64::MAX);
                            let _ = tr.mark_completed(rng.next_u64() % (f + 3));
                        }
                        let _ = tr.stats();
                    }
                }
                // 3: root_spill (RootSpillRing construction & staging/wraparound/overflow)
                3 => {
                    let bad_base = match rng.next_usize(5) {
                        0 => 0,
                        1 => 4,
                        2 => u64::MAX - 15,
                        3 => u64::MAX - 128,
                        _ => (rng.next_u64() & !0xF).max(ROOT_SPILL_ALIGN_BYTES),
                    };
                    let bad_cap = match rng.next_usize(5) {
                        0 => 0,
                        1 => 240,
                        2 => 260,
                        3 => MAX_ROOT_SPILL_RING_BYTES + 16,
                        _ => 256 + ((rng.next_u64() % 16) * 16),
                    };
                    let _ = RootSpillRing::new(bad_base, bad_cap);

                    let dword_count = match rng.next_usize(5) {
                        0 => 0,
                        1 => 32,
                        2 => 33,
                        3 => 64,
                        _ => rng.next_usize(300),
                    };
                    let dwords: Vec<u32> = (0..dword_count).map(|_| rng.next_u32()).collect();
                    let _ = ring.allocate_and_stage(&dwords);
                }
                // 4: x11_pointer (32-byte wire packet decoding + typed translation + MouseState)
                4 => {
                    let mut raw = [0u8; 32];
                    for b in &mut raw {
                        *b = rng.next_u8();
                    }
                    if rng.next_usize(2) == 0 {
                        let op = match rng.next_usize(5) {
                            0 => XCB_BUTTON_PRESS,
                            1 => XCB_BUTTON_RELEASE,
                            2 => XCB_MOTION_NOTIFY,
                            3 => XCB_ENTER_NOTIFY,
                            _ => XCB_LEAVE_NOTIFY,
                        };
                        raw[0] = op
                            | if rng.next_usize(2) == 0 {
                                XCB_SEND_EVENT_BIT
                            } else {
                                0
                            };
                    }
                    if let Some(ev) = decode_xcb_pointer_event(&raw) {
                        let _ = translate_xcb_typed_pointer_event(ev, &mut mouse);
                    }
                    let _ = translate_xcb_pointer_event(&raw, &mut mouse);
                    let btn = xcb_button_press_event_t::from_bytes(&raw);
                    let _ = translate_xcb_button_event(&btn, &mut mouse);
                    let mot = xcb_motion_notify_event_t::from_bytes(&raw);
                    let _ = translate_xcb_motion_event(&mot, &mut mouse);
                    let ent = xcb_enter_notify_event_t::from_bytes(&raw);
                    let _ = translate_xcb_crossing_event(&ent, &mut mouse);
                    assert!(mouse.pending().len() <= MAX_PENDING_MOUSE_EVENTS);
                }
                // 5: wsi_presenter MouseState extreme edges & keyboard scan/VK mapping
                _ => {
                    mouse.set_position_px(
                        if rng.next_usize(4) == 0 {
                            i32::MIN
                        } else {
                            rng.next_u32() as i32
                        },
                        if rng.next_usize(4) == 0 {
                            i32::MAX
                        } else {
                            rng.next_u32() as i32
                        },
                    );
                    mouse.sync_buttons(rng.next_u32());
                    mouse.motion_px_with_state(
                        rng.next_u32() as i32,
                        rng.next_u32() as i32,
                        rng.next_u32(),
                    );
                    mouse.button_with_modifiers(
                        0x110 + (rng.next_u32() % 5),
                        rng.next_usize(2) == 0,
                        rng.next_u32(),
                    );
                    mouse.wheel_with_wparam_flags(
                        if rng.next_usize(4) == 0 {
                            i32::MIN
                        } else {
                            rng.next_u32() as i32
                        },
                        rng.next_u32(),
                    );
                    mouse.hwheel_with_wparam_flags(
                        if rng.next_usize(4) == 0 {
                            i32::MAX
                        } else {
                            rng.next_u32() as i32
                        },
                        rng.next_u32(),
                    );
                    if case_idx % 24 == 5 {
                        let _ = mouse.take_pending();
                    }
                    let scan = rng.next_u16();
                    let layout = match rng.next_usize(5) {
                        0 => 0x0409,
                        1 => 0x0407,
                        2 => 0x040C,
                        3 => 0,
                        _ => rng.next_u16(),
                    };
                    let _ = virtual_key_for_scan(scan, layout);
                    let _ = KeyboardProfile::is_printable_scan(scan);
                    let _ = KeyboardProfile::is_printable_vk(rng.next_u16());
                }
            }
        }
    });
}
