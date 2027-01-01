//! Entry #889 (M13/M15): Deep hardening regression tests and 2x 1,000-case
//! deterministic fuzz harnesses running on a tight 1 MiB thread stack for
//! `al-rhi` pure-CPU WSI, Swapchain, Pointer, Keyboard, Root-Spill, and
//! Streaming Budget state machines (zero GPU / Vulkan ICD required).

use al_rhi::root_spill::RootSpillRing;
use al_rhi::swapchain::{
    HdrMetadata, PresentMode, SwapchainBridge, SwapchainCapabilities, SwapchainConfig,
    VkXYColorEXT, MAX_SWAPCHAIN_IMAGE_COUNT,
};
use al_rhi::vulkan_streaming::compute_adaptive_reuse_cap_bytes;
use al_rhi::wsi::{
    negotiate_wsi_extensions, SurfacePresentStatus, VendorDriverProfile, WsiPlatform,
    WsiResizeAction, WsiSessionHint, WsiSurfaceController,
};
use al_rhi::wsi_presenter::{virtual_key_for_scan, MouseState, MAX_PENDING_MOUSE_EVENTS};
use al_rhi::x11_pointer::{
    decode_xcb_pointer_event, translate_xcb_pointer_event, translate_xcb_typed_pointer_event,
};
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};

const STACK_SIZE_1_MIB: usize = 1024 * 1024;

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

    fn next_f32(&mut self) -> f32 {
        match self.next_u64() % 12 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -1.0,
            5 => 1.0,
            6 => 50_000.0,
            _ => ((self.next_u64() & 0xFFFF) as f32) / 100.0 - 50.0,
        }
    }
}

#[test]
fn regression_wsi_wayland_physical_extent_clamps_without_u64_overflow_or_zero_wrap() {
    let profile = VendorDriverProfile::from_adapter(0x10DE, "NVIDIA GeForce");
    let mut wsi = WsiSurfaceController::new(
        WsiPlatform::LinuxWayland,
        profile,
        u32::MAX,
        u32::MAX,
        u32::MAX,
    )
    .expect("valid WSI controller");
    assert_eq!(wsi.physical_pixel_extent(), (u32::MAX, u32::MAX));

    // Values that previously overflowed u32 and wrapped to 0 (e.g. 0x4000_0000 * 4000 / 1000 = 2^32).
    let mut wrap_wsi = WsiSurfaceController::new(
        WsiPlatform::LinuxWayland,
        profile,
        0x4000_0000,
        0x4000_0000,
        4000,
    )
    .expect("valid WSI controller");
    let (pw, ph) = wrap_wsi.physical_pixel_extent();
    assert_eq!((pw, ph), (u32::MAX, u32::MAX));

    // Scale-only change on Wayland with same logical extent must coalesce a pending resize.
    let mut scale_wsi =
        WsiSurfaceController::new(WsiPlatform::LinuxWayland, profile, 1920, 1080, 1000)
            .expect("valid WSI controller");
    assert_eq!(
        scale_wsi.queue_resize(1920, 1080, 1500),
        WsiResizeAction::CoalescedPending
    );
    let _ = wsi.queue_resize(1920, 1080, 1000);
    let _ = wrap_wsi.queue_resize(1920, 1080, 1000);
}

#[test]
fn regression_swapchain_bridge_rejects_image_count_oom_bomb() {
    let caps = SwapchainCapabilities::default();
    for bad_count in [0u32, 1, MAX_SWAPCHAIN_IMAGE_COUNT + 1, 100_000, u32::MAX] {
        let cfg = SwapchainConfig {
            width: 1280,
            height: 720,
            image_count: bad_count,
            ..SwapchainConfig::default()
        };
        assert!(
            SwapchainBridge::new(cfg, caps.clone(), None).is_err(),
            "image_count={bad_count} must be rejected"
        );
    }

    let ok_cfg = SwapchainConfig {
        width: 1280,
        height: 720,
        image_count: MAX_SWAPCHAIN_IMAGE_COUNT,
        ..SwapchainConfig::default()
    };
    let sc = SwapchainBridge::new(ok_cfg, caps, None).expect("max image count succeeds");
    assert_eq!(sc.live_handle_count(), MAX_SWAPCHAIN_IMAGE_COUNT as usize);
}

#[test]
fn regression_streaming_adaptive_reuse_cap_survives_nan_actuators() {
    let base_cap = 32 * 1024 * 1024u64;
    let healthy_budget = MemoryBudgetSnapshot {
        budget_bytes: 8 * 1024 * 1024 * 1024,
        used_bytes: 2 * 1024 * 1024 * 1024,
        external_process_bytes: 0,
        timestamp_ns: 1,
    };

    let nan_actuators = BudgetActuators {
        pressure_level: PressureLevel::Nominal,
        smoothed_utilization: f32::NAN,
        throttle_factor: f32::NAN,
        transient_aliasing_bias: 0.0,
        idle_pool_retire_aggressiveness: 0.0,
        reported_budget_clamp_ratio: f32::NAN,
    };
    let cap = compute_adaptive_reuse_cap_bytes(base_cap, &nan_actuators, &healthy_budget)
        .expect("valid budget returns Some");
    assert_eq!(
        cap, base_cap,
        "NaN actuators must not collapse the reuse pool to 0"
    );

    let zero_budget = MemoryBudgetSnapshot {
        budget_bytes: 0,
        used_bytes: 0,
        external_process_bytes: 0,
        timestamp_ns: 2,
    };
    assert_eq!(
        compute_adaptive_reuse_cap_bytes(base_cap, &nan_actuators, &zero_budget),
        None
    );
}

#[test]
fn regression_mouse_state_pending_queue_stays_bounded_under_flood() {
    let mut mouse = MouseState::default();
    for i in 0..20_000i32 {
        mouse.motion_px(i, -i);
        if i % 7 == 0 {
            mouse.wheel(120);
        }
        if i % 11 == 0 {
            mouse.button(0x110, (i & 1) == 0);
        }
    }
    assert!(
        mouse.pending().len() <= MAX_PENDING_MOUSE_EVENTS,
        "pending queue grew to {} > {}",
        mouse.pending().len(),
        MAX_PENDING_MOUSE_EVENTS
    );
    let drained = mouse.take_pending();
    assert!(!drained.is_empty());
    assert!(mouse.pending().is_empty());
}

#[test]
fn fuzz_1000_wsi_swapchain_and_streaming_budget_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("entry889-rhi-wsi-streaming-fuzz".to_owned())
        .stack_size(STACK_SIZE_1_MIB)
        .spawn(|| {
            let mut rng = SplitMix64::new(0x8890_0003_ABCD_1234);
            let profile = VendorDriverProfile::from_adapter(0x1002, "AMD Radeon (RADV)");
            let mut wsi =
                WsiSurfaceController::new(WsiPlatform::LinuxWayland, profile, 1280, 720, 1000)
                    .expect("wsi init");
            let mut bridge = SwapchainBridge::new(
                SwapchainConfig {
                    width: 1280,
                    height: 720,
                    image_count: 3,
                    ..SwapchainConfig::default()
                },
                SwapchainCapabilities::default(),
                None,
            )
            .expect("swapchain init");
            let mut ring = RootSpillRing::new(0x0000_0010_0000_0000, 4096).expect("ring init");
            let mut dwords = Vec::with_capacity(128);

            for i in 0..1_000u64 {
                let w = match rng.next_u64() % 6 {
                    0 => 0,
                    1 => u32::MAX,
                    2 => 0x4000_0000,
                    _ => (rng.next_u64() as u32) % 8192,
                };
                let h = match rng.next_u64() % 6 {
                    0 => 0,
                    1 => u32::MAX,
                    _ => (rng.next_u64() as u32) % 8192,
                };
                let scale = match rng.next_u64() % 5 {
                    0 => 0,
                    1 => u32::MAX,
                    2 => 4000,
                    _ => ((rng.next_u64() as u32) % 3000).max(500),
                };
                let _ = wsi.queue_resize(w, h, scale);
                let status = match rng.next_u64() % 4 {
                    0 => SurfacePresentStatus::Ok,
                    1 => SurfacePresentStatus::Suboptimal,
                    2 => SurfacePresentStatus::OutOfDate,
                    _ => SurfacePresentStatus::SurfaceLost,
                };
                let _ = wsi.flush_resize_and_present_status(status, &mut bridge, Ok, None);
                let _ = bridge.acquire_next_image(i);

                // HDR metadata sanitization & validation.
                let meta = HdrMetadata {
                    display_primary_red: VkXYColorEXT {
                        x: rng.next_f32(),
                        y: rng.next_f32(),
                    },
                    display_primary_green: VkXYColorEXT {
                        x: rng.next_f32(),
                        y: rng.next_f32(),
                    },
                    display_primary_blue: VkXYColorEXT {
                        x: rng.next_f32(),
                        y: rng.next_f32(),
                    },
                    white_point: VkXYColorEXT {
                        x: rng.next_f32(),
                        y: rng.next_f32(),
                    },
                    max_luminance: rng.next_f32(),
                    min_luminance: rng.next_f32(),
                    max_content_light_level: rng.next_f32(),
                    max_frame_average_light_level: rng.next_f32(),
                };
                let sanitized = meta.sanitize();
                assert!(sanitized.validate().is_ok());

                // Streaming adaptive reuse cap with adversarial budgets & NaN/Inf actuators.
                let base_cap = (rng.next_u64() % (64 * 1024 * 1024)).max(4096);
                let budget = MemoryBudgetSnapshot {
                    budget_bytes: rng.next_u64(),
                    used_bytes: rng.next_u64(),
                    external_process_bytes: rng.next_u64(),
                    timestamp_ns: i,
                };
                let actuators = BudgetActuators {
                    pressure_level: PressureLevel::Nominal,
                    smoothed_utilization: rng.next_f32(),
                    throttle_factor: rng.next_f32(),
                    transient_aliasing_bias: rng.next_f32(),
                    idle_pool_retire_aggressiveness: rng.next_f32(),
                    reported_budget_clamp_ratio: rng.next_f32(),
                };
                if let Some(cap) = compute_adaptive_reuse_cap_bytes(base_cap, &actuators, &budget) {
                    assert!(cap <= base_cap);
                }

                // WSI extension negotiation & SwapchainConfig fuzzing.
                let hint = match rng.next_u64() % 4 {
                    0 => WsiSessionHint::WindowsDesktop,
                    1 => WsiSessionHint::LinuxWaylandPreferred,
                    2 => WsiSessionHint::LinuxXcbPreferred,
                    _ => WsiSessionHint::Headless,
                };
                let _ = negotiate_wsi_extensions(&[], (i & 1) == 0, (i & 2) == 0, hint);

                let bad_cfg = SwapchainConfig {
                    width: w,
                    height: h,
                    image_count: rng.next_u64() as u32,
                    preferred_present_mode: PresentMode::ImmediateAllowTearing,
                    hdr_max_luminance_nits: rng.next_f32(),
                    ..SwapchainConfig::default()
                };
                let _ = SwapchainBridge::new(bad_cfg, SwapchainCapabilities::default(), None);

                // RootSpillRing fuzzing.
                let dw_len = (rng.next_u64() as usize) % 128;
                dwords.resize(dw_len, i as u32);
                let alloc = ring.allocate_and_stage(&dwords).expect("spill stage");
                if alloc.is_spilled {
                    assert_eq!(alloc.spill_bda_addr % 16, 0);
                }
            }
        })
        .expect("spawn 1 MiB stack thread");

    handle
        .join()
        .expect("1 MiB stack wsi/streaming fuzzer panicked");
}

#[test]
fn fuzz_1000_x11_pointer_mouse_state_and_keyboard_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("entry889-rhi-pointer-kbd-fuzz".to_owned())
        .stack_size(STACK_SIZE_1_MIB)
        .spawn(|| {
            let mut rng = SplitMix64::new(0x8890_0004_5151_9999);
            let mut mouse = MouseState::default();
            let mut raw = [0u8; 32];

            for i in 0..1_000usize {
                for b in &mut raw {
                    *b = (rng.next_u64() & 0xFF) as u8;
                }
                if i % 2 == 0 {
                    // Bias opcode into XCB pointer range 4..=8 (with optional SendEvent bit 0x80).
                    raw[0] = (4 + (rng.next_u64() % 5) as u8) | (((rng.next_u64() & 1) as u8) << 7);
                }
                let _ = translate_xcb_pointer_event(&raw, &mut mouse);
                if let Some(ev) = decode_xcb_pointer_event(&raw) {
                    let _ = translate_xcb_typed_pointer_event(ev, &mut mouse);
                }

                // Direct MouseState extreme coordinate / scroll / button inputs.
                let x = rng.next_u64() as i32;
                let y = rng.next_u64() as i32;
                mouse.motion_px_with_state(x, y, rng.next_u64() as u32);
                let (px, py) = mouse.position();
                assert!((i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&px));
                assert!((i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&py));

                mouse.wheel_with_wparam_flags(rng.next_u64() as i32, rng.next_u64() as u32);
                mouse.hwheel_with_wparam_flags(rng.next_u64() as i32, rng.next_u64() as u32);
                mouse.button_with_modifiers(
                    0x110 + (rng.next_u64() % 5) as u32,
                    (rng.next_u64() & 1) == 0,
                    rng.next_u64() as u32,
                );
                assert!(mouse.pending().len() <= MAX_PENDING_MOUSE_EVENTS);

                // Keyboard scan-code -> VK lookup across arbitrary scan codes and layouts.
                let scan = rng.next_u64() as u16;
                let layout = match rng.next_u64() % 4 {
                    0 => 0x0409,
                    1 => 0x0407,
                    2 => 0x040C,
                    _ => rng.next_u64() as u16,
                };
                let _ = virtual_key_for_scan(scan, layout);
            }
        })
        .expect("spawn 1 MiB stack thread");

    handle
        .join()
        .expect("1 MiB stack pointer/keyboard fuzzer panicked");
}
