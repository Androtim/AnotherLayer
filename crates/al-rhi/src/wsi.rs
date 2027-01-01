//! Cross-platform Vulkan WSI extension negotiation, vendor driver quirk handling,
//! and Wayland/X11/Win32 live resize state bridge (`crates/al-rhi/src/wsi.rs`).
//!
//! Grounded in public Khronos Vulkan WSI specifications (`VK_KHR_surface`,
//! `VK_KHR_win32_surface`, `VK_KHR_wayland_surface`, `VK_KHR_xcb_surface`,
//! `VK_KHR_swapchain`, `VK_EXT_swapchain_colorspace`).

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_surface.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_wayland_surface.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_xcb_surface.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_win32_surface.html

use crate::swapchain::{SwapchainBridge, SwapchainCapabilities, SwapchainConfig, SwapchainState};
use crate::vulkan::{enumerate_vulkan_instance_extensions, VulkanDevice};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;

/// Target window-system integration backend selected for surface creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WsiPlatform {
    WindowsWin32,
    LinuxWayland,
    LinuxXcb,
    Headless,
}

impl WsiPlatform {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WindowsWin32 => "win32",
            Self::LinuxWayland => "wayland",
            Self::LinuxXcb => "xcb",
            Self::Headless => "headless",
        }
    }

    /// Required Vulkan instance surface extension for this window system, if any.
    #[must_use]
    pub const fn surface_extension(self) -> Option<&'static str> {
        match self {
            Self::WindowsWin32 => Some("VK_KHR_win32_surface"),
            Self::LinuxWayland => Some("VK_KHR_wayland_surface"),
            Self::LinuxXcb => Some("VK_KHR_xcb_surface"),
            Self::Headless => None,
        }
    }
}

/// Host desktop session hint used when negotiating Linux Wayland vs. X11/XCB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsiSessionHint {
    WindowsDesktop,
    LinuxWaylandPreferred,
    LinuxXcbPreferred,
    Headless,
}

/// Negotiated Vulkan instance and device WSI extensions for surface presentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsiExtensionSet {
    pub platform: WsiPlatform,
    pub instance_extensions: Vec<&'static str>,
    pub device_extensions: Vec<&'static str>,
    pub swapchain_colorspace_enabled: bool,
    pub hdr_metadata_enabled: bool,
    pub fallback_used: bool,
}

/// Negotiates Vulkan WSI instance and device extensions for Windows (`Win32`),
/// Linux (`Wayland` with automatic `XCB` fallback and vice versa), or headless CI.
#[must_use]
pub fn negotiate_wsi_extensions(
    available_instance_exts: &[String],
    device_supports_swapchain: bool,
    device_supports_hdr_metadata: bool,
    session_hint: WsiSessionHint,
) -> WsiExtensionSet {
    let has_ext = |name: &str| available_instance_exts.iter().any(|e| e == name);
    let has_surface = has_ext("VK_KHR_surface");
    let has_colorspace = has_ext("VK_EXT_swapchain_colorspace");

    let (platform, fallback_used) = if !has_surface || !device_supports_swapchain {
        (WsiPlatform::Headless, false)
    } else {
        match session_hint {
            WsiSessionHint::WindowsDesktop => {
                if has_ext("VK_KHR_win32_surface") {
                    (WsiPlatform::WindowsWin32, false)
                } else {
                    (WsiPlatform::Headless, true)
                }
            }
            WsiSessionHint::LinuxWaylandPreferred => {
                if has_ext("VK_KHR_wayland_surface") {
                    (WsiPlatform::LinuxWayland, false)
                } else if has_ext("VK_KHR_xcb_surface") {
                    (WsiPlatform::LinuxXcb, true)
                } else {
                    (WsiPlatform::Headless, true)
                }
            }
            WsiSessionHint::LinuxXcbPreferred => {
                if has_ext("VK_KHR_xcb_surface") {
                    (WsiPlatform::LinuxXcb, false)
                } else if has_ext("VK_KHR_wayland_surface") {
                    (WsiPlatform::LinuxWayland, true)
                } else {
                    (WsiPlatform::Headless, true)
                }
            }
            WsiSessionHint::Headless => (WsiPlatform::Headless, false),
        }
    };

    let mut instance_extensions = Vec::new();
    let mut device_extensions = Vec::new();
    let mut swapchain_colorspace_enabled = false;
    let mut hdr_metadata_enabled = false;

    if platform != WsiPlatform::Headless {
        instance_extensions.push("VK_KHR_surface");
        if let Some(plat_ext) = platform.surface_extension() {
            instance_extensions.push(plat_ext);
        }
        if has_colorspace {
            instance_extensions.push("VK_EXT_swapchain_colorspace");
            swapchain_colorspace_enabled = true;
        }
        device_extensions.push("VK_KHR_swapchain");
        if device_supports_hdr_metadata {
            device_extensions.push("VK_EXT_hdr_metadata");
            hdr_metadata_enabled = true;
        }
    }

    WsiExtensionSet {
        platform,
        instance_extensions,
        device_extensions,
        swapchain_colorspace_enabled,
        hdr_metadata_enabled,
        fallback_used,
    }
}

/// Returns `true` when `AL_HEADLESS` explicitly requests offscreen headless mode (`1`, `true`, `yes`, `on`).
#[must_use]
pub fn is_headless_env_forced() -> bool {
    std::env::var("AL_HEADLESS").is_ok_and(|raw| {
        let trimmed = raw.trim();
        trimmed == "1"
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
    })
}

#[must_use]
fn detect_host_session_hint_with(
    wayland_display: Option<&str>,
    display: Option<&str>,
    session_type: Option<&str>,
    force_headless: bool,
) -> WsiSessionHint {
    if force_headless {
        return WsiSessionHint::Headless;
    }
    if cfg!(windows) {
        return WsiSessionHint::WindowsDesktop;
    }
    let has_wayland = wayland_display.is_some_and(|v| !v.is_empty());
    let has_x11 = display.is_some_and(|v| !v.is_empty());
    let session = session_type.unwrap_or_default().to_ascii_lowercase();

    if session == "wayland" || has_wayland {
        WsiSessionHint::LinuxWaylandPreferred
    } else if session == "x11" || has_x11 {
        WsiSessionHint::LinuxXcbPreferred
    } else {
        WsiSessionHint::Headless
    }
}

/// Detects the active OS desktop session hint from environment variables (`AL_HEADLESS`,
/// `WAYLAND_DISPLAY`, `DISPLAY`, `XDG_SESSION_TYPE` on Linux, or `WindowsDesktop` on Windows).
#[must_use]
pub fn detect_host_session_hint() -> WsiSessionHint {
    let wayland = std::env::var("WAYLAND_DISPLAY").ok();
    let display = std::env::var("DISPLAY").ok();
    let session_type = std::env::var("XDG_SESSION_TYPE").ok();
    detect_host_session_hint_with(
        wayland.as_deref(),
        display.as_deref(),
        session_type.as_deref(),
        is_headless_env_forced(),
    )
}

/// Vendor / driver classification for alignment and budget-reporting quirks on Linux & Windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VendorDriverKind {
    NvidiaProprietary,
    AmdMesaRadv,
    IntelMesaAnv,
    SoftwareLavapipe,
    Unknown,
}

/// Driver-specific WSI, image-alignment, and `VK_EXT_memory_budget` quirk profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VendorDriverProfile {
    pub kind: VendorDriverKind,
    pub vendor_id: u32,
    /// Minimum safe alignment (`bytes`) enforced for `4 KiB` small-texture sub-allocation.
    pub min_small_texture_alignment_bytes: u64,
    /// Mesa `RADV` / Linux drivers may report transient zero or GTT-inflated budgets under
    /// certain kernel states; guard against zero budgets and sudden non-device-local noise.
    pub guard_transient_zero_budget: bool,
    /// Wayland compositors commonly emit `VK_SUBOPTIMAL_KHR` during fractional-scale or
    /// interactive edge drag; defer recreation until commit boundary unless `OUT_OF_DATE`.
    pub coalesce_wayland_suboptimal: bool,
    /// Whether hardware supports non-linear/DCC modifiers (`RADV` / NVIDIA Linux).
    pub prefers_explicit_image_layout_sync: bool,
}

impl VendorDriverProfile {
    /// Derives a safe vendor driver profile from PCI `vendorID` and Vulkan `deviceName`.
    #[must_use]
    pub fn from_adapter(vendor_id: u32, device_name: &str) -> Self {
        let lower = device_name.to_ascii_lowercase();
        if lower.contains("llvmpipe") || lower.contains("lavapipe") {
            return Self {
                kind: VendorDriverKind::SoftwareLavapipe,
                vendor_id,
                min_small_texture_alignment_bytes: 4096,
                guard_transient_zero_budget: true,
                coalesce_wayland_suboptimal: true,
                prefers_explicit_image_layout_sync: false,
            };
        }
        match vendor_id {
            // NVIDIA
            0x10DE => Self {
                kind: VendorDriverKind::NvidiaProprietary,
                vendor_id,
                min_small_texture_alignment_bytes: 4096,
                guard_transient_zero_budget: true,
                coalesce_wayland_suboptimal: true,
                prefers_explicit_image_layout_sync: true,
            },
            // AMD (Mesa RADV on Linux / AMDVLK / Windows)
            0x1002 => Self {
                kind: VendorDriverKind::AmdMesaRadv,
                vendor_id,
                // RADV may report 4096 B or 65536 B depending on DCC/HTILE metadata;
                // clamp floor to 4096 B and respect runtime vkGetImageMemoryRequirements.
                min_small_texture_alignment_bytes: 4096,
                guard_transient_zero_budget: true,
                coalesce_wayland_suboptimal: true,
                prefers_explicit_image_layout_sync: true,
            },
            // Intel (Mesa ANV)
            0x8086 => Self {
                kind: VendorDriverKind::IntelMesaAnv,
                vendor_id,
                min_small_texture_alignment_bytes: 4096,
                guard_transient_zero_budget: true,
                coalesce_wayland_suboptimal: true,
                prefers_explicit_image_layout_sync: false,
            },
            _ => Self {
                kind: VendorDriverKind::Unknown,
                vendor_id,
                min_small_texture_alignment_bytes: 4096,
                guard_transient_zero_budget: true,
                coalesce_wayland_suboptimal: true,
                prefers_explicit_image_layout_sync: false,
            },
        }
    }

    /// Resolves effective small-texture sub-allocation alignment given a driver-reported
    /// `vkGetImageMemoryRequirements.alignment`.
    #[must_use]
    pub fn effective_small_texture_alignment(&self, reported_alignment: u64) -> u64 {
        let safe_reported = if reported_alignment == 0 {
            self.min_small_texture_alignment_bytes
        } else {
            reported_alignment
        };
        safe_reported.max(self.min_small_texture_alignment_bytes)
    }
}

/// Presentation result codes mapped from Vulkan `vkAcquireNextImageKHR` / `vkQueuePresentKHR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfacePresentStatus {
    Ok,
    Suboptimal,
    OutOfDate,
    SurfaceLost,
}

/// Live resize / surface lifecycle state tracked across Wayland, X11/XCB, and Win32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsiResizeAction {
    NoChange,
    CoalescedPending,
    Recreated,
    MinimizedZeroExtent,
    ReacquireSurfaceRequired,
}

/// Cross-platform window-system surface state machine handling Wayland fractional scale,
/// X11 `ConfigureNotify` resize coalescing, and `0x0` minimize transitions cleanly.
#[derive(Debug, Clone)]
pub struct WsiSurfaceController {
    platform: WsiPlatform,
    profile: VendorDriverProfile,
    committed_width: u32,
    committed_height: u32,
    pending_width: Option<u32>,
    pending_height: Option<u32>,
    scale_milli: u32,
    suboptimal_frames: u32,
    recreate_count: u64,
}

impl WsiSurfaceController {
    /// Creates a `WsiSurfaceController` for the negotiated platform and vendor profile.
    pub fn new(
        platform: WsiPlatform,
        profile: VendorDriverProfile,
        width: u32,
        height: u32,
        scale_milli: u32,
    ) -> Result<Self, AlError> {
        if scale_milli == 0 {
            return Err(AlError::new(
                ErrorKind::InvalidInput,
                "rhi::wsi",
                "scale_milli must be > 0",
            ));
        }
        Ok(Self {
            platform,
            profile,
            committed_width: width,
            committed_height: height,
            pending_width: None,
            pending_height: None,
            scale_milli,
            suboptimal_frames: 0,
            recreate_count: 0,
        })
    }

    #[must_use]
    pub const fn platform(&self) -> WsiPlatform {
        self.platform
    }

    #[must_use]
    pub const fn committed_extent(&self) -> (u32, u32) {
        (self.committed_width, self.committed_height)
    }

    #[must_use]
    pub const fn physical_pixel_extent(&self) -> (u32, u32) {
        if matches!(self.platform, WsiPlatform::LinuxWayland) {
            let pw = ((self.committed_width as u128 * self.scale_milli as u128) + 500) / 1000;
            let ph = ((self.committed_height as u128 * self.scale_milli as u128) + 500) / 1000;
            let pw_clamped = if pw > u32::MAX as u128 {
                u32::MAX
            } else {
                pw as u32
            };
            let ph_clamped = if ph > u32::MAX as u128 {
                u32::MAX
            } else {
                ph as u32
            };
            (pw_clamped, ph_clamped)
        } else {
            (self.committed_width, self.committed_height)
        }
    }

    #[must_use]
    pub const fn recreate_count(&self) -> u64 {
        self.recreate_count
    }

    /// Queues a window-system configure/resize event (Wayland `xdg_surface.configure` or
    /// X11 `ConfigureNotify`), coalescing intermediate drag sizes before frame commit.
    pub fn queue_resize(&mut self, width: u32, height: u32, scale_milli: u32) -> WsiResizeAction {
        let prev_scale = self.scale_milli;
        if scale_milli > 0 {
            self.scale_milli = scale_milli;
        }
        let scale_changed_on_wayland =
            matches!(self.platform, WsiPlatform::LinuxWayland) && self.scale_milli != prev_scale;
        if width == self.committed_width
            && height == self.committed_height
            && !scale_changed_on_wayland
        {
            self.pending_width = None;
            self.pending_height = None;
            return WsiResizeAction::NoChange;
        }
        self.pending_width = Some(width);
        self.pending_height = Some(height);
        WsiResizeAction::CoalescedPending
    }

    /// Commits any pending coalesced resize and handles `VK_SUBOPTIMAL_KHR` /
    /// `VK_ERROR_OUT_OF_DATE_KHR` by driving `SwapchainBridge::resize`.
    pub fn flush_resize_and_present_status<F>(
        &mut self,
        present_status: SurfacePresentStatus,
        bridge: &mut SwapchainBridge,
        wait_fence_fn: F,
        recorder: Option<&FlightRecorder>,
    ) -> Result<WsiResizeAction, AlError>
    where
        F: FnMut(u64) -> Result<u64, AlError>,
    {
        if present_status == SurfacePresentStatus::SurfaceLost {
            if let Some(rec) = recorder {
                rec.emit_event(
                    SubsystemDomain::Rhi,
                    "wsi.surface_lost",
                    None,
                    format!(
                        "{} surface lost; requesting surface reacquisition",
                        self.platform.as_str()
                    ),
                    BTreeMap::new(),
                );
            }
            return Ok(WsiResizeAction::ReacquireSurfaceRequired);
        }

        let has_pending = self.pending_width.is_some() && self.pending_height.is_some();
        let force_recreate = match present_status {
            SurfacePresentStatus::OutOfDate => true,
            SurfacePresentStatus::Suboptimal => {
                self.suboptimal_frames = self.suboptimal_frames.saturating_add(1);
                // Coalesce single-frame Wayland fractional-scale transient suboptimal warnings.
                !(self.platform == WsiPlatform::LinuxWayland
                    && self.profile.coalesce_wayland_suboptimal
                    && self.suboptimal_frames < 2)
            }
            SurfacePresentStatus::Ok | SurfacePresentStatus::SurfaceLost => {
                self.suboptimal_frames = 0;
                false
            }
        };

        if !has_pending && !force_recreate {
            return Ok(WsiResizeAction::NoChange);
        }

        let target_w = self.pending_width.take().unwrap_or(self.committed_width);
        let target_h = self.pending_height.take().unwrap_or(self.committed_height);
        self.committed_width = target_w;
        self.committed_height = target_h;

        let (phys_w, phys_h) = self.physical_pixel_extent();
        bridge.resize(phys_w, phys_h, wait_fence_fn, recorder)?;
        self.suboptimal_frames = 0;

        if bridge.state() == SwapchainState::Minimized {
            return Ok(WsiResizeAction::MinimizedZeroExtent);
        }

        self.recreate_count = self.recreate_count.saturating_add(1);
        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert(
                "platform".to_owned(),
                TelemetryValue::Str(self.platform.as_str().to_owned()),
            );
            fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(phys_w)));
            fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(phys_h)));
            fields.insert(
                "scale_milli".to_owned(),
                TelemetryValue::U64(u64::from(self.scale_milli)),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "wsi.surface_recreate",
                None,
                format!(
                    "WSI {} surface committed {}x{} (scale={:.2}x)",
                    self.platform.as_str(),
                    phys_w,
                    phys_h,
                    f64::from(self.scale_milli) / 1000.0
                ),
                fields,
            );
        }

        Ok(WsiResizeAction::Recreated)
    }
}

/// Probes host WSI availability cleanly across Windows, Linux, and headless CI.
#[must_use]
pub fn probe_host_wsi(vk_dev: Option<&VulkanDevice>) -> WsiExtensionSet {
    let inst_exts = enumerate_vulkan_instance_extensions().unwrap_or_default();
    let (has_swapchain, has_hdr) = match vk_dev {
        Some(dev) => (dev.supports_swapchain(), dev.supports_hdr_metadata()),
        None => (false, false),
    };
    negotiate_wsi_extensions(
        &inst_exts,
        has_swapchain,
        has_hdr,
        detect_host_session_hint(),
    )
}

/// Outcome of one scripted resize sequence run by [`run_resize_smoke`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsiResizeSmokeReport {
    pub platform: WsiPlatform,
    pub scale_milli: u32,
    /// Final physical extent after the last step.
    pub final_physical_extent: (u32, u32),
    pub recreate_count: u64,
    pub swapchain_resizes: u64,
    /// Each check as `(description, passed)`.
    pub checks: Vec<(String, bool)>,
}

impl WsiResizeSmokeReport {
    #[must_use]
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|(_, ok)| *ok)
    }
}

/// Runs the scripted rapid-resize sequence `3840x2160 -> 0x0 -> 1920x1080 -> 2560x1440`
/// (plus a coalesced drag burst and a no-op resize) against a [`WsiSurfaceController`] and
/// [`SwapchainBridge`] state machine. Needs no display server or GPU, so it also runs on
/// headless CI with [`WsiPlatform::Headless`].
pub fn run_resize_smoke(
    platform: WsiPlatform,
    profile: VendorDriverProfile,
    scale_milli: u32,
    recorder: Option<&FlightRecorder>,
) -> Result<WsiResizeSmokeReport, AlError> {
    let mut wsi = WsiSurfaceController::new(platform, profile, 3840, 2160, scale_milli)?;
    let mut bridge = SwapchainBridge::new(
        SwapchainConfig::default(),
        SwapchainCapabilities::default(),
        recorder,
    )?;
    let image_count = bridge.backbuffers().len();
    let mut checks: Vec<(String, bool)> = Vec::new();
    let mut check = |name: &str, ok: bool| checks.push((name.to_owned(), ok));

    // Wayland reports logical sizes; the swapchain is created at physical (scaled) pixels.
    let expected_physical = |w: u32, h: u32| -> (u32, u32) {
        if platform == WsiPlatform::LinuxWayland {
            let scale = |v: u32| {
                (((u128::from(v) * u128::from(scale_milli)) + 500) / 1000).min(u128::from(u32::MAX))
                    as u32
            };
            (scale(w), scale(h))
        } else {
            (w, h)
        }
    };

    check(
        "same-size resize is a no-op",
        wsi.queue_resize(3840, 2160, scale_milli) == WsiResizeAction::NoChange,
    );

    // A burst of drag events coalesces into one swapchain recreate at the final size.
    for (w, h) in [(3000, 1700), (2000, 1200)] {
        let _ = wsi.queue_resize(w, h, scale_milli);
    }
    let burst =
        wsi.flush_resize_and_present_status(SurfacePresentStatus::Ok, &mut bridge, Ok, recorder)?;
    check(
        "drag burst coalesces to one recreate",
        burst == WsiResizeAction::Recreated,
    );
    check(
        "drag burst commits the final extent",
        bridge.dimensions() == expected_physical(2000, 1200) && wsi.recreate_count() == 1,
    );

    // 3840x2160 -> 0x0 -> 1920x1080 -> 2560x1440
    let _ = wsi.queue_resize(3840, 2160, scale_milli);
    let _ =
        wsi.flush_resize_and_present_status(SurfacePresentStatus::Ok, &mut bridge, Ok, recorder)?;
    check(
        "back at 3840x2160",
        bridge.dimensions() == expected_physical(3840, 2160),
    );

    let _ = wsi.queue_resize(0, 0, scale_milli);
    let minimized =
        wsi.flush_resize_and_present_status(SurfacePresentStatus::Ok, &mut bridge, Ok, recorder)?;
    check(
        "0x0 parks the swapchain as minimized",
        minimized == WsiResizeAction::MinimizedZeroExtent
            && bridge.state() == SwapchainState::Minimized
            && bridge.backbuffers().is_empty(),
    );

    for (w, h) in [(1920, 1080), (2560, 1440)] {
        let _ = wsi.queue_resize(w, h, scale_milli);
        let action = wsi.flush_resize_and_present_status(
            SurfacePresentStatus::Ok,
            &mut bridge,
            Ok,
            recorder,
        )?;
        check(
            &format!("resize to {w}x{h} recreates the swapchain"),
            action == WsiResizeAction::Recreated
                && bridge.state() == SwapchainState::Active
                && bridge.dimensions() == expected_physical(w, h)
                && bridge.backbuffers().len() == image_count,
        );
    }

    let final_physical_extent = wsi.physical_pixel_extent();
    let recreate_count = wsi.recreate_count();
    bridge.destroy(Ok)?;
    check(
        "destroy releases every backbuffer",
        bridge.state() == SwapchainState::Destroyed && bridge.backbuffers().is_empty(),
    );

    Ok(WsiResizeSmokeReport {
        platform,
        scale_milli,
        final_physical_extent,
        recreate_count,
        swapchain_resizes: bridge.resize_count(),
        checks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exts(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn negotiates_win32_wayland_and_xcb_with_fallback() {
        let win = negotiate_wsi_extensions(
            &exts(&[
                "VK_KHR_surface",
                "VK_KHR_win32_surface",
                "VK_EXT_swapchain_colorspace",
            ]),
            true,
            true,
            WsiSessionHint::WindowsDesktop,
        );
        assert_eq!(win.platform, WsiPlatform::WindowsWin32);
        assert!(!win.fallback_used);
        assert!(win.instance_extensions.contains(&"VK_KHR_win32_surface"));
        assert!(win.swapchain_colorspace_enabled);
        assert!(win.hdr_metadata_enabled);

        let wayland = negotiate_wsi_extensions(
            &exts(&[
                "VK_KHR_surface",
                "VK_KHR_wayland_surface",
                "VK_KHR_xcb_surface",
            ]),
            true,
            false,
            WsiSessionHint::LinuxWaylandPreferred,
        );
        assert_eq!(wayland.platform, WsiPlatform::LinuxWayland);
        assert!(!wayland.fallback_used);
        assert!(wayland
            .instance_extensions
            .contains(&"VK_KHR_wayland_surface"));

        // Missing Wayland extension falls back cleanly to X11/XCB
        let fallback_xcb = negotiate_wsi_extensions(
            &exts(&["VK_KHR_surface", "VK_KHR_xcb_surface"]),
            true,
            false,
            WsiSessionHint::LinuxWaylandPreferred,
        );
        assert_eq!(fallback_xcb.platform, WsiPlatform::LinuxXcb);
        assert!(fallback_xcb.fallback_used);
        assert!(fallback_xcb
            .instance_extensions
            .contains(&"VK_KHR_xcb_surface"));

        // Headless CI falls back safely without errors
        let headless = negotiate_wsi_extensions(&[], false, false, WsiSessionHint::Headless);
        assert_eq!(headless.platform, WsiPlatform::Headless);
        assert!(headless.instance_extensions.is_empty());
    }

    #[test]
    fn vendor_driver_profile_handles_radv_and_nvidia_alignment_quirks() {
        let radv =
            VendorDriverProfile::from_adapter(0x1002, "AMD Radeon RX 7900 XTX (RADV NAVI31)");
        assert_eq!(radv.kind, VendorDriverKind::AmdMesaRadv);
        assert_eq!(radv.effective_small_texture_alignment(1024), 4096);
        assert_eq!(radv.effective_small_texture_alignment(65_536), 65_536);

        let nv = VendorDriverProfile::from_adapter(0x10DE, "NVIDIA GeForce RTX 4060 Ti");
        assert_eq!(nv.kind, VendorDriverKind::NvidiaProprietary);
        assert_eq!(nv.effective_small_texture_alignment(0), 4096);
    }

    #[test]
    fn wayland_and_xcb_live_resize_coalesces_and_survives_zero_minimize() {
        let profile =
            VendorDriverProfile::from_adapter(0x1002, "AMD Radeon RX 7900 XTX (RADV NAVI31)");
        let mut wsi =
            WsiSurfaceController::new(WsiPlatform::LinuxWayland, profile, 1920, 1080, 1250)
                .expect("wsi init");

        let mut bridge = SwapchainBridge::new(
            SwapchainConfig {
                width: 2400,
                height: 1350,
                ..SwapchainConfig::default()
            },
            SwapchainCapabilities::default(),
            None,
        )
        .unwrap();

        // Single transient Suboptimal on Wayland is coalesced cleanly without churning swapchain
        let first_sub = wsi
            .flush_resize_and_present_status(
                SurfacePresentStatus::Suboptimal,
                &mut bridge,
                Ok,
                None,
            )
            .unwrap();
        assert_eq!(first_sub, WsiResizeAction::NoChange);

        // Multiple drag events coalesce to the final extent before flush
        assert_eq!(
            wsi.queue_resize(1600, 900, 1250),
            WsiResizeAction::CoalescedPending
        );
        assert_eq!(
            wsi.queue_resize(2560, 1440, 1500),
            WsiResizeAction::CoalescedPending
        );
        let recreated = wsi
            .flush_resize_and_present_status(SurfacePresentStatus::Ok, &mut bridge, Ok, None)
            .unwrap();
        assert_eq!(recreated, WsiResizeAction::Recreated);
        assert_eq!(wsi.physical_pixel_extent(), (3840, 2160));
        assert_eq!(bridge.dimensions(), (3840, 2160));

        // Minimize 0x0 parks safely without error, then restores on OutOfDate
        wsi.queue_resize(0, 0, 1500);
        let min = wsi
            .flush_resize_and_present_status(SurfacePresentStatus::Ok, &mut bridge, Ok, None)
            .unwrap();
        assert_eq!(min, WsiResizeAction::MinimizedZeroExtent);
        assert_eq!(bridge.state(), SwapchainState::Minimized);

        wsi.queue_resize(2560, 1440, 1500);
        let restored = wsi
            .flush_resize_and_present_status(SurfacePresentStatus::OutOfDate, &mut bridge, Ok, None)
            .unwrap();
        assert_eq!(restored, WsiResizeAction::Recreated);
        assert_eq!(bridge.state(), SwapchainState::Active);
    }

    #[test]
    fn host_wsi_probe_is_headless_ci_safe() {
        let _gpu_guard = crate::gpu_test_lock();
        let _ = probe_host_wsi(None);
    }

    #[test]
    fn resize_smoke_passes_on_every_platform_and_fractional_scale() {
        let profile = VendorDriverProfile::from_adapter(0x1002, "AMD Radeon (RADV)");
        for platform in [
            WsiPlatform::LinuxWayland,
            WsiPlatform::LinuxXcb,
            WsiPlatform::WindowsWin32,
            WsiPlatform::Headless,
        ] {
            for scale in [1000, 1250, 1500] {
                let report = run_resize_smoke(platform, profile, scale, None).expect("smoke");
                assert!(
                    report.passed(),
                    "{platform:?} @{scale}: {:?}",
                    report.checks
                );
            }
        }
        let wayland = run_resize_smoke(WsiPlatform::LinuxWayland, profile, 1500, None).unwrap();
        assert_eq!(wayland.final_physical_extent, (3840, 2160));
    }

    #[test]
    fn no_display_server_negotiates_headless() {
        let set = negotiate_wsi_extensions(&[], false, false, WsiSessionHint::Headless);
        assert_eq!(set.platform, WsiPlatform::Headless);
        assert!(set.instance_extensions.is_empty());
    }

    #[test]
    fn al_headless_forces_headless_session_hint() {
        assert_eq!(
            detect_host_session_hint_with(Some("wayland-0"), Some(":0"), Some("wayland"), true),
            WsiSessionHint::Headless
        );
        if !cfg!(windows) {
            assert_eq!(
                detect_host_session_hint_with(Some("wayland-0"), Some(":0"), None, false),
                WsiSessionHint::LinuxWaylandPreferred
            );
            assert_eq!(
                detect_host_session_hint_with(None, Some(":0"), None, false),
                WsiSessionHint::LinuxXcbPreferred
            );
            assert_eq!(
                detect_host_session_hint_with(None, None, None, false),
                WsiSessionHint::Headless
            );
        }
    }
}
