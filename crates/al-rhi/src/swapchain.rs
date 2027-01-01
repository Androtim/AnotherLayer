//! HDR10 / scRGB / SDR and VRR swapchain bridge (`crates/al-rhi/src/swapchain.rs`).
//!
//! Grounded in public Khronos Vulkan (`VK_KHR_swapchain`, `VK_EXT_swapchain_colorspace`,
//! `VK_EXT_hdr_metadata`) and Microsoft DXGI (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`,
//! `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`, `DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709`) specs.

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_swapchain.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_swapchain_colorspace.html
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/variable-refresh-rate-displays

use crate::d3d12::{probe_dxgi_display_capabilities, DxgiDisplayProbe};
use crate::vulkan::{enumerate_vulkan_instance_extensions, VulkanDevice};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;

/// Vulkan & DXGI swapchain surface format + color-space pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwapchainColorFormat {
    /// Standard 8-bit sRGB (`R8G8B8A8_UNORM` + `SRGB_NONLINEAR`).
    SdrSrgb,
    /// HDR10 10-bit PQ (`A2B10G10R10_UNORM` / `R10G10B10A2_UNORM` + BT.2020 ST.2084).
    Hdr10St2084,
    /// scRGB extended linear 16-bit floating point (`R16G16B16A16_SFLOAT` + extended linear sRGB).
    ScRgbLinearFp16,
}

impl SwapchainColorFormat {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SdrSrgb => "SDR_R8G8B8A8_UNORM_SRGB",
            Self::Hdr10St2084 => "HDR10_A2B10G10R10_UNORM_ST2084",
            Self::ScRgbLinearFp16 => "SCRGB_R16G16B16A16_SFLOAT_LINEAR",
        }
    }

    #[must_use]
    pub const fn is_hdr(self) -> bool {
        !matches!(self, Self::SdrSrgb)
    }

    #[must_use]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::SdrSrgb | Self::Hdr10St2084 => 4,
            Self::ScRgbLinearFp16 => 8,
        }
    }

    /// Corresponding `VkFormat` constant.
    #[must_use]
    pub const fn vk_format(self) -> u32 {
        match self {
            Self::SdrSrgb => 37,         // VK_FORMAT_R8G8B8A8_UNORM
            Self::Hdr10St2084 => 64,     // VK_FORMAT_A2B10G10R10_UNORM_PACK32
            Self::ScRgbLinearFp16 => 97, // VK_FORMAT_R16G16B16A16_SFLOAT
        }
    }

    /// Corresponding `VkColorSpaceKHR` constant.
    #[must_use]
    pub const fn vk_color_space(self) -> u32 {
        match self {
            Self::SdrSrgb => 0,                     // VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
            Self::Hdr10St2084 => 1_000_104_008,     // VK_COLOR_SPACE_HDR10_ST2084_EXT
            Self::ScRgbLinearFp16 => 1_000_104_002, // VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT
        }
    }

    /// Corresponding `DXGI_FORMAT` constant.
    #[must_use]
    pub const fn dxgi_format(self) -> u32 {
        match self {
            Self::SdrSrgb => 28,         // DXGI_FORMAT_R8G8B8A8_UNORM
            Self::Hdr10St2084 => 24,     // DXGI_FORMAT_R10G10B10A2_UNORM
            Self::ScRgbLinearFp16 => 10, // DXGI_FORMAT_R16G16B16A16_FLOAT
        }
    }

    /// Corresponding `DXGI_COLOR_SPACE_TYPE` constant.
    #[must_use]
    pub const fn dxgi_color_space(self) -> u32 {
        match self {
            Self::SdrSrgb => 0,          // DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
            Self::Hdr10St2084 => 12,     // DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
            Self::ScRgbLinearFp16 => 10, // DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
        }
    }
}

/// Swapchain presentation & VRR sync mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentMode {
    /// Strict VSync (`VK_PRESENT_MODE_FIFO_KHR` / DXGI `SyncInterval = 1`).
    Fifo,
    /// Low-latency triple-buffered VSync (`VK_PRESENT_MODE_MAILBOX_KHR`).
    Mailbox,
    /// Variable Refresh Rate / tearing-capable (`VK_PRESENT_MODE_IMMEDIATE_KHR` + `DXGI_PRESENT_ALLOW_TEARING`).
    ImmediateAllowTearing,
}

impl PresentMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fifo => "Fifo",
            Self::Mailbox => "Mailbox",
            Self::ImmediateAllowTearing => "ImmediateAllowTearing",
        }
    }

    #[must_use]
    pub const fn supports_vrr(self) -> bool {
        matches!(self, Self::ImmediateAllowTearing)
    }

    /// Corresponding `VkPresentModeKHR` constant.
    #[must_use]
    pub const fn vk_present_mode(self) -> u32 {
        match self {
            Self::ImmediateAllowTearing => 0, // VK_PRESENT_MODE_IMMEDIATE_KHR
            Self::Mailbox => 1,               // VK_PRESENT_MODE_MAILBOX_KHR
            Self::Fifo => 2,                  // VK_PRESENT_MODE_FIFO_KHR
        }
    }

    /// Corresponding DXGI `(sync_interval, present_flags)` tuple (`DXGI_PRESENT_ALLOW_TEARING = 0x200`).
    #[must_use]
    pub const fn dxgi_present_params(self) -> (u32, u32) {
        match self {
            Self::Fifo => (1, 0),
            Self::Mailbox => (1, 0),
            Self::ImmediateAllowTearing => (0, 0x0000_0200),
        }
    }
}

/// Display & WSI capabilities used to negotiate HDR10/scRGB/SDR and VRR modes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwapchainCapabilities {
    pub supported_formats: Vec<SwapchainColorFormat>,
    pub supported_present_modes: Vec<PresentMode>,
    pub dxgi_allow_tearing: bool,
    pub vk_khr_surface: bool,
    pub vk_khr_swapchain: bool,
    pub vk_ext_swapchain_colorspace: bool,
    pub vk_ext_hdr_metadata: bool,
}

impl Default for SwapchainCapabilities {
    fn default() -> Self {
        Self {
            supported_formats: vec![SwapchainColorFormat::SdrSrgb],
            supported_present_modes: vec![PresentMode::Fifo],
            dxgi_allow_tearing: false,
            vk_khr_surface: false,
            vk_khr_swapchain: false,
            vk_ext_swapchain_colorspace: false,
            vk_ext_hdr_metadata: false,
        }
    }
}

impl SwapchainCapabilities {
    /// Selects the requested color format when supported, gracefully falling back to
    /// an alternate HDR mode or `SdrSrgb`.
    #[must_use]
    pub fn select_color_format(&self, preferred: SwapchainColorFormat) -> SwapchainColorFormat {
        let can_hdr = self.vk_ext_swapchain_colorspace || !self.vk_khr_swapchain;
        let is_usable = |fmt: SwapchainColorFormat| -> bool {
            self.supported_formats.contains(&fmt) && (!fmt.is_hdr() || can_hdr)
        };

        if is_usable(preferred) {
            return preferred;
        }
        match preferred {
            SwapchainColorFormat::Hdr10St2084 => {
                if is_usable(SwapchainColorFormat::ScRgbLinearFp16) {
                    return SwapchainColorFormat::ScRgbLinearFp16;
                }
            }
            SwapchainColorFormat::ScRgbLinearFp16 => {
                if is_usable(SwapchainColorFormat::Hdr10St2084) {
                    return SwapchainColorFormat::Hdr10St2084;
                }
            }
            SwapchainColorFormat::SdrSrgb => {}
        }
        SwapchainColorFormat::SdrSrgb
    }

    /// Selects the requested present mode when supported, falling back cleanly
    /// (`ImmediateAllowTearing -> Mailbox -> Fifo`).
    #[must_use]
    pub fn select_present_mode(&self, preferred: PresentMode) -> PresentMode {
        let allow_tearing_ok = self.dxgi_allow_tearing || !cfg!(windows);
        let is_usable = |mode: PresentMode| -> bool {
            self.supported_present_modes.contains(&mode)
                && (!matches!(mode, PresentMode::ImmediateAllowTearing) || allow_tearing_ok)
        };

        if is_usable(preferred) {
            return preferred;
        }
        if matches!(preferred, PresentMode::ImmediateAllowTearing)
            && is_usable(PresentMode::Mailbox)
        {
            return PresentMode::Mailbox;
        }
        PresentMode::Fifo
    }
}

/// Combined live Windows DXGI + Vulkan swapchain/color-space/VRR probe report.
#[derive(Debug, Clone, PartialEq)]
pub struct DisplayProbeReport {
    pub dxgi_probe: Option<DxgiDisplayProbe>,
    pub vk_khr_surface: bool,
    pub vk_khr_swapchain: bool,
    pub vk_ext_swapchain_colorspace: bool,
    pub vk_ext_hdr_metadata: bool,
    pub capabilities: SwapchainCapabilities,
}

/// Probes live Windows DXGI tearing/HDR capabilities (`IDXGIFactory5` / `IDXGIOutput6`)
/// and Vulkan WSI extensions (`VK_KHR_surface`, `VK_KHR_swapchain`, `VK_EXT_swapchain_colorspace`).
/// Gracefully handles headless CI environments with no ICD or display outputs.
#[must_use]
pub fn probe_display_capabilities(vk_dev: Option<&VulkanDevice>) -> DisplayProbeReport {
    let dxgi_probe = probe_dxgi_display_capabilities().ok();

    let inst_exts = enumerate_vulkan_instance_extensions().unwrap_or_default();
    let has_inst_ext = |name: &str| inst_exts.iter().any(|e| e == name);
    let vk_khr_surface = has_inst_ext("VK_KHR_surface");
    let vk_ext_swapchain_colorspace = has_inst_ext("VK_EXT_swapchain_colorspace");

    let (vk_khr_swapchain, vk_ext_hdr_metadata) = match vk_dev {
        Some(dev) => (dev.supports_swapchain(), dev.supports_hdr_metadata()),
        None => (false, false),
    };

    let dxgi_allow_tearing = dxgi_probe
        .as_ref()
        .is_some_and(|p| p.allow_tearing_supported);
    let hdr_active = dxgi_probe.as_ref().is_some_and(|p| p.hdr_output_active);

    let mut supported_formats = vec![SwapchainColorFormat::SdrSrgb];
    if vk_ext_swapchain_colorspace || hdr_active {
        supported_formats.push(SwapchainColorFormat::Hdr10St2084);
        supported_formats.push(SwapchainColorFormat::ScRgbLinearFp16);
    }

    let mut supported_present_modes = vec![PresentMode::Fifo, PresentMode::Mailbox];
    if dxgi_allow_tearing || !cfg!(windows) {
        supported_present_modes.push(PresentMode::ImmediateAllowTearing);
    }

    let capabilities = SwapchainCapabilities {
        supported_formats,
        supported_present_modes,
        dxgi_allow_tearing,
        vk_khr_surface,
        vk_khr_swapchain,
        vk_ext_swapchain_colorspace,
        vk_ext_hdr_metadata,
    };

    DisplayProbeReport {
        dxgi_probe,
        vk_khr_surface,
        vk_khr_swapchain,
        vk_ext_swapchain_colorspace,
        vk_ext_hdr_metadata,
        capabilities,
    }
}

/// Maximum ST.2084 HDR10 luminance supported by SMPTE ST 2084 / `VK_EXT_hdr_metadata` (nits).
pub const HDR10_MAX_LUMINANCE_NITS: f32 = 10_000.0;
/// Maximum backbuffer count allowed for `SwapchainBridge` (matches DXGI `DXGI_MAX_SWAP_CHAIN_BUFFERS`).
pub const MAX_SWAPCHAIN_IMAGE_COUNT: u32 = 16;
/// Fallback peak HDR luminance used when a caller supplies NaN, Inf, or non-positive values.
pub const DEFAULT_HDR10_MAX_LUMINANCE_NITS: f32 = 1_000.0;
/// Standard SDR reference luminance in nits.
pub const DEFAULT_SDR_MAX_LUMINANCE_NITS: f32 = 80.0;
/// `VK_STRUCTURE_TYPE_HDR_METADATA_EXT` (1000105000).
pub const VK_STRUCTURE_TYPE_HDR_METADATA_EXT: u32 = 1_000_105_000;

/// CIE 1931 xy chromaticity coordinate matching Khronos `VkXYColorEXT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VkXYColorEXT {
    pub x: f32,
    pub y: f32,
}

/// Vulkan `VK_EXT_hdr_metadata` payload matching Khronos `VkHdrMetadataEXT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VkHdrMetadataEXT {
    pub s_type: u32,
    pub p_next: *const core::ffi::c_void,
    pub display_primary_red: VkXYColorEXT,
    pub display_primary_green: VkXYColorEXT,
    pub display_primary_blue: VkXYColorEXT,
    pub white_point: VkXYColorEXT,
    pub max_luminance: f32,
    pub min_luminance: f32,
    pub max_content_light_level: f32,
    pub max_frame_average_light_level: f32,
}

/// Sanitizes an HDR `(max_luminance_nits, min_luminance_nits)` pair against NaN, Inf,
/// negative luminance, values exceeding ST.2084 (10,000 nits), and inverted `min > max`.
#[must_use]
pub fn sanitize_hdr_luminance_nits(max_nits: f32, min_nits: f32) -> (f32, f32) {
    let max_clean = if max_nits.is_finite() && max_nits >= 0.0 {
        max_nits.min(HDR10_MAX_LUMINANCE_NITS)
    } else {
        DEFAULT_HDR10_MAX_LUMINANCE_NITS
    };
    let min_clean = if min_nits.is_finite() && min_nits >= 0.0 {
        min_nits.min(max_clean)
    } else {
        0.0
    };
    (max_clean, min_clean)
}

/// Safe, validated HDR static mastering display and content light-level metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrMetadata {
    pub display_primary_red: VkXYColorEXT,
    pub display_primary_green: VkXYColorEXT,
    pub display_primary_blue: VkXYColorEXT,
    pub white_point: VkXYColorEXT,
    pub max_luminance: f32,
    pub min_luminance: f32,
    pub max_content_light_level: f32,
    pub max_frame_average_light_level: f32,
}

impl HdrMetadata {
    /// Standard BT.2020 / D65 mastering metadata for HDR10 ST.2084 output.
    #[must_use]
    pub fn hdr10_bt2020_default(max_luminance_nits: f32) -> Self {
        let (max_lum, _) = sanitize_hdr_luminance_nits(max_luminance_nits, 0.0);
        let eff_max = if max_lum > 0.0 {
            max_lum
        } else {
            DEFAULT_HDR10_MAX_LUMINANCE_NITS
        };
        Self {
            display_primary_red: VkXYColorEXT { x: 0.708, y: 0.292 },
            display_primary_green: VkXYColorEXT { x: 0.170, y: 0.797 },
            display_primary_blue: VkXYColorEXT { x: 0.131, y: 0.046 },
            white_point: VkXYColorEXT {
                x: 0.3127,
                y: 0.3290,
            },
            max_luminance: eff_max,
            min_luminance: 0.001,
            max_content_light_level: eff_max,
            max_frame_average_light_level: eff_max * 0.4,
        }
    }

    /// Standard BT.709 / sRGB mastering metadata for SDR output.
    #[must_use]
    pub const fn sdr_bt709_default() -> Self {
        Self {
            display_primary_red: VkXYColorEXT { x: 0.640, y: 0.330 },
            display_primary_green: VkXYColorEXT { x: 0.300, y: 0.600 },
            display_primary_blue: VkXYColorEXT { x: 0.150, y: 0.060 },
            white_point: VkXYColorEXT {
                x: 0.3127,
                y: 0.3290,
            },
            max_luminance: DEFAULT_SDR_MAX_LUMINANCE_NITS,
            min_luminance: 0.0,
            max_content_light_level: DEFAULT_SDR_MAX_LUMINANCE_NITS,
            max_frame_average_light_level: DEFAULT_SDR_MAX_LUMINANCE_NITS,
        }
    }

    /// Returns a sanitized copy with NaN, Inf, negative, out-of-gamut chromaticity,
    /// inverted min/max luminance, and Fall > CLL anomalies clamped cleanly to valid ranges.
    #[must_use]
    pub fn sanitize(self) -> Self {
        let fallback = Self::hdr10_bt2020_default(DEFAULT_HDR10_MAX_LUMINANCE_NITS);
        let clean_xy = |c: VkXYColorEXT, fb: VkXYColorEXT| VkXYColorEXT {
            x: if c.x.is_finite() && (0.0..=1.0).contains(&c.x) {
                c.x
            } else {
                fb.x
            },
            y: if c.y.is_finite() && (0.0..=1.0).contains(&c.y) {
                c.y
            } else {
                fb.y
            },
        };
        let (max_luminance, min_luminance) =
            sanitize_hdr_luminance_nits(self.max_luminance, self.min_luminance);
        let max_content_light_level =
            if self.max_content_light_level.is_finite() && self.max_content_light_level >= 0.0 {
                self.max_content_light_level.min(max_luminance)
            } else {
                max_luminance
            };
        let max_frame_average_light_level = if self.max_frame_average_light_level.is_finite()
            && self.max_frame_average_light_level >= 0.0
        {
            self.max_frame_average_light_level
                .min(max_content_light_level)
        } else {
            0.0
        };
        Self {
            display_primary_red: clean_xy(self.display_primary_red, fallback.display_primary_red),
            display_primary_green: clean_xy(
                self.display_primary_green,
                fallback.display_primary_green,
            ),
            display_primary_blue: clean_xy(
                self.display_primary_blue,
                fallback.display_primary_blue,
            ),
            white_point: clean_xy(self.white_point, fallback.white_point),
            max_luminance,
            min_luminance,
            max_content_light_level,
            max_frame_average_light_level,
        }
    }

    /// Rejects non-finite, negative, out-of-range, or inverted `VK_EXT_hdr_metadata` fields.
    pub fn validate(self) -> Result<Self, AlError> {
        let check_xy = |name: &str, c: VkXYColorEXT| -> Result<(), AlError> {
            if !c.x.is_finite()
                || !c.y.is_finite()
                || !(0.0..=1.0).contains(&c.x)
                || !(0.0..=1.0).contains(&c.y)
            {
                return Err(AlError::invalid_input(
                    "rhi::swapchain",
                    format!("invalid {name} chromaticity ({}, {})", c.x, c.y),
                ));
            }
            Ok(())
        };
        check_xy("display_primary_red", self.display_primary_red)?;
        check_xy("display_primary_green", self.display_primary_green)?;
        check_xy("display_primary_blue", self.display_primary_blue)?;
        check_xy("white_point", self.white_point)?;
        if !self.max_luminance.is_finite()
            || self.max_luminance < 0.0
            || self.max_luminance > HDR10_MAX_LUMINANCE_NITS
        {
            return Err(AlError::invalid_input(
                "rhi::swapchain",
                format!("invalid max_luminance: {}", self.max_luminance),
            ));
        }
        if !self.min_luminance.is_finite() || self.min_luminance < 0.0 {
            return Err(AlError::invalid_input(
                "rhi::swapchain",
                format!("invalid min_luminance: {}", self.min_luminance),
            ));
        }
        if self.min_luminance > self.max_luminance {
            return Err(AlError::invalid_input(
                "rhi::swapchain",
                format!(
                    "inverted luminance range: min={} > max={}",
                    self.min_luminance, self.max_luminance
                ),
            ));
        }
        if !self.max_content_light_level.is_finite()
            || self.max_content_light_level < 0.0
            || self.max_content_light_level > self.max_luminance
        {
            return Err(AlError::invalid_input(
                "rhi::swapchain",
                format!(
                    "invalid max_content_light_level: {} (max={})",
                    self.max_content_light_level, self.max_luminance
                ),
            ));
        }
        if !self.max_frame_average_light_level.is_finite()
            || self.max_frame_average_light_level < 0.0
            || self.max_frame_average_light_level > self.max_content_light_level
        {
            return Err(AlError::invalid_input(
                "rhi::swapchain",
                format!(
                    "invalid max_frame_average_light_level: {} (cll={})",
                    self.max_frame_average_light_level, self.max_content_light_level
                ),
            ));
        }
        Ok(self)
    }

    /// Converts this metadata into a sanitized `VkHdrMetadataEXT` ready for `vkSetHdrMetadataEXT`.
    #[must_use]
    pub fn to_vk_hdr_metadata_ext(self) -> VkHdrMetadataEXT {
        let s = self.sanitize();
        VkHdrMetadataEXT {
            s_type: VK_STRUCTURE_TYPE_HDR_METADATA_EXT,
            p_next: core::ptr::null(),
            display_primary_red: s.display_primary_red,
            display_primary_green: s.display_primary_green,
            display_primary_blue: s.display_primary_blue,
            white_point: s.white_point,
            max_luminance: s.max_luminance,
            min_luminance: s.min_luminance,
            max_content_light_level: s.max_content_light_level,
            max_frame_average_light_level: s.max_frame_average_light_level,
        }
    }
}

/// Swapchain configuration parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwapchainConfig {
    pub width: u32,
    pub height: u32,
    pub image_count: u32,
    pub preferred_format: SwapchainColorFormat,
    pub preferred_present_mode: PresentMode,
    pub hdr_max_luminance_nits: f32,
}

impl Default for SwapchainConfig {
    fn default() -> Self {
        Self {
            width: 3840,
            height: 2160,
            image_count: 3,
            preferred_format: SwapchainColorFormat::Hdr10St2084,
            preferred_present_mode: PresentMode::ImmediateAllowTearing,
            hdr_max_luminance_nits: 1000.0,
        }
    }
}

/// Lifecycle state of the swapchain bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapchainState {
    Active,
    Minimized,
    NeedsRecreate,
    Destroyed,
}

/// Backbuffer image + RTV/ImageView descriptor owned by `SwapchainBridge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapchainBackbufferView {
    pub index: u32,
    pub handle_id: u64,
    pub generation: u64,
    pub format: SwapchainColorFormat,
    pub width: u32,
    pub height: u32,
    pub in_flight_fence: u64,
}

/// Cross-platform HDR10/VRR swapchain bridge & clean resize state machine.
///
/// Enforces:
/// 1. Drain all in-flight frame fences before tearing down backbuffers.
/// 2. Drop all active backbuffer views (`live_handle_count == 0`).
/// 3. Recreate cleanly (or park in `SwapchainState::Minimized` on `0x0`).
/// 4. Record every resize in `FlightRecorder::record_swapchain_resize`.
#[derive(Debug)]
pub struct SwapchainBridge {
    config: SwapchainConfig,
    capabilities: SwapchainCapabilities,
    active_format: SwapchainColorFormat,
    active_present_mode: PresentMode,
    state: SwapchainState,
    generation: u64,
    next_handle_id: u64,
    backbuffers: Vec<SwapchainBackbufferView>,
    live_handle_count: usize,
    last_submitted_fence: u64,
    completed_fence: u64,
    resize_count: u64,
}

impl SwapchainBridge {
    /// Creates a swapchain bridge negotiated against `capabilities`.
    pub fn new(
        config: SwapchainConfig,
        capabilities: SwapchainCapabilities,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, AlError> {
        if !(2..=MAX_SWAPCHAIN_IMAGE_COUNT).contains(&config.image_count) {
            return Err(AlError::invalid_input(
                "rhi::swapchain",
                format!(
                    "swapchain image_count must be in 2..={MAX_SWAPCHAIN_IMAGE_COUNT}, got {}",
                    config.image_count
                ),
            ));
        }

        let active_format = capabilities.select_color_format(config.preferred_format);
        let active_present_mode = capabilities.select_present_mode(config.preferred_present_mode);
        let mut sanitized_config = config;
        sanitized_config.hdr_max_luminance_nits = if active_format.is_hdr()
            && (!config.hdr_max_luminance_nits.is_finite() || config.hdr_max_luminance_nits <= 0.0)
        {
            DEFAULT_HDR10_MAX_LUMINANCE_NITS
        } else if !active_format.is_hdr()
            && (!config.hdr_max_luminance_nits.is_finite() || config.hdr_max_luminance_nits < 0.0)
        {
            0.0
        } else {
            config.hdr_max_luminance_nits.min(HDR10_MAX_LUMINANCE_NITS)
        };

        let mut bridge = Self {
            config: sanitized_config,
            capabilities,
            active_format,
            active_present_mode,
            state: SwapchainState::Active,
            generation: 1,
            next_handle_id: 1,
            backbuffers: Vec::new(),
            live_handle_count: 0,
            last_submitted_fence: 0,
            completed_fence: 0,
            resize_count: 0,
        };

        if config.width == 0 || config.height == 0 {
            bridge.state = SwapchainState::Minimized;
        } else {
            bridge.allocate_backbuffers(config.width, config.height);
        }

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert(
                "format".to_owned(),
                TelemetryValue::Str(active_format.as_str().to_owned()),
            );
            fields.insert(
                "present_mode".to_owned(),
                TelemetryValue::Str(active_present_mode.as_str().to_owned()),
            );
            fields.insert(
                "width".to_owned(),
                TelemetryValue::U64(u64::from(config.width)),
            );
            fields.insert(
                "height".to_owned(),
                TelemetryValue::U64(u64::from(config.height)),
            );
            fields.insert(
                "image_count".to_owned(),
                TelemetryValue::U64(u64::from(config.image_count)),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.swapchain_init",
                None,
                format!(
                    "Swapchain initialized {}x{} ({}, {}, {} buffers)",
                    config.width,
                    config.height,
                    active_format.as_str(),
                    active_present_mode.as_str(),
                    config.image_count
                ),
                fields,
            );
        }

        Ok(bridge)
    }

    fn allocate_backbuffers(&mut self, width: u32, height: u32) {
        debug_assert!(self.live_handle_count == 0);
        debug_assert!(self.backbuffers.is_empty());
        for idx in 0..self.config.image_count {
            let handle_id = self.next_handle_id;
            self.next_handle_id = self.next_handle_id.saturating_add(1);
            self.backbuffers.push(SwapchainBackbufferView {
                index: idx,
                handle_id,
                generation: self.generation,
                format: self.active_format,
                width,
                height,
                in_flight_fence: 0,
            });
        }
        self.live_handle_count = self.backbuffers.len();
    }

    fn drop_backbuffers(&mut self) {
        let count = self.backbuffers.len();
        self.backbuffers.clear();
        self.live_handle_count = self.live_handle_count.saturating_sub(count);
    }

    #[must_use]
    pub const fn state(&self) -> SwapchainState {
        self.state
    }

    #[must_use]
    pub const fn active_format(&self) -> SwapchainColorFormat {
        self.active_format
    }

    #[must_use]
    pub const fn active_present_mode(&self) -> PresentMode {
        self.active_present_mode
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn live_handle_count(&self) -> usize {
        self.live_handle_count
    }

    #[must_use]
    pub const fn resize_count(&self) -> u64 {
        self.resize_count
    }

    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    #[must_use]
    pub const fn hdr_max_luminance_nits(&self) -> f32 {
        self.config.hdr_max_luminance_nits
    }

    #[must_use]
    pub fn sanitized_hdr_metadata(&self) -> HdrMetadata {
        if self.active_format.is_hdr() {
            HdrMetadata::hdr10_bt2020_default(self.config.hdr_max_luminance_nits).sanitize()
        } else {
            HdrMetadata::sdr_bt709_default().sanitize()
        }
    }

    #[must_use]
    pub fn backbuffers(&self) -> &[SwapchainBackbufferView] {
        &self.backbuffers
    }

    /// Marks the next backbuffer slot as acquired (`Ok(None)` cleanly when minimized `0x0`).
    pub fn acquire_next_image(&self, frame_index: u64) -> Result<Option<u32>, AlError> {
        match self.state {
            SwapchainState::Minimized => Ok(None),
            SwapchainState::NeedsRecreate => Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::swapchain",
                "swapchain requires resize/recreate before acquire",
            )),
            SwapchainState::Destroyed => Err(AlError::invalid_input(
                "rhi::swapchain",
                "cannot acquire from destroyed swapchain",
            )),
            SwapchainState::Active => {
                if self.backbuffers.is_empty() {
                    return Ok(None);
                }
                let idx = (frame_index % (self.backbuffers.len() as u64)) as u32;
                Ok(Some(idx))
            }
        }
    }

    /// Records a queued frame presentation on `image_index` with `fence_value`.
    pub fn present(&mut self, image_index: u32, fence_value: u64) -> Result<(), AlError> {
        if self.state != SwapchainState::Active {
            return Err(AlError::invalid_input(
                "rhi::swapchain",
                format!("cannot present while swapchain state is {:?}", self.state),
            ));
        }
        let slot = self
            .backbuffers
            .get_mut(image_index as usize)
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::swapchain",
                    format!("invalid swapchain image index {image_index}"),
                )
            })?;
        slot.in_flight_fence = fence_value;
        self.last_submitted_fence = self.last_submitted_fence.max(fence_value);
        Ok(())
    }

    /// Transitions an active swapchain to `NeedsRecreate` after `VK_ERROR_OUT_OF_DATE_KHR`
    /// so subsequent acquire/present calls force a fence-drained `resize()` before resuming.
    pub fn mark_needs_recreate(&mut self) {
        if self.state == SwapchainState::Active {
            self.state = SwapchainState::NeedsRecreate;
        }
    }

    /// Executes the deterministic resize state machine:
    /// `drain in-flight fences -> drop backbuffer views -> recreate (or park Minimized on 0x0)`.
    pub fn resize<F>(
        &mut self,
        new_width: u32,
        new_height: u32,
        mut drain_fences: F,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(), AlError>
    where
        F: FnMut(u64) -> Result<u64, AlError>,
    {
        if self.state == SwapchainState::Destroyed {
            return Err(AlError::invalid_input(
                "rhi::swapchain",
                "cannot resize destroyed swapchain",
            ));
        }

        // Step 1: Drain all in-flight frame fences before releasing any swapchain views.
        let drained = drain_fences(self.last_submitted_fence)?;
        if drained < self.last_submitted_fence {
            self.state = SwapchainState::NeedsRecreate;
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::swapchain",
                format!(
                    "in-flight fence drain incomplete: drained={drained} < submitted={}",
                    self.last_submitted_fence
                ),
            ));
        }
        self.completed_fence = self.completed_fence.max(drained);

        // Step 2: Drop all active backbuffer views cleanly (zero leaked handles).
        self.drop_backbuffers();
        debug_assert_eq!(self.live_handle_count, 0);

        self.config.width = new_width;
        self.config.height = new_height;
        self.generation = self.generation.saturating_add(1);
        self.resize_count = self.resize_count.saturating_add(1);

        // Step 3: Handle 0x0 minimized windows cleanly or recreate backbuffers.
        if new_width == 0 || new_height == 0 {
            self.state = SwapchainState::Minimized;
        } else {
            self.active_format = self
                .capabilities
                .select_color_format(self.config.preferred_format);
            self.active_present_mode = self
                .capabilities
                .select_present_mode(self.config.preferred_present_mode);
            self.allocate_backbuffers(new_width, new_height);
            self.state = SwapchainState::Active;
        }

        if let Some(rec) = recorder {
            rec.record_swapchain_resize(new_width, new_height);
        }

        Ok(())
    }

    /// Drains fences and releases all backbuffer views cleanly.
    pub fn destroy<F>(&mut self, mut drain_fences: F) -> Result<(), AlError>
    where
        F: FnMut(u64) -> Result<u64, AlError>,
    {
        if self.state == SwapchainState::Destroyed {
            return Ok(());
        }
        let drained = drain_fences(self.last_submitted_fence)?;
        self.completed_fence = self.completed_fence.max(drained);
        self.drop_backbuffers();
        self.state = SwapchainState::Destroyed;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "swapchain-unit",
            "AnotherLayer",
            "local",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn hdr10_and_scrgb_selection_and_sdr_fallback() {
        let full_hdr_caps = SwapchainCapabilities {
            supported_formats: vec![
                SwapchainColorFormat::SdrSrgb,
                SwapchainColorFormat::Hdr10St2084,
                SwapchainColorFormat::ScRgbLinearFp16,
            ],
            supported_present_modes: vec![
                PresentMode::Fifo,
                PresentMode::Mailbox,
                PresentMode::ImmediateAllowTearing,
            ],
            dxgi_allow_tearing: true,
            vk_khr_surface: true,
            vk_khr_swapchain: true,
            vk_ext_swapchain_colorspace: true,
            vk_ext_hdr_metadata: true,
        };
        assert_eq!(
            full_hdr_caps.select_color_format(SwapchainColorFormat::Hdr10St2084),
            SwapchainColorFormat::Hdr10St2084
        );
        assert_eq!(
            full_hdr_caps.select_color_format(SwapchainColorFormat::ScRgbLinearFp16),
            SwapchainColorFormat::ScRgbLinearFp16
        );

        // Missing VK_EXT_swapchain_colorspace on Vulkan falls back to SDR sRGB.
        let no_colorspace = SwapchainCapabilities {
            vk_ext_swapchain_colorspace: false,
            ..full_hdr_caps
        };
        assert_eq!(
            no_colorspace.select_color_format(SwapchainColorFormat::Hdr10St2084),
            SwapchainColorFormat::SdrSrgb
        );

        // HDR10 missing but scRGB available falls back to scRGB before SDR.
        let scrgb_only = SwapchainCapabilities {
            supported_formats: vec![
                SwapchainColorFormat::SdrSrgb,
                SwapchainColorFormat::ScRgbLinearFp16,
            ],
            vk_ext_swapchain_colorspace: true,
            ..Default::default()
        };
        assert_eq!(
            scrgb_only.select_color_format(SwapchainColorFormat::Hdr10St2084),
            SwapchainColorFormat::ScRgbLinearFp16
        );
    }

    #[test]
    fn vrr_selection_and_mailbox_or_fifo_fallback() {
        let vrr_caps = SwapchainCapabilities {
            supported_present_modes: vec![
                PresentMode::Fifo,
                PresentMode::Mailbox,
                PresentMode::ImmediateAllowTearing,
            ],
            dxgi_allow_tearing: true,
            ..Default::default()
        };
        assert_eq!(
            vrr_caps.select_present_mode(PresentMode::ImmediateAllowTearing),
            PresentMode::ImmediateAllowTearing
        );
        assert_eq!(
            PresentMode::ImmediateAllowTearing.dxgi_present_params(),
            (0, 0x200)
        );

        // When tearing is unsupported on Windows, fall back to Mailbox then Fifo.
        let no_vrr_caps = SwapchainCapabilities {
            supported_present_modes: vec![PresentMode::Fifo, PresentMode::Mailbox],
            dxgi_allow_tearing: false,
            ..Default::default()
        };
        assert_eq!(
            no_vrr_caps.select_present_mode(PresentMode::ImmediateAllowTearing),
            PresentMode::Mailbox
        );

        let fifo_only = SwapchainCapabilities::default();
        assert_eq!(
            fifo_only.select_present_mode(PresentMode::ImmediateAllowTearing),
            PresentMode::Fifo
        );
    }

    #[test]
    fn resize_state_machine_drains_fences_drops_views_and_handles_minimized_0x0() {
        let rec = test_recorder();
        let caps = SwapchainCapabilities {
            supported_formats: vec![
                SwapchainColorFormat::SdrSrgb,
                SwapchainColorFormat::Hdr10St2084,
            ],
            supported_present_modes: vec![
                PresentMode::Fifo,
                PresentMode::Mailbox,
                PresentMode::ImmediateAllowTearing,
            ],
            dxgi_allow_tearing: true,
            vk_khr_surface: true,
            vk_khr_swapchain: true,
            vk_ext_swapchain_colorspace: true,
            vk_ext_hdr_metadata: true,
        };
        let mut sc = SwapchainBridge::new(
            SwapchainConfig {
                width: 1920,
                height: 1080,
                image_count: 3,
                preferred_format: SwapchainColorFormat::Hdr10St2084,
                preferred_present_mode: PresentMode::ImmediateAllowTearing,
                hdr_max_luminance_nits: 1000.0,
            },
            caps,
            Some(&rec),
        )
        .unwrap();

        assert_eq!(sc.live_handle_count(), 3);
        let idx = sc.acquire_next_image(0).unwrap().unwrap();
        sc.present(idx, 17).unwrap();

        // Minimize to 0x0: drains fence 17, drops all 3 views, parks in Minimized.
        let mut seen_drain = 0u64;
        sc.resize(
            0,
            0,
            |target| {
                seen_drain = target;
                Ok(target)
            },
            Some(&rec),
        )
        .unwrap();
        assert_eq!(seen_drain, 17);
        assert_eq!(sc.state(), SwapchainState::Minimized);
        assert_eq!(sc.live_handle_count(), 0);
        assert_eq!(sc.acquire_next_image(1).unwrap(), None);

        // Restore to 4K 3840x2160: recreates 3 fresh views at generation 3.
        sc.resize(3840, 2160, Ok, Some(&rec)).unwrap();
        assert_eq!(sc.state(), SwapchainState::Active);
        assert_eq!(sc.dimensions(), (3840, 2160));
        assert_eq!(sc.live_handle_count(), 3);
        assert_eq!(sc.generation(), 3);
        assert_eq!(sc.resize_count(), 2);
        assert!(sc
            .backbuffers()
            .iter()
            .all(|b| b.generation == 3 && b.width == 3840));

        sc.destroy(Ok).unwrap();
        assert_eq!(sc.state(), SwapchainState::Destroyed);
        assert_eq!(sc.live_handle_count(), 0);

        let snap = rec.snapshot(16);
        assert_eq!(snap.rows_lost, 0);
        assert_eq!(snap.rhi.swapchain_resizes, 2);
    }

    #[test]
    fn live_display_probe_never_panics_on_headless_or_desktop() {
        let _gpu_guard = crate::gpu_test_lock();
        let report = probe_display_capabilities(None);
        assert!(report
            .capabilities
            .supported_formats
            .contains(&SwapchainColorFormat::SdrSrgb));
        assert!(report
            .capabilities
            .supported_present_modes
            .contains(&PresentMode::Fifo));
    }

    #[test]
    fn entry311_rapid_resize_and_out_of_date_recovery() {
        let rec = test_recorder();
        let caps = SwapchainCapabilities {
            supported_formats: vec![SwapchainColorFormat::SdrSrgb],
            supported_present_modes: vec![PresentMode::Fifo, PresentMode::Mailbox],
            dxgi_allow_tearing: false,
            vk_khr_surface: true,
            vk_khr_swapchain: true,
            vk_ext_swapchain_colorspace: false,
            vk_ext_hdr_metadata: false,
        };
        let mut sc = SwapchainBridge::new(
            SwapchainConfig {
                width: 640,
                height: 480,
                image_count: 3,
                preferred_format: SwapchainColorFormat::SdrSrgb,
                preferred_present_mode: PresentMode::Mailbox,
                hdr_max_luminance_nits: 0.0,
            },
            caps,
            Some(&rec),
        )
        .unwrap();

        let sequence = [
            (800, 600),
            (1280, 720),
            (0, 0),
            (0, 0),
            (1, 1),
            (1920, 1080),
            (320, 240),
            (0, 0),
            (1024, 768),
        ];
        let mut fence = 1u64;
        for &(w, h) in &sequence {
            if sc.state() == SwapchainState::Active {
                let idx = sc.acquire_next_image(fence).unwrap().unwrap();
                sc.present(idx, fence).unwrap();
                // Simulate OUT_OF_DATE transition before recreating.
                sc.mark_needs_recreate();
                assert_eq!(sc.state(), SwapchainState::NeedsRecreate);
                assert!(sc.acquire_next_image(fence + 1).is_err());
                assert!(sc.present(idx, fence + 1).is_err());
            } else {
                assert_eq!(sc.acquire_next_image(fence).unwrap(), None);
                sc.mark_needs_recreate();
                assert_eq!(sc.state(), SwapchainState::Minimized);
            }
            let expected_drain = if sc.state() == SwapchainState::Minimized {
                fence.saturating_sub(1)
            } else {
                fence
            };
            sc.resize(
                w,
                h,
                |target| {
                    assert!(target >= expected_drain);
                    Ok(target)
                },
                Some(&rec),
            )
            .unwrap();
            if w == 0 || h == 0 {
                assert_eq!(sc.state(), SwapchainState::Minimized);
                assert_eq!(sc.live_handle_count(), 0);
            } else {
                assert_eq!(sc.state(), SwapchainState::Active);
                assert_eq!(sc.dimensions(), (w, h));
                assert_eq!(sc.live_handle_count(), 3);
                fence += 1;
            }
        }
        // Incomplete fence drain transitions cleanly to NeedsRecreate without leaking views.
        let idx = sc.acquire_next_image(fence).unwrap().unwrap();
        sc.present(idx, fence + 5).unwrap();
        assert!(sc.resize(512, 512, |target| Ok(target - 1), None).is_err());
        assert_eq!(sc.state(), SwapchainState::NeedsRecreate);
        assert_eq!(sc.live_handle_count(), 3);
        sc.resize(512, 512, Ok, Some(&rec)).unwrap();
        assert_eq!(sc.state(), SwapchainState::Active);
        assert_eq!(sc.dimensions(), (512, 512));
        assert_eq!(sc.live_handle_count(), 3);
        sc.destroy(Ok).unwrap();
        assert_eq!(sc.live_handle_count(), 0);
    }

    #[test]
    fn hdr_metadata_sanitizes_and_rejects_invalid_luminance_and_chromaticity() {
        // Valid BT.2020 HDR10 default passes strict validation.
        let valid = HdrMetadata::hdr10_bt2020_default(1000.0)
            .validate()
            .expect("valid HDR10 metadata");
        let vk = valid.to_vk_hdr_metadata_ext();
        assert_eq!(vk.s_type, VK_STRUCTURE_TYPE_HDR_METADATA_EXT);
        assert!(vk.p_next.is_null());
        assert!((vk.max_luminance - 1000.0).abs() < 1e-3);

        // NaN, Inf, negative luminance, inverted min/max, and out-of-range primaries are rejected.
        let nan_meta = HdrMetadata {
            max_luminance: f32::NAN,
            ..valid
        };
        assert!(nan_meta.validate().is_err());
        let san_nan = nan_meta.sanitize();
        assert_eq!(san_nan.max_luminance, DEFAULT_HDR10_MAX_LUMINANCE_NITS);
        assert!(san_nan.validate().is_ok());

        let inf_meta = HdrMetadata {
            max_luminance: f32::INFINITY,
            min_luminance: f32::NEG_INFINITY,
            max_content_light_level: f32::INFINITY,
            max_frame_average_light_level: f32::NAN,
            display_primary_red: VkXYColorEXT {
                x: 2.5,
                y: f32::NAN,
            },
            ..valid
        };
        assert!(inf_meta.validate().is_err());
        let san_inf = inf_meta.sanitize();
        assert_eq!(san_inf.max_luminance, DEFAULT_HDR10_MAX_LUMINANCE_NITS);
        assert_eq!(san_inf.min_luminance, 0.0);
        assert!(san_inf.validate().is_ok());

        let inverted = HdrMetadata {
            max_luminance: 400.0,
            min_luminance: 900.0,
            max_content_light_level: 1200.0,
            max_frame_average_light_level: 1500.0,
            ..valid
        };
        assert!(inverted.validate().is_err());
        let san_inv = inverted.sanitize();
        assert_eq!(san_inv.max_luminance, 400.0);
        assert_eq!(san_inv.min_luminance, 400.0);
        assert_eq!(san_inv.max_content_light_level, 400.0);
        assert_eq!(san_inv.max_frame_average_light_level, 400.0);
        assert!(san_inv.validate().is_ok());

        // Over-range luminance (> 10,000 nits ST.2084 ceiling) is clamped.
        let (max_clamped, min_clamped) = sanitize_hdr_luminance_nits(50_000.0, -5.0);
        assert_eq!(max_clamped, HDR10_MAX_LUMINANCE_NITS);
        assert_eq!(min_clamped, 0.0);

        // SwapchainBridge sanitizes NaN / negative HDR luminance on construction.
        let hdr_caps = SwapchainCapabilities {
            supported_formats: vec![
                SwapchainColorFormat::SdrSrgb,
                SwapchainColorFormat::Hdr10St2084,
            ],
            supported_present_modes: vec![PresentMode::Fifo],
            dxgi_allow_tearing: false,
            vk_khr_surface: true,
            vk_khr_swapchain: true,
            vk_ext_swapchain_colorspace: true,
            vk_ext_hdr_metadata: true,
        };
        let sc = SwapchainBridge::new(
            SwapchainConfig {
                width: 1920,
                height: 1080,
                image_count: 3,
                preferred_format: SwapchainColorFormat::Hdr10St2084,
                preferred_present_mode: PresentMode::Fifo,
                hdr_max_luminance_nits: f32::NAN,
            },
            hdr_caps,
            None,
        )
        .unwrap();
        assert_eq!(
            sc.hdr_max_luminance_nits(),
            DEFAULT_HDR10_MAX_LUMINANCE_NITS
        );
        assert!(sc.sanitized_hdr_metadata().validate().is_ok());

        // Empty supported_formats falls back cleanly to SDR sRGB.
        let empty_caps = SwapchainCapabilities {
            supported_formats: Vec::new(),
            vk_khr_swapchain: true,
            vk_ext_swapchain_colorspace: true,
            ..Default::default()
        };
        assert_eq!(
            empty_caps.select_color_format(SwapchainColorFormat::Hdr10St2084),
            SwapchainColorFormat::SdrSrgb
        );
    }
}
