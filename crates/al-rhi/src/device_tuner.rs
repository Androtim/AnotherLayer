//! Signal-Driven Multi-Vendor GPU Capability Profile & Adaptive Pipeline Tuner (`Stage 9 / M8`).
//!
//! Derives runtime pipeline configuration (`AdaptivePipelinePlan`) strictly from live Vulkan
//! physical-device limits, subgroup capabilities, queue topology, `VK_KHR_ray_query` support,
//! `VK_EXT_memory_budget` headroom, and `vkGetImageMemoryRequirements` small-texture alignment —
//! with **zero** hardcoded GPU model or vendor-ID `if/else` tables.

use crate::async_compute::AsyncComputeTopology;
use crate::vulkan::{VulkanAdapterInfo, VulkanDevice};
use crate::vulkan_streaming::probe_vendor_image_alignment;
use crate::{GraphicsDevice, MemoryBudgetSnapshot};
use al_core::{AlError, FlightRecorder, SubsystemDomain, TelemetryValue};
use al_shader::WaveTarget;
use std::collections::BTreeMap;

const MIB: u64 = 1024 * 1024;
const RELAXED_HEADROOM_RATIO: f64 = 0.12;
const LOW_RING_HEADROOM_RATIO: f64 = 0.10;

/// Pure-signal inputs describing a physical GPU's measured Vulkan capabilities and live VRAM state.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceCapabilitySignals {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub is_discrete: bool,
    pub api_version: (u16, u16, u16),
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub subgroup_size_control: bool,
    pub min_uniform_buffer_offset_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub max_push_constants_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub async_compute_topology: AsyncComputeTopology,
    pub has_async_transfer_queue: bool,
    pub ray_query_supported: bool,
    pub acceleration_structure_supported: bool,
    pub buffer_device_address_supported: bool,
    pub draw_indirect_count: bool,
    pub memory_budget_supported: bool,
    pub vram_budget_bytes: u64,
    pub vram_used_bytes: u64,
    pub small_texture_alignment_bytes: u64,
    pub timestamp_compute_and_graphics: bool,
    pub timestamp_period_ns: f32,
}

/// Measured hardware capability profile captured from a live Vulkan adapter (or synthetic signals).
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceCapabilityProfile {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub is_discrete: bool,
    pub api_version: (u16, u16, u16),
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub subgroup_size_control: bool,
    pub min_uniform_buffer_offset_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub max_push_constants_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub async_compute_topology: AsyncComputeTopology,
    pub has_async_transfer_queue: bool,
    pub ray_query_supported: bool,
    pub acceleration_structure_supported: bool,
    pub buffer_device_address_supported: bool,
    pub draw_indirect_count: bool,
    pub memory_budget_supported: bool,
    pub vram_budget_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_headroom_bytes: u64,
    pub vram_headroom_ratio: f64,
    pub small_texture_alignment_bytes: u64,
    pub small_texture_pool_eligible: bool,
    pub timestamp_compute_and_graphics: bool,
    pub timestamp_period_ns: f32,
}

impl DeviceCapabilityProfile {
    /// Constructs a [`DeviceCapabilityProfile`] purely from measured hardware signals.
    #[must_use]
    pub fn from_signals(signals: DeviceCapabilitySignals) -> Self {
        let vram_headroom_bytes = signals
            .vram_budget_bytes
            .saturating_sub(signals.vram_used_bytes);
        let vram_headroom_ratio = if signals.vram_budget_bytes > 0 {
            (vram_headroom_bytes as f64) / (signals.vram_budget_bytes as f64)
        } else {
            0.0
        };
        let small_texture_pool_eligible = signals.small_texture_alignment_bytes > 0
            && signals.small_texture_alignment_bytes <= 16_384;

        Self {
            device_name: signals.device_name,
            vendor_id: signals.vendor_id,
            device_id: signals.device_id,
            is_discrete: signals.is_discrete,
            api_version: signals.api_version,
            subgroup_size: signals.subgroup_size,
            min_subgroup_size: signals.min_subgroup_size,
            max_subgroup_size: signals.max_subgroup_size,
            subgroup_size_control: signals.subgroup_size_control,
            min_uniform_buffer_offset_alignment: signals.min_uniform_buffer_offset_alignment.max(1),
            min_storage_buffer_offset_alignment: signals.min_storage_buffer_offset_alignment.max(1),
            max_push_constants_size: signals.max_push_constants_size,
            max_compute_shared_memory_size: signals.max_compute_shared_memory_size,
            max_compute_work_group_invocations: signals.max_compute_work_group_invocations,
            max_compute_work_group_count: signals.max_compute_work_group_count,
            async_compute_topology: signals.async_compute_topology,
            has_async_transfer_queue: signals.has_async_transfer_queue,
            ray_query_supported: signals.ray_query_supported,
            acceleration_structure_supported: signals.acceleration_structure_supported,
            buffer_device_address_supported: signals.buffer_device_address_supported,
            draw_indirect_count: signals.draw_indirect_count,
            memory_budget_supported: signals.memory_budget_supported,
            vram_budget_bytes: signals.vram_budget_bytes,
            vram_used_bytes: signals.vram_used_bytes,
            vram_headroom_bytes,
            vram_headroom_ratio,
            small_texture_alignment_bytes: signals.small_texture_alignment_bytes,
            small_texture_pool_eligible,
            timestamp_compute_and_graphics: signals.timestamp_compute_and_graphics,
            timestamp_period_ns: signals.timestamp_period_ns,
        }
    }

    /// Builds a profile from an enumerated [`VulkanAdapterInfo`], live budget snapshot,
    /// and measured small-texture image alignment requirement.
    #[must_use]
    pub fn from_adapter_and_budget(
        info: &VulkanAdapterInfo,
        budget: MemoryBudgetSnapshot,
        small_texture_alignment_bytes: u64,
    ) -> Self {
        Self::from_signals(DeviceCapabilitySignals {
            device_name: info.device_name.clone(),
            vendor_id: info.vendor_id,
            device_id: info.device_id,
            is_discrete: info.is_discrete,
            api_version: (
                info.api_version_major,
                info.api_version_minor,
                info.api_version_patch,
            ),
            subgroup_size: info.capabilities.subgroup_size,
            min_subgroup_size: info.capabilities.min_subgroup_size,
            max_subgroup_size: info.capabilities.max_subgroup_size,
            subgroup_size_control: info.capabilities.subgroup_size_control,
            min_uniform_buffer_offset_alignment: info.min_uniform_buffer_offset_alignment,
            min_storage_buffer_offset_alignment: info.min_storage_buffer_offset_alignment,
            max_push_constants_size: info.capabilities.push_constant_limit_bytes,
            max_compute_shared_memory_size: info.max_compute_shared_memory_size,
            max_compute_work_group_invocations: info.max_compute_work_group_invocations,
            max_compute_work_group_count: info.max_compute_work_group_count,
            async_compute_topology: info.async_compute_topology,
            has_async_transfer_queue: info.async_transfer_queue_family.is_some(),
            ray_query_supported: info.ray_tracing_supported && info.capabilities.ray_query,
            acceleration_structure_supported: info.ray_tracing_supported,
            buffer_device_address_supported: info.capabilities.buffer_device_address,
            draw_indirect_count: info.draw_indirect_count,
            memory_budget_supported: info.capabilities.memory_budget,
            vram_budget_bytes: budget.budget_bytes,
            vram_used_bytes: budget.used_bytes,
            small_texture_alignment_bytes,
            timestamp_compute_and_graphics: info.timestamp_compute_and_graphics,
            timestamp_period_ns: info.timestamp_period_ns(),
        })
    }

    /// Probes live Vulkan physical-device properties, `VK_EXT_memory_budget`, and
    /// `vkGetImageMemoryRequirements` small-texture alignment on an active [`VulkanDevice`].
    pub fn probe_live(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let info = vk_dev.adapter_info();
        let budget = vk_dev.query_memory_budget()?;
        let align_info = probe_vendor_image_alignment(vk_dev)?;
        Ok(Self::from_adapter_and_budget(
            info,
            budget,
            align_info.observed_alignment_bytes,
        ))
    }

    /// Returns `true` when 64-lane subgroups can execute directly or via subgroup-size control.
    #[must_use]
    pub const fn supports_wave64(&self) -> bool {
        self.subgroup_size == 64
            || (self.subgroup_size_control
                && self.min_subgroup_size <= 64
                && self.max_subgroup_size >= 64)
    }

    /// Returns `true` when `requested_size` is a valid power-of-two subgroup width aligned
    /// with the driver's reported default size or `VK_EXT_subgroup_size_control` range.
    #[must_use]
    pub const fn is_subgroup_size_aligned(&self, requested_size: u32) -> bool {
        if requested_size == 0 || !requested_size.is_power_of_two() {
            return false;
        }
        let range_consistent = (self.min_subgroup_size == 0 && self.max_subgroup_size == 0)
            || (self.min_subgroup_size > 0 && self.min_subgroup_size <= self.max_subgroup_size);
        if !range_consistent {
            return false;
        }
        if self.subgroup_size == requested_size {
            if self.min_subgroup_size == 0 && self.max_subgroup_size == 0 {
                return true;
            }
            return self.min_subgroup_size <= requested_size
                && requested_size <= self.max_subgroup_size;
        }
        self.subgroup_size_control
            && self.min_subgroup_size > 0
            && self.min_subgroup_size <= requested_size
            && requested_size <= self.max_subgroup_size
    }

    /// Computes the preferred subgroup width directly from live device subgroup signals.
    #[must_use]
    pub const fn preferred_subgroup_size_raw(&self) -> u32 {
        if self.subgroup_size >= 64 {
            64
        } else if self.subgroup_size == 32
            || (self.subgroup_size_control
                && self.min_subgroup_size <= 32
                && self.max_subgroup_size >= 32)
        {
            32
        } else if self.subgroup_size_control
            && self.min_subgroup_size <= 64
            && self.max_subgroup_size >= 64
        {
            64
        } else if self.subgroup_size >= 16 {
            self.subgroup_size
        } else {
            16
        }
    }

    /// Signal-driven ray-query safety guard: enables inline `SPV_KHR_ray_query` only when
    /// `ray_query`, `acceleration_structure`, `buffer_device_address`, Vulkan API >= 1.2,
    /// and subgroup-size alignment all hold simultaneously.
    #[must_use]
    pub const fn can_use_hardware_ray_query(&self) -> bool {
        let api_ok = self.api_version.0 > 1 || (self.api_version.0 == 1 && self.api_version.1 >= 2);
        let features_ok = self.ray_query_supported
            && self.acceleration_structure_supported
            && self.buffer_device_address_supported;
        let preferred_sg = self.preferred_subgroup_size_raw();
        let subgroup_ok = self.subgroup_size == 0 || self.is_subgroup_size_aligned(preferred_sg);
        api_ok && features_ok && subgroup_ok
    }

    /// Variant of [`Self::can_use_hardware_ray_query`] verifying compatibility with an
    /// explicit pipeline subgroup width (preventing mismatched Wave32/Wave64 ray-query PSOs).
    #[must_use]
    pub const fn can_use_hardware_ray_query_for_subgroup(
        &self,
        requested_subgroup_size: u32,
    ) -> bool {
        let api_ok = self.api_version.0 > 1 || (self.api_version.0 == 1 && self.api_version.1 >= 2);
        let features_ok = self.ray_query_supported
            && self.acceleration_structure_supported
            && self.buffer_device_address_supported;
        api_ok && features_ok && self.is_subgroup_size_aligned(requested_subgroup_size)
    }

    /// Refreshes live VRAM usage/budget signals smoothly in either direction.
    #[must_use]
    pub fn with_updated_budget(&self, budget: MemoryBudgetSnapshot) -> Self {
        let vram_headroom_bytes = budget.budget_bytes.saturating_sub(budget.used_bytes);
        let vram_headroom_ratio = if budget.budget_bytes > 0 {
            (vram_headroom_bytes as f64) / (budget.budget_bytes as f64)
        } else {
            0.0
        };
        let mut out = self.clone();
        out.vram_budget_bytes = budget.budget_bytes;
        out.vram_used_bytes = budget.used_bytes;
        out.vram_headroom_bytes = vram_headroom_bytes;
        out.vram_headroom_ratio = vram_headroom_ratio;
        out
    }
}

/// Queue submission strategy derived purely from physical queue topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncComputeExecutionPolicy {
    OverlapDedicatedQueue,
    OverlapSecondaryQueue,
    InlineGraphicsQueue,
}

impl AsyncComputeExecutionPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OverlapDedicatedQueue => "overlap_dedicated_queue",
            Self::OverlapSecondaryQueue => "overlap_secondary_queue",
            Self::InlineGraphicsQueue => "inline_graphics_queue",
        }
    }
}

/// Small-texture sub-allocator strategy derived from live `vkGetImageMemoryRequirements`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmallTexturePoolMode {
    Slab4KiB,
    Slab16KiB,
    Standard64KiB,
}

impl SmallTexturePoolMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Slab4KiB => "slab_4kib",
            Self::Slab16KiB => "slab_16kib",
            Self::Standard64KiB => "standard_64kib",
        }
    }

    #[must_use]
    pub const fn slab_granularity_bytes(self) -> u64 {
        match self {
            Self::Slab4KiB => 4096,
            Self::Slab16KiB => 16_384,
            Self::Standard64KiB => 65_536,
        }
    }
}

/// Hybrid ray-tracing mode chosen dynamically from `VK_KHR_ray_query` support and live VRAM headroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtExecutionMode {
    HardwareRayQuery,
    BudgetThrottledFallback,
    ScreenSpaceFallback,
}

impl RtExecutionMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardwareRayQuery => "hardware_ray_query",
            Self::BudgetThrottledFallback => "budget_throttled_fallback",
            Self::ScreenSpaceFallback => "screen_space_fallback",
        }
    }
}

/// Adaptive pipeline & resource plan computed purely from [`DeviceCapabilityProfile`] signals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptivePipelinePlan {
    pub wave_target: WaveTarget,
    pub preferred_subgroup_size: u32,
    pub requires_subgroup_size_control: bool,
    pub supports_wave64: bool,
    pub cull_workgroup_size: u32,
    pub tile_dim_2d: [u32; 2],
    pub ubo_offset_alignment_bytes: u64,
    pub storage_offset_alignment_bytes: u64,
    pub inline_push_constant_budget_bytes: u32,
    pub bda_root_spill_threshold_bytes: u32,
    pub async_compute_policy: AsyncComputeExecutionPolicy,
    pub small_texture_pool_mode: SmallTexturePoolMode,
    pub rt_execution_mode: RtExecutionMode,
    pub hardware_ray_query_safe: bool,
    pub subgroup_size_aligned_for_rq: bool,
    pub frames_in_flight: usize,
    pub drs_floor_scale: f32,
    pub prefer_indirect_count: bool,
}

impl AdaptivePipelinePlan {
    /// Derives an [`AdaptivePipelinePlan`] solely from live device signals (zero vendor IDs or names).
    #[must_use]
    pub fn derive(profile: &DeviceCapabilityProfile) -> Self {
        let (wave_target, preferred_subgroup_size, requires_subgroup_size_control) =
            if profile.subgroup_size >= 64 {
                (WaveTarget::Wave64, 64, false)
            } else if profile.subgroup_size == 32 {
                (WaveTarget::Wave32, 32, false)
            } else if profile.subgroup_size_control
                && profile.min_subgroup_size <= 32
                && profile.max_subgroup_size >= 32
            {
                // Promote narrow-default GPUs (e.g., subgroup_size 8/16) to Wave32 cleanly.
                (WaveTarget::Wave32, 32, true)
            } else if profile.subgroup_size_control
                && profile.min_subgroup_size <= 64
                && profile.max_subgroup_size >= 64
            {
                (WaveTarget::Wave64, 64, true)
            } else {
                (WaveTarget::Wave32, profile.subgroup_size.max(16), false)
            };

        let max_invoc = profile.max_compute_work_group_invocations.max(64);
        let cull_workgroup_size = 64u32.min(max_invoc);
        let tile_dim_2d = if max_invoc >= 256 && profile.max_compute_shared_memory_size >= 16_384 {
            [16, 16]
        } else {
            [8, 8]
        };

        let ubo_offset_alignment_bytes = profile.min_uniform_buffer_offset_alignment.max(16);
        let storage_offset_alignment_bytes = profile.min_storage_buffer_offset_alignment.max(4);
        let inline_push_constant_budget_bytes = profile.max_push_constants_size.min(256);

        let async_compute_policy = match profile.async_compute_topology {
            AsyncComputeTopology::DedicatedFamily => {
                AsyncComputeExecutionPolicy::OverlapDedicatedQueue
            }
            AsyncComputeTopology::SecondaryInGraphicsFamily => {
                AsyncComputeExecutionPolicy::OverlapSecondaryQueue
            }
            AsyncComputeTopology::SharedGraphicsQueue => {
                AsyncComputeExecutionPolicy::InlineGraphicsQueue
            }
        };

        let small_texture_pool_mode = if profile.small_texture_alignment_bytes > 0
            && profile.small_texture_alignment_bytes <= 4096
        {
            SmallTexturePoolMode::Slab4KiB
        } else if profile.small_texture_alignment_bytes > 0
            && profile.small_texture_alignment_bytes <= 16_384
        {
            SmallTexturePoolMode::Slab16KiB
        } else {
            SmallTexturePoolMode::Standard64KiB
        };

        // Scale-invariant headroom ratio checks (no static MiB capacity cliffs).
        let has_relaxed_headroom = profile.vram_headroom_ratio >= RELAXED_HEADROOM_RATIO;

        let subgroup_size_aligned_for_rq =
            profile.subgroup_size == 0 || profile.is_subgroup_size_aligned(preferred_subgroup_size);
        let hardware_ray_query_safe = profile.can_use_hardware_ray_query();

        let rt_execution_mode = if !hardware_ray_query_safe {
            RtExecutionMode::ScreenSpaceFallback
        } else if !has_relaxed_headroom && profile.vram_budget_bytes > 0 {
            RtExecutionMode::BudgetThrottledFallback
        } else {
            RtExecutionMode::HardwareRayQuery
        };

        let (frames_in_flight, drs_floor_scale) = if profile.vram_budget_bytes > 0
            && profile.vram_headroom_ratio < LOW_RING_HEADROOM_RATIO
        {
            (2, 0.50)
        } else {
            (3, 0.50)
        };

        Self {
            wave_target,
            preferred_subgroup_size,
            requires_subgroup_size_control,
            supports_wave64: profile.supports_wave64(),
            cull_workgroup_size,
            tile_dim_2d,
            ubo_offset_alignment_bytes,
            storage_offset_alignment_bytes,
            inline_push_constant_budget_bytes,
            bda_root_spill_threshold_bytes: inline_push_constant_budget_bytes,
            async_compute_policy,
            small_texture_pool_mode,
            rt_execution_mode,
            hardware_ray_query_safe,
            subgroup_size_aligned_for_rq,
            frames_in_flight,
            drs_floor_scale,
            prefer_indirect_count: profile.draw_indirect_count,
        }
    }

    /// Rounds `byte_size` up to `ubo_offset_alignment_bytes` (must be power-of-two or >= 1).
    #[must_use]
    pub const fn align_ubo_size(&self, byte_size: u64) -> u64 {
        align_up_u64(byte_size, self.ubo_offset_alignment_bytes)
    }

    /// Rounds `byte_size` up to `storage_offset_alignment_bytes`.
    #[must_use]
    pub const fn align_storage_size(&self, byte_size: u64) -> u64 {
        align_up_u64(byte_size, self.storage_offset_alignment_bytes)
    }

    /// Returns `true` when root arguments exceed the inline push-constant budget and must spill to BDA.
    #[must_use]
    pub const fn requires_bda_spill(&self, root_arg_bytes: u32) -> bool {
        root_arg_bytes > self.bda_root_spill_threshold_bytes
    }

    /// Emits a structured capability + tuning record into [`FlightRecorder`].
    pub fn record_telemetry(&self, profile: &DeviceCapabilityProfile, recorder: &FlightRecorder) {
        let mut fields = BTreeMap::new();
        fields.insert(
            "device".to_owned(),
            TelemetryValue::Str(profile.device_name.clone()),
        );
        fields.insert(
            "subgroup_size".to_owned(),
            TelemetryValue::U64(u64::from(profile.subgroup_size)),
        );
        fields.insert(
            "preferred_subgroup_size".to_owned(),
            TelemetryValue::U64(u64::from(self.preferred_subgroup_size)),
        );
        fields.insert(
            "ubo_align_bytes".to_owned(),
            TelemetryValue::U64(self.ubo_offset_alignment_bytes),
        );
        fields.insert(
            "push_constant_budget_bytes".to_owned(),
            TelemetryValue::U64(u64::from(self.inline_push_constant_budget_bytes)),
        );
        fields.insert(
            "async_compute_policy".to_owned(),
            TelemetryValue::Str(self.async_compute_policy.as_str().to_owned()),
        );
        fields.insert(
            "small_texture_pool_mode".to_owned(),
            TelemetryValue::Str(self.small_texture_pool_mode.as_str().to_owned()),
        );
        fields.insert(
            "rt_execution_mode".to_owned(),
            TelemetryValue::Str(self.rt_execution_mode.as_str().to_owned()),
        );
        fields.insert(
            "vram_headroom_mib".to_owned(),
            TelemetryValue::F64((profile.vram_headroom_bytes as f64) / (MIB as f64)),
        );
        recorder.emit_event(
            SubsystemDomain::Rhi,
            "rhi.device_tuner",
            None,
            format!(
                "AdaptivePipelinePlan: sg={}->{:?} ubo_align={}B push={}B queue={} tex={} rt={}",
                profile.subgroup_size,
                self.wave_target,
                self.ubo_offset_alignment_bytes,
                self.inline_push_constant_budget_bytes,
                self.async_compute_policy.as_str(),
                self.small_texture_pool_mode.as_str(),
                self.rt_execution_mode.as_str(),
            ),
            fields,
        );
    }
}

#[must_use]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_nvidia_wave32_signals() -> DeviceCapabilitySignals {
        DeviceCapabilitySignals {
            device_name: "Simulated Discrete Wave32 GPU".to_owned(),
            vendor_id: 0x10DE,
            device_id: 0x2803,
            is_discrete: true,
            api_version: (1, 4, 357),
            subgroup_size: 32,
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            subgroup_size_control: true,
            min_uniform_buffer_offset_alignment: 256,
            min_storage_buffer_offset_alignment: 16,
            max_push_constants_size: 256,
            max_compute_shared_memory_size: 49_152,
            max_compute_work_group_invocations: 1024,
            max_compute_work_group_count: [2_147_483_647, 65_535, 65_535],
            async_compute_topology: AsyncComputeTopology::DedicatedFamily,
            has_async_transfer_queue: true,
            ray_query_supported: true,
            acceleration_structure_supported: true,
            buffer_device_address_supported: true,
            draw_indirect_count: true,
            memory_budget_supported: true,
            vram_budget_bytes: 7_300 * MIB,
            vram_used_bytes: 1_400 * MIB,
            small_texture_alignment_bytes: 65_536,
            timestamp_compute_and_graphics: true,
            timestamp_period_ns: 1.0,
        }
    }

    fn sample_amd_rdna_wave64_signals() -> DeviceCapabilitySignals {
        DeviceCapabilitySignals {
            device_name: "Simulated RDNA Wave64 GPU (Mesa RADV)".to_owned(),
            vendor_id: 0x1002,
            device_id: 0x73FF,
            is_discrete: true,
            api_version: (1, 4, 363),
            subgroup_size: 64,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            subgroup_size_control: true,
            min_uniform_buffer_offset_alignment: 16,
            min_storage_buffer_offset_alignment: 4,
            max_push_constants_size: 128,
            max_compute_shared_memory_size: 65_536,
            max_compute_work_group_invocations: 1024,
            max_compute_work_group_count: [65_535, 65_535, 65_535],
            async_compute_topology: AsyncComputeTopology::DedicatedFamily,
            has_async_transfer_queue: false,
            ray_query_supported: true,
            acceleration_structure_supported: true,
            buffer_device_address_supported: true,
            draw_indirect_count: true,
            memory_budget_supported: true,
            vram_budget_bytes: 7_800 * MIB,
            vram_used_bytes: 900 * MIB,
            small_texture_alignment_bytes: 4096,
            timestamp_compute_and_graphics: true,
            timestamp_period_ns: 10.0,
        }
    }

    fn sample_single_queue_narrow_subgroup_signals() -> DeviceCapabilitySignals {
        DeviceCapabilitySignals {
            device_name: "Simulated Narrow-Wave Single-Queue GPU (Mesa ANV)".to_owned(),
            vendor_id: 0x8086,
            device_id: 0x56A0,
            is_discrete: true,
            api_version: (1, 3, 280),
            subgroup_size: 16,
            min_subgroup_size: 8,
            max_subgroup_size: 32,
            subgroup_size_control: true,
            min_uniform_buffer_offset_alignment: 64,
            min_storage_buffer_offset_alignment: 16,
            max_push_constants_size: 256,
            max_compute_shared_memory_size: 32_768,
            max_compute_work_group_invocations: 1024,
            max_compute_work_group_count: [65_535, 65_535, 65_535],
            async_compute_topology: AsyncComputeTopology::SharedGraphicsQueue,
            has_async_transfer_queue: false,
            ray_query_supported: false,
            acceleration_structure_supported: false,
            buffer_device_address_supported: true,
            draw_indirect_count: true,
            memory_budget_supported: true,
            vram_budget_bytes: 8_000 * MIB,
            vram_used_bytes: 600 * MIB,
            small_texture_alignment_bytes: 4096,
            timestamp_compute_and_graphics: true,
            timestamp_period_ns: 83.333,
        }
    }

    #[test]
    fn derives_multi_vendor_plans_strictly_from_signals() {
        let nv_prof = DeviceCapabilityProfile::from_signals(sample_nvidia_wave32_signals());
        let nv_plan = AdaptivePipelinePlan::derive(&nv_prof);
        assert_eq!(nv_plan.wave_target, WaveTarget::Wave32);
        assert_eq!(nv_plan.preferred_subgroup_size, 32);
        assert!(!nv_plan.requires_subgroup_size_control);
        assert!(!nv_plan.supports_wave64);
        assert_eq!(nv_plan.ubo_offset_alignment_bytes, 256);
        assert_eq!(nv_plan.align_ubo_size(80), 256);
        assert_eq!(nv_plan.inline_push_constant_budget_bytes, 256);
        assert!(!nv_plan.requires_bda_spill(256));
        assert!(nv_plan.requires_bda_spill(260));
        assert_eq!(
            nv_plan.async_compute_policy,
            AsyncComputeExecutionPolicy::OverlapDedicatedQueue
        );
        assert_eq!(
            nv_plan.small_texture_pool_mode,
            SmallTexturePoolMode::Standard64KiB
        );
        assert_eq!(nv_plan.rt_execution_mode, RtExecutionMode::HardwareRayQuery);

        let amd_prof = DeviceCapabilityProfile::from_signals(sample_amd_rdna_wave64_signals());
        let amd_plan = AdaptivePipelinePlan::derive(&amd_prof);
        assert_eq!(amd_plan.wave_target, WaveTarget::Wave64);
        assert_eq!(amd_plan.preferred_subgroup_size, 64);
        assert!(!amd_plan.requires_subgroup_size_control);
        assert!(amd_plan.supports_wave64);
        assert_eq!(amd_plan.ubo_offset_alignment_bytes, 16);
        assert_eq!(amd_plan.align_ubo_size(80), 80);
        assert_eq!(amd_plan.inline_push_constant_budget_bytes, 128);
        assert!(amd_plan.requires_bda_spill(144));
        assert_eq!(
            amd_plan.small_texture_pool_mode,
            SmallTexturePoolMode::Slab4KiB
        );
        assert_eq!(
            amd_plan.rt_execution_mode,
            RtExecutionMode::HardwareRayQuery
        );

        let intel_prof =
            DeviceCapabilityProfile::from_signals(sample_single_queue_narrow_subgroup_signals());
        let intel_plan = AdaptivePipelinePlan::derive(&intel_prof);
        assert_eq!(intel_plan.wave_target, WaveTarget::Wave32);
        assert_eq!(intel_plan.preferred_subgroup_size, 32);
        assert!(intel_plan.requires_subgroup_size_control);
        assert_eq!(
            intel_plan.async_compute_policy,
            AsyncComputeExecutionPolicy::InlineGraphicsQueue
        );
        assert_eq!(
            intel_plan.rt_execution_mode,
            RtExecutionMode::ScreenSpaceFallback
        );
        assert_eq!(
            intel_plan.small_texture_pool_mode,
            SmallTexturePoolMode::Slab4KiB
        );
    }

    #[test]
    fn identical_signals_yield_identical_plans_regardless_of_vendor_or_name() {
        let sig_a = sample_amd_rdna_wave64_signals();
        let mut sig_b = sig_a.clone();
        sig_b.device_name = "Completely Different Vendor Name".to_owned();
        sig_b.vendor_id = 0x10DE;
        sig_b.device_id = 0x9999;

        let plan_a = AdaptivePipelinePlan::derive(&DeviceCapabilityProfile::from_signals(sig_a));
        let plan_b = AdaptivePipelinePlan::derive(&DeviceCapabilityProfile::from_signals(sig_b));
        assert_eq!(plan_a, plan_b);
    }

    #[test]
    fn adapts_bidirectionally_when_vram_headroom_drops_and_recovers() {
        let base = DeviceCapabilityProfile::from_signals(sample_nvidia_wave32_signals());
        let plan_nominal = AdaptivePipelinePlan::derive(&base);
        assert_eq!(
            plan_nominal.rt_execution_mode,
            RtExecutionMode::HardwareRayQuery
        );
        assert_eq!(plan_nominal.frames_in_flight, 3);

        // External surge shrinks free VRAM headroom to 64 MiB (< 128 MiB threshold).
        let pressured = base.with_updated_budget(MemoryBudgetSnapshot {
            budget_bytes: 7_300 * MIB,
            used_bytes: 7_236 * MIB,
            external_process_bytes: 0,
            timestamp_ns: 1,
        });
        let plan_surge = AdaptivePipelinePlan::derive(&pressured);
        assert_eq!(
            plan_surge.rt_execution_mode,
            RtExecutionMode::BudgetThrottledFallback
        );
        assert_eq!(plan_surge.frames_in_flight, 2);

        // External app exits and VRAM headroom recovers back to > 4 GiB.
        let recovered = pressured.with_updated_budget(MemoryBudgetSnapshot {
            budget_bytes: 7_300 * MIB,
            used_bytes: 2_000 * MIB,
            external_process_bytes: 0,
            timestamp_ns: 2,
        });
        let plan_recovered = AdaptivePipelinePlan::derive(&recovered);
        assert_eq!(
            plan_recovered.rt_execution_mode,
            RtExecutionMode::HardwareRayQuery
        );
        assert_eq!(plan_recovered.frames_in_flight, 3);

        // Scale invariance: 2 GiB and 24 GiB behave identically at the same 5% headroom ratio.
        let low_2g = base.with_updated_budget(MemoryBudgetSnapshot {
            budget_bytes: 2_048 * MIB,
            used_bytes: 1_945 * MIB,
            external_process_bytes: 0,
            timestamp_ns: 3,
        });
        let low_24g = base.with_updated_budget(MemoryBudgetSnapshot {
            budget_bytes: 24_576 * MIB,
            used_bytes: 23_347 * MIB,
            external_process_bytes: 0,
            timestamp_ns: 3,
        });
        let p2 = AdaptivePipelinePlan::derive(&low_2g);
        let p24 = AdaptivePipelinePlan::derive(&low_24g);
        assert_eq!(
            p2.rt_execution_mode,
            RtExecutionMode::BudgetThrottledFallback
        );
        assert_eq!(
            p24.rt_execution_mode,
            RtExecutionMode::BudgetThrottledFallback
        );
        assert_eq!(p2.frames_in_flight, 2);
        assert_eq!(p24.frames_in_flight, 2);
    }

    #[test]
    fn ray_query_guard_handles_multi_vendor_vulkan_14_profiles_and_edge_cases() {
        // 1. NVIDIA Ada/Blackwell/Turing Wave32: all signals aligned -> safe for Wave32, not Wave64.
        let nv = DeviceCapabilityProfile::from_signals(sample_nvidia_wave32_signals());
        assert!(nv.can_use_hardware_ray_query());
        assert!(nv.can_use_hardware_ray_query_for_subgroup(32));
        assert!(!nv.can_use_hardware_ray_query_for_subgroup(64));

        // 2. AMD RDNA2/3 Wave64 (Mesa RADV / Adrenalin): subgroup_size_control=true allows both 32 & 64.
        let amd_rdna = DeviceCapabilityProfile::from_signals(sample_amd_rdna_wave64_signals());
        assert!(amd_rdna.can_use_hardware_ray_query());
        assert!(amd_rdna.can_use_hardware_ray_query_for_subgroup(64));
        assert!(amd_rdna.can_use_hardware_ray_query_for_subgroup(32));

        // Without subgroup_size_control, Wave64 works while Wave32 ray-query is blocked safely.
        let mut amd_no_ctrl_sig = sample_amd_rdna_wave64_signals();
        amd_no_ctrl_sig.subgroup_size_control = false;
        let amd_no_ctrl = DeviceCapabilityProfile::from_signals(amd_no_ctrl_sig);
        assert!(amd_no_ctrl.can_use_hardware_ray_query());
        assert!(amd_no_ctrl.can_use_hardware_ray_query_for_subgroup(64));
        assert!(!amd_no_ctrl.can_use_hardware_ray_query_for_subgroup(32));

        // 3. AMD RDNA4 edge cases: missing accel structure, missing BDA, API < 1.2, or mismatched bounds.
        let mut rdna4_no_as = sample_amd_rdna_wave64_signals();
        rdna4_no_as.device_name = "Simulated RDNA4 GPU".to_owned();
        rdna4_no_as.acceleration_structure_supported = false;
        let rdna4_no_as_prof = DeviceCapabilityProfile::from_signals(rdna4_no_as);
        assert!(!rdna4_no_as_prof.can_use_hardware_ray_query());
        assert_eq!(
            AdaptivePipelinePlan::derive(&rdna4_no_as_prof).rt_execution_mode,
            RtExecutionMode::ScreenSpaceFallback
        );

        let mut rdna4_no_bda = sample_amd_rdna_wave64_signals();
        rdna4_no_bda.buffer_device_address_supported = false;
        assert!(!DeviceCapabilityProfile::from_signals(rdna4_no_bda).can_use_hardware_ray_query());

        let mut rdna4_old_api = sample_amd_rdna_wave64_signals();
        rdna4_old_api.api_version = (1, 1, 130);
        assert!(!DeviceCapabilityProfile::from_signals(rdna4_old_api).can_use_hardware_ray_query());

        let mut rdna4_bad_sg = sample_amd_rdna_wave64_signals();
        rdna4_bad_sg.subgroup_size = 64;
        rdna4_bad_sg.min_subgroup_size = 32;
        rdna4_bad_sg.max_subgroup_size = 32;
        let bad_sg_prof = DeviceCapabilityProfile::from_signals(rdna4_bad_sg);
        assert!(!bad_sg_prof.can_use_hardware_ray_query());
        let bad_sg_plan = AdaptivePipelinePlan::derive(&bad_sg_prof);
        assert!(!bad_sg_plan.subgroup_size_aligned_for_rq);
        assert_eq!(
            bad_sg_plan.rt_execution_mode,
            RtExecutionMode::ScreenSpaceFallback
        );

        // 4. Intel Arc Battlemage B580 / B390 handheld (Wave16..32 subgroup range).
        let mut intel_b580_sig = sample_single_queue_narrow_subgroup_signals();
        intel_b580_sig.device_name = "Simulated Arc Battlemage Wave16-32 GPU".to_owned();
        intel_b580_sig.api_version = (1, 4, 300);
        intel_b580_sig.subgroup_size = 16;
        intel_b580_sig.min_subgroup_size = 16;
        intel_b580_sig.max_subgroup_size = 32;
        intel_b580_sig.subgroup_size_control = true;
        intel_b580_sig.ray_query_supported = true;
        intel_b580_sig.acceleration_structure_supported = true;
        intel_b580_sig.buffer_device_address_supported = true;
        let b580_prof = DeviceCapabilityProfile::from_signals(intel_b580_sig);
        let b580_plan = AdaptivePipelinePlan::derive(&b580_prof);
        assert_eq!(b580_plan.wave_target, WaveTarget::Wave32);
        assert_eq!(b580_plan.preferred_subgroup_size, 32);
        assert!(b580_plan.requires_subgroup_size_control);
        assert!(b580_prof.can_use_hardware_ray_query());
        assert!(b580_prof.can_use_hardware_ray_query_for_subgroup(16));
        assert!(b580_prof.can_use_hardware_ray_query_for_subgroup(32));
        assert!(!b580_prof.can_use_hardware_ray_query_for_subgroup(64));
        assert_eq!(
            b580_plan.rt_execution_mode,
            RtExecutionMode::HardwareRayQuery
        );

        // 5. Mesa llvmpipe software fallback.
        let llvmpipe_prof = DeviceCapabilityProfile::from_signals(DeviceCapabilitySignals {
            device_name: "llvmpipe (LLVM software renderer)".to_owned(),
            vendor_id: 0x10005,
            device_id: 0x0000,
            is_discrete: false,
            api_version: (1, 3, 255),
            subgroup_size: 8,
            min_subgroup_size: 8,
            max_subgroup_size: 8,
            subgroup_size_control: false,
            min_uniform_buffer_offset_alignment: 16,
            min_storage_buffer_offset_alignment: 16,
            max_push_constants_size: 128,
            max_compute_shared_memory_size: 32_768,
            max_compute_work_group_invocations: 1024,
            max_compute_work_group_count: [65_535, 65_535, 65_535],
            async_compute_topology: AsyncComputeTopology::SharedGraphicsQueue,
            has_async_transfer_queue: false,
            ray_query_supported: false,
            acceleration_structure_supported: false,
            buffer_device_address_supported: false,
            draw_indirect_count: false,
            memory_budget_supported: false,
            vram_budget_bytes: 0,
            vram_used_bytes: 0,
            small_texture_alignment_bytes: 4096,
            timestamp_compute_and_graphics: true,
            timestamp_period_ns: 1.0,
        });
        let llvmpipe_plan = AdaptivePipelinePlan::derive(&llvmpipe_prof);
        assert!(!llvmpipe_prof.can_use_hardware_ray_query());
        assert!(!llvmpipe_plan.hardware_ray_query_safe);
        assert_eq!(
            llvmpipe_plan.rt_execution_mode,
            RtExecutionMode::ScreenSpaceFallback
        );
        assert_eq!(
            llvmpipe_plan.async_compute_policy,
            AsyncComputeExecutionPolicy::InlineGraphicsQueue
        );
    }
}
