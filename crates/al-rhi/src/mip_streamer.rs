//! Stage 7 (`M6`) Dynamic Mip-Chain Texture Streaming Eviction & Promotion Controller.
//!
//! - Connects [`crate::AdaptiveVramController`] pressure actuators directly to a pool of
//!   multi-mip textures (`16` textures x `mip0..mip3`).
//! - Under `Nominal` VRAM headroom: promotes textures to full `mip0` resolution.
//! - Under live VRAM pressure (`Elevated` / `Critical`): smoothly evicts top mips
//!   (`mip0` -> `mip1` / `mip2`) with hysteresis and step caps, freeing real `DEVICE_LOCAL`
//!   GPU memory without oscillation.
//! - After external VRAM pressure releases: smoothly promotes all textures back to `mip0`.

use crate::render_graph::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
use crate::vulkan::{
    VkBuffer, VkBufferImageCopy, VkCommandBuffer, VkDeviceMemory, VkImage, VkImageMemoryBarrier,
    VkImageSubresourceLayers, VkImageSubresourceRange, VulkanDevice, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_FAMILY_IGNORED,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
};
use crate::{BudgetActuators, PressureLevel};
use al_core::AlError;
use std::ptr;

/// Configuration for [`MipStreamManager`] and [`VulkanMipStreamPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MipStreamConfig {
    pub texture_count: usize,
    pub mip_levels: u8,
    pub base_width: u32,
    pub base_height: u32,
    pub promotion_dwell_frames: u64,
    pub max_demotions_per_step: usize,
    pub max_promotions_per_step: usize,
}

impl Default for MipStreamConfig {
    fn default() -> Self {
        Self {
            texture_count: 16,
            mip_levels: 4,
            base_width: 1024,
            base_height: 1024,
            promotion_dwell_frames: 8,
            max_demotions_per_step: 4,
            max_promotions_per_step: 2,
        }
    }
}

impl MipStreamConfig {
    /// Validates texture dimensions, mip count, and step bounds.
    pub fn validate(&self) -> Result<(), AlError> {
        if self.texture_count == 0
            || self.mip_levels < 2
            || self.base_width == 0
            || self.base_height == 0
            || self.max_demotions_per_step == 0
            || self.max_promotions_per_step == 0
        {
            return Err(AlError::invalid_input(
                "rhi::mip_streamer",
                "mip streamer config dimensions, mip_levels (>=2), and step caps must be non-zero",
            ));
        }
        let min_dim = self.base_width.min(self.base_height);
        if min_dim
            .checked_shr(u32::from(self.mip_levels - 1))
            .unwrap_or(0)
            == 0
        {
            return Err(AlError::invalid_input(
                "rhi::mip_streamer",
                "base dimensions too small for requested mip_levels",
            ));
        }
        Ok(())
    }
}

/// Computes the byte footprint of a single RGBA8 mip level.
#[must_use]
pub fn mip_level_bytes(base_width: u32, base_height: u32, mip_level: u8) -> u64 {
    let shift = u32::from(mip_level);
    let w = base_width.checked_shr(shift).unwrap_or(0).max(1) as u64;
    let h = base_height.checked_shr(shift).unwrap_or(0).max(1) as u64;
    w.saturating_mul(h).saturating_mul(4)
}

/// Computes resident RGBA8 bytes for `[min_mip .. total_mips)` on one texture.
#[must_use]
pub fn mip_chain_resident_bytes(
    base_width: u32,
    base_height: u32,
    total_mips: u8,
    min_mip: u8,
) -> u64 {
    let clamped_min = min_mip.min(total_mips.saturating_sub(1));
    let mut sum = 0u64;
    for level in clamped_min..total_mips {
        sum = sum.saturating_add(mip_level_bytes(base_width, base_height, level));
    }
    sum
}

/// State of a single multi-mip texture managed by [`MipStreamManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MipTextureSlot {
    pub id: u32,
    /// Priority tier (`0` = lowest, `3` = highest). Higher-priority slots demote last and promote first.
    pub priority: u8,
    pub current_min_mip: u8,
    pub target_min_mip: u8,
    pub last_change_frame: u64,
}

/// Single mip-residency change emitted by [`MipStreamManager::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MipTransition {
    pub texture_id: u32,
    pub old_min_mip: u8,
    pub new_min_mip: u8,
    /// Signed resident byte delta (`< 0` = VRAM freed, `> 0` = VRAM allocated).
    pub bytes_delta: i64,
}

/// Result of one [`MipStreamManager::step`] evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MipStreamStep {
    pub transitions: Vec<MipTransition>,
    pub stats: MipStreamStats,
}

/// Snapshot of [`MipStreamManager`] residency and recovery metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MipStreamStats {
    pub texture_count: usize,
    pub mip_levels: u8,
    pub full_res_bytes: u64,
    pub resident_bytes: u64,
    pub evicted_bytes: u64,
    pub mip0_resident_count: usize,
    pub demoted_texture_count: usize,
    pub max_active_min_mip: u8,
    pub demotions_total: u64,
    pub promotions_total: u64,
    pub evicted_bytes_cumulative: u64,
    pub promoted_bytes_cumulative: u64,
    pub peak_evicted_bytes: u64,
    pub demotion_cycles_entered: u64,
    pub full_recovery_cycles_completed: u64,
}

/// Computes signed resident byte delta without risking `i64` overflow.
#[inline]
fn signed_byte_delta(old_bytes: u64, new_bytes: u64) -> i64 {
    if new_bytes >= old_bytes {
        (new_bytes - old_bytes).min(i64::MAX as u64) as i64
    } else {
        -((old_bytes - new_bytes).min(i64::MAX as u64) as i64)
    }
}

/// Closed-loop bidirectional mip-chain streaming controller driven by [`BudgetActuators`].
#[derive(Debug, Clone)]
pub struct MipStreamManager {
    config: MipStreamConfig,
    slots: Vec<MipTextureSlot>,
    full_res_bytes_per_tex: u64,
    demotions_total: u64,
    promotions_total: u64,
    evicted_bytes_cumulative: u64,
    promoted_bytes_cumulative: u64,
    peak_evicted_bytes: u64,
    in_demoted_cycle: bool,
    demotion_cycles_entered: u64,
    full_recovery_cycles_completed: u64,
}

impl MipStreamManager {
    /// Creates a manager with `config.texture_count` textures initially resident at `mip0`.
    pub fn new(config: MipStreamConfig) -> Result<Self, AlError> {
        config.validate()?;
        let full_res_bytes_per_tex =
            mip_chain_resident_bytes(config.base_width, config.base_height, config.mip_levels, 0);
        let slots = (0..config.texture_count)
            .map(|idx| MipTextureSlot {
                id: idx as u32,
                priority: (idx % 4) as u8,
                current_min_mip: 0,
                target_min_mip: 0,
                last_change_frame: 0,
            })
            .collect();

        Ok(Self {
            config,
            slots,
            full_res_bytes_per_tex,
            demotions_total: 0,
            promotions_total: 0,
            evicted_bytes_cumulative: 0,
            promoted_bytes_cumulative: 0,
            peak_evicted_bytes: 0,
            in_demoted_cycle: false,
            demotion_cycles_entered: 0,
            full_recovery_cycles_completed: 0,
        })
    }

    #[must_use]
    pub fn config(&self) -> MipStreamConfig {
        self.config
    }

    #[must_use]
    pub fn slots(&self) -> &[MipTextureSlot] {
        &self.slots
    }

    /// Computes desired minimum resident mip for a slot from live [`BudgetActuators`].
    fn desired_min_mip(&self, actuators: &BudgetActuators, slot: &MipTextureSlot) -> u8 {
        let max_mip = self.config.mip_levels.saturating_sub(1);
        match actuators.pressure_level {
            PressureLevel::Nominal => 0,
            PressureLevel::Elevated => {
                // High-priority slots stay at mip1 while lower-priority slots drop to mip2
                // under stronger elevated pressure.
                let desired = if actuators.throttle_factor >= 0.55 && slot.priority <= 1 {
                    2
                } else {
                    1
                };
                desired.min(max_mip)
            }
            PressureLevel::Critical => {
                let desired = if actuators.throttle_factor >= 0.90 {
                    3
                } else {
                    2
                };
                desired.min(max_mip)
            }
        }
    }

    /// Evaluates live VRAM pressure actuators and emits smooth, hysteresis-guarded
    /// mip evictions (demotions) or restorations (promotions).
    pub fn step(&mut self, actuators: &BudgetActuators, frame_idx: u64) -> MipStreamStep {
        let mut desired_targets = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            desired_targets.push(self.desired_min_mip(actuators, slot));
        }
        for (slot, target) in self.slots.iter_mut().zip(desired_targets) {
            slot.target_min_mip = target;
        }

        let mut transitions = Vec::new();

        // 1. Demotions under Elevated/Critical pressure: lowest priority first.
        if actuators.pressure_level != PressureLevel::Nominal {
            let mut demote_candidates: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.current_min_mip < s.target_min_mip)
                .map(|(i, _)| i)
                .collect();
            demote_candidates.sort_by_key(|&i| (self.slots[i].priority, self.slots[i].id));

            let demote_cap = if actuators.pressure_level == PressureLevel::Critical {
                // Emergency pressure allows faster demotion so VRAM frees promptly.
                self.config
                    .max_demotions_per_step
                    .saturating_mul(2)
                    .max(self.config.max_demotions_per_step)
            } else {
                self.config.max_demotions_per_step
            };

            for idx in demote_candidates.into_iter().take(demote_cap) {
                let slot = &mut self.slots[idx];
                let old_mip = slot.current_min_mip;
                let new_mip = slot.target_min_mip;
                let old_bytes = mip_chain_resident_bytes(
                    self.config.base_width,
                    self.config.base_height,
                    self.config.mip_levels,
                    old_mip,
                );
                let new_bytes = mip_chain_resident_bytes(
                    self.config.base_width,
                    self.config.base_height,
                    self.config.mip_levels,
                    new_mip,
                );
                let delta = signed_byte_delta(old_bytes, new_bytes);
                slot.current_min_mip = new_mip;
                slot.last_change_frame = frame_idx;
                self.demotions_total += 1;
                self.evicted_bytes_cumulative = self
                    .evicted_bytes_cumulative
                    .saturating_add(old_bytes.saturating_sub(new_bytes));
                transitions.push(MipTransition {
                    texture_id: slot.id,
                    old_min_mip: old_mip,
                    new_min_mip: new_mip,
                    bytes_delta: delta,
                });
            }

            // Smooth partial recovery when pressure drops from Critical back into Elevated:
            // only promote slots deeper than Elevated's ceiling (`mip3+ -> mip2`) after dwell
            // so we recover headroom without causing mip1 <-> mip2 ping-pong.
            if actuators.pressure_level == PressureLevel::Elevated {
                let elevated_ceiling = 2u8.min(self.config.mip_levels.saturating_sub(1));
                let mut partial_promote: Vec<usize> = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        s.current_min_mip > elevated_ceiling
                            && s.target_min_mip <= elevated_ceiling
                            && frame_idx.saturating_sub(s.last_change_frame)
                                >= self.config.promotion_dwell_frames
                    })
                    .map(|(i, _)| i)
                    .collect();
                partial_promote.sort_by(|&a, &b| {
                    self.slots[b]
                        .priority
                        .cmp(&self.slots[a].priority)
                        .then_with(|| self.slots[a].id.cmp(&self.slots[b].id))
                });
                for idx in partial_promote
                    .into_iter()
                    .take(self.config.max_promotions_per_step)
                {
                    let slot = &mut self.slots[idx];
                    let old_mip = slot.current_min_mip;
                    let new_mip = elevated_ceiling;
                    let old_bytes = mip_chain_resident_bytes(
                        self.config.base_width,
                        self.config.base_height,
                        self.config.mip_levels,
                        old_mip,
                    );
                    let new_bytes = mip_chain_resident_bytes(
                        self.config.base_width,
                        self.config.base_height,
                        self.config.mip_levels,
                        new_mip,
                    );
                    let delta = signed_byte_delta(old_bytes, new_bytes);
                    slot.current_min_mip = new_mip;
                    slot.last_change_frame = frame_idx;
                    self.promotions_total += 1;
                    self.promoted_bytes_cumulative = self
                        .promoted_bytes_cumulative
                        .saturating_add(new_bytes.saturating_sub(old_bytes));
                    transitions.push(MipTransition {
                        texture_id: slot.id,
                        old_min_mip: old_mip,
                        new_min_mip: new_mip,
                        bytes_delta: delta,
                    });
                }
            }
        } else {
            // 2. Promotions strictly under Nominal pressure + dwell guard (prevents oscillation):
            // highest priority first, stepping smoothly toward mip0.
            let mut promote_candidates: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    s.current_min_mip > s.target_min_mip
                        && frame_idx.saturating_sub(s.last_change_frame)
                            >= self.config.promotion_dwell_frames
                })
                .map(|(i, _)| i)
                .collect();
            promote_candidates.sort_by(|&a, &b| {
                self.slots[b]
                    .priority
                    .cmp(&self.slots[a].priority)
                    .then_with(|| self.slots[a].id.cmp(&self.slots[b].id))
            });

            for idx in promote_candidates
                .into_iter()
                .take(self.config.max_promotions_per_step)
            {
                let slot = &mut self.slots[idx];
                let old_mip = slot.current_min_mip;
                let new_mip = slot.target_min_mip;
                let old_bytes = mip_chain_resident_bytes(
                    self.config.base_width,
                    self.config.base_height,
                    self.config.mip_levels,
                    old_mip,
                );
                let new_bytes = mip_chain_resident_bytes(
                    self.config.base_width,
                    self.config.base_height,
                    self.config.mip_levels,
                    new_mip,
                );
                let delta = signed_byte_delta(old_bytes, new_bytes);
                slot.current_min_mip = new_mip;
                slot.last_change_frame = frame_idx;
                self.promotions_total += 1;
                self.promoted_bytes_cumulative = self
                    .promoted_bytes_cumulative
                    .saturating_add(new_bytes.saturating_sub(old_bytes));
                transitions.push(MipTransition {
                    texture_id: slot.id,
                    old_min_mip: old_mip,
                    new_min_mip: new_mip,
                    bytes_delta: delta,
                });
            }
        }

        let stats_now = self.compute_stats_snapshot();
        self.peak_evicted_bytes = self.peak_evicted_bytes.max(stats_now.evicted_bytes);

        if stats_now.demoted_texture_count > 0 && !self.in_demoted_cycle {
            self.in_demoted_cycle = true;
            self.demotion_cycles_entered += 1;
        } else if self.in_demoted_cycle
            && actuators.pressure_level == PressureLevel::Nominal
            && stats_now.demoted_texture_count == 0
        {
            self.in_demoted_cycle = false;
            self.full_recovery_cycles_completed += 1;
        }

        MipStreamStep {
            transitions,
            stats: self.stats(),
        }
    }

    fn compute_stats_snapshot(&self) -> MipStreamStats {
        let full_res_bytes = self
            .full_res_bytes_per_tex
            .saturating_mul(self.slots.len() as u64);
        let mut resident_bytes = 0u64;
        let mut mip0_resident_count = 0usize;
        let mut max_active_min_mip = 0u8;
        for slot in &self.slots {
            resident_bytes = resident_bytes.saturating_add(mip_chain_resident_bytes(
                self.config.base_width,
                self.config.base_height,
                self.config.mip_levels,
                slot.current_min_mip,
            ));
            if slot.current_min_mip == 0 {
                mip0_resident_count += 1;
            }
            max_active_min_mip = max_active_min_mip.max(slot.current_min_mip);
        }
        let evicted_bytes = full_res_bytes.saturating_sub(resident_bytes);
        let demoted_texture_count = self.slots.len().saturating_sub(mip0_resident_count);
        MipStreamStats {
            texture_count: self.slots.len(),
            mip_levels: self.config.mip_levels,
            full_res_bytes,
            resident_bytes,
            evicted_bytes,
            mip0_resident_count,
            demoted_texture_count,
            max_active_min_mip,
            demotions_total: self.demotions_total,
            promotions_total: self.promotions_total,
            evicted_bytes_cumulative: self.evicted_bytes_cumulative,
            promoted_bytes_cumulative: self.promoted_bytes_cumulative,
            peak_evicted_bytes: self.peak_evicted_bytes,
            demotion_cycles_entered: self.demotion_cycles_entered,
            full_recovery_cycles_completed: self.full_recovery_cycles_completed,
        }
    }

    /// Returns the current [`MipStreamStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> MipStreamStats {
        self.compute_stats_snapshot()
    }
}

struct LiveMipTexture {
    image: VkImage,
    memory: VkDeviceMemory,
    min_mip: u8,
}

/// Real Vulkan `DEVICE_LOCAL` mip-chain texture pool backed by [`MipStreamManager`].
///
/// Allocates `config.texture_count` live `VkImage` + `VkDeviceMemory` textures and
/// dynamically recreates/uploads resident mip tails (`[min_mip..mip_levels)`) when
/// [`MipStreamManager`] triggers eviction or promotion, freeing real GPU VRAM under
/// pressure and restoring crisp `mip0` residency upon recovery.
pub struct VulkanMipStreamPool<'dev> {
    vk_dev: &'dev VulkanDevice,
    manager: MipStreamManager,
    textures: Vec<LiveMipTexture>,
    staging_buf: VkBuffer,
    staging_mem: VkDeviceMemory,
    mip_offsets: Vec<u64>,
}

impl<'dev> VulkanMipStreamPool<'dev> {
    /// Creates all `config.texture_count` textures on the live GPU at `mip0..mipN`
    /// and uploads deterministic RGBA8 texel payloads via a reusable staging buffer.
    pub fn new(vk_dev: &'dev VulkanDevice, config: MipStreamConfig) -> Result<Self, AlError> {
        let manager = MipStreamManager::new(config)?;
        let full_tex_bytes =
            mip_chain_resident_bytes(config.base_width, config.base_height, config.mip_levels, 0);

        let (staging_buf, staging_mem) = vk_dev.create_buffer_with_memory(
            full_tex_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        let mut payload = vec![0u8; full_tex_bytes as usize];
        let mut mip_offsets = Vec::with_capacity(config.mip_levels as usize);
        let mut cursor = 0usize;
        for level in 0..config.mip_levels {
            mip_offsets.push(cursor as u64);
            let len = mip_level_bytes(config.base_width, config.base_height, level) as usize;
            let base_color = level.wrapping_mul(53).wrapping_add(37);
            for (idx, byte) in payload[cursor..cursor + len].iter_mut().enumerate() {
                *byte = base_color.wrapping_add((idx & 0x3F) as u8);
            }
            cursor += len;
        }
        unsafe { crate::deferred_mrt::upload_host_slice(vk_dev, staging_mem, &payload)? };

        let mut pool = Self {
            vk_dev,
            manager,
            textures: Vec::with_capacity(config.texture_count),
            staging_buf,
            staging_mem,
            mip_offsets,
        };

        let cmd = vk_dev.alloc_and_begin_cmd()?;
        let mut created = Vec::with_capacity(config.texture_count);
        for _ in 0..config.texture_count {
            let live = pool.create_and_record_upload(cmd, 0)?;
            created.push(live);
        }
        vk_dev.submit_and_wait(cmd)?;
        pool.textures = created;
        Ok(pool)
    }

    fn create_and_record_upload(
        &self,
        cmd: VkCommandBuffer,
        min_mip: u8,
    ) -> Result<LiveMipTexture, AlError> {
        let cfg = self.manager.config();
        let w = (cfg.base_width >> min_mip).max(1);
        let h = (cfg.base_height >> min_mip).max(1);
        let resident_levels = u32::from(cfg.mip_levels.saturating_sub(min_mip)).max(1);
        let (image, memory) = self.vk_dev.create_image_2d_with_mips_and_format(
            w,
            h,
            resident_levels,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        )?;

        let to_dst = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: 0,
            dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: resident_levels,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_dst,
            );
        }

        let mut copies = Vec::with_capacity(resident_levels as usize);
        for rel in 0..resident_levels {
            let abs_mip = min_mip + (rel as u8);
            copies.push(VkBufferImageCopy {
                buffer_offset: self.mip_offsets[abs_mip as usize],
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: rel,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: [0, 0, 0],
                image_extent: [
                    (cfg.base_width >> abs_mip).max(1),
                    (cfg.base_height >> abs_mip).max(1),
                    1,
                ],
            });
        }
        unsafe {
            (self.vk_dev.device_fns().cmd_copy_buffer_to_image)(
                cmd,
                self.staging_buf,
                image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                copies.len() as u32,
                copies.as_ptr(),
            );
        }

        let to_read = VkImageMemoryBarrier {
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: 0,
            old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            ..to_dst
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_read,
            );
        }

        Ok(LiveMipTexture {
            image,
            memory,
            min_mip,
        })
    }

    /// Evaluates [`BudgetActuators`], executes any mip demotions/promotions on the GPU,
    /// frees replaced `VkDeviceMemory`, and returns the resulting [`MipStreamStep`].
    pub fn update(
        &mut self,
        actuators: &BudgetActuators,
        frame_idx: u64,
    ) -> Result<MipStreamStep, AlError> {
        let step = self.manager.step(actuators, frame_idx);
        if step.transitions.is_empty() {
            return Ok(step);
        }

        let cmd = self.vk_dev.alloc_and_begin_cmd()?;
        let mut replacements = Vec::with_capacity(step.transitions.len());
        for tr in &step.transitions {
            let new_tex = self.create_and_record_upload(cmd, tr.new_min_mip)?;
            replacements.push((tr.texture_id as usize, new_tex));
        }
        self.vk_dev.submit_and_wait(cmd)?;

        let dev = self.vk_dev.vk_device();
        for (idx, new_tex) in replacements {
            let old_tex = std::mem::replace(&mut self.textures[idx], new_tex);
            unsafe {
                if old_tex.image != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_image)(dev, old_tex.image, ptr::null());
                }
                if old_tex.memory != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().free_memory)(dev, old_tex.memory, ptr::null());
                }
            }
        }

        Ok(step)
    }

    #[must_use]
    pub fn stats(&self) -> MipStreamStats {
        self.manager.stats()
    }

    #[must_use]
    pub fn min_mip_for(&self, texture_idx: usize) -> Option<u8> {
        self.textures.get(texture_idx).map(|t| t.min_mip)
    }
}

impl Drop for VulkanMipStreamPool<'_> {
    fn drop(&mut self) {
        let dev = self.vk_dev.vk_device();
        unsafe {
            let _ = (self.vk_dev.device_fns().device_wait_idle)(dev);
            for tex in &self.textures {
                if tex.image != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_image)(dev, tex.image, ptr::null());
                }
                if tex.memory != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().free_memory)(dev, tex.memory, ptr::null());
                }
            }
            if self.staging_buf != VK_NULL_HANDLE {
                (self.vk_dev.device_fns().destroy_buffer)(dev, self.staging_buf, ptr::null());
            }
            if self.staging_mem != VK_NULL_HANDLE {
                (self.vk_dev.device_fns().free_memory)(dev, self.staging_mem, ptr::null());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdaptiveBudgetConfig, AdaptiveVramController, MemoryBudgetSnapshot};

    fn snap(ratio: f64) -> MemoryBudgetSnapshot {
        let budget = 8 * 1024 * 1024 * 1024u64;
        MemoryBudgetSnapshot {
            used_bytes: ((budget as f64) * ratio) as u64,
            budget_bytes: budget,
            external_process_bytes: 0,
            timestamp_ns: 1,
        }
    }

    #[test]
    fn mip_stream_manager_bidirectional_eviction_and_recovery() {
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let mut mgr = MipStreamManager::new(MipStreamConfig::default()).unwrap();
        assert_eq!(mgr.stats().mip0_resident_count, 16);
        assert_eq!(mgr.stats().evicted_bytes, 0);

        let mut frame = 0u64;
        // Phase 1: Nominal
        for _ in 0..8 {
            let act = ctrl.update(&snap(0.60)).unwrap();
            let step = mgr.step(&act, frame);
            assert!(step.transitions.is_empty());
            frame += 1;
        }

        // Phase 2: External surge pushes utilization into Elevated/Critical
        for _ in 0..20 {
            let act = ctrl.update(&snap(0.90)).unwrap();
            let _ = mgr.step(&act, frame);
            frame += 1;
        }
        let surge_stats = mgr.stats();
        assert_eq!(surge_stats.demotion_cycles_entered, 1);
        assert!(surge_stats.evicted_bytes > 0);
        assert_eq!(surge_stats.mip0_resident_count, 0);

        // Phase 3: External surge releases -> hysteresis dwell -> full recovery to mip0
        for _ in 0..90 {
            let act = ctrl.update(&snap(0.60)).unwrap();
            let _ = mgr.step(&act, frame);
            frame += 1;
        }
        let rec_stats = mgr.stats();
        assert_eq!(rec_stats.full_recovery_cycles_completed, 1);
        assert_eq!(rec_stats.mip0_resident_count, 16);
        assert_eq!(rec_stats.evicted_bytes, 0);
    }

    #[test]
    fn mip_stream_manager_hysteresis_prevents_oscillation() {
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let mut mgr = MipStreamManager::new(MipStreamConfig::default()).unwrap();

        // Enter Elevated cleanly
        let mut frame = 0u64;
        for _ in 0..16 {
            let act = ctrl.update(&snap(0.86)).unwrap();
            let _ = mgr.step(&act, frame);
            frame += 1;
        }
        let demoted_after_surge = mgr.stats().demotions_total;
        assert!(demoted_after_surge > 0);
        assert_eq!(mgr.stats().promotions_total, 0);

        // Oscillate inside hysteresis band (0.76 .. 0.81): stays Elevated, zero ping-pong!
        for i in 0..40 {
            let ratio = if i % 2 == 0 { 0.76 } else { 0.81 };
            let act = ctrl.update(&snap(ratio)).unwrap();
            assert_eq!(act.pressure_level, PressureLevel::Elevated);
            let step = mgr.step(&act, frame);
            assert!(
                step.transitions.is_empty(),
                "borderline hysteresis oscillation must not cause mip ping-pong"
            );
            frame += 1;
        }
        assert_eq!(mgr.stats().promotions_total, 0);
    }

    #[test]
    fn mip_stream_manager_respects_priority_and_step_caps() {
        let cfg = MipStreamConfig {
            max_demotions_per_step: 4,
            max_promotions_per_step: 2,
            promotion_dwell_frames: 8,
            ..MipStreamConfig::default()
        };
        let mut mgr = MipStreamManager::new(cfg).unwrap();
        let elevated = BudgetActuators {
            pressure_level: PressureLevel::Elevated,
            smoothed_utilization: 0.88,
            throttle_factor: 0.7,
            transient_aliasing_bias: 0.7,
            idle_pool_retire_aggressiveness: 0.7,
            reported_budget_clamp_ratio: 0.75,
        };
        let step1 = mgr.step(&elevated, 1);
        assert_eq!(step1.transitions.len(), 4);
        assert!(step1.transitions.iter().all(|t| t.new_min_mip == 2));

        // Finish demoting remaining slots
        for f in 2..=6 {
            let _ = mgr.step(&elevated, f);
        }
        assert_eq!(mgr.stats().mip0_resident_count, 0);

        let nominal = BudgetActuators {
            pressure_level: PressureLevel::Nominal,
            smoothed_utilization: 0.55,
            throttle_factor: 0.0,
            transient_aliasing_bias: 0.0,
            idle_pool_retire_aggressiveness: 0.0,
            reported_budget_clamp_ratio: 1.0,
        };
        // Before dwell completes: zero promotions
        let pre_dwell = mgr.step(&nominal, 7);
        assert!(pre_dwell.transitions.is_empty());

        // After dwell completes: max 2 promotions per step, priority 3 promoted first
        let post_dwell = mgr.step(&nominal, 20);
        assert_eq!(post_dwell.transitions.len(), 2);
        assert!(post_dwell
            .transitions
            .iter()
            .all(|t| mgr.slots()[t.texture_id as usize].priority == 3));
    }

    #[test]
    fn mip_stream_manager_partially_recovers_from_critical_to_elevated() {
        let mut mgr = MipStreamManager::new(MipStreamConfig::default()).unwrap();
        let critical = BudgetActuators {
            pressure_level: PressureLevel::Critical,
            smoothed_utilization: 1.05,
            throttle_factor: 1.0,
            transient_aliasing_bias: 1.0,
            idle_pool_retire_aggressiveness: 1.0,
            reported_budget_clamp_ratio: 0.65,
        };
        for f in 0..4 {
            let _ = mgr.step(&critical, f);
        }
        assert_eq!(mgr.stats().max_active_min_mip, 3);

        // Ease from Critical to Elevated: after dwell, slots smoothly step up from mip3 -> mip2.
        let elevated = BudgetActuators {
            pressure_level: PressureLevel::Elevated,
            smoothed_utilization: 0.84,
            throttle_factor: 0.6,
            transient_aliasing_bias: 0.6,
            idle_pool_retire_aggressiveness: 0.6,
            reported_budget_clamp_ratio: 0.79,
        };
        let pre_dwell = mgr.step(&elevated, 5);
        assert!(pre_dwell.transitions.is_empty());

        for f in 12..30 {
            let _ = mgr.step(&elevated, f);
        }
        assert_eq!(mgr.stats().max_active_min_mip, 2);
        assert!(mgr.stats().promotions_total > 0);
        assert_eq!(signed_byte_delta(100, 40), -60);
        assert_eq!(signed_byte_delta(40, 100), 60);
        assert_eq!(signed_byte_delta(0, u64::MAX), i64::MAX);
    }
}
